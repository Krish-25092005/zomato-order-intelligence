"""One API for the two locked Part B pipelines and the Part D assistant.
Run from repository root: python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
from contextlib import asynccontextmanager
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from threading import Lock
from typing import Literal
import json
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from src.features import RAW_INPUTS, NUMERIC_FEATURES, CATEGORICAL_FEATURES, build_features
from mlops.monitoring import Monitor
from app.support import ask

ROOT = Path(__file__).resolve().parents[1]
PREDICT_ROUTES = {'/predict/eta': 'eta', '/predict/cancel-risk':'cancel'}

class OrderRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: Literal['Bengaluru','Delhi','Hyderabad','Mumbai','Pune']
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(ge=0)
    rider_load: float = Field(ge=0)
    weather: Literal['clear','rain','heavy_rain']
    payment_mode: Literal['card','cod','upi','wallet']
    promo_used: Literal[0,1]

    @field_validator('order_ts')
    @classmethod
    def local_timestamp(cls,v):
        if v.tzinfo is not None:
            raise ValueError('Use a timezone-naive local ISO timestamp as in the training data')
        return v

class SupportRequest(BaseModel):
    model_config = ConfigDict(extra='forbid',str_strip_whitespace=True)
    question: str = Field(min_length=1,max_length=2000)

def version(path):
    return sha256(path.read_bytes()).hexdigest()[:12]

@asynccontextmanager
async def lifespan(app):
    # Only load trusted, committed joblib artifacts; pickle can execute code.
    models, versions = {}, {}
    for key, filename in [('eta','eta_pipeline.joblib'),('cancel','cancel_pipeline.joblib')]:
        path=ROOT/'models'/filename
        pipe=joblib.load(path)
        assert pipe.steps[0][1].func is build_features, 'Training-serving feature mismatch'
        assert pipe.steps[0][1].kw_args['freq_counts'], 'Missing fitted frequency counts'
        models[key]=pipe
        versions[key]=version(path)
    cfg=json.loads((ROOT/'models/cancel_threshold.json').read_text(encoding='utf-8'))
    assert cfg['source']=='training_oof' and 0<=float(cfg['threshold'])<=1
    app.state.models, app.state.versions = models, versions
    app.state.threshold=float(cfg['threshold'])
    app.state.monitor=Monitor(ROOT/'logs/predictions.jsonl')
    app.state.restaurant_ids=set(pd.read_csv(ROOT/'data/restaurants.csv').restaurant_id)
    # ETA confidence is a model-level validation skill proxy, not a prediction interval.
    # Use only the fixed validation results already committed in Part B.
    runs=pd.read_csv(ROOT/'experiments/experiment_log.csv')
    baseline=float(runs.loc[runs.model.eq('Mean baseline'),'val_rmse'].iloc[0])
    final=float(runs.loc[runs.run_id.eq('FINAL'),'val_rmse'].iloc[0])
    app.state.eta_confidence=float(np.clip(1-final/baseline,0,1))
    app.state.support_lock=Lock()  # serialize the local LLM, loaded lazily and cached by Part D
    yield

app=FastAPI(title='Zomato Order Intelligence Platform',version='1.0.0',lifespan=lifespan)

@app.middleware('http')
async def prediction_log(request:Request,call_next):
    key=PREDICT_ROUTES.get(request.url.path) if request.method=='POST' else None
    if key is None:
        return await call_next(request)
    start=perf_counter(); status=500
    try:
        response=await call_next(request)
        status=response.status_code
        return response
    finally:
        request.app.state.monitor.record(request.url.path,request.app.state.versions[key],status,
              (perf_counter()-start)*1000,getattr(request.state,'prediction_result',None))

@app.get('/')
def welcome():
    return {'message':'Welcome to the Zomato Order Intelligence Platform (synthetic educational prototype)'}

@app.get('/health')
def health():
    return {'status':'ok'}

@app.get('/info')
def info(request:Request):
    s=request.app.state
    return {'models':{k:{'name':type(p.named_steps['model']).__name__, 'version':s.versions[k],
             'features':RAW_INPUTS, 'engineered_features':NUMERIC_FEATURES+CATEGORICAL_FEATURES,
             'transformed_feature_count':len(p.named_steps['preprocess'].get_feature_names_out())}
            for k,p in s.models.items()},'cancel_threshold':s.threshold,
            'support':{'language_model':'Qwen2.5-0.5B-Instruct','retrieval':'Part D saved configuration'},
            'prototype':True}

def frame(body,request):
    if body.restaurant_id not in request.app.state.restaurant_ids:
        raise HTTPException(422,detail='Unknown restaurant_id')
    return pd.DataFrame([body.model_dump(mode='json')],columns=RAW_INPUTS)

@app.post('/predict/eta')
def predict_eta(body:OrderRequest,request:Request):
    s=request.app.state
    eta=float(s.models['eta'].predict(frame(body,request))[0])
    if not np.isfinite(eta) or eta<=0:
        raise HTTPException(500,detail='Invalid model output')
    request.state.prediction_result={'prediction':eta,'confidence':s.eta_confidence,
                                     'confidence_kind':'validation_rmse_skill_proxy'}
    return {'eta_minutes':eta,'model_version':s.versions['eta']}

@app.post('/predict/cancel-risk')
def predict_cancel(body:OrderRequest,request:Request):
    s=request.app.state
    p=float(s.models['cancel'].predict_proba(frame(body,request))[0,1])
    if not np.isfinite(p) or not 0<=p<=1:
        raise HTTPException(500,detail='Invalid model output')
    flag=int(p>=s.threshold)
    request.state.prediction_result={'prediction':p,'flag':flag,'confidence':p if flag else 1-p,
                                     'confidence_kind':'weighted_model_class_score_uncalibrated'}
    return {'cancel_probability':p,'flag':flag,'threshold':s.threshold,'model_version':s.versions['cancel']}

@app.post('/support/ask')
def support(body:SupportRequest,request:Request):
    with request.app.state.support_lock:
        result=ask(body.question)
    return {k:result[k] for k in ('answer','refused','sources','guardrails')}
