"""Stage 1: training-only ETA model selection. Run from repository root."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, GridSearchCV, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from src.features import make_pipeline, NUMERIC_FEATURES, CATEGORICAL_FEATURES

SEED = 42
TARGET = 'delivery_time_min'
TRAIN = Path('data/train.csv')
LOG = Path('experiments/experiment_log.csv')
REPORT = Path('reports/partB_eta_model.md')
COLUMNS = ['run_id','model','data_version','params_json','cv_rmse_mean','cv_rmse_std','val_rmse','test_rmse','test_mae','test_r2','notes']
MARK = '\n## 3. Training-only model comparison'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(headers, rows):
    def cell(v):
        return f'{v:.6f}' if isinstance(v,(float,np.floating)) else str(v).replace('|','\\|')
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |'] + ['| '+' | '.join(map(cell,r))+' |' for r in rows]


def pipeline(name, params, counts):
    factories = {
        'Mean baseline': lambda: DummyRegressor(strategy='mean'),
        'Linear Regression': LinearRegression,
        'KNN': KNeighborsRegressor,
        'Ridge': Ridge,
        'Lasso': lambda: Lasso(max_iter=20000,tol=1e-5,random_state=SEED),
        'ElasticNet': lambda: ElasticNet(max_iter=20000,tol=1e-5,random_state=SEED),
        'Random Forest': lambda: RandomForestRegressor(random_state=SEED,n_jobs=1,oob_score=True,bootstrap=True),
        'XGBoost': lambda: XGBRegressor(random_state=SEED,n_jobs=1,objective='reg:squarederror',tree_method='hist',eval_metric='rmse',learning_rate=.05,max_depth=4,subsample=.9,colsample_bytree=.9),
    }
    return make_pipeline(factories[name]().set_params(**params),counts,drop_first=name not in ('Random Forest','XGBoost'))


def context():
    train = pd.read_csv(TRAIN)
    assert len(train)==9568 and train.order_id.is_unique
    counts = train.restaurant_id.value_counts().to_dict()
    fit,val = train_test_split(train,test_size=.2,random_state=SEED)
    return train,counts,fit,val


def training(jobs):
    train,counts,fit,val = context()
    y = train[TARGET]
    cv = KFold(n_splits=5,shuffle=True,random_state=SEED)
    scoring = 'neg_root_mean_squared_error'
    fingerprint = sha(TRAIN)
    rows,winners,winner_fits = [],{},{}
    print(f'Train: {len(train)}; fixed fit: {len(fit)}; validation: {len(val)}; SHA-256: {fingerprint}',flush=True)

    def record(name,params,mean,std,p,note):
        params = {k.removeprefix('model__'):v.item() if isinstance(v,np.generic) else v for k,v in params.items()}
        row = dict(run_id=f'ETA-{len(rows)+1:03d}',model=name,data_version=fingerprint,params_json=json.dumps(params,sort_keys=True,allow_nan=False),cv_rmse_mean=float(mean),cv_rmse_std=float(std),val_rmse=float(root_mean_squared_error(val[TARGET],p.predict(val))),test_rmse=None,test_mae=None,test_r2=None,notes=note)
        rows.append(row)
        return row

    def show(name):
        w=winners[name]
        print(f'{name}: CV RMSE={w["cv_rmse_mean"]:.6f}; validation RMSE={w["val_rmse"]:.6f}; params={w["params_json"]}',flush=True)

    def single(name,params,note):
        p=pipeline(name,params,counts)
        scores=-cross_val_score(p,train,y,cv=cv,scoring=scoring,n_jobs=jobs,error_score='raise')
        p.fit(fit,fit[TARGET])
        winners[name]=record(name,params,scores.mean(),scores.std(),p,note)
        winner_fits[name]=p
        show(name)

    def search(name,grid,randomized=False):
        p=pipeline(name,{},counts)
        grid={'model__'+k:v for k,v in grid.items()}
        opts=dict(cv=cv,scoring=scoring,n_jobs=jobs,refit=False,error_score='raise',verbose=1)
        s=RandomizedSearchCV(p,grid,n_iter=20,random_state=SEED,**opts) if randomized else GridSearchCV(p,grid,**opts)
        print(f'Starting {name} search...',flush=True)
        s.fit(train,y)
        best=int(np.argmax(s.cv_results_['mean_test_score']))
        for i,params in enumerate(s.cv_results_['params']):
            fitted=clone(p).set_params(**params).fit(fit,fit[TARGET])
            row=record(name,params,-s.cv_results_['mean_test_score'][i],s.cv_results_['std_test_score'][i],fitted,('Randomized search' if randomized else 'Exhaustive grid search')+'; fixed validation fit')
            if i==best:
                winners[name],winner_fits[name]=row,fitted
            if randomized: print(f'  RF validation fit {i+1}/20',flush=True)
        show(name)

    single('Mean baseline',{},'Fold training mean; reference only')
    single('Linear Regression',{},'Ordinary least squares')
    search('KNN',{'n_neighbors':list(range(3,32,2))})
    alphas=np.logspace(-4,2,8).tolist()
    search('Ridge',{'alpha':alphas})
    search('Lasso',{'alpha':alphas})
    search('ElasticNet',{'alpha':alphas,'l1_ratio':[.2,.5,.8]})
    search('Random Forest',{'n_estimators':[60,100,140],'max_depth':[6,10,14],'min_samples_leaf':[5,10,20],'max_features':[.7,1.]},True)
    print('Starting XGBoost early stopping...',flush=True)
    xp=pipeline('XGBoost',{'n_estimators':800,'early_stopping_rounds':25},counts)
    trans=xp[:-1].fit(fit,fit[TARGET])
    early=xp.named_steps['model']
    early.fit(trans.transform(fit),fit[TARGET],eval_set=[(trans.transform(val),val[TARGET])],verbose=False)
    iteration=int(early.best_iteration)
    params={'n_estimators':iteration+1}
    # CV estimator has no early stopping. CV is conditional on the round count
    # selected on the fixed validation split, not an independent assessment.
    scores=-cross_val_score(pipeline('XGBoost',params,counts),train,y,cv=cv,scoring=scoring,n_jobs=jobs,error_score='raise')
    winners['XGBoost']=record('XGBoost',params,scores.mean(),scores.std(),Pipeline([*trans.steps,('model',early)]),f'Early stopping cap 800, patience 25, best_iteration={iteration}; CV conditional on fixed rounds')
    show('XGBoost')
    chosen=min((v for k,v in winners.items() if k!='Mean baseline'),key=lambda r:(r['val_rmse'],r['run_id']))
    chosen['notes']+='; SELECTED FOR FINAL REFIT'

    lin=pipeline('Linear Regression',{},counts).fit(train,y)
    prep=lin.named_steps['preprocess']; names=prep.get_feature_names_out(); x=lin[:-1].transform(train)
    rank=np.linalg.matrix_rank(np.column_stack([np.ones(len(x)),x])); assert rank==x.shape[1]+1
    coef=lin.named_steps['model'].coef_
    scales=prep.named_transformers_['num'].named_steps['scale'].scale_
    encoder=prep.named_transformers_['cat'].named_steps['onehot']
    bases={c:str(cats[0]) for c,cats in zip(CATEGORICAL_FEATURES,encoder.categories_)}
    cat_lookup={f'cat__{c}_{v}':(c,str(v),str(cats[0])) for c,cats in zip(CATEGORICAL_FEATURES,encoder.categories_) for v in cats[1:]}
    coeffs=[]
    for i in np.argsort(-np.abs(coef))[:3]:
        n=str(names[i]); v=float(coef[i])
        if n.startswith('num__'):
            unit=v/scales[NUMERIC_FEATURES.index(n.removeprefix('num__'))]
            meaning=f'{v:+.4f} min per training SD; {unit:+.4f} min per original unit, other transformed features fixed'
        else:
            c,cat,base=cat_lookup[n]; meaning=f'{v:+.4f} min for {c}={cat} versus {base}, other transformed features fixed'
        coeffs.append((n,v,meaning))
    lp=pipeline('Lasso',json.loads(winners['Lasso']['params_json']),counts).fit(train,y)
    zeros=lp.named_steps['preprocess'].get_feature_names_out()[lp.named_steps['model'].coef_==0]
    rf=winner_fits['Random Forest']; model=rf.named_steps['model']; rn=rf.named_steps['preprocess'].get_feature_names_out()
    imp=model.feature_importances_
    perm=permutation_importance(model,rf[:-1].transform(val),val[TARGET],scoring=scoring,n_repeats=5,random_state=SEED,n_jobs=jobs)
    vr2=r2_score(val[TARGET],rf.predict(val))
    def metrics(rs): return [(r['model'],r['params_json'],r['cv_rmse_mean'],r['cv_rmse_std'],r['val_rmse']) for r in rs]
    headers=['Model','Parameters','CV RMSE mean','CV RMSE SD','Validation RMSE']
    lines=[MARK.strip(),'','Five shuffled folds (seed 42) on non-imputed training data; preprocessing is fitted inside each fold. Every validation RMSE comes from the same fixed 80/20 ETA validation split (seed 42). CV and validation overlap and are not independent test estimates.','',f'Training rows: {len(train)}; fixed fit: {len(fit)}; validation: {len(val)}. Training SHA-256: `{fingerprint}`.','','Select the best CV configuration per family except XGBoost, whose round count is selected by early stopping. Select the final family by lowest fixed validation RMSE among the seven family winners (excluding baseline). XGBoost CV is descriptive and conditional on the chosen round count. No held-out test rows were loaded.','',*table(headers,metrics(winners.values())),'',f'Locked selection: **{chosen["model"]}** (`{chosen["run_id"]}`), `{chosen["params_json"]}`, validation RMSE {chosen["val_rmse"]:.6f} min.','',
           '## 4. Linear and KNN regression','',f'Full training design rank with intercept: {rank}/{x.shape[1]+1}.','',*table(['Largest coefficient','Coefficient','Interpretation (conditional, not causal)'],coeffs),'','Baseline categories: '+', '.join(f'{k}={v}' for k,v in bases.items())+'.','',*table(headers,metrics(r for r in rows if r['model']=='KNN')),'',
           '## 5. Regularisation','','Eight logarithmically spaced alpha values from 0.0001 to 100; ElasticNet uses three L1 ratios.','',*table(headers,metrics(r for r in rows if r['model'] in ('Ridge','Lasso','ElasticNet'))),'',f'Lasso chosen parameters: `{winners["Lasso"]["params_json"]}`; exact zero coefficients: {len(zeros)}.','Zeroed features: '+(', '.join(map(str,zeros)) if len(zeros) else 'none')+'.','L1 has a corner at zero, allowing exact zeros; Ridge L2 is smooth and generally shrinks rather than eliminates coefficients. A zeroed dummy implies no difference from its reference category, conditional on other features.','',
           '## 6. Tree ensembles','',f'Random Forest OOB R-squared: {model.oob_score_:.6f}; fixed validation R-squared: {vr2:.6f}. OOB uses each tree’s out-of-bag rows; validation is outside the fixed fit partition.','',*table(['Impurity feature','Importance'],[(rn[i],imp[i]) for i in np.argsort(-imp)[:5]]),'',*table(['Permutation feature (encoded)','Mean RMSE increase','SD'],[(rn[i],perm.importances_mean[i],perm.importances_std[i]) for i in np.argsort(-perm.importances_mean)[:5]]),'','Impurity can favor features with many split points; permutation importance measures validation performance loss and may be diluted by correlated features.','',f'XGBoost early stopping: cap 800, patience 25, best iteration {iteration} (zero-based), retained rounds {iteration+1}. No early stopping in CV.','',
           '## 7. Experiment tracking','',f'{len(rows)} configurations logged, including all 20 random forest samples and all grid configurations. The reported fold SD uses population standard deviation. All test metrics remain blank until final reporting.','']
    assert len(rows)==78 and all(r['test_rmse'] is None for r in rows)
    report=REPORT.read_text(encoding='utf-8').split(MARK)[0].rstrip()
    report=report.replace('This is an incremental report. Baseline RMSE, model comparisons, experiment\nresults, segment errors and model verification will be added after training.\nNo test-set metrics have been calculated for this milestone.', 'The training-only comparisons are recorded below. Held-out test results and the final saved pipeline are added during final evaluation.')
    LOG.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows,columns=COLUMNS).to_csv(LOG,index=False,lineterminator='\n')
    REPORT.write_text(report+'\n\n'+'\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Linear rank: {rank}/{x.shape[1]+1}; Lasso zeros: {len(zeros)}; XGB best iteration: {iteration}',flush=True)
    print(f'RF OOB R2: {model.oob_score_:.6f}; validation R2: {vr2:.6f}',flush=True)
    print('Experiment rows:',len(rows),flush=True)
    print('Selected configuration:',chosen['run_id'],chosen['model'],chosen['params_json'],flush=True)
    print('Selected validation RMSE:',chosen['val_rmse'],flush=True)
    print('Saved:',LOG,REPORT,flush=True)
    print('TRAINING COMPLETE. No test data loaded or used.',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs',type=int,default=2)
    args=ap.parse_args()
    if args.jobs<1: ap.error('--jobs must be positive')
    with threadpool_limits(limits=1):
        training(args.jobs)
