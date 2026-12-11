"""Part E6: evaluate locked models, audit original schemas and document oversight."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (mean_absolute_error, root_mean_squared_error, r2_score,
                             average_precision_score, roc_auc_score, confusion_matrix)
from src.features import RAW_INPUTS
from mlops.reporting import REPORT, LOG, update, table

DATA=Path('data'); DOCS=Path('docs'); EXP=Path('experiments')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fmt(x): return 'N/A' if not np.isfinite(x) else f'{x:.6f}'
def div(a,b): return a/b if b else float('nan')
def rate(a): return float(np.mean(a))
def scores(y,p,t):
    f=p>=t
    tn,fp,fn,tp=map(int,confusion_matrix(y,f,labels=[0,1]).ravel())
    return dict(n=len(y),positives=int(y.sum()),selection=rate(f),tpr=div(tp,tp+fn),fpr=div(fp,fp+tn),precision=div(tp,tp+fp),tn=tn,fp=fp,fn=fn,tp=tp,ap=average_precision_score(y,p) if y.sum() else np.nan,roc=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan)

def privacy():
    # Classification assumes the same schema is used with real people, not that these synthetic IDs identify real people.
    direct={'order_id','customer_id','user_id','ticket_id'}
    quasi={'restaurant_id','order_ts','city','items','order_value_inr','distance_km','prep_time_min','rider_load','payment_mode','promo_used','delivery_time_min','cancelled','refund_issued','monthly_orders','avg_order_value_inr','promo_share','late_night_share','rating','category'}
    safe={'weather','cuisine','avg_prep_min','price_tier','doc_id','expected_doc_id'}
    expected=['orders.csv','restaurants.csv','customers.csv','interactions.csv','tickets.csv','anomaly_truth.csv','help_center.json','golden_set.json']
    rows=[]
    for name in expected:
        if name.endswith('.csv'): fields=list(pd.read_csv(DATA/name,nrows=0).columns)
        else:
            records=json.loads((DATA/name).read_text(encoding='utf-8')); fields=sorted(set().union(*(r.keys() for r in records)))
        for c in fields:
            if c in direct: cls,why='Direct identifier','Unique person, order or case linkage key; treat as identifying even when it is an indirect real-world identity link.'
            elif name=='tickets.csv' and c=='text': cls,why='Direct identifier','Unstructured customer text may contain names, contacts or account details in real data; conservative classification.'
            elif name=='golden_set.json' and c=='question': cls,why='Non-identifying','Fixed synthetic evaluation question; live user questions would be treated as potentially identifying free text.'
            elif name=='help_center.json' and c=='text': cls,why='Non-identifying','Static generic policy text, not customer records.'
            elif name=='restaurants.csv' and c=='rating': cls,why='Non-identifying','Aggregate restaurant rating, not an individual rating.'
            elif c in quasi: cls,why='Quasi-identifier','Could link or narrow individual records when combined with other information; includes sensitive order outcomes.'
            elif c in safe: cls,why='Non-identifying','Context, catalog attribute or public policy key; linkage risk can increase in combination.'
            else: raise ValueError(f'Unclassified field: {name}.{c}')
            rows.append((name,c,cls,why))
    assert len(rows)==38, f'Unexpected field count {len(rows)}; inspect original schema'
    return rows

def main():
    train=pd.read_csv(DATA/'train.csv'); test=pd.read_csv(DATA/'test.csv'); y=test.cancelled.to_numpy(int)
    assert len(train)==9568 and len(test)==2392 and set(np.unique(y))=={0,1}
    cfg=json.loads(Path('models/cancel_threshold.json').read_text(encoding='utf-8')); t=float(cfg['threshold']); assert cfg['source']=='training_oof'
    fingerprint=sha(DATA/'train.csv'); assert cfg['data_version']==fingerprint
    eta_path=Path('models/eta_pipeline.joblib'); cancel_path=Path('models/cancel_pipeline.joblib')
    eta_pipe=joblib.load(eta_path); cancel_pipe=joblib.load(cancel_path)
    pred=eta_pipe.predict(test[RAW_INPUTS]); prob=cancel_pipe.predict_proba(test[RAW_INPUTS])[:,1]
    assert np.isfinite(pred).all() and (pred>0).all() and np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
    actual=test.delivery_time_min.to_numpy(); overall=scores(y,prob,t)
    city_rows=[]; detailed=[]; eta_rows=[]
    for city in sorted(test.city.unique()):
        m=test.city.eq(city).to_numpy(); s=scores(y[m],prob[m],t); detailed.append(s)
        city_rows.append([city,s['n'],s['positives'],*(fmt(s[k]) for k in ['selection','tpr','fpr','precision']),s['tp'],s['fp'],s['fn'],s['tn']])
        eta_rows.append([city,int(m.sum()),fmt(root_mean_squared_error(actual[m],pred[m])),fmt(mean_absolute_error(actual[m],pred[m])),fmt(r2_score(actual[m],pred[m]))])
    assert len(city_rows)==5 and sum(s['n'] for s in detailed)==len(test)
    assert all(np.isfinite(s[k]) for s in detailed for k in ['selection','tpr','fpr','precision'])
    selections=[s['selection'] for s in detailed]; tprs=[s['tpr'] for s in detailed]
    dp=max(selections)-min(selections); eo=max(tprs)-min(tprs); ratio=div(min(selections),max(selections)); flagged=ratio<.8
    fairness=table(['City','Orders','Actual positives','Selection rate','TPR','FPR','Precision','TP','FP','FN','TN'],city_rows)
    fair_summary=f'Demographic parity difference (max minus min selection rate): {dp:.6f}. Equal-opportunity difference (max minus min TPR): {eo:.6f}. Selection ratio (min/max): {ratio:.6f}; {"FLAGGED below 0.80" if flagged else "not flagged by 0.80 criterion"}.'
    fair_note=f'City positive counts range from {min(s["positives"] for s in detailed)} to {max(s["positives"] for s in detailed)}. These are small synthetic subgroups; rates can change substantially with a few orders. A ratio above 0.80 would not prove fairness, and a ratio below it is a review signal, not proof of discrimination. City is a geographic proxy, not a measured protected attribute. Mitigation: validate reweighting underrepresented city/class combinations on new labeled data; it may reduce disparities but worsen overall AP, calibration or intervention cost. Do not choose new thresholds using this test set.'
    # Use historical training-only OOF scores and sweep for policy; never tune on test.
    oof=pd.read_csv(EXP/'cancel_oof.csv'); sweep=pd.read_csv(EXP/'cancel_threshold_sweep.csv'); assert oof.order_id.is_unique and len(oof)==len(train) and oof.data_version.eq(fingerprint).all() and oof.model.eq(cfg['model']).all()
    oof=oof.set_index('order_id').loc[train.order_id]; np.testing.assert_array_equal(oof.cancelled,train.cancelled)
    op=oof.probability.to_numpy(); oy=oof.cancelled.to_numpy(int); assert np.isfinite(op).all() and ((op>=0)&(op<=1)).all()
    lo=.50 if t>.50 else round(t-.05,2); assert lo<t
    lowrow=sweep.loc[np.isclose(sweep.threshold,lo)]; highrow=sweep.loc[np.isclose(sweep.threshold,t)]; assert len(lowrow)==len(highrow)==1
    assert np.isclose(highrow.iloc[0].cost_per_1000,cfg['oof_cost_per_1000'])
    fn_cost=float(cfg['false_negative_cost']); fp_cost=float(cfg['false_positive_cost']); n=len(op)
    bands=[(f'< {lo:.2f}',op<lo,'No action'),(f'{lo:.2f} to < {t:.2f}',(op>=lo)&(op<t),'Proactive confirmation message'),(f'>= {t:.2f}',op>=t,'Human support call')]
    band_rows=[]
    for label,m,action in bands:
        n_b=int(m.sum()); pos=int(oy[m].sum()); neg=n_b-pos
        # Each potential cost is conditional on the binary action; no intervention effectiveness inferred.
        band_rows.append([label,action,n_b,pos,neg,f'{1000*n_b/n:.3f}',f'{fn_cost*pos*1000/n:.2f}',f'{fp_cost*neg*1000/n:.2f}'])
    assert sum(r[2] for r in band_rows)==n
    oversight=table(['OOF score band','Proposed action','Orders','Actual positives','Actual negatives','Orders per 1000','If unflagged: FN cost INR/1000','If flagged: FP cost INR/1000'],band_rows)
    cost_note=f'The upper boundary {t:.2f} is the locked minimum-cost training OOF threshold; the lower boundary {lo:.2f} is a comparison point from the same sweep, used to define a tentative low-friction review band. Binary proxy costs per 1,000 at {lo:.2f} and {t:.2f}: INR {lowrow.iloc[0].cost_per_1000:.6f} and INR {highrow.iloc[0].cost_per_1000:.6f}. Costs are based on INR {fn_cost:g} per false negative and INR {fp_cost:g} per false positive, not on actual messages or calls. The middle band trades extra contact workload against potentially missed cancellations. If treated as flagged, its FP proxy applies; if unflagged, its FN proxy applies. Actual message/call staffing costs and prevented cancellations are unknown. Volumes are descriptive OOF estimates, not guaranteed future counts; validate intervention effectiveness and opt-outs before deployment. No automatic cancellation, payment denial or punishment based on risk score.'
    priv=privacy(); priv_table=table(['File','Field/key','Classification','Reason'],priv)
    privacy_note='Pseudonymisation replaces identifiers with tokens but allows re-linkage using additional information. Anonymisation irreversibly removes reasonable means of re-identification. All source data are synthetic; classification is conservative for an equivalent real deployment. Prediction logs omit identifiers entirely rather than pseudonymising them: aggregate latency, output and model version suffice, while persistent tokens would enable tracking. Restrict access, set retention limits, and treat timestamps and prediction records as potentially linkable. Do not log request bodies, support text, personal information or secrets.'
    base=root_mean_squared_error(actual,np.full(len(test),train.delivery_time_min.mean())); rmse=root_mean_squared_error(actual,pred)
    eta_over=table(['Orders','RMSE min','MAE min','R2','Mean baseline RMSE','RMSE reduction'],[[len(test),fmt(rmse),fmt(mean_absolute_error(actual,pred)),fmt(r2_score(actual,pred)),fmt(base),fmt(1-rmse/base)]])
    eta_city=table(['City','Orders','RMSE min','MAE min','R2'],eta_rows)
    distance=test.distance_km; drows=[]
    for name,mask in [('Short <=3 km',distance.le(3)),('Medium >3 to 7 km',distance.gt(3)&distance.le(7)),('Long >7 km',distance.gt(7)),('Missing distance',distance.isna())]:
        m=mask.to_numpy(); drows.append([name,int(m.sum()),fmt(root_mean_squared_error(actual[m],pred[m])) if m.any() else 'N/A',fmt(mean_absolute_error(actual[m],pred[m])) if m.any() else 'N/A'])
    cancel_over=table(['Orders','Positives','AP (PR-AUC)','ROC-AUC','Selection rate','Recall','FPR','Precision','TN','FP','FN','TP'],[[overall['n'],overall['positives'],*(fmt(overall[k]) for k in ['ap','roc','selection','tpr','fpr','precision']),*(overall[k] for k in ['tn','fp','fn','tp'])]])
    common=f'Training data: 9,568 synthetic cleaned orders; held-out test: 2,392 orders; generator seed 2026, split seed 42. Training SHA-256: `{fingerprint}`. Raw inputs: {", ".join(RAW_INPUTS)}. Both pipelines embed shared training-frequency features and fitted preprocessing. Prep time and rider load are assumed available as pre-dispatch estimates/snapshots; real availability must be verified. No real customer performance is established.'
    DOCS.mkdir(exist_ok=True)
    (DOCS/'model_card_eta.md').write_text(f'# Model card — ETA regression\n\n## Intended use\nEstimate delivery minutes at order time; use as an advisory estimate, not a guaranteed promise or basis for rider penalties.\n\n## Model and training data\nElasticNet, selected using training validation. Artifact `{eta_path}`; SHA-256 `{sha(eta_path)}`.\n\n{common}\n\n## Held-out overall metrics\n{eta_over}\n\n## City segments\n{eta_city}\n\n## Distance segments\n{table(["Distance segment","Orders","RMSE min","MAE min"],drows)}\n\n## Limitations and ethics\nSynthetic distribution, missing inputs, possible new restaurants, changing weather and unverified feature availability. A point estimate is not a calibrated prediction interval. Monitor errors by region and route; communicate uncertainty, do not penalize riders, and allow human escalation. Revalidate on recent real labeled data before deployment.\n',encoding='utf-8')
    (DOCS/'model_card_cancel_risk.md').write_text(f'# Model card — Cancellation risk\n\n## Intended use\nPrioritize voluntary confirmations and human review; never automatically cancel orders, deny service or penalize customers.\n\n## Model and training data\n{cfg["model"]}; selected by training cross-validation AP, threshold {t:.2f} locked from training OOF costs. Artifact `{cancel_path}`; SHA-256 `{sha(cancel_path)}`.\n\n{common}\n\n## Held-out overall metrics\n{cancel_over}\n\n## City metrics\n{fairness}\n\n{fair_summary}\n\n{fair_note}\n\n## Human oversight\n{oversight}\n\n{cost_note}\n\n## Limitations and ethics\nRare positives; weighted model scores are not calibrated real cancellation probabilities. Associations are not causal. False positives create unnecessary friction and false negatives miss support opportunities. Monitor drift and fairness, minimize data, use opt-outs and appeal routes, and require human review before consequential actions.\n',encoding='utf-8')
    decisions='''# Decision records and risk register

| Context | Decision | Consequence |
| --- | --- | --- |
| Delivery model comparison | Select ElasticNet using training validation | Simple model, low measured error; nonlinear effects may remain. |
| Rare cancellations and asymmetric costs | Weighted XGBoost and training OOF cost threshold | Better prioritization; uncalibrated scores and false positives require oversight. |
| Training-serving skew | Embed shared feature engineering in saved pipelines | Consistent preprocessing; fixed restaurant catalog and availability assumptions require monitoring. |
| Local resource limits | CPU Qwen, MiniLM and Chroma; no paid APIs | Reproducible free path, but local generation and judging are imperfect. |
| Injection defense | Combine keyword and LLM guards with OR | All ten test attacks detected; five of ten benign messages blocked. |
| Logging privacy | Omit identifiers and raw bodies | Less tracking risk; individual incident linkage is limited. |
| Docker command unavailable | Commit Dockerfile and test locally with Uvicorn | Container execution remains unverified. |

## Risk register

| Risk | Impact | Mitigation / owner |
| --- | --- | --- |
| Geographic disparities and small subgroup counts | Unequal customer friction | ML owner: validate group rates on new data and review reweighting. |
| Uncalibrated weighted scores | Misleading risk interpretation | ML owner: calibration assessment on independent labeled data. |
| Guard false positives or missed attacks | Refusals or unsafe responses | Support owner: review errors, independent security tests, escalation. |
| Hallucinations and unreliable judge | Incorrect policy advice | Support owner: human audit, grounded citations and escalation; no automated financial commitments. |
| Drift or unavailable features | Degraded predictions | ML owner: release gates, drift monitoring and data-quality checks. |
| Sensitive or linkable logs | Privacy exposure | Service owner: data minimization, restricted access and retention. |
| Untested container and remote dependencies | Reproduction failure | Engineer: fresh-clone local verification; container build when available. |
'''
    (DOCS/'decisions.md').write_text(decisions,encoding='utf-8')
    body='\n\n'.join(['## E6. Responsible AI','### Fairness on held-out test data',f'Locked threshold: {t:.2f}. Selection rate is flagged/total; TPR is TP/actual positives; FPR is FP/actual negatives; precision is TP/flagged.',fairness,fair_summary,fair_note,'### Privacy classification of original generated data',priv_table,privacy_note,'### Human oversight',oversight,cost_note,'### Model documentation','Model cards: `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`. Decision records and risk register: `docs/decisions.md`.'])
    update(REPORT,'E6',body); update(LOG,'E6', '\n\n'.join(['### Responsible AI verification',fairness,fair_summary,oversight,cost_note,f'Privacy fields classified: {len(priv)} across 8 original generated files. Both model cards and decision records generated.']))
    print(fairness); print(fair_summary); print(fair_note); print(oversight); print(cost_note); print(f'Privacy fields: {len(priv)}; original files: 8'); print('RESPONSIBLE AI COMPLETE. All assertions passed.')

if __name__=='__main__': main()
