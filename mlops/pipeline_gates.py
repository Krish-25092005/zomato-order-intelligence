"""Release checks of locked Part B artifacts. No fitting or test tuning."""
import argparse
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error
from src.features import RAW_INPUTS, NUMERIC_FEATURES, CATEGORICAL_FEATURES, build_features
from mlops.reporting import REPORT, LOG, update

EXPECTED = {'eta': 32, 'cancel': 38}

def data_gate(train, pipes, minimum):
    reasons = []
    def check(ok, description):
        reasons.append((bool(ok), description))
    y = train.cancelled
    check(y.notna().all() and set(y.unique()) == {0,1}, 'Target contains both binary classes and no missing values')
    share = float(y.value_counts(normalize=True).min())
    check(share >= minimum, f'Minority share {share:.6f} >= {minimum:.6f}')
    constant = [c for c in RAW_INPUTS if train[c].nunique(dropna=True) <= 1]
    check(not constant, f'No constant raw inputs; constant columns: {constant}')
    check(len(RAW_INPUTS)==11, f'Raw feature count {len(RAW_INPUTS)} / 11')
    for name,p in pipes.items():
        step=p.steps[0][1]
        check(step.func is build_features and bool(step.kw_args.get('freq_counts')), f'{name}: embedded shared build_features and fitted frequency counts')
        feat=step.transform(train[RAW_INPUTS]); pre=p.named_steps['preprocess']; x=np.asarray(pre.transform(feat))
        check(list(feat.columns)==NUMERIC_FEATURES+CATEGORICAL_FEATURES and feat.shape[1]==20, f'{name}: engineered count {feat.shape[1]} / 20')
        check(x.shape[1]==EXPECTED[name], f'{name}: transformed count {x.shape[1]} / {EXPECTED[name]}')
        check(np.isfinite(x).all(), f'{name}: no missing or non-finite values after fitted preprocessing')
        names=pre.get_feature_names_out()
        constants=list(names[np.ptp(x,axis=0)==0])
        check(not constants, f'{name}: constant transformed columns: {constants}')
    return reasons

def model_gate(train,test,eta,prob):
    baseline=root_mean_squared_error(test.delivery_time_min,np.full(len(test),train.delivery_time_min.mean()))
    finite_eta=np.isfinite(eta).all(); finite_prob=np.isfinite(prob).all()
    rmse=root_mean_squared_error(test.delivery_time_min,eta) if finite_eta else float('inf')
    reduction=1-rmse/baseline
    ap=average_precision_score(test.cancelled,prob) if finite_prob else float('nan')
    rate=float(test.cancelled.mean())
    return [(bool(finite_eta and reduction>=.30),f'ETA baseline RMSE={baseline:.9f}; model RMSE={rmse:.9f}; reduction={reduction:.6%} (required >=30%)'),(bool(finite_prob and ap>=2*rate),f'Cancellation AP (PR-AUC)={ap:.9f}; positive rate={rate:.9f}; required >= {2*rate:.9f}'),(bool(finite_prob and ((prob>=0)&(prob<=1)).all()),'All cancellation probabilities finite and in [0,1]')]

def output_gate(eta,prob,threshold):
    flags=(prob>=threshold).astype(int)
    return [(bool(np.isfinite(eta).all() and (eta>0).all()), f'ETA predictions finite and positive; minimum={eta.min():.9f}'),(bool(np.isfinite(prob).all() and set(np.unique(flags))<={0,1}),f'Cancellation labels binary at saved threshold {threshold}; flagged={flags.sum()}/{len(flags)}')]

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--fail-demo',action='store_true'); parser.add_argument('--min-minority',type=float,default=.05); args=parser.parse_args()
    if not 0<=args.min_minority<=.5: parser.error('--min-minority must be between 0 and 0.5')
    train=pd.read_csv('data/train.csv'); test=pd.read_csv('data/test.csv')
    pipes={k:joblib.load(f'models/{n}_pipeline.joblib') for k,n in [('eta','eta'),('cancel','cancel')]}
    cfg=json.loads(Path('models/cancel_threshold.json').read_text(encoding='utf-8')); threshold=float(cfg['threshold']); assert cfg['source']=='training_oof' and 0<=threshold<=1
    candidate=train.copy()
    if args.fail_demo: candidate['items']=1
    eta=pipes['eta'].predict(test[RAW_INPUTS]); prob=pipes['cancel'].predict_proba(test[RAW_INPUTS])[:,1]
    gates={'Data quality':data_gate(candidate,pipes,args.min_minority),'Model performance':model_gate(train,test,eta,prob),'Output quality':output_gate(eta,prob,threshold)}
    lines=['DELIBERATE FAILURE DEMO: items set to 1 in an in-memory training copy.' if args.fail_demo else 'NORMAL RELEASE CHECK: original training and held-out test files.']
    all_pass=True
    for name,checks in gates.items():
        passed=all(ok for ok,_ in checks); all_pass &= passed
        lines.append(f'{name} gate: {"PASS" if passed else "FAIL"}')
        lines.extend(f'  {"PASS" if ok else "FAIL"}: {reason}' for ok,reason in checks)
    code=0 if all_pass else 1
    lines.append(f'RELEASE {"PASS" if all_pass else "FAIL"}; exit status={code}')
    print('\n'.join(lines))
    title='Deliberately failing release' if args.fail_demo else 'Normal release'
    note='The minority-share threshold is configurable because naturally rare events may have a valid prevalence below 5%; relaxing it requires documented domain justification and sufficient positive examples. The demo changes only a copy; model and output gates still use the locked original datasets.'
    body=f'### {title}\n\n```text\n'+ '\n'.join(lines)+'\n```\n\n'+note
    key='E3-fail' if args.fail_demo else 'E3-pass'
    update(REPORT,key,body); update(LOG,key,body)
    return code

if __name__=='__main__': sys.exit(main())
