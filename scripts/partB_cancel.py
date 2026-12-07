"""Part B Stage 2: training-only cancellation model comparison (tasks 9–12).
Run from repository root. Later reporting uses the locked selection and OOF scores.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.features import RAW_INPUTS, make_feature_step, make_preprocessor, make_pipeline

SEED = 42
TRAIN = Path('data/train.csv')
REPORT = Path('reports/partB_cancel_risk.md')
CV_PATH = Path('experiments/cancel_cv.csv')
OOF_PATH = Path('experiments/cancel_oof.csv')
MODELS = ('Logistic Regression', 'Weighted Logistic Regression',
          'SMOTE Logistic Regression', 'Weighted Random Forest', 'Weighted XGBoost')
METRICS = ('precision', 'recall', 'f1', 'pr_auc', 'roc_auc')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_training():
    train = pd.read_csv(TRAIN)
    y = train['cancelled'].to_numpy(dtype=int)
    assert len(train) == 9568 and set(y) == {0, 1}
    assert train.order_id.is_unique
    counts = train.restaurant_id.value_counts().to_dict()
    return train, y, counts


def classifier(name, counts, y_fit):
    """Construct an unfitted pipeline; class ratios use only the fit labels."""
    if name == MODELS[0]:
        return make_pipeline(LogisticRegression(random_state=SEED), counts, True)
    if name == MODELS[1]:
        return make_pipeline(LogisticRegression(class_weight='balanced', random_state=SEED), counts, True)
    if name == MODELS[2]:
        return ImbPipeline([
            ('features', make_feature_step(counts)),
            ('preprocess', make_preprocessor(drop_first=True)),
            ('smote', SMOTE(random_state=SEED)),
            ('model', LogisticRegression(random_state=SEED)),
        ])
    if name == MODELS[3]:
        model = RandomForestClassifier(n_estimators=150, max_depth=8,
                                      min_samples_leaf=10, class_weight='balanced',
                                      random_state=SEED, n_jobs=2)
        return make_pipeline(model, counts, False)
    if name == MODELS[4]:
        ratio = float(np.sum(y_fit == 0) / np.sum(y_fit == 1))
        model = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                              subsample=0.9, colsample_bytree=0.9,
                              scale_pos_weight=ratio, objective='binary:logistic',
                              eval_metric='logloss', tree_method='hist',
                              random_state=SEED, n_jobs=2)
        return make_pipeline(model, counts, False)
    raise ValueError(f'Unknown classifier: {name}')


def score(y, p):
    pred = (p >= 0.5).astype(int)
    return dict(precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                pr_auc=average_precision_score(y, p),
                roc_auc=roc_auc_score(y, p))


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(map(str, headers)) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def compare():
    train, y, counts = load_training()
    x = train[RAW_INPUTS]
    fingerprint = sha(TRAIN)
    n0, n1 = np.bincount(y)
    print(f'Training rows: {len(y)}; completed: {n0}; cancelled: {n1}', flush=True)
    print(f'Training positive rate / no-skill AP: {y.mean():.6f}', flush=True)
    print(f'Training never-cancelled accuracy: {1-y.mean():.6f}', flush=True)
    print('Training SHA-256:', fingerprint, flush=True)
    print('Training-only comparison; test.csv is not loaded.', flush=True)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(x, y))
    result_rows, all_oof = [], {}
    for name in MODELS:
        print('\n' + name, flush=True)
        oof = np.full(len(y), np.nan)
        seen = np.zeros(len(y), dtype=int)
        fold_scores = []
        for i, (fit_idx, val_idx) in enumerate(folds, 1):
            model = classifier(name, counts, y[fit_idx])
            with threadpool_limits(limits=2):
                model.fit(x.iloc[fit_idx], y[fit_idx])
                p = model.predict_proba(x.iloc[val_idx])[:, 1]
            assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
            oof[val_idx] = p
            seen[val_idx] += 1
            metrics = score(y[val_idx], p)
            fold_scores.append(metrics)
            print(f'  fold {i}/5: AP={metrics["pr_auc"]:.6f}; ROC-AUC={metrics["roc_auc"]:.6f}', flush=True)
        assert np.all(seen == 1) and np.isfinite(oof).all()
        row = {'model': name, 'data_version': fingerprint}
        row.update({key: float(np.mean([f[key] for f in fold_scores])) for key in METRICS})
        row['pr_auc_std'] = float(np.std([f['pr_auc'] for f in fold_scores], ddof=0))
        result_rows.append(row)
        all_oof[name] = oof
    results = pd.DataFrame(result_rows).sort_values('pr_auc', ascending=False, kind='stable').reset_index(drop=True)
    winner, runner = results.iloc[0], results.iloc[1]
    gap = float(winner.pr_auc - runner.pr_auc)
    near = gap < float(winner.pr_auc_std)
    results['selected'] = results.model.eq(winner.model)
    CV_PATH.parent.mkdir(exist_ok=True)
    results.to_csv(CV_PATH, index=False, lineterminator='\n')
    pd.DataFrame({'order_id': train.order_id, 'cancelled': y,
                  'probability': all_oof[winner.model], 'model': winner.model,
                  'data_version': fingerprint}).to_csv(OOF_PATH, index=False, lineterminator='\n')
    cols = ['model', *METRICS, 'pr_auc_std']
    lines = ['# Part B — Stage 2: Cancellation-risk classifier', '',
             '## 9. Framing and imbalance (training diagnostics)', '',
             'Positive class: cancelled=1. Flag risky orders for proactive confirmation.',
             f'Training completed: {n0}; cancelled: {n1}; total: {len(y)}.',
             f'Training never-cancelled accuracy: {1-y.mean():.6f}; no-skill AP: {y.mean():.6f}.',
             'Accuracy can look high even when every cancellation is missed. ROC-AUC can mask poor positive-class precision when negatives dominate, so average precision (PR-AUC convention here) better describes rare-event retrieval.',
             'Test counts and reporting-only baselines will be added after training-only choices are locked.', '',
             '## 10. Leakage register', '',
             table(['Column','Decision','Reason'], [
                 ('order_id / customer_id','Exclude','Identifiers'),
                 ('restaurant_id','Transform','Training frequency and fixed restaurant catalog'),
                 ('order_ts','Transform','Hour, peak flag and cyclical encoding'),
                 ('cancelled','Exclude','Target'),
                 ('refund_issued','Exclude','Post-outcome refund, unknown at order time'),
                 ('delivery_time_min','Exclude','Realized delivery duration, unknown at order time'),
                 ('prep_time_min','Keep under assumption','Kitchen estimate available at prediction snapshot; exclude and retrain if realized time'),
                 ('rider_load','Keep under assumption','Current workload snapshot, not future workload'),
                 ('is_value_outlier','Exclude','Redundant precomputed flag'),
                 ('city / items / order_value_inr / distance_km / weather / payment_mode / promo_used','Keep','Order-time inputs'),
             ]), '',
             'The deliberately leaky test ROC-AUC is a reporting-only diagnostic, to be added after choices are locked.', '',
             '## 11–12. Five-approach training-only comparison', '',
             'Same stratified five folds with shuffle=True and random_state=42. Feature transformation is first; preprocessing is fitted in each fold. Restaurant frequencies use the full training set, as permitted. Logistic models drop the first category; tree models keep all one-hot columns.',
             'SMOTE is inside imblearn.pipeline.Pipeline, after preprocessing and before Logistic Regression. It resamples only fit folds. Interpolated one-hot values are a limitation of standard SMOTE; they are not real orders.',
             'Weighted logistic and forest use balanced class weights. XGBoost uses the fit-fold negative-to-positive ratio. All decisions use training only; no test file is read.', '',
             table(['Model','Precision','Recall','F1','Mean PR-AUC (AP)','ROC-AUC','AP fold SD'],
                   [[r.model]+[f'{getattr(r,c):.6f}' for c in cols[1:]] for r in results.itertuples()]), '',
             f'Locked model: **{winner.model}**; mean AP {winner.pr_auc:.6f}. Runner-up: {runner.model}; AP gap {gap:.6f}; winner fold SD {winner.pr_auc_std:.6f}.',
             ('Near-tie: the gap is smaller than one winner fold SD; choose by mean AP as specified.' if near else 'The gap is not smaller than one winner fold SD; choose by mean AP as specified.'),
             'Fold SD uses ddof=0. This near-tie heuristic is not a formal significance test.',
             f'Training SHA-256: `{fingerprint}`.',
             f'OOF predictions for {len(y)} training orders saved to `{OOF_PATH.as_posix()}` for threshold tuning.',
             'Model configurations are defined in scripts/partB_cancel.py. Test metrics, tree diagnostics, threshold, SHAP and saved model are pending.', '']
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text('\n'.join(lines), encoding='utf-8')
    print('\n' + results[cols].to_string(index=False), flush=True)
    print(f'Selected: {winner.model}; mean AP={winner.pr_auc:.6f}; near tie={near}', flush=True)
    print(f'OOF coverage: {len(y)}/{len(y)}; no missing probabilities.', flush=True)
    print(f'Saved: {CV_PATH}, {OOF_PATH}, {REPORT}', flush=True)
    print('TRAINING-ONLY COMPARISON COMPLETE. No test data loaded.', flush=True)


if __name__ == '__main__':
    compare()
