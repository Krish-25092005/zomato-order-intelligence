"""Tasks 9–16: locked threshold, reporting-only diagnostics, SHAP and final artefact.
Run after scripts/partB_cancel.py, from the repository root.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline as sklearn_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from threadpoolctl import threadpool_limits

from scripts.partB_cancel import (CV_PATH, MODELS, OOF_PATH, REPORT, SEED, TRAIN,
                                  classifier, load_training, sha, table)
from src.features import RAW_INPUTS, build_features, make_pipeline

TEST = Path('data/test.csv')
SWEEP = Path('experiments/cancel_threshold_sweep.csv')
THRESHOLD = Path('models/cancel_threshold.json')
MODEL = Path('models/cancel_pipeline.joblib')
MARK = '\n## Reporting-only diagnostics for Tasks 9–11'
FN_COST, FP_COST = 120, 15


def evaluate(y, p, threshold):
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision = precision_score(y, pred, zero_division=0)
    recall = recall_score(y, pred, zero_division=0)
    f1 = f1_score(y, pred, zero_division=0)
    manual_p = tp / (tp + fp) if tp + fp else 0.0
    manual_r = tp / (tp + fn) if tp + fn else 0.0
    manual_f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    np.testing.assert_allclose([precision, recall, f1], [manual_p, manual_r, manual_f], rtol=0, atol=1e-12)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, precision=float(precision),
                recall=float(recall), f1=float(f1), total_cost=FN_COST*fn+FP_COST*fp,
                cost_per_1000=(FN_COST*fn+FP_COST*fp)*1000/len(y))


def locked_threshold(train, y):
    fingerprint = sha(TRAIN)
    cv = pd.read_csv(CV_PATH)
    assert len(cv) == 5 and cv.model.is_unique and set(cv.model) == set(MODELS)
    assert cv.data_version.eq(fingerprint).all() and cv.selected.sum() == 1
    name = cv.loc[cv.selected, 'model'].iloc[0]
    assert name == cv.loc[cv.pr_auc.idxmax(), 'model']
    oof = pd.read_csv(OOF_PATH)
    assert len(oof) == len(train) and oof.order_id.is_unique
    assert set(oof.order_id) == set(train.order_id)
    assert oof.data_version.eq(fingerprint).all() and oof.model.eq(name).all()
    oof = oof.set_index('order_id').loc[train.order_id]
    np.testing.assert_array_equal(oof.cancelled.to_numpy(), y)
    p = oof.probability.to_numpy()
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    sweep = pd.DataFrame([dict(threshold=i/100, **evaluate(y, p, i/100)) for i in range(5, 96)])
    assert len(sweep) == 91
    # Use integer total cost to avoid floating-point ties; lower threshold wins ties.
    best = sweep.sort_values(['total_cost', 'threshold']).iloc[0]
    threshold = float(best.threshold)
    baseline = sweep.loc[sweep.threshold.eq(.5)].iloc[0]
    SWEEP.parent.mkdir(exist_ok=True)
    sweep.to_csv(SWEEP, index=False, lineterminator='\n')
    THRESHOLD.parent.mkdir(exist_ok=True)
    record = dict(model=name, threshold=threshold, source='training_oof',
                  data_version=fingerprint, false_negative_cost=FN_COST,
                  false_positive_cost=FP_COST, oof_cost_per_1000=float(best.cost_per_1000),
                  oof_cost_at_0_5=float(baseline.cost_per_1000),
                  tie_break='lowest threshold among equal minimum costs',
                  comparison='probability >= threshold')
    THRESHOLD.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print(f'Locked selection: {name}; threshold={threshold:.2f}; 91 OOF thresholds', flush=True)
    print(f'OOF cost per 1000: threshold 0.50={baseline.cost_per_1000:.6f}; chosen={best.cost_per_1000:.6f}', flush=True)
    return name, threshold, best, baseline, fingerprint


def diagnostic_rows(label, metrics):
    return [label] + [metrics[k] for k in ('tn','fp','fn','tp')] + [f'{metrics[k]:.6f}' for k in ('precision','recall','f1','cost_per_1000')]


HEADERS = ['Model / threshold','TN','FP','FN','TP','Precision','Recall','F1','Cost INR / 1000']


def transformed(pipe, x):
    return pipe.named_steps['preprocess'].transform(pipe.named_steps['features'].transform(x))


def describe_feature(name, val):
    if name.startswith('cat__'):
        return name.removeprefix('cat__').replace('_', ' ') + (' (present)' if val > .5 else ' (absent)')
    return name.removeprefix('num__').replace('_', ' ')


def run():
    train, y, counts = load_training()
    x = train[RAW_INPUTS]
    name, threshold, best, baseline, fingerprint = locked_threshold(train, y)
    # Lock all model configurations and fit every model BEFORE opening test.csv.
    final = classifier(name, counts, y).fit(x, y)
    logistic = {n: classifier(n, counts, y).fit(x, y) for n in MODELS[:2]}
    trees = {
        'Unpruned': make_pipeline(DecisionTreeClassifier(criterion='gini', random_state=SEED), counts, False).fit(x, y),
        'Pruned': make_pipeline(DecisionTreeClassifier(criterion='gini', max_depth=4, min_samples_leaf=30, random_state=SEED), counts, False).fit(x, y),
    }
    xgb = final if name == MODELS[4] else classifier(MODELS[4], counts, y).fit(x, y)
    # Deliberately leaky diagnostic: append two forbidden outcomes to the same
    # train-fitted clean logistic preprocessing. Never save or serve this model.
    forbidden = ['refund_issued', 'delivery_time_min']
    leaky_pre = sklearn_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    leak_train = leaky_pre.fit_transform(train[forbidden])
    lr = logistic[MODELS[0]]
    leaky = LogisticRegression(random_state=SEED).fit(np.column_stack([transformed(lr, x), leak_train]), y)
    tree_rows, rules = [], ''
    manual_gini = 1 - np.sum((np.bincount(y, minlength=2)/len(y))**2)
    for label, pipe in trees.items():
        t = pipe.named_steps['model']
        np.testing.assert_allclose(t.tree_.impurity[0], manual_gini, rtol=0, atol=1e-9)
        print(f'{label} root Gini: manual={manual_gini:.12f}; library={t.tree_.impurity[0]:.12f}; assertion PASSED', flush=True)
        if label == 'Pruned':
            assert t.get_depth() <= 4
            rules = export_text(t, feature_names=list(pipe.named_steps['preprocess'].get_feature_names_out()), max_depth=4)
    print('All configurations and threshold locked; opening held-out data for reporting only.', flush=True)

    test = pd.read_csv(TEST)
    assert len(test) == 2392 and test.order_id.is_unique and not set(test.order_id).intersection(train.order_id)
    z = test[RAW_INPUTS]
    yt = test.cancelled.to_numpy(dtype=int)
    assert set(yt) == {0,1}
    n0, n1 = np.bincount(yt)
    print(f'Test rows: {len(test)}; completed={n0}; cancelled={n1}; never-cancelled accuracy={n0/len(test):.6f}; no-skill AP={n1/len(test):.6f}', flush=True)
    p_leak = leaky.predict_proba(np.column_stack([transformed(lr, z), leaky_pre.transform(test[forbidden])]))[:,1]
    leak_auc = roc_auc_score(yt, p_leak)
    clean_auc = roc_auc_score(yt, lr.predict_proba(z)[:,1])
    print(f'Leakage ROC-AUC: {leak_auc:.6f}; clean logistic ROC-AUC: {clean_auc:.6f}', flush=True)
    logistic_rows, sample_rows = [], []
    for label, pipe in logistic.items():
        p = pipe.predict_proba(z)[:,1]
        m = evaluate(yt, p, .5)
        logistic_rows.append(diagnostic_rows(label, m))
        pred = pipe.predict(z)
        for idx in range(5):
            sample_rows.append([label, int(test.order_id.iloc[idx]), int(yt[idx]), f'{p[idx]:.8f}', int(pred[idx])])
        print(f'{label}: TN={m["tn"]}, FP={m["fp"]}, FN={m["fn"]}, TP={m["tp"]}; precision={m["precision"]:.6f}, recall={m["recall"]:.6f}, F1={m["f1"]:.6f}; manual metrics PASSED', flush=True)
    for label, pipe in trees.items():
        ap_train = average_precision_score(y, pipe.predict_proba(x)[:,1])
        ap_test = average_precision_score(yt, pipe.predict_proba(z)[:,1])
        t = pipe.named_steps['model']
        tree_rows.append([label, t.get_depth(), t.get_n_leaves(), ap_train, ap_test, ap_train-ap_test])
        print(f'{label} tree: train AP={ap_train:.6f}; test AP={ap_test:.6f}; gap={ap_train-ap_test:.6f}', flush=True)
    gap_change = tree_rows[0][-1] - tree_rows[1][-1]

    p = final.predict_proba(z)[:,1]
    test_default = evaluate(yt, p, .5)
    test_chosen = evaluate(yt, p, threshold)
    final_ap = average_precision_score(yt,p)
    final_roc = roc_auc_score(yt,p)
    print(f'Final test AP={final_ap:.6f}; ROC-AUC={final_roc:.6f}', flush=True)
    for t,m in [(.5,test_default),(threshold,test_chosen)]:
        print(f'Test threshold={t:.2f}: TN={m["tn"]}, FP={m["fp"]}, FN={m["fn"]}, TP={m["tp"]}; precision={m["precision"]:.6f}; recall={m["recall"]:.6f}; F1={m["f1"]:.6f}; cost/1000={m["cost_per_1000"]:.6f}', flush=True)

    # SHAP uses raw log-odds, not probabilities. Global importance on training rows.
    xp = transformed(xgb, x)
    zp = transformed(xgb, z)
    names = np.asarray(xgb.named_steps['preprocess'].get_feature_names_out())
    booster = xgb.named_steps['model']
    explainer = shap.TreeExplainer(booster, model_output='raw')
    global_values = np.asarray(explainer.shap_values(xp, check_additivity=False))
    assert global_values.shape == xp.shape
    importance = np.abs(global_values).mean(axis=0)
    top = np.argsort(-importance, kind='stable')[:5]
    global_rows = [[names[j], f'{importance[j]:.8f}'] for j in top]
    print('SHAP global top five:', global_rows, flush=True)
    risk = xgb.predict_proba(z)[:,1]
    ordered = np.lexsort((test.order_id.to_numpy(), risk))
    median_idx = ordered[np.argmin(np.abs(risk[ordered]-np.median(risk)))]
    indices = np.array([ordered[-1], median_idx, ordered[0]])
    local = np.asarray(explainer.shap_values(zp[indices], check_additivity=False))
    base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    margins = np.asarray(booster.predict(zp[indices], output_margin=True), dtype=float)
    reconstructed = base + local.astype(float).sum(axis=1)
    np.testing.assert_allclose(reconstructed, margins, rtol=0, atol=1e-4)
    local_rows, sentences = [], []
    for i, (label, idx) in enumerate(zip(['Highest','Near median','Lowest'], indices)):
        best3 = np.argsort(-np.abs(local[i]), kind='stable')[:3]
        contributions = [f'{names[j]}: {local[i,j]:+.8f}' for j in best3]
        error = abs(reconstructed[i]-margins[i])
        oid = int(test.order_id.iloc[idx])
        local_rows.append([label, oid, f'{risk[idx]:.8f}', f'{base:.8f}', *contributions,
                           f'{local[i].sum(dtype=float):+.8f}', f'{reconstructed[i]:.8f}', f'{margins[i]:.8f}', f'{error:.3e}'])
        j = best3[0]
        factor = describe_feature(str(names[j]), zp[idx,j])
        action = ('flag for confirmation' if risk[idx] >= threshold else 'continue normally under the current threshold') if name == MODELS[4] else 'review as an explanation of the XGBoost candidate only'
        direction = 'raises' if local[i,j]>0 else 'lowers'
        sentences.append(f'{label} risk order {oid}: {factor} {direction} its estimated cancellation risk most strongly among the model features, so {action}; this is an association, not proof of cause.')
        print(f'SHAP {label}: order={oid}; risk={risk[idx]:.6f}; base={base:.6f}; margin={margins[i]:.6f}; error={error:.3e}; additivity PASSED', flush=True)

    # Save the locked full-data refit, not any diagnostic or leaky model.
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL, compress=3)
    size = MODEL.stat().st_size
    assert size < 25_000_000
    restored = joblib.load(MODEL)  # Only the trusted file just written above.
    assert restored.steps[0][1].func is build_features
    assert restored.steps[0][1].kw_args['freq_counts'] == counts
    reloaded = restored.predict_proba(z.iloc[:5])[:,1]
    np.testing.assert_allclose(reloaded, p[:5], rtol=0, atol=1e-9)
    diff = np.max(np.abs(reloaded-p[:5]))
    model_hash = sha(MODEL)
    print(f'Model size: {size} bytes; SHA-256: {model_hash}; reload max difference={diff:.3e}', flush=True)
    print('Five reloaded probabilities:', reloaded, flush=True)

    original = REPORT.read_text(encoding='utf-8').split(MARK,1)[0].rstrip()
    original = original.replace('Test counts and reporting-only baselines will be added after training-only choices are locked.', 'Test counts and reporting-only baselines appear below, after training-only choices were locked.').replace('The deliberately leaky test ROC-AUC is a reporting-only diagnostic, to be added after choices are locked.', 'The deliberately leaky test ROC-AUC is a reporting-only diagnostic, shown below.').replace('Test metrics, tree diagnostics, threshold, SHAP and saved model are pending.', 'Test reporting, tree diagnostics, threshold, SHAP and saved model follow.')
    lines = [MARK.strip(), '', f'Test completed: {n0}; cancelled: {n1}; total: {len(test)}. Never-cancelled test accuracy: {n0/len(test):.6f}; no-skill test AP: {n1/len(test):.6f}.', '',
             f'Deliberately leaky Logistic Regression test ROC-AUC: {leak_auc:.6f}; clean Logistic Regression test ROC-AUC: {clean_auc:.6f}. Actual delivery duration and refund outcome are not available at order time. The leaky fit is diagnostic only; neither feature enters the saved pipeline.', '',
             'Default and weighted Logistic Regression, threshold 0.5. Confusion matrix order is [[TN, FP], [FN, TP]]. Hand-computed precision, recall and F1 agree with library metrics to 1e-12 (assertions passed).', '', table(HEADERS,logistic_rows), '',
             table(['Model','Order ID','Actual class','P(cancelled)','Predicted class'],sample_rows), '',
             '## 13. Interpretable decision tree and pruning', '', 'Both trees use Gini and identical train-fitted tree preprocessing. Pruned settings were fixed before test reporting: max_depth=4, min_samples_leaf=30; the unpruned tree has no depth limit.', '',
             table(['Tree','Depth','Leaves','Train AP','Test AP','Train minus test AP'],[[*r[:3],*[f'{v:.6f}' for v in r[3:]]] for r in tree_rows]), '',
             f'Train–test AP gap changed from {tree_rows[0][-1]:.6f} to {tree_rows[1][-1]:.6f} (gap reduction {gap_change:.6f}).',
             f'Root Gini by hand: 1 - (n0/n)^2 - (n1/n)^2 = {manual_gini:.12f}. Both library root impurities match to 1e-9; assertions passed.', '',
             'Pruned tree rules (numeric splits are in scaled units; one-hot features are 0/1):', '', '```text', rules.rstrip(), '```', '',
             '## 14. Threshold tuning by business cost', '', 'Cost = (120 FN + 15 FP) * 1000 / N in INR per 1,000 orders. All 91 thresholds 0.05–0.95 were swept on training OOF predictions only. Lowest threshold wins equal minimum costs. Flag if probability >= threshold.', '',
             f'Chosen threshold: {threshold:.2f}. OOF cost at 0.50: {baseline.cost_per_1000:.6f}; at chosen threshold: {best.cost_per_1000:.6f}. Full sweep: `{SWEEP.as_posix()}`. Threshold saved to `{THRESHOLD.as_posix()}` before test reporting.', '',
             f'Final model: {name}, refitted on all {len(y)} training rows. Test AP: {final_ap:.6f}; ROC-AUC: {final_roc:.6f}. Weighted classifier scores are not guaranteed calibrated probabilities.', '',
             table(HEADERS,[diagnostic_rows('Default 0.50',test_default),diagnostic_rows(f'Chosen {threshold:.2f}',test_chosen)]), '',
             f'Test cost change (default minus chosen): INR {test_default["cost_per_1000"]-test_chosen["cost_per_1000"]:.6f} per 1,000. This is reporting only, not grounds to change the locked threshold.', '',
             '## 15. SHAP explanations', '', 'TreeExplainer on full-training weighted XGBoost. Global ranking uses mean absolute SHAP on all training orders. Contributions are in raw log-odds units, not probability units.', '', table(['Encoded feature','Mean absolute SHAP'],global_rows), '',
             table(['Risk rank','Order ID','P(cancelled)','Base margin','Contribution 1','Contribution 2','Contribution 3','Sum of ALL contributions','Base + sum','Raw model margin','Absolute error'],local_rows), '',
             'All three additivity assertions passed with absolute tolerance 1e-4 against XGBoost predict(output_margin=True). The sum uses every feature, not just the three displayed.', '', *sentences, '',
             '## 16. Saved classifier and verification', '', f'Pipeline: `{MODEL.as_posix()}`; size {size} bytes (limit 25 MB); SHA-256 `{model_hash}`. First step is the shared FunctionTransformer with training restaurant counts. Training data SHA-256 `{fingerprint}`.', '',
             table(['Order ID','Original probability','Reloaded probability'],[[int(test.order_id.iloc[i]),f'{p[i]:.10f}',f'{reloaded[i]:.10f}'] for i in range(5)]), '',
             f'Reload max absolute difference: {diff:.3e}; assertion passed (1e-9). Never load an untrusted joblib file. The model depends on the committed restaurant catalog and shared features module. Synthetic data results do not establish real-world accuracy.', '',
             'Reproduce from repo root with PYTHONPATH set to the root: `python scripts/partB_cancel.py` then `python scripts/partB_cancel_diagnostics.py`.', '']
    REPORT.write_text(original+'\n\n'+'\n'.join(lines), encoding='utf-8')
    print(f'Saved: {SWEEP}, {THRESHOLD}, {MODEL}, {REPORT}', flush=True)
    print('CANCELLATION DIAGNOSTICS COMPLETE. All assertions passed.', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
