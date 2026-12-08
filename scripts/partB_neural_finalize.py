"""Part B Stage 3 task 21: reporting-only comparison of two locked classifiers.
Run from the repository root after partB_neural.py. Neither model is refitted.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from scripts.partB_neural import (CancelMLP, dense_features, logits, probabilities,
                                  threshold_sweep, sha, seed_everything, table,
                                  TRAIN, TREE, TREE_THRESHOLD, CHECKPOINT,
                                  SELECTION, SWEEP, REPORT, SEED)

TEST = Path('data/test.csv')
TREE_SWEEP = Path('experiments/cancel_threshold_sweep.csv')
FINAL_HEADING = '## 21. Final held-out comparison and recommendation'


def evaluate(y, p, threshold):
    p = np.asarray(p, dtype=float)
    assert p.shape == y.shape and np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    assert tn + fp + fn + tp == len(y)
    cost = 120 * fn + 15 * fp
    return dict(threshold=threshold, ap=float(average_precision_score(y, p)),
                roc_auc=float(roc_auc_score(y, p)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                tn=tn, fp=fp, fn=fn, tp=tp, total_cost=cost,
                cost_per_1000=1000 * cost / len(y))


def recommendation(tree, mlp):
    # A reporting recommendation, not a search or a modification of the saved models.
    # Prefer the challenger only if it improves cost and does not sacrifice AP;
    # otherwise keep the simpler-to-explain existing Stage 2 service.
    name = 'MLP for a future deployment trial' if (
        mlp['total_cost'] < tree['total_cost'] and mlp['ap'] >= tree['ap']
    ) else 'Weighted XGBoost for serving'
    text = (f"Recommend {name}. On the same synthetic test set, XGBoost versus MLP "
            f"achieves AP {tree['ap']:.4f} versus {mlp['ap']:.4f}, precision "
            f"{tree['precision']:.4f} versus {mlp['precision']:.4f}, recall "
            f"{tree['recall']:.4f} versus {mlp['recall']:.4f}, and INR "
            f"{tree['cost_per_1000']:.2f} versus {mlp['cost_per_1000']:.2f} per 1,000 orders. "
            "The challenger must lower operating cost without reducing AP to justify replacing "
            "the existing model under this reporting rule. XGBoost already has verified SHAP "
            "explanations; the MLP is less directly interpretable. Both weighted scores may be "
            "uncalibrated. This comparison informs a recommendation, not hyperparameter tuning; "
            "confirm it on fresh real-world data before a change. Part E retains the required "
            "Stage 2 pipeline and its saved threshold.")
    assert len(text.split()) <= 150
    return text


def main():
    seed_everything()
    meta = json.loads(SELECTION.read_text(encoding='utf-8'))
    tree_meta = json.loads(TREE_THRESHOLD.read_text(encoding='utf-8'))
    fingerprint = sha(TRAIN)
    assert meta['data_version'] == tree_meta['data_version'] == fingerprint
    assert meta['stage2_model_sha256'] == sha(TREE)
    assert meta['checkpoint_sha256'] == sha(CHECKPOINT)
    assert meta['seed'] == SEED
    assert meta['threshold_source'] == 'stratified_training_validation'
    assert tree_meta['source'] == 'training_oof' and tree_meta['model'] == 'Weighted XGBoost'
    for config in (meta, tree_meta):
        assert config['false_negative_cost'] == 120 and config['false_positive_cost'] == 15
        assert 0.05 <= config['threshold'] <= 0.95
        assert config['comparison'] == 'probability >= threshold'
    assert meta['reload_max_abs_logit_difference'] <= 1e-6
    assert CHECKPOINT.stat().st_size < 25_000_000

    # Verify the stored threshold rules without using test data.
    for path, config in ((SWEEP, meta), (TREE_SWEEP, tree_meta)):
        sweep = pd.read_csv(path)
        assert len(sweep) == 91 and sweep.threshold.is_unique
        np.testing.assert_allclose(np.sort(sweep.threshold), np.arange(5, 96)/100,
                                   rtol=0, atol=1e-12)
        best = sweep.sort_values(['cost_per_1000', 'threshold']).iloc[0]
        assert abs(float(best.threshold) - config['threshold']) <= 1e-12

    tree = joblib.load(TREE)  # only the locally generated trusted artifact
    model = CancelMLP(int(meta['input_dim']))
    model.load_state_dict(torch.load(CHECKPOINT, map_location='cpu', weights_only=True))
    model.eval()
    assert sum(p.numel() for p in model.parameters()) == meta['parameter_count']
    train = pd.read_csv(TRAIN)
    y_train = train.cancelled.to_numpy(dtype=int)
    assert len(train) == 9568 and train.order_id.is_unique
    assert set(train.cancelled) == {0, 1}
    fit_idx, val_idx = train_test_split(np.arange(len(train)), test_size=0.2,
                                       random_state=SEED, stratify=y_train)
    assert len(fit_idx) == meta['fit_rows'] and len(val_idx) == meta['validation_rows']
    x_val = dense_features(tree, train.iloc[val_idx])
    assert x_val.shape[1] == meta['input_dim']
    p_val = probabilities(logits(model, x_val))
    ap_val = float(average_precision_score(y_train[val_idx], p_val))
    np.testing.assert_allclose(ap_val, meta['best_validation_ap'], rtol=0, atol=1e-6)
    _, t_val, c_val = threshold_sweep(y_train[val_idx], p_val)
    assert abs(t_val - meta['threshold']) <= 1e-12
    np.testing.assert_allclose(c_val, meta['validation_cost_per_1000'], rtol=0, atol=1e-6)
    print(f'Artifact hashes, checkpoint, and training-only thresholds verified. Validation AP={ap_val:.8f}')
    print(f'Locked thresholds: XGBoost={tree_meta["threshold"]:.2f}; MLP={meta["threshold"]:.2f}')
    print('All choices locked. Opening test.csv for reporting only.')

    test = pd.read_csv(TEST)
    assert len(test) == 2392 and test.order_id.is_unique
    assert set(test.cancelled) == {0, 1}
    assert not set(train.order_id).intersection(test.order_id)
    y = test.cancelled.to_numpy(dtype=int)
    x_test = dense_features(tree, test)
    assert x_test.shape == (len(test), meta['input_dim'])
    p_tree = tree.predict_proba(test)[:, 1]
    p_mlp = probabilities(logits(model, x_test))
    a = evaluate(y, p_tree, float(tree_meta['threshold']))
    b = evaluate(y, p_mlp, float(meta['threshold']))
    metrics = [('Threshold', 'threshold'), ('Test PR-AUC (AP)', 'ap'),
               ('Test ROC-AUC', 'roc_auc'), ('Precision', 'precision'),
               ('Recall', 'recall'), ('F1', 'f1'), ('TN', 'tn'), ('FP', 'fp'),
               ('FN', 'fn'), ('TP', 'tp'), ('Total cost (INR)', 'total_cost'),
               ('Cost per 1000 orders (INR)', 'cost_per_1000')]
    def fmt(v):
        return str(v) if isinstance(v, int) else f'{v:.6f}'
    comparison = table(['Metric', 'Weighted XGBoost', 'Neural MLP'],
                       [(label, fmt(a[key]), fmt(b[key])) for label, key in metrics])
    advice = recommendation(a, b)
    section = '\n'.join([FINAL_HEADING, '',
        f'Both models evaluated on the same {len(test)} independent test orders '
        f'({int(y.sum())} cancellations). No overlapping train/test order IDs. '
        'The saved XGBoost OOF threshold and the saved MLP validation threshold were '
        'verified before reading the test file; no weights, epochs or thresholds were changed.', '',
        f'Fresh checkpoint load reproduced validation AP {ap_val:.8f} and the minimum-cost '
        'validation threshold. Artifact hashes matched. The MLP reuses exactly the Stage 2 '
        'fitted transformations, so its small checkpoint is not a standalone raw-order pipeline.', '',
        comparison, '',
        f'No-skill test AP: {float(y.mean()):.6f}. MLP minus XGBoost test cost per 1000: '
        f'INR {b["cost_per_1000"]-a["cost_per_1000"]:+.6f}. Cost = (120 FN + 15 FP) × 1000/N.', '',
        '### Deployment recommendation (maximum 150 words)', '', advice, '',
        'Reproduce from repository root with PYTHONPATH set to the root: '
        '`python scripts/partB_neural.py` then `python scripts/partB_neural_finalize.py`. '
        'The second command alone reuses the existing checkpoint and metadata.', ''])
    # Idempotent reporting: preserve training sections and replace only the final section.
    prior = REPORT.read_text(encoding='utf-8').split(FINAL_HEADING, 1)[0].rstrip()
    prior = prior.replace('## 21. Training-only threshold selection (test comparison pending)',
                          '## 21. Training-only threshold selection')
    prior = prior.replace('Test evaluation is still pending.',
                          'The reporting-only test comparison follows below.')
    REPORT.write_text(prior + '\n\n' + section, encoding='utf-8')
    assert sha(TREE) == meta['stage2_model_sha256'] and sha(CHECKPOINT) == meta['checkpoint_sha256']
    print(f'\nTest rows: {len(test)}; cancellations: {int(y.sum())}\n')
    print(comparison)
    print('\n' + advice)
    print(f'\nSaved: {REPORT}')
    print('NEURAL FINAL COMPARISON COMPLETE. No retraining or threshold tuning performed.')


if __name__ == '__main__':
    main()
