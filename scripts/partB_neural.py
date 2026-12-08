"""Part B Stage 3, tasks 17–20: train and lock the neural challenger.
Run from repository root. No held-out test data is read by this script.
"""
import hashlib
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
TRAIN = Path('data/train.csv')
TREE = Path('models/cancel_pipeline.joblib')
TREE_THRESHOLD = Path('models/cancel_threshold.json')
CHECKPOINT = Path('models/cancel_mlp.pt')
SELECTION = Path('experiments/neural_selection.json')
SWEEP = Path('experiments/neural_threshold_sweep.csv')
REPORT = Path('reports/partB_neural_challenger.md')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


class CancelMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def dense_features(pipeline, frame):
    # Reuse exact fitted Stage 2 steps; no fit or fit_transform here.
    features = pipeline.named_steps['features'].transform(frame)
    matrix = pipeline.named_steps['preprocess'].transform(features)
    if hasattr(matrix, 'toarray'):
        matrix = matrix.toarray()
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    assert matrix.ndim == 2 and np.isfinite(matrix).all()
    return matrix


@torch.no_grad()
def logits(model, matrix):
    model.eval()
    batches = DataLoader(torch.from_numpy(matrix), batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=0)
    return torch.cat([model(x) for x in batches]).numpy()


def probabilities(raw_logits):
    return torch.sigmoid(torch.from_numpy(raw_logits)).numpy().astype(float)


def threshold_sweep(y, p):
    rows = []
    for i in range(5, 96):
        t = i / 100
        tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel()
        cost = int(120 * fn + 15 * fp)
        rows.append(dict(threshold=t, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                         total_cost=cost, cost_per_1000=1000 * cost / len(y)))
    sweep = pd.DataFrame(rows)
    best = sweep.sort_values(['total_cost', 'threshold']).iloc[0]
    assert len(sweep) == 91 and sweep.threshold.is_unique
    return sweep, float(best.threshold), float(best.cost_per_1000)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(map(str, headers)) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def train():
    seed_everything()
    fingerprint = sha(TRAIN)
    tree_config = json.loads(TREE_THRESHOLD.read_text(encoding='utf-8'))
    assert tree_config['data_version'] == fingerprint
    assert tree_config['model'] == 'Weighted XGBoost'
    assert tree_config['source'] == 'training_oof'
    tree_hash = sha(TREE)
    tree = joblib.load(TREE)  # trusted artifact from Stage 2 only
    frame = pd.read_csv(TRAIN)
    y = frame.cancelled.to_numpy(dtype=int)
    assert len(y) == 9568 and set(y) == {0, 1} and frame.order_id.is_unique
    assert tree.named_steps['features'].kw_args['freq_counts'] == frame.restaurant_id.value_counts().to_dict()
    x = dense_features(tree, frame)
    d = x.shape[1]
    fit_idx, val_idx = train_test_split(np.arange(len(y)), test_size=0.2,
                                       random_state=SEED, stratify=y)
    assert not np.intersect1d(fit_idx, val_idx).size
    assert len(fit_idx) + len(val_idx) == len(y)
    x_fit, x_val = x[fit_idx], x[val_idx]
    y_fit, y_val = y[fit_idx], y[val_idx]
    n0, n1 = np.bincount(y_fit)
    ratio = float(n0 / n1)
    model = CancelMLP(d)
    linear = [(d * 64 + 64), (64 * 32 + 32), (32 * 1 + 1)]
    bn = [2 * 64, 2 * 32]
    by_formula = sum(linear + bn)
    by_code = sum(p.numel() for p in model.parameters())
    assert by_formula == by_code
    print(f'Torch: {torch.__version__}; device: CPU')
    print(f'Training rows: {len(y)}; fit: {len(fit_idx)}; validation: {len(val_idx)}')
    print(f'Fit class counts: {n0}/{n1}; validation counts: {np.bincount(y_val).tolist()}')
    print(f'Input features: {d}; parameter count formula: {by_formula}; code: {by_code}; PASSED')
    print(f'Positive weight: {ratio:.8f}; training SHA-256: {fingerprint}')
    print('Reusing frozen Stage 2 preprocessing. No test data loaded.')
    dataset = TensorDataset(torch.from_numpy(x_fit), torch.from_numpy(y_fit.astype(np.float32)))
    # The fixed split has a final batch of 230, so BatchNorm never gets a singleton.
    assert len(dataset) % BATCH_SIZE != 1
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(SEED))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS,
                                                          eta_min=0.00001)
    history = []
    best_ap, best_epoch, stale = -1.0, 0, 0
    best_state, best_logits = None, None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        lr = optimizer.param_groups[0]['lr']
        total = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()                # 1. zero gradients
            output = model(batch_x)              # 2. forward
            loss = criterion(output, batch_y)    # 3. loss
            loss.backward()                      # 4. backward
            optimizer.step()                     # 5. update
            total += loss.item() * len(batch_y)
        train_loss = total / len(dataset)
        raw = logits(model, x_val)
        ap = float(average_precision_score(y_val, probabilities(raw)))
        assert np.isfinite(train_loss) and np.isfinite(ap)
        if ap > best_ap:
            best_ap, best_epoch, stale = ap, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_logits = raw.copy()
            status = 'best'
        else:
            stale += 1
            status = 'early stop' if stale >= PATIENCE else f'no improvement {stale}/{PATIENCE}'
        scheduler.step()
        next_lr = optimizer.param_groups[0]['lr']
        history.append((epoch, f'{train_loss:.8f}', f'{ap:.8f}', f'{lr:.10f}', f'{next_lr:.10f}', status))
        print(f'Epoch {epoch:02d}: loss={train_loss:.6f}; val AP={ap:.6f}; lr={lr:.8f}; {status}', flush=True)
        if stale >= PATIENCE:
            break
    reason = 'early stopping (8 epochs without improvement)' if stale >= PATIENCE else '60-epoch cap reached'
    assert best_state is not None and best_logits is not None
    model.load_state_dict(best_state)
    CHECKPOINT.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT)
    reloaded = CancelMLP(d)
    reloaded.load_state_dict(torch.load(CHECKPOINT, map_location='cpu', weights_only=True))
    reloaded_logits = logits(reloaded, x_val)
    np.testing.assert_allclose(best_logits, reloaded_logits, rtol=0, atol=1e-6)
    reload_diff = float(np.max(np.abs(best_logits - reloaded_logits)))
    p_val = probabilities(reloaded_logits)
    sweep, threshold, min_cost = threshold_sweep(y_val, p_val)
    SWEEP.parent.mkdir(exist_ok=True)
    sweep.to_csv(SWEEP, index=False, lineterminator='\n')
    default_cost = float(sweep.loc[sweep.threshold.eq(0.5), 'cost_per_1000'].iloc[0])
    model_hash = sha(CHECKPOINT)
    metadata = dict(seed=SEED, data_version=fingerprint, stage2_model_sha256=tree_hash,
                    checkpoint_sha256=model_hash, input_dim=d, parameter_count=by_code,
                    fit_rows=len(fit_idx), validation_rows=len(val_idx),
                    best_epoch=best_epoch, epochs_run=len(history), best_validation_ap=best_ap,
                    stopping_reason=reason, positive_weight=ratio, threshold=threshold,
                    threshold_source='stratified_training_validation', comparison='probability >= threshold',
                    false_negative_cost=120, false_positive_cost=15,
                    validation_cost_per_1000=min_cost, validation_cost_at_0_5=default_cost,
                    reload_max_abs_logit_difference=reload_diff, torch_version=str(torch.__version__))
    SELECTION.write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    REPORT.parent.mkdir(exist_ok=True)
    lines = ['# Part B — Stage 3: Neural-network challenger', '',
             '## 17. Architecture and parameter count', '',
             f'PyTorch {torch.__version__}, CPU, seed {SEED}. Input width {d}; Linear({d},64) → BatchNorm1d(64) → ReLU → Linear(64,32) → BatchNorm1d(32) → ReLU → Linear(32,1). Output is one raw logit, with no normalization or activation. Every linear layer uses He (Kaiming normal) initialization and zero bias.', '',
             table(['Layer','Formula','Parameters'], [
                 ('Linear 1', f'{d} × 64 + 64', linear[0]), ('BatchNorm 1','2 × 64',bn[0]),
                 ('Linear 2','64 × 32 + 32',linear[1]), ('BatchNorm 2','2 × 32',bn[1]),
                 ('Output','32 × 1 + 1',linear[2]), ('Total formula','',by_formula),
                 ('Total code','sum(p.numel() for p in model.parameters())',by_code)]), '',
             'Parameter-count assertion PASSED. BatchNorm running statistics are buffers, not trainable parameters.', '',
             '## 18. Loss and optimizer', '',
             f'BCEWithLogitsLoss with positive weight {ratio:.8f} = {n0}/{n1}, computed only on neural fit labels. Adam, initial learning rate 0.001. Sigmoid is used only to convert evaluation logits to scores; weighted scores need not be calibrated.', '',
             '## 19. Training and validation protocol', '',
             f'Part A train.csv contains {len(y)} rows. Stratified 80/20 split (random_state=42): {len(fit_idx)} fit, {len(val_idx)} validation. Fit class counts: {n0} negative, {n1} positive; validation counts: {np.bincount(y_val).tolist()}.',
             'Exact fitted Stage 2 feature transformer and column transformer reused without refitting, as required. They were fitted on all Part A training inputs, including the neural validation inputs (unsupervised preprocessing); thus internal validation is not fully isolated for preprocessing. No validation labels were used to fit neural weights or preprocessing. The independent Part A test set remains untouched.',
             'Dense float32 arrays; shuffled training DataLoader (batch 256, workers 0). Each batch: zero_grad → forward → loss → backward → optimizer.step. Evaluation uses model.eval() and torch.no_grad(), keeping BatchNorm running statistics fixed.', '',
             '## 20. Scheduler, early stopping and checkpoint verification', '',
             'CosineAnnealingLR (T_max=60, eta_min=1e-5). LR used and next LR are read from optimizer.param_groups[0]["lr"]. Validation AP is average precision. Stop after 8 epochs without strict improvement, capped at 60; best AP checkpoint restored.', '',
             table(['Epoch','Weighted training loss','Validation AP','LR used','Next LR','Status'], history), '',
             f'Best epoch: {best_epoch}; best validation AP: {best_ap:.8f}; epochs run: {len(history)}; stop reason: {reason}.',
             f'Checkpoint `{CHECKPOINT.as_posix()}` saved as state_dict only; size {CHECKPOINT.stat().st_size} bytes; SHA-256 `{model_hash}`. Fresh model reload matched all {len(val_idx)} validation logits: max absolute difference {reload_diff:.3e}, tolerance 1e-6, assertion PASSED.',
             f'Training data SHA-256: `{fingerprint}`. Frozen Stage 2 pipeline SHA-256: `{tree_hash}`.', '',
             '## 21. Training-only threshold selection (test comparison pending)', '',
             f'Sweep 91 thresholds 0.05–0.95 on best-checkpoint validation scores only, using cost (120 FN + 15 FP) × 1000/N. Equal minima choose the lowest threshold. Locked threshold: {threshold:.2f}; validation cost per 1000: INR {min_cost:.6f}; default 0.50 cost: INR {default_cost:.6f}. This validation set also selected the epoch, so the cost is a development estimate. Test evaluation is still pending.',
             f'Selection metadata: `{SELECTION.as_posix()}`; full sweep: `{SWEEP.as_posix()}`. Never load untrusted model files.', '']
    REPORT.write_text('\n'.join(lines), encoding='utf-8')
    assert sha(TREE) == tree_hash
    print(f'Best epoch: {best_epoch}; best validation AP: {best_ap:.8f}; stop: {reason}')
    print(f'Checkpoint reload max logit difference: {reload_diff:.3e}; PASSED')
    print(f'Locked neural threshold: {threshold:.2f}; validation cost/1000: {min_cost:.6f}; default: {default_cost:.6f}')
    print(f'Checkpoint bytes: {CHECKPOINT.stat().st_size}; SHA-256: {model_hash}')
    print(f'Saved: {CHECKPOINT}, {SELECTION}, {SWEEP}, {REPORT}')
    print('NEURAL TRAINING COMPLETE. No test data loaded.')


if __name__ == '__main__':
    train()
