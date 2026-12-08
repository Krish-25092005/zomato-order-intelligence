# Part B — Stage 3: Neural-network challenger

## 17. Architecture and parameter count

PyTorch 2.10.0+cpu, CPU, seed 42. Input width 38; Linear(38,64) → BatchNorm1d(64) → ReLU → Linear(64,32) → BatchNorm1d(32) → ReLU → Linear(32,1). Output is one raw logit, with no normalization or activation. Every linear layer uses He (Kaiming normal) initialization and zero bias.

| Layer | Formula | Parameters |
| --- | --- | --- |
| Linear 1 | 38 × 64 + 64 | 2496 |
| BatchNorm 1 | 2 × 64 | 128 |
| Linear 2 | 64 × 32 + 32 | 2080 |
| BatchNorm 2 | 2 × 32 | 64 |
| Output | 32 × 1 + 1 | 33 |
| Total formula |  | 4801 |
| Total code | sum(p.numel() for p in model.parameters()) | 4801 |

Parameter-count assertion PASSED. BatchNorm running statistics are buffers, not trainable parameters.

## 18. Loss and optimizer

BCEWithLogitsLoss with positive weight 14.27744511 = 7153/501, computed only on neural fit labels. Adam, initial learning rate 0.001. Sigmoid is used only to convert evaluation logits to scores; weighted scores need not be calibrated.

## 19. Training and validation protocol

Part A train.csv contains 9568 rows. Stratified 80/20 split (random_state=42): 7654 fit, 1914 validation. Fit class counts: 7153 negative, 501 positive; validation counts: [1789, 125].
Exact fitted Stage 2 feature transformer and column transformer reused without refitting, as required. They were fitted on all Part A training inputs, including the neural validation inputs (unsupervised preprocessing); thus internal validation is not fully isolated for preprocessing. No validation labels were used to fit neural weights or preprocessing. The independent Part A test set remains untouched.
Dense float32 arrays; shuffled training DataLoader (batch 256, workers 0). Each batch: zero_grad → forward → loss → backward → optimizer.step. Evaluation uses model.eval() and torch.no_grad(), keeping BatchNorm running statistics fixed.

## 20. Scheduler, early stopping and checkpoint verification

CosineAnnealingLR (T_max=60, eta_min=1e-5). LR used and next LR are read from optimizer.param_groups[0]["lr"]. Validation AP is average precision. Stop after 8 epochs without strict improvement, capped at 60; best AP checkpoint restored.

| Epoch | Weighted training loss | Validation AP | LR used | Next LR | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.28353351 | 0.22363866 | 0.0010000000 | 0.0009993216 | best |
| 2 | 1.13805735 | 0.25078879 | 0.0009993216 | 0.0009972883 | best |
| 3 | 1.08192697 | 0.26241750 | 0.0009972883 | 0.0009939057 | best |
| 4 | 1.04821181 | 0.26731415 | 0.0009939057 | 0.0009891831 | best |
| 5 | 1.01665902 | 0.27440727 | 0.0009891831 | 0.0009831333 | best |
| 6 | 0.99365024 | 0.27872962 | 0.0009831333 | 0.0009757730 | best |
| 7 | 0.97560875 | 0.27544431 | 0.0009757730 | 0.0009671223 | no improvement 1/8 |
| 8 | 0.95362942 | 0.27588665 | 0.0009671223 | 0.0009572050 | no improvement 2/8 |
| 9 | 0.93433195 | 0.27260213 | 0.0009572050 | 0.0009460482 | no improvement 3/8 |
| 10 | 0.92230130 | 0.27473715 | 0.0009460482 | 0.0009336826 | no improvement 4/8 |
| 11 | 0.91402152 | 0.26884594 | 0.0009336826 | 0.0009201419 | no improvement 5/8 |
| 12 | 0.89402330 | 0.26463172 | 0.0009201419 | 0.0009054634 | no improvement 6/8 |
| 13 | 0.87882699 | 0.26763249 | 0.0009054634 | 0.0008896873 | no improvement 7/8 |
| 14 | 0.86182339 | 0.26051514 | 0.0008896873 | 0.0008728567 | early stop |

Best epoch: 6; best validation AP: 0.27872962; epochs run: 14; stop reason: early stopping (8 epochs without improvement).
Checkpoint `models/cancel_mlp.pt` saved as state_dict only; size 25845 bytes; SHA-256 `b5ef4ac7ce7f29d5dd531881b2c1142156c1edd2d10f42e27a20e6f5537c2bef`. Fresh model reload matched all 1914 validation logits: max absolute difference 0.000e+00, tolerance 1e-6, assertion PASSED.
Training data SHA-256: `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`. Frozen Stage 2 pipeline SHA-256: `c9e2eac9b85205f44e1f9d4d05d3029f2034b4db6a14e62644e601e3cbb785f0`.

## 21. Training-only threshold selection

Sweep 91 thresholds 0.05–0.95 on best-checkpoint validation scores only, using cost (120 FN + 15 FP) × 1000/N. Equal minima choose the lowest threshold. Locked threshold: 0.69; validation cost per 1000: INR 5235.109718; default 0.50 cost: INR 5783.699060. This validation set also selected the epoch, so the cost is a development estimate. The reporting-only test comparison follows below.
Selection metadata: `experiments/neural_selection.json`; full sweep: `experiments/neural_threshold_sweep.csv`. Never load untrusted model files.

## 21. Final held-out comparison and recommendation

Both models evaluated on the same 2392 independent test orders (157 cancellations). No overlapping train/test order IDs. The saved XGBoost OOF threshold and the saved MLP validation threshold were verified before reading the test file; no weights, epochs or thresholds were changed.

Fresh checkpoint load reproduced validation AP 0.27872962 and the minimum-cost validation threshold. Artifact hashes matched. The MLP reuses exactly the Stage 2 fitted transformations, so its small checkpoint is not a standalone raw-order pipeline.

| Metric | Weighted XGBoost | Neural MLP |
| --- | --- | --- |
| Threshold | 0.610000 | 0.690000 |
| Test PR-AUC (AP) | 0.334710 | 0.264465 |
| Test ROC-AUC | 0.797350 | 0.789259 |
| Precision | 0.220472 | 0.245552 |
| Recall | 0.535032 | 0.439490 |
| F1 | 0.312268 | 0.315068 |
| TN | 1938 | 2023 |
| FP | 297 | 212 |
| FN | 73 | 88 |
| TP | 84 | 69 |
| Total cost (INR) | 13215 | 13740 |
| Cost per 1000 orders (INR) | 5524.665552 | 5744.147157 |

No-skill test AP: 0.065635. MLP minus XGBoost test cost per 1000: INR +219.481605. Cost = (120 FN + 15 FP) × 1000/N.

### Deployment recommendation (maximum 150 words)

Recommend Weighted XGBoost for serving. On the same synthetic test set, XGBoost versus MLP achieves AP 0.3347 versus 0.2645, precision 0.2205 versus 0.2456, recall 0.5350 versus 0.4395, and INR 5524.67 versus 5744.15 per 1,000 orders. The challenger must lower operating cost without reducing AP to justify replacing the existing model under this reporting rule. XGBoost already has verified SHAP explanations; the MLP is less directly interpretable. Both weighted scores may be uncalibrated. This comparison informs a recommendation, not hyperparameter tuning; confirm it on fresh real-world data before a change. Part E retains the required Stage 2 pipeline and its saved threshold.

Reproduce from repository root with PYTHONPATH set to the root: `python scripts/partB_neural.py` then `python scripts/partB_neural_finalize.py`. The second command alone reuses the existing checkpoint and metadata.
