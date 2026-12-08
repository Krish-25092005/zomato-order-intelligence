# Project Verification Log

## 5 December 2026 — Part A

- Raw orders: 12400
- Cleaned orders: 11960
- Training rows: 9568
- Testing rows: 2392
- Overlapping order IDs: 0
- Missing values after imputation: 0
- Unmatched restaurant records: 0
- Unmatched customer records: 0
- NumPy percentage difference: 3.5527136788e-15
- NumPy matrix difference: 1.06581410364e-13
- Statistical audit: PASSED
- Commit: 0ceaaa6

## 6 December 2026 — Part B Stage 1

### Feature verification

- Raw serving inputs: 11
- Engineered features: 20
- Linear transformed features: 32
- Design matrix rank including intercept: 33/33
- Feature leakage checks: PASSED
- Dependency compatibility: PASSED
- Commit: 6935568

### Model training

- Regression algorithms: 7
- Experiment configurations: 78
- Randomized search configurations: 20
- Cross-validation folds: 5
- Selected experiment: ETA-042
- Selected model: ElasticNet
- Fixed validation RMSE: 4.783241
- Test isolation check: PASSED
- Commit: aa1b00e

### Final evaluation

- Baseline test RMSE: 14.749624
- Final test RMSE: 4.920069
- Final test MAE: 3.536703
- Final test R2: 0.888721
- Test RMSE reduction: 66.642752%
- Required reduction: 30%
- Acceptance criterion: PASSED
- Model size: 3504 bytes
- Reloaded prediction difference: 0

### Training dataset SHA-256

00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d

### ETA model SHA-256

7a9a36500e013de6cec6aab100b4a26117632e98d6d375f6fbaa6a069d8f6e28

Final evaluation values recorded from the generated report.
Fresh-clone reproduction remains pending.


## 7 December 2026 — Part B Stage 2

### Environment verification

- Imbalanced-learn: 0.14.1
- SHAP: 0.50.0
- Numba: 0.68.1
- llvmlite: 0.50.0
- Dependency compatibility: PASSED

### Classification and cross-validation

- Training rows: 9568
- Training cancellations: 626
- Test rows: 2392
- Test cancellations: 157
- Classification approaches: 5
- Stratified CV folds: 5
- Total CV fits: 25
- OOF predictions: 9568
- Missing OOF probabilities: 0
- Selected model: Weighted XGBoost
- Mean CV PR-AUC: 0.276948
- PR-AUC fold SD: 0.028192
- Near-tie with Logistic Regression: True
- Test isolation during model selection: PASSED
- Commit: 398fbff

### Leakage and decision tree diagnostics

- Leaky Logistic Regression ROC-AUC: 0.997977
- Clean Logistic Regression ROC-AUC: 0.806677
- Manual precision, recall and F1 assertions: PASSED
- Unpruned tree training AP: 1.000000
- Unpruned tree test AP: 0.077300
- Pruned tree training AP: 0.213571
- Pruned tree test AP: 0.210186
- Manual root Gini: 0.122291609574
- Root Gini assertions: PASSED

### Threshold optimization

- Threshold configurations: 91
- Selected threshold: 0.61
- Threshold selection source: Training OOF predictions
- False negative cost: INR 120
- False positive cost: INR 15
- Default OOF cost per 1000: 5944.816054
- Optimized OOF cost per 1000: 5606.187291
- Default test cost per 1000: 5543.478261
- Optimized test cost per 1000: 5524.665552
- Test cost savings per 1000: 18.812709
- Threshold JSON verification: PASSED

### Final test evaluation

- Test PR-AUC: 0.334710
- Test ROC-AUC: 0.797350
- Precision: 0.220472
- Recall: 0.535032
- F1-score: 0.312268
- True negatives: 1938
- False positives: 297
- False negatives: 73
- True positives: 84

### SHAP verification

- Highest risk order: 107570
- Median risk order: 102824
- Lowest risk order: 104266
- Highest risk additivity error: 1.574e-06
- Median risk additivity error: 2.087e-07
- Lowest risk additivity error: 7.148e-07
- Required tolerance: 1e-4
- All three SHAP additivity assertions: PASSED
- Commit: 1910e84

### Saved classifier verification

- Model: models/cancel_pipeline.joblib
- Threshold: models/cancel_threshold.json
- Model size: 35950 bytes
- Maximum permitted size: 25 MB
- Reported reloaded prediction difference: 0

### Training dataset SHA-256

00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d

### Cancellation model SHA-256

c9e2eac9b85205f44e1f9d4d05d3029f2034b4db6a14e62644e601e3cbb785f0

Fresh-clone reproduction remains pending.

## 8 December 2026 — Part B Stage 3

### Environment verification

- PyTorch: 2.10.0+cpu
- Training device: CPU
- Tensor operation test: PASSED
- Dependency compatibility: PASSED

### Neural architecture verification

- Input features: 38
- Hidden layers: 64 and 32
- Manual parameter count: 4801
- PyTorch parameter count: 4801
- Parameter count assertion: PASSED
- He initialization: Implemented
- BatchNorm before ReLU: Implemented

### Training verification

- Training rows: 9568
- Neural fitting rows: 7654
- Neural validation rows: 1914
- Fitting positive samples: 501
- Validation positive samples: 125
- Positive class weight: 14.27744511
- Batch size: 256
- Initial learning rate: 0.001
- Best epoch: 6
- Best validation PR-AUC: 0.27872962
- Early stopping epoch: 14
- Early stopping patience: 8
- Test isolation during training: PASSED

### Threshold optimization

- Threshold configurations: 91
- Selected neural threshold: 0.69
- Default validation cost per 1000: 5783.699060
- Optimized validation cost per 1000: 5235.109718
- Threshold selection source: Training validation data

### Checkpoint verification

- Model: models/cancel_mlp.pt
- Checkpoint size: 25845 bytes
- Maximum reloaded logit difference: 0
- Reload assertion: PASSED
- Commit: 9f39806

### Checkpoint SHA-256

b5ef4ac7ce7f29d5dd531881b2c1142156c1edd2d10f42e27a20e6f5537c2bef

### Final held-out comparison

- Test orders: 2392
- XGBoost test PR-AUC: 0.334710
- Neural test PR-AUC: Approximately 0.2645
- Neural precision: 0.245552
- Neural recall: 0.439490
- Neural F1-score: 0.315068
- Neural true negatives: 2023
- Neural false positives: 212
- Neural false negatives: 88
- Neural true positives: 69
- XGBoost cost per 1000: INR 5524.665552
- Neural cost per 1000: INR 5744.147157
- Final comparison execution: PASSED
- Recommended serving model: Weighted XGBoost

No retraining or threshold tuning was performed
during final test evaluation.

Part B implementation completed.
Fresh-clone reproduction remains pending.