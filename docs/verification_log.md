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
