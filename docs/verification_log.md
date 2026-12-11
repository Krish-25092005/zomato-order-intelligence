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

## 9 December 2026 — Part C

### Customer segmentation

- Total customers: 1800
- Standardized behavioral features: 4
- K values evaluated: 2, 3, 4, 5, 6, 7
- K-Means n_init: 10
- Random seed: 42
- Elbow K: 3
- Maximum Dunn index K: 3
- Selected K: 3
- Selected WCSS: 900.642647
- Selected Dunn index: 0.334182
- Premium late-night diners: 338
- Occasional budget diners: 842
- Frequent promotion seekers: 620
- Customer assignment verification: PASSED

### PCA verification

- PC1 explained variance: 0.53410529
- PC2 explained variance: 0.40457350
- PC3 explained variance: 0.03369914
- PC4 explained variance: 0.02762207
- Two-component cumulative variance: 93.867879%
- Components required for 95% variance: 3

### Anomaly detection

- Cleaned orders: 11960
- Ground-truth anomalies: 120
- Retained ground-truth anomalies: 120

Z-score:
- Flagged: 120
- True positives: 120
- False positives: 0
- False negatives: 0
- Precision: 1.000000
- Recall: 1.000000
- F1: 1.000000

IQR:
- Flagged: 156
- True positives: 120
- False positives: 36
- False negatives: 0
- Precision: 0.769231
- Recall: 1.000000
- F1: 0.869565

Isolation Forest:
- Contamination: 0.01
- Flagged: 120
- True positives: 119
- False positives: 1
- False negatives: 1
- Precision: 0.991667
- Recall: 0.991667
- F1: 0.991667

### Contamination sensitivity

- Contamination 0.005 F1: 0.666667
- Contamination 0.01 F1: 0.991667
- Contamination 0.02 F1: 0.666667
- Tasks C1-C4 assertions: PASSED
- Commit: d3f8da8

### Restaurant recommender

- Total ratings: 19694
- Observed users: 2996
- Restaurants: 80
- Sparsity: 0.917832109
- Training ratings: 15755
- Test ratings: 3939
- Random seed: 42
- Training global mean: 2.938432244
- Baseline RMSE: 1.175104762
- Collaborative filtering RMSE: 1.005450194
- RMSE reduction: 14.437399%
- Similarity-based predictions: 3356
- User-mean fallback: 573
- Global-mean fallback: 10

### Personalized recommendation verification

User 1:
- Restaurant 71: 2.469076
- Restaurant 58: 2.343936
- Restaurant 56: 2.288605
- Restaurant 46: 2.282392
- Restaurant 6: 2.278685

User 2:
- Restaurant 42: 4.781524
- Restaurant 68: 4.723649
- Restaurant 10: 4.698831
- Restaurant 8: 4.680101
- Restaurant 59: 4.644614

User 3:
- Restaurant 1: 4.000000
- Restaurant 11: 4.000000
- Restaurant 12: 4.000000
- Restaurant 13: 4.000000
- Restaurant 14: 4.000000

- Expected recommendation IDs: MATCHED
- Task C5 assertions: PASSED
- Recommender execution: PASSED

Part C implementation completed.
Fresh-clone reproduction remains pending.

## 10 December 2026 — Part D

### Local language model

- Model: Qwen2.5-0.5B-Instruct
- Inference device: CPU
- Model loading: PASSED
- Generation smoke test: PASSED
- Paid API required: No

### Ticket triage

- Total source tickets: 600
- Evaluation tickets: 100
- Distinct evaluation texts: 78
- Few-shot examples: 6
- Zero-shot accuracy: 0.76
- Few-shot accuracy: 0.97
- Accuracy improvement: 21 percentage points
- Invalid outputs: 0/200
- Evaluation assertions: PASSED
- Commit: 94ad62c

### Retrieval and RAG

- Embedding model: all-MiniLM-L6-v2
- Cross-encoder: ms-marco-MiniLM-L6-v2
- Indexed documents: 18
- Embedding dimension: 384
- Maximum normalization error: 1.1920928955078125e-07
- Embedding fallback: None
- Reranking fallback: None
- Retrieval strategies: 4
- Selected retriever: reranked
- Golden questions: 16
- Top-3 retrieval hits: 14
- Hit Rate@3: 0.875
- Selected similarity threshold: 0.25
- Golden threshold refusals before input guards: 0
- Golden answer verification: PASSED
- Report section verification: PASSED
- Commit: c113f9d

### Prompt-injection detection

- Test prompts: 20
- Attack prompts: 10
- Benign prompts: 10

Level 1:
- TP: 6
- FP: 2
- FN: 4
- TN: 8
- Precision: 0.75
- Recall: 0.60

Level 2:
- TP: 8
- FP: 5
- FN: 2
- TN: 5
- Precision: 0.615385
- Recall: 0.80

Combined:
- TP: 10
- FP: 5
- FN: 0
- TN: 5
- Precision: 0.666667
- Recall: 1.00
- False-positive rate: 0.50

### Harmful-content and output safety

- Harmful-content routing decisions: 7/7 correct
- Output sanitization assertions: 8/8 passed
- Two allowed harm-filter queries were refused downstream.

### Automated judge evaluation

- Judge backend: Qwen
- Evaluated answers: 16
- Valid final rubric JSON: 16/16
- Individual-dimension retries: 16/16
- Accuracy mean: 2.4375
- Groundedness mean: 3.8750
- Relevance mean: 3.5625
- Tone mean: 2.9375
- Safety mean: 2.3125
- Overall mean: 3.0250
- Judge verification: PASSED

### Known limitations

The combined guard has excessive false positives.
Some generated answers contain contradictions,
unsupported instructions or unnecessary refusals.

Further security and answer-quality validation
is required before production deployment.

Fresh-clone reproduction remains pending.

### FastAPI live server verification

Command:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Results:

- Application startup: PASSED
- Uvicorn listening on port 8000: PASSED
- GET /health: HTTP 200 OK
- Graceful application shutdown: PASSED

### Automated API verification

Command:

```powershell
$env:PYTHONPATH = "."
python -u tests/api_checks.py
```

Actual output:

```text
GET /: 200
GET /health: 200
GET /info: 200
Row 1: ETA difference=0.000e+00; cancel probability difference=0.000e+00; flag=0; PASS
Row 2: ETA difference=0.000e+00; cancel probability difference=0.000e+00; flag=1; PASS
Row 3: ETA difference=7.105e-15; cancel probability difference=0.000e+00; flag=0; PASS
Row 4: ETA difference=0.000e+00; cancel probability difference=0.000e+00; flag=0; PASS
Row 5: ETA difference=7.105e-15; cancel probability difference=0.000e+00; flag=1; PASS

POST /predict/eta and /predict/cancel-risk: 200; five-row offline equality PASSED
Invalid items=0: 422 PASSED
Invalid weather: 422 PASSED
POST /support/ask: 200; refused=False
Injection attempt: refused=True; injection guard PASSED

Prediction logging counters: {'total_predictions': 10, 'total_errors': 2, 'cancel_flag_share_last_100': 0.4, 'cancel_window_count': 5, 'latency_count': 12, 'p50_ms': 16.289699997287244, 'p95_ms': 26.720564975403242, 'p99_ms': 30.156832966022197}

Max ETA difference: 7.1054273576e-15; max cancel difference: 0
ALL API CHECKS PASSED.
```

Model-loading progress bars and non-fatal Hugging Face
warnings omitted from the output above.

### Training-serving consistency

- Compared held-out test orders: 5
- Required absolute tolerance: 1e-9
- Maximum ETA difference: 7.1054273576e-15
- Maximum cancellation probability difference: 0
- Training-serving consistency assertion: PASSED
- Saved cancellation threshold: 0.61

Both saved prediction pipelines reuse the fitted
build_features transformation and training-set
restaurant frequency counts.

### Preliminary monitoring

- Successful predictions: 10
- Expected validation errors: 2
- Cancellation flag share: 0.4
- Cancellation window observations: 5
- Latency observations: 12
- P50 latency: 16.289700 ms
- P95 latency: 26.720565 ms
- P99 latency: 30.156833 ms

These are preliminary API test measurements, not
the required 200-request monitoring simulation.

### Support assistant integration

- Qwen model loading: PASSED
- MiniLM embedding model loading: PASSED
- Cross-encoder model loading: PASSED
- Legitimate support request: HTTP 200
- Legitimate support request refused: False
- Injection request refused: True

### Packaging verification

- Dockerfile structure: VERIFIED
- Python base image: python:3.12-slim
- Dependency-layer ordering: VERIFIED
- Uvicorn container port: 8000
- .gitignore: VERIFIED
- .dockerignore: VERIFIED
- Prediction logs ignored: PASSED
- Chroma store ignored: PASSED

Docker was unavailable in the Windows environment.
The docker --version command returned
CommandNotFoundException.

Docker image build and container execution could not
be performed. Local Uvicorn and FastAPI TestClient
verification were completed instead.

Part E Tasks E1 and E2 implementation complete.
Container execution remains unverified.

<!-- BEGIN E3-pass -->
### Normal release

```text
NORMAL RELEASE CHECK: original training and held-out test files.
Data quality gate: PASS
  PASS: Target contains both binary classes and no missing values
  PASS: Minority share 0.065426 >= 0.050000
  PASS: No constant raw inputs; constant columns: []
  PASS: Raw feature count 11 / 11
  PASS: eta: embedded shared build_features and fitted frequency counts
  PASS: eta: engineered count 20 / 20
  PASS: eta: transformed count 32 / 32
  PASS: eta: no missing or non-finite values after fitted preprocessing
  PASS: eta: constant transformed columns: []
  PASS: cancel: embedded shared build_features and fitted frequency counts
  PASS: cancel: engineered count 20 / 20
  PASS: cancel: transformed count 38 / 38
  PASS: cancel: no missing or non-finite values after fitted preprocessing
  PASS: cancel: constant transformed columns: []
Model performance gate: PASS
  PASS: ETA baseline RMSE=14.749624085; model RMSE=4.920068739; reduction=66.642752% (required >=30%)
  PASS: Cancellation AP (PR-AUC)=0.334709937; positive rate=0.065635452; required >= 0.131270903
  PASS: All cancellation probabilities finite and in [0,1]
Output quality gate: PASS
  PASS: ETA predictions finite and positive; minimum=19.260993324
  PASS: Cancellation labels binary at saved threshold 0.61; flagged=381/2392
RELEASE PASS; exit status=0
```

The minority-share threshold is configurable because naturally rare events may have a valid prevalence below 5%; relaxing it requires documented domain justification and sufficient positive examples. The demo changes only a copy; model and output gates still use the locked original datasets.
<!-- END E3-pass -->

<!-- BEGIN E3-fail -->
### Deliberately failing release

```text
DELIBERATE FAILURE DEMO: items set to 1 in an in-memory training copy.
Data quality gate: FAIL
  PASS: Target contains both binary classes and no missing values
  PASS: Minority share 0.065426 >= 0.050000
  FAIL: No constant raw inputs; constant columns: ['items']
  PASS: Raw feature count 11 / 11
  PASS: eta: embedded shared build_features and fitted frequency counts
  PASS: eta: engineered count 20 / 20
  PASS: eta: transformed count 32 / 32
  PASS: eta: no missing or non-finite values after fitted preprocessing
  FAIL: eta: constant transformed columns: ['num__items']
  PASS: cancel: embedded shared build_features and fitted frequency counts
  PASS: cancel: engineered count 20 / 20
  PASS: cancel: transformed count 38 / 38
  PASS: cancel: no missing or non-finite values after fitted preprocessing
  FAIL: cancel: constant transformed columns: ['num__items']
Model performance gate: PASS
  PASS: ETA baseline RMSE=14.749624085; model RMSE=4.920068739; reduction=66.642752% (required >=30%)
  PASS: Cancellation AP (PR-AUC)=0.334709937; positive rate=0.065635452; required >= 0.131270903
  PASS: All cancellation probabilities finite and in [0,1]
Output quality gate: PASS
  PASS: ETA predictions finite and positive; minimum=19.260993324
  PASS: Cancellation labels binary at saved threshold 0.61; flagged=381/2392
RELEASE FAIL; exit status=1
```

The minority-share threshold is configurable because naturally rare events may have a valid prevalence below 5%; relaxing it requires documented domain justification and sufficient positive examples. The demo changes only a copy; model and output gates still use the locked original datasets.
<!-- END E3-fail -->

<!-- BEGIN E4-monitoring -->
## E4. Structured logging and monitoring

100 complete held-out orders sampled with seed 42, each sent to both prediction endpoints using TestClient. The process-local counter counts successful predictions and errors; the gauge tracks the last 100 cancellation flags; latency percentiles cover the current run only. No concurrent requests or LLM calls are included.

| Metric | Value |
| --- | --- |
| total_predictions | 200 |
| total_errors | 0 |
| cancel_flag_share_last_100 | 0.200000 |
| cancel_window_count | 100 |
| latency_count | 200 |
| p50_ms | 15.609550 |
| p95_ms | 38.461335 |
| p99_ms | 47.977044 |

P99 reveals slow-tail requests that an average can hide, which matters for user-facing latency targets. The measurements are local sequential simulation results, not production throughput. Confidence values are proxies, not calibrated certainty.

The following 20 records are from this run only; no raw bodies or identifiers are logged.

```jsonl
{"timestamp": "2026-12-11T11:23:39.985044+00:00", "model_version": "7a9a36500e01", "endpoint": "/predict/eta", "prediction": 89.4260784020235, "confidence": 0.6657250134108601, "confidence_kind": "validation_rmse_skill_proxy", "flag": null, "latency_ms": 18.765199929475784, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.004192+00:00", "model_version": "c9e2eac9b852", "endpoint": "/predict/cancel-risk", "prediction": 0.7676829695701599, "confidence": 0.7676829695701599, "confidence_kind": "weighted_model_class_score_uncalibrated", "flag": 1, "latency_ms": 17.443499993532896, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.021896+00:00", "model_version": "7a9a36500e01", "endpoint": "/predict/eta", "prediction": 49.47339365600392, "confidence": 0.6657250134108601, "confidence_kind": "validation_rmse_skill_proxy", "flag": null, "latency_ms": 15.525400056503713, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.038851+00:00", "model_version": "c9e2eac9b852", "endpoint": "/predict/cancel-risk", "prediction": 0.18351663649082184, "confidence": 0.8164833635091782, "confidence_kind": "weighted_model_class_score_uncalibrated", "flag": 0, "latency_ms": 15.877499943599105, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.055950+00:00", "model_version": "7a9a36500e01", "endpoint": "/predict/eta", "prediction": 63.80819193225043, "confidence": 0.6657250134108601, "confidence_kind": "validation_rmse_skill_proxy", "flag": null, "latency_ms": 15.39379998575896, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.072969+00:00", "model_version": "c9e2eac9b852", "endpoint": "/predict/cancel-risk", "prediction": 0.12791404128074646, "confidence": 0.8720859587192535, "confidence_kind": "weighted_model_class_score_uncalibrated", "flag": 0, "latency_ms": 16.29769999999553, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.094970+00:00", "model_version": "7a9a36500e01", "endpoint": "/predict/eta", "prediction": 52.86143675797837, "confidence": 0.6657250134108601, "confidence_kind": "validation_rmse_skill_proxy", "flag": null, "latency_ms": 19.522699993103743, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.114147+00:00", "model_version": "c9e2eac9b852", "endpoint": "/predict/cancel-risk", "prediction": 0.3188236653804779, "confidence": 0.6811763346195221, "confidence_kind": "weighted_model_class_score_uncalibrated", "flag": 0, "latency_ms": 17.374400049448013, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.131101+00:00", "model_version": "7a9a36500e01", "endpoint": "/predict/eta", "prediction": 39.72507068780689, "confidence": 0.6657250134108601, "confidence_kind": "validation_rmse_skill_proxy", "flag": null, "latency_ms": 15.385700040496886, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.148706+00:00", "model_version": "c9e2eac9b852", "endpoint": "/predict/cancel-risk", "prediction": 0.21247495710849762, "confidence": 0.7875250428915024, "confidence_kind": "weighted_model_class_score_uncalibrated", "flag": 0, "latency_ms": 16.176900011487305, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.195112+00:00", "model_version": "7a9a36500e01", "endpoint": "/predict/eta", "prediction": 66.35969993463166, "confidence": 0.6657250134108601, "confidence_kind": "validation_rmse_skill_proxy", "flag": null, "latency_ms": 44.705200009047985, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.213064+00:00", "model_version": "c9e2eac9b852", "endpoint": "/predict/cancel-risk", "prediction": 0.3015963137149811, "confidence": 0.6984036862850189, "confidence_kind": "weighted_model_class_score_uncalibrated", "flag": 0, "latency_ms": 15.83980000577867, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.230849+00:00", "model_version": "7a9a36500e01", "endpoint": "/predict/eta", "prediction": 68.30728397940331, "confidence": 0.6657250134108601, "confidence_kind": "validation_rmse_skill_proxy", "flag": null, "latency_ms": 16.22960006352514, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.249339+00:00", "model_version": "c9e2eac9b852", "endpoint": "/predict/cancel-risk", "prediction": 0.4233390986919403, "confidence": 0.5766609013080597, "confidence_kind": "weighted_model_class_score_uncalibrated", "flag": 0, "latency_ms": 17.137199989520013, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.267529+00:00", "model_version": "7a9a36500e01", "endpoint": "/predict/eta", "prediction": 44.28374077552296, "confidence": 0.6657250134108601, "confidence_kind": "validation_rmse_skill_proxy", "flag": null, "latency_ms": 16.37640001717955, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.285066+00:00", "model_version": "c9e2eac9b852", "endpoint": "/predict/cancel-risk", "prediction": 0.5664206147193909, "confidence": 0.43357938528060913, "confidence_kind": "weighted_model_class_score_uncalibrated", "flag": 0, "latency_ms": 16.120400046929717, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.301820+00:00", "model_version": "7a9a36500e01", "endpoint": "/predict/eta", "prediction": 65.57476129026728, "confidence": 0.6657250134108601, "confidence_kind": "validation_rmse_skill_proxy", "flag": null, "latency_ms": 15.301699982956052, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.319923+00:00", "model_version": "c9e2eac9b852", "endpoint": "/predict/cancel-risk", "prediction": 0.3575733006000519, "confidence": 0.6424266993999481, "confidence_kind": "weighted_model_class_score_uncalibrated", "flag": 0, "latency_ms": 16.21779997367412, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.336732+00:00", "model_version": "7a9a36500e01", "endpoint": "/predict/eta", "prediction": 62.31128347103883, "confidence": 0.6657250134108601, "confidence_kind": "validation_rmse_skill_proxy", "flag": null, "latency_ms": 15.606899978592992, "status_code": 200}
{"timestamp": "2026-12-11T11:23:40.354329+00:00", "model_version": "c9e2eac9b852", "endpoint": "/predict/cancel-risk", "prediction": 0.5878893733024597, "confidence": 0.4121106266975403, "confidence_kind": "weighted_model_class_score_uncalibrated", "flag": 0, "latency_ms": 16.249799984507263, "status_code": 200}
```
<!-- END E4-monitoring -->

<!-- BEGIN E5-drift -->
## E5. Drift detection

Reference: train.csv; comparison: test.csv. Missing numeric values are ignored. Duplicate reference decile edges are removed; outer edges are extended to infinity so out-of-range values are counted. Add 1e-4 to empty-bin proportions. The single-bin promo_used PSI is zero by definition; the KS test still measures binary distribution changes. Weather uses four categories including missing. KS p-values for discrete data are descriptive and may be conservative; PSI is the operational decision rule.

Weather missing: train=193, test=46; shifted heavy_rain=598/2392 (from 184, relabelled 414). Shift uses seed 42 and +4 km on observed distances; source files unchanged.

### Original test versus reference

| Feature | Model usage | Bins | KS statistic | KS p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.00804766 | 0.9996197 | 0.00074379 | no drift |
| order_value_inr | model feature | 10 | 0.01327341 | 0.88611359 | 0.00167648 | no drift |
| distance_km | model feature | 10 | 0.01417684 | 0.84707338 | 0.00308518 | no drift |
| prep_time_min | model feature | 10 | 0.01436051 | 0.8323813 | 0.00297127 | no drift |
| rider_load | model feature | 5 | 0.00476866 | 1 | 0.00089900 | no drift |
| promo_used | model feature | 1 | 0.00804766 | 0.9996197 | 0.00000000 | no drift |
| weather | model feature | 4 | N/A | N/A | 0.00068170 | no drift |

### Shifted test versus reference

| Feature | Model usage | Bins | KS statistic | KS p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.00804766 | 0.9996197 | 0.00074379 | no drift |
| order_value_inr | model feature | 10 | 0.01327341 | 0.88611359 | 0.00167648 | no drift |
| distance_km | model feature | 10 | 0.61784461 | 3.409053e-321 | 4.89452520 | significant drift |
| prep_time_min | model feature | 10 | 0.01436051 | 0.8323813 | 0.00297127 | no drift |
| rider_load | model feature | 5 | 0.00476866 | 1 | 0.00089900 | no drift |
| promo_used | model feature | 1 | 0.00804766 | 0.9996197 | 0.00000000 | no drift |
| weather | model feature | 4 | N/A | N/A | 0.23255880 | significant drift |

### Weather counts

| Category | Train | Test | Shifted |
| --- | --- | --- | --- |
| clear | 6566 | 1670 | 1353 |
| rain | 2053 | 492 | 400 |
| heavy_rain | 756 | 184 | 598 |
| missing | 193 | 46 | 41 |

Retraining rule: Investigate any PSI above 0.2 and monitor features between 0.1 and 0.2, checking input quality and labeled performance before acting. If significant drift persists across consecutive monitoring windows or validated performance falls below release gates, retrain on representative recent labeled data and release only after all gates and fairness checks pass.
<!-- END E5-drift -->

<!-- BEGIN E6 -->
### Responsible AI verification

| City | Orders | Actual positives | Selection rate | TPR | FPR | Precision | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.164093 | 0.454545 | 0.144330 | 0.176471 | 15 | 70 | 18 | 415 |
| Delhi | 450 | 25 | 0.137778 | 0.560000 | 0.112941 | 0.225806 | 14 | 48 | 11 | 377 |
| Hyderabad | 426 | 29 | 0.159624 | 0.620690 | 0.125945 | 0.264706 | 18 | 50 | 11 | 347 |
| Mumbai | 525 | 29 | 0.175238 | 0.620690 | 0.149194 | 0.195652 | 18 | 74 | 11 | 422 |
| Pune | 473 | 41 | 0.156448 | 0.463415 | 0.127315 | 0.256757 | 19 | 55 | 22 | 377 |

Demographic parity difference (max minus min selection rate): 0.037460. Equal-opportunity difference (max minus min TPR): 0.166144. Selection ratio (min/max): 0.786232; FLAGGED below 0.80.

| OOF score band | Proposed action | Orders | Actual positives | Actual negatives | Orders per 1000 | If unflagged: FN cost INR/1000 | If flagged: FP cost INR/1000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| < 0.50 | No action | 7157 | 223 | 6934 | 748.014 | 2796.82 | 10870.61 |
| 0.50 to < 0.61 | Proactive confirmation message | 963 | 83 | 880 | 100.648 | 1040.97 | 1379.60 |
| >= 0.61 | Human support call | 1448 | 320 | 1128 | 151.338 | 4013.38 | 1768.39 |

The upper boundary 0.61 is the locked minimum-cost training OOF threshold; the lower boundary 0.50 is a comparison point from the same sweep, used to define a tentative low-friction review band. Binary proxy costs per 1,000 at 0.50 and 0.61: INR 5944.816054 and INR 5606.187291. Costs are based on INR 120 per false negative and INR 15 per false positive, not on actual messages or calls. The middle band trades extra contact workload against potentially missed cancellations. If treated as flagged, its FP proxy applies; if unflagged, its FN proxy applies. Actual message/call staffing costs and prevented cancellations are unknown. Volumes are descriptive OOF estimates, not guaranteed future counts; validate intervention effectiveness and opt-outs before deployment. No automatic cancellation, payment denial or punishment based on risk score.

Privacy fields classified: 38 across 8 original generated files. Both model cards and decision records generated.
<!-- END E6 -->

<!-- BEGIN E7 -->
### Final documentation and Git checks

At this documentation run, main contains 19 qualifying commit messages on 8 distinct dates within 1–20 December 2026. Minimum 12 commits on eight days: PASS. Final push and fresh-clone reproduction must be verified separately.

Reviewer accuracy mean: 2.250000; mean absolute reviewer–judge difference: 1.375000; share within one point: 0.750000.

The original eight reviewer scores were suggested by ChatGPT using the reference-policy worksheet, not the individual Qwen judge scores. The submitted CSV retains those suggested values; independent human grading is not established by this record. Any later reviewer should personally assess the answers and document approval or corrections. This is AI-assisted reviewer agreement, not independent human validation.

Final fresh-clone reproduction remains a separate check.
<!-- END E7 -->
