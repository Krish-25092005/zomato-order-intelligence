# Zomato Order Intelligence Platform

A fictional, synthetic-data ML engineering capstone for delivery-time prediction,
cancellation risk, customer intelligence, policy support and responsible API serving.
No real Zomato data, policies or systems are used.

## Status

Parts A–E implemented. Local API, release gate demonstrations, monitoring, drift and model documentation are included. Final fresh-clone verification is pending. Docker execution was not tested. The support assistant is a synthetic experimental prototype, not production-ready.

## Environment and reproduction

Use Python 3.12 and run every command from the repository root. On Windows
PowerShell, the initial setup commands are:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe data/generate_data.py
```

The generator is the unchanged supplied script, with seed 2026. All subsequent
randomised scripts use seed 42. Initial verification output:

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

### Verified development environment

The original data generator was successfully executed locally on 4 December 2026 using the following environment:

| Component | Version |
| --- | --- |
| Python | 3.12.10 |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| Git | 2.56.1.windows.1 |
| Operating system | Windows |
| IDE | Visual Studio Code |

All eight datasets were generated successfully. The generator's reported counts and cancellation rate matched the reference figures in the capstone specification.

The original generator remains unchanged and retains its deterministic random seed of 2026. All subsequent randomised scripts will use seed 42.

## Repository layout

| Path | Purpose |
| --- | --- |
| `data/` | Original generator, eight generated files and future split datasets |
| `src/` | Reusable data cleaning, feature engineering and ML modules |
| `scripts/` | Runnable reproduction scripts for Parts A–E |
| `reports/` | Markdown evidence and results for all seven reports |
| `experiments/` | Experiment tracking CSV |
| `models/` | Saved model pipelines, threshold and neural weights |
| `prompts/` | Triage, RAG and judge templates |
| `app/` | FastAPI and support assistant |
| `guardrails/` | Input and output safety checks |
| `mlops/` | Release gates, monitoring and drift |
| `tests/` | Verification checks |
| `docs/` | Verification log, model cards and decisions |

## Data dictionary: orders.csv

| Column | Meaning |
| --- | --- |
| `order_id` | Order identifier |
| `customer_id` | Foreign key to customers.csv |
| `restaurant_id` | Foreign key to restaurants.csv |
| `order_ts` | Timestamp text in YYYY-MM-DD HH:MM or DD/MM/YYYY HH:MM |
| `city` | City, with inconsistent case, spaces and Bangalore spelling |
| `items` | Number of items |
| `order_value_inr` | Basket value in INR; some rows use text such as INR 1,240 |
| `distance_km` | Restaurant-to-customer distance |
| `prep_time_min` | Kitchen preparation time |
| `rider_load` | Orders already assigned to the rider |
| `weather` | clear, rain, heavy_rain, or text NA |
| `payment_mode` | Payment method |
| `promo_used` | Promotion used, binary 0/1 |
| `delivery_time_min` | ETA regression target |
| `cancelled` | Cancellation classification target, binary 0/1 |
| `refund_issued` | Post-outcome refund indicator, binary 0/1; potential leakage |

## Other generated files

| File | Columns or keys and meanings |
| --- | --- |
| `restaurants.csv` | restaurant_id, cuisine, rating, avg_prep_min, price_tier (1–3) |
| `customers.csv` | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share |
| `interactions.csv` | user_id, restaurant_id, rating (1–5); separate rating panel, not customer IDs |
| `tickets.csv` | ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account) |
| `help_center.json` | doc_id and text for 18 synthetic policies |
| `golden_set.json` | question and expected_doc_id for 16 retrieval questions |
| `anomaly_truth.csv` | order_id of the 120 injected abnormal baskets; used only to score anomaly detectors |

## Reproducibility rules

Train/test separation is enforced before fitting data statistics. Test data will
not be used for tuning, model selection or threshold selection. The original
generator will not be altered. Generated reports will quote only measured results.

## Part A — Data Foundation and Statistical Audit

Completed on 5 December 2026.

### Reproduce Part A

Run from the repository root using PowerShell:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "."
python scripts/partA_clean_and_audit.py
```

### Verified results

| Metric | Result |
| --- | ---: |
| Raw orders | 12400 |
| Cleaned orders | 11960 |
| Exact duplicates removed | 400 |
| Impossible orders removed | 40 |
| Training orders | 9568 |
| Test orders | 2392 |
| Training outliers | 124 |
| Test outliers | 30 |
| Missing values after imputation | 0 |
| Unmatched restaurant records | 0 |
| Unmatched customer records | 0 |
| NumPy maximum percentage difference | 3.5527136788e-15 |
| NumPy maximum mean matrix difference | 1.06581410364e-13 |
| Mean training delivery time | 53.916607 minutes |

All preprocessing statistics were learned exclusively from
the training set. The held-out test set was not used to
calculate outlier fences, imputation values, exploratory
statistics or hypothesis tests.

### Generated artifacts

- data/train.csv
- data/test.csv
- data/train_imputed.csv
- data/test_imputed.csv
- reports/partA_data_audit.md

The non-imputed split datasets retain their missing values
for leakage-free preprocessing inside the Part B pipelines.

## Part B — Stage 1: Delivery-Time (ETA) Regression

Completed on 6 December 2026.

### Models evaluated

- Training-mean baseline
- Linear Regression
- K-Nearest Neighbours
- Ridge Regression
- Lasso Regression
- ElasticNet
- Random Forest
- XGBoost

### Final model performance

| Metric | Result |
| --- | ---: |
| Training orders | 9568 |
| Independent test orders | 2392 |
| Training experiment configurations | 78 |
| Selected model | ElasticNet |
| Alpha | 0.005179474679231213 |
| L1 ratio | 0.8 |
| Baseline test RMSE | 14.749624 |
| Final test RMSE | 4.920069 |
| Final test MAE | 3.536703 |
| Final test R2 | 0.888721 |
| RMSE reduction | 66.642752% |
| Required RMSE reduction | 30% |
| Acceptance criterion | PASSED |
| Saved model size | 3504 bytes |

### Reproduce ETA regression

Run from the repository root:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "."
python scripts/partB_feature_checks.py
python scripts/partB_eta.py --jobs 2
python scripts/partB_eta_finalize.py
```

### Generated artifacts

- src/features.py
- scripts/partB_feature_checks.py
- scripts/partB_eta.py
- scripts/partB_eta_finalize.py
- experiments/experiment_log.csv
- reports/partB_eta_model.md
- models/eta_pipeline.joblib

### Key findings

ElasticNet achieved the lowest fixed validation RMSE among
the selected model-family configurations.

Distance was the most influential predictive feature.
Prediction errors increased with delivery distance.
Orders with missing distance information had substantially
higher prediction errors.

All model selection was performed without consulting the
held-out test dataset. Missing-value imputation and scaling
were fitted inside the training pipelines.

The dataset is synthetic; the reported performance does
not establish real-world production accuracy.

## Part B — Stage 2: Cancellation Risk Classifier

Completed on 7 December 2026.

### Models evaluated

- Default Logistic Regression
- Weighted Logistic Regression
- SMOTE Logistic Regression
- Weighted Random Forest
- Weighted XGBoost

All five approaches were evaluated using the same stratified
five-fold cross-validation splits with random seed 42.
SMOTE was applied only within the training folds.

### Final model performance

| Metric | Result |
| --- | ---: |
| Training orders | 9568 |
| Training cancellations | 626 |
| Test orders | 2392 |
| Test cancellations | 157 |
| Selected model | Weighted XGBoost |
| Mean CV PR-AUC | 0.276948 |
| CV PR-AUC standard deviation | 0.028192 |
| No-skill test PR-AUC | 0.065635 |
| Final test PR-AUC | 0.334710 |
| Final test ROC-AUC | 0.797350 |
| Optimized threshold | 0.61 |
| Test precision | 0.220472 |
| Test recall | 0.535032 |
| Test F1-score | 0.312268 |
| Threshold configurations | 91 |
| Saved classifier size | 35950 bytes |

### Business-cost optimization

False negative cost: INR 120.
False positive cost: INR 15.

| Metric | Default threshold | Optimized threshold |
| --- | ---: | ---: |
| Threshold | 0.50 | 0.61 |
| Training OOF cost per 1000 | 5944.816054 | 5606.187291 |
| Test cost per 1000 | 5543.478261 | 5524.665552 |
| Test false positives | 484 | 297 |
| Test false negatives | 50 | 73 |

Threshold optimization reduced training OOF cost by
approximately 5.70% and held-out test cost by 0.34%.

The threshold was selected exclusively from training
out-of-fold predictions and was not adjusted using test data.

### Explainability

The five most important features according to mean absolute
SHAP values were:

1. Rider workload
2. Cash on delivery
3. Order value
4. Delivery distance
5. Promotion usage

SHAP additivity was verified for the highest, median and
lowest-risk test orders within an absolute tolerance of 1e-4.

### Reproduce cancellation classification

Run from the repository root:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "."
python scripts/partB_cancel.py
python scripts/partB_cancel_diagnostics.py
```

### Generated artifacts

- scripts/partB_cancel.py
- scripts/partB_cancel_diagnostics.py
- experiments/cancel_cv.csv
- experiments/cancel_oof.csv
- experiments/cancel_threshold_sweep.csv
- reports/partB_cancel_risk.md
- models/cancel_pipeline.joblib
- models/cancel_threshold.json

### Limitations

The class-weighted classifier scores are not guaranteed
to be calibrated probabilities. The improvement in held-out
business cost is modest compared with training OOF results.

The dataset is synthetic, and feature importance does not
establish causal relationships or real-world accuracy.

## Part B — Stage 3: Neural Network Challenger

Completed on 8 December 2026.

### Architecture

- Framework: PyTorch
- Input features: 38
- Hidden layers: 64 and 32 neurons
- Batch normalization before ReLU
- Output: Single logit
- Initialization: He initialization
- Trainable parameters: 4801
- Loss: Weighted BCEWithLogitsLoss
- Optimizer: Adam
- Batch size: 256
- Scheduler: CosineAnnealingLR
- Maximum epochs: 60
- Early stopping patience: 8

### Training results

| Metric | Result |
| --- | ---: |
| Neural training rows | 7654 |
| Validation rows | 1914 |
| Positive class weight | 14.27744511 |
| Manual parameter count | 4801 |
| PyTorch parameter count | 4801 |
| Best epoch | 6 |
| Early stopping epoch | 14 |
| Best validation PR-AUC | 0.27872962 |
| Optimized neural threshold | 0.69 |
| Checkpoint size | 25845 bytes |
| Reloaded logit difference | 0 |

### Final model comparison

| Metric | Weighted XGBoost | Neural MLP |
| --- | ---: | ---: |
| Test PR-AUC | 0.334710 | Approx. 0.2645 |
| Precision | 0.220472 | 0.245552 |
| Recall | 0.535032 | 0.439490 |
| F1-score | 0.312268 | 0.315068 |
| Threshold | 0.61 | 0.69 |
| False positives | 297 | 212 |
| False negatives | 73 | 88 |
| Cost per 1000 orders (INR) | 5524.665552 | 5744.147157 |
| Model size (bytes) | 35950 | 25845 |

### Deployment recommendation

Weighted XGBoost is recommended for serving because
it achieves higher average precision, higher recall
and lower operating cost. It also has existing SHAP
explanations for individual predictions.

The neural challenger remains a reproducible benchmark.
Both models were evaluated on the same held-out test
orders without tuning their thresholds using test data.

### Reproduce the neural challenger

Run from the repository root:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "."
python scripts/partB_neural.py
python scripts/partB_neural_finalize.py
```

### Generated artifacts

- scripts/partB_neural.py
- scripts/partB_neural_finalize.py
- experiments/neural_selection.json
- experiments/neural_threshold_sweep.csv
- reports/partB_neural_challenger.md
- models/cancel_mlp.pt

### Limitations

The neural network reuses the fitted Stage 2
preprocessing as required by the specification.
This preprocessing was fitted on the full Part A
training set, including neural validation inputs.

The independent test set was not used for training,
checkpoint selection or threshold optimization.

All performance results are based on synthetic data.


## Part C — Customer Intelligence

Completed on 9 December 2026.

### Customer segmentation

K-Means clustering was performed on four standardized
customer behavior features using K values from 2 to 7,
n_init=10 and random seed 42.

| Metric | Result |
| --- | ---: |
| Total customers | 1800 |
| Optimal K | 3 |
| Optimal WCSS | 900.642647 |
| Maximum Dunn index | 0.334182 |
| Variance retained by two PCs | 93.867879% |
| PCA components for 95% variance | 3 |

Both the elbow method and the Dunn index support
the selection of three clusters.

### Customer profiles

| Segment | Customers | Business action |
| --- | ---: | --- |
| Occasional budget diners | 842 | Affordable meal bundles |
| Frequent promotion seekers | 620 | Targeted discounts and loyalty offers |
| Premium late-night diners | 338 | Premium late-night restaurant collections |

### Abnormal basket detection

All 11960 cleaned orders were analyzed.
All 120 injected ground-truth anomalies were retained.

| Method | Flagged | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Z-score | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR | 156 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest | 120 | 0.991667 | 0.991667 | 0.991667 |

Z-score achieved the best performance on the synthetic
dataset because the injected anomalies had exceptionally
large basket values.

Isolation Forest remains useful for more complex
multivariate anomalies.

### Isolation Forest sensitivity

| Contamination | Flagged | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| 0.005 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.01 | 120 | 0.991667 | 0.991667 | 0.991667 |
| 0.02 | 240 | 0.500000 | 1.000000 | 0.666667 |

Contamination of 0.01 achieved the highest F1-score
among the tested Isolation Forest configurations.

### Restaurant recommendation system

An item-based collaborative filtering recommender
was implemented from scratch using NumPy and pandas.

The algorithm uses:

- User-mean-centered ratings
- Cosine similarity between restaurants
- Up to ten positively similar rated neighbors
- Similarity-weighted rating predictions
- User-mean and global-mean fallback mechanisms
- Deterministic restaurant-ID tie-breaking

### Recommender evaluation

| Metric | Result |
| --- | ---: |
| Total ratings | 19694 |
| Observed users | 2996 |
| Restaurants | 80 |
| Rating matrix sparsity | 91.783211% |
| Training ratings | 15755 |
| Test ratings | 3939 |
| Training global mean | 2.938432244 |
| Global-mean baseline RMSE | 1.175104762 |
| Item-based CF RMSE | 1.005450194 |
| RMSE reduction | 14.437399% |
| Similarity-based predictions | 3356 |
| User-mean fallback predictions | 573 |
| Global-mean fallback predictions | 10 |

### Personalized recommendations

The recommender was refitted on the complete ratings
dataset only after held-out RMSE evaluation.

| Rank | User 1 | User 2 | User 3 |
| --- | ---: | ---: | ---: |
| 1 | 71 | 42 | 1 |
| 2 | 58 | 68 | 11 |
| 3 | 56 | 10 | 12 |
| 4 | 46 | 8 | 13 |
| 5 | 6 | 59 | 14 |

All recommendations exclude restaurants previously
rated by the corresponding user.

### Reproduce Part C

Run from the repository root:

```powershell
$env:PYTHONPATH = "."
python scripts/partC_segments_anomalies.py
python scripts/partC_recommender.py
```

### Generated artifacts

- scripts/partC_segments_anomalies.py
- scripts/partC_recommender.py
- reports/partC_customer_intelligence.md

### Limitations

The customer clusters, anomalies and ratings are
based on synthetic data. The observed performance
does not establish real-world production accuracy.

The rating panel uses independent user IDs and should
not be directly joined to customers.csv.

The recommender uses fallback predictions for sparse
rating histories and unseen users.

<!-- BEGIN E-final -->
## Part E — Serving, MLOps and responsible AI

The six FastAPI endpoints serve the two saved pipelines and the guarded local support assistant. The API and offline prediction agreement passed the 1e-9 tolerance on five complete held-out rows. Docker was unavailable on the development machine; its image is untested. Release gates, 200-request monitoring and the original/shifted drift comparisons are recorded in `reports/partE_serving_and_responsible_ai.md` and `docs/verification_log.md`.

Fairness, privacy and proposed human oversight are in the Part E report; model cards and the risk register are under `docs/`. Cancellation scores are uncalibrated and must not trigger automatic cancellation or denial of service. The combined injection guard has high false positives; the small language model and judge can be unreliable. Reviewer score provenance is documented in the Part D report.

## Complete reproduction from repository root

Use Python 3.12 in a fresh virtual environment; run the following setup in PowerShell:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
$env:PYTHONPATH = "."
```

The free path uses local CPU Qwen2.5-0.5B-Instruct, MiniLM embeddings, the MS MARCO cross-encoder and ChromaDB; model downloads require network access on first use. No API key is required. Do not commit cached weights, ChromaDB storage, prediction logs or secrets. Run in a separate clone because the full reproduction regenerates reports, models and evaluation artifacts. The expected success markers below are not promises of bitwise identical LLM responses or latency on different environments.

Run these commands in the listed order. Stop and investigate unexpected failures; the deliberate failure demo is the one expected non-zero exit. After the guardrail script, read the newly produced blind worksheet and enter actual reviewer scores before the human finalizer. Re-running the guardrail script resets the score CSV, so do not silently reuse prior scores for changed answers. Document AI assistance and reviewer provenance. If the judge fails after answers are saved, use `python scripts/partD_guardrails_eval.py --resume-judge` after resolving the error.


| Command (run from root) | Expected result / marker |
| --- | --- |
| `python data/generate_data.py` | orders.csv rows: 12400; 12000 unique; 400 duplicates |
| `python scripts/partA_clean_and_audit.py` | All post-cleaning assertions passed; 11960 clean rows |
| `python scripts/partB_feature_checks.py` | Feature leakage, missing values and full-rank checks passed. |
| `python scripts/partB_eta.py --jobs 2` | TRAINING COMPLETE. No test data loaded or used. |
| `python scripts/partB_eta_finalize.py` | FINAL REPORTING COMPLETE. No model selection used test data. |
| `python scripts/partB_cancel.py` | TRAINING-ONLY COMPARISON COMPLETE. No test data loaded. |
| `python scripts/partB_cancel_diagnostics.py` | CANCELLATION DIAGNOSTICS COMPLETE. All assertions passed. |
| `python scripts/partB_neural.py` | NEURAL TRAINING COMPLETE. No test data loaded. |
| `python scripts/partB_neural_finalize.py` | NEURAL FINAL COMPARISON COMPLETE. No retraining or threshold tuning performed. |
| `python scripts/partC_segments_anomalies.py` | PART C TASKS 1–4 COMPLETE. All assertions passed. |
| `python scripts/partC_recommender.py` | PART C TASK 5 COMPLETE. All assertions passed. |
| `python scripts/partD_triage.py --backend qwen` | PART D TASK 1 COMPLETE. All assertions passed. |
| `python scripts/partD_build_index.py` | INDEX BUILD COMPLETE. Dimension and unit-length assertions passed. |
| `python scripts/partD_rag_eval.py` | PART D TASKS 2-4 COMPLETE. All assertions passed. |
| `python scripts/partD_guardrails_eval.py` | PART D TASK 5 AND AUTOMATED TASK 6 COMPLETE. Human scoring remains pending. |
| `python scripts/partD_human_finalize.py` | PART D HUMAN EVALUATION COMPLETE. All assertions passed. |
| `python tests/api_checks.py` | ALL API CHECKS PASSED. |
| `python -m mlops.pipeline_gates` | RELEASE PASS; exit status=0 |
| `python -m mlops.pipeline_gates --fail-demo` | RELEASE FAIL; exit status=1 (intentional) |
| `python scripts/partE_monitoring.py` | 200-REQUEST MONITORING PASSED; 20 sample JSON lines recorded in verification log. |
| `python -m mlops.drift` | DRIFT CHECKS PASSED. Both comparison tables saved. |
| `python scripts/partE_responsible_ai.py` | RESPONSIBLE AI COMPLETE. All assertions passed. |
| `python scripts/partE_finalize_docs.py` | FINAL DOCUMENTATION CHECKS PASSED. |

Run the API locally after rebuilding the Chroma index:

```powershell
$env:PYTHONPATH = "."
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `/docs` on localhost port 8000 for Swagger, or call `/health` and `/info`. The six routes are `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, `/support/ask`. The Dockerfile is included but container execution is not verified. Without cached model weights and the rebuilt index, container support can refuse rather than fabricate answers.

### Repository layout

- `data/`: original generator, generated files and split datasets.
- `src/`: cleaning, features and statistical audit.
- `scripts/`: ordered training, evaluation and documentation entry points.
- `models/`: saved ETA and cancellation pipelines, locked threshold and MLP checkpoint.
- `experiments/`: search logs, OOF predictions, threshold sweeps and support evaluation.
- `app/`, `guardrails/`, `prompts/`: API and support assistant.
- `mlops/`, `tests/`: release gates, drift, monitoring and API assertions.
- `reports/`, `docs/`: reports, model cards, decisions and verification evidence.

This repository contains synthetic data and is a learning project. Fresh-clone verification is tracked separately.
<!-- END E-final -->
