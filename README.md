# Zomato Order Intelligence Platform

A fictional, synthetic-data ML engineering capstone for delivery-time prediction,
cancellation risk, customer intelligence, policy support and responsible API serving.
No real Zomato data, policies or systems are used.

## Status

Part A — Data foundation and statistical audit: Complete.

Part B, Stage 1 — Delivery-time (ETA) regression: Complete.

All seven regression algorithms have been trained and evaluated.
The selected ElasticNet model achieved a 66.64% reduction
in held-out test RMSE, exceeding the required 30% improvement.

Part B Stages 2–3 and Parts C–E will be implemented incrementally.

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