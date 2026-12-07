# Part B — Stage 2: Cancellation-risk classifier

## 9. Framing and imbalance (training diagnostics)

Positive class: cancelled=1. Flag risky orders for proactive confirmation.
Training completed: 8942; cancelled: 626; total: 9568.
Training never-cancelled accuracy: 0.934574; no-skill AP: 0.065426.
Accuracy can look high even when every cancellation is missed. ROC-AUC can mask poor positive-class precision when negatives dominate, so average precision (PR-AUC convention here) better describes rare-event retrieval.
Test counts and reporting-only baselines will be added after training-only choices are locked.

## 10. Leakage register

| Column | Decision | Reason |
| --- | --- | --- |
| order_id / customer_id | Exclude | Identifiers |
| restaurant_id | Transform | Training frequency and fixed restaurant catalog |
| order_ts | Transform | Hour, peak flag and cyclical encoding |
| cancelled | Exclude | Target |
| refund_issued | Exclude | Post-outcome refund, unknown at order time |
| delivery_time_min | Exclude | Realized delivery duration, unknown at order time |
| prep_time_min | Keep under assumption | Kitchen estimate available at prediction snapshot; exclude and retrain if realized time |
| rider_load | Keep under assumption | Current workload snapshot, not future workload |
| is_value_outlier | Exclude | Redundant precomputed flag |
| city / items / order_value_inr / distance_km / weather / payment_mode / promo_used | Keep | Order-time inputs |

The deliberately leaky test ROC-AUC is a reporting-only diagnostic, to be added after choices are locked.

## 11–12. Five-approach training-only comparison

Same stratified five folds with shuffle=True and random_state=42. Feature transformation is first; preprocessing is fitted in each fold. Restaurant frequencies use the full training set, as permitted. Logistic models drop the first category; tree models keep all one-hot columns.
SMOTE is inside imblearn.pipeline.Pipeline, after preprocessing and before Logistic Regression. It resamples only fit folds. Interpolated one-hot values are a limitation of standard SMOTE; they are not real orders.
Weighted logistic and forest use balanced class weights. XGBoost uses the fit-fold negative-to-positive ratio. All decisions use training only; no test file is read.

| Model | Precision | Recall | F1 | Mean PR-AUC (AP) | ROC-AUC | AP fold SD |
| --- | --- | --- | --- | --- | --- | --- |
| Weighted XGBoost | 0.167060 | 0.643784 | 0.265126 | 0.276948 | 0.781650 | 0.028192 |
| Logistic Regression | 0.460867 | 0.047898 | 0.086546 | 0.262162 | 0.779862 | 0.033982 |
| Weighted Logistic Regression | 0.152629 | 0.682171 | 0.249369 | 0.249871 | 0.777245 | 0.029699 |
| SMOTE Logistic Regression | 0.155360 | 0.683797 | 0.253140 | 0.249714 | 0.775162 | 0.026972 |
| Weighted Random Forest | 0.220766 | 0.445765 | 0.294842 | 0.247960 | 0.773244 | 0.025458 |

Locked model: **Weighted XGBoost**; mean AP 0.276948. Runner-up: Logistic Regression; AP gap 0.014786; winner fold SD 0.028192.
Near-tie: the gap is smaller than one winner fold SD; choose by mean AP as specified.
Fold SD uses ddof=0. This near-tie heuristic is not a formal significance test.
Training SHA-256: `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.
OOF predictions for 9568 training orders saved to `experiments/cancel_oof.csv` for threshold tuning.
Model configurations are defined in scripts/partB_cancel.py. Test metrics, tree diagnostics, threshold, SHAP and saved model are pending.
