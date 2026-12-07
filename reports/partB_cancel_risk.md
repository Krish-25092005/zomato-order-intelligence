# Part B — Stage 2: Cancellation-risk classifier

## 9. Framing and imbalance (training diagnostics)

Positive class: cancelled=1. Flag risky orders for proactive confirmation.
Training completed: 8942; cancelled: 626; total: 9568.
Training never-cancelled accuracy: 0.934574; no-skill AP: 0.065426.
Accuracy can look high even when every cancellation is missed. ROC-AUC can mask poor positive-class precision when negatives dominate, so average precision (PR-AUC convention here) better describes rare-event retrieval.
Test counts and reporting-only baselines appear below, after training-only choices were locked.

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

The deliberately leaky test ROC-AUC is a reporting-only diagnostic, shown below.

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
Model configurations are defined in scripts/partB_cancel.py. Test reporting, tree diagnostics, threshold, SHAP and saved model follow.

## Reporting-only diagnostics for Tasks 9–11

Test completed: 2235; cancelled: 157; total: 2392. Never-cancelled test accuracy: 0.934365; no-skill test AP: 0.065635.

Deliberately leaky Logistic Regression test ROC-AUC: 0.997977; clean Logistic Regression test ROC-AUC: 0.806677. Actual delivery duration and refund outcome are not available at order time. The leaky fit is diagnostic only; neither feature enters the saved pipeline.

Default and weighted Logistic Regression, threshold 0.5. Confusion matrix order is [[TN, FP], [FN, TP]]. Hand-computed precision, recall and F1 agree with library metrics to 1e-12 (assertions passed).

| Model / threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost INR / 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 2229 | 6 | 143 | 14 | 0.700000 | 0.089172 | 0.158192 | 7211.538462 |
| Weighted Logistic Regression | 1656 | 579 | 44 | 113 | 0.163295 | 0.719745 | 0.266196 | 5838.210702 |

| Model | Order ID | Actual class | P(cancelled) | Predicted class |
| --- | --- | --- | --- | --- |
| Logistic Regression | 100376 | 0 | 0.02025120 | 0 |
| Logistic Regression | 105045 | 0 | 0.18989254 | 0 |
| Logistic Regression | 105272 | 0 | 0.01186422 | 0 |
| Logistic Regression | 104708 | 0 | 0.00676653 | 0 |
| Logistic Regression | 101619 | 1 | 0.54125297 | 1 |
| Weighted Logistic Regression | 100376 | 0 | 0.19597757 | 0 |
| Weighted Logistic Regression | 105045 | 0 | 0.77077773 | 1 |
| Weighted Logistic Regression | 105272 | 0 | 0.13866937 | 0 |
| Weighted Logistic Regression | 104708 | 0 | 0.08704189 | 0 |
| Weighted Logistic Regression | 101619 | 1 | 0.94107961 | 1 |

## 13. Interpretable decision tree and pruning

Both trees use Gini and identical train-fitted tree preprocessing. Pruned settings were fixed before test reporting: max_depth=4, min_samples_leaf=30; the unpruned tree has no depth limit.

| Tree | Depth | Leaves | Train AP | Test AP | Train minus test AP |
| --- | --- | --- | --- | --- | --- |
| Unpruned | 22 | 741 | 1.000000 | 0.077300 | 0.922700 |
| Pruned | 4 | 15 | 0.213571 | 0.210186 | 0.003386 |

Train–test AP gap changed from 0.922700 to 0.003386 (gap reduction 0.919314).
Root Gini by hand: 1 - (n0/n)^2 - (n1/n)^2 = 0.122291609574. Both library root impurities match to 1e-9; assertions passed.

Pruned tree rules (numeric splits are in scaled units; one-hot features are 0/1):

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.27
|   |   |   |--- cat__cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0
```

## 14. Threshold tuning by business cost

Cost = (120 FN + 15 FP) * 1000 / N in INR per 1,000 orders. All 91 thresholds 0.05–0.95 were swept on training OOF predictions only. Lowest threshold wins equal minimum costs. Flag if probability >= threshold.

Chosen threshold: 0.61. OOF cost at 0.50: 5944.816054; at chosen threshold: 5606.187291. Full sweep: `experiments/cancel_threshold_sweep.csv`. Threshold saved to `models/cancel_threshold.json` before test reporting.

Final model: Weighted XGBoost, refitted on all 9568 training rows. Test AP: 0.334710; ROC-AUC: 0.797350. Weighted classifier scores are not guaranteed calibrated probabilities.

| Model / threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost INR / 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Default 0.50 | 1751 | 484 | 50 | 107 | 0.181049 | 0.681529 | 0.286096 | 5543.478261 |
| Chosen 0.61 | 1938 | 297 | 73 | 84 | 0.220472 | 0.535032 | 0.312268 | 5524.665552 |

Test cost change (default minus chosen): INR 18.812709 per 1,000. This is reporting only, not grounds to change the locked threshold.

## 15. SHAP explanations

TreeExplainer on full-training weighted XGBoost. Global ranking uses mean absolute SHAP on all training orders. Contributions are in raw log-odds units, not probability units.

| Encoded feature | Mean absolute SHAP |
| --- | --- |
| num__rider_load | 0.43761125 |
| cat__payment_mode_cod | 0.39802170 |
| num__order_value_inr | 0.39694750 |
| num__distance_km | 0.38316616 |
| num__promo_used | 0.21227206 |

| Risk rank | Order ID | P(cancelled) | Base margin | Contribution 1 | Contribution 2 | Contribution 3 | Sum of ALL contributions | Base + sum | Raw model margin | Absolute error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Highest | 107570 | 0.93704045 | 0.02737742 | num__distance_km: +0.72825038 | cat__weather_heavy_rain: +0.69171226 | cat__payment_mode_cod: +0.48812482 | +2.67285398 | 2.70023141 | 2.70023298 | 1.574e-06 |
| Near median | 102824 | 0.30492008 | 0.02737742 | cat__payment_mode_cod: +0.88874328 | num__rider_load: -0.57591450 | num__distance_km: -0.44908038 | -0.85135433 | -0.82397690 | -0.82397711 | 2.087e-07 |
| Lowest | 104266 | 0.03239355 | 0.02737742 | num__rider_load: -0.96589166 | num__promo_used: -0.65785903 | num__avg_prep_min: -0.56697994 | -3.42424422 | -3.39686680 | -3.39686608 | 7.148e-07 |

All three additivity assertions passed with absolute tolerance 1e-4 against XGBoost predict(output_margin=True). The sum uses every feature, not just the three displayed.

Highest risk order 107570: distance km raises its estimated cancellation risk most strongly among the model features, so flag for confirmation; this is an association, not proof of cause.
Near median risk order 102824: payment mode cod (present) raises its estimated cancellation risk most strongly among the model features, so continue normally under the current threshold; this is an association, not proof of cause.
Lowest risk order 104266: rider load lowers its estimated cancellation risk most strongly among the model features, so continue normally under the current threshold; this is an association, not proof of cause.

## 16. Saved classifier and verification

Pipeline: `models/cancel_pipeline.joblib`; size 35950 bytes (limit 25 MB); SHA-256 `c9e2eac9b85205f44e1f9d4d05d3029f2034b4db6a14e62644e601e3cbb785f0`. First step is the shared FunctionTransformer with training restaurant counts. Training data SHA-256 `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.

| Order ID | Original probability | Reloaded probability |
| --- | --- | --- |
| 100376 | 0.1806469262 | 0.1806469262 |
| 105045 | 0.6945255995 | 0.6945255995 |
| 105272 | 0.1542527378 | 0.1542527378 |
| 104708 | 0.0434104763 | 0.0434104763 |
| 101619 | 0.9071815610 | 0.9071815610 |

Reload max absolute difference: 0.000e+00; assertion passed (1e-9). Never load an untrusted joblib file. The model depends on the committed restaurant catalog and shared features module. Synthetic data results do not establish real-world accuracy.

Reproduce from repo root with PYTHONPATH set to the root: `python scripts/partB_cancel.py` then `python scripts/partB_cancel_diagnostics.py`.
