# Part B — Stage 1: Delivery-Time (ETA) Regression

## 1. Problem framing

Estimate `delivery_time_min`, a continuous target measured in minutes, from
information available at the prediction snapshot. This is supervised regression.
The headline metric is root mean squared error (RMSE, in minutes), which places
extra weight on large errors. The baseline predicts the mean ETA of the Part A
training orders for every order. The success criterion is a reduction of at
least 30% in held-out test RMSE relative to that baseline.

This is an incremental report. Baseline RMSE, model comparisons, experiment
results, segment errors and model verification will be added after training.
No test-set metrics have been calculated for this milestone.

## 2. Feature engineering and leakage register

| Raw column | Decision | Reason |
| --- | --- | --- |
| order_id | Exclude | Identifier only; does not describe delivery conditions. |
| customer_id | Exclude | Identifier only; avoids memorising customer IDs. |
| restaurant_id | Transform, exclude raw ID | Join the fixed restaurant catalog and use the count from Part A training orders; unseen IDs get zero. |
| order_ts | Transform, exclude raw timestamp | Extract hour, peak flag (19–21 inclusive), sine and cosine. |
| city | Keep | Known delivery city. |
| items | Keep | Basket size known at prediction time. |
| order_value_inr | Keep | Basket value known at prediction time. |
| distance_km | Keep | Route distance estimate known at prediction time. |
| prep_time_min | Keep under explicit assumption | Treated as a kitchen estimate available before dispatch in this synthetic exercise, not realised preparation duration. If actual elapsed time is all that exists, exclude it and retrain. |
| rider_load | Keep under explicit assumption | Treated as the current rider assignment count at the prediction snapshot, not future workload. |
| weather | Keep | Current weather available at prediction time. |
| payment_mode | Keep | Payment method selected for the order. |
| promo_used | Keep | Promotion flag available at checkout. |
| delivery_time_min | Exclude | Regression target, unknown when the estimate is made. |
| cancelled | Exclude | Future order outcome. |
| refund_issued | Exclude | Post-outcome refund information. |
| is_value_outlier (Part A derived column) | Exclude | Redundant with basket value; avoids dependence on a separate precomputed flag. |

Restaurant cuisine, rating, average preparation time and price tier are joined
from the fixed synthetic catalog. Distance multiplied by a rain/heavy-rain
indicator is an interaction. Distance bands are short (up to 3 km), medium
(over 3 and up to 7 km) and long (over 7 km); missing distances remain missing
until preprocessing.

Each pipeline starts with `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`.
Restaurant counts are computed once from the Part A training set and contain no
target information, as permitted by the brief. All remaining preprocessing is
fitted inside each training fold: median imputation and standard scaling for
numeric features, mode imputation and one-hot encoding for categorical features.
Unknown categories are ignored. Linear-family models drop the first category
of each categorical feature to avoid redundant dummy columns with an intercept;
tree models can use full one-hot encoding.

The test set is reserved for reporting after model selection. Use the same
fixed ETA validation split for every validation RMSE and early-stopping fit.
