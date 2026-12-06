# Part B — Stage 1: Delivery-Time (ETA) Regression

## 1. Problem framing

Estimate `delivery_time_min`, a continuous target measured in minutes, from
information available at the prediction snapshot. This is supervised regression.
The headline metric is root mean squared error (RMSE, in minutes), which places
extra weight on large errors. The baseline predicts the mean ETA of the Part A
training orders for every order. The success criterion is a reduction of at
least 30% in held-out test RMSE relative to that baseline.

The training-only comparisons are recorded below. Held-out test results and the final saved pipeline are documented in sections 8–10.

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

## 3. Training-only model comparison

Five shuffled folds (seed 42) on non-imputed training data; preprocessing is fitted inside each fold. Every validation RMSE comes from the same fixed 80/20 ETA validation split (seed 42). CV and validation overlap and are not independent test estimates.

Training rows: 9568; fixed fit: 7654; validation: 1914. Training SHA-256: `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.

Select the best CV configuration per family except XGBoost, whose round count is selected by early stopping. Select the final family by lowest fixed validation RMSE among the seven family winners (excluding baseline). XGBoost CV is descriptive and conditional on the chosen round count. No held-out test rows were loaded.

| Model | Parameters | CV RMSE mean | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- | --- |
| Mean baseline | {} | 14.555099 | 0.291251 | 14.309301 |
| Linear Regression | {} | 4.793853 | 0.146522 | 4.789475 |
| KNN | {"n_neighbors": 13} | 7.009003 | 0.231456 | 6.985529 |
| Ridge | {"alpha": 1.9306977288832496} | 4.793826 | 0.146803 | 4.788683 |
| Lasso | {"alpha": 0.005179474679231213} | 4.792003 | 0.147707 | 4.783857 |
| ElasticNet | {"alpha": 0.005179474679231213, "l1_ratio": 0.8} | 4.793393 | 0.148471 | 4.783241 |
| Random Forest | {"max_depth": 14, "max_features": 0.7, "min_samples_leaf": 5, "n_estimators": 100} | 5.284079 | 0.137246 | 5.214529 |
| XGBoost | {"n_estimators": 178} | 4.937441 | 0.139348 | 4.907269 |

Locked selection: **ElasticNet** (`ETA-042`), `{"alpha": 0.005179474679231213, "l1_ratio": 0.8}`, validation RMSE 4.783241 min.

## 4. Linear and KNN regression

Full training design rank with intercept: 33/33.

| Largest coefficient | Coefficient | Interpretation (conditional, not causal) |
| --- | --- | --- |
| cat__weather_heavy_rain | 14.085049 | +14.0850 min for weather=heavy_rain versus clear, other transformed features fixed |
| num__distance_km | 10.990754 | +10.9908 min per training SD; +4.0535 min per original unit, other transformed features fixed |
| cat__weather_rain | 6.013152 | +6.0132 min for weather=rain versus clear, other transformed features fixed |

Baseline categories: city=Bengaluru, weather=clear, payment_mode=card, cuisine=Biryani, price_tier=1, distance_band=long.

| Model | Parameters | CV RMSE mean | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- | --- |
| KNN | {"n_neighbors": 3} | 7.665823 | 0.160605 | 7.653994 |
| KNN | {"n_neighbors": 5} | 7.276144 | 0.192178 | 7.233531 |
| KNN | {"n_neighbors": 7} | 7.127571 | 0.228682 | 7.119949 |
| KNN | {"n_neighbors": 9} | 7.054588 | 0.224044 | 7.008157 |
| KNN | {"n_neighbors": 11} | 7.011310 | 0.223402 | 6.987235 |
| KNN | {"n_neighbors": 13} | 7.009003 | 0.231456 | 6.985529 |
| KNN | {"n_neighbors": 15} | 7.012979 | 0.234051 | 6.944333 |
| KNN | {"n_neighbors": 17} | 7.016391 | 0.235685 | 6.948743 |
| KNN | {"n_neighbors": 19} | 7.016991 | 0.244831 | 6.925429 |
| KNN | {"n_neighbors": 21} | 7.029608 | 0.242356 | 6.913707 |
| KNN | {"n_neighbors": 23} | 7.040691 | 0.235398 | 6.933281 |
| KNN | {"n_neighbors": 25} | 7.053297 | 0.236915 | 6.929736 |
| KNN | {"n_neighbors": 27} | 7.076281 | 0.237325 | 6.945479 |
| KNN | {"n_neighbors": 29} | 7.086149 | 0.236905 | 6.951862 |
| KNN | {"n_neighbors": 31} | 7.102926 | 0.237488 | 6.970975 |

## 5. Regularisation

Eight logarithmically spaced alpha values from 0.0001 to 100; ElasticNet uses three L1 ratios.

| Model | Parameters | CV RMSE mean | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- | --- |
| Ridge | {"alpha": 0.0001} | 4.793853 | 0.146522 | 4.789474 |
| Ridge | {"alpha": 0.0007196856730011522} | 4.793853 | 0.146522 | 4.789474 |
| Ridge | {"alpha": 0.005179474679231213} | 4.793852 | 0.146522 | 4.789472 |
| Ridge | {"alpha": 0.03727593720314938} | 4.793851 | 0.146527 | 4.789458 |
| Ridge | {"alpha": 0.2682695795279725} | 4.793842 | 0.146561 | 4.789357 |
| Ridge | {"alpha": 1.9306977288832496} | 4.793826 | 0.146803 | 4.788683 |
| Ridge | {"alpha": 13.89495494373136} | 4.795899 | 0.148524 | 4.786228 |
| Ridge | {"alpha": 100.0} | 4.864756 | 0.158133 | 4.831345 |
| Lasso | {"alpha": 0.0001} | 4.793786 | 0.146538 | 4.789336 |
| Lasso | {"alpha": 0.0007196856730011522} | 4.793431 | 0.146669 | 4.788480 |
| Lasso | {"alpha": 0.005179474679231213} | 4.792003 | 0.147707 | 4.783857 |
| Lasso | {"alpha": 0.03727593720314938} | 4.796757 | 0.151206 | 4.776146 |
| Lasso | {"alpha": 0.2682695795279725} | 5.153159 | 0.174625 | 5.101888 |
| Lasso | {"alpha": 1.9306977288832496} | 6.933962 | 0.162980 | 6.968351 |
| Lasso | {"alpha": 13.89495494373136} | 14.555099 | 0.291251 | 14.309301 |
| Lasso | {"alpha": 100.0} | 14.555099 | 0.291251 | 14.309301 |
| ElasticNet | {"alpha": 0.0001, "l1_ratio": 0.2} | 4.793820 | 0.146615 | 4.789185 |
| ElasticNet | {"alpha": 0.0001, "l1_ratio": 0.5} | 4.793808 | 0.146588 | 4.789245 |
| ElasticNet | {"alpha": 0.0001, "l1_ratio": 0.8} | 4.793796 | 0.146559 | 4.789302 |
| ElasticNet | {"alpha": 0.0007196856730011522, "l1_ratio": 0.2} | 4.793873 | 0.147185 | 4.787673 |
| ElasticNet | {"alpha": 0.0007196856730011522, "l1_ratio": 0.5} | 4.793648 | 0.146991 | 4.787913 |
| ElasticNet | {"alpha": 0.0007196856730011522, "l1_ratio": 0.8} | 4.793496 | 0.146797 | 4.788232 |
| ElasticNet | {"alpha": 0.005179474679231213, "l1_ratio": 0.2} | 4.804407 | 0.151171 | 4.788139 |
| ElasticNet | {"alpha": 0.005179474679231213, "l1_ratio": 0.5} | 4.797772 | 0.149922 | 4.784569 |
| ElasticNet | {"alpha": 0.005179474679231213, "l1_ratio": 0.8} | 4.793393 | 0.148471 | 4.783241 |
| ElasticNet | {"alpha": 0.03727593720314938, "l1_ratio": 0.2} | 4.997944 | 0.165582 | 4.944092 |
| ElasticNet | {"alpha": 0.03727593720314938, "l1_ratio": 0.5} | 4.922885 | 0.163727 | 4.876513 |
| ElasticNet | {"alpha": 0.03727593720314938, "l1_ratio": 0.8} | 4.841238 | 0.158490 | 4.805552 |
| ElasticNet | {"alpha": 0.2682695795279725, "l1_ratio": 0.2} | 5.799537 | 0.172161 | 5.684046 |
| ElasticNet | {"alpha": 0.2682695795279725, "l1_ratio": 0.5} | 5.590629 | 0.170418 | 5.494554 |
| ElasticNet | {"alpha": 0.2682695795279725, "l1_ratio": 0.8} | 5.355141 | 0.170674 | 5.285705 |
| ElasticNet | {"alpha": 1.9306977288832496, "l1_ratio": 0.2} | 9.332947 | 0.225935 | 9.152890 |
| ElasticNet | {"alpha": 1.9306977288832496, "l1_ratio": 0.5} | 8.752057 | 0.211051 | 8.605097 |
| ElasticNet | {"alpha": 1.9306977288832496, "l1_ratio": 0.8} | 7.819867 | 0.183970 | 7.749602 |
| ElasticNet | {"alpha": 13.89495494373136, "l1_ratio": 0.2} | 13.729405 | 0.280273 | 13.506999 |
| ElasticNet | {"alpha": 13.89495494373136, "l1_ratio": 0.5} | 14.123196 | 0.285173 | 13.898241 |
| ElasticNet | {"alpha": 13.89495494373136, "l1_ratio": 0.8} | 14.500424 | 0.304591 | 14.242163 |
| ElasticNet | {"alpha": 100.0, "l1_ratio": 0.2} | 14.555099 | 0.291251 | 14.309301 |
| ElasticNet | {"alpha": 100.0, "l1_ratio": 0.5} | 14.555099 | 0.291251 | 14.309301 |
| ElasticNet | {"alpha": 100.0, "l1_ratio": 0.8} | 14.555099 | 0.291251 | 14.309301 |

Lasso chosen parameters: `{"alpha": 0.005179474679231213}`; exact zero coefficients: 4.
Zeroed features: num__hour_sin, num__hour_cos, cat__city_Mumbai, cat__cuisine_Pizza.
L1 has a corner at zero, allowing exact zeros; Ridge L2 is smooth and generally shrinks rather than eliminates coefficients. A zeroed dummy implies no difference from its reference category, conditional on other features.

## 6. Tree ensembles

Random Forest OOB R-squared: 0.868033; fixed validation R-squared: 0.867176. OOB uses each tree’s out-of-bag rows; validation is outside the fixed fit partition.

| Impurity feature | Importance |
| --- | --- |
| num__distance_km | 0.501281 |
| num__prep_time_min | 0.132895 |
| cat__distance_band_long | 0.089218 |
| num__distance_rain | 0.061188 |
| cat__distance_band_short | 0.043019 |

| Permutation feature (encoded) | Mean RMSE increase | SD |
| --- | --- | --- |
| num__distance_km | 7.638259 | 0.084051 |
| num__prep_time_min | 2.948418 | 0.081891 |
| num__distance_rain | 1.296337 | 0.068155 |
| num__rider_load | 0.700140 | 0.046887 |
| num__peak_hour | 0.616787 | 0.052623 |

Impurity can favor features with many split points; permutation importance measures validation performance loss and may be diluted by correlated features.

XGBoost early stopping: cap 800, patience 25, best iteration 177 (zero-based), retained rounds 178. No early stopping in CV.

## 7. Experiment tracking

78 configurations logged, including all 20 random forest samples and all grid configurations. The reported fold SD uses population standard deviation. All non-FINAL experiment rows retain blank test metrics; section 8 contains final reporting.

## 8. Final held-out evaluation

Locked model: **ElasticNet**, source experiment `ETA-042`, parameters `{"alpha": 0.005179474679231213, "l1_ratio": 0.8}`. Refit on all 9568 non-imputed training orders; 2392 independent test orders used for reporting only.

| Metric | Value |
| --- | --- |
| Training-mean baseline prediction (min) | 53.916607 |
| Baseline test RMSE (min) | 14.749624 |
| Selected fixed validation RMSE (min) | 4.783241 |
| FINAL test RMSE (min) | 4.920069 |
| FINAL test MAE (min) | 3.536703 |
| FINAL test R-squared | 0.888721 |
| Test RMSE reduction (%) | 66.642752 |
| Required reduction (%) | 30 |
| Acceptance criterion | MET |

Random Forest reporting-only comparison (same 80% fixed-fit model): OOB R-squared 0.868033, validation R-squared 0.867176, test R-squared 0.867265. Neither this result nor the baseline test RMSE was used to select a model. Only the FINAL row has test metrics.

## 9. Residual and segment analysis

Residual = actual minus predicted ETA. Mean residual: -0.041034 min; sample residual standard deviation (ddof=1): 4.920926 min. Positive residuals indicate underestimation.

### By city

| City | Orders | RMSE (min) | Residual SD (min) |
| --- | --- | --- | --- |
| Bengaluru | 518 | 4.628102 | 4.632409 |
| Delhi | 450 | 4.740012 | 4.743106 |
| Hyderabad | 426 | 4.934164 | 4.939390 |
| Mumbai | 525 | 4.821524 | 4.826091 |
| Pune | 473 | 5.463996 | 5.459281 |

### By original distance

| Distance segment | Orders | RMSE (min) | Residual SD (min) |
| --- | --- | --- | --- |
| Short (<= 3 km) | 950 | 3.601036 | 3.602932 |
| Medium (> 3 and <= 7 km) | 1021 | 4.202344 | 4.197241 |
| Long (> 7 km) | 330 | 5.581928 | 5.586192 |
| Distance missing | 91 | 13.776705 | 13.825171 |

Missing original distances are excluded from the three bands and reported separately, even though the fitted pipeline imputes missing inputs.

Residual spread increases monotonically with distance (a widening pattern). Longer routes need more conservative ETA ranges.

On this synthetic test set, a typical estimate is off by about 3.54 minutes in absolute error; RMSE is 4.92 minutes and penalises larger misses. Communicate estimates as approximate, not guaranteed delivery times.

### Limitations

The data are synthetic, and the model assumes kitchen preparation estimates and rider workload are available at prediction time; real-world traffic, changing operational conditions and unavailable inputs could reduce accuracy. The least reliable city by RMSE is Pune (5.46 min) and the least reliable distance segment is Distance missing (13.78 min, n=91); segment sizes and synthetic conditions limit generalisation.

## 10. Saved pipeline and verification

Artifact: `models/eta_pipeline.joblib`; size 3504 bytes (0.003504 MB, limit 25 MB). SHA-256: `7a9a36500e013de6cec6aab100b4a26117632e98d6d375f6fbaa6a069d8f6e28`.

Training data SHA-256: `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`. The saved FunctionTransformer retains the training restaurant counts. The pipeline also depends on the committed restaurant catalog and importable `src/features.py`; run from repository root.

| Order ID | Predicted ETA (min) | Reloaded ETA (min) |
| --- | --- | --- |
| 100376 | 49.857560 | 49.857560 |
| 105045 | 56.953982 | 56.953982 |
| 105272 | 58.903656 | 58.903656 |
| 104708 | 35.201334 | 35.201334 |
| 101619 | 58.494951 | 58.494951 |

Maximum absolute prediction difference after reloading: 0 min (tolerance 1e-9). Never load a joblib or pickle model from an untrusted source; deserialization can execute arbitrary code.

Reproduce: run `python scripts/partB_eta.py --jobs 2` for training-only selection, then `python scripts/partB_eta_finalize.py` for final reporting. Run from repository root with PYTHONPATH set to the root.

