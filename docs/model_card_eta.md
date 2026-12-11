# Model card — ETA regression

## Intended use
Estimate delivery minutes at order time; use as an advisory estimate, not a guaranteed promise or basis for rider penalties.

## Model and training data
ElasticNet, selected using training validation. Artifact `models\eta_pipeline.joblib`; SHA-256 `7a9a36500e013de6cec6aab100b4a26117632e98d6d375f6fbaa6a069d8f6e28`.

Training data: 9,568 synthetic cleaned orders; held-out test: 2,392 orders; generator seed 2026, split seed 42. Training SHA-256: `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`. Raw inputs: restaurant_id, order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used. Both pipelines embed shared training-frequency features and fitted preprocessing. Prep time and rider load are assumed available as pre-dispatch estimates/snapshots; real availability must be verified. No real customer performance is established.

## Held-out overall metrics
| Orders | RMSE min | MAE min | R2 | Mean baseline RMSE | RMSE reduction |
| --- | --- | --- | --- | --- | --- |
| 2392 | 4.920069 | 3.536703 | 0.888721 | 14.749624 | 0.666428 |

## City segments
| City | Orders | RMSE min | MAE min | R2 |
| --- | --- | --- | --- | --- |
| Bengaluru | 518 | 4.628102 | 3.477388 | 0.896786 |
| Delhi | 450 | 4.740012 | 3.370219 | 0.887058 |
| Hyderabad | 426 | 4.934164 | 3.420457 | 0.895198 |
| Mumbai | 525 | 4.821524 | 3.557727 | 0.889493 |
| Pune | 473 | 5.463996 | 3.841411 | 0.875342 |

## Distance segments
| Distance segment | Orders | RMSE min | MAE min |
| --- | --- | --- | --- |
| Short <=3 km | 950 | 3.601036 | 2.822302 |
| Medium >3 to 7 km | 1021 | 4.202344 | 3.345739 |
| Long >7 km | 330 | 5.581928 | 4.345440 |
| Missing distance | 91 | 13.776705 | 10.204533 |

## Limitations and ethics
Synthetic distribution, missing inputs, possible new restaurants, changing weather and unverified feature availability. A point estimate is not a calibrated prediction interval. Monitor errors by region and route; communicate uncertainty, do not penalize riders, and allow human escalation. Revalidate on recent real labeled data before deployment.
