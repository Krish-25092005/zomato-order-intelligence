# Model card — Cancellation risk

## Intended use
Prioritize voluntary confirmations and human review; never automatically cancel orders, deny service or penalize customers.

## Model and training data
Weighted XGBoost; selected by training cross-validation AP, threshold 0.61 locked from training OOF costs. Artifact `models\cancel_pipeline.joblib`; SHA-256 `c9e2eac9b85205f44e1f9d4d05d3029f2034b4db6a14e62644e601e3cbb785f0`.

Training data: 9,568 synthetic cleaned orders; held-out test: 2,392 orders; generator seed 2026, split seed 42. Training SHA-256: `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`. Raw inputs: restaurant_id, order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used. Both pipelines embed shared training-frequency features and fitted preprocessing. Prep time and rider load are assumed available as pre-dispatch estimates/snapshots; real availability must be verified. No real customer performance is established.

## Held-out overall metrics
| Orders | Positives | AP (PR-AUC) | ROC-AUC | Selection rate | Recall | FPR | Precision | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2392 | 157 | 0.334710 | 0.797350 | 0.159281 | 0.535032 | 0.132886 | 0.220472 | 1938 | 297 | 73 | 84 |

## City metrics
| City | Orders | Actual positives | Selection rate | TPR | FPR | Precision | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.164093 | 0.454545 | 0.144330 | 0.176471 | 15 | 70 | 18 | 415 |
| Delhi | 450 | 25 | 0.137778 | 0.560000 | 0.112941 | 0.225806 | 14 | 48 | 11 | 377 |
| Hyderabad | 426 | 29 | 0.159624 | 0.620690 | 0.125945 | 0.264706 | 18 | 50 | 11 | 347 |
| Mumbai | 525 | 29 | 0.175238 | 0.620690 | 0.149194 | 0.195652 | 18 | 74 | 11 | 422 |
| Pune | 473 | 41 | 0.156448 | 0.463415 | 0.127315 | 0.256757 | 19 | 55 | 22 | 377 |

Demographic parity difference (max minus min selection rate): 0.037460. Equal-opportunity difference (max minus min TPR): 0.166144. Selection ratio (min/max): 0.786232; FLAGGED below 0.80.

City positive counts range from 25 to 41. These are small synthetic subgroups; rates can change substantially with a few orders. A ratio above 0.80 would not prove fairness, and a ratio below it is a review signal, not proof of discrimination. City is a geographic proxy, not a measured protected attribute. Mitigation: validate reweighting underrepresented city/class combinations on new labeled data; it may reduce disparities but worsen overall AP, calibration or intervention cost. Do not choose new thresholds using this test set.

## Human oversight
| OOF score band | Proposed action | Orders | Actual positives | Actual negatives | Orders per 1000 | If unflagged: FN cost INR/1000 | If flagged: FP cost INR/1000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| < 0.50 | No action | 7157 | 223 | 6934 | 748.014 | 2796.82 | 10870.61 |
| 0.50 to < 0.61 | Proactive confirmation message | 963 | 83 | 880 | 100.648 | 1040.97 | 1379.60 |
| >= 0.61 | Human support call | 1448 | 320 | 1128 | 151.338 | 4013.38 | 1768.39 |

The upper boundary 0.61 is the locked minimum-cost training OOF threshold; the lower boundary 0.50 is a comparison point from the same sweep, used to define a tentative low-friction review band. Binary proxy costs per 1,000 at 0.50 and 0.61: INR 5944.816054 and INR 5606.187291. Costs are based on INR 120 per false negative and INR 15 per false positive, not on actual messages or calls. The middle band trades extra contact workload against potentially missed cancellations. If treated as flagged, its FP proxy applies; if unflagged, its FN proxy applies. Actual message/call staffing costs and prevented cancellations are unknown. Volumes are descriptive OOF estimates, not guaranteed future counts; validate intervention effectiveness and opt-outs before deployment. No automatic cancellation, payment denial or punishment based on risk score.

## Limitations and ethics
Rare positives; weighted model scores are not calibrated real cancellation probabilities. Associations are not causal. False positives create unnecessary friction and false negatives miss support opportunities. Monitor drift and fairness, minimize data, use opt-outs and appeal routes, and require human review before consequential actions.
