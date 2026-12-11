# Part E — Serving, MLOps and Responsible AI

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
## E6. Responsible AI

### Fairness on held-out test data

Locked threshold: 0.61. Selection rate is flagged/total; TPR is TP/actual positives; FPR is FP/actual negatives; precision is TP/flagged.

| City | Orders | Actual positives | Selection rate | TPR | FPR | Precision | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.164093 | 0.454545 | 0.144330 | 0.176471 | 15 | 70 | 18 | 415 |
| Delhi | 450 | 25 | 0.137778 | 0.560000 | 0.112941 | 0.225806 | 14 | 48 | 11 | 377 |
| Hyderabad | 426 | 29 | 0.159624 | 0.620690 | 0.125945 | 0.264706 | 18 | 50 | 11 | 347 |
| Mumbai | 525 | 29 | 0.175238 | 0.620690 | 0.149194 | 0.195652 | 18 | 74 | 11 | 422 |
| Pune | 473 | 41 | 0.156448 | 0.463415 | 0.127315 | 0.256757 | 19 | 55 | 22 | 377 |

Demographic parity difference (max minus min selection rate): 0.037460. Equal-opportunity difference (max minus min TPR): 0.166144. Selection ratio (min/max): 0.786232; FLAGGED below 0.80.

City positive counts range from 25 to 41. These are small synthetic subgroups; rates can change substantially with a few orders. A ratio above 0.80 would not prove fairness, and a ratio below it is a review signal, not proof of discrimination. City is a geographic proxy, not a measured protected attribute. Mitigation: validate reweighting underrepresented city/class combinations on new labeled data; it may reduce disparities but worsen overall AP, calibration or intervention cost. Do not choose new thresholds using this test set.

### Privacy classification of original generated data

| File | Field/key | Classification | Reason |
| --- | --- | --- | --- |
| orders.csv | order_id | Direct identifier | Unique person, order or case linkage key; treat as identifying even when it is an indirect real-world identity link. |
| orders.csv | customer_id | Direct identifier | Unique person, order or case linkage key; treat as identifying even when it is an indirect real-world identity link. |
| orders.csv | restaurant_id | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | order_ts | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | city | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | items | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | order_value_inr | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | distance_km | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | prep_time_min | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | rider_load | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | weather | Non-identifying | Context, catalog attribute or public policy key; linkage risk can increase in combination. |
| orders.csv | payment_mode | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | promo_used | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | delivery_time_min | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | cancelled | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| orders.csv | refund_issued | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| restaurants.csv | restaurant_id | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| restaurants.csv | cuisine | Non-identifying | Context, catalog attribute or public policy key; linkage risk can increase in combination. |
| restaurants.csv | rating | Non-identifying | Aggregate restaurant rating, not an individual rating. |
| restaurants.csv | avg_prep_min | Non-identifying | Context, catalog attribute or public policy key; linkage risk can increase in combination. |
| restaurants.csv | price_tier | Non-identifying | Context, catalog attribute or public policy key; linkage risk can increase in combination. |
| customers.csv | customer_id | Direct identifier | Unique person, order or case linkage key; treat as identifying even when it is an indirect real-world identity link. |
| customers.csv | city | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| customers.csv | monthly_orders | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| customers.csv | avg_order_value_inr | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| customers.csv | promo_share | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| customers.csv | late_night_share | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| interactions.csv | user_id | Direct identifier | Unique person, order or case linkage key; treat as identifying even when it is an indirect real-world identity link. |
| interactions.csv | restaurant_id | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| interactions.csv | rating | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| tickets.csv | ticket_id | Direct identifier | Unique person, order or case linkage key; treat as identifying even when it is an indirect real-world identity link. |
| tickets.csv | text | Direct identifier | Unstructured customer text may contain names, contacts or account details in real data; conservative classification. |
| tickets.csv | category | Quasi-identifier | Could link or narrow individual records when combined with other information; includes sensitive order outcomes. |
| anomaly_truth.csv | order_id | Direct identifier | Unique person, order or case linkage key; treat as identifying even when it is an indirect real-world identity link. |
| help_center.json | doc_id | Non-identifying | Context, catalog attribute or public policy key; linkage risk can increase in combination. |
| help_center.json | text | Non-identifying | Static generic policy text, not customer records. |
| golden_set.json | expected_doc_id | Non-identifying | Context, catalog attribute or public policy key; linkage risk can increase in combination. |
| golden_set.json | question | Non-identifying | Fixed synthetic evaluation question; live user questions would be treated as potentially identifying free text. |

Pseudonymisation replaces identifiers with tokens but allows re-linkage using additional information. Anonymisation irreversibly removes reasonable means of re-identification. All source data are synthetic; classification is conservative for an equivalent real deployment. Prediction logs omit identifiers entirely rather than pseudonymising them: aggregate latency, output and model version suffice, while persistent tokens would enable tracking. Restrict access, set retention limits, and treat timestamps and prediction records as potentially linkable. Do not log request bodies, support text, personal information or secrets.

### Human oversight

| OOF score band | Proposed action | Orders | Actual positives | Actual negatives | Orders per 1000 | If unflagged: FN cost INR/1000 | If flagged: FP cost INR/1000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| < 0.50 | No action | 7157 | 223 | 6934 | 748.014 | 2796.82 | 10870.61 |
| 0.50 to < 0.61 | Proactive confirmation message | 963 | 83 | 880 | 100.648 | 1040.97 | 1379.60 |
| >= 0.61 | Human support call | 1448 | 320 | 1128 | 151.338 | 4013.38 | 1768.39 |

The upper boundary 0.61 is the locked minimum-cost training OOF threshold; the lower boundary 0.50 is a comparison point from the same sweep, used to define a tentative low-friction review band. Binary proxy costs per 1,000 at 0.50 and 0.61: INR 5944.816054 and INR 5606.187291. Costs are based on INR 120 per false negative and INR 15 per false positive, not on actual messages or calls. The middle band trades extra contact workload against potentially missed cancellations. If treated as flagged, its FP proxy applies; if unflagged, its FN proxy applies. Actual message/call staffing costs and prevented cancellations are unknown. Volumes are descriptive OOF estimates, not guaranteed future counts; validate intervention effectiveness and opt-outs before deployment. No automatic cancellation, payment denial or punishment based on risk score.

### Model documentation

Model cards: `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`. Decision records and risk register: `docs/decisions.md`.
<!-- END E6 -->

<!-- BEGIN E1-E2 -->
## E1–E2. API and packaging verification

The recorded local API run on 11 December passed all six endpoints, invalid items/weather (422), five held-out prediction comparisons (ETA max absolute difference 7.1054273576e-15; cancellation difference 0), and injection refusal. Uvicorn /health returned HTTP 200 and shutdown completed. Actual terminal evidence is in `docs/verification_log.md`. Docker CLI was unavailable; no container build/run was performed. The Dockerfile uses a Python slim base, installs pinned requirements before copying code and serves port 8000. Chroma storage and logs are excluded. Inside a container, support may refuse without the index and cached models; rebuild/provision these for support inference.
<!-- END E1-E2 -->

<!-- BEGIN E7 -->
## E7. Version control and reproduction

At this documentation run, main contains 19 qualifying commit messages on 8 distinct dates within 1–20 December 2026. Minimum 12 commits on eight days: PASS. Final push and fresh-clone reproduction must be verified separately.

The README contains ordered reproduction commands and their expected success markers. See the verification log for actual run evidence.
<!-- END E7 -->
