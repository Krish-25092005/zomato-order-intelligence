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
