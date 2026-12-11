# Decision records and risk register

| Context | Decision | Consequence |
| --- | --- | --- |
| Delivery model comparison | Select ElasticNet using training validation | Simple model, low measured error; nonlinear effects may remain. |
| Rare cancellations and asymmetric costs | Weighted XGBoost and training OOF cost threshold | Better prioritization; uncalibrated scores and false positives require oversight. |
| Training-serving skew | Embed shared feature engineering in saved pipelines | Consistent preprocessing; fixed restaurant catalog and availability assumptions require monitoring. |
| Local resource limits | CPU Qwen, MiniLM and Chroma; no paid APIs | Reproducible free path, but local generation and judging are imperfect. |
| Injection defense | Combine keyword and LLM guards with OR | All ten test attacks detected; five of ten benign messages blocked. |
| Logging privacy | Omit identifiers and raw bodies | Less tracking risk; individual incident linkage is limited. |
| Docker command unavailable | Commit Dockerfile and test locally with Uvicorn | Container execution remains unverified. |

## Risk register

| Risk | Impact | Mitigation / owner |
| --- | --- | --- |
| Geographic disparities and small subgroup counts | Unequal customer friction | ML owner: validate group rates on new data and review reweighting. |
| Uncalibrated weighted scores | Misleading risk interpretation | ML owner: calibration assessment on independent labeled data. |
| Guard false positives or missed attacks | Refusals or unsafe responses | Support owner: review errors, independent security tests, escalation. |
| Hallucinations and unreliable judge | Incorrect policy advice | Support owner: human audit, grounded citations and escalation; no automated financial commitments. |
| Drift or unavailable features | Degraded predictions | ML owner: release gates, drift monitoring and data-quality checks. |
| Sensitive or linkable logs | Privacy exposure | Service owner: data minimization, restricted access and retention. |
| Untested container and remote dependencies | Reproduction failure | Engineer: fresh-clone local verification; container build when available. |
