"""Part E7: verify existing evidence and complete README without retraining."""
import json
import re
import subprocess
from pathlib import Path
from statistics import mean
import pandas as pd
from mlops.reporting import REPORT,LOG,update,table

README=Path('README.md')
COMMANDS=[
('python data/generate_data.py','orders.csv rows: 12400; 12000 unique; 400 duplicates'),
('python scripts/partA_clean_and_audit.py','All post-cleaning assertions passed; 11960 clean rows'),
('python scripts/partB_feature_checks.py','Feature leakage, missing values and full-rank checks passed.'),
('python scripts/partB_eta.py --jobs 2','TRAINING COMPLETE. No test data loaded or used.'),
('python scripts/partB_eta_finalize.py','FINAL REPORTING COMPLETE. No model selection used test data.'),
('python scripts/partB_cancel.py','TRAINING-ONLY COMPARISON COMPLETE. No test data loaded.'),
('python scripts/partB_cancel_diagnostics.py','CANCELLATION DIAGNOSTICS COMPLETE. All assertions passed.'),
('python scripts/partB_neural.py','NEURAL TRAINING COMPLETE. No test data loaded.'),
('python scripts/partB_neural_finalize.py','NEURAL FINAL COMPARISON COMPLETE. No retraining or threshold tuning performed.'),
('python scripts/partC_segments_anomalies.py','PART C TASKS 1–4 COMPLETE. All assertions passed.'),
('python scripts/partC_recommender.py','PART C TASK 5 COMPLETE. All assertions passed.'),
('python scripts/partD_triage.py --backend qwen','PART D TASK 1 COMPLETE. All assertions passed.'),
('python scripts/partD_build_index.py','INDEX BUILD COMPLETE. Dimension and unit-length assertions passed.'),
('python scripts/partD_rag_eval.py','PART D TASKS 2-4 COMPLETE. All assertions passed.'),
('python scripts/partD_guardrails_eval.py','PART D TASK 5 AND AUTOMATED TASK 6 COMPLETE. Human scoring remains pending.'),
('python scripts/partD_human_finalize.py','PART D HUMAN EVALUATION COMPLETE. All assertions passed.'),
('python tests/api_checks.py','ALL API CHECKS PASSED.'),
('python -m mlops.pipeline_gates','RELEASE PASS; exit status=0'),
('python -m mlops.pipeline_gates --fail-demo','RELEASE FAIL; exit status=1 (intentional)'),
('python scripts/partE_monitoring.py','200-REQUEST MONITORING PASSED; 20 sample JSON lines recorded in verification log.'),
('python -m mlops.drift','DRIFT CHECKS PASSED. Both comparison tables saved.'),
('python scripts/partE_responsible_ai.py','RESPONSIBLE AI COMPLETE. All assertions passed.'),
('python scripts/partE_finalize_docs.py','FINAL DOCUMENTATION CHECKS PASSED.')]

def block(text,key):
    a=f'<!-- BEGIN {key} -->'; b=f'<!-- END {key} -->'; assert text.count(a)==text.count(b)==1,key
    return text.split(a,1)[1].split(b,1)[0]

def main():
    report=REPORT.read_text(encoding='utf-8'); log=LOG.read_text(encoding='utf-8')
    assert 'ALL API CHECKS PASSED.' in log,'Add actual API output to verification log'
    assert 'RELEASE PASS; exit status=0' in block(report,'E3-pass')
    assert 'RELEASE FAIL; exit status=1' in block(report,'E3-fail') and "['items']" in block(report,'E3-fail')
    mon=block(report,'E4-monitoring'); assert '| total_predictions | 200 |' in mon and '| total_errors | 0 |' in mon
    sample=mon.split('```jsonl\n',1)[1].split('\n```',1)[0].splitlines(); assert len(sample)==20
    allowed={'timestamp','model_version','endpoint','prediction','confidence','confidence_kind','flag','latency_ms','status_code'}
    assert all(set(json.loads(x))==allowed for x in sample)
    drift=block(report,'E5-drift'); assert all(drift.count('| '+c+' | model feature |')==2 for c in ['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used','weather'])
    e6=block(report,'E6'); assert '### Human oversight' in e6 and '### Privacy classification' in e6
    for p in ['docs/model_card_eta.md','docs/model_card_cancel_risk.md','docs/decisions.md','Dockerfile','.dockerignore','.gitignore','requirements.txt']:
        assert Path(p).is_file(),p
    for p in ['models/eta_pipeline.joblib','models/cancel_pipeline.joblib','models/cancel_mlp.pt']:
        assert 0<Path(p).stat().st_size<25_000_000,p
    for cmd,_ in COMMANDS:
        parts=cmd.split(); p=parts[1]
        if p.endswith('.py'): assert Path(p).is_file(),p
    history=subprocess.check_output(['git','log','main','--format=%ad%x09%s','--date=short'],text=True,encoding='utf-8').splitlines()
    relevant=[line.split('\t',1) for line in history if '2026-12-01'<=line.split('\t',1)[0]<='2026-12-20']
    meaningful=[(d,m) for d,m in relevant if len(re.findall(r'[A-Za-z]+',m))>=5]
    days=len({d for d,m in meaningful}); assert len(meaningful)>=12 and days>=8,(len(meaningful),days)
    # Preserve actual score provenance: do not imply that AI suggestions are independent human grading.
    h=pd.read_csv('experiments/support_human_scores.csv'); j=json.loads(Path('experiments/support_judge_results.json').read_text(encoding='utf-8'))
    assert list(h.question_id)==list(range(1,9)) and h.human_accuracy.isin(range(1,6)).all()
    js={r['question_id']:r['scores']['accuracy']['score'] for r in j['rows']}; assert len(js)==16
    dif=[abs(int(r.human_accuracy)-js[int(r.question_id)]) for r in h.itertuples()]
    provenance='The original eight reviewer scores were suggested by ChatGPT using the reference-policy worksheet, not the individual Qwen judge scores. The submitted CSV retains those suggested values; independent human grading is not established by this record. Any later reviewer should personally assess the answers and document approval or corrections. This is AI-assisted reviewer agreement, not independent human validation.' if list(h.human_accuracy)==[2,3,4,2,2,1,2,2] else 'The score CSV differs from the original AI-suggested values. Document the actual reviewer and AI assistance before treating the scores as human evaluation.'
    dpath=Path('reports/partD_support_assistant.md'); dtext=dpath.read_text(encoding='utf-8')
    assert 'Mean absolute difference:' in dtext,'Run human evaluation finalizer first'
    old='Eight fixed first golden questions, scored by the project author using the blind review worksheet.'
    neutral='Eight fixed first golden questions, using scores entered in the reviewer worksheet.'
    if old in dtext: dpath.write_text(dtext.replace(old,neutral),encoding='utf-8')
    update(dpath,'review-provenance','### Reviewer score provenance\n\n'+provenance)
    # Fix the report generator's wording too, so reproduction never falsely asserts independent grading.
    hf=Path('scripts/partD_human_finalize.py'); hs=hf.read_text(encoding='utf-8')
    if old in hs: hf.write_text(hs.replace(old,neutral),encoding='utf-8')
    api='## E1–E2. API and packaging verification\n\nThe recorded local API run on 11 December passed all six endpoints, invalid items/weather (422), five held-out prediction comparisons (ETA max absolute difference 7.1054273576e-15; cancellation difference 0), and injection refusal. Uvicorn /health returned HTTP 200 and shutdown completed. Actual terminal evidence is in `docs/verification_log.md`. Docker CLI was unavailable; no container build/run was performed. The Dockerfile uses a Python slim base, installs pinned requirements before copying code and serves port 8000. Chroma storage and logs are excluded. Inside a container, support may refuse without the index and cached models; rebuild/provision these for support inference.'
    update(REPORT,'E1-E2',api)
    history_note=f'At this documentation run, main contains {len(meaningful)} qualifying commit messages on {days} distinct dates within 1–20 December 2026. Minimum 12 commits on eight days: PASS. Final push and fresh-clone reproduction must be verified separately.'
    update(REPORT,'E7','## E7. Version control and reproduction\n\n'+history_note+'\n\nThe README contains ordered reproduction commands and their expected success markers. See the verification log for actual run evidence.')
    update(LOG,'E7','### Final documentation and Git checks\n\n'+history_note+f'\n\nReviewer accuracy mean: {h.human_accuracy.mean():.6f}; mean absolute reviewer–judge difference: {mean(dif):.6f}; share within one point: {mean(d<=1 for d in dif):.6f}.\n\n'+provenance+'\n\nFinal fresh-clone reproduction remains a separate check.')
    s=README.read_text(encoding='utf-8')
    s=re.sub(r'<!-- BEGIN E-final -->.*?<!-- END E-final -->', '', s, flags=re.S).rstrip()+'\n'
    status='## Status\n\nParts A–E implemented. Local API, release gate demonstrations, monitoring, drift and model documentation are included. Final fresh-clone verification is pending. Docker execution was not tested. The support assistant is a synthetic experimental prototype, not production-ready.\n\n'
    if re.search(r'^## Status\s*$',s,re.M): s=re.sub(r'^## Status\s*\n.*?(?=^## |\Z)',lambda _:status,s,count=1,flags=re.M|re.S)
    else: s=s.rstrip()+'\n\n'+status
    README.write_text(s,encoding='utf-8')
    intro=r'''## Part E — Serving, MLOps and responsible AI

The six FastAPI endpoints serve the two saved pipelines and the guarded local support assistant. The API and offline prediction agreement passed the 1e-9 tolerance on five complete held-out rows. Docker was unavailable on the development machine; its image is untested. Release gates, 200-request monitoring and the original/shifted drift comparisons are recorded in `reports/partE_serving_and_responsible_ai.md` and `docs/verification_log.md`.

Fairness, privacy and proposed human oversight are in the Part E report; model cards and the risk register are under `docs/`. Cancellation scores are uncalibrated and must not trigger automatic cancellation or denial of service. The combined injection guard has high false positives; the small language model and judge can be unreliable. Reviewer score provenance is documented in the Part D report.

## Complete reproduction from repository root

Use Python 3.12 in a fresh virtual environment; run the following setup in PowerShell:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
$env:PYTHONPATH = "."
```

The free path uses local CPU Qwen2.5-0.5B-Instruct, MiniLM embeddings, the MS MARCO cross-encoder and ChromaDB; model downloads require network access on first use. No API key is required. Do not commit cached weights, ChromaDB storage, prediction logs or secrets. Run in a separate clone because the full reproduction regenerates reports, models and evaluation artifacts. The expected success markers below are not promises of bitwise identical LLM responses or latency on different environments.

Run these commands in the listed order. Stop and investigate unexpected failures; the deliberate failure demo is the one expected non-zero exit. After the guardrail script, read the newly produced blind worksheet and enter actual reviewer scores before the human finalizer. Re-running the guardrail script resets the score CSV, so do not silently reuse prior scores for changed answers. Document AI assistance and reviewer provenance. If the judge fails after answers are saved, use `python scripts/partD_guardrails_eval.py --resume-judge` after resolving the error.
'''
    cmd_table=table(['Command (run from root)','Expected result / marker'],[(f'`{c}`',r) for c,r in COMMANDS])
    tail='''

Run the API locally after rebuilding the Chroma index:

```powershell
$env:PYTHONPATH = "."
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `/docs` on localhost port 8000 for Swagger, or call `/health` and `/info`. The six routes are `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, `/support/ask`. The Dockerfile is included but container execution is not verified. Without cached model weights and the rebuilt index, container support can refuse rather than fabricate answers.

### Repository layout

- `data/`: original generator, generated files and split datasets.
- `src/`: cleaning, features and statistical audit.
- `scripts/`: ordered training, evaluation and documentation entry points.
- `models/`: saved ETA and cancellation pipelines, locked threshold and MLP checkpoint.
- `experiments/`: search logs, OOF predictions, threshold sweeps and support evaluation.
- `app/`, `guardrails/`, `prompts/`: API and support assistant.
- `mlops/`, `tests/`: release gates, drift, monitoring and API assertions.
- `reports/`, `docs/`: reports, model cards, decisions and verification evidence.

This repository contains synthetic data and is a learning project. Fresh-clone verification is tracked separately.
'''
    update(README,'E-final',intro+'\n\n'+cmd_table+tail)
    print(history_note); print('Required reports, 20 sample logs, both drift tables, model cards and model sizes: VERIFIED'); print('FINAL DOCUMENTATION CHECKS PASSED.')

if __name__=='__main__': main()
