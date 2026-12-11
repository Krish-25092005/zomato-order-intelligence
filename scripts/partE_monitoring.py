"""Exactly 200 successful simulated requests; report only this run's logs."""
import json
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app
from src.features import RAW_INPUTS
from mlops.reporting import REPORT,LOG,update,table

def main():
    rows=pd.read_csv('data/test.csv').dropna(subset=RAW_INPUTS).sample(n=100,random_state=42)
    payloads=json.loads(rows[RAW_INPUTS].to_json(orient='records'))
    with TestClient(app) as client:
        path=Path(app.state.monitor.path)
        offset=path.stat().st_size if path.exists() else 0
        for i,payload in enumerate(payloads,1):
            for endpoint in ('/predict/eta','/predict/cancel-risk'):
                r=client.post(endpoint,json=payload)
                assert r.status_code==200,(endpoint,r.status_code,r.text)
            if i%20==0: print(f'{i*2}/200 requests completed',flush=True)
        s=app.state.monitor.snapshot()
        assert s['total_predictions']==200 and s['total_errors']==0 and s['cancel_window_count']==100 and s['latency_count']==200,s
        with path.open('rb') as f:
            f.seek(offset); raw=f.read().decode('utf-8').splitlines()
        records=[json.loads(line) for line in raw]
        allowed={'timestamp','model_version','endpoint','prediction','confidence','confidence_kind','flag','latency_ms','status_code'}
        assert len(records)==200 and all(set(r)==allowed and r['status_code']==200 for r in records)
        assert sum(r['endpoint']=='/predict/cancel-risk' for r in records)==100
        assert abs(sum(r['flag'] for r in records if r['flag'] is not None)/100-s['cancel_flag_share_last_100'])<1e-12
    print(json.dumps(s,indent=2)); print('200-REQUEST MONITORING PASSED; 20 sample JSON lines recorded in verification log.')
    body='## E4. Structured logging and monitoring\n\n100 complete held-out orders sampled with seed 42, each sent to both prediction endpoints using TestClient. The process-local counter counts successful predictions and errors; the gauge tracks the last 100 cancellation flags; latency percentiles cover the current run only. No concurrent requests or LLM calls are included.\n\n'+table(['Metric','Value'],[(k,f'{v:.6f}' if isinstance(v,float) else v) for k,v in s.items()])+'\n\nP99 reveals slow-tail requests that an average can hide, which matters for user-facing latency targets. The measurements are local sequential simulation results, not production throughput. Confidence values are proxies, not calibrated certainty.\n\nThe following 20 records are from this run only; no raw bodies or identifiers are logged.\n\n```jsonl\n'+'\n'.join(raw[:20])+'\n```'
    update(REPORT,'E4-monitoring',body); update(LOG,'E4-monitoring',body)

if __name__=='__main__': main()
