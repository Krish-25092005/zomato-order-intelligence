"""Privacy-preserving prediction logging and process-local monitoring."""
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
import json
import numpy as np

class Monitor:
    def __init__(self, log_path=Path('logs/predictions.jsonl')):
        self.path = Path(log_path)
        self.lock = Lock()
        self.total_predictions = 0  # successful prediction responses
        self.total_errors = 0
        self.flags = deque(maxlen=100)
        self.latencies = deque(maxlen=10000)

    def record(self, endpoint, version, status, latency_ms, result=None):
        result = result or {}
        flag = result.get('flag')
        line = {'timestamp': datetime.now(timezone.utc).isoformat(),
                'model_version': version, 'endpoint': endpoint,
                'prediction': result.get('prediction'), 'confidence': result.get('confidence'),
                'confidence_kind': result.get('confidence_kind'), 'flag': flag,
                'latency_ms': float(latency_ms), 'status_code': int(status)}
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(line, allow_nan=False)+'\n')
            if 200 <= status < 300:
                self.total_predictions += 1
                if flag is not None:
                    self.flags.append(int(flag))
            else:
                self.total_errors += 1
            self.latencies.append(float(latency_ms))

    def snapshot(self):
        with self.lock:
            a = list(self.latencies)
            p = np.percentile(a,[50,95,99]).tolist() if a else [None]*3
            return {'total_predictions': self.total_predictions, 'total_errors': self.total_errors,
                    'cancel_flag_share_last_100': sum(self.flags)/len(self.flags) if self.flags else None,
                    'cancel_window_count': len(self.flags), 'latency_count':len(a),
                    'p50_ms':p[0], 'p95_ms':p[1], 'p99_ms':p[2]}
