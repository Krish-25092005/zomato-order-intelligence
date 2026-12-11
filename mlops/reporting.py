"""Replace only our own generated Markdown sections on repeat execution."""
from pathlib import Path

REPORT = Path('reports/partE_serving_and_responsible_ai.md')
LOG = Path('docs/verification_log.md')

def update(path, key, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.read_text(encoding='utf-8') if path.exists() else ('# Part E — Serving, MLOps and Responsible AI\n' if path == REPORT else '# Verification log\n')
    start, end = f'<!-- BEGIN {key} -->', f'<!-- END {key} -->'
    block = f'{start}\n{body.strip()}\n{end}'
    if start in old:
        a = old.index(start); b = old.index(end, a) + len(end)
        new = old[:a] + block + old[b:]
    else:
        new = old.rstrip() + '\n\n' + block + '\n'
    path.write_text(new, encoding='utf-8')

def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |'] + ['| ' + ' | '.join(map(str,r)) + ' |' for r in rows])
