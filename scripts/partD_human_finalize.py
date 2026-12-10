"""Compute real human/judge agreement after the user completes eight blind scores."""
import csv
import json
from statistics import mean
from app.llm import ROOT
from scripts.partD_triage import table

EXP=ROOT/'experiments'
REPORT=ROOT/'reports/partD_support_assistant.md'
MARKER='### Human versus judge accuracy'


def main():
    with (EXP/'support_human_scores.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==8 and [int(r['question_id']) for r in rows]==list(range(1,9)), 'Use the eight fixed question IDs 1–8.'
    if not all(r['human_accuracy'].strip() in ('1','2','3','4','5') for r in rows):
        raise ValueError('Enter your own integer accuracy score 1–5 for each of the eight questions first.')
    judged=json.loads((EXP/'support_judge_results.json').read_text(encoding='utf-8'))
    scores={r['question_id']:r['scores']['accuracy']['score'] for r in judged['rows']}; assert len(scores)==16
    comparison=[]
    for r in rows:
        i=int(r['question_id']); h=int(r['human_accuracy']); j=scores[i]; comparison.append((i,h,j,abs(h-j)))
    mad=mean(x[3] for x in comparison); share=mean(x[3]<=1 for x in comparison)
    text=REPORT.read_text(encoding='utf-8'); assert MARKER in text
    lines=[MARKER,'','Eight fixed first golden questions, scored by the project author using the blind review worksheet. The comparison is descriptive; the judge is not an independent ground-truth source.','',table(['Question ID','Human accuracy','Judge accuracy','Absolute difference'],comparison),'',f'Mean absolute difference: {mad:.6f}. Share within one point: {share:.6f} ({sum(x[3]<=1 for x in comparison)}/8).','']
    REPORT.write_text(text.split(MARKER,1)[0].rstrip()+'\n\n'+'\n'.join(lines)+'\n',encoding='utf-8')
    print('Human scores:',[x[1] for x in comparison]); print('Judge scores:',[x[2] for x in comparison]); print(f'Mean absolute difference: {mad:.6f}'); print(f'Share within one point: {share:.6f}'); print('PART D HUMAN EVALUATION COMPLETE. All assertions passed.')

if __name__=='__main__': main()
