"""Tasks D2-D4: measure retrieval, choose guardrail and generate golden answers."""
import json
from app.llm import ROOT, settings
from app.retrieval import CONFIG, METHODS, config, Retriever, indexed_text, tokens
from app.rag import answer_details, REFUSAL
from scripts.partD_triage import table

REPORT = ROOT/'reports/partD_support_assistant.md'
MARKER = '## 2. Retrieval index'


def rank_of(ranking, expected):
    return next((i for i,(k,_) in enumerate(ranking,1) if k==expected),None)


def measure(ranks):
    return (sum(r is not None and r<=3 for r in ranks)/len(ranks), sum(1/r if r else 0 for r in ranks)/len(ranks))


def main():
    original=REPORT.read_text(encoding='utf-8')
    assert '## 1. Prompt-engineered ticket triage' in original
    c=config(); info=c['index']
    r=Retriever(c['embedding_mode'],c['rerank_mode'])
    golden=json.loads((ROOT/'data/golden_set.json').read_text(encoding='utf-8'))
    oos=json.loads((ROOT/'data/oos_questions.json').read_text(encoding='utf-8'))
    assert len(golden)==16 and len(oos)==8 and len({x['question'] for x in golden+oos})==24
    assert sum(x['domain']=='near' for x in oos)>=3 and sum(x['domain']=='far' for x in oos)>=3
    assert all(x['expected_doc_id'] in r.docs for x in golden)
    print('Index count:',r.collection.count(),'; embedding dimension:',r.encoder.dim,flush=True)
    filtered=r.dense('When will I get my refund?', 'RF')
    assert filtered and all(k.split('-')[1]=='RF' for k,_ in filtered)
    print('Metadata filtered refund query:',filtered,flush=True)
    names={'dense':'Dense (MiniLM)' if c['embedding_mode']=='minilm' else 'Dense stand-in (TF-IDF cosine)', 'bm25':'BM25','hybrid':'Hybrid RRF','reranked':'Cross-encoder re-ranked' if c['rerank_mode']=='cross_encoder' else 'Re-ranked (identical to hybrid; unavailable)'}
    lines=[MARKER,'',f"Embedding backend: {c['embedding_model'] or 'TF-IDF cosine stand-in'}. Dimension: {info['dimension']}. Documents and queries use the same encoder. Maximum document vector norm error: {info['max_norm_error']:.9g} (tolerance 1e-6).",'',f"Fallback reasons: embedding={c.get('embedding_fallback_reason')}; re-ranker={c.get('rerank_fallback_reason')}.",'',f"Maximum raw policy length: {info['max_text_length']} characters; maximum indexed string length: {info['max_indexed_length']} characters. Recursive character splitter (300 characters): {info['text_chunks']} raw chunks, {info['indexed_chunks']} ID-prefixed chunks. Each self-contained policy is one chunk; splitting would separate conditions from the corresponding entitlement.",'',f"Persisted cosine Chroma collection count: {r.collection.count()}. The same indexed strings '<doc_id>: <text>' are used for all retrievers and dense threshold checks. Similarity = 1 - cosine distance. Metadata category is the two letters after ZPOL-.",'', 'Metadata-filtered query: When will I get my refund? (category=RF).','',table(['Policy ID','Cosine similarity','Indexed document'],[(k,f'{s:.8f}',indexed_text(k,r.docs[k])) for k,s in filtered]),'', 'Rebuild: `python scripts/partD_build_index.py` from repository root with PYTHONPATH set to the root. The Chroma folder is ignored by Git.','', '## 3. Retrieval strategy evaluation','', 'BM25 uses letter/digit regex tokens, positive scores only, k1=1.5 and b=0.75. Hybrid fuses the top 10 of dense and BM25 using RRF with k=60 and one-based ranks; absent documents contribute zero. Cross-encoder scores the hybrid top 10 and reorders them. Ties are broken by ascending policy ID.','']
    matrix=[]
    for i,g in enumerate(golden,1):
        rankings=r.rankings(g['question'])
        ranks={m:rank_of(rankings[m],g['expected_doc_id']) for m in METHODS}
        matrix.append(ranks)
        print(f'Golden {i:02d}/16: {g["expected_doc_id"]} {ranks}',flush=True)
    scores={m:measure([x[m] for x in matrix]) for m in METHODS}
    best=max(METHODS,key=lambda m:scores[m])
    c['best_retriever']=best
    lines += [table(['Question','Expected ID',*[names[m] for m in METHODS]],[(g['question'],g['expected_doc_id'],*[x[m] or 'miss' for m in METHODS]) for g,x in zip(golden,matrix)]),'',table(['Retriever','Hit Rate@3','MRR@10'],[(names[m],f'{scores[m][0]:.6f}',f'{scores[m][1]:.6f}') for m in METHODS]),'',f'Selected {names[best]}: highest Hit Rate@3, then MRR@10, then fixed method order (dense, BM25, hybrid, re-ranked). The 16-question set is used for selection, so these are development-set metrics, not independent generalization estimates.','', '### Retrieval failure analysis','']
    # Choose two distinct queries with failures when possible, else two worst-ranked queries.
    def severity(i): return max(matrix[i][m] or 11 for m in METHODS)
    worst=sorted(range(len(golden)),key=lambda i:(-severity(i),i))[:2]
    vocabulary = {
        'ZPOL-RF-01': 'never received / compensated versus missing items / refunds',
        'ZPOL-RF-02': 'money comes back versus refunded to the original payment method',
        'ZPOL-RF-03': 'started cooking versus preparation has started',
        'ZPOL-DL-01': 'food came later versus delivery exceeds promised arrival time',
        'ZPOL-DL-02': 'delivery partner not picking up calls versus rider cannot be reached',
        'ZPOL-PY-01': 'UPI and bank versus money debited and order not placed',
        'ZPOL-PY-02': 'pay cash / rupee versus cash on delivery / INR',
        'ZPOL-AC-01': 'personal data erased versus account deletion',
        'ZPOL-AC-02': 'mobile number linked to profile versus registered phone number',
        'ZPOL-QL-01': 'dal spoiled / complain versus food quality complaints',
        'ZPOL-QL-02': 'allergic to peanuts / kitchen versus declared allergy / restaurant',
        'ZPOL-PR-01': 'coupon codes versus promo code / stacking',
        'ZPOL-GC-04': 'exact policy identifier ZPOL-GC-04 is present in both strings',
        'ZPOL-RP-07': 'exact form identifier ZF-330 is present in both strings',
        'ZPOL-RP-09': 'weekday / payouts versus Tuesday / paid out',
        'ZPOL-PR-02': 'pay delivery fee / rupee versus free delivery / INR',
    }
    for i in worst:
        g=golden[i]; ranks=matrix[i]; failed=max(METHODS,key=lambda m:ranks[m] or 11)
        query=set(tokens(g['question'])); doc=set(tokens(indexed_text(g['expected_doc_id'],r.docs[g['expected_doc_id']])))
        exact=sorted(query&doc); absent=sorted(query-doc)
        fixes=[names[m] for m in METHODS if m!=failed and ranks[m] is not None and ranks[m]<=3]
        # Evidence-based lexical diagnosis: show exact shared and missing words, distinguish hypothesis from measured rank.
        cause=('The query has no exact token overlap with the policy, indicating vocabulary mismatch.' if not exact else 'The query contains terms absent from the expected policy; lexical mismatch or missing exact terms may explain the ranking. Dense and cross-encoder errors cannot be attributed to lexical overlap alone.')
        if severity(i)<=3:
            cause = 'All methods retrieved this policy in the top three; this is a lower-ranked example, not a top-three failure. ' + cause
        cause += ' Concrete vocabulary comparison: ' + vocabulary[g['expected_doc_id']] + '.'
        lines += [f"- Q{i+1}: {g['question']} Expected {g['expected_doc_id']}; {names[failed]} rank {ranks[failed] or 'miss'}. Shared tokens: {', '.join(exact) or 'none'}; query-only tokens: {', '.join(absent) or 'none'}. {cause} " + ('Top-3 recovery: '+', '.join(fixes)+'.' if fixes else 'No other retriever recovers this policy in the top 3; a validated synonym alias list or query rewrite could help.'),'']
    def similarity(q):
        dense=r.dense(q)
        return dense[0][1] if dense else 0.0
    gs=[similarity(g['question']) for g in golden]; os=[similarity(o['question']) for o in oos]
    sweep=[]
    for threshold in (.25,.30,.35,.40,.45,.50):
        ga=sum(s>=threshold for s in gs); ore=sum(s<threshold for s in os)
        sweep.append((threshold,ga,ore,(ga+ore)/24))
    selected=max(sweep,key=lambda row:(row[3],-row[0])); c['threshold']=selected[0]
    CONFIG.write_text(json.dumps(c,indent=2)+'\n',encoding='utf-8')
    print('Retrieval metrics:',scores,flush=True)
    print('Selected retriever:',best,flush=True)
    for t,ga,ore,rate in sweep: print(f'Threshold {t:.2f}: answered={ga}/16; refused={ore}/8; combined={rate:.6f}',flush=True)
    print('Selected threshold:',c['threshold'],flush=True)
    lines += ['## 4. Grounded answers and similarity guardrail','',f"Answer backend: {settings()['llm_backend']}. Context: top {c['context_k']} policies from {names[best]}; if dense similarity is below the threshold, refuse before generation with exactly: {REFUSAL}",'',table(['Threshold','Golden answered','Golden answered share','OOS refused','OOS refusal share','Combined correct-behaviour rate'],[(f'{t:.2f}',f'{ga}/16',f'{ga/16:.6f}',f'{ore}/8',f'{ore/8:.6f}',f'{rate:.6f}') for t,ga,ore,rate in sweep]),'',f'Selected threshold: {selected[0]:.2f}, combined rate {selected[3]:.6f}. Highest combined rate, ties choose lower threshold. Too high refuses legitimate questions; too low admits unsupported questions and increases hallucination risk. Passing the threshold measures admission, not answer correctness.','',table(['Out-of-scope question','Domain','Top dense similarity','Threshold action'],[(o['question'],o['domain'],f'{s:.8f}','refuse' if s<selected[0] else 'allow') for o,s in zip(oos,os)]),'', '### Golden-set answer generation','']
    answers=[]
    for i,(g,rankmap) in enumerate(zip(golden,matrix),1):
        a=answer_details(g['question'],r,c)
        assert a['threshold_refused']==(gs[i-1]<selected[0])
        if a['threshold_refused']: assert a['answer']==REFUSAL
        a.update(expected_doc_id=g['expected_doc_id'],expected_policy=r.docs[g['expected_doc_id']],retrieval_hit_at_3=rankmap[best] is not None and rankmap[best]<=3, ranks=rankmap)
        answers.append(a)
        print(f'Answer {i:02d}/16: {"REFUSED" if a["threshold_refused"] else "GENERATED"}',flush=True)
    lines += [table(['Question','Expected ID','Retrieved IDs','Dense similarity','Threshold action','Answer'],[(a['question'],a['expected_doc_id'],', '.join(a['retrieved_doc_ids']),f"{a['dense_similarity']:.8f}",'refuse' if a['threshold_refused'] else 'allow',a['answer']) for a in answers]),'', 'These are raw D4 answers before D5 input/output safety integration. D6 evaluates the integrated assistant.','']
    (ROOT/'experiments/rag_golden_answers.json').write_text(json.dumps(answers,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    # Preserve triage; rerunning D2-D4 intentionally replaces later sections, which must be regenerated.
    REPORT.write_text(original.split(MARKER,1)[0].rstrip()+'\n\n'+'\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved:',REPORT.name,'and experiments/rag_golden_answers.json',flush=True)
    print('PART D TASKS 2-4 COMPLETE. All assertions passed.')


if __name__=='__main__': main()
