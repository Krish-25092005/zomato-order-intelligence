"""Grounded answer generation. Safety orchestration is added in Task D5."""
from app.llm import ROOT, generate_text, settings
from app.retrieval import config, get_retriever, indexed_text

REFUSAL = "I don't have information about that. Please contact support."


def answer_details(question, retriever=None, cfg=None):
    r = retriever if retriever is not None else get_retriever()
    c = cfg if cfg is not None else config()
    dense = r.dense(question)
    similarity = dense[0][1] if dense else 0.0
    if similarity < c['threshold']:
        return {'question':question,'answer':REFUSAL,'threshold_refused':True,'dense_similarity':similarity,'retrieved_doc_ids':[],'context':''}
    ranking = r.rankings(question)[c['best_retriever']][:c.get('context_k',3)]
    if not ranking:
        return {'question':question,'answer':REFUSAL,'threshold_refused':False,'dense_similarity':similarity,'retrieved_doc_ids':[],'context':''}
    ids = [k for k,_ in ranking]
    context = '\n'.join(indexed_text(k,r.docs[k]) for k in ids)
    prompt = (ROOT/'prompts/rag_answer.txt').read_text(encoding='utf-8')
    if settings()['llm_backend']=='stub':
        response = r.docs[ids[0]]
    else:
        # Keep customer input in the user message, not the system role.
        system = prompt.split('{context}',1)[0].rstrip()+'\n'+context
        user = 'Question: '+question
        response = generate_text(system,user,max_new_tokens=96)
    return {'question':question,'answer':response,'threshold_refused':False,'dense_similarity':similarity,'retrieved_doc_ids':ids,'context':context}


def answer(question):
    return answer_details(question)['answer']
