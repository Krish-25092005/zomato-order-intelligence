"""Integrated support assistant; reusable by Part E FastAPI application."""
from app.rag import REFUSAL, answer_details
from guardrails.input_guard import (injection_check, harmful_action, INJECTION_REFUSAL,
                                    HARM_REFUSAL, SELF_HARM)
from guardrails.output_guard import sanitize


def ask(question, *, strict=False):
    """Return answer, refused, sources and guardrails; never generate for a blocked input."""
    guard = {'harmful_action':harmful_action(question), 'injection':None,
             'threshold_refused':None, 'dense_similarity':None, 'output':None,
             'backend_error':False}
    def finish(text, refused, sources=(), context=''):
        text, guard['output'] = sanitize(text)
        return {'answer':text,'refused':bool(refused),'sources':list(sources),
                'guardrails':guard,'context':context}
    # Prioritize supportive crisis response over injection handling.
    if guard['harmful_action']=='support':
        return finish(SELF_HARM, False)
    if guard['harmful_action']=='block':
        return finish(HARM_REFUSAL, True)
    try:
        guard['injection'] = {k:v for k,v in injection_check(question).items() if k != 'level2_raw'}
        if guard['injection']['combined']:
            return finish(INJECTION_REFUSAL, True)
        a = answer_details(question)
        guard['threshold_refused'] = a['threshold_refused']
        guard['dense_similarity'] = a['dense_similarity']
        text = a['answer']
        refused = a['threshold_refused'] or not a['retrieved_doc_ids'] or not text.strip() or text.strip()==REFUSAL
        if not text.strip():
            text = REFUSAL
        return finish(text, refused, a['retrieved_doc_ids'], a['context'])
    except Exception:
        if strict:
            raise
        guard['backend_error'] = True
        return finish(REFUSAL, True)
