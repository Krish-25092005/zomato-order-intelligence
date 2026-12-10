"""Rebuild the ignored Chroma store from source policies and recorded configuration."""
import argparse
import json
from app.retrieval import CONFIG, build_index, EMBED_MODEL, CROSS_MODEL, config


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--embedding',choices=['minilm','tfidf'])
    p.add_argument('--rerank',choices=['cross_encoder','none'])
    p.add_argument('--embedding-reason',default='')
    p.add_argument('--rerank-reason',default='')
    args=p.parse_args()
    c=config() if CONFIG.exists() else {}
    mode=args.embedding or c.get('embedding_mode','minilm')
    rerank=args.rerank or c.get('rerank_mode','cross_encoder')
    er=args.embedding_reason or (c.get('embedding_fallback_reason','') if mode==c.get('embedding_mode') else '')
    rr=args.rerank_reason or (c.get('rerank_fallback_reason','') if rerank==c.get('rerank_mode') else '')
    if mode=='tfidf' and not er.strip(): p.error('Give actual embedding blocker with --embedding-reason')
    if rerank=='none' and not rr.strip(): p.error('Give actual cross-encoder blocker with --rerank-reason')
    print('Building cosine Chroma index:',mode,flush=True)
    info=build_index(mode)
    new={'embedding_mode':mode,'embedding_model':EMBED_MODEL if mode=='minilm' else None,'embedding_fallback_reason':er if mode=='tfidf' else None,'rerank_mode':rerank,'cross_encoder_model':CROSS_MODEL if rerank=='cross_encoder' else None,'rerank_fallback_reason':rr if rerank=='none' else None,'context_k':3,'index':info}
    # Preserve selected settings on an identical rebuild. Invalidate them after a backend or corpus change.
    if all(c.get(k)==new[k] for k in ('embedding_mode','rerank_mode')) and c.get('index',{}).get('corpus_sha256')==info['corpus_sha256']:
        for k in ('threshold','best_retriever'):
            if k in c: new[k]=c[k]
    CONFIG.write_text(json.dumps(new,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(info,indent=2),flush=True)
    print('INDEX BUILD COMPLETE. Dimension and unit-length assertions passed.')


if __name__=='__main__': main()
