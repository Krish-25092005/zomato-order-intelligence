"""Part D policy retrieval. All retrievers index the same policy-ID-prefixed strings."""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from app.llm import ROOT
import numpy as np

EMBED_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
CROSS_MODEL = 'cross-encoder/ms-marco-MiniLM-L6-v2'
COLLECTION = 'zomato_policies'
CONFIG = ROOT / 'app/retrieval_config.json'
STORE = ROOT / 'chroma_store'
METHODS = ('dense', 'bm25', 'hybrid', 'reranked')


def tokens(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def policies():
    docs = json.loads((ROOT/'data/help_center.json').read_text(encoding='utf-8'))
    assert len(docs) == 18 and len({d['doc_id'] for d in docs}) == 18
    return {d['doc_id']: d['text'] for d in docs}


def indexed_text(doc_id, text):
    return f'{doc_id}: {text}'


def recursive_split(text, size=300, separators=('\n\n','\n',' ','')):
    """Recursive separator fallback; preserve short documents exactly."""
    if len(text) <= size:
        return [text]
    separator = separators[0]
    if not separator:
        return [text[i:i+size] for i in range(0, len(text), size)]
    if separator not in text:
        return recursive_split(text, size, separators[1:])
    pieces = text.split(separator)
    chunks, pending = [], ''
    for piece in pieces:
        candidate = pending + separator + piece if pending else piece
        if len(candidate) <= size:
            pending = candidate
        else:
            if pending:
                chunks.append(pending)
            if len(piece) > size:
                chunks.extend(recursive_split(piece, size, separators[1:]))
                pending = ''
            else:
                pending = piece
    if pending:
        chunks.append(pending)
    return chunks


def corpus_hash(docs):
    return hashlib.sha256(json.dumps(docs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def config():
    return json.loads(CONFIG.read_text(encoding='utf-8'))


class Encoder:
    def __init__(self, docs, mode):
        self.mode = mode
        if mode == 'minilm':
            import torch
            from sentence_transformers import SentenceTransformer
            torch.manual_seed(42)
            torch.set_num_threads(min(4, torch.get_num_threads()))
            self.model = SentenceTransformer(EMBED_MODEL, device='cpu', trust_remote_code=False)
            self.dim = self.model.get_sentence_embedding_dimension()
            assert self.dim == 384
        elif mode == 'tfidf':
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.model = TfidfVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False, norm='l2')
            self.model.fit([indexed_text(k,v) for k,v in docs.items()])
            self.dim = len(self.model.vocabulary_)
        else:
            raise ValueError(f'Unknown embedding mode: {mode}')

    def encode(self, texts):
        if self.mode == 'minilm':
            result = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        else:
            result = self.model.transform(texts).toarray()
        result = np.asarray(result, dtype=np.float32)
        assert result.shape == (len(texts), self.dim) and np.isfinite(result).all()
        return result


class BM25:
    def __init__(self, docs, k1=1.5, b=.75):
        self.ids = list(docs)
        self.counts = [Counter(tokens(indexed_text(k,v))) for k,v in docs.items()]
        self.lengths = np.array([sum(c.values()) for c in self.counts])
        self.avg = self.lengths.mean()
        self.k1, self.b = k1, b
        df = Counter(term for c in self.counts for term in c)
        self.idf = {t: math.log(1+(len(self.ids)-n+.5)/(n+.5)) for t,n in df.items()}

    def search(self, query, k=10):
        scores = np.zeros(len(self.ids))
        for term in tokens(query):
            tf = np.array([c[term] for c in self.counts])
            scores += self.idf.get(term, 0)*tf*(self.k1+1)/(tf+self.k1*(1-self.b+self.b*self.lengths/self.avg))
        return [(self.ids[i], float(scores[i])) for i in sorted(range(len(self.ids)), key=lambda i: (-scores[i], self.ids[i])) if scores[i]>0][:k]


def fuse(dense, sparse, k=60):
    scores = defaultdict(float)
    for ranking in (dense[:10], sparse[:10]):
        for rank, (doc_id, _) in enumerate(ranking,1):
            scores[doc_id] += 1/(k+rank)
    return sorted(scores.items(), key=lambda x: (-x[1],x[0]))[:10]


def client():
    import chromadb
    return chromadb.PersistentClient(path=str(STORE))


def build_index(mode):
    docs = policies()
    strings = [indexed_text(k,v) for k,v in docs.items()]
    assert all(recursive_split(s)==[s] for s in [*docs.values(),*strings])
    encoder = Encoder(docs, mode)
    vectors = encoder.encode(strings)
    norms = np.linalg.norm(vectors,axis=1)
    assert vectors.shape == (18,encoder.dim)
    np.testing.assert_allclose(norms,1,rtol=0,atol=1e-6)
    db = client()
    if COLLECTION in [c if isinstance(c,str) else c.name for c in db.list_collections()]:
        db.delete_collection(COLLECTION)
    col = db.create_collection(COLLECTION, embedding_function=None, configuration={'hnsw':{'space':'cosine'}}, metadata={'corpus_sha256':corpus_hash(docs),'embedding_mode':mode,'dimension':encoder.dim})
    col.add(ids=list(docs),documents=strings,embeddings=vectors.tolist(),metadatas=[{'category':k.split('-')[1]} for k in docs])
    assert col.count()==18
    return {'count':col.count(),'dimension':encoder.dim,'max_norm_error':float(np.max(np.abs(norms-1))), 'max_text_length':max(map(len,docs.values())), 'max_indexed_length':max(map(len,strings)), 'text_chunks':sum(len(recursive_split(s)) for s in docs.values()), 'indexed_chunks':sum(len(recursive_split(s)) for s in strings),'corpus_sha256':corpus_hash(docs)}


class Retriever:
    def __init__(self, embedding_mode, rerank_mode):
        self.docs = policies()
        self.encoder = Encoder(self.docs,embedding_mode)
        self.db = client()
        self.collection = self.db.get_collection(COLLECTION, embedding_function=None)
        meta = self.collection.metadata
        assert self.collection.count()==len(self.docs) and meta['corpus_sha256']==corpus_hash(self.docs)
        assert meta['embedding_mode']==embedding_mode and meta['dimension']==self.encoder.dim
        self.bm25 = BM25(self.docs)
        self.rerank_mode = rerank_mode
        if rerank_mode == 'cross_encoder':
            from sentence_transformers import CrossEncoder
            self.cross = CrossEncoder(CROSS_MODEL, device='cpu', trust_remote_code=False)
        elif rerank_mode != 'none':
            raise ValueError('Unknown reranking mode')

    @lru_cache(maxsize=512)
    def dense(self, question, category=None):
        v = self.encoder.encode([question])[0]
        # An all-OOV TF-IDF query has no cosine evidence; do not invent a direction.
        if np.linalg.norm(v) == 0:
            return []
        np.testing.assert_allclose(np.linalg.norm(v),1,rtol=0,atol=1e-6)
        kwargs = {'where':{'category':category}} if category else {}
        n = sum(k.split('-')[1]==category for k in self.docs) if category else len(self.docs)
        if n==0:
            return []
        result = self.collection.query(query_embeddings=[v.tolist()],n_results=n,include=['distances'],**kwargs)
        return sorted(zip(result['ids'][0], [float(1-d) for d in result['distances'][0]]),key=lambda x:(-x[1],x[0]))[:10]

    @lru_cache(maxsize=512)
    def rankings(self, question):
        dense = self.dense(question)
        sparse = self.bm25.search(question)
        hybrid = fuse(dense,sparse)
        reranked = list(hybrid)
        if self.rerank_mode == 'cross_encoder' and hybrid:
            pairs = [(question,indexed_text(k,self.docs[k])) for k,_ in hybrid]
            scores = np.asarray(self.cross.predict(pairs, show_progress_bar=False)).reshape(-1)
            assert len(scores)==len(pairs) and np.isfinite(scores).all()
            reranked = sorted(zip([k for k,_ in hybrid],map(float,scores)), key=lambda x:(-x[1],x[0]))
        return dict(zip(METHODS,(dense,sparse,hybrid,reranked)))


@lru_cache(maxsize=1)
def get_retriever():
    c = config()
    return Retriever(c['embedding_mode'],c['rerank_mode'])
