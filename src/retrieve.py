"""Step 5: dense, keyword (BM25) and hybrid retrieval, with an optional reranker.

Compare retrieval settings on one question (no LLM call, so no API limits):
  python src/retrieve.py "What was goodwill as at 31 March 2026?" tcs_rows --expect 9,108
  python src/retrieve.py "..." tcs_rows --expect 9,108 --rerank     (also tries the reranker)
"""
import argparse
import math
import re
from collections import Counter, defaultdict

_TOKEN = re.compile(r"[a-z]+|\d[\d,]*(?:\.\d+)?")


def tokenize(text):
    """Lowercase words; numbers lose their commas so 2,67,021 and 267,021 both become 267021."""
    return [t.replace(",", "") for t in _TOKEN.findall(text.lower())]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.len) / len(docs)) if docs else 1.0
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query):
        q = [t for t in tokenize(query) if t in self.idf]
        out = []
        for tf, ln in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out

    def rank(self, query, n=20):
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)
        return [i for i in order[:n] if sc[i] > 0]


def rrf(rank_lists, k=60):
    """Reciprocal rank fusion: items ranked high in any list float to the top."""
    score = defaultdict(float)
    for lst in rank_lists:
        for r, i in enumerate(lst):
            score[i] += 1.0 / (k + r + 1)
    return sorted(score, key=score.get, reverse=True)


EMBED_MODEL = "all-MiniLM-L6-v2"  # default; each collection remembers the model it was built with
QUERY_PREFIX = {  # some models want an instruction in front of the query (not the documents)
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Retriever:
    def __init__(self, collection_name):
        import chromadb
        self.col = chromadb.PersistentClient(path="chroma_db").get_collection(collection_name)
        data = self.col.get(include=["documents", "metadatas"])
        self.ids, self.docs, self.metas = data["ids"], data["documents"], data["metadatas"]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.bm25 = BM25(self.docs)
        self.embed_model = (self.col.metadata or {}).get("embed_model", EMBED_MODEL)
        self._embedder = self._reranker = None

    def dense_rank(self, query, n=20):
        from sentence_transformers import SentenceTransformer
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embed_model)
        q = QUERY_PREFIX.get(self.embed_model, "") + query
        res = self.col.query(query_embeddings=self._embedder.encode([q]).tolist(), n_results=n)
        return [self.pos[cid] for cid in res["ids"][0]]

    def rerank(self, query, idxs):
        from sentence_transformers import CrossEncoder
        if self._reranker is None:
            self._reranker = CrossEncoder(RERANK_MODEL)
        scores = self._reranker.predict([(query, self.docs[i]) for i in idxs])
        return [i for _, i in sorted(zip(scores, idxs), key=lambda p: p[0], reverse=True)]

    def search(self, query, k=5, mode="hybrid", rerank=False, pool=20, rewrite=False):
        """Return [(chunk_text, metadata)] for the top k chunks.
        rewrite=True also searches an LLM-rewritten version of the query (financial-statement wording)."""
        queries = [query]
        if rewrite:
            from rewrite import rewrite_query
            rq = rewrite_query(query)
            if rq and rq.lower() != query.lower():
                queries.append(rq)
        lists = []
        for q in queries:
            if mode in ("dense", "hybrid"):
                lists.append(self.dense_rank(q, pool))
            if mode in ("bm25", "hybrid"):
                lists.append(self.bm25.rank(q, pool))
        order = rrf(lists)[:pool]
        if rerank:
            order = self.rerank(query, order)
        return [(self.docs[i], self.metas[i]) for i in order[:k]]


def label(meta):
    return f"p{meta['page']}/{meta.get('type', 'text')}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("collection")
    ap.add_argument("--expect", help="text the right chunk must contain, e.g. 9,108")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--rerank", action="store_true", help="also test the cross-encoder reranker")
    a = ap.parse_args()
    r = Retriever(a.collection)
    configs = [("dense", False), ("bm25", False), ("hybrid", False)] + ([("hybrid", True)] if a.rerank else [])
    for mode, rr in configs:
        hits = r.search(a.question, k=a.k, mode=mode, rerank=rr)
        name = mode + ("+rerank" if rr else "")
        line = f"{name:15s} " + ", ".join(label(m) for _, m in hits)
        if a.expect:
            at = next((i + 1 for i, (d, _) in enumerate(hits) if a.expect in d), None)
            line += f"   -> expected text {'at rank ' + str(at) if at else 'NOT in top ' + str(a.k)}"
        print(line)
