"""Find the chunks that best answer a question.

Three ways to search (the `mode` argument):
  dense    meaning-based: compare sentence embeddings
  bm25     keyword-based: classic BM25 scoring (great for exact labels and numbers)
  hybrid   both, merged with reciprocal rank fusion (default; never the worst in our tests)

With rewrite=True the question is also rewritten into financial-statement wording by an LLM
and both versions are searched (see rewrite.py).
"""
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from . import config, embeddings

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


@dataclass
class Hit:
    text: str
    page: int
    type: str = "text"
    section: str = ""
    image: str = ""


def list_collections():
    """Names of all indexed documents."""
    import chromadb

    if not config.DB_DIR.exists():
        return []
    return sorted(c.name for c in chromadb.PersistentClient(path=str(config.DB_DIR)).list_collections())


class Retriever:
    def __init__(self, collection):
        import chromadb

        self.collection = collection
        self.col = chromadb.PersistentClient(path=str(config.DB_DIR)).get_collection(collection)
        data = self.col.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.hits = [Hit(d, int(m["page"]), m.get("type", "text"), m.get("section", ""), m.get("image", ""))
                     for d, m in zip(data["documents"], data["metadatas"])]
        self.bm25 = BM25([h.text for h in self.hits])
        self.embed_model = (self.col.metadata or {}).get("embed_model", config.EMBED_MODEL)
        self.last_queries = []
        self.rewrite_error = ""

    def _dense_rank(self, query, n):
        res = self.col.query(query_embeddings=embeddings.embed_query(query, self.embed_model),
                             n_results=min(n, len(self.hits)))
        return [self.pos[i] for i in res["ids"][0]]

    def search(self, query, k=5, mode="hybrid", rewrite=False, pool=20):
        """Return the top-k Hit objects. Also sets self.last_queries and self.rewrite_error."""
        queries, self.rewrite_error = [query], ""
        if rewrite:
            from .rewrite import rewrite_query
            try:
                rq = rewrite_query(query)
                if rq and rq.lower() != query.lower():
                    queries.append(rq)
            except Exception as e:  # noqa: BLE001 - fall back to the original question
                self.rewrite_error = str(e)[:200]
        self.last_queries = queries
        lists = []
        for q in queries:
            if mode in ("dense", "hybrid"):
                lists.append(self._dense_rank(q, pool))
            if mode in ("bm25", "hybrid"):
                lists.append(self.bm25.rank(q, pool))
        order = rrf(lists)[:k]
        return [self.hits[i] for i in order]
