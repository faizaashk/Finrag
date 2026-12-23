"""Sentence embeddings (run locally, free). The model is loaded once and reused."""
from functools import lru_cache

# Some models want an instruction in front of the *query* (not the documents).
QUERY_PREFIX = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


@lru_cache(maxsize=2)
def get_model(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed_documents(texts, model_name: str, batch_size: int = 32):
    return get_model(model_name).encode(list(texts), batch_size=batch_size).tolist()


def embed_query(text: str, model_name: str):
    return get_model(model_name).encode([QUERY_PREFIX.get(model_name, "") + text]).tolist()
