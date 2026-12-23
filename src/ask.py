"""Retrieve top chunks and answer with a free LLM, citing pages.
Usage: python src/ask.py "your question" collection [--mode hybrid|dense|bm25] [--rerank] [--k 5]
"""
import argparse
from llm import generate
from retrieve import Retriever


def answer_from_hits(question, hits):
    seen, blocks = set(), []
    for d, m in hits:
        text = m.get("parent") or d  # parent-child: send the bigger parent, not the small child
        if text in seen:
            continue
        seen.add(text)
        blocks.append(f"[page {m['page']}, {m.get('type', 'text')}]\n{text}")
    context = "\n\n".join(blocks)
    prompt = (
        "Answer the question using only the context below. Tables are in Markdown. "
        "Cite page numbers like (p. 3). If the answer isn't in the context, say so. "
        "Figure descriptions may contain values marked (approx.); if a table or the text "
        "gives an exact value, use that and treat the figure only as supporting evidence. "
        "Include the unit (for example crore) when it is given.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    return generate(prompt)


def answer(question, collection_name, mode="hybrid", rerank=False, k=5, rewrite=False):
    hits = Retriever(collection_name).search(question, k=k, mode=mode, rerank=rerank, rewrite=rewrite)
    return answer_from_hits(question, hits), hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("collection")
    ap.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--rewrite", action="store_true", help="also search an LLM-rewritten query")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    text, hits = answer(a.question, a.collection, a.mode, a.rerank, a.k, a.rewrite)
    print(text)
    print("\nRetrieved:", ", ".join(f"p{m['page']}/{m.get('type', 'text')}" for _, m in hits))
    for _, m in hits:
        if m.get("image"):
            print("Figure image:", m["image"])
