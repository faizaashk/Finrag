"""Question in, answer out: search for chunks, then let an LLM write the answer from them."""
from dataclasses import dataclass, field

from . import llm
from .retrieval import Hit, Retriever

INSTRUCTIONS = (
    "Answer the question using only the context below. Tables are in Markdown. "
    "Cite page numbers like (p. 3). If the answer isn't in the context, say so. "
    "Figure descriptions may contain values marked (approx.); if a table or the text "
    "gives an exact value, use that and treat the figure only as supporting evidence. "
    "Include the unit (for example crore) when it is given."
)


@dataclass
class Answer:
    text: str
    hits: list = field(default_factory=list)      # the chunks the answer was written from
    queries: list = field(default_factory=list)   # original question (+ rewritten one)
    warning: str = ""


def build_prompt(question: str, hits: list) -> str:
    seen, blocks = set(), []
    for h in hits:
        if h.text in seen:
            continue
        seen.add(h.text)
        blocks.append(f"[page {h.page}, {h.type}]\n{h.text}")
    return f"{INSTRUCTIONS}\n\nContext:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def answer(question: str, retriever: Retriever, k: int = 5, mode: str = "hybrid", rewrite: bool = True) -> Answer:
    hits = retriever.search(question, k=k, mode=mode, rewrite=rewrite)
    warning = ""
    if rewrite and retriever.rewrite_error:
        warning = f"Query rewriting failed, so only your original question was searched ({retriever.rewrite_error})"
    text = llm.generate(build_prompt(question, hits))
    return Answer(text=text, hits=hits, queries=list(retriever.last_queries), warning=warning)
