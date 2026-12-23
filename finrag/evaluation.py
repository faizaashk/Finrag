"""Scoring for the benchmark in eval/ (kept in the package so it can be unit-tested).

A question is a dict with:
  question   the text to ask
  context    strings that must ALL appear in ONE retrieved chunk (the evidence)
  pages      pages where that evidence legitimately appears
  answer     strings the final LLM answer must contain
  type       table | compute | text | figure | paraphrase

hit@k = evidence found in the top k chunks; MRR = mean of 1/rank of the first matching chunk.
"""
import re


def norm(s):
    """Ignore case, commas, spaces and the rupee sign when comparing numbers and phrases."""
    return re.sub(r"[,\s₹]", "", s.lower())


def matches(q, hit):
    return hit.page in q["pages"] and all(norm(c) in norm(hit.text) for c in q["context"])


def validate(hits, questions):
    """Return ids of questions whose evidence does not exist anywhere in the index."""
    return [q["id"] for q in questions if not any(matches(q, h) for h in hits)]


def evaluate(search, questions, k=10):
    """search(question_text, k) -> list of Hit. Returns one result dict per question."""
    rows = []
    for q in questions:
        hits = search(q["question"], k)
        rank = next((i + 1 for i, h in enumerate(hits) if matches(q, h)), None)
        rows.append({"id": q["id"], "type": q["type"], "rank": rank, "hits": hits})
    return rows


def summarize(rows):
    """(hit@1, hit@3, hit@5, MRR)"""
    n = len(rows)
    at = lambda k: sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n  # noqa: E731
    mrr = sum(1 / r["rank"] for r in rows if r["rank"]) / n
    return at(1), at(3), at(5), mrr


def answer_ok(q, text):
    """True if the LLM's answer contains every required string."""
    return bool(text) and all(norm(s) in norm(text) for s in q["answer"])
