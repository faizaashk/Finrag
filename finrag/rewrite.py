"""Rewrite a plain-English question into the wording used in financial statements.

"How much did the company spend on its staff?" -> "employee benefit expenses"

Rewrites are cached in data/rewrites.json, so each distinct question costs one LLM call, once.
The examples in the prompt are deliberately NOT concepts from eval/questions.json,
so the benchmark is not told the answers.
"""
import json

from . import config
from .llm import generate

PROMPT = """You help search the financial statements and notes of a company's annual report.
Rewrite the question as a short search query that uses the exact terms found in financial statements.
Keep any year, period or number from the question. Output only the query, nothing else.

Examples:
Question: How much did the company pay in interest?
Query: finance costs
Question: How much stock was sitting in warehouses at year end?
Query: inventories
Question: How much did customers still owe at the end of the year?
Query: trade receivables
Question: How much did it spend on buying machinery and buildings?
Query: purchase of property, plant and equipment investing activities

Question: {q}
Query:"""


def _cache_path():
    return config.DATA_DIR / "rewrites.json"


def rewrite_query(question: str) -> str:
    """Return the rewritten query (cached). Raises if the LLM call fails."""
    path = _cache_path()
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if question in cache:
        return cache[question]
    text = generate(PROMPT.format(q=question)).strip().strip('"').splitlines()[0].strip()
    if text:
        cache[question] = text
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return text
