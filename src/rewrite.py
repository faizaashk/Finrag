"""Rewrite a plain-English question into the wording used in financial statements.
Results are cached in data/rewrites.json, so each question costs one LLM call, once.

The examples in the prompt are deliberately NOT concepts from eval/questions.json,
so the benchmark is not told the answers.
"""
import json
import os
import time
from llm import generate

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rewrites.json")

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


def _load():
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def rewrite_query(question):
    cache = _load()
    if question in cache:
        return cache[question]
    for attempt in range(3):
        try:
            text = generate(PROMPT.format(q=question)).strip().strip('"').splitlines()[0].strip()
            break
        except Exception:
            text = ""
            time.sleep(10 * (attempt + 1))
    if text:
        cache[question] = text
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=1)
        time.sleep(1.5)  # be gentle with free-tier rate limits
    return text


if __name__ == "__main__":
    import sys
    print(rewrite_query(" ".join(sys.argv[1:])))
