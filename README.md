# FinRAG: question answering over financial reports

Ask a financial-report PDF a question and get an answer with **the page number and the exact table or chart it came from**.

<!-- Add a screenshot or GIF of the app here:  ![FinRAG app](docs/demo.png) -->

## Why this exists

The usual "PDF → text → chunks → LLM" pipeline fails on financial reports in three ways:
it **flattens tables** (numbers lose their column headers), it **ignores charts**, and it **misses everyday wording**
("staff costs" vs the report's "employee benefit expenses"). This project fixes each one and,
more importantly, **measures** each fix on real data instead of assuming it works. See [`eval/RESULTS.md`](eval/RESULTS.md).

## What it does

* **Reads the PDF's structure:** headings and prose, real tables (as Markdown), and charts (saved as images and described by a vision model).
* **Searches three ways:** by meaning (embeddings), by exact words (BM25), or both merged (hybrid, default).
* **Rewrites everyday questions** into the report's own vocabulary before searching.
* **Cites its sources:** the app shows the page, and the table or chart image, behind every answer.

## How it works

```mermaid
flowchart LR
    A[PDF] --> B["Parse: sections, tables, charts"]
    B --> C["Chunks: text, tables, table rows, chart captions"]
    C --> D[("Index: embeddings + keywords")]
    Q[Question] --> R["Rewrite into report wording (LLM)"]
    R --> S["Hybrid search"]
    D --> S
    S --> T[Top chunks]
    T --> L["LLM writes the answer, citing pages"]
```

| Step | File | What happens |
|---|---|---|
| Parse | `finrag/structure.py`, `tables.py`, `figures.py`, `normalize.py` | Font sizes give headings; pdfplumber finds tables; images are extracted and captioned; broken characters (the rupee sign) are repaired; two-column pages are read in order |
| Chunk | `finrag/chunking.py` | Text, whole tables, **one sentence per table row**, and chart descriptions |
| Index | `finrag/indexing.py` | Local sentence embeddings stored in ChromaDB |
| Search | `finrag/retrieval.py`, `rewrite.py` | BM25 + embeddings merged by reciprocal rank fusion; optional LLM query rewrite (cached) |
| Answer | `finrag/pipeline.py`, `llm.py` | Retrieved chunks go to an LLM (Groq or Gemini, free tiers) with a citation instruction |

## Results in one table

Measured on TCS Annual Report 2025-26, pages 160-175 (details, caveats and reproduction in [`eval/RESULTS.md`](eval/RESULTS.md)).

| Question | Finding |
|---|---|
| Does table parsing help? | Yes. Raw text tops out at hit@5 0.82; structured + table-row chunks reach 1.00 on 28 questions |
| Does it matter on everyday wording? | Everything drops (best 0.73 on 15 paraphrased questions) |
| Does query rewriting help? | Yes. hit@5 rose in every configuration, e.g. 0.60 → 0.80 on paraphrases, 0.86 → 0.93 on all 43 questions |
| End to end (22 table questions) | 22/22 correct answers with the full pipeline vs 20/22 on raw text |
| What did **not** help | Parent-child chunks (no gain), a cross-encoder reranker (inconsistent), hybrid over keyword-only on TCS (but hybrid was best on the synthetic report, so it stays the default) |

**Honest limits:** 16 pages and ~50 questions from one report; the structure advantage is clear on questions that reuse
table labels and not visible on paraphrased ones, where rewriting is what helps. Details below and in the results file.

## What evaluation caught (bugs I would otherwise have shipped)

* A test document **repeated my test questions word for word**, so keyword search matched the question list instead of the answers (fixed by excluding that section).
* **Gold labels were too strict:** the auditor's name appears on seven pages but was labelled as one, scoring correct retrievals as misses.
* **Two-column pages were read with the columns interleaved**, producing nonsense text.
* **Dense search ranked table chunks poorly** until each table row was also indexed as a sentence.
* **Perfect scores were a red flag:** they exposed that the questions were too easy, which led to the paraphrased set.

## Quick start

```bash
git clone <your-repo-url> finrag && cd finrag
python -m venv venv && venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                  # macOS/Linux: cp .env.example .env  (then add a free API key)
streamlit run app.py
```

In the app: upload a PDF (optionally enter a page range such as `160-175`), click **Process document**, then ask questions.
The **Document structure** tab shows the tables and charts that were found; **Evaluation** shows the results.

Command line instead:

```bash
python -m finrag ingest data/report.pdf --collection report --pages 160-175
python -m finrag ask "What was goodwill as at 31 March 2026?" --collection report
```

Free API keys: [Groq](https://console.groq.com) (answers) and [Google AI Studio](https://aistudio.google.com) (optional, describes charts).
Free tiers have small daily limits (Groq: 100 requests per model per day at the time of writing), and each question uses up to two requests.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq` or `gemini` |
| `GROQ_API_KEY` / `GEMINI_API_KEY` | | your keys |
| `GROQ_MODEL` / `GEMINI_MODEL` | see `.env.example` | free-tier models are retired often: change the name here |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | local embedding model (each index remembers the one it was built with) |

## Tests

```bash
pip install -r requirements-dev.txt   # light: no PyTorch needed
pytest
```

46 tests cover text repair, table merging, chunking, hybrid ranking, the scoring code, the full PDF → index → search → answer
path (with a fake embedder and fake LLM), and the Streamlit app (run headless).

## Project layout

```
app.py                  Streamlit app
finrag/                 the library (one small file per step, see the table above)
eval/questions.json     53 questions with gold evidence, pages and answers
eval/run_benchmark.py   benchmark runner (hit@k, MRR, optional answer accuracy)
eval/RESULTS.md         every result, with caveats
tests/                  pytest suite
```

## Limitations and next steps

* Evaluated on a 16-page slice and ~50 questions; **not yet tested** on a 150-page index or on a held-out question set.
* Rotated pages (the Statement of Changes in Equity) come out reversed; only two-column layouts are handled; no OCR for scanned pages.
* Chart values the model estimates from bar heights are marked `(approx.)` and should not be trusted as exact.
* Single user, local vector store, no authentication: a demo, not a deployed service.
* Next: held-out questions, a larger index, rotated pages, answer-faithfulness checks beyond substring matching.
