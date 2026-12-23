# Evaluation results

How each design choice was measured. Every number below comes from `eval/run_benchmark.py`
(retrieval scoring needs no LLM). **Read the caveats at the bottom before quoting any of it.**

**Setup.** TCS Integrated Annual Report 2025-26, pages 160-175 (16 pages: auditor's report,
balance sheet, profit and loss, cash flow, notes), plus one 5-page synthetic report.
Three ways of indexing the same pages are compared:

| Index | What it is |
|---|---|
| `baseline` | raw page text cut into 800-character windows (the usual naive RAG) |
| `structured` | sections + whole tables as Markdown + chart captions |
| `rows` | `structured` plus one sentence per table row (**the final design**) |

**Metrics.** `hit@k` = share of questions whose evidence is in the top k chunks;
`MRR` = mean of 1 / rank of the first correct chunk. Higher is better.
Question sets: **28 original** questions (reuse the table's own labels), **15 paraphrased**
questions (everyday wording), **10** on the synthetic report.

## 1. Does parsing tables properly help? (28 original questions)

| Index | Search | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|
| baseline | dense | 0.54 | 0.75 | 0.79 | 0.65 |
| baseline | bm25 | 0.64 | 0.71 | 0.82 | 0.70 |
| baseline | hybrid | 0.57 | 0.82 | 0.82 | 0.69 |
| structured | dense | 0.36 | 0.68 | 0.79 | 0.52 |
| structured | bm25 | 0.79 | 0.93 | 1.00 | 0.87 |
| structured | hybrid | 0.61 | 0.86 | 0.96 | 0.76 |
| rows | dense | 0.82 | 0.96 | 0.96 | 0.89 |
| rows | bm25 | 1.00 | 1.00 | 1.00 | 1.00 |
| rows | hybrid | 0.93 | 1.00 | 1.00 | 0.96 |

* Raw text never gets above hit@5 0.82; its misses are mostly table values (total assets, total equity, share capital).
* Embeddings alone handle whole tables badly (`structured` dense MRR 0.52) but handle **row sentences** well (`rows` dense MRR 0.89).
* A perfect score for keyword search on `rows` is a warning sign, not a victory: these questions reuse the table's own words (see section 2).

## 2. Everyday wording is much harder (15 paraphrased questions, no rewriting)

Example: "How much did the company spend on its staff?" (the report says *Employee benefit expenses*).

| Index | Search | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|
| baseline | dense | 0.20 | 0.47 | 0.67 | 0.37 |
| baseline | bm25 | 0.27 | 0.47 | 0.60 | 0.37 |
| baseline | hybrid | 0.40 | 0.60 | 0.73 | 0.53 |
| structured | dense | 0.13 | 0.33 | 0.33 | 0.27 |
| structured | bm25 | 0.27 | 0.53 | 0.67 | 0.45 |
| structured | hybrid | 0.33 | 0.47 | 0.47 | 0.42 |
| rows | dense | 0.27 | 0.53 | 0.60 | 0.42 |
| rows | bm25 | 0.13 | 0.20 | 0.27 | 0.19 |
| rows | hybrid | 0.33 | 0.40 | 0.60 | 0.41 |

Every method drops sharply. The misses are a **vocabulary gap** between plain English and accounting terms
(staff costs → employee benefit expenses, balance sheet size → total assets, owed to suppliers → trade payables).

## 3. Query rewriting closes much of the gap (same 15 questions)

An LLM rewrites the question into financial-statement wording and both versions are searched.

| Index | Search | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|
| baseline | dense + rewrite | 0.27 | 0.53 | 0.73 | 0.44 |
| baseline | hybrid + rewrite | 0.53 | 0.87 | 0.87 | 0.67 |
| structured | dense + rewrite | 0.13 | 0.33 | 0.60 | 0.32 |
| structured | hybrid + rewrite | 0.47 | 0.73 | 0.80 | 0.62 |
| rows | dense + rewrite | 0.53 | 0.73 | 0.80 | 0.63 |
| rows | hybrid + rewrite | 0.53 | 0.73 | 0.80 | 0.66 |

Rewriting raised hit@5 in every configuration (for example `rows` hybrid 0.60 → 0.80).
On these paraphrases the raw-text baseline with rewriting (0.87) is as good as the structured indexes, so
**structure does not show a retrieval advantage on everyday wording; rewriting does.**

## 4. All 43 TCS questions together (hybrid search)

| Index | Rewrite | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|
| baseline | no | 0.51 | 0.74 | 0.79 | 0.63 |
| baseline | yes | 0.56 | 0.84 | 0.84 | 0.68 |
| structured | no | 0.51 | 0.72 | 0.79 | 0.64 |
| structured | yes | 0.51 | 0.81 | 0.88 | 0.68 |
| **rows** | no | 0.72 | 0.79 | 0.86 | 0.77 |
| **rows** | yes | 0.72 | 0.84 | **0.93** | 0.80 |

Rewriting did not hurt the easy questions in any index (hit@1 never fell).

## 5. End to end: does the final answer contain the right number? (22 table questions, hybrid + rewrite)

LLM: _(add the model name you used; the same model answered both rows)_

| Index | hit@1 | hit@5 | MRR | Correct answers |
|---|---|---|---|---|
| rows | 0.91 | 1.00 | 0.93 | **22 / 22** |
| baseline | 0.68 | 0.82 | 0.76 | 20 / 22 |

The two baseline failures (total equity, income tax liabilities) were also retrieval misses, so the
advantage here is in *finding* the right chunk, not in reading a table better. This is 2 questions out of 22.

## 6. Synthetic report (10 questions, incl. a chart question)

| Index | Search | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|
| structured | dense | 0.60 | 0.90 | 1.00 | 0.76 |
| structured | bm25 | 0.50 | 1.00 | 1.00 | 0.73 |
| structured | hybrid | 0.80 | 1.00 | 1.00 | 0.88 |
| rows | dense | 0.70 | 0.90 | 1.00 | 0.81 |
| rows | bm25 | 0.50 | 1.00 | 1.00 | 0.72 |
| rows | hybrid | 0.80 | 1.00 | 1.00 | 0.88 |

Here hybrid is clearly best, while on TCS keyword search alone was best. Hybrid was never the worst on either
document, which is why it is the default. The pie-chart question ("What percent of revenue came from digital solutions?",
18%) cannot be answered from raw text at all; with chart captions it is answered correctly.

## 7. Tried and dropped

| Idea | Result | Decision |
|---|---|---|
| **Parent-child chunks** (search small pieces, send the larger parent to the LLM) | No gain over `rows`: 28 Q hybrid hit@5 1.00 vs 1.00; all 43 Q with rewrite 0.93 vs 0.93 | Removed |
| **Cross-encoder reranker** (`ms-marco-MiniLM-L-6-v2`) | Inconsistent. `structured` hybrid hit@1 0.54 → 0.82, but `baseline` 0.57 → 0.32; no clear gain on `rows` (hit@1 0.82 → 0.79). Measured with an earlier version of two question labels. | Removed |

## Caveats (please read)

* **Small and narrow.** 16 pages of one annual report, 43 + 10 questions. One question is 2 to 7 percentage points,
  so differences of one or two questions are noise. A 150-page index and a held-out question set have not been run yet.
* **Easy questions inflate scores.** The 28 original questions reuse the tables' own row labels, which favours keyword search.
  Report the paraphrased results (sections 2 and 3) alongside them.
* **Gold labels were drafted from the extracted tables** and corrected after review (for example the auditor's name appears on
  seven pages and was first labelled as one). Spot-check a few against the PDF before relying on the exact numbers.
* **The answer check is lenient:** it passes if the right figure appears anywhere in the answer.
* **Tuning on the test set.** Query rewriting was developed while looking at the paraphrase results; the prompt examples were
  chosen to avoid the test concepts, but a held-out set would be cleaner.
* **Not covered:** rotated pages (the Statement of Changes in Equity is printed sideways and is extracted reversed), three-column layouts, scanned pages (no OCR).

## Reproduce

```bash
python -m finrag ingest data/sample1.pdf --collection tcs_baseline   --pages 160-175 --baseline
python -m finrag ingest data/sample1.pdf --collection tcs_structured --pages 160-175 --no-rows
python -m finrag ingest data/sample1.pdf --collection tcs_rows       --pages 160-175
python eval/run_benchmark.py --doc tcs --collections tcs_baseline tcs_structured tcs_rows --modes dense bm25 hybrid --rewrite
python eval/run_benchmark.py --doc tcs --collections tcs_baseline tcs_rows --types table --modes hybrid --rewrite --only-rewrite --answer
```

The tables above were produced by the prototype this package was refactored from. The refactor produces identical
chunk counts on the test PDFs (254 / 77 / 73 chunks for `rows` / `structured` / `baseline` on TCS pages 160-175) and is
covered by unit tests, but the full benchmark has not yet been re-run end to end on the packaged code.
