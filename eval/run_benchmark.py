"""Benchmark retrieval (and optionally final answers) across indexes and search modes.

Retrieval scoring needs no LLM calls, so it costs no API quota.

Examples (run from the project folder):
  python eval/run_benchmark.py --doc tcs --collections tcs_baseline tcs_rows --validate
  python eval/run_benchmark.py --doc tcs --collections tcs_baseline tcs_rows --modes dense bm25 hybrid
  python eval/run_benchmark.py --doc tcs --collections tcs_rows --types paraphrase --rewrite
  python eval/run_benchmark.py --doc tcs --collections tcs_rows --types table --rewrite --only-rewrite --answer
Writes eval/results.csv and eval/results_detail.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from finrag import evaluation as ev  # noqa: E402
from finrag.pipeline import build_prompt  # noqa: E402
from finrag import llm  # noqa: E402
from finrag.retrieval import Retriever  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--doc", required=True, choices=["tcs", "northstar"])
    ap.add_argument("--collections", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=["hybrid"], choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--types", nargs="+", help="only these question types, e.g. paraphrase")
    ap.add_argument("--rewrite", action="store_true", help="also test every mode with LLM query rewriting")
    ap.add_argument("--only-rewrite", action="store_true", help="with --rewrite: skip the no-rewrite runs")
    ap.add_argument("--validate", action="store_true", help="only check the evidence exists in each index")
    ap.add_argument("--answer", action="store_true", help="also grade LLM answers (uses API quota)")
    ap.add_argument("--sleep", type=float, default=6.0, help="seconds between LLM calls")
    a = ap.parse_args()

    questions = [q for q in json.loads((HERE / "questions.json").read_text(encoding="utf-8")) if q["doc"] == a.doc]
    if a.types:
        questions = [q for q in questions if q["type"] in a.types]
    print(f"{len(questions)} questions for '{a.doc}'")

    summary, detail = [], []
    for coll in a.collections:
        r = Retriever(coll)
        if a.validate:
            bad = ev.validate(r.hits, questions)
            print(f"[{coll}] evidence found for {len(questions) - len(bad)}/{len(questions)} questions"
                  + (f" (missing: {', '.join(bad)})" if bad else ""))
            continue
        configs = [(m, False) for m in a.modes] if not a.only_rewrite else []
        configs += [(m, True) for m in a.modes] if a.rewrite else []
        for mode, rw in configs:
            name = f"{coll} | {mode}{'+rewrite' if rw else ''}"
            print("running", name, "...")

            def search(text, k, mode=mode, rw=rw):
                hits = r.search(text, k=k, mode=mode, rewrite=rw)
                if rw and r.rewrite_error:
                    sys.exit(f"Query rewriting failed ({r.rewrite_error}). Fix the API problem and run again.")
                return hits

            rows = ev.evaluate(search, questions)
            h1, h3, h5, mrr = ev.summarize(rows)
            acc = ""
            if a.answer:
                ok, fails = 0, 0
                for n, (x, q) in enumerate(zip(rows, questions), 1):
                    text, err = "", None
                    try:
                        text = llm.generate(build_prompt(q["question"], x["hits"][:5]))
                    except Exception as e:  # noqa: BLE001
                        err = e
                    if err is not None:
                        fails += 1
                        print(f"   [{n}/{len(rows)}] {q['id']}  LLM ERROR: {str(err)[:160]}")
                        if fails >= 3:
                            sys.exit("\nStopping: 3 questions in a row got no answer (rate limit or daily quota?).")
                    else:
                        fails = 0
                    x["answer_text"] = text.replace("\n", " ")
                    x["answer_ok"] = ev.answer_ok(q, text)
                    ok += x["answer_ok"]
                    print(f"   [{n}/{len(rows)}] {q['id']}  {'ok' if x['answer_ok'] else 'wrong'}", flush=True)
                    time.sleep(a.sleep)
                acc = ok / len(rows)
            summary.append({"config": name, "hit@1": h1, "hit@3": h3, "hit@5": h5, "mrr": mrr, "answer_acc": acc})
            detail += [{"config": name, "id": x["id"], "type": x["type"], "rank": x["rank"] or "",
                        "answer_ok": x.get("answer_ok", ""), "answer_text": x.get("answer_text", "")} for x in rows]
            miss = [x["id"] for x in rows if not x["rank"] or x["rank"] > 5]
            print(f"   misses@5: {', '.join(miss) or 'none'}")

    if summary:
        print(f"\n{'config':38s} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'MRR':>6}" + (f" {'answers':>8}" if a.answer else ""))
        for s in summary:
            print(f"{s['config']:38s} {s['hit@1']:6.2f} {s['hit@3']:6.2f} {s['hit@5']:6.2f} {s['mrr']:6.2f}"
                  + (f" {s['answer_acc']:8.2f}" if a.answer else ""))
        for fname, rows_, cols in (("results.csv", summary, ["config", "hit@1", "hit@3", "hit@5", "mrr", "answer_acc"]),
                                   ("results_detail.csv", detail, ["config", "id", "type", "rank", "answer_ok", "answer_text"])):
            with open(HERE / fname, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows_)
        print("\nSaved eval/results.csv and eval/results_detail.csv")


if __name__ == "__main__":
    main()
