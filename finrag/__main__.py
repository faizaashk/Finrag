"""Command line interface.

  python -m finrag ingest data/report.pdf --collection report --pages 160-175
  python -m finrag ask "What was goodwill as at 31 March 2026?" --collection report
  python -m finrag collections
"""
import argparse

from . import config
from .structure import parse_pages


def main():
    ap = argparse.ArgumentParser(prog="finrag", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="parse a PDF and build a search index")
    p.add_argument("pdf")
    p.add_argument("--collection", required=True, help="name for this index")
    p.add_argument("--pages", help="e.g. 160-175 (default: all pages)")
    p.add_argument("--baseline", action="store_true", help="raw page text, no structure (for comparison)")
    p.add_argument("--no-rows", action="store_true", help="do not add one chunk per table row")
    p.add_argument("--caption", action="store_true", help="caption charts with a vision model (needs GEMINI_API_KEY)")
    p.add_argument("--skip-heading", help="leave out sections whose heading contains this text")
    p.add_argument("--embed-model", default=config.EMBED_MODEL)

    a = sub.add_parser("ask", help="ask a question about an indexed document")
    a.add_argument("question")
    a.add_argument("--collection", required=True)
    a.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    a.add_argument("--k", type=int, default=5)
    a.add_argument("--no-rewrite", action="store_true", help="do not rewrite the question with the LLM")

    sub.add_parser("collections", help="list indexed documents")
    args = ap.parse_args()

    if args.cmd == "ingest":
        from .indexing import build_index
        stats = build_index(args.pdf, args.collection, parse_pages(args.pages),
                            strategy="baseline" if args.baseline else "structured",
                            row_chunks=not args.no_rows, caption=args.caption,
                            skip_heading=args.skip_heading, embed_model=args.embed_model, progress=print)
        print("Done:", stats)
    elif args.cmd == "ask":
        from . import pipeline
        from .retrieval import Retriever
        retriever = Retriever(args.collection)
        ans = pipeline.answer(args.question, retriever, args.k, args.mode, rewrite=not args.no_rewrite)
        print(ans.text)
        if len(ans.queries) > 1:
            print("\nAlso searched for:", ans.queries[1])
        if ans.warning:
            print("\nWarning:", ans.warning)
        print("\nSources:")
        for h in ans.hits:
            print(f"  page {h.page:>4}  {h.type:<7} {h.text[:80].splitlines()[0]}")
    else:
        from .retrieval import list_collections
        print("\n".join(list_collections()) or "(no documents indexed yet)")


if __name__ == "__main__":
    main()
