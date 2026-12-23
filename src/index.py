"""Embed chunks and store them in ChromaDB.

Modes (how text is chunked; tables and figures are handled the same in all but baseline):
  baseline    Step 1: raw page text, fixed windows, no structure
  structured  Step 2-3: sections + whole tables + figure captions, fixed windows for text
  recursive   like structured, but text split on paragraph/sentence boundaries
  semantic    like structured, but text split where meaning changes
  parent      like structured, but small chunks retrieved and their larger parent sent to the LLM

Usage:
  python src/index.py data/sample.pdf --mode recursive
  python src/index.py data/sample.pdf --mode semantic --preview     (print chunks, don't index)
  python src/index.py data/sample.pdf --mode structured --rows      (add one chunk per table row)
  python src/index.py data/sample.pdf --skip-heading "Sample Questions"   (leave a section out)
  python src/index.py data/tcs.pdf --pages 150-250 --mode parent --collection tcs_parent
The collection name defaults to the mode name.
"""
import argparse
import chromadb
from sentence_transformers import SentenceTransformer
from parse_text import parse_pdf_text
from chunking import fixed_chunks, chunks_from_structured
from structure import build_document, save_document, parse_pages

EMBED_MODEL = "all-MiniLM-L6-v2"
SPLITTERS = {"structured": "fixed", "recursive": "recursive", "semantic": "semantic", "parent": "parent"}


def make_chunks(pdf_path, mode, pages=None, model=None, rows=False, skip_heading=None):
    if mode == "baseline":
        return fixed_chunks(parse_pdf_text(pdf_path, pages))
    doc = build_document(pdf_path, pages)
    if skip_heading:  # e.g. a section that repeats the test questions
        before = len(doc["sections"])
        doc["sections"] = [s for s in doc["sections"] if skip_heading.lower() not in s["heading"].lower()]
        print(f"Skipped {before - len(doc['sections'])} section(s) matching '{skip_heading}'")
    print("Saved", save_document(doc))
    embed_fn = (lambda xs: model.encode(xs)) if model is not None else None
    return chunks_from_structured(doc, splitter=SPLITTERS[mode], embed_fn=embed_fn, row_chunks=rows)


def build_index(pdf_path, mode="structured", pages=None, collection_name=None, preview=False, rows=False, skip_heading=None, embed_model=EMBED_MODEL):
    collection_name = collection_name or mode
    model = SentenceTransformer(embed_model) if (mode == "semantic" or not preview) else None
    chunks = make_chunks(pdf_path, mode, pages, model, rows, skip_heading)

    n_t = sum(c["type"] == "table" for c in chunks)
    n_f = sum(c["type"] == "figure" for c in chunks)
    n_r = sum(c["type"] == "row" for c in chunks)
    avg = sum(len(c["text"]) for c in chunks) // max(len(chunks), 1)
    print(f"{len(chunks)} chunks ({n_t} table, {n_r} row, {n_f} figure), avg {avg} chars [{mode}]")
    if preview:
        for c in chunks[:12]:
            print(f"\n--- p{c['page']} {c['type']} ({len(c['text'])} chars)\n{c['text'][:300]}")
        return

    client = chromadb.PersistentClient(path="chroma_db")
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    col = client.create_collection(collection_name, metadata={"embed_model": embed_model})
    embeddings = model.encode([c["text"] for c in chunks], batch_size=32).tolist()
    col.add(
        ids=[f"c{i}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[{"page": c["page"], "strategy": c["strategy"], "type": c["type"],
                    "section": c["section"], "image": c["image"], "parent": c["parent"]}
                   for c in chunks],
    )
    print(f"Indexed into collection '{collection_name}'")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--mode", choices=["baseline", *SPLITTERS], default="structured")
    ap.add_argument("--pages", help="e.g. 150-250")
    ap.add_argument("--collection", help="defaults to the mode name")
    ap.add_argument("--preview", action="store_true", help="print chunks without indexing")
    ap.add_argument("--embed-model", default=EMBED_MODEL, help="e.g. BAAI/bge-small-en-v1.5")
    ap.add_argument("--rows", action="store_true", help="also index one chunk per table row")
    ap.add_argument("--skip-heading", help="drop sections whose heading contains this text")
    a = ap.parse_args()
    build_index(a.pdf, a.mode, parse_pages(a.pages), a.collection, a.preview, a.rows, a.skip_heading, a.embed_model)
