"""Build a search index (a Chroma collection) from a PDF."""
from pathlib import Path

import pymupdf

from . import config, embeddings
from .chunking import baseline_chunks, chunks_from_structured
from .structure import build_document, save_document


def build_index(pdf_path, collection, pages=None, strategy="structured", row_chunks=True,
                caption=False, skip_heading=None, embed_model=None, progress=None):
    """Parse a PDF, chunk it, embed the chunks and store them. Returns a dict of statistics.

    strategy:      "structured" (sections + tables + figures) or "baseline" (raw page text)
    row_chunks:    also index one sentence per table row (structured only)
    caption:       caption charts with a vision model (needs GEMINI_API_KEY)
    skip_heading:  drop sections whose heading contains this text
    progress:      optional function that receives status messages
    """
    import chromadb

    say = progress or (lambda msg: None)
    embed_model = embed_model or config.EMBED_MODEL
    stats = {"collection": collection, "strategy": strategy, "sections": 0, "tables": 0, "figures": 0}

    if strategy == "baseline":
        say("Reading raw page text ...")
        chunks = baseline_chunks(pdf_path, pages)
        stats["pages"] = len(pages) if pages else len(pymupdf.open(pdf_path))
    else:
        if caption:
            from .figures import caption_pdf
            caption_pdf(pdf_path, pages, progress=say)
        say("Parsing text, tables and figures ...")
        doc = build_document(pdf_path, pages)
        if skip_heading:
            doc["sections"] = [s for s in doc["sections"] if skip_heading.lower() not in s["heading"].lower()]
        save_document(doc, collection)
        chunks = chunks_from_structured(doc, row_chunks)
        stats.update(pages=len(doc["pages_parsed"]) if doc["pages_parsed"] != "all" else doc["num_pages"],
                     sections=len(doc["sections"]), tables=len(doc["tables"]), figures=len(doc["figures"]))

    stats["chunks"] = len(chunks)
    stats["row_chunks"] = sum(c.type == "row" for c in chunks)
    say(f"Embedding {len(chunks)} chunks (first run downloads the embedding model) ...")
    vectors = embeddings.embed_documents([c.text for c in chunks], embed_model)

    say("Saving the index ...")
    config.DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    try:
        client.delete_collection(collection)
    except Exception:  # noqa: BLE001 - collection did not exist yet
        pass
    col = client.create_collection(collection, metadata={"embed_model": embed_model, "source": Path(pdf_path).name})
    col.add(
        ids=[f"c{i}" for i in range(len(chunks))],
        documents=[c.text for c in chunks],
        embeddings=vectors,
        metadatas=[{"page": c.page, "type": c.type, "section": c.section, "image": c.image,
                    "strategy": c.strategy} for c in chunks],
    )
    return stats
