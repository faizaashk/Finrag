"""Chunking strategies for the text part of a document.

Step 1  fixed      fixed-size character windows with overlap
Step 4  recursive  split on paragraph -> line -> sentence -> word, up to `size`
        semantic   split where meaning changes (embedding similarity between sentences drops)
        parent     small "child" chunks are embedded; the larger "parent" is sent to the LLM
Tables and figures are chunked the same way in every strategy (Steps 2-3).
"""
import re
import numpy as np


# ---------- splitters ----------
def split_text(text, size=800, overlap=100):
    assert overlap < size
    pieces, start = [], 0
    while start < len(text):
        piece = text[start:start + size]
        if piece.strip():
            pieces.append(piece)
        start += size - overlap
    return pieces


def reflow(text):
    """Join visual lines back into running text."""
    return re.sub(r"\s*\n\s*", " ", text).strip()


def recursive_split(text, size=800, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size:
        return [text] if text.strip() else []
    for i, sep in enumerate(seps):
        if sep in text:
            parts, rest = text.split(sep), seps[i + 1:]
            break
    else:
        return split_text(text, size, 0)
    chunks, cur = [], ""
    for p in parts:
        cand = cur + sep + p if cur else p
        if len(cand) <= size:
            cur = cand
            continue
        if cur:
            chunks.append(cur)
        if len(p) > size:
            chunks.extend(recursive_split(p, size, rest))
            cur = ""
        else:
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\u20b9])")


def split_sentences(text):
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def semantic_split(text, embed_fn, max_chars=1000, percentile=25):
    """Cut between sentences whose embeddings are least similar (lowest `percentile` of gaps)."""
    sents = split_sentences(text)
    if len(sents) < 3:
        return [text] if text.strip() else []
    E = np.asarray(embed_fn(sents), dtype=float)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    sims = (E[:-1] * E[1:]).sum(axis=1)
    cut = np.percentile(sims, percentile)
    chunks, cur = [], sents[0]
    for s, sim in zip(sents[1:], sims):
        if sim < cut or len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur += " " + s
    chunks.append(cur)
    return chunks


def split_table(markdown, max_chars=1500):
    """Keep a table whole if small; otherwise split by rows and repeat the header."""
    if len(markdown) <= max_chars:
        return [markdown]
    lines = markdown.split("\n")
    header, rows = lines[:2], lines[2:]
    out, cur = [], list(header)
    for r in rows:
        if len("\n".join(cur + [r])) > max_chars and len(cur) > 2:
            out.append("\n".join(cur))
            cur = list(header)
        cur.append(r)
    out.append("\n".join(cur))
    return out


# ---------- chunk builders ----------
def _chunk(text, page, strategy, ctype, section, image="", parent=""):
    return {"text": text, "page": page, "strategy": strategy, "type": ctype,
            "section": section, "image": image, "parent": parent}


def fixed_chunks(pages, size=800, overlap=100):
    """Step 1 baseline: no structure, fixed windows per page."""
    return [_chunk(t, p["page"], "fixed", "text", "")
            for p in pages for t in split_text(p["text"], size, overlap)]


def _text_pieces(heading, text, splitter, size, overlap, embed_fn):
    """Return [(chunk_text, parent_text)] for one section part."""
    if splitter == "fixed":
        return [(p, "") for p in split_text(f"{heading}\n{text}", size, overlap)]
    flat = reflow(text)
    if splitter == "recursive":
        return [(f"{heading}\n{p}", "") for p in recursive_split(flat, size)]
    if splitter == "semantic":
        return [(f"{heading}\n{p}", "") for p in semantic_split(flat, embed_fn, int(size * 1.25))]
    if splitter == "parent":
        out = []
        for parent in recursive_split(flat, 1500):
            for child in recursive_split(parent, 300):
                out.append((f"{heading}\n{child}", f"{heading}\n{parent}"))
        return out
    raise ValueError(f"unknown splitter {splitter}")


_UNIT = re.compile(r"\u20b9\s*(crore|lakh|million|billion|thousand)", re.I)


def find_unit(doc, page, table_markdown=""):
    """Find a unit such as '\u20b9 crore' in the table itself or in the text on its page."""
    m = _UNIT.search(table_markdown)
    if not m:
        for s in doc["sections"]:
            for part in s["parts"]:
                if part["page"] == page and not m:
                    m = _UNIT.search(part["text"])
    return f"\u20b9 {m.group(1).lower()}" if m else ""


def table_row_chunks(table, unit=""):
    """One sentence per numeric row, e.g. 'Consolidated Balance Sheet (page 166) - Goodwill: As at ...: 9,108'."""
    rows = table["rows"]
    if len(rows) < 2:
        return []
    header, out = rows[0], []
    for r in rows[1:]:
        label = r[0].strip()
        if not label:
            continue
        pairs = []
        for i in range(1, len(r)):
            h = header[i].strip() if i < len(header) else ""
            v = r[i].strip()
            if not v or v in ("\u2014", "-", "\u2013") or h.lower() in ("note", "notes"):
                continue
            if re.search(r"\d", v):
                pairs.append(f"{h or 'col ' + str(i)}: {v}")
        if pairs:
            text = f"{table['section']} (page {table['page']}) - {label}: " + "; ".join(pairs)
            out.append(text + (f" [{unit}]" if unit else ""))
    return out


def chunks_from_structured(doc, size=800, overlap=100, splitter="fixed", embed_fn=None, row_chunks=False):
    """Text chunks per section (heading kept) + table chunks (+ row chunks) + figure chunks."""
    strategy = {"fixed": "structured"}.get(splitter, splitter)
    chunks = []
    for s in doc["sections"]:
        for part in s["parts"]:
            for text, parent in _text_pieces(s["heading"], part["text"], splitter, size, overlap, embed_fn):
                chunks.append(_chunk(text, part["page"], strategy, "text", s["heading"], parent=parent))
    for t in doc["tables"]:
        unit = find_unit(doc, t["page"], t["markdown"])
        label = f"page {t['page']}, section: {t['section']}" + (f", unit: {unit}" if unit else "")
        for piece in split_table(t["markdown"]):
            chunks.append(_chunk(f"Table ({label})\n{piece}", t["page"], strategy, "table", t["section"]))
        if row_chunks:
            for text in table_row_chunks(t, unit):
                chunks.append(_chunk(text, t["page"], strategy, "row", t["section"]))
    for f in doc.get("figures", []):
        body = "\n".join(x for x in (f.get("caption_text"), f.get("vision_caption")) if x)
        if body:
            chunks.append(_chunk(f"Figure (page {f['page']}, section: {f['section']})\n{body}",
                                 f["page"], strategy, "figure", f["section"], image=f["image_path"]))
    return chunks
