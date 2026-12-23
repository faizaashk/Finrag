"""Turn a parsed document into searchable chunks.

Four kinds of chunk, each with a `type`:
  text    prose in ~800-character windows, with the section heading repeated in every chunk
  table   a whole table as Markdown (very large tables are split by rows, header repeated)
  row     one sentence per table row, e.g.
          "Consolidated Balance Sheet (page 166) - Goodwill: As at 31 March 2026: 9,108 [₹ crore]"
  figure  the caption plus the vision-model description of a chart

Row chunks exist because embeddings represent a table full of numbers poorly,
but represent a single labelled sentence well (see eval/RESULTS.md).
"""
import re
from dataclasses import dataclass

import pymupdf

from . import config


@dataclass
class Chunk:
    text: str
    page: int
    type: str = "text"
    section: str = ""
    image: str = ""
    strategy: str = "structured"


def split_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    """Fixed-size character windows with overlap."""
    assert overlap < size
    pieces, start = [], 0
    while start < len(text):
        piece = text[start:start + size]
        if piece.strip():
            pieces.append(piece)
        start += size - overlap
    return pieces


def split_table(markdown, max_chars=config.TABLE_MAX_CHARS):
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


_UNIT = re.compile(r"₹\s*(crore|lakh|million|billion|thousand)", re.I)


def find_unit(doc, page, table_markdown=""):
    """Find a unit such as '₹ crore' in the table itself or in the text on its page."""
    m = _UNIT.search(table_markdown)
    if not m:
        for s in doc["sections"]:
            for part in s["parts"]:
                if part["page"] == page and not m:
                    m = _UNIT.search(part["text"])
    return f"₹ {m.group(1).lower()}" if m else ""


def table_row_chunks(table, unit=""):
    """One sentence per numeric row: '<section> (page N) - <label>: <column>: <value>; ...'."""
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
            if not v or v in ("—", "-", "–") or h.lower() in ("note", "notes"):
                continue
            if re.search(r"\d", v):
                pairs.append(f"{h or 'col ' + str(i)}: {v}")
        if pairs:
            text = f"{table['section']} (page {table['page']}) - {label}: " + "; ".join(pairs)
            out.append(text + (f" [{unit}]" if unit else ""))
    return out


def chunks_from_structured(doc, row_chunks=True):
    """Build text, table, row and figure chunks from a structured document."""
    chunks = []
    for s in doc["sections"]:
        for part in s["parts"]:
            for piece in split_text(f"{s['heading']}\n{part['text']}"):
                chunks.append(Chunk(piece, part["page"], "text", s["heading"]))
    for t in doc["tables"]:
        unit = find_unit(doc, t["page"], t["markdown"])
        label = f"page {t['page']}, section: {t['section']}" + (f", unit: {unit}" if unit else "")
        for piece in split_table(t["markdown"]):
            chunks.append(Chunk(f"Table ({label})\n{piece}", t["page"], "table", t["section"]))
        if row_chunks:
            for text in table_row_chunks(t, unit):
                chunks.append(Chunk(text, t["page"], "row", t["section"]))
    for f in doc.get("figures", []):
        body = "\n".join(x for x in (f.get("caption_text"), f.get("vision_caption")) if x)
        if body:
            chunks.append(Chunk(f"Figure (page {f['page']}, section: {f['section']})\n{body}",
                                f["page"], "figure", f["section"], image=f["image_path"]))
    return chunks


def baseline_chunks(pdf_path, pages=None):
    """The naive approach, kept for comparison: raw page text in fixed windows, no structure."""
    out = []
    for i, page in enumerate(pymupdf.open(pdf_path), start=1):
        if pages and i not in pages:
            continue
        for piece in split_text(page.get_text("text").strip()):
            out.append(Chunk(piece, i, "text", strategy="baseline"))
    return out
