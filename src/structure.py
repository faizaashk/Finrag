"""Step 2: turn an unstructured PDF into a structured JSON document.

Usage: python src/structure.py data/sample.pdf [--pages 150-250]
Writes data/parsed/<name>.json with sections, tables and metadata.
"""
import argparse
import collections
import json
import os
import pymupdf
from parse_tables import extract_tables
from normalize import normalize_text
from figures import load_figures


def parse_pages(spec):
    """'3' -> {3}; '150-250' -> {150..250}; None -> None (all pages)."""
    if not spec:
        return None
    if "-" in spec:
        a, b = spec.split("-")
        return set(range(int(a), int(b) + 1))
    return {int(spec)}


def _in_box(bbox, boxes):
    x0, y0, x1, y1 = bbox
    area = max((x1 - x0) * (y1 - y0), 1e-6)
    for bx0, by0, bx1, by1 in boxes:
        ix, iy = min(x1, bx1) - max(x0, bx0), min(y1, by1) - max(y0, by0)
        if ix > 0 and iy > 0 and ix * iy / area > 0.5:
            return True
    return False


def _body_font_size(doc, sample=30):
    c = collections.Counter()
    for i in range(min(sample, len(doc))):
        for b in doc[i].get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                for s in l["spans"]:
                    c[round(s["size"], 1)] += len(s["text"])
    return c.most_common(1)[0][0] if c else 10.0


def _col(x0, width):
    """0 = left column / single column, 1 = right column of a two-column page."""
    return 1 if x0 > 0.52 * width else 0


def _page_lines(page, table_boxes):
    """Text lines outside tables, headers and footers: (y0, text, font_size)."""
    h, out = page.rect.height, []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for l in b["lines"]:
            text = normalize_text("".join(s["text"] for s in l["spans"]).strip())
            if not text or _in_box(l["bbox"], table_boxes):
                continue
            y0, y1 = l["bbox"][1], l["bbox"][3]
            if y1 < 0.06 * h or y0 > 0.94 * h:
                continue  # running header / footer
            out.append((l["bbox"][0], y0, text, max(s["size"] for s in l["spans"])))
    return out


def build_document(pdf_path, pages=None, include_figures=True):
    doc = pymupdf.open(pdf_path)
    body = _body_font_size(doc)
    tables = extract_tables(pdf_path, pages)
    by_page = collections.defaultdict(list)
    for t in tables:
        by_page[t["page"]].append(t)
    figures = load_figures(pdf_path, pages) if include_figures else []
    figs_by_page = collections.defaultdict(list)
    for f in figures:
        figs_by_page[f["page"]].append(f)

    cur = {"heading": "Front matter", "parts": []}
    sections, last_heading, last_head_page = [cur], False, 0
    for pno, page in enumerate(doc, start=1):
        if pages and pno not in pages:
            continue
        boxes = [t["bbox"] for t in by_page[pno]]
        W = page.rect.width
        events = [(_col(x0, W), y, 0, text, size) for x0, y, text, size in _page_lines(page, boxes)]
        events += [(_col(t["bbox"][0], W), t["bbox"][1], 1, t, None) for t in by_page[pno]]
        events += [(_col(f["bbox"][0], W), f["bbox"][1], 2, f, None) for f in figs_by_page[pno]]
        for _, _, kind, item, size in sorted(events, key=lambda e: (e[0], e[1], e[2])):
            if kind in (1, 2):  # a table or figure: remember which section it sits in
                item["section"] = cur["heading"]
                last_heading = False
            elif size >= body + 1.5 and len(item) <= 100:  # heading line
                if last_heading and not cur["parts"] and last_head_page == pno:
                    cur["heading"] += " " + item
                else:
                    cur = {"heading": item, "parts": []}
                    sections.append(cur)
                last_heading, last_head_page = True, pno
            else:
                if cur["parts"] and cur["parts"][-1]["page"] == pno:
                    cur["parts"][-1]["text"] += "\n" + item
                else:
                    cur["parts"].append({"page": pno, "text": item})
                last_heading = False

    name = os.path.splitext(os.path.basename(pdf_path))[0]
    for i, t in enumerate(tables):
        t["id"] = f"t{i + 1}"
        t.pop("bbox", None)
    for f in figures:
        f.pop("bbox", None)
        f.setdefault("section", "")
    return {
        "doc_id": name,
        "source": os.path.basename(pdf_path),
        "num_pages": len(doc),
        "pages_parsed": sorted(pages) if pages else "all",
        "sections": [s for s in sections if s["parts"]],
        "tables": tables,
        "figures": figures,
        "metadata": {"body_font_size": body},
    }


def save_document(doc, out_dir="data/parsed"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, doc["doc_id"] + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--pages", help="e.g. 3 or 150-250")
    args = ap.parse_args()
    d = build_document(args.pdf, parse_pages(args.pages))
    print(f"Saved {save_document(d)}")
    print(f"{len(d['sections'])} sections, {len(d['tables'])} tables, {len(d['figures'])} figures")
    for s in d["sections"]:
        print(" -", s["heading"][:70], "| pages", sorted({p['page'] for p in s['parts']}))
