"""Baseline text extraction (Step 1). Kept so we can compare against structured parsing."""
import pymupdf


def parse_pdf_text(path, pages=None):
    """Return a list of {"page": int, "text": str}; `pages` is an optional set of page numbers."""
    doc = pymupdf.open(path)
    out = []
    for i, page in enumerate(doc, start=1):
        if pages and i not in pages:
            continue
        out.append({"page": i, "text": page.get_text("text").strip()})
    return out


if __name__ == "__main__":
    import sys
    for p in parse_pdf_text(sys.argv[1]):
        print(f"--- page {p['page']} ({len(p['text'])} chars) ---")
        print(p["text"][:300])
