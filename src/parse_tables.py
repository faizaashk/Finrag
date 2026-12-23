"""Step 2: extract tables with pdfplumber and turn them into Markdown."""
import pdfplumber
from normalize import normalize_text


def _clean(cell):
    return normalize_text((cell or "").replace("\n", " ").strip())


def merge_split_rows(rows):
    """Re-join a value that wrapped onto its own row (blank label, values in empty cells above)."""
    out = []
    for r in rows:
        r = list(r)
        if out and not r[0]:
            prev = out[-1]
            filled = [i for i, c in enumerate(r) if c]
            if filled and len(prev) == len(r) and all(not prev[i] for i in filled):
                for i in filled:
                    prev[i] = r[i]
                continue
        out.append(r)
    return out


def rows_to_markdown(rows):
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "|".join(["---"] * width) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def extract_tables(pdf_path, pages=None):
    """Return [{"page", "bbox", "rows", "markdown"}] for every table found."""
    found = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            if pages and i not in pages:
                continue
            for t in page.find_tables():
                rows = [[_clean(c) for c in r] for r in t.extract()]
                rows = merge_split_rows([r for r in rows if any(r)])
                if len(rows) < 2:
                    continue
                found.append({"page": i, "bbox": list(t.bbox), "rows": rows,
                              "markdown": rows_to_markdown(rows)})
    return found


if __name__ == "__main__":
    import sys
    for t in extract_tables(sys.argv[1]):
        print(f"\n=== table on page {t['page']} ===")
        print(t["markdown"])
