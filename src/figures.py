"""Step 3: extract figures (charts/images) from a PDF and caption them with a vision model.

Usage:
  python src/figures.py data/sample.pdf               extract + caption (needs GEMINI_API_KEY)
  python src/figures.py data/sample.pdf --no-caption  extract only (no API calls)
  python src/figures.py data/tcs.pdf --pages 100-120

Images go to data/images/<doc>/ and captions are cached in captions.json there,
so re-running never calls the API twice for the same image.
"""
import argparse
import hashlib
import json
import os
import re
import pymupdf
from normalize import normalize_text

IMG_ROOT = "data/images"
CAPTION_RE = re.compile(r"^(figure|fig\.?|chart|exhibit)\s*\d+", re.I)


def _doc_name(pdf_path):
    return os.path.splitext(os.path.basename(pdf_path))[0]


def _caption_for(page, bbox):
    """Nearest 'Figure N...' line within ~100pt above or below the image."""
    best, best_d = "", 100.0
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for l in b["lines"]:
            text = "".join(s["text"] for s in l["spans"]).strip()
            if not CAPTION_RE.match(text):
                continue
            y0, y1 = l["bbox"][1], l["bbox"][3]
            if y0 >= bbox[3] - 5:
                d = max(0.0, y0 - bbox[3])
            elif y1 <= bbox[1] + 5:
                d = bbox[1] - y1
            else:
                continue
            if d < best_d:
                best, best_d = normalize_text(text), d
    return best


def extract_figures(pdf_path, pages=None, min_px=100, min_area_frac=0.02):
    """Save every real figure as PNG; identical images (same chart on 2 pages) are merged."""
    doc = pymupdf.open(pdf_path)
    name = _doc_name(pdf_path)
    out_dir = os.path.join(IMG_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)
    figs, by_hash = [], {}
    for pno, page in enumerate(doc, start=1):
        if pages and pno not in pages:
            continue
        page_area = page.rect.width * page.rect.height
        for info in page.get_image_info(xrefs=True):
            xref = info.get("xref")
            x0, y0, x1, y1 = info["bbox"]
            if not xref or (x1 - x0) * (y1 - y0) < min_area_frac * page_area:
                continue  # decorative / tiny pieces
            if info["width"] < min_px or info["height"] < min_px:
                continue
            try:
                pix = pymupdf.Pixmap(doc, xref)
                if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                    pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                png = pix.tobytes("png")
            except Exception:
                continue
            h = hashlib.md5(png).hexdigest()[:12]
            cap = _caption_for(page, (x0, y0, x1, y1))
            if h in by_hash:
                f = by_hash[h]
                f["pages"].append(pno)
                if cap and not f["caption_text"]:
                    f.update(page=pno, bbox=[x0, y0, x1, y1], caption_text=cap)
                continue
            path = os.path.join(out_dir, f"p{pno}_{h}.png")
            with open(path, "wb") as fh:
                fh.write(png)
            f = {"id": h, "page": pno, "pages": [pno], "bbox": [x0, y0, x1, y1],
                 "caption_text": cap, "image_path": path.replace("\\", "/"), "vision_caption": ""}
            by_hash[h] = f
            figs.append(f)
    return figs


def _cache_path(pdf_path):
    return os.path.join(IMG_ROOT, _doc_name(pdf_path), "captions.json")


def _load_cache(pdf_path):
    p = _cache_path(pdf_path)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def caption_figures(figs, pdf_path):
    """Call the vision model for figures that have no cached caption yet."""
    from vision import describe_image
    cache = _load_cache(pdf_path)
    for f in figs:
        if f["id"] in cache:
            f["vision_caption"] = cache[f["id"]]
            continue
        print(f"Captioning page {f['page']} figure {f['id']} ...")
        with open(f["image_path"], "rb") as fh:
            cache[f["id"]] = describe_image(fh.read(), f["caption_text"])
        f["vision_caption"] = cache[f["id"]]
        with open(_cache_path(pdf_path), "w", encoding="utf-8") as fh:
            json.dump(cache, fh, ensure_ascii=False, indent=2)
    return figs


def load_figures(pdf_path, pages=None):
    """Extract figures and attach any cached captions (never calls the API)."""
    figs = extract_figures(pdf_path, pages)
    cache = _load_cache(pdf_path)
    for f in figs:
        f["vision_caption"] = cache.get(f["id"], "")
    return figs


if __name__ == "__main__":
    from structure import parse_pages
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--pages")
    ap.add_argument("--no-caption", action="store_true")
    a = ap.parse_args()
    figs = extract_figures(a.pdf, parse_pages(a.pages))
    print(f"Found {len(figs)} figure(s)")
    if not a.no_caption:
        caption_figures(figs, a.pdf)
    for f in figs:
        print(f"\n--- page(s) {f['pages']} | {f['image_path']}")
        print("caption:", f["caption_text"] or "(none)")
        if f["vision_caption"]:
            print(f["vision_caption"])
