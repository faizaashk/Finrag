"""Find charts/images in a PDF, save them as PNG files, and caption them with a vision model.

Tiny decorative images are ignored, identical images (the same chart on two pages) are merged,
and each figure is matched to its nearest "Figure N..." caption line. Vision captions are cached
in data/images/<pdf name>/captions.json so each image is only sent to the API once.
"""
import hashlib
import json
import re
from pathlib import Path

import pymupdf

from . import config
from .normalize import normalize_text

CAPTION_RE = re.compile(r"^(figure|fig\.?|chart|exhibit)\s*\d+", re.I)


def _caption_for(page, bbox):
    """Nearest 'Figure N...' line within ~100pt above or below the image."""
    best, best_d = "", 100.0
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for line in b["lines"]:
            text = "".join(s["text"] for s in line["spans"]).strip()
            if not CAPTION_RE.match(text):
                continue
            y0, y1 = line["bbox"][1], line["bbox"][3]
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
    """Save every real figure as a PNG and return a list of figure dicts."""
    doc = pymupdf.open(pdf_path)
    out_dir = config.IMAGES_DIR / Path(pdf_path).stem
    out_dir.mkdir(parents=True, exist_ok=True)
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
            except Exception:  # noqa: BLE001 - some embedded image types cannot be converted
                continue
            h = hashlib.md5(png).hexdigest()[:12]
            cap = _caption_for(page, (x0, y0, x1, y1))
            if h in by_hash:
                f = by_hash[h]
                f["pages"].append(pno)
                if cap and not f["caption_text"]:
                    f.update(page=pno, bbox=[x0, y0, x1, y1], caption_text=cap)
                continue
            path = out_dir / f"p{pno}_{h}.png"
            path.write_bytes(png)
            f = {"id": h, "page": pno, "pages": [pno], "bbox": [x0, y0, x1, y1],
                 "caption_text": cap, "image_path": config.rel(path), "vision_caption": ""}
            by_hash[h] = f
            figs.append(f)
    return figs


def _cache_file(pdf_path) -> Path:
    return config.IMAGES_DIR / Path(pdf_path).stem / "captions.json"


def _load_cache(pdf_path) -> dict:
    p = _cache_file(pdf_path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def caption_figures(figs, pdf_path, progress=None):
    """Ask the vision model about figures that have no cached caption yet."""
    from .llm import describe_image

    cache = _load_cache(pdf_path)
    for f in figs:
        if f["id"] not in cache:
            if progress:
                progress(f"Captioning figure on page {f['page']} ...")
            png = config.resolve(f["image_path"]).read_bytes()
            cache[f["id"]] = describe_image(png, f["caption_text"])
            _cache_file(pdf_path).write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        f["vision_caption"] = cache[f["id"]]
    return figs


def caption_pdf(pdf_path, pages=None, progress=None):
    """Extract the figures of a PDF and caption them (results are cached)."""
    return caption_figures(extract_figures(pdf_path, pages), pdf_path, progress)


def load_figures(pdf_path, pages=None):
    """Extract figures and attach any cached captions. Never calls an API."""
    figs = extract_figures(pdf_path, pages)
    cache = _load_cache(pdf_path)
    for f in figs:
        f["vision_caption"] = cache.get(f["id"], "")
    return figs
