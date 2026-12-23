import re
import zlib

import numpy as np
import pymupdf
import pytest

from finrag import config, embeddings


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory):
    """A one-page report with a heading, a paragraph, a ruled table and a captioned chart."""
    path = tmp_path_factory.mktemp("pdf") / "report.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 90), "1. Financial Highlights", fontsize=20)
    page.insert_text((72, 130), "Revenue grew strongly during the year. Amounts are in Rs crore.", fontsize=10)
    rows = [["Metric", "FY2025", "FY2024"], ["Revenue", "1,140", "965"], ["Net profit", "148", "116"]]
    x0, y0, colw, rowh = 72, 170, 120, 24
    for r, row in enumerate(rows):
        for c, txt in enumerate(row):
            rect = pymupdf.Rect(x0 + c * colw, y0 + r * rowh, x0 + (c + 1) * colw, y0 + (r + 1) * rowh)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 4, rect.y1 - 8), txt, fontsize=10)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 300, 200), False)
    pix.set_rect(pix.irect, (30, 120, 200))
    page.insert_image(pymupdf.Rect(72, 290, 372, 490), stream=pix.tobytes("png"))
    page.insert_text((72, 510), "Figure 1. Revenue trend", fontsize=10)
    doc.save(path)
    return path


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    """Point every data folder at a temporary directory so tests never touch real data."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DB_DIR", tmp_path / "db")
    monkeypatch.setattr(config, "PARSED_DIR", tmp_path / "data" / "parsed")
    monkeypatch.setattr(config, "IMAGES_DIR", tmp_path / "data" / "images")
    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path / "data" / "uploads")
    return tmp_path


class FakeModel:
    """Stands in for the sentence-embedding model: hashes words into a 256-d count vector."""

    def encode(self, texts, batch_size=None):
        out = np.zeros((len(texts), 256))
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, zlib.crc32(w.encode()) % 256] += 1
        return out


@pytest.fixture()
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(embeddings, "get_model", lambda name: FakeModel())
