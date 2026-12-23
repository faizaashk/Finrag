from finrag.chunking import baseline_chunks, chunks_from_structured
from finrag.figures import extract_figures
from finrag.structure import build_document, parse_pages


def test_parse_pages():
    assert parse_pages(None) is None
    assert parse_pages("3") == {3}
    assert parse_pages("150-152") == {150, 151, 152}


def test_the_table_is_extracted_with_its_header(sample_pdf, isolated):
    doc = build_document(sample_pdf)
    assert len(doc["tables"]) == 1
    rows = doc["tables"][0]["rows"]
    assert rows[0] == ["Metric", "FY2025", "FY2024"]
    assert ["Revenue", "1,140", "965"] in rows


def test_heading_becomes_a_section_and_table_text_is_not_duplicated(sample_pdf, isolated):
    doc = build_document(sample_pdf)
    heading = next(s for s in doc["sections"] if "Financial Highlights" in s["heading"])
    text = " ".join(p["text"] for p in heading["parts"])
    assert "Revenue grew strongly" in text
    assert "1,140" not in text  # table cells are kept out of the prose


def test_the_chart_is_found_with_its_caption(sample_pdf, isolated):
    figs = extract_figures(sample_pdf)
    assert len(figs) == 1
    assert figs[0]["caption_text"] == "Figure 1. Revenue trend"


def test_structured_chunks_include_text_table_row_and_figure(sample_pdf, isolated):
    chunks = chunks_from_structured(build_document(sample_pdf))
    assert {c.type for c in chunks} == {"text", "table", "row", "figure"}
    row = next(c for c in chunks if c.type == "row" and "Net profit" in c.text)
    assert "FY2025: 148" in row.text


def test_row_chunks_can_be_switched_off(sample_pdf, isolated):
    chunks = chunks_from_structured(build_document(sample_pdf), row_chunks=False)
    assert "row" not in {c.type for c in chunks}


def test_baseline_has_no_structure(sample_pdf):
    chunks = baseline_chunks(sample_pdf)
    assert {c.type for c in chunks} == {"text"}
