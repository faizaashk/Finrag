from finrag.chunking import find_unit, split_table, split_text, table_row_chunks


def test_split_text_overlaps():
    pieces = split_text("a" * 1000, size=400, overlap=100)
    assert [len(p) for p in pieces] == [400, 400, 400, 100]


def test_split_table_keeps_small_tables_whole():
    md = "| A | B |\n|---|---|\n| x | 1 |"
    assert split_table(md, max_chars=500) == [md]


def test_split_table_repeats_the_header_in_every_piece():
    rows = "\n".join(f"| row{i} | {i} |" for i in range(40))
    pieces = split_table("| A | B |\n|---|---|\n" + rows, max_chars=200)
    assert len(pieces) > 1
    assert all(p.startswith("| A | B |\n|---|---|") for p in pieces)
    assert sum(p.count("| row") for p in pieces) == 40


TABLE = {"page": 166, "section": "Balance Sheet", "rows": [
    ["", "Note", "As at 31 March 2026", "As at 31 March 2025"],
    ["ASSETS", "", "", ""],
    ["Goodwill", "10(b)", "9,108", "1,860"],
    ["Trade receivables", "", "—", "38"],
]}


def test_row_chunks_are_one_sentence_per_numeric_row():
    rows = table_row_chunks(TABLE, "₹ crore")
    assert rows[0] == ("Balance Sheet (page 166) - Goodwill: As at 31 March 2026: 9,108; "
                       "As at 31 March 2025: 1,860 [₹ crore]")
    assert len(rows) == 2  # the heading-only row "ASSETS" is skipped


def test_row_chunks_skip_the_note_column_and_dashes():
    assert "10(b)" not in table_row_chunks(TABLE)[0]
    assert "—" not in table_row_chunks(TABLE)[1]


def test_find_unit_looks_in_the_page_text():
    doc = {"sections": [{"heading": "h", "parts": [{"page": 166, "text": "Consolidated (₹ crore)"}]}]}
    assert find_unit(doc, 166) == "₹ crore"
    assert find_unit(doc, 999) == ""
