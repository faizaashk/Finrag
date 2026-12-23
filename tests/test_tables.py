from finrag.tables import merge_split_rows, rows_to_markdown


def test_wrapped_value_is_rejoined_to_its_label():
    rows = [["Metric", "", "FY26", "FY25"],
            ["Revenue", "12", "", "2,55,324"],
            ["", "", "2,67,021", ""]]
    assert merge_split_rows(rows)[1] == ["Revenue", "12", "2,67,021", "2,55,324"]
    assert len(merge_split_rows(rows)) == 2


def test_rows_with_a_label_are_never_merged():
    rows = [["a", "1", ""], ["b", "", "2"]]
    assert merge_split_rows(rows) == rows


def test_markdown_has_header_separator_and_padded_rows():
    md = rows_to_markdown([["A", "B"], ["x"]])
    assert md.split("\n") == ["| A | B |", "|---|---|", "| x |  |"]
