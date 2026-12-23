from finrag.normalize import normalize_text


def test_rupee_glyph_variants_in_units():
    for broken in ("(■ crore)", "(I crore)", "(H crore)", "(n crore)"):
        assert normalize_text(f"Revenue {broken}") == "Revenue (₹ crore)"


def test_rupee_before_a_number():
    assert normalize_text("revenue of I1,140 crore") == "revenue of ₹1,140 crore"


def test_font_glyph_j_becomes_rupee_in_parentheses():
    assert normalize_text("Earnings per share (J)") == "Earnings per share (₹)"


def test_indian_number_with_lost_comma_is_repaired():
    assert normalize_text("9 453") == "9,453"
    assert normalize_text("1 82 372") == "1,82,372"


def test_normal_text_and_numbers_are_left_alone():
    assert normalize_text("1,54,994") == "1,54,994"
    assert normalize_text("In March 2026 we hired 12 people") == "In March 2026 we hired 12 people"
