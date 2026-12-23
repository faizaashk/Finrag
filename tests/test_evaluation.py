from finrag.evaluation import answer_ok, evaluate, matches, norm, summarize, validate
from finrag.retrieval import Hit

Q = {"id": "q1", "type": "table", "question": "goodwill?", "context": ["9,108"], "pages": [166], "answer": ["9,108"]}


def test_norm_ignores_commas_spaces_case_and_rupee():
    assert norm("₹ 9,108 Crore") == "9108crore"


def test_a_hit_needs_the_right_page_and_the_evidence():
    assert matches(Q, Hit("Goodwill 9,108", 166))
    assert not matches(Q, Hit("Goodwill 9,108", 170))   # right number, wrong page
    assert not matches(Q, Hit("Goodwill 1,860", 166))   # right page, wrong number


def test_all_context_strings_must_be_in_the_same_chunk():
    q = dict(Q, context=["2,67,021", "2,55,324"])
    assert matches(q, Hit("Revenue 2,67,021 2,55,324", 166))
    assert not matches(q, Hit("Revenue 2,67,021", 166))


def test_evaluate_and_summarize():
    hits = [Hit("x", 1), Hit("y", 1), Hit("Goodwill 9,108", 166)]
    rows = evaluate(lambda text, k: hits, [Q])
    assert rows[0]["rank"] == 3
    h1, h3, h5, mrr = summarize(rows)
    assert (h1, h3, h5) == (0, 1, 1) and abs(mrr - 1 / 3) < 1e-9


def test_validate_reports_questions_with_no_evidence():
    assert validate([Hit("nothing", 1)], [Q]) == ["q1"]
    assert validate([Hit("Goodwill 9,108", 166)], [Q]) == []


def test_answer_ok_needs_every_required_string():
    assert answer_ok(Q, "Goodwill was ₹9,108 crore (p. 166).")
    assert not answer_ok(Q, "")
    assert not answer_ok(dict(Q, answer=["9,108", "1,860"]), "It was 9,108")
