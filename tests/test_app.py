"""Headless tests of the Streamlit app (no browser, no models, no API)."""
from pathlib import Path

import pytest

pytest.importorskip("chromadb")
testing = pytest.importorskip("streamlit.testing.v1")

import finrag.retrieval as retrieval  # noqa: E402
from finrag import pipeline  # noqa: E402
from finrag.pipeline import Answer  # noqa: E402
from finrag.retrieval import Hit  # noqa: E402
from finrag.structure import build_document, save_document  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run_app():
    at = testing.AppTest.from_file(APP, default_timeout=30)
    at.run()
    return at


class FakeRetriever:
    def __init__(self, collection):
        self.collection = collection


@pytest.fixture()
def demo_document(sample_pdf, isolated, monkeypatch):
    save_document(build_document(sample_pdf), "demo")
    monkeypatch.setattr(retrieval, "list_collections", lambda: ["demo"])
    monkeypatch.setattr(retrieval, "Retriever", FakeRetriever)


def test_empty_state_shows_a_welcome_message(isolated):
    at = run_app()
    assert not at.exception
    assert any("Add a PDF" in i.value for i in at.info)


def test_document_tab_shows_the_parsed_tables(demo_document):
    at = run_app()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Tables"] == "1" and metrics["Figures"] == "1"
    assert len(at.dataframe) == 1


def test_asking_a_question_shows_the_answer_and_its_sources(demo_document, monkeypatch):
    def fake_answer(question, retriever, k, mode, rewrite):
        hits = [Hit("Table (page 1)\n| Metric | FY2025 |\n|---|---|\n| Net profit | 148 |", 1, "table"),
                Hit("Net profit: FY2025: 148", 1, "row")]
        return Answer("Net profit was 148 crore (p. 1).", hits, [question, "net profit"])

    monkeypatch.setattr(pipeline, "answer", fake_answer)
    at = run_app()
    next(t for t in at.text_input if t.label == "Your question").set_value("What was net profit?")
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    assert not at.exception
    assert any("Net profit was 148 crore" in m.value for m in at.markdown)
    assert any("net profit" in c.value for c in at.caption)           # shows the rewritten query
    assert [e.label for e in at.expander if "page 1" in e.label] == ["1 · page 1 · table", "2 · page 1 · table row"]


def test_a_failing_llm_shows_an_error_instead_of_crashing(demo_document, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("GROQ_API_KEY is not set")

    monkeypatch.setattr(pipeline, "answer", boom)
    at = run_app()
    next(t for t in at.text_input if t.label == "Your question").set_value("anything")
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    assert not at.exception
    assert any("GROQ_API_KEY is not set" in e.value for e in at.error)
