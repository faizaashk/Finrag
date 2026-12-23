"""End-to-end: PDF -> index -> search -> answer, with a fake embedder and a fake LLM."""
import pytest

pytest.importorskip("chromadb")

from finrag import llm, pipeline  # noqa: E402
from finrag.indexing import build_index  # noqa: E402
from finrag.retrieval import Retriever, list_collections  # noqa: E402


@pytest.fixture()
def indexed(sample_pdf, isolated, fake_embeddings):
    stats = build_index(sample_pdf, "demo")
    return stats, Retriever("demo")


def test_build_index_reports_statistics(indexed):
    stats, _ = indexed
    assert stats["tables"] == 1 and stats["figures"] == 1 and stats["row_chunks"] == 2
    assert list_collections() == ["demo"]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_every_search_mode_finds_the_net_profit_row(indexed, mode):
    _, r = indexed
    hits = r.search("What was net profit in FY2025?", k=3, mode=mode)
    assert any("148" in h.text for h in hits)


def test_baseline_index_has_no_tables(sample_pdf, isolated, fake_embeddings):
    stats = build_index(sample_pdf, "raw", strategy="baseline")
    assert stats["tables"] == 0 and stats["row_chunks"] == 0


def test_answer_builds_a_prompt_from_the_retrieved_chunks(indexed, monkeypatch):
    _, r = indexed
    seen = {}
    monkeypatch.setattr(llm, "generate", lambda prompt: seen.setdefault("prompt", prompt) and "Net profit was 148 (p. 1).")
    ans = pipeline.answer("What was net profit in FY2025?", r, k=3, rewrite=False)
    assert "148" in ans.text and ans.hits and ans.queries == ["What was net profit in FY2025?"]
    assert "[page 1," in seen["prompt"] and "Question: What was net profit in FY2025?" in seen["prompt"]


def test_rewritten_query_is_searched_too(indexed, monkeypatch):
    _, r = indexed
    import finrag.rewrite as rw
    monkeypatch.setattr(rw, "generate", lambda prompt: "net profit")
    hits = r.search("How much did the firm keep as earnings?", k=3, mode="bm25", rewrite=True)
    assert r.last_queries[1] == "net profit" and any("Net profit" in h.text for h in hits)


def test_rewrite_failure_falls_back_to_the_original_question(indexed, monkeypatch):
    _, r = indexed
    import finrag.rewrite as rw

    def boom(prompt):
        raise RuntimeError("429 rate limit")

    monkeypatch.setattr(rw, "generate", boom)
    hits = r.search("net profit", k=3, mode="bm25", rewrite=True)
    assert hits and r.rewrite_error and r.last_queries == ["net profit"]
