import importlib.util
import os

import numpy as np
import pytest

import learnlens.retrieval as retrieval
from learnlens.retrieval import bm25_scores, rank_sources, reciprocal_rank_fusion, tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEXTS = [
    "Clustering groups similar observations without class labels.",
    "Ward's method merges the clusters with the smallest increase in within-cluster variance.",
    "k-means assigns each observation to the nearest centroid and recomputes the centroids.",
]


def test_tokenize_folds_case_plurals_possessives_and_keeps_hyphenated_terms():
    assert tokenize("What does Ward's method do to the Clusters?") == ["ward", "method", "cluster"]
    assert tokenize("k-means and K-Means") == ["k-mean", "k", "mean", "k-mean", "k", "mean"]
    assert tokenize("the of and") == []


def test_bm25_ranks_the_document_with_the_exact_term_first():
    scores = bm25_scores("Ward method", TEXTS)
    assert np.argmax(scores) == 1
    assert scores[0] == 0 and scores[2] == 0


def test_bm25_is_zero_without_shared_terms():
    assert not bm25_scores("backpropagation", TEXTS).any()
    assert not bm25_scores("", TEXTS).any()
    assert bm25_scores("ward", []).shape == (0,)


def test_rare_terms_weigh_more_than_common_ones():
    texts = ["cluster cluster centroid", "cluster linkage", "cluster dendrogram"]
    scores = bm25_scores("cluster dendrogram", texts)
    assert np.argmax(scores) == 2


def test_reciprocal_rank_fusion():
    fused = reciprocal_rank_fusion([[0, 1, 2], [1]], k=60)
    assert fused[1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0] == pytest.approx(1 / 61)
    assert max(fused, key=fused.get) == 1


def vectors_favoring(first):
    """Embeddings whose cosine order with the query [1, 0] puts `first` on top, then the rest in order."""
    vectors = np.array([[0.6, 0.8], [0.5, 0.87], [0.4, 0.92]], dtype=np.float32)
    vectors[first] = [1.0, 0.0]
    return vectors


def test_modes_rank_differently():
    query = np.array([1, 0], dtype=np.float32)
    vectors = vectors_favoring(0)

    dense, sims, _ = rank_sources("Ward method", query, TEXTS, vectors, "dense")
    keyword, _, kw = rank_sources("Ward method", query, TEXTS, vectors, "keyword")
    hybrid, _, _ = rank_sources("Ward method", query, TEXTS, vectors, "hybrid")

    assert dense == [0, 1, 2] and sims[0] == pytest.approx(1.0)
    assert keyword[0] == 1 and kw[1] > 0
    # 1 is 2nd by embeddings and 1st by keywords: fusion puts it first.
    assert hybrid[0] == 1


def test_hybrid_without_keyword_match_keeps_the_embedding_order():
    query = np.array([1, 0], dtype=np.float32)
    vectors = vectors_favoring(2)
    for question in ("geri yayılım nedir?", "backpropagation"):
        hybrid, _, _ = rank_sources(question, query, TEXTS, vectors, "hybrid")
        dense, _, _ = rank_sources(question, query, TEXTS, vectors, "dense")
        assert hybrid == dense == [2, 0, 1]


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        rank_sources("q", None, TEXTS, None, "fuzzy")


def test_retrieve_unified_sources_reports_both_scores(monkeypatch):
    items = [{"text": text, "citation": f"[d.pptx, Slide {i}]"} for i, text in enumerate(TEXTS)]
    monkeypatch.setattr(retrieval, "create_question_embedding", lambda q: np.array([1, 0], dtype=np.float32))
    results = retrieval.retrieve_unified_sources("Ward method", items, vectors_favoring(0), top_k=2)
    assert [r["citation"] for r in results] == ["[d.pptx, Slide 1]", "[d.pptx, Slide 0]"]
    assert results[0]["keyword_score"] > 0 and results[1]["keyword_score"] == 0
    assert results[1]["score"] == pytest.approx(1.0)
    assert "keyword_score" not in items[1], "items must not be mutated"


def test_keyword_mode_needs_no_embedding_call(monkeypatch):
    def fail(question):
        raise AssertionError("keyword mode must not call the embedding API")
    monkeypatch.setattr(retrieval, "create_question_embedding", fail)
    items = [{"text": text} for text in TEXTS]
    results = retrieval.retrieve_chunks("centroid", items, np.zeros((3, 2), dtype=np.float32), 1, mode="keyword")
    assert results[0]["text"] == TEXTS[2]


def test_eval_script_compares_every_mode(monkeypatch):
    spec = importlib.util.spec_from_file_location("run_eval", os.path.join(ROOT, "scripts", "run_eval.py"))
    run_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_eval)
    monkeypatch.setattr(run_eval, "create_question_embedding", lambda q: np.array([1, 0], dtype=np.float32))

    items = [{"text": text, "citation": f"[d.pptx, Slide {i + 1}]"} for i, text in enumerate(TEXTS)]
    cases = [{"id": "c1", "question": "What does Ward's method merge?", "expected_source": "d.pptx, Slide 2"},
             {"id": "off", "question": "capital of France?", "expected_source": ""}]
    rows, metrics = run_eval.evaluate_retrieval(cases, items, vectors_favoring(0))

    assert len(rows) == 1 and set(metrics) == {"hybrid", "dense", "keyword"}
    assert rows[0]["by_mode"]["dense"]["rank"] == 2
    assert rows[0]["by_mode"]["hybrid"]["rank"] == 1
    assert metrics["hybrid"]["mrr"] == 1.0


def test_keyword_match_note():
    from learnlens.ui.source_preview import keyword_match_note
    assert keyword_match_note({"keyword_score": 2.314}) == " · Keyword match: 2.31"
    assert keyword_match_note({"keyword_score": 0.0}) == ""
    assert keyword_match_note({}) == ""
