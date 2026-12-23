import json
import os

import numpy as np
import pytest

import learnlens.evaluation as evaluation
import learnlens.retrieval as retrieval
from learnlens.knowledge_tags import knowledge_item_key, source_topic_tag

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_cosine_similarity_ranks_parallel_vectors_highest():
    docs = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    sims = retrieval.cosine_similarity(np.array([1, 0], dtype=np.float32), docs)
    assert sims[0] == pytest.approx(1.0)
    assert sims[1] == pytest.approx(0.0)
    assert np.argmax(sims) == 0


def test_retrieve_unified_sources_returns_top_k_with_scores(monkeypatch):
    items = [{"citation": f"[d.pptx, Slide {i}]", "source_type": "slide"} for i in range(3)]
    vectors = np.array([[0, 1], [1, 0], [0.7, 0.7]], dtype=np.float32)
    monkeypatch.setattr(retrieval, "create_question_embedding", lambda q: np.array([1, 0], dtype=np.float32))
    results = retrieval.retrieve_unified_sources("q", items, vectors, top_k=2)
    assert [r["citation"] for r in results] == ["[d.pptx, Slide 1]", "[d.pptx, Slide 2]"]
    assert results[0]["score"] > results[1]["score"]
    assert "score" not in items[1], "items must not be mutated"


def test_filter_items_by_scope():
    items = [{"source_type": "pdf"}, {"source_type": "slide"}, {"source_type": "video"}]
    vectors = np.eye(3, dtype=np.float32)
    only_slides, v = retrieval.filter_items_by_scope(items, vectors, "Slides")
    assert only_slides == [{"source_type": "slide"}] and v.shape == (1, 3)
    assert retrieval.filter_items_by_scope(items, vectors, "All Materials")[1].shape == (3, 3)
    assert retrieval.filter_items_by_scope([items[0]], vectors[:1], "Video") == ([], None)


def test_expected_source_match_does_not_confuse_slide_7_and_70():
    sources = [{"citation": "[Deck.pptx, Slide 70]"}]
    assert evaluation.expected_source_matches("Deck.pptx, Slide 7", sources, "") == (False, False)
    assert evaluation.expected_source_matches(
        "Deck.pptx, Slide 7", [{"citation": "[deck.pptx,Slide 7]"}], "see [Deck.pptx, Slide 7]."
    ) == (True, True)
    assert evaluation.expected_source_matches("", sources, "") == (False, False)


def test_clean_metric_value_and_format():
    assert evaluation.clean_metric_value("0.123456") == 0.1235
    assert evaluation.clean_metric_value(float("nan")) is None
    assert evaluation.clean_metric_value(None) is None
    assert evaluation.format_metric(None) == "—"
    assert evaluation.format_metric(0.5, as_percent=True) == "50%"


def test_quick_benchmark_runs_refusal_first():
    cases = [{"id": i, "should_refuse": i == "off"} for i in ["a", "b", "c", "off"]]
    assert [c["id"] for c in evaluation.select_quick_benchmark_cases(cases)] == ["off", "a", "b"]


@pytest.mark.parametrize("path", ["evaluation_testset.json", "sample_materials/evaluation_testset_sample.json"])
def test_committed_test_sets_are_valid(monkeypatch, path):
    monkeypatch.setattr(evaluation, "EVALUATION_TESTSET_FILE", os.path.join(ROOT, path))
    cases = evaluation.load_evaluation_testset()
    assert len(cases) == 6
    assert sum(c["should_refuse"] for c in cases) == 1
    assert all(c["reference_answer"] for c in cases)


def test_malformed_test_set_gives_readable_error(monkeypatch, tmp_path):
    bad = tmp_path / "evaluation_testset.json"
    bad.write_text(json.dumps({"test_cases": [{"question": "Q?"}]}), encoding="utf-8")
    monkeypatch.setattr(evaluation, "EVALUATION_TESTSET_FILE", str(bad))
    with pytest.raises(ValueError, match="reference_answer"):
        evaluation.load_evaluation_testset()


def test_knowledge_tag_helpers():
    a = {"citation": "[d.pdf, Page 1]", "text": "k-means"}
    assert knowledge_item_key(a) == knowledge_item_key(dict(a))
    assert knowledge_item_key(a) != knowledge_item_key({**a, "text": "other"})
    assert source_topic_tag({"topic": "  K-Means  Clustering "}) == "K-Means Clustering"
    assert source_topic_tag({"topic": "General"}) == ""
    assert source_topic_tag(None) == ""
