import os
import re

import numpy as np
import pytest

import learnlens.config as config
from learnlens.evaluation import aggregate_runs, load_evaluation_testset, retrieval_metrics, source_rank
from learnlens.ingestion import extract_pptx_slides
from learnlens.retrieval import make_knowledge_units

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTENDED = os.path.join(ROOT, "sample_materials", "evaluation_testset_extended.json")


def test_source_rank_is_one_based_and_exact():
    sources = [{"citation": "[d.pptx, Slide 70]"}, {"citation": "[d.pptx, Slide 7]"}]
    assert source_rank("d.pptx, Slide 7", sources) == 2
    assert source_rank("d.pptx, Slide 9", sources) is None
    assert source_rank("lecture.mp4", [{"citation": "[lecture.mp4, 00:15 - 00:44]"}]) == 1


def test_retrieval_metrics():
    metrics = retrieval_metrics([1, 2, None, 4])
    assert metrics == {"cases": 4, "hit@1": 0.25, "hit@3": 0.5, "hit@6": 0.75, "mrr": round((1 + 0.5 + 0.25) / 4, 4)}
    assert retrieval_metrics([])["mrr"] is None


def test_aggregate_runs_mean_and_sample_std():
    runs = [{"m": 0.5}, {"m": 0.7}, {"m": None}]
    assert aggregate_runs(runs, ["m", "missing"]) == {
        "m": {"mean": 0.6, "std": 0.1414, "runs": 2},
        "missing": {"mean": None, "std": None, "runs": 0},
    }
    assert aggregate_runs([{"m": 0.5}], ["m"])["m"]["std"] == 0.0


def test_make_knowledge_units_sets_type_and_citation():
    pdf = ([{"file": "n.pdf", "page": 2, "text": "a"}], np.ones((1, 3)))
    video = ([{"file": "v.mp4", "start": "00:15", "end": "00:44", "text": "b"}], np.zeros((1, 3)))
    items, vectors = make_knowledge_units(pdf=pdf, video=video)
    assert [i["citation"] for i in items] == ["[n.pdf, Page 2]", "[v.mp4, 00:15 - 00:44]"]
    assert [i["source_type"] for i in items] == ["pdf", "video"]
    assert vectors.shape == (2, 3)
    assert make_knowledge_units() == ([], None)


def test_extended_test_set_is_valid_and_points_at_real_sources():
    cases = load_evaluation_testset(EXTENDED)
    assert len(cases) == 33
    assert sum(c["should_refuse"] for c in cases) == 6
    assert len({c["id"] for c in cases}) == len(cases)

    deck = open(os.path.join(ROOT, "sample_materials", "Clustering_Lecture.pptx"), "rb").read()
    slide_numbers = {s["slide"] for s in extract_pptx_slides("Clustering_Lecture.pptx", deck)}
    for case in cases:
        source = case["expected_source"]
        if match := re.fullmatch(r"Clustering_Lecture\.pptx, Slide (\d+)", source):
            assert int(match.group(1)) in slide_numbers, case["id"]
        elif match := re.fullmatch(r"kmeans_notes\.pdf, Page (\d+)", source):
            assert int(match.group(1)) in (1, 2), case["id"]
        else:
            assert source in ("hierarchical_clustering_lecture.mp4", ""), case["id"]


def test_judge_model_differs_from_answer_model_by_default():
    if os.getenv("LEARNLENS_JUDGE_MODEL"):
        pytest.skip("judge model overridden in this environment")
    assert config.JUDGE_MODEL != config.GENERATION_MODEL


def test_ragas_failure_keeps_answer_refusal_and_source_results(monkeypatch):
    import learnlens.evaluation as evaluation

    sources = [{"citation": "[d.pptx, Slide 7]", "text": "k-means minimizes SSE"}]
    monkeypatch.setattr(evaluation, "retrieve_unified_sources", lambda *a, **k: sources)
    monkeypatch.setattr(evaluation, "answer_unified_question", lambda *a, **k: "It minimizes SSE [d.pptx, Slide 7].")

    def judge_unavailable(*args, **kwargs):
        raise RuntimeError("Error code: 404 - model not available")

    monkeypatch.setattr(evaluation, "run_ragas_evaluation", judge_unavailable)
    case = {"id": "c", "question": "Q?", "reference_answer": "SSE", "expected_source": "d.pptx, Slide 7", "should_refuse": False}
    result = evaluation.run_benchmark_case(case, [], None, {}, {})
    assert result["status"] == "ok"
    assert result["refusal_correct"] is True and result["source_match"] is True
    assert result["faithfulness"] is None and "404" in result["ragas_error"]

    def quota(*args, **kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(evaluation, "run_ragas_evaluation", quota)
    assert evaluation.run_benchmark_case(case, [], None, {}, {})["status"] == "quota_error"


@pytest.mark.parametrize("faithful, hallucinated, reliable", [
    ([1.0, 1.0, 0.67], [0.0, 0.0, 0.0], True),
    ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], False),   # observed with lite judges
])
def test_judge_calibration_flags_a_judge_that_cannot_separate(monkeypatch, faithful, hallucinated, reliable):
    import learnlens.evaluation as evaluation

    queue = {"faithful": list(faithful), "hallucinated": list(hallucinated)}

    def fake_judge(question, answer, contexts):
        label = "faithful" if answer == evaluation.CALIBRATION_ANSWERS["faithful"] else "hallucinated"
        return queue[label].pop(0)

    monkeypatch.setattr(evaluation, "judge_faithfulness", fake_judge)
    result = evaluation.calibrate_judge(repeats=3)
    assert result["reliable"] is reliable
    assert result["faithful"] == [round(v, 3) for v in faithful]
