import pytest

import learnlens.assessment as assessment
from learnlens.assessment import compute_question_repetition_rate, format_repetition_rate, is_similar_question
from learnlens.llm import QUOTA_ERROR_MESSAGE, clean_json_response, describe_api_error, is_quota_error


def test_similar_questions_are_detected():
    assert is_similar_question("What does k-means minimize?", "  what does K-means   minimize? ")
    assert is_similar_question("What does k-means minimize?", "What does k-means minimise?")
    assert not is_similar_question("What does k-means minimize?", "How does single linkage work?")


def test_repetition_rate_counts_repeats_once():
    history = [
        {"question": "What is Ward's method?"},
        {"question": "what is ward's method?"},
        {"question": "How is a dendrogram cut?"},
        {"question": ""},
        "not a dict",
    ]
    rate = compute_question_repetition_rate(history)
    assert rate["repeated_questions"] == 1
    assert rate["total_questions"] == 3
    assert format_repetition_rate(rate) == "1 / 3 repeated — 33.3%"


def test_clean_json_response_strips_code_fences():
    assert clean_json_response('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert clean_json_response('  {"a": 1} ') == '{"a": 1}'


class QuotaError(Exception):
    status_code = 429


def test_quota_errors_are_detected_also_when_wrapped():
    assert is_quota_error(QuotaError("too many"))
    assert is_quota_error(RuntimeError("RESOURCE_EXHAUSTED: quota"))
    try:
        try:
            raise QuotaError("inner")
        except QuotaError as inner:
            raise RuntimeError("RAGAS failed") from inner
    except RuntimeError as wrapped:
        assert is_quota_error(wrapped)
    assert not is_quota_error(ValueError("bad JSON"))
    assert describe_api_error(QuotaError()) == QUOTA_ERROR_MESSAGE


QUESTION = {
    "question": "What does k-means minimize?",
    "correct_answer": "The within-cluster sum of squared errors.",
    "explanation": "Slide 7.",
}


def test_grade_open_answer_parses_model_json(fake_client):
    models = fake_client(assessment, ['```json\n{"is_correct": true, "feedback": "Right."}\n```'])
    assert assessment.grade_open_answer(QUESTION, "the SSE") == (True, "Right.")
    assert "the SSE" in models.prompts[0]


def test_grade_open_answer_rejects_unreadable_output(fake_client):
    fake_client(assessment, ["not json"])
    with pytest.raises(ValueError):
        assessment.grade_open_answer(QUESTION, "the SSE")
