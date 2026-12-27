import json
import math
from datetime import datetime, timedelta, timezone

import pytest
from streamlit.testing.v1 import AppTest

from learnlens.review_schedule import (
    BOX_INTERVALS_DAYS,
    MAX_BOX,
    clean_schedule,
    due_topics,
    due_topics_in_material,
    estimated_recall,
    format_relative,
    record_review,
    review_rows,
)

T0 = datetime(2026, 12, 25, 9, 0, tzinfo=timezone.utc)


def days(n):
    return timedelta(days=n)


def test_correct_answers_climb_the_boxes_and_space_out_reviews():
    schedule = {}
    now = T0
    expected_intervals = BOX_INTERVALS_DAYS[1:]
    for interval in expected_intervals:
        entry = record_review(schedule, "K-Means", True, now)
        assert datetime.fromisoformat(entry["due"]) - now == days(interval)
        now = datetime.fromisoformat(entry["due"])
    assert schedule["K-Means"]["box"] == MAX_BOX
    record_review(schedule, "K-Means", True, now)
    assert schedule["K-Means"]["box"] == MAX_BOX, "the top box is the ceiling"
    assert schedule["K-Means"]["reviews"] == len(expected_intervals) + 1


def test_wrong_answer_sends_topic_back_to_box_zero_within_minutes():
    schedule = {}
    record_review(schedule, "Linkage", True, T0)
    record_review(schedule, "Linkage", True, T0 + days(1))
    entry = record_review(schedule, "Linkage", False, T0 + days(4))
    assert entry["box"] == 0 and entry["lapses"] == 1
    assert datetime.fromisoformat(entry["due"]) - (T0 + days(4)) == timedelta(minutes=10)


def test_recall_is_90_percent_exactly_when_the_review_is_due():
    schedule = {}
    for box_interval in (BOX_INTERVALS_DAYS[1], BOX_INTERVALS_DAYS[2]):
        entry = record_review(schedule, "Topic", True, T0)
        assert estimated_recall(entry, T0) == pytest.approx(1.0)
        assert estimated_recall(entry, T0 + days(box_interval)) == pytest.approx(0.9)
        assert estimated_recall(entry, T0 + days(box_interval * 3)) == pytest.approx(0.9 ** 3)
    assert estimated_recall({"box": 1}, T0) == 0.0


def test_due_topics_most_forgotten_first():
    schedule = {}
    record_review(schedule, "Ward", True, T0)                 # due T0 + 1 day
    record_review(schedule, "Elbow", True, T0 - days(3))      # due T0 - 2 days: more forgotten
    record_review(schedule, "Distance", True, T0)
    record_review(schedule, "Distance", True, T0 + days(1))   # due T0 + 4 days
    now = T0 + days(1.5)
    assert due_topics(schedule, now) == ["Elbow", "Ward"]
    rows = review_rows(schedule, now)
    assert [r["topic"] for r in rows] == ["Elbow", "Ward", "Distance"]
    assert rows[0]["recall"] < rows[1]["recall"]
    assert not rows[2]["is_due"]


def test_due_topics_are_limited_to_the_loaded_material():
    schedule = {}
    for topic in ("K-Means Clustering", "Neural Networks"):
        record_review(schedule, topic, False, T0)
    later = T0 + days(1)
    items = [{"topic": "k-means  clustering"}, {"topic": "General"}, {"text": "untagged"}]
    assert due_topics_in_material(schedule, items, later) == ["K-Means Clustering"]
    assert sorted(due_topics_in_material(schedule, [{"text": "untagged"}], later)) == [
        "K-Means Clustering", "Neural Networks"]


def test_clean_schedule_drops_malformed_entries():
    good = record_review({}, "A", True, T0)
    cleaned = clean_schedule({
        "A": good,
        "B": {"box": "2", "due": good["due"], "last_review": good["last_review"]},
        "C": {"box": 9, "due": good["due"], "last_review": good["last_review"]},
        "D": {"box": 1, "due": "tomorrow", "last_review": good["last_review"]},
        "E": "broken",
    })
    assert set(cleaned) == {"A", "C"}
    assert cleaned["C"]["box"] == MAX_BOX
    assert clean_schedule(["not", "a", "dict"]) == {}


def test_format_relative():
    assert format_relative(T0 + days(3), T0) == "in 3 days"
    assert format_relative(T0 - timedelta(hours=2), T0) == "2 hours ago"
    assert format_relative(T0 + timedelta(minutes=1), T0) == "in 1 minute"
    assert format_relative(T0 + timedelta(seconds=20), T0) == "now"


def test_forgetting_curve_constant():
    # stability = interval / ln(1/0.9): about 9.5 x the interval
    from learnlens.review_schedule import stability_days
    assert stability_days(2) == pytest.approx(3 / math.log(1 / 0.9))


def test_quiz_answer_schedules_review_and_is_saved(tmp_path, monkeypatch):
    """record_quiz_mastery feeds the schedule; the learner file keeps it."""
    import learnlens.learner_state as learner_state

    state_file = tmp_path / "learner_state.json"
    monkeypatch.setattr(learner_state, "LEARNER_STATE_FILE", str(state_file))

    def script():
        import streamlit as st

        from learnlens.learner_model import record_quiz_mastery
        from learnlens.learner_state import save_learner_state

        record_quiz_mastery("Ward's Method", False)
        record_quiz_mastery("Elbow Method", True)
        save_learner_state()
        st.write(sorted(st.session_state.review_schedule))

    at = AppTest.from_function(script).run()
    assert not at.exception, [e.value for e in at.exception]
    saved = json.loads(state_file.read_text(encoding="utf-8"))["review_schedule"]
    assert saved["Ward's Method"]["box"] == 0 and saved["Ward's Method"]["lapses"] == 1
    assert saved["Elbow Method"]["box"] == 1


def test_review_question_also_reviews_its_target_topic():
    def script():
        import streamlit as st

        from learnlens.learner_model import record_quiz_mastery

        record_quiz_mastery("Kümeleme", True, review_of="Hiyerarşik Kümeleme")
        record_quiz_mastery("Minkowski", False, review_of="minkowski")
        st.session_state.result = {t: e["box"] for t, e in st.session_state.review_schedule.items()}

    at = AppTest.from_function(script).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state.result == {"Kümeleme": 1, "Hiyerarşik Kümeleme": 1, "Minkowski": 0}


def test_sidebar_review_badge():
    def script():
        from datetime import datetime, timedelta, timezone

        import streamlit as st

        from learnlens.review_schedule import record_review
        from learnlens.ui.sidebar import review_status

        now = datetime.now(timezone.utc)
        results = [review_status()]
        schedule = {}
        record_review(schedule, "Ward", True, now)                        # due in 1 day
        st.session_state.review_schedule = schedule
        results.append(review_status())
        record_review(schedule, "Elbow", False, now - timedelta(hours=1))  # due since 50 minutes
        record_review(schedule, "Linkage", True, now - timedelta(days=2))  # due since a day
        results.append(review_status())
        st.session_state.results = results

    at = AppTest.from_function(script).run()
    assert not at.exception, [e.value for e in at.exception]
    none, upcoming, due = at.session_state.results
    assert none is None
    assert upcoming[0].startswith("Next review in 23 hours") or upcoming[0] == "Next review in 1 day"
    assert due[0] == "2 topics due for review" and due[2] == "orange"
