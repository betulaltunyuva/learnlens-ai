import pytest

from learnlens.learner_model import (
    QUIZ_MASTERY_ALPHA,
    ema_update,
    has_struggle_signal,
    mastery_status_label,
    run_personalization_benchmark,
)


def test_ema_update_rule_and_bounds():
    assert ema_update(0.5, 1.0, 0.3) == pytest.approx(0.65)
    assert ema_update(0.5, 0.0, 0.3) == pytest.approx(0.35)
    assert ema_update(0.9, 5.0, 1.0) == 1.0
    assert ema_update(0.1, -5.0, 1.0) == 0.0


def test_mastery_status_thresholds():
    assert mastery_status_label(0.75).endswith("Mastered")
    assert mastery_status_label(0.5).endswith("Developing")
    assert mastery_status_label(0.49).endswith("Needs Review")


def test_struggle_signals_in_turkish_and_english():
    assert has_struggle_signal("Bunu hiç anlamadım")
    assert has_struggle_signal("I'm confused about linkage")
    assert not has_struggle_signal("What is Ward's method?")


def test_personalization_benchmark_matches_documented_table():
    # Values published in TRACK_D_STATUS.md.
    rows = {r["Profile"]: r for r in run_personalization_benchmark()}
    assert QUIZ_MASTERY_ALPHA == 0.30
    assert rows["Beginner"]["After Session 1"] == 0.403
    assert rows["Beginner"]["After Session 2"] == 0.795
    assert rows["Intermediate"]["After Session 2"] == 0.891
    assert rows["Advanced"]["Mastery Gain"] == 0.265
