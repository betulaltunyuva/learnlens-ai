"""Runs the whole Streamlit app headless (no uploads, so no Gemini calls)."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import learnlens.evaluation as evaluation
import learnlens.knowledge_tags as knowledge_tags
import learnlens.learner_state as learner_state

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def isolated_files(monkeypatch, tmp_path):
    # Keep the developer's own learner progress and caches untouched.
    monkeypatch.setattr(learner_state, "LEARNER_STATE_FILE", str(tmp_path / "learner_state.json"))
    monkeypatch.setattr(knowledge_tags, "KNOWLEDGE_TAGS_FILE", str(tmp_path / "knowledge_tags.json"))
    monkeypatch.setattr(evaluation, "EVALUATION_RESULTS_JSON", str(tmp_path / "evaluation_results.json"))
    monkeypatch.setattr(evaluation, "EVALUATION_RESULTS_CSV", str(tmp_path / "evaluation_results.csv"))


def test_app_renders_every_tab_without_errors(isolated_files):
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 9
    assert at.error == [] or all("API key" not in e.value for e in at.error)
    assert any("No slides uploaded yet" in i.value for i in at.info)


def test_app_renders_in_public_demo_mode(isolated_files, monkeypatch, tmp_path):
    import learnlens.config as config

    monkeypatch.setattr(config, "MULTI_USER", True)
    monkeypatch.setattr(config, "LEARNER_DATA_DIR", str(tmp_path / "learners"))
    monkeypatch.setattr(config, "MAX_CALLS_PER_SESSION", 40)
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    captions = " ".join(c.value for c in at.sidebar.caption)
    assert "AI requests this session: 0 / 40" in captions
    assert "?learner=" in captions
