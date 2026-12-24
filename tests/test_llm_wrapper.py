import os
import subprocess
import sys
import types

import httpx
import pytest
from google.genai import errors
from streamlit.testing.v1 import AppTest

import learnlens.config as config
import learnlens.llm as llm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FlakyModels:
    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = 0

    def generate_content(self, model, contents, config=None):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return types.SimpleNamespace(text="ok")


@pytest.fixture
def no_sleep(monkeypatch):
    delays = []
    monkeypatch.setattr(llm.time, "sleep", delays.append)
    return delays


def install(monkeypatch, failures):
    models = FlakyModels(failures)
    monkeypatch.setattr(llm, "client", types.SimpleNamespace(models=models))
    return models


def server_error(code=503):
    return errors.ServerError(code, {"error": {"code": code, "message": "unavailable"}})


def test_transient_errors_are_retried_with_backoff(monkeypatch, no_sleep):
    models = install(monkeypatch, [server_error(), httpx.ReadTimeout("slow")])
    assert llm.generate_content(model="m", contents="hi").text == "ok"
    assert models.calls == 3
    assert len(no_sleep) == 2 and no_sleep[1] > no_sleep[0]


def test_gives_up_after_max_attempts(monkeypatch, no_sleep):
    models = install(monkeypatch, [server_error()] * 5)
    with pytest.raises(errors.ServerError):
        llm.generate_content(model="m", contents="hi")
    assert models.calls == llm.MAX_ATTEMPTS


@pytest.mark.parametrize("error", [
    errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}),
    errors.ClientError(400, {"error": {"code": 400, "message": "bad request"}}),
    ValueError("not an API error"),
])
def test_quota_and_client_errors_are_not_retried(monkeypatch, no_sleep, error):
    models = install(monkeypatch, [error])
    with pytest.raises(type(error)):
        llm.generate_content(model="m", contents="hi")
    assert models.calls == 1 and no_sleep == []


def test_missing_key_does_not_crash_on_import(tmp_path):
    env = {**os.environ, "GEMINI_API_KEY": "", "GOOGLE_API_KEY": "", "PYTHONPATH": ROOT}
    result = subprocess.run(
        [sys.executable, "-c", "import learnlens.llm as l; assert l.client is None"],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr[-500:]


def test_app_shows_a_clear_message_without_key(monkeypatch):
    monkeypatch.setattr(config, "API_KEY", None)
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120).run()
    assert not at.exception
    assert any("API key could not be found" in e.value for e in at.error)


@pytest.mark.parametrize("text", [None, "", "   "])
def test_empty_or_blocked_responses_raise_a_readable_error(text):
    with pytest.raises(ValueError, match="empty response"):
        llm.response_text(types.SimpleNamespace(text=text))
    assert llm.response_text(types.SimpleNamespace(text="ok")) == "ok"


def test_embedding_count_mismatch_is_an_error():
    good = types.SimpleNamespace(embeddings=[types.SimpleNamespace(values=[0.1, 0.2])])
    assert llm.embedding_values(good, 1) == [[0.1, 0.2]]
    with pytest.raises(ValueError, match="1 embeddings for 2 texts"):
        llm.embedding_values(good, 2)
    with pytest.raises(ValueError):
        llm.embedding_values(types.SimpleNamespace(embeddings=None), 1)


def budget_script():
    """Runs inside AppTest: four model calls against a budget of 3."""
    import types as pytypes

    import streamlit as st

    import learnlens.llm as llm

    llm.client = pytypes.SimpleNamespace(models=pytypes.SimpleNamespace(
        generate_content=lambda **kwargs: pytypes.SimpleNamespace(text="ok")))
    outcomes = []
    for _ in range(4):
        try:
            llm.generate_content(model="m", contents="hi")
            outcomes.append("ok")
        except llm.CallBudgetExceeded:
            outcomes.append("blocked")
    st.write(f"{outcomes} used={st.session_state.model_calls_used}")


def test_session_call_budget_blocks_requests_past_the_limit(monkeypatch):
    monkeypatch.setattr(config, "MAX_CALLS_PER_SESSION", 3)
    monkeypatch.setattr(llm, "client", llm.client)  # restored after the test
    at = AppTest.from_function(budget_script).run()
    assert not at.exception
    assert at.markdown[0].value == "['ok', 'ok', 'ok', 'blocked'] used=3"


def test_no_budget_by_default_and_outside_the_app(monkeypatch):
    monkeypatch.setattr(config, "MAX_CALLS_PER_SESSION", 3)
    for _ in range(5):
        llm.charge_call_budget()  # no Streamlit session: never blocks
    monkeypatch.setattr(config, "MAX_CALLS_PER_SESSION", 0)
    llm.charge_call_budget(weight=1000)
