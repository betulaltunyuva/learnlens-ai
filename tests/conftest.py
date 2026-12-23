import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# The Gemini client is created at import time; a dummy key keeps tests offline
# (no test calls the real API).
os.environ.setdefault("GEMINI_API_KEY", "test-key")


class FakeModels:
    """Stands in for client.models: returns queued texts, records prompts."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.configs = []

    def generate_content(self, model, contents, config=None):
        self.prompts.append(contents)
        self.configs.append(config)
        return types.SimpleNamespace(text=self.responses.pop(0))


@pytest.fixture
def fake_client(monkeypatch):
    """Usage: models = fake_client(module, ['{"a": 1}'])

    All model calls go through learnlens.llm, so the fake replaces
    learnlens.llm.client (module is kept for readability at call sites).
    """
    import learnlens.llm as llm

    def install(module, responses):
        models = FakeModels(responses)
        monkeypatch.setattr(llm, "client", types.SimpleNamespace(models=models))
        return models

    return install
