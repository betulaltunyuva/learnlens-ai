import json

import pytest
from streamlit.testing.v1 import AppTest

import learnlens.config as config
import learnlens.learner_state as learner_state
from learnlens.learner_state import is_valid_learner_id, learner_state_path


@pytest.mark.parametrize("bad", ["../etc/passwd", "a/b", "short", "", None, "x" * 65, "abc def gh"])
def test_unsafe_learner_ids_are_rejected(bad):
    assert not is_valid_learner_id(bad)
    if bad is not None:  # None means "this session's id"
        with pytest.raises(ValueError):
            learner_state_path(bad)


def test_local_learner_keeps_the_original_file():
    assert learner_state_path("local") == learner_state.LEARNER_STATE_FILE


def save_goal_script():
    """Runs inside AppTest: pick the learner, store a goal, save."""
    import streamlit as st

    from learnlens.learner_state import load_learner_state, resolve_learner_id, save_learner_state

    resolve_learner_id()
    load_learner_state()
    goal = st.session_state.get("learner_profile", {}).get("goal", "")
    st.write(f"loaded goal: {goal}")
    st.session_state.learner_profile = {"level": "Beginner", "goal": f"goal of {st.session_state.learner_id}"}
    save_learner_state()


@pytest.fixture
def multi_user(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MULTI_USER", True)
    monkeypatch.setattr(config, "LEARNER_DATA_DIR", str(tmp_path / "learners"))
    monkeypatch.setattr(learner_state, "LEARNER_STATE_FILE", str(tmp_path / "learner_state.json"))
    return tmp_path


def test_each_learner_gets_an_own_file(multi_user):
    for learner_id in ("alice-0001", "bob-000002"):
        at = AppTest.from_function(save_goal_script)
        at.query_params["learner"] = learner_id
        at.run()
        assert not at.exception

    files = sorted(p.name for p in (multi_user / "learners").iterdir())
    assert files == ["alice-0001.json", "bob-000002.json"]
    alice = json.loads((multi_user / "learners" / "alice-0001.json").read_text(encoding="utf-8"))
    assert alice["learner_profile"]["goal"] == "goal of alice-0001"
    assert not (multi_user / "learner_state.json").exists(), "shared file must not be written"

    again = AppTest.from_function(save_goal_script)
    again.query_params["learner"] = "alice-0001"
    again.run()
    assert "loaded goal: goal of alice-0001" in again.markdown[0].value


def test_new_visitor_gets_a_random_id_in_the_url(multi_user):
    at = AppTest.from_function(save_goal_script).run()
    assert not at.exception
    new_id = at.query_params["learner"][0] if isinstance(at.query_params["learner"], list) else at.query_params["learner"]
    assert is_valid_learner_id(new_id)
    assert (multi_user / "learners" / f"{new_id}.json").exists()


def test_invalid_url_id_is_replaced_not_used(multi_user):
    at = AppTest.from_function(save_goal_script)
    at.query_params["learner"] = "../../evil"
    at.run()
    assert not at.exception
    assert not any("evil" in p.name for p in multi_user.rglob("*"))
