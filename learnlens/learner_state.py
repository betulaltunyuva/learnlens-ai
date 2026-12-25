"""Persistent learner state, one JSON file per learner.

Single-user mode (default) keeps the original learner_state.json.
Multi-user mode (LEARNLENS_MULTI_USER=1) gives every visitor an own
learner id, carried in the URL as ?learner=<id>, and stores progress in
data/learners/<id>.json, so visitors never overwrite each other.
"""

from __future__ import annotations

from typing import TypeGuard


import json
import os
import re
import uuid

import streamlit as st
from learnlens import config
from learnlens.config import APP_DIR
from learnlens.review_schedule import clean_schedule


# ---------------------------------------------------
# PERSISTENT LEARNER STATE
# ---------------------------------------------------

LEARNER_STATE_FILE = os.path.join(
    APP_DIR,
    "learner_state.json"
)

LOCAL_LEARNER_ID = "local"

# Ids become file names: only safe characters, no path separators.
LEARNER_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{8,64}")


def is_valid_learner_id(learner_id: object) -> TypeGuard[str]:

    return bool(
        isinstance(learner_id, str)
        and LEARNER_ID_PATTERN.fullmatch(learner_id)
    )


def resolve_learner_id() -> str:
    """
    Picks this session's learner id once and stores it in
    st.session_state.learner_id. In multi-user mode a valid
    ?learner= query parameter is reused, otherwise a new random
    id is created and written to the URL so the visitor can
    bookmark it and continue later.
    """

    if not config.MULTI_USER:
        st.session_state.learner_id = LOCAL_LEARNER_ID
        return LOCAL_LEARNER_ID

    requested = st.query_params.get("learner")

    if is_valid_learner_id(requested):
        learner_id = requested
    else:
        learner_id = uuid.uuid4().hex
        st.query_params["learner"] = learner_id

    st.session_state.learner_id = learner_id

    return learner_id


def learner_state_path(learner_id: str | None = None) -> str:

    if learner_id is None:
        learner_id = st.session_state.get(
            "learner_id",
            LOCAL_LEARNER_ID
        )

    if learner_id == LOCAL_LEARNER_ID:
        return LEARNER_STATE_FILE

    if not is_valid_learner_id(learner_id):
        raise ValueError("Invalid learner id.")

    return os.path.join(
        config.LEARNER_DATA_DIR,
        learner_id + ".json"
    )


def save_learner_state() -> bool:

    state_data = {
        "learner_profile": st.session_state.get(
            "learner_profile",
            {
                "level": "Intermediate",
                "goal": "",
                "explanation_style": "Balanced",
                "diagnostic_completed": False,
                "diagnostic_score": 0,
                "diagnostic_total": 0
            }
        ),
        "quiz_score": st.session_state.get(
            "quiz_score",
            0
        ),
        "quiz_total": st.session_state.get(
            "quiz_total",
            0
        ),
        "quiz_difficulty": st.session_state.get(
            "quiz_difficulty",
            "Medium"
        ),
        "quiz_correct_streak": st.session_state.get(
            "quiz_correct_streak",
            0
        ),
        "quiz_question_number": st.session_state.get(
            "quiz_question_number",
            0
        ),
        "topic_performance": st.session_state.get(
            "topic_performance",
            {}
        ),
        "quiz_history": st.session_state.get(
            "quiz_history",
            []
        ),
        "learner_mastery": st.session_state.get(
            "learner_mastery",
            {}
        ),
        "conversation_counts": st.session_state.get(
            "conversation_counts",
            {}
        ),
        "review_schedule": st.session_state.get(
            "review_schedule",
            {}
        )
    }

    state_file = learner_state_path()

    temporary_file = (
        state_file
        + ".tmp"
    )

    # A locked file (e.g. OneDrive sync) must never break
    # a quiz submit or tutor answer: warn and continue.
    try:

        os.makedirs(
            os.path.dirname(state_file),
            exist_ok=True
        )

        with open(
            temporary_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                state_data,
                file,
                ensure_ascii=False,
                indent=4
            )

        os.replace(
            temporary_file,
            state_file
        )

        return True

    except Exception as e:

        st.warning(
            "Learner progress could not be saved "
            f"({type(e).__name__}). "
            "It is kept for this session."
        )

        return False


def load_learner_state() -> None:

    state_file = learner_state_path()

    if not os.path.exists(
        state_file
    ):
        return

    try:

        with open(
            state_file,
            "r",
            encoding="utf-8"
        ) as file:

            state_data = json.load(
                file
            )

        persistent_keys = [
            "learner_profile",
            "quiz_score",
            "quiz_total",
            "quiz_difficulty",
            "quiz_correct_streak",
            "quiz_question_number",
            "topic_performance",
            "quiz_history",
            "learner_mastery",
            "conversation_counts",
            "review_schedule"
        ]

        dict_keys = [
            "learner_profile",
            "topic_performance",
            "learner_mastery",
            "conversation_counts",
            "review_schedule"
        ]

        for key in persistent_keys:

            if key in state_data:

                # Skip values with an unexpected type so a
                # hand-edited state file cannot crash the app.
                if (
                    key in dict_keys
                    and not isinstance(state_data[key], dict)
                ):
                    continue

                if (
                    key == "quiz_history"
                    and not isinstance(state_data[key], list)
                ):
                    continue

                st.session_state[
                    key
                ] = state_data[
                    key
                ]

        # These values belong only to the current screen/run.
        st.session_state.quiz_question = None
        st.session_state.quiz_answered = False
        st.session_state.seen_questions = set()
        st.session_state.last_answer_correct = False
        st.session_state.last_feedback = ""

    except Exception as e:

        st.warning(
            f"Saved learner state could not be loaded: {e}"
        )


def ensure_core_state() -> None:
    """
    Guarantees every core learner/assessment key exists with a
    valid type, whatever learner_state.json contained (missing
    keys, wrong types, old format). Runs on every rerun; it only
    fills or repairs values, it never clears valid history.
    """

    expected_types = {
        "quiz_score": (int, 0),
        "quiz_total": (int, 0),
        "quiz_correct_streak": (int, 0),
        "quiz_question_number": (int, 0),
        "topic_performance": (dict, {}),
        "quiz_history": (list, []),
        "learner_mastery": (dict, {}),
        "conversation_counts": (dict, {})
    }

    for key, (expected_type, default_value) in expected_types.items():

        value = st.session_state.get(key)

        if (
            not isinstance(value, expected_type)
            or isinstance(value, bool)
        ):
            st.session_state[key] = (
                default_value.copy()
                if isinstance(default_value, (dict, list))
                else default_value
            )

    if st.session_state.quiz_score > st.session_state.quiz_total:
        st.session_state.quiz_score = st.session_state.quiz_total

    if st.session_state.get("quiz_difficulty") not in (
        "Easy",
        "Medium",
        "Hard"
    ):
        st.session_state.quiz_difficulty = "Medium"

    # Topic stats must have numeric correct/total (total > 0);
    # malformed entries are dropped instead of crashing views.
    st.session_state.topic_performance = {
        str(topic): {
            "correct": int(stats.get("correct", 0)),
            "total": int(stats.get("total", 0))
        }
        for topic, stats in st.session_state.topic_performance.items()
        if isinstance(stats, dict)
        and isinstance(stats.get("total"), int)
        and stats.get("total", 0) > 0
        and isinstance(stats.get("correct", 0), int)
    }

    st.session_state.learner_mastery = {
        str(topic): min(1.0, max(0.0, float(value)))
        for topic, value in st.session_state.learner_mastery.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
    }

    st.session_state.quiz_history = [
        item for item in st.session_state.quiz_history
        if isinstance(item, dict)
    ]

    st.session_state.review_schedule = clean_schedule(
        st.session_state.get("review_schedule")
    )

    st.session_state.setdefault("quiz_question", None)
    st.session_state.setdefault("quiz_answered", False)
    st.session_state.setdefault("seen_questions", set())
    st.session_state.setdefault("last_answer_correct", False)
    st.session_state.setdefault("last_feedback", "")
