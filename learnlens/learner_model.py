"""EMA mastery, canonical topics and conversation evidence."""

from __future__ import annotations

from typing import Any, Iterable, Sequence
from learnlens.schemas import KnowledgeUnit

import os
import streamlit as st
import unicodedata
from learnlens.grounding import is_refusal_answer
from learnlens.knowledge_tags import source_topic_tag
from learnlens.review_schedule import record_review
from learnlens.text_utils import normalize_topic_key


DEFAULT_TOPIC_MASTERY = 0.50

# Quiz evidence: correct = 1.0, incorrect = 0.0
QUIZ_MASTERY_ALPHA = 0.30

# Conversation-based heuristic evidence. Asking the tutor
# about a topic does not prove the student learned it, so
# these updates are deliberately small.
CONVERSATION_EVIDENCE = 0.55
CONVERSATION_ALPHA = 0.05

CONVERSATION_STRUGGLE_EVIDENCE = 0.35
CONVERSATION_STRUGGLE_ALPHA = 0.08

STRUGGLE_SIGNALS = [
    "anlamadım",
    "anlamadim",
    "anlamıyorum",
    "anlamiyorum",
    "zorlanıyorum",
    "zorlaniyorum",
    "karıştırıyorum",
    "karistiriyorum",
    "karıştırdım",
    "kafam karıştı",
    "bilmiyorum",
    "i don't understand",
    "i dont understand",
    "i do not understand",
    "i didn't understand",
    "i'm confused",
    "im confused",
    "i am confused",
    "i'm struggling",
    "i am struggling",
    "i don't know",
    "i dont know",
    "i mix up",
    "i keep mixing"
]


def canonical_topic_name(topic: object) -> str:
    """
    Maps a topic label to the spelling already used by the
    learner model or the knowledge tags when they differ only in
    whitespace / casing. Different topics are never merged.
    """

    cleaned = " ".join(
        unicodedata.normalize(
            "NFC",
            str(topic or "")
        ).split()
    )

    if not cleaned:
        return "General"

    key = normalize_topic_key(cleaned)

    known_topics = list(
        st.session_state.get("topic_performance", {})
    ) + list(
        st.session_state.get("learner_mastery", {})
    )

    cache = st.session_state.get("knowledge_tags_cache")

    if isinstance(cache, dict):
        known_topics += [
            tags.get("topic", "")
            for tags in cache.values()
            if isinstance(tags, dict)
        ]

    for known_topic in known_topics:

        if (
            known_topic
            and normalize_topic_key(known_topic) == key
        ):
            return known_topic

    return cleaned


def ema_update(old_mastery: float, evidence: float, alpha: float) -> float:
    """
    The single mastery update rule used everywhere
    (quiz answers, tutor conversations, simulations):

        new = old * (1 - alpha) + evidence * alpha
    """

    new_mastery = (
        old_mastery * (1 - alpha)
        + evidence * alpha
    )

    return max(0.0, min(1.0, new_mastery))


def update_learner_mastery(topic: object, evidence: float, alpha: float):

    if not isinstance(
        st.session_state.get("learner_mastery"),
        dict
    ):
        st.session_state.learner_mastery = {}

    topic = canonical_topic_name(topic)

    old_mastery = float(
        st.session_state.learner_mastery.get(
            topic,
            DEFAULT_TOPIC_MASTERY
        )
    )

    new_mastery = ema_update(
        old_mastery,
        evidence,
        alpha
    )

    st.session_state.learner_mastery[topic] = round(
        new_mastery,
        4
    )

    return new_mastery


def record_quiz_mastery(topic: object, is_correct: bool, review_of: object = None):
    """
    An assessment or diagnostic answer: EMA mastery evidence and a review
    of the topic for spaced repetition (learnlens/review_schedule.py).
    A question asked to review a due topic (review_of) also counts as a
    review of that topic, even when its source is tagged differently.
    """

    topic = canonical_topic_name(topic)

    if not isinstance(st.session_state.get("review_schedule"), dict):
        st.session_state.review_schedule = {}

    record_review(st.session_state.review_schedule, topic, is_correct)

    if review_of and normalize_topic_key(review_of) != normalize_topic_key(topic):
        record_review(
            st.session_state.review_schedule,
            canonical_topic_name(review_of),
            is_correct
        )

    return update_learner_mastery(
        topic,
        1.0 if is_correct else 0.0,
        QUIZ_MASTERY_ALPHA
    )


def has_struggle_signal(question: object) -> bool:

    text = unicodedata.normalize(
        "NFC",
        str(question or "")
    ).casefold()

    return any(
        signal in text
        for signal in STRUGGLE_SIGNALS
    )


def detect_conversation_topic(question: str, retrieved_sources: Sequence[KnowledgeUnit]):
    """
    1. Topic metadata of the most relevant retrieved source
       (knowledge tags or video segment topic).
    2. A topic already in the learner model that appears in
       the question or in the top retrieved text.
    3. Fallback: file name of the top retrieved source.
    """

    for source in retrieved_sources:

        topic = source_topic_tag(source)

        if topic:
            return topic

    known_topics = set(
        st.session_state.get("learner_mastery", {})
    ) | set(
        st.session_state.get("topic_performance", {})
    )

    haystack = str(question).casefold()

    if retrieved_sources:
        haystack += " " + str(
            retrieved_sources[0].get("text", "")
        ).casefold()

    for topic in sorted(
        known_topics,
        key=len,
        reverse=True
    ):

        if topic and topic.casefold() in haystack:
            return topic

    if retrieved_sources:

        file_stem = os.path.splitext(
            str(retrieved_sources[0].get("file", ""))
        )[0].strip()

        if file_stem:
            return file_stem

    return "General"


def record_conversation_mastery(
    question: str,
    retrieved_sources: Sequence[KnowledgeUnit],
    answer: str,
):
    """
    Conversation-based heuristic evidence.

    A successful tutoring interaction is weak evidence of
    progress (evidence 0.55, alpha 0.05). If the student
    explicitly signals difficulty ("anlamadım",
    "zorlanıyorum", "I'm confused" ...), it is weak evidence
    of a gap (evidence 0.35, alpha 0.08). Refusals
    (off-material questions) do not update the model.
    """

    if is_refusal_answer(answer):
        return None

    topic = canonical_topic_name(
        detect_conversation_topic(
            question,
            retrieved_sources
        )
    )

    struggle = has_struggle_signal(question)

    if struggle:
        evidence = CONVERSATION_STRUGGLE_EVIDENCE
        alpha = CONVERSATION_STRUGGLE_ALPHA
    else:
        evidence = CONVERSATION_EVIDENCE
        alpha = CONVERSATION_ALPHA

    new_mastery = update_learner_mastery(
        topic,
        evidence,
        alpha
    )

    if not isinstance(
        st.session_state.get("conversation_counts"),
        dict
    ):
        st.session_state.conversation_counts = {}

    st.session_state.conversation_counts[topic] = (
        int(
            st.session_state.conversation_counts.get(
                topic,
                0
            )
        )
        + 1
    )

    return {
        "topic": topic,
        "mastery": new_mastery,
        "struggle": struggle
    }


def mastery_status_label(mastery: float) -> str:

    if mastery >= 0.75:
        return "🟢 Mastered"

    if mastery >= 0.50:
        return "🟡 Developing"

    return "🔴 Needs Review"


# ---------------------------------------------------
# SIMULATED PERSONALIZATION BENCHMARK
# ---------------------------------------------------

PERSONALIZATION_PROFILES: list[dict[str, Any]] = [
    {
        "profile": "Beginner",
        "initial_mastery": 0.30,
        "session_1": [False, False, True],
        "session_2": [True, True, True]
    },
    {
        "profile": "Intermediate",
        "initial_mastery": 0.50,
        "session_1": [False, True, True],
        "session_2": [True, True, True]
    },
    {
        "profile": "Advanced",
        "initial_mastery": 0.70,
        "session_1": [True, True, True],
        "session_2": [True, True, True]
    }
]


def format_evidence_sequence(sequence: Iterable[bool]) -> str:

    return ", ".join(
        "correct" if is_correct else "incorrect"
        for is_correct in sequence
    )


def run_personalization_benchmark() -> list[dict[str, Any]]:
    """
    Deterministic simulation (no API calls) that replays
    synthetic quiz evidence through the same ema_update rule
    used for real learners.
    """

    rows = []

    for profile in PERSONALIZATION_PROFILES:

        mastery = profile["initial_mastery"]

        for is_correct in profile["session_1"]:
            mastery = ema_update(
                mastery,
                1.0 if is_correct else 0.0,
                QUIZ_MASTERY_ALPHA
            )

        after_session_1 = mastery

        for is_correct in profile["session_2"]:
            mastery = ema_update(
                mastery,
                1.0 if is_correct else 0.0,
                QUIZ_MASTERY_ALPHA
            )

        after_session_2 = mastery

        rows.append({
            "Profile": profile["profile"],
            "Session 1 Evidence": format_evidence_sequence(
                profile["session_1"]
            ),
            "Session 2 Evidence": format_evidence_sequence(
                profile["session_2"]
            ),
            "Initial Mastery": round(
                profile["initial_mastery"],
                3
            ),
            "After Session 1": round(after_session_1, 3),
            "After Session 2": round(after_session_2, 3),
            "Mastery Gain": round(
                after_session_2 - profile["initial_mastery"],
                3
            )
        })

    return rows
