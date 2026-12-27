"""Sidebar: session status (no API calls)."""

import streamlit as st
from learnlens import config
from learnlens.retrieval import build_unified_knowledge_base
from learnlens.review_schedule import format_relative, review_rows
from learnlens.ui.components import eyebrow_label


def review_status() -> tuple[str, str, str] | None:
    """(label, icon, color) of the spaced-repetition badge, or None without a schedule."""

    rows = review_rows(st.session_state.get("review_schedule") or {})

    if not rows:
        return None

    due = sum(1 for row in rows if row["is_due"])

    if due:
        return (
            f"{due} topic{'s' if due != 1 else ''} due for review",
            ":material/history:",
            "orange"
        )

    return (
        f"Next review {format_relative(rows[0]['due'])}",
        ":material/event_available:",
        "gray"
    )


# ===================================================
# SIDEBAR - SESSION STATUS
# (rendered last so it reflects this run's uploads;
# no API calls)
# ===================================================

def render():

    st.markdown("### 🎓 Learning Session")

    status_items, _ = build_unified_knowledge_base()

    status_counts = {
        "pdf": 0,
        "slide": 0,
        "video": 0
    }

    for status_item in status_items:
        status_counts[status_item["source_type"]] = (
            status_counts.get(status_item["source_type"], 0) + 1
        )

    # -------------------------------------------
    # SESSION
    # -------------------------------------------

    eyebrow_label("Session")

    st.metric(
        "Knowledge units",
        len(status_items)
    )

    side_pdf, side_slides, side_video = st.columns(3)

    with side_pdf:
        st.caption("PDF")
        st.markdown(f"**{status_counts['pdf']}**")

    with side_slides:
        st.caption("Slides")
        st.markdown(f"**{status_counts['slide']}**")

    with side_video:
        st.caption("Video")
        st.markdown(f"**{status_counts['video']}**")

    if not status_items:
        st.caption(
            "Upload learning materials to start."
        )

    st.divider()

    # -------------------------------------------
    # LEARNER
    # -------------------------------------------

    eyebrow_label("Learner")

    status_profile = st.session_state.get(
        "learner_profile",
        {}
    )

    side_level, side_difficulty = st.columns(2)

    with side_level:

        st.metric(
            "Level",
            status_profile.get("level", "Intermediate")
        )

    with side_difficulty:

        st.metric(
            "Next difficulty",
            st.session_state.get("quiz_difficulty", "Medium")
        )

    if status_profile.get("diagnostic_completed"):

        st.badge(
            "Diagnostic "
            f"{status_profile.get('diagnostic_score', 0)}/"
            f"{status_profile.get('diagnostic_total', 3)}",
            icon=":material/check_circle:",
            color="green"
        )

    else:

        st.badge(
            "Diagnostic not completed",
            icon=":material/pending:",
            color="gray"
        )

    # Spaced repetition: visible on every tab, so a returning learner
    # sees that reviews are waiting (see 🧠 Adaptive Assessment).
    review_badge = review_status()

    if review_badge:
        label, icon, color = review_badge
        st.badge(label, icon=icon, color=color)

    if config.MAX_CALLS_PER_SESSION > 0:

        st.caption(
            "AI requests this session: "
            f"{st.session_state.get('model_calls_used', 0)} / "
            f"{config.MAX_CALLS_PER_SESSION}"
        )

    if config.MULTI_USER:

        st.caption(
            "Your progress is saved under this page's link "
            "(?learner=…). Bookmark it to continue later."
        )

    st.divider()

    # -------------------------------------------
    # KNOWLEDGE
    # -------------------------------------------

    eyebrow_label("Knowledge")

    status_tagged = sum(
        1 for status_item in status_items
        if status_item.get("tagged")
    )

    st.caption(
        f"Tagged units: {status_tagged} / {len(status_items)}"
    )

    st.progress(
        status_tagged / len(status_items)
        if status_items
        else 0.0
    )

    st.caption(
        "Topics tracked in learner model: "
        f"{len(st.session_state.get('learner_mastery', {}))}"
    )
