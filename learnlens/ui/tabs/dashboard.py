"""Mastery Dashboard tab."""

import streamlit as st
from learnlens.learner_model import mastery_status_label
from learnlens.review_schedule import MAX_BOX, format_relative, review_rows
from learnlens.ui.components import section_header


        # ===================================================
# TAB 4 - MASTERY DASHBOARD
# ===================================================

def render():

    section_header(
        "📊 Mastery Dashboard",
        "Accuracy, topic Mastery, strengths, weak topics and likely "
        "misconceptions — computed only from your own answers.",
        eyebrow="Step 6 · Learner model"
    )

    learner_profile = st.session_state.get(
        "learner_profile",
        {}
    )

    topic_data = st.session_state.get(
        "topic_performance",
        {}
    )

    learner_mastery = st.session_state.get(
        "learner_mastery",
        {}
    )

    total_questions = st.session_state.get("quiz_total", 0)
    correct_answers = st.session_state.get("quiz_score", 0)

    if total_questions:
        overall_accuracy = (
            correct_answers / total_questions
        ) * 100
    else:
        overall_accuracy = 0

    # -------------------------------------------
    # TOPIC RESULTS (same rules as before:
    # Mastered = at least 2 attempts and >= 80 %,
    # Developing = >= 60 %, otherwise Needs Review)
    # -------------------------------------------

    topic_results = []

    for topic, stats in topic_data.items():

        topic_accuracy = (
            stats["correct"]
            / stats["total"]
        ) * 100

        if (
            stats["total"] >= 2
            and topic_accuracy >= 80
        ):

            status = "🟢 Mastered"

        elif topic_accuracy >= 60:

            status = "🟡 Developing"

        else:

            status = "🔴 Needs Review"

        topic_results.append({
            "topic": topic,
            "correct": stats["correct"],
            "total": stats["total"],
            "accuracy": topic_accuracy,
            "status": status
        })

    # Sort weakest topic first
    topic_results.sort(
        key=lambda item: item["accuracy"]
    )

    mastered_topics = sum(
        1 for result in topic_results
        if result["status"] == "🟢 Mastered"
    )

    developing_topics = sum(
        1 for result in topic_results
        if result["status"] == "🟡 Developing"
    )

    weak_topics = sum(
        1 for result in topic_results
        if result["status"] == "🔴 Needs Review"
    )

    weakest_topic = topic_results[0] if topic_results else None

    strongest_topic = (
        max(
            topic_results,
            key=lambda item: item["accuracy"]
        )
        if topic_results
        else None
    )

    tracked_topics = set(topic_data) | set(learner_mastery)

    # -------------------------------------------
    # SUMMARY CARDS
    # -------------------------------------------

    summary1, summary2, summary3, summary4 = st.columns(4)

    with summary1:

        st.metric(
            "Overall Accuracy",
            f"{overall_accuracy:.0f}%" if total_questions else "—"
        )

        st.caption(
            f"{correct_answers} / {total_questions} correct"
        )

    with summary2:

        st.metric(
            "Topics Tracked",
            len(tracked_topics)
        )

        st.caption(
            "Next difficulty: "
            + str(st.session_state.get("quiz_difficulty", "Medium"))
        )

    with summary3:

        st.metric(
            "Strongest Topic",
            strongest_topic["topic"] if strongest_topic else "—"
        )

        if strongest_topic:
            st.caption(
                f"{strongest_topic['accuracy']:.0f}% accuracy"
            )

    with summary4:

        st.metric(
            "Recommended Focus",
            weakest_topic["topic"] if weakest_topic else "—"
        )

        if weakest_topic:
            st.caption(
                f"{weakest_topic['accuracy']:.0f}% accuracy"
            )

    if learner_profile.get("diagnostic_completed", False):

        diagnostic_text = (
            f"{learner_profile.get('diagnostic_score', 0)}/"
            f"{learner_profile.get('diagnostic_total', 3)}"
        )

    else:

        diagnostic_text = "not completed"

    st.caption(
        "Learner level: "
        + str(learner_profile.get("level", "Intermediate"))
        + " · Explanation style: "
        + str(learner_profile.get("explanation_style", "Balanced"))
        + " · Diagnostic: "
        + diagnostic_text
    )

    if learner_profile.get("goal"):

        st.caption(
            "Learning goal: " + str(learner_profile["goal"])
        )

    st.divider()

    if not total_questions:

        st.info(
            "No assessment history yet. Answer a few questions in "
            "🧠 Adaptive Assessment to see accuracy, topic "
            "performance and a recommended focus here."
        )

    else:

        # -------------------------------------------
        # OVERALL ACCURACY
        # -------------------------------------------

        st.subheader("🎯 Overall Accuracy")

        st.progress(
            min(overall_accuracy / 100, 1.0)
        )

        if total_questions < 3:

            st.info(
                "More assessment answers are needed for a reliable "
                "Mastery estimate."
            )

        elif overall_accuracy >= 80:

            st.success(
                "Strong overall performance."
            )

        elif overall_accuracy >= 60:

            st.warning(
                "Good progress. Some topics still need reinforcement."
            )

        else:

            st.error(
                "More practice is recommended before increasing difficulty."
            )

        # -------------------------------------------
        # TOPIC PERFORMANCE
        # -------------------------------------------

        st.subheader("📚 Topic Performance")

        if not topic_results:

            st.info(
                "No topic performance data is available yet."
            )

        else:

            with st.container(horizontal=True, gap="small"):

                st.badge(
                    f"Mastered: {mastered_topics}",
                    icon=":material/verified:",
                    color="green"
                )

                st.badge(
                    f"Developing: {developing_topics}",
                    icon=":material/trending_up:",
                    color="orange"
                )

                st.badge(
                    f"Needs Review: {weak_topics}",
                    icon=":material/flag:",
                    color="red"
                )

            status_colors = {
                "🟢 Mastered": "green",
                "🟡 Developing": "orange",
                "🔴 Needs Review": "red"
            }

            for result_index, result in enumerate(topic_results):

                with st.container(key=f"card_topic_{result_index}"):

                    col_topic, col_status = st.columns(
                        [3, 1],
                        vertical_alignment="center"
                    )

                    with col_topic:

                        st.markdown(
                            f"**{result['topic']}**"
                        )

                        st.progress(
                            result["accuracy"] / 100,
                            text=(
                                f"{result['correct']} / "
                                f"{result['total']} correct"
                            )
                        )

                    with col_status:

                        st.badge(
                            result["status"],
                            color=status_colors[result["status"]]
                        )

                        st.caption(
                            f"{result['accuracy']:.0f}% accuracy"
                        )

            # ---------------------------------------
            # STUDY RECOMMENDATION
            # ---------------------------------------

            st.subheader(
                "💡 Recommended Next Step"
            )

            if weakest_topic["accuracy"] < 60:

                st.write(
                    f"Review **{weakest_topic['topic']}** "
                    "before continuing with harder questions. "
                    "Open the 🎓 Unified Tutor and ask "
                    "LearnLens for an explanation or examples "
                    "about this topic."
                )

            elif weakest_topic["accuracy"] < 80:

                st.write(
                    f"Continue practicing "
                    f"**{weakest_topic['topic']}**. "
                    "Your understanding is developing, but "
                    "additional questions would improve Mastery."
                )

            else:

                st.write(
                    "Your current topic performance is strong. "
                    "Continue with harder Adaptive Assessment questions "
                    "to test deeper understanding."
                )

    # -------------------------------------------
    # LEARNER MASTERY MODEL (EMA)
    # -------------------------------------------

    st.divider()

    st.subheader("🧩 Learner Mastery")

    st.caption(
        "Per-topic Mastery estimate (0.0–1.0) updated with an "
        "exponential moving average: new = old × (1 − α) + "
        "evidence × α. New topics start at 0.50. Assessment and "
        "diagnostic answers: evidence 1.0 / 0.0, α = 0.30. Tutor "
        "conversations: conversation-based heuristic evidence 0.55, "
        "α = 0.05 (0.35, α = 0.08 when the question signals difficulty)."
    )

    if not learner_mastery:

        st.info(
            "No Mastery data yet. Answer assessment or diagnostic "
            "questions, or ask the 🎓 Unified Tutor, to start "
            "building your learner model."
        )

    else:

        conversation_counts = st.session_state.get(
            "conversation_counts",
            {}
        )

        mastery_rows = []

        for topic, mastery in sorted(
            learner_mastery.items(),
            key=lambda item: item[1]
        ):

            quiz_stats = topic_data.get(
                topic,
                {}
            )

            mastery_rows.append({
                "Topic": topic,
                "Mastery": float(mastery),
                "Status": mastery_status_label(
                    float(mastery)
                ),
                "Quiz": (
                    f"{quiz_stats.get('correct', 0)}/"
                    f"{quiz_stats.get('total', 0)}"
                ),
                "Tutor Conversations": int(
                    conversation_counts.get(topic, 0)
                )
            })

        st.dataframe(
            mastery_rows,
            hide_index=True,
            column_config={
                "Mastery": st.column_config.ProgressColumn(
                    "Mastery",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f"
                )
            }
        )

    # -------------------------------------------
    # SPACED REPETITION SCHEDULE
    # -------------------------------------------

    st.divider()

    st.subheader("🔁 Review Schedule")

    st.caption(
        "Spaced repetition: every assessment or diagnostic answer is a "
        "review of its topic. A correct answer moves the topic one box up "
        "and the next review further out (10 min → 1 → 3 → 7 → 16 → 35 "
        "days); a wrong answer moves it back to box 0. Estimated recall "
        "follows a forgetting curve, exp(−t / stability), and a topic is "
        "due when it falls to 90% — a scheduling heuristic, not a measured "
        "memory model."
    )

    schedule_rows = review_rows(
        st.session_state.get("review_schedule") or {}
    )

    if not schedule_rows:

        st.info(
            "No reviews scheduled yet. Answer assessment or diagnostic "
            "questions to start the schedule."
        )

    else:

        due_count = sum(1 for row in schedule_rows if row["is_due"])

        st.metric("Topics due now", due_count)

        st.dataframe(
            [
                {
                    "Topic": row["topic"],
                    "Box": f"{row['box']} / {MAX_BOX}",
                    "Next review": (
                        "due now" if row["is_due"]
                        else format_relative(row["due"])
                    ),
                    "Estimated recall": row["recall"],
                    "Reviews": row["reviews"],
                    "Lapses": row["lapses"],
                }
                for row in schedule_rows
            ],
            hide_index=True,
            column_config={
                "Estimated recall": st.column_config.ProgressColumn(
                    "Estimated recall",
                    min_value=0.0,
                    max_value=1.0,
                    format="percent"
                )
            }
        )

    # -------------------------------------------
    # LIKELY MISCONCEPTIONS
    # -------------------------------------------

    st.divider()

    st.subheader("🧠 Likely Misconceptions")

    st.caption(
        "Built only from your incorrect assessment answers "
        "(latest 3). Each card shows what you answered next to "
        "the source-grounded correct answer."
    )

    incorrect_history = [
        item
        for item in st.session_state.get(
            "quiz_history",
            []
        )
        if isinstance(item, dict)
        and not item.get("is_correct", True)
    ][-3:]

    if not incorrect_history:

        st.info(
            "No incorrect assessment answers yet — no "
            "misconceptions detected."
        )

    else:

        for card_index, item in enumerate(reversed(incorrect_history)):

            with st.container(key=f"card_misconception_{card_index}"):

                st.caption(
                    "Topic: " + str(item.get("topic", "Unknown"))
                )

                st.markdown(
                    "**" + str(item.get("question", "")) + "**"
                )

                answer_col, correct_col = st.columns(2)

                with answer_col:

                    st.caption("Your answer")

                    st.write(
                        str(item.get("student_answer", ""))
                    )

                with correct_col:

                    st.caption("Correct answer")

                    st.write(
                        str(item.get("correct_answer", ""))
                    )

                if item.get("explanation"):

                    st.caption(
                        "💡 " + str(item["explanation"])
                    )

                st.caption(
                    "📚 Source: " + str(item.get("source", "Unknown"))
                )
