"""Adaptive Assessment tab."""

import streamlit as st
from learnlens.assessment import generate_verified_assessment_question, grade_open_answer, reset_quiz, update_difficulty, update_topic_performance
from learnlens.learner_model import record_quiz_mastery
from learnlens.learner_state import save_learner_state
from learnlens.llm import describe_api_error
from learnlens.retrieval import build_unified_knowledge_base
from learnlens.review_schedule import due_topics_in_material, format_relative, review_rows, utc_now
from learnlens.ui.components import difficulty_badge, eyebrow_label, section_header


def render_review_panel(items):
    """
    Spaced-repetition card: topics due for review in the loaded material.
    Returns the topic the next question should review, or None.
    """

    schedule = st.session_state.get("review_schedule") or {}

    if not schedule:
        return None

    rows = {row["topic"]: row for row in review_rows(schedule)}
    due = due_topics_in_material(schedule, items)

    with st.container(border=True, key="card_review"):

        eyebrow_label("Spaced review")

        if not due:
            upcoming = [row for row in rows.values() if not row["is_due"]]
            if upcoming:
                nxt = min(upcoming, key=lambda row: row["due"])
                st.caption(
                    f"Nothing is due. Next review: **{nxt['topic']}** "
                    f"{format_relative(nxt['due'])}."
                )
            else:
                st.caption("No topic of the loaded material is due for review.")
            return None

        st.markdown(
            f"**{len(due)} topic{'s' if len(due) != 1 else ''} due for review** — "
            + ", ".join(
                f"{topic} (recall ≈ {rows[topic]['recall'] * 100:.0f}%)"
                for topic in due[:4]
            )
            + (" …" if len(due) > 4 else "")
        )

        review_on = st.toggle(
            "Ask about due topics first",
            value=True,
            key="review_mode",
            help=(
                "A topic is due when its estimated chance of being "
                "remembered falls to 90%. Correct answers push the next "
                "review further out (1, 3, 7, 16, 35 days); a wrong "
                "answer brings it back within 10 minutes. A topic typed "
                "above takes precedence."
            )
        )

    return due[0] if review_on else None


# ===================================================
# TAB 3 - ADAPTIVE ASSESSMENT
# ===================================================

def render():

    section_header(
        "🧠 Adaptive Assessment",
        "Verified, source-grounded questions from your learning "
        "materials. Difficulty adapts to your answers.",
        eyebrow="Step 5 · Practice"
    )

    unified_items, unified_vectors = (
        build_unified_knowledge_base()
    )

    if not unified_items:

        st.info(
            "No learning materials yet. Upload a PDF, presentation "
            "or video first; questions are generated only from "
            "your own learning materials."
        )

    else:

        # -------------------------------------------
        # INITIALIZE NEW SESSION VALUES
        # -------------------------------------------

        if "quiz_score" not in st.session_state:

            reset_quiz()

        if "seen_questions" not in st.session_state:
            st.session_state.seen_questions = set()

        if "quiz_history" not in st.session_state:
            st.session_state.quiz_history = []

        if "last_answer_correct" not in st.session_state:

            st.session_state.last_answer_correct = False

        if "last_feedback" not in st.session_state:

            st.session_state.last_feedback = ""

        # Eski quiz formatından kalmış soru varsa temizle
        if (
            st.session_state.quiz_question is not None
            and "question_type"
            not in st.session_state.quiz_question
        ):

            st.session_state.quiz_question = None
            st.session_state.quiz_answered = False

        # -------------------------------------------
        # ASSESSMENT SETTINGS
        # -------------------------------------------

        st.subheader(
            "⚙️ Assessment Settings"
        )

        available_types = {
            item["source_type"]
            for item in unified_items
        }

        source_options = [
            "All Materials"
        ]

        if "pdf" in available_types:

            source_options.append(
                "PDF"
            )

        if "slide" in available_types:

            source_options.append(
                "Slides"
            )

        if "video" in available_types:

            source_options.append(
                "Video"
            )

        col1, col2 = st.columns(2)

        with col1:

            source_scope = st.selectbox(
                "Assessment source",
                source_options,
                key="assessment_source"
            )

        with col2:

            question_type = st.selectbox(
                "Question type",
                [
                    "MCQ",
                    "Short Answer",
                    "Numerical"
                ],
                key="assessment_type"
            )

        topic_scope = st.text_input(
            "Topic or scope (optional)",
            placeholder=(
                "Example: Pandas, clustering, "
                "Minkowski distance..."
            ),
            key="assessment_topic"
        )

        st.caption(
            "Question difficulty adapts automatically: 2 correct "
            "answers in a row → harder, 1 wrong answer → easier. "
            "Every question is checked by a second verifier pass "
            "and cites its source."
        )

        review_topic = render_review_panel(unified_items)

        if topic_scope.strip():
            review_topic = None

        question_scope = topic_scope.strip() or review_topic or ""

        st.divider()

        # -------------------------------------------
        # METRICS
        # -------------------------------------------

        accuracy = 0

        if (
            st.session_state.quiz_total
            > 0
        ):

            accuracy = (
                st.session_state.quiz_score
                / st.session_state.quiz_total
            ) * 100

        metric1, metric2, metric3, metric4 = (
            st.columns(4)
        )

        with metric1:

            st.metric(
                "Next Difficulty",
                st.session_state.quiz_difficulty
            )

        with metric2:

            st.metric(
                "Question",
                f"#{st.session_state.quiz_question_number}"
                if st.session_state.quiz_question_number
                else "—"
            )

        with metric3:

            st.metric(
                "Score",
                f"{st.session_state.quiz_score}/"
                f"{st.session_state.quiz_total}"
            )

        with metric4:

            st.metric(
                "Accuracy",
                f"{accuracy:.0f}%"
            )

        st.divider()

        # -------------------------------------------
        # START
        # -------------------------------------------

        if (
            st.session_state.quiz_question
            is None
        ):

            if st.button(
                "Start Assessment",
                type="primary"
            ):

                try:

                    with st.spinner(
                        "Generating adaptive question…"
                    ):

                        question_data = (
                            generate_verified_assessment_question(
                                source_scope,
                                question_type,
                                st.session_state.quiz_difficulty,
                                question_scope
                            )
                        )

                        question_data["review_of"] = review_topic

                        st.session_state.quiz_question = (
                            question_data
                        )

                        st.session_state.quiz_question_number += 1

                        st.session_state.quiz_answered = False

                    st.rerun()

                except Exception as e:

                    st.error(
                        f"Assessment question could not "
                        f"be created: {describe_api_error(e)}"
                    )

        else:

            question_data = (
                st.session_state.quiz_question
            )

            question_card = st.container(key="card_question")

            with question_card:

                with st.container(horizontal=True, gap="small"):

                    st.badge(
                        f"Question {st.session_state.quiz_question_number}",
                        color="gray"
                    )

                    difficulty_badge(
                        question_data["difficulty"]
                    )

                    st.badge(
                        question_data["question_type"],
                        color="blue"
                    )

                    if question_data.get("review_of"):
                        st.badge(
                            "Spaced review",
                            icon=":material/history:",
                            color="green"
                        )

                st.caption(
                    f"Topic: {question_data['topic']}"
                )

                st.markdown(
                    "#### " + str(question_data["question"])
                )

            student_answer = None

            # ---------------------------------------
            # MCQ
            # ---------------------------------------

            if (
                question_data[
                    "question_type"
                ]
                == "MCQ"
            ):

                student_answer = question_card.radio(
                    "Choose your answer:",
                    question_data[
                        "options"
                    ],
                    index=None,
                    key=(
                        "assessment_answer_"
                        + str(
                            st.session_state.quiz_question_number
                        )
                    ),
                    disabled=(
                        st.session_state.quiz_answered
                    )
                )

            # ---------------------------------------
            # SHORT ANSWER / NUMERICAL
            # ---------------------------------------

            else:

                student_answer = question_card.text_input(
                    "Your answer:",
                    key=(
                        "assessment_text_answer_"
                        + str(
                            st.session_state.quiz_question_number
                        )
                    ),
                    disabled=(
                        st.session_state.quiz_answered
                    )
                )

            # ---------------------------------------
            # SUBMIT ANSWER
            # ---------------------------------------

            if not st.session_state.quiz_answered:

                if st.button(
                    "Submit Answer",
                    type="primary"
                ):

                    if (
                        student_answer is None
                        or not str(
                            student_answer
                        ).strip()
                    ):

                        st.warning(
                            "Please enter or select an answer."
                        )

                    else:

                        try:

                            if (
                                question_data[
                                    "question_type"
                                ]
                                == "MCQ"
                            ):

                                is_correct = (
                                    student_answer
                                    == question_data[
                                        "correct_answer"
                                    ]
                                )

                                feedback = (
                                    question_data[
                                        "explanation"
                                    ]
                                )

                            else:

                                with st.spinner(
                                    "Checking your answer…"
                                ):

                                    (
                                        is_correct,
                                        feedback
                                    ) = grade_open_answer(
                                        question_data,
                                        student_answer
                                    )

                            st.session_state.quiz_total += 1

                            if is_correct:

                                st.session_state.quiz_score += 1

                            update_topic_performance(
                                question_data[
                                    "topic"
                                ],
                                is_correct
                            )

                            record_quiz_mastery(
                                question_data[
                                    "topic"
                                ],
                                is_correct,
                                review_of=question_data.get(
                                    "review_of"
                                )
                            )

                            update_difficulty(
                                is_correct
                            )

                            st.session_state.quiz_answered = True

                            st.session_state.last_answer_correct = (
                                is_correct
                            )

                            st.session_state.last_feedback = (
                                feedback
                            )

                            st.session_state.quiz_history.append({
                                "question": (
                                    question_data[
                                        "question"
                                    ]
                                ),
                                "type": (
                                    question_data[
                                        "question_type"
                                    ]
                                ),
                                "difficulty": (
                                    question_data[
                                        "difficulty"
                                    ]
                                ),
                                "topic": (
                                    question_data[
                                        "topic"
                                    ]
                                ),
                                "source": (
                                    question_data[
                                        "source_citation"
                                    ]
                                ),
                                "student_answer": (
                                    student_answer
                                ),
                                "correct_answer": (
                                    question_data[
                                        "correct_answer"
                                    ]
                                ),
                                "is_correct": (
                                    is_correct
                                ),
                                "explanation": (
                                    question_data.get(
                                        "explanation",
                                        ""
                                    )
                                ),
                                "review_of": question_data.get(
                                    "review_of"
                                ),
                                "answered_at": utc_now().isoformat(
                                    timespec="seconds"
                                )
                            })

                            save_learner_state()

                            st.rerun()

                        except Exception as e:

                            st.error(
                                f"Answer evaluation failed: {describe_api_error(e)}"
                            )

            # ---------------------------------------
            # RESULT
            # ---------------------------------------

            else:

                if (
                    st.session_state.last_answer_correct
                ):

                    st.success(
                        "✓ Correct",
                        icon=":material/check_circle:"
                    )

                else:

                    st.error(
                        "✗ Needs Review",
                        icon=":material/error:"
                    )

                    st.write(
                        "**Correct answer:** "
                        + str(
                            question_data[
                                "correct_answer"
                            ]
                        )
                    )

                st.info(
                    "💡 "
                    + st.session_state.last_feedback
                )

                st.caption(
                    "📚 Source: "
                    + question_data[
                        "source_citation"
                    ]
                )

                st.caption(
                    "Next question difficulty: "
                    + st.session_state.quiz_difficulty
                )

                # -----------------------------------
                # NEXT QUESTION
                # -----------------------------------

                if st.button(
                    "Next Question ➜",
                    type="primary"
                ):

                    try:

                        with st.spinner(
                            "Generating adaptive question…"
                        ):

                            next_question = (
                                generate_verified_assessment_question(
                                    source_scope,
                                    question_type,
                                    st.session_state.quiz_difficulty,
                                    question_scope
                                )
                            )

                            next_question["review_of"] = review_topic

                            st.session_state.quiz_question = (
                                next_question
                            )

                            st.session_state.quiz_question_number += 1

                            st.session_state.quiz_answered = False

                        st.rerun()

                    except Exception as e:

                        st.error(
                            f"Next question could not "
                            f"be created: {describe_api_error(e)}"
                        )

        # -------------------------------------------
        # TOPIC PERFORMANCE
        # -------------------------------------------

        if (
            "topic_performance"
            in st.session_state
            and
            st.session_state.topic_performance
        ):

            st.divider()

            with st.expander(
                "📊 Topic Performance — full view in 📊 Mastery Dashboard"
            ):

                for topic, stats in (
                    st.session_state.topic_performance.items()
                ):

                    topic_accuracy = (
                        stats["correct"]
                        / stats["total"]
                    ) * 100

                    st.write(
                        f"**{topic}** — "
                        f"{stats['correct']}/"
                        f"{stats['total']} correct "
                        f"({topic_accuracy:.0f}%)"
                    )

                    st.progress(
                        topic_accuracy / 100
                    )

        st.divider()

        st.caption(
            "Reset Assessment clears only the current score and "
            "question; your learner history and Mastery are kept."
        )

        if st.button(
            "Reset Assessment"
        ):

            reset_quiz()
            save_learner_state()

            st.rerun()
