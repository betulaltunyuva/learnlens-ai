"""Learner Profile tab: profile and cold-start diagnostic."""

import streamlit as st
from learnlens.assessment import generate_verified_assessment_question
from learnlens.learner_model import record_quiz_mastery
from learnlens.learner_state import save_learner_state
from learnlens.llm import describe_api_error
from learnlens.retrieval import build_unified_knowledge_base
from learnlens.ui.components import difficulty_badge, eyebrow_label, section_header


# ===================================================
# TAB 8 - LEARNER PROFILE / COLD START
# ===================================================

def render():

    section_header(
        "🧭 Learner Profile",
        "Tell LearnLens about your level and learning goal. "
        "Your profile personalizes tutoring and Adaptive Assessment.",
        eyebrow="Step 1 · Personalization"
    )

    if "learner_profile" not in st.session_state:

        st.session_state.learner_profile = {
            "level": "Intermediate",
            "goal": "",
            "explanation_style": "Balanced",
            "diagnostic_completed": False,
            "diagnostic_score": 0,
            "diagnostic_total": 0
        }

    profile = st.session_state.learner_profile

    # Fill missing / invalid values (old or hand-edited
    # learner_state.json) so the widgets below cannot fail.
    for default_key, default_value in {
        "level": "Intermediate",
        "goal": "",
        "explanation_style": "Balanced",
        "diagnostic_completed": False,
        "diagnostic_score": 0,
        "diagnostic_total": 0
    }.items():
        profile.setdefault(default_key, default_value)

    if profile["level"] not in (
        "Beginner",
        "Intermediate",
        "Advanced"
    ):
        profile["level"] = "Intermediate"

    if profile["explanation_style"] not in (
        "Concise",
        "Balanced",
        "Detailed"
    ):
        profile["explanation_style"] = "Balanced"

    if not isinstance(profile["goal"], str):
        profile["goal"] = ""

    # After the diagnostic changes the level, rebuild the
    # profile widgets from the saved profile.
    if st.session_state.pop("sync_profile_widgets", False):

        for widget_key in (
            "profile_level",
            "profile_goal",
            "profile_explanation_style"
        ):
            st.session_state.pop(widget_key, None)

    profile_col, summary_col = st.columns([3, 2], gap="large")

    with profile_col:

        with st.container(key="card_profile_form"):

            eyebrow_label("Your learning profile")

            learner_level = st.selectbox(
                "How would you describe your current level?",
                [
                    "Beginner",
                    "Intermediate",
                    "Advanced"
                ],
                index=[
                    "Beginner",
                    "Intermediate",
                    "Advanced"
                ].index(
                    profile.get(
                        "level",
                        "Intermediate"
                    )
                ),
                key="profile_level"
            )

            learner_goal = st.text_area(
                "What is your learning goal?",
                value=profile.get(
                    "goal",
                    ""
                ),
                placeholder=(
                    "Example: I want to understand clustering "
                    "methods and solve exam questions."
                ),
                key="profile_goal"
            )

            explanation_style = st.selectbox(
                "Preferred explanation style",
                [
                    "Concise",
                    "Balanced",
                    "Detailed"
                ],
                index=[
                    "Concise",
                    "Balanced",
                    "Detailed"
                ].index(
                    profile.get(
                        "explanation_style",
                        "Balanced"
                    )
                ),
                key="profile_explanation_style"
            )

            if st.button(
                "Save Learning Profile",
                type="primary",
                key="save_learning_profile"
            ):

                st.session_state.learner_profile[
                    "level"
                ] = learner_level

                st.session_state.learner_profile[
                    "goal"
                ] = learner_goal.strip()

                st.session_state.learner_profile[
                    "explanation_style"
                ] = explanation_style

                save_learner_state()

                st.success(
                    "✅ Learning profile saved."
                )

    current_profile = (
        st.session_state.learner_profile
    )

    with summary_col:

        with st.container(key="card_profile_summary"):

            eyebrow_label("Current profile")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Current Level",
                    current_profile[
                        "level"
                    ]
                )

            with col2:

                st.metric(
                    "Explanation Style",
                    current_profile[
                        "explanation_style"
                    ]
                )

            diagnostic_status = (
                "Completed"
                if current_profile[
                    "diagnostic_completed"
                ]
                else "Not completed"
            )

            st.metric(
                "Diagnostic",
                diagnostic_status
            )

            if current_profile["goal"]:

                st.caption("Learning goal")

                st.write(
                    current_profile["goal"]
                )

            else:

                st.caption(
                    "No learning goal has been entered yet."
                )

    st.divider()

    section_header(
        "🧪 Starting Level Diagnostic",
        "Let LearnLens estimate your starting level using 3 "
        "questions from your own learning materials.",
        eyebrow="Step 3 · Cold start"
    )

    if not st.session_state.get("diagnostic_active", False):

        step1, step2, step3 = st.columns(3)

        for step_column, step_number, step_level in (
            (step1, 1, "Easy"),
            (step2, 2, "Medium"),
            (step3, 3, "Hard")
        ):

            with step_column:

                with st.container(key=f"card_diagnostic_step_{step_number}"):

                    st.caption(f"Question {step_number}")

                    difficulty_badge(step_level)

        st.caption(
            "Score 0–1 → Beginner / Easy · 2 → Intermediate / Medium · "
            "3 → Advanced / Hard. Each answer also updates your "
            "topic Mastery."
        )

    # -------------------------------------------
    # INITIALIZE DIAGNOSTIC STATE
    # -------------------------------------------

    if "diagnostic_active" not in st.session_state:
        st.session_state.diagnostic_active = False

    if "diagnostic_index" not in st.session_state:
        st.session_state.diagnostic_index = 0

    if "diagnostic_score" not in st.session_state:
        st.session_state.diagnostic_score = 0

    if "diagnostic_question" not in st.session_state:
        st.session_state.diagnostic_question = None

    if "diagnostic_answered" not in st.session_state:
        st.session_state.diagnostic_answered = False

    if "diagnostic_last_correct" not in st.session_state:
        st.session_state.diagnostic_last_correct = False

    diagnostic_difficulties = [
        "Easy",
        "Medium",
        "Hard"
    ]

    # -------------------------------------------
    # START DIAGNOSTIC
    # -------------------------------------------

    if not st.session_state.diagnostic_active:

        diagnostic_items, _ = build_unified_knowledge_base()

        if not diagnostic_items:

            st.warning(
                "Upload learning material first — diagnostic "
                "questions are generated from your own material."
            )

        if st.button(
            "Start Diagnostic",
            type="primary",
            key="start_diagnostic",
            disabled=not diagnostic_items
        ):

            st.session_state.diagnostic_active = True
            st.session_state.diagnostic_index = 0
            st.session_state.diagnostic_score = 0
            st.session_state.diagnostic_answered = False
            st.session_state.diagnostic_result_applied = False

            diagnostic_topic = (
                st.session_state.learner_profile.get(
                    "goal",
                    ""
                )
            )

            try:

                with st.spinner(
                    "Generating adaptive question…"
                ):

                    st.session_state.diagnostic_question = (
                        generate_verified_assessment_question(
                            "All Materials",
                            "MCQ",
                            "Easy",
                            diagnostic_topic
                        )
                    )

                st.rerun()

            except Exception as e:

                st.session_state.diagnostic_active = False

                st.error(
                    f"Diagnostic could not be started: {describe_api_error(e)}"
                )

    # -------------------------------------------
    # ACTIVE DIAGNOSTIC
    # -------------------------------------------

    else:

        diagnostic_number = (
            st.session_state.diagnostic_index + 1
        )

        st.progress(
            diagnostic_number / 3,
            text=(
                f"Diagnostic question {diagnostic_number} of 3"
            )
        )

        question_data = (
            st.session_state.diagnostic_question
        )

        if question_data is not None:

            with st.container(key="card_question_diagnostic"):

                with st.container(horizontal=True, gap="small"):

                    st.badge(
                        f"Question {diagnostic_number} / 3",
                        color="gray"
                    )

                    difficulty_badge(
                        diagnostic_difficulties[
                            st.session_state.diagnostic_index
                        ]
                    )

                st.markdown(
                    f"#### {question_data['question']}"
                )

                diagnostic_answer = st.radio(
                    "Choose your answer:",
                    question_data["options"],
                    index=None,
                    key=(
                        "diagnostic_answer_"
                        + str(
                            st.session_state.diagnostic_index
                        )
                    ),
                    disabled=(
                        st.session_state.diagnostic_answered
                    )
                )

            # -----------------------------------
            # SUBMIT
            # -----------------------------------

            if not st.session_state.diagnostic_answered:

                if st.button(
                    "Submit Diagnostic Answer",
                    type="primary",
                    key=(
                        "submit_diagnostic_"
                        + str(
                            st.session_state.diagnostic_index
                        )
                    )
                ):

                    if diagnostic_answer is None:

                        st.warning(
                            "Please select an answer."
                        )

                    else:

                        is_correct = (
                            diagnostic_answer
                            == question_data[
                                "correct_answer"
                            ]
                        )

                        if is_correct:

                            st.session_state.diagnostic_score += 1

                        # Diagnostic answers update the EMA
                        # learner model, but not topic_performance
                        # (kept separate from assessment accuracy).
                        record_quiz_mastery(
                            question_data.get(
                                "topic",
                                "Diagnostic"
                            ),
                            is_correct
                        )

                        save_learner_state()

                        st.session_state.diagnostic_last_correct = (
                            is_correct
                        )

                        st.session_state.diagnostic_answered = True

                        st.rerun()

            # -----------------------------------
            # RESULT
            # -----------------------------------

            else:

                if st.session_state.diagnostic_last_correct:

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
                    + question_data[
                        "explanation"
                    ]
                )

                st.caption(
                    "📚 Source: "
                    + question_data[
                        "source_citation"
                    ]
                )

                # -------------------------------
                # QUESTIONS 1 AND 2
                # -------------------------------

                if (
                    st.session_state.diagnostic_index
                    < 2
                ):

                    if st.button(
                        "Next Diagnostic Question ➜",
                        type="primary",
                        key=(
                            "next_diagnostic_"
                            + str(
                                st.session_state.diagnostic_index
                            )
                        )
                    ):

                        next_index = (
                            st.session_state.diagnostic_index
                            + 1
                        )

                        next_difficulty = (
                            diagnostic_difficulties[
                                next_index
                            ]
                        )

                        diagnostic_topic = (
                            st.session_state.learner_profile.get(
                                "goal",
                                ""
                            )
                        )

                        try:

                            with st.spinner(
                                "Generating adaptive question…"
                            ):

                                next_question = (
                                    generate_verified_assessment_question(
                                        "All Materials",
                                        "MCQ",
                                        next_difficulty,
                                        diagnostic_topic
                                    )
                                )

                            st.session_state.diagnostic_index = (
                                next_index
                            )

                            st.session_state.diagnostic_question = (
                                next_question
                            )

                            st.session_state.diagnostic_answered = (
                                False
                            )

                            st.rerun()

                        except Exception as e:

                            st.error(
                                f"Next diagnostic question "
                                f"could not be created: {describe_api_error(e)}"
                            )

                # -------------------------------
                # QUESTION 3 FINISHED
                # -------------------------------

                else:

                    final_score = (
                        st.session_state.diagnostic_score
                    )

                    if final_score <= 1:

                        estimated_level = (
                            "Beginner"
                        )

                        starting_difficulty = (
                            "Easy"
                        )

                    elif final_score == 2:

                        estimated_level = (
                            "Intermediate"
                        )

                        starting_difficulty = (
                            "Medium"
                        )

                    else:

                        estimated_level = (
                            "Advanced"
                        )

                        starting_difficulty = (
                            "Hard"
                        )

                    # Apply the result ONCE. This block is
                    # re-rendered on every rerun; re-applying
                    # would reset the adaptive difficulty that
                    # the assessment changes afterwards.
                    if not st.session_state.get(
                        "diagnostic_result_applied",
                        False
                    ):

                        st.session_state.learner_profile[
                            "diagnostic_completed"
                        ] = True

                        st.session_state.learner_profile[
                            "diagnostic_score"
                        ] = final_score

                        st.session_state.learner_profile[
                            "diagnostic_total"
                        ] = 3

                        st.session_state.learner_profile[
                            "diagnostic_level"
                        ] = estimated_level

                        st.session_state.learner_profile[
                            "level"
                        ] = estimated_level

                        st.session_state.quiz_difficulty = (
                            starting_difficulty
                        )

                        st.session_state.quiz_correct_streak = 0

                        save_learner_state()

                        st.session_state.diagnostic_result_applied = True

                        # Refresh the profile widgets and the
                        # assessment metrics with the new level.
                        st.session_state.sync_profile_widgets = True

                        st.rerun()

                    st.success(
                        "🎯 Diagnostic completed — your starting "
                        "level is set."
                    )

                    result1, result2, result3 = (
                        st.columns(3)
                    )

                    with result1:

                        st.metric(
                            "Estimated Level",
                            estimated_level
                        )

                    with result2:

                        st.metric(
                            "Diagnostic Score",
                            f"{final_score}/3"
                        )

                    with result3:

                        st.metric(
                            "Starting Difficulty",
                            starting_difficulty
                        )

                    st.info(
                        "Next: open 🧠 Adaptive Assessment — it "
                        "starts at this difficulty and adapts as "
                        "you answer."
                    )

                    if st.button(
                        "Restart Diagnostic",
                        key="restart_diagnostic"
                    ):

                        st.session_state.diagnostic_active = False
                        st.session_state.diagnostic_index = 0
                        st.session_state.diagnostic_score = 0
                        st.session_state.diagnostic_question = None
                        st.session_state.diagnostic_answered = False
                        st.session_state.diagnostic_last_correct = False
                        st.session_state.diagnostic_result_applied = False

                        st.session_state.learner_profile[
                            "diagnostic_completed"
                        ] = False

                        save_learner_state()

                        st.rerun()
