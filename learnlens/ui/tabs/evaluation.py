"""Evaluation tab."""

import numpy as np
import streamlit as st
import time
from datetime import datetime
from learnlens.assessment import compute_question_repetition_rate, format_repetition_rate
from learnlens.evaluation import BENCHMARK_CASE_DELAY_SECONDS, clean_metric_value, format_metric, load_evaluation_testset, load_saved_benchmark_report, run_benchmark_case, run_ragas_evaluation, save_benchmark_results, select_quick_benchmark_cases, skipped_benchmark_case, summarize_benchmark
from learnlens.learner_model import QUIZ_MASTERY_ALPHA, run_personalization_benchmark
from learnlens.llm import QUOTA_ERROR_MESSAGE, describe_api_error
from learnlens.retrieval import build_unified_knowledge_base, filter_items_by_scope, retrieve_unified_sources
from learnlens.text_utils import normalize_topic_key
from learnlens.tutor import answer_unified_question
from learnlens.ui.components import eyebrow_label, section_header


# ===================================================
# TAB 9 - SYSTEM EVALUATION
# ===================================================

def render():

    section_header(
        "🧪 Evaluation",
        "Evaluation measures whether LearnLens retrieves the right "
        "evidence, answers faithfully and refuses unsupported questions.",
        eyebrow="Step 7 · Evidence"
    )

    with st.container(key="card_metric_guide"):

        eyebrow_label("What the RAGAS metrics mean (0 – 1, higher is better)")

        guide1, guide2, guide3, guide4 = st.columns(4)

        for guide_column, guide_title, guide_text in (
            (
                guide1,
                "Faithfulness",
                "Is the answer supported by the retrieved evidence?"
            ),
            (
                guide2,
                "Answer Relevancy",
                "Does the answer address the question?"
            ),
            (
                guide3,
                "Context Precision",
                "Did retrieval return useful evidence?"
            ),
            (
                guide4,
                "Context Recall",
                "Did retrieval find the necessary evidence?"
            )
        ):

            with guide_column:

                st.markdown(f"**{guide_title}**")

                st.caption(guide_text)

    st.markdown("")

    section_header(
        "Real system metrics",
        "Measured on your uploaded learning materials with live "
        "Gemini calls.",
        eyebrow="Measured"
    )

    evaluation_items, evaluation_vectors = (
        build_unified_knowledge_base()
    )

    if not evaluation_items:

        st.info(
            "No learning materials yet. Upload materials first — "
            "for a quick demo, the files in sample_materials/; "
            "their benchmark test set is "
            "sample_materials/evaluation_testset_sample.json "
            "(see README)."
        )

    else:

        available_eval_sources = {
            item["source_type"]
            for item in evaluation_items
        }

        evaluation_source_options = [
            "All Materials"
        ]

        if "pdf" in available_eval_sources:
            evaluation_source_options.append(
                "PDF"
            )

        if "slide" in available_eval_sources:
            evaluation_source_options.append(
                "Slides"
            )

        if "video" in available_eval_sources:
            evaluation_source_options.append(
                "Video"
            )

        evaluation_scope = st.selectbox(
            "Evaluation source",
            evaluation_source_options,
            key="evaluation_scope"
        )

        evaluation_question = st.text_input(
            "Test question",
            placeholder=(
                "Example: What does the k-means algorithm "
                "minimize?"
            ),
            key="evaluation_question"
        )

        reference_answer = st.text_area(
            "Reference answer",
            placeholder=(
                "Write the expected correct answer based "
                "on the uploaded material."
            ),
            key="evaluation_reference"
        )

        if st.button(
            "Run Evaluation",
            type="primary",
            key="run_evaluation"
        ):

            if not evaluation_question.strip():

                st.warning(
                    "Please enter a test question."
                )

            elif not reference_answer.strip():

                st.warning(
                    "Please enter a reference answer."
                )

            else:

                filtered_items = []
                filtered_vectors = []

                for index, item in enumerate(
                    evaluation_items
                ):

                    include = False

                    if (
                        evaluation_scope
                        == "All Materials"
                    ):
                        include = True

                    elif (
                        evaluation_scope == "PDF"
                        and item["source_type"] == "pdf"
                    ):
                        include = True

                    elif (
                        evaluation_scope == "Slides"
                        and item["source_type"] == "slide"
                    ):
                        include = True

                    elif (
                        evaluation_scope == "Video"
                        and item["source_type"] == "video"
                    ):
                        include = True

                    if include:

                        filtered_items.append(
                            item
                        )

                        filtered_vectors.append(
                            evaluation_vectors[index]
                        )

                if not filtered_items:

                    st.warning(
                        "No material is available for "
                        "the selected source."
                    )

                else:

                    filtered_vectors = np.array(
                        filtered_vectors,
                        dtype=np.float32
                    )

                    try:

                        with st.spinner(
                            "Searching learning materials…"
                        ):

                            retrieved_sources = (
                                retrieve_unified_sources(
                                    evaluation_question,
                                    filtered_items,
                                    filtered_vectors,
                                    min(
                                        6,
                                        len(filtered_items)
                                    )
                                )
                            )

                        with st.spinner(
                            "Generating grounded answer…"
                        ):

                            generated_answer = (
                                answer_unified_question(
                                    evaluation_question,
                                    retrieved_sources,
                                    st.session_state.get(
                                        "learner_profile",
                                        {}
                                    ),
                                    st.session_state.get(
                                        "topic_performance",
                                        {}
                                    )
                                )
                            )

                        retrieved_contexts = [
                            source["text"]
                            for source in retrieved_sources
                        ]

                        with st.spinner(
                            "Evaluating RAG quality…"
                        ):

                            scores = (
                                run_ragas_evaluation(
                                    evaluation_question,
                                    generated_answer,
                                    retrieved_contexts,
                                    reference_answer
                                )
                            )

                        st.subheader(
                            "📊 Evaluation Results"
                        )

                        col1, col2, col3, col4 = (
                            st.columns(4)
                        )

                        with col1:

                            st.metric(
                                "Faithfulness",
                                format_metric(clean_metric_value(scores.get('faithfulness')))
                            )

                        with col2:

                            st.metric(
                                "Answer Relevancy",
                                format_metric(clean_metric_value(scores.get('answer_relevancy')))
                            )

                        with col3:

                            st.metric(
                                "Context Precision",
                                format_metric(clean_metric_value(scores.get('context_precision')))
                            )

                        with col4:

                            st.metric(
                                "Context Recall",
                                format_metric(clean_metric_value(scores.get('context_recall')))
                            )

                        st.divider()

                        st.subheader(
                            "🎓 Generated Answer"
                        )

                        st.write(
                            generated_answer
                        )

                        with st.expander(
                            "🔎 Retrieved Evaluation Contexts"
                        ):

                            for source in retrieved_sources:

                                st.markdown(
                                    f"### {source['citation']}"
                                )

                                st.write(
                                    source["text"]
                                )

                                st.divider()

                    except Exception as e:

                        st.error(
                            f"Evaluation failed: {describe_api_error(e)}"
                        )

        # -------------------------------------------
        # BENCHMARK TEST SET (BATCH RAGAS)
        # -------------------------------------------

        st.divider()

        st.subheader("📚 Benchmark Test Set")

        st.write(
            "Run the team-built test set end-to-end: retrieval, "
            "grounded answer generation, RAGAS scoring for "
            "in-material questions and refusal checking for "
            "off-material questions."
        )

        try:

            benchmark_cases = load_evaluation_testset()
            testset_error = None

        except Exception as e:

            benchmark_cases = []
            testset_error = str(e)

        if testset_error:

            st.error(
                "Benchmark test set could not be loaded: "
                + testset_error
            )

        else:

            grounded_case_count = sum(
                1 for case in benchmark_cases
                if not case["should_refuse"]
            )

            st.caption(
                f"{len(benchmark_cases)} test cases "
                f"({grounded_case_count} in-material, "
                f"{len(benchmark_cases) - grounded_case_count} "
                "off-material) loaded from evaluation_testset.json"
            )

            with st.expander("View test cases"):

                st.dataframe(
                    [
                        {
                            "ID": case["id"],
                            "Question": case["question"],
                            "Expected Source": (
                                case["expected_source"] or "—"
                            ),
                            "Should Refuse": case["should_refuse"]
                        }
                        for case in benchmark_cases
                    ],
                    hide_index=True
                )

            # Warn when the material the test set expects is not
            # loaded: source matching would fail for every case.
            loaded_file_keys = {
                normalize_topic_key(item.get("file", ""))
                for item in evaluation_items
            }

            missing_expected_files = sorted({
                case["expected_source"].split(",")[0].strip()
                for case in benchmark_cases
                if case["expected_source"]
                and normalize_topic_key(
                    case["expected_source"].split(",")[0]
                ) not in loaded_file_keys
            })

            if missing_expected_files:

                st.warning(
                    "Expected source file(s) not in the knowledge "
                    "base: " + ", ".join(missing_expected_files)
                    + ". Upload them (same file name) or the "
                    "Expected Source Match will fail for those cases."
                )

            benchmark_scope = st.selectbox(
                "Benchmark source",
                evaluation_source_options,
                key="benchmark_scope"
            )

            benchmark_mode = st.radio(
                "Benchmark mode",
                [
                    "Quick Benchmark",
                    "Full Benchmark"
                ],
                index=0,
                horizontal=True,
                key="benchmark_mode",
                help=(
                    "Quick: 1 off-material case + first 2 "
                    "in-material cases (quota-safe). Full: every "
                    "case in evaluation_testset.json. RAGAS makes "
                    "several Gemini calls per case."
                )
            )

            if benchmark_mode == "Quick Benchmark":
                selected_benchmark_cases = (
                    select_quick_benchmark_cases(
                        benchmark_cases
                    )
                )
            else:
                selected_benchmark_cases = benchmark_cases

            st.caption(
                f"{len(selected_benchmark_cases)} case(s) will run, "
                f"with a {BENCHMARK_CASE_DELAY_SECONDS}s pause "
                "between cases."
            )

            if st.button(
                "Run Benchmark",
                type="primary",
                key="run_benchmark"
            ):

                benchmark_items, benchmark_vectors = (
                    filter_items_by_scope(
                        evaluation_items,
                        evaluation_vectors,
                        benchmark_scope
                    )
                )

                if not benchmark_items:

                    st.warning(
                        "No material is available for "
                        "the selected source."
                    )

                else:

                    benchmark_progress = st.progress(
                        0.0,
                        text="Starting benchmark..."
                    )

                    case_status_box = st.container()

                    benchmark_results = []

                    total_cases = len(selected_benchmark_cases)

                    quota_stopped = False

                    for number, case in enumerate(
                        selected_benchmark_cases,
                        start=1
                    ):

                        # Quota reached: record the rest as
                        # skipped, make no further API calls.
                        if quota_stopped:
                            benchmark_results.append(
                                skipped_benchmark_case(case)
                            )
                            continue

                        # Pause between cases to stay within
                        # free-tier rate limits.
                        if number > 1:
                            time.sleep(
                                BENCHMARK_CASE_DELAY_SECONDS
                            )

                        benchmark_progress.progress(
                            (number - 1) / total_cases,
                            text=(
                                f"Case {number}/{total_cases}: "
                                f"{case['question'][:70]}"
                            )
                        )

                        case_result = run_benchmark_case(
                            case,
                            benchmark_items,
                            benchmark_vectors,
                            st.session_state.get(
                                "learner_profile",
                                {}
                            ),
                            st.session_state.get(
                                "topic_performance",
                                {}
                            )
                        )

                        benchmark_results.append(case_result)

                        with case_status_box:

                            if case_result["status"] == "quota_error":

                                quota_stopped = True

                                st.write(
                                    f"⛔ Case {number} "
                                    f"({case['id']}) — quota_error"
                                )

                                st.error(QUOTA_ERROR_MESSAGE)

                            elif case_result["status"] != "ok":

                                st.write(
                                    f"⚠️ Case {number} "
                                    f"({case['id']}) — error: "
                                    f"{case_result['error']}"
                                )

                            elif case["should_refuse"]:

                                st.write(
                                    f"{'✅' if case_result['refusal_correct'] else '❌'} "
                                    f"Case {number} ({case['id']}) — "
                                    "refusal "
                                    + (
                                        "correct"
                                        if case_result["refusal_correct"]
                                        else "incorrect"
                                    )
                                )

                            else:

                                st.write(
                                    f"✅ Case {number} ({case['id']}) — "
                                    "F "
                                    f"{format_metric(case_result['faithfulness'])}"
                                    " · AR "
                                    f"{format_metric(case_result['answer_relevancy'])}"
                                    " · CP "
                                    f"{format_metric(case_result['context_precision'])}"
                                    " · CR "
                                    f"{format_metric(case_result['context_recall'])}"
                                )

                    benchmark_summary = summarize_benchmark(
                        benchmark_results
                    )

                    if benchmark_summary["successful_cases"] == 0:

                        if benchmark_summary["quota_exhausted"]:
                            final_progress_text = (
                                "Benchmark stopped — Gemini API "
                                "quota reached."
                            )
                        else:
                            final_progress_text = (
                                "Benchmark stopped — no case "
                                "completed successfully."
                            )

                    elif benchmark_summary["quota_exhausted"]:

                        final_progress_text = (
                            "Benchmark stopped early — Gemini API "
                            "quota reached (partial results)."
                        )

                    else:

                        final_progress_text = "Benchmark completed."

                    benchmark_progress.progress(
                        1.0,
                        text=final_progress_text
                    )

                    try:

                        st.session_state.benchmark_report = (
                            save_benchmark_results(
                                benchmark_results,
                                benchmark_summary,
                                benchmark_scope,
                                benchmark_mode
                            )
                        )

                        st.success(
                            "Results saved to evaluation_results.json "
                            "and evaluation_results.csv."
                        )

                    except Exception as e:

                        st.session_state.benchmark_report = {
                            "generated_at": datetime.now().isoformat(
                                timespec="seconds"
                            ),
                            "source_scope": benchmark_scope,
                            "benchmark_mode": benchmark_mode,
                            "run_status": benchmark_summary["run_status"],
                            "successful_cases": benchmark_summary[
                                "successful_cases"
                            ],
                            "failed_cases": benchmark_summary["failed_cases"],
                            "quota_exhausted": benchmark_summary[
                                "quota_exhausted"
                            ],
                            "summary": benchmark_summary,
                            "cases": benchmark_results
                        }

                        st.warning(
                            f"Results could not be saved to disk: {e}"
                        )

            benchmark_report = (
                st.session_state.get("benchmark_report")
                or load_saved_benchmark_report()
            )

            if benchmark_report:

                report_summary = benchmark_report["summary"]

                st.markdown("#### 📊 Benchmark Results")

                report_successful_cases = report_summary.get(
                    "successful_cases",
                    report_summary.get("total_cases", 0)
                    - report_summary.get("failed_cases", 0)
                )

                report_quota_exhausted = report_summary.get(
                    "quota_exhausted",
                    False
                )

                st.caption(
                    f"Last run: {benchmark_report.get('generated_at', '—')} · "
                    f"{benchmark_report.get('benchmark_mode', 'Benchmark')} · "
                    f"Source: {benchmark_report.get('source_scope', '—')} · "
                    f"{report_summary.get('total_cases', 0)} cases: "
                    f"{report_successful_cases} successful, "
                    f"{report_summary.get('failed_cases', 0)} failed, "
                    f"{report_summary.get('skipped_cases', 0)} skipped"
                )

                show_benchmark_scores = report_successful_cases > 0

                if not show_benchmark_scores:

                    if report_quota_exhausted:
                        st.error(
                            "Benchmark stopped — Gemini API quota "
                            "reached. No valid scores were produced. "
                            + QUOTA_ERROR_MESSAGE
                        )
                    else:
                        st.error(
                            "Benchmark stopped — no case completed "
                            "successfully. No valid scores were produced."
                        )

                elif report_quota_exhausted:

                    st.warning(
                        "Partial benchmark: Gemini API quota was reached. "
                        f"Scores below are based on only "
                        f"{report_successful_cases} successful case(s)."
                    )

                if show_benchmark_scores:

                    avg1, avg2, avg3, avg4 = st.columns(4)

                    with avg1:
                        st.metric(
                            "Average Faithfulness",
                            format_metric(
                                report_summary.get("average_faithfulness")
                            )
                        )

                    with avg2:
                        st.metric(
                            "Average Answer Relevancy",
                            format_metric(
                                report_summary.get("average_answer_relevancy")
                            )
                        )

                    with avg3:
                        st.metric(
                            "Average Context Precision",
                            format_metric(
                                report_summary.get("average_context_precision")
                            )
                        )

                    with avg4:
                        st.metric(
                            "Average Context Recall",
                            format_metric(
                                report_summary.get("average_context_recall")
                            )
                        )

                    acc1, acc2 = st.columns(2)

                    with acc1:
                        st.metric(
                            "Refusal Accuracy",
                            format_metric(
                                report_summary.get("refusal_accuracy"),
                                as_percent=True
                            ),
                            help=(
                                "Share of cases where the tutor refused "
                                "exactly when it should: off-material "
                                "questions refused, in-material "
                                "questions answered."
                            )
                        )
                        st.caption(
                            f"{report_summary.get('refusal_correct', 0)} / "
                            f"{report_summary.get('refusal_total', 0)} correct"
                        )

                    with acc2:
                        st.metric(
                            "Citation / Expected Source Match",
                            format_metric(
                                report_summary.get("source_match_rate"),
                                as_percent=True
                            ),
                            help=(
                                "Expected citation found among the "
                                "retrieved sources or in the answer."
                            )
                        )
                        st.caption(
                            f"{report_summary.get('source_match_correct', 0)} / "
                            f"{report_summary.get('source_match_total', 0)} matched"
                        )

                def yes_no_mark(value):

                    if value is None:
                        return "—"

                    return "✅" if value else "❌"

                result_rows = []

                for case_result in benchmark_report["cases"]:

                    if case_result.get("should_refuse"):

                        refusal_text = {
                            True: "Correct refusal ✅",
                            False: "Incorrect ❌"
                        }.get(
                            case_result.get("refusal_correct"),
                            "—"
                        )

                    else:

                        refusal_text = {
                            True: "Answered ✅",
                            False: "False refusal ❌"
                        }.get(
                            case_result.get("refusal_correct"),
                            "—"
                        )

                    result_rows.append({
                        "ID": case_result.get("id", ""),
                        "Question": case_result.get("question", ""),
                        "Status": case_result.get("status", ""),
                        "Faithfulness": case_result.get("faithfulness"),
                        "Answer Relevancy": case_result.get(
                            "answer_relevancy"
                        ),
                        "Context Precision": case_result.get(
                            "context_precision"
                        ),
                        "Context Recall": case_result.get(
                            "context_recall"
                        ),
                        "Refusal": refusal_text,
                        "Expected Source": (
                            case_result.get("expected_source") or "—"
                        ),
                        "Source Match": yes_no_mark(
                            case_result.get("source_match")
                        ),
                        "Error": (
                            case_result.get("error")
                            or (
                                "RAGAS: " + case_result["ragas_error"]
                                if case_result.get("ragas_error")
                                else ""
                            )
                        )
                    })

                st.dataframe(
                    result_rows,
                    hide_index=True
                )

                with st.expander("🔎 Benchmark answers and retrieved sources"):

                    for case_result in benchmark_report["cases"]:

                        st.markdown(
                            f"**{case_result.get('id', '')} — "
                            f"{case_result.get('question', '')}**"
                        )

                        st.write(
                            case_result.get("answer") or "—"
                        )

                        st.caption(
                            "Retrieved: "
                            + (
                                "; ".join(
                                    case_result.get(
                                        "retrieved_citations",
                                        []
                                    )
                                )
                                or "—"
                            )
                        )

                        st.divider()

            else:

                st.info(
                    "No benchmark results yet. Choose Quick Benchmark "
                    "and click Run Benchmark — results appear here and "
                    "are saved to evaluation_results.json / .csv."
                )

    # -------------------------------------------
    # QUESTION REPETITION RATE
    # -------------------------------------------

    st.divider()

    st.subheader("🔁 Question Repetition Rate")

    st.caption(
        "Each accepted assessment question is compared with "
        "all earlier ones using the same normalization and "
        "similarity rule as duplicate prevention "
        "(SequenceMatcher ratio ≥ 0.82)."
    )

    question_repetition = compute_question_repetition_rate(
        st.session_state.get("quiz_history", [])
    )

    if question_repetition["total_questions"] < 2:

        st.info("Not enough assessment history yet.")

    else:

        st.metric(
            "Question Repetition Rate",
            format_repetition_rate(question_repetition)
        )

    # -------------------------------------------
    # PERSONALIZATION BENCHMARK (SIMULATED)
    # -------------------------------------------

    st.divider()

    with st.container(key="card_synthetic"):

        section_header(
            "🧑‍🎓 Personalization Benchmark — Synthetic",
            "A deterministic simulation of the learner model, not "
            "real-student evidence.",
            eyebrow="Synthetic · simulated learners"
        )

        st.badge(
            "SYNTHETIC — simulated profiles, not real students",
            icon=":material/science:",
            color="violet"
        )

        st.warning(
            "Synthetic simulation — these are NOT real student "
            "results. Three simulated learner profiles are replayed "
            "through the same EMA mastery update used by LearnLens "
            f"(quiz evidence 1.0 / 0.0, α = {QUIZ_MASTERY_ALPHA:.2f}) "
            "across two sessions. Deterministic, no API calls."
        )

        st.dataframe(
            run_personalization_benchmark(),
            hide_index=True
        )

        if question_repetition["total_questions"] < 2:

            repetition_summary_text = (
                "Not enough assessment history yet."
            )

        else:

            repetition_summary_text = format_repetition_rate(
                question_repetition
            )

        st.markdown(
            "**Question repetition rate (real assessment "
            f"history):** {repetition_summary_text}"
        )
