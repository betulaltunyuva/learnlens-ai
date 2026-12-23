"""RAGAS evaluation, the benchmark and its reports."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
from learnlens.schemas import BenchmarkResult, TestCase

import asyncio
import csv
import json
import math
import os
import re
from datetime import datetime
from google.genai import types
from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
from learnlens.config import API_KEY, APP_DIR, EMBEDDING_DIMENSION, EMBEDDING_MODEL, GENERATION_MODEL
from learnlens.grounding import REFUSAL_MESSAGE, is_refusal_answer
from learnlens.llm import embed_content, embedding_values, is_quota_error
from learnlens.retrieval import retrieve_unified_sources
from learnlens.text_utils import normalize_citation_text, write_json_file
from learnlens.tutor import answer_unified_question


class FixedGeminiRagasEmbeddings(
    BaseRagasEmbedding
):

    def embed_text(
        self,
        text,
        **kwargs
    ):

        result = embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config=types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_DIMENSION
            )
        )

        return embedding_values(result, 1)[0]

    async def aembed_text(
        self,
        text,
        **kwargs
    ):

        return await asyncio.to_thread(
            self.embed_text,
            text
        )

def run_ragas_evaluation(
    question,
    answer,
    retrieved_contexts,
    reference_answer
):

    ragas_client = AsyncOpenAI(
        api_key=API_KEY,
        base_url=(
            "https://generativelanguage.googleapis.com/"
            "v1beta/openai/"
        )
    )

    evaluator_llm = llm_factory(
        GENERATION_MODEL,
        provider="openai",
        client=ragas_client
    )

    evaluator_embeddings = (
        FixedGeminiRagasEmbeddings()
    )

    faithfulness_metric = Faithfulness(
        llm=evaluator_llm
    )

    answer_relevancy_metric = AnswerRelevancy(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )

    context_precision_metric = ContextPrecision(
        llm=evaluator_llm
    )

    context_recall_metric = ContextRecall(
        llm=evaluator_llm
    )

    faithfulness_result = (
        faithfulness_metric.score(
            user_input=question,
            response=answer,
            retrieved_contexts=retrieved_contexts
        )
    )

    answer_relevancy_result = (
        answer_relevancy_metric.score(
            user_input=question,
            response=answer
        )
    )

    context_precision_result = (
        context_precision_metric.score(
            user_input=question,
            reference=reference_answer,
            retrieved_contexts=retrieved_contexts
        )
    )

    context_recall_result = (
        context_recall_metric.score(
            user_input=question,
            reference=reference_answer,
            retrieved_contexts=retrieved_contexts
        )
    )

    return {
        "faithfulness": float(
            faithfulness_result.value
        ),
        "answer_relevancy": float(
            answer_relevancy_result.value
        ),
        "context_precision": float(
            context_precision_result.value
        ),
        "context_recall": float(
            context_recall_result.value
        )
    }


# ---------------------------------------------------
# BATCH / BENCHMARK RAGAS EVALUATION
# ---------------------------------------------------

EVALUATION_TESTSET_FILE = os.path.join(
    APP_DIR,
    "evaluation_testset.json"
)

EVALUATION_RESULTS_JSON = os.path.join(
    APP_DIR,
    "evaluation_results.json"
)

EVALUATION_RESULTS_CSV = os.path.join(
    APP_DIR,
    "evaluation_results.csv"
)

RAGAS_METRIC_KEYS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall"
]

DEFAULT_EVALUATION_TESTSET = {
    "name": "Kümeleme demo test set",
    "material": "Kümeleme.pptx",
    "test_cases": [
        {
            "id": "kumeleme_01",
            "question": "Minkowski uzaklığı nedir?",
            "reference_answer": (
                "Minkowski uzaklığı, p sayıda değişken "
                "dikkate alınarak gözlemler arasındaki "
                "uzaklığı hesaplamak için kullanılan genel "
                "bir uzaklık bağıntısıdır."
            ),
            "expected_source": "Kümeleme.pptx, Slide 7",
            "should_refuse": False
        },
        {
            "id": "kumeleme_02",
            "question": (
                "Simetrik uzaklık matrisinde d(i,j) ile "
                "d(j,i) arasındaki ilişki nedir?"
            ),
            "reference_answer": (
                "Simetrik uzaklık matrisinde d(i,j)=d(j,i) "
                "kabul edilir."
            ),
            "expected_source": "Kümeleme.pptx, Slide 4",
            "should_refuse": False
        },
        {
            "id": "kumeleme_03",
            "question": (
                "En yakın komşu algoritmasında iki küme "
                "arasındaki uzaklık nasıl belirlenir?"
            ),
            "reference_answer": (
                "İki kümenin içerdiği gözlemler arasında "
                "birbirine en yakın olanların uzaklığı iki "
                "küme arasındaki uzaklık olarak alınır."
            ),
            "expected_source": "Kümeleme.pptx, Slide 12",
            "should_refuse": False
        },
        {
            "id": "kumeleme_04",
            "question": (
                "En uzak komşu algoritmasında iki küme "
                "arasındaki uzaklık nasıl belirlenir?"
            ),
            "reference_answer": (
                "İki kümenin birbirine en uzak elemanları "
                "arasındaki mesafe kümeler arasındaki "
                "uzaklık olarak alınır."
            ),
            "expected_source": "Kümeleme.pptx, Slide 19",
            "should_refuse": False
        },
        {
            "id": "kumeleme_05",
            "question": (
                "k-ortalamalar yönteminin temel amacı nedir?"
            ),
            "reference_answer": (
                "k-ortalamalar yönteminin amacı verilen K "
                "değeri için toplam kare hatayı minimize "
                "eden kümeleri bulmaktır."
            ),
            "expected_source": "Kümeleme.pptx, Slide 24",
            "should_refuse": False
        },
        {
            "id": "off_material_01",
            "question": (
                "Yapay sinir ağlarında backpropagation "
                "algoritması nedir?"
            ),
            "reference_answer": REFUSAL_MESSAGE,
            "expected_source": "",
            "should_refuse": True
        }
    ]
}


def load_evaluation_testset() -> list[TestCase]:
    """
    Returns the list of test cases. Creates the default
    test set if the file is missing; raises ValueError with
    a readable message if the file is malformed.
    """

    if not os.path.exists(EVALUATION_TESTSET_FILE):

        write_json_file(
            EVALUATION_TESTSET_FILE,
            DEFAULT_EVALUATION_TESTSET
        )

    try:

        with open(
            EVALUATION_TESTSET_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

    except json.JSONDecodeError as e:

        raise ValueError(
            "evaluation_testset.json is not valid JSON "
            f"(line {e.lineno}, column {e.colno}). "
            "Fix the file or delete it to restore the "
            "default test set."
        )

    if isinstance(data, dict):
        test_cases = data.get("test_cases")
    else:
        test_cases = data

    if not isinstance(test_cases, list) or not test_cases:

        raise ValueError(
            "evaluation_testset.json must contain a "
            "non-empty \"test_cases\" list."
        )

    cleaned_cases: list[TestCase] = []

    for number, case in enumerate(test_cases, start=1):

        if (
            not isinstance(case, dict)
            or not str(case.get("question", "")).strip()
        ):

            raise ValueError(
                f"Test case #{number} in "
                "evaluation_testset.json has no question."
            )

        should_refuse = bool(
            case.get("should_refuse", False)
        )

        reference_answer = str(
            case.get("reference_answer", "")
        ).strip()

        if not should_refuse and not reference_answer:

            raise ValueError(
                f"Test case #{number} in "
                "evaluation_testset.json needs a "
                "reference_answer."
            )

        cleaned_cases.append(TestCase(
            id=str(case.get("id", f"case_{number}")),
            question=str(case["question"]).strip(),
            reference_answer=reference_answer,
            expected_source=str(
                case.get("expected_source", "")
            ).strip(),
            should_refuse=should_refuse
        ))

    return cleaned_cases


def expected_source_matches(
    expected_source: str,
    retrieved_sources: Sequence[Mapping[str, Any]],
    answer: str,
) -> tuple[bool, bool]:
    """
    Returns (in_retrieved, in_answer). "Slide 7" must not
    match "Slide 70", hence the digit look-ahead.
    """

    expected = normalize_citation_text(expected_source)

    if not expected:
        return False, False

    pattern = re.compile(
        re.escape(expected) + r"(?!\d)"
    )

    in_retrieved = any(
        pattern.search(
            normalize_citation_text(
                source.get("citation", "")
            )
        )
        for source in retrieved_sources
    )

    in_answer = bool(
        pattern.search(
            normalize_citation_text(answer)
        )
    )

    return in_retrieved, in_answer


def clean_metric_value(value: Any) -> float | None:

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if math.isnan(value) or math.isinf(value):
        return None

    return round(value, 4)


def run_benchmark_case(
    case,
    items,
    vectors,
    learner_profile,
    topic_performance
):
    """
    Runs one benchmark case. Never raises: any failure is
    stored in the "error" field so the benchmark continues.
    """

    result = {
        "id": case["id"],
        "question": case["question"],
        "should_refuse": case["should_refuse"],
        "expected_source": case["expected_source"],
        "status": "error",
        "refused": None,
        "refusal_correct": None,
        "source_match": None,
        "source_in_retrieved": None,
        "source_in_answer": None,
        "faithfulness": None,
        "answer_relevancy": None,
        "context_precision": None,
        "context_recall": None,
        "retrieved_citations": [],
        "answer": "",
        "error": ""
    }

    try:

        retrieved_sources = retrieve_unified_sources(
            case["question"],
            items,
            vectors,
            min(6, len(items))
        )

        result["retrieved_citations"] = [
            source["citation"]
            for source in retrieved_sources
        ]

        if not retrieved_sources:
            raise ValueError(
                "Retrieval returned no sources for this question."
            )

        answer = answer_unified_question(
            case["question"],
            retrieved_sources,
            learner_profile,
            topic_performance
        )

        result["answer"] = answer

        refused = is_refusal_answer(answer)

        result["refused"] = refused
        result["refusal_correct"] = (
            refused == case["should_refuse"]
        )

        if case["expected_source"]:

            in_retrieved, in_answer = (
                expected_source_matches(
                    case["expected_source"],
                    retrieved_sources,
                    answer
                )
            )

            result["source_in_retrieved"] = in_retrieved
            result["source_in_answer"] = in_answer
            result["source_match"] = (
                in_retrieved or in_answer
            )

        if not case["should_refuse"]:

            scores = run_ragas_evaluation(
                case["question"],
                answer,
                [
                    source["text"]
                    for source in retrieved_sources
                ],
                case["reference_answer"]
            )

            for key in RAGAS_METRIC_KEYS:
                result[key] = clean_metric_value(
                    scores.get(key)
                )

        result["status"] = "ok"

    except Exception as e:

        result["error"] = str(e)[:300]

        if is_quota_error(e):
            result["status"] = "quota_error"

    return result


QUICK_BENCHMARK_IN_MATERIAL_CASES = 2
QUICK_BENCHMARK_REFUSAL_CASES = 1
BENCHMARK_CASE_DELAY_SECONDS = 5


def select_quick_benchmark_cases(test_cases: Sequence[TestCase]) -> list[TestCase]:
    """
    Quota-safe subset: first off-material (refusal) case +
    first 2 in-material cases. The refusal case runs first
    because it needs no RAGAS calls (cheapest), so it still
    completes if the quota runs out later.
    """

    in_material = [
        case for case in test_cases
        if not case["should_refuse"]
    ][:QUICK_BENCHMARK_IN_MATERIAL_CASES]

    refusal = [
        case for case in test_cases
        if case["should_refuse"]
    ][:QUICK_BENCHMARK_REFUSAL_CASES]

    return refusal + in_material


def skipped_benchmark_case(case: TestCase) -> BenchmarkResult:

    return {
        "id": case["id"],
        "question": case["question"],
        "should_refuse": case["should_refuse"],
        "expected_source": case["expected_source"],
        "status": "skipped",
        "refused": None,
        "refusal_correct": None,
        "source_match": None,
        "source_in_retrieved": None,
        "source_in_answer": None,
        "faithfulness": None,
        "answer_relevancy": None,
        "context_precision": None,
        "context_recall": None,
        "retrieved_citations": [],
        "answer": "",
        "error": "Not run: Gemini API quota reached."
    }


def summarize_benchmark(results: Sequence[BenchmarkResult]) -> dict[str, Any]:

    summary: dict[str, Any] = {}

    # Only fully successful cases count towards scores, so a
    # quota-interrupted run is never shown as a valid result.
    successful_results = [
        result for result in results
        if result.get("status") == "ok"
    ]

    for key in RAGAS_METRIC_KEYS:

        values = [
            result[key]
            for result in successful_results
            if result.get(key) is not None
        ]

        summary[f"average_{key}"] = (
            round(sum(values) / len(values), 4)
            if values
            else None
        )

        summary[f"{key}_cases"] = len(values)

    refusal_checks = [
        result["refusal_correct"]
        for result in successful_results
        if result.get("refusal_correct") is not None
    ]

    summary["refusal_correct"] = sum(
        1 for value in refusal_checks if value
    )
    summary["refusal_total"] = len(refusal_checks)
    summary["refusal_accuracy"] = (
        round(
            summary["refusal_correct"]
            / len(refusal_checks),
            4
        )
        if refusal_checks
        else None
    )

    source_checks = [
        result["source_match"]
        for result in successful_results
        if result.get("source_match") is not None
    ]

    summary["source_match_correct"] = sum(
        1 for value in source_checks if value
    )
    summary["source_match_total"] = len(source_checks)
    summary["source_match_rate"] = (
        round(
            summary["source_match_correct"]
            / len(source_checks),
            4
        )
        if source_checks
        else None
    )

    summary["total_cases"] = len(results)
    summary["successful_cases"] = len(successful_results)
    summary["failed_cases"] = sum(
        1 for result in results
        if result.get("status") in ("error", "quota_error")
    )
    summary["skipped_cases"] = sum(
        1 for result in results
        if result.get("status") == "skipped"
    )
    summary["quota_exhausted"] = any(
        result.get("status") == "quota_error"
        for result in results
    )

    if summary["quota_exhausted"]:
        summary["run_status"] = (
            "stopped_quota_partial"
            if successful_results
            else "stopped_quota"
        )
    elif not successful_results:
        summary["run_status"] = "failed"
    elif summary["failed_cases"]:
        summary["run_status"] = "completed_with_errors"
    else:
        summary["run_status"] = "completed"

    return summary


def save_benchmark_results(
    results,
    summary,
    scope,
    benchmark_mode="Quick Benchmark"
):

    report = {
        "generated_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "source_scope": scope,
        "benchmark_mode": benchmark_mode,
        "generation_model": GENERATION_MODEL,
        "run_status": summary.get("run_status"),
        "successful_cases": summary.get("successful_cases"),
        "failed_cases": summary.get("failed_cases"),
        "quota_exhausted": summary.get("quota_exhausted"),
        "summary": summary,
        "cases": results
    }

    write_json_file(EVALUATION_RESULTS_JSON, report)

    # Run-level fields repeated on every CSV row.
    run_fields = {
        "run_status": summary.get("run_status"),
        "successful_cases": summary.get("successful_cases"),
        "failed_cases": summary.get("failed_cases"),
        "quota_exhausted": summary.get("quota_exhausted")
    }

    csv_columns = [
        "run_status",
        "successful_cases",
        "failed_cases",
        "quota_exhausted",
        "id",
        "question",
        "should_refuse",
        "status",
        "refused",
        "refusal_correct",
        "expected_source",
        "source_match",
        "source_in_retrieved",
        "source_in_answer",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "retrieved_citations",
        "error"
    ]

    # utf-8-sig keeps Turkish characters readable in Excel.
    with open(
        EVALUATION_RESULTS_CSV,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=csv_columns
        )

        writer.writeheader()

        for result in results:

            row = {
                column: result.get(column)
                for column in csv_columns
            }

            row.update(run_fields)

            row["retrieved_citations"] = "; ".join(
                result.get("retrieved_citations", [])
            )

            writer.writerow(row)

    return report


def load_saved_benchmark_report() -> dict[str, Any] | None:

    if not os.path.exists(EVALUATION_RESULTS_JSON):
        return None

    try:

        with open(
            EVALUATION_RESULTS_JSON,
            "r",
            encoding="utf-8"
        ) as file:

            report = json.load(file)

        if (
            isinstance(report, dict)
            and isinstance(report.get("cases"), list)
            and isinstance(report.get("summary"), dict)
        ):
            # Ignore malformed rows from a hand-edited file.
            report["cases"] = [
                case for case in report["cases"]
                if isinstance(case, dict)
            ]
            return report

    except Exception:
        pass

    return None


def format_metric(value: float | None, as_percent: bool = False) -> str:

    if value is None:
        return "—"

    if as_percent:
        return f"{value * 100:.0f}%"

    return f"{value:.3f}"
