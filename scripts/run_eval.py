"""Command-line evaluation of LearnLens on a folder of course material.

Two modes:

  retrieval  Embeds the material and every test question and measures whether
             the expected source is retrieved (hit@1/3/6, MRR) by each search
             mode: hybrid (embeddings + BM25), dense (embeddings only) and
             keyword (BM25 only), on the same embeddings. Embedding calls
             only, and embeddings are cached, so it is cheap to repeat.
  full       Also answers every question with the unified tutor and scores it:
             refusal accuracy, expected-source match and RAGAS (faithfulness,
             answer relevancy, context precision, context recall) with a judge
             model different from the answering model (LEARNLENS_JUDGE_MODEL).

--runs N repeats the answering + scoring and reports mean and standard
deviation per metric, because model answers and RAGAS scores vary between runs.

Examples:
  python scripts/run_eval.py --mode retrieval
  python scripts/run_eval.py --mode full --limit 8 --runs 2
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from learnlens import config  # noqa: E402
from learnlens.evaluation import (  # noqa: E402
    aggregate_runs,
    calibrate_judge,
    load_evaluation_testset,
    retrieval_metrics,
    run_benchmark_case,
    source_rank,
    summarize_benchmark,
)
from learnlens.ingestion import (  # noqa: E402
    create_video_knowledge_chunks,
    delete_gemini_file,
    extract_pdf_chunks,
    extract_pptx_slides,
    load_cached_video_segments,
    save_cached_video_segments,
    video_duration_seconds,
    video_signature,
)
from learnlens.llm import client, is_quota_error  # noqa: E402
from learnlens.retrieval import (  # noqa: E402
    RETRIEVAL_MODES,
    create_embeddings,
    create_question_embedding,
    make_knowledge_units,
    rank_sources,
)

logger = logging.getLogger("learnlens.eval")

SUMMARY_KEYS = [
    "average_faithfulness",
    "average_answer_relevancy",
    "average_context_precision",
    "average_context_recall",
    "refusal_accuracy",
    "source_match_rate",
]


def upload_video(path):

    video_file = client.files.upload(file=path)
    deadline = time.time() + 600

    while getattr(video_file.state, "name", str(video_file.state)) != "ACTIVE":
        if time.time() > deadline:
            raise RuntimeError("Gemini video processing timed out.")
        time.sleep(2)
        video_file = client.files.get(name=video_file.name)

    return {
        "name": video_file.name,
        "uri": video_file.uri,
        "mime_type": video_file.mime_type,
        "duration_seconds": video_duration_seconds(video_file),
    }


def video_chunks_for(path, name, use_cache=True):
    """Segments of one video: from the shared disk cache if possible, else from Gemini."""

    signature = video_signature(open(path, "rb").read())
    if use_cache:
        cached = load_cached_video_segments(signature, name)
        if cached is not None:
            logger.info("Video %s: %d segments from cache", name, len(cached))
            return cached
    ref = upload_video(path)
    try:
        chunks = create_video_knowledge_chunks(ref, name)
    finally:
        delete_gemini_file(ref["name"])
    if chunks:
        save_cached_video_segments(signature, chunks)
    return chunks


def build_knowledge_base(folder, use_video_cache=True):
    """Ingest every PDF, PPTX and video in folder into one knowledge base."""

    files = sorted(os.listdir(folder))
    pdfs = [(name, open(os.path.join(folder, name), "rb").read()) for name in files if name.lower().endswith(".pdf")]
    pdf_chunks = extract_pdf_chunks(pdfs)[0] if pdfs else []

    slides = []
    for name in files:
        if name.lower().endswith(".pptx"):
            slides += extract_pptx_slides(name, open(os.path.join(folder, name), "rb").read())

    video_chunks = []
    for name in files:
        if name.lower().endswith((".mp4", ".mov", ".webm")):
            video_chunks += video_chunks_for(os.path.join(folder, name), name, use_video_cache)

    def pair(chunks):
        return (chunks, create_embeddings(chunks)) if chunks else None

    items, vectors = make_knowledge_units(pdf=pair(pdf_chunks), slides=pair(slides), video=pair(video_chunks))
    logger.info("Knowledge base: %d PDF chunks, %d slides, %d video segments",
                len(pdf_chunks), len(slides), len(video_chunks))
    return items, vectors


def evaluate_retrieval(cases, items, vectors, top_k=6):
    """Rank every case's sources with each mode; returns (rows, metrics by mode)."""

    texts = [item.get("text", "") for item in items]
    rows = []
    for case in cases:
        if not case["expected_source"]:
            continue
        embedding = create_question_embedding(case["question"])
        row = {"id": case["id"], "expected_source": case["expected_source"], "by_mode": {}}
        for mode in RETRIEVAL_MODES:
            order, _, _ = rank_sources(case["question"], embedding, texts, vectors, mode)
            sources = [items[index] for index in order[:min(top_k, len(items))]]
            row["by_mode"][mode] = {
                "rank": source_rank(case["expected_source"], sources),
                "retrieved": [s["citation"] for s in sources],
            }
        rows.append(row)
    metrics = {mode: retrieval_metrics([row["by_mode"][mode]["rank"] for row in rows])
               for mode in RETRIEVAL_MODES}
    return rows, metrics


def evaluate_answers(cases, items, vectors, delay):

    results = []
    for number, case in enumerate(cases, start=1):
        result = run_benchmark_case(case, items, vectors, {"level": "Intermediate"}, {})
        results.append(result)
        logger.info("[%d/%d] %s: %s", number, len(cases), case["id"], result["status"])
        if result["status"] == "quota_error":
            logger.error("Gemini quota reached; stopping this run.")
            break
        time.sleep(delay)
    return results


def fmt(value, percent=False):

    if value is None:
        return "—"
    return f"{value * 100:.0f}%" if percent else f"{value:.3f}"


def write_report(path, report):

    lines = [
        f"# LearnLens evaluation — {report['generated_at']}",
        "",
        f"- Test set: `{report['testset']}` ({report['cases']} cases)",
        f"- Answer model: `{report['generation_model']}`, judge model: "
        f"{('`' + report['judge_model'] + '`') if report['judge_model'] else 'not used (retrieval only)'}, "
        f"embeddings: `{report['embedding_model']}`",
        "",
        "## Retrieval (expected source in the top results)",
        "",
        f"The app uses `{report['retrieval_mode']}`; the other modes are shown for comparison "
        "(same material, same embeddings).",
        "",
        "| Mode | Cases | hit@1 | hit@3 | hit@6 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for mode, r in report["retrieval_by_mode"].items():
        lines.append(f"| {mode} | {r['cases']} | {fmt(r['hit@1'], True)} | {fmt(r['hit@3'], True)} | "
                     f"{fmt(r['hit@6'], True)} | {fmt(r['mrr'])} |")
    for mode in report["retrieval_by_mode"]:
        not_first = [f"`{row['id']}` ({row['by_mode'][mode]['rank'] or '>6'})"
                     for row in report["retrieval_rows"] if row["by_mode"][mode]["rank"] != 1]
        if not_first:
            lines += ["", f"{mode}: expected source not first for " + ", ".join(not_first)]

    calibration = report.get("judge_calibration")
    if calibration:
        lines += ["", "## Judge calibration (faithfulness of known answers)", ""]
        if "error" in calibration:
            lines.append(f"Calibration failed: {calibration['error']}")
        else:
            lines.append(f"Faithful answer: {calibration['faithful']} · hallucinated answer: "
                         f"{calibration['hallucinated']} · separation {calibration['separation']}")
        if not calibration["reliable"]:
            lines += ["", "> **Warning:** the judge does not reliably separate a faithful from a "
                      "hallucinated answer, so the faithfulness numbers below are not trustworthy. "
                      "Use a stronger judge (`LEARNLENS_JUDGE_MODEL`)."]

    if report.get("answers"):
        runs = report["answers"]["runs"]
        lines += ["", f"## Answers and RAGAS ({len(runs)} run(s), mean ± std)", "",
                  "| Metric | Mean | Std | Runs |", "|---|---|---|---|"]
        for key, stats in report["answers"]["aggregate"].items():
            percent = key in ("refusal_accuracy", "source_match_rate")
            lines.append(f"| {key} | {fmt(stats['mean'], percent)} | "
                         f"{fmt(stats['std'], percent) if stats['runs'] > 1 else '—'} | {stats['runs']} |")
        wrong = sorted({res["id"] for run in runs for res in run["results"] if res.get("refusal_correct") is False})
        if wrong:
            lines += ["", "Refusal decided wrongly in at least one run: " + ", ".join(f"`{i}`" for i in wrong)]
        errors = [res for run in runs for res in run["results"] if res["status"] != "ok"]
        if errors:
            lines += ["", f"{len(errors)} case(s) did not finish (errors or quota); they are excluded above."]

    lines += ["", "Small test sets give rough estimates, not general accuracy claims; "
              "RAGAS scores also vary between runs and judges."]
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--materials", default=os.path.join(ROOT, "sample_materials"))
    parser.add_argument("--testset", default=os.path.join(ROOT, "sample_materials", "evaluation_testset_extended.json"))
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="only the first N in-material and N/4 off-material cases")
    parser.add_argument("--delay", type=float, default=3.0, help="seconds between answered cases")
    parser.add_argument("--out", default=os.path.join(ROOT, "results"))
    parser.add_argument("--fresh-video", action="store_true",
                        help="re-segment videos with Gemini instead of using the segment cache")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "google_genai", "openai", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if client is None:
        sys.exit("GEMINI_API_KEY is not set.")

    cases = load_evaluation_testset(args.testset)
    if args.limit:
        in_material = [c for c in cases if not c["should_refuse"]][:args.limit]
        off_material = [c for c in cases if c["should_refuse"]][:max(1, args.limit // 4)]
        cases = off_material + in_material

    items, vectors = build_knowledge_base(args.materials, use_video_cache=not args.fresh_video)
    retrieval_rows, retrieval_by_mode = evaluate_retrieval(cases, items, vectors)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "testset": os.path.relpath(args.testset, ROOT).replace(os.sep, "/"),
        "cases": len(cases),
        "generation_model": config.GENERATION_MODEL,
        "judge_model": config.JUDGE_MODEL if args.mode == "full" else None,
        "embedding_model": config.EMBEDDING_MODEL,
        "retrieval_mode": config.RETRIEVAL_MODE,
        "retrieval": retrieval_by_mode[config.RETRIEVAL_MODE],
        "retrieval_by_mode": retrieval_by_mode,
        "retrieval_rows": retrieval_rows,
    }

    if args.mode == "full":
        try:
            report["judge_calibration"] = calibrate_judge()
        except Exception as error:
            report["judge_calibration"] = {"error": str(error)[:200], "reliable": False}
        logger.info("Judge calibration: %s", report["judge_calibration"])
        runs = []
        for run in range(1, args.runs + 1):
            logger.info("Answer run %d/%d", run, args.runs)
            results = evaluate_answers(cases, items, vectors, args.delay)
            runs.append({"results": results, "summary": summarize_benchmark(results)})
            if any(is_quota_error(Exception(r["error"])) or r["status"] == "quota_error" for r in results):
                break
        report["answers"] = {
            "runs": runs,
            "aggregate": aggregate_runs([run["summary"] for run in runs], SUMMARY_KEYS),
        }

    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d")
    base = os.path.join(args.out, f"eval_{args.mode}_{stamp}")
    with open(base + ".json", "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    write_report(base + ".md", report)
    print(open(base + ".md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
