"""Analysis of the LearnLens pilot study (see pilot_study/README.md).

Reads the participants' raw answers (one row per participant), scores the
pre- and post-tests with answer_key.json and compares the learning gain on
the topic studied with LearnLens to the gain on the topic studied with the
materials only (within-subject). Also scores the SUS questionnaire, the
LearnLens-specific Likert items and the preference question.

    python pilot_study/analyze.py
    python pilot_study/analyze.py --data pilot_study/data/responses.csv --out pilot_study/results

Statistics are deliberately simple and exact for small samples: paired
differences, an exact Wilcoxon signed-rank test (all sign assignments are
enumerated, so ties need no approximation) and the matched-pairs
rank-biserial correlation as effect size. With a handful of participants the
results are exploratory, and the report says so.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import statistics
import sys
from datetime import datetime
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
TOPICS = ("kmeans", "hier")
TOPIC_NAMES = {"kmeans": "k-means", "hier": "hierarchical clustering"}
ITEMS_PER_TOPIC = 6
OPTIONS = {"A", "B", "C", "D", "E", ""}
PREFERENCES = ("learnlens", "materials", "same")
SUS_ITEMS = 10
LIKERT_ITEMS = {
    "l1": "Trusted that answers were grounded in the material",
    "l2": "Citations (page / slide / time) were useful",
    "l3": "Clickable source previews were useful",
    "l4": "Assessment difficulty suited me",
    "l5": "Explanations matched my level",
    "l6": "Would use LearnLens when studying for an exam",
}
TEST_PREFIX = {"kmeans": "k", "hier": "h"}


def answer_columns(phase: str, topic: str) -> list[str]:

    return [f"{phase}_{TEST_PREFIX[topic]}{n}" for n in range(1, ITEMS_PER_TOPIC + 1)]


def expected_columns() -> list[str]:

    columns = ["participant_id", "group"]
    for phase in ("pre", "post"):
        for topic in TOPICS:
            columns += answer_columns(phase, topic)
    columns += [f"sus{n}" for n in range(1, SUS_ITEMS + 1)]
    columns += list(LIKERT_ITEMS)
    columns += ["preference", "notes"]
    return columns


def load_key(path: str) -> dict[str, Any]:

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_rows(path: str) -> list[dict[str, str]]:

    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = [c for c in expected_columns() if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing columns in {path}: {', '.join(missing)}")
        return [
            {key: (value or "").strip() for key, value in row.items() if key}
            for row in reader
            if any((value or "").strip() for value in row.values())
        ]


def validate(rows: list[dict[str, str]], key: dict[str, Any]) -> list[str]:
    """Returns one message per invalid value (empty list = valid)."""

    errors = []
    seen = set()

    for number, row in enumerate(rows, start=2):  # line 1 is the header
        pid = row["participant_id"]
        where = f"line {number} ({pid or 'no id'})"
        if not pid:
            errors.append(f"{where}: participant_id is empty")
        elif pid in seen:
            errors.append(f"{where}: participant_id appears twice")
        seen.add(pid)
        if row["group"] not in key["groups"]:
            errors.append(f"{where}: group must be one of {', '.join(key['groups'])}")
        for phase in ("pre", "post"):
            for topic in TOPICS:
                for column in answer_columns(phase, topic):
                    if row[column].upper() not in OPTIONS:
                        errors.append(f"{where}: {column} must be A-E or empty, not {row[column]!r}")
        for column in [f"sus{n}" for n in range(1, SUS_ITEMS + 1)] + list(LIKERT_ITEMS):
            if row[column] and row[column] not in {"1", "2", "3", "4", "5"}:
                errors.append(f"{where}: {column} must be 1-5 or empty, not {row[column]!r}")
        if row["preference"] and row["preference"].lower() not in PREFERENCES:
            errors.append(f"{where}: preference must be one of {', '.join(PREFERENCES)} or empty")

    return errors


def score_topic(row: dict[str, str], phase: str, topic: str, form: str, key: dict[str, Any]) -> list[bool]:
    """Correct (True) / wrong (False) per item; E and blanks are wrong."""

    answers = [row[column].upper() for column in answer_columns(phase, topic)]
    return [given == correct for given, correct in zip(answers, key[form][topic])]


def sus_score(row: dict[str, str]) -> float | None:
    """Standard SUS: odd items score-1, even items 5-score, sum x 2.5 (0-100)."""

    values = [row[f"sus{n}"] for n in range(1, SUS_ITEMS + 1)]
    if any(not value for value in values):
        return None
    total = sum((int(v) - 1) if n % 2 == 1 else (5 - int(v)) for n, v in enumerate(values, start=1))
    return total * 2.5


def normalized_gain(pre: int, post: int, maximum: int = ITEMS_PER_TOPIC) -> float | None:
    """Hake's normalized gain (post - pre) / (max - pre); undefined at a perfect pre-test."""

    if pre >= maximum:
        return None
    return (post - pre) / (maximum - pre)


def score_participant(row: dict[str, str], key: dict[str, Any]) -> dict[str, Any]:

    group = key["groups"][row["group"]]
    learnlens_topic = group["learnlens_topic"]
    result: dict[str, Any] = {"participant_id": row["participant_id"], "group": row["group"],
                              "learnlens_topic": learnlens_topic, "items": {}}

    for topic in TOPICS:
        condition = "learnlens" if topic == learnlens_topic else "materials"
        pre_items = score_topic(row, "pre", topic, group["pre_form"], key)
        post_items = score_topic(row, "post", topic, group["post_form"], key)
        pre, post = sum(pre_items), sum(post_items)
        result[condition] = {
            "topic": topic,
            "pre": pre,
            "post": post,
            "gain": post - pre,
            "normalized_gain": normalized_gain(pre, post),
        }
        result["items"][topic] = {
            "pre_form": group["pre_form"], "pre": pre_items,
            "post_form": group["post_form"], "post": post_items,
        }

    result["gain_difference"] = result["learnlens"]["gain"] - result["materials"]["gain"]
    result["sus"] = sus_score(row)
    result["likert"] = {item: int(row[item]) for item in LIKERT_ITEMS if row[item]}
    result["preference"] = row["preference"].lower() or None
    return result


def average_ranks(values: list[float]) -> list[float]:
    """Ranks from 1, ties get the mean of their ranks."""

    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            ranks[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def wilcoxon_signed_rank(differences: list[float], max_exact: int = 20) -> dict[str, Any]:
    """
    Exact two-sided Wilcoxon signed-rank test. Zero differences are dropped
    (Wilcoxon's method); ties share average ranks, and the null distribution
    is built by enumerating every sign assignment of those ranks.
    """

    nonzero = [d for d in differences if d != 0]
    n = len(nonzero)
    result: dict[str, Any] = {"n_nonzero": n, "w_plus": None, "w_minus": None,
                              "p_value": None, "rank_biserial": None}
    if n == 0:
        return result

    ranks = average_ranks([abs(d) for d in nonzero])
    w_plus = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    w_minus = sum(r for r, d in zip(ranks, nonzero) if d < 0)
    total = w_plus + w_minus
    result.update(w_plus=w_plus, w_minus=w_minus, rank_biserial=(w_plus - w_minus) / total)

    if n > max_exact:
        return result

    observed = abs(w_plus - total / 2)
    extreme = 0
    for signs in itertools.product((0, 1), repeat=n):
        statistic = sum(r for r, s in zip(ranks, signs) if s)
        if abs(statistic - total / 2) >= observed - 1e-9:
            extreme += 1
    result["p_value"] = extreme / 2 ** n
    return result


def mean_or_none(values: list[float]) -> float | None:

    return statistics.fmean(values) if values else None


def sd_or_none(values: list[float]) -> float | None:

    return statistics.stdev(values) if len(values) > 1 else None


def summarize(participants: list[dict[str, Any]]) -> dict[str, Any]:

    summary: dict[str, Any] = {"n": len(participants),
                               "groups": {g: sum(1 for p in participants if p["group"] == g)
                                          for g in sorted({p["group"] for p in participants})}}

    for condition in ("learnlens", "materials"):
        rows = [p[condition] for p in participants]
        gains = [r["normalized_gain"] for r in rows if r["normalized_gain"] is not None]
        summary[condition] = {
            "pre_mean": mean_or_none([r["pre"] for r in rows]),
            "post_mean": mean_or_none([r["post"] for r in rows]),
            "gain_mean": mean_or_none([r["gain"] for r in rows]),
            "gain_sd": sd_or_none([r["gain"] for r in rows]),
            "normalized_gain_mean": mean_or_none(gains),
            "normalized_gain_n": len(gains),
        }

    differences = [p["gain_difference"] for p in participants]
    summary["paired"] = {
        "mean_difference": mean_or_none(differences),
        "median_difference": statistics.median(differences) if differences else None,
        "learnlens_higher": sum(1 for d in differences if d > 0),
        "materials_higher": sum(1 for d in differences if d < 0),
        "equal": sum(1 for d in differences if d == 0),
        **wilcoxon_signed_rank(differences),
    }

    summary["by_topic"] = {}
    for topic in TOPICS:
        summary["by_topic"][topic] = {}
        for condition in ("learnlens", "materials"):
            gains = [p[condition]["gain"] for p in participants if p[condition]["topic"] == topic]
            summary["by_topic"][topic][condition] = {"n": len(gains), "gain_mean": mean_or_none(gains)}

    sus = [p["sus"] for p in participants if p["sus"] is not None]
    summary["sus"] = {"n": len(sus), "mean": mean_or_none(sus), "sd": sd_or_none(sus),
                      "min": min(sus) if sus else None, "max": max(sus) if sus else None}

    summary["likert"] = {}
    for item, label in LIKERT_ITEMS.items():
        values = [p["likert"][item] for p in participants if item in p["likert"]]
        summary["likert"][item] = {
            "label": label, "n": len(values), "mean": mean_or_none(values),
            "median": statistics.median(values) if values else None,
            "agree": sum(1 for v in values if v >= 4),
        }

    summary["preference"] = {option: sum(1 for p in participants if p["preference"] == option)
                             for option in PREFERENCES}

    summary["items"] = {}
    for topic in TOPICS:
        for form in ("form_1", "form_2"):
            for phase in ("pre", "post"):
                answered = [p["items"][topic][phase] for p in participants
                            if p["items"][topic][f"{phase}_form"] == form]
                if answered:
                    summary["items"].setdefault(f"{form}/{topic}", {})[phase] = {
                        "n": len(answered),
                        "proportion_correct": [sum(item[i] for item in answered) / len(answered)
                                               for i in range(ITEMS_PER_TOPIC)],
                    }
    return summary


def fmt(value: float | None, digits: int = 2, percent: bool = False) -> str:

    if value is None:
        return "—"
    return f"{value * 100:.0f}%" if percent else f"{value:.{digits}f}"


def sus_band(score: float | None) -> str:
    """Rough interpretation after Bangor, Kortum & Miller (2009); 68 is the usual average."""

    if score is None:
        return ""
    if score >= 80.3:
        return "excellent (top quartile)"
    if score >= 68:
        return "above average"
    if score >= 51:
        return "below average"
    return "poor"


def display_path(path: str) -> str:
    """Path relative to the repository, or just the file name if it is outside."""

    relative = os.path.relpath(os.path.abspath(path), os.path.dirname(HERE))
    return os.path.basename(path) if relative.startswith("..") else relative.replace(os.sep, "/")


def write_report(path: str, summary: dict[str, Any], participants: list[dict[str, Any]], data_path: str) -> None:

    s = summary
    paired = s["paired"]
    lines = [
        f"# LearnLens pilot study — results ({datetime.now().strftime('%Y-%m-%d')})",
        "",
        f"- Participants: **{s['n']}** (groups: "
        + ", ".join(f"{g} {n}" for g, n in s["groups"].items()) + ")",
        f"- Data: `{display_path(data_path)}`",
        "- Design: within-subject. Every participant studied one topic with LearnLens and the other "
        "with the materials only (10 minutes each); the topic studied with LearnLens and the order of "
        "the two test forms were counterbalanced over four groups.",
        "",
    ]
    if s["n"] < 8:
        lines += ["> **Exploratory only:** with fewer than 8 participants no difference can reach "
                  "conventional significance; read the numbers as a description of this group.", ""]

    lines += [
        "## Learning gain (test score out of 6 per topic)",
        "",
        "| Condition | Pre-test | Post-test | Gain (mean ± SD) | Normalized gain |",
        "|---|---|---|---|---|",
    ]
    for condition, label in (("learnlens", "Studied with LearnLens"), ("materials", "Studied with materials only")):
        c = s[condition]
        lines.append(f"| {label} | {fmt(c['pre_mean'])} | {fmt(c['post_mean'])} | "
                     f"{fmt(c['gain_mean'])} ± {fmt(c['gain_sd'])} | "
                     f"{fmt(c['normalized_gain_mean'])} (n = {c['normalized_gain_n']}) |")

    p_text = fmt(paired["p_value"], 3) if paired["p_value"] is not None else "not computed"
    lines += [
        "",
        f"**Paired comparison** (LearnLens gain − materials gain, per participant): mean "
        f"{fmt(paired['mean_difference'])}, median {fmt(paired['median_difference'])}. "
        f"LearnLens gain higher for {paired['learnlens_higher']}, materials higher for "
        f"{paired['materials_higher']}, equal for {paired['equal']}. "
        f"Exact Wilcoxon signed-rank test: p = {p_text} (n = {paired['n_nonzero']} non-zero differences); "
        f"rank-biserial r = {fmt(paired['rank_biserial'])}.",
        "",
        "Gain by topic (topics may differ in difficulty; counterbalancing spreads this over both conditions):",
        "",
        "| Topic | LearnLens: n, mean gain | Materials: n, mean gain |",
        "|---|---|---|",
    ]
    for topic, conditions in s["by_topic"].items():
        ll, mat = conditions["learnlens"], conditions["materials"]
        lines.append(f"| {TOPIC_NAMES[topic]} | {ll['n']}, {fmt(ll['gain_mean'])} | "
                     f"{mat['n']}, {fmt(mat['gain_mean'])} |")

    lines += ["", "## Usability and perception", ""]
    sus = s["sus"]
    lines.append(f"**SUS:** mean {fmt(sus['mean'], 1)} ± {fmt(sus['sd'], 1)} "
                 f"(range {fmt(sus['min'], 1)}–{fmt(sus['max'], 1)}, n = {sus['n']}) — "
                 f"{sus_band(sus['mean'])}. 68 is the usual average across systems.")
    lines += ["", "| Item | Mean | Median | Agree (4–5) |", "|---|---|---|---|"]
    for item in s["likert"].values():
        lines.append(f"| {item['label']} | {fmt(item['mean'])} | {fmt(item['median'], 1)} | "
                     f"{item['agree']} / {item['n']} |")
    pref = s["preference"]
    lines += ["", f"**Which study block helped more?** LearnLens {pref['learnlens']}, "
              f"materials only {pref['materials']}, no difference {pref['same']}."]

    lines += ["", "## Test items (proportion correct)", "",
              "Items that almost everyone answered correctly on the pre-test cannot show learning "
              "(ceiling); items nobody answered correctly afterwards may be unclear.", ""]
    for name, phases in s["items"].items():
        form, topic = name.split("/")
        for phase, data in phases.items():
            values = " · ".join(fmt(v, percent=True) for v in data["proportion_correct"])
            lines.append(f"- {form.replace('_', ' ').title()}, {TOPIC_NAMES[topic]}, {phase} "
                         f"(n = {data['n']}): {values}")

    lines += [
        "",
        "## Limitations",
        "",
        "- Small convenience sample; results describe this group and do not generalize.",
        "- Immediate post-test only: it measures short-term recall, not retention.",
        "- Participants knew which block used the AI tool (no blinding); novelty and expectation "
        "effects are possible.",
        "- 6 items per topic: a single item changes the score by about 17 percentage points.",
        "- The SUS translation is not the validated Turkish adaptation.",
    ]
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=os.path.join(HERE, "data", "responses.csv"))
    parser.add_argument("--key", default=os.path.join(HERE, "answer_key.json"))
    parser.add_argument("--out", default=os.path.join(HERE, "results"))
    args = parser.parse_args(argv)

    if not os.path.exists(args.data):
        print(f"No data at {args.data}. Copy responses_template.csv to that path and fill it in.",
              file=sys.stderr)
        return 1

    key = load_key(args.key)
    rows = load_rows(args.data)
    errors = validate(rows, key)
    if errors:
        print("The data has errors; nothing was analysed:", file=sys.stderr)
        for error in errors:
            print("  - " + error, file=sys.stderr)
        return 2
    if not rows:
        print("The data file has no participants yet.", file=sys.stderr)
        return 1

    participants = [score_participant(row, key) for row in rows]
    summary = summarize(participants)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "pilot_results.json"), "w", encoding="utf-8") as file:
        json.dump({"summary": summary, "participants": participants}, file, ensure_ascii=False, indent=2)
    report = os.path.join(args.out, "pilot_results.md")
    write_report(report, summary, participants, args.data)
    print(open(report, encoding="utf-8").read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
