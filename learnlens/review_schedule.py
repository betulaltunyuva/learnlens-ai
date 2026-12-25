"""Spaced repetition: when should each topic be reviewed again?

Every assessment or diagnostic answer is a review of its topic. Topics move
through Leitner boxes: a correct answer moves the topic one box up, a wrong
answer back to box 0. Each box has a review interval that roughly doubles
(10 minutes, 1, 3, 7, 16, 35 days).

The intervals follow a forgetting curve. The chance of still remembering a
topic t days after its last review is estimated as

    recall(t) = exp(-t / stability),   stability = interval / ln(1 / 0.9)

so recall falls to 90 % exactly when the interval has passed: a topic is
due for review just before it is likely to be forgotten. The estimate is a
scheduling heuristic, not a measured memory model of this learner.

The schedule is a plain dict, stored with the learner state:
    {topic: {"box": int, "last_review": ISO time, "due": ISO time,
             "reviews": int, "lapses": int}}
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping

from learnlens.knowledge_tags import source_topic_tag
from learnlens.text_utils import normalize_topic_key

# Review interval of each box, in days (box 0: relearn in 10 minutes).
BOX_INTERVALS_DAYS = (10 / (24 * 60), 1, 3, 7, 16, 35)
TARGET_RECALL = 0.90
MAX_BOX = len(BOX_INTERVALS_DAYS) - 1


def utc_now() -> datetime:

    return datetime.now(timezone.utc)


def parse_time(value: object) -> datetime | None:

    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def interval_days(box: int) -> float:

    return BOX_INTERVALS_DAYS[max(0, min(MAX_BOX, box))]


def stability_days(box: int) -> float:
    """Stability of the forgetting curve for a box (recall 90 % after its interval)."""

    return interval_days(box) / math.log(1 / TARGET_RECALL)


def estimated_recall(entry: Mapping[str, Any], now: datetime | None = None) -> float:

    last_review = parse_time(entry.get("last_review"))
    if last_review is None:
        return 0.0
    elapsed = max(0.0, ((now or utc_now()) - last_review).total_seconds() / 86400)
    return math.exp(-elapsed / stability_days(int(entry.get("box", 0))))


def record_review(
    schedule: dict[str, dict[str, Any]],
    topic: str,
    is_correct: bool,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Updates (and returns) the topic's entry after one answer."""

    now = now or utc_now()
    entry = schedule.get(topic) or {"box": 0, "reviews": 0, "lapses": 0}
    box = int(entry.get("box", 0))

    if is_correct:
        box = min(MAX_BOX, box + 1)
    else:
        box = 0
        entry["lapses"] = int(entry.get("lapses", 0)) + 1

    entry["box"] = box
    entry["reviews"] = int(entry.get("reviews", 0)) + 1
    entry["last_review"] = now.isoformat(timespec="seconds")
    entry["due"] = (now + timedelta(days=interval_days(box))).isoformat(timespec="seconds")
    schedule[topic] = entry
    return entry


def clean_schedule(value: object) -> dict[str, dict[str, Any]]:
    """Drops malformed entries so a hand-edited state file cannot crash the app."""

    if not isinstance(value, dict):
        return {}

    cleaned = {}
    for topic, entry in value.items():
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("box"), int)
            and not isinstance(entry.get("box"), bool)
            and parse_time(entry.get("due")) is not None
            and parse_time(entry.get("last_review")) is not None
        ):
            cleaned[str(topic)] = {
                "box": max(0, min(MAX_BOX, entry["box"])),
                "last_review": entry["last_review"],
                "due": entry["due"],
                "reviews": int(entry.get("reviews", 1) or 1),
                "lapses": int(entry.get("lapses", 0) or 0),
            }
    return cleaned


def review_rows(
    schedule: Mapping[str, Mapping[str, Any]],
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """
    One row per scheduled topic, most urgent first: due topics by lowest
    estimated recall, then upcoming topics by due time.
    """

    now = now or utc_now()
    rows = []

    for topic, entry in schedule.items():
        due = parse_time(entry.get("due"))
        if due is None:
            continue
        rows.append({
            "topic": topic,
            "box": int(entry.get("box", 0)),
            "due": due,
            "is_due": due <= now,
            "recall": estimated_recall(entry, now),
            "reviews": int(entry.get("reviews", 0)),
            "lapses": int(entry.get("lapses", 0)),
        })

    rows.sort(key=lambda row: (not row["is_due"], row["recall"] if row["is_due"] else 0.0, row["due"]))
    return rows


def due_topics(schedule: Mapping[str, Mapping[str, Any]], now: datetime | None = None) -> list[str]:

    return [row["topic"] for row in review_rows(schedule, now) if row["is_due"]]


def format_relative(moment: datetime, now: datetime | None = None) -> str:
    """'now', 'in 3 days', '2 hours ago' ..."""

    seconds = (moment - (now or utc_now())).total_seconds()
    future = seconds > 0
    seconds = abs(seconds)

    if seconds < 60:
        return "now"
    for unit, size in (("day", 86400), ("hour", 3600), ("minute", 60)):
        if seconds >= size:
            count = int(seconds // size)
            text = f"{count} {unit}{'s' if count != 1 else ''}"
            return f"in {text}" if future else f"{text} ago"
    return "now"


def due_topics_in_material(
    schedule: Mapping[str, Mapping[str, Any]],
    items: Iterable[Mapping[str, Any]],
    now: datetime | None = None,
) -> list[str]:
    """
    Due topics that the uploaded material covers (by knowledge tag), so a
    review question is never asked about a course that is not loaded. If no
    unit is tagged yet, every due topic counts.
    """

    covered = {normalize_topic_key(source_topic_tag(item)) for item in items} - {""}
    due = due_topics(schedule, now)
    if not covered:
        return due
    return [topic for topic in due if normalize_topic_key(topic) in covered]
