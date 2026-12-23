"""Knowledge tags (topic, subtopic, key concepts, prerequisites)."""

from __future__ import annotations

from typing import Any, Mapping

import hashlib
import json
import os
import streamlit as st
from google.genai import types
from learnlens.config import APP_DIR, GENERATION_MODEL
from learnlens.llm import clean_json_response, generate_content, response_text
from learnlens.text_utils import as_string_list, write_json_file


def source_topic_tag(source: object) -> str:
    """
    Topic metadata of a knowledge unit (knowledge tag or video
    segment topic), or "" if it has none.
    """

    if not isinstance(source, dict):
        return ""

    topic = " ".join(
        str(source.get("topic", "")).split()
    )

    if topic == "General":
        return ""

    return topic


# ---------------------------------------------------
# KNOWLEDGE UNIT TAGGING
# (topic / subtopic / key concepts / prerequisites)
# ---------------------------------------------------

KNOWLEDGE_TAGS_FILE = os.path.join(
    APP_DIR,
    "knowledge_tags.json"
)

KNOWLEDGE_TAG_BATCH_SIZE = 8


def knowledge_item_key(item: Mapping[str, Any]) -> str:
    """
    Cache key = hash of citation + text, so the same
    material re-uploaded later reuses its tags.
    """

    base = (
        str(item.get("citation", ""))
        + "\n"
        + str(item.get("text", ""))
    )

    return hashlib.sha256(
        base.encode("utf-8")
    ).hexdigest()


def load_knowledge_tags():

    if not os.path.exists(KNOWLEDGE_TAGS_FILE):

        try:
            write_json_file(KNOWLEDGE_TAGS_FILE, {})
        except Exception:
            pass

        return {}

    try:

        with open(
            KNOWLEDGE_TAGS_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if isinstance(data, dict):
            return data

    except Exception:
        pass

    return {}


def get_knowledge_tags_cache():

    if not isinstance(
        st.session_state.get("knowledge_tags_cache"),
        dict
    ):
        st.session_state.knowledge_tags_cache = (
            load_knowledge_tags()
        )

    return st.session_state.knowledge_tags_cache


def apply_knowledge_tags(items):
    """
    Adds topic / subtopic / key_concepts / prerequisites
    from the local cache. Existing values (e.g. video
    segment topics) are kept.
    """

    cache = get_knowledge_tags_cache()

    for item in items:

        tags = cache.get(knowledge_item_key(item))

        if isinstance(tags, dict):

            current_topic = str(
                item.get("topic", "")
            ).strip()

            if not current_topic or current_topic == "General":
                item["topic"] = tags.get("topic", "")

            item["subtopic"] = (
                item.get("subtopic")
                or tags.get("subtopic", "")
            )

            item["key_concepts"] = (
                item.get("key_concepts")
                or list(tags.get("key_concepts", []))
            )

            item["prerequisites"] = (
                item.get("prerequisites")
                or list(tags.get("prerequisites", []))
            )

            item["tagged"] = True

        else:

            item.setdefault("subtopic", "")
            item.setdefault("key_concepts", [])
            item.setdefault("prerequisites", [])
            item["tagged"] = False

    return items


def tag_knowledge_items(items, progress_callback=None):
    """
    Tags untagged knowledge units with Gemini in batches of
    KNOWLEDGE_TAG_BATCH_SIZE (one API call per batch, never
    one per chunk). Results are cached in knowledge_tags.json.
    A failed batch is skipped; RAG keeps working without tags.
    """

    cache = get_knowledge_tags_cache()

    pending = []
    pending_keys = set()

    for item in items:

        key = knowledge_item_key(item)

        if key in cache or key in pending_keys:
            continue

        pending_keys.add(key)
        pending.append((key, item))

    tagged_count = 0
    failed_count = 0

    for start in range(
        0,
        len(pending),
        KNOWLEDGE_TAG_BATCH_SIZE
    ):

        # Topic names already in use, so batches reuse the same
        # wording (canonical topics without extra calls).
        existing_topic_names = sorted({
            str(tags.get("topic", "")).strip()
            for tags in cache.values()
            if isinstance(tags, dict)
            and str(tags.get("topic", "")).strip()
        })[:40]

        batch = pending[
            start:start + KNOWLEDGE_TAG_BATCH_SIZE
        ]

        batch_payload = []

        for number, (key, item) in enumerate(
            batch,
            start=1
        ):

            batch_payload.append({
                "id": f"item_{number}",
                "citation": item.get("citation", ""),
                "existing_topic": (
                    item.get("topic", "")
                    if item.get("source_type") == "video"
                    else ""
                ),
                "text": str(item.get("text", ""))[:1500]
            })

        prompt = f"""
You are organizing course material into a knowledge
structure for an adaptive tutoring system.

For EACH knowledge unit below, return:
- topic: the main course topic (short)
- subtopic: the more specific subtopic (short)
- key_concepts: 2-5 key concepts explicitly covered
- prerequisites: 0-3 concepts a student should know first

RULES:
1. Base tags only on the unit's text. Do not invent content.
2. If "existing_topic" is given, use it as the topic.
3. Use the same language as the material.
4. Keep every value short (a few words).
5. Return one entry per id. Return ONLY valid JSON.
6. Topics are broad course sections. If one of these existing
   topic names fits, reuse it with exactly the same spelling:
   {json.dumps(existing_topic_names, ensure_ascii=False)}

Return exactly this structure:

{{
    "items": [
        {{
            "id": "item_1",
            "topic": "topic",
            "subtopic": "subtopic",
            "key_concepts": ["concept"],
            "prerequisites": ["prerequisite"]
        }}
    ]
}}

KNOWLEDGE UNITS:

{json.dumps(batch_payload, ensure_ascii=False)}
"""

        try:

            response = generate_content(
                model=GENERATION_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )

            data = json.loads(
                clean_json_response(response_text(response))
            )

            if isinstance(data, dict):
                tag_results = data.get("items", [])
            else:
                tag_results = data

            results_by_id = {
                str(entry.get("id")): entry
                for entry in tag_results
                if isinstance(entry, dict)
            }

            for number, (key, item) in enumerate(
                batch,
                start=1
            ):

                entry = results_by_id.get(
                    f"item_{number}"
                )

                if not entry:
                    failed_count += 1
                    continue

                cache[key] = {
                    "citation": item.get("citation", ""),
                    "topic": str(
                        entry.get("topic", "")
                    ).strip(),
                    "subtopic": str(
                        entry.get("subtopic", "")
                    ).strip(),
                    "key_concepts": as_string_list(
                        entry.get("key_concepts", []),
                        limit=5
                    ),
                    "prerequisites": as_string_list(
                        entry.get("prerequisites", []),
                        limit=3
                    )
                }

                tagged_count += 1

            write_json_file(KNOWLEDGE_TAGS_FILE, cache)

        except Exception:

            failed_count += len(batch)

        if progress_callback:

            progress_callback(
                min(
                    start + KNOWLEDGE_TAG_BATCH_SIZE,
                    len(pending)
                ),
                len(pending)
            )

    return tagged_count, failed_count, len(pending)


def auto_tag_knowledge_items(items):
    """
    Generates tags only for the given units that are not cached
    yet (e.g. the sources of one tutor answer or one assessment
    question: at most one batched Gemini call). Units that failed
    once in this session are not retried automatically, so a
    failure never causes repeated calls on later reruns.
    Never raises; RAG works without tags.
    """

    if not st.session_state.get(
        "auto_tagging_enabled",
        True
    ):
        return 0, 0

    try:

        cache = get_knowledge_tags_cache()

        failed_keys = st.session_state.setdefault(
            "knowledge_tag_failed_keys",
            []
        )

        missing_items = []
        missing_keys = set()

        for item in items:

            key = knowledge_item_key(item)

            if (
                key in cache
                or key in failed_keys
                or key in missing_keys
            ):
                continue

            missing_keys.add(key)
            missing_items.append(item)

        if not missing_items:
            apply_knowledge_tags(items)
            return 0, 0

        tagged_count, failed_count, _ = tag_knowledge_items(
            missing_items
        )

        for key in missing_keys:
            if key not in cache:
                failed_keys.append(key)

        apply_knowledge_tags(items)

        return tagged_count, failed_count

    except Exception:

        return 0, 0
