"""Grounded answers for images, video, slides and the unified tutor."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
from learnlens.schemas import KnowledgeUnit, LearnerProfile, TopicStats, VideoFileRef

import numpy as np
import streamlit as st
from google.genai import types
from learnlens.config import GENERATION_MODEL, TOP_K
from learnlens.ingestion import collect_source_image_parts
from learnlens.llm import generate_content, response_text
from learnlens.prompts import (
    LANGUAGE_RULE,
    REFUSAL_RULE,
    TUTOR_PERSONA,
    format_sources,
    grounded_prompt,
    grounding_rules,
    numbered,
)
from learnlens.retrieval import retrieve_chunks


# ---------------------------------------------------
# IMAGE QA FUNCTION
# ---------------------------------------------------

def answer_image_question(uploaded_image, question):
    image_bytes = uploaded_image.getvalue()
    mime_type = uploaded_image.type

    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type
    )

    rules = numbered([
        "Answer based on the visual content of the uploaded image.",
        "If the answer is uncertain, clearly say so.",
        "Explain clearly and educationally.",
        LANGUAGE_RULE,
    ])

    prompt = f"""{TUTOR_PERSONA}

The student uploaded an image and asked a question about it.

RULES:

{rules}

STUDENT QUESTION:

{question}
"""

    response = generate_content(
        model=GENERATION_MODEL,
        contents=[image_part, prompt]
    )

    return response_text(response)


def answer_video_question(video_ref: VideoFileRef, question: str) -> str:

    video_part = types.Part.from_uri(
        file_uri=video_ref["uri"],
        mime_type=video_ref["mime_type"]
    )

    rules = numbered([
        "Base your answer only on the video. Never add outside "
        "information.",
        REFUSAL_RULE.replace("the material", "the video"),
        LANGUAGE_RULE,
        "Explain the answer clearly like a tutor.",
        "Include the relevant timestamps as [mm:ss - mm:ss].",
    ])

    prompt = f"""{TUTOR_PERSONA}

Analyze the uploaded educational video and answer the student's question.

RULES:

{rules}

STUDENT QUESTION:

{question}
"""

    response = generate_content(
        model=GENERATION_MODEL,
        contents=[
            video_part,
            prompt
        ]
    )

    return response_text(response)


def answer_pdf_question(
    question: str,
    pdf_chunks: Sequence[dict[str, Any]],
    pdf_embeddings: np.ndarray,
) -> tuple[str, list[dict[str, Any]]]:
    """Grounded answer from the uploaded PDFs; returns (text, chunks)."""

    retrieved_chunks = retrieve_chunks(
        question,
        pdf_chunks,
        pdf_embeddings,
        TOP_K
    )

    context = format_sources(
        retrieved_chunks,
        lambda chunk: f"File: {chunk['file']}\nPage: {chunk['page']}"
    )

    prompt = grounded_prompt(
        task=(
            "Answer the student's question using ONLY the sections of "
            "the uploaded PDFs that a semantic search retrieved "
            "(text and attached page figures)."
        ),
        rules=grounding_rules("pdf"),
        material=context,
        question=question
    )

    # Figures from the retrieved pages (max 2 per page, each page once).
    contents = [prompt]

    contents.extend(
        collect_source_image_parts(
            retrieved_chunks,
            source_types=("pdf",),
            max_per_source=2
        )
    )

    response = generate_content(
        model=GENERATION_MODEL,
        contents=contents
    )

    return response_text(response), retrieved_chunks


def answer_slide_question(
    question: str,
    slide_chunks: Sequence[dict[str, Any]],
    slide_embeddings: np.ndarray,
) -> tuple[str, list[dict[str, Any]]]:

    retrieved_slides = retrieve_chunks(
        question,
        slide_chunks,
        slide_embeddings,
        min(3, len(slide_chunks))
    )

    context = format_sources(
        retrieved_slides,
        lambda slide: f"File: {slide['file']}\nSlide: {slide['slide']}"
    )

    prompt = grounded_prompt(
        task=(
            "Answer the student's question using ONLY the retrieved "
            "PowerPoint slides (text and attached slide images)."
        ),
        rules=grounding_rules("slides"),
        material=context,
        question=question
    )

    contents: list[Any] = [prompt]

    # Add relevant images from retrieved slides.
    # Maximum 2 images per slide to keep requests manageable.
    for slide in retrieved_slides:

        for image_data in slide["images"][:2]:

            try:

                contents.append(
                    types.Part.from_bytes(
                        data=image_data["bytes"],
                        mime_type=image_data[
                            "mime_type"
                        ]
                    )
                )

            except Exception:
                pass

    response = generate_content(
        model=GENERATION_MODEL,
        contents=contents
    )

    return response_text(response), retrieved_slides


def answer_unified_question(
    question: str,
    retrieved_sources: Sequence[KnowledgeUnit],
    learner_profile: LearnerProfile | None = None,
    topic_performance: Mapping[str, TopicStats] | None = None,
) -> str:
    

    if learner_profile is None:
        learner_profile = {}

    if topic_performance is None:
        topic_performance = {}

    learner_level = learner_profile.get(
        "level",
        "Intermediate"
    )

    learning_goal = learner_profile.get(
        "goal",
        ""
    )

    explanation_style = learner_profile.get(
        "explanation_style",
        "Balanced"
    )

    # -------------------------------------------
    # FIND WEAK TOPICS
    # -------------------------------------------

    weak_topics = []

    for topic, stats in topic_performance.items():

        total = stats.get(
            "total",
            0
        )

        correct = stats.get(
            "correct",
            0
        )

        if total > 0:

            accuracy = correct / total

            if accuracy < 0.70:

                weak_topics.append(
                    (
                        topic,
                        accuracy
                    )
                )

    # EMA learner mastery below 0.50 also marks a weak topic
    # (covers diagnostic and tutor-conversation evidence).
    accuracy_weak_names = {
        item[0] for item in weak_topics
    }

    for topic, mastery in st.session_state.get(
        "learner_mastery",
        {}
    ).items():

        try:
            mastery = float(mastery)
        except (TypeError, ValueError):
            continue

        if (
            mastery < 0.50
            and topic not in accuracy_weak_names
        ):
            weak_topics.append((topic, mastery))

    weak_topics.sort(
        key=lambda item: item[1]
    )

    weak_topic_names = [
        item[0]
        for item in weak_topics[:3]
    ]

    if weak_topic_names:

        weak_topics_text = ", ".join(
            weak_topic_names
        )

    else:

        weak_topics_text = (
            "No weak topic has been identified yet."
        )

    # -------------------------------------------
    # LEVEL PERSONALIZATION
    # -------------------------------------------

    level_instructions = {
        "Beginner": (
            "Use simple language. Explain essential terms "
            "before using them. Break difficult ideas into "
            "small steps and avoid unnecessary complexity."
        ),
        "Intermediate": (
            "Use balanced academic language. Explain the "
            "main idea clearly and include relevant reasoning "
            "or examples when supported by the material."
        ),
        "Advanced": (
            "Use more technical and precise language. Focus "
            "on relationships, reasoning, comparisons, and "
            "deeper interpretation when supported by the "
            "learning material."
        )
    }

    style_instructions = {
        "Concise": (
            "Keep the answer compact and focused on the "
            "essential information."
        ),
        "Balanced": (
            "Give enough explanation to understand the "
            "concept without unnecessary detail."
        ),
        "Detailed": (
            "Provide a more detailed step-by-step explanation "
            "while remaining grounded in the source."
        )
    }

    level_instruction = level_instructions.get(
        learner_level,
        level_instructions["Intermediate"]
    )

    style_instruction = style_instructions.get(
        explanation_style,
        style_instructions["Balanced"]
    )

    # -------------------------------------------
    # BUILD SOURCE CONTEXT
    # -------------------------------------------

    context = format_sources(
        retrieved_sources,
        lambda source: (
            f"Type: {source['source_type']}\n"
            f"Citation: {source['citation']}"
        )
    )

    # -------------------------------------------
    # PERSONALIZED TUTOR PROMPT
    # -------------------------------------------

    learner_block = f"""
LEARNER PROFILE:

Current level: {learner_level}
Learning goal: {learning_goal if learning_goal else "No specific goal provided"}
Preferred explanation style: {explanation_style}
Topics currently needing more practice: {weak_topics_text}

PERSONALIZATION INSTRUCTIONS:

{numbered([
    "Adapt the complexity of the explanation to the student's current level.",
    f"Follow this level instruction: {level_instruction}",
    f"Follow this explanation-style instruction: {style_instruction}",
    "When relevant to the student's question, connect the explanation "
    "to the student's learning goal.",
    "If the question relates to a weak topic, give slightly more "
    "explanatory support.",
    "Personalization must NEVER cause you to add facts that are not "
    "supported by the retrieved learning material.",
])}
"""

    prompt = grounded_prompt(
        task=(
            "The student has uploaded learning materials such as PDFs, "
            "lecture slides and videos. A retrieval system selected the "
            "most relevant content from the unified knowledge base."
        ),
        preamble=learner_block,
        rules=grounding_rules(
            "unified",
            extra_rules=(
                "If several sources support the answer, combine them "
                "and cite each.",
            )
        ),
        material=context,
        question=question
    )

    contents = [
        prompt
    ]

    # Include images from relevant slides and PDF pages
    # (max 2 per slide/page, each page sent once).
    contents.extend(
        collect_source_image_parts(
            retrieved_sources,
            source_types=("slide", "pdf"),
            max_per_source=2
        )
    )

    response = generate_content(
        model=GENERATION_MODEL,
        contents=contents
    )

    return response_text(response)
