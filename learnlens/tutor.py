"""Grounded answers for images, video, slides and the unified tutor."""

import streamlit as st
from google.genai import types
from learnlens.config import GENERATION_MODEL
from learnlens.ingestion import collect_source_image_parts
from learnlens.llm import UNTRUSTED_CONTENT_RULE, client, wrap_untrusted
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

    prompt = f"""
You are LearnLens AI, a multimodal personalized learning assistant.

The user uploaded an image and asked a question.

Rules:
1. Answer based on the visual content of the uploaded image.
2. If the answer is uncertain, clearly say so.
3. Explain clearly and educationally.
4. Answer in the same language as the user's question.

USER QUESTION:
{question}
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=[image_part, prompt]
    )

    return response.text


def answer_video_question(video_ref, question):

    video_part = types.Part.from_uri(
        file_uri=video_ref["uri"],
        mime_type=video_ref["mime_type"]
    )

    prompt = f"""
You are LearnLens AI, a personalized multimodal
learning assistant.

Analyze the uploaded educational video and answer
the student's question.

RULES:

1. Base your answer on the video.
2. Do not invent information.
3. If possible, include relevant timestamps.
4. Explain the answer clearly like a tutor.
5. Answer in the same language as the student's question.
6. If the requested information is not present in the video,
   clearly say so.

STUDENT QUESTION:

{question}
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=[
            video_part,
            prompt
        ]
    )

    return response.text


def answer_slide_question(
    question,
    slide_chunks,
    slide_embeddings
):

    retrieved_slides = retrieve_chunks(
        question,
        slide_chunks,
        slide_embeddings,
        min(3, len(slide_chunks))
    )

    context_parts = []

    for number, slide in enumerate(
        retrieved_slides,
        start=1
    ):

        context_parts.append(
            f"""
SOURCE {number}

File: {slide['file']}
Slide: {slide['slide']}

{slide['text']}
"""
        )

    context = "\n".join(context_parts)

    prompt = f"""
You are LearnLens AI, a multimodal personalized
learning assistant.

Answer the student's question using ONLY the
retrieved PowerPoint slides.

RULES:

1. Use only the provided slide content and images.
2. Do not invent information.
3. Answer in the same language as the student's question.
4. Explain clearly like a tutor.
5. Cite relevant slides using:

   [File name, Slide X]

6. If the information cannot be found, say so.

{UNTRUSTED_CONTENT_RULE}

RETRIEVED SLIDES:

{wrap_untrusted("material", context)}

STUDENT QUESTION:

{question}
"""

    contents = [prompt]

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

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=contents
    )

    return response.text, retrieved_slides


def answer_unified_question(
    question,
    retrieved_sources,
    learner_profile=None,
    topic_performance=None
):
    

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

    context_parts = []

    for number, source in enumerate(
        retrieved_sources,
        start=1
    ):

        source_type = source[
            "source_type"
        ]

        context_parts.append(
            f"""
SOURCE {number}

Type: {source_type}
Citation: {source["citation"]}

Content:
{source["text"]}
"""
        )

    context = "\n".join(
        context_parts
    )

    # -------------------------------------------
    # PERSONALIZED TUTOR PROMPT
    # -------------------------------------------

    prompt = f"""
You are LearnLens AI, a personalized multimodal
learning tutor.

The student has uploaded learning materials such as
PDFs, lecture slides and videos.

A retrieval system selected the most relevant content
from the unified knowledge base.

LEARNER PROFILE:

Current level:
{learner_level}

Learning goal:
{learning_goal if learning_goal else "No specific goal provided"}

Preferred explanation style:
{explanation_style}

Topics currently needing more practice:
{weak_topics_text}

PERSONALIZATION INSTRUCTIONS:

1. Adapt the complexity of the explanation to the
   student's current level.

2. Follow this level instruction:
   {level_instruction}

3. Follow this explanation-style instruction:
   {style_instruction}

4. When relevant to the student's question, connect the
   explanation to the student's learning goal.

5. If the question relates to a weak topic, give slightly
   more explanatory support.

6. Personalization must NEVER cause you to add facts that
   are not supported by the retrieved learning material.

STRICT GROUNDING RULES:

1. Answer ONLY using the retrieved material.
2. Never invent course information.
3. If the material does not contain enough information,
   clearly say:
   "Bu bilgi yüklenen ders materyallerinde bulunamadı."
4. Write the whole answer in the language of the STUDENT
   QUESTION below (an English question gets an English
   answer), even if the retrieved material or the learning
   goal is in another language. Only the refusal sentence
   in rule 3 is always written exactly as given.
5. Explain concepts clearly like a tutor.
6. Every important claim must contain its source citation.
7. Preserve the exact citation supplied below.
8. PDF sources must cite page numbers.
9. Slides must cite slide numbers.
10. Videos must cite timestamps.
11. If several sources support the answer, combine them.

{UNTRUSTED_CONTENT_RULE}

RETRIEVED MATERIAL:

{wrap_untrusted("material", context)}

STUDENT QUESTION:

{question}

Answer in the language of the student question above.
"""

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

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=contents
    )

    return response.text
