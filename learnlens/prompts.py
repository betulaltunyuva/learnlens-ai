"""Building blocks shared by every LearnLens answer prompt.

The persona, grounding, citation, refusal, answer-language and safety rules
live here once, so a rule change applies to every prompt (PDF, slides,
video, image and the unified tutor) instead of drifting between copies.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping, Sequence

from learnlens.grounding import REFUSAL_MESSAGE
from learnlens.llm import UNTRUSTED_CONTENT_RULE, wrap_untrusted

TUTOR_PERSONA = (
    "You are LearnLens AI, a personalized multimodal learning tutor."
)

LANGUAGE_RULE = (
    "Write the whole answer in the language of the STUDENT QUESTION "
    "(an English question gets an English answer), even if the material "
    "or the learning goal is in another language. Only the refusal "
    "sentence is always written exactly as given."
)

REFUSAL_RULE = (
    "If the material does not contain enough information to answer, "
    f'reply exactly: "{REFUSAL_MESSAGE}"'
)

CITATIONS = {
    "pdf": "[File name, Page X]",
    "slides": "[File name, Slide X]",
    "video": "[File name, mm:ss - mm:ss]",
    "unified": (
        "the exact citation supplied with each source: page numbers for "
        "PDFs, slide numbers for slides, timestamps for videos"
    ),
}


def numbered(rules: Iterable[str]) -> str:

    return "\n".join(
        f"{number}. {rule}"
        for number, rule in enumerate(rules, start=1)
    )


def grounding_rules(citation_style: str, extra_rules: Iterable[str] = ()) -> str:
    """Rules for answers that must come only from retrieved material."""

    return numbered([
        "Answer ONLY using the retrieved material. Never add outside "
        "information or invent course content.",
        REFUSAL_RULE,
        LANGUAGE_RULE,
        "Explain concepts clearly like a tutor.",
        "Every important claim must carry its source citation, written "
        f"as {CITATIONS[citation_style]}. Never invent citations, pages, "
        "slides or timestamps.",
        *extra_rules,
    ])


def grounded_prompt(
    task: str,
    rules: str,
    material: str,
    question: str,
    preamble: str = "",
) -> str:
    """
    A complete grounded prompt: persona, task, optional preamble (e.g. the
    learner profile), rules, the untrusted material in <material> tags and
    the student question.
    """

    preamble = f"{preamble.strip()}\n\n" if preamble.strip() else ""

    return f"""{TUTOR_PERSONA}

{task}

{preamble}RULES:

{rules}

{UNTRUSTED_CONTENT_RULE}

RETRIEVED MATERIAL:

{wrap_untrusted("material", material)}

STUDENT QUESTION:

{question}

Answer in the language of the student question above.
"""


def format_sources(
    sources: Sequence[Mapping[str, Any]],
    header: Callable[[Mapping[str, Any]], str],
) -> str:
    """
    One block per retrieved source. header(source) returns the lines that
    identify it (file, page / slide, citation).
    """

    return "\n".join(
        f"SOURCE {number}\n{header(source)}\n\n{source['text']}\n"
        for number, source in enumerate(sources, start=1)
    )
