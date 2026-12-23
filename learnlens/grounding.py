"""Refusal detection and hidden-visual checks used across the app."""

from __future__ import annotations


from learnlens.text_utils import normalize_for_matching


REFUSAL_MESSAGE = (
    "Bu bilgi yüklenen ders materyallerinde bulunamadı."
)

# Compared after normalize_for_matching(): lowercase, Turkish
# letters folded to ASCII, punctuation / Markdown removed.
REFUSAL_MARKERS = [
    "yuklenen ders materyallerinde bulunamadi",
    "ders materyallerinde bulunamadi",
    "yuklenen materyallerde bulunamadi",
    "not found in the uploaded",
    "not available in the uploaded",
    "not covered in the uploaded",
    "not contained in the uploaded"
]

# Phrases that point at visual content the student cannot see
# in the assessment interface (checked after normalization).
HIDDEN_VISUAL_PHRASES = [
    "sekildeki",
    "sekle gore",
    "sekilde gosteril",
    "sekilde goruldugu",
    "grafikteki",
    "grafige gore",
    "grafikte gosteril",
    "grafikte goruldugu",
    "gorseldeki",
    "gorsele gore",
    "gorselde",
    "resimdeki",
    "resme gore",
    "slayttaki",
    "slayta gore",
    "slaytta",
    "the figure",
    "figure above",
    "figure below",
    "the chart",
    "the graph",
    "the diagram",
    "the image",
    "the picture",
    "the slide",
    "shown above",
    "shown below"
]


def references_hidden_visual(question_text: str) -> bool:

    normalized = normalize_for_matching(question_text)

    return any(
        phrase in normalized
        for phrase in HIDDEN_VISUAL_PHRASES
    )


def is_refusal_answer(answer: object) -> bool:

    text = normalize_for_matching(answer)

    return any(
        marker in text
        for marker in REFUSAL_MARKERS
    )
