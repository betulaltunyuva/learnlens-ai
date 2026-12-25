"""Typed shapes of the dictionaries that flow through LearnLens.

They are plain dicts at runtime (JSON-friendly, stored in session state and
JSON files); these TypedDicts document the keys and let mypy check callers.
"""

from __future__ import annotations

from typing import Any, TypedDict


class ImageData(TypedDict):
    bytes: bytes
    mime_type: str


class KnowledgeUnit(TypedDict, total=False):
    """A retrievable piece of material: a PDF chunk, a slide or a video segment."""

    text: str
    citation: str          # e.g. "[deck.pptx, Slide 7]"
    source_type: str       # "pdf" | "slide" | "video"
    file: str
    page: int
    slide: int
    start: str             # video segments: "mm:ss"
    end: str
    topic: str             # knowledge tags
    subtopic: str
    key_concepts: list[str]
    prerequisites: list[str]
    images: list[ImageData]
    score: float           # set by retrieval: cosine similarity
    keyword_score: float   # set by retrieval: BM25 (0 = no shared term)


class VideoFileRef(TypedDict, total=False):
    name: str              # Gemini Files API name, e.g. "files/abc"
    uri: str
    mime_type: str
    duration_seconds: float | None


class LearnerProfile(TypedDict, total=False):
    level: str             # Beginner | Intermediate | Advanced
    goal: str
    explanation_style: str # Concise | Balanced | Detailed
    diagnostic_completed: bool
    diagnostic_score: int
    diagnostic_total: int
    diagnostic_level: str


class TopicStats(TypedDict):
    correct: int
    total: int


class QuizQuestion(TypedDict, total=False):
    question: str
    question_type: str     # MCQ | Short Answer | Numerical
    options: list[str]
    correct_index: int
    correct_answer: str
    explanation: str
    topic: str
    generated_topic: str
    citation: str
    difficulty: str


class TestCase(TypedDict):
    id: str
    question: str
    reference_answer: str
    expected_source: str
    should_refuse: bool


BenchmarkResult = dict[str, Any]
