import os

import pytest
from streamlit.testing.v1 import AppTest

from learnlens.citations import SourceRef, anchor_id, link_citations, parse_citation_group
from learnlens.ui.source_preview import pdf_page_png

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("text, labels", [
    ("deck.pptx, Slide 7", ["deck.pptx, Slide 7"]),
    ("notes.pdf, Page 3", ["notes.pdf, Page 3"]),
    ("lecture.mp4, 01:11 - 01:47", ["lecture.mp4, 01:11 - 01:47"]),
    ("lecture.mp4, 00:15 – 00:44", ["lecture.mp4, 00:15 - 00:44"]),
    ("deck.pptx, Slide 2, Slide 5", ["deck.pptx, Slide 2", "deck.pptx, Slide 5"]),
    ("deck.pptx, Slide 8; notes.pdf, Page 2", ["deck.pptx, Slide 8", "notes.pdf, Page 2"]),
    ("Clustering_Lecture.pptx, Slides 3", ["Clustering_Lecture.pptx, Slide 3"]),
])
def test_citation_groups_are_parsed(text, labels):
    assert [ref.label for ref in parse_citation_group(text)] == labels


@pytest.mark.parametrize("text", ["1", "a, b", "see above", "deck.pptx", "deck.pptx, Page 3",
                                  "notes.pdf, Slide 2", "lecture.mp4, soon", "data.csv, Page 1",
                                  "lecture.mp4, 01:75 - 02:00"])
def test_non_citations_are_left_alone(text):
    assert parse_citation_group(text) == []


def test_link_citations_numbers_distinct_sources_in_order():
    answer = ("SSE [deck.pptx, Slide 7; notes.pdf, Page 1]. Dendrograms [deck.pptx, Slide 2, Slide 5] "
              "and [lecture.mp4, 01:11 - 01:47]. Again [deck.pptx, Slide 7]. Not cited: [1], $[a, b]$.")
    linked, sources = link_citations(answer, "tutor")
    assert [s.label for s in sources] == [
        "deck.pptx, Slide 7", "notes.pdf, Page 1", "deck.pptx, Slide 2", "deck.pptx, Slide 5",
        "lecture.mp4, 01:11 - 01:47"]
    assert "[[deck.pptx, Slide 7](#ll-tutor-source-1); [notes.pdf, Page 1](#ll-tutor-source-2)]" in linked
    # same file repeated inside one citation shows only the location
    assert "[[deck.pptx, Slide 2](#ll-tutor-source-3); [Slide 5](#ll-tutor-source-4)]" in linked
    assert "Again [[deck.pptx, Slide 7](#ll-tutor-source-1)]" in linked
    assert linked.endswith("Not cited: [1], $[a, b]$.")


def test_existing_markdown_links_are_not_rewritten():
    text = "See [deck.pptx, Slide 7](#somewhere)."
    assert link_citations(text, "x") == (text, [])


def test_video_start_seconds_and_anchor():
    ref = SourceRef("lecture.mp4", "video", start="01:11", end="01:47")
    assert ref.start_seconds == 71
    assert anchor_id("pdf", 3) == "ll-pdf-source-3"


def test_pdf_page_preview_renders_png():
    data = open(os.path.join(ROOT, "sample_materials", "kmeans_notes.pdf"), "rb").read()
    png = pdf_page_png(data, 2)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert pdf_page_png(data, 3) is None and pdf_page_png(data, 0) is None


def cards_script():
    """Runs inside AppTest with a fake uploaded PDF and an indexed slide."""
    import os
    import types

    import streamlit as st

    from learnlens.citations import link_citations
    from learnlens.ui.source_preview import render_source_cards

    root = os.environ["LL_TEST_ROOT"]
    data = open(os.path.join(root, "sample_materials", "kmeans_notes.pdf"), "rb").read()
    st.session_state["pdf_uploader"] = [types.SimpleNamespace(name="kmeans_notes.pdf", getvalue=lambda: data)]
    st.session_state["slide_chunks"] = [{"file": "deck.pptx", "slide": 6, "text": "Linkage methods\nSingle linkage", "images": []}]
    _, sources = link_citations(
        "A [kmeans_notes.pdf, Page 2] B [deck.pptx, Slide 6] C [lecture.mp4, 00:15 - 00:44]", "t")
    render_source_cards(sources, "t")


def test_source_cards_render_each_kind(monkeypatch):
    monkeypatch.setenv("LL_TEST_ROOT", ROOT)
    at = AppTest.from_function(cards_script).run()
    assert not at.exception, [e.value for e in at.exception]
    texts = " ".join(m.value for m in at.markdown)
    assert "1. kmeans_notes.pdf, Page 2" in texts and "2. deck.pptx, Slide 6" in texts
    assert "Linkage methods  \nSingle linkage" in texts, "slide line breaks are kept"
    assert any("Video preview is available while the video is uploaded" in c.value for c in at.caption)
