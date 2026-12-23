import types

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import learnlens.config as config
import learnlens.ingestion as ingestion
import learnlens.retrieval as retrieval
from learnlens.ingestion import format_timestamp, parse_timestamp, validate_video_segments, video_duration_seconds


@pytest.mark.parametrize("text, seconds", [("00:00", 0), ("1:05", 65), ("01:02:03", 3723), ("00:15.5", 15.5)])
def test_parse_timestamp(text, seconds):
    assert parse_timestamp(text) == seconds


@pytest.mark.parametrize("bad", ["", "Unknown", "12", "1:2:3:4", "00:75", "-1:00", None])
def test_parse_timestamp_rejects_garbage(bad):
    assert parse_timestamp(bad) is None


def test_format_timestamp():
    assert format_timestamp(65.4) == "01:05"
    assert format_timestamp(0) == "00:00"


def test_video_duration_from_gemini_metadata():
    assert video_duration_seconds(types.SimpleNamespace(video_metadata={"videoDuration": "108s"})) == 108
    assert video_duration_seconds(types.SimpleNamespace(video_metadata=None)) is None


def seg(start, end, text="t"):
    return {"start": start, "end": end, "text": text, "topic": "x"}


def test_invalid_segments_are_dropped_clamped_and_sorted():
    chunks = [
        seg("01:10", "01:50", "late"),      # end past the 108 s video -> clamped
        seg("00:00", "00:15", "intro"),
        seg("00:40", "00:30", "reversed"),  # end <= start -> dropped
        seg("02:30", "02:40", "after"),     # starts after the video -> dropped
        seg("?", "00:10", "garbage"),       # unreadable -> dropped
    ]
    valid = validate_video_segments(chunks, duration_seconds=108)
    assert [c["text"] for c in valid] == ["intro", "late"]
    assert valid[1]["end"] == "01:48"
    assert all(set(c) == {"start", "end", "text", "topic"} for c in valid)


def test_without_duration_only_ordering_rules_apply():
    valid = validate_video_segments([seg("05:00", "05:10")], duration_seconds=None)
    assert valid[0]["start"] == "05:00"


DELETED = []


def release_script():
    import streamlit as st

    import learnlens.ingestion as ingestion

    st.session_state.video_file_ref = {"name": "files/abc"}
    st.session_state.video_signature = "sig"
    ingestion.release_video_file()
    st.write(f"ref kept={'video_file_ref' in st.session_state}")


def test_release_video_file_deletes_the_upload(monkeypatch):
    DELETED.clear()
    monkeypatch.setattr(ingestion, "delete_gemini_file", DELETED.append)
    at = AppTest.from_function(release_script).run()
    assert not at.exception
    assert at.markdown[0].value == "ref kept=False"
    assert DELETED == ["files/abc"]


def test_delete_gemini_file_is_best_effort(monkeypatch):
    calls = []

    def delete(name):
        calls.append(name)
        raise RuntimeError("already gone")

    monkeypatch.setattr(ingestion, "client", types.SimpleNamespace(files=types.SimpleNamespace(delete=delete)))
    ingestion.delete_gemini_file("files/x")  # must not raise
    ingestion.delete_gemini_file("")         # nothing to delete
    assert calls == ["files/x"]


def test_embeddings_are_cached_on_disk(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "APP_DIR", str(tmp_path))
    requested = []

    def fake_embed(model, contents, config=None):
        requested.append(len(contents))
        values = [[float(len(c.parts[0].text))] * config.output_dimensionality for c in contents]
        return types.SimpleNamespace(embeddings=[types.SimpleNamespace(values=v) for v in values])

    monkeypatch.setattr(retrieval, "embed_content", fake_embed)
    chunks = [{"text": "a"}, {"text": "bb"}, {"text": "ccc"}]

    first = retrieval.create_embeddings(chunks)
    second = retrieval.create_embeddings(chunks + [{"text": "dddd"}])

    assert requested == [3, 1], "second run embeds only the new text"
    assert first.shape == (3, config.EMBEDDING_DIMENSION)
    np.testing.assert_array_equal(second[:3], first)
    assert second[3][0] == 4.0


def test_sample_pdf_is_chunked_per_page():
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = open(os.path.join(root, "sample_materials", "kmeans_notes.pdf"), "rb").read()
    chunks = ingestion.extract_pdf_chunks([("kmeans_notes.pdf", data)])[0]
    assert sorted({c["page"] for c in chunks}) == [1, 2]
    assert any("elbow" in c["text"].lower() for c in chunks if c["page"] == 2)
