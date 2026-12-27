"""PDF, PowerPoint and video ingestion into knowledge units."""

from __future__ import annotations

from typing import Any, Iterable, Sequence
from learnlens.schemas import VideoFileRef

import hashlib
import json
import logging
import os
import re
import pymupdf as fitz
import streamlit as st
import tempfile
import time
from google.genai import types
from io import BytesIO
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from learnlens import config
from learnlens.config import CHUNK_OVERLAP, CHUNK_SIZE, GENERATION_MODEL
from learnlens.llm import charge_call_budget, clean_json_response, client, generate_content, response_text
from learnlens.text_utils import split_text

logger = logging.getLogger(__name__)


PDF_MAX_IMAGES_PER_PAGE = 2
PDF_MIN_IMAGE_SIDE = 80

GEMINI_IMAGE_MIME_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp"
}


def extract_pdf_page_images(document, page):
    """
    Extracts up to PDF_MAX_IMAGES_PER_PAGE embedded figures
    from one PDF page. Very small images (icons, logos,
    decorations) are skipped.
    """

    images = []

    try:
        page_image_list = page.get_images(full=True)
    except Exception:
        return images

    for image_info in page_image_list:

        if len(images) >= PDF_MAX_IMAGES_PER_PAGE:
            break

        xref = image_info[0]

        try:
            extracted = document.extract_image(xref)
        except Exception:
            continue

        if not extracted:
            continue

        width = extracted.get("width", 0)
        height = extracted.get("height", 0)

        if (
            width < PDF_MIN_IMAGE_SIDE
            or height < PDF_MIN_IMAGE_SIDE
        ):
            continue

        extension = str(
            extracted.get("ext", "")
        ).lower()

        mime_type = GEMINI_IMAGE_MIME_TYPES.get(
            extension
        )

        image_bytes = extracted.get("image")

        if mime_type is None:

            # Convert formats Gemini does not accept
            # (e.g. JPX, JBIG2) to PNG.
            try:
                pixmap = fitz.Pixmap(document, xref)

                if pixmap.n - pixmap.alpha >= 4:
                    pixmap = fitz.Pixmap(
                        fitz.csRGB,
                        pixmap
                    )

                image_bytes = pixmap.tobytes("png")
                mime_type = "image/png"

            except Exception:
                continue

        if not image_bytes:
            continue

        images.append({
            "bytes": image_bytes,
            "mime_type": mime_type,
            "width": width,
            "height": height
        })

    return images


def collect_source_image_parts(
    sources,
    source_types=("pdf", "slide"),
    max_per_source=2
):
    """
    Builds Gemini image parts for retrieved sources.
    Each PDF page / slide contributes at most
    max_per_source images, and the same page is never
    sent twice (several chunks can share one page).
    """

    parts = []
    seen_pages = set()

    for source in sources:

        source_type = source.get(
            "source_type",
            "pdf"
        )

        if source_type not in source_types:
            continue

        page_key = (
            source.get("file", ""),
            source_type,
            source.get("page", source.get("slide", ""))
        )

        if page_key in seen_pages:
            continue

        seen_pages.add(page_key)

        page_images = source.get(
            "images",
            []
        )[:max_per_source]

        if not page_images:
            continue

        if source_type == "slide":
            label = (
                f"[{source.get('file', '')}, "
                f"Slide {source.get('slide', source.get('page', ''))}]"
            )
        else:
            label = (
                f"[{source.get('file', '')}, "
                f"Page {source.get('page', '')}]"
            )

        label_added = False

        for image_data in page_images:

            try:

                image_part = types.Part.from_bytes(
                    data=image_data["bytes"],
                    mime_type=image_data["mime_type"]
                )

                if not label_added:
                    parts.append(
                        f"Image(s) from {label}:"
                    )
                    label_added = True

                parts.append(image_part)

            except Exception:
                pass

    return parts


def extract_pdf_chunks(files: Iterable[tuple[str, bytes]]):
    chunks = []
    full_text_parts = []
    file_infos = []

    for file_name, file_bytes in files:
        document = fitz.open(
            stream=file_bytes,
            filetype="pdf"
        )

        file_infos.append({
            "name": file_name,
            "pages": len(document)
        })

        for page_number in range(document.page_count):
            page = document.load_page(page_number)
            page_text = page.get_text("text").strip()

            page_images = extract_pdf_page_images(
                document,
                page
            )

            if not page_text:

                if not page_images:
                    continue

                # Figure-only page: keep it retrievable so
                # its images can still reach Gemini.
                page_text = (
                    f"Page {page_number + 1} contains "
                    "visual content (figure/image) with "
                    "little or no extractable text."
                )

            full_text_parts.append(
                f"\n===== {file_name} / Page {page_number + 1} =====\n"
                + page_text
            )

            page_chunks = split_text(
                page_text,
                CHUNK_SIZE,
                CHUNK_OVERLAP
            )

            for chunk_number, chunk_text in enumerate(page_chunks):
                chunks.append({
                    "text": chunk_text,
                    "file": file_name,
                    "page": page_number + 1,
                    "chunk": chunk_number + 1,
                    "images": page_images
                })

    return chunks, "\n".join(full_text_parts), file_infos

# ---------------------------------------------------
# VIDEO FUNCTIONS
# ---------------------------------------------------

def parse_timestamp(value: object) -> float | None:
    """'mm:ss' or 'hh:mm:ss' (seconds may have decimals) -> seconds."""

    parts = str(value or "").strip().split(":")

    if not 2 <= len(parts) <= 3:
        return None

    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return None

    if any(number < 0 for number in numbers) or numbers[-1] >= 60:
        return None

    seconds = 0.0

    for number in numbers:
        seconds = seconds * 60 + number

    return seconds


def format_timestamp(seconds: float) -> str:

    seconds = int(round(seconds))

    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def video_duration_seconds(video_file: object) -> float | None:
    """Duration reported by the Gemini Files API ('108s'), if any."""

    metadata = getattr(video_file, "video_metadata", None) or {}
    match = re.fullmatch(
        r"\s*([\d.]+)\s*s\s*",
        str(metadata.get("videoDuration", ""))
    )

    return float(match.group(1)) if match else None


def validate_video_segments(
    chunks: Sequence[dict[str, Any]],
    duration_seconds: float | None = None,
) -> list[dict[str, Any]]:
    """
    Model-written timestamps are checked before they become citations:
    segments with unreadable times, end <= start, or a start after the
    end of the video are dropped; an end past the video is clamped.
    Kept segments are sorted and written as mm:ss.
    """

    tolerance = 1.0
    valid = []

    for chunk in chunks:

        start = parse_timestamp(chunk.get("start"))
        end = parse_timestamp(chunk.get("end"))

        if start is None or end is None or end <= start:
            continue

        if duration_seconds is not None:

            if start >= duration_seconds:
                continue

            if end > duration_seconds + tolerance:
                end = duration_seconds

        valid.append({
            **chunk,
            "start": format_timestamp(start),
            "end": format_timestamp(end),
            "_start_seconds": start
        })

    if len(valid) < len(chunks):
        logger.warning(
            "Dropped %d of %d video segments with invalid timestamps",
            len(chunks) - len(valid),
            len(chunks)
        )

    valid.sort(key=lambda chunk: chunk["_start_seconds"])

    for chunk in valid:
        del chunk["_start_seconds"]

    return valid


def delete_gemini_file(name: str | None) -> None:
    """Best-effort removal of an uploaded file (they also expire after 48 h)."""

    if not name or client is None:
        return

    try:
        client.files.delete(name=name)
        logger.info("Deleted Gemini file %s", name)

    except Exception as error:
        logger.warning(
            "Could not delete Gemini file %s: %s",
            name,
            type(error).__name__
        )


def release_video_file() -> None:
    """Forget this session's uploaded video and delete it from Gemini."""

    file_ref = st.session_state.pop("video_file_ref", None)
    st.session_state.pop("video_signature", None)

    if file_ref:
        delete_gemini_file(file_ref.get("name"))


VIDEO_UPLOAD_CALL_WEIGHT = 3


def upload_video_to_gemini(uploaded_video):
    """
    Uploads a video to Gemini Files API.
    Reuses the same uploaded video during the session.
    """

    video_bytes = uploaded_video.getvalue()

    signature = video_signature(video_bytes)

    if (
        st.session_state.get("video_signature") == signature
        and "video_file_ref" in st.session_state
    ):
        return st.session_state.video_file_ref

    # A different video replaces the old upload.
    release_video_file()

    # Upload + processing costs more quota than a single request.
    charge_call_budget(VIDEO_UPLOAD_CALL_WEIGHT)

    suffix = os.path.splitext(
        uploaded_video.name
    )[1]

    if not suffix:
        suffix = ".mp4"

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(video_bytes)
            temp_path = temp_file.name

        video_file = client.files.upload(
            file=temp_path
        )

        # Wait until Gemini finishes processing
        # (bounded, so a stuck upload cannot hang the app).
        processing_deadline = time.time() + 600

        while True:

            state = getattr(
                video_file.state,
                "name",
                str(video_file.state)
            )

            if state == "ACTIVE":
                break

            if state == "FAILED":
                raise RuntimeError(
                    "Gemini could not process the video."
                )

            if time.time() > processing_deadline:
                raise RuntimeError(
                    "Gemini video processing timed out "
                    "(10 minutes). Try a shorter video."
                )

            time.sleep(2)

            video_file = client.files.get(
                name=video_file.name
            )

        file_ref = {
            "name": video_file.name,
            "uri": video_file.uri,
            "mime_type": video_file.mime_type,
            "duration_seconds": video_duration_seconds(video_file)
        }

        st.session_state.video_signature = signature
        st.session_state.video_file_ref = file_ref

        return file_ref

    finally:

        if (
            temp_path
            and os.path.exists(temp_path)
        ):
            os.remove(temp_path)

# ---------------------------------------------------
# VIDEO SEGMENT CACHE
# ---------------------------------------------------
# Segmenting a video is a Gemini call (plus an upload) whose result varies
# from run to run. Segments are therefore cached on disk, keyed by the
# video's content, the model and the prompt version: re-uploading the same
# video costs no API call and always gives the same knowledge units (which
# also makes evaluation runs comparable). Only someone with the identical
# file can hit an entry.

VIDEO_SEGMENT_PROMPT_VERSION = 1
SEGMENT_FIELDS = ("text", "start", "end", "topic")


def video_signature(video_bytes: bytes) -> str:

    return hashlib.sha256(video_bytes).hexdigest()


def video_segment_cache_path(signature: str) -> str:

    key = hashlib.sha256(
        f"{GENERATION_MODEL}|v{VIDEO_SEGMENT_PROMPT_VERSION}|{signature}".encode("utf-8")
    ).hexdigest()

    return os.path.join(config.APP_DIR, "data", "video_segments", key + ".json")


def load_cached_video_segments(signature: str, video_name: str) -> list[dict[str, Any]] | None:
    """Cached segments of this video (under its current file name), or None."""

    try:
        with open(video_segment_cache_path(signature), encoding="utf-8") as file:
            stored = json.load(file)
    except (OSError, ValueError):
        return None

    segments = stored.get("segments") if isinstance(stored, dict) else None

    if not isinstance(segments, list) or not segments:
        return None

    chunks = []
    for segment in segments:
        if not isinstance(segment, dict) or not str(segment.get("text", "")).strip():
            return None
        chunk = {field: segment.get(field, "") for field in SEGMENT_FIELDS}
        chunk.update(file=video_name, source_type="video")
        chunks.append(chunk)

    return chunks


def save_cached_video_segments(signature: str, chunks: Sequence[dict[str, Any]]) -> None:
    """Atomic write; a failing cache never breaks an upload."""

    path = video_segment_cache_path(signature)

    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        temporary = path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(
                {
                    "model": GENERATION_MODEL,
                    "prompt_version": VIDEO_SEGMENT_PROMPT_VERSION,
                    "segments": [{field: chunk.get(field, "") for field in SEGMENT_FIELDS} for chunk in chunks],
                },
                file,
                ensure_ascii=False,
                indent=2
            )
        os.replace(temporary, path)

    except OSError as error:
        logger.warning("Video segment cache write failed: %s", error)


def create_video_knowledge_chunks(
    video_ref: VideoFileRef,
    video_name: str,
) -> list[dict[str, Any]]:
    """
    Converts an uploaded video into timestamped
    knowledge-base chunks.
    """

    video_part = types.Part.from_uri(
        file_uri=video_ref["uri"],
        mime_type=video_ref["mime_type"]
    )

    prompt = """
You are preparing an educational video for a
multimodal learning knowledge base.

Analyze the entire video and divide it into meaningful
educational segments.

For every segment provide:
- start timestamp
- end timestamp
- main topic
- concise but informative description of what is taught

IMPORTANT:
- Preserve important definitions, explanations and examples.
- Do not invent information.
- Use timestamps from the video.
- Return ONLY valid JSON.
- Do not use Markdown.

Return exactly this structure:

{
  "segments": [
    {
      "start": "00:00",
      "end": "00:20",
      "topic": "Topic name",
      "text": "Educational content explained in this segment"
    }
  ]
}
"""

    response = generate_content(
        model=GENERATION_MODEL,
        contents=[
            video_part,
            prompt
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )

    cleaned = clean_json_response(
        response_text(response)
    )

    data = json.loads(cleaned)

    segments = data.get(
        "segments",
        []
    )

    chunks = []

    for segment in segments:

        # Empty segments cannot be embedded or cited.
        if (
            not isinstance(segment, dict)
            or not str(segment.get("text", "")).strip()
        ):
            continue

        chunks.append({
            "text": segment.get(
                "text",
                ""
            ),
            "file": video_name,
            "source_type": "video",
            "start": segment.get(
                "start",
                "Unknown"
            ),
            "end": segment.get(
                "end",
                "Unknown"
            ),
            "topic": segment.get(
                "topic",
                "General"
            )
        })

    return validate_video_segments(
        chunks,
        video_ref.get("duration_seconds")
    )


# ---------------------------------------------------
# POWERPOINT / SLIDE FUNCTIONS
# ---------------------------------------------------

def extract_pptx_slides(file_name: str, file_bytes: bytes) -> list[dict[str, Any]]:
    """
    Extracts text and embedded images from PowerPoint slides.
    """

    presentation = Presentation(
        BytesIO(file_bytes)
    )

    slides = []

    for slide_number, slide in enumerate(
        presentation.slides,
        start=1
    ):

        texts = []
        images = []

        for shape in slide.shapes:

            # Extract text
            if hasattr(shape, "text"):

                shape_text = shape.text.strip()

                if shape_text:
                    texts.append(shape_text)

                        # Extract table content
            if getattr(shape, "has_table", False):

                table_rows = []

                for row in shape.table.rows:

                    row_values = [
                        cell.text.strip()
                        for cell in row.cells
                    ]

                    table_rows.append(
                        " | ".join(row_values)
                    )

                table_text = "\n".join(
                    table_rows
                ).strip()

                if table_text:
                    texts.append(
                        table_text
                    )

            # Extract embedded pictures
            if (
                shape.shape_type
                == MSO_SHAPE_TYPE.PICTURE
            ):

                try:

                    image = shape.image

                    images.append({
                        "bytes": image.blob,
                        "mime_type": image.content_type
                    })

                except Exception:
                    pass

        slide_text = "\n".join(texts).strip()

        if not slide_text:

            slide_text = (
                f"Slide {slide_number} contains "
                "visual content with little or no "
                "extractable text."
            )

        slides.append({
            "text": slide_text,
            "file": file_name,
            "page": slide_number,
            "slide": slide_number,
            "images": images
        })

    return slides
