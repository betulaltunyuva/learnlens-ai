"""Turn the citations in a model answer into links to source previews.

Answers cite sources as [file.pdf, Page 3], [deck.pptx, Slide 7],
[lecture.mp4, 01:11 - 01:47], or several at once, e.g.
[deck.pptx, Slide 2, Slide 5; notes.pdf, Page 2]. link_citations() finds
them, gives every distinct source a number and an anchor, and rewrites each
citation as Markdown links to those anchors, so a click scrolls to the
preview card of that page, slide or video moment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from learnlens.ingestion import parse_timestamp

PDF_EXTENSIONS = (".pdf",)
SLIDE_EXTENSIONS = (".pptx", ".ppt")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mpeg", ".mpg", ".webm", ".wmv")

# A bracketed group that is not already a Markdown link text.
CITATION_GROUP = re.compile(r"\[([^\[\]\n]{3,400})\](?!\()")
FILE_PART = re.compile(r"^\s*([^,;\[\]]+?\.[A-Za-z0-9]{2,5})\s*,\s*(.+?)\s*$")
PAGE = re.compile(r"^(?:pages?|p\.)\s*(\d+)$", re.IGNORECASE)
SLIDE = re.compile(r"^(?:slides?)\s*(\d+)$", re.IGNORECASE)
TIME_RANGE = re.compile(r"^(\d{1,2}(?::\d{2}){1,2})\s*[-–—]\s*(\d{1,2}(?::\d{2}){1,2})$")


@dataclass(frozen=True)
class SourceRef:
    file: str
    kind: str              # "pdf" | "slide" | "video"
    number: int | None = None
    start: str | None = None
    end: str | None = None

    @property
    def location(self) -> str:
        if self.kind == "pdf":
            return f"Page {self.number}"
        if self.kind == "slide":
            return f"Slide {self.number}"
        return f"{self.start} - {self.end}"

    @property
    def label(self) -> str:
        return f"{self.file}, {self.location}"

    @property
    def start_seconds(self) -> float:
        return parse_timestamp(self.start) or 0.0


def _kind_of(file_name: str) -> str | None:

    lower = file_name.lower()

    if lower.endswith(PDF_EXTENSIONS):
        return "pdf"
    if lower.endswith(SLIDE_EXTENSIONS):
        return "slide"
    if lower.endswith(VIDEO_EXTENSIONS):
        return "video"
    return None


def _location(file_name: str, kind: str, text: str) -> SourceRef | None:

    text = text.strip()

    if kind == "pdf" and (match := PAGE.match(text)):
        return SourceRef(file_name, "pdf", number=int(match.group(1)))

    if kind == "slide" and (match := SLIDE.match(text)):
        return SourceRef(file_name, "slide", number=int(match.group(1)))

    if kind == "video" and (match := TIME_RANGE.match(text)):
        if parse_timestamp(match.group(1)) is None or parse_timestamp(match.group(2)) is None:
            return None
        return SourceRef(file_name, "video", start=match.group(1), end=match.group(2))

    return None


def parse_citation_group(text: str) -> list[SourceRef]:
    """
    The sources in one bracketed citation, or [] if it is not a citation
    (e.g. "[1]" or a bracket in a formula). Locations without a file name
    ("Slide 5") belong to the file named before them.
    """

    refs: list[SourceRef] = []

    for part in text.split(";"):

        match = FILE_PART.match(part)

        if not match:
            return []

        file_name = match.group(1).strip()
        kind = _kind_of(file_name)

        if kind is None:
            return []

        for location in match.group(2).split(","):

            ref = _location(file_name, kind, location)

            if ref is None:
                return []

            refs.append(ref)

    return refs


def anchor_id(prefix: str, number: int) -> str:

    return f"ll-{prefix}-source-{number}"


def link_citations(answer: str, anchor_prefix: str) -> tuple[str, list[SourceRef]]:
    """
    Rewrites every citation in answer as Markdown links to source anchors.
    Returns the new text and the distinct sources in order of first
    appearance (source n has the anchor anchor_id(anchor_prefix, n)).
    """

    sources: list[SourceRef] = []

    def number_of(ref: SourceRef) -> int:

        if ref not in sources:
            sources.append(ref)

        return sources.index(ref) + 1

    def replace(match: re.Match[str]) -> str:

        refs = parse_citation_group(match.group(1))

        if not refs:
            return match.group(0)

        links = []

        for index, ref in enumerate(refs):
            # Repeat the file name only when it changes within the group.
            same_file = index > 0 and refs[index - 1].file == ref.file
            text = ref.location if same_file else ref.label
            links.append(f"[{text}](#{anchor_id(anchor_prefix, number_of(ref))})")

        return "[" + "; ".join(links) + "]"

    return CITATION_GROUP.sub(replace, answer), sources
