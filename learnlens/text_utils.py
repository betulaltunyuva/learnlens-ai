"""Small text, hashing and JSON-file helpers."""

import hashlib
import json
import os
import re
import unicodedata


# ---------------------------------------------------
# PDF RAG FUNCTIONS
# ---------------------------------------------------

def split_text(text, chunk_size=1200, overlap=200):
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()

        if piece:
            chunks.append(piece)

        if end == len(text):
            break

        start = end - overlap

    return chunks


def create_file_signature(files):
    hasher = hashlib.sha256()

    for file_name, file_bytes in files:
        hasher.update(file_name.encode("utf-8"))
        hasher.update(file_bytes)

    return hasher.hexdigest()


def normalize_question_text(text):

    return " ".join(
        text.lower().strip().split()
    )


def normalize_for_matching(text):
    """
    Deterministic normalization for phrase matching:
    Turkish dotless/dotted i, diacritics, case, Markdown,
    punctuation and whitespace differences are ignored.
    """

    text = str(text or "")

    text = text.replace("İ", "i").replace("I", "i")
    text = text.replace("ı", "i")

    text = unicodedata.normalize("NFKD", text)

    text = "".join(
        character for character in text
        if not unicodedata.combining(character)
    )

    text = text.casefold()

    text = re.sub(r"[^\w\s]", " ", text)
    text = text.replace("_", " ")

    return " ".join(text.split())


def normalize_topic_key(topic):

    return " ".join(
        unicodedata.normalize(
            "NFC",
            str(topic or "")
        ).split()
    ).casefold()


def write_json_file(path, data):

    temporary_file = path + ".tmp"

    with open(
        temporary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )

    os.replace(temporary_file, path)


def normalize_citation_text(text):

    text = unicodedata.normalize(
        "NFC",
        str(text or "")
    ).casefold()

    text = text.replace("[", " ").replace("]", " ")
    text = re.sub(r"\s*,\s*", ", ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def as_string_list(value, limit=6):

    if isinstance(value, str):
        value = value.split(",")

    if not isinstance(value, list):
        return []

    cleaned = []

    for entry in value:

        entry = str(entry).strip()

        if entry and entry not in cleaned:
            cleaned.append(entry)

    return cleaned[:limit]
