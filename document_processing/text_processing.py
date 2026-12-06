"""Text cleaning, sentence splitting and chunking."""
from __future__ import annotations

import re
import unicodedata

from core.models import Chunk, Document

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ABBREV = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Co|Corp|St|Jr|Sr|No|Pvt|vs|e\.g|i\.e)\.")
_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“'(\[])|\n\s*\n")


def clean_text(text: str) -> str:
    """Normalise extracted text.

    * Unicode NFKC (fixes ligatures such as "ﬁ"), control characters removed
    * words split by a line-end hyphen are re-joined ("exam-\\nple" -> "example")
    * wrapped lines are joined; paragraph breaks (blank lines) are kept
    * runs of spaces/tabs and 3+ blank lines are collapsed
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"(?<![.!?:;\n])\n(?=[a-z])", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` character spans of the sentences in ``text``."""
    # Hide the dot of abbreviations ("Dr.") so it is not treated as a sentence end.
    protected = _ABBREV.sub(lambda m: m.group(0)[:-1] + "\u2024", text)
    spans: list[tuple[int, int]] = []
    start = 0
    for match in list(_BOUNDARY.finditer(protected)) + [None]:
        end = len(text) if match is None else match.start()
        s, e = start, end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
        if match is not None:
            start = match.end()
    return spans


def split_sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in split_sentence_spans(text)]


def _split_long(unit: str, size: int) -> list[str]:
    """Split an over-long paragraph on sentences, then on words if necessary."""
    pieces: list[str] = []
    for sentence in split_sentences(unit) or [unit]:
        if len(sentence) <= size:
            pieces.append(sentence)
            continue
        current = ""
        for word in sentence.split():
            if current and len(current) + 1 + len(word) > size:
                pieces.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
        if current:
            pieces.append(current)
    return pieces


def chunk_text(text: str, chunk_size: int) -> list[str]:
    """Greedily pack paragraphs/sentences into chunks of at most ``chunk_size`` chars."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        units.extend(_split_long(paragraph, chunk_size) if len(paragraph) > chunk_size else [paragraph])
    chunks: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + 2 + len(unit) > chunk_size:
            chunks.append(current)
            current = unit
        else:
            current = f"{current}\n\n{unit}" if current else unit
    if current:
        chunks.append(current)
    return chunks


def chunk_document(document: Document, chunk_size: int = 3000) -> list[Chunk]:
    """Split a document into chunks that remember their document and page."""
    chunks: list[Chunk] = []
    for page in document.pages:
        for index, piece in enumerate(chunk_text(page.text, chunk_size), start=1):
            page_no = page.number if document.paginated else None
            label = f"p{page.number}" if document.paginated else "p1"
            chunks.append(Chunk(
                chunk_id=f"{document.name}::{label}::c{index}",
                document=document.name,
                page=page_no,
                text=piece,
            ))
    return chunks
