"""Paragraph and sentence chunking, used to trim long tender notices before field extraction."""

from __future__ import annotations

import re

from config.config import CHUNK_OVERLAP, CHUNK_SIZE

PARAGRAPH_RE = re.compile(r"\n\s*\n")
SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+")


def _units(text: str, size: int):
    """Paragraphs up to size words; longer ones split into sentences, longer sentences into words."""
    for para in PARAGRAPH_RE.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para.split()) <= size:
            yield para
            continue
        for sentence in SENTENCE_RE.split(para):
            words = sentence.split()
            for i in range(0, len(words), size):
                yield " ".join(words[i : i + size])


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks of at most size words on paragraph, then sentence boundaries.

    Each chunk after the first starts with up to overlap words from the end of the
    previous one, never pushing the chunk over size.
    """
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for unit in _units(text, size):
        n = len(unit.split())
        if current and count + n > size:
            chunks.append("\n\n".join(current))
            keep = min(overlap, size - n)
            tail = chunks[-1].split()[-keep:] if keep > 0 else []
            current, count = ([" ".join(tail)], len(tail)) if tail else ([], 0)
        current.append(unit)
        count += n
    if current:
        chunks.append("\n\n".join(current))
    return chunks
