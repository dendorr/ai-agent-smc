"""Tests for scripts/documents/chunking.py."""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from documents.chunking import chunk_text  # noqa: E402


def test_empty_input():
    assert chunk_text("") == []
    assert chunk_text(" \n\n  ") == []


def test_paragraphs_kept_together():
    paras = ["uno due tre quattro.", "cinque sei sette otto.", "nove dieci undici dodici."]
    chunks = chunk_text("\n\n".join(paras), size=9, overlap=0)
    assert chunks == ["uno due tre quattro.\n\ncinque sei sette otto.", "nove dieci undici dodici."]


def test_long_paragraph_split_at_sentence_boundary():
    para = "Prima frase di cinque parole. Seconda frase di cinque parole. Terza frase di cinque parole."
    chunks = chunk_text(para, size=10, overlap=0)
    assert chunks == ["Prima frase di cinque parole.\n\nSeconda frase di cinque parole.",
                      "Terza frase di cinque parole."]
    assert all(c.rstrip().endswith(".") for c in chunks)


def test_overlap_and_size_cap():
    text = " ".join(f"Frase numero {i} qui." for i in range(40))
    chunks = chunk_text(text, size=20, overlap=4)
    assert len(chunks) > 1
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.split()[:4] == prev.split()[-4:]
    assert all(len(c.split()) <= 20 for c in chunks)
