"""Smoke tests for scripts/datasets/embed_tenders.py with a fake embedder (no Ollama)."""

import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from datasets import embed_tenders as emb  # noqa: E402


def fake_embed(calls):
    def embed(texts):
        calls.append(list(texts))
        return emb.normalize(np.array([[len(t), 1.0] for t in texts]))
    return embed


def test_build_index_is_resumable(tmp_path):
    path = tmp_path / "emb.npz"
    rows = [(f"C{i}", "x" * (i + 1)) for i in range(5)]
    calls = []
    assert emb.build_index(rows[:3], path, embed=fake_embed(calls), batch=2, checkpoint=2) == 3
    assert emb.build_index(rows, path, embed=fake_embed(calls), batch=2, checkpoint=2) == 2
    assert calls[-1] == ["xxxx", "xxxxx"]  # only the missing rows were embedded

    cigs, vectors = emb.load_index(path)
    assert cigs.tolist() == [f"C{i}" for i in range(5)]
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)
    assert emb.build_index(rows, path, embed=fake_embed(calls)) == 0


def test_load_index_missing(tmp_path):
    cigs, vectors = emb.load_index(tmp_path / "none.npz")
    assert len(cigs) == 0 and vectors.size == 0
