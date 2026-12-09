"""Embed tender subjects (oggetto) once and cache the vectors by CIG.

The cache is a single .npz at TENDERS_EMB_PATH with two arrays:
  cigs     (N,)   str
  vectors  (N, D) float16, L2-normalized, so cosine similarity is a dot product

Re-running embeds only CIGs not yet in the cache, so an interrupted run resumes
from the last checkpoint. The cache stores the model name and refuses to mix
vectors from a different EMBED_MODEL.

Usage:
  python scripts/datasets/embed_tenders.py [--batch 64] [--checkpoint 2000]

Query from other code:
  cigs, vectors = load_index()          # vectors float32, normalized
  query = embed_texts(["rifacimento copertura scuola"])[0]
  top = np.argsort(-(vectors @ query))[:20]
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import EMBED_BASE_URL, EMBED_MODEL, EMBED_TIMEOUT_SECONDS, TENDERS_DB_PATH, TENDERS_EMB_PATH  # noqa: E402


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts with EMBED_MODEL via the Ollama /api/embed endpoint; return normalized float32 rows."""
    import ollama

    client = ollama.Client(host=EMBED_BASE_URL, timeout=EMBED_TIMEOUT_SECONDS)
    return normalize(np.array(client.embed(model=EMBED_MODEL, input=texts)["embeddings"]))


def load_index(path: Path = Path(TENDERS_EMB_PATH)) -> tuple[np.ndarray, np.ndarray]:
    """Return (cigs, normalized float32 vectors); empty arrays if the cache is missing."""
    if not Path(path).exists():
        return np.array([], dtype=str), np.zeros((0, 0), dtype=np.float32)
    with np.load(path) as data:
        model = str(data["model"]) if "model" in data else EMBED_MODEL
        if model != EMBED_MODEL:
            raise ValueError(f"{path} was built with {model}, EMBED_MODEL is {EMBED_MODEL}; delete it to rebuild")
        return data["cigs"], data["vectors"].astype(np.float32)


def save_index(path: Path, cigs: np.ndarray, vectors: np.ndarray) -> None:
    """Atomic write so an interrupted checkpoint never corrupts the cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, cigs=cigs, vectors=vectors.astype(np.float16), model=np.array(EMBED_MODEL))
    os.replace(tmp, path)


def build_index(rows: list[tuple[str, str]], path: Path, embed=embed_texts,
                batch: int = 64, checkpoint: int = 2000) -> int:
    """Embed (cig, text) rows missing from the cache at path. Return how many were embedded."""
    cigs, vectors = load_index(path)
    done = set(cigs.tolist())
    todo = [(c, t) for c, t in rows if c not in done]
    new_cigs: list[str] = []
    new_vecs: list[np.ndarray] = []
    start = time.time()
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        new_vecs.append(embed([t for _, t in chunk]))
        new_cigs += [c for c, _ in chunk]
        finished = i + len(chunk)
        if finished % checkpoint < batch or finished == len(todo):
            cigs = np.concatenate([cigs, np.array(new_cigs)])
            stacked = np.vstack(new_vecs)
            vectors = stacked if vectors.size == 0 else np.vstack([vectors, stacked])
            save_index(path, cigs, vectors)
            new_cigs, new_vecs = [], []
            rate = finished / max(time.time() - start, 1e-9)
            print(f"{finished}/{len(todo)} embedded ({rate:.0f}/s, eta {(len(todo) - finished) / rate:.0f}s)", flush=True)
    return len(todo)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Embed tender subjects into a cached .npz index.")
    parser.add_argument("--db", default=str(TENDERS_DB_PATH))
    parser.add_argument("--out", default=str(TENDERS_EMB_PATH))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--checkpoint", type=int, default=2000)
    args = parser.parse_args(argv)

    conn = sqlite3.connect(args.db)
    try:
        rows = [(c, (o or d or "").strip() or "-") for c, o, d in
                conn.execute("SELECT cig, oggetto, descrizione_cpv FROM tenders ORDER BY cig")]
    finally:
        conn.close()
    count = build_index(rows, Path(args.out), batch=args.batch, checkpoint=args.checkpoint)
    print(f"{count} new, {len(rows)} rows in db, written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
