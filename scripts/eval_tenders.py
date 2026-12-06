"""Temporal hold-out evaluation of simple ribasso baselines on the tenders table.

Train on some years, test on later ones, and compare three baselines that
predict the award discount (ribasso, percentage points):
  global   median of all train rows
  group    median by CPV prefix x regione, backing off to coarser CPV and
           finally to CPV only when a group has fewer than MIN_GROUP rows
  knn      median of the K train tenders with the same CPV-3 prefix (and the
           same tipo_procedura when enough exist) closest in log(importo_base)
  sem-knn  median of the K train tenders most similar by cosine on the oggetto
           embedding (cache built by scripts/datasets/embed_tenders.py)
  hybrid   top-POOL semantic neighbours re-weighted by same CPV-3, regione,
           tipo_procedura and log(importo) distance; weighted median of the
           top-k by weight

sem-knn and hybrid hyperparameters are tuned on a validation split carved from
the train years (all but the last train year -> last train year), then applied
once to the test years with the full train set. Semantic methods are skipped
when the embedding cache is missing.

Usage:
  python scripts/eval_tenders.py [--train 2023,2024] [--test 2025] [--db PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import MEMORY_PATH, TENDERS_DB_PATH, TENDERS_EMB_PATH  # noqa: E402

MIN_GROUP = 10
K = 20
CPV_LEVELS = (5, 3, 2)
# Upper bounds in euro; 5.38M is the EU works threshold.
POOL = 200
SEM_K_GRID = (5, 10, 20, 50, 100)
HYBRID_GRID = {
    "k": (10, 20, 50, 200),
    "w_cpv": (0.0, 1.0, 3.0),
    "w_reg": (0.0, 1.0, 3.0),
    "w_proc": (0.0, 1.0, 3.0),
    "w_imp": (0.0, 1.0, 2.0),
    "beta": (0.0, 20.0),
}
BANDS = [("<150k", 150_000), ("150k-1M", 1_000_000), ("1M-5.38M", 5_382_000), (">5.38M", math.inf)]


def load_rows(db_path: Path, years: list[int]) -> list[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        marks = ",".join("?" * len(years))
        return [dict(r) for r in conn.execute(
            "SELECT cig, anno, cpv, regione, tipo_procedura, importo_base, ribasso FROM tenders "
            f"WHERE anno IN ({marks}) AND ribasso IS NOT NULL AND importo_base > 0",
            years,
        )]
    finally:
        conn.close()


def cpv_digits(cpv: str | None) -> str:
    return "".join(ch for ch in (cpv or "") if ch.isdigit())


def band_of(importo: float) -> str:
    return next(name for name, upper in BANDS if importo < upper)


def predict_global(train: list[dict], test: list[dict]) -> list[float]:
    value = float(np.median([r["ribasso"] for r in train]))
    return [value] * len(test)


def predict_group(train: list[dict], test: list[dict], min_group: int = MIN_GROUP) -> list[float]:
    """Backoff order: cpv5 x reg, cpv3 x reg, cpv2 x reg, cpv5, cpv3, cpv2, global."""
    groups: dict[tuple, list[float]] = defaultdict(list)
    for r in train:
        digits = cpv_digits(r["cpv"])
        for level in CPV_LEVELS:
            groups[(digits[:level],)].append(r["ribasso"])
            if r["regione"]:
                groups[(digits[:level], r["regione"])].append(r["ribasso"])
    medians = {key: float(np.median(v)) for key, v in groups.items() if len(v) >= min_group}
    fallback = predict_global(train, [None])[0]

    predictions = []
    for r in test:
        digits = cpv_digits(r["cpv"])
        keys = [(digits[:level], r["regione"]) for level in CPV_LEVELS if r["regione"]]
        keys += [(digits[:level],) for level in CPV_LEVELS]
        predictions.append(next((medians[k] for k in keys if k in medians), fallback))
    return predictions


def _nearest_median(logs: np.ndarray, values: np.ndarray, x: float, k: int) -> float:
    """Median of the k values whose (sorted) logs are closest to x."""
    pos = int(np.searchsorted(logs, x))
    lo, hi = max(0, pos - k), min(len(logs), pos + k)
    window = np.abs(logs[lo:hi] - x)
    nearest = np.argsort(window, kind="stable")[:k]
    return float(np.median(values[lo:hi][nearest]))


def predict_knn(train: list[dict], test: list[dict], k: int = K) -> list[float]:
    """kNN on log(importo_base) within CPV-3 (+ tipo_procedura when it has >= k rows)."""
    pools: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    for r in train:
        cpv3 = cpv_digits(r["cpv"])[:3]
        point = (math.log(r["importo_base"]), r["ribasso"])
        pools[(cpv3, r["tipo_procedura"])].append(point)
        pools[(cpv3,)].append(point)
        pools[()].append(point)
    sorted_pools = {}
    for key, points in pools.items():
        points.sort()
        sorted_pools[key] = (np.array([p[0] for p in points]), np.array([p[1] for p in points]))

    predictions = []
    for r in test:
        cpv3 = cpv_digits(r["cpv"])[:3]
        for key in ((cpv3, r["tipo_procedura"]), (cpv3,), ()):
            pool = sorted_pools.get(key)
            if pool is not None and len(pool[0]) >= k:
                break
        else:
            pool = sorted_pools[()]  # fewer than k train rows in total
        predictions.append(_nearest_median(pool[0], pool[1], math.log(r["importo_base"]), k))
    return predictions


def align_vectors(rows: list[dict], cigs: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Return the embedding row of every tender, in rows order; fail if any is missing."""
    position = {c: i for i, c in enumerate(cigs.tolist())}
    missing = [r["cig"] for r in rows if r["cig"] not in position]
    if missing:
        raise ValueError(f"{len(missing)} tenders lack embeddings (e.g. {missing[:3]}); run embed_tenders.py")
    return vectors[[position[r["cig"]] for r in rows]]


def semantic_pool(train_vecs: np.ndarray, test_vecs: np.ndarray, size: int = POOL,
                  chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Top-size train neighbours of each test row by cosine (vectors are normalized).

    Returns (indices, similarities), both (n_test, size), sorted by decreasing similarity.
    """
    size = min(size, len(train_vecs))
    idx_parts, sim_parts = [], []
    for start in range(0, len(test_vecs), chunk):
        sims = test_vecs[start:start + chunk] @ train_vecs.T
        top = np.argpartition(-sims, size - 1, axis=1)[:, :size]
        top_sims = np.take_along_axis(sims, top, axis=1)
        order = np.argsort(-top_sims, axis=1, kind="stable")
        idx_parts.append(np.take_along_axis(top, order, axis=1))
        sim_parts.append(np.take_along_axis(top_sims, order, axis=1))
    return np.vstack(idx_parts), np.vstack(sim_parts)


def predict_sem_knn(train: list[dict], pool_idx: np.ndarray, k: int) -> list[float]:
    values = np.array([r["ribasso"] for r in train])
    return np.median(values[pool_idx[:, :k]], axis=1).tolist()


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    """Row-wise weighted quantile (lower value on ties)."""
    order = np.argsort(values, axis=1, kind="stable")
    v = np.take_along_axis(values, order, axis=1)
    cw = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
    pos = (cw < q * cw[:, -1:]).sum(axis=1)
    return v[np.arange(len(v)), pos]


def weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return weighted_quantile(values, weights, 0.5)


def hybrid_features(train: list[dict], test: list[dict], pool_idx: np.ndarray, pool_sims: np.ndarray) -> dict:
    """Per (test row, pool neighbour) match features, each (n_test, pool)."""
    def column(rows, fn):
        return np.array([fn(r) for r in rows])
    cpv3 = lambda r: cpv_digits(r["cpv"])[:3]  # noqa: E731
    reg = lambda r: r["regione"] or ""  # noqa: E731
    proc = lambda r: r["tipo_procedura"] or ""  # noqa: E731
    logimp = lambda r: math.log(r["importo_base"])  # noqa: E731
    feats = {"sims": pool_sims, "values": column(train, lambda r: r["ribasso"])[pool_idx]}
    for name, fn in (("same_cpv", cpv3), ("same_reg", reg), ("same_proc", proc)):
        feats[name] = (column(train, fn)[pool_idx] == column(test, fn)[:, None]).astype(float)
    feats["same_reg"] *= (column(test, reg) != "")[:, None]
    feats["dlog"] = np.abs(column(train, logimp)[pool_idx] - column(test, logimp)[:, None])
    return feats


def hybrid_select(feats: dict, params: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weight each pool neighbour and keep the top-k by weight.

    Returns (keep, values, weights), each (n_test, k): keep indexes the pool
    columns, sorted by decreasing weight. Shared by eval and tenders_agent.
    """
    weights = (np.exp(params["beta"] * (feats["sims"] - 1))
               * (1 + params["w_cpv"] * feats["same_cpv"])
               * (1 + params["w_reg"] * feats["same_reg"])
               * (1 + params["w_proc"] * feats["same_proc"])
               * np.exp(-params["w_imp"] * feats["dlog"]))
    k = min(params["k"], weights.shape[1])
    keep = np.argsort(-weights, axis=1, kind="stable")[:, :k]
    return keep, np.take_along_axis(feats["values"], keep, axis=1), np.take_along_axis(weights, keep, axis=1)


def predict_hybrid(feats: dict, params: dict) -> list[float]:
    """Weighted median of the top-k neighbours chosen by hybrid_select."""
    _, values, weights = hybrid_select(feats, params)
    return weighted_median(values, weights).tolist()


def _mae(actual: list[float], predicted: list[float]) -> float:
    return float(np.mean(np.abs(np.array(actual) - np.array(predicted))))


def tune_semantic(fit: list[dict], val: list[dict], fit_vecs: np.ndarray, val_vecs: np.ndarray,
                  sem_k_grid=SEM_K_GRID, hybrid_grid=HYBRID_GRID) -> dict:
    """Grid search on the validation split only. Return best params and validation MAE."""
    actual = [r["ribasso"] for r in val]
    pool_idx, pool_sims = semantic_pool(fit_vecs, val_vecs)
    sem = min(((_mae(actual, predict_sem_knn(fit, pool_idx, k)), k) for k in sem_k_grid))
    feats = hybrid_features(fit, val, pool_idx, pool_sims)
    best = None
    for combo in itertools.product(*hybrid_grid.values()):
        params = dict(zip(hybrid_grid.keys(), combo))
        score = _mae(actual, predict_hybrid(feats, params))
        if best is None or score < best[0]:
            best = (score, params)
    return {"sem_knn": {"k": sem[1], "val_mae": round(sem[0], 3)},
            "hybrid": {"params": best[1], "val_mae": round(best[0], 3)}}


def metrics(actual: list[float], predicted: list[float]) -> dict:
    if not actual:
        return {"n": 0}
    errors = np.abs(np.array(actual) - np.array(predicted))
    return {
        "n": int(errors.size),
        "mae": round(float(errors.mean()), 3),
        "median_ae": round(float(np.median(errors)), 3),
        "within_3": round(float((errors <= 3).mean()), 3),
        "within_5": round(float((errors <= 5).mean()), 3),
    }


def evaluate(train: list[dict], test: list[dict], train_vecs: np.ndarray | None = None,
             test_vecs: np.ndarray | None = None, tuned: dict | None = None) -> dict:
    """Score every baseline on test; semantic methods need vectors and tuned params."""
    if not train or not test:
        raise ValueError(f"empty split: {len(train)} train rows, {len(test)} test rows")
    actual = [r["ribasso"] for r in test]
    bands = [band_of(r["importo_base"]) for r in test]
    predictions = {name: predict(train, test) for name, predict in
                   (("global", predict_global), ("group", predict_group), ("knn", predict_knn))}
    if tuned is not None:
        pool_idx, pool_sims = semantic_pool(train_vecs, test_vecs)
        predictions["sem-knn"] = predict_sem_knn(train, pool_idx, tuned["sem_knn"]["k"])
        predictions["hybrid"] = predict_hybrid(hybrid_features(train, test, pool_idx, pool_sims),
                                               tuned["hybrid"]["params"])
    results = {}
    for name, predicted in predictions.items():
        per_band = {}
        for band, _ in BANDS:
            idx = [i for i, b in enumerate(bands) if b == band]
            m = metrics([actual[i] for i in idx], [predicted[i] for i in idx])
            per_band[band] = {"n": m["n"], "mae": m.get("mae")}
        results[name] = {"overall": metrics(actual, predicted), "bands": per_band}
    return results


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def format_table(results: dict) -> str:
    lines = [f"{'method':<9}{'n':>7}{'MAE':>8}{'MedAE':>8}{'<=3':>7}{'<=5':>7}  "
             + "  ".join(f"MAE{b}" for b, _ in BANDS)]
    for name, res in results.items():
        o = res["overall"]
        band_cells = "  ".join(f"{_fmt(res['bands'][b]['mae']):>{len(b) + 3}}" for b, _ in BANDS)
        lines.append(f"{name:<9}{o['n']:>7}{o['mae']:>8.2f}{o['median_ae']:>8.2f}"
                     f"{o['within_3']:>7.1%}{o['within_5']:>7.1%}  {band_cells}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Temporal hold-out eval of ribasso baselines.")
    parser.add_argument("--train", default="2023,2024")
    parser.add_argument("--test", default="2025")
    parser.add_argument("--db", default=str(TENDERS_DB_PATH))
    parser.add_argument("--out", default=str(Path(MEMORY_PATH) / "eval_tenders.json"))
    parser.add_argument("--emb", default=str(TENDERS_EMB_PATH))
    args = parser.parse_args(argv)

    train_years = [int(y) for y in args.train.split(",") if y.strip()]
    test_years = [int(y) for y in args.test.split(",") if y.strip()]
    train = load_rows(Path(args.db), train_years)
    test = load_rows(Path(args.db), test_years)

    tuned = train_vecs = test_vecs = None
    if Path(args.emb).exists() and len(train_years) > 1:
        from datasets.embed_tenders import load_index

        cigs, vectors = load_index(Path(args.emb))
        train_vecs, test_vecs = align_vectors(train, cigs, vectors), align_vectors(test, cigs, vectors)
        # Validation: earlier train years -> last train year. Test rows never seen here.
        is_val = np.array([r["anno"] == train_years[-1] for r in train])
        fit = [r for r, v in zip(train, is_val) if not v]
        val = [r for r, v in zip(train, is_val) if v]
        tuned = tune_semantic(fit, val, train_vecs[~is_val], train_vecs[is_val])
        print(f"validation {train_years[:-1]} -> {train_years[-1]}: {len(fit)} fit, {len(val)} val rows; tuned {tuned}")
    else:
        print(f"semantic methods skipped (cache {args.emb} missing or a single train year)")
    results = evaluate(train, test, train_vecs, test_vecs, tuned)

    band_counts = {b: results["global"]["bands"][b]["n"] for b, _ in BANDS}
    print(f"train {train_years}: {len(train)} rows | test {test_years}: {len(test)} rows | bands {band_counts}")
    print(format_table(results))
    report = {"train_years": train_years, "test_years": test_years,
              "n_train": len(train), "n_test": len(test), "tuned": tuned, "results": results}
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"Written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
