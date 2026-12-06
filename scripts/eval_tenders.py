"""Temporal hold-out evaluation of simple ribasso baselines on the tenders table.

Train on some years, test on later ones, and compare three baselines that
predict the award discount (ribasso, percentage points):
  global   median of all train rows
  group    median by CPV prefix x regione, backing off to coarser CPV and
           finally to CPV only when a group has fewer than MIN_GROUP rows
  knn      median of the K train tenders with the same CPV-3 prefix (and the
           same tipo_procedura when enough exist) closest in log(importo_base)

Usage:
  python scripts/eval_tenders.py [--train 2023,2024] [--test 2025] [--db PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import MEMORY_PATH, TENDERS_DB_PATH  # noqa: E402

MIN_GROUP = 10
K = 20
CPV_LEVELS = (5, 3, 2)
# Upper bounds in euro; 5.38M is the EU works threshold.
BANDS = [("<150k", 150_000), ("150k-1M", 1_000_000), ("1M-5.38M", 5_382_000), (">5.38M", math.inf)]


def load_rows(db_path: Path, years: list[int]) -> list[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        marks = ",".join("?" * len(years))
        return [dict(r) for r in conn.execute(
            "SELECT cpv, regione, tipo_procedura, importo_base, ribasso FROM tenders "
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


def evaluate(train: list[dict], test: list[dict]) -> dict:
    if not train or not test:
        raise ValueError(f"empty split: {len(train)} train rows, {len(test)} test rows")
    actual = [r["ribasso"] for r in test]
    bands = [band_of(r["importo_base"]) for r in test]
    results = {}
    for name, predict in (("global", predict_global), ("group", predict_group), ("knn", predict_knn)):
        predicted = predict(train, test)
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
    lines = [f"{'method':<8}{'n':>7}{'MAE':>8}{'MedAE':>8}{'<=3':>7}{'<=5':>7}  "
             + "  ".join(f"MAE{b}" for b, _ in BANDS)]
    for name, res in results.items():
        o = res["overall"]
        band_cells = "  ".join(f"{_fmt(res['bands'][b]['mae']):>{len(b) + 3}}" for b, _ in BANDS)
        lines.append(f"{name:<8}{o['n']:>7}{o['mae']:>8.2f}{o['median_ae']:>8.2f}"
                     f"{o['within_3']:>7.1%}{o['within_5']:>7.1%}  {band_cells}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Temporal hold-out eval of ribasso baselines.")
    parser.add_argument("--train", default="2023,2024")
    parser.add_argument("--test", default="2025")
    parser.add_argument("--db", default=str(TENDERS_DB_PATH))
    parser.add_argument("--out", default=str(Path(MEMORY_PATH) / "eval_tenders.json"))
    args = parser.parse_args(argv)

    train_years = [int(y) for y in args.train.split(",") if y.strip()]
    test_years = [int(y) for y in args.test.split(",") if y.strip()]
    train = load_rows(Path(args.db), train_years)
    test = load_rows(Path(args.db), test_years)
    results = evaluate(train, test)

    band_counts = {b: results["global"]["bands"][b]["n"] for b, _ in BANDS}
    print(f"train {train_years}: {len(train)} rows | test {test_years}: {len(test)} rows | bands {band_counts}")
    print(format_table(results))
    report = {"train_years": train_years, "test_years": test_years,
              "n_train": len(train), "n_test": len(test), "results": results}
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"Written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
