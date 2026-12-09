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
  gbm      HistGradientBoostingRegressor (absolute error) on bando-time fields,
           hybrid/group neighbour statistics computed without self or sibling
           lots, and PCA components of the oggetto embedding
  gbm-nocrit  gbm with the same params but without the criterio feature

Every MAE has a 95% CI from a paired bootstrap of the test rows, plus CIs for
the MAE differences gbm - hybrid and gbm - group.

sem-knn, hybrid and gbm hyperparameters are tuned on a validation split carved from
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

import zlib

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
GBM_GRID = {
    "learning_rate": (0.05, 0.1),
    "max_leaf_nodes": (15, 31, 63),
    "min_samples_leaf": (20, 100),
}
GBM_PCA = 16
GBM_FOLDS = 5
GBM_MAX_CATEGORIES = 250  # HistGradientBoosting caps categories below max_bins (255)
GBM_CATEGORICAL = ("cpv2", "cpv3", "cpv5", "regione", "ente_natura", "tipo_procedura", "criterio")
GBM_NUMERIC = ("log_importo", "sicurezza_share", "month", "accordo_quadro",
               "nb_median", "nb_p25", "nb_p75", "nb_top_sim", "group_baseline",
               "ente_median", "ente_n", "ente_shrunk", "prov_shrunk")
AUTHORITY_COLUMNS = ("ente_median", "ente_n", "ente_shrunk", "prov_shrunk")
HISTORY_PRIOR_WEIGHT = 5.0  # pseudo-rows of the train median in the shrunk ente/provincia means
# Known only after the award: never a feature (checked by tests).
POST_AWARD_FIELDS = ("ribasso", "n_offerte", "importo_aggiudicazione", "data_aggiudicazione")
BOOTSTRAP_PAIRS = [("gbm", "hybrid"), ("gbm", "group")]
BANDS = [("<150k", 150_000), ("150k-1M", 1_000_000), ("1M-5.38M", 5_382_000), (">5.38M", math.inf)]


def load_rows(db_path: Path, years: list[int]) -> list[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        marks = ",".join("?" * len(years))
        return [dict(r) for r in conn.execute(
            # SELECT *: gbm needs extra bando-time columns; feature selection is explicit in gbm_matrix.
            f"SELECT * FROM tenders WHERE anno IN ({marks}) AND ribasso IS NOT NULL AND importo_base > 0",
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
    logimp = lambda r: math.log(r["importo_base"]) if r["importo_base"] else np.nan  # noqa: E731
    feats = {"sims": pool_sims, "values": column(train, lambda r: r["ribasso"])[pool_idx]}
    for name, fn in (("same_cpv", cpv3), ("same_reg", reg), ("same_proc", proc)):
        feats[name] = (column(train, fn)[pool_idx] == column(test, fn)[:, None]).astype(float)
    feats["same_reg"] *= (column(test, reg) != "")[:, None]
    # Unknown importo (agent queries) -> distance 0, i.e. no amount preference.
    feats["dlog"] = np.nan_to_num(np.abs(column(train, logimp)[pool_idx] - column(test, logimp)[:, None]))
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


def gbm_feature_names() -> list[str]:
    return [*GBM_CATEGORICAL, *GBM_NUMERIC, *(f"pca_{i}" for i in range(GBM_PCA))]


def _sibling_key(r: dict) -> tuple:
    # Lots of the same gara share ente and publication date and often the same ribasso.
    return (r.get("ente_cf") or r["cig"], r.get("data_pubblicazione") or "")


def _base_columns(r: dict) -> dict:
    """Fields of the row itself that are known when the bando is published."""
    digits = cpv_digits(r["cpv"])
    month = (r.get("data_pubblicazione") or "")[5:7]
    sicurezza, importo = r.get("importo_sicurezza"), r.get("importo_base")
    criterio = r.get("criterio")  # declared in the bando, recorded by ANAC with the award
    return {
        "cpv2": digits[:2], "cpv3": digits[:3], "cpv5": digits[:5],
        "regione": r["regione"] or "", "ente_natura": r.get("ente_natura") or "",
        "tipo_procedura": r["tipo_procedura"] or "", "criterio": criterio or "",
        "log_importo": math.log(importo) if importo else np.nan,
        "sicurezza_share": sicurezza / importo if sicurezza is not None and importo else np.nan,
        "month": float(month) if month.isdigit() else np.nan,
        "accordo_quadro": float("ACCORDO QUADRO" in (r.get("oggetto") or "").upper()),
    }


def authority_columns(train: list[dict], rows: list[dict], prior_weight: float = HISTORY_PRIOR_WEIGHT) -> dict:
    """Past ribasso in train of the same authority (ente_cf: median, count, shrunk mean) and provincia (shrunk mean)."""
    prior = float(np.median([r["ribasso"] for r in train])) if train else np.nan
    out = {}
    for key, prefix in (("ente_cf", "ente"), ("provincia", "prov")):
        history = defaultdict(list)
        for r in train:
            if r.get(key):
                history[r[key]].append(r["ribasso"])
        past = [history.get(r.get(key) or None, []) for r in rows]
        out[f"{prefix}_median"] = [float(np.median(p)) if p else np.nan for p in past]
        out[f"{prefix}_n"] = [float(len(p)) for p in past]
        out[f"{prefix}_shrunk"] = [(sum(p) + prior_weight * prior) / (len(p) + prior_weight) if p else np.nan
                                   for p in past]
    return {name: np.array(out[name], dtype=float) for name in AUTHORITY_COLUMNS}


def neighbour_columns(train: list[dict], rows: list[dict], train_vecs: np.ndarray, vecs: np.ndarray,
                      params: dict, exclude_self: bool, chunk: int = 4096) -> dict:
    """Hybrid neighbour statistics, group baseline and authority history for rows, from train only.

    exclude_self=True means rows is train itself: each row's own lot and its
    sibling lots are dropped from its neighbour pool, and the group baseline and
    authority history are computed out-of-fold with siblings kept in the same fold.
    """
    if not exclude_self:
        pool_idx, pool_sims = semantic_pool(train_vecs, vecs)
        group = predict_group(train, rows)
        authority = authority_columns(train, rows)
    else:
        keys = [_sibling_key(r) for r in train]
        counts = defaultdict(int)
        for k in keys:
            counts[k] += 1
        pool_idx, pool_sims = semantic_pool(train_vecs, vecs, size=POOL + max(counts.values()))
        key_ids = {k: i for i, k in enumerate(counts)}
        key_arr = np.array([key_ids[k] for k in keys])
        excluded = key_arr[pool_idx] == key_arr[:, None]
        order = np.argsort(excluded, axis=1, kind="stable")[:, :min(POOL, len(train) - 1)]
        pool_idx = np.take_along_axis(pool_idx, order, axis=1)
        pool_sims = np.take_along_axis(pool_sims, order, axis=1)
        fold = np.array([zlib.crc32(repr(k).encode()) % GBM_FOLDS for k in keys])
        group = np.zeros(len(rows))
        authority = {name: np.full(len(rows), np.nan) for name in AUTHORITY_COLUMNS}
        for f in range(GBM_FOLDS):
            inside = fold == f
            if inside.any():
                outside_rows = [r for r, i in zip(train, inside) if not i]
                inside_rows = [r for r, i in zip(train, inside) if i]
                group[inside] = predict_group(outside_rows, inside_rows)
                for name, values in authority_columns(outside_rows, inside_rows).items():
                    authority[name][inside] = values
    # Row chunks bound the (rows x pool) match arrays, the RAM peak when rows is all history.
    quantiles = {"nb_median": 0.5, "nb_p25": 0.25, "nb_p75": 0.75}
    out = {name: [] for name in quantiles}
    for start in range(0, len(rows), chunk):
        part = slice(start, start + chunk)
        _, values, weights = hybrid_select(
            hybrid_features(train, rows[part], pool_idx[part], pool_sims[part]), params)
        for name, q in quantiles.items():
            out[name].append(weighted_quantile(values, weights, q))
    return {**{name: np.concatenate(v) for name, v in out.items()},
            "nb_top_sim": pool_sims[:, 0], "group_baseline": np.asarray(group, dtype=float), **authority}


def gbm_matrix(train: list[dict], rows: list[dict], train_vecs: np.ndarray, vecs: np.ndarray,
               params: dict, encoders: dict, pca, exclude_self: bool) -> np.ndarray:
    """Feature matrix in gbm_feature_names() order; categoricals are codes, unseen -> NaN."""
    base = [_base_columns(r) for r in rows]
    nb = neighbour_columns(train, rows, train_vecs, vecs, params, exclude_self)
    cols = [[encoders[c].get(b[c], np.nan) for b in base] for c in GBM_CATEGORICAL]
    cols += [nb[c] if c in nb else [b[c] for b in base] for c in GBM_NUMERIC]
    return np.column_stack([np.array(c, dtype=float) for c in cols] + [pca.transform(vecs)])


def fit_gbm_inputs(train: list[dict], train_vecs: np.ndarray) -> tuple[dict, object]:
    """Category codes (most frequent first) and embedding PCA, both fitted on train only."""
    from sklearn.decomposition import PCA

    base = [_base_columns(r) for r in train]
    encoders = {}
    for c in GBM_CATEGORICAL:
        counts = defaultdict(int)
        for b in base:
            counts[b[c]] += 1
        top = sorted(counts, key=lambda v: (-counts[v], v))[:GBM_MAX_CATEGORIES]
        encoders[c] = {v: i for i, v in enumerate(top)}
    pca = PCA(n_components=min(GBM_PCA, *train_vecs.shape), random_state=0).fit(train_vecs)
    return encoders, pca


def _gbm_model(**params):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=1000, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, categorical_features=list(range(len(GBM_CATEGORICAL))),
        random_state=0, **params)


def _pad_pca(x: np.ndarray) -> np.ndarray:
    """Pad missing PCA columns (tiny fixtures) so the matrix always matches gbm_feature_names."""
    missing = len(gbm_feature_names()) - x.shape[1]
    return np.hstack([x, np.zeros((len(x), missing))]) if missing else x


def gbm_train_matrix(train: list[dict], train_vecs: np.ndarray, hybrid_params: dict) -> tuple[np.ndarray, dict]:
    """Training matrix plus the fitted preprocessing needed to build matrices for new rows."""
    encoders, pca = fit_gbm_inputs(train, train_vecs)
    x_train = _pad_pca(gbm_matrix(train, train, train_vecs, train_vecs, hybrid_params, encoders, pca, True))
    empty = np.isnan(x_train).all(axis=0)  # sklearn cannot bin an all-missing column
    x_train[:, empty] = 0.0
    return x_train, {"encoders": encoders, "pca": pca, "empty": empty, "hybrid_params": hybrid_params}


def gbm_rows_matrix(prep: dict, train: list[dict], rows: list[dict], train_vecs: np.ndarray,
                    vecs: np.ndarray) -> np.ndarray:
    """Feature matrix of rows (not in train) with train-fitted preprocessing. Shared with tenders_agent."""
    x = _pad_pca(gbm_matrix(train, rows, train_vecs, vecs, prep["hybrid_params"],
                            prep["encoders"], prep["pca"], False))
    x[:, prep["empty"]] = 0.0
    return x


def gbm_dataset(train: list[dict], rows: list[dict] | None, train_vecs: np.ndarray,
                vecs: np.ndarray | None, params: dict) -> tuple[np.ndarray, np.ndarray | None]:
    x_train, prep = gbm_train_matrix(train, train_vecs, params)
    return x_train, None if rows is None else gbm_rows_matrix(prep, train, rows, train_vecs, vecs)


def drop_features(x: np.ndarray, drop: tuple[str, ...]) -> np.ndarray:
    """Ablation: a constant column is never split on, equivalent to removing the feature."""
    if not drop:
        return x
    x = x.copy()
    names = gbm_feature_names()
    x[:, [names.index(c) for c in drop]] = 0.0
    return x


def tune_gbm(fit: list[dict], val: list[dict], fit_vecs: np.ndarray, val_vecs: np.ndarray,
             hybrid_params: dict, grid=GBM_GRID) -> dict:
    """Grid search on the validation split; permutation importance of the best model on it."""
    from sklearn.inspection import permutation_importance

    x_fit, x_val = gbm_dataset(fit, val, fit_vecs, val_vecs, hybrid_params)
    y_fit, y_val = np.array([r["ribasso"] for r in fit]), np.array([r["ribasso"] for r in val])
    best = None
    for combo in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), combo))
        model = _gbm_model(**params).fit(x_fit, y_fit)
        score = _mae(y_val, model.predict(x_val))
        if best is None or score < best[0]:
            best = (score, params, model)
    imp = permutation_importance(best[2], x_val, y_val, scoring="neg_mean_absolute_error",
                                 n_repeats=3, random_state=0)
    names = gbm_feature_names()
    top = sorted(zip(names, imp.importances_mean), key=lambda t: -t[1])[:10]
    return {"params": best[1], "val_mae": round(best[0], 3),
            "importance": {n: round(float(v), 3) for n, v in top}}


GBM_VARIANTS = {"gbm": (), "gbm-nocrit": ("criterio",)}


def predict_gbm(train: list[dict], test: list[dict], train_vecs: np.ndarray, test_vecs: np.ndarray,
                hybrid_params: dict, gbm_params: dict, variants: dict = None) -> dict[str, list[float]]:
    """One prediction list per variant (name -> dropped features); the matrices are built once."""
    x_train, x_test = gbm_dataset(train, test, train_vecs, test_vecs, hybrid_params)
    y = np.array([r["ribasso"] for r in train])
    return {name: _gbm_model(**gbm_params).fit(drop_features(x_train, drop), y)
            .predict(drop_features(x_test, drop)).tolist()
            for name, drop in (variants or {"gbm": ()}).items()}


def paired_bootstrap(actual: list[float], predictions: dict[str, list[float]], pairs: list[tuple[str, str]],
                     n_boot: int = 1000, seed: int = 0) -> tuple[dict, dict]:
    """95% percentile CIs from n_boot resamples of test rows, the same resamples for every method.

    Returns ({method: [lo, hi]} for the MAE, {(a, b): {"diff", "ci"}} for MAE(a) - MAE(b)).
    """
    actual = np.asarray(actual, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(actual), size=(n_boot, len(actual)))
    errors = {m: np.abs(np.asarray(p, dtype=float) - actual) for m, p in predictions.items()}
    boot = {m: e[idx].mean(axis=1) for m, e in errors.items()}
    ci = lambda v: [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    mae_ci = {m: ci(b) for m, b in boot.items()}
    diffs = {(a, b): {"diff": round(float(errors[a].mean() - errors[b].mean()), 3), "ci": ci(boot[a] - boot[b])}
             for a, b in pairs if a in errors and b in errors}
    return mae_ci, diffs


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
        if "gbm" in tuned:
            predictions |= predict_gbm(train, test, train_vecs, test_vecs, tuned["hybrid"]["params"],
                                       tuned["gbm"]["params"], GBM_VARIANTS)
    mae_ci, diffs = paired_bootstrap(actual, predictions, BOOTSTRAP_PAIRS)
    results = {}
    for name, predicted in predictions.items():
        per_band = {}
        for band, _ in BANDS:
            idx = [i for i, b in enumerate(bands) if b == band]
            m = metrics([actual[i] for i in idx], [predicted[i] for i in idx])
            per_band[band] = {"n": m["n"], "mae": m.get("mae")}
        results[name] = {"overall": metrics(actual, predicted) | {"mae_ci95": mae_ci[name]}, "bands": per_band}
    for (a, b), d in diffs.items():
        results[a].setdefault("mae_diff_vs", {})[b] = d
    return results


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def format_table(results: dict) -> str:
    lines = [f"{'method':<11}{'n':>7}{'MAE':>8}{'95% CI':>15}{'MedAE':>8}{'<=3':>7}{'<=5':>7}  "
             + "  ".join(f"MAE{b}" for b, _ in BANDS)]
    for name, res in results.items():
        o = res["overall"]
        band_cells = "  ".join(f"{_fmt(res['bands'][b]['mae']):>{len(b) + 3}}" for b, _ in BANDS)
        ci = "{:.2f}-{:.2f}".format(*o["mae_ci95"])
        lines.append(f"{name:<11}{o['n']:>7}{o['mae']:>8.2f}{ci:>15}{o['median_ae']:>8.2f}"
                     f"{o['within_3']:>7.1%}{o['within_5']:>7.1%}  {band_cells}")
    for name, res in results.items():
        for other, d in res.get("mae_diff_vs", {}).items():
            lines.append(f"MAE {name} - {other}: {d['diff']:+.2f} (95% CI {d['ci'][0]:+.2f} .. {d['ci'][1]:+.2f})")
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
        tuned["gbm"] = tune_gbm(fit, val, train_vecs[~is_val], train_vecs[is_val], tuned["hybrid"]["params"])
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
