"""Smoke tests for scripts/eval_tenders.py on a tiny synthetic tenders table."""

import json
import os
import sqlite3
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import eval_tenders as et  # noqa: E402


def row(cpv, regione, ribasso, importo=100_000.0, tipo="PROCEDURA APERTA", cig=None):
    return {"cig": cig, "cpv": cpv, "regione": regione, "tipo_procedura": tipo,
            "importo_base": importo, "ribasso": ribasso}


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "tenders.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE tenders (cig TEXT, cpv TEXT, regione TEXT, tipo_procedura TEXT, "
                 "importo_base REAL, ribasso REAL, anno INTEGER)")
    rows = []
    for i in range(30):
        rows.append(("45233140-2", "NORD", "PROCEDURA APERTA", 100_000 + i, 10.0, 2023))
        rows.append(("45454000-4", "SUD", "PROCEDURA APERTA", 2_000_000 + i, 30.0, 2024))
    rows += [
        ("45233141-9", "NORD", "PROCEDURA APERTA", 120_000, 12.0, 2025),
        ("45454100-5", "SUD", "PROCEDURA APERTA", 2_100_000, 26.0, 2025),
        ("45000000-7", None, "PROCEDURA APERTA", 6_000_000, 20.0, 2025),
    ]
    rows = [(f"FAKE{i:06d}", *r) for i, r in enumerate(rows)]
    conn.executemany("INSERT INTO tenders VALUES (?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()
    return path


def test_band_of():
    assert et.band_of(149_999) == "<150k"
    assert et.band_of(150_000) == "150k-1M"
    assert et.band_of(5_382_000) == ">5.38M"


def test_group_backoff():
    train = [row("45233140-2", "NORD", 10.0)] * 10 + [row("45233140-2", "SUD", 20.0)] * 5
    test = [row("45233140-2", "NORD", 0), row("45233140-2", "SUD", 0), row("45233140-2", None, 0)]
    # NORD has its own group; SUD (5 rows) and unknown region back off to CPV only.
    assert et.predict_group(train, test) == [10.0, 10.0, 10.0]


def test_knn_prefers_close_amounts_and_procedure():
    train = ([row("45200000-9", "X", 5.0, importo=100_000.0 + i) for i in range(20)]
             + [row("45200000-9", "X", 25.0, importo=5_000_000.0 + i) for i in range(20)]
             + [row("45200000-9", "X", 40.0, importo=100_000.0 + i, tipo="NEGOZIATA") for i in range(20)])
    preds = et.predict_knn(train, [row("45211000-2", "X", 0, importo=90_000),
                                   row("45211000-2", "X", 0, importo=6_000_000),
                                   row("45211000-2", "X", 0, importo=90_000, tipo="NEGOZIATA")])
    assert preds == [5.0, 25.0, 40.0]


def test_metrics():
    m = et.metrics([10.0, 10.0, 10.0, 10.0], [10.0, 12.0, 14.0, 20.0])
    assert m == {"n": 4, "mae": 4.0, "median_ae": 3.0, "within_3": 0.5, "within_5": 0.75}


def test_main_end_to_end(db, tmp_path, capsys):
    out = tmp_path / "eval.json"
    assert et.main(["--db", str(db), "--out", str(out), "--emb", str(tmp_path / "none.npz")]) == 0
    report = json.loads(out.read_text())
    assert report["n_train"] == 60 and report["n_test"] == 3
    group = report["results"]["group"]
    assert group["overall"]["n"] == 3
    assert group["bands"][">5.38M"]["n"] == 1
    # group medians: 10 (NORD 452), 30 (SUD 454), 20 (global-ish CPV 45 median) -> errors 2, 4, 0
    assert group["overall"]["mae"] == pytest.approx(2.0)
    assert "knn" in capsys.readouterr().out


def test_empty_split_fails(db, tmp_path):
    with pytest.raises(ValueError, match="empty split"):
        et.main(["--db", str(db), "--test", "2030", "--out", str(tmp_path / "x.json"),
                 "--emb", str(tmp_path / "none.npz")])


def test_main_skips_semantic_without_cache(db, tmp_path, capsys):
    out = tmp_path / "eval.json"
    assert et.main(["--db", str(db), "--out", str(out), "--emb", str(tmp_path / "none.npz")]) == 0
    assert "sem-knn" not in json.loads(out.read_text())["results"]
    assert "skipped" in capsys.readouterr().out


# Semantic methods on fake 2-d unit vectors: topic A along x, topic B along y.

def unit(angle_deg):
    a = np.radians(angle_deg)
    return [np.cos(a), np.sin(a)]


def test_semantic_pool_orders_by_cosine():
    train_vecs = np.array([unit(90), unit(10), unit(0), unit(45)])
    idx, sims = et.semantic_pool(train_vecs, np.array([unit(0)]), size=3, chunk=1)
    assert idx.tolist() == [[2, 1, 3]]
    assert sims[0, 0] == pytest.approx(1.0) and sims[0, 1] > sims[0, 2]


def test_sem_knn_uses_nearest_topic():
    train = [row("45000000-7", "X", 10.0)] * 5 + [row("45000000-7", "X", 30.0)] * 5
    train_vecs = np.array([unit(i) for i in range(5)] + [unit(90 - i) for i in range(5)])
    idx, _ = et.semantic_pool(train_vecs, np.array([unit(2), unit(88)]))
    assert et.predict_sem_knn(train, idx, k=3) == [10.0, 30.0]


def test_weighted_median():
    values = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    weights = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 5.0]])
    assert et.weighted_median(values, weights).tolist() == [2.0, 3.0]


def test_hybrid_weights_override_pure_similarity():
    # Five slightly closer neighbours in another region at 30%, five same-region at 10%.
    train = ([row("45000000-7", "SUD", 30.0) for _ in range(5)]
             + [row("45000000-7", "NORD", 10.0) for _ in range(5)])
    train_vecs = np.array([unit(1)] * 5 + [unit(3)] * 5)
    test = [row("45000000-7", "NORD", 0)]
    idx, sims = et.semantic_pool(train_vecs, np.array([unit(0)]))
    feats = et.hybrid_features(train, test, idx, sims)
    base = {"k": 5, "w_cpv": 0.0, "w_reg": 0.0, "w_proc": 0.0, "w_imp": 0.0, "beta": 20.0}
    assert et.predict_hybrid(feats, base) == [30.0]
    assert et.predict_hybrid(feats, {**base, "w_reg": 3.0}) == [10.0]


def test_tune_and_evaluate_never_use_test_rows():
    fit = [row("45000000-7", "NORD", 10.0, cig=f"F{i}") for i in range(6)]
    val = [row("45000000-7", "NORD", 10.0, cig=f"V{i}") for i in range(3)]
    vecs = lambda n: np.array([unit(0)] * n)  # noqa: E731
    grid = {"k": (3,), "w_cpv": (0.0,), "w_reg": (0.0, 1.0), "w_proc": (0.0,), "w_imp": (0.0,), "beta": (0.0,)}
    tuned = et.tune_semantic(fit, val, vecs(6), vecs(3), sem_k_grid=(1, 3), hybrid_grid=grid)
    assert tuned["sem_knn"]["val_mae"] == 0 and tuned["hybrid"]["val_mae"] == 0
    # Test ribasso values are absurd: if they leaked into neighbours the prediction would move.
    test = [row("45000000-7", "NORD", 99.0, cig="T0")]
    results = et.evaluate(fit + val, test, vecs(9), vecs(1), tuned)
    assert results["sem-knn"]["overall"]["mae"] == pytest.approx(89.0)
    assert results["hybrid"]["overall"]["mae"] == pytest.approx(89.0)


def test_align_vectors_requires_every_cig():
    cigs, vectors = np.array(["A", "B"]), np.array([unit(0), unit(90)])
    got = et.align_vectors([{"cig": "B"}, {"cig": "A"}], cigs, vectors)
    assert got.tolist() == [unit(90), unit(0)]
    with pytest.raises(ValueError, match="lack embeddings"):
        et.align_vectors([{"cig": "C"}], cigs, vectors)


def test_main_with_embedding_cache(db, tmp_path):
    from datasets import embed_tenders as emb

    conn = sqlite3.connect(db)
    cigs = [c for (c,) in conn.execute("SELECT cig FROM tenders ORDER BY cig")]
    conn.close()
    cache = tmp_path / "emb.npz"
    emb.save_index(cache, np.array(cigs), np.array([unit(i) for i in range(len(cigs))]))
    out = tmp_path / "eval.json"
    assert et.main(["--db", str(db), "--out", str(out), "--emb", str(cache)]) == 0
    report = json.loads(out.read_text())
    assert report["tuned"]["hybrid"]["params"]["k"] in et.HYBRID_GRID["k"]
    assert report["results"]["sem-knn"]["overall"]["n"] == 3
    assert report["results"]["hybrid"]["overall"]["n"] == 3
