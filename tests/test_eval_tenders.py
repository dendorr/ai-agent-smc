"""Smoke tests for scripts/eval_tenders.py on a tiny synthetic tenders table."""

import json
import os
import sqlite3
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import eval_tenders as et  # noqa: E402


def row(cpv, regione, ribasso, importo=100_000.0, tipo="PROCEDURA APERTA"):
    return {"cpv": cpv, "regione": regione, "tipo_procedura": tipo,
            "importo_base": importo, "ribasso": ribasso}


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "tenders.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE tenders (cpv TEXT, regione TEXT, tipo_procedura TEXT, "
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
    conn.executemany("INSERT INTO tenders VALUES (?,?,?,?,?,?)", rows)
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
    assert et.main(["--db", str(db), "--out", str(out)]) == 0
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
        et.main(["--db", str(db), "--test", "2030", "--out", str(tmp_path / "x.json")])
