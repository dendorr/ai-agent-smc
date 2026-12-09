"""Tests for scripts/tenders_data_agent.py: tmp sqlite, mocked LLM, no Ollama."""

import asyncio
import json
import os
import sqlite3
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import tenders_data_agent as tda  # noqa: E402


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "tenders.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE tenders (cig TEXT, cpv TEXT, regione TEXT, tipo_procedura TEXT, "
                 "criterio TEXT, importo_base REAL, ribasso REAL, anno INTEGER)")
    conn.execute("CREATE TABLE other (secret TEXT)")
    conn.executemany("INSERT INTO tenders VALUES (?,?,?,?,?,?,?,?)", [
        (f"C{i:03d}", "45233140-2", "LOMBARDIA" if i % 2 else "VENETO", "PROCEDURA APERTA",
         "MINOR PREZZO", 100_000.0 + i, float(i % 10), 2024) for i in range(120)])
    conn.commit()
    conn.close()
    monkeypatch.setattr(tda, "TENDERS_DB_PATH", path)
    return path


def fake_llm(monkeypatch, sql, answer_text="Risposta."):
    seen = {}

    async def fake_json(model, system, user, **kw):
        seen["prompt"] = user
        return json.dumps({"sql": sql})

    async def fake_complete(model, system, user, **kw):
        return answer_text

    monkeypatch.setattr(tda, "chat_complete_json", fake_json)
    monkeypatch.setattr(tda, "chat_complete", fake_complete)
    return seen


def run(coro):
    return asyncio.run(coro)


def test_valid_select_returns_table_and_schema_prompt(db, monkeypatch):
    seen = fake_llm(monkeypatch, "SELECT regione, MEDIAN(ribasso) AS mediana, COUNT(*) AS n "
                                 "FROM tenders WHERE anno = 2024 GROUP BY regione ORDER BY regione")
    context = run(tda.search("mediana del ribasso per regione nel 2024"))
    assert context.startswith(tda.RESULT_HEADER)
    assert "| regione | mediana | n |" in context
    assert "| LOMBARDIA | 5.0 | 60 |" in context
    assert "ribasso REAL" in seen["prompt"] and "LOMBARDIA" in seen["prompt"]


@pytest.mark.parametrize("sql", [
    "DROP TABLE tenders",
    "UPDATE tenders SET ribasso = 0",
    "ATTACH DATABASE '/tmp/x.db' AS x",
    "SELECT * FROM other",
    "SELECT * FROM sqlite_master",
    "SELECT 1; DELETE FROM tenders",
])
def test_unsafe_sql_rejected(db, monkeypatch, sql):
    fake_llm(monkeypatch, sql)
    assert run(tda.search("q")) == tda.MSG_NO_SQL
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM tenders WHERE ribasso != 0").fetchone()[0] > 0
    conn.close()


def test_limit_enforced(db, monkeypatch):
    for sql in ("SELECT cig FROM tenders", "SELECT cig FROM tenders LIMIT 1000"):
        rows, executed = tda.run_query(sql)
        assert len(rows) == tda.MAX_ROWS and executed.endswith(f"LIMIT {tda.MAX_ROWS}")


def test_empty_and_no_sql_messages(db, monkeypatch):
    fake_llm(monkeypatch, "SELECT cig FROM tenders WHERE anno = 1990")
    assert run(tda.search("q")) == tda.MSG_EMPTY
    fake_llm(monkeypatch, None)
    assert run(tda.search("q")) == tda.MSG_NO_SQL
    assert run(tda.answer("q", tda.MSG_NO_SQL)) == tda.MSG_NO_SQL


def test_numeric_guard_falls_back_to_template(db, monkeypatch):
    fake_llm(monkeypatch, "SELECT COUNT(*) AS n FROM tenders WHERE regione = 'VENETO'",
             answer_text="Le gare sono 999.")
    context = run(tda.search("quante gare in Veneto?"))
    out = run(tda.answer("q", context))
    assert out.startswith("Ecco i dati richiesti") and "| 60 |" in out and "999" not in out

    fake_llm(monkeypatch, "SELECT 1", answer_text="Le gare in Veneto sono 60.")
    out = run(tda.answer("q", context))
    assert out.startswith("Le gare in Veneto sono 60.")


def test_answer_stream_and_count(db, monkeypatch):
    monkeypatch.setattr(sys.modules["tenders_agent"], "TENDERS_DB_PATH", db)
    assert tda.collection.count() == 120

    async def collect():
        return [c async for c in tda.answer_stream("q", tda.MSG_EMPTY)]

    assert run(collect()) == [tda.MSG_EMPTY]


def test_criterio_class_ignores_misleading_oepv_prefix():
    assert tda.criterio_class("OFFERTA ECONOMICAMENTE PIÙ VANTAGGIOSA: CRITERIO DEL MINOR PREZZO") == "minor prezzo"
    assert tda.criterio_class("OFFERTA ECONOMICAMENTE PIÙ VANTAGGIOSA: MIGLIOR RAPPORTO QUALITÀ / PREZZO") == "qualita"
    assert tda.criterio_class("") is None


def test_criterio_classe_usable_in_generated_sql(db):
    rows, _sql = tda.run_query("SELECT COUNT(*) AS n FROM tenders WHERE criterio_classe(criterio) = 'minor prezzo'")
    assert rows[0]["n"] == 120
