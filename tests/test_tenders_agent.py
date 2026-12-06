"""Tests for scripts/tenders_agent.py: synthetic sqlite, fake vectors, no Ollama."""

import asyncio
import os
import sqlite3
import sys
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import tenders_agent as ta  # noqa: E402

REGIONS = ["LOMBARDIA", "EMILIA ROMAGNA"]
PROCEDURES = ["PROCEDURA APERTA", "PROCEDURA NEGOZIATA SENZA PREVIA PUBBLICAZIONE"]
BANDO = ("Comune di Esempio, Lombardia. Procedura aperta per lavori di rifacimento copertura scuola. "
         "CPV 45261000-4. Importo a base d'asta € 500.000,00 di cui oneri della sicurezza € 20.000,00.")


@pytest.fixture
def history(tmp_path, monkeypatch):
    db = tmp_path / "tenders.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE tenders (cig TEXT, oggetto TEXT, cpv TEXT, regione TEXT, tipo_procedura TEXT, "
                 "importo_base REAL, ribasso REAL, ente_nome TEXT, anno INTEGER)")
    rows = [(f"C{i:04d}", f"lavori copertura {i}", "45261000-4", REGIONS[i % 2], PROCEDURES[0],
             400_000 + i * 1000, 10.0 + i % 5, "Ente prova", 2023 + i % 3) for i in range(40)]
    conn.executemany("INSERT INTO tenders VALUES (?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(40, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    hist_rows = ta.et.load_rows(db, [2023, 2024, 2025])
    monkeypatch.setattr(ta, "TENDERS_DB_PATH", db)
    hist = {"rows": hist_rows, "vectors": vectors, "params": ta.DEFAULT_PARAMS | {"k": 10},
            "regions": REGIONS, "procedures": PROCEDURES}
    monkeypatch.setattr(ta, "_history", hist)
    return hist


def raw_fields(**overrides):
    raw = {"oggetto": "lavori di rifacimento copertura scuola", "cpv": "45261000-4",
           "importo_base": "500.000,00", "importo_sicurezza": "20.000,00", "regione": "Lombardia",
           "tipo_procedura": "procedura aperta", "ente": "Comune di Esempio"}
    return raw | overrides


@pytest.mark.parametrize("text,expected", [
    ("€ 1.234.567,89", 1234567.89), ("1234567.89", 1234567.89), ("500.000", 500000.0),
    ("12,5", 12.5), ("1,234,567", 1234567.0), (250000, 250000.0), ("n.d.", None), (None, None), ("0", None),
])
def test_parse_amount(text, expected):
    assert ta.parse_amount(text) == expected


def test_normalize_confirmed():
    f = ta.normalize_fields(raw_fields(), BANDO, REGIONS, PROCEDURES)
    assert f["importo_base"] == {"value": 500000.0, "source": ta.CONFIRMED}
    assert f["importo_sicurezza"]["value"] == 20000.0
    assert f["regione"] == {"value": "LOMBARDIA", "source": ta.CONFIRMED}
    assert f["tipo_procedura"] == {"value": "PROCEDURA APERTA", "source": ta.CONFIRMED}
    assert f["cpv"] == {"value": "45261000-4", "source": ta.CONFIRMED}


def test_normalize_missing_and_inferred():
    raw = raw_fields(cpv="abc", importo_base="750.000", regione="Atlantide", ente=None, importo_sicurezza="null")
    f = ta.normalize_fields(raw, BANDO, REGIONS, PROCEDURES)
    assert f["cpv"] == {"value": None, "source": ta.MISSING}
    assert f["importo_base"] == {"value": 750000.0, "source": ta.INFERRED}  # not in the text
    assert f["regione"]["source"] == ta.MISSING
    assert f["ente"]["source"] == ta.MISSING
    assert f["importo_sicurezza"]["source"] == ta.MISSING


def test_offer_amount():
    assert ta.offer_amount(500_000, 20_000, 10) == 452_000.0
    assert ta.offer_amount(500_000, None, 10) == 450_000.0
    assert ta.offer_amount(None, 20_000, 10) is None


def test_number_guard():
    ctx = "Ribasso suggerito: 12,35% su 10 gare; importo € 452.000,00"
    assert ta.unknown_numbers("Il ribasso di 12,35% deriva da 10 gare, offerta € 452.000,00.", ctx) == []
    assert ta.unknown_numbers("Suggerisco 15% su 10 gare.", ctx) == ["15"]


def test_explain_falls_back_on_new_numbers(monkeypatch):
    fields = ta.normalize_fields(raw_fields(), BANDO, REGIONS, PROCEDURES)
    stats = {"ribasso": 12.0, "p25": 10.0, "p75": 14.0, "n": 10, "group": 11.0, "offer": 1.0, "top": []}
    result = {"fields": fields, "stats": stats, "details": {}}
    context = ta.build_context(fields, stats, {})

    async def fake_chat(*_a, **_k):
        return "Consiglio un ribasso del 37,5%."
    monkeypatch.setattr(ta, "chat_complete", fake_chat)
    text = asyncio.run(ta.explain(context, result))
    assert "37,5" not in text and "12,00%" in text


def test_search_answer_docx(history, monkeypatch, tmp_path):
    import json
    from docx import Document

    async def fake_json(*_a, **_k):
        return "Ecco: " + json.dumps(raw_fields())

    async def fake_chat(_model, _system, user, **_k):
        return "Spiegazione basata su " + user.split("Statistiche su ")[1].split(" ")[0] + " gare simili."
    monkeypatch.setattr(ta, "chat_complete_json", fake_json)
    monkeypatch.setattr(ta, "chat_complete", fake_chat)
    monkeypatch.setattr(ta, "OFFERS_OUTPUT_DIR", tmp_path / "out")
    with mock.patch("datasets.embed_tenders.embed_texts", lambda texts: history["vectors"][:1]):
        context = asyncio.run(ta.search(BANDO, exclude_cigs={"C0000"}))
        reply = asyncio.run(ta.answer(BANDO, context))

    assert "Statistiche su 10 gare simili" in context
    assert "C0000" not in str(ta._RESULTS[context]["stats"]["top"])
    stats = ta._RESULTS[context]["stats"]
    assert stats["offer"] == ta.offer_amount(500_000, 20_000, stats["ribasso"])
    assert reply.startswith("Spiegazione basata su 10")
    path = reply.rsplit("salvata in: ", 1)[1].strip()
    doc = Document(path)
    assert len(doc.tables[0].rows) == 1 + len(ta.FIELDS)
    assert len(doc.tables[1].rows) == 1 + ta.TOP_SHOWN
    assert doc.tables[0].rows[3].cells[2].text == ta.CONFIRMED
    assert any("Bozza da verificare" in p.text for p in doc.paragraphs)


def test_collection_count(history):
    assert ta.collection.count() == 40


def test_server_lists_agent_gare():
    with mock.patch("chromadb.PersistentClient"), mock.patch("embeddings.open_collection"):
        import server
    assert server.AGENT_MODULES["agent-gare"] == "tenders_agent"
    from fastapi.testclient import TestClient
    with mock.patch.object(server, "AGENT_API_KEY", ""):
        ids = [m["id"] for m in TestClient(server.app).get("/v1/models").json()["data"]]
    assert "agent-gare" in ids


def test_warmup_populates_cache(tmp_path, monkeypatch):
    from datasets import embed_tenders

    db = tmp_path / "tenders.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE tenders (cig TEXT, oggetto TEXT, cpv TEXT, regione TEXT, tipo_procedura TEXT, "
                 "importo_base REAL, ribasso REAL, ente_nome TEXT, anno INTEGER)")
    conn.executemany("INSERT INTO tenders VALUES (?,?,?,?,?,?,?,?,?)",
                     [(f"C{i}", "lavori", "45261000-4", "LOMBARDIA", PROCEDURES[0], 1e5, 10.0, "E", 2024)
                      for i in range(3)])
    conn.commit()
    conn.close()
    vectors = np.eye(3, 8, dtype=np.float32)
    monkeypatch.setattr(ta, "TENDERS_DB_PATH", db)
    monkeypatch.setattr(ta, "TENDERS_EVAL_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(ta, "_history", None)
    monkeypatch.setattr(embed_tenders, "load_index", lambda _p: (np.array(["C0", "C1", "C2"]), vectors))
    assert ta.warmup() == 3
    cached = ta._history
    assert cached["regions"] == ["LOMBARDIA"] and cached["vectors"].shape == (3, 8)
    assert ta.load_history() is cached


def test_normalize_regione_requires_text_support():
    text = "CONSIP CENTRALE DI COMMITTENZA. Procedura aperta per lavori di manutenzione."
    f = ta.normalize_fields(raw_fields(regione="Lombardia"), text, REGIONS, PROCEDURES)
    assert f["regione"] == {"value": None, "source": ta.MISSING}


@pytest.mark.parametrize("raw,expected", [
    ("Comune di Esempio, provincia di Milano", "Comune di Esempio"),
    ("Comune di Esempio - Ufficio Tecnico", "Comune di Esempio"),
    ("Comune di Esempio", "Comune di Esempio"),
    ("Provincia di Milano", "Provincia di Milano"),
])
def test_normalize_ente_strips_suffix(raw, expected):
    f = ta.normalize_fields(raw_fields(ente=raw), BANDO, REGIONS, PROCEDURES)
    assert f["ente"]["value"] == expected


def test_context_lists_field_status():
    confirmed = ta.normalize_fields(raw_fields(), BANDO, REGIONS, PROCEDURES)
    assert "Campi non confermati: nessuno" in ta.build_context(confirmed, None, {})
    partial = ta.normalize_fields(raw_fields(cpv=None, importo_base="750.000"), BANDO, REGIONS, PROCEDURES)
    ctx = ta.build_context(partial, None, {})
    assert "Campi non confermati: CPV (mancante), Importo a base d'asta (dedotto)" in ctx
