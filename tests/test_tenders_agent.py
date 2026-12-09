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
CRITERI = ["OFFERTA ECONOMICAMENTE PIÙ VANTAGGIOSA: CRITERIO DEL MINOR PREZZO",
           "OFFERTA ECONOMICAMENTE PIÙ VANTAGGIOSA: MIGLIOR RAPPORTO QUALITÀ / PREZZO", "PREZZO PIU' BASSO"]
SMALL_GBM = {"learning_rate": 0.1, "max_leaf_nodes": 15, "min_samples_leaf": 5}
BANDO = ("Comune di Esempio, Lombardia. Procedura aperta per lavori di rifacimento copertura scuola. "
         "CPV 45261000-4. Importo a base d'asta € 500.000,00 di cui oneri della sicurezza € 20.000,00. "
         "Criterio: minor prezzo.")


@pytest.fixture
def history(tmp_path, monkeypatch):
    db = tmp_path / "tenders.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE tenders (cig TEXT, oggetto TEXT, cpv TEXT, regione TEXT, tipo_procedura TEXT, "
                 "importo_base REAL, ribasso REAL, ente_nome TEXT, anno INTEGER, criterio TEXT, ente_natura TEXT)")
    rows = [(f"C{i:04d}", f"lavori copertura {i}", "45261000-4", REGIONS[i % 2], PROCEDURES[0],
             400_000 + i * 1000, 10.0 + i % 5, "Ente prova", 2023 + i % 3) for i in range(40)]
    conn.executemany("INSERT INTO tenders VALUES (?,?,?,?,?,?,?,?,?,?,?)", [(*r, CRITERI[0], "ENTE") for r in rows])
    conn.commit()
    conn.close()
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(40, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    hist_rows = ta.et.load_rows(db, [2023, 2024, 2025])
    monkeypatch.setattr(ta, "TENDERS_DB_PATH", db)
    hist = {"rows": hist_rows, "vectors": vectors, "params": ta.DEFAULT_PARAMS | {"k": 10},
            "gbm_params": SMALL_GBM, "regions": REGIONS, "procedures": PROCEDURES, "criteri": CRITERI,
            "ente_natura": {"COMUNE DI ESEMPIO": "ENTI PUBBLICI NON ECONOMICI"}}
    monkeypatch.setattr(ta, "TENDERS_EMB_PATH", tmp_path / "none.npz")
    monkeypatch.setattr(ta, "_history", hist)
    return hist


def raw_fields(**overrides):
    raw = {"oggetto": "lavori di rifacimento copertura scuola", "cpv": "45261000-4",
           "importo_base": "500.000,00", "importo_sicurezza": "20.000,00", "regione": "Lombardia",
           "tipo_procedura": "procedura aperta", "criterio": "minor prezzo", "ente": "Comune di Esempio"}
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
    stats = {"ribasso": 12.0, "median": 11.5, "model": True, "p25": 10.0, "p75": 14.0, "n": 10,
             "group": 11.0, "offer": 1.0, "top": []}
    result = {"fields": fields, "stats": stats, "details": {}}
    context = ta.build_context(fields, stats, {})

    async def fake_chat(*_a, **_k):
        return "Consiglio un ribasso del 37,5%."
    monkeypatch.setattr(ta, "chat_complete", fake_chat)
    text = asyncio.run(ta.explain(context, result))
    assert "37,5" not in text and "12,00%" in text


def test_search_answer(history, monkeypatch):
    import json

    async def fake_json(*_a, **_k):
        return "Ecco: " + json.dumps(raw_fields())

    async def fake_chat(_model, _system, user, **_k):
        return "Spiegazione basata su " + user.split("Statistiche su ")[1].split(" ")[0] + " gare simili."
    monkeypatch.setattr(ta, "chat_complete_json", fake_json)
    monkeypatch.setattr(ta, "chat_complete", fake_chat)
    with mock.patch("datasets.embed_tenders.embed_texts", lambda texts: history["vectors"][:1]):
        context = asyncio.run(ta.search(BANDO, exclude_cigs={"C0000"}))
        reply = asyncio.run(ta.answer(BANDO, context))

    assert "Statistiche su 10 gare simili" in context
    assert "C0000" not in str(ta._RESULTS[context]["stats"]["top"])
    stats = ta._RESULTS[context]["stats"]
    assert stats["offer"] == ta.offer_amount(500_000, 20_000, stats["ribasso"])
    assert reply.startswith("Spiegazione basata su 10")
    assert reply.endswith(context)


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
                 "importo_base REAL, ribasso REAL, ente_nome TEXT, anno INTEGER, criterio TEXT, ente_natura TEXT, "
                 "ente_cf TEXT, provincia TEXT)")
    conn.executemany("INSERT INTO tenders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     [(f"C{i}", "lavori", "45261000-4", "LOMBARDIA", PROCEDURES[0], 1e5, 10.0, "E", 2024,
                       CRITERI[0], "ENTE", "CF1", "MI")
                      for i in range(3)])
    conn.commit()
    conn.close()
    vectors = np.eye(3, 8, dtype=np.float32)
    monkeypatch.setattr(ta, "TENDERS_DB_PATH", db)
    monkeypatch.setattr(ta, "TENDERS_EVAL_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(ta, "TENDERS_GBM_PATH", tmp_path / "gbm.joblib")
    monkeypatch.setattr(ta, "_history", None)
    monkeypatch.setattr(embed_tenders, "load_index", lambda _p: (np.array(["C0", "C1", "C2"]), vectors))
    assert ta.warmup() == 3
    cached = ta._history
    assert cached["regions"] == ["LOMBARDIA"] and cached["vectors"].shape == (3, 8)
    assert cached["criteri"] == [CRITERI[0]] and cached["ente_natura"] == {"E": "ENTE"}
    assert cached["ente_keys"] == {"E": ("CF1", "MI")}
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
    confirmed = {n: {"value": 1.0 if n.startswith("importo") else "x", "source": ta.CONFIRMED} for n in ta.FIELDS}
    assert "Campi non confermati: nessuno" in ta.build_context(confirmed, None, {})
    partial = ta.normalize_fields(raw_fields(cpv=None, importo_base="750.000"), BANDO, REGIONS, PROCEDURES)
    ctx = ta.build_context(partial, None, {})
    assert "Campi non confermati: CPV (mancante), Importo a base d'asta (dedotto)" in ctx


def test_normalize_criterio_and_ente_natura():
    f = ta.normalize_fields(raw_fields(), BANDO, REGIONS, PROCEDURES, CRITERI,
                            {"COMUNE DI ESEMPIO": "ENTI PUBBLICI NON ECONOMICI"})
    assert f["criterio"] == {"value": CRITERI[0], "source": ta.CONFIRMED}
    assert f["ente_natura"] == {"value": "ENTI PUBBLICI NON ECONOMICI", "source": ta.INFERRED}
    f = ta.normalize_fields(raw_fields(criterio="Offerta economicamente più vantaggiosa", ente="Altro ente"),
                            BANDO, REGIONS, PROCEDURES, CRITERI, {})
    assert f["criterio"] == {"value": CRITERI[1], "source": ta.INFERRED}  # not in the text
    assert f["ente_natura"] == {"value": None, "source": ta.MISSING}
    assert ta.normalize_criterio("prezzo più basso", CRITERI) == CRITERI[0]
    assert ta.normalize_criterio("sorteggio", CRITERI) is None


def test_gbm_cache_write_reuse_and_stale(history, tmp_path, monkeypatch):
    path = tmp_path / "gbm.joblib"
    fits = []
    real_fit = ta.fit_gbm
    monkeypatch.setattr(ta, "fit_gbm", lambda *a: fits.append(1) or real_fit(*a))
    first = ta.load_gbm(history, path)
    assert first is not None and path.exists() and len(fits) == 1
    reused = ta.load_gbm(history, path)
    assert len(fits) == 1 and reused["key"] == first["key"]
    stale = history | {"gbm_params": SMALL_GBM | {"learning_rate": 0.2}}
    assert ta.load_gbm(stale, path)["key"] != first["key"] and len(fits) == 2
    os.utime(ta.TENDERS_DB_PATH, ns=(0, 0))  # DB rebuilt -> new key
    ta.load_gbm(stale, path)
    assert len(fits) == 3


def test_gbm_fallback_to_median(history, tmp_path, monkeypatch):
    def broken(*_a):
        raise ImportError("no sklearn")
    monkeypatch.setattr(ta, "fit_gbm", broken)
    assert ta.load_gbm(history, tmp_path / "gbm.joblib") is None
    fields = ta.normalize_fields(raw_fields(), BANDO, REGIONS, PROCEDURES, CRITERI)
    stats = ta.suggest(fields, history["vectors"][0], history | {"gbm": None})
    assert stats["model"] is False and stats["ribasso"] == stats["median"]
    assert "modello non disponibile" in ta.build_context(fields, stats, {})


def test_suggest_passes_authority_keys_to_model(history, monkeypatch):
    seen = {}
    monkeypatch.setattr(ta, "predict_model", lambda _b, _t, _v, query, _q: seen.update(query) or 12.0)
    fields = ta.normalize_fields(raw_fields(), BANDO, REGIONS, PROCEDURES, CRITERI)
    ente = ta._fold(fields["ente"]["value"])
    ta.suggest(fields, history["vectors"][0], history | {"ente_keys": {ente: ("CF9", "MI")}})
    assert (seen["ente_cf"], seen["provincia"]) == ("CF9", "MI")


def test_criterio_shown_clean_but_model_gets_raw_value(history, monkeypatch):
    seen = {}
    monkeypatch.setattr(ta, "predict_model", lambda _b, _t, _v, query, _q: seen.update(query) or 12.0)
    fields = ta.normalize_fields(raw_fields(), BANDO, REGIONS, PROCEDURES, CRITERI)
    stats = ta.suggest(fields, history["vectors"][0], history)
    assert seen["criterio"] == CRITERI[0]
    ctx = ta.build_context(fields, stats, {})
    assert "Criterio di aggiudicazione: minor prezzo [confermato]" in ctx
    assert "ECONOMICAMENTE" not in ctx


def test_context_shows_model_and_median(history, tmp_path, monkeypatch):
    import json

    history["gbm"] = ta.load_gbm(history, tmp_path / "gbm.joblib")
    assert history["gbm"] is not None

    async def fake_json(*_a, **_k):
        return json.dumps(raw_fields())
    monkeypatch.setattr(ta, "chat_complete_json", fake_json)
    with mock.patch("datasets.embed_tenders.embed_texts", lambda texts: history["vectors"][:1]):
        context = asyncio.run(ta.search(BANDO))
    stats = ta._RESULTS[context]["stats"]
    assert stats["model"] is True and 0 <= stats["ribasso"] <= 100
    assert f"Ribasso suggerito (modello): {ta.fmt_pct(stats['ribasso'])}" in context
    assert f"Mediana gare simili: {ta.fmt_pct(stats['median'])}" in context
    assert stats["offer"] == ta.offer_amount(500_000, 20_000, stats["ribasso"])
    assert ta.unknown_numbers(ta.template_explanation(stats, ta._RESULTS[context]["fields"]), context) == []


def test_extraction_excerpt_long_notice():
    filler = "Il concorrente deve rispettare le prescrizioni del presente disciplinare di gara. "
    middle = ("Importo complessivo a base d'asta € 1.250.000,00, di cui oneri della sicurezza "
              "non soggetti a ribasso € 35.000,00. CPV 45233140-2. Criterio: minor prezzo.")
    text = ("Comune di Esempio. Oggetto: lavori di manutenzione strade comunali.\n\n"
            + "\n\n".join([filler * 8] * 35) + "\n\n" + middle + "\n\n" + "\n\n".join([filler * 8] * 35))
    assert len(text) > 45_000
    excerpt = ta.extraction_excerpt(text, 12_000)
    assert len(excerpt) <= 12_000
    assert excerpt.startswith("Comune di Esempio. Oggetto")
    for needle in ("1.250.000,00", "35.000,00", "45233140-2", "minor prezzo"):
        assert needle in excerpt


def test_extraction_excerpt_short_notice_unchanged():
    assert ta.extraction_excerpt(BANDO, 12_000) is BANDO
