"""Tender agent (agent-gare): suggest a ribasso for a public works tender.

Pipeline:
  1. The fast model extracts the bando fields as JSON; Python validates and
     normalises them and marks each one confermato / dedotto / mancante.
  2. Similar past tenders are retrieved with the hybrid scoring shared with
     eval_tenders.py (all years are history at inference time). The suggested
     ribasso is the gbm point estimate (same features as eval_tenders.py,
     model fitted on all years and cached in TENDERS_GBM_PATH); the hybrid
     neighbours give the similar-tenders table, their median and the p25/p75
     range. Without a usable model the hybrid median is the suggestion.
     Python computes every number. The LLM never does arithmetic.
  3. The main model explains the suggestion from the context only; any number
     in its text that is not in the context discards the explanation in favour
     of a templated sentence.
  4. A .docx offer draft is written to OFFERS_OUTPUT_DIR.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
import unicodedata
import uuid
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import (  # noqa: E402
    COMPANY_ADDRESS,
    COMPANY_NAME,
    COMPANY_VAT_NUMBER,
    EMBED_MODEL,
    LLM_MODEL_FAST,
    LLM_MODEL_MAIN,
    OFFERS_OUTPUT_DIR,
    TENDERS_DB_PATH,
    TENDERS_EMB_PATH,
    TENDERS_EVAL_PATH,
    TENDERS_GBM_PATH,
)
import eval_tenders as et  # noqa: E402
from llm_client import LLMError, chat_complete, chat_complete_json  # noqa: E402

logger = logging.getLogger("tenders_agent")

FIELDS = ("oggetto", "cpv", "importo_base", "importo_sicurezza", "regione", "tipo_procedura", "criterio",
          "ente", "ente_natura")
LABELS = {
    "oggetto": "Oggetto", "cpv": "CPV", "importo_base": "Importo a base d'asta",
    "importo_sicurezza": "Oneri della sicurezza", "regione": "Regione",
    "tipo_procedura": "Tipo di procedura", "criterio": "Criterio di aggiudicazione",
    "ente": "Stazione appaltante", "ente_natura": "Natura giuridica dell'ente",
}
CONFIRMED, INFERRED, MISSING = "confermato", "dedotto", "mancante"
# Used only when eval_tenders.py has not been run yet; neutral weights.
DEFAULT_PARAMS = {"k": 50, "w_cpv": 1.0, "w_reg": 1.0, "w_proc": 1.0, "w_imp": 1.0, "beta": 0.0}
DEFAULT_GBM_PARAMS = {"learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 100}
# (keywords the bando may use, keywords of the matching DB values); DB values are ANAC's wording.
CRITERIO_CLASSES = (
    (("MINOR PREZZO", "PREZZO PIU BASSO", "MASSIMO RIBASSO"), ("MINOR PREZZO", "PREZZO PIU BASSO")),
    (("QUALITA", "ECONOMICAMENTE PIU VANTAGGIOSA", "OEPV"), ("QUALITA PREZZO",)),
)
TOP_SHOWN = 5
CPV_RE = re.compile(r"^(\d{8})(?:-(\d))?$")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# Trailing office/province qualifiers the model copies into the ente name.
ENTE_SUFFIX_RE = re.compile(r"(?:\s*,\s*provincia di\s|\s+-\s*ufficio\b)[^,]*$", re.IGNORECASE)

EXTRACT_SYSTEM = """Sei un assistente che estrae dati da bandi di gara per lavori pubblici.
Rispondi SOLO con un oggetto JSON con queste chiavi:
{"oggetto": str|null, "cpv": str|null, "importo_base": str|null, "importo_sicurezza": str|null,
 "regione": str|null, "tipo_procedura": str|null, "criterio": str|null, "ente": str|null}
- oggetto: descrizione dei lavori
- cpv: codice CPV (es. 45233140-2)
- importo_base: importo complessivo a base d'asta in euro, come scritto nel testo
- importo_sicurezza: oneri della sicurezza non soggetti a ribasso, come scritti nel testo
- regione: regione italiana del luogo dei lavori o della stazione appaltante
- tipo_procedura: tipo di procedura di gara
- criterio: criterio di aggiudicazione come scritto nel testo (es. "minor prezzo", "offerta economicamente più vantaggiosa")
- ente: stazione appaltante
Usa null per ogni dato assente. Non inventare valori."""

EXPLAIN_SYSTEM = """Sei un consulente per gare d'appalto. Spiega in italiano, in 3-5 frasi,
il ribasso suggerito nel contesto fornito: il valore stimato dal modello statistico (se presente),
la mediana delle gare simili e su quante gare si basa, l'intervallo tipico,
il confronto con il riferimento per CPV e regione.
Cita dati del bando mancanti o dedotti SOLO se elencati nella riga "Campi non confermati";
se la riga dice "nessuno", non parlare di dati mancanti o dedotti.
Usa SOLO i numeri presenti nel contesto, scritti esattamente come nel contesto.
Non fare calcoli e non introdurre nuovi numeri."""


# Number handling ----------------------------------------------------------------

def parse_amount(value) -> float | None:
    """Parse an euro amount in Italian or plain format ('1.234.567,89', '1234567.89', 1e6)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) and value > 0 else None
    match = NUMBER_RE.search(str(value))
    if not match:
        return None
    token = match.group()
    if "," in token and "." in token:
        dec = "," if token.rfind(",") > token.rfind(".") else "."
        token = token.replace("." if dec == "," else ",", "").replace(dec, ".")
    elif "," in token:
        parts = token.split(",")
        token = token.replace(",", ".") if len(parts) == 2 and len(parts[1]) != 3 else token.replace(",", "")
    elif token.count(".") > 1 or (token.count(".") == 1 and len(token.split(".")[1]) == 3):
        token = token.replace(".", "")  # Italian thousands separator
    amount = float(token)
    return amount if amount > 0 else None


def _token_values(token: str) -> set[float]:
    """Both readings of a numeric token (Italian and English separators)."""
    values = set()
    for thousands, dec in ((".", ","), (",", ".")):
        try:
            values.add(round(float(token.replace(thousands, "").replace(dec, ".")), 2))
        except ValueError:
            pass
    return values


def unknown_numbers(text: str, context: str) -> list[str]:
    """Numeric tokens of text that match no number of context."""
    known = set().union(*(_token_values(t) for t in NUMBER_RE.findall(context)))
    return [t for t in NUMBER_RE.findall(text) if not (_token_values(t) & known)]


def fmt_eur(value: float) -> str:
    return "€ " + f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_pct(value: float) -> str:
    return f"{value:.2f}".replace(".", ",") + "%"


# Data -----------------------------------------------------------------------------

class _TendersCount:
    """server.py needs collection.count(); this agent has no vector collection, so report tender rows."""

    def count(self) -> int:
        conn = sqlite3.connect(f"file:{TENDERS_DB_PATH}?mode=ro", uri=True)
        try:
            return conn.execute("SELECT COUNT(*) FROM tenders").fetchone()[0]
        finally:
            conn.close()


collection = _TendersCount()
_history: dict | None = None


def load_history() -> dict:
    """All-year tender rows with embeddings, tuned params and DB vocabularies; cached."""
    global _history
    if _history is not None:
        return _history
    from datasets.embed_tenders import load_index

    conn = sqlite3.connect(TENDERS_DB_PATH)
    try:
        years = [r[0] for r in conn.execute("SELECT DISTINCT anno FROM tenders WHERE anno IS NOT NULL")]
        regions = [r[0] for r in conn.execute("SELECT DISTINCT regione FROM tenders WHERE regione IS NOT NULL")]
        procedures = [r[0] for r in conn.execute(
            "SELECT DISTINCT tipo_procedura FROM tenders WHERE tipo_procedura IS NOT NULL")]
        criteri = [r[0] for r in conn.execute(
            "SELECT criterio FROM tenders WHERE criterio != '' GROUP BY criterio ORDER BY COUNT(*) DESC")]
        # Most frequent natura per ente name (ascending count: the last write wins).
        ente_natura = {_fold(name): natura for name, natura in conn.execute(
            "SELECT ente_nome, ente_natura FROM tenders WHERE ente_nome IS NOT NULL AND ente_natura != '' "
            "GROUP BY ente_nome, ente_natura ORDER BY COUNT(*)")}
    finally:
        conn.close()
    rows = et.load_rows(Path(TENDERS_DB_PATH), years)
    cigs, vectors = load_index(Path(TENDERS_EMB_PATH))
    embedded = set(cigs.tolist())
    rows = [r for r in rows if r["cig"] in embedded]  # rows added after the last embed run are skipped
    params, gbm_params = DEFAULT_PARAMS, DEFAULT_GBM_PARAMS
    if Path(TENDERS_EVAL_PATH).exists():
        tuned = json.loads(Path(TENDERS_EVAL_PATH).read_text())["tuned"]
        params = tuned["hybrid"]["params"]
        gbm_params = tuned.get("gbm", {}).get("params", gbm_params)
    else:
        logger.warning("%s missing, using default hybrid and gbm params", TENDERS_EVAL_PATH)
    history = {"rows": rows, "vectors": et.align_vectors(rows, cigs, vectors) if rows else vectors,
               "params": params, "gbm_params": gbm_params, "regions": regions, "procedures": procedures,
               "criteri": criteri, "ente_natura": ente_natura}
    history["gbm"] = load_gbm(history)
    _history = history
    return _history


def gbm_cache_key(history: dict) -> str:
    """Changes whenever the data, the embeddings, the params or the feature list change."""
    emb = Path(TENDERS_EMB_PATH)
    parts = [Path(TENDERS_DB_PATH).stat().st_mtime_ns, emb.stat().st_mtime_ns if emb.exists() else 0,
             EMBED_MODEL, history["params"], history["gbm_params"], et.gbm_feature_names(), len(history["rows"])]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def fit_gbm(rows: list[dict], vectors: np.ndarray, params: dict, gbm_params: dict) -> dict:
    """Fit the ribasso model on rows with the eval_tenders.py features."""
    x, prep = et.gbm_train_matrix(rows, vectors, params)
    model = et._gbm_model(**gbm_params).fit(x, np.array([r["ribasso"] for r in rows]))
    return {"model": model, "prep": prep}


def load_gbm(history: dict, path: Path | None = None) -> dict | None:
    """Cached model if its key matches, else fit on all history rows and save; None if unavailable."""
    path = Path(path or TENDERS_GBM_PATH)
    try:
        import joblib

        key = gbm_cache_key(history)
        if path.exists():
            try:
                bundle = joblib.load(path)
                if bundle.get("key") == key:
                    return bundle
                logger.info("gbm cache %s is stale, refitting", path)
            except Exception as exc:  # corrupt or incompatible pickle: refit
                logger.warning("gbm cache %s unreadable, refitting: %s", path, exc)
        start = time.monotonic()
        bundle = fit_gbm(history["rows"], history["vectors"], history["params"], history["gbm_params"])
        bundle["key"] = key
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        joblib.dump(bundle, tmp)
        os.replace(tmp, path)
        logger.info("gbm fitted on %d rows in %.0fs, saved to %s",
                    len(history["rows"]), time.monotonic() - start, path)
        return bundle
    except Exception as exc:  # sklearn missing, too few rows, disk errors: hybrid median still works
        logger.warning("gbm unavailable, falling back to the hybrid median: %s", exc)
        return None


def warmup() -> int:
    """Load the history cache ahead of the first request; returns the number of rows."""
    return len(load_history()["rows"])


def fetch_details(cigs: list[str]) -> dict[str, dict]:
    conn = sqlite3.connect(TENDERS_DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        marks = ",".join("?" * len(cigs))
        return {r["cig"]: dict(r) for r in conn.execute(
            "SELECT cig, oggetto, ente_nome, anno, importo_base, ribasso FROM tenders "
            f"WHERE cig IN ({marks})", cigs)}
    finally:
        conn.close()


# Extraction ---------------------------------------------------------------------

def _clean(value) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text if text and text.lower() not in ("null", "none", "n/a", "nd") else None


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Z0-9']+", " ", text.upper()).strip()


def normalize_criterio(value: str, criteri: list[str]) -> str | None:
    """Map a free-text criterio to the most frequent matching DB value (criteri is by frequency)."""
    folded = _fold(value).replace("'", "")
    for said, stored in CRITERIO_CLASSES:
        if any(k in folded for k in said):
            return next((c for c in criteri if any(k in _fold(c).replace("'", "") for k in stored)), None)
    return None


def normalize_fields(raw: dict, text: str, regions: list[str], procedures: list[str],
                     criteri: list[str] = (), ente_natura: dict | None = None) -> dict:
    """Validate LLM output against the bando text and DB values.

    ente_natura is never read from the text: it is looked up in the DB by ente
    name (folded name -> natura), so it is at best dedotto.
    Returns {field: {"value": ..., "source": confermato|dedotto|mancante}}.
    """
    folded_text = _fold(text)
    text_amounts = {parse_amount(t) for t in NUMBER_RE.findall(text)}
    out = {}
    for name in FIELDS:
        value = _clean(raw.get(name))
        if name in ("importo_base", "importo_sicurezza"):
            value = parse_amount(raw.get(name))
            found = value is not None and value in text_amounts
        elif name == "cpv" and value:
            match = CPV_RE.match(value.replace(" ", ""))
            value = f"{match.group(1)}-{match.group(2)}" if match and match.group(2) else (match.group(1) if match else None)
            found = value is not None and value[:8] in re.sub(r"\D", "", text)
        elif name == "regione" and value:
            # The model guesses a region for national/central bodies: keep it only if the text names it.
            found = _fold(value) in folded_text
            value = next((r for r in regions if _fold(r) == _fold(value)), None) if found else None
        elif name == "ente" and value:
            value = ENTE_SUFFIX_RE.sub("", value).strip() or value
            found = _fold(value) in folded_text
        elif name == "criterio" and value:
            found = _fold(value) in folded_text
            value = normalize_criterio(value, criteri)
        elif name == "ente_natura":
            ente = out["ente"]["value"]
            value = (ente_natura or {}).get(_fold(ente)) if ente else None
            found = False
        elif name == "tipo_procedura" and value:
            found = _fold(value) in folded_text
            matches = [p for p in procedures if _fold(value) in _fold(p) or _fold(p) in _fold(value)]
            value = min(matches, key=len) if matches else value
        else:
            found = value is not None and _fold(value) in folded_text
        out[name] = {"value": value, "source": MISSING if value is None else CONFIRMED if found else INFERRED}
    return out


def _parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        data = {}
    return data if isinstance(data, dict) else {}


async def extract_fields(text: str, history: dict) -> dict:
    raw = _parse_json(await chat_complete_json(LLM_MODEL_FAST, EXTRACT_SYSTEM, text))
    return normalize_fields(raw, text, history["regions"], history["procedures"],
                            history.get("criteri", ()), history.get("ente_natura"))


# Suggestion ---------------------------------------------------------------------

def offer_amount(importo_base: float | None, sicurezza: float | None, ribasso: float) -> float | None:
    """Ribasso applies to the base net of safety costs, which are added back unchanged."""
    if importo_base is None:
        return None
    if sicurezza is not None and 0 <= sicurezza < importo_base:
        return round((importo_base - sicurezza) * (1 - ribasso / 100) + sicurezza, 2)
    return round(importo_base * (1 - ribasso / 100), 2)


def suggest(fields: dict, query_vec: np.ndarray, history: dict, exclude: set[str] = frozenset()) -> dict | None:
    """Hybrid neighbours and statistics for one bando; None when there is no history."""
    train, vecs = history["rows"], history["vectors"]
    if exclude:
        keep_mask = np.array([r["cig"] not in exclude for r in train], dtype=bool)
        train, vecs = [r for r, k in zip(train, keep_mask) if k], vecs[keep_mask]
    if not train:
        return None
    value = {name: f["value"] for name, f in fields.items()}
    params = dict(history["params"])
    # A missing field must not reward neighbours that are also missing it.
    for name, weight in (("cpv", "w_cpv"), ("tipo_procedura", "w_proc"), ("importo_base", "w_imp")):
        if value[name] is None:
            params[weight] = 0.0
    # Bando-time row in the DB schema; publication month is taken as today.
    query = {"cig": None, "oggetto": value["oggetto"], "cpv": value["cpv"], "regione": value["regione"],
             "tipo_procedura": value["tipo_procedura"], "criterio": value["criterio"],
             "ente_natura": value["ente_natura"], "importo_base": value["importo_base"],
             "importo_sicurezza": value["importo_sicurezza"], "data_pubblicazione": f"{datetime.now():%Y-%m-%d}"}
    qvec = query_vec[None, :].astype(np.float32)
    pool_idx, pool_sims = et.semantic_pool(vecs, qvec)
    feats = et.hybrid_features(train, [query], pool_idx, pool_sims)
    keep, values, weights = et.hybrid_select(feats, params)
    median = float(et.weighted_quantile(values, weights, 0.5)[0])
    neighbours = [train[i] for i in pool_idx[0][keep[0]]]
    model = predict_model(history.get("gbm"), train, vecs, query, qvec)
    ribasso = median if model is None else model
    return {
        "ribasso": ribasso,
        "median": median,
        "model": model is not None,
        "p25": float(et.weighted_quantile(values, weights, 0.25)[0]),
        "p75": float(et.weighted_quantile(values, weights, 0.75)[0]),
        "n": len(neighbours),
        "group": et.predict_group(train, [query])[0],
        "offer": offer_amount(value["importo_base"], value["importo_sicurezza"], ribasso),
        "top": neighbours[:TOP_SHOWN],
    }


def predict_model(bundle: dict | None, train: list[dict], vecs: np.ndarray, query: dict,
                  qvec: np.ndarray) -> float | None:
    """gbm point estimate for one bando, clipped to [0, 100]; None when the model is unavailable."""
    if not bundle:
        return None
    try:
        x = et.gbm_rows_matrix(bundle["prep"], train, [query], vecs, qvec)
        return float(np.clip(bundle["model"].predict(x)[0], 0.0, 100.0))
    except Exception as exc:
        logger.warning("gbm prediction failed, using the hybrid median: %s", exc)
        return None


def suggestion_lines(stats: dict) -> list[str]:
    """Suggested value and neighbour median, labelled by source; shared by context and docx."""
    if stats["model"]:
        return [f"Ribasso suggerito (modello): {fmt_pct(stats['ribasso'])}",
                f"Mediana gare simili: {fmt_pct(stats['median'])} (su {stats['n']} gare simili)"]
    return [f"Ribasso suggerito (mediana gare simili, modello non disponibile): {fmt_pct(stats['median'])} "
            f"(su {stats['n']} gare simili)"]


def build_context(fields: dict, stats: dict | None, details: dict[str, dict]) -> str:
    lines = ["Dati del bando:"]
    for name in FIELDS:
        v = fields[name]["value"]
        shown = "-" if v is None else fmt_eur(v) if name.startswith("importo") else v
        lines.append(f"- {LABELS[name]}: {shown} [{fields[name]['source']}]")
    unconfirmed = [f"{LABELS[n]} ({fields[n]['source']})" for n in FIELDS if fields[n]["source"] != CONFIRMED]
    lines.append("Campi non confermati: " + (", ".join(unconfirmed) if unconfirmed
                                              else "nessuno (nessun campo mancante o dedotto)"))
    if stats is None:
        lines.append("Nessuna gara storica disponibile per il confronto.")
        return "\n".join(lines)
    lines += [
        f"Statistiche su {stats['n']} gare simili:",
        *(f"- {line}" for line in suggestion_lines(stats)),
        f"- Intervallo tipico (25°-75° percentile): {fmt_pct(stats['p25'])} - {fmt_pct(stats['p75'])}",
        f"- Riferimento per CPV e regione (mediana del gruppo): {fmt_pct(stats['group'])}",
        f"- Importo offerta suggerito: {fmt_eur(stats['offer']) if stats['offer'] is not None else '- (importo a base mancante)'}",
        f"Le {len(stats['top'])} gare simili più rilevanti:",
    ]
    for i, r in enumerate(stats["top"], 1):
        d = details.get(r["cig"], r)
        lines.append(f"{i}. {(d.get('oggetto') or '-')[:120]} | {d.get('ente_nome') or '-'} | {d.get('anno')} | "
                     f"{fmt_eur(d['importo_base'])} | ribasso {fmt_pct(d['ribasso'])}")
    return "\n".join(lines)


# Results of search() keyed by context, so answer() can build the docx from structured data.
_RESULTS: OrderedDict[str, dict] = OrderedDict()
_RESULTS_MAX = 32


async def search(question: str, exclude_cigs: set[str] = frozenset()) -> str:
    from datasets.embed_tenders import embed_texts

    history = await asyncio.to_thread(load_history)
    fields = await extract_fields(question, history)
    query_text = fields["oggetto"]["value"] or question
    query_vec = (await asyncio.to_thread(embed_texts, [query_text]))[0]
    stats = await asyncio.to_thread(suggest, fields, query_vec, history, set(exclude_cigs))
    details = await asyncio.to_thread(fetch_details, [r["cig"] for r in stats["top"]]) if stats else {}
    context = build_context(fields, stats, details)
    _RESULTS[context] = {"fields": fields, "stats": stats, "details": details}
    while len(_RESULTS) > _RESULTS_MAX:
        _RESULTS.popitem(last=False)
    return context


# Answer --------------------------------------------------------------------------

def template_explanation(stats: dict | None, fields: dict) -> str:
    if stats is None:
        return "Non sono disponibili gare storiche sufficienti per suggerire un ribasso."
    missing = [LABELS[n] for n in FIELDS if fields[n]["source"] == MISSING]
    source = "stimato dal modello statistico" if stats["model"] else "pari alla mediana delle gare simili"
    text = (f"Il ribasso suggerito è {fmt_pct(stats['ribasso'])}, {source}; la mediana pesata di "
            f"{stats['n']} gare simili è {fmt_pct(stats['median'])} "
            f"(intervallo tipico {fmt_pct(stats['p25'])} - {fmt_pct(stats['p75'])}; "
            f"riferimento per CPV e regione {fmt_pct(stats['group'])}).")
    if missing:
        text += " Dati mancanti nel bando: " + ", ".join(missing) + "."
    return text


async def explain(context: str, result: dict) -> str:
    try:
        text = (await chat_complete(LLM_MODEL_MAIN, EXPLAIN_SYSTEM, context)).strip()
    except LLMError as exc:
        logger.warning("explanation failed, using template: %s", exc)
        return template_explanation(result["stats"], result["fields"])
    extra = unknown_numbers(text, context)
    if extra:
        logger.warning("explanation discarded, numbers not in context: %s", extra[:5])
        return template_explanation(result["stats"], result["fields"])
    return text


def write_docx(result: dict, explanation: str, out_dir: Path | None = None) -> Path:
    from docx import Document

    fields, stats, details = result["fields"], result["stats"], result["details"]
    doc = Document()
    doc.add_paragraph().add_run(COMPANY_NAME).bold = True
    doc.add_paragraph(f"{COMPANY_ADDRESS}\nP. IVA {COMPANY_VAT_NUMBER}")
    doc.add_heading("Bozza di offerta economica", level=1)
    doc.add_paragraph().add_run("Bozza da verificare: valori generati automaticamente da dati storici, "
                                "non costituiscono offerta vincolante.").bold = True
    doc.add_paragraph(f"Data: {datetime.now():%d/%m/%Y}")

    doc.add_heading("Dati del bando", level=2)
    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    for cell, title in zip(table.rows[0].cells, ("Campo", "Valore", "Fonte")):
        cell.text = title
    for name in FIELDS:
        v = fields[name]["value"]
        cells = table.add_row().cells
        cells[0].text = LABELS[name]
        cells[1].text = "-" if v is None else fmt_eur(v) if name.startswith("importo") else str(v)
        cells[2].text = fields[name]["source"]

    doc.add_heading("Ribasso suggerito", level=2)
    if stats is None:
        doc.add_paragraph("Nessuna gara storica disponibile.")
    else:
        for line in suggestion_lines(stats):
            doc.add_paragraph(line)
        doc.add_paragraph(f"Intervallo tipico gare simili: {fmt_pct(stats['p25'])} - {fmt_pct(stats['p75'])}; "
                          f"riferimento CPV e regione {fmt_pct(stats['group'])}")
        doc.add_paragraph("Importo offerta: " + (fmt_eur(stats["offer"]) if stats["offer"] is not None
                                                 else "da calcolare (importo a base mancante)"))
        doc.add_heading("Gare simili", level=2)
        sim = doc.add_table(rows=1, cols=5)
        sim.style = "Table Grid"
        for cell, title in zip(sim.rows[0].cells, ("Oggetto", "Ente", "Anno", "Importo base", "Ribasso")):
            cell.text = title
        for r in stats["top"]:
            d = details.get(r["cig"], r)
            cells = sim.add_row().cells
            cells[0].text = (d.get("oggetto") or "-")[:200]
            cells[1].text = d.get("ente_nome") or "-"
            cells[2].text = str(d.get("anno"))
            cells[3].text = fmt_eur(d["importo_base"])
            cells[4].text = fmt_pct(d["ribasso"])

    doc.add_heading("Motivazione", level=2)
    doc.add_paragraph(explanation)
    doc.add_paragraph("\n\nLuogo e data ____________________\n\n"
                      "Firma del legale rappresentante ____________________")

    out_dir = Path(out_dir or OFFERS_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"offerta_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.docx"
    doc.save(path)
    return path


async def answer(question: str, context: str) -> str:
    result = _RESULTS.get(context)
    if result is None:
        return context
    explanation = await explain(context, result)
    path = await asyncio.to_thread(write_docx, result, explanation)
    return f"{explanation}\n\n{context}\n\nBozza di offerta salvata in: {path}"


async def answer_stream(question: str, context: str):
    # The number guard needs the full explanation, so the answer is sent in one chunk.
    yield await answer(question, context)
