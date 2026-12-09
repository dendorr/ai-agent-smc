"""Tender data analyst: answers questions on the award data in tenders.sqlite.

Pipeline:
  1. The fast model writes ONE SELECT over the tenders table, given the real
     column list and example values read from the DB at runtime.
  2. sql_guard validates it (SELECT only, tenders table only, capped LIMIT) and
     runs it on a read-only connection with a time limit. SQLite and Python
     compute every number; MEDIAN is a Python aggregate registered here.
  3. The result, as a markdown table, is the context. The main model writes a
     short answer from it; any number not in the context discards the text in
     favour of a templated answer that presents the table.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import LLM_MODEL_FAST, LLM_MODEL_MAIN, TENDERS_DB_PATH  # noqa: E402
from llm_client import LLMError, chat_complete, chat_complete_json  # noqa: E402
from sql_guard import run_generated_sql  # noqa: E402
from tenders_agent import CRITERIO_CLASSES, _fold, collection, unknown_numbers  # noqa: E402,F401  collection is read by server.py

logger = logging.getLogger("tenders_data_agent")

TABLE = "tenders"
MAX_ROWS = 50
# Columns whose distinct values are shown to the model, so its filters match the DB wording.
EXAMPLE_COLUMNS = ("regione", "tipo_procedura", "cpv")
EXAMPLE_VALUES = 25
RESULT_HEADER = "Risultato della query sui dati di aggiudicazione"

MSG_NO_DB = "La banca dati delle gare non è disponibile."
MSG_NO_SQL = ("Non sono riuscito a tradurre la domanda in una query valida sui dati delle gare. "
              "Prova a riformularla indicando, ad esempio, regione, anno, CPV o tipo di procedura.")
MSG_FAILED = "La query sui dati delle gare non è andata a buon fine. Prova a riformulare la domanda."
MSG_EMPTY = "Nessuna gara corrisponde ai criteri richiesti."

SQL_SYSTEM = """Sei un analista di dati SQL. Traduci la domanda dell'utente in UNA sola query SQLite
di sola lettura (SELECT) sulla tabella "tenders", che contiene gare di lavori pubblici aggiudicate.
Rispondi SOLO con un oggetto JSON: {"sql": "SELECT ..."}
Regole:
- usa solo la tabella tenders e solo le colonne elencate
- per i filtri sui testi usa i valori di esempio, con LIKE e % se serve
- per il CPV usa il prefisso, es. cpv LIKE '4523%'
- per il criterio di aggiudicazione NON filtrare la colonna criterio: usa criterio_classe(criterio),
  che vale 'minor prezzo' oppure 'qualita' (offerta economicamente più vantaggiosa valutata sulla qualità)
- per la mediana usa MEDIAN(colonna); per altri percentili PERCENTILE_CONT(colonna, 0.25)
- ribasso è una percentuale; gli importi sono in euro
- dai nomi chiari alle colonne calcolate (AS ...) e restituisci poche righe
- se la domanda non riguarda questi dati rispondi {"sql": null}"""

ANSWER_SYSTEM = """Sei un analista di gare d'appalto. Rispondi in italiano, in 1-3 frasi,
alla domanda dell'utente usando SOLO il risultato della query nel contesto.
Usa SOLO i numeri presenti nel contesto, scritti come nel contesto.
Non fare calcoli e non introdurre nuovi numeri. Se il risultato non basta, dillo."""


class _PercentileCont:
    """PERCENTILE_CONT(value, fraction) with linear interpolation; sqlglot rewrites MEDIAN(x) to it."""

    def __init__(self):
        self.values: list[float] = []
        self.fraction = None

    def step(self, value, fraction):
        if value is not None:
            self.values.append(float(value))
            self.fraction = fraction

    def finalize(self):
        if not self.values or not isinstance(self.fraction, (int, float)) or not 0 <= self.fraction <= 1:
            return None
        s = sorted(self.values)
        k = (len(s) - 1) * self.fraction
        lo, hi = math.floor(k), math.ceil(k)
        return s[lo] + (s[hi] - s[lo]) * (k - lo)


EXTRA_FUNCTIONS = frozenset({"percentile_cont", "criterio_classe"})


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(f"{Path(TENDERS_DB_PATH).resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.create_aggregate("percentile_cont", 2, _PercentileCont)
    conn.create_function("criterio_classe", 1, criterio_class, deterministic=True)
    return conn


def criterio_class(value) -> str | None:
    """'minor prezzo' or 'qualita' for a DB criterio value; None when empty.

    ANAC prefixes some lowest-price awards with the OEPV label, so the class
    comes from the lowest-price keywords of tenders_agent, not from the prefix.
    """
    if not value:
        return None
    folded = _fold(str(value)).replace("'", "")
    lowest_price = CRITERIO_CLASSES[0][1]
    return "minor prezzo" if any(k in folded for k in lowest_price) else "qualita"


def schema_prompt() -> str:
    """Column list and example values of the tenders table, read from the DB."""
    conn = _connect()
    try:
        columns = [(r["name"], r["type"]) for r in conn.execute(f"PRAGMA table_info({TABLE})")]
        names = {c for c, _ in columns}
        lines = [f"Colonne di {TABLE}:"] + [f"- {c} {t}" for c, t in columns]
        for col in EXAMPLE_COLUMNS:
            if col not in names:
                continue
            values = [r[0] for r in conn.execute(
                f"SELECT {col} FROM {TABLE} WHERE {col} IS NOT NULL AND {col} != '' "
                f"GROUP BY {col} ORDER BY COUNT(*) DESC LIMIT ?", (EXAMPLE_VALUES,))]
            lines.append(f"Valori di esempio di {col}: " + "; ".join(str(v) for v in values))
        years = conn.execute(f"SELECT MIN(anno), MAX(anno) FROM {TABLE}").fetchone() if "anno" in names else None
        if years and years[0] is not None:
            lines.append(f"Anni disponibili: {years[0]}-{years[1]}")
        return "\n".join(lines)
    finally:
        conn.close()


def run_query(sql: str) -> tuple[list[dict], str | None]:
    conn = _connect()
    try:
        return run_generated_sql(conn, sql, {TABLE}, MAX_ROWS, EXTRA_FUNCTIONS)
    finally:
        conn.close()


def _cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        value = round(value, 2)
    return str(value).replace("|", "/").replace("\n", " ")


def markdown_table(rows: list[dict]) -> str:
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_cell(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def _extract_sql(text: str) -> str | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        data = {}
    sql = data.get("sql") if isinstance(data, dict) else None
    return sql.strip() if isinstance(sql, str) and sql.strip() else None


async def search(question: str) -> str:
    if not Path(TENDERS_DB_PATH).exists():
        return MSG_NO_DB
    schema = await asyncio.to_thread(schema_prompt)
    raw = await chat_complete_json(LLM_MODEL_FAST, SQL_SYSTEM, f"{schema}\n\nDomanda: {question}")
    sql = _extract_sql(raw)
    if sql is None:
        logger.info("no SQL generated for question")
        return MSG_NO_SQL
    rows, executed = await asyncio.to_thread(run_query, sql)
    if executed is None:
        return MSG_NO_SQL
    if rows and "error" in rows[0]:
        return MSG_FAILED
    if not rows or all(v is None for r in rows for v in r.values()):
        return MSG_EMPTY
    return f"{RESULT_HEADER} (max {MAX_ROWS} righe):\nSQL: {executed}\n\n{markdown_table(rows)}"


def _table(context: str) -> str:
    return context.split("\n\n", 1)[1]


def template_answer(context: str) -> str:
    return f"Ecco i dati richiesti:\n\n{_table(context)}"


async def answer(question: str, context: str) -> str:
    if not context.startswith(RESULT_HEADER):
        return context  # an Italian message from search(), shown as is
    try:
        text = (await chat_complete(LLM_MODEL_MAIN, ANSWER_SYSTEM,
                                    f"Domanda: {question}\n\n{context}")).strip()
    except LLMError as exc:
        logger.warning("answer failed, using template: %s", exc)
        return template_answer(context)
    extra = unknown_numbers(text, context)
    if extra:
        logger.warning("answer discarded, numbers not in context: %s", extra[:5])
        return template_answer(context)
    return f"{text}\n\n{_table(context)}"


async def answer_stream(question: str, context: str):
    # The number guard needs the full answer, so it is sent in one chunk.
    yield await answer(question, context)
