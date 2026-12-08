"""bid-advisor: single entry point that routes each message to one existing agent.

server.py sets AGENTS to its loaded agents dict. The fast model picks a route
among the available agents; a deterministic pre-check sends obvious tender
notices (8-digit CPV code plus a euro amount) to agent-gare without an LLM call.
search() prefixes the chosen route to the context so answer() dispatches to
the same agent.
"""

from __future__ import annotations

import functools
import importlib
import json
import logging
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import LLM_MODEL_FAST  # noqa: E402
from llm_client import chat_complete_json  # noqa: E402

logger = logging.getLogger("orchestrator_agent")

# Set by server.py after load_agents().
AGENTS: dict = {}

DEFAULT_ROUTE = "offerta"
DATA_ROUTE = "dati"

# route -> (server agent id or None for the lazily imported data agent, Italian hint)
ROUTES = {
    "offerta": ("agent-gare", "l'utente incolla un bando di gara o ne descrive uno e vuole un ribasso o un'offerta suggerita"),
    DATA_ROUTE: (None, "domanda statistica sulle gare aggiudicate in passato: mediane, conteggi o andamenti per regione, CPV o anno"),
    "documenti": ("agent-documents", "domanda su documenti aziendali: PDF, Word, presentazioni, manuali, relazioni"),
    "finanziario": ("agent-financial", "domanda su documenti finanziari: Excel, CSV, bilanci, fatture, dati tabellari"),
    "disegni": ("agent-drawings", "domanda su disegni tecnici: DXF, STP, IFC, STL, geometrie, layer, materiali"),
}

CPV_RE = re.compile(r"(?<!\d)\d{8}(?:-\d)?(?!\d)")
EURO_RE = re.compile(r"€\s*\d|\d\s*(?:€|euro\b|eur\b)", re.IGNORECASE)

ROUTE_SYSTEM = (
    "Sei un router. Scegli la categoria più adatta al messaggio dell'utente tra queste:\n"
    "{options}\n"
    'Rispondi solo con JSON: {{"route": "<categoria>"}}'
)


@functools.cache
def _data_agent():
    try:
        return importlib.import_module("tenders_data_agent")
    except Exception as exc:
        logger.warning("tenders_data_agent unavailable, route %r disabled: %s", DATA_ROUTE, exc)
        return None


def _agent(route: str):
    agent_id = ROUTES[route][0]
    return _data_agent() if agent_id is None else AGENTS.get(agent_id)


def available_routes() -> list[str]:
    return [route for route in ROUTES if _agent(route) is not None]


class _RouteCount:
    """server.py needs collection.count(); report how many routes are available."""

    def count(self) -> int:
        return len(available_routes())


collection = _RouteCount()


def looks_like_notice(text: str) -> bool:
    return bool(CPV_RE.search(text) and EURO_RE.search(text))


def _parse_route(text: str) -> str | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        return None
    route = data.get("route") if isinstance(data, dict) else None
    return route.strip().lower() if isinstance(route, str) else None


async def route(question: str) -> str:
    routes = available_routes()
    if not routes:
        raise RuntimeError("no agent available for bid-advisor")
    fallback = DEFAULT_ROUTE if DEFAULT_ROUTE in routes else routes[0]
    if len(routes) == 1:
        return routes[0]
    if DEFAULT_ROUTE in routes and looks_like_notice(question):
        return DEFAULT_ROUTE
    options = "\n".join(f"- {r}: {ROUTES[r][1]}" for r in routes)
    chosen = _parse_route(await chat_complete_json(LLM_MODEL_FAST, ROUTE_SYSTEM.format(options=options), question))
    if chosen not in routes:
        logger.warning("invalid route %r, falling back to %r", chosen, fallback)
        return fallback
    return chosen


async def search(question: str) -> str:
    chosen = await route(question)
    logger.info("bid-advisor route: %s", chosen)
    return f"{chosen}\n{await _agent(chosen).search(question)}"


def _split(context: str):
    chosen, _, inner = context.partition("\n")
    return _agent(chosen), inner


async def answer(question: str, context: str) -> str:
    agent, inner = _split(context)
    return await agent.answer(question, inner)


async def answer_stream(question: str, context: str):
    agent, inner = _split(context)
    async for token in agent.answer_stream(question, inner):
        yield token
