# AI Agent SMC — Claude Code Context

Read this entirely before touching any file.
Last updated: December 2026.

---

## Hard rules — never violate
- Git commands that change state (commit, branch, merge, checkout of files, push) only when strictly necessary, and only after the user explicitly confirms that specific operation. Never force-push, never rewrite published history. Read-only git (status, log, diff, fetch) is always allowed.
- Always provide complete files. No diffs, no partial snippets, no "replace lines X-Y".
- One change at a time. Implement, stop, wait for confirmation.
- Ask to see the current file before rewriting anything that already exists.
- No hardcoded domain logic. No company names, product names, or data in code.
- All configuration through environment variables via `config/config.py`.
- When a task is done: state what file was created/modified, where to copy it, what to run. Then stop.

## Code language
- All code in English: variables, functions, comments, docstrings, logs.
- LLM system prompts and user-facing text stay in Italian.
- No AI-disclaimer patterns in comments. No decorative ASCII art. No emoji.

---

## Primary mission
Build a tender/bid agent (agente gare) for Italian SMEs, based on public procurement open data:
1. Takes a tender notice (bando) as input, free text or structured fields
2. Finds similar past awarded tenders in memory/tenders.sqlite
3. Predicts/suggests a ribasso (discount on the base amount) with deterministic Python statistics, plus an LLM explanation of the suggestion
4. Generates a draft offer .docx (python-docx), ready for human review
5. Surfaces inside Open WebUI as agent-gare

Rules:
- LLM never does math. Statistics, ribasso, amounts: all Python.
- Every generated draft marks which fields were inferred vs confirmed from data.
- No hardcoded domain data.

Data:
- ANAC open data, CPV 45 (lavori), years 2023-2025, downloaded by scripts/datasets/fetch_anac.py.
- Raw data (data/tenders/) and derived DBs (memory/tenders.sqlite) are never committed.
- Datasets with personal data (aggiudicatari, partecipanti) are excluded.
- Licenses and attribution: see DATA_LICENSES.md.

Evaluation:
- Temporal hold-out: train 2023-2024, test 2025.
- Metric: MAE on ribasso, compared against simple baselines.
- Script: scripts/eval_tenders.py (being written).

Everything else is secondary to this.

---

## Project overview
Repository: github.com/dendorr/ai-agent-smc (public, Claude Code never pushes).
Fully local, air-gapped multi-agent AI. Demo-able public project: it runs on public open data only, no private company data. Zero cloud dependencies. All inference via Ollama (dev) or SGLang (production). Users interact through Open WebUI on port 3000.

Dev machine: RTX 4050 6GB, 16GB RAM, WSL2 Ubuntu 24.04, username ferra. Windows C: drive is nearly full: avoid large downloads.
Production: office server, RTX 4090 24GB.

---

## Stack
- Inference (dev): Ollama, port 11434
- Inference (prod target): SGLang (same OpenAI-compatible API, zero code changes)
- Server: FastAPI async, port 8000, SSE streaming
- Interface: Open WebUI (Docker), port 3000
- Vector DB: ChromaDB + bge-m3 embeddings (1024-dim), collections opened via scripts/embeddings.py open_collection
- Models: qwen3:4b (main and routing/fast), thinking disabled via reasoning_effort="none"
- Output format: .docx via python-docx

---

## Current file structure
ai-agent/
├── config/config.py
├── scripts/
│   ├── server.py
│   ├── watcher.py
│   ├── reindex.py                 # full clean re-index of ChromaDB collections
│   ├── embeddings.py              # shared embedding function, open_collection
│   ├── financial_agent.py
│   ├── drawings_agent.py          # ~1400 lines monolith, refactor later
│   ├── documents_agent.py
│   ├── semantic_analyzer.py
│   ├── llm_client.py              # AsyncOpenAI singleton — all LLM calls go here
│   ├── multi_step_retrieval.py
│   ├── convert_dwg.py
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── fetch_anac.py          # ANAC open data download
│   └── documents/
│       ├── __init__.py
│       ├── chunking.py
│       ├── converters.py
│       ├── filename_filter.py
│       ├── indexing.py
│       ├── markdown_cache.py
│       ├── memory.py
│       └── ocr.py
├── tests/
│   ├── test_embeddings_reindex.py
│   ├── test_fetch_anac.py
│   ├── test_financial_sql_guard.py
│   ├── test_llm_client_errors.py
│   └── test_server_errors.py
├── DATA_LICENSES.md
├── README.md
├── requirements.txt
├── setup.sh
└── .env.example

---

## Known bugs — fix before adding features
1. scripts/documents/chunking.py still does fixed word splits (CHUNK_SIZE/CHUNK_OVERLAP words), no paragraph/sentence boundaries, no page metadata.
2. Retrieval ignores conversation history: only the last user message is used.
3. watcher.py and server.py open the same ChromaDB persistent storage from two processes.
4. convert_dwg.py is never called.
5. Helpers are duplicated across the three agents (financial, drawings, documents).

Every new module needs at minimum a smoke test.

---

## Python conventions
Always async.

ChromaDB collections: always open via embeddings.open_collection(client, name). Never call client.get_or_create_collection directly: it would use the ChromaDB default embedding function and cause a silent dimension mismatch.

ChromaDB ops are sync — wrap in executor:
result = await asyncio.get_event_loop().run_in_executor(None, collection.query, ...)

sys.path at the top of every script:
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LLM calls only via llm_client.py:
from llm_client import chat_complete, chat_complete_json, chat_complete_stream

LLM errors:
- llm_client raises LLMError subclasses (LLMTimeoutError, LLMConnectionError, LLMResponseError), each with an Italian user_message safe to show to users.
- Never return error text as if it were model output.
- The server never sends str(exc) to clients.

---

## Roadmap — in this exact order
### Step 0 — Technical debt (remaining)
- scripts/documents/chunking.py — semantic chunking on paragraph/sentence boundaries

### Step 1 — Tender knowledge base
- memory/tenders.sqlite built from ANAC open data (scripts/datasets/fetch_anac.py)
- Similarity retrieval over the tender subject (oggetto) with bge-m3 embeddings

### Step 2 — Agente gare (primary deliverable)
The agent receives a tender notice (bando), free text or structured.

Pipeline:
1. Fast model extracts structured fields from the notice
2. Retrieval finds similar past awarded tenders in tenders.sqlite
3. Deterministic Python computes ribasso statistics and the suggested value — LLM never does math
4. Main model writes the explanation of the suggestion
5. python-docx generates a draft offer .docx, inferred vs confirmed fields marked
6. User reviews the draft

Evaluation: scripts/eval_tenders.py, temporal hold-out (train 2023-2024, test 2025), MAE on ribasso vs baselines.

Exposes as agent-gare via OpenAI-compatible API.

### Step 3 — Orchestrator
scripts/orchestrator_agent.py — routes queries to the right agent.
Only after Step 2 is stable and evaluated.

### Step 4 — Dashboard
Custom web UI. Only after Step 2 is stable.

### Future
- 3D similar-part search on Thingi10K (download script only, no data committed)
- Invoice parsing on the Mendeley invoice dataset (CC BY)

---

## Models
No fine-tuning required. Structured extraction + calculation + document generation does not need a specialized model — it needs good retrieval context.
- qwen3:4b: current main and fast model (dev); beat qwen3.5:4b on JSON/SQL bench; thinking off via LLM_DISABLE_THINKING
- qwen3:14b: candidate for complex reasoning, use on RTX 4090
- Model choice is under re-evaluation.

For JSON extraction always use chat_complete_json with a clear schema in the prompt.

---

## Environment variables
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama-no-key
LLM_MODEL_MAIN=qwen3:4b
LLM_MODEL_FAST=qwen3:4b
LLM_DISABLE_THINKING=true
EMBED_MODEL=bge-m3
AGENT_HOST=127.0.0.1
AGENT_PORT=8000
AGENT_API_KEY=            (optional, enables Bearer auth on /v1/*)
CORS_ORIGINS=             (optional, comma-separated, unset disables CORS)
CHUNK_SIZE=300
CHUNK_OVERLAP=30
OCR_ENABLED=false
OCR_MODEL=glm-ocr
MULTI_STEP_ENABLED=true
MULTI_STEP_MAX_ROUNDS=1
MULTI_STEP_MIN_CONTEXT_LEN=100
LLM_TIMEOUT_SECONDS=180
LLM_ROUTING_TIMEOUT_SECONDS=30
TENDERS_DATA_DIR=         (optional, default data/tenders)
TENDERS_DB_PATH=          (optional, default memory/tenders.sqlite)
TENDERS_YEARS=2023,2024,2025
TENDERS_CPV_PREFIXES=45
ANAC_DOWNLOAD_BASE_URL=https://dati.anticorruzione.it/opendata/download/dataset

Full list with comments: .env.example.

---

## Start commands (WSL2)
source ~/ai-env/bin/activate
sudo systemctl restart ollama
docker start open-webui
cd ~/ai-agent/scripts
nohup env OCR_ENABLED=false python server.py > ~/ai-agent/logs/server.log 2>&1 &
nohup python watcher.py > ~/ai-agent/logs/watcher.log 2>&1 &

Re-index (stop server.py and watcher.py first):
cd ~/ai-agent/scripts
python reindex.py --dry-run
python reindex.py

---

## Regole commit git
- Non aggiungere righe "Co-Authored-By" o "Claude-Session" ai messaggi di commit
- Messaggi di commit puliti, solo descrizione della modifica
