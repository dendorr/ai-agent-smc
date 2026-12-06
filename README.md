# AI Agent SMC: local tender assistant on ANAC open data

A fully local, air-gapped assistant that helps Italian SMEs bid on public works tenders. Given the
text of a tender notice (bando), it extracts the key fields, retrieves similar past awarded tenders
from ANAC public procurement open data, and suggests a ribasso (award discount) with a typical range
and the resulting offer amount. The LLM only extracts fields and explains the result; every number
is computed in Python. The output is a draft offer in .docx, marked as non-binding and meant for
human review. It is served as `agent-gare` through an OpenAI-compatible API and used from Open WebUI.

## Results

Temporal hold-out on public works tenders (CPV division 45): train on awards from 2023-2024
(n = 35,492), test on 2025 (n = 10,556). Target: ribasso in percentage points. Source:
`memory/eval_tenders.json`, produced by `scripts/eval_tenders.py`.

| Method | What it predicts | MAE | MedAE | within ±3 pt | within ±5 pt |
|---|---|---:|---:|---:|---:|
| global | median of all train rows | 8.76 | 7.61 | 17.6% | 30.6% |
| group | median by CPV prefix x region, with backoff | 7.85 | 6.36 | 23.9% | 39.5% |
| knn | k = 20 nearest by log(amount) within CPV-3 (+ procedure) | 8.73 | 7.38 | 21.0% | 34.7% |
| sem-knn | median of k = 100 nearest by bge-m3 cosine on the subject | 8.30 | 7.06 | 20.9% | 35.6% |
| **hybrid** | top-200 semantic pool, metadata reweighting, weighted median of top 50 | **7.45** | **6.00** | **26.1%** | **42.6%** |

MAE by base amount band:

| Method | < 150k (n=848) | 150k-1M (n=7,548) | 1M-5.38M (n=1,919) | > 5.38M (n=241) |
|---|---:|---:|---:|---:|
| global | 9.06 | 8.54 | 9.49 | 8.82 |
| group | 9.03 | 7.71 | 7.86 | **8.18** |
| knn | 8.45 | 8.59 | 9.34 | 9.27 |
| sem-knn | 8.64 | 8.09 | 8.90 | 8.90 |
| hybrid | **7.68** | **7.34** | **7.68** | 8.39 |

Protocol. The sem-knn and hybrid hyperparameters are chosen by grid search on a validation split
inside the train years (2023 -> 2024) only. The test year is evaluated once, with the tuned
parameters and the full 2023-2024 train set. Selected hybrid parameters: k = 50, w_cpv = 1,
w_reg = 3, w_proc = 1, w_imp = 1, beta = 0 (validation MAE 8.11).

### Limits, stated plainly

- The gain over the simple group baseline is about 0.4 points of MAE (7.85 -> 7.45). Useful, not
  dramatic: ribasso is noisy and depends on things not in the data (number of bidders' strategies,
  local market, award criterion details).
- Semantic similarity alone (sem-knn, 8.30) is worse than the CPV x region group median. The
  embedding helps only as a candidate pool that metadata then reweights.
- The p25-p75 range shown to the user is often wide. The point estimate should be read together
  with it, not alone.
- Above the EU works threshold (> 5.38M euro, n = 241) the hybrid method is worse than the group
  baseline (8.39 vs 8.18).
- ANAC data quality:
  - 2023 has an outsized volume (25,255 ingested awards vs 10,237 in 2024), consistent with a rush
    of procedures before D.Lgs. 36/2023 took effect.
  - After the switch to digital procurement in 2024, many awards have a missing or zero ribasso;
    only rows with 0 < ribasso < 100 are kept.
  - Some ribasso values are encoded as fractions (0.12 for 12%). `fetch_anac.py` rescales them only
    when the awarded amount confirms the reading (110 rows in the current build).
  - Awards are reported late, so the most recent year is under-represented at any given time.

## Architecture

```mermaid
flowchart TD
    A[Bando text from the user] --> B[LLM extraction, JSON]
    B --> C[Python normalisation and validation<br/>each field marked confermato / dedotto / mancante]
    C --> D[Hybrid retrieval<br/>bge-m3 semantic pool, top 200<br/>reweighted by CPV-3, region, procedure, log amount]
    D --> E[Python statistics<br/>weighted median, p25-p75, group baseline, offer amount]
    E --> F[LLM explanation from context only]
    F --> G{Numeric guard:<br/>any number not in the context?}
    G -- yes --> H[Templated explanation]
    G -- no --> I[LLM explanation kept]
    H --> J[python-docx draft offer]
    I --> J
    J --> K[OpenAI-compatible API, FastAPI, model agent-gare]
    K --> L[Open WebUI]
```

Main files:

| File | Role |
|---|---|
| `scripts/datasets/fetch_anac.py` | Download ANAC zips (resumable, sha256 manifest), filter, join, write `memory/tenders.sqlite` |
| `scripts/datasets/embed_tenders.py` | Embed tender subjects with bge-m3 into `memory/tenders_emb.npz` (resumable) |
| `scripts/eval_tenders.py` | Temporal hold-out evaluation and hyperparameter tuning, writes `memory/eval_tenders.json` |
| `scripts/tenders_agent.py` | `agent-gare`: extraction, retrieval, statistics, explanation, .docx draft |
| `scripts/server.py` | FastAPI server, OpenAI-compatible `/v1/models` and `/v1/chat/completions`, SSE streaming |
| `scripts/llm_client.py` | Single async client for every LLM call, typed errors |
| `config/config.py` | All configuration from environment variables / `.env` |

The agent reuses the exact scoring functions of the evaluation (`semantic_pool`, `hybrid_features`,
`hybrid_select`, `weighted_quantile`), so what is measured is what runs. At inference time all years
are history, and the tuned parameters are read from `memory/eval_tenders.json` (neutral defaults if
the evaluation has not been run).

## Design principles

- **Local and air-gapped.** No cloud calls at inference. Ollama in development; in production any
  OpenAI-compatible server (SGLang, vLLM) behind the same `LLM_BASE_URL`, with no code changes.
- **The LLM never computes.** Ribasso, percentiles, group baseline and offer amount (safety costs
  excluded from the discount and added back) are plain Python. The explanation is checked against
  the context: if it contains any number that is not in the context, it is discarded and a
  templated sentence is used instead.
- **Provenance on every field.** Each extracted field is `confermato` (found in the bando text),
  `dedotto` (returned by the model but not found verbatim) or `mancante`. A missing field also
  disables its weight in retrieval, so it cannot reward neighbours that miss it too. The marks are
  shown in the chat answer and in the .docx.
- **Typed LLM errors.** `llm_client.py` raises `LLMTimeoutError`, `LLMConnectionError`,
  `LLMResponseError` (all `LLMError`); the agent falls back to the template on failure.
- **Read-only, validated SQL** in the financial agent: model-generated SQL is parsed with sqlglot,
  only SELECT is allowed, and it runs on a read-only SQLite connection.
- **Network exposure.** The server binds to `127.0.0.1` by default. Optional Bearer auth via
  `AGENT_API_KEY`; the server refuses to start on a non-loopback host without a key.
- **No personal data.** The ANAC datasets that identify economic operators and people
  (`aggiudicatari`, `partecipanti`) are never downloaded. Only tender-level and contracting
  authority data is used.
- **Raw data never committed.** `data/`, `memory/` and `*.sqlite` are gitignored; only the code that
  downloads and transforms the data is published.

## Quickstart

Requires Python 3.12, Ollama, and Docker for Open WebUI. Commands run from the repository root.

```bash
python3.12 -m venv ~/ai-env
source ~/ai-env/bin/activate
pip install -r requirements.txt

ollama pull qwen3:4b
ollama pull bge-m3

cp .env.example .env          # set COMPANY_NAME, COMPANY_ADDRESS, COMPANY_VAT_NUMBER for the .docx header

python scripts/datasets/fetch_anac.py     # ~740 MB download, ~6 min; builds memory/tenders.sqlite
python scripts/datasets/embed_tenders.py  # ~15 min on an RTX 4050; builds memory/tenders_emb.npz
python scripts/eval_tenders.py            # prints the results table, writes memory/eval_tenders.json

cd scripts && python server.py            # http://127.0.0.1:8000
```

`setup.sh` installs system packages (Tesseract, Ollama) and the virtualenv in one step; its final
notes still list the older models, use the `ollama pull` commands above.

Open WebUI (Docker):

```bash
docker run -d -p 3000:8080 --add-host=host.docker.internal:host-gateway \
  -v open-webui:/app/backend/data --name open-webui ghcr.io/open-webui/open-webui:main
```

In Open WebUI, add an OpenAI connection with URL `http://host.docker.internal:8000/v1` (and the
`AGENT_API_KEY` if set), then select the model `agent-gare` and paste the text of a bando. Drafts
are saved to `output/offerte/` (`OFFERS_OUTPUT_DIR`).

Tests (no Ollama or data needed):

```bash
python -m pytest -q tests     # 130 passed
```

## Hardware tested

- Development: laptop with RTX 4050 6 GB, 16 GB RAM, WSL2 Ubuntu 24.04, Ollama.
- Production target: office server with RTX 4090 24 GB.

Model choice: `qwen3:4b` for both extraction and explanation, with thinking disabled
(`LLM_DISABLE_THINKING=true`). In a local benchmark it matched or beat `qwen3.5:4b` and
`qwen2.5:7b` on JSON extraction accuracy, ran about 5x faster than the 7B model, and fits in 6 GB of
VRAM next to the embedding model. Embeddings: `bge-m3` (multilingual, handles Italian tender
subjects). Larger models (for example `qwen3:14b`) are a configuration change on the 4090.

## Data and licenses

Tender data comes from the ANAC open data portal (https://dati.anticorruzione.it/opendata):
datasets `cig-YYYY`, `aggiudicazioni`, `stazioni-appaltanti`.

Contains data from ANAC, © Autorità Nazionale Anticorruzione. The license is assumed to be
CC BY-SA 4.0 (not yet confirmed against the portal; some catalogues list CC BY 4.0). See
[DATA_LICENSES.md](DATA_LICENSES.md) for details, what is and is not in this repository, and the
personal-data policy.

## Other agents

The same server exposes three earlier agents over company documents, indexed into ChromaDB by
`scripts/watcher.py`:

- `agent-documents` (`scripts/documents_agent.py`): question answering over general business
  documents (PDF, Office, Markdown), with optional OCR.
- `agent-financial` (`scripts/financial_agent.py`): spreadsheets and CSV loaded into SQLite;
  questions answered via model-generated SQL under the read-only guard described above.
- `agent-drawings` (`scripts/drawings_agent.py`): technical drawings and CAD files (DXF, STL, IFC;
  DWG via `scripts/convert_dwg.py`).

These agents need their own data under `data/` and are not required for `agent-gare`.

## Roadmap

- Semantic chunking for the document agents (paragraph and sentence boundaries).
- Conversation-aware retrieval: refine a suggestion across follow-up messages.
- TED (EU) notices as input for above-threshold tenders.
- 3D similar-part search (Thingi10K, download script only).
- Invoice parsing (Mendeley invoice dataset, CC BY).

## License

No open-source license has been selected yet. The code is source-available for portfolio and
demonstration purposes; all rights are reserved. Third-party data keeps its own license
(see above).

## Sintesi in italiano

Assistente per gare d'appalto di lavori pubblici, completamente locale. Dato il testo di un bando,
estrae i dati principali (oggetto, CPV, importo, oneri della sicurezza, regione, procedura, stazione
appaltante) segnando ciascuno come confermato, dedotto o mancante; cerca gare simili già aggiudicate
negli open data ANAC; suggerisce un ribasso (mediana pesata) con intervallo tipico e l'importo
dell'offerta. I calcoli sono tutti in Python, il modello linguistico estrae e spiega soltanto, e
una spiegazione con numeri non presenti nei dati viene scartata. Il risultato è una bozza di
offerta in .docx da verificare, non vincolante. Sul 2025 (10.556 gare) l'errore medio è di 7,45
punti di ribasso, contro 7,85 del riferimento per CPV e regione: un miglioramento reale ma
contenuto. Nessun dato personale (aggiudicatari, partecipanti) viene scaricato e nessun dato grezzo
è incluso nel repository.
