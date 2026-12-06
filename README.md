# AI Agent SMC: local tender assistant on ANAC open data

[![tests](https://github.com/dendorr/ai-agent-smc/actions/workflows/tests.yml/badge.svg)](https://github.com/dendorr/ai-agent-smc/actions/workflows/tests.yml)

A fully local assistant that reads an Italian public works tender notice (bando), retrieves similar
past awards from ANAC open data and suggests an award discount (ribasso) with a range and the
resulting offer amount. Every number is computed in Python; the LLM only extracts fields and
explains, and the output is a .docx draft offer for human review.

## Results

Temporal hold-out on public works tenders (CPV division 45). Train: awards from 2023-2024
(n = 35,492). Test: 2025 (n = 10,556). Target: ribasso in percentage points. Hyperparameters were
tuned only on a 2023 -> 2024 validation split inside the train years; the test year was evaluated
once. Source: `memory/eval_tenders.json`, written by `scripts/eval_tenders.py`.

| Method | What it predicts | MAE [95% CI] | MedAE | within ±3 pt | within ±5 pt |
|---|---|---:|---:|---:|---:|
| global | median of all train rows | 8.76 [8.62-8.90] | 7.61 | 17.6% | 30.6% |
| group | median by CPV prefix x region, with backoff | 7.85 [7.73-7.98] | 6.36 | 23.9% | 39.5% |
| knn | k = 20 nearest by log(amount) within CPV-3 (+ procedure) | 8.73 [8.59-8.87] | 7.38 | 21.0% | 34.7% |
| sem-knn | median of k = 100 nearest by bge-m3 cosine on the subject | 8.30 [8.17-8.44] | 7.06 | 20.9% | 35.6% |
| hybrid | semantic top-200 pool reweighted by CPV, region, procedure, amount; weighted median of top 50 | 7.45 [7.33-7.58] | 6.00 | 26.1% | 42.6% |
| **gbm** | gradient boosting (absolute error) on notice-time features + hybrid neighbour statistics | **6.64 [6.53-6.77]** | **5.16** | **32.1%** | **48.8%** |
| gbm-nocrit | gbm without the award criterion feature | 7.01 [6.89-7.14] | 5.49 | 29.7% | 46.4% |

CIs come from a paired bootstrap of test rows (1,000 resamples, same resamples for every method).
Paired MAE differences: gbm - hybrid = -0.81 [-0.89, -0.73]; gbm - group = -1.21 [-1.30, -1.12].

MAE by base amount band:

| Method | < 150k (n=848) | 150k-1M (n=7,548) | 1M-5.38M (n=1,919) | > 5.38M (n=241) |
|---|---:|---:|---:|---:|
| global | 9.06 | 8.54 | 9.49 | 8.82 |
| group | 9.03 | 7.71 | 7.86 | 8.18 |
| knn | 8.45 | 8.59 | 9.34 | 9.27 |
| sem-knn | 8.64 | 8.09 | 8.90 | 8.90 |
| hybrid | 7.68 | 7.34 | 7.68 | 8.39 |
| **gbm** | **7.24** | **6.59** | **6.51** | **7.44** |
| gbm-nocrit | 7.34 | 6.96 | 6.98 | 7.81 |

Notes:

- **Features are known at notice time only.** CPV (2, 3 and 5 digits), region, legal nature of the
  contracting authority, procedure type, award criterion, log base amount, share of safety costs,
  publication month, framework-agreement flag, hybrid neighbour median / p25 / p75 and top
  similarity, CPV x region group baseline, and 16 PCA components of the subject embedding.
- **Leakage controls.** On the training set each row's own lot and its sibling lots (same authority,
  same publication date) are removed from its neighbour pool; the group baseline is computed
  out-of-fold with siblings kept in the same fold; category encoders and PCA are fitted on train
  only; a test asserts that post-award fields (`ribasso`, `n_offerte`, `importo_aggiudicazione`,
  `data_aggiudicazione`) never enter the feature list.
- **Award criterion caveat.** The criterion is stated in the notice by law, but ANAC publishes it
  with the award record, and it is missing for 40% of 2024 rows. Without it (gbm-nocrit, 7.01) the
  model still beats hybrid (7.45).
- **What drives the model.** Top permutation importances on the validation split: region (0.63),
  criterion (0.47), hybrid neighbour median (0.47), procedure type (0.41); then log amount and CPV-5.
- **Limits.**
  - The typical error is about 6.6 points of ribasso and single cases can miss by more than 10.
    The p25-p75 range shown to the user is often wide and should be read together with the point
    estimate.
  - Ribasso depends on things not in the data (bidders, local market, the detail of the criterion).
  - ANAC data quality: 2023 has an outsized volume (25,255 awards vs 10,237 in 2024), consistent
    with a rush of procedures before D.Lgs. 36/2023 took effect; after the switch to digital
    procurement in 2024 many awards have a missing or zero ribasso (only 0 < ribasso < 100 is kept);
    110 ribassi encoded as fractions (0.12 for 12%) are rescaled only when the awarded amount
    confirms it; awards are reported late, so the latest year is under-represented.

## Example

Input pasted into Open WebUI (fictional authority):

```text
Comune di Valfiorita (Toscana). Procedura aperta per manutenzione straordinaria della scuola
primaria: rifacimento copertura ed efficientamento energetico. CPV 45261210-9. Importo a base di
gara € 850.000,00, di cui oneri della sicurezza non soggetti a ribasso € 25.000,00.
Criterio di aggiudicazione: minor prezzo.
```

Answer, in the format produced by `tenders_agent.answer` (numbers illustrative, list trimmed):

```text
Il ribasso suggerito dal modello statistico è 14,20%, vicino alla mediana di 12,85% delle 50 gare
simili. L'intervallo tipico va da 8,40% a 19,10%, quindi la dispersione è ampia. Il riferimento per
CPV e regione è 13,70%. La natura giuridica dell'ente non è disponibile.

Dati del bando:
- Oggetto: manutenzione straordinaria della scuola primaria [confermato]
- CPV: 45261210-9 [confermato]
- Importo a base d'asta: € 850.000,00 [confermato]
- Oneri della sicurezza: € 25.000,00 [confermato]
- Regione: TOSCANA [confermato]
- Tipo di procedura: PROCEDURA APERTA [confermato]
- Criterio di aggiudicazione: OFFERTA ECONOMICAMENTE PIÙ VANTAGGIOSA: CRITERIO DEL MINOR PREZZO [confermato]
- Stazione appaltante: Comune di Valfiorita [confermato]
- Natura giuridica dell'ente: - [mancante]
Campi non confermati: Natura giuridica dell'ente (mancante)
Statistiche su 50 gare simili:
- Ribasso suggerito (modello): 14,20%
- Mediana gare simili: 12,85% (su 50 gare simili)
- Intervallo tipico (25°-75° percentile): 8,40% - 19,10%
- Riferimento per CPV e regione (mediana del gruppo): 13,70%
- Importo offerta suggerito: € 732.850,00
Le 5 gare simili più rilevanti:
1. RIFACIMENTO COPERTURA SCUOLA ... | COMUNE DI ... | 2024 | € 790.000,00 | ribasso 13,12%
2. ...

Bozza di offerta salvata in: output/offerte/offerta_20261206_101500_a1b2c3.docx
```

Fields are `confermato` when found in the notice text, `dedotto` when returned by the model but not
found verbatim (the authority's legal nature is always looked up in the data, never confirmed), and
`mancante` when absent. Offer amount: `(base - safety) x (1 - ribasso/100) + safety`, i.e.
825,000 x 0.858 + 25,000 = 732,850.00 here. The .docx repeats the field table with the same marks,
the suggestion, the similar tenders and the explanation, under a "non vincolante" banner.

## How it works

```mermaid
flowchart TD
    A[Bando text] --> B[Fast LLM: JSON field extraction]
    B --> C[Python validation<br/>confermato / dedotto / mancante]
    C --> D[Hybrid retrieval<br/>bge-m3 top-200 pool, reweighted by CPV-3, region, procedure, amount]
    D --> E{gbm model available?}
    E -- yes --> F[gbm point estimate]
    E -- no --> G[Hybrid weighted median]
    F --> H[Python statistics<br/>median, p25-p75, group baseline, offer amount]
    G --> H
    H --> I[Main LLM: explanation from context only]
    I --> J{Numeric guard:<br/>number not in context?}
    J -- yes --> K[Templated explanation]
    J -- no --> L[LLM explanation kept]
    K --> M[python-docx draft]
    L --> M
    M --> N[FastAPI, OpenAI-compatible API, model agent-gare]
    N --> O[Open WebUI]
```

The agent reuses the evaluation code (`semantic_pool`, `hybrid_features`, `hybrid_select`,
`weighted_quantile`, the gbm feature builders), so what is measured is what runs. At inference all
years are history and tuned parameters are read from `memory/eval_tenders.json`. The gbm model is
fitted on all rows and cached with joblib in `memory/tenders_gbm.joblib`, keyed by a hash of the
database and embedding file timestamps, embedding model, parameters, feature list and row count; a
stale or unreadable cache is refitted. If the model cannot be loaded or fitted, the hybrid median
is the suggestion.

| File | Role |
|---|---|
| `scripts/datasets/fetch_anac.py` | Download ANAC zips (resumable, sha256 manifest), filter, join, write `memory/tenders.sqlite` |
| `scripts/datasets/embed_tenders.py` | Embed tender subjects with bge-m3 into `memory/tenders_emb.npz` (resumable) |
| `scripts/eval_tenders.py` | Temporal hold-out evaluation, tuning, bootstrap CIs; writes `memory/eval_tenders.json` |
| `scripts/tenders_agent.py` | `agent-gare`: extraction, retrieval, gbm, statistics, explanation, .docx |
| `scripts/server.py` | FastAPI, OpenAI-compatible `/v1/models` and `/v1/chat/completions`, SSE streaming |
| `scripts/llm_client.py` | Single async client for every LLM call, typed errors |
| `config/config.py` | All configuration from environment variables / `.env` |

## Design principles

- **Local and air-gapped.** No cloud calls at inference. Ollama in development; any
  OpenAI-compatible server (SGLang, vLLM) behind the same `LLM_BASE_URL` in production.
- **The LLM never computes.** Ribasso, percentiles, baselines and the offer amount are Python. An
  explanation containing any number not present in the context is replaced by a template.
- **Provenance on every field**, in the chat answer and in the .docx. A missing field also disables
  its weight in retrieval, so it cannot reward neighbours that miss it too.
- **Typed LLM errors.** `llm_client.py` raises `LLMTimeoutError`, `LLMConnectionError`,
  `LLMResponseError` (all `LLMError`, each with a safe Italian user message); the agent falls back
  to the template. The server never sends exception text to clients.
- **Network exposure.** Binds to `127.0.0.1` by default; optional Bearer auth via `AGENT_API_KEY`;
  the server refuses to start on a non-loopback host without a key.
- **No personal data.** The ANAC datasets that identify economic operators and people
  (`aggiudicatari`, `partecipanti`) are never downloaded.
- **Raw data never committed.** `data/`, `memory/` and `*.sqlite` are gitignored.

## Quickstart

Requires Python 3.12, Ollama and Docker. Commands run from the repository root (`setup.sh` does the
system packages and virtualenv in one step).

```bash
python3.12 -m venv ~/ai-env && source ~/ai-env/bin/activate
pip install -r requirements.txt
ollama pull qwen3:4b && ollama pull bge-m3
cp .env.example .env                      # COMPANY_NAME / ADDRESS / VAT_NUMBER fill the .docx header

python scripts/datasets/fetch_anac.py     # ~740 MB download, ~6 min -> memory/tenders.sqlite
python scripts/datasets/embed_tenders.py  # ~15 min on an RTX 4050 -> memory/tenders_emb.npz
python scripts/eval_tenders.py            # ~4 min -> results table, memory/eval_tenders.json

cd scripts && python server.py            # http://127.0.0.1:8000
```

Open WebUI:

```bash
docker run -d -p 3000:8080 --add-host=host.docker.internal:host-gateway \
  -v open-webui:/app/backend/data --name open-webui ghcr.io/open-webui/open-webui:main
```

At http://localhost:3000 add an OpenAI connection to `http://host.docker.internal:8000/v1` (plus
`AGENT_API_KEY` if set), select `agent-gare` and paste a bando. Drafts go to `output/offerte/`
(`OFFERS_OUTPUT_DIR`). Open WebUI background tasks (titles, tags, follow-ups) are passed through to
the fast model, so no extra config is needed.

Tests (no Ollama or data needed, also run in CI):

```bash
python -m pytest -q tests     # 148 passed
```

## Hardware and models

- Development: laptop with RTX 4050 6 GB, WSL2 Ubuntu 24.04 with 8 GB of RAM assigned, Ollama.
- Production target: server with RTX 4090 24 GB.
- `qwen3:4b` for both extraction and explanation, thinking disabled (`LLM_DISABLE_THINKING=true`).
  In a local benchmark it matched or beat `qwen3.5:4b` and `qwen2.5:7b` on JSON extraction, ran
  about 5x faster than the 7B model and fits in 6 GB of VRAM next to `bge-m3`. Larger models (for
  example `qwen3:14b`) are a configuration change.
- Warmup with a cached gbm model: about 2 s and ~630 MB RSS for 46,048 tender rows.

## Data and licenses

ANAC open data (https://dati.anticorruzione.it/opendata): `cig-YYYY`, `aggiudicazioni`,
`stazioni-appaltanti`. Contains data from ANAC, © Autorità Nazionale Anticorruzione. License assumed
CC BY-SA 4.0 (not yet confirmed; some catalogues list CC BY 4.0). Details and personal-data policy:
[DATA_LICENSES.md](DATA_LICENSES.md).

## Other agents

The same server exposes earlier agents over company documents indexed into ChromaDB by
`scripts/watcher.py`: `agent-documents` (PDF, Office, Markdown, optional OCR), `agent-financial`
(spreadsheets loaded into SQLite, model-generated SQL parsed with sqlglot, SELECT only, read-only
connection) and `agent-drawings` (DXF, STL, IFC). They need their own data under `data/` and are
not required for `agent-gare`.

## Roadmap

- Conversation-aware retrieval: refine a suggestion across follow-up messages.
- Semantic chunking for the document agents.
- TED (EU) notices as input for above-threshold tenders.
- Orchestrator routing queries across agents.

## License

No open-source license has been selected yet. The code is source-available for portfolio and
demonstration purposes; all rights reserved. Third-party data keeps its own license.

## Sintesi in italiano

Assistente per gare d'appalto di lavori pubblici, completamente locale. Dato il testo di un bando,
estrae i dati principali segnando ciascuno come confermato, dedotto o mancante, cerca gare simili
già aggiudicate negli open data ANAC e suggerisce un ribasso con intervallo tipico e importo
dell'offerta. Tutti i calcoli sono in Python: il modello linguistico estrae e spiega soltanto, e una
spiegazione con numeri assenti dai dati viene scartata. Il risultato è una bozza di offerta in .docx
da verificare, non vincolante. Sul 2025 (10.556 gare, mai usate per la scelta dei parametri) il
modello gbm sbaglia in media di 6,64 punti di ribasso, contro 7,45 del metodo a vicini ibrido e
7,85 del riferimento per CPV e regione; senza il criterio di aggiudicazione l'errore è 7,01. I
singoli casi possono comunque discostarsi di oltre 10 punti. Nessun dato personale (aggiudicatari,
partecipanti) viene scaricato e nessun dato grezzo è incluso nel repository.
