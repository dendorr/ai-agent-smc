# Bid Advisor

[![tests](https://github.com/dendorr/bid-advisor/actions/workflows/tests.yml/badge.svg)](https://github.com/dendorr/bid-advisor/actions/workflows/tests.yml)

Bid Advisor reads a public works tender notice, finds comparable past awards and suggests the
discount to offer on the base amount. It also gives the typical range and the resulting bid amount.
It runs fully locally, and the language model never computes a number.

The reference implementation uses Italian public procurement open data (ANAC, 46k awards,
2023-2025).

**Technical report:** [paper/paper.pdf](paper/paper.pdf) covers the data, method, leakage controls,
evaluation protocol and full results.

## Results

The model is evaluated on a temporal hold-out: it is trained on 2023-2024 awards (n = 35,492) and
tested once on 2025 (n = 10,556). Hyperparameters were tuned on a 2023 -> 2024 split inside the
training years. The error is the absolute error in percentage points of discount.

| Method | MAE [95% CI] | Median AE | Within ±5 pt |
|---|---:|---:|---:|
| Global median | 8.76 [8.62, 8.90] | 7.61 | 30.6% |
| Median by CPV × region | 7.85 [7.73, 7.98] | 6.36 | 39.5% |
| Semantic kNN (k = 100) | 8.30 [8.17, 8.44] | 7.06 | 35.6% |
| Hybrid kNN | 7.45 [7.33, 7.58] | 6.00 | 42.6% |
| **Gradient boosting** | **6.31 [6.20, 6.42]** | **4.67** | **52.5%** |

The confidence intervals come from a paired bootstrap with 1,000 resamples. Gradient boosting
improves on hybrid kNN by 1.14 points [1.05, 1.24]. All features are known when the notice is
published, and a test fails if a post-award field enters the feature set.

## How it works

```mermaid
flowchart LR
    A[Notice text] --> B[LLM: field<br/>extraction]
    B --> C[Validation and<br/>provenance]
    C --> D[Hybrid retrieval<br/>of past awards]
    D --> E[Gradient boosting<br/>+ statistics]
    E --> F[LLM: explanation<br/>+ numeric guard]
    F --> G[OpenAI-compatible API<br/>-> Open WebUI]
```

- **Extraction.** A small local LLM returns the notice fields as JSON. Python checks every field
  against the text and marks it *confirmed*, *inferred* or *missing*.
- **Retrieval.** A semantic pool built from bge-m3 embeddings of the subject is reweighted by CPV
  code, region, procedure type and amount.
- **Estimate.** Gradient boosting runs on notice-time features, neighbour statistics and the past
  discounts of the same contracting authority and province. If the model is unavailable, the
  weighted neighbour median is used instead. Percentiles and the bid amount are plain Python.
- **Numeric guard.** If the LLM's explanation contains any number that is not in the computed
  context, the explanation is replaced by a template.
- **Same code offline and online.** The agent imports its retrieval and feature code from the
  evaluation script, so what is measured is what runs.

## Example

The notice below describes a fictional municipality. The output is trimmed and translated: the
agent answers in the language of the notice.

```text
Input:  Municipality of Valfiorita (Tuscany). Open procedure, extraordinary maintenance of the
        primary school: roof replacement and energy efficiency. CPV 45261210-9. Base amount
        EUR 850,000.00, of which EUR 25,000.00 safety costs not subject to discount.
        Award criterion: lowest price.

Output: Suggested discount (model)      22.01%
        Median of 50 similar awards     11.89%
        Typical range (p25-p75)         3.90% - 19.56%
        CPV × region reference          14.91%
        Suggested bid amount            EUR 668,401.43
        Fields                          8 confirmed, 1 missing (authority legal nature)
        Similar awards                  top 5 with subject, authority, year, amount, discount
```

The model estimate can fall outside the neighbour range, as it does here. The typical error is
about 6.6 points, so the estimate and the range should be read together.

## Quickstart

You need Python 3.12, Ollama and Docker. A 6 GB GPU is enough.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3:4b && ollama pull bge-m3
cp .env.example .env

python scripts/datasets/fetch_anac.py     # download and build memory/tenders.sqlite (~6 min)
python scripts/datasets/embed_tenders.py  # embed award subjects (~15 min on an RTX 4050)
python scripts/eval_tenders.py            # evaluation and tuning (~4 min)
cd scripts && python server.py            # API on http://127.0.0.1:8000

docker run -d -p 3000:8080 --add-host=host.docker.internal:host-gateway \
  -v open-webui:/app/backend/data --name open-webui ghcr.io/open-webui/open-webui:main
```

Open http://localhost:3000 and add an OpenAI connection to `http://host.docker.internal:8000/v1`,
with `AGENT_API_KEY` if you set one. Then select `agent-gare` and paste a notice.

To run the tests (no models or data needed, also run in CI):

```bash
python -m pytest -q tests
```

## Project layout

| Path | Role |
|---|---|
| `scripts/datasets/fetch_anac.py` | Resumable download, filtering and join into SQLite |
| `scripts/datasets/embed_tenders.py` | bge-m3 embeddings of award subjects |
| `scripts/eval_tenders.py` | Baselines, hybrid kNN, gradient boosting, tuning, bootstrap |
| `scripts/tenders_agent.py` | Inference pipeline |
| `scripts/server.py` | FastAPI server, OpenAI-compatible, SSE streaming, optional Bearer auth |
| `scripts/llm_client.py` | Single async LLM client with typed errors |
| `paper/` | Technical report (LaTeX source and PDF) |

## Data and license

The data is ANAC open data (`cig`, `aggiudicazioni`, `stazioni-appaltanti`), © Autorità Nazionale
Anticorruzione. Datasets that identify companies or people are never downloaded, and raw data is
not committed. See [DATA_LICENSES.md](DATA_LICENSES.md).

The code is source-available for portfolio purposes; all rights reserved.
