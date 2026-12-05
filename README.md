# Multimodal RAG

Retrieval-augmented generation over an enterprise's own material: PDFs (including their
tables and figures), standalone images, CSV/Parquet tables and the SQL warehouse built
from them. Questions are routed to the engine that can answer them - document search,
text-to-SQL, visual search, or a multi-hop combination - and every answer is returned
with citation anchors pointing at the exact page, section, table or figure it came from.

Built with FastAPI, Docling, Qdrant, DuckDB, sqlglot, sentence-transformers and
rank_bm25. Anthropic and OpenAI are both supported for generation; with no API key the
system still ingests, retrieves and returns cited evidence.

**Measured, not assumed:** on 34 questions over a 54-page annual report, the cross-encoder
reranker is the only component with a clearly detectable effect (+27 to +38 points hit@1),
at a cost of ≈1.9 s per query on a T4 GPU. See [Evaluation](#evaluation-which-retrieval-components-actually-help).

---

## Quickstart

Runs entirely on your own machine, with no API key and no per-query cost, using a local
model through [Ollama](https://ollama.com):

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e .
brew install ollama && ollama pull qwen2.5:7b      # ~4.4 GB, one time
cp .env.example .env                               # then uncomment the local-model block
./run.sh                                           # starts Ollama, the API and the page
```

`./run.sh` opens `http://localhost:8501`. Drop a PDF, spreadsheet or image in, ask a
question, and the answer streams back with the page, section, table or figure it came
from. Ctrl+C stops everything it started.

The three lines to uncomment in `.env` for the local model:

```ini
LLM_PROVIDER=openai
LLM_MODEL=qwen2.5:7b
OPENAI_BASE_URL=http://localhost:11434/v1
```

Swap in `ANTHROPIC_API_KEY=sk-ant-…` instead for a hosted model and full multimodal
support - local models here read text only, and images are dropped with a note.

---

## Architecture

```
                    ┌──────────────────────── FastAPI (app/api) ────────────────────────┐
  PDF ┐             │  POST /api/v1/ingest      POST /api/v1/query      GET /health     │
  CSV ├─ upload ───▶│      │                          │  (JSON or SSE)                  │
  PNG ┘             └──────┼──────────────────────────┼─────────────────────────────────┘
                           ▼                          ▼
              ┌─ Ingestion (app/ingestion) ─┐   ┌─ Agent (app/agent) ────────────────────┐
              │ doc_loader    Docling: text, │   │ router    doc | sql | visual | hybrid  │
              │               tables, figures│   │ sql_agent live DDL ▸ SELECT ▸ validate │
              │ image_loader  Pillow + EXIF  │   │           ▸ execute ▸ 1-shot repair    │
              │ tabular_loader DuckDB + profile│ │ orchestrator  gather ▸ context ▸ answer│
              │ schema_indexer live DDL/keys │   │ context_builder  budgeted, cited,      │
              └───────────────┬──────────────┘   │                  base64 images        │
                              │                  └───────────────┬────────────────────────┘
                              ▼                                  ▼
              ┌─ Retrieval (app/retrieval) ─────────────────────────────────────────────┐
              │  Qdrant text collection (dense)   Qdrant visual collection (CLIP)       │
              │  BM25 index (on disk, per tenant)                                       │
              │      └─▶ Reciprocal Rank Fusion ─▶ cross-encoder rerank ─▶ top 5        │
              └─────────────────────────────────────────────────────────────────────────┘
                              │                                  │
                              ▼                                  ▼
              ┌─ SQL engine (app/sql_engine) ───┐   ┌─ Storage (DATA_DIR) ──────────────┐
              │ validator  sqlglot AST, SELECT  │   │ uploads/  extracted/  qdrant_storage/│
              │            only, LIMIT ≤ 100    │   │ analytics.duckdb   bm25_index.json  │
              │ executor   read-only DuckDB,    │   └─────────────────────────────────────┘
              │            no file access, 3 s  │
              └─────────────────────────────────┘
```

**Query flow.** Route → retrieve (dense + BM25 + CLIP, fused with RRF, reranked by a
cross-encoder) and/or compute (generated SQL, validated and sandboxed) → assemble a
token-budgeted multimodal context with citation anchors → generate a grounded answer.

**Defence in depth for generated SQL.** An LLM-written query passes an sqlglot AST check
(single statement, `SELECT` root, no writes/DDL/file functions anywhere in the tree,
`LIMIT` capped at 100), is regenerated from the parsed tree, re-checked, confirmed as a
single `SELECT` by DuckDB's own parser, and finally executed on a read-only connection
with `enable_external_access=false` and a 3-second interrupt.

---

## Evaluation: which retrieval components actually help?

Every retrieval component here - dense search, BM25, Reciprocal Rank Fusion, the cross-encoder
reranker, CLIP - is a design choice that costs latency and complexity. The ablation in
`app/evaluation/ablation.py` switches them on one at a time and measures what each adds.

**Setup.** 36 questions (34 answerable) over three sections of the Merck KGaA 2025 Annual Report
(54 pages, English, table-heavy): exact figures from tables, figures in running text, paraphrased
questions, German questions over English text, and two the documents cannot answer
([`samples/eval/`](samples/eval/)). The metric is whether a correct page is among the 5 passages
handed to the generator. Retrieval only - no LLM is involved. Run on a Colab T4 GPU with two text
embedding models: `all-MiniLM-L6-v2` (small, English-only) and `bge-m3` (multilingual).

| configuration (bge-m3) | hit@1 [95% CI] | hit@5 [95% CI] | median latency |
|---|---|---|---|
| dense | 0.676 [0.529, 0.824] | 0.912 [0.794, 1.000] | 44 ms |
| BM25 | 0.588 [0.412, 0.765] | 0.941 [0.853, 1.000] | 2 ms |
| dense + BM25 (RRF) | 0.647 [0.471, 0.794] | 0.941 [0.853, 1.000] | 45 ms |
| dense + BM25 + reranker | **0.912** [0.794, 1.000] | **1.000** [1.000, 1.000] | 1,919 ms |

Differences are tested question by question with a paired bootstrap; only intervals that exclude
zero are treated as real:

- **The reranker is the one component with a detectable effect in both setups**: +0.265 hit@1 with
  bge-m3 and +0.382 with MiniLM. With bge-m3 + reranker, every answerable question had a correct page
  in the top 5.
- **bge-m3 beats MiniLM for dense search** (+0.265 hit@1). MiniLM is English-only (0/4 German questions
  vs 4/4) and truncates the 1,500-character chunks at 256 tokens. **With the reranker in place, the
  embedding model no longer makes a detectable difference** (+0.029, one question).
- **Fusion's effect is mostly within noise** at this sample size. The one detectable case: BM25 rescues
  evidence a weak dense model misses (+0.118 hit@5 with MiniLM).
- **The reranker costs ≈1.9 s per query** after warm-up - about 40× the retrieval before it.

Limitations: 34 questions means one question is 2.9 points and only large effects are detectable;
one corpus in one domain; retrieval quality, not answer quality. Full tables, per-category results
and raw reports: [`results/ablation/`](results/ablation/).

Reproduce on Colab with [`notebooks/colab_ablation.ipynb`](notebooks/colab_ablation.ipynb), or locally:

```bash
python -m app.evaluation.ablation --workspace ablation-bge-m3 \
  --ingest samples/eval/merck-ar25-group-info.pdf samples/eval/merck-ar25-group-figures.pdf \
           samples/eval/merck-ar25-financial-statements.pdf \
  --cases samples/eval/merck_cases.json
python -m app.evaluation.compare_ablations results/ablation/minilm.json results/ablation/bge-m3.json
```

---

## Prerequisites

- **Python 3.11+** (developed and tested on 3.13; PyTorch and Docling do not yet publish
  3.14 builds)
- ~3 GB of disk for the virtual environment, plus model downloads on first use
- Optional: an Anthropic or OpenAI API key for answer generation

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -r requirements.txt
cp .env.example .env        # optional; every setting has a default
pytest -q                   # 568 tests, no API keys required
```

First use downloads the embedding models (`BAAI/bge-m3` ≈ 2.3 GB, `clip-ViT-B-32` ≈ 600 MB,
`BAAI/bge-reranker-large` ≈ 2.2 GB) and Docling's layout models. Set
`API_WARMUP_MODELS=true` to pay that cost at startup rather than on the first query.

**On a laptop**, those defaults are heavier than they need to be. This profile keeps
retrieval quality reasonable on CPU while cutting the download to about 100 MB:

```ini
TEXT_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu       # also avoids GPU contention with a local LLM on Apple silicon
RERANKER_ENABLED=false
PDF_DO_OCR=false           # digital-text PDFs gain nothing from it; measured 129 s → 46 s
API_WARMUP_MODELS=true
```

## Running the API

```bash
uvicorn app.main:app --reload
```

Interactive API docs are at `http://127.0.0.1:8000/docs`.

## Web page

A two-column page - files on the left, questions and answers on the right - ships with the
project. One command starts the API and the page together:

```bash
./run.sh
```

The API key is read once from the `.env` file next to `run.sh`; Ctrl+C stops both processes.
Ports can be changed with `API_PORT=9000 UI_PORT=8600 ./run.sh`. To run the two parts
separately instead:

```bash
uvicorn app.main:app --port 8090          # terminal 1: the API
streamlit run app/ui/streamlit_app.py     # terminal 2: the page
```

Everything you have ever indexed stays in the workspace, so the page asks you which
documents a question applies to: tick them in **Choose what to search** and only those
are searched (the API call sends their `doc_ids`). A file you have just added is ticked
for you, so the next question is about that file alone. **New chat** in the sidebar clears
the conversation and the selection, ready for a different document.

Streamlit opens `http://localhost:8501`. Drop in PDFs, spreadsheets or images on the left;
ask questions on the right and watch the answer stream in, with its sources, any SQL that
ran (and its results) and any retrieved images underneath. The sidebar shows whether the
API is reachable and whether answer generation is switched on, and lets you point the page
at a different API address.

> **One worker.** Embedded Qdrant allows a single client per storage directory, so run
> with `--workers 1`. For multiple workers, point `QDRANT_USE_EMBEDDED=false` at a Qdrant
> server.

---

## Configuration

Settings come from environment variables or `.env`; names match the fields in
`app/core/config.py` exactly. The most useful ones:

| Setting | Default | Purpose |
| --- | --- | --- |
| `DATA_DIR` | `data` | Root for uploads, extracted figures, DuckDB, Qdrant and the BM25 index. Stored paths are relative to it. |
| `API_V1_PREFIX` | `/api/v1` | Mount point for the API. |
| `CORS_ORIGINS` | `[]` | JSON list of allowed origins; empty disables CORS. |
| `UPLOAD_MAX_BYTES` | `209715200` | Upload size cap (200 MB), enforced while streaming. |
| `API_WARMUP_MODELS` | `false` | Load models at startup instead of on the first query. |
| `QDRANT_USE_EMBEDDED` | `true` | Embedded Qdrant under `DATA_DIR/qdrant_storage`; set `false` to use `QDRANT_HOST`/`QDRANT_PORT`. |
| `TEXT_EMBEDDING_MODEL` | `BAAI/bge-m3` | Dense text embeddings. |
| `IMAGE_EMBEDDING_MODEL` | `clip-ViT-B-32` | Shared image/text space for visual search. |
| `RERANKER_MODEL` / `RERANKER_ENABLED` | `BAAI/bge-reranker-large` / `true` | Cross-encoder reranking of fused candidates. |
| `RERANK_TOP_K` | `5` | Passages passed to the generator. |
| `RERANKER_MIN_SCORE` | unset | Optional score floor. See the note in `config.py`: the model's scores are not comparable across content types. |
| `VISUAL_TEXT_MIN_SCORE` | `0.28` | Minimum CLIP similarity for a text→image hit; calibrated for `clip-ViT-B-32`. |
| `RRF_K` / `FUSION_TOP_K` | `60` / `25` | Reciprocal Rank Fusion constant and candidate pool. |
| `CHUNK_MAX_CHARS` | `1500` | Maximum characters per text chunk. |
| `PDF_DO_OCR` | `true` | OCR scanned PDFs (adds ≈1 s per page). |
| `CONTEXT_TOKEN_BUDGET` | `8000` | Hard budget for the assembled prompt context. |
| `CONTEXT_MAX_IMAGES` | `4` | Images attached to one answer. |
| `SQL_ROW_LIMIT` / `SQL_EXECUTION_TIMEOUT_SECONDS` | `100` / `3` | Sandbox ceilings. Can be tightened, never raised. |
| `SQL_MEMORY_LIMIT` / `SQL_THREADS` | `1GB` / `2` | Resource caps for query execution. |
| `LLM_PROVIDER` | `auto` | `auto` (Anthropic if `ANTHROPIC_API_KEY`, else OpenAI), `anthropic`, `openai`, or `none`. |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | unset | Generation credentials. Without either, answers return retrieved evidence, clearly labelled. |
| `LLM_MODEL` | unset | Defaults to `claude-opus-5` for Anthropic; **required** for OpenAI or a local server. |
| `OPENAI_BASE_URL` | unset | Point the OpenAI-compatible client at a local server (e.g. `http://localhost:11434/v1` for Ollama). Content is then sent as plain text and structured output falls back to JSON parsing. |
| `LLM_THINKING` | `true` | Adaptive thinking on Anthropic models. |

See `.env.example` for the complete list.

---

## Ingestion

`POST /api/v1/ingest` takes a multipart upload plus an optional `tenant_id` form field
(default `default`). Supported: `.pdf`, `.csv`, `.tsv`, `.parquet`, `.png`, `.jpg`,
`.jpeg`, `.webp`.

> The examples below use port 8000, the `uvicorn` default. `./run.sh` puts the API on
> **8090** instead, so substitute that port when the page is what started it.

```bash
# PDF: text, tables and figures are extracted; figures are stored under data/extracted/
curl -X POST http://127.0.0.1:8000/api/v1/ingest \
  -F "file=@quarterly_report.pdf" -F "tenant_id=acme"

# CSV/Parquet: loaded into DuckDB, profiled, and the live schema is indexed for text-to-SQL
curl -X POST http://127.0.0.1:8000/api/v1/ingest \
  -F "file=@orders.csv" -F "tenant_id=acme"

# Image: profiled with Pillow and embedded with CLIP for visual search
curl -X POST http://127.0.0.1:8000/api/v1/ingest \
  -F "file=@network_topology.png" -F "tenant_id=acme"
```

```json
{
  "status": "success",
  "doc_id": "9f2c…",
  "filename": "orders.csv",
  "modality": "tabular",
  "chunks_created": 2,
  "tables_created": 1,
  "warnings": []
}
```

Re-ingesting the same file replaces its previous chunks rather than duplicating them.

---

## Querying

### JSON

```bash
curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H 'content-type: application/json' \
  -d '{"query": "What is the total order amount by region?", "tenant_id": "acme"}'
```

```json
{
  "answer": "EMEA totalled 420.50 and APAC 80.00 [SQL: result 1].",
  "route_taken": "sql_analytics",
  "sql_executed": "SELECT region, SUM(amount) AS total FROM orders GROUP BY region LIMIT 100",
  "sql_results": {"columns": ["region", "total"], "rows": [{"region": "EMEA", "total": 420.5}], "row_count": 2},
  "citations": [{"key": "S1", "kind": "sql", "anchor": "[SQL: result 1]"}],
  "retrieved_images": [],
  "warnings": [],
  "execution_time_ms": 412.8
}
```

Other fields accepted by the request body: `query_image_base64` (search by image),
`chat_history` (`[{"role": "user", "content": "…"}]`), `doc_ids`, `top_k`, `stream`.

### Streaming (SSE)

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/query \
  -H 'content-type: application/json' \
  -d '{"query": "What does the report say about EMEA renewals?", "stream": true}'
```

```
event: route
data: {"route": "doc_search", "classifier": "rules", "confidence": 0.8, "rationale": "…"}

event: sql
data: {"sql": "SELECT …", "row_count": 2, "corrected": false, "execution_time_ms": 3.1}

event: token
data: {"text": "Revenue grew "}

event: citations
data: {"citations": [{"key": "D1", "anchor": "[Doc: quarterly_report.pdf, Page 1, Section 1. Revenue Overview]"}], "images": []}

event: done
data: {"response": { … the full QueryResponse … }}
```

The event name is in the SSE `event:` field; `data:` carries only that event's payload.
`sql` appears only when a query ran.

### Listing and scoping

`GET /api/v1/documents` lists what is indexed, which is how the page builds its selector:

```bash
curl "http://127.0.0.1:8000/api/v1/documents?tenant_id=acme"
```

```json
{"documents": [
  {"doc_id": "7209…", "filename": "quarterly_report.pdf", "modality": "document", "chunks": 113, "pages": 68}
]}
```

Pass those ids back as `doc_ids` to answer from a subset instead of the whole workspace:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H 'content-type: application/json' \
  -d '{"query": "What do the tasks ask for?", "doc_ids": ["7209…"]}'
```

Omitting `doc_ids` searches everything; an empty list is rejected rather than silently
treated as "everything".

### Health

```bash
curl http://127.0.0.1:8000/api/v1/health
```

Reports Qdrant connectivity and collections, DuckDB table count, BM25 document count, and
the configured models and LLM provider - without loading any models.

---

## Tests and evaluation

```bash
pytest -q                          # everything (~50 s)
pytest -q -m "not docling"         # skip the real Docling PDF conversions
pytest -q -m "not models"          # skip tests that download embedding models
pytest tests/test_e2e_pipeline.py  # the end-to-end capstone
```

Tests need no API keys and no paid calls: generation is scripted and embeddings use
deterministic test models, while Docling, DuckDB, Qdrant, BM25, the SQL sandbox and
FastAPI all run for real.

### RAG-Triad benchmark

`app/evaluation/benchmark.py` scores the pipeline against golden cases on three metrics:

| Metric | Meaning | Default threshold |
| --- | --- | --- |
| Context precision (and recall) | Share of cited chunks that were expected | 0.5 |
| Groundedness | Share of claims supported by the assembled context; every number in a claim must appear in it | 0.7 |
| Answer relevance | Token F1 against the reference answer | 0.3 |

```bash
# ingest your corpus first, then:
python -m app.evaluation.benchmark --tenant-id acme
python -m app.evaluation.benchmark --cases my_cases.json --output data/eval_results.json
python -m app.evaluation.benchmark --llm-judge     # model-assisted claim verification
```

The report is written to `DATA_DIR/eval_results.json` and printed as a table; the command
exits non-zero when a threshold is missed, so it can gate CI. Metrics are lexical by
default (no API calls); `--llm-judge` upgrades groundedness to model-verified claims.

---

## Project layout

```
app/
  api/          FastAPI routes, request/response schemas, DI singletons
  agent/        router, text-to-SQL agent, orchestrator, context builder, LLM clients
  retrieval/    Qdrant store, BM25 index, RRF fusion, cross-encoder reranker
  sql_engine/   sqlglot AST validator, sandboxed async executor
  ingestion/    Docling PDF, Pillow image, DuckDB tabular loaders, schema reflection
  evaluation/   RAG-Triad benchmark, retrieval ablation, bootstrap statistics, report comparison
  core/         settings, structured JSON logging, atomic file writes, DuckDB helpers
tests/          unit, integration and end-to-end suites
samples/eval/   annual-report question set (PDFs downloaded separately)
results/        committed ablation results
notebooks/      Colab driver for GPU ablation runs
```

## Operational notes

- **Single process.** Embedded Qdrant and the in-process DuckDB lock assume one worker.
- **No authentication.** `tenant_id` arrives in the request; data is isolated per tenant
  in both indexes, but a caller can name any tenant. Put authentication in front of this
  and derive the tenant from the verified identity before exposing it.
- **First query is slow** unless `API_WARMUP_MODELS=true` or the models are pre-cached.
- **Calibrated thresholds** (`VISUAL_TEXT_MIN_SCORE`, the CLIP score ranges) were measured
  against `clip-ViT-B-32` on synthetic charts. Re-measure them for your own corpus and
  models.

---

## Licence

MIT - see [LICENSE](LICENSE).
```
