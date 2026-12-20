# DocuMind

A retrieval-augmented generation (RAG) backend: upload documents (PDF, Markdown, HTML, plain text), ask questions, and get answers grounded in those documents with citations to the exact chunks used. Answer quality is measured with an evaluation suite, not judged by eye.

Built with FastAPI, PostgreSQL + pgvector, Redis Streams and any OpenAI-compatible LLM (developed against Ollama with `llama3.2:1b` and `nomic-embed-text`, on CPU).

## Architecture

```mermaid
flowchart LR
    client([Client / UI]) -->|upload, ask, search| api[FastAPI API]
    api -->|store file| disk[(File storage)]
    api -->|document.uploaded| redis[(Redis Streams)]
    redis --> worker[Ingestion worker]
    worker -->|embed in batches| llmsrv[OpenAI-compatible server]
    worker -->|chunks + vectors, one transaction| pg[(Postgres + pgvector)]
    worker -->|document.indexed / failed| redis
    api -->|vector + full-text search| pg
    api -->|re-rank top 20| rr[Cross-encoder, ONNX on CPU]
    api -->|grounded prompt| llmsrv
```

Question flow:

```
question -> embed -> vector search (HNSW, cosine) ─┐
                  -> keyword search (tsvector)   ──┴─ RRF fusion -> [optional cross-encoder re-rank]
         -> refuse if best cosine similarity < threshold (no LLM call)
         -> fit chunks in the token budget, label them [C1]..[Cn]
         -> LLM (JSON schema output) -> validate citations -> answer + citations
```

| Package | Contents |
|---|---|
| `documind/api` | FastAPI app, routers, schemas, dependencies |
| `documind/ingestion` | file type detection, extractors, cleaner, chunkers, embedder, indexer |
| `documind/retrieval` | vector search, keyword search, RRF, re-ranker, `Retriever` |
| `documind/llm` | LLM client, versioned prompts, structured output, citation validation, `AnswerService` |
| `documind/evals` | golden dataset and corpus, metrics, LLM judge, runner, CLI |
| `documind/db` | SQLAlchemy models and Alembic migrations |
| `documind/observability` | logging |

## Quick start

Models (on the host, or use the compose `ollama` profile):

```bash
ollama pull nomic-embed-text && ollama pull llama3.2:1b
```

**Everything in Docker** (API, worker, Postgres, Redis, Prometheus, Grafana; migrations run first):

```bash
cp .env.example .env
docker compose up -d --build
```

UI at http://localhost:8000, API docs at http://localhost:8000/docs, Grafana at http://localhost:3000 (dashboard "DocuMind"), Prometheus at http://localhost:9090.

**Local development** (Postgres and Redis in Docker, the code on the host):

```bash
uv sync
docker compose up -d postgres redis        # pgvector on :5434, Redis on :6380
cp .env.example .env
uv run alembic upgrade head
uv run uvicorn main:app --reload           # API + UI on :8000
uv run python -m documind.ingestion.worker # indexing worker (or INGEST_MODE=inline to index in the request)
```

`http/documind.http` (VS Code REST Client or JetBrains HTTP client) covers every endpoint. The re-ranker model downloads on first use (88 MB); if the download stalls at 0 bytes, set `HF_HUB_DISABLE_XET=1`.

## UI

A server-rendered page (Jinja + htmx, no JavaScript build): create collections, upload files (the document list updates itself while the worker indexes), ask questions with a choice of search mode and re-ranking, and open the chunk behind each `[C1]` citation. `/ui/evals` lists eval runs and their metrics.

## API

| Method | Path | Description |
|---|---|---|
| POST | `/collections` | Create a collection |
| GET | `/collections` | List collections |
| GET | `/collections/{id}` | Get a collection |
| GET | `/collections/{id}/documents` | List a collection's documents |
| POST | `/collections/{id}/documents` | Upload a file (multipart): 202 and queued; the same bytes again: 200, `duplicate: true` |
| GET | `/documents/{id}` | Status, chunk count, error |
| DELETE | `/documents/{id}` | Delete a document and its chunks |
| POST | `/search` | `{query, collection_id, top_k, mode: vector/keyword/hybrid, rerank}` ranked chunks |
| POST | `/ask` | Structured answer: `{answer, citations, confidence, refused}` plus sources and timings |
| POST | `/ask/stream` | SSE: `event: token`..., `event: citations`, `event: done` |
| POST | `/chat`, `/chat/stream` | Plain LLM chat (no retrieval) |
| GET | `/evals/runs` | Eval runs with summary metrics |
| GET | `/evals/runs/{a}/compare/{b}` | Metric diff between two runs |
| GET | `/healthz` | Liveness |
| GET | `/readyz` | Readiness: Postgres and Redis reachable, else 503 |
| GET | `/metrics/` | Prometheus metrics |
| GET | `/ui` | Web UI |

## Ingestion pipeline

Uploads are saved, hashed (SHA-256) and put on the `documind.ingest` Redis stream; the request returns 202 straight away. Workers in the `ingestion` consumer group read one message at a time:

- **At-least-once:** a message is acknowledged (`XACK`) only after the chunks are committed. A worker killed mid-job leaves it pending; on restart it re-reads its own pending messages, and other workers take over messages idle longer than 60 s (`XAUTOCLAIM`).
- **Idempotent:** a document's chunks are replaced in one transaction, so running a job twice gives the same result. Tested by killing a worker with SIGKILL while it indexed a 56-page PDF: after a restart it finished with 156 chunks, none duplicated.
- **Retries and dead letters:** transient errors (embedding server down) are retried by redelivery; after 3 deliveries the message moves to `documind.dlq` and the document is marked failed. Files that can't be parsed fail at once. `python -m documind.ingestion.dlq list | redrive | drop` inspects and replays dead letters.
- **Re-indexing:** the same bytes again are a no-op. A new version under the same file name re-embeds only chunks whose text or heading changed; the rest reuse their stored vectors.
- **Back-pressure:** one message per worker at a time, the stream as the buffer, and `EMBEDDING_MAX_RPS` caps embedding calls.
- Events `document.indexed` / `document.failed` go to `documind.events`.

## Observability

- **Metrics** (`/metrics/` on the API, `:9101` on the worker): `documind_stage_latency_seconds` (histogram per stage: embed, search, rerank, retrieve, llm, llm_first_token, extract_chunk, embed_documents, index_document), `documind_tokens_total`, `documind_cost_usd_total`, `documind_refusals_total`, `documind_ask_requests_total`, `documind_invalid_citations_total`, indexing counters. The Grafana dashboard (provisioned from `docker/grafana`) shows p50/p95 per stage, refusal rate, tokens, spend and embedding reuse.
- **Tracing:** every stage is an OpenTelemetry span; `OTEL_EXPORTER=otlp` sends them to Jaeger or a collector, `console` prints them.
- **Query log:** every question writes a `query_logs` row: question hash (not the text, unless `LOG_QUESTION_TEXT=true`), retrieved chunk ids and scores, cited ids, refusal, model, prompt version, tokens, cost and per-stage latency.
- **Cost:** `LLM_PRICE_INPUT_PER_MTOK` / `LLM_PRICE_OUTPUT_PER_MTOK` (0 for a local model).

## Evaluation

The golden set (`documind/evals/dataset/golden.jsonl`) has **66 items**: 28 written by hand, 31 drafted by the LLM from random chunks then reviewed and corrected by hand, and 7 unanswerable questions. The corpus is 30 pages of the Kpathsea manual plus a fictional Markdown handbook and HTML API reference (fictional, so the model can't answer from memory).

Items store **evidence spans**, not chunk IDs; the matching chunk IDs are resolved at run time, so the dataset still works after re-chunking.

```bash
uv run python -m documind.evals run --config configs/baseline.yaml                    # full run
uv run python -m documind.evals run --config configs/hybrid.yaml --retrieval-only     # seconds, no LLM
uv run python -m documind.evals list
uv run python -m documind.evals compare <run_a> <run_b>
uv run python -m documind.evals check                                                 # evidence spans resolve
```

Metrics: Recall@1/3/5/10, MRR and hit rate for retrieval; faithfulness, answer relevance (1-5) and citation precision from an LLM judge (temperature 0, one question per call, versioned prompts); refusal accuracy and false refusal rate; p50/p95 latency. Every run is stored in `eval_runs` / `eval_results` with its full config and git SHA.

## Results

Retrieval on the 59 answerable questions. Only one variable changes per row.

| Config | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Re-rank p50 |
|---|---|---|---|---|---|---|
| baseline: vector, structure 300/50 | 0.712 | 0.890 | 0.924 | 0.983 | 0.806 | - |
| hybrid (vector + keyword, RRF) | **0.754** | 0.890 | 0.924 | 0.983 | 0.837 | - |
| hybrid + cross-encoder re-rank | 0.746 | **0.907** | 0.907 | 0.975 | **0.840** | ~1.1 s* |

\* Measured while a full eval was using the CPU; see M10 for an idle measurement.

Answer quality, full runs: `llama3.2:1b` answers and judges, on CPU. Faithfulness, relevance and citation precision are averaged over the answerable questions the model did not refuse.

| Config | Faithfulness | Relevance (1-5) | Citation precision | Refusal accuracy | False refusals | Answer p50 / p95 |
|---|---|---|---|---|---|---|
| baseline (vector) | 0.929 | 3.43 | 1.000 | 0.143 | 0.034 | 10.3 s / 41.1 s |
| hybrid | 0.942 | 3.44 | 1.000 | 0.143 | 0.034 | 5.7 s / 17.0 s* |

\* The baseline run shared the CPU with other jobs, so its answer latency is inflated; the latency difference is not caused by hybrid search, which adds only ~10 ms to retrieval.

### What moved which metric

- **Hybrid search** moved Recall@1 from 0.712 to 0.754 and MRR from 0.806 to 0.837. The four questions it fixed all hinge on an exact identifier (`texmf_casefold_search`, `/usr/local`, `ftp.cs.stanford.edu`, `pathsearch.c`), which full-text search matches literally while embeddings blur them.
- **Keyword operator**: alone, keyword search needs OR between question words (AND: Recall@5 0.347, OR: 0.822), because few chunks contain every word of a question. Inside hybrid, AND is better (MRR 0.837 vs 0.817): the keyword list then votes only when every term matches, a precise signal for fusion.
- **Re-ranking** did not pay off on this set: MRR +0.003, Recall@5 -0.017, for about a second of CPU per question. It improved 9 questions and hurt 10, undoing several of hybrid's exact-identifier wins. The cross-encoder (`ms-marco-MiniLM-L-6-v2`) was trained on web search queries, not technical manuals. Re-ranking stays available (`rerank: true`) but is off by default.
- **Chunking** (vector only): structure-aware beats fixed-size at the same size (Recall@1 0.712 vs 0.559). Between 200 and 800 tokens the structure-aware differences are within noise (one question = 0.017), so 300/50 stays. Fixed 800/100's high Recall@5 (0.924) is misleading: the two small documents became 1-2 chunks each.

| Chunking | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| structure 200/40 | 0.754 | 0.907 | 0.844 |
| **structure 300/50** | 0.712 | 0.924 | 0.806 |
| structure 500/50 | 0.737 | 0.932 | 0.821 |
| structure 800/100 | 0.729 | 0.915 | 0.808 |
| fixed 300/50 | 0.559 | 0.856 | 0.734 |
| fixed 800/100 | 0.585 | 0.924 | 0.788 |

### What the answer evals show

- **Unanswerable questions are the weak spot.** Only 1 of 7 was refused (refusal accuracy 0.14). These are near-miss questions about the Larkspur docs ("How much does the Business plan cost?" when no price is given). Retrieval finds the right document, so similarity is above the 0.6 threshold, and the 1B model then answers anyway ("The Larkspur Business plan costs $X per month."). The off-topic refusal (low similarity, no LLM call) works; the model-side refusal doesn't at this model size.
- **The judge is lenient.** It also scored the made-up answers to unanswerable questions (not part of the averages): "Larkspur Cloud has [C1] employees." got faithfulness 0.94. A judge from the same 1B model is a weak check; the CI job uses retrieval metrics as its gate for that reason.
- **Citation precision is 1.0** because citations are validated in code: labels that point at chunks that weren't retrieved are removed before the judge sees them.
- Next experiments: a larger answer model (the code is model-agnostic), treating answers with no valid citation as refusals, and a judge from a different model family.

## Design decisions

- **Chunking: structure-aware, 300 tokens, 50 overlap.** Keeps sections whole and gives heading paths for citations; 30-page PDFs give 60-90 chunks; an edit re-embeds 1 chunk instead of all of them (fixed-size: 49/49). The spec's 800/100 example gave only 18-31 chunks per 30 pages.
- **Embeddings: `nomic-embed-text` (768 dimensions) via Ollama.** Local and free; uses its `search_query:` / `search_document:` prefixes. The heading path is embedded with each chunk. The model name is stored per chunk and searches refuse a mismatch (409).
- **Refusal threshold: cosine similarity 0.6.** Off-topic questions scored 0.49-0.52 and real ones 0.65-0.81 with this model; below the threshold the API refuses without calling the LLM. The model can also refuse on its own (near-miss questions).
- **Structured output:** the model gets a strict JSON schema (with caps on citations and quote length so a small model can't loop), the reply is validated with Pydantic, and an invalid reply is retried once with the error appended.
- **Citations:** labels map to real chunk IDs; labels not in the context are removed and reported; quotes are checked against the chunk text.
- **Hybrid: RRF with k = 60** because cosine similarity and `ts_rank_cd` are on different scales and can't be added.
- **Re-ranker via ONNX (fastembed)** instead of sentence-transformers: the same MiniLM cross-encoder without a multi-GB PyTorch install.
- **Redis Streams** instead of Celery or a Postgres queue: consumer groups give acknowledgement, a pending list per consumer, reclaiming and delivery counts, which is everything at-least-once processing needs, without a broker framework. Redis runs with `appendonly yes` so queued work survives a restart.
- **htmx UI** served by FastAPI: one process and one language, no frontend build. The UI handlers call the same route functions as the JSON API.
- **Docker images** are multi-stage (uv builds the venv, the runtime stage has no build tools), run as a non-root user, and include the tiktoken encoding and re-ranker model so containers start without internet access.

## Limitations

- The answer model is tiny (1B, CPU) so answers are slow (10-40 s) and it doesn't refuse near-miss questions; see above.
- PDF extraction is text-only (PyMuPDF): no OCR for scanned pages, tables come out as plain text, and words hyphenated across lines are joined without the hyphen.
- One embedding model per collection; changing it means re-indexing (searches refuse a mismatch with 409).
- No authentication; `owner_id` on collections is stored but not enforced.

## Development

```bash
uv run pytest -q              # unit + integration (needs the compose Postgres), fake LLM and embedder
uv run ruff check documind tests
uv run mypy documind
```
