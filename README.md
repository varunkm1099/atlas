# ◆ Atlas: Permission-Aware Multimodal Knowledge Copilot

**Atlas answers employee questions from company documents (wikis, PDFs, Word files, diagrams,
screenshots) with citations, and never uses a document the user isn't allowed to see.**

Built to production standards: hybrid multimodal retrieval, an agent defined as a LangGraph
state machine, ACLs enforced inside vector search, layered guardrails, a CI evaluation gate,
streaming, caching, analytics, and an MCP server. **Runs entirely on free resources.**

| | |
|---|---|
| **Retrieval** | Dense (bge-small) + BM25 (sparse) + CLIP image vectors, fused server-side with RRF in Qdrant, then a cross-encoder reranker |
| **Multimodal** | PDF tables kept intact, figures extracted, **local OCR** + VLM captions + CLIP; text→image and image→image search; images sent to the LLM as inputs |
| **Agent** | LangGraph: guard → cache → plan (route/rewrite/decompose) → retrieve ⇄ rewrite → generate → verify citations |
| **Security** | Document ACLs as a pre-filter in every query, ACL-checked image URLs, ACL-scoped cache, PII/secret redaction, direct + indirect prompt-injection defense |
| **Quality** | 45-question golden set, ablations, reranker benchmark, threshold sweep, LLM-as-judge, **CI quality gate** |
| **Ops** | FastAPI + SSE streaming, Postgres job queue (`SKIP LOCKED`), incremental ingestion, Prometheus `/metrics`, per-node traces, one-command Docker Compose stack **smoke-tested end to end in CI** |
| **Product** | Admin dashboard, **knowledge-gap clustering**, feedback loop, MCP server for Claude/Cursor/agents |

---

## Results (measured, reproducible: `make eval`)

Golden set: 45 questions across 9 categories (factual, keyword, table, image, multi-hop,
restricted, ACL-denied, unanswerable). Corpus: 96 documents with realistic hard negatives.

| Config | hit@5 | MRR | image hit | false refusals | correct refusals | ACL leaks | p50 latency |
|---|---|---|---|---|---|---|---|
| dense only | 0.919 | 0.835 | 0.833 | n/a | n/a | 0 | 139 ms |
| BM25 only | 1.000 | 0.903 | 1.000 | n/a | n/a | 0 | 118 ms |
| hybrid (RRF) | 1.000 | 0.909 | 1.000 | n/a | n/a | 0 | 123 ms |
| hybrid + rerank (MiniLM-L12) | 1.000 | **0.926** | 1.000 | **2.7%** | **100%** | **0** | 2.06 s |
| + CLIP image prefetch (default) | 1.000 | 0.926 | 1.000 | 2.7% | 100% | 0 | 2.50 s |

<sub>Laptop CPU, no GPU. Reranker latency is CPU-bound; see the reranker comparison for the trade-off.
Honest note: once OCR was in place, the CLIP text→image prefetch added no measurable gain on this set.
Its value is reverse image search and images without text (photos), so it is kept but could be
turned off for latency.</sub>

**What the numbers led to**
- **Hybrid > dense.** Dense-only missed exact identifiers (`E117`, `argocd app rollback`). Hybrid fixed every miss.
- **The reranker is a calibration tool.** RRF ranks almost as well, but only a cross-encoder gives
  scores you can threshold. That powers an LLM-free refusal gate: **100% correct refusals** on
  out-of-scope and access-denied questions, at a 2.7% false-refusal rate.
- **Bigger isn't better.** A 33M reranker beat a 278M one (MRR 0.926 vs 0.882) at a third of the latency.
  See [reranker_comparison.md](evals/results/reranker_comparison.md).
- **Images need OCR.** CLIP alone could not find "charging bay" in a floor plan. Local OCR fixed it.

Full reasoning: [docs/DECISIONS.md](docs/DECISIONS.md) (14 ADRs).

---

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    MD[Markdown / HTML] --- PDF[PDF: text, tables, figures] --- DOCX --- IMG[Images]
  end
  subgraph Ingestion["Ingestion worker (Postgres SKIP LOCKED queue)"]
    L[Structure-aware loaders] --> R[PII redaction] --> O[OCR + VLM caption] --> C[Chunk: headings, atomic tables, breadcrumbs]
    C --> E[Embed: bge-small · BM25 · CLIP]
  end
  Sources --> L
  E --> Q[(Qdrant: text, bm25, image vectors + ACL payload)]
  E --> PG[(Postgres: docs, jobs, users, logs, feedback)]

  subgraph Agent["LangGraph agent"]
    G[guard] --> CA[semantic cache] --> P[plan] --> RT[hybrid retrieve + rerank]
    RT -- irrelevant --> RW[rewrite] --> RT
    RT -- relevant --> GEN[generate: multimodal, streamed] --> V[verify citations]
    RT -- nothing --> REF[refuse + log knowledge gap]
  end
  Q <--> RT
  UI[React UI] -- SSE --> API[FastAPI]
  MCP[MCP server] --> API
  API --> Agent
  API --> PG
```

## Quick start

**One command (Docker, nothing else to install):**

```bash
docker compose up -d --build        # first boot: builds images + downloads ONNX models
python scripts/smoke_test.py         # optional: 27 end-to-end checks against the running stack
```

Open http://localhost:3000 (API docs at http://localhost:8000/docs). On first start the stack
generates the demo company corpus, the worker indexes it, and the UI is ready in a few minutes.
Start-up order is enforced: databases healthy → `seed` → `api` healthy → `worker` + `web`.
Uses ~3.5 GB RAM (API and worker each hold the ONNX models).

Demo users (password `atlas-demo`): **evan** (new hire), **alice** (engineering), **harry** (HR),
**lena** (VP, admin), all `@northwind.example`. Ask the same question as different users.

**Turn on generated answers (free):** `cp .env.example .env`, set `LLM_API_KEY` (Gemini:
aistudio.google.com/apikey, or switch to Groq / local Ollama in the same file), then
`docker compose up -d api worker`. **No key?** Everything else works: ingestion, OCR, hybrid and
image search, ACLs, refusals, evals; answers fall back to cited extractive passages.

**Your own documents:** upload them in the Admin tab and choose which groups may read each file.
Restarts are incremental: unchanged files are never re-embedded.

**Local development (hot reload):**

```bash
docker compose up -d qdrant postgres
cd backend && uv sync
uv run python ../scripts/seed_corpus.py          # generate demo company "Northwind Robotics"
uv run python -m atlas.ingestion.worker --sync   # index it (first run downloads ONNX models)
uv run uvicorn atlas.main:app --reload --port 8000
cd ../frontend && npm install && npm run dev     # http://localhost:5173
```

## Evaluate

```bash
cd backend
uv run python -m atlas.evals.run --suite retrieval --ablations          # free, no LLM
uv run python -m atlas.evals.run --suite retrieval --gate ../evals/thresholds.json
uv run python -m atlas.evals.run --suite e2e                            # LLM judge
uv run pytest -q
```

## Use it from Claude Desktop / Cursor (MCP)

```json
{"mcpServers": {"atlas": {"command": "uv",
  "args": ["run", "--directory", "<repo>/backend", "--extra", "mcp", "python", "-m", "atlas.mcp_server"],
  "env": {"ATLAS_EMAIL": "alice@northwind.example", "ATLAS_PASSWORD": "atlas-demo"}}}}
```
Tools: `search_knowledge`, `ask_atlas`. Both run as the signed-in user, with the same ACLs and audit log.

## Repository layout

```
backend/atlas/
  ingestion/   loaders (md/html/pdf/docx/img), chunking, pipeline, worker (job queue)
  retrieval/   Qdrant store (hybrid + ACL), retriever (multi-query + rerank), semantic cache
  agent/       LangGraph state machine
  models/      ONNX encoders (dense, sparse, CLIP, cross-encoder), OCR
  guardrails/  PII redaction, prompt-injection detection
  api/         auth (JWT), chat (SSE), search, assets, admin analytics, knowledge gaps
  evals/       retrieval + e2e harness, ablations, CI gate
  mcp_server.py
frontend/      React + TypeScript (chat, search, admin dashboard)
evals/         golden set, thresholds, results
docs/          DECISIONS.md (ADRs), INTERVIEW_GUIDE.md
scripts/       seed_corpus.py (deterministic demo company)
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/auth/login` | JWT login |
| `POST /api/chat`, `POST /api/chat/stream` | Agent answer (JSON or SSE: status → citations → tokens → done) |
| `POST /api/search` | Retrieval only (no LLM) |
| `POST /api/search/image` | Reverse image search |
| `GET /api/assets/{doc}/{file}` | ACL-checked image serving |
| `POST /api/feedback` | 👍 / 👎 |
| `GET /api/admin/{stats,gaps,queries,documents,jobs}`, `POST /api/admin/{sync,upload}` | Admin console |
| `GET /healthz`, `/readyz`, `/metrics` | Ops (Prometheus) |

## Roadmap
- Connectors with permission sync (Google Drive, Confluence, Slack)
- Fine-tune the embedding model and reranker on feedback data (LoRA / sentence-transformers)
- OpenTelemetry → Langfuse traces; Alembic migrations; Terraform for AWS (ECS Fargate + RDS)
- Slack bot (`/ask` in threads)
