# Architecture Decision Records

Each decision has its context, the options considered, the choice, and how it was validated.
Where an eval backs a decision, the number is quoted. These are the "why" stories for interviews.

---

## ADR-001: Free, local-first stack (no paid APIs required)
**Context.** The system must run for $0 on a laptop (16 GB RAM, no usable GPU) and still
look like what companies run in production.
**Decision.** All embedding, OCR and reranking models run **locally as ONNX** (fastembed,
RapidOCR). Only answer generation calls an LLM, through any **OpenAI-compatible endpoint**:
Gemini free tier (default, multimodal), Groq free tier, or a local Ollama model.
**Consequences.** No PyTorch means a much smaller Docker image and fast CPU inference.
Retrieval, ingestion, OCR and the whole CI eval gate work with **no API key at all**.
Without a key the agent falls back to extractive answers.

## ADR-002: One OpenAI-compatible client instead of LangChain model wrappers
**Options.** LangChain chat models, LiteLLM, or the `openai` SDK with a configurable `base_url`.
**Decision.** Thin custom client (`atlas/llm/client.py`, ~150 lines): semaphore-bounded
concurrency, tenacity retries on 429/5xx with jittered exponential back-off, JSON mode,
image parts, streaming with token-usage capture.
**Why.** Fewer abstraction layers to debug, explicit control over retries (they must respect the
concurrency limit on free tiers), and switching provider is a config change.

## ADR-003: Qdrant with three named vectors + server-side hybrid fusion
**Options.** pgvector + Postgres full-text search; Elasticsearch/OpenSearch; Qdrant.
**Decision.** Qdrant, one collection, each point has up to three vectors:
`text` (bge-small dense), `bm25` (sparse with IDF modifier) and `image` (CLIP).
A single Query API call runs all prefetches and fuses them with **Reciprocal Rank Fusion**.
int8 scalar quantisation cuts vector RAM by about 4x.
**Why.** Native sparse vectors give real BM25 without a second search engine. Named vectors
make multimodal search one query. pgvector would need tsvector ranking hacks and has no
built-in sparse+dense fusion.
**Evidence.** Dense-only missed exact identifiers (`E117`, `argocd app rollback`): hit@5
**0.919 → 1.000** with hybrid (evals/results/retrieval_latest.md).

## ADR-004: Structure-aware chunking
**Decision.** Chunks never cross a heading boundary. Tables are atomic and stored as Markdown.
Long sections are split on paragraph then sentence boundaries with token overlap. Each
chunk's *embedded* text is prefixed with a breadcrumb ("Doc > Section > Subsection").
Tiny sections are merged into the previous chunk with their heading kept inline.
Unicode is NFKC-normalised (PDF ligatures such as "ﬁ" broke BM25 matching).
**Why.** Fixed-size chunking splits tables and procedures mid-way and loses the context of
short chunks ("10 days, no carry-over": of what?). The breadcrumb restores it cheaply.
**Option kept behind a flag.** LLM-generated "contextual retrieval" prefixes (`CONTEXTUAL_ENRICHMENT`),
off by default because it costs one LLM call per chunk on a free tier.

## ADR-005: Multimodal = OCR + VLM caption + CLIP, not CLIP alone
**Context.** Enterprise images are mostly diagrams, screenshots and charts. Their meaning
is in the *text labels*.
**Observation.** With CLIP alone, "where is the robot charging bay?" did **not** retrieve the
warehouse floor plan. CLIP can't read the "Zone C: Robot Charging Bay" label.
**Decision.** Each image becomes a chunk with three signals:
1. **Local OCR** text (RapidOCR, free): searchable by BM25 and dense retrieval
2. **VLM caption** (Gemini, when configured), grounded with the OCR text and page context
3. **CLIP vector** for text→image and image→image (reverse image search)

At answer time the top images are passed to the multimodal LLM as image inputs, so it can
read the diagram rather than just its caption.
**Evidence.** image_hit = **1.0** on the 6 image questions, with no LLM involved.

## ADR-006: Evaluation first, at document level, in CI
**Decision.** A hand-written golden set (45 questions, 9 categories including ACL-denied and
unanswerable). Retrieval metrics are scored **at document level**, so the golden set survives
chunker changes. The retrieval suite needs no API key and runs as a **CI quality gate**
(`evals/thresholds.json`) on every PR. The e2e suite uses an LLM judge for faithfulness and
correctness.
**Why.** Without evals, every "improvement" is a guess. Running them in CI turns quality
into a build failure instead of a production incident.
**Honest finding.** On the first 34-chunk corpus every retriever scored 100%, so the eval
measured nothing. I added ~80 realistic hard negatives (archived policy versions, sibling
products, similar runbooks) so the metrics separate configurations.

## ADR-007: Reranker chosen by measurement. Its real job is calibration.
See `evals/results/reranker_comparison.md`. MiniLM-L12 (33M) beat bge-reranker-base (278M)
on MRR (0.926 vs 0.882) at a third of the latency. The bigger model was worse on this domain.
The key insight: plain RRF ranked almost as well (0.909), but **RRF scores are not
calibrated**, so they can't tell "nothing relevant" from "weak match". The cross-encoder logit
gives a **refusal gate** that needs no LLM call. The threshold (-6.5) was chosen by a
**sweep** (97.3% answer rate, 100% correct refusals), not by guessing (my first guess of -3.0
gave an 8% false-refusal rate).

## ADR-008: Permissions enforced inside retrieval, everywhere
**Decision.** Every chunk carries `allowed_groups`. The ACL filter goes *inside every Qdrant
prefetch* (pre-filtering), not on the results afterwards. The same rule covers:
image assets (`/api/assets` checks the owning document), reverse image search,
the semantic cache (keyed by an ACL-scope hash), and the MCP server (it authenticates as a user).
User groups are re-read from the DB on every request, not trusted from the JWT, so
revoking access takes effect immediately.
**Why post-filtering is wrong.** It leaks through timing and result counts, it returns fewer
than k results, and one forgotten code path leaks data.
**Evidence.** `acl_leaks = 0` is a hard CI gate (max 0).

## ADR-009: Agent as an explicit LangGraph state machine, not a free-form ReAct loop
**Decision.** Nodes: guard → cache → plan → retrieve ⇄ rewrite → generate → verify → cache_store.
Routing and query rewriting/decomposition happen in **one** small-model JSON call.
The relevance grader is the cross-encoder score, with **no LLM call**.
**Why.** Bounded cost and latency (at most 3 LLM calls), every decision is a named, traced node,
and it behaves well under free-tier rate limits. A ReAct agent may loop
unpredictably and is hard to evaluate.
**Streaming.** Nodes push custom events (`status`, `citations`, `token`) through LangGraph's
stream writer, so sources show up in the UI *before* the first answer token.

## ADR-010: Guardrails in layers
1. **PII/secret redaction at ingestion**: emails, phones, SSNs, Luhn-validated card numbers,
   cloud and API keys. Applied to document text *and to OCR text from screenshots*.
   Data that is never indexed can never leak.
2. **Direct prompt-injection** heuristics on user input (blocked in about 3 ms, no LLM call).
3. **Indirect injection**: retrieved chunks with instruction-like text are flagged and fenced,
   and the system prompt marks all sources as untrusted data. The demo corpus contains a
   poisoned wiki page to test this.
4. **Citation verification**: citation numbers that point to non-existent sources are stripped,
   and the share of sentences with a citation is recorded as the grounding score.
Regex heuristics are explainable and fast. An ML classifier can be dropped in behind the same
interface.

## ADR-011: Semantic cache with correctness guarantees
Cache entries are scoped by ACL hash, stored only when the grounding score is at least 0.5 and
no *cited* source was flagged for prompt injection, expire after a TTL, and are **evicted when any document they
cited is re-ingested**. Follow-up turns are never cached, because they depend on history.
A cache that can serve stale or cross-permission answers is worse than no cache.
**Bug found by an integration test:** at first *any* flagged retrieved chunk disabled caching. The
poisoned wiki page mentions the VPN, so every VPN question skipped the cache. The rule now
looks only at sources the answer actually cites.

## ADR-012: Postgres as the job queue (`FOR UPDATE SKIP LOCKED`)
**Options.** Celery + Redis, RQ, or Postgres.
**Decision.** An `ingestion_jobs` table. Workers claim jobs with `SELECT … FOR UPDATE SKIP LOCKED`,
retry up to 3 times, and then mark the job failed (poison-message protection).
**Why.** Durable and transactional, scales horizontally (N workers), and adds **zero new
infrastructure**. At thousands of jobs per hour Postgres is more than enough; Kafka or SQS would
be the next step.

## ADR-013: Incremental, idempotent ingestion
Content hashes skip unchanged files. A changed file deletes its old points first, so no
stale chunks survive. Chunk ids are deterministic, so retries overwrite instead of duplicating.
ACL changes trigger re-indexing even when the content is unchanged.
**Evidence.** Regenerating the corpus with 75 new files queued 78 jobs out of 96 documents:
the 75 new files plus 3 regenerated binaries (PDF/DOCX timestamps changed). The 18
unchanged Markdown and HTML docs were skipped.

## ADR-014: Knowledge-gap analytics
Refused questions and thumbs-down answers are embedded and clustered (greedy centroid,
cosine ≥ 0.72). The admin dashboard shows "37 people asked about X and we have no doc".
This turns the assistant into a **feedback loop for documentation owners**. It is the
feature that makes the tool useful to the company, not just to the person asking.

## ADR-015: One-command stack, verified from a clean clone in CI
`docker compose up -d --build` is the whole install. Order is enforced with health checks:
databases → a one-shot `seed` job → `api` healthy (it owns schema creation, so the worker
can't race it) → `worker` (initial sync, then it keeps draining the queue) and `web`. The
API health check allows a long start period because first boot downloads the ONNX models.
The corpus and extracted images live in a named volume shared by `api` (uploads) and
`worker` (ingestion). A bind mount breaks on Linux, where the non-root container user can't
write a host folder owned by someone else. The LLM key is optional (`.env` is not required),
so a reviewer can run the project with zero configuration.
**Self-healing sync.** An index whose extracted images are missing (for example a fresh data
volume next to an old vector index) is treated as stale and re-ingested, so image citations
can't silently 404. Found while testing exactly that case.
**Evidence.** `scripts/smoke_test.py` runs 27 checks through nginx: auth, multimodal answers,
ACLs on answers, search and image URLs, reverse image search, SSE, guardrails, and live upload →
queue → worker → answerable. It passes on a fresh clone and after a restart (0 documents
re-embedded), and runs on every push as the `stack-smoke` CI job.
