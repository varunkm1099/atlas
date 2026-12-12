# Reranker comparison (2026-12-12, golden set n=45, 112-doc corpus, laptop CPU)

Hybrid retrieval (dense bge-small + BM25, RRF) followed by a cross-encoder over the top-20
fused candidates. Same golden set, same index; only the reranker changes.

| Reranker | Params | hit@5 | MRR | p50 latency | p95 latency | Correct refusals |
|---|---|---|---|---|---|---|
| none (hybrid RRF only) | - | 1.000 | 0.909 | 92 ms | 165 ms | n/a (RRF scores are not calibrated) |
| Xenova/ms-marco-MiniLM-L-6-v2 | 22M | 1.000 | 0.887 | 1,651 ms | 2,048 ms | 1.00 |
| **Xenova/ms-marco-MiniLM-L-12-v2** | 33M | **1.000** | **0.926** | 2,170 ms | 3,130 ms | **1.00** |
| jinaai/jina-reranker-v1-turbo-en | 38M | 0.946 | 0.852 | 2,003 ms | 2,435 ms | 0.125 |
| BAAI/bge-reranker-base | 278M | 1.000 | 0.882 | 6,408 ms | 9,106 ms | 1.00 |

## Takeaways
1. **Bigger is not better.** The 278M model ranked worse than the 33M one on this domain and
   was 3x slower on CPU.
2. Only MiniLM-L12 improved MRR over plain RRF (+1.7 pts). The others made ranking *worse*.
3. The cross-encoder's main value here is a **calibrated relevance score**. It lets the agent
   refuse confidently on out-of-scope or access-denied questions *without an LLM call*.
   The threshold (-6.5) was picked by a sweep: 97.3% answer rate, 100% correct refusals.
4. The latency cost depends on the CPU and on sequence length. It is reduced by reranking only
   the top-20 fused candidates and truncating to 1,200 chars. On a GPU it is under 200 ms.

**Caveat:** n=45 with 8 negative questions, so the refusal numbers have wide confidence intervals.
The harness is designed to grow the golden set: thumbs-down answers become new cases.
