# Retrieval eval (2026-12-12T14-00, n=45)

| config | hit@5 | recall@5 | mrr | image_hit | false_refusal_rate | correct_refusal_rate | acl_leaks | p50_ms | p95_ms |
|---|---|---|---|---|---|---|---|---|---|
| dense only | 0.919 | 0.919 | 0.835 | 0.833 | - | - | 0 | 138.6 | 229.9 |
| bm25 only | 1 | 0.986 | 0.903 | 1 | - | - | 0 | 118.0 | 230.4 |
| hybrid (RRF) | 1 | 0.986 | 0.909 | 1 | - | - | 0 | 123.3 | 239.6 |
| hybrid + rerank | 1 | 0.986 | 0.926 | 1 | 0.027 | 1 | 0 | 2059.9 | 2902.2 |
| hybrid + rerank + CLIP images | 1 | 0.986 | 0.926 | 1 | 0.027 | 1 | 0 | 2503.2 | 4074.4 |

## Per category (hybrid + rerank + CLIP images)

| config | n | hit@5 | mrr | gate_acc |
|---|---|---|---|---|
| acl_denied | 4 | - | - | 1 |
| factual | 10 | 1 | 0.85 | 0.9 |
| image | 6 | 1 | 0.917 | 1 |
| keyword | 5 | 1 | 1.0 | 1 |
| multi_hop | 3 | 1 | 1.0 | 1 |
| restricted | 8 | 1 | 1.0 | 1 |
| table | 5 | 1 | 0.85 | 1 |
| unanswerable | 4 | - | - | 1 |
