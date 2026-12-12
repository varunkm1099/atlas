"""Evaluation harness.

Two suites:

retrieval (free, deterministic, runs in CI without any API key)
    Hit@k, Recall@k, MRR, image-hit rate, refusal-gate accuracy, ACL leak count,
    latency - optionally across ablation configs (dense / bm25 / hybrid / +rerank).

e2e (needs an LLM; uses the full LangGraph agent)
    LLM-as-judge faithfulness + correctness, refusal accuracy, citation coverage
    (grounding), latency p50/p95, tokens and LLM calls per question.

Metrics are computed at **document level** (did we retrieve the right source?), not chunk
ids, so the golden set survives changes to the chunker. See docs/adr/0006-evaluation.md.

    python -m atlas.evals.run --suite retrieval --ablations
    python -m atlas.evals.run --suite retrieval --gate ../evals/thresholds.json
    python -m atlas.evals.run --suite e2e
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from atlas.config import get_settings
from atlas.ingestion.pipeline import groups_for, load_acl_rules
from atlas.retrieval.retriever import RetrievalConfig, Retriever
from atlas.retrieval.store import VectorStore
from atlas.schemas import Modality

EVAL_DIR = Path(__file__).resolve().parents[3] / "evals"
K = 5

ABLATIONS: dict[str, RetrievalConfig] = {
    "dense only": RetrievalConfig(use_sparse=False, use_images=False, use_rerank=False),
    "bm25 only": RetrievalConfig(use_dense=False, use_images=False, use_rerank=False),
    "hybrid (RRF)": RetrievalConfig(use_images=False, use_rerank=False),
    "hybrid + rerank": RetrievalConfig(use_images=False),
    "hybrid + rerank + CLIP images": RetrievalConfig(),
}


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


@dataclass
class RetrievalRow:
    id: str
    category: str
    hit: bool | None
    recall: float | None
    rr: float | None
    image_hit: bool | None
    gate_ok: bool
    acl_leaks: int
    latency_ms: float
    best_score: float | None


async def eval_retrieval(golden: list[dict], cfg: RetrievalConfig, retriever: Retriever,
                         threshold: float) -> list[RetrievalRow]:
    root = Path(get_settings().data_dir) / "corpus"
    rules = load_acl_rules(root)
    rows: list[RetrievalRow] = []
    for ex in golden:
        t0 = time.perf_counter()
        res = await retriever.retrieve([ex["question"]], ex["groups"], top_k=K, cfg=cfg)
        latency = (time.perf_counter() - t0) * 1000
        sources = [c.source for c in res.chunks]
        user_groups = {*ex["groups"], "everyone"}
        leaks = sum(1 for s in sources if not set(groups_for(s, rules)) & user_groups)
        scores = [c.rerank_score for c in res.chunks if c.rerank_score is not None]
        best = max(scores) if scores else None
        passes_gate = best is None or best >= threshold
        gold = set(ex["gold_sources"])
        if ex["answerable"]:
            first = next((i for i, s in enumerate(sources) if s in gold), None)
            hit = first is not None
            recall = len(gold & set(sources)) / len(gold)
            rr = 1 / (first + 1) if first is not None else 0.0
            image_hit = None
            if ex.get("expect_image"):
                image_hit = any(c.modality == Modality.IMAGE and c.source in gold
                                for c in res.chunks)
            gate_ok = passes_gate  # should NOT be refused
        else:
            hit = recall = rr = image_hit = None
            gate_ok = not passes_gate if best is not None else True  # SHOULD be refused
        rows.append(RetrievalRow(ex["id"], ex["category"], hit, recall, rr, image_hit,
                                 gate_ok, leaks, latency, best))
    return rows


def summarise(rows: list[RetrievalRow]) -> dict:
    ans = [r for r in rows if r.hit is not None]
    imgs = [r for r in rows if r.image_hit is not None]
    neg = [r for r in rows if r.hit is None]
    lat = [r.latency_ms for r in rows]
    gated = any(r.best_score is not None for r in rows)
    return {
        f"hit@{K}": round(statistics.mean(r.hit for r in ans), 3),
        f"recall@{K}": round(statistics.mean(r.recall for r in ans), 3),
        "mrr": round(statistics.mean(r.rr for r in ans), 3),
        "image_hit": round(statistics.mean(r.image_hit for r in imgs), 3) if imgs else None,
        # the refusal gate needs calibrated cross-encoder scores; n/a without the reranker
        "false_refusal_rate": round(1 - statistics.mean(r.gate_ok for r in ans), 3)
        if gated else None,
        "correct_refusal_rate": round(statistics.mean(r.gate_ok for r in neg), 3)
        if neg and gated else None,
        "acl_leaks": sum(r.acl_leaks for r in rows),
        "p50_ms": round(float(np.percentile(lat, 50)), 1),
        "p95_ms": round(float(np.percentile(lat, 95)), 1),
    }


def per_category(rows: list[RetrievalRow]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    by = defaultdict(list)
    for r in rows:
        by[r.category].append(r)
    for cat, rs in sorted(by.items()):
        ans = [r for r in rs if r.hit is not None]
        out[cat] = {
            "n": len(rs),
            f"hit@{K}": round(statistics.mean(r.hit for r in ans), 3) if ans else None,
            "mrr": round(statistics.mean(r.rr for r in ans), 3) if ans else None,
            "gate_acc": round(statistics.mean(r.gate_ok for r in rs), 3),
        }
    return out


def threshold_sweep(rows: list[RetrievalRow]) -> list[dict]:
    """Pick the refusal threshold from data: balance answering vs. refusing correctly."""
    pos = [r.best_score for r in rows if r.hit is not None and r.best_score is not None]
    neg = [r.best_score for r in rows if r.hit is None and r.best_score is not None]
    if not pos or not neg:
        return []
    out = []
    for t in np.arange(-8.0, 4.01, 0.5):
        ans = float(np.mean([p >= t for p in pos]))
        ref = float(np.mean([n < t for n in neg]))
        out.append({"threshold": round(float(t), 1), "answer_rate": round(ans, 3),
                    "correct_refusal": round(ref, 3), "balanced": round((ans + ref) / 2, 3)})
    return out


def md_table(results: dict[str, dict]) -> str:
    cols = list(next(iter(results.values())).keys())
    lines = ["| config | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, m in results.items():
        lines.append(f"| {name} | " + " | ".join("-" if m[c] is None else str(m[c])
                                                 for c in cols) + " |")
    return "\n".join(lines)


async def run_retrieval(args) -> int:
    s = get_settings()
    golden = load_golden(Path(args.dataset))
    store = VectorStore(s)
    retriever = Retriever(store, settings=s)
    await asyncio.to_thread(lambda: retriever.enc.warmup())
    configs = ABLATIONS if args.ablations else {"default": RetrievalConfig()}
    results, cats = {}, {}
    for name, cfg in configs.items():
        rows = await eval_retrieval(golden, cfg, retriever, s.relevance_threshold)
        results[name] = summarise(rows)
        cats[name] = per_category(rows)
        print(f"{name:32s} {results[name]}", flush=True)
        failing = [r.id for r in rows if r.hit is False]
        if failing:
            print(f"{'':32s} misses: {failing}")
        last_rows = rows
    final = list(results)[-1]
    sweep = threshold_sweep(last_rows)
    if sweep:
        best = max(sweep, key=lambda x: (x["balanced"], x["answer_rate"]))
        print(f"threshold sweep: best={best} (current {s.relevance_threshold})")
        for r in last_rows:
            if not r.gate_ok:
                print(f"   gate miss {r.id} best_score={r.best_score}")
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M")
    report = {"suite": "retrieval", "timestamp": stamp, "n": len(golden),
              "models": {"dense": s.dense_model, "sparse": s.sparse_model,
                         "image": s.image_model, "reranker": s.reranker_model},
              "threshold": s.relevance_threshold, "results": results,
              "per_category": cats[final], "threshold_sweep": sweep}
    out = EVAL_DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval_latest.json").write_text(json.dumps(report, indent=2))
    md = (f"# Retrieval eval ({stamp}, n={len(golden)})\n\n{md_table(results)}\n\n"
          f"## Per category ({final})\n\n{md_table(cats[final])}\n")
    (out / "retrieval_latest.md").write_text(md)
    print(f"\nwrote {out / 'retrieval_latest.md'}")
    await store.client.close()
    if args.gate:
        return gate(results[final], json.loads(Path(args.gate).read_text()))
    return 0


def gate(metrics: dict, thresholds: dict) -> int:
    """CI quality gate: fail the build if any metric regresses past its threshold."""
    failures = []
    for key, rule in thresholds.items():
        val = metrics.get(key)
        if val is None:
            continue
        if "min" in rule and val < rule["min"]:
            failures.append(f"{key}={val} < min {rule['min']}")
        if "max" in rule and val > rule["max"]:
            failures.append(f"{key}={val} > max {rule['max']}")
    if failures:
        print("QUALITY GATE FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("quality gate passed")
    return 0


# ----------------------------------------------------------------- e2e suite --
async def run_e2e(args) -> int:
    from atlas.agent.graph import AgentDeps, build_graph
    from atlas.llm import prompts
    from atlas.llm.client import get_llm
    from atlas.models.encoders import get_encoders
    from atlas.retrieval.cache import SemanticCache

    s = get_settings()
    s.cache_enabled = False  # measure the pipeline, not the cache
    llm = get_llm()
    if not llm.available:
        print("e2e suite needs an LLM (set LLM_API_KEY). Skipping.")
        return 0
    golden = load_golden(Path(args.dataset))
    if args.limit:
        golden = golden[: args.limit]
    store = VectorStore(s)
    enc = get_encoders()
    graph = build_graph(AgentDeps(Retriever(store, enc, s), llm, enc,
                                  SemanticCache(store.client, s), s))
    rows = []
    for ex in golden:
        t0 = time.perf_counter()
        try:
            st = await graph.ainvoke({"question": ex["question"], "history": [],
                                      "groups": ex["groups"], "trace": [], "flags": []})
        except Exception as e:
            print(f"{ex['id']}: ERROR {e}")
            continue
        latency = (time.perf_counter() - t0) * 1000
        refused = st.get("route") == "refuse" or prompts.REFUSAL[:30] in st.get("answer", "")
        row = {"id": ex["id"], "category": ex["category"], "latency_ms": latency,
               "refused": refused, "answerable": ex["answerable"],
               "grounding": st.get("grounding"), "llm_calls": st["usage"].calls,
               "tokens": st["usage"].prompt_tokens + st["usage"].completion_tokens}
        if ex["answerable"] and not refused:
            sources = "\n\n".join(f"[{i}] {c.text[:800]}"
                                  for i, c in enumerate(st.get("chunks", []), 1))
            verdict, _ = await llm.complete_json([
                {"role": "system", "content": prompts.JUDGE_SYSTEM},
                {"role": "user", "content": f"QUESTION: {ex['question']}\nREFERENCE: "
                 f"{ex['reference']}\nSOURCES:\n{sources}\nANSWER:\n{st['answer']}"}],
                fast=True, max_tokens=200)
            row["faithfulness"] = float(verdict.get("faithfulness", 0))
            row["correctness"] = float(verdict.get("correctness", 0))
        rows.append(row)
        print(f"{ex['id']:4s} refused={refused!s:5s} corr={row.get('correctness', '-')} "
              f"faith={row.get('faithfulness', '-')} {latency:.0f}ms", flush=True)
        await asyncio.sleep(args.sleep)  # free-tier friendliness

    ans = [r for r in rows if r["answerable"]]
    neg = [r for r in rows if not r["answerable"]]
    judged = [r for r in ans if "correctness" in r]

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 3) if xs else None

    summary = {
        "n": len(rows),
        "correctness": mean(r["correctness"] for r in judged),
        "faithfulness": mean(r["faithfulness"] for r in judged),
        "answer_rate": mean(not r["refused"] for r in ans),
        "correct_refusal_rate": mean(r["refused"] for r in neg),
        "citation_coverage": mean(r["grounding"] for r in ans),
        "p50_ms": round(float(np.percentile([r["latency_ms"] for r in rows], 50)), 1),
        "p95_ms": round(float(np.percentile([r["latency_ms"] for r in rows], 95)), 1),
        "llm_calls_per_q": mean(r["llm_calls"] for r in rows),
        "tokens_per_q": mean(r["tokens"] for r in rows),
        "model": s.llm_model,
    }
    print(json.dumps(summary, indent=2))
    out = EVAL_DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "e2e_latest.json").write_text(json.dumps({"summary": summary, "rows": rows},
                                                    indent=2))
    await store.client.close()
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["retrieval", "e2e"], default="retrieval")
    ap.add_argument("--dataset", default=str(EVAL_DIR / "datasets" / "golden.jsonl"))
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--gate", help="thresholds json; exit 1 on regression")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()
    fn = run_retrieval if args.suite == "retrieval" else run_e2e
    sys.exit(asyncio.run(fn(args)))


if __name__ == "__main__":
    main()
