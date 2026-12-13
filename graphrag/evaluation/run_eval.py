"""
Benchmark Graph-RAG against the vector-only baseline (slide 20).

    python -m graphrag.evaluation.run_eval                        # retrieval metrics only
    python -m graphrag.evaluation.run_eval --llm                  # + answers, grounding, boundary honesty
    python -m graphrag.evaluation.run_eval --benchmark my.jsonl --k 5 10 20

Benchmark JSONL, one question per line:
  {"id": "X-1", "type": "single|cross|boundary", "question": "...",
   "gold_evidence": ["24.501:5.5.1.2.2", "33.501:6.1.3"],
   "gold_paths":    [["24.501:5.4.1.3.1", "33.501:6.1.3"]],
   "gold_boundary": ["29.509"]}

Both systems use the same chunks, seed retriever and LLM; the only
difference is traversal (graph: MAX_HOPS, vector: 0 hops).
Writes graphrag_store/eval/<timestamp>.json and a per-question CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

from graphrag import config
from graphrag.evaluation import metrics as M

DEFAULT_BENCH = os.path.join(os.path.dirname(__file__), "data", "benchmark_seed.jsonl")


def load_benchmark(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip() and not l.lstrip().startswith("//")]


def evaluate(bench: list[dict], qa, modes: list[str], ks: list[int], use_llm: bool) -> dict:
    rows = []
    for q in bench:
        for mode in modes:
            # Fairness: the vector baseline returns as many clauses as the largest k,
            # so recall@k compares equal-length lists (graph = seeds + hops).
            kw = {"seed_k": max(ks)} if mode == "vector" else {}
            res = qa.answer(q["question"], mode=mode, **kw) if use_llm else \
                {"evidence": qa.retrieve(q["question"], mode, **kw).to_dict(), "answer": None}
            if not use_llm:
                res["boundary_notices"] = [f"{b['doc']} {b['target']}" for b in res["evidence"]["boundaries"]]
            ev = res["evidence"]
            retrieved = [it["node_id"] for it in ev["items"]]
            row = {"id": q["id"], "type": q.get("type", ""), "mode": mode,
                   "latency_s": res.get("latency_s", ev["stats"]["latency_s"]),
                   "evidence_tokens": ev["stats"]["evidence_tokens"],
                   "llm_tokens": res.get("llm_tokens", 0)}
            for k in ks:
                row[f"recall@{k}"] = M.recall_at_k(retrieved, q.get("gold_evidence", []), k)
                row[f"strict_recall@{k}"] = M.recall_at_k(retrieved, q.get("gold_evidence", []), k, lenient=False)
            row.update(M.path_scores(ev["items"], q.get("gold_paths", [])))
            row["boundary_flagged"] = M.boundary_flagged(res, q.get("gold_boundary", []))
            if use_llm:
                row["grounding_accuracy"] = res.get("grounding_accuracy")
                row["abstained"] = res.get("abstained")
                row["version_consistency"] = M.version_consistency(res.get("cited", []))
            rows.append(row)
            print(f"  {q['id']:8} {mode:6} " + " ".join(
                f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in row.items() if k not in ("id", "mode", "type")), flush=True)

    summary = {}
    metric_keys = [k for k in rows[0] if k not in ("id", "type", "mode")] if rows else []
    for mode in modes:
        for qtype in ["all"] + sorted({r["type"] for r in rows}):
            sel = [r for r in rows if r["mode"] == mode and (qtype == "all" or r["type"] == qtype)]
            summary[f"{mode}/{qtype}"] = {k: M.mean(r[k] for r in sel) for k in metric_keys}
    return {"rows": rows, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default=DEFAULT_BENCH)
    ap.add_argument("--modes", nargs="+", default=["vector", "graph"])
    ap.add_argument("--k", nargs="+", type=int, default=[5, 10, 20])
    ap.add_argument("--llm", action="store_true", help="generate + verify answers (needs API key)")
    ap.add_argument("--no-dense", action="store_true")
    a = ap.parse_args()

    from graphrag.qa import GraphRAGQA
    from graphrag.retriever import GraphRAGRetriever
    qa = GraphRAGQA(GraphRAGRetriever(use_dense=not a.no_dense), use_llm=a.llm)
    bench = load_benchmark(a.benchmark)
    print(f"{len(bench)} questions, modes {a.modes}, llm={a.llm}")
    out = evaluate(bench, qa, a.modes, a.k, a.llm and qa.llm is not None)

    print("\nSummary")
    for key, vals in out["summary"].items():
        print(f"  {key:18} " + "  ".join(f"{k}={v}" for k, v in vals.items() if v is not None))

    d = config.store_file("eval")
    os.makedirs(d, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with open(os.path.join(d, f"{stamp}.json"), "w", encoding="utf-8") as f:
        json.dump({"benchmark": a.benchmark, "config": {k: config.get(k) for k in
                   ("SEED_K", "MAX_HOPS", "TOP_N_PER_HOP", "HOP_DECAY", "TOKEN_BUDGET", "EDGE_WEIGHTS")},
                   **out}, f, indent=2)
    with open(os.path.join(d, f"{stamp}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out["rows"][0].keys()))
        w.writeheader()
        w.writerows(out["rows"])
    print(f"\nWrote {d}/{stamp}.json and .csv")


if __name__ == "__main__":
    main()
