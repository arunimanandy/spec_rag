"""
Draft cross-spec benchmark questions from graph paths (slide 21: gold labels
are slow to write, so generate candidates and have experts review them).

    python -m graphrag.evaluation.generate_candidates --n 60            # paths only
    python -m graphrag.evaluation.generate_candidates --n 60 --llm      # + drafted question text

Each candidate is a strong (NORMATIVE / DEFINITION / PROCEDURAL) citation
between two in-corpus specs, optionally extended by a second hop, plus
boundary candidates (a strong citation leaving the corpus). Output is JSONL in
the benchmark format with "status": "needs_review"; reviewers fix the
question text and gold evidence, then set "status": "approved".
"""
from __future__ import annotations

import argparse
import json
import os
import random

from graphrag import config
from graphrag.graph_builder import ClauseGraph

STRONG = {"NORMATIVE", "DEFINITION", "PROCEDURAL"}

DRAFT_SYSTEM = ("You write evaluation questions for a 3GPP question-answering system. Given a citing clause "
                "and the clause(s) it depends on, write ONE natural engineer question whose complete answer "
                "needs ALL the given clauses. Do not mention clause numbers or spec numbers. "
                'Return JSON {"question": "..."}')


def _snippet(g: ClauseGraph, nid: str, n: int = 600) -> str:
    d = g.node(nid)
    return f"{g.label(nid)} {d.get('title', '')}\n{(d.get('text') or '')[:n]}"


def candidates(g: ClauseGraph, n: int, seed: int = 7, boundary_share: float = 0.2) -> list[dict]:
    rnd = random.Random(seed)
    cross, bound = [], []
    for u, v, e in g.G.edges(data=True):
        t = e.get("type")
        if t not in STRONG or e.get("resolution") not in ("exact", "range", "table", "boundary"):
            continue
        du, dv = g.G.nodes[u], g.G.nodes.get(v, {})
        if du.get("kind") not in ("clause", "annex", "ie"):
            continue
        if dv.get("kind") == "boundary":
            bound.append((u, v, e))
        elif dv.get("spec") != du.get("spec") and len(dv.get("text") or "") > 200:
            cross.append((u, v, e))
    rnd.shuffle(cross)
    rnd.shuffle(bound)

    out = []
    n_bound = int(n * boundary_share)
    for u, v, e in cross[: n - n_bound]:
        path = [[u, v]]
        # optional second hop out of v
        nxt = [(w, ee) for _, w, ee in g.G.out_edges(v, data=True)
               if ee.get("type") in STRONG and ee.get("resolution") == "exact" and w != u
               and g.G.nodes.get(w, {}).get("kind") in ("clause", "annex")]
        if nxt and rnd.random() < 0.4:
            w, _ = rnd.choice(nxt)
            path.append([v, w])
        gold = list(dict.fromkeys([p for edge in path for p in edge]))
        out.append({"id": f"CAND-X{len(out) + 1}", "type": "cross", "question": "",
                    "gold_evidence": gold, "gold_paths": path, "gold_boundary": [],
                    "edge_type": e.get("type"), "sentence": e.get("sentence", ""), "status": "needs_review"})
    for u, v, e in bound[:n_bound]:
        out.append({"id": f"CAND-B{len(out) + 1}", "type": "boundary", "question": "",
                    "gold_evidence": [u], "gold_paths": [], "gold_boundary": [g.G.nodes[v]["spec"]],
                    "edge_type": e.get("type"), "sentence": e.get("sentence", ""), "status": "needs_review"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    g = ClauseGraph()
    cands = candidates(g, a.n)
    llm = None
    if a.llm:
        from graphrag.llm import LLM
        llm = LLM()
    for c in cands:
        if llm:
            ctx = "\n\n".join(_snippet(g, nid) for nid in c["gold_evidence"])
            c["question"] = llm.chat_json(DRAFT_SYSTEM, f"Citing sentence: {c['sentence']}\n\n{ctx}").get("question", "")
    out = a.out or config.store_file("benchmark_candidates.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(cands)} candidates -> {out}")


if __name__ == "__main__":
    main()
