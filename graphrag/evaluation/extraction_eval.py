"""
Precision / recall of citation extraction on a hand-labelled sample (slide 14).

1. Sample clauses (stratified per spec) and pre-fill the extractor's output:
       python -m graphrag.evaluation.extraction_eval sample --per-spec 15
   -> graphrag_store/extraction_sample.jsonl

2. Hand-label: in each line, edit "gold" so it lists every citation really
   present in "text", as {"spec": "33.501" | null (same spec), "kind":
   "clause|table|annex|spec", "target": "6.1.3" | null}. Start from "predicted";
   delete false positives, add misses. Set "labelled": true.

3. Score:
       python -m graphrag.evaluation.extraction_eval score graphrag_store/extraction_sample.jsonl
   Matching is on (spec, kind, target); ranges count once per expanded endpoint pair.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

from graphrag import config
from graphrag.citation_extractor import CitationExtractor
from graphrag.pdf_parser import ParsedSpec


def _flatten(cites) -> list[dict]:
    out = []
    for c in cites:
        if c.target_kind == "spec":
            out.append({"spec": c.target_spec, "kind": "spec", "target": None})
        for t in c.targets:
            out.append({"spec": c.target_spec, "kind": c.target_kind, "target": t})
        for a, b in c.ranges:
            out.append({"spec": c.target_spec, "kind": "clause", "target": f"{a} to {b}"})
    return out


def sample(per_spec: int, seed: int = 11) -> str:
    import glob, os
    rnd = random.Random(seed)
    out_path = config.store_file("extraction_sample.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for path in sorted(glob.glob(os.path.join(config.store_file("parsed"), "*.json"))):
            ps = ParsedSpec.from_json(path)
            ex = CitationExtractor(ps.spec, {k: r.spec for k, r in ps.references.items()})
            pool = [c for c in ps.clauses if 200 < len(c.text) < 2500 and not c.clause_id.startswith(("1", "2"))]
            for c in rnd.sample(pool, min(per_spec, len(pool))):
                pred = _flatten(ex.extract(c.text))
                f.write(json.dumps({"node_id": c.node_id, "text": c.text, "predicted": pred,
                                    "gold": pred, "labelled": False}, ensure_ascii=False) + "\n")
    return out_path


def score(path: str) -> dict:
    tp = fp = fn = 0
    per_spec = defaultdict(lambda: [0, 0, 0])
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("labelled"):
                continue
            n += 1
            key = lambda d: (d.get("spec"), d.get("kind"), d.get("target"))
            pred = [key(d) for d in r["predicted"]]
            gold = [key(d) for d in r["gold"]]
            g_left = list(gold)
            t = 0
            for p in pred:
                if p in g_left:
                    g_left.remove(p)
                    t += 1
            spec = r["node_id"].split(":")[0]
            per_spec[spec][0] += t
            per_spec[spec][1] += len(pred) - t
            per_spec[spec][2] += len(g_left)
            tp, fp, fn = tp + t, fp + len(pred) - t, fn + len(g_left)

    def prf(t, p, n_):
        prec = t / (t + p) if t + p else 0.0
        rec = t / (t + n_) if t + n_ else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": t, "fp": p, "fn": n_}

    return {"labelled_clauses": n, "overall": prf(tp, fp, fn),
            "per_spec": {s: prf(*v) for s, v in sorted(per_spec.items())}}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--per-spec", type=int, default=15)
    sc = sub.add_parser("score")
    sc.add_argument("path")
    a = ap.parse_args()
    if a.cmd == "sample":
        print(sample(a.per_spec))
    else:
        print(json.dumps(score(a.path), indent=2))


if __name__ == "__main__":
    main()
