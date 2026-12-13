"""
Metrics for the Graph-RAG evaluation (slides 19-20).

Retrieval
  recall_at_k            share of gold evidence clauses among the top-k retrieved
                         (strict: same node; lenient: same spec and one clause is
                         an ancestor/descendant of the other, e.g. 6.1.3 vs 6.1.3.2)
Traversal
  path_recall            share of gold reference edges (citing -> cited clause)
                         recovered as hops in the evidence chains
  path_precision         share of retrieved hop edges that are gold edges
Grounding
  grounding_accuracy     share of answer claims supported by their cited clauses
Boundaries
  boundary_flagged       gold out-of-corpus document appears in the boundary
                         notices / answer, or the system abstains
  version_consistency    share of cited clauses from the pinned Release 18 version
Cost
  latency, LLM tokens, evidence tokens
"""
from __future__ import annotations

import re

from graphrag.corpus import CORPUS_BY_SPEC


def _split(nid: str) -> tuple[str, str]:
    spec, _, cid = nid.partition(":")
    return spec, cid


def node_match(retrieved: str, gold: str, lenient: bool = True) -> bool:
    if retrieved == gold:
        return True
    if not lenient:
        return False
    rs, rc = _split(retrieved)
    gs, gc = _split(gold)
    if rs != gs or not rc or not gc:
        return False
    return rc.startswith(gc + ".") or gc.startswith(rc + ".") or rc.startswith(gc + "/")


def recall_at_k(retrieved: list[str], gold: list[str], k: int, lenient: bool = True) -> float | None:
    if not gold:
        return None
    top = retrieved[:k]
    hit = sum(1 for g in gold if any(node_match(r, g, lenient) for r in top))
    return hit / len(gold)


def hop_edges(evidence_items: list[dict]) -> list[tuple[str, str]]:
    """(citing, cited) pairs for every hop in the evidence chains."""
    edges = []
    for it in evidence_items:
        path = it.get("path") or []
        for (a, _), (b, _) in zip(path, path[1:]):
            if (a, b) not in edges:
                edges.append((a, b))
    return edges


def path_scores(evidence_items: list[dict], gold_edges: list[list[str]], lenient: bool = True) -> dict:
    if not gold_edges:
        return {"path_recall": None, "path_precision": None}
    got = hop_edges(evidence_items)

    def edge_match(e, g):
        return node_match(e[0], g[0], lenient) and node_match(e[1], g[1], lenient)

    rec = sum(1 for g in gold_edges if any(edge_match(e, g) for e in got)) / len(gold_edges)
    prec = (sum(1 for e in got if any(edge_match(e, g) for g in gold_edges)) / len(got)) if got else 0.0
    return {"path_recall": rec, "path_precision": prec}


def boundary_flagged(result: dict, gold_docs: list[str]) -> bool | None:
    if not gold_docs:
        return None
    blob = " ".join(result.get("boundary_notices") or []) + " " + (result.get("answer") or "")
    if result.get("abstained"):
        return True
    norm = blob.replace("TS ", "")
    return all(re.search(re.escape(d), norm) for d in gold_docs)


def version_consistency(cited_labels: list[str]) -> float | None:
    """Labels are '24.501 #5.5.1'; the graph only holds pinned versions, so this
    checks that nothing cited comes from outside the frozen corpus."""
    if not cited_labels:
        return None
    ok = sum(1 for l in cited_labels if l.split(" #")[0] in CORPUS_BY_SPEC)
    return ok / len(cited_labels)


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None
