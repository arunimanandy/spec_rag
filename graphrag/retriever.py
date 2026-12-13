"""
Graph-RAG retrieval: hybrid seed search + typed, budgeted multi-hop traversal.

Seed      BM25 + dense (bge-m3) over clause chunks, Reciprocal Rank Fusion
          (k = 60), optional BGE cross-encoder rerank; chunk hits are
          aggregated to their clause node.
Expand    follow typed citation edges, NORMATIVE and DEFINITION first;
          score(v) = sim(query, v) x w(edge type) x decay^hop x sqrt(score(parent))
Stop      max hops, top-n per hop, minimum score, token budget.
Assemble  evidence ordered by path (seed -> hop1 -> hop2), with explicit
          chains such as "24.501 #5.5.1 -> 33.501 #6.1.3 (NORMATIVE)".

Corpus boundaries (slide 19): an edge to a document outside the corpus
produces a BoundaryNotice instead of evidence; a spec-level citation into
the corpus ("see 3GPP TS 33.501 [24]") is resolved at query time to the most
relevant clauses of that spec, using the query plus the citing sentence.

``max_hops=0`` gives the vector-only baseline over the *same* chunks and
seed retriever, so the comparison isolates the effect of the graph.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict

import numpy as np

from graphrag import config
from graphrag.chunker import Chunk, load_chunks
from graphrag.graph_builder import ClauseGraph
from graphrag.vector_index import BM25Index, try_dense, cosine, approx_tokens


@dataclass
class EvidenceItem:
    node_id: str
    label: str
    spec: str
    version: str
    clause_id: str
    title: str
    text: str
    score: float
    hop: int
    role: str                                   # seed | expanded
    path: list[tuple[str, str]] = field(default_factory=list)   # [(node_id, edge_type into it)]
    via_sentence: str = ""                      # citing sentence of the last edge


@dataclass
class BoundaryNotice:
    doc: str
    title: str
    doc_type: str
    cited_from: str                             # node label
    edge_type: str
    target: str                                 # "29.509 clause 5.2"
    sentence: str

    def short(self) -> str:
        """One compact line for answers: 'Annex C of TS 23.122 – NAS functions in idle mode (cited by 24.501 #5.5.1.2.4)'."""
        name = f"TS {self.doc}" if self.doc[:2].isdigit() else self.doc
        what = self.target or name
        what = what[0].upper() + what[1:] if what else name
        ttl = f" – {self.title}" if self.title else ""
        return f"{what}{ttl} (cited by {self.cited_from})"

    def text(self) -> str:
        name = f"TS {self.doc}" if self.doc[:2].isdigit() else self.doc
        what = self.target or name
        ttl = f' ("{self.title}")' if self.title else ""
        return (f"{self.cited_from} delegates to {what}{ttl}, which is outside the indexed corpus; "
                f"that detail is not answered from the specifications.")


@dataclass
class Evidence:
    query: str
    items: list[EvidenceItem]
    boundaries: list[BoundaryNotice]
    chains: list[str]
    stats: dict

    def to_dict(self) -> dict:
        return asdict(self)

    def node_ids(self) -> list[str]:
        return [i.node_id for i in self.items]


class GraphRAGRetriever:
    def __init__(self, graph: ClauseGraph | None = None, chunks: list[Chunk] | None = None,
                 use_dense: bool = True, use_reranker: bool | None = None):
        self.g = graph or ClauseGraph()
        self.chunks = chunks if chunks is not None else load_chunks(self.g.db_path)
        if not self.chunks:
            raise RuntimeError("No chunks in graph.db; run `python -m graphrag.build_index` first")
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.node_chunks: dict[str, list[str]] = {}
        for c in self.chunks:
            self.node_chunks.setdefault(c.node_id, []).append(c.chunk_id)
        self.bm25 = BM25Index(self.chunks)
        self.dense = try_dense() if use_dense else None
        if self.dense is not None and self.dense.count() == 0:
            print("[graphrag] dense collection is empty; running BM25-only.")
            self.dense = None
        self.reranker = None
        if use_reranker if use_reranker is not None else config.get("USE_RERANKER"):
            self._load_reranker()
        self.w = config.get("EDGE_WEIGHTS")

    def _load_reranker(self):
        try:
            import sys, os
            sys.path.append(os.path.join(config.ROOT_DIR, "baseline"))
            from baseline.reranker import load_reranker, get_rerank_scores
            self.reranker = (load_reranker(), get_rerank_scores)
        except Exception as e:
            print(f"[graphrag] reranker disabled ({e})")

    # ── per-query similarity context ─────────────────────────────────────────
    class _QueryCtx:
        def __init__(self, r: "GraphRAGRetriever", query: str):
            self.query = query
            self.bm25_scores = r.bm25.scores(query)
            mx = float(self.bm25_scores.max()) if len(self.bm25_scores) else 0.0
            self.bm25_norm = self.bm25_scores / mx if mx > 0 else self.bm25_scores
            self.qvec = r.dense.embed_query(query) if r.dense is not None else None
            self.emb_cache: dict[str, np.ndarray] = {}

    def _chunk_sim(self, ctx: _QueryCtx, chunk_ids: list[str]) -> dict[str, float]:
        sims = {cid: float(ctx.bm25_norm[self.bm25.pos[cid]]) for cid in chunk_ids}
        if ctx.qvec is not None:
            need = [c for c in chunk_ids if c not in ctx.emb_cache]
            ctx.emb_cache.update(self.dense.embeddings(need))
            for cid in chunk_ids:
                if cid in ctx.emb_cache:
                    # dense cosine of bge-m3 sits roughly in [0.3, 0.8]; rescale, blend with BM25
                    d = max(0.0, (cosine(ctx.qvec, ctx.emb_cache[cid]) - 0.3) / 0.5)
                    sims[cid] = 0.7 * min(d, 1.0) + 0.3 * sims[cid]
        return sims

    def node_similarity(self, ctx: _QueryCtx, nid: str) -> tuple[float, str | None]:
        """Best chunk of the node: (similarity in [0,1], chunk_id)."""
        cids = self.node_chunks.get(nid, [])
        if not cids:
            # heading-only clause: use its children
            kids = [k for k in self.g.children(nid) if k in self.node_chunks][:8]
            cids = [c for k in kids for c in self.node_chunks[k]]
        if not cids:
            return 0.0, None
        sims = self._chunk_sim(ctx, cids)
        best = max(sims, key=sims.get)
        return sims[best], best

    # ── seed retrieval ───────────────────────────────────────────────────────
    def seed(self, query: str, k: int | None = None, specs: set[str] | None = None,
             ctx: _QueryCtx | None = None) -> list[tuple[str, float, str]]:
        """-> [(node_id, score in (0,1], best chunk_id)] ordered by score."""
        k = k or config.get("SEED_K")
        cand = config.get("CANDIDATE_K")
        rrf_k = config.get("RRF_K")
        ctx = ctx or self._QueryCtx(self, query)

        bm = self.bm25.search(query, cand, allowed=specs, scores=ctx.bm25_scores)
        dn = self.dense.search(ctx.qvec, cand, allowed=specs) if ctx.qvec is not None else []
        fused: dict[str, float] = {}
        for rank, (cid, _) in enumerate(bm):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, (cid, _) in enumerate(dn):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])

        if self.reranker is not None and ranked:
            (model, tok), score_fn = self.reranker
            from utils import Document
            docs = [Document(self.by_id[c].embed_text, {"chunk_id": c}) for c, _ in ranked[:cand]]
            scored = score_fn(model=model, tokenizer=tok, query=query, docs=docs)
            ranked = [(d.metadata["chunk_id"], float(s)) for d, s in scored]
            # map to (0,1] by rank so the scale matches RRF
            ranked = [(c, 1.0 / (rrf_k + i + 1)) for i, (c, _) in enumerate(ranked)]

        by_node: dict[str, tuple[float, str]] = {}
        for cid, s in ranked:
            nid = self.by_id[cid].node_id
            if nid not in by_node or s > by_node[nid][0]:
                by_node[nid] = (s, cid)
        top = sorted(by_node.items(), key=lambda kv: -kv[1][0])[:k]
        if not top:
            return []
        mx = top[0][1][0]
        return [(nid, s / mx, cid) for nid, (s, cid) in top]

    # ── traversal ────────────────────────────────────────────────────────────
    def retrieve(self, query: str, max_hops: int | None = None, seed_k: int | None = None,
                 specs: set[str] | None = None, token_budget: int | None = None) -> Evidence:
        t0 = time.time()
        max_hops = config.get("MAX_HOPS") if max_hops is None else max_hops
        top_n = config.get("TOP_N_PER_HOP")
        decay = config.get("HOP_DECAY")
        min_score = config.get("MIN_SCORE")
        budget = token_budget or config.get("TOKEN_BUDGET")
        ctx = self._QueryCtx(self, query)

        seeds = self.seed(query, seed_k, specs, ctx)
        best: dict[str, dict] = {}       # node_id -> {score, hop, path, chunk, sentence}
        for nid, s, cid in seeds:
            best[nid] = {"score": s, "hop": 0, "path": [(nid, "SEED")], "chunk": cid, "sentence": ""}

        boundaries: dict[tuple[str, str], BoundaryNotice] = {}
        frontier = [nid for nid, _, _ in seeds]
        expanded_edges = 0
        for hop in range(1, max_hops + 1):
            cands: dict[str, dict] = {}
            for u in frontier:
                su = best[u]["score"]
                for v, e in self._neighbours(u):
                    etype = e.get("type", "INFORMATIVE")
                    expanded_edges += 1
                    vd = self.g.G.nodes.get(v, {})
                    if vd.get("kind") == "boundary":
                        if etype != "INFORMATIVE":
                            key = (u, v)
                            boundaries.setdefault(key, BoundaryNotice(
                                vd.get("spec", v), vd.get("title", ""), vd.get("doc_type") or "",
                                self.g.label(u), etype, e.get("target_label", ""), e.get("sentence", "")))
                        continue
                    targets = [v]
                    if vd.get("kind") == "spec":           # spec-level citation into the corpus
                        targets = self._resolve_spec_level(vd["spec"], query, e.get("sentence", ""))
                    for t in targets:
                        if t == u or (t in best and best[t]["hop"] < hop):
                            continue
                        sim, cid = self.node_similarity(ctx, t)
                        score = sim * self.w.get(etype, 0.3) * (decay ** hop) * math.sqrt(su)
                        if score < min_score:
                            continue
                        if t not in cands or score > cands[t]["score"]:
                            cands[t] = {"score": score, "hop": hop, "chunk": cid,
                                        "path": best[u]["path"] + [(t, etype)],
                                        "sentence": e.get("sentence", "")}
            if not cands:
                break
            chosen = sorted(cands.items(), key=lambda kv: -kv[1]["score"])[:top_n]
            frontier = []
            for t, info in chosen:
                if t not in best or info["score"] > best[t]["score"]:
                    best[t] = info
                    frontier.append(t)
            if not frontier:
                break

        items = self._assemble(best, budget)
        rank = {i.node_id: n for n, i in enumerate(items)}
        notices, seen_docs = [], set()
        for (u, _), b in sorted(boundaries.items(), key=lambda kv: rank.get(kv[0][0], 1e9)):
            if u in rank and b.doc not in seen_docs:
                seen_docs.add(b.doc)
                notices.append(b)
        chains = [self._chain_str(i) for i in items if i.role == "expanded"]
        stats = {"latency_s": round(time.time() - t0, 3), "seeds": len(seeds), "expanded_edges": expanded_edges,
                 "evidence_nodes": len(items), "evidence_tokens": sum(approx_tokens(i.text) for i in items),
                 "max_hops": max_hops, "dense": self.dense is not None}
        return Evidence(query, items, notices, chains, stats)

    def _neighbours(self, u: str):
        """Citation edges, strongest type per target; plus children of heading-only clauses."""
        seen: dict[str, dict] = {}
        for v, e in self.g.out_citations(u):
            if v not in seen or self.w.get(e.get("type"), 0) > self.w.get(seen[v].get("type"), 0):
                seen[v] = e
        if not self.node_chunks.get(u):
            for k in self.g.children(u):
                seen.setdefault(k, {"type": "CONTAINS", "sentence": ""})
        return seen.items()

    def _resolve_spec_level(self, spec: str, query: str, sentence: str) -> list[str]:
        q = f"{query} {sentence}".strip()
        return [nid for nid, _, _ in self.seed(q, k=2, specs={spec})]

    def _assemble(self, best: dict[str, dict], budget: int) -> list[EvidenceItem]:
        # Seeds first by score, then hop-1, hop-2 ... each by score; cut at the token budget.
        order = sorted(best.items(), key=lambda kv: (kv[1]["hop"], -kv[1]["score"]))
        items, used = [], 0
        for nid, info in order:
            d = self.g.node(nid)
            text = self.by_id[info["chunk"]].text if info.get("chunk") in self.by_id else (d.get("text") or "")[:1500]
            cost = approx_tokens(text)
            if used + cost > budget and items:
                continue
            used += cost
            items.append(EvidenceItem(
                nid, self.g.label(nid), d.get("spec", ""), d.get("version", ""), d.get("clause_id", ""),
                d.get("title", ""), text, round(info["score"], 4), info["hop"],
                "seed" if info["hop"] == 0 else "expanded", info["path"], info.get("sentence", "")[:300]))
        return items

    def _chain_str(self, item: EvidenceItem) -> str:
        parts = [self.g.label(item.path[0][0])]
        for nid, etype in item.path[1:]:
            parts.append(f"-[{etype}]-> {self.g.label(nid)}")
        return " ".join(parts)
