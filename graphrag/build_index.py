"""
Offline build of the Graph-RAG index for the frozen Release 18 corpus.

    python -m graphrag.build_index                 # parse (cached) -> graph -> chunks -> dense
    python -m graphrag.build_index --skip-dense    # no torch / ChromaDB needed
    python -m graphrag.build_index --force-parse   # re-parse PDFs (slow: ruled-table detection)
    python -m graphrag.build_index --specs 24.501 33.501

Outputs in graphrag_store/:
    parsed/<spec>.json      parse cache (clause tree, tables, reference list)
    graph.db                nodes, typed edges, references, chunks, metrics
    chroma/                 bge-m3 vectors keyed by chunk id (node_id#n)
    corpus_manifest.json    pinned versions + SHA-256 of every PDF
    graph_stats.json        resolution / dangling rates, edge types, spec pairs
"""
from __future__ import annotations

import argparse
import json
import os
import time

from graphrag import config
from graphrag.corpus import CORPUS, CORPUS_BY_SPEC, spec_path, write_manifest
from graphrag.pdf_parser import ParsedSpec, parse_pdf


def parse_corpus(specs: list[str], force: bool) -> list[ParsedSpec]:
    cache_dir = config.store_file("parsed")
    os.makedirs(cache_dir, exist_ok=True)
    out = []
    for spec in specs:
        e = CORPUS_BY_SPEC[spec]
        cache = os.path.join(cache_dir, f"{spec}.json")
        if os.path.exists(cache) and not force:
            ps = ParsedSpec.from_json(cache)
            print(f"  {e.label}: cached ({len(ps.clauses)} clauses)")
        else:
            path = spec_path(e)
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} missing; the frozen corpus must contain {e.label}")
            t = time.time()
            ps = parse_pdf(path, spec, e.version)
            ps.to_json(cache)
            print(f"  {e.label}: parsed in {time.time() - t:.0f}s {ps.stats}")
        if ps.version != e.version:
            print(f"  WARNING: {spec} PDF is v{ps.version}, corpus pins v{e.version}")
        out.append(ps)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specs", nargs="*", default=[e.spec for e in CORPUS])
    ap.add_argument("--force-parse", action="store_true")
    ap.add_argument("--skip-dense", action="store_true")
    a = ap.parse_args()

    print("1/5 Parsing PDFs")
    parsed = parse_corpus(a.specs, a.force_parse)

    print("2/5 Building typed clause graph")
    from graphrag.graph_builder import GraphBuilder, ClauseGraph
    gb = GraphBuilder(parsed)
    G = gb.build()
    db = gb.save()
    with open(config.store_file("graph_stats.json"), "w", encoding="utf-8") as f:
        json.dump(gb.stats, f, indent=2)
    o = gb.stats["overall"]
    print(f"  {G.number_of_nodes()} nodes, {G.number_of_edges()} edges -> {db}")
    print(f"  references {o['references']}, resolution rate {o['resolution_rate']:.1%} "
          f"(exact {o['exact_resolution_rate']:.1%}), dangling {o['dangling_rate']:.1%}")
    print(f"  edge types {gb.stats['edge_types']}")

    print("3/5 Clause-aligned chunking")
    from graphrag.chunker import ClauseChunker, save_chunks
    graph = ClauseGraph(db)
    chunks = ClauseChunker(graph).chunk_all()
    save_chunks(chunks, db)
    by_type: dict[str, int] = {}
    for c in chunks:
        by_type[c.content_type] = by_type.get(c.content_type, 0) + 1
    print(f"  {len(chunks)} chunks {by_type}")

    print("3b  Figures (call flows, architectures) -> graphrag_store/figures")
    from graphrag.figures import build_all as build_figures
    counts = build_figures(db)
    print(f"  {sum(counts.values())} figures")

    print("4/5 Dense index (bge-m3 -> ChromaDB)")
    if a.skip_dense:
        print("  skipped (--skip-dense): retrieval will run BM25-only")
    else:
        from graphrag.vector_index import try_dense
        dense = try_dense(create=True)
        if dense is None:
            print("  install chromadb + sentence-transformers to enable dense retrieval")
        else:
            t = time.time()
            dense.add(chunks)
            print(f"  {dense.count()} vectors in {time.time() - t:.0f}s")

    print("5/5 Corpus manifest")
    print("  " + write_manifest(parsed_versions={p.spec: p.version for p in parsed}))


if __name__ == "__main__":
    main()
