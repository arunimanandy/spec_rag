"""
Graph-RAG for 3GPP: cross-specification reference traversal, evidence grounding
and corpus boundaries (BITS Pilani AIMLCZG628T dissertation, 2024AC05007).

Pipeline
--------
OFFLINE (once per frozen corpus)        python -m graphrag.build_index
    corpus.py            frozen Release 18 manifest (7 specs, pinned versions)
    pdf_parser.py        PDF -> clause tree, tables, reference list (clause 2)
    citation_extractor   syntax-tolerant citation detection + edge typing
    graph_builder.py     resolve citations -> typed clause-level graph (SQLite)
    chunker.py           clause-aligned chunks with contextual prefix
    vector_index.py      bge-m3 vectors in ChromaDB + BM25 over the same chunks

ONLINE (per question)                    python -m graphrag.qa "question"
    retriever.py         hybrid seed retrieval + typed, budgeted multi-hop traversal
    grounding.py         clause-cited answer, claim verification, repair, abstention
    qa.py                end-to-end pipeline, boundary notices

EVALUATION                               python -m graphrag.evaluation.run_eval
    evaluation/          recall@k, grounding accuracy, traversal fidelity,
                         boundary honesty, resolution / dangling rates, cost
"""

__all__ = ["corpus", "pdf_parser", "citation_extractor", "graph_builder",
           "chunker", "retriever", "grounding", "qa"]
