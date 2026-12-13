"""
Graph-RAG configuration.

Values come from the optional ``GRAPHRAG`` block of settings.yml (see
settings.example.yml); everything has a default so the offline parsing and
graph-building steps run without settings.yml, an API key, or ChromaDB.
"""
from __future__ import annotations

import os
from typing import Any

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS: dict[str, Any] = {
    # Corpus / storage
    "CORPUS_DIR": "data_rel18",
    "STORE_DIR": "graphrag_store",            # graph.db, chroma/, manifest
    "CHROMA_COLLECTION": "graphrag_rel18",
    "EMBEDDING_MODEL": "BAAI/bge-m3",

    # Chunking (same sizes as the baseline so the comparison is fair)
    "CHUNK_SIZE": 1500,
    "CHUNK_OVERLAP": 200,
    "TABLE_CHUNK_MAX_SIZE": 4000,

    # Seed retrieval
    "SEED_K": 8,                 # seed clauses handed to traversal
    "CANDIDATE_K": 40,           # per retriever (BM25 / dense) before RRF
    "RRF_K": 60,
    "USE_RERANKER": False,       # BGE cross-encoder; heavy on CPU

    # Traversal
    "MAX_HOPS": 2,
    "TOP_N_PER_HOP": 6,          # neighbours kept per hop (hub control)
    "HOP_DECAY": 0.6,
    "MIN_SCORE": 0.05,
    "TOKEN_BUDGET": 6000,        # evidence budget in (approx.) tokens
    "EDGE_WEIGHTS": {
        "NORMATIVE": 1.0,
        "DEFINITION": 0.9,
        "PROCEDURAL": 0.8,
        "INFORMATIVE": 0.4,
        "CONTAINS": 0.3,
    },

    # Generation / grounding
    "LLM_MODEL": None,           # falls back to settings.yml MODEL_NAME
    "GROUNDING_MODE": "llm",     # llm | lexical | off
    "LEXICAL_SUPPORT_THRESHOLD": 0.35,
}


def _load_settings_yml() -> dict:
    path = os.path.join(ROOT_DIR, "settings.yml")
    if not os.path.exists(path):
        return {}
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


_SETTINGS = _load_settings_yml()
_GRAPHRAG = dict(DEFAULTS)
_GRAPHRAG.update(_SETTINGS.get("GRAPHRAG") or {})
if isinstance(_SETTINGS.get("GRAPHRAG", {}).get("EDGE_WEIGHTS"), dict):
    _GRAPHRAG["EDGE_WEIGHTS"] = {**DEFAULTS["EDGE_WEIGHTS"], **_SETTINGS["GRAPHRAG"]["EDGE_WEIGHTS"]}


def get(key: str, default: Any = None) -> Any:
    return _GRAPHRAG.get(key, default)


def settings_value(key: str, default: Any = None) -> Any:
    """Top-level settings.yml value (API_KEY, MODEL_NAME, ...)."""
    return _SETTINGS.get(key, default)


def path(key: str) -> str:
    """Resolve a directory setting relative to the project root."""
    p = _GRAPHRAG[key]
    return p if os.path.isabs(p) else os.path.join(ROOT_DIR, p)


def store_file(name: str) -> str:
    d = path("STORE_DIR")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def api_key() -> str:
    return os.environ.get("OPENAI_API_KEY") or _SETTINGS.get("API_KEY", "")


def llm_model() -> str:
    return _GRAPHRAG.get("LLM_MODEL") or _SETTINGS.get("MODEL_NAME", "gpt-4o-mini")
