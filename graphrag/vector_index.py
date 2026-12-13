"""
Two indexes over the same clause-aligned chunks (slide 13):

* BM25 (rank_bm25) catches exact tokens: "cause #7", IE names, timer T3560;
* dense BAAI/bge-m3 vectors in ChromaDB catch paraphrase.

Chunk ids are "<node_id>#<n>", so every hit maps straight to its graph node:
that is how seeds hand over to traversal.

ChromaDB / sentence-transformers are imported lazily; without them the
pipeline runs BM25-only (with a warning) so parsing, graph building and the
tests work on a machine without torch.
"""
from __future__ import annotations

import math
import re

import numpy as np

from graphrag import config
from graphrag.chunker import Chunk

TOKEN = re.compile(r"[a-z0-9]+(?:[.\-'][a-z0-9]+)*")
STOP = set("""a an the of to in for on and or is are be by with as at that this from it its
which shall may can not if when than then there their these those such into""".split())


def _stem(t: str) -> str:
    """Prefix stemming for plain words (authenticated / authentication -> 'authent').
    Identifiers with digits (5gmm, t3560, 24.501) are kept verbatim."""
    return t[:7] if len(t) > 7 and t.isalpha() else t


def tokenize(text: str) -> list[str]:
    toks = TOKEN.findall(text.lower())
    out = []
    for t in toks:
        if t in STOP:
            continue
        out.append(_stem(t))
        if "." in t or "-" in t:        # "5gmm-registered" also matches "5gmm", "registered"
            out.extend(_stem(p) for p in re.split(r"[.\-]", t) if p and p not in STOP)
    return out


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.ids = [c.chunk_id for c in chunks]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.bm25 = BM25Okapi([tokenize(c.embed_text) for c in chunks])

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=float)

    def search(self, query: str, k: int, allowed: set[str] | None = None,
               scores: np.ndarray | None = None) -> list[tuple[str, float]]:
        s = self.scores(query) if scores is None else scores
        order = np.argsort(-s)
        out = []
        for i in order:
            if s[i] <= 0:
                break
            c = self.chunks[i]
            if allowed is not None and c.spec not in allowed:
                continue
            out.append((c.chunk_id, float(s[i])))
            if len(out) >= k:
                break
        return out


class DenseIndex:
    """bge-m3 vectors in a persistent ChromaDB collection."""

    def __init__(self, create: bool = False):
        import chromadb
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
        self.ef = SentenceTransformerEmbeddingFunction(model_name=config.get("EMBEDDING_MODEL"))
        self.client = chromadb.PersistentClient(path=config.store_file("chroma"))
        name = config.get("CHROMA_COLLECTION")
        if create:
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
        self.col = self.client.get_or_create_collection(name=name, embedding_function=self.ef,
                                                        metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self.col.count()

    def add(self, chunks: list[Chunk], batch: int = 256) -> None:
        for i in range(0, len(chunks), batch):
            b = chunks[i:i + batch]
            self.col.add(ids=[c.chunk_id for c in b], documents=[c.embed_text for c in b],
                         metadatas=[c.metadata() for c in b])
            print(f"  embedded {min(i + batch, len(chunks))}/{len(chunks)}", flush=True)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(self.ef([text])[0], dtype=float)

    def search(self, query_vec: np.ndarray, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        where = None
        if allowed:
            where = {"spec": {"$in": sorted(allowed)}} if len(allowed) > 1 else {"spec": next(iter(allowed))}
        res = self.col.query(query_embeddings=[query_vec.tolist()], n_results=k, where=where,
                             include=["distances"])
        return [(cid, 1.0 - dist) for cid, dist in zip(res["ids"][0], res["distances"][0])]

    def embeddings(self, chunk_ids: list[str]) -> dict[str, np.ndarray]:
        if not chunk_ids:
            return {}
        res = self.col.get(ids=chunk_ids, include=["embeddings"])
        return {cid: np.asarray(e, dtype=float) for cid, e in zip(res["ids"], res["embeddings"])}


def try_dense(create: bool = False) -> DenseIndex | None:
    try:
        return DenseIndex(create=create)
    except ImportError as e:
        print(f"[graphrag] dense index disabled ({e}); running BM25-only.")
    except Exception as e:
        print(f"[graphrag] dense index unavailable ({e}); running BM25-only.")
    return None


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)
