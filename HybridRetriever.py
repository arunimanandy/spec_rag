"""
HybridRetriever: Unified retriever composing BM25 + Dense + RRF + Reranker + Protocol filtering.
Integrates existing components from baseline/ into the main pipeline.
"""
import json
import sys
sys.path.append("baseline")

from DBClient import DBClient
from baseline.BM25Retriever import BM25Retriever
try:
    from baseline.reranker import get_rerank_scores, load_reranker
    _RERANKER_AVAILABLE = True
except ImportError:
    _RERANKER_AVAILABLE = False
    print("Warning: reranker not available (torch/transformers not installed). Disabling reranker.")
from HypotheticalDocGenerator import HypotheticalDocGenerator
from ReferenceExtractor import ReferenceExtractor
from utils import Document
from settings import config
from CollectionNames import SPECS_AND_DISCUSSIONS as SPEC_COLL_NAME

PROTOCOLS = ['ngap', 'xnap', 'f1ap', 's1ap', 'diameter', 'gtp', 'nas', 'pfcp', 'ran']


class HybridRetriever:
    def __init__(self, db_dir_path=config["CHROMA_DIR"], collection_name=SPEC_COLL_NAME,
                 use_reranker=True, use_bm25=True):
        self.db_client = DBClient(
            embedding_model_name='BAAI/bge-m3',
            collection_name=collection_name,
            db_dir_path=db_dir_path
        )
        self.hdg = HypotheticalDocGenerator()
        self.ref_extractor = ReferenceExtractor()

        # BM25
        self.use_bm25 = use_bm25
        self.bm25 = None
        self._bm25_initialized = False
        if use_bm25:
            self._init_bm25()

        # Reranker
        self.use_reranker = use_reranker and _RERANKER_AVAILABLE
        self.reranker_model = None
        self.tokenizer = None
        if self.use_reranker:
            try:
                self.reranker_model, self.tokenizer = load_reranker()
            except Exception as e:
                print(f"Warning: Could not load reranker: {e}. Disabling reranker.")
                self.use_reranker = False

    def _init_bm25(self):
        """Lazily load all spec docs into BM25 index."""
        if self._bm25_initialized:
            return
        try:
            self.bm25 = BM25Retriever()
            all_docs = self.db_client.getAllDocsFromDB()
            if all_docs:
                self.bm25.from_documents(all_docs)
                self._bm25_initialized = True
            else:
                print("Warning: No documents in DB for BM25 index.")
                self.use_bm25 = False
        except Exception as e:
            print(f"Warning: Could not initialize BM25: {e}. Disabling BM25.")
            self.use_bm25 = False

    # ── Protocol Detection ──────────────────────────────────────────────

    def detect_protocol(self, text: str) -> list[str]:
        """Detect protocol names mentioned in text."""
        text_lower = text.lower()
        return [p for p in PROTOCOLS if p in text_lower]

    def build_protocol_filter(self, query: str) -> dict:
        """Build ChromaDB metadata filter from detected protocol names."""
        found = self.detect_protocol(query)
        if not found:
            return {}
        if len(found) == 1:
            return {'protocol': {'$eq': found[0]}}
        return {'$or': [{'protocol': {'$eq': p}} for p in found]}

    # ── Dense Retrieval ─────────────────────────────────────────────────

    def _dense_retrieve(self, query_text: str, k: int, metadata_filter: dict = {}) -> list[tuple]:
        """Dense retrieval with cosine similarity scores.
        Returns list of (Document, cosine_score) tuples."""
        resp = self.db_client.queryDBWithScores(query_text=query_text, k=k, filter=metadata_filter)
        results = []
        for doc, meta, dist in zip(
            resp['documents'][0], resp['metadatas'][0], resp['distances'][0]
        ):
            results.append((Document(page_content=doc, metadata=meta), 1 - dist))
        return results

    # ── RRF Fusion ──────────────────────────────────────────────────────

    def _compute_rrf(self, bm25_results: list, dense_results: list[tuple],
                     num_to_return: int) -> list[Document]:
        """Reciprocal Rank Fusion of BM25 and dense results.
        Adapted from baseline/chat3GPP_analogue.py Chat3GPPRetriever._compute_rrf_with_scores()."""
        RRF_K = 60
        all_docs = {}

        for rank, doc in enumerate(bm25_results):
            str_meta = json.dumps(doc.metadata, sort_keys=True)
            key = (doc.page_content[:200], str_meta)
            all_docs[key] = {"bm25_rank": rank + 1, "vector_rank": None, "doc": doc}

        for rank, (doc, _score) in enumerate(dense_results):
            str_meta = json.dumps(doc.metadata, sort_keys=True)
            key = (doc.page_content[:200], str_meta)
            if key not in all_docs:
                all_docs[key] = {"bm25_rank": None, "vector_rank": rank + 1, "doc": doc}
            else:
                all_docs[key]["vector_rank"] = rank + 1

        scored = []
        for key, info in all_docs.items():
            bm25_rank = info["bm25_rank"] if info["bm25_rank"] is not None else float("inf")
            vector_rank = info["vector_rank"] if info["vector_rank"] is not None else float("inf")
            rrf_score = (1 / (RRF_K + bm25_rank)) + (1 / (RRF_K + vector_rank))
            scored.append((info["doc"], rrf_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _score in scored[:num_to_return]]

    # ── Reranking ───────────────────────────────────────────────────────

    def _rerank(self, query: str, docs: list[Document], top_k: int) -> list[Document]:
        """Cross-encoder reranking using BGE-reranker-large."""
        if not self.use_reranker or not docs or self.reranker_model is None:
            return docs[:top_k]
        scored = get_rerank_scores(
            model=self.reranker_model, tokenizer=self.tokenizer,
            query=query, docs=docs
        )
        return [doc for doc, _score in scored[:top_k]]

    # ── Main Search ─────────────────────────────────────────────────────

    def search(self, query: str, spec_id: str = None, section: str = None,
               protocol: str = None, top_k: int = 10,
               use_hyde: bool = True) -> list[dict]:
        """Main search method combining all retrieval strategies.

        Args:
            query: Natural language search query
            spec_id: Filter to specific spec (e.g., '38.413')
            section: Filter to specific section (e.g., '9.3.1.2')
            protocol: Filter by protocol (e.g., 'ngap')
            top_k: Number of results to return
            use_hyde: Whether to use HyDE query expansion

        Returns:
            List of dicts with 'content', 'metadata', 'score' keys.
        """
        # 1. Build metadata filter
        metadata_filter = self._build_combined_filter(query, spec_id, section, protocol)

        # 2. HyDE query expansion
        search_query = query
        if use_hyde:
            hyp_doc = self.hdg.generate_hypothetical_document(query)
            if hyp_doc:
                search_query = hyp_doc

        # 3. Retrieval
        retrieve_k = top_k * 3  # over-retrieve for fusion/reranking

        if self.use_bm25 and self._bm25_initialized:
            # Hybrid: BM25 + Dense + RRF
            dense_results = self._dense_retrieve(search_query, k=retrieve_k, metadata_filter=metadata_filter)
            bm25_results = self.bm25.invoke(query, k=retrieve_k)  # use original query for BM25

            # Apply metadata filter to BM25 results (BM25 doesn't support filters natively)
            if protocol:
                bm25_results = [d for d in bm25_results if d.metadata.get('protocol') == protocol]
            if spec_id:
                bm25_results = [d for d in bm25_results if d.metadata.get('docID') == spec_id]

            # RRF fusion
            fused_docs = self._compute_rrf(bm25_results, dense_results, num_to_return=retrieve_k // 3)
        else:
            # Dense only
            dense_results = self._dense_retrieve(search_query, k=retrieve_k, metadata_filter=metadata_filter)
            fused_docs = [doc for doc, _score in dense_results]

        # 4. Rerank
        final_docs = self._rerank(query, fused_docs, top_k=top_k)

        # 5. Format results
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "spec_id": doc.metadata.get("docID", ""),
                "section": doc.metadata.get("section", ""),
                "protocol": doc.metadata.get("protocol", ""),
                "source": doc.metadata.get("source", ""),
            }
            for doc in final_docs
        ]

    def search_docs(self, query: str, top_k: int = 10, metadata_filter: dict = {},
                    use_hyde: bool = True) -> list[Document]:
        """Search returning raw Document objects (for internal use by other tools)."""
        search_query = query
        if use_hyde:
            hyp_doc = self.hdg.generate_hypothetical_document(query)
            if hyp_doc:
                search_query = hyp_doc

        dense_results = self._dense_retrieve(search_query, k=top_k, metadata_filter=metadata_filter)
        return [doc for doc, _score in dense_results]

    # ── Filter Building ─────────────────────────────────────────────────

    def _build_combined_filter(self, query: str, spec_id: str = None,
                               section: str = None, protocol: str = None) -> dict:
        """Build a combined ChromaDB metadata filter."""
        filters = []

        # Protocol: from explicit param or auto-detected from query
        if protocol:
            filters.append({'protocol': {'$eq': protocol}})
        else:
            proto_filter = self.build_protocol_filter(query)
            if proto_filter:
                filters.append(proto_filter)

        if spec_id:
            filters.append({'docID': {'$eq': spec_id}})

        if section:
            filters.append({'section': {'$eq': section}})

        if not filters:
            return {}
        if len(filters) == 1:
            return filters[0]
        return {'$and': filters}
