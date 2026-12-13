"""
FastAPI server for the 3GPP Expert System.
Provides:
  - /qa                 — Full agentic Q&A (backward-compatible)
  - /agent/query        — Full agentic Q&A (new format with tool traces)
  - /tools/search_specs — Hybrid text search
  - /tools/lookup_table — Structured IE/cause value lookups
  - /tools/lookup_asn1  — ASN.1 message structure queries
  - /tools/get_procedure — Multi-spec callflow retrieval
  - /tools/get_spec_diff — Version comparison
  - /diffs, /upload, /retrieval — Legacy endpoints
"""
import json
import time
import logging
import hashlib
from functools import lru_cache

from settings import config
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import threading
import os

from AgentController import AgentController
from DBClient import DBClient
from CollectionNames import DIFFS as DIFF_COLL_NAME, UPLOADED_DOCS as UPLOADED_DOCS_COLL_NAME
from utils import Document, getAllFilesInDirMatchingFormat, convertAllDocToDocx, RequestedChunkingType
from MetadataAwareChunker import addExtraDocumentWideMetadataForContext
import datetime
from typing import Any, List, Optional

# ── Structured Logging (Phase 4, Step 18) ───────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("3gpp-agent")

# ── Initialize Backends ─────────────────────────────────────────────────
ds_controller = AgentController()
db_client = DBClient(collection_name=DIFF_COLL_NAME, db_dir_path=config["CHROMA_DIR"])

BGE_MODEL = "BAAI/bge-m3"
bge_db_client = DBClient(embedding_model_name=BGE_MODEL, collection_name=UPLOADED_DOCS_COLL_NAME, db_dir_path=config["CHROMA_DIR"])

# ── Request Models ──────────────────────────────────────────────────────

class QARequest(BaseModel):
    question: str
    history: List[Any] = []
    use_hyde: bool = True

class ClauseHistoryRequest(BaseModel):
    clause_id: str

class SearchSpecsRequest(BaseModel):
    query: str
    spec_id: Optional[str] = None
    section: Optional[str] = None
    protocol: Optional[str] = None
    top_k: int = 10
    use_hyde: bool = True

class LookupTableRequest(BaseModel):
    search_query: str
    spec_id: Optional[str] = None
    ie_name: Optional[str] = None
    message_name: Optional[str] = None
    cause_value: Optional[int] = None
    cause_group: Optional[str] = None
    presence: Optional[str] = None
    return_format: str = "filtered"

class LookupASN1Request(BaseModel):
    message_name: Optional[str] = None
    ie_name: Optional[str] = None
    spec_id: Optional[str] = None

class GetProcedureRequest(BaseModel):
    procedure_name: str
    spec_id: Optional[str] = None
    protocol: Optional[str] = None

class SpecDiffRequest(BaseModel):
    query: str
    spec_id: Optional[str] = None
    section: Optional[str] = None

class GraphSearchRequest(BaseModel):
    query: str
    max_hops: int = 2
    specs: Optional[List[str]] = None

class GraphQARequest(BaseModel):
    question: str
    mode: str = "graph"          # graph | vector (baseline, same pipeline without traversal)
    hyde: bool = False

class FolderUploadRequest(BaseModel):
    folder_path: str

class RetrievalRequest(BaseModel):
    question: str
    k: int = 5


def _serialize_document_list(docs: list) -> list[dict]:
    return [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in docs]


# ── Response Caching (Phase 4, Step 17) ─────────────────────────────────
_cache_lock = threading.Lock()
_response_cache: dict[str, tuple[float, Any]] = {}
CACHE_TTL_SECONDS = 300  # 5 minutes

def _cache_key(endpoint: str, **kwargs) -> str:
    raw = f"{endpoint}:" + json.dumps(kwargs, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()

def _cache_get(key: str):
    with _cache_lock:
        if key in _response_cache:
            ts, val = _response_cache[key]
            if time.time() - ts < CACHE_TTL_SECONDS:
                return val
            del _response_cache[key]
    return None

def _cache_set(key: str, value):
    with _cache_lock:
        # Evict oldest if cache too large
        if len(_response_cache) > 500:
            oldest_key = min(_response_cache, key=lambda k: _response_cache[k][0])
            del _response_cache[oldest_key]
        _response_cache[key] = (time.time(), value)


# ── Rate Limiter ────────────────────────────────────────────────────────
_rate_lock = threading.Lock()
_session_counts: dict[str, int] = {}
_current_day_count = 0
_last_daily_reset = datetime.date.today()

MAX_PER_SESSION = config.get("MAX_REQUESTS_PER_SESSION", 100)
MAX_DAILY_REQUESTS = config.get("MAX_DAILY_REQUESTS", 300)

def is_under_rate_limit(request: Request) -> bool:
    global _last_daily_reset, _current_day_count
    try:
        client_ip = request.client.host or "unknown"
    except Exception:
        client_ip = "unknown"

    today = datetime.date.today()
    with _rate_lock:
        if today > _last_daily_reset:
            _last_daily_reset = today
            _current_day_count = 0
            _session_counts.clear()

        cur_session_count = _session_counts.get(client_ip, 0)
        if cur_session_count + 1 >= MAX_PER_SESSION:
            return False
        if _current_day_count + 1 >= MAX_DAILY_REQUESTS:
            return False

        _session_counts[client_ip] = cur_session_count + 1
        _current_day_count += 1
    return True


# ── API Key Authentication Middleware (Phase 4, Step 16) ────────────────
SERVICE_API_KEY = config.get("SERVICE_API_KEY", "")

app = FastAPI(title="3GPP Expert System", version="2.0")

@app.middleware("http")
async def auth_and_log_middleware(request: Request, call_next):
    start_time = time.time()

    # API key check for /tools/* and /agent/* endpoints
    if SERVICE_API_KEY and (request.url.path.startswith("/tools/") or request.url.path.startswith("/agent/")):
        api_key = request.headers.get("X-API-Key", "")
        if api_key != SERVICE_API_KEY:
            logger.warning(f"Unauthorized request to {request.url.path}")
            return JSONResponse(status_code=401, content={"error": "Invalid or missing API key"})

    response = await call_next(request)

    # Log request
    duration_ms = (time.time() - start_time) * 1000
    logger.info(f"{request.method} {request.url.path} → {response.status_code} ({duration_ms:.0f}ms)")

    return response


# ── Root ────────────────────────────────────────────────────────────────
@app.get("/")
def read_root():
    return {"service": "3GPP Expert System", "version": "2.0", "endpoints": [
        "/qa", "/agent/query", "/tools/search_specs", "/tools/lookup_table",
        "/tools/lookup_asn1", "/tools/get_procedure", "/tools/get_spec_diff",
        "/diffs", "/upload", "/retrieval"
    ]}


# ── Legacy Endpoints (backward-compatible) ──────────────────────────────

@app.post("/diffs")
def read_diffs(clause_history_request: ClauseHistoryRequest, request: Request):
    filter = {'section': {"$eq": clause_history_request.clause_id}}
    try:
        docs = db_client.queryDB(query_text="*", k=10, filter=filter)
        serialized_docs = _serialize_document_list(docs)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    return JSONResponse(status_code=200, content={"clause_id": clause_history_request.clause_id, "documents": serialized_docs})

@app.post("/qa")
def read_qa(qa_item: QARequest, request: Request):
    if not is_under_rate_limit(request):
        return JSONResponse(status_code=429, content={"error": "Rate limit exceeded. Try again in a day"})

    question = qa_item.question
    logger.info(f"QA request: {question[:100]}")

    # Check cache
    ck = _cache_key("qa", question=question, use_hyde=qa_item.use_hyde)
    cached = _cache_get(ck)
    if cached:
        logger.info("Cache hit for QA request")
        return JSONResponse(status_code=200, content=cached)

    try:
        normalized_history: list[tuple[str, str]] = []
        for turn in (qa_item.history or []):
            if isinstance(turn, (list, tuple)) and len(turn) >= 2:
                normalized_history.append((str(turn[0]), str(turn[1])))

        resp, orig_docs, additional_docs = ds_controller.runController(
            question, history=normalized_history, use_hyde=qa_item.use_hyde
        )
    except Exception as e:
        logger.error(f"QA error: {e}")
        return JSONResponse(status_code=500, content={"question": question, "error": str(e)})

    result = {
        "question": question,
        "answer": resp,
        "original_documents": _serialize_document_list(orig_docs),
        "additional_documents": _serialize_document_list(additional_docs)
    }
    _cache_set(ck, result)
    return JSONResponse(status_code=200, content=result)

@app.post("/upload")
async def upload_docs(request: FolderUploadRequest):
    folder_path = request.folder_path
    if not os.path.isdir(folder_path):
        return JSONResponse(status_code=400, content={"error": f"Directory not found: {folder_path}"})

    try:
        bge_db_client.collection = bge_db_client.chroma_client.get_or_create_collection(
            name=UPLOADED_DOCS_COLL_NAME,
            embedding_function=bge_db_client._get_embedding_model_function(BGE_MODEL),
        )
        convertAllDocToDocx(folder_path, folder_path)
        total_files = sum(
            len([f for f in filenames if f.endswith(".docx")])
            for _, _, filenames in os.walk(folder_path)
        )
        all_ingested = []
        for dirpath, _dirnames, filenames in os.walk(folder_path):
            for docx_file in [f for f in filenames if f.endswith(".docx")]:
                bge_db_client.updateDBFromFileList(
                    [docx_file],
                    metadata_func=addExtraDocumentWideMetadataForContext,
                    doc_dir=dirpath,
                    requested_chunking_type=RequestedChunkingType.SECTION,
                )
                all_ingested.append(os.path.join(dirpath, docx_file))
                print(f"Completed {len(all_ingested)}/{total_files}: {docx_file}\n", flush=True)

        if not all_ingested:
            return JSONResponse(status_code=400, content={"error": "No .docx files found"})
        return JSONResponse(status_code=200, content={"message": f"Ingested {len(all_ingested)} file(s)", "files": all_ingested})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/retrieval")
def retrieve_docs(retrieval_request: RetrievalRequest):
    try:
        docs = bge_db_client.queryDB(query_text=retrieval_request.question, k=retrieval_request.k)
        return JSONResponse(status_code=200, content={"question": retrieval_request.question, "results": _serialize_document_list(docs)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# ── Agent Endpoint (Phase 3, Step 13) ───────────────────────────────────

@app.post("/agent/query")
def agent_query(req: QARequest, request: Request):
    """Full agentic query — the LLM decides which tools to call."""
    if not is_under_rate_limit(request):
        return JSONResponse(status_code=429, content={"error": "Rate limit exceeded"})

    logger.info(f"Agent query: {req.question[:100]}")

    ck = _cache_key("agent", question=req.question, use_hyde=req.use_hyde)
    cached = _cache_get(ck)
    if cached:
        logger.info("Cache hit for agent query")
        return JSONResponse(status_code=200, content=cached)

    try:
        normalized_history = []
        for turn in (req.history or []):
            if isinstance(turn, (list, tuple)) and len(turn) >= 2:
                normalized_history.append((str(turn[0]), str(turn[1])))

        answer, sources = ds_controller.run(req.question, history=normalized_history, use_hyde=req.use_hyde)

        result = {
            "answer": answer,
            "sources": sources,
            "tools_used": [s["tool"] for s in sources]
        }
        _cache_set(ck, result)

        logger.info(f"Agent query completed. Tools used: {result['tools_used']}")
        return JSONResponse(status_code=200, content=result)
    except Exception as e:
        logger.error(f"Agent query error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


# ── Graph-RAG Endpoints (dissertation: cross-spec traversal + grounding) ──

_graph_qa = None

def _get_graph_qa():
    global _graph_qa
    if _graph_qa is None:
        from graphrag.qa import GraphRAGQA
        _graph_qa = GraphRAGQA(retriever=ds_controller.graph_retriever)
    return _graph_qa

@app.post("/tools/graph_search")
def tool_graph_search(req: GraphSearchRequest, request: Request):
    """Seed retrieval + typed multi-hop reference traversal; returns evidence, chains, boundary notices."""
    start = time.time()
    logger.info(f"graph_search: query={req.query[:80]}, hops={req.max_hops}")
    try:
        results = ds_controller._graph_search(req.query, req.max_hops, req.specs)
        logger.info(f"graph_search: {len(results['evidence'])} clauses in {(time.time()-start)*1000:.0f}ms")
        return JSONResponse(status_code=200, content=results)
    except Exception as e:
        logger.error(f"graph_search error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/graphrag/query")
def graphrag_query(req: GraphQARequest, request: Request):
    """End-to-end grounded answer: clause citations, verified claims, boundary notices."""
    if not is_under_rate_limit(request):
        return JSONResponse(status_code=429, content={"error": "Rate limit exceeded"})
    if req.mode not in ("graph", "vector"):
        return JSONResponse(status_code=400, content={"error": "mode must be 'graph' or 'vector'"})
    try:
        res = _get_graph_qa().answer(req.question, mode=req.mode, hyde=req.hyde)
        return JSONResponse(status_code=200, content=res)
    except Exception as e:
        logger.error(f"graphrag_query error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


# ── Tool Endpoints (Phase 3, Step 13) ───────────────────────────────────

@app.post("/tools/search_specs")
def tool_search_specs(req: SearchSpecsRequest, request: Request):
    """Hybrid BM25+dense search over spec text."""
    start = time.time()
    logger.info(f"search_specs: query={req.query[:80]}, protocol={req.protocol}")

    try:
        results = ds_controller.hybrid_retriever.search(
            query=req.query, spec_id=req.spec_id, section=req.section,
            protocol=req.protocol, top_k=req.top_k, use_hyde=req.use_hyde
        )
        logger.info(f"search_specs: {len(results)} results in {(time.time()-start)*1000:.0f}ms")
        return JSONResponse(status_code=200, content={"query": req.query, "results": results})
    except Exception as e:
        logger.error(f"search_specs error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/tools/lookup_table")
def tool_lookup_table(req: LookupTableRequest, request: Request):
    """Structured IE/cause value lookups."""
    start = time.time()
    logger.info(f"lookup_table: search={req.search_query[:80]}, cause_value={req.cause_value}, cause_group={req.cause_group}")

    try:
        results = ds_controller.structured_db.query_table(
            search_query=req.search_query, spec_id=req.spec_id,
            ie_name=req.ie_name, cause_value=req.cause_value,
            cause_group=req.cause_group, message_name=req.message_name,
            presence=req.presence, return_format=req.return_format
        )
        # Fallback to vector search if needed
        if results.get("source") == "none":
            fallback = ds_controller.hybrid_retriever.search(
                query=req.search_query, spec_id=req.spec_id, top_k=5, use_hyde=True
            )
            if fallback:
                results = {"source": "vector_search_fallback", "results": fallback}

        logger.info(f"lookup_table: source={results.get('source')}, {len(results.get('results',[]))} results in {(time.time()-start)*1000:.0f}ms")
        return JSONResponse(status_code=200, content=results)
    except Exception as e:
        logger.error(f"lookup_table error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/tools/lookup_asn1")
def tool_lookup_asn1(req: LookupASN1Request, request: Request):
    """ASN.1 message structure queries."""
    start = time.time()
    logger.info(f"lookup_asn1: message={req.message_name}, ie={req.ie_name}")

    try:
        results = ds_controller.asn1_store.lookup(
            message_name=req.message_name, ie_name=req.ie_name, spec_id=req.spec_id
        )
        if not results:
            search_term = req.message_name or req.ie_name or ""
            fallback = ds_controller.hybrid_retriever.search(
                query=f"ASN.1 definition {search_term}", top_k=5, use_hyde=False
            )
            if fallback:
                results = {"source": "vector_search_fallback", "results": fallback}

        logger.info(f"lookup_asn1: {len(results) if isinstance(results, list) else 'fallback'} results in {(time.time()-start)*1000:.0f}ms")
        return JSONResponse(status_code=200, content={"results": results})
    except Exception as e:
        logger.error(f"lookup_asn1 error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/tools/get_procedure")
def tool_get_procedure(req: GetProcedureRequest, request: Request):
    """Multi-spec callflow retrieval."""
    start = time.time()
    logger.info(f"get_procedure: {req.procedure_name}")

    try:
        results = ds_controller._get_procedure(
            procedure_name=req.procedure_name, spec_id=req.spec_id, protocol=req.protocol
        )
        logger.info(f"get_procedure: {len(results.get('steps',[]))} steps in {(time.time()-start)*1000:.0f}ms")
        return JSONResponse(status_code=200, content=results)
    except Exception as e:
        logger.error(f"get_procedure error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/tools/get_spec_diff")
def tool_get_spec_diff(req: SpecDiffRequest, request: Request):
    """Version comparison / change history."""
    start = time.time()
    logger.info(f"get_spec_diff: query={req.query[:80]}, spec_id={req.spec_id}")

    try:
        results = ds_controller._get_spec_diff(
            query=req.query, spec_id=req.spec_id, section=req.section
        )
        logger.info(f"get_spec_diff: {len(results.get('diffs',[]))} diffs in {(time.time()-start)*1000:.0f}ms")
        return JSONResponse(status_code=200, content=results)
    except Exception as e:
        logger.error(f"get_spec_diff error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})
