# 3GPP Expert System — Agentic Architecture Upgrade

## What Changed

The system was upgraded from a fixed RAG pipeline to an **agentic architecture** where the LLM acts as an agent with specialized tools. The agent decides which tool(s) to call via OpenAI function calling, can chain tools, and iterate until it has enough information to answer.

### Before
```
User Query → HyDE → ChromaDB dense search → LLM generates answer
```
- Tables were garbled (no row/column separators)
- No structured lookups (cause values, IE definitions)
- No ASN.1 parsing
- BM25 and reranker existed in baseline/ but were disconnected
- Single retrieval path for all query types

### After
```
User Query → AgentController (LLM with function calling)
                    │
        ┌───────────┼───────────┬──────────────┬──────────────┐
        ▼           ▼           ▼              ▼              ▼
  search_specs  lookup_table  lookup_asn1  get_procedure  get_spec_diff
        │           │           │              │              │
   HybridRetriever  StructuredSpecDB  ASN1Store   (orchestration)  (existing diffDB)
   (BM25+Dense+     (SQLite)          (SQLite)
    RRF+Reranker)
```

---

## Implementation Phases

### Phase 1: Core Infrastructure Fixes (Steps 1-7)

**Problem solved**: Tables in 3GPP specs (cause values, IE definitions) were parsed as garbled text with no separators. A query like "what is IE value 23 in ngap.radioNetwork" returned nothing useful.

**Files modified**:

| File | Change |
|------|--------|
| `MetadataAwareChunker.py` | Added `parse_table_to_text()` — renders tables with `\|` column and `\n` row separators. Fixed paragraph concatenation to add newlines. Added `TABLE_AWARE` chunking mode that keeps tables as atomic units (split at row boundaries if too large), preserves procedure sections whole, adds `protocol` and `content_type` metadata. Added `extract_protocol_from_path()`, `build_contextual_prefix()`, `split_table_at_row_boundaries()`. Configurable chunk sizes from settings. |
| `utils.py` | Added `TABLE_AWARE` to `RequestedChunkingType` enum |
| `DBClient.py` | Added `TABLE_AWARE` case in chunking dispatch. Added contextual embedding prefix — prepends `"Protocol: NGAP \| Spec: TS 38.413 \| Section: 9.3.1.2 \| Content Type: table"` to chunk text before embedding |
| `settings.yml` | Added `PROSE_CHUNK_SIZE: 1500`, `PROSE_CHUNK_OVERLAP: 200`, `TABLE_CHUNK_MAX_SIZE: 4000`, `PROCEDURE_CHUNK_MAX_SIZE: 6000`, `USE_RERANKER`, `USE_HYBRID_SEARCH`, `STRUCTURED_DB_PATH` |
| `ConstructSpecDB.py` | Fixed: was using `addExtraDocumentWideMetadataForReason` (LLM-based, meant for TDocs) instead of `addExtraDocumentWideMetadataForContext` (regex-based, correct for specs). Switched to `TABLE_AWARE` chunking. Added recursive directory walk. |

**Result**: TS 38.413 now produces 2259 chunks (754 table, 1392 prose, 113 procedure) with protocol metadata. Cause value 23 = "Invalid QoS combination" is in a clean table chunk from section 9.3.1.2.

---

### Phase 2: Agentic Architecture (Steps 8-12)

**Problem solved**: A single retrieval pipeline cannot handle all query types. IE value lookups need SQL, callflows need multi-spec assembly, ASN.1 needs structural parsing.

**New files created**:

| File | Purpose |
|------|---------|
| `HybridRetriever.py` | Unified retriever composing: Dense search (`DBClient`), BM25 (`baseline/BM25Retriever.py`), RRF fusion (`baseline/chat3GPP_analogue.py` logic), cross-encoder reranking (`baseline/reranker.py`), HyDE (`HypotheticalDocGenerator.py`), protocol metadata filtering. All components already existed in the codebase but were disconnected. |
| `TableParser.py` | Extracts tables from DOCX with full row/column structure. Specialized parsers for IE definition tables (detects Presence/Range columns) and cause value tables (detects ENUMERATED blocks). Extracts message names from section headings. |
| `StructuredSpecDB.py` | SQLite database with 4 tables: `spec_tables`, `table_rows`, `ie_definitions` (message, IE name, presence M/O/C, type, semantics), `cause_values` (group, value, name). Supports exact SQL lookups with `query_table()` unified interface. |
| `ASN1Parser.py` | Detects ASN.1 blocks in DOCX by monospace font + `::=` patterns. Parses SEQUENCE/CHOICE/ENUMERATED definitions into structured fields. `ASN1Store` persists in SQLite with `asn1_definitions` and `asn1_fields` tables. |
| `AgentController.py` | Replaces `Controller`. Uses OpenAI function calling with 5 tools: `search_specs`, `lookup_table`, `lookup_asn1`, `get_procedure`, `get_spec_diff`. Agent loop with max 5 iterations. 3-level fallback: SQL → filtered vector search → broad vector search. Backward-compatible `runController()` interface. |
| `IndexPipeline.py` | Unified indexing: text chunks → ChromaDB, tables/IEs/cause values → SQLite, ASN.1 → SQLite. Parallel processing with `ThreadPoolExecutor` (`--workers N`). Incremental indexing via file hash tracking. |
| `tools.py` | Tool definitions shared between AgentController, REST API, and MCP server. |

**Verified results**:
- 112 cause values extracted from TS 38.413
- SQL query `cause_value=23, radioNetwork` → "Invalid QoS combination" (instant)
- 3025 IE definitions extracted, 23 mandatory IEs in Initial Context Setup Request
- 1302 ASN.1 definitions parsed

---

### Phase 3: External Agent Integration (Steps 13-15)

**Problem solved**: External agents need to call this system via REST API or MCP.

**Files modified/created**:

| File | Change |
|------|--------|
| `ds_server.py` | Complete rewrite. Swapped `Controller` → `AgentController`. Added 7 new endpoints: `/agent/query` (full agentic Q&A), `/tools/search_specs`, `/tools/lookup_table`, `/tools/lookup_asn1`, `/tools/get_procedure`, `/tools/get_spec_diff`. Added API key authentication middleware, structured logging, response caching (5 min TTL). Legacy endpoints (`/qa`, `/diffs`, `/upload`, `/retrieval`) preserved. |
| `mcp_server.py` (new) | MCP (Model Context Protocol) server exposing all 5 tools. Any MCP-compatible agent (Claude, etc.) can discover and call tools natively via stdio. |
| `frontend.py` | Swapped `Controller` → `AgentController` |
| `cli_frontend.py` | Swapped `Controller` → `AgentController` |

**REST API endpoints**:
```
GET  /                      → Service info + endpoint list
POST /qa                    → Backward-compatible Q&A (uses AgentController)
POST /agent/query           → Full agentic Q&A with tool traces
POST /tools/search_specs    → Hybrid BM25+dense text search
POST /tools/lookup_table    → Structured IE/cause value lookups
POST /tools/lookup_asn1     → ASN.1 message structure queries
POST /tools/get_procedure   → Multi-spec callflow retrieval
POST /tools/get_spec_diff   → Version comparison / change history
POST /diffs                 → Legacy diff endpoint
POST /upload                → Document upload
POST /retrieval             → Legacy retrieval endpoint
```

**Two integration patterns for calling agents**:
1. **Direct tool calls**: `POST /tools/lookup_table` when the calling agent knows which tool it needs
2. **Delegated agent**: `POST /agent/query` to let the 3GPP expert agent handle the full reasoning loop

---

### Phase 4: Production Readiness (Steps 16-21)

| Feature | Implementation |
|---------|---------------|
| **API key from central config** | `settings.py` reads `ins_api_key` from `/etc/rebaca-abot-ai/config/abot-ai.properties`. Falls back to `settings.yml` if properties file not found. |
| **Authentication middleware** | API key check on `/tools/*` and `/agent/*` endpoints via `X-API-Key` header. Configurable via `SERVICE_API_KEY` in settings.yml. |
| **Response caching** | In-memory TTL cache (5 min, 500 entries max). Cache key = SHA256(endpoint + args). Thread-safe. |
| **Structured logging** | Every request logged: `timestamp \| method \| path \| status \| latency_ms`. Tool calls logged with args and result counts. |
| **Context window management** | Tool results capped at 12000 chars in AgentController. Truncated with `[truncated]` marker. |
| **Evaluation benchmark** | `eval_benchmark.py` — 8 test queries covering cause values, IE definitions, ASN.1, spec search. 6/6 structured tests pass. |
| **Incremental indexing** | `IndexPipeline` tracks file hashes in SQLite `indexed_files` table. Re-runs skip unchanged files. `--force` flag to re-index all. |
| **Parallel indexing** | `IndexPipeline` uses `ThreadPoolExecutor` with configurable `--workers N` (default 4) for parallel file processing. |

---

## Query Type Coverage

| Query Type | Tool | How it works |
|-----------|------|-------------|
| IE value lookup | `lookup_table` | SQL: `WHERE cause_group='radioNetwork' AND cause_value=23` |
| Mandatory/Optional IEs | `lookup_table` | SQL: `WHERE message_name='...' AND presence='M'` |
| List all cause values | `lookup_table` | SQL: `WHERE cause_group='radioNetwork'` (returns all rows) |
| ASN.1 structure | `lookup_asn1` | SQL lookup by definition name |
| General spec question | `search_specs` | Hybrid BM25+dense+RRF+reranker with protocol filter |
| Callflow/procedure | `get_procedure` | Multi-spec search with procedure-type chunk filtering |
| Version changes | `get_spec_diff` | Existing diff DB + reasoning docs |

**Fallback chain** (per tool):
1. SQL exact match → return immediately
2. Filtered vector search (protocol-scoped) → return
3. Broad vector search (all specs) → return
4. Agent retries with different tool or query reformulation

---

## File Inventory

### New Files (10)
```
AgentController.py      — LLM agent with 5 tools via OpenAI function calling
HybridRetriever.py      — BM25 + Dense + RRF + Reranker + protocol filter
TableParser.py          — DOCX table extraction with IE/cause value parsing
StructuredSpecDB.py     — SQLite for tables, IE definitions, cause values
ASN1Parser.py           — ASN.1 extraction + ASN1Store SQLite
IndexPipeline.py        — Unified parallel indexing pipeline
tools.py                — Shared tool definitions
mcp_server.py           — MCP server for agent-native integration
eval_benchmark.py       — Evaluation test suite
PROJECT_UPGRADE.md      — This file
```

### Modified Files (8)
```
MetadataAwareChunker.py — Table-aware chunking, protocol metadata, contextual prefix
DBClient.py             — TABLE_AWARE case, contextual embedding prefix
utils.py                — TABLE_AWARE enum
settings.py             — API key from properties file
settings.yml            — Chunk sizes, new config options
ConstructSpecDB.py      — Fixed metadata func, recursive walk, TABLE_AWARE
ds_server.py            — AgentController + REST API endpoints + auth + logging + caching
frontend.py             — Swapped to AgentController
cli_frontend.py         — Swapped to AgentController
```

### Unchanged Files (reused as-is)
```
baseline/BM25Retriever.py        — Used by HybridRetriever
baseline/reranker.py             — Used by HybridRetriever
baseline/chat3GPP_analogue.py    — RRF logic pattern reused
HypotheticalDocGenerator.py      — Used by HybridRetriever
ReferenceExtractor.py            — Used for cross-references
ChangeTracker.py                 — Used for diffs
RAGQAEngine.py                   — Kept for backward compatibility
controller.py                    — Kept for backward compatibility
```

---

## Deployment

```bash
# 1. Delete old databases (if upgrading)
rm -rf baseline/db/ baseline/structured.db

# 2. Index all specs (parallel, incremental)
python IndexPipeline.py --workers 4

# 3. Start the server
./start.sh
# or: uvicorn ds_server:app --host 0.0.0.0 --port 7000

# 4. (Optional) Start MCP server
pip install mcp
python mcp_server.py
```

### Incremental re-indexing (after adding new specs)
```bash
# Only indexes new/changed files
python IndexPipeline.py

# Force re-index everything
python IndexPipeline.py --force --workers 8
```

### Test the system
```bash
# Run evaluation benchmark
python eval_benchmark.py

# Test a specific query via REST API
curl -X POST http://localhost:7000/tools/lookup_table \
  -H "Content-Type: application/json" \
  -d '{"search_query": "radioNetwork cause", "cause_value": 23, "cause_group": "radioNetwork"}'

# Test full agent query
curl -X POST http://localhost:7000/agent/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the meaning of IE value 23 in ngap.radioNetwork?"}'
```
