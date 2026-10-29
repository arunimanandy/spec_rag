# 3GPP Expert System — Detailed Flow Documentation

## Table of Contents
1. [Agent Query Flow (`/agent/query`)](#1-agent-query-flow)
2. [Search Specs Flow (`/tools/search_specs`)](#2-search-specs-flow)
3. [Lookup Table Flow (`/tools/lookup_table`)](#3-lookup-table-flow)
4. [Lookup ASN.1 Flow (`/tools/lookup_asn1`)](#4-lookup-asn1-flow)
5. [Get Procedure Flow (`/tools/get_procedure`)](#5-get-procedure-flow)
6. [Get Spec Diff Flow (`/tools/get_spec_diff`)](#6-get-spec-diff-flow)
7. [Legacy QA Flow (`/qa`)](#7-legacy-qa-flow)
8. [Upload Flow (`/upload`)](#8-upload-flow)

---

## 1. Agent Query Flow

**Endpoint**: `POST /agent/query`
**Purpose**: The user asks a natural language question. The LLM automatically decides which tool(s) to call, extracts parameters, executes them, and generates a final answer.

**Example Request**:
```json
{
  "question": "What is the meaning of IE value 23 in ngap.radioNetwork of message Initial Context Setup?"
}
```

### Step-by-Step Flow

```
User Question
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ Step 1: HTTP Request Handling (ds_server.py)             │
│                                                         │
│  1.1  Auth middleware checks X-API-Key header            │
│       (skipped if SERVICE_API_KEY not configured)        │
│                                                         │
│  1.2  Rate limiter checks per-session (100/session)      │
│       and daily limits (300/day) by client IP            │
│                                                         │
│  1.3  Cache lookup — SHA256(endpoint + question)         │
│       If cache hit (within 5 min TTL) → return cached    │
│                                                         │
│  1.4  Normalize conversation history from request        │
│       into list of (user_msg, bot_msg) tuples            │
│                                                         │
│  1.5  Call AgentController.run(question, history)         │
└─────────────────────────┬───────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│ Step 2: Agent Loop (AgentController.py)                  │
│                                                         │
│  2.1  Build messages array:                              │
│       - System prompt (SYSTEM_PROMPT) tells the LLM      │
│         what tools are available and when to use each     │
│       - Last 5 conversation history turns                │
│       - Current user question                            │
│                                                         │
│  2.2  Call OpenAI API:                                   │
│       client.chat.completions.create(                    │
│         model = "gpt-4o-mini",                           │
│         messages = [...],                                │
│         tools = TOOL_DEFINITIONS,  ← from tools.py       │
│         tool_choice = "auto"       ← LLM decides         │
│       )                                                  │
│                                                         │
│  2.3  LLM analyzes the question and returns one of:      │
│       (a) tool_calls → the LLM wants to call a tool      │
│       (b) content only → the LLM has its final answer    │
└─────────────────────────┬───────────────────────────────┘
                          │
              ┌───────────┴───────────┐
              ▼                       ▼
        Has tool_calls?          No tool_calls?
              │                       │
              ▼                       ▼
┌─────────────────────────┐   Return final answer
│ Step 3: Tool Execution   │   to ds_server.py
│                         │
│ For the example question,│
│ the LLM generates:      │
│                         │
│ tool_call = {            │
│   name: "lookup_table",  │
│   arguments: {           │
│     search_query:        │
│       "radioNetwork      │
│        cause value",     │
│     cause_group:         │
│       "radioNetwork",    │
│     cause_value: 23      │
│   }                      │
│ }                        │
│                         │
│ The LLM extracted:       │
│ - "ngap" → it knows      │
│   this is NGAP protocol  │
│ - "radioNetwork" → this  │
│   is the cause_group     │
│ - "23" → this is the     │
│   cause_value number     │
│ - It chose lookup_table  │
│   because the question   │
│   asks for a specific    │
│   IE value meaning       │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 4: Tool Dispatch (_execute_tool)                    │
│                                                         │
│  Matches tool name → calls the appropriate backend:      │
│                                                         │
│  "lookup_table" → StructuredSpecDB.query_table(          │
│    search_query="radioNetwork cause value",              │
│    cause_group="radioNetwork",                           │
│    cause_value=23                                        │
│  )                                                      │
│                                                         │
│  See Section 3 below for the full lookup_table flow.     │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 5: Tool Result Processing                           │
│                                                         │
│  5.1  Result from StructuredSpecDB:                      │
│       {                                                  │
│         "source": "structured_db",                       │
│         "type": "cause_values",                          │
│         "results": [{                                    │
│           "cause_group": "radioNetwork",                 │
│           "cause_value": 23,                             │
│           "cause_name": "Invalid QoS combination",       │
│           "spec_id": "38.413",                           │
│           "section": "9.3.1.2"                           │
│         }]                                               │
│       }                                                  │
│                                                         │
│  5.2  Truncate if > 12000 chars                          │
│                                                         │
│  5.3  Append tool result to messages array               │
│       as role: "tool" message                            │
│                                                         │
│  5.4  Log: "[Agent] Calling tool: lookup_table({...})"   │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 6: LLM Generates Final Answer                       │
│                                                         │
│  6.1  Call OpenAI API again with the tool result          │
│       appended to messages                               │
│                                                         │
│  6.2  LLM reads the structured result and generates      │
│       a natural language answer:                         │
│                                                         │
│       "IE value 23 in ngap.radioNetwork corresponds      │
│        to 'Invalid QoS combination' as defined in        │
│        TS 38.413, Section 9.3.1.2. This cause value      │
│        is used in the Initial Context Setup Failure       │
│        message when..."                                  │
│                                                         │
│  6.3  No more tool_calls → loop exits                    │
│                                                         │
│  6.4  Return (answer_text, sources_list)                 │
│       sources_list = [{                                  │
│         "tool": "lookup_table",                          │
│         "args": {...},                                   │
│         "result_preview": "..."                          │
│       }]                                                 │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 7: Response Assembly (ds_server.py)                  │
│                                                         │
│  7.1  Cache the result (5 min TTL)                       │
│                                                         │
│  7.2  Log: "Agent query completed.                       │
│             Tools used: ['lookup_table']"                │
│                                                         │
│  7.3  Return JSON response:                              │
│       {                                                  │
│         "answer": "IE value 23 in...",                   │
│         "sources": [{tool, args, result_preview}],       │
│         "tools_used": ["lookup_table"]                   │
│       }                                                  │
└─────────────────────────────────────────────────────────┘
```

### Multi-Tool Chaining Example

For a complex question like "What mandatory IEs does InitialContextSetupRequest contain and what is its ASN.1 structure?", the agent loop runs multiple iterations:

```
Iteration 1: LLM calls lookup_table(message_name="INITIAL CONTEXT SETUP REQUEST", presence="M")
             → Returns 23 mandatory IE definitions from SQLite

Iteration 2: LLM calls lookup_asn1(message_name="InitialContextSetupRequest")
             → Returns ASN.1 definition with fields from SQLite

Iteration 3: LLM has both results → generates final answer combining both
             → No tool_calls → loop exits
```

Maximum 5 iterations to prevent infinite loops.

### Fallback Behavior

If the LLM calls a tool and gets empty results:
1. The tool itself tries fallback (SQL → vector search)
2. The tool result says `"source": "none"`
3. The LLM sees empty results and may:
   - Call a different tool (e.g., `search_specs` instead of `lookup_table`)
   - Reformulate the query with different parameters
   - Answer from its own training knowledge with a disclaimer

---

## 2. Search Specs Flow

**Endpoint**: `POST /tools/search_specs`
**Purpose**: Hybrid BM25+dense semantic search over spec text chunks.

**Example Request**:
```json
{
  "query": "Initial Context Setup procedure",
  "protocol": "ngap",
  "top_k": 5
}
```

### Step-by-Step Flow

```
Request
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ Step 1: ds_server.py                                     │
│  - Auth middleware check                                 │
│  - Log request                                           │
│  - Call hybrid_retriever.search(query, protocol, top_k)  │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 2: Build Metadata Filter (HybridRetriever.py)       │
│                                                         │
│  2.1  If protocol="ngap" provided explicitly → use it    │
│  2.2  Else: auto-detect from query text                  │
│       detect_protocol("Initial Context Setup procedure") │
│       → no match (no protocol keyword in query)          │
│  2.3  If spec_id provided → add docID filter             │
│  2.4  Combine into ChromaDB where clause:                │
│       {'protocol': {'$eq': 'ngap'}}                     │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 3: HyDE Query Expansion                             │
│                                                         │
│  3.1  Call HypotheticalDocGenerator.generate(query)      │
│  3.2  LLM generates a hypothetical passage (~200 words)  │
│       that would answer the query                        │
│  3.3  This hypothetical doc becomes the search query      │
│       (better embedding match than short query)          │
│                                                         │
│  If HyDE fails → use original query as-is               │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 4: Dual Retrieval                                   │
│                                                         │
│  4a. Dense Retrieval (ChromaDB)                          │
│      DBClient.queryDBWithScores(                         │
│        query_text = hyp_doc,                             │
│        k = top_k * 3,      ← over-retrieve              │
│        filter = {'protocol': {'$eq': 'ngap'}}            │
│      )                                                   │
│      → Returns chunks ranked by cosine similarity        │
│                                                         │
│  4b. BM25 Retrieval (keyword search)                     │
│      BM25Retriever.invoke(                               │
│        query = original_query,  ← NOT the HyDE doc       │
│        k = top_k * 3                                     │
│      )                                                   │
│      → Returns chunks ranked by keyword match (TF-IDF)   │
│      → Post-filter by protocol metadata                  │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 5: Reciprocal Rank Fusion (RRF)                     │
│                                                         │
│  For each document appearing in either result set:       │
│                                                         │
│  rrf_score = 1/(60 + bm25_rank) + 1/(60 + dense_rank)   │
│                                                         │
│  Documents appearing in BOTH lists get the highest       │
│  scores. Sort by rrf_score descending.                   │
│                                                         │
│  This catches both:                                      │
│  - Semantic matches (dense finds "procedure" concepts)   │
│  - Exact keyword matches (BM25 finds literal "23")       │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 6: Cross-Encoder Reranking (optional)               │
│                                                         │
│  If USE_RERANKER=true and model loaded:                  │
│  BGE-reranker-large scores each (query, chunk) pair      │
│  with a cross-encoder for more accurate relevance.       │
│                                                         │
│  Return top_k results after reranking.                   │
│                                                         │
│  If reranker not available → return RRF results directly │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 7: Format and Return                                │
│                                                         │
│  Each result contains:                                   │
│  {                                                       │
│    "content": "chunk text...",                            │
│    "metadata": {source, section, docID, protocol, ...},  │
│    "spec_id": "38.413",                                  │
│    "section": "8.2.1",                                   │
│    "protocol": "ngap"                                    │
│  }                                                       │
└─────────────────────────────────────────────────────────┘
```

---

## 3. Lookup Table Flow

**Endpoint**: `POST /tools/lookup_table`
**Purpose**: Exact structured lookups for IE definitions, cause values, and tabular data from SQLite.

**Example Request**:
```json
{
  "search_query": "radioNetwork cause",
  "cause_group": "radioNetwork",
  "cause_value": 23
}
```

### Step-by-Step Flow

```
Request
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ Step 1: ds_server.py                                     │
│  - Auth + logging                                        │
│  - Call StructuredSpecDB.query_table(...)                 │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 2: Query Router (StructuredSpecDB.query_table)      │
│                                                         │
│  The method checks which parameters are provided         │
│  and routes to the right SQL query:                      │
│                                                         │
│  2a. cause_value or cause_group provided?                │
│      → query_cause_values()                              │
│      SQL: SELECT * FROM cause_values                     │
│           WHERE cause_group = 'radioNetwork'             │
│           AND cause_value = 23                           │
│      → Returns: [{cause_name: "Invalid QoS              │
│                    combination", ...}]                    │
│                                                         │
│  2b. ie_name or message_name or presence provided?       │
│      → query_ie_definitions()                            │
│      SQL: SELECT * FROM ie_definitions                   │
│           WHERE LOWER(message_name) LIKE '%..%'          │
│           AND presence = 'M'                             │
│      → Returns: [{ie_name, presence, ie_type, ...}]      │
│                                                         │
│  2c. Only search_query provided?                         │
│      → Search cause_values by name (LIKE match)          │
│      → Then search ie_definitions by name                │
│      → Returns first non-empty result                    │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
         Results found?
        ┌──────┴──────┐
       YES             NO
        │               │
        ▼               ▼
┌──────────────┐  ┌─────────────────────────────────┐
│ Return:      │  │ Fallback Level 1:                │
│ {            │  │ Vector search with protocol      │
│  "source":   │  │ filter via HybridRetriever       │
│   "structured│  │                                  │
│    _db",     │  │ If still nothing:                │
│  "results":  │  │ Fallback Level 2:                │
│   [...]      │  │ Broad vector search (no filter)  │
│ }            │  │                                  │
└──────────────┘  │ If still nothing:                │
                  │ Return {"source": "none"}         │
                  │ → Agent LLM will try another tool │
                  └─────────────────────────────────┘
```

---

## 4. Lookup ASN.1 Flow

**Endpoint**: `POST /tools/lookup_asn1`
**Purpose**: Query ASN.1 message and IE structure definitions.

**Example Request**:
```json
{
  "message_name": "InitialContextSetupRequest"
}
```

### Step-by-Step Flow

```
Request
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ Step 1: ds_server.py → ASN1Store.lookup()                │
│                                                         │
│  SQL: SELECT * FROM asn1_definitions                     │
│       WHERE LOWER(name) LIKE '%initialcontextsetup%'     │
│                                                         │
│  For each match, also query:                             │
│  SQL: SELECT field_name, field_type, is_optional          │
│       FROM asn1_fields                                   │
│       WHERE definition_id = ?                            │
│       ORDER BY field_order                               │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
         Results found?
        ┌──────┴──────┐
       YES             NO
        │               │
        ▼               ▼
┌──────────────┐  ┌─────────────────────────────────┐
│ Return:      │  │ Fallback:                        │
│ [{           │  │ HybridRetriever.search(           │
│   "name":    │  │   query="ASN.1 definition         │
│    "Initial  │  │          InitialContextSetup...",  │
│     Context  │  │   top_k=5,                        │
│     Setup..",│  │   use_hyde=False                   │
│   "def_type":│  │ )                                 │
│    "SEQUENCE"│  │ → Returns text chunks containing   │
│   "raw_text":│  │   the ASN.1 definition             │
│    "..::=..",│  └─────────────────────────────────┘
│   "fields":  │
│    [{        │
│     "field_  │
│      name":..|
│     "field_  │
│      type":..|
│     "is_     │
│      optional│
│      ": 0    │
│    }, ...]   │
│ }]           │
└──────────────┘
```

---

## 5. Get Procedure Flow

**Endpoint**: `POST /tools/get_procedure`
**Purpose**: Retrieve callflow/procedure descriptions spanning multiple specs.

**Example Request**:
```json
{
  "procedure_name": "PDU Session Establishment",
  "protocol": "ngap"
}
```

### Step-by-Step Flow

```
Request
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ Step 1: ds_server.py → AgentController._get_procedure()  │
│                                                         │
│  1.1  Build search query:                                │
│       "PDU Session Establishment procedure"              │
│                                                         │
│  1.2  Call HybridRetriever.search(                       │
│         query = "PDU Session Establishment procedure",   │
│         protocol = "ngap",                               │
│         top_k = 10,                                      │
│         use_hyde = True                                   │
│       )                                                  │
│       → Goes through full search_specs flow               │
│         (HyDE → Dense + BM25 → RRF → Rerank)            │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 2: Filter for Procedure Chunks                      │
│                                                         │
│  2.1  Check each result's metadata.content_type          │
│                                                         │
│  2.2  If chunks with content_type="procedure" exist:     │
│       → Return only those (these are whole procedure     │
│         sections kept intact during TABLE_AWARE chunking)│
│                                                         │
│  2.3  If no procedure-type chunks found:                 │
│       → Return all results (prose chunks about the       │
│         procedure)                                       │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 3: Return                                           │
│                                                         │
│  {                                                       │
│    "procedure_name": "PDU Session Establishment",        │
│    "steps": [                                            │
│      {content, metadata, spec_id, section, protocol},    │
│      ...                                                 │
│    ]                                                     │
│  }                                                       │
└─────────────────────────────────────────────────────────┘
```

When called through the agent (`/agent/query`), the LLM can chain this with other tools — e.g., first call `get_procedure` for the overall flow, then `lookup_table` for specific IEs in each step.

---

## 6. Get Spec Diff Flow

**Endpoint**: `POST /tools/get_spec_diff`
**Purpose**: Compare spec versions or find what changed.

**Example Request**:
```json
{
  "query": "What changed in handover procedure",
  "spec_id": "38.413"
}
```

### Step-by-Step Flow

```
Request
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ Step 1: Build Metadata Filter                            │
│                                                         │
│  If spec_id provided:                                    │
│    filter = {'docID': {'$eq': '38.413'}}                │
│  If section also provided:                               │
│    filter = {'$and': [docID filter, section filter]}     │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 2: Query Two Collections                            │
│                                                         │
│  2a. Diff DB (ChromaDB "diffs" collection):              │
│      Semantic search for changes matching the query      │
│      → Returns chunks with added/removed sentences       │
│        between adjacent spec versions                    │
│                                                         │
│  2b. Reasoning DB (ChromaDB "reasoning_docs" collection):│
│      Semantic search for CRs/TDocs explaining why        │
│      changes were made                                   │
│      → Returns change request summaries and reasons      │
└────────────┬────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│ Step 3: Return                                           │
│                                                         │
│  {                                                       │
│    "diffs": [{content, metadata}, ...],                  │
│    "reasoning": [{content, metadata}, ...]               │
│  }                                                       │
└─────────────────────────────────────────────────────────┘
```

---

## 7. Legacy QA Flow

**Endpoint**: `POST /qa`
**Purpose**: Backward-compatible Q&A endpoint. Uses the same AgentController internally but returns results in the old format.

### Step-by-Step Flow

```
Request {question, history, use_hyde}
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ Step 1: Rate limit check + cache lookup                  │
│                                                         │
│ Step 2: Call AgentController.runController(question)      │
│         → Internally calls run() (same agent loop)       │
│         → Converts sources to Document objects           │
│         → Returns (answer, orig_docs, additional_docs)   │
│                                                         │
│ Step 3: Return in legacy format:                         │
│  {                                                       │
│    "question": "...",                                    │
│    "answer": "...",                                      │
│    "original_documents": [{page_content, metadata}],     │
│    "additional_documents": []                            │
│  }                                                       │
└─────────────────────────────────────────────────────────┘
```

---

## 8. Upload Flow

**Endpoint**: `POST /upload`
**Purpose**: Upload additional documents from a folder into ChromaDB.

### Step-by-Step Flow

```
Request {folder_path: "/path/to/new/specs"}
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ Step 1: Validate folder exists                           │
│                                                         │
│ Step 2: Convert any .doc files to .docx                  │
│                                                         │
│ Step 3: For each .docx file in the folder:               │
│  3.1  Parse with MetadataAwareChunker (SECTION mode)     │
│  3.2  Extract metadata (docID, version, timestamp)       │
│  3.3  Embed chunks via OpenAI text-embedding-3-large     │
│  3.4  Store in ChromaDB "uploaded_docs" collection       │
│                                                         │
│ Step 4: Return count of ingested files                   │
│                                                         │
│ NOTE: This uses SECTION chunking (old mode) and does     │
│ NOT build the structured SQLite DB. For full indexing     │
│ with all features, use: python IndexPipeline.py          │
└─────────────────────────────────────────────────────────┘
```

---

## Cross-Cutting Concerns

### Authentication (all endpoints)
```
Every HTTP request
    │
    ▼
Auth middleware checks if path starts with /tools/ or /agent/
    │
    ├── SERVICE_API_KEY configured? ──NO──→ pass through (no auth)
    │
    YES
    │
    ├── X-API-Key header matches? ──YES──→ pass through
    │
    NO → Return 401 Unauthorized
```

### Caching (all query endpoints)
```
cache_key = SHA256(endpoint + json(parameters))
    │
    ├── Key exists in cache AND age < 5 minutes? ──YES──→ return cached
    │
    NO → execute query → store result in cache → return
    │
    Cache max size: 500 entries (evicts oldest on overflow)
```

### Structured Logging (all endpoints)
```
Every request logged:
  2026-03-25 14:30:22 | 3gpp-agent | INFO | POST /tools/lookup_table → 200 (45ms)

Tool calls logged:
  2026-03-25 14:30:22 | 3gpp-agent | INFO | lookup_table: source=structured_db, 1 results in 12ms

Errors logged:
  2026-03-25 14:30:22 | 3gpp-agent | ERROR | lookup_table error: ...
```

### Rate Limiting
```
Per session (by IP): 100 requests max
Per day (global):    300 requests max
Reset:               daily at midnight
Exceeded:            HTTP 429 "Rate limit exceeded"
```
