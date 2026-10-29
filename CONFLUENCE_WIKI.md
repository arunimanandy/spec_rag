h1. 3GPP Expert System - Setup, Ingestion, UI & MCP Tools

*About this page:* Knowledge-Transfer document covering ingestion of 3GPP specs, starting the backend server and chat UI, and the MCP tools exposed to LLM agents.

*Author:* suvenng
*Last updated:* 2026-04-26
*Project root:* /home/abot/Demo

----

h2. 1. What this system is and why we use it

The 3GPP Expert System is a Retrieval-Augmented Generation (RAG) platform purpose-built for 3GPP specification analysis. It ingests _.docx_ / _.pdf_ specs, extracts structured artifacts, and exposes them to humans and agents.

For every spec we ingest, the system stores:

* *Prose chunks* in ChromaDB (BAAI/bge-m3 embeddings) for hybrid BM25 + dense search.
* *IE definitions* (mandatory / optional / conditional) extracted from tables.
* *Cause values* grouped by cause group (radioNetwork, transport, nas, protocol, misc).
* *ASN.1 message structures* with field name, type, and optionality.
* *Raw tables* with caption, headers, rows, and markdown.
* An *incremental-indexing tracker* (SHA-256 hash per file) so re-runs only process new or changed specs.

We adopted this stack to answer questions like:

* What is the meaning of cause value 23 in NGAP radioNetwork?
* Which IEs are mandatory in INITIAL CONTEXT SETUP REQUEST?
* Give me the ASN.1 definition of InitialContextSetupRequest.
* Walk me through the PDU Session Establishment callflow.
* What changed in 38.331 between releases?

The same tools that back the chat UI are exposed over MCP so any MCP-compatible host (Claude Desktop, Claude Code, custom agents) can call them natively.

----

h2. 2. High-level Architecture

{code}
                +-------------------------+
                |   data/<protocol>/*.{docx,pdf}   |
                +------------+------------+
                             |
              IndexPipeline  |  (incremental, hash-tracked)
                             v
   +-------------------------+-------------------------+
   |   ChromaDB (baseline/db/)    SQLite (structured.db)|
   |    - prose chunks             - IE defs            |
   |    - BM25 + dense             - cause values       |
   |    - reranker                 - ASN.1 messages     |
   +-------------------------+-------------------------+
                             |
                  Tools layer (shared)
                             |
        +--------------------+--------------------+
        |                                         |
        v                                         v
 +-------------------+                +-------------------------+
 |  FastAPI server   |                |  MCP server (stdio)     |
 |  ds_server.py     |                |  mcp_server.py          |
 |  port 7000        |                |  spawned by host        |
 +---------+---------+                +-----------+-------------+
           |                                      |
           v                                      v
 +-------------------+                +-------------------------+
 |  React chat UI    |                |  Claude Desktop /       |
 |  chat-ui (Vite)   |                |  Claude Code /          |
 |  port 7860        |                |  any MCP-compatible LLM |
 +-------------------+                +-------------------------+
{code}

*Stack summary*

|| Surface || Audience || Endpoint / Entry ||
| REST API (FastAPI) | Programmatic clients & the UI | http://<host>:7000 |
| Chat UI (React + Vite) | Human end-users | http://<host>:7860 |
| MCP Server (stdio) | LLM agents (Claude, etc.) | python mcp_server.py |

----

h2. 3. Prerequisites

|| Component || Version / Source ||
| Python | 3.10+ (a .venv is already provisioned at /home/abot/Demo/.venv) |
| Node.js | 18+ (required by Vite 8 / React 19) |
| OpenAI API key | Read from /etc/rebaca-abot-ai/config/abot-ai.properties (key ins_api_key); falls back to settings.yml |
| Disk | Enough room under baseline/ for ChromaDB + SQLite |

*Install Python deps* (already done in the included .venv, but if rebuilding):

{code}
cd /home/abot/Demo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
{code}

*Install UI deps:*

{code}
cd /home/abot/Demo/chat-ui
npm install
{code}

----

h2. 4. Document Ingestion

h3. 4.1 Where to put new specs

Drop files into the data root, organized by protocol area. The default root is /home/abot/Demo/data/ and existing sub-folders represent protocols:

{code}
data/
+-- diameter/
+-- f1ap/
+-- gtp/
+-- nas/
+-- ngap/
+-- pfcp/
+-- ran/
+-- s1ap/
+-- xnap/
{code}

*Supported file formats:* _.docx_ (native) and _.pdf_ (auto-converted to _.docx_ via pdf2docx - see PdfConverter.py).

*Folder convention:* the leaf folder name is interpreted as the _protocol_ tag during chunking, so place the file in the matching sub-folder (e.g. an NGAP spec -> data/ngap/).

h3. 4.2 Run the ingestion pipeline

The ingestion entry point is IndexPipeline.py.

h4. 4.2.1 Index everything (incremental, default)

{code}
cd /home/abot/Demo
source .venv/bin/activate
python IndexPipeline.py
{code}

This walks the data/ directory, computes a SHA-256 hash of each file, and *skips any file whose hash is already in the indexed_files table* - so re-running is safe and cheap.

h4. 4.2.2 Index a specific sub-folder

{code}
python IndexPipeline.py data/ngap
{code}

h4. 4.2.3 Force re-index (rebuild after schema change)

{code}
python IndexPipeline.py --force
{code}

h4. 4.2.4 Tune parallelism

{code}
python IndexPipeline.py --workers 8
{code}

Default is 4 workers (a ThreadPoolExecutor). ChromaDB handles its own locking; SQLite uses thread-local connections.

h3. 4.3 What the pipeline does, per file

For each _.docx_ (or PDF -> DOCX), {{index_spec()}} runs three writes:

# *Text chunks -> ChromaDB.* DBClient.updateDBFromFileList(...) chunks via MetadataAwareChunker (TABLE_AWARE strategy) and embeds each chunk with BAAI/bge-m3.
# *Tables -> SQLite (StructuredSpecDB).* TableParser extracts IE definitions, cause values, and raw tables (caption, headers, rows, markdown).
# *ASN.1 -> SQLite (ASN1Store).* ASN1Parser extracts message structures and IE field definitions.

On success, the file's hash is written to the indexed_files tracker so it is skipped on the next run.

h3. 4.4 Alternate ingestion path (REST upload)

For ad-hoc folders that aren't in data/, the running server exposes:

{code}
curl -X POST http://localhost:7000/upload \
     -H 'Content-Type: application/json' \
     -d '{"folder_path": "/abs/path/to/specs"}'
{code}

This route lives in ds_server.py. Note: it ingests into the UPLOADED_DOCS collection (separate from the spec collection used by the agent's tools), so prefer IndexPipeline.py for the canonical knowledge base.

h3. 4.5 Verifying ingestion

The pipeline prints a final summary like:

{code}
Indexing complete in 312.4s
  Processed: 87, Skipped: 12
  Structured DB: {tables: 4521, ies: 1832, cause_values: 274, ...}
  ASN.1: {messages: 153, ies: 901}
{code}

To inspect manually:

{code}
sqlite3 baseline/structured.db "SELECT COUNT(*) FROM indexed_files;"
sqlite3 baseline/structured.db ".tables"
{code}

----

h2. 5. Starting the Backend Server

The FastAPI app is ds_server.py; it runs on *port 7000*.

h3. 5.1 Quick start (recommended)

{code}
cd /home/abot/Demo
./start.sh
{code}

start.sh activates the venv and runs:

{code}
uvicorn ds_server:app --host 0.0.0.0 --port 7000
{code}

h3. 5.2 Manual start with reload (development)

{code}
cd /home/abot/Demo
source .venv/bin/activate
uvicorn ds_server:app --host 0.0.0.0 --port 7000 --reload
{code}

h3. 5.3 Health check

{code}
curl http://localhost:7000/
# -> {"service": "3GPP Expert System", "version": "2.0", "endpoints": [...]}
{code}

h3. 5.4 Key endpoints

|| Method || Path || Purpose ||
| POST | /agent/query | Full agentic Q&A - the LLM picks tools, returns answer + sources + tools_used |
| POST | /qa | Legacy Q&A (backward-compatible) |
| POST | /tools/search_specs | Hybrid spec search |
| POST | /tools/lookup_table | Structured IE / cause-value lookup |
| POST | /tools/lookup_asn1 | ASN.1 structure lookup |
| POST | /tools/get_procedure | Multi-spec callflow retrieval |
| POST | /tools/get_spec_diff | Version comparison |
| POST | /upload | Ingest a folder (uploaded-docs collection) |
| POST | /retrieval | Vector-only retrieval over uploaded docs |
| POST | /diffs | Clause-level change history |

h3. 5.5 Authentication & rate limiting

* If SERVICE_API_KEY is set in settings.yml, all /tools/* and /agent/* calls require an *X-API-Key* header.
* Per-IP session limit: MAX_REQUESTS_PER_SESSION (default 100).
* Daily limit: MAX_DAILY_REQUESTS (default 300); resets at midnight server time.
* /qa and /agent/query results are cached in-memory for *5 minutes* (LRU-evicted at 500 entries).

----

h2. 6. Starting the Chat UI

The UI is in chat-ui/ - a React 19 + Vite 8 app.

h3. 6.1 Dev mode (with HMR)

{code}
cd /home/abot/Demo/chat-ui
npm run dev
{code}

Open: *http://localhost:7860*

The Vite dev server is configured at chat-ui/vite.config.js to:

* Bind on 0.0.0.0:7860
* Proxy /agent, /tools, /qa -> http://localhost:7000

So the backend *must already be running on port 7000* before the UI is useful.

h3. 6.2 Production build

{code}
cd /home/abot/Demo/chat-ui
npm run build       # outputs to chat-ui/dist
npm run preview     # serves the build locally for sanity check
{code}

For real production, serve chat-ui/dist/ from your reverse proxy (nginx / Caddy) and forward /agent, /tools, /qa to the FastAPI process.

h3. 6.3 What the user sees

The UI (chat-ui/src/App.jsx) is an OpenAI-style chat:

* Left sidebar with a *New chat* button and a live *Tools used* panel that lights up after each agent response.
* Welcome screen with five canned example prompts.
* Each assistant message shows colored *tool chips*: Spec Search, Table Lookup, ASN.1, Procedure, Diff.
* Expandable *Retrieved Sources* panel listing the underlying chunks with their docID, section, protocol, etc.

Every send hits POST /agent/query with the last 5 turns of history and use_hyde: true.

----

h2. 7. MCP Tools

The MCP integration lives in mcp_server.py. It speaks Model Context Protocol over stdio so any MCP-compatible host (Claude Desktop, Claude Code, custom agents) can discover and call the same tools the FastAPI agent uses.

h3. 7.1 Running the MCP server

{code}
cd /home/abot/Demo
source .venv/bin/activate
python mcp_server.py
{code}

If the mcp package is missing:

{code}
pip install mcp
{code}

h3. 7.2 Wiring it into a Claude / MCP host

Add to the host's MCP config:

{code}
{
  "mcpServers": {
    "3gpp-expert": {
      "command": "python",
      "args": ["/home/abot/Demo/mcp_server.py"]
    }
  }
}
{code}

The host will spawn the script, list its tools, and route tool calls into it.

h3. 7.3 Tool catalog

All five tools below are also exposed at POST /tools/<name> on the FastAPI server with the same input shape.

h4. 7.3.1 search_specs

Hybrid BM25 + dense search over spec text, with optional reranking and HyDE query expansion.

|| Parameter || Type || Required || Notes ||
| query | string | yes | Natural-language search |
| spec_id | string | no | e.g. "38.413" |
| protocol | enum | no | ngap, nas, pfcp, s1ap, diameter, gtp, f1ap, xnap, ran |
| top_k | integer | no | Default 10 |

*Use when:* general spec questions, finding clauses, understanding protocol behavior.

h4. 7.3.2 lookup_table

Structured lookup against the SQLite IE / cause / table store. Falls back to vector search if no structured match is found.

|| Parameter || Type || Notes ||
| search_query | string (required) | Description of what to look up |
| spec_id | string | Filter to a specific spec |
| ie_name | string | Specific IE name |
| message_name | string | Filter IEs by message |
| cause_value | integer | e.g. 23 |
| cause_group | string | radioNetwork, transport, nas, protocol, misc |
| presence | enum | M / O / C |
| return_format | enum | filtered (default) or full |

*Use when:* "what is cause value 23", mandatory / optional IE queries, "list all" aggregations.

h4. 7.3.3 lookup_asn1

Returns ASN.1 message and IE structure (field names, types, optionality) from the parsed ASN.1 store. Falls back to vector search if no exact match.

|| Parameter || Type || Notes ||
| message_name | string | e.g. "InitialContextSetupRequest" |
| ie_name | string | Specific IE |
| spec_id | string | Filter |

At least one of message_name / ie_name should normally be provided.

h4. 7.3.4 get_procedure

Retrieves end-to-end callflow / procedure descriptions, potentially spanning multiple specs. Internally a HyDE-augmented hybrid search scoped to the procedure name + protocol.

|| Parameter || Type || Notes ||
| procedure_name | string (required) | e.g. "PDU Session Establishment" |
| protocol | string | Optional protocol filter |

h4. 7.3.5 get_spec_diff

Queries the *diffs* ChromaDB collection for change history and version-to-version differences.

|| Parameter || Type || Notes ||
| query | string (required) | What change to look for |
| spec_id | string | e.g. "38.331" |
| section | string | Section filter |

h3. 7.4 Output contract

Every tool returns its result as a single TextContent JSON blob. Responses larger than 12 000 characters are truncated with a {{... [truncated]}} marker - design prompts to ask the agent to narrow filters when this is hit.

----

h2. 8. Deployment & Data Transfer (Big-machine ingest -> Mid-tier target)

Index centrally on a big box, then ship the two artifacts below to each target. Only these two paths are needed:

* baseline/db/ - ChromaDB collection (vectors + HNSW)
* baseline/structured.db - SQLite (IEs, cause values, tables, ASN.1, indexed_files tracker)

h3. 8.1 On the ingest machine

{code}
# Stop IndexPipeline.py and ds_server.py first, then:
cd /home/abot/Demo
sqlite3 baseline/db/chroma.sqlite3 "PRAGMA wal_checkpoint(TRUNCATE);"
sqlite3 baseline/structured.db    "PRAGMA wal_checkpoint(TRUNCATE);"

tar --use-compress-program='zstd -T0 -19' -cf baseline.tar.zst baseline/
sha256sum baseline.tar.zst > baseline.sha256

rsync -avhP baseline.tar.zst baseline.sha256 \
      target-user@target-host:/home/abot/Demo/
{code}

h3. 8.2 On the target machine

{code}
cd /home/abot/Demo
sha256sum -c baseline.sha256                              # must say "OK"
mv baseline baseline.old.$(date +%s) 2>/dev/null          # rollback safety
tar --use-compress-program=zstd -xf baseline.tar.zst
sqlite3 baseline/structured.db "SELECT COUNT(*) FROM indexed_files;"
./start.sh
{code}

----

h2. 9. End-to-End Workflow Cheat Sheet

{code}
# 1. (One-time) install backend + UI deps
cd /home/abot/Demo && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
cd chat-ui && npm install && cd ..

# 2. Add new spec(s)
cp /path/to/38.413-h60.docx data/ngap/

# 3. Index (incremental - only the new file is processed)
source .venv/bin/activate
python IndexPipeline.py

# 4. Start the backend (terminal 1)
./start.sh                      # http://localhost:7000

# 5. Start the UI (terminal 2)
cd chat-ui && npm run dev       # http://localhost:7860

# 6. (Optional) Start the MCP server for a Claude / MCP host (terminal 3)
python mcp_server.py
{code}

----

h2. 10. Troubleshooting

|| Symptom || Likely cause || Fix ||
| MCP package not installed | mcp lib missing | pip install mcp |
| Rate limit exceeded from /qa or /agent/query | Per-IP / daily cap hit | Wait a day, or raise MAX_REQUESTS_PER_SESSION / MAX_DAILY_REQUESTS in settings.yml |
| 401 Invalid or missing API key | SERVICE_API_KEY is configured | Send X-API-Key: <key> header |
| Ingestion always re-processes everything | indexed_files table missing or hash mismatch | Confirm baseline/structured.db exists & is writable; otherwise rerun with --force once |
| PDF ingestion fails | pdf2docx conversion error on a malformed PDF | Convert to DOCX manually and drop the DOCX into data/<protocol>/ |
| UI shows "Connection error" | Backend on :7000 not running, or Vite proxy misconfigured | Verify curl http://localhost:7000/ returns JSON |
| Indexer is slow / OOMs | Too many parallel workers on a small box | python IndexPipeline.py --workers 1 |

----

h2. 11. Reference: Key Files

|| File || Purpose ||
| IndexPipeline.py | Orchestrates ingestion (chunks + tables + ASN.1), incremental tracker |
| PdfConverter.py | PDF -> DOCX shim using pdf2docx |
| DBClient.py | ChromaDB wrapper (embeddings, upsert, query) |
| StructuredSpecDB.py | SQLite store for IEs, cause values, tables |
| ASN1Parser.py | ASN.1 extraction + ASN1Store |
| HybridRetriever.py | BM25 + dense + reranker + HyDE |
| AgentController.py | Tool-using agent loop (used by /agent/query and /qa) |
| ds_server.py | FastAPI app - REST endpoints, auth middleware, caching, rate limit |
| mcp_server.py | MCP server exposing the same tools to LLM hosts |
| chat-ui/src/App.jsx | React chat UI |
| chat-ui/vite.config.js | Vite dev server (port 7860) and proxy to backend |
| settings.yml | Runtime config (model names, paths, limits) |
| start.sh | Convenience launcher for the backend |
