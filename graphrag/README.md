# Graph-RAG for 3GPP

Cross-specification reference traversal, evidence grounding and corpus boundaries
(AIMLCZG628T dissertation, BITS Pilani). This package implements the design in
`docs/2024AC05007.pdf` and `docs/Graph-RAG_3GPP_Abstract_Viva_2024AC05007.pptx`
on top of the existing 3GPP expert system. The existing system is left untouched so it
can serve as the baseline.

## Frozen corpus

Release 18, one pinned version per spec (`graphrag/corpus.py`), PDFs under `data_rel18/`:

| Role | Spec | Version | | Role | Spec | Version |
|---|---|---|---|---|---|---|
| primary | TS 24.501 | 18.14.0 | | cross-ref | TS 23.501 | 18.7.0 |
| primary | TS 23.502 | 18.9.0 | | cross-ref | TS 23.003 | 18.5.0 |
| primary | TS 33.501 | 18.9.0 | | cross-ref | TS 24.008 | 18.5.0 |
| | | | | cross-ref | TS 38.331 | 18.3.0 |

The build checks the version printed in each PDF against the pinned version and
records the SHA-256 of every file in `graphrag_store/corpus_manifest.json`.

## Running it

```bash
pip install -r requirements.txt            # PyMuPDF, networkx, rank-bm25, chromadb, sentence-transformers
python -m graphrag.build_index             # parse -> graph -> chunks -> bge-m3 vectors -> manifest
python -m graphrag.qa "How is the UE authenticated during 5GS initial registration?"
python -m graphrag.qa --mode vector "..."  # same pipeline, no traversal (baseline)
python -m graphrag.evaluation.run_eval --llm
python -m pytest tests/
```

### Chatbot UI

```bash
pip install -r graphrag/requirements-app.txt      # Gradio 6 + pipeline deps
python -m graphrag.app --no-dense                 # http://127.0.0.1:7861
#   options: --no-llm  --mode dark|light  --accent cyan|green|red|navy  --port N  --chat-db PATH
```

The Gradio chatbot ("Graph-RAG for 3GPP", dark Cyan Wave theme, robot logo) has:

* **Sidebar:** a *New chat* button, ⚙ settings, and History grouped by Today / Yesterday / date. Each row has
  hover rename/delete, and a filter icon opens a "Show chats from" date picker.
* **Answers:**
  * a live step checklist while working (search → references → writing → claim check);
  * a direct answer with bullets, and tables where items are compared;
  * numbered citation markers with a Sources list, and figures from cited clauses only;
  * an "Outside the indexed corpus" list and a grounding / removed-statements footer.
* **Evidence drawer:** click an answer to open it. Clicking a citation number jumps to and expands that source.
* **Chat controls:**
  * ➜ / ■ stop;
  * 🗑 per question (removes it from history and context; deleting the only question asks before deleting the chat);
  * 👍/👎 feedback.
  Answers keep running in the background when you switch chats.
* **Settings screen:**
  * Retrieval: Graph-RAG or vector baseline, reference hops, HyDE.
  * Model & API key: provider OpenAI, Google Gemini, Groq or custom OpenAI-compatible; model, key, base URL and claim-checking mode.
  * Export of the open chat as JSON.

History is stored in SQLite (`graphrag_store/chat.db`, module `chat_store.py`). Each answer is saved with its evidence, grounding score, latency and tokens, so real questions can be mined for the benchmark. LLM settings live in `graphrag_store/llm_settings.json`; keys are written there only if "Remember key" is ticked. For a shared multi-user deployment, swap `chat_store.py` for PostgreSQL behind the same interface and add `launch(auth=...)`.

Figures: `python -m graphrag.figures` extracts the call flows and diagrams (≈900 PNGs) into `graphrag_store/figures/`. This step is also part of `build_index`.

* `--skip-dense` (build) / `--no-dense` (qa, eval) run BM25-only, without torch or ChromaDB.
* `--no-llm` (qa) gives retrieval only: evidence, chains and boundary notices, with no API key needed.
* The first parse takes about 30 min on CPU, mostly ruled-table detection in TS 33.501 and
  TS 38.331. It is cached in `graphrag_store/parsed/`, after which a rebuild takes about 10 s plus embedding time.

Integration with the existing system:
* agent tool `graph_search` (`tools.py`, `AgentController.py`, `mcp_server.py`)
* REST `POST /tools/graph_search` and `POST /graphrag/query` (`ds_server.py`)

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| Parse | `pdf_parser.py` | Builds the clause tree from the PDF bookmarks, confirmed by heading font on the page. Strips headers and footers, de-rotates landscape pages, repairs broken lines, extracts ruled tables with their caption numbers, drops figure text, and parses the clause 2 reference list. |
| Extract | `citation_extractor.py` | Syntax-tolerant citations: intra-spec, `clause X of TS Y [n]`, `TS Y [n], clause X`, bracket-only `[n]`, lists and ranges, tables (`Table 5.7.4-1`, `table 10.5.1/3GPP TS 24.008`), annexes, non-3GPP documents (`IEEE Std 802.1AB [97] table 11-2`), typos and glued tokens. |
| Type | `citation_extractor.py` | Edge type comes from the closest cue phrase: NORMATIVE (`as specified in`, `in accordance with`), DEFINITION (`as defined in`), PROCEDURAL (`initiate … procedure`), INFORMATIVE (`see`, NOTE). |
| Graph | `graph_builder.py` | Nodes: clause, table, spec root, boundary. Resolution goes exact → case-fold → parent clause → spec root. Ranges are expanded. Out-of-corpus documents become boundary nodes. Stored in SQLite, loaded into NetworkX. |
| Chunk | `chunker.py` | One clause = one node. About 1,500 characters with 200 overlap, never across a heading. Tables are split between rows with the header repeated. Each chunk gets the contextual prefix `TS 24.501 v18.14.0 \| 5.5.1 … > 5.5.1.2.2 … \| prose`. |
| Index | `vector_index.py` | BM25 plus bge-m3 in ChromaDB over the same chunks. Chunk id is `node_id#n`. |
| Retrieve | `retriever.py` | Seeds: BM25 + dense with RRF (k=60), optional rerank. Expansion score = similarity × edge weight × 0.6^hop × √(parent score). Limits: top-n per hop, token budget. Spec-level citations into the corpus are resolved at query time. |
| Ground | `grounding.py` | Every sentence must cite a clause label `[24.501 #5.4.1.3]`. An LLM judge (or a lexical check) verifies each claim. Unsupported claims are removed or trigger one re-retrieval. If nothing supported remains, the system abstains and names what is missing. |
| QA | `qa.py` | End-to-end pipeline that returns the answer, evidence chains, boundary notices and versions. |

## Current build (measured on this corpus)

| | |
|---|---|
| Clauses parsed | 7,797. All bookmark headings were located on their page (0 missed). |
| Graph | 9,009 nodes, 29,735 edges |
| References extracted | 21,262 |
| Resolution rate | 99.6% of clause/table references resolve to a node inside the corpus (88.7% exact, the rest via parent or table→clause fallback) |
| Dangling rate | 42.1% of all references point outside the corpus (highest in TS 38.331) |
| Edge types | INFORMATIVE 10,691 · NORMATIVE 6,620 · DEFINITION 2,581 · PROCEDURAL 1,370 |
| Chunks | 16,617 (13,128 prose · 2,546 table · 943 ASN.1) |

Per-spec numbers and the spec-to-spec reference matrix are in `graphrag_store/graph_stats.json`.

## Evaluation

`evaluation/run_eval.py` compares graph mode with vector mode on the same chunks, seed
retriever and LLM. The only difference is traversal. The vector baseline returns as many
clauses as the largest k, so recall@k compares lists of equal length.

| Metric | Definition |
|---|---|
| recall@k | Share of gold evidence clauses in the top-k (strict, and lenient = ancestor/descendant clause) |
| path recall / precision | Gold citing→cited edges recovered as hops in the evidence chains |
| grounding accuracy | Share of answer claims supported by their cited clauses |
| boundary flagged | Out-of-corpus gold document reported, or the system abstains |
| version consistency | Share of cited clauses from the pinned Release 18 corpus |
| cost | Latency, LLM tokens, evidence tokens |

`evaluation/data/benchmark_seed.jsonl` holds 9 draft questions with gold paths checked
against the graph. **This is too small to report results from.** Grow it with
`generate_candidates.py`, which drafts questions from strong cross-spec paths, and have
them reviewed by experts. Measure citation-extraction precision and recall with
`extraction_eval.py sample`, then hand-label, then `score`.

## Known limitations / next steps

* Dense retrieval and the LLM path have not been run on this machine yet (no torch, no API
  calls made). All numbers above come from the BM25-only configuration.
* Long-range citation forms are not resolved, e.g. `steps 5, 14 of clause 6.1.2 … of TS 23.273`
  where the spec comes many words later. About 80 such references fall back to the spec root.
* About 60% of tables are recovered as ruled grids. The rest are kept as raw rows: content is
  preserved, but the column structure is approximate.
* 3GPP spec-level citations ("see 3GPP TS 33.501 [24]") carry no clause. They are resolved per
  query by restricted search in the target spec, so that hop is a retrieval decision and not a
  fixed edge.
