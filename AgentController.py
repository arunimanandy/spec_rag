"""
AgentController: Agentic 3GPP expert using OpenAI function calling.
Replaces the linear Controller pipeline with an agent that selects tools.
"""
import json
from openai import OpenAI
from settings import config
from utils import Document
from HybridRetriever import HybridRetriever
from StructuredSpecDB import StructuredSpecDB
from ASN1Parser import ASN1Store
from DBClient import DBClient
from CollectionNames import SPECS_AND_DISCUSSIONS as SPEC_COLL_NAME, DIFFS as DIFF_COLL_NAME, REASONING_DOCS as TDOC_COLL_NAME
from tools import TOOL_DEFINITIONS

MAX_TOOL_RESULT_CHARS = 4000  # Cap tool results to keep the final-answer context small (faster generation on CPU/limited setups)
MAX_ITERATIONS = 3  # forced tool round + 1 optional recovery round + forced final answer; caps fan-out without starving weak first searches

SYSTEM_PROMPT = """You are an expert 3GPP telecommunications standards assistant with access to a comprehensive database of 3GPP specifications.

TOOL SELECTION — pick ONE tool per question, call it ONCE, then answer:
- graph_search — questions about TS 24.501, 23.502, 33.501, 23.501, 23.003, 24.008 or 38.331 (5G NAS, security, procedures, identifiers, RRC), especially when the answer spans several specs. It follows cross-references between clauses.
- search_specs — general spec text queries, finding relevant clauses or explanations.
- lookup_table — specific IEs, cause values, tabular data, mandatory/optional presence, aggregation queries.
- lookup_asn1 — ASN.1 message structures, field types, message definitions.
- get_procedure — callflow/procedure questions that may span multiple specs.
- get_spec_diff — version comparison or change history questions.

EFFICIENCY RULES:
- Make your FIRST tool call count. Choose the best tool and craft a precise query.
- Do NOT repeat the same tool with rephrased queries. If results are partial, answer with what you have.
- Only call a SECOND tool if the question genuinely requires a different type of data (e.g., lookup_table for IEs + lookup_asn1 for the ASN.1 structure).
- Once you have sufficient context from tool results, produce your final answer immediately.

Always cite the specific spec number (e.g., TS 38.413), version, and section in your answer.
When graph_search returns evidence, cite clauses with its labels, e.g. [24.501 #5.4.1.3], and repeat any boundary notices: never fill in content from documents outside the indexed corpus.
If a tool returns no results, try ONE different tool or reformulation, then answer with whatever you have."""

GRAPH_TOOL_RESULT_CHARS = 9000  # graph evidence (clauses + chains + boundaries) needs more room than flat search


class AgentController:
    def __init__(self, db_dir_path=config["CHROMA_DIR"]):
        self.client = OpenAI(api_key=config["API_KEY"])
        self.model_name = config["MODEL_NAME"]

        # Initialize backends
        # Reranker / BM25 are honored from settings so they can be toggled without code changes
        # (the cross-encoder reranker is the dominant CPU cost when no GPU is available).
        self.hybrid_retriever = HybridRetriever(
            db_dir_path=db_dir_path,
            collection_name=SPEC_COLL_NAME,
            use_reranker=config.get("USE_RERANKER", True),
            use_bm25=config.get("USE_HYBRID_SEARCH", True),
        )
        self.structured_db = StructuredSpecDB()
        self.asn1_store = ASN1Store()
        self.diff_db = DBClient(collection_name=DIFF_COLL_NAME, db_dir_path=db_dir_path)
        self.reasoning_db = DBClient(collection_name=TDOC_COLL_NAME, db_dir_path=db_dir_path)

        self.tools = TOOL_DEFINITIONS
        self._graph_retriever = None   # Graph-RAG, loaded on first use

    @property
    def graph_retriever(self):
        """Lazily load the Graph-RAG retriever (needs `python -m graphrag.build_index`)."""
        if self._graph_retriever is None:
            from graphrag.retriever import GraphRAGRetriever
            self._graph_retriever = GraphRAGRetriever()
        return self._graph_retriever

    def _graph_search(self, query: str, max_hops: int = 2, specs: list | None = None) -> dict:
        ev = self.graph_retriever.retrieve(query, max_hops=max(0, min(int(max_hops), 3)),
                                           specs=set(specs) if specs else None)
        return {
            "evidence": [{"label": i.label, "title": i.title, "version": i.version, "role": i.role,
                          "hop": i.hop, "via": i.path[-1][1] if i.hop else "search", "text": i.text[:700]}
                         for i in ev.items],
            "reference_chains": ev.chains,
            "boundary_notices": [b.text() for b in ev.boundaries[:6]],
        }

    def _execute_tool(self, tool_name: str, arguments: dict) -> str:
        """Dispatch a tool call to the appropriate backend."""
        try:
            match tool_name:
                case "graph_search":
                    results = self._graph_search(
                        query=arguments.get("query", ""),
                        max_hops=arguments.get("max_hops", 2),
                        specs=arguments.get("specs"),
                    )
                    return self._truncate(json.dumps(results, indent=1, ensure_ascii=False),
                                          limit=GRAPH_TOOL_RESULT_CHARS)

                case "search_specs":
                    results = self.hybrid_retriever.search(
                        query=arguments.get("query", ""),
                        spec_id=arguments.get("spec_id"),
                        section=arguments.get("section"),
                        protocol=arguments.get("protocol"),
                        top_k=arguments.get("top_k", 10),
                        use_hyde=False  # Agent already crafts targeted queries; skip HyDE to save an LLM call per search
                    )
                    return self._truncate(json.dumps(results, indent=2, ensure_ascii=False))

                case "lookup_table":
                    results = self.structured_db.query_table(
                        search_query=arguments.get("search_query", ""),
                        spec_id=arguments.get("spec_id"),
                        ie_name=arguments.get("ie_name"),
                        cause_value=arguments.get("cause_value"),
                        cause_group=arguments.get("cause_group"),
                        message_name=arguments.get("message_name"),
                        presence=arguments.get("presence"),
                        return_format=arguments.get("return_format", "filtered")
                    )
                    # Fallback to vector search if structured DB returns nothing
                    if results.get("source") == "none":
                        fallback = self.hybrid_retriever.search(
                            query=arguments.get("search_query", ""),
                            spec_id=arguments.get("spec_id"),
                            top_k=5, use_hyde=True
                        )
                        if fallback:
                            results = {"source": "vector_search_fallback", "results": fallback}
                    return self._truncate(json.dumps(results, indent=2, ensure_ascii=False))

                case "lookup_asn1":
                    results = self.asn1_store.lookup(
                        message_name=arguments.get("message_name"),
                        ie_name=arguments.get("ie_name"),
                        spec_id=arguments.get("spec_id")
                    )
                    # Fallback to vector search if ASN1 store returns nothing
                    if not results:
                        search_term = arguments.get("message_name") or arguments.get("ie_name") or ""
                        fallback = self.hybrid_retriever.search(
                            query=f"ASN.1 definition {search_term}",
                            top_k=5, use_hyde=False
                        )
                        if fallback:
                            results = {"source": "vector_search_fallback", "results": fallback}
                    return self._truncate(json.dumps(results, indent=2, ensure_ascii=False))

                case "get_procedure":
                    results = self._get_procedure(
                        procedure_name=arguments.get("procedure_name", ""),
                        spec_id=arguments.get("spec_id"),
                        protocol=arguments.get("protocol")
                    )
                    return self._truncate(json.dumps(results, indent=2, ensure_ascii=False))

                case "get_spec_diff":
                    results = self._get_spec_diff(
                        query=arguments.get("query", ""),
                        spec_id=arguments.get("spec_id"),
                        section=arguments.get("section")
                    )
                    return self._truncate(json.dumps(results, indent=2, ensure_ascii=False))

                case _:
                    return json.dumps({"error": f"Unknown tool: {tool_name}"})

        except Exception as e:
            return json.dumps({"error": str(e)})

    def _get_procedure(self, procedure_name: str, spec_id: str = None,
                       protocol: str = None) -> dict:
        """Retrieve procedure steps by searching specs."""
        # Search for procedure content
        results = self.hybrid_retriever.search(
            query=f"{procedure_name} procedure",
            spec_id=spec_id,
            protocol=protocol,
            top_k=10,
            use_hyde=True
        )
        # Filter for procedure-type chunks
        proc_results = [r for r in results if r.get("metadata", {}).get("content_type") == "procedure"]
        if proc_results:
            return {"procedure_name": procedure_name, "steps": proc_results}
        return {"procedure_name": procedure_name, "steps": results}

    def _get_spec_diff(self, query: str, spec_id: str = None, section: str = None) -> dict:
        """Query the diff database for changes."""
        metadata_filter = {}
        if spec_id:
            metadata_filter['docID'] = {'$eq': spec_id}
        if section:
            if metadata_filter:
                metadata_filter = {'$and': [metadata_filter, {'section': {'$eq': section}}]}
            else:
                metadata_filter = {'section': {'$eq': section}}

        diffs = self.diff_db.queryDB(query_text=query, k=5, filter=metadata_filter)
        # Also get reasoning docs
        reasoning = self.reasoning_db.queryDB(query_text=query, k=3, filter=metadata_filter)

        return {
            "diffs": [{"content": d.page_content, "metadata": d.metadata} for d in diffs],
            "reasoning": [{"content": d.page_content, "metadata": d.metadata} for d in reasoning]
        }

    def _truncate(self, text: str, limit: int = MAX_TOOL_RESULT_CHARS) -> str:
        """Truncate tool results to stay within context limits."""
        if len(text) > limit:
            return text[:limit] + "\n... [truncated]"
        return text

    def _extract_chunks(self, tool_name: str, raw_result: str) -> list[dict]:
        """Parse tool result JSON into displayable chunks for the UI."""
        try:
            data = json.loads(raw_result)
        except (json.JSONDecodeError, TypeError):
            return [{"content": raw_result[:1000], "metadata": {}}]

        chunks = []
        if tool_name == "graph_search" and isinstance(data, dict):
            for item in data.get("evidence", [])[:12]:
                chunks.append({"content": item.get("text", "")[:800],
                               "metadata": {"clause": item.get("label"), "title": item.get("title"),
                                            "via": item.get("via"), "hop": item.get("hop")}})
            for b in data.get("boundary_notices", []):
                chunks.append({"content": b, "metadata": {"source": "corpus_boundary"}})
        elif tool_name == "search_specs":
            # HybridRetriever returns list of dicts with 'content' and 'metadata'
            items = data if isinstance(data, list) else data.get("results", [])
            for item in items[:10]:
                chunks.append({
                    "content": item.get("content", item.get("page_content", str(item)))[:800],
                    "metadata": {
                        k: v for k, v in item.get("metadata", {}).items()
                        if k in ("docID", "section", "protocol", "content_type", "version")
                    }
                })
        elif tool_name == "lookup_table":
            source = data.get("source", "")
            for item in data.get("results", data.get("rows", []))[:15]:
                if isinstance(item, dict):
                    chunks.append({"content": json.dumps(item, indent=1), "metadata": {"source": source}})
                else:
                    chunks.append({"content": str(item)[:800], "metadata": {"source": source}})
            # IE definitions
            for item in data.get("ie_definitions", [])[:15]:
                chunks.append({"content": json.dumps(item, indent=1), "metadata": {"source": "ie_definitions"}})
            # Cause values
            for item in data.get("cause_values", [])[:15]:
                chunks.append({"content": json.dumps(item, indent=1), "metadata": {"source": "cause_values"}})
        elif tool_name == "lookup_asn1":
            items = data if isinstance(data, list) else data.get("results", [data] if isinstance(data, dict) else [])
            for item in items[:10]:
                if isinstance(item, dict):
                    chunks.append({
                        "content": item.get("definition", item.get("content", json.dumps(item, indent=1)))[:800],
                        "metadata": {k: v for k, v in item.items() if k in ("message_name", "spec_id", "ie_name")}
                    })
        elif tool_name == "get_procedure":
            for step in data.get("steps", [])[:10]:
                chunks.append({
                    "content": step.get("content", step.get("page_content", str(step)))[:800],
                    "metadata": {
                        k: v for k, v in step.get("metadata", {}).items()
                        if k in ("docID", "section", "protocol", "content_type")
                    }
                })
        elif tool_name == "get_spec_diff":
            for d in data.get("diffs", [])[:5]:
                chunks.append({"content": d.get("content", "")[:800], "metadata": d.get("metadata", {})})
            for r in data.get("reasoning", [])[:3]:
                chunks.append({"content": r.get("content", "")[:800], "metadata": r.get("metadata", {})})

        if not chunks:
            chunks.append({"content": raw_result[:1000], "metadata": {}})
        return chunks

    # ── Main Agent Loop ─────────────────────────────────────────────────

    def run(self, query: str, history: list[tuple[str, str]] = [],
            use_hyde: bool = True) -> tuple[str, list[dict]]:
        """Main agent loop. The LLM decides which tools to call.

        Returns:
            (answer_text, sources_list) — compatible with frontend expectations.
        """
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Add conversation history (last 5 turns)
        for user_msg, bot_msg in history[-5:]:
            messages.append({"role": "user", "content": str(user_msg)})
            messages.append({"role": "assistant", "content": str(bot_msg)})

        messages.append({"role": "user", "content": query})

        all_sources = []

        for iteration in range(MAX_ITERATIONS):
            # Force tool usage on first call so the agent always grounds
            # its answer in spec data; allow "auto" on subsequent iterations
            # so it can produce a final answer after gathering context.
            # On the last iteration, omit tools to force a final answer.
            if iteration == MAX_ITERATIONS - 1:
                # Final turn: no tools available, so instruct the model to answer
                # with what it has instead of promising further tool calls.
                messages.append({
                    "role": "system",
                    "content": "You cannot call any more tools. Using ONLY the tool results already gathered above, "
                               "answer the user's question directly and completely now. Do NOT say you will search "
                               "again or call another tool. If the context is incomplete, give the best answer you "
                               "can from what was retrieved and briefly note any gaps."
                })
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                )
            else:
                choice = "required" if iteration == 0 else "auto"
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    tools=self.tools,
                    tool_choice=choice
                )

            assistant_message = response.choices[0].message

            # Build message dict for appending to conversation
            msg_dict = {"role": "assistant", "content": assistant_message.content}
            if assistant_message.tool_calls:
                msg_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments}
                    }
                    for tc in assistant_message.tool_calls
                ]
            messages.append(msg_dict)

            if assistant_message.tool_calls:
                for tool_call in assistant_message.tool_calls:
                    tool_name = tool_call.function.name
                    try:
                        tool_args = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError:
                        tool_args = {}

                    print(f"[Agent] Calling tool: {tool_name}({json.dumps(tool_args, indent=2)})")

                    result = self._execute_tool(tool_name, tool_args)

                    all_sources.append({
                        "tool": tool_name,
                        "args": tool_args,
                        "result_preview": result[:500],
                        "chunks": self._extract_chunks(tool_name, result)
                    })

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result
                    })
            else:
                # No tool calls — the assistant has produced its final answer
                return assistant_message.content or "", all_sources

        # Fell through max iterations
        return assistant_message.content or "I was unable to complete the analysis within the iteration limit.", all_sources

    # ── Backward-compatible interface ───────────────────────────────────

    def runController(self, prompt: str, history: list[tuple[str, str]] = [],
                      use_hyde: bool = True) -> tuple[str, list, list]:
        """Backward-compatible interface matching Controller.runController().
        Returns (answer, orig_docs, additional_docs)."""
        answer, sources = self.run(prompt, history=history, use_hyde=use_hyde)

        # Convert sources to Document-like objects for frontend compatibility
        orig_docs = []
        additional_docs = []
        for source in sources:
            result_text = source.get("result_preview", "")
            doc = Document(
                page_content=result_text,
                metadata={"tool": source.get("tool", ""), "args": json.dumps(source.get("args", {}))}
            )
            orig_docs.append(doc)

        return answer, orig_docs, additional_docs

    def toggleDatabase(self):
        """Compatibility stub."""
        return True
