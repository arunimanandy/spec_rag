"""
MCP (Model Context Protocol) Server for the 3GPP Expert System.
Exposes all tools so MCP-compatible agents (Claude, etc.) can discover and call them natively.

Usage:
  python mcp_server.py

Configure in calling agent's MCP settings:
  {
    "mcpServers": {
      "3gpp-expert": {
        "command": "python",
        "args": ["/home/abot/Demo/mcp_server.py"]
      }
    }
  }
"""
import json
import asyncio
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("3gpp-mcp")

try:
    from mcp.server import Server
    from mcp.types import Tool, TextContent
    from mcp.server.stdio import stdio_server
    _MCP_AVAILABLE = True
except ImportError:
    _MCP_AVAILABLE = False
    logger.warning("MCP package not installed. Install with: pip install mcp")

from settings import config
from HybridRetriever import HybridRetriever
from StructuredSpecDB import StructuredSpecDB
from ASN1Parser import ASN1Store
from DBClient import DBClient
from CollectionNames import SPECS_AND_DISCUSSIONS as SPEC_COLL_NAME, DIFFS as DIFF_COLL_NAME
from tools import TOOL_DEFINITIONS


def create_server():
    """Create and configure the MCP server with all 3GPP tools."""
    if not _MCP_AVAILABLE:
        raise ImportError("MCP package not installed. Install with: pip install mcp")

    server = Server("3gpp-expert")

    # Initialize backends
    logger.info("Initializing backends...")
    hybrid_retriever = HybridRetriever(db_dir_path=config["CHROMA_DIR"], collection_name=SPEC_COLL_NAME)
    structured_db = StructuredSpecDB()
    asn1_store = ASN1Store()
    diff_db = DBClient(collection_name=DIFF_COLL_NAME, db_dir_path=config["CHROMA_DIR"])
    logger.info("Backends initialized.")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name="search_specs",
                description=(
                    "Search 3GPP specification text using hybrid BM25+dense search with reranking. "
                    "Use for general spec questions, finding specific clauses, or understanding protocol behavior."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Natural language search query"},
                        "spec_id": {"type": "string", "description": "Filter to specific spec (e.g., '38.413')"},
                        "protocol": {
                            "type": "string",
                            "enum": ["ngap", "nas", "pfcp", "s1ap", "diameter", "gtp", "f1ap", "xnap", "ran"],
                            "description": "Filter by protocol area"
                        },
                        "top_k": {"type": "integer", "default": 10}
                    },
                    "required": ["query"]
                }
            ),
            Tool(
                name="lookup_table",
                description=(
                    "Structured lookup of IE definitions, cause values, and tabular data from 3GPP specs. "
                    "Use for: specific IE lookups, cause value meanings (e.g., 'what is cause value 23'), "
                    "mandatory/optional IE queries, or 'list all' aggregation queries. Returns structured rows."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "search_query": {"type": "string", "description": "What to look up"},
                        "spec_id": {"type": "string"},
                        "ie_name": {"type": "string", "description": "Specific IE name"},
                        "message_name": {"type": "string", "description": "Message name for IE lookups"},
                        "cause_value": {"type": "integer", "description": "Specific cause value number"},
                        "cause_group": {"type": "string", "description": "Cause group: radioNetwork, transport, nas, protocol, misc"},
                        "presence": {"type": "string", "enum": ["M", "O", "C"], "description": "M=Mandatory, O=Optional, C=Conditional"},
                        "return_format": {"type": "string", "enum": ["filtered", "full"]}
                    },
                    "required": ["search_query"]
                }
            ),
            Tool(
                name="lookup_asn1",
                description=(
                    "Query ASN.1 message and IE structure definitions from 3GPP specs. "
                    "Returns field names, types, and optionality."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "message_name": {"type": "string", "description": "e.g., 'InitialContextSetupRequest'"},
                        "ie_name": {"type": "string"},
                        "spec_id": {"type": "string"}
                    },
                    "required": []
                }
            ),
            Tool(
                name="get_procedure",
                description=(
                    "Retrieve end-to-end procedure/callflow descriptions spanning multiple 3GPP specs. "
                    "Returns ordered steps with spec references."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "procedure_name": {"type": "string", "description": "e.g., 'PDU Session Establishment'"},
                        "protocol": {"type": "string"}
                    },
                    "required": ["procedure_name"]
                }
            ),
            Tool(
                name="get_spec_diff",
                description="Compare 3GPP spec versions or retrieve change history with reasons.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "What change to look for"},
                        "spec_id": {"type": "string", "description": "Spec to query, e.g., '38.331'"},
                        "section": {"type": "string"}
                    },
                    "required": ["query"]
                }
            ),
            Tool(
                name="graph_search",
                description=next(t["function"]["description"] for t in TOOL_DEFINITIONS
                                 if t["function"]["name"] == "graph_search"),
                inputSchema=next(t["function"]["parameters"] for t in TOOL_DEFINITIONS
                                 if t["function"]["name"] == "graph_search"),
            ),
        ]

    graph_retriever = None

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        logger.info(f"Tool call: {name}({json.dumps(arguments)})")

        nonlocal graph_retriever
        try:
            match name:
                case "graph_search":
                    if graph_retriever is None:
                        from graphrag.retriever import GraphRAGRetriever
                        graph_retriever = GraphRAGRetriever()
                    specs = arguments.get("specs")
                    ev = graph_retriever.retrieve(arguments.get("query", ""),
                                                  max_hops=max(0, min(int(arguments.get("max_hops", 2)), 3)),
                                                  specs=set(specs) if specs else None)
                    results = {
                        "evidence": [{"label": i.label, "title": i.title, "role": i.role, "hop": i.hop,
                                      "text": i.text[:700]} for i in ev.items],
                        "reference_chains": ev.chains,
                        "boundary_notices": [b.text() for b in ev.boundaries[:6]],
                    }

                case "search_specs":
                    results = hybrid_retriever.search(
                        query=arguments.get("query", ""),
                        spec_id=arguments.get("spec_id"),
                        protocol=arguments.get("protocol"),
                        top_k=arguments.get("top_k", 10),
                        use_hyde=True
                    )

                case "lookup_table":
                    results = structured_db.query_table(
                        search_query=arguments.get("search_query", ""),
                        spec_id=arguments.get("spec_id"),
                        ie_name=arguments.get("ie_name"),
                        cause_value=arguments.get("cause_value"),
                        cause_group=arguments.get("cause_group"),
                        message_name=arguments.get("message_name"),
                        presence=arguments.get("presence"),
                        return_format=arguments.get("return_format", "filtered")
                    )
                    if results.get("source") == "none":
                        fallback = hybrid_retriever.search(
                            query=arguments.get("search_query", ""), top_k=5, use_hyde=True
                        )
                        if fallback:
                            results = {"source": "vector_search_fallback", "results": fallback}

                case "lookup_asn1":
                    results = asn1_store.lookup(
                        message_name=arguments.get("message_name"),
                        ie_name=arguments.get("ie_name"),
                        spec_id=arguments.get("spec_id")
                    )
                    if not results:
                        search_term = arguments.get("message_name") or arguments.get("ie_name") or ""
                        fallback = hybrid_retriever.search(
                            query=f"ASN.1 definition {search_term}", top_k=5, use_hyde=False
                        )
                        results = {"source": "vector_search_fallback", "results": fallback} if fallback else []

                case "get_procedure":
                    results = hybrid_retriever.search(
                        query=f"{arguments.get('procedure_name', '')} procedure",
                        protocol=arguments.get("protocol"),
                        top_k=10, use_hyde=True
                    )

                case "get_spec_diff":
                    metadata_filter = {}
                    if arguments.get("spec_id"):
                        metadata_filter['docID'] = {'$eq': arguments["spec_id"]}
                    diffs = diff_db.queryDB(
                        query_text=arguments.get("query", ""), k=5, filter=metadata_filter
                    )
                    results = [{"content": d.page_content, "metadata": d.metadata} for d in diffs]

                case _:
                    results = {"error": f"Unknown tool: {name}"}

        except Exception as e:
            logger.error(f"Tool {name} error: {e}")
            results = {"error": str(e)}

        output = json.dumps(results, indent=2, ensure_ascii=False, default=str)
        # Truncate if too long
        if len(output) > 12000:
            output = output[:12000] + "\n... [truncated]"

        return [TextContent(type="text", text=output)]

    return server


async def main():
    server = create_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    if not _MCP_AVAILABLE:
        print("ERROR: MCP package not installed. Install with: pip install mcp")
        print("Then run: python mcp_server.py")
        exit(1)
    asyncio.run(main())
