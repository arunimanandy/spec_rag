"""
Tool definitions for the 3GPP Expert Agent.
Shared between AgentController, REST API, and MCP server.
"""

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_specs",
            "description": "Search 3GPP specification text using hybrid BM25+dense search with reranking. Use for general spec questions, finding specific clauses, or understanding protocol behavior.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language search query"},
                    "spec_id": {"type": "string", "description": "Filter to specific spec, e.g. '38.413'"},
                    "section": {"type": "string", "description": "Filter to specific clause, e.g. '9.3.1.2'"},
                    "protocol": {
                        "type": "string",
                        "enum": ["ngap", "nas", "pfcp", "s1ap", "diameter", "gtp", "f1ap", "xnap", "ran"],
                        "description": "Filter by protocol area"
                    },
                    "top_k": {"type": "integer", "default": 10, "description": "Number of results to return"},
                    "use_hyde": {"type": "boolean", "default": True, "description": "Use HyDE query expansion"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "graph_search",
            "description": (
                "Graph-RAG search over the frozen Release 18 corpus (TS 24.501, 23.502, 33.501, 23.501, 23.003, "
                "24.008, 38.331). Finds the most relevant clauses, then follows the specifications' own "
                "cross-references (normative, definition, procedural) to the clauses they depend on, also in "
                "other specs. Returns evidence clauses with clause labels such as '24.501 #5.4.1.3', the reference "
                "chains that were followed, and boundary notices when a reference leaves the indexed corpus. "
                "Prefer this for 5G NAS / security / procedure / identifier questions whose answer spans several "
                "specifications."),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language question or search query"},
                    "max_hops": {"type": "integer", "default": 2, "description": "Reference hops to follow (0-3)"},
                    "specs": {"type": "array", "items": {"type": "string"},
                              "description": "Restrict seed search to these specs, e.g. ['24.501']"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_table",
            "description": "Structured lookup of IE definitions, cause values, and tabular data from 3GPP specs. Use for: specific IE lookups, cause value meanings (e.g. 'what is cause value 23'), mandatory/optional IE queries, or 'list all' aggregation queries. Returns structured rows, not text chunks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "search_query": {"type": "string", "description": "What to look up in natural language"},
                    "spec_id": {"type": "string", "description": "Filter to specific spec"},
                    "ie_name": {"type": "string", "description": "Specific IE name to look up"},
                    "message_name": {"type": "string", "description": "Message name for IE lookups, e.g. 'INITIAL CONTEXT SETUP REQUEST'"},
                    "cause_value": {"type": "integer", "description": "Specific cause value number to look up"},
                    "cause_group": {"type": "string", "description": "Cause group, e.g. 'radioNetwork', 'transport', 'nas', 'protocol', 'misc'"},
                    "presence": {"type": "string", "enum": ["M", "O", "C"], "description": "Filter IEs by presence: M=Mandatory, O=Optional, C=Conditional"},
                    "return_format": {
                        "type": "string",
                        "enum": ["filtered", "full"],
                        "description": "'full' returns entire table, 'filtered' returns only matching rows"
                    }
                },
                "required": ["search_query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_asn1",
            "description": "Query ASN.1 message and IE structure definitions from 3GPP specs. Returns field names, types, and optionality. Use for message structure questions like 'what fields does RRCSetup have'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message_name": {"type": "string", "description": "ASN.1 type/message name, e.g. 'InitialContextSetupRequest', 'RRCSetup'"},
                    "ie_name": {"type": "string", "description": "Specific IE/field name to look up"},
                    "spec_id": {"type": "string", "description": "Filter to specific spec"}
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_procedure",
            "description": "Retrieve end-to-end procedure/callflow descriptions, potentially spanning multiple 3GPP specs. Use for callflow questions like 'PDU session establishment procedure' or 'handover procedure'. Returns ordered steps with spec references.",
            "parameters": {
                "type": "object",
                "properties": {
                    "procedure_name": {"type": "string", "description": "Procedure name, e.g. 'PDU Session Establishment', 'Handover', 'Registration'"},
                    "spec_id": {"type": "string", "description": "Limit to a specific spec"},
                    "protocol": {"type": "string", "description": "Limit to a specific protocol area"}
                },
                "required": ["procedure_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_spec_diff",
            "description": "Compare 3GPP spec versions or retrieve change history with reasons. Use for questions about what changed between versions or releases.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What change to look for"},
                    "spec_id": {"type": "string", "description": "Spec to query, e.g. '38.331'"},
                    "section": {"type": "string", "description": "Specific section to compare"}
                },
                "required": ["query"]
            }
        }
    },
]
