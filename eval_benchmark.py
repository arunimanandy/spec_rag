"""
Evaluation Benchmark for the 3GPP Expert System.
Tests all query types against expected answers.
Run: python eval_benchmark.py
"""
import json
import time
from StructuredSpecDB import StructuredSpecDB
from ASN1Parser import ASN1Store

# Test queries organized by query type
BENCHMARK_QUERIES = [
    # ── Cause Value Lookups ─────────────────────────────────────────────
    {
        "id": "CV-1",
        "type": "cause_value",
        "query": "What is cause value 23 in ngap radioNetwork?",
        "tool": "lookup_table",
        "tool_args": {"search_query": "radioNetwork cause", "cause_group": "radioNetwork", "cause_value": 23},
        "expected_contains": "Invalid QoS combination",
    },
    {
        "id": "CV-2",
        "type": "cause_value",
        "query": "What is cause value 0 in ngap radioNetwork?",
        "tool": "lookup_table",
        "tool_args": {"search_query": "radioNetwork cause", "cause_group": "radioNetwork", "cause_value": 0},
        "expected_contains": "Unspecified",
    },
    {
        "id": "CV-3",
        "type": "cause_value_list",
        "query": "List all NGAP radioNetwork cause values",
        "tool": "lookup_table",
        "tool_args": {"search_query": "radioNetwork cause", "cause_group": "radioNetwork"},
        "expected_min_results": 20,
    },

    # ── IE Definition Lookups ───────────────────────────────────────────
    {
        "id": "IE-1",
        "type": "ie_lookup",
        "query": "What are the mandatory IEs in INITIAL CONTEXT SETUP REQUEST?",
        "tool": "lookup_table",
        "tool_args": {"search_query": "Initial Context Setup", "message_name": "INITIAL CONTEXT SETUP REQUEST", "presence": "M"},
        "expected_min_results": 3,
        "expected_contains": "AMF UE NGAP ID",
    },
    {
        "id": "IE-2",
        "type": "ie_lookup",
        "query": "What IEs are in the INITIAL UE MESSAGE?",
        "tool": "lookup_table",
        "tool_args": {"search_query": "Initial UE Message", "message_name": "INITIAL UE MESSAGE"},
        "expected_min_results": 3,
    },

    # ── ASN.1 Lookups ───────────────────────────────────────────────────
    {
        "id": "ASN-1",
        "type": "asn1_lookup",
        "query": "What is the ASN.1 definition of InitialContextSetupRequest?",
        "tool": "lookup_asn1",
        "tool_args": {"message_name": "InitialContextSetupRequest"},
        "expected_min_results": 1,
    },

    # ── Spec Text Search ────────────────────────────────────────────────
    {
        "id": "SEARCH-1",
        "type": "spec_search",
        "query": "How does DRX work in NR?",
        "tool": "search_specs",
        "tool_args": {"query": "DRX discontinuous reception NR", "protocol": "ran", "top_k": 5},
        "expected_min_results": 1,
    },
    {
        "id": "SEARCH-2",
        "type": "spec_search",
        "query": "NGAP Initial Context Setup procedure",
        "tool": "search_specs",
        "tool_args": {"query": "Initial Context Setup procedure", "protocol": "ngap", "top_k": 5},
        "expected_min_results": 1,
    },
]


def run_benchmark(structured_db_path: str = "baseline/structured.db"):
    """Run all benchmark queries and report results."""
    db = StructuredSpecDB(db_path=structured_db_path)
    asn1 = ASN1Store(db_path=structured_db_path)

    results = []
    passed = 0
    failed = 0

    print(f"{'='*70}")
    print(f"3GPP Expert System — Evaluation Benchmark")
    print(f"{'='*70}\n")

    for test in BENCHMARK_QUERIES:
        test_id = test["id"]
        start = time.time()
        success = False
        details = ""

        try:
            tool = test["tool"]
            args = test["tool_args"]

            if tool == "lookup_table":
                result = db.query_table(**args)
                tool_results = result.get("results", [])
            elif tool == "lookup_asn1":
                tool_results = asn1.lookup(**args)
            else:
                # search_specs can't be tested without HybridRetriever initialized
                tool_results = None
                details = "SKIP (requires vector DB)"
                results.append({"id": test_id, "status": "skip", "details": details})
                print(f"  [{test_id}] SKIP — {test['query'][:60]} — {details}")
                continue

            # Check expected_contains
            if "expected_contains" in test and tool_results:
                full_text = json.dumps(tool_results)
                if test["expected_contains"].lower() in full_text.lower():
                    success = True
                    details = f"Found '{test['expected_contains']}'"
                else:
                    details = f"Missing '{test['expected_contains']}' in {len(tool_results)} results"

            # Check expected_min_results
            elif "expected_min_results" in test:
                count = len(tool_results) if tool_results else 0
                if count >= test["expected_min_results"]:
                    success = True
                    details = f"{count} results (min: {test['expected_min_results']})"
                else:
                    details = f"Only {count} results (expected min: {test['expected_min_results']})"

        except Exception as e:
            details = f"ERROR: {e}"

        elapsed = (time.time() - start) * 1000
        status = "PASS" if success else "FAIL"
        if success:
            passed += 1
        else:
            failed += 1

        results.append({"id": test_id, "status": status, "details": details, "time_ms": elapsed})
        icon = "✓" if success else "✗"
        print(f"  {icon} [{test_id}] {status} — {test['query'][:50]} — {details} ({elapsed:.0f}ms)")

    print(f"\n{'='*70}")
    print(f"Results: {passed} passed, {failed} failed, {len(results)} total")
    print(f"{'='*70}")

    db.close()
    asn1.close()
    return results


if __name__ == "__main__":
    run_benchmark()
