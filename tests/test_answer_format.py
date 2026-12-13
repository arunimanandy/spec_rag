"""Answer formatting and step-by-step pipeline, using a fake LLM (no network)."""
from graphrag.grounding import remove_sentences
from graphrag.app import format_answer, progress_md

from tests.test_graph_pipeline import store  # noqa: F401  (synthetic corpus fixture)


def test_remove_sentences_keeps_bullets():
    draft = ("The network authenticates the UE [24.501 #5.4.1].\n\n"
             "- First fact here [24.501 #5.4.1].\n"
             "- Unsupported claim about pizza [33.501 #6.1.3].\n"
             "- Third fact [33.501 #A.6].")
    out = remove_sentences(draft, ["Unsupported claim about pizza [33.501 #6.1.3]."])
    assert out.splitlines() == ["The network authenticates the UE [24.501 #5.4.1].", "",
                                "- First fact here [24.501 #5.4.1].", "- Third fact [33.501 #A.6]."]


def test_format_answer_numbers_and_sources():
    items = [{"label": "24.501 #5.4.1", "title": "Primary authentication"},
             {"label": "33.501 #A.6", "title": "KSEAF derivation function"}]
    ans = ("The UE is authenticated [24.501 #5.4.1].\n"
           "- KSEAF is derived [33.501 #A.6][24.501 #5.4.1].\n"
           "See [the spec](https://example.com/x) for more.\n\n"
           "**Outside the indexed corpus**\n- TS 29.503 (cited by 24.501 #5.4.1)")
    out = format_answer(ans, items)
    assert "The UE is authenticated<sup>1</sup>." in out
    assert "KSEAF is derived<sup>2</sup><sup>1</sup>." in out
    assert "https://" not in out and "See the spec for more." in out
    assert "(via source 1)" in out
    assert out.rstrip().endswith("2. TS 33.501 §A.6 – KSEAF derivation function")
    assert "1. TS 24.501 §5.4.1 – Primary authentication" in out


def test_progress_md():
    md = progress_md(["Found 8 matching clauses"], "Writing the answer", 3.2, 1)
    assert md.startswith("✓ Found 8 matching clauses") and "**Writing the answer…** · 3s" in md


class FakeLLM:
    model = "fake-model"

    class usage:
        total = 0

    def chat(self, system, user, json_mode=False, temperature=0.0):
        return ("The network initiates the primary authentication and key agreement procedure [24.501 #5.4.1].\n\n"
                "- The AUSF derives KSEAF using the serving network name [33.501 #A.6].\n"
                "- The AMF orders pizza for the UE [33.501 #6.1.3].")

    def chat_json(self, system, user):
        return {}


def test_answer_steps_reports_progress(store):  # noqa: F811
    from graphrag.qa import GraphRAGQA
    from graphrag.grounding import Grounder
    from graphrag.retriever import GraphRAGRetriever
    _, g, chunks = store
    qa = GraphRAGQA(GraphRAGRetriever(g, chunks, use_dense=False, use_reranker=False), use_llm=False)
    qa.llm = FakeLLM()
    qa.grounder = Grounder(qa.llm, "lexical")
    events = list(qa.answer_steps("network initiate primary authentication key agreement procedure",
                                  max_hops=2, seed_k=1))
    keys = [(e[0], e[1]) for e in events if e[0] != "result"]
    assert keys[:4] == [("start", "search"), ("done", "search"), ("done", "graph"), ("start", "write")]
    assert ("done", "check") in keys
    res = events[-1][1]
    assert events[-1][0] == "result" and "pizza" not in res["answer"]
    assert res["answer"].count("\n- ") >= 1          # bullets survived the removal


def test_stop_ends_pipeline_without_result(store):  # noqa: F811
    from graphrag.qa import GraphRAGQA
    from graphrag.grounding import Grounder
    from graphrag.retriever import GraphRAGRetriever
    _, g, chunks = store
    qa = GraphRAGQA(GraphRAGRetriever(g, chunks, use_dense=False, use_reranker=False), use_llm=False)
    qa.llm = FakeLLM()
    qa.grounder = Grounder(qa.llm, "lexical")
    calls = {"n": 0}

    def stop():                       # stop after the search step has started
        calls["n"] += 1
        return calls["n"] > 2
    events = list(qa.answer_steps("primary authentication procedure", max_hops=1, seed_k=1, stop=stop))
    kinds = [e[0] for e in events]
    assert "result" not in kinds and ("start", "write") not in [(e[0], e[1]) for e in events]
