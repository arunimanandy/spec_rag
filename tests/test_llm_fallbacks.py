"""Graceful degradation when the language model is limited or unavailable (no network)."""
from graphrag.app import ChatApp
from graphrag.grounding import Grounder, format_evidence, is_too_large
from graphrag.llm import friendly_reason

from tests.test_graph_pipeline import store  # noqa: F401

GROQ_413 = ("Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-120b` in "
            "organization `org_01m9mkjz08e98s66qm4mmqjwsy` service tier `on_demand` on tokens per minute (TPM): "
            "Limit 8000, Requested 10541, please reduce your message size and try again.'}}")


class Usage:
    total = 0


class TooLargeOnceLLM:
    """Rejects the first (big) request like Groq's free tier, accepts the smaller retry."""
    model = "fake"
    max_prompt_tokens = 4500
    usage = Usage()

    def __init__(self):
        self.sizes = []

    def chat(self, system, user, json_mode=False, temperature=0.0):
        self.sizes.append(len(user))
        if len(self.sizes) == 1:
            raise Exception(GROQ_413)
        return "The network initiates the primary authentication procedure [24.501 #5.4.1]."

    def chat_json(self, system, user):
        raise Exception(GROQ_413)          # judge also rate-limited -> lexical fallback


class AlwaysDownLLM(TooLargeOnceLLM):
    def chat(self, system, user, json_mode=False, temperature=0.0):
        raise Exception(GROQ_413)


def _qa(store, llm):
    from graphrag.qa import GraphRAGQA
    from graphrag.retriever import GraphRAGRetriever
    _, g, chunks = store
    qa = GraphRAGQA(GraphRAGRetriever(g, chunks, use_dense=False, use_reranker=False), use_llm=False)
    qa.llm = llm
    qa.grounder = Grounder(llm, "llm")
    return qa


def test_friendly_reason_hides_internals():
    r = friendly_reason(Exception(GROQ_413))
    assert "larger than this model's limit" in r
    assert "org_" not in r and "on_demand" not in r
    assert "rejected" in friendly_reason(Exception("Error code: 401 - Incorrect API key provided"))
    assert is_too_large(Exception(GROQ_413))


def test_evidence_budget_shrinks(store):  # noqa: F811
    from graphrag.retriever import GraphRAGRetriever
    _, g, chunks = store
    ev = GraphRAGRetriever(g, chunks, use_dense=False, use_reranker=False).retrieve(
        "primary authentication procedure", max_hops=2, seed_k=3)
    assert len(format_evidence(ev, budget_chars=2500)) <= len(format_evidence(ev)) + 1


def test_retry_with_smaller_evidence_and_lexical_judge(store):  # noqa: F811
    llm = TooLargeOnceLLM()
    res = _qa(store, llm).answer("network initiate primary authentication key agreement procedure",
                                 max_hops=1, seed_k=2)
    assert len(llm.sizes) == 2 and llm.sizes[1] <= llm.sizes[0]       # retried smaller
    assert res["answer"] and "primary authentication" in res["answer"]
    assert any("LLM judge unavailable" in c["reason"] for c in res["claims"])


def test_model_down_returns_evidence_not_error(store):  # noqa: F811
    res = _qa(store, AlwaysDownLLM()).answer("primary authentication procedure", max_hops=1, seed_k=2)
    assert res["answer"] is None and "larger than this model's limit" in res["llm_unavailable"]
    reply = ChatApp.retrieval_only_reply(res)
    assert reply.startswith("I couldn't write a full answer")
    assert "TS 24.501 §5.4.1" in reply
    assert "org_" not in reply and "413" not in reply
