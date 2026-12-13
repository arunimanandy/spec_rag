"""Graph building, chunking, traversal and grounding on a tiny synthetic corpus
(no PDFs, no dense model, no API key needed)."""
import pytest

from graphrag.pdf_parser import Clause, ParsedSpec, RefEntry, TableBlock
from graphrag.graph_builder import GraphBuilder, ClauseGraph
from graphrag.chunker import ClauseChunker, save_chunks, load_chunks
from graphrag.retriever import GraphRAGRetriever
from graphrag.grounding import Grounder, split_sentences, labels_in
from graphrag.evaluation import metrics as M


def C(spec, cid, title, level, parent, text, tables=None, kind="clause"):
    return Clause(spec, "18.0.0", cid, title, level, parent, kind, 1, 1, text.split("\n"), tables or [])


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    nas = ParsedSpec("24.501", "18.14.0", "18", "NAS", "x.pdf", [
        C("24.501", "2", "References", 1, None, "[24] 3GPP TS 33.501: \"Security\"."),
        C("24.501", "5", "Procedures", 1, None, ""),
        C("24.501", "5.4", "Common procedures", 2, "5", ""),
        C("24.501", "5.4.1", "Primary authentication", 3, "5.4",
          "The network shall initiate the primary authentication and key agreement procedure as specified in "
          "clause 6.1.3 of 3GPP TS 33.501 [24]. The UE shall send the RES* as described in clause 5.4.2."),
        C("24.501", "5.4.2", "Authentication response", 3, "5.4",
          "The UE shall compute RES* and send an AUTHENTICATION RESPONSE message. See clauses 5.4.1 to 5.4.3."),
        C("24.501", "5.4.3", "Authentication failure", 3, "5.4",
          "The UE shall handle authentication failure. The MAC is verified as specified in [24]."),
        C("24.501", "9.11.3.4", "5GS mobile identity", 3, None,
          "The SUCI is coded as shown in Table 9.11.3.4.1 and the NAI is defined in TS 29.503 [77].",
          tables=[TableBlock("9.11.3.4.1", "Table 9.11.3.4.1: SUCI", ["Octet | Field", "1 | type", "2 | SUPI format"], 1)]),
    ], {"24": RefEntry("24", "3GPP TS 33.501", "TS", "33.501", "Security"),
        "77": RefEntry("77", "3GPP TS 29.503", "TS", "29.503", "Nudm services")})
    sec = ParsedSpec("33.501", "18.9.0", "18", "SEC", "y.pdf", [
        C("33.501", "6", "Security procedures", 1, None, ""),
        C("33.501", "6.1", "Primary authentication", 2, "6", ""),
        C("33.501", "6.1.3", "Authentication procedures", 3, "6.1",
          "5G AKA enhances EPS AKA by providing the home network with proof of successful authentication of the UE. "
          "The AUSF shall derive KSEAF as defined in clause A.6. The UDM is described in TS 29.503 [7]."),
        C("33.501", "A", "Key derivation functions", 1, None, "", kind="annex"),
        C("33.501", "A.6", "KSEAF derivation function", 2, "A",
          "When deriving a KSEAF from KAUSF, the serving network name is used as input parameter."),
    ], {"7": RefEntry("7", "3GPP TS 29.503", "TS", "29.503", "Nudm services")})

    db = str(tmp_path_factory.mktemp("g") / "graph.db")
    gb = GraphBuilder([nas, sec])
    gb.build()
    gb.save(db)
    graph = ClauseGraph(db)
    chunks = ClauseChunker(graph, size=400, overlap=50, table_max=200).chunk_all()
    save_chunks(chunks, db)
    return gb, graph, load_chunks(db)


def edges(graph, src):
    return {(d, e["type"], e["resolution"]) for _, d, e in graph.G.out_edges(src, data=True) if e["type"] != "CONTAINS"}


def test_cross_spec_clause_edge(store):
    _, g, _ = store
    assert ("33.501:6.1.3", "PROCEDURAL", "exact") in edges(g, "24.501:5.4.1") or \
           ("33.501:6.1.3", "NORMATIVE", "exact") in edges(g, "24.501:5.4.1")


def test_intra_and_range(store):
    _, g, _ = store
    e = edges(g, "24.501:5.4.2")
    targets = {d for d, _, _ in e}
    assert {"24.501:5.4.1", "24.501:5.4.3"} <= targets          # range 5.4.1 to 5.4.3, self skipped


def test_bracket_only_spec_level(store):
    _, g, _ = store
    assert any(d == "33.501:" and r == "spec_level" for d, _, r in edges(g, "24.501:5.4.3"))


def test_table_node_and_boundary(store):
    _, g, _ = store
    e = edges(g, "24.501:9.11.3.4")
    assert any(d == "24.501:Table 9.11.3.4.1" and r == "table" for d, _, r in e)
    assert any(d == "BOUNDARY:29.503" and r == "boundary" for d, _, r in e)
    assert g.node("BOUNDARY:29.503")["kind"] == "boundary"


def test_annex_definition_edge(store):
    _, g, _ = store
    assert ("33.501:A.6", "DEFINITION", "exact") in edges(g, "33.501:6.1.3")


def test_references_clause_is_not_a_source(store):
    _, g, _ = store
    assert edges(g, "24.501:2") == set()


def test_metrics(store):
    gb, _, _ = store
    o = gb.stats["overall"]
    assert o["resolution_rate"] == 1.0 and o["dangling_rate"] > 0


def test_chunks_have_prefix_and_node(store):
    _, _, chunks = store
    c = next(c for c in chunks if c.node_id == "24.501:5.4.1")
    assert c.prefix.startswith("TS 24.501 v18.14.0 | ") and "5.4.1 Primary authentication" in c.prefix
    t = [c for c in chunks if c.node_id == "24.501:Table 9.11.3.4.1"]
    assert t and all(x.text.splitlines()[1].startswith("Octet") for x in t)      # header repeated


def test_traversal_reaches_cited_clause(store):
    _, g, chunks = store
    r = GraphRAGRetriever(g, chunks, use_dense=False, use_reranker=False)
    ev = r.retrieve("network initiate primary authentication key agreement procedure UE", max_hops=2, seed_k=1)
    ids = ev.node_ids()
    assert ids[0] == "24.501:5.4.1"
    assert "33.501:6.1.3" in ids                                   # hop 1, cross-spec
    hop = next(i for i in ev.items if i.node_id == "33.501:6.1.3")
    assert hop.role == "expanded" and hop.path[0][0] == "24.501:5.4.1"
    assert any("24.501 #5.4.1" in c and "33.501 #6.1.3" in c for c in ev.chains)


def test_vector_mode_has_no_hops(store):
    _, g, chunks = store
    r = GraphRAGRetriever(g, chunks, use_dense=False, use_reranker=False)
    ev = r.retrieve("primary authentication procedure", max_hops=0, seed_k=2)
    assert all(i.role == "seed" for i in ev.items) and ev.chains == []


def test_boundary_notice(store):
    _, g, chunks = store
    r = GraphRAGRetriever(g, chunks, use_dense=False, use_reranker=False)
    ev = r.retrieve("SUCI coding 5GS mobile identity NAI", max_hops=1, seed_k=1)
    assert any(b.doc == "29.503" for b in ev.boundaries)
    assert "outside the indexed corpus" in ev.boundaries[0].text()


def test_lexical_grounding_and_abstain(store):
    _, g, chunks = store
    r = GraphRAGRetriever(g, chunks, use_dense=False, use_reranker=False)
    ev = r.retrieve("network initiate primary authentication key agreement procedure", max_hops=1, seed_k=1)
    gr = Grounder(llm=None, mode="lexical")
    draft = ("The network initiates the primary authentication and key agreement procedure [24.501 #5.4.1]. "
             "The AMF selects a pizza topping [33.501 #6.1.3]. The sky is blue.")
    claims = gr.check(draft, ev)
    assert [c.supported for c in claims] == [True, False, False]
    ga = gr.finalize(draft, claims, ev, "q")
    assert not ga.abstained and "pizza" not in ga.answer and ga.grounding_accuracy == pytest.approx(1 / 3, abs=1e-3)
    ga2 = gr.finalize("The sky is blue.", gr.check("The sky is blue.", ev), ev, "q")
    assert ga2.abstained


def test_sentence_and_label_parsing():
    s = split_sentences("First claim [24.501 #5.4.1]. Second [33.501 #A.6][23.003 #2.2B].")
    assert len(s) == 2 and labels_in(s[1]) == ["33.501 #A.6", "23.003 #2.2B"]


def test_metric_helpers():
    assert M.node_match("33.501:6.1.3.2", "33.501:6.1.3")
    assert not M.node_match("33.501:6.1.3.2", "33.501:6.1.3", lenient=False)
    assert M.recall_at_k(["a:1", "b:2"], ["b:2", "c:3"], 2) == 0.5
    items = [{"path": [["24.501:5.4.1", "SEED"], ["33.501:6.1.3.2", "NORMATIVE"]]}]
    assert M.path_scores(items, [["24.501:5.4.1", "33.501:6.1.3"]])["path_recall"] == 1.0
