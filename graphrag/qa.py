"""
End-to-end Graph-RAG question answering (slide 12, online path).

    question -> [HyDE rewrite] -> seed retrieval -> graph traversal
             -> clause-cited answer -> grounding check -> repair / abstain
             -> answer + evidence chains + boundary notices

``mode="vector"`` runs the identical pipeline with traversal switched off
(max_hops = 0): the vector-only RAG baseline for the evaluation.

CLI:  python -m graphrag.qa "How is the UE authenticated during 5GS initial registration?"
      python -m graphrag.qa --mode vector --no-llm "..."      (retrieval only)
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

from graphrag import config
from graphrag.grounding import Grounder, GroundedAnswer
from graphrag.retriever import GraphRAGRetriever, Evidence

HYDE_SYSTEM = ("Write a short passage (3-5 sentences) in the style of a 3GPP Release 18 technical "
               "specification clause that would answer the question. Use 3GPP terminology. No preamble.")


class GraphRAGQA:
    def __init__(self, retriever: GraphRAGRetriever | None = None, use_llm: bool = True,
                 grounding_mode: str | None = None):
        self.retriever = retriever or GraphRAGRetriever()
        self.llm = None
        if use_llm:
            try:
                from graphrag.llm import LLM
                self.llm = LLM()
            except Exception as e:
                print(f"[graphrag] LLM unavailable ({e}); retrieval-only mode.")
        self.grounder = Grounder(self.llm, grounding_mode)

    def retrieve(self, question: str, mode: str = "graph", hyde: bool = False, **kw) -> Evidence:
        query = question
        if hyde and self.llm is not None:
            query = f"{question}\n{self.llm.chat(HYDE_SYSTEM, question, temperature=0.2)}"
        hops = 0 if mode == "vector" else kw.pop("max_hops", None)
        return self.retriever.retrieve(query, max_hops=hops, **kw)

    def answer(self, question: str, mode: str = "graph", hyde: bool = False,
               repair: bool = True, **kw) -> dict:
        for kind, *payload in self.answer_steps(question, mode, hyde, repair, **kw):
            if kind == "result":
                return payload[0]
        raise RuntimeError("pipeline ended without a result")

    def answer_steps(self, question: str, mode: str = "graph", hyde: bool = False,
                     repair: bool = True, stop=None, **kw):
        """Same pipeline as answer(), reported step by step for a live UI.
        Yields ("start", key, text) before a step, ("done", key, text) after it,
        and finally ("result", dict). ``stop()`` returning True ends the pipeline at the next
        step boundary (no further LLM calls); no result is yielded then."""
        halt = stop or (lambda: False)
        t0 = time.time()
        tokens0 = self.llm.usage.total if self.llm else 0
        query = question
        if halt():
            return
        if hyde and self.llm is not None:
            yield "start", "hyde", "Rewriting your question in specification language (HyDE)"
            try:
                query = f"{question}\n{self.llm.chat(HYDE_SYSTEM, question, temperature=0.2)}"
                yield "done", "hyde", "Rewrote the question in specification language"
            except Exception:
                yield "done", "hyde", "Searching with your question as written"

        hops = 0 if mode == "vector" else kw.pop("max_hops", None)
        if halt():
            return
        yield "start", "search", ("Searching 7 Release 18 specifications and following cross-references"
                                  if mode == "graph" else "Searching 7 Release 18 specifications")
        ev = self.retriever.retrieve(query, max_hops=hops, **kw)
        seeds = [i for i in ev.items if i.role == "seed"]
        hopped = [i for i in ev.items if i.role == "expanded"]
        specs = sorted({i.spec for i in seeds})
        yield "done", "search", (f"Found {len(seeds)} matching clauses in "
                                 + ", ".join(f"TS {s}" for s in specs[:4]) + ("…" if len(specs) > 4 else ""))
        if mode == "graph":
            cross = len({i.spec for i in hopped} - set(specs))
            text = f"Followed references to {len(hopped)} more clauses"
            if cross:
                text += f" in {cross} other spec{'s' if cross != 1 else ''}"
            if ev.boundaries:
                text += f" · {len(ev.boundaries)} lead outside the corpus"
            yield "done", "graph", text

        result = {"question": question, "mode": mode, "evidence": ev.to_dict(),
                  "chains": ev.chains, "boundary_notices": [b.text() for b in ev.boundaries]}
        if self.llm is None:
            result.update(answer=None, grounded=None)
            result["latency_s"] = round(time.time() - t0, 3)
            yield ("result", result)
            return

        if halt():
            return
        yield "start", "write", f"Writing the answer with `{self.llm.model}`"
        shrunk = []
        try:
            draft = self.grounder.generate_fitting(question, ev, on_shrink=lambda: shrunk.append(1))
        except Exception as e:
            # No generated text rather than a guess: hand back the evidence itself.
            from graphrag.llm import friendly_reason
            reason = friendly_reason(e)
            yield "done", "write", f"Couldn't use the language model – {reason}; showing the clauses found"
            result.update(answer=None, grounded=None, llm_unavailable=reason, llm_error_raw=str(e)[:500],
                          latency_s=round(time.time() - t0, 3))
            yield ("result", result)
            return
        if shrunk:
            yield "done", "fit", "Trimmed the evidence to fit the model's request limit"
        yield "done", "write", "Drafted the answer with clause citations"
        if halt():
            return
        yield "start", "check", "Checking every claim against the clause it cites"
        claims = self.grounder.check(draft, ev)
        unsupported = [c.sentence for c in claims if not c.supported and not c.meta]

        # Repair: one re-retrieval round on the unsupported claims, then regenerate.
        if halt():
            return
        if repair and unsupported and mode == "graph":
            yield "start", "repair", (f"{len(unsupported)} claim{'s' if len(unsupported) != 1 else ''} "
                                      f"not supported yet – looking for more evidence")
            extra = self.retriever.retrieve(" ".join(unsupported)[:1000], max_hops=1, seed_k=4)
            have = set(ev.node_ids())
            new_items = [i for i in extra.items if i.node_id not in have]
            if new_items:
                ev.items.extend(new_items)
                ev.boundaries.extend(b for b in extra.boundaries if b not in ev.boundaries)
                ev.chains.extend(extra.chains)
                yield "start", "repair", f"Found {len(new_items)} more clauses – rewriting and re-checking"
                try:
                    new_draft = self.grounder.generate_fitting(question, ev)
                    draft, claims = new_draft, self.grounder.check(new_draft, ev)
                    result["repair_round"] = True
                except Exception:
                    pass   # keep the first, already-checked draft (e.g. rate limit on the second call)
            yield "done", "repair", (f"Added {len(new_items)} clauses for unsupported claims" if new_items
                                     else "No further evidence found for unsupported claims")

        ga: GroundedAnswer = self.grounder.finalize(draft, claims, ev, question)
        facts = [c for c in ga.claims if not c.meta]
        yield "done", "check", (f"{sum(c.supported for c in facts)} of {len(facts)} claims supported by their "
                                f"cited clauses" + (f" · {len(ga.removed)} removed" if ga.removed else "")
                                if facts else "Checked the answer")
        result.update(
            answer=ga.answer, draft=ga.draft, abstained=ga.abstained, removed=ga.removed,
            grounding_accuracy=ga.grounding_accuracy, cited=ga.cited_labels(),
            claims=[asdict(c) for c in ga.claims], evidence=ev.to_dict(), chains=ev.chains,
            boundary_notices=[b.text() for b in ev.boundaries],
            versions={i.spec: i.version for i in ev.items},
            llm_tokens=(self.llm.usage.total - tokens0) if self.llm else 0,
            latency_s=round(time.time() - t0, 3))
        yield ("result", result)


def _print(res: dict) -> None:
    ev = res["evidence"]
    print(f"\n=== {res['mode'].upper()} | {ev['stats']}")
    print("\nEvidence:")
    for it in ev["items"]:
        tag = "seed" if it["role"] == "seed" else f"hop{it['hop']} via {it['path'][-1][1]}"
        print(f"  [{it['label']}] {it['title'][:70]}  ({tag}, score {it['score']})")
    if res["chains"]:
        print("\nChains:")
        for c in res["chains"]:
            print("  " + c)
    if res["boundary_notices"]:
        print("\nBoundary notices:")
        for b in res["boundary_notices"][:6]:
            print("  - " + b)
    if res.get("answer"):
        print("\nAnswer:\n" + res["answer"])
        print(f"\n(grounding accuracy of draft: {res.get('grounding_accuracy')}, "
              f"removed {len(res.get('removed', []))} sentence(s), tokens {res.get('llm_tokens')})")


def main():
    ap = argparse.ArgumentParser(description="Graph-RAG QA over the frozen 3GPP Rel-18 corpus")
    ap.add_argument("question")
    ap.add_argument("--mode", choices=["graph", "vector"], default="graph")
    ap.add_argument("--hops", type=int, default=None)
    ap.add_argument("--hyde", action="store_true")
    ap.add_argument("--no-llm", action="store_true", help="retrieval only")
    ap.add_argument("--no-dense", action="store_true", help="BM25 seeds only")
    ap.add_argument("--grounding", choices=["llm", "lexical", "off"], default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    qa = GraphRAGQA(GraphRAGRetriever(use_dense=not a.no_dense), use_llm=not a.no_llm,
                    grounding_mode=a.grounding)
    kw = {"max_hops": a.hops} if a.hops is not None else {}
    res = qa.answer(a.question, mode=a.mode, hyde=a.hyde, **kw)
    print(json.dumps(res, indent=2, ensure_ascii=False) if a.json else "", end="")
    if not a.json:
        _print(res)


if __name__ == "__main__":
    main()
