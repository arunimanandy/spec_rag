"""
Evidence grounding (slide 17; Feng et al., ACL 2024 for verification + abstention).

Cite     every answer sentence carries the clause labels it relies on,
         e.g. "... run as 5G AKA or EAP-AKA' [33.501 #6.1.3]."
Verify   each (sentence, cited clauses) pair is checked for support:
           mode "llm"     - one batched LLM-judge call
           mode "lexical" - content-word overlap with the cited clause text
                            (no API needed; used in tests and as fallback)
Repair   unsupported sentences are removed (the QA layer may re-retrieve once)
Abstain  if nothing supported remains, say what is missing instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from graphrag import config
from graphrag.retriever import Evidence
from graphrag.vector_index import tokenize

CITE_RE = re.compile(r"\[([0-9]{2}\.[0-9]{3})\s*#\s*([^\]\s,;]+)\]")
# Split after . ! ? (optionally followed by closing ** / _ / quotes) before a capital or "(".
# A "[" is NOT a sentence start: "…text. [24.501 #5.4.1]" keeps the citation with its sentence.
SENT_RE = re.compile(r"(?<=[.!?])(?:\*\*|__|[*_\"')\]])*\s+(?=[*_]*[A-Z(\"'])")
LIST_MARKER = re.compile(r"^\s*(?:[-*•+]|\d+[.)])\s+")
CITE_ONLY = re.compile(r"^(?:\s*\[[^\]]*#[^\]]*\]\s*)+[.,;:]?\s*$")
TABLE_SEP = re.compile(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?$")
META_RE = re.compile(r"^(?:boundary notice|note|the (?:provided|retrieved|available) (?:evidence|context)|"
                     r"the indexed corpus|this (?:part|aspect) is not)", re.I)

ANSWER_SYSTEM = """You answer questions about 3GPP Release 18 specifications using ONLY the numbered evidence clauses provided.

Rules:
1. End EVERY sentence with the label(s) of the clause(s) that support it, exactly as written in the evidence header, e.g. [24.501 #5.5.1.2.4] or [33.501 #6.1.3][23.003 #2.2B].
2. Do not use knowledge that is not in the evidence. Never cite a clause that is not in the evidence list.
3. If the evidence does not cover part of the question, say plainly which part is not covered instead of guessing.
4. If a needed detail is delegated to a document listed under BOUNDARY NOTICES, say so in one short sentence (e.g. "The AUSF service operations are specified in TS 29.509, which is not indexed."). Do not fill it in from memory.
5. Be concise and technical. State the specification version basis only if asked.

Format (Markdown):
- Start with a direct answer in 1–2 sentences.
- Then give the details as 3–7 short bullet points, or as numbered steps when describing a procedure or sequence.
- One fact per bullet, at most two sentences each, each sentence ending with its clause label(s).
- Use **bold** only for key terms (message, IE, procedure or key names). No headings, no introduction, no closing summary.
- When the answer lists or compares several items with attributes (IEs and their presence/format, fields, cause values, keys and who derives them, timers, parameters, steps and the entity that performs them), use a Markdown table instead of bullets.
  Give the table a header row, keep cells short, and put the clause label(s) in a final "Source" column, e.g.
  | Key | Derived by | Input | Source |
  |---|---|---|---|
  | KAUSF | UDM/ARPF | CK, IK | [33.501 #A.2] |
  Every table row is checked against its Source like a sentence; a row without a Source is removed."""

VERIFY_SYSTEM = """You are a strict grounding verifier for 3GPP answers.
For each numbered claim you get the claim text and the text of the clauses it cites.
A claim is SUPPORTED only if the cited clause text states or directly implies it. Paraphrase is fine; added facts are not.
Return JSON: {"results": [{"id": <int>, "supported": true|false, "reason": "<short>"}]}"""


@dataclass
class ClaimCheck:
    sentence: str
    citations: list[str]
    supported: bool
    reason: str = ""
    meta: bool = False          # boundary / coverage statements are not factual claims


@dataclass
class GroundedAnswer:
    answer: str
    draft: str
    claims: list[ClaimCheck] = field(default_factory=list)
    abstained: bool = False
    removed: list[str] = field(default_factory=list)

    @property
    def grounding_accuracy(self) -> float | None:
        """Share of factual claims in the draft supported by their cited clauses."""
        facts = [c for c in self.claims if not c.meta]
        return round(sum(c.supported for c in facts) / len(facts), 4) if facts else None

    def cited_labels(self) -> list[str]:
        seen = []
        for c in self.claims:
            for l in c.citations:
                if l not in seen:
                    seen.append(l)
        return seen


def format_evidence(ev: Evidence, max_chars: int = 1800, budget_chars: int | None = None) -> str:
    """Evidence block for the prompt. With ``budget_chars`` the excerpts are shortened
    (never below ~350 chars) and, if still too long, the lowest-ranked clauses are dropped."""
    items = list(ev.items)
    per = max_chars
    if budget_chars:
        per = max(350, min(max_chars, budget_chars // max(len(items), 1) - 120))
        while items and len(items) * (per + 120) > budget_chars:
            items.pop()                              # items are ordered seeds-first by score
    blocks = []
    for i, it in enumerate(items, 1):
        how = "found by search" if it.role == "seed" else f"reached via {it.path[-1][1]} reference (hop {it.hop})"
        blocks.append(f"[{i}] {it.label} — {it.title} (TS {it.spec} v{it.version}; {how})\n{it.text[:per]}")
    out = "\n\n".join(blocks)
    if ev.boundaries:
        out += "\n\nBOUNDARY NOTICES (cited documents outside the indexed corpus):\n" + \
               "\n".join(f"- {b.text()}" for b in ev.boundaries[:5])
    return out


# Models write citations in many shapes: 【33.501 #6.12.2】 (gpt-oss), ［…］, 〔…〕, [TS 33.501 §6.12.2],
# [33.501, 6.12.2], [33.501 #6.12.2†L4-L9] … Normalise them all to the canonical [33.501 #6.12.2].
_BRACKETS = str.maketrans({"【": "[", "】": "]", "［": "[", "］": "]", "〔": "[", "〕": "]",
                           "⟦": "[", "⟧": "]", "〖": "[", "〗": "]"})
_LOOSE_CITE = re.compile(
    r"\[\s*(?:3GPP\s+)?(?:TS\s*)?(\d{2}\.\d{3})\s*(?:#|§|,|clause|cl\.)?\s*§?\s*"
    r"([A-Z]?\d*[A-Za-z]?(?:\.\d+[A-Za-z]?)*(?:[-/][\w.]+)?|[A-Z](?:\.\d+)*)\s*(?:†[^\]]*)?\]", re.I)


def normalize_citations(text: str) -> str:
    text = (text or "").translate(_BRACKETS)
    return _LOOSE_CITE.sub(lambda m: f"[{m.group(1)} #{m.group(2).rstrip('.')}]" if m.group(2) else m.group(0), text)


def is_too_large(e: Exception) -> bool:
    t = str(e).lower()
    return ("413" in t or "too large" in t or "context length" in t or "context_length" in t
            or "maximum context" in t or "reduce the length" in t or "tokens per minute" in t
            or "reduce your message size" in t)


def split_sentences(text: str) -> list[str]:
    """Sentences exactly as they appear in the text (so they can be removed cleanly):
    only a leading list marker is dropped; **bold** / _italic_ stay; citation-only
    fragments are glued back onto the sentence before them."""
    out: list[str] = []
    lines = text.split("\n")
    for n, para in enumerate(lines):
        if para.strip().startswith("|"):
            # Markdown table: each data row is one claim (checked against its Source cell);
            # header rows (followed by |---|) and separator rows are structure, not claims.
            nxt = lines[n + 1].strip() if n + 1 < len(lines) else ""
            if TABLE_SEP.match(para.strip()) or TABLE_SEP.match(nxt):
                continue
            out.append(para.strip())
            continue
        para = LIST_MARKER.sub("", para).strip()
        if not para:
            continue
        for s in (x.strip() for x in SENT_RE.split(para)):
            if not s:
                continue
            if out and CITE_ONLY.match(s):
                out[-1] = f"{out[-1]} {s}"
            else:
                out.append(s)
    return out


def labels_in(sentence: str) -> list[str]:
    return [f"{spec} #{cid}" for spec, cid in CITE_RE.findall(sentence)]


class Grounder:
    def __init__(self, llm=None, mode: str | None = None):
        self.mode = mode or config.get("GROUNDING_MODE")
        self.llm = llm
        if self.mode == "llm" and self.llm is None:
            self.mode = "lexical"
        self.threshold = config.get("LEXICAL_SUPPORT_THRESHOLD")

    # ── generation ──────────────────────────────────────────────────────────
    def prompt_budget_chars(self) -> int:
        """Evidence size that fits the model's request limit (≈4 chars per token, leaving
        room for instructions, question and the answer itself)."""
        tokens = getattr(self.llm, "max_prompt_tokens", None) or 24000
        return max(2500, (tokens - 1600) * 4)

    def generate(self, question: str, ev: Evidence, budget_chars: int | None = None) -> str:
        if self.llm is None:
            raise RuntimeError("Answer generation needs an LLM (OPENAI_API_KEY / settings.yml API_KEY)")
        budget = budget_chars or self.prompt_budget_chars()
        user = f"QUESTION: {question}\n\nEVIDENCE:\n{format_evidence(ev, budget_chars=budget)}"
        return normalize_citations(self.llm.chat(ANSWER_SYSTEM, user))

    def generate_fitting(self, question: str, ev: Evidence, on_shrink=None) -> str:
        """Generate; if the provider says the request is too large, shrink the evidence and retry."""
        budget = self.prompt_budget_chars()
        for attempt in range(3):
            try:
                return self.generate(question, ev, budget)
            except Exception as e:
                if not is_too_large(e) or attempt == 2:
                    raise
                budget = max(2500, budget // 2)
                if on_shrink:
                    on_shrink()
        raise RuntimeError("unreachable")

    # ── verification ────────────────────────────────────────────────────────
    def check(self, draft: str, ev: Evidence) -> list[ClaimCheck]:
        texts = {it.label: it.text for it in ev.items}
        # also allow citing a parent/child label variant the model produced
        claims: list[ClaimCheck] = []
        for s in split_sentences(draft):
            cites = labels_in(s)
            if META_RE.match(s) or (not cites and re.search(r"not (?:in|covered|included|specified in) the "
                                                           r"(?:indexed )?(?:corpus|evidence)|outside the "
                                                           r"(?:indexed )?corpus", s, re.I)):
                claims.append(ClaimCheck(s, cites, True, "coverage/boundary statement", meta=True))
                continue
            if not cites:
                claims.append(ClaimCheck(s, [], False, "no citation"))
                continue
            unknown = [c for c in cites if c not in texts]
            if len(unknown) == len(cites):
                claims.append(ClaimCheck(s, cites, False, "cites clause not in evidence"))
                continue
            claims.append(ClaimCheck(s, cites, True, "pending"))

        pending = [c for c in claims if c.reason == "pending"]
        if not pending or self.mode == "off":
            for c in pending:
                c.reason = "not verified"
            return claims
        if self.mode == "llm":
            self._verify_llm(pending, texts)
        else:
            self._verify_lexical(pending, texts)
        return claims

    def _verify_lexical(self, claims: list[ClaimCheck], texts: dict[str, str]) -> None:
        for c in claims:
            words = {w for w in tokenize(CITE_RE.sub("", c.sentence)) if len(w) > 2}
            src = set()
            for l in c.citations:
                src |= set(tokenize(texts.get(l, "")))
            overlap = len(words & src) / len(words) if words else 0.0
            c.supported = overlap >= self.threshold
            c.reason = f"lexical overlap {overlap:.2f}"

    def _verify_llm(self, claims: list[ClaimCheck], texts: dict[str, str]) -> None:
        n_cites = max(1, sum(len(c.citations) for c in claims))
        per = max(300, min(1500, self.prompt_budget_chars() // n_cites - 80))
        parts = []
        for i, c in enumerate(claims):
            src = "\n".join(f"<<{l}>> {texts.get(l, '(not in evidence)')[:per]}" for l in c.citations)
            parts.append(f"CLAIM {i}: {CITE_RE.sub('', c.sentence).strip()}\nCITED:\n{src}")
        try:
            res = self.llm.chat_json(VERIFY_SYSTEM, "\n\n".join(parts))
        except Exception:
            # Judge unavailable (size / rate limit / network): use the transparent lexical
            # check instead of failing the answer.
            self._verify_lexical(claims, texts)
            for c in claims:
                c.reason += " (LLM judge unavailable)"
            return
        verdicts = {r.get("id"): r for r in res.get("results", []) if isinstance(r, dict)}
        for i, c in enumerate(claims):
            v = verdicts.get(i)
            if v is None:                           # judge failed: fall back for this claim
                self._verify_lexical([c], texts)
            else:
                c.supported = bool(v.get("supported"))
                c.reason = str(v.get("reason", ""))[:200]

    # ── repair / abstain ────────────────────────────────────────────────────
    def finalize(self, draft: str, claims: list[ClaimCheck], ev: Evidence, question: str) -> GroundedAnswer:
        kept = [c.sentence for c in claims if c.supported]
        removed = [c.sentence for c in claims if not c.supported]
        facts_kept = [c for c in claims if c.supported and not c.meta]
        if not facts_kept:
            missing = "; ".join(b.text() for b in ev.boundaries[:3])
            msg = ("I cannot answer this from the indexed Release 18 specifications: the retrieved clauses "
                   "do not support a grounded answer.")
            if missing:
                msg += f" Relevant detail appears to be delegated outside the corpus: {missing}"
            return GroundedAnswer(msg, draft, claims, abstained=True, removed=removed)
        answer = remove_sentences(draft, removed) if removed else draft.strip()
        cited = {l for c in facts_kept for l in c.citations}
        notices = list(dict.fromkeys(b.short() for b in ev.boundaries if b.cited_from in cited))
        if notices:
            answer += "\n\n**Outside the indexed corpus**\n" + "\n".join(f"- {n}" for n in notices[:4])
        return GroundedAnswer(answer, draft, claims, abstained=False, removed=removed)


def remove_sentences(text: str, sentences: list[str]) -> str:
    """Drop unsupported sentences but keep the draft's paragraphs, bullets and numbering."""
    for s in sentences:
        if s.startswith("|"):                       # an unsupported table row goes as a whole line
            text = "\n".join(l for l in text.split("\n") if l.strip() != s)
        else:
            text = text.replace(s, "")
    # a table left with only its header + separator row is dropped entirely
    rows = text.split("\n")
    keep = []
    for n, l in enumerate(rows):
        st = l.strip()
        nxt = rows[n + 1].strip() if n + 1 < len(rows) else ""
        after = rows[n + 2].strip() if n + 2 < len(rows) else ""
        if st.startswith("|") and TABLE_SEP.match(nxt) and not after.startswith("|"):
            continue                                   # header of an empty table
        if TABLE_SEP.match(st) and (not keep or not keep[-1].strip().startswith("|")):
            continue                                   # its separator
        keep.append(l)
    text = "\n".join(keep)
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]{2,}", " ", line).rstrip()
        # Safety net: a line left with only a bullet, emphasis marks (** __ * _), orphan
        # citations or punctuation carries no content -> drop it.
        if line.strip() and re.fullmatch(
                r"\s*(?:(?:[-*•+]|\d+[.)])\s*)?(?:\*\*|__|[*_]|\[[^\]]*#[^\]]*\]|[.,;:]|\s)*", line):
            continue
        line = re.sub(r"(\*\*|__)\s*\1", "", line)          # empty **** / ____ pairs
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
