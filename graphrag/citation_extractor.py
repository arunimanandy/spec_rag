"""
Syntax-tolerant citation extraction and edge typing for 3GPP clause text.

Citation forms handled (slide 14):

  intra-spec clause     "as described in clause 5.5.1.2.4"
  explicit cross-spec   "clause 6.1.3 of 3GPP TS 33.501 [24]"
                        "TS 23.502 [3], clause 4.2.2.2.2"   (23.501 style)
                        "clause 6.1.3 of [24]" / "of [4, TS 38.211]"
  bracket-only          "... specified in [24]"  -> clause 2 reference list
  spec mention          "(see 3GPP TS 33.501 [24])"           -> spec-level edge
  lists and ranges      "subclauses 10.3.7 and 10.3.8", "clauses 5.4.1 to 5.4.3"
  tables and annexes    "Table 9.11.3.2.1", "table 10.5.123/3GPP TS 24.008", "Annex C"
  PDF noise and typos   "TS23.502", "TS 23.502[8]", "TS 23 .502", "clasue",
                        "sub-clause", broken lines

Edge type comes from the cue phrase closest to the citation in the citing
sentence (slide 16); text inside a NOTE / EXAMPLE is always INFORMATIVE.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

# ── Normalisation ───────────────────────────────────────────────────────────

_TYPO_CLAUSE = re.compile(
    r"\b(?:sub[\s-]?)?(?:clause|clasue|cluase|calsue|caluse|claus|clauce|cl\.)(s)?\b", re.I)
_TYPO_TABLE = re.compile(r"\b(?:table|tabel|tabe|tbl\.)(s)?\b", re.I)
_SPEC_GLUE = re.compile(r"\b(T[SR])\s*(\d{2})\s*\.\s*(\d{3})", re.I)          # TS23.502, TS 23 .502
_BRACKET_GLUE = re.compile(r"(\d{2}\.\d{3})\[")                                 # 23.502[8]
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Repair PDF noise before matching. Offsets in the result are what
    citations refer to, so callers should keep the normalised string."""
    t = text.replace(" ", " ").replace("‑", "-").replace("–", "–")
    t = t.replace("§", "clause ")
    t = _SPACE.sub(" ", t)
    t = _TYPO_CLAUSE.sub(lambda m: "clauses" if m.group(1) else "clause", t)
    t = _TYPO_TABLE.sub(lambda m: "tables" if m.group(1) else "table", t)
    t = _SPEC_GLUE.sub(lambda m: f"{m.group(1).upper()} {m.group(2)}.{m.group(3)}", t)
    t = _BRACKET_GLUE.sub(r"\1 [", t)
    t = re.sub(r"\[(\d) (\d{1,2})\]", r"[\1\2]", t)        # "[9 7]" split by PDF cell wrap
    return t


# ── Patterns ────────────────────────────────────────────────────────────────

NUM = r"(?:\d+(?:[A-Za-z]\d*)?(?:\.\d+(?:[A-Za-z]\d*)?)*|[A-Z](?:\.\d+(?:[A-Za-z]\d*)?)+)"
ANNEX_NUM = r"[A-Z]{1,2}(?:\.\d+[A-Za-z]?)*"
TABLE_NUM = r"[A-Z]?\d+[A-Za-z]?(?:[.\-]\d+[A-Za-z]?)*"
# A bare hyphen is part of table numbers ("Table 5.7.4-1"), so as a list
# separator it must be surrounded by spaces; an en dash may be tight.
SEP = r"(?:\s*(?:,\s*(?:and|or)?|and/or|and|or|to|through)\s*|\s+[–-]\s+|–)"
SEP_TOKEN = re.compile(r"^(?:\s*(?:,\s*(?:and|or)?|and/or|and|or|to|through)\s*|\s+[–-]\s+|–)$")
UNIT_AFTER = re.compile(r"^\s*(?:ms|s|sec|seconds?|min|minutes?|hours?|bits?|octets?|bytes?|dB|dBm|Hz|kHz|MHz|%)\b")

# Keywords are case-insensitive, numbers are not ("Annex F and as" -> F only).
RE_CLAUSE_LIST = re.compile(rf"\b((?i:clauses?))\s+({NUM}(?:{SEP}{NUM})*)(?![\w.]*\d)")
RE_ANNEX_LIST = re.compile(rf"\b((?i:annex(?:es)?))\s+({ANNEX_NUM}(?:{SEP}{ANNEX_NUM})*)\b")
RE_TABLE_LIST = re.compile(rf"\b((?i:tables?))\s+({TABLE_NUM}(?:{SEP}{TABLE_NUM})*)")
# "of IEEE Std 1588 [126]" / "of 23.548 [74]": up to 4 words then a bracket label
RE_AFTER_GENERIC = re.compile(r"^(?:(?!clause|table|annex)[\w\-./']+\s+){0,4}\[(\w{1,6})\s*\]", re.I)
RE_BEFORE_BRACKET = re.compile(r"\[(\w{1,6})\s*\]\s*,?\s*$")

# "3GPP TS 33.501 [24]" / "TS 23.502" / "TR 21.905 [1]" / "IETF RFC 4187 [6]"
RE_SPEC = re.compile(r"(?:\b3GPP\s+|\bETSI\s+)?\b(T[SR])\s+(\d{2}\.\d{3})(?:-\d+)?(?:\s*\[(\w{1,6})\])?", re.I)
RE_RFC = re.compile(r"(?:\bIETF\s+)?\bRFC\s*(\d{3,5})(?:\s*\[(\w{1,6})\])?", re.I)
# "[24]" or "[4, TS 38.211]"
RE_BRACKET = re.compile(r"\[(\d{1,3}[A-Za-z]{0,3})(?:\s*,\s*(?:3GPP\s+)?(T[SR])\s*(\d{2}\.\d{3}))?\]")

RE_SELF = re.compile(r"^\s*(?:of|in)\s+(?:the\s+)?present\s+(?:document|specification)", re.I)
RE_AFTER_SPEC = re.compile(r"^\s*(?:\((?:normative|informative)\)\s*)?(?:of|in|from)\s+(?:the\s+)?", re.I)
RE_SLASH_SPEC = re.compile(r"^\s*/\s*(?:3GPP\s+)?(T[SR])\s+(\d{2}\.\d{3})", re.I)    # table 10.5.1/3GPP TS 24.008
RE_BEFORE_SPEC_GAP = re.compile(r"^[\s,]*(?:in\s+|,\s*)?$")

SENT_SPLIT = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\-–])")

# ── Edge typing cues (closest cue before the citation wins) ─────────────────

CUES: list[tuple[str, str]] = [
    # DEFINITION
    (r"\b(?:as|is|are|be)\s+defined\s+in\b", "DEFINITION"),
    (r"\bdefined\s+in\b", "DEFINITION"),
    (r"\bdefinitions?\s+(?:of|in|given\s+in)\b", "DEFINITION"),
    (r"\b(?:is|are)\s+coded\s+as\b", "DEFINITION"),
    (r"\bformat\s+(?:is\s+)?(?:as\s+)?(?:specified|defined)\s+in\b", "DEFINITION"),
    (r"\bthe\s+terms?\b.*\bapply\b", "DEFINITION"),
    # PROCEDURAL
    (r"\b(?:initiat\w*|perform\w*|start\w*|invok\w*|trigger\w*|execut\w*|proceed\w*\s+with|run\w*)\b[^.;]{0,80}\bprocedures?\b", "PROCEDURAL"),
    (r"\bprocedures?\b[^.;]{0,40}\b(?:as\s+)?(?:specified|described)\s+in\b", "PROCEDURAL"),
    (r"\bsteps?\s+\d+[a-z]?\b[^.;]{0,40}\b(?:of|in)\b", "PROCEDURAL"),
    # NORMATIVE
    (r"\bin\s+accordance\s+with\b", "NORMATIVE"),
    (r"\bas\s+specified\s+in\b", "NORMATIVE"),
    (r"\b(?:is|are)\s+specified\s+in\b", "NORMATIVE"),
    (r"\baccording\s+to\b", "NORMATIVE"),
    (r"\bconform\w*\s+to\b", "NORMATIVE"),
    (r"\bshall\b[^.;]{0,120}\b(?:as\s+)?(?:described|given|indicated)\s+in\b", "NORMATIVE"),
    (r"\bspecified\s+in\b", "NORMATIVE"),
    # INFORMATIVE
    (r"\bfor\s+(?:more|further)?\s*details\b", "INFORMATIVE"),
    (r"\bsee\s+(?:also\s+)?", "INFORMATIVE"),
    (r"\be\.g\.", "INFORMATIVE"),
    (r"\b(?:can|may)\s+be\s+found\s+in\b", "INFORMATIVE"),
    (r"\b(?:as\s+)?(?:described|explained|illustrated|shown)\s+in\b", "INFORMATIVE"),
    (r"\bfor\s+(?:an\s+)?(?:example|information|reference)\b", "INFORMATIVE"),
]
CUES_RE = [(re.compile(p, re.I), t) for p, t in CUES]
RE_NOTE = re.compile(r"^\s*(?:NOTE|EXAMPLE|Editor'?s\s+note)\s*\d*\s*:", re.I)
RE_SHALL = re.compile(r"\b(?:shall|must|is\s+required\s+to|are\s+required\s+to)\b", re.I)

EDGE_TYPES = ("NORMATIVE", "DEFINITION", "PROCEDURAL", "INFORMATIVE", "CONTAINS")


# ── Data model ──────────────────────────────────────────────────────────────

@dataclass
class Citation:
    target_kind: str                     # clause | table | annex | spec
    target_spec: str | None              # None = same document; "33.501"; "RFC 4187"
    targets: list[str] = field(default_factory=list)          # clause / table / annex ids
    ranges: list[tuple[str, str]] = field(default_factory=list)  # ("5.4.1", "5.4.3")
    ref_label: str | None = None         # "24" of "[24]"
    raw: str = ""
    start: int = 0
    end: int = 0
    sentence: str = ""
    edge_type: str = "INFORMATIVE"
    cue: str = ""
    form: str = ""                       # intra | cross_explicit | bracket_only | spec_mention | ...

    def to_dict(self) -> dict:
        return asdict(self)


# ── Extractor ───────────────────────────────────────────────────────────────

class CitationExtractor:
    """Extract citations from the text of one clause.

    ``self_spec`` is the citing specification ("24.501"); ``references`` maps
    bracket labels to cited documents ("24" -> "33.501"), as parsed from the
    citing spec's clause 2.
    """

    def __init__(self, self_spec: str, references: dict[str, str | None] | None = None):
        self.self_spec = self_spec
        self.references = references or {}

    # public ------------------------------------------------------------------
    def extract(self, text: str) -> list[Citation]:
        out: list[Citation] = []
        in_code = False
        for para in text.split("\n"):
            if para.strip() == "```":
                in_code = not in_code
                continue
            if in_code or not para.strip():
                continue
            in_note = bool(RE_NOTE.match(para))
            norm = normalize(para)
            for sent in self._sentences(norm):
                out.extend(self._extract_sentence(sent, in_note))
        return out

    # internals ---------------------------------------------------------------
    @staticmethod
    def _sentences(text: str) -> list[str]:
        parts = SENT_SPLIT.split(text)
        return [p for p in parts if p.strip()]

    def _resolve_label(self, label: str | None) -> str | None:
        """Reference label -> document key. Labels of non-3GPP / non-RFC
        documents (IEEE, ITU-T, ...) map to "EXT[<label>]" so they become
        boundary nodes rather than being mistaken for intra-spec citations."""
        if not label or label not in self.references:
            return None
        return self.references[label] or f"EXT[{label}]"

    def _spec_or_self(self, spec: str | None) -> str | None:
        return None if spec in (None, self.self_spec) else spec

    def _extract_sentence(self, s: str, in_note: bool) -> list[Citation]:
        cites: list[Citation] = []
        consumed: list[tuple[int, int]] = []

        spec_mentions = []   # (start, end, spec, label)
        for m in RE_SPEC.finditer(s):
            spec_mentions.append((m.start(), m.end(), m.group(2), m.group(3)))
        for m in RE_RFC.finditer(s):
            spec_mentions.append((m.start(), m.end(), f"RFC {m.group(1)}", m.group(2)))
        spec_mentions.sort()

        def overlaps(a: int, b: int) -> bool:
            return any(a < e and b > st for st, e in consumed)

        def locate_target(start: int, end: int) -> tuple[str | None, str | None, int, int, str]:
            """Find which spec a clause/table list at [start,end) points to.
            Returns (spec, label, consumed_start, consumed_end, form)."""
            tail = s[end:end + 80]
            if RE_SELF.match(tail):
                m = RE_SELF.match(tail)
                return None, None, start, end + m.end(), "intra"
            ms = RE_SLASH_SPEC.match(tail)
            if ms:
                return ms.group(2), None, start, end + ms.end(), "cross_explicit"
            ma = RE_AFTER_SPEC.match(tail)
            if ma:
                pos = end + ma.end()
                for st, en, spec, label in spec_mentions:
                    if st == pos or (pos <= st <= pos + 6 and not s[pos:st].strip(" (")):
                        return spec, label, start, en, "cross_explicit"
                mb = RE_BRACKET.match(s, pos)
                if mb:
                    spec = mb.group(3) or self._resolve_label(mb.group(1))
                    return spec, mb.group(1), start, mb.end(), "cross_bracket"
                mg = RE_AFTER_GENERIC.match(s[pos:pos + 80])
                if mg and mg.group(1) in self.references:     # "of IEEE Std 1588 [126]"
                    return self._resolve_label(mg.group(1)), mg.group(1), start, pos + mg.end(), "cross_bracket"
            # spec mention directly before: "TS 23.502 [3], clause 4.2.2"
            for st, en, spec, label in reversed(spec_mentions):
                if en <= start and RE_BEFORE_SPEC_GAP.match(s[en:start]):
                    return spec, label, st, end, "cross_explicit_prefix"
                if en <= start:
                    break
            # bracket label directly before: "IEEE Std 802.1AB [97] table 11-2"
            win_start = max(0, start - 12)
            mbb = RE_BEFORE_BRACKET.search(s[win_start:start])
            if mbb and mbb.group(1) in self.references:
                return (self._resolve_label(mbb.group(1)), mbb.group(1), win_start + mbb.start(), end,
                        "cross_bracket_prefix")
            # continuation of the previous citation: "TS 38.214 [19], clause 6.1, table 6.2.3.2-1"
            if cites and cites[-1].target_spec and cites[-1].target_kind != "spec" \
                    and re.fullmatch(r"[\s,]*(?:and\s+|or\s+)?", s[cites[-1].end:start]):
                return cites[-1].target_spec, cites[-1].ref_label, start, end, "cross_inherited"
            return None, None, start, end, "intra"

        def add_list(m: re.Match, kind: str) -> None:
            if overlaps(m.start(), m.end()):
                return
            if UNIT_AFTER.match(s[m.end():m.end() + 8]) or re.search(r"\bthis\s+$", s[max(0, m.start() - 6):m.start()]):
                return       # "clause 60 ms", "this clause 60"
            body = m.group(2)
            targets, ranges = self._split_list(body, allow_ranges=(kind == "clause"))
            if not targets and not ranges:
                return
            spec, label, cs, ce, form = locate_target(m.start(), m.end())
            spec = self._spec_or_self(spec)
            if form.startswith("cross") and spec is None and label is None:
                form = "intra"
            consumed.append((cs, ce))
            cites.append(Citation(kind, spec, targets, ranges, label, s[cs:ce], cs, ce, s, form=form))

        matches = [(m, "clause") for m in RE_CLAUSE_LIST.finditer(s)] \
            + [(m, "table") for m in RE_TABLE_LIST.finditer(s)] \
            + [(m, "annex") for m in RE_ANNEX_LIST.finditer(s)]
        for m, kind in sorted(matches, key=lambda mk: mk[0].start()):   # left to right for inheritance
            add_list(m, kind)

        # spec-level mentions not attached to a clause
        for st, en, spec, label in spec_mentions:
            if overlaps(st, en):
                continue
            consumed.append((st, en))
            sp = self._spec_or_self(spec)
            if sp is None:
                continue  # "the present document" style self mention
            cites.append(Citation("spec", sp, [], [], label, s[st:en], st, en, s, form="spec_mention"))

        # bracket-only "[24]" / "[4, TS 38.211]"
        for m in RE_BRACKET.finditer(s):
            if overlaps(m.start(), m.end()):
                continue
            if m.group(3) is None and m.group(1) not in self.references:
                continue   # "[3]" that is not a reference label (e.g. array index)
            spec = m.group(3) or self._resolve_label(m.group(1))
            sp = self._spec_or_self(spec)
            if sp is None:
                continue   # bracket pointing at the citing spec itself
            consumed.append((m.start(), m.end()))
            cites.append(Citation("spec", sp, [], [], m.group(1), m.group(0),
                                  m.start(), m.end(), s, form="bracket_only"))

        for c in cites:
            c.edge_type, c.cue = self.classify(s, c.start, in_note)
        return cites

    @staticmethod
    def _split_list(body: str, allow_ranges: bool) -> tuple[list[str], list[tuple[str, str]]]:
        tokens = re.split(rf"({SEP})", body)
        nums, ranges = [], []
        i = 0
        while i < len(tokens):
            tok = tokens[i].strip()
            if not tok:
                i += 1
                continue
            if SEP_TOKEN.match(tokens[i]):
                i += 1
                continue
            sep = tokens[i + 1].strip().lower() if i + 1 < len(tokens) else ""
            if allow_ranges and sep in ("to", "through", "–", "-") and i + 2 < len(tokens):
                end = tokens[i + 2].strip()
                ranges.append((tok.rstrip("."), end.rstrip(".")))
                i += 3
                continue
            nums.append(tok.rstrip("."))
            i += 1
        # "clause 4.8.3 and 3G ...": a dot-less number+letter after a dotted
        # clause number is a technology name (3G, 5G), not a clause.
        if any("." in n for n in nums):
            nums = [n for n in nums if not re.fullmatch(r"\d+[A-Za-z]", n)]
        return nums, ranges

    @staticmethod
    def classify(sentence: str, cite_start: int, in_note: bool = False) -> tuple[str, str]:
        if in_note:
            return "INFORMATIVE", "NOTE"
        window = sentence[:cite_start]
        hits: list[tuple[int, int, str, str]] = []     # (distance, start, type, cue)
        for rx, typ in CUES_RE:
            for m in rx.finditer(window):
                dist = cite_start - m.end()
                if dist <= 160:
                    hits.append((dist, m.start(), typ, m.group(0).strip()))
        if hits:
            hits.sort()
            dist, start, typ, cue = hits[0]
            if typ == "INFORMATIVE" and cue.lower().startswith("see"):
                # "initiate ... procedure (see clause 5.4.2)": the procedure is the relation
                for d2, s2, t2, c2 in hits[1:]:
                    if t2 in ("PROCEDURAL", "DEFINITION") and start - (cite_start - d2) <= 4:
                        return t2, c2
                # "see" inside a shall-sentence still delegates a requirement
                if RE_SHALL.search(window):
                    return "NORMATIVE", "shall ... see"
            return typ, cue
        if RE_SHALL.search(sentence):
            return "NORMATIVE", "shall"
        return "INFORMATIVE", ""


def extract_citations(text: str, self_spec: str, references: dict[str, str | None] | None = None) -> list[Citation]:
    return CitationExtractor(self_spec, references).extract(text)
