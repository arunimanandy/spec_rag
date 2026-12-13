"""
Layout-aware PDF parser for 3GPP (ETSI-published) specifications.

Produces, per specification:
  * a clause tree (numbered clauses, annexes, and the unnumbered IE headings of
    TS 38.331 such as "– SIBpos"), each clause holding its own prose and tables;
  * table blocks with their caption number ("Table 9.11.3.2.1"), so a
    citation to a table resolves to a table node;
  * the reference list from clause 2 (or 1.1.x in TS 23.003): "[24]" -> TS 33.501.

Design notes (see slides 13, 16, 21):
  * Headings are anchored on the PDF bookmark tree (``doc.get_toc()``) and
    confirmed by font (Helvetica, non-bold, >= 10 pt) on the expected page,
    so table-of-contents pages and body text can never be mistaken for a heading.
  * Running headers / footers ("3GPP TS 24.501 version 18.14.0 Release 18",
    "ETSI", page numbers) are dropped by position band.
  * Landscape pages (/Rotate 90, common in TS 38.331 and TS 24.008) are
    de-rotated before reading order is computed.
  * Broken lines are repaired: lines of a paragraph are joined, a trailing
    hyphen is kept and joined without a space ("5GMM-" + "CONNECTED").
  * Figure drawings (free-floating text at odd font sizes) are discarded;
    the figure caption is kept as a one-line placeholder.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, asdict

import pymupdf

# ── Regular expressions ─────────────────────────────────────────────────────

# 5.4.1.2.3A.1 | 7B.7 | 4.2.2.2 | A.1 | B.2.3a | 5.3.5.13b1
CLAUSE_NUM = r"(?:\d+(?:[A-Za-z]\d*)?(?:\.\d+(?:[A-Za-z]\d*)?)*|[A-Z](?:\.\d+(?:[A-Za-z]\d*)?)+)"
RE_TOC_NUMBERED = re.compile(rf"^({CLAUSE_NUM})\s+(.+)$")
RE_TOC_ANNEX = re.compile(r"^Annex\s+([A-Z]{1,2})\s*(?:\(([^)]*)\))?\s*:?\s*(.*)$", re.I)
RE_TABLE_CAPTION = re.compile(r"^Table\s+([A-Z]?[\d.]+[A-Za-z]?(?:[-.]\d+[A-Za-z]?)*)\s*:?\s*(.*)$")
RE_FIGURE_CAPTION = re.compile(r"^Figure\s+([A-Z]?[\d.]+[A-Za-z]?(?:[-.]\d+[A-Za-z]?)*)\s*:?\s*(.*)$")
RE_VERSION = re.compile(r"3GPP\s+TS\s+(\d{2}\.\d{3})\s+version\s+(\d+\.\d+\.\d+)\s+Release\s+(\d+)", re.I)
RE_REF_ENTRY = re.compile(r"\[(\d+[A-Za-z]{0,3})\]\s*(.+?)(?=\s*\[\d+[A-Za-z]{0,3}\]\s|\Z)", re.S)
RE_REF_3GPP = re.compile(r"\b(?:3GPP|ETSI)?\s*T\s*([SR])\s*(\d{2})\s*\.\s*(\d{3})(?:-(\d+))?", re.I)
RE_REF_RFC = re.compile(r"\bRFC\s*(\d{3,5})\b", re.I)
RE_BULLET_START = re.compile(r"^(?:-|–|•|[a-z]\)|[ivx]+\)|\d+\)|NOTE\s*\d*:|EXAMPLE\s*\d*:|\[\d+[A-Za-z]*\])\s")

HEADER_BAND = 58.0     # pt from top
FOOTER_BAND = 32.0     # pt from bottom
ROW_TOLERANCE = 3.0    # pt: spans within this y-distance form one visual row
BODY_SIZES = (9.0, 10.0, 11.0)


# ── Data model ──────────────────────────────────────────────────────────────

@dataclass
class TableBlock:
    number: str | None            # "9.11.3.2.1" (None for uncaptioned tables)
    caption: str
    rows: list[str] = field(default_factory=list)
    page: int = 0


@dataclass
class Clause:
    spec: str
    version: str
    clause_id: str                # "5.5.1.2.2", "A", "A.1", "6.3.2/SIBpos"
    title: str
    level: int
    parent: str | None
    kind: str = "clause"          # clause | annex | ie
    page_start: int = 0
    page_end: int = 0
    paragraphs: list[str] = field(default_factory=list)
    tables: list[TableBlock] = field(default_factory=list)
    found_on_page: bool = True    # heading located in the page body (diagnostic)

    @property
    def node_id(self) -> str:
        return f"{self.spec}:{self.clause_id}"

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)


@dataclass
class RefEntry:
    label: str                    # "24" (as in "[24]")
    raw: str
    doc_type: str                 # TS | TR | RFC | OTHER
    spec: str | None              # "33.501" for 3GPP docs, "RFC 4187" for RFCs
    title: str


@dataclass
class ParsedSpec:
    spec: str
    version: str
    release: str
    title: str
    path: str
    clauses: list[Clause]
    references: dict[str, RefEntry]
    stats: dict = field(default_factory=dict)

    def clause_map(self) -> dict[str, Clause]:
        return {c.clause_id: c for c in self.clauses}

    # Cache (de)serialisation so later stages do not re-parse 5,800 pages.
    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False)

    @staticmethod
    def from_json(path: str) -> "ParsedSpec":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        clauses = []
        for c in d["clauses"]:
            c["tables"] = [TableBlock(**t) for t in c["tables"]]
            clauses.append(Clause(**c))
        refs = {k: RefEntry(**v) for k, v in d["references"].items()}
        return ParsedSpec(d["spec"], d["version"], d["release"], d["title"], d["path"],
                          normalize_clause_ids(clauses), refs, d.get("stats", {}))


def normalize_clause_ids(clauses: list[Clause]) -> list[Clause]:
    """Repair unnumbered-heading ids: strip Symbol-font dash glyphs and turn
    headings whose name is really a clause number ("5.3.5.13b1 ...") into
    numbered clauses. Idempotent; also applied to cached parses."""
    remap: dict[str, str] = {}
    for c in clauses:
        if c.kind != "ie" or "/" not in c.clause_id:
            continue
        parent, name = c.clause_id.split("/", 1)
        name = re.sub(r"^[^0-9A-Za-z]+", "", name).strip()
        title = re.sub(r"^[^0-9A-Za-z]+", "", c.title).strip()
        m = RE_TOC_NUMBERED.match(name)
        if m:
            new_id, c.title, c.kind = m.group(1), m.group(2), "clause"
        else:
            new_id, c.title = f"{parent}/{name}", title
        remap[c.clause_id] = new_id
        c.clause_id = new_id
    if remap:
        for c in clauses:
            if c.parent in remap:
                c.parent = remap[c.parent]
    return clauses


# ── Helpers ─────────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", s.lower())


def _clean_text(s: str) -> str:
    s = s.replace(" ", " ").replace("�", "–").replace("‑", "-")
    return re.sub(r"[ \t]+", " ", s).strip()


def _is_heading_font(font: str, size: float) -> bool:
    f = font.lower()
    return ("helvetica" in f or "arial" in f) and "bold" not in f and size >= 9.8


def _is_table_font(font: str, size: float) -> bool:
    f = font.lower()
    return ("helvetica" in f or "arial" in f) and size < 9.8


def _is_code_font(font: str) -> bool:
    return "courier" in font.lower()


def _is_body_size(size: float) -> bool:
    return any(abs(size - s) < 0.2 for s in BODY_SIZES)


@dataclass
class _Row:
    y: float
    y1: float
    x0: float
    spans: list[tuple[float, str, str, float]]   # (x, text, font, size)

    @property
    def font(self) -> str:
        return self.spans[0][2]

    @property
    def size(self) -> float:
        return self.spans[0][3]

    def text(self, sep: str = " ") -> str:
        return _clean_text(sep.join(t for _, t, _, _ in self.spans if t.strip()))


def _page_rows(page: pymupdf.Page) -> list[_Row]:
    """Visual rows in reading order, de-rotated, with header/footer removed.

    Works on PyMuPDF *lines* (not spans) so sub/superscripts stay attached to
    their line: "K" + "AUSF" -> "KAUSF". A line's font is that of its longest span.
    """
    mat = page.rotation_matrix if page.rotation else None
    height = page.rect.height  # rect is already the rotated (visible) page
    items = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"])
            if not text.strip():
                continue
            main = max(line["spans"], key=lambda s: len(s["text"].strip()))
            r = pymupdf.Rect(line["bbox"])
            if mat is not None:
                r = r * mat
            items.append((r.y0, r.y1, r.x0, text, main["font"], main["size"]))
    items.sort(key=lambda t: (round(t[0], 0), t[2]))

    rows: list[_Row] = []
    for y0, y1, x0, text, font, size in items:
        if y0 < HEADER_BAND or y0 > height - FOOTER_BAND:
            continue
        if rows and abs(rows[-1].y - y0) <= ROW_TOLERANCE:
            rows[-1].spans.append((x0, text, font, size))
            rows[-1].y1 = max(rows[-1].y1, y1)
        else:
            rows.append(_Row(y0, y1, x0, [(x0, text, font, size)]))
    for r in rows:
        r.spans.sort(key=lambda t: t[0])
        r.x0 = r.spans[0][0]
    rows.sort(key=lambda r: (r.y, r.x0))
    return rows


@dataclass
class _GridTable:
    y0: float
    y1: float
    rows: list[str]
    consumed: bool = False


def _page_tables(page: pymupdf.Page) -> list[_GridTable]:
    """Ruled tables on the page (de-rotated bbox + cell text rows).

    3GPP tables are fully ruled, so PyMuPDF's line-based detector recovers
    the real cell grid; wrapped cell text is re-joined inside each cell.
    """
    mat = page.rotation_matrix if page.rotation else None
    out = []
    try:
        found = page.find_tables()
    except Exception:
        return out
    for tab in found.tables:
        r = pymupdf.Rect(tab.bbox)
        if mat is not None:
            r = r * mat
        rows = []
        for cells in tab.extract():
            vals = [_clean_text((c or "").replace("\n", " ")) for c in cells]
            if any(vals):
                rows.append(" | ".join(vals))
        if rows:
            out.append(_GridTable(r.y0, r.y1, rows))
    return out


# ── TOC -> expected headings ────────────────────────────────────────────────

@dataclass
class _Heading:
    clause_id: str
    title: str
    level: int
    page: int           # 0-based
    kind: str
    match_key: str      # normalised text expected on the page
    parent: str | None = None


def _headings_from_toc(toc: list) -> list[_Heading]:
    out: list[_Heading] = []
    stack: list[tuple[int, str]] = []   # (level, clause_id)
    started = False
    for level, raw_title, page in toc:
        title = _clean_text(raw_title)
        m_ann = RE_TOC_ANNEX.match(title)
        m_num = RE_TOC_NUMBERED.match(title)
        if m_ann:
            cid, kind = m_ann.group(1), "annex"
            ttl = m_ann.group(3) or title
            started = True
        elif m_num and not title.lower().startswith(("table ", "figure ")):
            cid, kind, ttl = m_num.group(1), "clause", m_num.group(2)
            started = True
        else:
            if not started:
                continue     # front matter: IPR, Legal Notice, Foreword ...
            name = re.sub(r"^[^0-9A-Za-z]+", "", title).strip()   # "– SIBpos", "Œ SIBpos" (Symbol font)
            if not name or level == 1:
                continue     # Foreword / Introduction etc. after start
            # Unnumbered sub-heading (TS 38.331 IE / field headings)
            parent_id = next((c for lv, c in reversed(stack) if lv < level and "/" not in c), None)
            if parent_id is None:
                continue
            cid, kind, ttl = f"{parent_id}/{name}", "ie", name
        while stack and stack[-1][0] >= level:
            stack.pop()
        parent = stack[-1][1] if stack else None
        stack.append((level, cid))
        out.append(_Heading(cid, ttl, level, max(page - 1, 0), kind, _norm(title), parent))
    return out


def _row_matches(row_norm: str, key: str) -> bool:
    if not row_norm or not key:
        return False
    if row_norm.startswith(key) or key.startswith(row_norm):
        return len(row_norm) >= min(len(key), 4)
    return False


# ── Main parser ─────────────────────────────────────────────────────────────

class SpecPDFParser:
    def __init__(self, spec: str | None = None, version: str | None = None):
        self.spec_hint = spec
        self.version_hint = version

    def parse(self, path: str) -> ParsedSpec:
        doc = pymupdf.open(path)
        title = (doc.metadata or {}).get("title", "") or ""
        spec, version, release = self.spec_hint, self.version_hint, "18"
        m = RE_VERSION.search(title) or RE_VERSION.search(doc[0].get_text())
        if m:
            spec, version, release = m.group(1), m.group(2), m.group(3)
        if not spec:
            raise ValueError(f"Cannot determine spec number for {path}")

        headings = _headings_from_toc(doc.get_toc(simple=True))
        if not headings:
            raise ValueError(f"{path}: PDF has no bookmark tree; heading detection needs it")

        clauses: list[Clause] = []
        h_idx = 0
        current: Clause | None = None
        open_table: TableBlock | None = None
        prev_body: _Row | None = None
        heading_continuation: tuple[str, float] | None = None
        missed = 0
        stats = {"pages": doc.page_count, "figures": 0, "tables": 0,
                 "headings_toc": len(headings)}

        def start_clause(h: _Heading, page_no: int, found: bool) -> Clause:
            c = Clause(spec, version, h.clause_id, h.title, h.level, h.parent, h.kind,
                       page_no + 1, page_no + 1, found_on_page=found)
            clauses.append(c)
            return c

        first_page = headings[0].page
        for page_no in range(first_page, doc.page_count):
            page = doc[page_no]
            grid_tables: list[_GridTable] | None = None   # computed lazily
            for row in _page_rows(page):
                # Headings we failed to see on their page are created empty,
                # so the clause tree (and citation targets) stay complete.
                while h_idx < len(headings) and headings[h_idx].page < page_no - 1:
                    current = start_clause(headings[h_idx], headings[h_idx].page, False)
                    missed += 1
                    h_idx += 1
                    open_table, prev_body = None, None

                text = row.text()
                if not text:
                    continue

                # 1. Heading?
                if _is_heading_font(row.font, row.size):
                    rn = _norm(text)
                    matched = None
                    for look in range(h_idx, min(h_idx + 3, len(headings))):
                        if abs(headings[look].page - page_no) <= 1 and _row_matches(rn, headings[look].match_key):
                            matched = look
                            break
                    if matched is not None:
                        for skip in range(h_idx, matched):          # skipped headings
                            start_clause(headings[skip], page_no, False)
                            missed += 1
                        h = headings[matched]
                        current = start_clause(h, page_no, True)
                        h_idx = matched + 1
                        open_table, prev_body = None, None
                        heading_continuation = (h.match_key[len(rn):], row.size) if len(rn) < len(h.match_key) else None
                        continue
                    # wrapped second line of a long heading
                    if heading_continuation and abs(row.size - heading_continuation[1]) < 0.2 \
                            and heading_continuation[0].startswith(rn[:8]):
                        heading_continuation = None
                        continue
                heading_continuation = None

                if current is None:
                    continue
                current.page_end = page_no + 1

                # rows inside a table grid already captured
                if grid_tables and any(g.consumed and g.y0 - 1 <= row.y <= g.y1 for g in grid_tables):
                    continue

                # 2. Table / figure captions
                if "bold" in row.font.lower():
                    mt = RE_TABLE_CAPTION.match(text)
                    if mt:
                        open_table = TableBlock(mt.group(1).rstrip("."), text, [], page_no + 1)
                        current.tables.append(open_table)
                        stats["tables"] += 1
                        prev_body = None
                        continue
                    mf = RE_FIGURE_CAPTION.match(text)
                    if mf:
                        current.paragraphs.append(f"[{text}]")
                        stats["figures"] += 1
                        open_table, prev_body = None, None
                        continue

                # 3. Table rows (Helvetica < 10 pt, incl. bold header cells)
                if _is_table_font(row.font, row.size):
                    if open_table is None:
                        open_table = TableBlock(None, "", [], page_no + 1)
                        current.tables.append(open_table)
                        stats["tables"] += 1
                    if grid_tables is None:
                        grid_tables = _page_tables(page)
                    grid = next((g for g in grid_tables
                                 if not g.consumed and g.y0 - 2 <= row.y <= g.y1), None)
                    if grid is not None:
                        grid.consumed = True
                        open_table.rows.extend(grid.rows)    # continues across pages
                        stats["grid_tables"] = stats.get("grid_tables", 0) + 1
                    else:
                        open_table.rows.append(row.text(" | "))
                    prev_body = None
                    continue

                # 4. ASN.1 / code
                if _is_code_font(row.font):
                    line = "".join(t for _, t, _, _ in row.spans).rstrip()
                    if current.paragraphs and current.paragraphs[-1].startswith("```"):
                        current.paragraphs[-1] = current.paragraphs[-1][:-3] + line + "\n```"
                    else:
                        current.paragraphs.append("```\n" + line + "\n```")
                    open_table, prev_body = None, None
                    continue

                # 5. Body prose; anything at an odd size is figure drawing text.
                if not _is_body_size(row.size):
                    continue
                open_table = None
                gap = row.y - prev_body.y1 if prev_body else 99.0
                new_para = (prev_body is None or gap > 0.6 * (row.y1 - row.y) + 3
                            or RE_BULLET_START.match(text) is not None)
                if new_para or not current.paragraphs:
                    current.paragraphs.append(text)
                else:
                    last = current.paragraphs[-1]
                    joiner = "" if last.endswith("-") and not last.endswith(" -") else " "
                    current.paragraphs[-1] = last + joiner + text
                prev_body = row

        # trailing headings never seen (e.g. TOC beyond last page)
        for h in headings[h_idx:]:
            start_clause(h, h.page, False)
            missed += 1

        clauses = normalize_clause_ids(clauses)
        stats["headings_missed"] = missed
        stats["clauses"] = len(clauses)
        references = self._parse_references(clauses)
        stats["references"] = len(references)
        return ParsedSpec(spec, version, release, title, os.path.abspath(path), clauses, references, stats)

    # ── clause 2: References ────────────────────────────────────────────────

    @staticmethod
    def _parse_references(clauses: list[Clause]) -> dict[str, RefEntry]:
        refs: dict[str, RefEntry] = {}
        ref_clauses = [c for c in clauses
                       if "reference" in c.title.lower() and c.level <= 3
                       and c.clause_id.split(".")[0] in ("1", "2")]
        for c in ref_clauses:
            for m in RE_REF_ENTRY.finditer(c.text):
                label, raw = m.group(1), _clean_text(m.group(2))
                if label in refs:
                    continue
                m3 = RE_REF_3GPP.search(raw[:60])
                mr = RE_REF_RFC.search(raw[:60])
                title_m = re.search(r"[\"“](.+?)[\"”]", raw)
                ttl = title_m.group(1) if title_m else raw[:120]
                if m3:
                    refs[label] = RefEntry(label, raw, "T" + m3.group(1).upper(),
                                           f"{m3.group(2)}.{m3.group(3)}", ttl)
                elif mr:
                    refs[label] = RefEntry(label, raw, "RFC", f"RFC {mr.group(1)}", ttl)
                else:
                    refs[label] = RefEntry(label, raw, "OTHER", None, ttl)
        return refs


def parse_pdf(path: str, spec: str | None = None, version: str | None = None) -> ParsedSpec:
    return SpecPDFParser(spec, version).parse(path)


if __name__ == "__main__":
    import sys
    ps = parse_pdf(sys.argv[1])
    print(ps.spec, ps.version, ps.stats)
    for c in ps.clauses[:40]:
        print(f"{c.level} {c.clause_id:14} p{c.page_start:<4} paras={len(c.paragraphs):<3} tables={len(c.tables)} {c.title[:60]}")
    print("refs sample:", list(ps.references.values())[:5])
