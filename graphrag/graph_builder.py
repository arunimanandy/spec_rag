"""
Typed, clause-level cross-reference graph over the frozen corpus (slides 15-16).

Nodes
    clause    "24.501:5.5.1"            numbered clause / annex / TS 38.331 IE heading
    table     "24.501:Table 9.11.3.2.1" captioned table, child of its clause
    spec      "33.501:"                 spec root, target of spec-level citations
                                        ("see 3GPP TS 33.501 [24]"); resolved to
                                        concrete clauses at query time
    boundary  "BOUNDARY:29.509"         cited document outside the corpus

Edges  (src -> dst, one row per citation in SQLite)
    NORMATIVE | DEFINITION | PROCEDURAL | INFORMATIVE   from citation cues
    CONTAINS                                             clause hierarchy, clause -> table

Resolution of (spec, clause) -> node:
    exact id -> case-folded id -> parent clause fallback -> spec root
    "Table X" -> table node -> clause X minus last component
    "clauses A to B" -> every clause at A's level between A and B (document order)
    spec outside the corpus -> boundary node (target clause kept on the edge)

Storage: SQLite (nodes, edges, refs, chunks, meta) + NetworkX in memory.
"""
from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter, defaultdict

import networkx as nx

from graphrag import config
from graphrag.citation_extractor import CitationExtractor, Citation
from graphrag.corpus import CORPUS_BY_SPEC, in_corpus
from graphrag.pdf_parser import ParsedSpec, Clause

SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
    node_id TEXT PRIMARY KEY, kind TEXT, spec TEXT, version TEXT, clause_id TEXT,
    title TEXT, level INTEGER, parent TEXT, page_start INTEGER, page_end INTEGER,
    text TEXT, doc_type TEXT
);
CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT, src TEXT, dst TEXT, type TEXT, cue TEXT,
    form TEXT, resolution TEXT, target_label TEXT, raw TEXT, sentence TEXT
);
CREATE TABLE IF NOT EXISTS refs (
    spec TEXT, label TEXT, doc_type TEXT, doc TEXT, title TEXT, PRIMARY KEY (spec, label)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
"""

TABLE_OPEN, TABLE_CLOSE = "[TABLE]", "[/TABLE]"

RESOLVED_INSIDE = {"exact", "case_fold", "parent_fallback", "table", "table_to_clause", "range"}


def spec_root(spec: str) -> str:
    return f"{spec}:"


def boundary_id(doc: str) -> str:
    return f"BOUNDARY:{doc}"


def table_node_id(spec: str, number: str) -> str:
    return f"{spec}:Table {number}"


class GraphBuilder:
    def __init__(self, parsed: list[ParsedSpec]):
        self.parsed = {p.spec: p for p in parsed}
        self.clause_maps: dict[str, dict[str, Clause]] = {}
        self.casefold: dict[str, dict[str, str]] = {}
        self.order: dict[str, list[str]] = {}
        self.tables: dict[str, set[str]] = {}
        for p in parsed:
            cm = p.clause_map()
            self.clause_maps[p.spec] = cm
            self.casefold[p.spec] = {k.lower(): k for k in cm}
            self.order[p.spec] = [c.clause_id for c in p.clauses]
            self.tables[p.spec] = {t.number for c in p.clauses for t in c.tables if t.number}
        self.G = nx.MultiDiGraph()
        self.edge_rows: list[tuple] = []
        self.stats: dict = {}

    # ── resolution ─────────────────────────────────────────────────────────
    def _resolve_clause(self, spec: str, cid: str) -> tuple[str, str]:
        cm = self.clause_maps[spec]
        if cid in cm:
            return f"{spec}:{cid}", "exact"
        if cid.lower() in self.casefold[spec]:
            return f"{spec}:{self.casefold[spec][cid.lower()]}", "case_fold"
        parts = cid.split(".")
        while len(parts) > 1:
            parts = parts[:-1]
            pid = ".".join(parts)
            if pid in cm:
                return f"{spec}:{pid}", "parent_fallback"
        return spec_root(spec), "unresolved_clause"

    def _resolve_table(self, spec: str, num: str) -> tuple[str, str]:
        if num in self.tables[spec]:
            return table_node_id(spec, num), "table"
        parts = num.replace("-", ".").split(".")
        while len(parts) > 1:
            parts = parts[:-1]
            pid = ".".join(parts)
            if pid in self.clause_maps[spec]:
                return f"{spec}:{pid}", "table_to_clause"
        return spec_root(spec), "unresolved_clause"

    def _expand_range(self, spec: str, a: str, b: str) -> list[str]:
        order = self.order[spec]
        if a not in self.clause_maps[spec] or b not in self.clause_maps[spec]:
            return [x for x in (a, b)]
        ia, ib = order.index(a), order.index(b)
        if ib < ia:
            ia, ib = ib, ia
        depth = a.count(".")
        return [cid for cid in order[ia:ib + 1] if cid.count(".") == depth and "/" not in cid]

    def resolve(self, src_spec: str, c: Citation) -> list[tuple[str, str, str]]:
        """-> [(dst_node, resolution, target_label)]"""
        spec = c.target_spec or src_spec
        out = []
        if spec not in self.parsed:
            name = f"TS {spec}" if spec[:2].isdigit() else spec
            parts = list(c.targets) + [f"{a} to {b}" for a, b in c.ranges]
            label = f"{c.target_kind} {', '.join(parts)} of {name}" if parts and c.target_kind != "spec" else name
            return [(boundary_id(spec), "boundary", label)]
        if c.target_kind == "spec":
            return [(spec_root(spec), "spec_level", spec)]
        for t in c.targets:
            if c.target_kind == "table":
                dst, res = self._resolve_table(spec, t)
            else:
                dst, res = self._resolve_clause(spec, t)
            out.append((dst, res, f"{spec}:{t}"))
        for a, b in c.ranges:
            for cid in self._expand_range(spec, a, b):
                dst, res = self._resolve_clause(spec, cid)
                out.append((dst, "range" if res == "exact" else res, f"{spec}:{a}-{b}"))
        return out

    # ── build ──────────────────────────────────────────────────────────────
    def _ref_map(self, p: ParsedSpec) -> dict[str, str | None]:
        return {label: r.spec for label, r in p.references.items()}

    def build(self) -> nx.MultiDiGraph:
        G = self.G
        boundary_titles: dict[str, tuple[str, str]] = {}
        # nodes
        for spec, p in self.parsed.items():
            G.add_node(spec_root(spec), kind="spec", spec=spec, version=p.version,
                       clause_id="", title=CORPUS_BY_SPEC[spec].title if spec in CORPUS_BY_SPEC else p.title,
                       level=0, parent=None, page_start=0, page_end=0, text="")
            for c in p.clauses:
                # Uncaptioned tables (e.g. TS 38.331 field descriptions) stay inside the
                # clause node, delimited so the chunker can split them by rows.
                text = c.text
                for t in c.tables:
                    if not t.number and t.rows:
                        text += f"\n{TABLE_OPEN}\n" + "\n".join(t.rows) + f"\n{TABLE_CLOSE}"
                G.add_node(c.node_id, kind=c.kind, spec=spec, version=p.version, clause_id=c.clause_id,
                           title=c.title, level=c.level, parent=f"{spec}:{c.parent}" if c.parent else spec_root(spec),
                           page_start=c.page_start, page_end=c.page_end, text=text)
                parent = f"{spec}:{c.parent}" if c.parent else spec_root(spec)
                G.add_edge(parent, c.node_id, type="CONTAINS")
                self.edge_rows.append((parent, c.node_id, "CONTAINS", "", "hierarchy", "exact", "", "", ""))
                for t in c.tables:
                    if not t.number:
                        continue
                    tid = table_node_id(spec, t.number)
                    if tid in G:
                        G.nodes[tid]["text"] += "\n" + "\n".join(t.rows)
                        continue
                    G.add_node(tid, kind="table", spec=spec, version=p.version, clause_id=f"Table {t.number}",
                               title=t.caption, level=c.level + 1, parent=c.node_id,
                               page_start=t.page, page_end=t.page, text="\n".join(t.rows))
                    G.add_edge(c.node_id, tid, type="CONTAINS")
                    self.edge_rows.append((c.node_id, tid, "CONTAINS", "", "hierarchy", "exact", "", "", ""))
            for r in p.references.values():
                doc = r.spec or f"EXT[{r.label}]"
                if doc not in self.parsed:
                    boundary_titles.setdefault(doc if r.spec else f"{doc}@{spec}", (r.title, r.doc_type))

        # citation edges
        res_counter: Counter = Counter()
        per_spec: dict[str, Counter] = defaultdict(Counter)
        type_counter: Counter = Counter()
        form_counter: Counter = Counter()
        pair_counter: Counter = Counter()
        for spec, p in self.parsed.items():
            ex = CitationExtractor(spec, self._ref_map(p))
            for c in p.clauses:
                if "reference" in c.title.lower() and c.clause_id.split(".")[0] in ("1", "2"):
                    continue     # the reference list itself is not a citation source
                texts = [c.text] + ["\n".join(t.rows) for t in c.tables]
                for text in texts:
                    for cit in ex.extract(text):
                        form_counter[cit.form] += 1
                        for dst, res, label in self.resolve(spec, cit):
                            if dst == c.node_id:
                                continue
                            if dst.startswith("BOUNDARY:") and dst not in G:
                                doc = dst[len("BOUNDARY:"):]
                                key = doc if not doc.startswith("EXT[") else f"{doc}@{spec}"
                                ttl, dtype = boundary_titles.get(key, ("", "OTHER" if doc.startswith("EXT[") else
                                                                       ("RFC" if doc.startswith("RFC") else "TS")))
                                G.add_node(dst, kind="boundary", spec=doc, version="", clause_id="", title=ttl,
                                           level=0, parent=None, page_start=0, page_end=0, text="", doc_type=dtype)
                            G.add_edge(c.node_id, dst, type=cit.edge_type, cue=cit.cue, form=cit.form,
                                       resolution=res, target_label=label, sentence=cit.sentence[:500])
                            self.edge_rows.append((c.node_id, dst, cit.edge_type, cit.cue, cit.form, res,
                                                   label, cit.raw, cit.sentence[:500]))
                            res_counter[res] += 1
                            per_spec[spec][res] += 1
                            type_counter[cit.edge_type] += 1
                            dst_spec = G.nodes[dst]["spec"] if dst in G else "?"
                            pair_counter[(spec, dst_spec if dst_spec in self.parsed else "OUTSIDE")] += 1

        self.stats = self._metrics(res_counter, per_spec, type_counter, form_counter, pair_counter)
        return G

    @staticmethod
    def _metrics(res, per_spec, types, forms, pairs) -> dict:
        def rates(c: Counter) -> dict:
            total = sum(c.values()) or 1
            inside = sum(v for k, v in c.items() if k in RESOLVED_INSIDE)
            clause_level = sum(v for k, v in c.items() if k in RESOLVED_INSIDE | {"unresolved_clause"})
            return {
                "references": sum(c.values()),
                # share of clause/table references resolved to a node inside the corpus
                "resolution_rate": round(inside / (clause_level or 1), 4),
                "exact_resolution_rate": round(c.get("exact", 0) / (clause_level or 1), 4),
                # share of all references pointing outside the corpus
                "dangling_rate": round(c.get("boundary", 0) / total, 4),
                "spec_level_rate": round(c.get("spec_level", 0) / total, 4),
            }
        return {
            "overall": rates(res),
            "per_spec": {s: rates(c) for s, c in per_spec.items()},
            "resolution": dict(res),
            "edge_types": dict(types),
            "citation_forms": dict(forms),
            "spec_pairs": {f"{a}->{b}": n for (a, b), n in sorted(pairs.items(), key=lambda kv: -kv[1])},
        }

    # ── persistence ────────────────────────────────────────────────────────
    def save(self, db_path: str | None = None) -> str:
        db_path = db_path or config.store_file("graph.db")
        if os.path.exists(db_path):
            os.remove(db_path)
        con = sqlite3.connect(db_path)
        con.executescript(SCHEMA)
        con.executemany(
            "INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [(n, d.get("kind"), d.get("spec"), d.get("version"), d.get("clause_id"), d.get("title"),
              d.get("level"), d.get("parent"), d.get("page_start"), d.get("page_end"), d.get("text"),
              d.get("doc_type")) for n, d in self.G.nodes(data=True)])
        con.executemany(
            "INSERT INTO edges (src,dst,type,cue,form,resolution,target_label,raw,sentence) VALUES (?,?,?,?,?,?,?,?,?)",
            self.edge_rows)
        con.executemany(
            "INSERT OR REPLACE INTO refs VALUES (?,?,?,?,?)",
            [(s, r.label, r.doc_type, r.spec or f"EXT[{r.label}]", r.title)
             for s, p in self.parsed.items() for r in p.references.values()])
        con.executemany("INSERT OR REPLACE INTO meta VALUES (?,?)", [
            ("stats", json.dumps(self.stats)),
            ("versions", json.dumps({s: p.version for s, p in self.parsed.items()})),
        ])
        con.commit()
        con.close()
        return db_path


# ── loading ─────────────────────────────────────────────────────────────────

class ClauseGraph:
    """Read-only view used at query time: NetworkX graph + node lookups."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or config.store_file("graph.db")
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"{self.db_path} not found; run `python -m graphrag.build_index` first")
        con = sqlite3.connect(self.db_path)
        self.G = nx.MultiDiGraph()
        for row in con.execute("SELECT node_id, kind, spec, version, clause_id, title, level, parent, "
                               "page_start, page_end, text, doc_type FROM nodes"):
            (nid, kind, spec, ver, cid, title, level, parent, ps, pe, text, dtype) = row
            self.G.add_node(nid, kind=kind, spec=spec, version=ver, clause_id=cid, title=title, level=level,
                            parent=parent, page_start=ps, page_end=pe, text=text or "", doc_type=dtype)
        for src, dst, typ, cue, form, res, label, sent in con.execute(
                "SELECT src,dst,type,cue,form,resolution,target_label,sentence FROM edges"):
            self.G.add_edge(src, dst, type=typ, cue=cue, form=form, resolution=res,
                            target_label=label, sentence=sent)
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        self.stats = json.loads(meta.get("stats", "{}"))
        self.versions = json.loads(meta.get("versions", "{}"))
        con.close()

    def node(self, nid: str) -> dict:
        return self.G.nodes[nid]

    def label(self, nid: str) -> str:
        """Human citation label: '24.501 #5.5.1', 'TS 29.509 (outside corpus)'."""
        d = self.G.nodes.get(nid, {})
        kind = d.get("kind")
        if kind == "boundary":
            doc = d.get("spec", nid)
            return f"{'TS ' if doc[:2].isdigit() else ''}{doc} (outside corpus)"
        if kind == "spec":
            return f"TS {d.get('spec')}"
        return f"{d.get('spec')} #{d.get('clause_id')}"

    def out_citations(self, nid: str):
        """Yield (dst, edge_data) for citation edges (not CONTAINS)."""
        for _, dst, data in self.G.out_edges(nid, data=True):
            if data.get("type") != "CONTAINS":
                yield dst, data

    def children(self, nid: str) -> list[str]:
        return [d for _, d, e in self.G.out_edges(nid, data=True) if e.get("type") == "CONTAINS"]

    def parent(self, nid: str) -> str | None:
        return self.G.nodes.get(nid, {}).get("parent")
