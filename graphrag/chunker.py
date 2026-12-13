"""
Clause-aligned chunking (slide 13).

* one clause = one graph node; a chunk never crosses a clause heading;
* long clauses: paragraph-packed splits of ~CHUNK_SIZE chars with CHUNK_OVERLAP
  overlap, all carrying the same node_id (same sizes as the baseline);
* tables: whole, or split between rows with the header row repeated;
* ASN.1 blocks are chunked on their own (content_type "asn1");
* citations stay in the text (the LLM must read "as specified in"), and are
  also edges in the graph;
* every chunk is embedded with a contextual prefix, e.g.
  "TS 24.501 v18.14.0 | 5.5.1 Registration procedure > 5.5.1.2.2 Initial registration initiation | prose"
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from graphrag import config
from graphrag.graph_builder import ClauseGraph, TABLE_OPEN, TABLE_CLOSE

CHUNK_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, node_id TEXT, spec TEXT, version TEXT, clause_id TEXT,
    title TEXT, content_type TEXT, prefix TEXT, text TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_node ON chunks(node_id);
"""

SENT_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")


@dataclass
class Chunk:
    chunk_id: str
    node_id: str
    spec: str
    version: str
    clause_id: str
    title: str
    content_type: str      # prose | table | asn1
    prefix: str
    text: str

    @property
    def embed_text(self) -> str:
        return f"{self.prefix}\n{self.text}"

    def metadata(self) -> dict:
        return {"node_id": self.node_id, "spec": self.spec, "version": self.version,
                "clause_id": self.clause_id, "content_type": self.content_type, "title": self.title[:200]}


def _pack(paragraphs: list[str], size: int, overlap: int) -> list[str]:
    """Greedy paragraph packing; paragraphs longer than ``size`` are split by sentence."""
    units: list[str] = []
    for p in paragraphs:
        if len(p) <= size:
            units.append(p)
            continue
        buf = ""
        for s in SENT_SPLIT.split(p):
            if buf and len(buf) + len(s) + 1 > size:
                units.append(buf)
                buf = s
            else:
                buf = f"{buf} {s}".strip()
            while len(buf) > size:                  # pathological sentence
                units.append(buf[:size])
                buf = buf[size - overlap:]
        if buf:
            units.append(buf)

    chunks: list[str] = []
    cur = ""
    for u in units:
        if cur and len(cur) + len(u) + 1 > size:
            chunks.append(cur)
            tail = cur[-overlap:]
            cut = tail.find(" ")
            cur = (tail[cut + 1:] if cut >= 0 else tail) + "\n" + u
        else:
            cur = f"{cur}\n{u}" if cur else u
    if cur.strip():
        chunks.append(cur)
    return chunks


def _split_table(rows: list[str], caption: str, max_size: int) -> list[str]:
    if not rows:
        return []
    header = rows[0]
    head = (caption + "\n" if caption else "") + header
    out, cur = [], head
    for r in rows[1:]:
        if len(cur) + len(r) + 1 > max_size and cur != head:
            out.append(cur)
            cur = head + "\n" + r
        else:
            cur += "\n" + r
    if cur != head or not out:
        out.append(cur)
    return out


class ClauseChunker:
    def __init__(self, graph: ClauseGraph, size: int | None = None, overlap: int | None = None,
                 table_max: int | None = None):
        self.g = graph
        self.size = size or config.get("CHUNK_SIZE")
        self.overlap = overlap or config.get("CHUNK_OVERLAP")
        self.table_max = table_max or config.get("TABLE_CHUNK_MAX_SIZE")

    def _path(self, nid: str) -> str:
        """'5.5.1 Registration procedure > 5.5.1.2.2 Initial registration initiation'"""
        d = self.g.node(nid)
        me = f"{d['clause_id']} {d['title']}".strip()
        anc = None
        p = d.get("parent")
        while p and p in self.g.G and self.g.node(p).get("kind") != "spec":
            pd = self.g.node(p)
            if pd.get("level", 0) <= 3:
                anc = f"{pd['clause_id']} {pd['title']}".strip()
                break
            p = pd.get("parent")
        return f"{anc} > {me}" if anc and anc != me else me

    def chunk_node(self, nid: str) -> list[Chunk]:
        d = self.g.node(nid)
        kind = d.get("kind")
        if kind in ("spec", "boundary"):
            return []
        text = d.get("text") or ""
        if not text.strip():
            return []
        spec, ver = d["spec"], d["version"]
        path = self._path(nid)

        def mk(i: int, ctype: str, body: str) -> Chunk:
            prefix = f"TS {spec} v{ver} | {path} | {ctype}"
            return Chunk(f"{nid}#{i}", nid, spec, ver, d["clause_id"], d.get("title", ""), ctype, prefix, body)

        out: list[Chunk] = []
        if kind == "table":
            for body in _split_table(text.split("\n"), d.get("title", ""), self.table_max):
                out.append(mk(len(out), "table", body))
            return out

        prose, code, tables, cur_table = [], [], [], None
        in_code = False
        for line in text.split("\n"):
            if line.strip() == "```":
                in_code = not in_code
                continue
            if line == TABLE_OPEN:
                cur_table = []
                continue
            if line == TABLE_CLOSE:
                tables.append(cur_table or [])
                cur_table = None
                continue
            if cur_table is not None:
                cur_table.append(line)
            else:
                (code if in_code else prose).append(line)
        for body in _pack([p for p in prose if p.strip()], self.size, self.overlap):
            out.append(mk(len(out), "prose", body))
        if code:
            for body in _pack(["\n".join(code)], self.table_max, 0):
                out.append(mk(len(out), "asn1", body))
        for rows in tables:
            for body in _split_table(rows, "", self.table_max):
                out.append(mk(len(out), "table", body))
        return out

    def chunk_all(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        for nid in self.g.G.nodes:
            chunks.extend(self.chunk_node(nid))
        return chunks


def save_chunks(chunks: list[Chunk], db_path: str | None = None) -> None:
    con = sqlite3.connect(db_path or config.store_file("graph.db"))
    con.executescript(CHUNK_SCHEMA)
    con.execute("DELETE FROM chunks")
    con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?)",
                    [(c.chunk_id, c.node_id, c.spec, c.version, c.clause_id, c.title, c.content_type,
                      c.prefix, c.text) for c in chunks])
    con.commit()
    con.close()


def load_chunks(db_path: str | None = None) -> list[Chunk]:
    con = sqlite3.connect(db_path or config.store_file("graph.db"))
    rows = con.execute("SELECT chunk_id,node_id,spec,version,clause_id,title,content_type,prefix,text "
                       "FROM chunks ORDER BY rowid").fetchall()
    con.close()
    return [Chunk(*r) for r in rows]
