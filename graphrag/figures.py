"""
Figure extraction from the 3GPP PDFs (call flows, architectures, state machines, coding diagrams).

Most 3GPP figures are vector drawings with the caption *below* them ("Figure 4.2.2.2.2-1: General
Registration"). For each caption we take the band between the last full-width body paragraph above
it and the caption, tighten it to the drawing (vector paths, images and labels inside the band),
render it to PNG, and link it to the clause that contains the caption.

    python -m graphrag.figures            # extract all specs -> graphrag_store/figures/, table `figures` in graph.db

Figures are only ever shown for clauses an answer actually cites, so nothing is guessed.
"""
from __future__ import annotations

import os
import re
import sqlite3

import pymupdf

from graphrag import config
from graphrag.corpus import CORPUS, spec_path
from graphrag.pdf_parser import ParsedSpec

CAPTION = re.compile(r"^Figure\s+([A-Z]?[\d.]+[A-Za-z]?(?:[-.]\d+[A-Za-z]?)*)\s*:\s*(.*)$")
HEADER_BAND, FOOTER_BAND = 58.0, 32.0
SCHEMA = """CREATE TABLE IF NOT EXISTS figures (
    spec TEXT, number TEXT, caption TEXT, node_id TEXT, page INTEGER, path TEXT, width INTEGER, height INTEGER,
    PRIMARY KEY (spec, number));
CREATE INDEX IF NOT EXISTS idx_figures_node ON figures(node_id);"""


def _lines(page: pymupdf.Page) -> list[dict]:
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            text = "".join(s["text"] for s in l["spans"]).strip()
            if text:
                main = max(l["spans"], key=lambda s: len(s["text"].strip()))
                out.append({"rect": pymupdf.Rect(l["bbox"]), "text": text, "font": main["font"], "size": main["size"]})
    return out


def _is_body_paragraph(line: dict, content_w: float) -> bool:
    f = line["font"].lower()
    return (("times" in f or "roman" in f) and 9.4 <= line["size"] <= 11.2
            and line["rect"].width > 0.55 * content_w)


def extract_spec(spec: str, pdf: str, out_dir: str) -> list[dict]:
    doc = pymupdf.open(pdf)
    os.makedirs(out_dir, exist_ok=True)
    found = []
    for pno in range(doc.page_count):
        page = doc[pno]
        if page.rotation:
            continue
        lines = _lines(page)
        caps = [l for l in lines if "bold" in l["font"].lower() and CAPTION.match(l["text"])]
        if not caps:
            continue
        H, W = page.rect.height, page.rect.width
        left, right = 40.0, W - 40.0
        content_w = right - left
        drawings = [pymupdf.Rect(d["rect"]) for d in page.get_drawings()]
        images = [pymupdf.Rect(r) for info in page.get_images(full=True) for r in page.get_image_rects(info[0])]
        for cap in caps:
            m = CAPTION.match(cap["text"])
            number, caption = m.group(1).rstrip("."), m.group(2).strip()
            bottom = cap["rect"].y0 - 2
            top = HEADER_BAND
            for l in lines:                                   # last full-width paragraph above the caption
                if l["rect"].y1 <= bottom and l is not cap and _is_body_paragraph(l, content_w):
                    top = max(top, l["rect"].y1 + 3)
                if l is not cap and CAPTION.match(l["text"]) and l["rect"].y1 <= bottom and "bold" in l["font"].lower():
                    top = max(top, l["rect"].y1 + 3)          # previous figure's caption on the same page
            src_page, src_lines, src_draw, src_img = page, lines, drawings, images
            if not any(r.y1 <= bottom + 2 and r.y0 >= top - 2 for r in drawings + images) \
                    and cap["rect"].y0 < HEADER_BAND + 45 and pno > 0:
                # caption at the top of a page: the figure is the full drawing on the previous page
                src_page = doc[pno - 1]
                if src_page.rotation:
                    continue
                src_lines = _lines(src_page)
                src_draw = [pymupdf.Rect(d["rect"]) for d in src_page.get_drawings()]
                src_img = [pymupdf.Rect(r) for info in src_page.get_images(full=True)
                           for r in src_page.get_image_rects(info[0])]
                bottom = src_page.rect.height - FOOTER_BAND
                top = HEADER_BAND
                for l in src_lines:
                    if l["rect"].y1 <= bottom and _is_body_paragraph(l, content_w):
                        top = max(top, l["rect"].y1 + 3)
                # only paragraphs above the drawing count; the drawing must lie below `top`
                first = min((r.y0 for r in src_draw + src_img if r.y0 >= top - 2), default=None)
                if first is None:
                    continue
            # short last lines of the paragraph above the drawing are text too
            inside = [r for r in src_draw + src_img if r.y0 >= top - 2 and r.y1 <= bottom + 2]
            if inside:
                first_draw = min(r.y0 for r in inside)
                for l in src_lines:
                    f = l["font"].lower()
                    # any body-size text line above the first drawn shape is paragraph text, not a label
                    # (left-aligned: diagram labels are centred over the drawing)
                    if (("times" in f or "roman" in f) and 9.4 <= l["size"] <= 11.2
                            and l["rect"].x0 < left + 80
                            and l["rect"].y1 > top - 1 and l["rect"].y1 <= first_draw + 1):
                        top = max(top, l["rect"].y1 + 3)
            if bottom - top < 30:
                continue
            band = pymupdf.Rect(left - 25, top, right + 25, bottom)
            Hs = src_page.rect.height
            parts = [r for r in src_draw + src_img if r.intersects(band) and r.height < Hs * 0.95]
            parts += [l["rect"] for l in src_lines if l["rect"].intersects(band) and l is not cap]
            if not any(r for r in src_draw + src_img if r.intersects(band)):
                continue                                      # no drawing at all: caption of a text "figure"
            region = pymupdf.Rect(parts[0])
            for r in parts[1:]:
                region |= r
            region = (region & band) + (-6, -6, 6, 6)
            region &= src_page.rect
            if region.height < 25 or region.width < 40:
                continue
            fname = re.sub(r"[^0-9A-Za-z.\-]", "_", number) + ".png"
            path = os.path.join(out_dir, fname)
            pix = src_page.get_pixmap(clip=region, dpi=144, alpha=False)
            pix.save(path)
            found.append({"spec": spec, "number": number, "caption": caption, "page": src_page.number + 1,
                          "path": path, "width": pix.width, "height": pix.height})
    return found


def _clause_of(parsed: ParsedSpec) -> dict[str, str]:
    """figure number -> node_id of the clause whose text holds its caption."""
    out = {}
    for c in parsed.clauses:
        for p in c.paragraphs:
            m = re.match(r"\[Figure\s+([A-Z]?[\d.]+[A-Za-z]?(?:[-.]\d+[A-Za-z]?)*)\s*:", p)
            if m:
                out.setdefault(m.group(1).rstrip("."), c.node_id)
    return out


def build_all(db_path: str | None = None) -> dict[str, int]:
    db_path = db_path or config.store_file("graph.db")
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    con.execute("DELETE FROM figures")
    counts = {}
    for e in CORPUS:
        parsed_path = os.path.join(config.store_file("parsed"), f"{e.spec}.json")
        mapping = _clause_of(ParsedSpec.from_json(parsed_path)) if os.path.exists(parsed_path) else {}
        figs = extract_spec(e.spec, spec_path(e), os.path.join(config.store_file("figures"), e.spec))
        rows = []
        for f in figs:
            node = mapping.get(f["number"])
            if node is None:                                   # fall back to the numbered clause prefix
                base = re.split(r"[-]", f["number"])[0]
                parts = base.split(".")
                node = f"{e.spec}:{'.'.join(parts[:-1])}" if len(parts) > 1 else None
            rows.append((e.spec, f["number"], f["caption"], node, f["page"], f["path"], f["width"], f["height"]))
        con.executemany("INSERT OR REPLACE INTO figures VALUES (?,?,?,?,?,?,?,?)", rows)
        counts[e.spec] = len(rows)
        print(f"  TS {e.spec}: {len(rows)} figures", flush=True)
    con.commit()
    con.close()
    return counts


def figures_for(node_ids: list[str], db_path: str | None = None, limit: int = 2) -> list[dict]:
    """Figures belonging to the given clauses (in that order), at most ``limit``."""
    if not node_ids:
        return []
    db_path = db_path or config.store_file("graph.db")
    con = sqlite3.connect(db_path)
    try:
        out = []
        for nid in node_ids:
            for spec, number, caption, node, page, path, w, h in con.execute(
                    "SELECT * FROM figures WHERE node_id = ? ORDER BY page", (nid,)):
                if os.path.exists(path):
                    out.append({"spec": spec, "number": number, "caption": caption, "node_id": node,
                                "page": page, "path": path, "width": w, "height": h})
                if len(out) >= limit:
                    return out
        return out
    except sqlite3.OperationalError:          # figures not extracted yet
        return []
    finally:
        con.close()


if __name__ == "__main__":
    print("Extracting figures …")
    c = build_all()
    print(f"Done: {sum(c.values())} figures -> {config.store_file('figures')}")
