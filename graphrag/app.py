"""
Graph-RAG chatbot (Gradio) with persistent chat sessions (SQLite).

    python -m graphrag.app                  # http://127.0.0.1:7860
    python -m graphrag.app --no-dense       # BM25-only seeds (no torch / ChromaDB)
    python -m graphrag.app --no-llm         # retrieval only: shows evidence instead of an answer

Layout
  sidebar   new chat, saved sessions, rename / delete / export, retrieval settings
  centre    chat; follow-ups are rewritten into standalone questions using the history
  right     evidence for the selected answer: clauses, reference chains, boundary notices
Every turn is stored in graphrag_store/chat.db with its evidence and grounding
metadata; thumbs up/down are stored as ratings.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import tempfile
import threading
import time
from html import escape as _html

import gradio as gr

from graphrag import config
from graphrag.chat_store import ChatStore

CONDENSE_SYSTEM = ("Rewrite the user's latest message as a standalone question about 3GPP specifications, "
                   "resolving pronouns and references using the conversation. Keep technical terms exact. "
                   "If it is already standalone, return it unchanged. Output only the question.")

# (short chip label, full question asked on click)
TRY = [
    ("UE authentication at 5GS registration", "How is the UE authenticated during 5GS initial registration?"),
    ("SUCI construction & protection schemes",
     "How is the SUCI constructed from the SUPI and which protection schemes conceal it?"),
    ("Accepting a NAS Security Mode Command",
     "What does the UE do when it accepts a NAS SECURITY MODE COMMAND message?"),
    ("KAUSF / XRES* derivation in 5G AKA",
     "How does the home network derive KAUSF and XRES* for a 5G AKA authentication vector?"),
]

EXAMPLES = [
    "How is the UE authenticated during 5GS initial registration?",
    "How is the SUCI constructed from the SUPI and which protection schemes conceal it?",
    "What does the UE do when it accepts a NAS SECURITY MODE COMMAND message?",
    "How does the home network derive KAUSF and XRES* for a 5G AKA authentication vector?",
]

# Reading-friendly system fonts (what most chat apps use): Segoe UI on Windows,
# Calibri as fallback, San Francisco on macOS, Roboto on Android/Linux.
FONT_STACK = ['"Segoe UI"', "Calibri", "-apple-system", "BlinkMacSystemFont", "system-ui",
              "Roboto", '"Helvetica Neue"', "Arial", "sans-serif"]
MONO_STACK = ["Consolas", '"Cascadia Mono"', "Menlo", "monospace"]

# Accent palettes inspired by 3GPP branding (choose with --accent or GRAPHRAG.ACCENT):
#   cyan   "Cyan Wave" #38BDF8 (3GPP 6G / network accent)   (default)
#   green  emerald / 5G signal green: "go", reliability
#   red    3GPP crimson lettering: bold, decisive
#   navy   3GPP logo arc: calm, institutional
# fill/hover/on = primary button + selected-item colours and their text colour
# (light cyan needs dark text for contrast; the darker accents use white).
ACCENTS = {
    "cyan":  dict(c50="#f0f9ff", c100="#e0f2fe", c200="#bae6fd", c300="#7dd3fc", c400="#38bdf8",
                  c500="#0ea5e9", c600="#0284c7", c700="#0369a1", c800="#075985", c900="#0c4a6e",
                  c950="#082f49", fill="#38bdf8", hover="#0ea5e9", on="#0b111e",
                  tile="#38bdf8", eye="#0b111e"),
    "green": dict(c50="#ecfdf5", c100="#d1fae5", c200="#a7f3d0", c300="#6ee7b7", c400="#34d399",
                  c500="#10b981", c600="#059669", c700="#047857", c800="#065f46", c900="#064e3b",
                  c950="#022c22", fill="#047857", hover="#065f46", on="#ffffff",
                  tile="#047857", eye="#047857"),
    "red":   dict(c50="#fef2f2", c100="#fee2e2", c200="#fecaca", c300="#fca5a5", c400="#f87171",
                  c500="#ef4444", c600="#dc2626", c700="#b91c1c", c800="#991b1b", c900="#7f1d1d",
                  c950="#450a0a", fill="#b91c1c", hover="#991b1b", on="#ffffff",
                  tile="#b91c1c", eye="#b91c1c"),
    "navy":  dict(c50="#f1f5fb", c100="#e1e9f5", c200="#c3d3ea", c300="#97b2d9", c400="#6489c2",
                  c500="#3e66a8", c600="#2b4e8c", c700="#213f73", c800="#1b335e", c900="#16294b",
                  c950="#0e1a33", fill="#213f73", hover="#1b335e", on="#ffffff",
                  tile="#213f73", eye="#213f73"),
}
DEFAULT_ACCENT = "cyan"


def make_theme(accent: str):
    a = ACCENTS[accent]
    hue = gr.themes.Color(name=f"accent_{accent}", **{k: v for k, v in a.items() if k[0] == "c" and k[1:].isdigit()})
    return gr.themes.Soft(primary_hue=hue, secondary_hue=hue, neutral_hue=gr.themes.colors.slate,
                          font=FONT_STACK, font_mono=MONO_STACK, text_size=gr.themes.sizes.text_md).set(
        body_text_size="15px",
        button_primary_background_fill=a["fill"], button_primary_background_fill_hover=a["hover"],
        button_primary_text_color=a["on"], button_primary_text_color_hover=a["on"],
        button_primary_background_fill_dark=a["fill"], button_primary_background_fill_hover_dark=a["hover"],
        button_primary_text_color_dark=a["on"],
        checkbox_label_background_fill_selected=a["fill"], checkbox_label_text_color_selected=a["on"],
        checkbox_background_color_selected=a["c700"], slider_color=a["c600"],
        link_text_color=a["c700"],
    )


# Ombre stops per accent: light -> accent -> deep, drawn at a slight diagonal.
OMBRE = {
    "cyan":  ("#67e8f9", "#38bdf8", "#0ea5e9", "rgba(14,165,233,.35)"),
    "green": ("#10b981", "#047857", "#065f46", "rgba(4,120,87,.35)"),
    "red":   ("#ef4444", "#b91c1c", "#991b1b", "rgba(185,28,28,.35)"),
    "navy":  ("#3e66a8", "#213f73", "#16294b", "rgba(33,63,115,.35)"),
}


# ── Dark "Cyan Wave" mode (3GPP-inspired telecom palette) ───────────────────
DARK = dict(canvas="#0B111E", sidebar="#090E1A", surface="#141D2F", surface_hover="#19243A",
            inset="#0F172A", border="#1E293B", border_strong="#283548",
            text="#E2E8F0", muted="#94A3B8", accent="#38BDF8", accent_hover="#7DD3FC",
            crimson="#F87171", green="#4ADE80")


def make_dark_theme():
    d = DARK
    t = gr.themes.Base(primary_hue=gr.themes.colors.sky, secondary_hue=gr.themes.colors.slate,
                       neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_md,
                       font=FONT_STACK, font_mono=MONO_STACK, text_size=gr.themes.sizes.text_md)
    pairs = dict(
        body_background_fill=d["canvas"], background_fill_primary=d["surface"],
        background_fill_secondary=d["inset"], border_color_primary=d["border"],
        block_border_color=d["border"], block_background_fill=d["surface"],
        block_label_background_fill=d["surface"], block_label_text_color=d["muted"],
        block_title_text_color=d["muted"],
        body_text_color=d["text"], body_text_color_subdued=d["muted"],
        button_primary_background_fill=d["accent"], button_primary_background_fill_hover=d["accent_hover"],
        button_primary_text_color=d["canvas"], button_primary_text_color_hover=d["canvas"],
        button_secondary_background_fill=d["surface"], button_secondary_background_fill_hover=d["border"],
        button_secondary_border_color=d["border_strong"], button_secondary_text_color=d["text"],
        button_cancel_background_fill="#3B1A1F", button_cancel_text_color=d["crimson"],
        input_background_fill=d["inset"], input_border_color=d["border"],
        input_border_color_focus=d["accent"], input_placeholder_color=d["muted"],
        checkbox_label_background_fill=d["surface"], checkbox_label_text_color=d["text"],
        checkbox_label_background_fill_selected=d["accent"], checkbox_label_text_color_selected=d["canvas"],
        checkbox_background_color=d["inset"], checkbox_background_color_selected=d["accent"],
        checkbox_border_color=d["border_strong"], slider_color=d["accent"],
        link_text_color=d["accent"], code_background_fill=d["inset"],
        color_accent_soft=d["surface_hover"], table_border_color=d["border"],
    )
    # same values for light and dark variants, so the look never falls back to white
    return t.set(body_text_size="15px", **pairs, **{f"{k}_dark": v for k, v in pairs.items()})


def dark_css() -> str:
    d = DARK
    return f"""
.gradio-container, body {{background: {d['canvas']} !important; color: {d['text']} !important;}}
.sidebar {{background: {d['sidebar']} !important; border-color: {d['border']} !important;}}
.sidebar .block, .sidebar .form {{background: transparent !important; border-color: {d['border']} !important;}}

/* history cards: elevated slate surfaces instead of white */
.hist-card {{background: {d['surface']} !important; border: 1px solid {d['border']} !important;}}
.hist-card:hover {{border-color: {d['accent']} !important; background: {d['surface_hover']} !important;}}
.hist-card.active {{background: {d['surface_hover']} !important; border-color: rgba(56,189,248,.55) !important;}}
.hist-card.active::before {{background: {d['accent']} !important;}}
.hist-title {{color: {d['text']} !important;}}
.hist-meta {{color: {d['muted']} !important;}}
.hist-pill {{background: rgba(56,189,248,.12) !important; color: {d['accent']} !important;
            border: 1px solid rgba(56,189,248,.30) !important;}}
.hist-icon {{color: {d['muted']} !important;}}
.hist-icon:hover {{background: {d['border']} !important; color: {d['text']} !important;}}
.hist-heading {{color: {d['muted']} !important;}}
.hist-empty {{color: {d['muted']} !important;}}
.hist-confirm {{color: {d['crimson']} !important;}}
.hist-card input, .hist-card textarea {{background: {d['inset']} !important; color: {d['text']} !important;}}

/* chat panel */
[data-testid="chatbot"], .bubble-wrap {{background: {d['inset']} !important; border-color: {d['border']} !important;
                                        border-radius: 12px !important;}}
.message {{color: {d['text']} !important;}}
.bot-row .message, .bot-row .bubble {{background: {d['surface']} !important; border-color: {d['border']} !important;}}
.user-row .message, .user-row .bubble {{background: #16324A !important; border-color: rgba(56,189,248,.35) !important;}}
.message code {{background: {d['inset']} !important; color: {d['accent_hover']} !important;}}
.message sub {{color: {d['muted']} !important; opacity: 1 !important;}}
.spec-badge {{font-family: Consolas, "Cascadia Mono", monospace; font-size: 13px; padding: 2px 8px; margin: 3px;
              display: inline-block; border-radius: 6px; color: {d['accent']};
              background: rgba(56,189,248,.10); border: 1px solid rgba(56,189,248,.30);}}

/* "Try" pills: wrap cleanly, no horizontal scrollbar */
#try-row .gallery {{flex-wrap: wrap !important; overflow-x: visible !important; gap: 8px !important;
                   max-height: 84px; overflow-y: auto !important; scrollbar-width: thin;}}
#try-row .gallery-item {{background: {d['surface']} !important; border: 1px solid {d['border']} !important;
                         color: #CBD5E1 !important; border-radius: 9999px !important;
                         padding: 5px 14px !important; white-space: nowrap !important;}}
#try-row .gallery-item:hover {{border-color: {d['accent']} !important; color: {d['accent']} !important;}}
#try-row .label {{color: {d['accent']} !important;}}

/* accordions (Export, Retrieval settings) */
.sidebar button.label-wrap, .sidebar .accordion {{background: {d['surface']} !important; color: {d['text']} !important;
                                                  border-color: {d['border']} !important; border-radius: 8px !important;}}

/* settings cards, date picker */
.settings-card {{background: {d['surface']} !important; border-color: {d['border']} !important;}}
#date-pick input {{background: {d['inset']} !important; color: {d['text']} !important;
                   border-color: {d['border']} !important;}}
#evidence-panel summary sup {{color: {d['accent']} !important;}}

/* evidence drawer */
#evidence-panel, #evidence-panel * {{color: {d['text']};}}
#evidence-panel h3, #evidence-panel h4 {{color: {d['accent']} !important;}}
#evidence-panel summary b {{color: {d['accent']} !important;}}
#evidence-panel small, #evidence-panel em {{color: {d['muted']} !important;}}
#evidence-panel code {{background: {d['inset']} !important; color: {d['accent_hover']} !important;
                       border: 1px solid {d['border']};}}

/* Gemini-style sidebar (dark) */
.tint-btn {{color: {d['accent']} !important; background: rgba(56,189,248,.10) !important;
            border-color: rgba(56,189,248,.35) !important;}}
.tint-btn:hover {{background: rgba(56,189,248,.20) !important; border-color: {d['accent']} !important;}}
.hist-item {{background: transparent !important; border: none !important;}}
.hist-item:hover {{background: {d['surface']} !important;}}
.hist-item.active {{background: {d['surface_hover']} !important;}}
.hist-item.active .hist-title {{color: {d['accent']} !important;}}
.hist-item .hist-title {{color: {d['text']} !important;}}
.hist-group {{color: {d['muted']} !important; opacity: 1;}}
.icon-btn:hover {{background: {d['surface']} !important;}}
#date-filter {{background: {d['inset']} !important; border-color: {d['border']} !important;}}
#date-filter input {{background: transparent !important; border: none !important;}}
#filter-bar .filter-label {{color: {d['muted']} !important; opacity: 1;}}
#composer {{background: {d['surface']} !important; border-color: {d['border']} !important;}}
#composer textarea {{color: {d['text']} !important;}}
* {{scrollbar-color: {d['border']} transparent;}}
::-webkit-scrollbar-thumb {{background: {d['border']} !important;}}
::-webkit-scrollbar-thumb:hover {{background: {d['accent']} !important;}}
::-webkit-scrollbar-track {{background: {d['sidebar']} !important;}}
"""


FORCE_DARK_JS = "() => { document.body.classList.add('dark'); document.documentElement.classList.add('dark'); }"

# Empty-state: spec numbers as monospace badges
SPECS = ["24.501", "23.502", "33.501", "23.501", "23.003", "24.008", "38.331"]
PLACEHOLDER_DARK = ("**Ask about the Release 18 specifications**\n\n"
                    + " ".join(f'<span class="spec-badge">TS {s}</span>' for s in SPECS))


def accent_css(accent: str) -> str:
    a = ACCENTS[accent]
    light, mid, deep, glow = OMBRE[accent]
    grad = f"linear-gradient(120deg, {light} 0%, {mid} 50%, {deep} 100%)"
    return f"""
#evidence-panel summary b {{color: {a['c700']};}}
#evidence-panel h4 {{color: {a['c800']};}}

/* ombre on primary buttons: the gradient slides toward the deep end on hover */
.gradio-container button.primary {{
    background: {grad} !important; background-size: 200% 100% !important;
    background-position: 0% 50% !important; border: none !important; color: {a['on']} !important;
    box-shadow: 0 1px 3px {glow} !important;
    transition: background-position .45s ease, box-shadow .25s ease, transform .15s ease !important;
}}
.gradio-container button.primary:hover {{
    background-position: 100% 50% !important; box-shadow: 0 4px 14px {glow} !important;
}}
.gradio-container button.primary:active {{transform: translateY(1px);}}

/* ── history cards (accent bar, pills) ── */
.hist-card.active {{border-color: {a['c300']} !important; background: {a['c50']} !important;}}
.hist-card.active::before {{background: {mid};}}
.hist-pill {{border-color: {a['c200']}; background: {a['c50']}; color: {a['c700']};}}
.hist-heading {{color: {a['c700']};}}

/* same ombre on selected items (current chat, chosen mode) */
.gradio-container label:has(input[type=radio]:checked) {{
    background: {grad} !important; background-size: 200% 100% !important;
    color: {a['on']} !important; border-color: transparent !important;
    box-shadow: 0 1px 3px {glow} !important;
}}
"""


def make_favicon(accent: str) -> str:
    """Robot face on an accent-coloured tile; written next to the static assets."""
    a = ACCENTS[accent]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="14" fill="{a['tile']}"/>
  <line x1="32" y1="9" x2="32" y2="17" stroke="#ffffff" stroke-width="3" stroke-linecap="round"/>
  <circle cx="32" cy="8" r="3.5" fill="#ffffff"/>
  <rect x="8" y="28" width="5" height="12" rx="2.5" fill="#ffffff" opacity="0.85"/>
  <rect x="51" y="28" width="5" height="12" rx="2.5" fill="#ffffff" opacity="0.85"/>
  <rect x="12" y="17" width="40" height="34" rx="10" fill="#ffffff"/>
  <circle cx="24" cy="32" r="5" fill="{a['eye']}"/>
  <circle cx="40" cy="32" r="5" fill="{a['eye']}"/>
  <circle cx="25.5" cy="30.5" r="1.6" fill="#ffffff"/>
  <circle cx="41.5" cy="30.5" r="1.6" fill="#ffffff"/>
  <rect x="24" y="42" width="16" height="3.5" rx="1.75" fill="{a['eye']}"/>
</svg>
"""
    svg_path = os.path.join(os.path.dirname(__file__), "static", f"favicon-{accent}.svg")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)
    # PNG copy: every browser accepts PNG tab icons (SVG at /favicon.ico is not reliable).
    png_path = svg_path[:-4] + ".png"
    try:
        import pymupdf
        page = pymupdf.open(stream=svg.encode(), filetype="svg")[0]
        page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=True).save(png_path)   # 128 x 128
        return png_path
    except Exception:
        return svg_path


def favicon_head(path: str) -> str:
    """Explicit icon link with a content hash, so browsers drop a cached (Gradio default) icon."""
    import hashlib
    with open(path, "rb") as f:
        v = hashlib.sha1(f.read()).hexdigest()[:8]
    typ = "image/png" if path.endswith(".png") else "image/svg+xml"
    return (f'<link rel="icon" type="{typ}" href="/favicon.ico?v={v}">'
            f'<link rel="shortcut icon" href="/favicon.ico?v={v}">'
            f'<link rel="apple-touch-icon" href="/favicon.ico?v={v}">')


CSS = """
body, .gradio-container, .gradio-container * {
    font-family: "Segoe UI", Calibri, -apple-system, BlinkMacSystemFont, system-ui, Roboto,
                 "Helvetica Neue", Arial, sans-serif;
}
.gradio-container code, .gradio-container pre, .gradio-container code * {
    font-family: Consolas, "Cascadia Mono", Menlo, monospace !important;
    font-size: 0.92em;
}
/* chat messages: comfortable size and line spacing for long technical answers */
.message, .message * , .bubble-wrap .prose {font-size: 15.5px !important; line-height: 1.6 !important;}
.message p {margin: 0 0 0.6em 0;}
.message sub {font-size: 12px; opacity: 0.7;}
#evidence-panel, #evidence-panel * {font-size: 14px; line-height: 1.55;}
#evidence-panel h3 {font-size: 18px; font-weight: 600;}
#evidence-panel h4 {font-size: 15px; font-weight: 600; margin-top: 14px;}
#evidence-panel {max-height: 78vh; overflow-y: auto;}
.session-list label {white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
footer {display: none !important;}

/* ── history: one card per chat ─────────────────────────────────────── */
.hist-heading {font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
               margin: 10px 2px 2px 2px;}
.hist-empty {font-size: 13px; color: #94a3b8; padding: 4px 2px;}
.hist-card {position: relative; border: 1px solid #e2e8f0 !important; border-radius: 10px !important;
            background: #ffffff !important; padding: 4px 6px 6px 12px !important; gap: 0 !important;
            margin-bottom: 6px; transition: border-color .2s, background .2s;}
.hist-card:hover {border-color: #cbd5e1 !important;}
.hist-card::before {content: ""; position: absolute; left: 0; top: 8px; bottom: 8px; width: 3px;
                    border-radius: 3px; background: transparent;}
.hist-row {flex-wrap: nowrap !important; gap: 2px !important; align-items: center;}
.hist-title {display: block !important; text-align: left !important; justify-content: flex-start !important;
             white-space: nowrap !important; overflow: hidden !important; text-overflow: ellipsis !important;
             background: transparent !important; border: none !important; box-shadow: none !important;
             padding: 4px 2px !important; font-weight: 600 !important; font-size: 14px !important;
             color: #0f172a !important; min-width: 0 !important;}
.hist-icon {background: transparent !important; border: none !important; box-shadow: none !important;
            padding: 2px !important; font-size: 13px !important; opacity: 0; transition: opacity .15s;}
.hist-card:hover .hist-icon, .hist-card.active .hist-icon, .hist-icon.show {opacity: .8;}
.hist-icon:hover {opacity: 1 !important; background: #f1f5f9 !important;}
.hist-meta {font-size: 11.5px; color: #64748b; padding: 0 2px; display: flex; align-items: center;
            gap: 5px; flex-wrap: wrap;}
.hist-pill {display: inline-block; border: 1px solid #e2e8f0; border-radius: 6px; padding: 0 6px;
            font-size: 11px; line-height: 17px;}
.hist-confirm {font-size: 13px; color: #b91c1c; padding: 6px 2px 4px 2px;}
.hist-card .hist-row button {min-width: 0 !important;}
.hist-row .hist-title {flex: 1 1 0 !important;}
.hist-row .hist-icon {flex: 0 0 26px !important; width: 26px !important; max-width: 26px !important;}
#try-row button, #try-row .gallery-item {font-size: 12.5px !important; padding: 3px 10px !important;}
#try-row .gallery {flex-wrap: nowrap !important; overflow-x: auto; gap: 6px !important;
                   scrollbar-width: thin; padding-bottom: 2px;}
#try-row .gallery-item {flex: 0 0 auto !important; white-space: nowrap !important;}
.hist-icon {color: #64748b !important;}
/* ── layout: use the full window; reserve room only for sidebars that are open ── */
.gradio-container .main {max-width: none !important; padding-left: 0 !important; padding-right: 0 !important;}
.sidebar-parent {padding-left: 28px !important; padding-right: 28px !important;
                 transition: padding .25s ease !important;}
.sidebar-parent:has(.sidebar.open:not(.right)) {padding-left: 328px !important;}
.sidebar-parent:has(.sidebar.right.open) {padding-right: 468px !important;}

/* ── the robot "speaks": avatar beside each answer, bubble tail pointing at it ── */
.bot-row .avatar-container {width: 44px !important; height: 44px !important; flex: 0 0 44px !important;
                            border-radius: 11px !important; padding: 0 !important; overflow: hidden;
                            align-self: flex-start; margin-top: 2px; position: sticky !important; top: 8px;
                            z-index: 2;}
.bot-row .avatar-container img, .bot-row .avatar-image {width: 100% !important; height: 100% !important;
        object-fit: cover !important; border-radius: 11px !important; padding: 0 !important; margin: 0 !important;}
.bot-row .avatar-container {box-shadow: 0 0 12px rgba(56,189,248,.40);}
.bot-row .message {position: relative; overflow: visible !important;}
.bot-row .message::before {content: ""; position: absolute; left: -8px; top: 14px; width: 14px; height: 14px;
                           transform: rotate(45deg); background: inherit; border-left: inherit;
                           border-bottom: inherit; border-radius: 0 0 0 3px;}
#llm-status {font-size: 13px; line-height: 1.5;}

/* ── per-question delete (no "clear chat") ── */
#chatbot button[aria-label="Clear"] {display: none !important;}
#qdel-trigger {display: none !important;}
#chatbot .user-row {position: relative !important; overflow: visible !important;}
.q-del {position: absolute; left: -34px; top: 50%; transform: translateY(-50%); width: 28px; height: 28px;
        display: inline-flex; align-items: center; justify-content: center; border-radius: 8px; cursor: pointer;
        background: transparent; border: none; color: #94a3b8; opacity: 0; transition: opacity .15s, color .15s;}
#chatbot .user-row:hover .q-del, .q-del:focus-visible {opacity: 1;}
.q-del:hover {color: #f87171; background: rgba(248,113,113,.12);}
#qdel-bar {align-items: center !important; gap: 10px !important; border: 1px solid rgba(248,113,113,.45);
           background: rgba(248,113,113,.08); border-radius: 12px; padding: 6px 10px !important;}
#qdel-bar .qdel-text {font-size: 14px;}
#qdel-bar > div:has(.qdel-text) {flex: 1 1 auto !important;}

/* date picker internals: text box shrinks so the calendar icon is never clipped */
#date-pick {padding: 4px 6px !important;}
#date-pick .timebox {display: flex !important; align-items: center !important; gap: 4px !important;}
#date-pick input.time {flex: 1 1 auto !important; min-width: 0 !important; width: auto !important;}
#date-pick button.calendar {flex: 0 0 32px !important; padding: 5px !important;}
#date-filter > div:first-child {flex: 1 1 auto !important; min-width: 0 !important;}

/* ── settings screen ── */
#settings-head {align-items: center !important; justify-content: space-between !important; margin: 4px 0 8px 0;}
#settings-head .settings-title {font-size: 22px; font-weight: 650;}
#back-btn {flex: 0 0 auto !important; padding: 6px 14px !important;}
#settings-cards {gap: 18px !important; align-items: flex-start !important;}
.settings-card {border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px 18px !important;}
.settings-card .card-title {font-size: 16px; font-weight: 650;}
.settings-card .card-sub {font-size: 12.5px; opacity: .7; margin: 2px 0 6px 0;}

/* ── evidence drawer: highlighted source card (clicked citation) ── */
#evidence-panel blockquote {border-left: 3px solid #38bdf8; background: rgba(56,189,248,.10);
                            margin: 10px 0 14px 0; padding: 10px 14px; border-radius: 0 10px 10px 0;}
@keyframes evflash {0% {background: rgba(56,189,248,.38);} 100% {background: transparent;}}
#evidence-panel details.ev-flash {animation: evflash 1.8s ease-out; border-radius: 8px;}
#evidence-panel details {scroll-margin-top: 12px;}
#evidence-panel summary sup {font-size: 10.5px; padding: 0 5px; border-radius: 999px; margin-right: 4px;
                             background: rgba(56,189,248,.15); color: #0284c7;}

/* ── room below the newest answer so its question can scroll to the top (like ChatGPT) ── */
body.rag-generating .bubble-wrap .message-wrap {padding-bottom: calc(100vh - 470px) !important;}

/* ── composer: text box + round arrow button ── */
#composer {align-items: center !important; gap: 10px !important; flex-wrap: nowrap !important;}
#composer textarea {min-height: 46px !important; padding: 12px 14px !important; border-radius: 12px !important;}
#send-btn {flex: 0 0 46px !important; width: 46px !important; min-width: 46px !important; max-width: 46px !important;
           height: 46px !important; padding: 0 !important; border-radius: 50% !important;
           font-size: 20px !important; line-height: 1 !important; align-self: center !important;}

/* ── numbered reference markers (ChatGPT / Gemini style) ── */
.message sup {display: inline-block; min-width: 1.45em; height: 1.45em; line-height: 1.45em !important;
              padding: 0 4px; margin-left: 2px; border-radius: 999px; font-size: 11px !important;
              font-weight: 600; text-align: center; vertical-align: 0.35em;
              background: rgba(56,189,248,.14); color: #0284c7; border: 1px solid rgba(56,189,248,.35);}
.dark .message sup {color: #38bdf8;}
.message ol li, .message ul li {margin: 2px 0;}
#try-row {margin-top: 2px;}
#app-header {display: flex; align-items: center; gap: 12px; padding: 4px 0 2px 0;}
#app-header .app-logo {width: 44px; height: 44px; border-radius: 10px;
                       box-shadow: 0 0 14px rgba(56,189,248,.35);}
#app-header .app-title {font-size: 22px; font-weight: 650; letter-spacing: -0.01em;}
#app-header .app-status {font-size: 12px; opacity: .7; margin-top: 1px; white-space: nowrap;
                         overflow: hidden; text-overflow: ellipsis;}
#app-header > div {min-width: 0;}

/* ═══ Gemini-style sidebar ═══════════════════════════════════════════════ */
#side-top {align-items: center !important; justify-content: space-between !important; flex-wrap: nowrap !important;
           margin: 2px 0 6px 0;}
#side-top {justify-content: space-between !important;}
#side-top .side-brand {font-size: 17px; font-weight: 650; padding-left: 4px;}
.icon-btn {flex: 0 0 34px !important; width: 34px !important; min-width: 34px !important; max-width: 34px !important;
           height: 34px !important; padding: 0 !important; border-radius: 8px !important; background: transparent !important;
           border: none !important; box-shadow: none !important;}
.icon-btn img {width: 18px !important; height: 18px !important; margin: 0 !important;}
.icon-btn:hover {background: rgba(148,163,184,.14) !important;}
/* shared tinted button: cyan tint, cyan outline, cyan icon + text (New chat, Send, Back to chat) */
.tint-btn {background: rgba(56,189,248,.12) !important; color: #0369a1 !important;
           border: 1px solid rgba(56,189,248,.35) !important; box-shadow: none !important;
           border-radius: 10px !important; font-weight: 500 !important; font-size: 14.5px !important;
           gap: 8px !important; transition: background .15s ease, border-color .15s ease !important;}
.tint-btn img {width: 18px !important; height: 18px !important; margin: 0 !important;}
.tint-btn:hover {background: rgba(56,189,248,.22) !important; border-color: #38bdf8 !important;}
#newchat-btn {flex: 0 0 auto !important; width: auto !important; padding: 8px 14px !important;}
#back-btn {flex: 0 0 auto !important; padding: 8px 16px !important;}
#side-top {margin-bottom: 8px !important;}
/* History header + filter */
#hist-head {align-items: center !important; justify-content: space-between !important; flex-wrap: nowrap !important;
            margin-top: 4px;}
#hist-head > div:has(.hist-heading) {flex: 1 1 auto !important;}
#hist-head .hist-heading {margin: 0 0 0 4px !important; font-size: 12.5px; letter-spacing: .05em;}
#filter-bar {gap: 4px !important; margin: 2px 0 6px 0;}
#filter-bar .filter-label {font-size: 12px; opacity: .75; padding-left: 4px;}
#date-filter {border: 1px solid #cbd5e1; border-radius: 10px; padding: 0 4px 0 0 !important;
              align-items: center !important; flex-wrap: nowrap !important; gap: 0 !important;}
#date-filter:focus-within {border-color: #38bdf8 !important;}
#date-filter #date-pick, #date-filter .block {border: none !important; background: transparent !important;
                                             box-shadow: none !important;}
#date-filter #date-clear {flex-basis: 28px !important; width: 28px !important; min-width: 28px !important;
                          max-width: 28px !important; height: 28px !important;}
#date-filter #date-clear img {width: 15px !important; height: 15px !important;}
/* History rows: borderless single lines with hover / active states */
.hist-group {font-size: 11.5px; font-weight: 600; opacity: .6; margin: 12px 0 3px 10px;}
.hist-item {border: none !important; background: transparent !important; border-radius: 8px !important;
            padding: 1px 4px 1px 6px !important; margin: 0 0 1px 0 !important; gap: 0 !important;
            transition: background .15s ease;}
.hist-item:hover {background: rgba(148,163,184,.12) !important;}
.hist-item.active {background: rgba(56,189,248,.14) !important;}
.hist-item .hist-title {font-weight: 450 !important; font-size: 14px !important; padding: 7px 4px !important;}
.hist-item.active .hist-title {font-weight: 600 !important;}
/* edit / delete only take space on hover, so titles use the full row */
.hist-item .hist-icon {display: none !important; font-size: 12px !important;}
.hist-item:hover .hist-icon, .hist-item .hist-icon.show {display: inline-flex !important; opacity: .75;}
/* compact spacing: no gaps or padding around the HTML bits and rows */
.sidebar .block:has(.hist-group), .sidebar .block:has(.hist-heading), .sidebar .block:has(.side-brand),
.sidebar .block:has(.filter-label), .sidebar .block:has(.hist-empty) {padding: 0 !important; min-height: 0 !important;
        border: none !important; background: transparent !important;}
.sidebar .html-container {padding: 0 !important;}
.sidebar .column:has(> .hist-item), .sidebar .column:has(> div > .hist-item) {gap: 0 !important;}
.hist-item .hist-row {min-height: 0 !important;}
.hist-group {margin: 10px 0 2px 10px !important;}
/* filter button shows when a date filter is active */
#filter-btn.active {background: rgba(56,189,248,.18) !important; box-shadow: inset 0 0 0 1px rgba(56,189,248,.5) !important;}

/* ═══ input pill with the send button inside ═══════════════════════════ */
#composer {border: 1px solid #cbd5e1; border-radius: 14px; padding: 5px 6px 5px 4px !important;
           align-items: center !important; gap: 6px !important; background: #ffffff;}
#composer:focus-within {border-color: #38bdf8 !important;}
#composer textarea {border: none !important; box-shadow: none !important; background: transparent !important;
                    min-height: 40px !important; padding: 9px 10px !important;}
#composer .block, #composer .form {border: none !important; background: transparent !important; box-shadow: none !important;}
/* one box only: nothing inside the pill draws its own border, outline or focus glow (any browser) */
#composer textarea, #composer textarea:focus, #composer textarea:focus-visible, #composer label,
#composer .input-container, #composer .wrap, #composer .container {
    border: none !important; outline: none !important; box-shadow: none !important; background: transparent !important;}
#send-btn {flex: 0 0 38px !important; width: 38px !important; min-width: 38px !important; max-width: 38px !important;
           height: 38px !important; border-radius: 10px !important; font-size: 18px !important;
           border: none !important;}
#send-btn:focus-visible {outline: 2px solid #38bdf8 !important; outline-offset: 1px;}
#stop-btn {flex: 0 0 38px !important; width: 38px !important; min-width: 38px !important; max-width: 38px !important;
           height: 38px !important; border-radius: 10px !important; border: none !important;}
#stop-btn img {width: 18px !important; height: 18px !important; min-width: 18px !important; object-fit: contain !important;}
/* figures in answers: readable size, white card (3GPP drawings are black on white) */
#chatbot .bot-row .message img:not(.avatar-image) {max-width: min(100%, 860px) !important; width: auto !important;
        height: auto !important; max-height: 70vh !important; background: #ffffff; padding: 8px;
        border-radius: 10px; opacity: 1 !important; filter: none !important; margin: 6px 0 2px 0;}

/* ═══ a chat icon in front of every History title ═══════════════════════ */
.hist-item .hist-title::before {
    content: ""; display: inline-block; width: 15px; height: 15px; margin: 0 9px -2px 2px; flex: 0 0 15px;
    background: no-repeat center / 15px 15px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2394A3B8' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 12a8 8 0 0 1-11.6 7.1L4 20l1.1-4.3A8 8 0 1 1 21 12Z'/%3E%3C/svg%3E");}

/* ═══ slim scrollbars (no bright strip) ═════════════════════════════════ */
* {scrollbar-width: thin; scrollbar-color: #cbd5e1 transparent;}
::-webkit-scrollbar {width: 6px; height: 6px;}
::-webkit-scrollbar-track {background: transparent;}
::-webkit-scrollbar-thumb {background: #cbd5e1; border-radius: 9999px;}
::-webkit-scrollbar-thumb:hover {background: #38bdf8;}
"""


STATIC = os.path.join(os.path.dirname(__file__), "static")
LOGO_ICON = os.path.join(STATIC, "favicon-logo.png")     # 64 px tab icon (from the user's logo)
LOGO_UI = os.path.join(STATIC, "logo-128.png")           # header logo


def logo_data_uri() -> str:
    """Header logo inlined as a data URI (no static-file route needed)."""
    import base64
    if not os.path.exists(LOGO_UI):
        return ""
    with open(LOGO_UI, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


# Full chat name as a tooltip on hover (Gradio buttons have no tooltip option).
HEAD_JS = """<script>
(() => {
  const FIXED = {'newchat-btn': 'New chat', 'settings-btn': 'Settings', 'date-clear': 'Show all dates',
                 'send-btn': 'Send'};
  const setTitles = () => {
    document.querySelectorAll('.hist-title').forEach(b => {
      const t = (b.innerText || '').trim(); if (t && b.title !== t) b.title = t; });
    for (const [id, t] of Object.entries(FIXED)) {
      const el = document.getElementById(id); if (el && el.title !== t) el.title = t; }
    document.querySelectorAll('.bot-row .message sup').forEach(s => {
      if (!s.title) s.title = 'Show source ' + s.innerText.trim(); });
  };
  new MutationObserver(setTitles).observe(document.documentElement, {childList: true, subtree: true});
  document.addEventListener('DOMContentLoaded', setTitles);
  // A delete button on every question bubble (hover). Click -> hidden trigger with its position.
  const TRASH = '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" ' +
    'stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M8 6V4h8v2"/>' +
    '<path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6M14 11v6"/></svg>';
  const addDel = () => document.querySelectorAll('#chatbot .user-row').forEach(row => {
    if (row.querySelector(':scope > .q-del')) return;
    const b = document.createElement('button');
    b.className = 'q-del'; b.type = 'button'; b.title = 'Delete this question'; b.innerHTML = TRASH;
    b.addEventListener('click', e => {
      e.preventDefault(); e.stopPropagation();
      const rows = Array.from(document.querySelectorAll('#chatbot .user-row'));
      window.__qdel = String(rows.indexOf(row));
      const t = document.getElementById('qdel-trigger'); if (t) t.click();
    });
    row.prepend(b);
  });
  new MutationObserver(addDel).observe(document.documentElement, {childList: true, subtree: true});
  // Remember which citation number was clicked (read by the chatbot's select handler).
  document.addEventListener('click', e => {
    const sup = e.target.closest && e.target.closest('.bot-row .message sup');
    window.__citeNum = sup ? sup.innerText.trim() : '';
  }, true);
})();
</script>"""

QDEL_PICK_JS = ("(ids, chat, sid, w) => { const n = window.__qdel ?? ''; window.__qdel = ''; "
                "return [ids, chat, sid, String(n)]; }")

# Jump to the clicked citation's source in the evidence drawer: expand it, scroll to it, flash it.
GOTO_SOURCE_JS = """() => {
  const n = window.__gotoCite || ''; window.__gotoCite = '';
  if (!n) return;
  const go = () => {
    const sup = [...document.querySelectorAll('#evidence-panel summary sup')].find(s => s.innerText.trim() === n);
    if (!sup) return false;
    const det = sup.closest('details');
    det.open = true;
    det.scrollIntoView({behavior: 'smooth', block: 'start'});
    det.classList.remove('ev-flash'); void det.offsetWidth; det.classList.add('ev-flash');
    return true;
  };
  setTimeout(() => { if (!go()) setTimeout(go, 400); }, 150);
}"""

CITE_PICK_JS = ("(ids, c) => { const n = window.__citeNum || ''; window.__citeNum = ''; "
                "window.__gotoCite = n; return [ids, n]; }")


# Scroll the chat so the latest question and the *start* of its answer are at the top.
# Runs twice (after Gradio's own scroll-to-bottom has settled).
SCROLL_TO_ANSWER_JS = """() => {
  const go = () => {
    const users = document.querySelectorAll('.bubble-wrap .user-row');
    const target = users[users.length - 1] || document.querySelector('.bubble-wrap .bot-row');
    if (!target) return;
    let box = target.parentElement;
    while (box && !(box.scrollHeight > box.clientHeight + 4 && /(auto|scroll)/.test(getComputedStyle(box).overflowY)))
      box = box.parentElement;
    if (!box) return;
    const top = target.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop - 8;
    box.scrollTo({top: Math.max(0, top), behavior: 'smooth'});
  };
  setTimeout(go, 120); setTimeout(go, 450);
}"""

# While an answer is being generated, reserve room below it (class on <body>) so the question can
# sit at the top as the answer grows; remove the room when it is done so no blank area is left.
GEN_START_JS = SCROLL_TO_ANSWER_JS.replace("() => {", "() => { document.body.classList.add('rag-generating');", 1)
GEN_END_JS = SCROLL_TO_ANSWER_JS.replace("() => {", "() => { document.body.classList.remove('rag-generating');", 1)

def short_title(text: str, limit: int = 120) -> str:
    """Chat title from the first question: whole if it fits, else cut at a word with '…'."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def source_order(answer: str) -> list[str]:
    """Clause labels in the order their citation numbers appear (1, 2, 3 …), as in format_answer."""
    seen: list[str] = []
    for spec, cid in CITE_ONE.findall(answer or ""):
        label = f"{spec} #{cid}"
        if label not in seen:
            seen.append(label)
    return seen


ICON = {name: os.path.join(STATIC, f"icon-{name}.svg")
        for name in ("newchat", "settings", "filter", "filter-on", "clear", "send", "back", "stop")}


# Chat icon colour: every chat uses Cyan Wave (add colours here to vary them per chat)
ICON_COLOURS = ["#38BDF8"]


def icon_class(session_id: str) -> str:
    """Stable colour per chat, derived from its id."""
    try:
        n = int(session_id[:8], 16)
    except ValueError:
        n = sum(map(ord, session_id))
    return f"ic{n % len(ICON_COLOURS)}"


def icon_colour_css() -> str:
    """Chat-bubble icon in each colour, outlined with a soft tinted fill."""
    rules = []
    for i, c in enumerate(ICON_COLOURS):
        h = c.lstrip("#")
        svg = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
               f"fill='%23{h}' fill-opacity='.22' stroke='%23{h}' stroke-width='2' stroke-linecap='round' "
               "stroke-linejoin='round'%3E%3Cpath d='M21 12a8 8 0 0 1-11.6 7.1L4 20l1.1-4.3A8 8 0 1 1 21 12Z'/%3E%3C/svg%3E")
        rules.append(f'.hist-item.ic{i} .hist-title::before {{background-image: url("{svg}") !important;}}')
    return "\n".join(rules) + "\n"


def figures_md(figs: list[dict]) -> str:
    """Figures from the cited clauses, shown under the answer with their 3GPP caption."""
    if not figs:
        return ""
    from urllib.parse import quote
    out = ["", "", "**Figures**"]
    for f in figs:
        url = "/gradio_api/file=" + quote(f["path"].replace("\\", "/"), safe="/:")
        cap = md_escape(f"Figure {f['number']} (TS {f['spec']}) – {f['caption']}")
        out += ["", f"![{cap}]({url})", f"<sub>{cap}</sub>"]
    return "\n".join(out)


def show_chat():
    """Switch the main area back to the chat screen."""
    return gr.update(visible=True), gr.update(visible=False)


SPINNER = "◐◓◑◒"
CITE_GROUP = re.compile(r"(?:\s*\[\s*\d{2}\.\d{3}\s*#\s*[^\]\s,;]+\s*\])+")
CITE_ONE = re.compile(r"\[\s*(\d{2}\.\d{3})\s*#\s*([^\]\s,;]+)\s*\]")


def progress_md(done: list[str], current: str, elapsed: float, tick: int) -> str:
    """Live checklist shown while the robot works: finished steps ticked, current one animated."""
    lines = [f"✓ {d}" for d in done]
    if current:
        secs = f" · {elapsed:.0f}s" if elapsed >= 2 else ""
        lines.append(f"{SPINNER[tick % len(SPINNER)]} **{current}…**{secs}")
    else:
        lines.append(f"{SPINNER[tick % len(SPINNER)]} **Working…**")
    return "  \n".join(lines)


def format_answer(answer: str, items: list[dict]) -> str:
    """ChatGPT/Gemini-style references: each [24.501 #5.4.1] becomes a numbered marker,
    with a numbered Sources list at the end. Links are turned into plain text."""
    titles = {i["label"]: i.get("title", "") for i in items}
    numbers: dict[str, int] = {}

    def num(spec: str, cid: str) -> int:
        return numbers.setdefault(f"{spec} #{cid}", len(numbers) + 1)

    def markers(m: re.Match) -> str:
        nums = list(dict.fromkeys(num(s, c) for s, c in CITE_ONE.findall(m.group(0))))
        return "".join(f"<sup>{n}</sup>" for n in nums)

    text = re.sub(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]*\)", r"\1", answer)     # [text](url) -> text
    text = re.sub(r"<(https?://[^>]+)>", r"\1", text)
    text = CITE_GROUP.sub(markers, text)
    text = re.sub(r"(<sup>\d+</sup>)\s+([.,;:])", r"\1\2", text)                     # no gap before punctuation

    def cited_by(m: re.Match) -> str:                                                  # boundary list lines
        key = f"{m.group(1)} #{m.group(2)}"
        return f"(via source {numbers[key]})" if key in numbers else f"(cited by TS {m.group(1)} §{m.group(2)})"
    text = re.sub(r"\(cited by (\d{2}\.\d{3}) #([^\s)]+)\)", cited_by, text)

    if numbers:
        src = [f"{n}. TS {k.split(' #')[0]} §{k.split(' #')[1]}"
               + (f" – {md_escape(titles[k])}" if titles.get(k) else "")
               for k, n in sorted(numbers.items(), key=lambda kv: kv[1])]
        text += "\n\n**Sources**\n" + "\n".join(src)
    return text


def excerpt(text: str, limit: int = 280) -> str:
    """First sentences of a clause, cut at a sentence boundary where possible."""
    text = re.sub(r"\s+", " ", re.sub(r"\[/?TABLE\]", " ", text)).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    dot = cut.rfind(". ")
    return cut[:dot + 1] if dot > limit * 0.5 else cut.rsplit(" ", 1)[0] + " …"


def shorten_notice(notice: str) -> str:
    """'X delegates to Y ("title"), which is outside…' -> 'Y ("title") – cited by X'."""
    m = re.match(r"(.+?) delegates to (.+?), which is outside", notice)
    return f"{m.group(2)} – cited by {m.group(1)}" if m else notice


def md_escape(text: str) -> str:
    """Raw spec text contains *, _, `, <, > (XRES*, KAUSF_x, <SUPI>) that Markdown
    would turn into bold/underline/HTML; show them literally."""
    return re.sub(r"([\\`*_{}\[\]<>#|~])", r"\\\1", text)


# OpenAI-compatible providers. Model names change; any name can be typed in the UI.
PROVIDERS = {
    "openai": dict(label="OpenAI", base_url="", env=["OPENAI_API_KEY"],
                   models=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1", "o4-mini"],
                   key_info="platform.openai.com → API keys", max_prompt_tokens=24000),
    "gemini": dict(label="Google Gemini", base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                   env=["GEMINI_API_KEY", "GOOGLE_API_KEY"],
                   models=["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
                   key_info="aistudio.google.com → Get API key", max_prompt_tokens=24000),
    "groq": dict(label="Groq", base_url="https://api.groq.com/openai/v1", env=["GROQ_API_KEY"],
                 models=["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"],
                 key_info="console.groq.com → API Keys",
                 max_prompt_tokens=4500, max_output_tokens=2000),   # free tier: 8,000 tokens per minute
    "custom": dict(label="Custom (OpenAI-compatible)", base_url="", env=["LLM_API_KEY"], models=[],
                   key_info="Key for your endpoint (Azure, Ollama, vLLM …)", max_prompt_tokens=6000),
}


class ChatApp:
    def __init__(self, use_dense: bool = True, use_llm: bool = True, chat_db: str | None = None):
        from graphrag.qa import GraphRAGQA
        from graphrag.retriever import GraphRAGRetriever
        print("[app] loading graph, chunks and indexes ...")
        self.qa = GraphRAGQA(GraphRAGRetriever(use_dense=use_dense), use_llm=False)
        self.store = ChatStore(chat_db)
        self.store.repair_titles(short_title)
        self.viewing: dict[str, str | None] = {}     # browser tab -> chat it is showing
        self.running: dict[str, str] = {}            # chat -> live progress of an unfinished answer
        self.cancel: set[str] = set()                # chats whose answer the user stopped
        self.dense = self.qa.retriever.dense is not None
        # LLM: settings saved from the UI override settings.yml; --no-llm starts with answers off
        s = self.load_llm_settings()
        self._keys: dict[str, str] = dict(s.get("api_keys") or {})   # per-provider keys typed in the app
        if s.get("api_key") and "openai" not in self._keys:          # settings from the previous version
            self._keys["openai"] = s["api_key"]
        self.llm_error = ""
        provider = s.get("provider") if s.get("provider") in PROVIDERS else "openai"
        self.configure_llm(enabled=use_llm and s.get("answers", True), provider=provider,
                           model=s.get("model") or (config.llm_model() if provider == "openai"
                                                    else PROVIDERS[provider]["models"][0]),
                           base_url=s.get("base_url") or "",
                           grounding=s.get("grounding") or config.get("GROUNDING_MODE"))

    # ── LLM configuration (sidebar "Model & API key") ──────────────────────
    GROUNDING_CHOICES = [("LLM judge – most accurate", "llm"),
                         ("Word overlap – no extra cost", "lexical"), ("Off", "off")]

    @property
    def llm_on(self) -> bool:
        return self.answers_enabled and self.qa.llm is not None

    @staticmethod
    def settings_path() -> str:
        return config.store_file("llm_settings.json")

    def load_llm_settings(self) -> dict:
        try:
            with open(self.settings_path(), encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def resolve_key(self, provider: str) -> tuple[str, str]:
        """-> (key, where it came from). App-entered key > environment variable > settings.yml (OpenAI)."""
        if self._keys.get(provider):
            k = self._keys[provider]
            return k, f"entered in the app (…{k[-4:]})"
        for var in PROVIDERS[provider]["env"]:
            if os.environ.get(var):
                return os.environ[var], f"{var} environment variable"
        if provider == "openai" and config.settings_value("API_KEY"):
            return config.settings_value("API_KEY"), "settings.yml"
        return "", "none"

    def key_source(self, provider: str | None = None) -> str:
        return self.resolve_key(provider or self.provider)[1]

    def configure_llm(self, enabled: bool, provider: str, model: str, base_url: str, grounding: str) -> None:
        from graphrag.grounding import Grounder
        p = PROVIDERS[provider]
        self.answers_enabled, self.provider = bool(enabled), provider
        self.model = (model or (p["models"][0] if p["models"] else config.llm_model())).strip()
        self.base_url = (base_url or p["base_url"] or "").strip()
        self.grounding = grounding or "llm"
        llm = None
        if self.answers_enabled:
            key, _ = self.resolve_key(provider)
            try:
                if not key:
                    raise RuntimeError(f"No {p['label']} API key – paste one below and press Save.")
                if provider == "custom" and not self.base_url:
                    raise RuntimeError("Custom provider needs a Base URL.")
                from graphrag.llm import LLM
                llm = LLM(model=self.model, api_key=key, base_url=self.base_url or None,
                          max_prompt_tokens=p.get("max_prompt_tokens", 24000),
                          max_output_tokens=p.get("max_output_tokens"))
                self.llm_error = ""
            except ImportError:
                self.llm_error = "The `openai` package is not installed. Run `.venv\\Scripts\\pip install openai`."
            except Exception as e:
                self.llm_error = str(e)
        self.qa.llm = llm
        self.qa.grounder = Grounder(llm, self.grounding)

    def llm_status_md(self, extra: str = "") -> str:
        label = PROVIDERS[self.provider]["label"]
        if not self.answers_enabled:
            state = "⚪ **Answers off** – showing retrieved evidence only."
        elif self.qa.llm is None:
            state = f"🔴 **Not connected** – {self.llm_error}"
        else:
            state = f"🟢 **Ready** – {label} · `{self.model}`"
        lines = [state, f"Key: {self.key_source()}"]
        if self.base_url:
            lines.append(f"Endpoint: `{self.base_url}`")
        if extra:
            lines.append(extra)
        return "  \n".join(lines)

    def status_text(self) -> str:
        ans = (f"answers: {PROVIDERS[self.provider]['label']} · {self.model}, grounded" if self.llm_on
               else "answers: off (retrieval only)")
        return f"Corpus: 7 Release 18 specs · seeds: {'BM25 + bge-m3' if self.dense else 'BM25 only'} · {ans}"

    def header_html(self) -> str:
        logo = logo_data_uri()
        return (f'<div id="app-header">'
                + (f'<img src="{logo}" alt="logo" class="app-logo">' if logo else "")
                + f'<div><div class="app-title">Graph-RAG for 3GPP</div>'
                  f'<div class="app-status">{_html(self.status_text())}</div></div></div>')

    def key_box(self, provider: str):
        p = PROVIDERS[provider]
        return gr.update(value="", label=f"{p['label']} API key", info=p["key_info"],
                         placeholder=f"Current key: {self.key_source(provider)}")

    def on_provider(self, provider: str):
        """Switching provider fills its endpoint and models. -> model, base url, key box, remember"""
        p = PROVIDERS[provider]
        same = provider == self.provider
        model = self.model if same else (p["models"][0] if p["models"] else "")
        url = self.base_url if same else p["base_url"]
        remembered = provider in (self.load_llm_settings().get("api_keys") or {})
        return (gr.update(choices=p["models"], value=model), gr.update(value=url), self.key_box(provider),
                gr.update(value=remembered))

    def _write_settings(self, remember_for: str | None = None, forget: str | None = None) -> None:
        data = self.load_llm_settings()
        keys = dict(data.get("api_keys") or {})
        if data.get("api_key") and "openai" not in keys:
            keys["openai"] = data["api_key"]
        if remember_for and self._keys.get(remember_for):
            keys[remember_for] = self._keys[remember_for]
        if forget:
            keys.pop(forget, None)
        out = {"answers": self.answers_enabled, "provider": self.provider, "model": self.model,
               "base_url": self.base_url if self.base_url != PROVIDERS[self.provider]["base_url"] else "",
               "grounding": self.grounding}
        if keys:
            out["api_keys"] = keys
        with open(self.settings_path(), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

    def save_llm(self, enabled, provider, model, key, base_url, grounding, remember):
        """-> status, header, key box, HyDE checkbox"""
        if (key or "").strip():
            self._keys[provider] = key.strip()
        self.configure_llm(enabled, provider, model, base_url, grounding)
        self._write_settings(remember_for=provider if remember else None,
                             forget=None if remember else provider)
        has_key = bool(self._keys.get(provider))
        note = ("Key saved on this computer (graphrag_store/llm_settings.json)." if remember and has_key
                else "Settings saved. The key is kept only until the app stops." if has_key else "Settings saved.")
        return (self.llm_status_md(note), self.header_html(), self.key_box(provider),
                gr.update(interactive=True) if self.llm_on else gr.update(interactive=False, value=False))

    def forget_key(self, provider):
        self._keys.pop(provider, None)
        self._write_settings(forget=provider)
        if provider == self.provider:
            self.configure_llm(self.answers_enabled, self.provider, self.model, self.base_url, self.grounding)
        return (self.llm_status_md(f"{PROVIDERS[provider]['label']} key removed."), self.header_html(),
                self.key_box(provider), gr.update(interactive=self.llm_on))

    def test_llm(self, enabled, provider, model, key, base_url, grounding, remember):
        """Test exactly what the form shows: apply it (like Save), then make one tiny call.
        -> status, header, key box, HyDE checkbox"""
        _, header, key_box, hyde = self.save_llm(True, provider, model, key, base_url, grounding, remember)
        if self.qa.llm is None:
            return self.llm_status_md(), header, key_box, hyde
        try:
            used = self.qa.llm.ping()
            msg = f"✅ Connection OK – `{used}` answered. Settings applied."
        except Exception as e:
            from graphrag.llm import friendly_reason
            msg = f"❌ Connection failed: {friendly_reason(e)}."
        return self.llm_status_md(msg), header, key_box, hyde

    @staticmethod
    def _short_error(e: Exception) -> str:
        """Readable provider error without the (masked) key the API echoes back."""
        text = str(e)
        text = re.sub(r"(provided:)\s*\S+?(\.?)(?=\s|$)", r"\1 (hidden)\2", text)
        text = re.sub(r"\b(sk|gsk|AIza)[-_A-Za-z0-9*]{8,}", "(hidden)", text)
        m = re.search(r"'message':\s*'([^']+)'", text)
        code = re.search(r"Error code:\s*(\d+)", text)
        if m:
            text = (f"{code.group(1)} – " if code else "") + m.group(1)
        hints = {"401": " Check the key (revoked or wrong provider?).",
                 "404": " Check the model name on the provider's model list.",
                 "429": " Rate limit or quota reached; wait or check billing."}
        text = text[:240].rstrip()
        hint = hints.get(code.group(1), "") if code else ""
        return text + ("" if not hint or text.endswith(".") else ".") + hint

    # ── helpers ─────────────────────────────────────────────────────────────
    def session_choices(self) -> list[tuple[str, str]]:
        return [(f"{s['title'][:48]}  ·  {s['n'] // 2} turn{'s' if s['n'] // 2 != 1 else ''}", s["session_id"])
                for s in self.store.list_sessions()]

    def load(self, sid: str | None):
        """-> (chat messages, message ids aligned with them, evidence markdown)"""
        if not sid:
            return [], [], self.empty_evidence()
        msgs = self.store.messages(sid)
        chat = [{"role": m["role"], "content": m["content"]} for m in msgs]
        ids = [m["message_id"] for m in msgs]
        if sid in self.running:                      # answer still being written in the background
            chat.append({"role": "assistant", "content": self.running[sid]})
        last = next((m for m in reversed(msgs) if m["role"] == "assistant"), None)
        return chat, ids, self.evidence_md(last["meta"] if last else None)

    def standalone(self, question: str, history: list[dict]) -> str:
        if not history:
            return question
        turns = history[-6:]
        if self.llm_on:
            convo = "\n".join(f"{m['role'].upper()}: {m['content'][:600]}" for m in turns)
            try:
                q = self.qa.llm.chat(CONDENSE_SYSTEM, f"{convo}\nUSER: {question}").strip()
                return q or question
            except Exception:
                return question
        # no LLM: carry the previous question along for short follow-ups
        prev = next((m["content"] for m in reversed(turns) if m["role"] == "user"), "")
        return f"{prev} {question}" if len(question.split()) < 7 and prev else question

    @staticmethod
    def empty_evidence() -> str:
        return "### Evidence\n_Ask a question, or click an answer to see the clauses it is grounded on._"

    @staticmethod
    def evidence_md(meta: dict | None, cite: int | None = None) -> str:
        """Evidence drawer. ``cite`` = the citation number the user clicked (1-based): that
        clause is highlighted at the top; opening the drawer any other way shows no highlight."""
        if not meta:
            return ChatApp.empty_evidence()
        ev = meta.get("evidence") or {}
        st = ev.get("stats", {})
        lines = ["### Evidence"]
        sources = meta.get("sources") or meta.get("cited") or []
        focus = sources[cite - 1] if cite and 0 < cite <= len(sources) else None
        bits = [f"mode **{meta.get('mode', '?')}**", f"{st.get('evidence_nodes', 0)} clauses",
                f"{meta.get('latency_s', st.get('latency_s', '?'))} s"]
        if meta.get("grounding_accuracy") is not None:
            bits.append(f"grounding **{meta['grounding_accuracy']:.0%}**")
        if meta.get("llm_tokens"):
            bits.append(f"{meta['llm_tokens']} tokens")
        lines.append(" · ".join(bits))
        if meta.get("question") and meta.get("standalone_question") and meta["standalone_question"] != meta["question"]:
            lines.append(f"\n_Interpreted as:_ {meta['standalone_question']}")
        if meta.get("boundary_notices"):
            lines.append("\n#### Corpus boundaries")
            lines += [f"- ⚠️ {b}" for b in meta["boundary_notices"][:6]]
        if meta.get("chains"):
            lines.append("\n#### Reference chains followed")
            lines += [f"- `{c}`" for c in meta["chains"][:12]]
        lines.append("\n#### Clauses")
        for it in ev.get("items", []):
            how = "🔎 search" if it["role"] == "seed" else f"🔗 hop {it['hop']} · {it['path'][-1][1]}"
            text = md_escape((it.get("text") or "").replace("\n", " ")[:900])
            num = sources.index(it["label"]) + 1 if it["label"] in sources else None
            tag = f"<sup>{num}</sup> " if num else ""
            opened = " open" if focus and it["label"] == focus else ""     # the clicked source, expanded
            lines.append(f"<details{opened}><summary>{tag}<b>{it['label']}</b> {it['title'][:70]} "
                         f"<small>({how}, {it['score']})</small></summary>\n\n{text}\n\n</details>")
        if meta.get("removed"):
            lines.append("\n#### Removed as unsupported")
            lines += [f"- ~~{s}~~" for s in meta["removed"][:5]]
        return "\n".join(lines)

    @staticmethod
    def retrieval_only_reply(res: dict) -> str:
        """No generated text: quote the most relevant clauses with numbered sources.
        Used when answers are off, or when the language model could not be used."""
        items = res["evidence"]["items"][:5]
        if res.get("llm_unavailable"):
            head = (f"I couldn't write a full answer ({res['llm_unavailable']}), so here is what the "
                    f"specifications say, quoted directly:")
        else:
            head = "Here is what the specifications say, quoted directly (answer generation is off):"
        out = [head, ""]
        for n, it in enumerate(items, 1):
            out.append(f"{n}. **TS {it['spec']} §{it['clause_id']} – {md_escape(it['title'])}**  \n"
                       f"{md_escape(excerpt(it.get('text') or ''))}")
        notes = list(res.get("boundary_notices") or [])[:3]
        if notes:
            out += ["", "**Outside the indexed corpus**"] + [f"- {md_escape(shorten_notice(n))}" for n in notes]
        return "\n".join(out)

    # ── event handlers ──────────────────────────────────────────────────────
    def respond(self, message: str, chat: list, ids: list, sid: str | None, mode_label: str, hops: int,
                hyde: bool, request: gr.Request = None):
        """Answer in the background, tied to *its* chat: if the user opens another chat meanwhile,
        the stream stops touching the window (and the text box) but keeps working and saves the
        answer to its own chat; returning to that chat shows the live progress again."""
        message = (message or "").strip()
        if not message:
            yield gr.update(), chat, ids, sid, gr.update(), gr.update(), gr.update(), gr.update()
            return
        if sid and sid in self.running:
            gr.Warning("This chat is still answering – stop it or wait for it to finish.")
            yield (gr.update(),) * 8
            return
        client = getattr(request, "session_hash", None) or "local"
        mode = "vector" if mode_label.startswith("Vector") else "graph"
        new_session = not sid
        if new_session:
            sid = self.store.create_session(short_title(message), mode)
        self.viewing[client] = sid
        history = list(chat)
        uid = self.store.add_message(sid, "user", message, mode)
        chat = history + [{"role": "user", "content": message},
                          {"role": "assistant", "content": progress_md([], "Getting started", 0, 0)}]
        self.running[sid] = chat[-1]["content"]
        self.cancel.discard(sid)
        yield ("", chat, ids + [uid], sid, gr.update(), (self.bump() if new_session else gr.update()),
               gr.update(visible=False), gr.update(visible=True))         # send becomes stop while working
        mine = sid
        visible = lambda: self.viewing.get(client) == mine          # noqa: E731
        stopped = lambda: mine in self.cancel                        # noqa: E731
        idle = (gr.update(),) * 6
        ready = (gr.update(visible=True), gr.update(visible=False))  # stop back to send

        # Run the pipeline in a worker thread; stream a live checklist of its steps.
        events: queue.Queue = queue.Queue()
        box_q = {"q": message}

        def work():
            try:
                if history:
                    events.put(("start", "context", "Understanding your follow-up in the context of this chat"))
                    box_q["q"] = self.standalone(message, history)
                    events.put(("done", "context", "Understood your follow-up in context"))
                kw = {} if mode == "vector" else {"max_hops": int(hops)}
                for ev in self.qa.answer_steps(box_q["q"], mode=mode, hyde=hyde and self.llm_on, stop=stopped,
                                               **kw):
                    events.put(ev)
            except Exception as e:                       # surfaced in the chat, not as a crash
                events.put(("error", e))

        threading.Thread(target=work, daemon=True).start()
        done: list[str] = []
        current, started, tick = "Getting started", time.time(), 0
        res, err = None, None
        while res is None and err is None:
            if stopped():
                break
            try:
                ev = events.get(timeout=0.3)
            except queue.Empty:
                ev = None
            if ev is not None:
                if ev[0] == "start":
                    current, started = ev[2], time.time()
                elif ev[0] == "done":
                    done.append(ev[2])
                    current, started = "", time.time()
                elif ev[0] == "result":
                    res = ev[1]
                    break
                elif ev[0] == "error":
                    err = ev[1]
                    break
            tick += 1
            chat[-1] = {"role": "assistant", "content": progress_md(done, current, time.time() - started, tick)}
            self.running[mine] = chat[-1]["content"]
            if visible():           # never clear the text box or overwrite another chat while working
                yield gr.update(), chat, ids + [uid], mine, gr.update(), gr.update(), gr.update(), gr.update()

        q = box_q["q"]
        if stopped() and res is None and err is None:              # user pressed Stop
            self.cancel.discard(mine)
            self.running.pop(mine, None)
            note = "⏹ _Stopped before the answer was finished. Ask again any time._"
            aid = self.store.add_message(mine, "assistant", note, mode, q, {"stopped": True, "steps": done})
            chat[-1] = {"role": "assistant", "content": note}
            if visible():
                yield (gr.update(), chat, ids + [uid, aid], mine, gr.update(), self.bump()) + ready
            else:
                yield idle[:5] + (self.bump(),) + (gr.update(), gr.update())
            return
        if err is None:
            reply = (format_answer(res["answer"], res["evidence"]["items"]) if res.get("answer")
                     else self.retrieval_only_reply(res))
            meta = {k: res.get(k) for k in ("mode", "evidence", "chains", "boundary_notices", "grounding_accuracy",
                                            "abstained", "removed", "cited", "llm_tokens", "latency_s", "draft")}
            meta.update(question=message, standalone_question=q, steps=done,
                        sources=source_order(res["answer"]) if res.get("answer") else [])
            # Figures only from clauses the reply actually uses: the answer's citations, or – when the
            # reply quotes clauses directly (no LLM) – those quoted clauses. An abstained answer cites
            # nothing, so it gets no figures.
            from graphrag.figures import figures_for
            if res.get("answer"):
                fig_nodes = [] if res.get("abstained") else [lab.replace(" #", ":") for lab in meta["sources"]]
            else:
                fig_nodes = [i["node_id"] for i in res["evidence"]["items"][:5]]
            figs = figures_for(fig_nodes, limit=2)
            meta["figures"] = figs
            reply += figures_md(figs)
            footer = [mode, f"{res.get('latency_s', 0)} s"]
            if res.get("grounding_accuracy") is not None:
                footer.insert(1, f"grounding {res['grounding_accuracy']:.0%}")
            n_removed = len(res.get("removed") or [])
            if n_removed:
                footer.append(f"{n_removed} unsupported statement{'s' if n_removed != 1 else ''} removed")
            footer.append("click for evidence")
            reply_shown = f"{reply}\n\n<sub>{' · '.join(footer)}</sub>"
        else:
            meta = {"error": str(err), "steps": done}
            from graphrag.llm import friendly_reason
            reply_shown = (f"Sorry – I couldn't complete this one: {friendly_reason(err)}. "
                           f"Please try again in a moment.")
        self.running.pop(mine, None)
        if self.store.get_session(mine) is None:       # chat was deleted while the answer was running
            yield idle[:5] + (self.bump(),) + (gr.update(), gr.update())
            return
        aid = self.store.add_message(mine, "assistant", reply_shown, mode, q, meta)
        chat[-1] = {"role": "assistant", "content": reply_shown}
        if visible():
            yield (gr.update(), chat, ids + [uid, aid], mine, self.evidence_md(meta), self.bump()) + ready
        else:
            yield idle[:5] + (self.bump(),) + (gr.update(), gr.update())   # saved to its chat; refresh list

    def select_message(self, ids: list, cite: str, evt: gr.SelectData):
        """Clicking an answer opens the evidence drawer for that answer; clicking one of its
        citation numbers also highlights that clause (``cite`` is set by a click listener)."""
        idx = evt.index if isinstance(evt.index, int) else (evt.index[0] if evt.index else None)
        if idx is None or idx >= len(ids):
            return gr.update(), gr.update()
        mid = ids[idx]
        num = int(cite) if (cite or "").strip().isdigit() else None
        for m in self.store.messages(self._sid_of(mid)):
            if m["message_id"] == mid and m["role"] == "assistant" and m["meta"]:
                return self.evidence_md(m["meta"], cite=num), gr.Sidebar(open=True)
        return gr.update(), gr.update()

    def _sid_of(self, mid: int) -> str:
        r = self.store.con.execute("SELECT session_id FROM messages WHERE message_id = ?", (mid,)).fetchone()
        return r[0] if r else ""

    def feedback(self, ids: list, data: gr.LikeData):
        idx = data.index if isinstance(data.index, int) else data.index[0]
        if idx < len(ids):
            liked = data.liked
            rating = 1 if liked in (True, "Like") else -1 if liked in (False, "Dislike") else None
            self.store.rate(ids[idx], rating)

    def bump(self) -> int:
        """New value for the history-version state; changing it re-renders the chat list."""
        self._ver = getattr(self, "_ver", 0) + 1
        return self._ver

    def new_chat(self, request: gr.Request = None):
        # -> sid, chatbot, ids, evidence, editing, confirm_delete
        self.viewing[getattr(request, "session_hash", None) or "local"] = None
        return None, [], [], self.empty_evidence(), None, None, gr.update(visible=True), gr.update(visible=False)

    def open_session(self, sid: str | None, request: gr.Request = None):
        # -> sid, chatbot, ids, evidence, editing, confirm_delete
        self.viewing[getattr(request, "session_hash", None) or "local"] = sid
        chat, ids, ev = self.load(sid)
        busy = sid in self.running
        return sid, chat, ids, ev, None, None, gr.update(visible=not busy), gr.update(visible=busy)

    def delete_question(self, ids: list, chat: list, sid: str | None, which: str):
        """🗑 on a question: remove it and its answer from the chat (and so from the follow-up
        context). If it is the chat's only question, ask first – that deletes the whole chat.
        -> chatbot, ids, evidence, confirm bar, pending delete, history version"""
        keep = (gr.update(),) * 6
        if not sid or not (which or "").strip().isdigit():
            return keep
        if sid in self.running:
            gr.Warning("Please wait until the current answer is finished.")
            return keep
        users = [i for i, m in enumerate(chat) if m.get("role") == "user"]
        n = int(which)
        if n >= len(users) or len(ids) != len(chat):
            return keep
        if len(users) == 1:                         # only question -> confirm deleting the chat
            return gr.update(), gr.update(), gr.update(), gr.update(visible=True), sid, gr.update()
        start = users[n]
        end = users[n + 1] if n + 1 < len(users) else len(chat)
        self.store.delete_messages(sid, [m for m in ids[start:end] if m is not None])
        new_chat, new_ids, ev = self.load(sid)
        return new_chat, new_ids, ev, gr.update(visible=False), None, self.bump()

    def confirm_delete_chat(self, pending: str | None, request: gr.Request = None):
        """Warning accepted: delete the whole chat. -> sid, chatbot, ids, evidence, bar, pending, history"""
        if pending:
            self.store.delete_session(pending)
        self.viewing[getattr(request, "session_hash", None) or "local"] = None
        return None, [], [], self.empty_evidence(), gr.update(visible=False), None, self.bump()

    def stop_answer(self, sid: str | None):
        """Stop button: the running answer for this chat stops at its next step."""
        if sid and sid in self.running:
            self.cancel.add(sid)

    def opener(self, sid: str):
        """Click handler for one History row (Gradio injects the request for the browser tab)."""
        def _open(request: gr.Request):
            return self.open_session(sid, request)
        return _open

    def rename(self, sid: str, title: str):
        """Edit changes only the chat name. -> editing, history version"""
        if sid and (title or "").strip():
            self.store.rename_session(sid, title)
        return None, self.bump()

    def delete(self, target: str, current: str | None):
        """Delete removes the whole chat (all messages).
        -> sid, chatbot, ids, evidence, confirm_delete, history version"""
        self.store.delete_session(target)
        if target == current:
            sid, chat, ids, ev, _, _ = self.new_chat()
            return sid, chat, ids, ev, None, self.bump()
        return gr.update(), gr.update(), gr.update(), gr.update(), None, self.bump()

    @staticmethod
    def _local_day(iso: str) -> str:
        from datetime import datetime
        try:
            return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d")
        except Exception:
            return ""

    @staticmethod
    def _day_group(iso: str) -> str:
        """History group heading: Today / Yesterday / 10 Dec 2026."""
        from datetime import datetime, timedelta
        try:
            d = datetime.fromisoformat(iso).astimezone().date()
        except Exception:
            return "Earlier"
        today = datetime.now().astimezone().date()
        if d == today:
            return "Today"
        if d == today - timedelta(days=1):
            return "Yesterday"
        return d.strftime("%d %b %Y")

    @staticmethod
    def _pretty_day(day: str) -> str:
        from datetime import datetime
        try:
            return datetime.strptime(day, "%Y-%m-%d").strftime("%d %b %Y")
        except Exception:
            return day

    @staticmethod
    def _when(iso: str) -> str:
        from datetime import datetime
        try:
            return datetime.fromisoformat(iso).astimezone().strftime("%d %b, %H:%M")
        except Exception:
            return ""

    def export(self, sid: str | None):
        if not sid:
            return gr.update(value=None, visible=False)
        path = os.path.join(tempfile.mkdtemp(prefix="graphrag_chat_"), f"chat_{sid[:8]}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.store.export_session(sid), f, indent=2, ensure_ascii=False)
        return gr.update(value=path, visible=True)

    # ── layout ──────────────────────────────────────────────────────────────
    def build(self) -> gr.Blocks:
        with gr.Blocks(title="Graph-RAG for 3GPP", fill_height=True) as demo:
            sid = gr.State(None)
            ids = gr.State([])
            hist_ver = gr.State(0)        # bumped whenever the chat list changes
            editing = gr.State(None)      # session being renamed
            confirm_del = gr.State(None)  # session awaiting delete confirmation

            with gr.Sidebar(label="Chats", width=300):
                # header: title + settings gear (Gemini-style)
                with gr.Row(elem_id="side-top"):
                    new_btn = gr.Button("New chat", icon=ICON["newchat"], scale=0, min_width=0,
                                        elem_id="newchat-btn", elem_classes=["tint-btn"])
                    settings_btn = gr.Button("", icon=ICON["settings"], scale=0, min_width=0,
                                             elem_id="settings-btn", elem_classes=["icon-btn"])

                # "History" header with a filter toggle; the date bar opens below it
                with gr.Row(elem_id="hist-head"):
                    gr.HTML('<div class="hist-heading">History</div>')
                    filter_btn = gr.Button("", icon=ICON["filter"], scale=0, min_width=0,
                                           elem_id="filter-btn", elem_classes=["icon-btn"])
                with gr.Column(visible=False, elem_id="filter-bar") as filter_bar:
                    gr.HTML('<div class="filter-label">Show chats from</div>')
                    with gr.Row(elem_id="date-filter"):
                        date_pick = gr.DateTime(include_time=False, type="string", show_label=False,
                                                label="Show chats from", scale=1, min_width=0, elem_id="date-pick")
                        date_clear = gr.Button("", icon=ICON["clear"], scale=0, min_width=0, visible=False,
                                               elem_id="date-clear", elem_classes=["icon-btn"])

                @gr.render(inputs=[hist_ver, sid, editing, confirm_del, date_pick])
                def history_list(_ver, current, edit_sid, del_sid, day):
                    rows = self.store.list_sessions()
                    day = (day or "").strip()[:10]
                    if day:
                        rows = [s for s in rows if self._local_day(s["updated_at"]) == day]
                    if not rows:
                        gr.HTML('<div class="hist-empty">' + (f"No chats on {self._pretty_day(day)}."
                                                              if day else "No chats yet.") + "</div>")
                    group = None
                    for s in rows:
                        g = self._day_group(s["updated_at"])
                        if g != group:                                # Today / Yesterday / 10 Dec 2026
                            group = g
                            gr.HTML(f'<div class="hist-group">{g}</div>', key=f"grp-{g}")
                        key, title = s["session_id"], s["title"]
                        active = key == current
                        with gr.Column(elem_classes=["hist-item", icon_class(key)] + (["active"] if active else []),
                                       key=f"card-{key}"):
                            if edit_sid == key:                       # ── rename
                                with gr.Row(elem_classes=["hist-row"]):
                                    name = gr.Textbox(value=title, show_label=False, container=False,
                                                      max_lines=1, scale=1, min_width=0, autofocus=True,
                                                      interactive=True, key=f"name-{key}")
                                    ok = gr.Button("✓", size="sm", scale=0, min_width=28,
                                                   elem_classes=["hist-icon", "show"], key=f"ok-{key}")
                                    no = gr.Button("✕", size="sm", scale=0, min_width=28,
                                                   elem_classes=["hist-icon", "show"], key=f"no-{key}")
                                save = lambda t, k=key: self.rename(k, t)
                                ok.click(save, [name], [editing, hist_ver])
                                name.submit(save, [name], [editing, hist_ver])
                                no.click(lambda: None, None, [editing])
                            elif del_sid == key:                      # ── confirm delete
                                gr.HTML(f'<div class="hist-confirm">Delete “{_html(title)}”?</div>')
                                with gr.Row(elem_classes=["hist-row"]):
                                    yes = gr.Button("Delete", size="sm", variant="stop", scale=1, min_width=0,
                                                    key=f"yes-{key}")
                                    keep = gr.Button("Cancel", size="sm", scale=1, min_width=0, key=f"keep-{key}")
                                yes.click(lambda cur, k=key: self.delete(k, cur), [sid],
                                          [sid, chatbot, ids, evidence, confirm_del, hist_ver])
                                keep.click(lambda: None, None, [confirm_del])
                            else:                                     # ── normal row
                                with gr.Row(elem_classes=["hist-row"]):
                                    open_b = gr.Button(title, size="sm", scale=1, min_width=0,
                                                       elem_classes=["hist-title"], key=f"open-{key}")
                                    edit_b = gr.Button("✎", size="sm", scale=0, min_width=24,
                                                       elem_classes=["hist-icon"], key=f"edit-{key}")
                                    del_b = gr.Button("🗑", size="sm", scale=0, min_width=24,
                                                      elem_classes=["hist-icon"], key=f"del-{key}")
                                open_b.click(self.opener(key), None,
                                             [sid, chatbot, ids, evidence, editing, confirm_del, send, stop]).then(
                                    show_chat, None, [chat_view, settings_view]).then(
                                    None, None, None, js=SCROLL_TO_ANSWER_JS)
                                edit_b.click(lambda k=key: (k, None), None, [editing, confirm_del])
                                del_b.click(lambda k=key: (k, None), None, [confirm_del, editing])

            header = gr.HTML(self.header_html())

            # ── chat screen ────────────────────────────────────────────────
            with gr.Column(visible=True, elem_id="chat-view") as chat_view:
                # Height follows the window, so nothing is pushed below the fold on laptops.
                chatbot = gr.Chatbot(height="calc(100vh - 340px)", min_height=280, autoscroll=False,
                                     elem_id="chatbot",
                                     feedback_options=("Like", "Dislike"), buttons=["copy"], show_label=False,
                                     # the robot logo "speaks" the answers
                                     avatar_images=(None, LOGO_UI if os.path.exists(LOGO_UI) else None),
                                     placeholder=getattr(self, "placeholder", None) or
                                     "Ask about TS 24.501, 23.502, 33.501, 23.501, 23.003, 24.008 or 38.331.")
                # shown when the user deletes the only question of a chat
                with gr.Row(visible=False, elem_id="qdel-bar") as qdel_bar:
                    gr.HTML('<div class="qdel-text">This is the only question in this chat – deleting it '
                            'will delete the <b>whole chat</b>.</div>')
                    qdel_yes = gr.Button("Delete chat", variant="stop", size="sm", scale=0, min_width=0)
                    qdel_no = gr.Button("Cancel", size="sm", scale=0, min_width=0)
                qdel_pending = gr.State(None)
                qdel_which = gr.Textbox(visible=False)
                qdel_trigger = gr.Button("delete question", elem_id="qdel-trigger")
                with gr.Row(elem_id="composer", equal_height=True):
                    box = gr.Textbox(placeholder="Ask a question…", show_label=False, scale=1,
                                     autofocus=True, max_lines=4, container=False)
                    send = gr.Button("", icon=ICON["send"], scale=0, min_width=0, elem_id="send-btn",
                                     elem_classes=["tint-btn"])
                    stop = gr.Button("", icon=ICON["stop"], scale=0, min_width=0, elem_id="stop-btn",
                                     elem_classes=["tint-btn"], visible=False)
                examples = gr.Dataset(samples=[[label] for label, _ in TRY],
                                      components=[gr.Textbox(visible=False)], type="index",
                                      label="Try", elem_id="try-row", samples_per_page=4)

            # ── settings screen ────────────────────────────────────────────
            with gr.Column(visible=False, elem_id="settings-view") as settings_view:
                with gr.Row(elem_id="settings-head"):
                    gr.HTML('<div class="settings-title">Settings</div>')
                    back_btn = gr.Button("Back to chat", icon=ICON["back"], scale=0, min_width=0,
                                         elem_id="back-btn", elem_classes=["tint-btn"])
                with gr.Row(equal_height=False, elem_id="settings-cards"):
                    with gr.Column(elem_classes=["settings-card"]):
                        gr.HTML('<div class="card-title">Retrieval</div>'
                                '<div class="card-sub">How evidence is found in the specifications</div>')
                        mode = gr.Radio(["Graph-RAG", "Vector baseline"], value="Graph-RAG", label="Mode",
                                        info="Vector baseline = same search without following references")
                        hops = gr.Slider(0, 3, value=config.get("MAX_HOPS"), step=1, label="Reference hops",
                                         info="How far to follow cross-references between clauses")
                        hyde = gr.Checkbox(value=False, label="HyDE query rewrite", interactive=self.llm_on,
                                           info="Rewrite the question in spec language before searching (uses the LLM)")
                    with gr.Column(elem_classes=["settings-card"], elem_id="llm-panel"):
                        gr.HTML('<div class="card-title">Model & API key</div>'
                                '<div class="card-sub">Which language model writes and checks the answers</div>')
                        llm_enabled = gr.Checkbox(value=self.answers_enabled, label="Generate answers with an LLM")
                        llm_provider = gr.Dropdown(choices=[(v["label"], k) for k, v in PROVIDERS.items()],
                                                   value=self.provider, label="Provider")
                        llm_model = gr.Dropdown(choices=PROVIDERS[self.provider]["models"], value=self.model,
                                                allow_custom_value=True, label="Model",
                                                info="Pick one or type any model name")
                        llm_key = gr.Textbox(type="password", label=f"{PROVIDERS[self.provider]['label']} API key",
                                             max_lines=1, placeholder=f"Current key: {self.key_source()}",
                                             info=PROVIDERS[self.provider]["key_info"])
                        llm_url = gr.Textbox(value=self.base_url, label="Base URL", max_lines=1,
                                             placeholder="https://api.openai.com/v1",
                                             info="Filled in for the provider; edit only for Custom")
                        llm_grounding = gr.Dropdown(choices=self.GROUNDING_CHOICES, value=self.grounding,
                                                    label="Claim checking")
                        llm_remember = gr.Checkbox(
                            value=self.provider in (self.load_llm_settings().get("api_keys") or {})
                            or bool(self.load_llm_settings().get("api_key")),
                            label="Remember key on this computer")
                        with gr.Row():
                            llm_save = gr.Button("Save", variant="primary", size="sm", min_width=0)
                            llm_test = gr.Button("Test", size="sm", min_width=0)
                            llm_forget = gr.Button("Forget key", size="sm", min_width=0)
                        llm_status = gr.Markdown(self.llm_status_md(), elem_id="llm-status")
                with gr.Column(elem_classes=["settings-card"], elem_id="export-card"):
                    gr.HTML('<div class="card-title">Export</div>'
                            '<div class="card-sub">Download the open chat with its evidence and grounding data</div>')
                    export_btn = gr.Button("Download current chat (JSON)", size="sm")
                    export_file = gr.File(visible=False, label="Download")

            # Evidence lives in a right-hand drawer that opens only when an answer is clicked.
            with gr.Sidebar(label="Evidence", position="right", open=False, width=440) as ev_drawer:
                evidence = gr.Markdown(self.empty_evidence(), elem_id="evidence-panel")

            ins = [box, chatbot, ids, sid, mode, hops, hyde]
            outs = [box, chatbot, ids, sid, evidence, hist_ver, send, stop]
            stop.click(self.stop_answer, [sid], None)
            # Bring the question to the top as soon as it is sent; the answer grows below it.
            for trigger in (box.submit, send.click):
                trigger(None, None, None, js=GEN_START_JS)
                trigger(self.respond, ins, outs, concurrency_limit=4).then(None, None, None, js=GEN_END_JS)
            # clicking a "Try" question asks it straight away
            examples.click(lambda i: TRY[i][1], [examples], [box]).then(
                None, None, None, js=GEN_START_JS).then(self.respond, ins, outs, concurrency_limit=4).then(
                None, None, None, js=GEN_END_JS)
            cite_box = gr.Textbox(visible=False)
            chatbot.select(self.select_message, [ids, cite_box], [evidence, ev_drawer], js=CITE_PICK_JS).then(
                None, None, None, js=GOTO_SOURCE_JS)
            chatbot.like(self.feedback, [ids], None)
            qdel_trigger.click(self.delete_question, [ids, chatbot, sid, qdel_which],
                               [chatbot, ids, evidence, qdel_bar, qdel_pending, hist_ver], js=QDEL_PICK_JS)
            qdel_yes.click(self.confirm_delete_chat, [qdel_pending],
                           [sid, chatbot, ids, evidence, qdel_bar, qdel_pending, hist_ver])
            qdel_no.click(lambda: (gr.update(visible=False), None), None, [qdel_bar, qdel_pending])
            new_btn.click(self.new_chat, None, [sid, chatbot, ids, evidence, editing, confirm_del, send, stop]).then(
                show_chat, None, [chat_view, settings_view])
            settings_btn.click(lambda: (gr.update(visible=False), gr.update(visible=True)), None,
                               [chat_view, settings_view])
            back_btn.click(show_chat, None, [chat_view, settings_view])
            filter_open = gr.State(False)

            def toggle_filter(is_open):
                # opening shows the date bar; closing it also removes the filter
                now = not is_open
                return (now, gr.update(visible=now), None if not now else gr.update(),
                        gr.update(visible=False) if not now else gr.update(),
                        gr.update(elem_classes=["icon-btn", "active"] if now else ["icon-btn"]))

            filter_btn.click(toggle_filter, [filter_open], [filter_open, filter_bar, date_pick, date_clear, filter_btn])
            date_pick.change(lambda d: gr.update(visible=bool((d or "").strip())), [date_pick], [date_clear])
            date_clear.click(lambda: (None, gr.update(visible=False)), None, [date_pick, date_clear])
            export_btn.click(self.export, [sid], [export_file])
            llm_inputs = [llm_enabled, llm_provider, llm_model, llm_key, llm_url, llm_grounding, llm_remember]
            llm_outputs = [llm_status, header, llm_key, hyde]
            llm_provider.change(self.on_provider, [llm_provider], [llm_model, llm_url, llm_key, llm_remember])
            llm_save.click(self.save_llm, llm_inputs, llm_outputs)
            llm_key.submit(self.save_llm, llm_inputs, llm_outputs)
            llm_forget.click(self.forget_key, [llm_provider], llm_outputs)
            llm_test.click(self.test_llm, llm_inputs, llm_outputs)
        return demo



def main():
    ap = argparse.ArgumentParser(description="Graph-RAG chatbot for 3GPP Release 18")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--chat-db", default=None, help="chat history file (default graphrag_store/chat.db)")
    ap.add_argument("--accent", choices=sorted(ACCENTS), default=config.get("ACCENT", DEFAULT_ACCENT),
                    help=f"accent colour (default: {DEFAULT_ACCENT})")
    ap.add_argument("--mode", choices=["dark", "light"], default=config.get("UI_MODE", "dark"),
                    help="dark = Cyan Wave telecom palette (default), light = white page with cyan accents")
    a = ap.parse_args()
    app = ChatApp(use_dense=not a.no_dense, use_llm=not a.no_llm, chat_db=a.chat_db)
    icon = LOGO_ICON if os.path.exists(LOGO_ICON) else make_favicon(a.accent)
    if a.mode == "dark":
        app.placeholder = PLACEHOLDER_DARK
        theme, css, js = make_dark_theme(), CSS + accent_css(a.accent) + dark_css(), FORCE_DARK_JS
    else:
        theme, css, js = make_theme(a.accent), CSS + accent_css(a.accent), None
    css += icon_colour_css()
    app.build().launch(server_name=a.host, server_port=a.port, css=css, theme=theme, js=js,
                       footer_links=[], favicon_path=icon, head=favicon_head(icon) + HEAD_JS,
                       allowed_paths=[config.store_file("figures")])      # figure images in answers


if __name__ == "__main__":
    main()
