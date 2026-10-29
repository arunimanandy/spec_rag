"""
3GPP Expert System — Claude-style Chat UI
Clean, warm grey theme with full-width layout.
"""
import gradio as gr
import os
import json
import requests

DS_SERVER_URL = os.getenv("DS_SERVER_URL", "http://localhost:7000")

EXAMPLES = [
    "What is the meaning of IE value 23 in ngap.radioNetwork?",
    "What are the mandatory IEs in INITIAL CONTEXT SETUP REQUEST?",
    "What is the ASN.1 definition of InitialContextSetupRequest?",
    "Provide the callflow of PDU Session Establishment",
    "List all NGAP radioNetwork cause values",
]

CSS = """
/* ── Base ────────────────────────────────────── */
.gradio-container {
    max-width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background: #2f2f2f !important;
}
.main, .app { background: #2f2f2f !important; }
footer, .footer { display: none !important; }

/* ── Chat Area ───────────────────────────────── */
#chatbot {
    background: #2f2f2f !important;
    border: none !important;
    box-shadow: none !important;
    height: calc(100vh - 280px) !important;
    min-height: 400px !important;
}
#chatbot .message-wrap {
    max-width: 780px;
    margin: 0 auto;
    padding: 0 20px;
}

/* User messages */
#chatbot .user, #chatbot .message.user {
    background: #3a3a3a !important;
    border: none !important;
    border-radius: 20px !important;
    color: #ececec !important;
    padding: 16px 20px !important;
    font-size: 15px !important;
    line-height: 1.65 !important;
    max-width: 780px;
    margin: 8px auto;
}

/* Bot messages */
#chatbot .bot, #chatbot .message.bot {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    color: #d4d4d4 !important;
    padding: 16px 20px !important;
    font-size: 15px !important;
    line-height: 1.65 !important;
    max-width: 780px;
    margin: 8px auto;
}

/* ── Input Area ──────────────────────────────── */
#input-area {
    background: #2f2f2f !important;
    border-top: 1px solid #3a3a3a !important;
    padding: 16px 0 24px 0 !important;
}
#input-row {
    max-width: 780px;
    margin: 0 auto;
    padding: 0 20px;
}
#msg-input {
    background: #3a3a3a !important;
    border: 1px solid #4a4a4a !important;
    border-radius: 22px !important;
    color: #ececec !important;
    padding: 14px 20px !important;
    font-size: 15px !important;
    box-shadow: 0 1px 6px rgba(0,0,0,0.2) !important;
    transition: border-color 0.2s !important;
}
#msg-input:focus-within {
    border-color: #7a7a7a !important;
}
#msg-input textarea {
    background: transparent !important;
    color: #ececec !important;
}
#msg-input textarea::placeholder {
    color: #8a8a8a !important;
}

/* Send button */
#send-btn {
    background: #ececec !important;
    border: none !important;
    border-radius: 50% !important;
    width: 44px !important;
    height: 44px !important;
    min-width: 44px !important;
    padding: 0 !important;
    cursor: pointer !important;
    color: #2f2f2f !important;
    font-size: 18px !important;
    font-weight: 700 !important;
    transition: opacity 0.15s !important;
}
#send-btn:hover {
    opacity: 0.85 !important;
}

/* ── Example Pills ───────────────────────────── */
#examples-row {
    max-width: 780px;
    margin: 0 auto;
    padding: 8px 20px 0 20px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.example-pill {
    background: transparent !important;
    border: 1px solid #4a4a4a !important;
    color: #a0a0a0 !important;
    border-radius: 18px !important;
    padding: 7px 14px !important;
    font-size: 13px !important;
    cursor: pointer !important;
    transition: all 0.15s !important;
    min-height: 0 !important;
    line-height: 1.3 !important;
}
.example-pill:hover {
    border-color: #8a8a8a !important;
    color: #d4d4d4 !important;
    background: #3a3a3a !important;
}

/* ── Tool Chips ──────────────────────────────── */
#tool-panel {
    max-width: 780px;
    margin: 0 auto;
    padding: 4px 20px;
}

/* ── Settings Accordion ──────────────────────── */
.settings-acc {
    max-width: 780px;
    margin: 4px auto;
    padding: 0 20px;
}
.settings-acc .label-wrap {
    background: transparent !important;
    border: none !important;
    color: #8a8a8a !important;
    font-size: 13px !important;
}

/* ── Tabs ────────────────────────────────────── */
.tab-nav {
    background: #2f2f2f !important;
    border-bottom: 1px solid #3a3a3a !important;
    justify-content: center !important;
    padding: 0 !important;
}
.tab-nav button {
    color: #8a8a8a !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    padding: 12px 24px !important;
    transition: color 0.15s !important;
}
.tab-nav button:hover { color: #d4d4d4 !important; }
.tab-nav button.selected {
    color: #ececec !important;
    border-bottom-color: #ececec !important;
}

/* ── Code in chat ────────────────────────────── */
#chatbot code {
    background: #1a1a1a !important;
    border: 1px solid #3a3a3a !important;
    border-radius: 5px !important;
    padding: 2px 5px !important;
    font-size: 13px !important;
    color: #e8b87a !important;
}
#chatbot pre {
    background: #1a1a1a !important;
    border: 1px solid #3a3a3a !important;
    border-radius: 8px !important;
    padding: 12px 16px !important;
    margin: 8px 0 !important;
}
#chatbot pre code {
    border: none !important;
    padding: 0 !important;
    color: #d4d4d4 !important;
}

/* ── Tables in chat ──────────────────────────── */
#chatbot table {
    border-collapse: collapse !important;
    width: 100% !important;
    margin: 8px 0 !important;
}
#chatbot th {
    background: #3a3a3a !important;
    color: #ececec !important;
    padding: 8px 12px !important;
    border: 1px solid #4a4a4a !important;
    font-size: 13px !important;
}
#chatbot td {
    padding: 6px 12px !important;
    border: 1px solid #3a3a3a !important;
    font-size: 13px !important;
    color: #d4d4d4 !important;
}

/* ── Markdown in chat ────────────────────────── */
#chatbot strong { color: #ececec !important; }
#chatbot a { color: #7ab8e8 !important; }

/* ── Tools tab ───────────────────────────────── */
.tool-tab-content {
    max-width: 780px;
    margin: 0 auto;
    padding: 20px;
}

/* ── General inputs ──────────────────────────── */
input, textarea, select, .wrap {
    background: #3a3a3a !important;
    border-color: #4a4a4a !important;
    color: #ececec !important;
}
label { color: #a0a0a0 !important; }
.block { border: none !important; }
"""


# ── API ─────────────────────────────────────────────────────────────────

def call_agent(question, history, use_hyde=True):
    fh = []
    for i in range(0, len(history) - 1, 2):
        if i + 1 < len(history):
            u = history[i].get("content", "") if isinstance(history[i], dict) else str(history[i])
            b = history[i+1].get("content", "") if isinstance(history[i+1], dict) else str(history[i+1])
            fh.append([u, b])
    try:
        resp = requests.post(f"{DS_SERVER_URL}/agent/query",
                             json={"question": question, "history": fh[-5:], "use_hyde": use_hyde},
                             timeout=180)
        resp.raise_for_status()
        return resp.json()
    except requests.Timeout:
        return {"answer": "Request timed out. Please try again.", "sources": [], "tools_used": []}
    except requests.RequestException as e:
        return {"answer": f"Connection error: {e}", "sources": [], "tools_used": []}


def call_tool(name, params):
    try:
        r = requests.post(f"{DS_SERVER_URL}/tools/{name}", json=params, timeout=120)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        return {"error": str(e)}


# ── Chat Logic ──────────────────────────────────────────────────────────

def respond(message, history, use_hyde):
    if history is None:
        history = []
    if not message or not message.strip():
        return history, "", ""

    history.append({"role": "user", "content": message})
    result = call_agent(message, history, use_hyde=use_hyde)

    answer = result.get("answer", "No response.")
    sources = result.get("sources", [])
    tools_used = result.get("tools_used", [])

    history.append({"role": "assistant", "content": answer})

    # Tool summary
    tool_md = ""
    if tools_used:
        colors = {"search_specs": "#8b5cf6", "lookup_table": "#10b981",
                  "lookup_asn1": "#e8b87a", "get_procedure": "#ec4899", "get_spec_diff": "#6366f1"}
        labels = {"search_specs": "Spec Search", "lookup_table": "Table Lookup",
                  "lookup_asn1": "ASN.1", "get_procedure": "Procedure", "get_spec_diff": "Diff"}
        chips = []
        for t in tools_used:
            c = colors.get(t, "#8a8a8a")
            l = labels.get(t, t)
            chips.append(f'<span style="display:inline-block;padding:3px 10px;border-radius:10px;'
                        f'background:{c}22;color:{c};border:1px solid {c}44;'
                        f'font-size:11px;font-weight:500;margin:1px 2px">{l}</span>')
        tool_md = " ".join(chips)
        for s in sources:
            args = s.get("args", {})
            if args:
                details = " ".join(f"`{k}={v}`" for k, v in args.items() if v is not None and k != "use_hyde")
                if details:
                    tool_md += f"&nbsp;&nbsp;{details}"

    return history, "", tool_md


# ── Direct Tool Handlers ────────────────────────────────────────────────

def do_search(q, proto, k):
    p = {"query": q, "top_k": int(k)}
    if proto and proto != "all": p["protocol"] = proto
    return json.dumps(call_tool("search_specs", p), indent=2, ensure_ascii=False)[:5000]

def do_lookup(sq, cg, cv, mn, pr):
    p = {"search_query": sq or ""}
    if cg: p["cause_group"] = cg
    if cv: p["cause_value"] = int(cv)
    if mn: p["message_name"] = mn
    if pr and pr != "Any": p["presence"] = pr
    return json.dumps(call_tool("lookup_table", p), indent=2, ensure_ascii=False)[:5000]

def do_asn1(mn, ie):
    p = {}
    if mn: p["message_name"] = mn
    if ie: p["ie_name"] = ie
    return json.dumps(call_tool("lookup_asn1", p), indent=2, ensure_ascii=False)[:5000]


# ── Build UI ────────────────────────────────────────────────────────────

with gr.Blocks(title="3GPP Expert") as demo:

    # Header
    gr.HTML("""
        <div style="text-align:center;padding:32px 0 12px 0">
            <div style="display:inline-flex;align-items:center;gap:10px">
                <div style="width:36px;height:36px;border-radius:10px;background:#d4a574;
                            display:flex;align-items:center;justify-content:center">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2f2f2f" stroke-width="2.5"
                         stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 2L2 7l10 5 10-5-10-5z"/>
                        <path d="M2 17l10 5 10-5"/>
                        <path d="M2 12l10 5 10-5"/>
                    </svg>
                </div>
                <span style="font-size:20px;font-weight:600;color:#ececec">3GPP Expert</span>
            </div>
        </div>
    """)

    with gr.Tabs():

        # ── Chat ────────────────────────────────────────────
        with gr.Tab("Chat"):

            chatbot = gr.Chatbot(
                height=480, show_label=False, elem_id="chatbot",
                placeholder="<div style='text-align:center;color:#6a6a6a;padding:60px 0'>"
                            "<p style='font-size:20px;margin:0;font-weight:500'>How can I help you?</p>"
                            "<p style='font-size:14px;margin:10px 0 0 0'>Ask about 3GPP IEs, cause values, procedures, ASN.1 structures...</p>"
                            "</div>"
            )

            tool_info = gr.Markdown("", elem_id="tool-panel")

            with gr.Group(elem_id="input-area"):
                with gr.Row(elem_id="input-row"):
                    msg = gr.Textbox(
                        placeholder="Message 3GPP Expert...",
                        container=False, scale=8, elem_id="msg-input",
                        autofocus=True, lines=1, max_lines=5,
                    )
                    btn = gr.Button("\u2191", variant="primary", scale=0, elem_id="send-btn", min_width=44)

                with gr.Row(elem_id="examples-row"):
                    for ex in EXAMPLES:
                        gr.Button(ex, size="sm", elem_classes=["example-pill"]).click(
                            fn=lambda e=ex: e, inputs=[], outputs=[msg]
                        )

            with gr.Accordion("Settings", open=False, elem_classes=["settings-acc"]):
                hyde = gr.Checkbox(label="HyDE", value=True,
                                  info="Hypothetical Document Embeddings for better search")

            inputs = [msg, chatbot, hyde]
            outputs = [chatbot, msg, tool_info]
            msg.submit(fn=respond, inputs=inputs, outputs=outputs)
            btn.click(fn=respond, inputs=inputs, outputs=outputs)

        # ── Tools ───────────────────────────────────────────
        with gr.Tab("Tools"):
            with gr.Column(elem_classes=["tool-tab-content"]):
                gr.Markdown("### Direct tool access")

                with gr.Tabs():
                    with gr.Tab("Search Specs"):
                        with gr.Row():
                            s_q = gr.Textbox(label="Query", scale=3)
                            s_p = gr.Dropdown(["all","ngap","nas","xnap","f1ap","s1ap","gtp","pfcp","ran"], value="all", label="Protocol", scale=1)
                            s_k = gr.Number(label="K", value=5, precision=0, scale=0)
                        s_out = gr.Code(label="Results", language="json")
                        gr.Button("Search", variant="primary").click(fn=do_search, inputs=[s_q,s_p,s_k], outputs=s_out)

                    with gr.Tab("Table Lookup"):
                        with gr.Row():
                            t_q = gr.Textbox(label="Search", scale=2)
                            t_cg = gr.Textbox(label="Cause Group", scale=1)
                            t_cv = gr.Number(label="Value", precision=0, scale=0)
                        with gr.Row():
                            t_mn = gr.Textbox(label="Message Name", scale=2)
                            t_pr = gr.Dropdown(["Any","M","O","C"], value="Any", label="Presence", scale=0)
                        t_out = gr.Code(label="Results", language="json")
                        gr.Button("Lookup", variant="primary").click(fn=do_lookup, inputs=[t_q,t_cg,t_cv,t_mn,t_pr], outputs=t_out)

                    with gr.Tab("ASN.1"):
                        with gr.Row():
                            a_mn = gr.Textbox(label="Message Name", scale=1)
                            a_ie = gr.Textbox(label="IE Name", scale=1)
                        a_out = gr.Code(label="Results", language="json")
                        gr.Button("Lookup", variant="primary").click(fn=do_asn1, inputs=[a_mn,a_ie], outputs=a_out)

        # ── API ─────────────────────────────────────────────
        with gr.Tab("API"):
            with gr.Column(elem_classes=["tool-tab-content"]):
                gr.Markdown("""
### Endpoints
| Endpoint | Description |
|----------|-------------|
| `POST /agent/query` | Agentic Q&A |
| `POST /tools/search_specs` | Hybrid text search |
| `POST /tools/lookup_table` | IE / cause value lookup |
| `POST /tools/lookup_asn1` | ASN.1 structure query |
| `POST /tools/get_procedure` | Callflow retrieval |
| `POST /tools/get_spec_diff` | Version diff |

### Quick Test
```bash
curl -X POST http://localhost:7000/agent/query \\
  -H "Content-Type: application/json" \\
  -d '{"question": "What is IE value 23 in ngap.radioNetwork?"}'
```
                """)


demo.launch(server_name="0.0.0.0", server_port=7860, share=True, css=CSS)
