"""Markdown tables in answers are checked row by row; figures are rendered from cited clauses."""
from graphrag.grounding import split_sentences, remove_sentences
from graphrag.app import format_answer, figures_md

TABLE = ("Keys in 5G AKA are derived as follows [33.501 #6.1.3.2.0].\n\n"
         "| Key | Derived by | Source |\n"
         "|---|---|---|\n"
         "| KAUSF | UDM/ARPF | [33.501 #A.2] |\n"
         "| KPIZZA | the chef | [33.501 #A.4] |\n"
         "| KSEAF | AUSF | [33.501 #A.6] |")


def test_rows_are_claims_header_is_not():
    s = split_sentences(TABLE)
    assert "| Key | Derived by | Source |" not in s and "|---|---|---|" not in s
    assert "| KAUSF | UDM/ARPF | [33.501 #A.2] |" in s
    assert len([x for x in s if x.startswith("|")]) == 3


def test_unsupported_row_removed_table_kept():
    out = remove_sentences(TABLE, ["| KPIZZA | the chef | [33.501 #A.4] |"])
    assert "KPIZZA" not in out
    assert "| Key | Derived by | Source |\n|---|---|---|\n| KAUSF" in out
    shown = format_answer(out, [])
    assert "| KAUSF | UDM/ARPF |<sup>2</sup> |" in shown


def test_table_with_no_rows_left_is_dropped():
    rows = [x for x in split_sentences(TABLE) if x.startswith("|")]
    out = remove_sentences(TABLE, rows)
    assert "|" not in out and out.startswith("Keys in 5G AKA")


def test_figures_markdown():
    md = figures_md([{"spec": "33.501", "number": "6.1.3.2-1", "caption": "Authentication procedure for 5G AKA",
                      "path": "C:\\x y\\fig.png"}])
    assert "**Figures**" in md and "/gradio_api/file=C:/x%20y/fig.png" in md
    assert "Figure 6.1.3.2-1 (TS 33.501) – Authentication procedure for 5G AKA" in md
    assert figures_md([]) == ""


def test_abstained_answer_gets_no_figures():
    """Figures come only from clauses the reply actually uses (regression: an abstained answer
    used to show figures of the top retrieved clauses)."""
    import inspect
    from graphrag import app
    src = inspect.getsource(app.ChatApp.respond)
    assert 'if res.get("abstained") else' in src
    assert "res[\"evidence\"][\"items\"][:5]" in src.split('if res.get("answer"):')[1].split("else:")[1][:200]
