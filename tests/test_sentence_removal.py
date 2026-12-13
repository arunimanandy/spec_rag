"""Removing unsupported sentences must not leave markdown debris (** _ -) or orphan citations."""
from graphrag.grounding import split_sentences, remove_sentences, labels_in
from graphrag.app import format_answer

DRAFT = ("The SUCI conceals the SUPI. [33.501 #6.12.2]\n\n"
         "- **Home Network Identifier** is the MCC and MNC of the IMSI. [33.501 #6.12.2]\n"
         "- **Pizza toppings** are chosen by the AMF. [33.501 #6.1.3]\n"
         "- _Routing indicator_ routes to the AUSF. [33.501 #6.12.2]\n"
         "- _Made-up claim_ about lunch [24.501 #5.4.1].")


def test_citation_after_full_stop_stays_with_sentence():
    s = split_sentences(DRAFT)
    assert s[0] == "The SUCI conceals the SUPI. [33.501 #6.12.2]"
    assert all(labels_in(x) for x in s)                       # no citation-only fragments
    assert "**Pizza toppings** are chosen by the AMF. [33.501 #6.1.3]" in s   # bold kept intact


def test_removal_leaves_no_debris():
    s = split_sentences(DRAFT)
    bad = [x for x in s if "Pizza" in x or "Made-up" in x]
    out = remove_sentences(DRAFT, bad)
    assert "Pizza" not in out and "Made-up" not in out
    for line in out.splitlines():
        assert line.strip() not in ("**", "_", "-", "- **", "- _", "*")
    assert out.count("\n- ") == 2                            # the two supported bullets survive
    shown = format_answer(out, [])
    assert "**<sup>" not in shown and "_<sup>" not in shown and "- <sup>" not in shown


def test_removing_everything_in_a_bullet_drops_the_bullet():
    out = remove_sentences("Intro sentence here [24.501 #5.4.1].\n- **Only claim** fails [24.501 #5.4.1].",
                           ["**Only claim** fails [24.501 #5.4.1]."])
    assert out == "Intro sentence here [24.501 #5.4.1]."


def test_citation_bracket_styles_are_normalised():
    from graphrag.grounding import normalize_citations
    cases = {"【33.501 #6.12.2】": "[33.501 #6.12.2]", "[TS 33.501 §6.12.2]": "[33.501 #6.12.2]",
             "[33.501, 6.12.2]": "[33.501 #6.12.2]", "【33.501 #6.12.2†L4-L9】": "[33.501 #6.12.2]",
             "［23.003 #2.2B］": "[23.003 #2.2B]", "[33.501 #C.2]": "[33.501 #C.2]"}
    for raw, want in cases.items():
        assert normalize_citations(f"x {raw}.") == f"x {want}.", raw
    assert normalize_citations("bit [77] is spare") == "bit [77] is spare"
    assert labels_in(normalize_citations("SUPI Type identifies it【33.501 #6.12.2】.")) == ["33.501 #6.12.2"]
