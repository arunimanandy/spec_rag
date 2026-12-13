import pytest

from graphrag.citation_extractor import CitationExtractor, normalize

REFS = {"3": "23.502", "4": "23.003", "8": "23.501", "9": "23.502", "24": "33.501",
        "13": "24.008", "6": "RFC 4187", "1": "21.905"}


@pytest.fixture
def ex():
    return CitationExtractor("24.501", REFS)


def one(cites, kind=None):
    cites = [c for c in cites if kind is None or c.target_kind == kind]
    assert len(cites) == 1, cites
    return cites[0]


def test_intra_clause(ex):
    c = one(ex.extract("The UE shall proceed as described in clause 5.5.1.2.4."))
    assert c.target_kind == "clause" and c.target_spec is None
    assert c.targets == ["5.5.1.2.4"] and c.form == "intra"


def test_explicit_cross_spec(ex):
    c = one(ex.extract("The UE shall run the procedure as specified in clause 6.1.3 of 3GPP TS 33.501 [24]."))
    assert c.target_spec == "33.501" and c.targets == ["6.1.3"] and c.ref_label == "24"


def test_prefix_spec_then_clause(ex):
    c = one(ex.extract("The AMF selects the SMF as defined in TS 23.502 [3], clause 4.3.2.2.1."))
    assert c.target_spec == "23.502" and c.targets == ["4.3.2.2.1"]
    assert c.edge_type == "DEFINITION"


def test_bracket_only(ex):
    c = one(ex.extract("The keys are derived as specified in [24]."))
    assert c.target_kind == "spec" and c.target_spec == "33.501" and c.form == "bracket_only"


def test_clause_of_bracket(ex):
    c = one(ex.extract("The UE shall act as specified in clause 6.1.3 of [24]."))
    assert c.target_spec == "33.501" and c.targets == ["6.1.3"]


def test_bracket_with_spec_inline(ex):
    c = one(ex.extract("The table is determined as in clause 6.1.2.1.1 of [4, TS 38.211]."))
    assert c.target_spec == "38.211" and c.targets == ["6.1.2.1.1"]


def test_spec_mention(ex):
    c = one(ex.extract("The keys KAUSF and KSEAF are agreed (see 3GPP TS 33.501 [24])."))
    assert c.target_kind == "spec" and c.target_spec == "33.501"


def test_list_and(ex):
    c = one(ex.extract("The receiver shall act in accordance with subclauses 10.3.7 and 10.3.8."))
    assert c.targets == ["10.3.7", "10.3.8"] and c.edge_type == "NORMATIVE"


def test_list_commas(ex):
    c = one(ex.extract("See clauses 5.5.1.2.2, 5.5.1.2.4 and 5.5.1.2.5 for details."))
    assert c.targets == ["5.5.1.2.2", "5.5.1.2.4", "5.5.1.2.5"]


def test_range(ex):
    c = one(ex.extract("The procedures in clauses 5.4.1 to 5.4.3 apply."))
    assert c.ranges == [("5.4.1", "5.4.3")] and c.targets == []


def test_table(ex):
    c = one(ex.extract("The IE is coded as shown in Table 9.11.3.2.1."))
    assert c.target_kind == "table" and c.targets == ["9.11.3.2.1"]


def test_table_slash_spec(ex):
    c = one(ex.extract("The value is coded as in table 10.5.123/3GPP TS 24.008."))
    assert c.target_kind == "table" and c.target_spec == "24.008"


def test_annex(ex):
    c = one(ex.extract("The UE behaviour is described in Annex C."))
    assert c.target_kind == "annex" and c.targets == ["C"]


def test_annex_clause(ex):
    c = one(ex.extract("The format is given in clause C.2 of 3GPP TS 23.003 [4]."))
    assert c.targets == ["C.2"] and c.target_spec == "23.003"


@pytest.mark.parametrize("noisy", [
    "as specified in clause 4.2.2.2 of TS23.502",
    "as specified in clause 4.2.2.2 of TS 23 .502",
    "as specified in clasue 4.2.2.2 of TS 23.502",
    "as specified in sub-clause 4.2.2.2 of 3GPP TS 23.502[3]",
])
def test_noise_and_typos(ex, noisy):
    c = one(ex.extract(noisy))
    assert c.target_spec == "23.502" and c.targets == ["4.2.2.2"]


def test_self_spec_is_intra(ex):
    c = one(ex.extract("as specified in clause 5.4.2 of 3GPP TS 24.501"))
    assert c.target_spec is None


def test_present_document(ex):
    c = one(ex.extract("as specified in clause 5.4.2 of the present document"))
    assert c.target_spec is None and c.form == "intra"


def test_note_is_informative(ex):
    c = one(ex.extract("NOTE: The AMF shall act as specified in clause 7B.7 of 3GPP TS 33.501 [24]."))
    assert c.edge_type == "INFORMATIVE" and c.targets == ["7B.7"]


def test_procedural(ex):
    c = one(ex.extract("the AMF shall initiate a security mode control procedure (see clause 5.4.2)."), "clause")
    assert c.edge_type == "PROCEDURAL"


def test_rfc(ex):
    c = one(ex.extract("EAP-AKA' is specified in IETF RFC 4187 [6]."))
    assert c.target_spec == "RFC 4187"


def test_non_3gpp_bracket_is_external():
    ex = CitationExtractor("24.501", {**REFS, "31A": None})
    c = one(ex.extract("The identifier is as defined in [31A]."))
    assert c.target_spec == "EXT[31A]"


def test_dash_numbered_table(ex):
    c = one(ex.extract("Data Keys are defined in table 5.2.12.2.1-1."))
    assert c.target_kind == "table" and c.targets == ["5.2.12.2.1-1"]


def test_generic_doc_prefix_bracket():
    ex = CitationExtractor("23.501", {"97": None})
    c = one(ex.extract("lldpV2MessageTxInterval | RW | IEEE Std 802.1AB [97] table 11-2"))
    assert c.target_spec == "EXT[97]" and c.targets == ["11-2"]


def test_generic_doc_after_of():
    ex = CitationExtractor("23.502", {"74": "23.548", "126": None})
    c = one(ex.extract("as defined in clauses 6.5.2.6.2 and 6.5.2.6.3 of 23.548 [74], the V-SMF"))
    assert c.target_spec == "23.548" and c.targets == ["6.5.2.6.2", "6.5.2.6.3"]
    c = one(ex.extract("follows the recommendation of clause 14.3 of IEEE Std 1588 [126], with"))
    assert c.target_spec == "EXT[126]"


def test_units_are_not_clauses(ex):
    assert [c for c in ex.extract("delay the actions defined in this clause 60 ms from the moment") if c.target_kind == "clause"] == []


def test_annex_number_case_sensitive(ex):
    cites = ex.extract("The UE may derive MSK as per Annex F and as described in RFC 5448 [6].")
    ann = one(cites, "annex")
    assert ann.targets == ["F"]


def test_inherited_spec(ex):
    cites = ex.extract("the UE should use, see TS 38.214 [19], clause 6.1, table 6.2.3.2-1.")
    tab = one(cites, "table")
    assert tab.target_spec == "38.214"


def test_technology_name_not_clause(ex):
    c = one(ex.extract("the UE shall proceed as specified in clause 4.8.3 and 3G access"))
    assert c.targets == ["4.8.3"]


def test_annex_normative_in_spec(ex):
    c = one(ex.extract("see Annex L (normative) in TS 26.247 [68] for details"), "annex")
    assert c.target_spec == "26.247" and c.targets == ["L"]


def test_unknown_bracket_ignored(ex):
    assert ex.extract("bit [77] of octet 3 is spare") == []


def test_two_citations_in_sentence(ex):
    cites = ex.extract("The UE shall perform the registration procedure as specified in clause 5.5.1 "
                       "and use the identifier defined in 3GPP TS 23.003 [4].")
    kinds = sorted((c.target_kind, c.target_spec) for c in cites)
    assert kinds == [("clause", None), ("spec", "23.003")]
    by = {c.target_spec: c for c in cites}
    assert by["23.003"].edge_type == "DEFINITION"


def test_normalize_glue():
    assert "TS 23.502 [8]" in normalize("TS23.502[8]")
