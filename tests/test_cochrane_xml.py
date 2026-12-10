from pathlib import Path

import xml.etree.ElementTree as ET

import pytest

from cochrane_bench.data_io.cochrane_xml import _strategies_from_table

from cochrane_bench.data_io.cochrane_xml import parse_review_xml


def test_metadata(review_xml):
    doc = parse_review_xml(review_xml, "PMC12994130")
    assert doc.pmcid == "PMC12994130"
    assert doc.pmid == "34190962"
    assert doc.doi == "10.1002/14651858.CD015882"
    assert doc.pub_year == 2026
    assert doc.article_type == "systematic-review"
    assert "Brexanolone" in doc.title


def test_eligibility(review_xml):
    doc = parse_review_xml(review_xml, "PMC12994130")
    e = doc.eligibility
    assert "Randomised controlled trials" in e.types_of_studies
    assert "postpartum depression" in e.types_of_participants
    assert "Brexanolone" in e.types_of_interventions
    # nested primary + secondary outcomes are merged
    assert "Depression response" in e.types_of_outcomes
    assert "Adverse events" in e.types_of_outcomes
    assert not e.is_empty()


def test_search_strategies_nested_layout(review_xml):
    doc = parse_review_xml(review_xml, "PMC12994130")
    dbs = {s.database for s in doc.search_strategies}
    assert any("MEDLINE" in d for d in dbs)
    assert any("CENTRAL" in d for d in dbs)
    medline = next(s for s in doc.search_strategies if "MEDLINE" in s.database)
    assert medline.lines[0].startswith("#1")
    assert len(medline.lines) == 3


def test_search_methods_text(review_xml):
    doc = parse_review_xml(review_xml, "PMC12994130")
    assert "CENTRAL" in doc.search_methods_text
    assert "MEDLINE" in doc.search_methods_text


def test_included_studies(review_xml):
    doc = parse_review_xml(review_xml, "PMC12994130")
    ids = {s.study_id for s in doc.included_studies}
    assert ids == {"Deligiannidis 2021", "Kanes 2017"}
    delig = next(s for s in doc.included_studies if s.study_id == "Deligiannidis 2021")
    # two citations -> two PMIDs collected, provenance suffix stripped
    assert set(delig.pmids) == {"34190962", "34190963"}
    assert delig.dois == ["10.1001/jamapsychiatry.2021.1559"]


def test_excluded_studies(review_xml):
    doc = parse_review_xml(review_xml, "PMC12994130")
    ids = {s.study_id for s in doc.excluded_studies}
    assert ids == {"Meltzer-Brody 2019"}
    assert doc.excluded_studies[0].pmids == ["30819558"]


def test_additional_references_ignored(review_xml):
    doc = parse_review_xml(review_xml, "PMC12994130")
    all_pmids = {p for s in doc.included_studies + doc.excluded_studies for p in s.pmids}
    # the "Additional references" pmid must not leak into study sets
    assert "99999999" not in all_pmids


def test_characteristics_included(review_xml):
    doc = parse_review_xml(review_xml, "PMC12994130")
    rows = {r.study_id: r for r in doc.characteristics_included}
    assert set(rows) == {"Deligiannidis 2021", "Kanes 2017"}
    delig = rows["Deligiannidis 2021"]
    assert "RCT" in delig.methods
    assert "PPD" in delig.participants
    assert "placebo" in delig.interventions
    assert "HAM-D" in delig.outcomes
    assert "manufacturer" in delig.notes
    # ref_id is resolved (path (a)) from the table-wrap caption's own <xref
    # rid=...> -- see review_sample.xml's tbl1/tbl2 captions -- and lines up
    # with the matching ref-list <ref-list id="s1"/"s2"> StudyReference.ref_id.
    assert delig.ref_id == "s1"
    assert rows["Kanes 2017"].ref_id == "s2"


def test_characteristics_excluded(review_xml):
    doc = parse_review_xml(review_xml, "PMC12994130")
    assert len(doc.characteristics_excluded) == 1
    row = doc.characteristics_excluded[0]
    assert row.study_id == "Meltzer-Brody 2019"
    assert "reason for exclusion" in row.raw_fields


def test_characteristics_cell_break_spacing(review_xml):
    xml = review_xml.replace(
        "Study design: RCT. Location: USA.",
        "Design: randomised<break/>Participants: adults",
    ).replace("Not an RCT.", "Design: observational<break/>Participants: adults")
    doc = parse_review_xml(xml, "PMC12994130")
    row = next(
        r for r in doc.characteristics_included if r.study_id == "Deligiannidis 2021"
    )
    assert row.methods == "Design: randomised Participants: adults"
    assert doc.characteristics_excluded[0].raw_fields["reason for exclusion"] == (
        "Design: observational Participants: adults"
    )


_WIDE_EXCLUDED_TABLE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7800001</article-id>"
    "<title-group><article-title>Vestibular therapy review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<sec><title>Characteristics of excluded studies [ordered by study ID]</title>"
    "<p><table-wrap id='tblf1'><table><thead>"
    "<tr><th>Study</th><th>Reason for exclusion</th></tr>"
    "</thead><tbody>"
    "<tr><td><xref rid='bbs2-0001' ref-type='ref-list'>Aquaroni 2016</xref></td>"
    "<td>This RCT included older adults with vestibular disorders, but not "
    "specifically participants with PPPD.</td></tr>"
    "<tr><td><xref rid='bbs2-0002' ref-type='ref-list'>Brown 2018</xref></td>"
    "<td>Wrong comparator.</td></tr>"
    "</tbody></table></table-wrap></p>"
    "</sec>"
    "<ref-list id='bbs2-0001'><title>Aquaroni 2016 {published data only}</title>"
    "<ref><mixed-citation>Aquaroni et al. 2016.</mixed-citation></ref></ref-list>"
    "<ref-list id='bbs2-0002'><title>Brown 2018 {published data only}</title>"
    "<ref><mixed-citation>Brown et al. 2018.</mixed-citation></ref></ref-list>"
    "</back></article>"
)


def test_characteristics_excluded_wide_table_fallback():
    """Regression: ~280/531 reviews carry the excluded-studies Characteristics
    section as ONE wide table (Study | Reason for exclusion, one row per study,
    no per-study <table-wrap>/<caption>), with the Study cell an
    <xref ref-type="ref-list"> pointing at the study's ref-list id in <back>
    (real shape: PMC10011873 / CD015333, section id CD015333-sec-0089). The
    vertical-table path (_row_from_table_wrap/_has_characteristics_field) never
    matches this shape -- its row keys are study names, not "...exclusion..."
    -- so it must fall back to the wide-table parser rather than silently
    returning an empty list. The header row is skipped because its cells are
    <th> (not <td>), regardless of xref content."""
    doc = parse_review_xml(_WIDE_EXCLUDED_TABLE_XML, "PMC7800001")
    rows = {r.study_id: r for r in doc.characteristics_excluded}
    assert set(rows) == {"Aquaroni 2016", "Brown 2018"}
    aquaroni = rows["Aquaroni 2016"]
    assert aquaroni.ref_id == "bbs2-0001"
    assert "vestibular disorders" in aquaroni.raw_fields["reason for exclusion"]
    brown = rows["Brown 2018"]
    assert brown.ref_id == "bbs2-0002"
    assert brown.raw_fields["reason for exclusion"] == "Wrong comparator."
    assert any(
        w.startswith("characteristics_excluded: parsed via wide single-table fallback")
        for w in doc.parse_warnings
    )


_WIDE_EXCLUDED_TABLE_BIBR_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC4916932</article-id>"
    "<title-group><article-title>LF-LAM for TB diagnosis review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<sec><title>Characteristics of excluded studies [ordered by study ID]</title>"
    "<p><table-wrap><table><thead>"
    "<tr><th>Study</th><th>Reason for exclusion</th></tr>"
    "</thead><tbody>"
    "<tr><td><xref rid='bbs2-0013' ref-type='bibr'>Achkar 2011</xref></td>"
    "<td>Review/editorial/commentary</td></tr>"
    "<tr><td><xref rid='bbs2-0014' ref-type='bibr'>Agha 2013</xref></td>"
    "<td>Index test not studied</td></tr>"
    "</tbody></table></table-wrap></p>"
    "</sec>"
    "<ref id='bbs2-0013'><mixed-citation>Achkar et al. 2011.</mixed-citation></ref>"
    "<ref id='bbs2-0014'><mixed-citation>Agha et al. 2013.</mixed-citation></ref>"
    "</back></article>"
)


def test_characteristics_excluded_wide_table_bibr_xref():
    """Regression (PMC4916932/CD011420, section id CD011420-sec2-0026): the
    wide excluded-studies table's Study-cell xref is sometimes
    ``ref-type="bibr"`` pointing at a *direct* <ref id=...> in <back> rather
    than a nested <ref-list> (``ref-type="ref-list"``). Both must be accepted
    by the wide-table parser so the reason text is captured. This fixture's
    <ref>s sit bare under <back> with no categorized wrapping <ref-list>, so
    excluded_studies stays empty here regardless -- for the real-document case
    where they *are* wrapped in an excluded-study <ref-list> with no
    per-study nesting, see
    test_excluded_studies_bare_ref_categorized_list (cochrane_xml.py's
    _study_from_bare_ref fallback recovers the PMID join there). Either way
    the reason text itself must not be silently lost from
    characteristics_excluded."""
    doc = parse_review_xml(_WIDE_EXCLUDED_TABLE_BIBR_XML, "PMC4916932")
    rows = {r.study_id: r for r in doc.characteristics_excluded}
    assert set(rows) == {"Achkar 2011", "Agha 2013"}
    achkar = rows["Achkar 2011"]
    assert achkar.ref_id == "bbs2-0013"
    assert achkar.raw_fields["reason for exclusion"] == "Review/editorial/commentary"
    agha = rows["Agha 2013"]
    assert agha.ref_id == "bbs2-0014"
    assert agha.raw_fields["reason for exclusion"] == "Index test not studied"


_BARE_REF_CATEGORIZED_LIST_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC4916932</article-id>"
    "<title-group><article-title>LF-LAM for TB diagnosis review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<sec><title>Characteristics of excluded studies [ordered by study ID]</title>"
    "<p><table-wrap><table><thead>"
    "<tr><th>Study</th><th>Reason for exclusion</th></tr>"
    "</thead><tbody>"
    "<tr><td><xref rid='bbs2-0013' ref-type='bibr'>Achkar 2011</xref></td>"
    "<td>Review/editorial/commentary</td></tr>"
    "</tbody></table></table-wrap></p>"
    "</sec>"
    "<ref-list><title>References</title>"
    "<ref-list id='bbs1-0001'><title>References to studies included in this review</title>"
    "<ref id='bbs2-0001'><mixed-citation publication-type='journal'>"
    "<name name-style='western'><surname>Steingart</surname><given-names>KR</given-names></name>, et al. "
    "<article-title>Xpert accuracy.</article-title> <source>IJTLD</source><year>2014</year>."
    "<pub-id pub-id-type='pmid'>25087616</pub-id></mixed-citation></ref>"
    "</ref-list>"
    "<ref-list id='bbs1-0002'><title>References to studies excluded from this review</title>"
    "<ref id='bbs2-0013'><mixed-citation publication-type='journal'>"
    "<name name-style='western'><surname>Achkar</surname><given-names>JM</given-names></name>, et al. "
    "<article-title>Adjunctive tests.</article-title> <source>JID</source><year>2011</year>."
    "<pub-id pub-id-type='pmid'>21996695</pub-id></mixed-citation></ref>"
    "</ref-list>"
    "</ref-list>"
    "</back></article>"
)


def test_excluded_studies_bare_ref_categorized_list():
    """Regression (PMC4916932/CD011420 and 5 other NC-tier reviews, e.g.
    PMC6555588/CD009593 which loses 215 excluded + all included PMIDs without
    this fallback): "References to studies included/excluded from this
    review" is sometimes a flat <ref-list> with no per-study nested
    <ref-list> at all -- just bare <ref> children. Before
    ``_study_from_bare_ref``, ``_ref_lists_by_category`` found
    ``entry_lists`` empty for this shape and silently dropped every PMID in
    BOTH the included and excluded categories. There is no study label on a
    bare <ref>, so the study_id is reconstructed as "Surname Year" from the
    citation -- this matches the anchor text a Characteristics-table xref
    uses for the same rid (compare the "Achkar 2011" xref text in
    test_characteristics_excluded_wide_table_bibr_xref, taken from the same
    real review), so the PMID-level join in _match_excluded_reasons (keyed
    primarily on ref_id, not study_id) now succeeds end to end."""
    doc = parse_review_xml(_BARE_REF_CATEGORIZED_LIST_XML, "PMC4916932")
    assert len(doc.included_studies) == 1
    steingart = doc.included_studies[0]
    assert steingart.study_id == "Steingart 2014"
    assert steingart.ref_id == "bbs2-0001"
    assert steingart.pmids == ["25087616"]

    assert len(doc.excluded_studies) == 1
    achkar = doc.excluded_studies[0]
    assert achkar.study_id == "Achkar 2011"
    assert achkar.ref_id == "bbs2-0013"
    assert achkar.pmids == ["21996695"]


_WIDE_EXCLUDED_TABLE_NO_XREF_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC4981642</article-id>"
    "<title-group><article-title>Immunisation coverage review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<sec id='sec02'><title>Characteristics of excluded studies [ordered by study ID]</title>"
    "<table-wrap id='tabl15'><table><tbody>"
    "<tr><th>Study</th><th>Reason for exclusion</th></tr>"
    "<tr><td>Abdul Rahman 2013</td>"
    "<td>A lantern comparison with one workshop per restorative and comparator group</td></tr>"
    "<tr><td>Alto 1989</td><td>Observational study</td></tr>"
    "</tbody></table></table-wrap>"
    "</sec>"
    "</back></article>"
)


def test_characteristics_excluded_wide_table_no_xref():
    """Regression (PMC4981642, section id sec02): a wide excluded-studies
    table with NO xrefs at all -- plain study-name text in cell 0 -- and no
    <thead> wrapper (the header row is a bare <tr><th>...</th><th>...</th></tr>
    inside <tbody>). The header row must not be captured as a fake study (it
    has <th> cells, not <td>), and the plain-text data rows must still be
    captured with ref_id=="" (no PMID-joinable rid, but the reason text is
    real data worth keeping)."""
    doc = parse_review_xml(_WIDE_EXCLUDED_TABLE_NO_XREF_XML, "PMC4981642")
    rows = {r.study_id: r for r in doc.characteristics_excluded}
    assert set(rows) == {"Abdul Rahman 2013", "Alto 1989"}
    assert "Study" not in rows  # header row must not leak in as a fake study
    abdul = rows["Abdul Rahman 2013"]
    assert abdul.ref_id == ""
    assert "lantern comparison with one workshop" in abdul.raw_fields["reason for exclusion"]
    alto = rows["Alto 1989"]
    assert alto.ref_id == ""
    assert alto.raw_fields["reason for exclusion"] == "Observational study"


_MERGED_VERTICAL_AND_WIDE_EXCLUDED_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7800002</article-id>"
    "<title-group><article-title>Mixed-shape excluded-studies review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<sec><title>Characteristics of excluded studies [ordered by study ID]</title>"
    # A genuine vertical per-study table-wrap (the shape _row_from_table_wrap handles).
    "<table-wrap><caption><title>Vertical Study 2020</title></caption><table><tbody>"
    "<tr><td>Reason for exclusion</td><td>Vertical reason text.</td></tr>"
    "</tbody></table></table-wrap>"
    # A separate wide table for other studies in the SAME section.
    "<table-wrap><table><thead>"
    "<tr><th>Study</th><th>Reason for exclusion</th></tr>"
    "</thead><tbody>"
    "<tr><td><xref rid='bbs2-0099' ref-type='ref-list'>Wide Study A</xref></td>"
    "<td>Wide reason A.</td></tr>"
    "<tr><td><xref rid='bbs2-0100' ref-type='ref-list'>Wide Study B</xref></td>"
    "<td>Wide reason B.</td></tr>"
    "</tbody></table></table-wrap>"
    "</sec>"
    "<ref-list id='bbs2-0099'><title>Wide Study A</title>"
    "<ref><mixed-citation>Wide Study A citation.</mixed-citation></ref></ref-list>"
    "<ref-list id='bbs2-0100'><title>Wide Study B</title>"
    "<ref><mixed-citation>Wide Study B citation.</mixed-citation></ref></ref-list>"
    "</back></article>"
)


def test_characteristics_excluded_vertical_and_wide_merge():
    """Synthetic: a review carrying BOTH a genuine vertical
    Characteristics-of-excluded-studies table-wrap for one study AND a
    separate wide table for other studies in the same section must end up with
    both the vertical-parsed study and the wide-parsed studies in
    characteristics_excluded together -- the wide-table fallback must not be
    gated on "only if the vertical loop found zero rows" (one vertical row
    must not suppress every valid wide row)."""
    doc = parse_review_xml(_MERGED_VERTICAL_AND_WIDE_EXCLUDED_XML, "PMC7800002")
    ids = {r.study_id for r in doc.characteristics_excluded}
    assert ids == {"Vertical Study 2020", "Wide Study A", "Wide Study B"}
    rows = {r.study_id: r for r in doc.characteristics_excluded}
    assert rows["Vertical Study 2020"].raw_fields["reason for exclusion"] == "Vertical reason text."
    assert rows["Wide Study A"].ref_id == "bbs2-0099"
    assert rows["Wide Study B"].ref_id == "bbs2-0100"
    assert any(
        w.startswith("characteristics_excluded: parsed via wide single-table fallback (2 rows)")
        for w in doc.parse_warnings
    )


_INCLUDED_REF_ID_LINKAGE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7900001</article-id>"
    "<title-group><article-title>Ref id linkage review</article-title></title-group>"
    "</article-meta></front>"
    "<body>"
    "<sec><title>Objectives</title><p>Assess X.</p></sec>"
    "<sec><title>Discussion</title>"
    "<p>Findings were consistent with prior work "
    "(<xref rid='s2' ref-type='bibr'>Jones 2021</xref>).</p>"
    "<p>Two ambiguous prose citations of the same label: "
    "(<xref rid='s3' ref-type='bibr'>Doe 2019</xref>) and "
    "(<xref rid='s4' ref-type='bibr'>Doe 2019</xref>).</p>"
    "</sec>"
    "</body>"
    "<back>"
    "<sec><title>Characteristics of included studies</title>"
    "<table-wrap id='tbl1'>"
    "<caption><title><xref ref-type='ref-list' rid='s1'>Smith 2020</xref></title></caption>"
    "<table><tbody><tr><td>Methods</td><td>RCT, Smith.</td></tr></tbody></table>"
    "</table-wrap>"
    "<table-wrap id='tbl2'>"
    "<caption><title>Jones 2021</title></caption>"
    "<table><tbody><tr><td>Methods</td><td>RCT, Jones.</td></tr></tbody></table>"
    "</table-wrap>"
    "<table-wrap id='tbl3'>"
    "<caption><title>Doe 2019</title></caption>"
    "<table><tbody><tr><td>Methods</td><td>RCT, Doe.</td></tr></tbody></table>"
    "</table-wrap>"
    "<table-wrap id='tbl4'>"
    "<caption><title>Lee 2022</title></caption>"
    "<table><tbody><tr><td>Methods</td><td>RCT, Lee.</td></tr></tbody></table>"
    "</table-wrap>"
    "</sec>"
    "<ref-list id='bbs1'>"
    "<title>References to studies included in this review</title>"
    "<ref-list id='s1'><title>Smith 2020 {published data only}</title>"
    "<ref><mixed-citation>Smith et al. 2020.<pub-id pub-id-type='pmid'>10000001</pub-id></mixed-citation></ref>"
    "</ref-list>"
    "<ref-list id='s2'><title>Jones 2021 {published data only}</title>"
    "<ref><mixed-citation>Jones et al. 2021.<pub-id pub-id-type='pmid'>10000002</pub-id></mixed-citation></ref>"
    "</ref-list>"
    "<ref-list id='s3'><title>Doe 2019a {published data only}</title>"
    "<ref><mixed-citation>Doe et al. 2019a.<pub-id pub-id-type='pmid'>10000003</pub-id></mixed-citation></ref>"
    "</ref-list>"
    "<ref-list id='s4'><title>Doe 2019b {published data only}</title>"
    "<ref><mixed-citation>Doe et al. 2019b.<pub-id pub-id-type='pmid'>10000004</pub-id></mixed-citation></ref>"
    "</ref-list>"
    "<ref-list id='s5'><title>Lee 2022 {published data only}</title>"
    "<ref><mixed-citation>Lee et al. 2022.<pub-id pub-id-type='pmid'>10000005</pub-id></mixed-citation></ref>"
    "</ref-list>"
    "</ref-list>"
    "</back></article>"
)


def test_characteristics_included_ref_id_linkage():
    """Synthetic (issue: study-identity linkage), covering all four resolution
    shapes for CharacteristicsRow.ref_id on the included side:

    - tbl1 "Smith 2020": caption HAS an <xref rid=...> -- path (a),
      _caption_study_id_and_ref_id -- resolves directly, unaffected by
      anything below.
    - tbl2 "Jones 2021": caption carries plain text, NO xref -- path (a)
      finds nothing, but a <xref ref-type="bibr"> citing the identical label
      exists elsewhere in the review's prose (Discussion) and its rid
      resolves to exactly one included StudyReference -- path (b),
      _resolve_missing_included_ref_ids, adopts it.
    - tbl3 "Doe 2019": caption has no xref either, and the SAME label is
      cited twice in prose with two DIFFERENT rids ('s3'/'s4'), each a real
      but DIFFERENT included StudyReference ('Doe 2019a'/'Doe 2019b') -- the
      label resolves to more than one study, so path (b) must NOT adopt
      either rid; ref_id stays "".
    - tbl4 "Lee 2022": caption has no xref and no prose citation exists for
      it anywhere -- path (b) finds no candidate at all; ref_id stays "".
    """
    doc = parse_review_xml(_INCLUDED_REF_ID_LINKAGE_XML, "PMC7900001")
    rows = {r.study_id: r for r in doc.characteristics_included}
    assert set(rows) == {"Smith 2020", "Jones 2021", "Doe 2019", "Lee 2022"}
    assert rows["Smith 2020"].ref_id == "s1"
    assert rows["Jones 2021"].ref_id == "s2"
    assert rows["Doe 2019"].ref_id == ""
    assert rows["Lee 2022"].ref_id == ""


def test_no_fatal_warnings_on_good_review(review_xml):
    doc = parse_review_xml(review_xml, "PMC12994130")
    assert not any(w.startswith("fatal") for w in doc.parse_warnings)


def test_protocol_flat_search_layout(protocol_xml):
    doc = parse_review_xml(protocol_xml, "PMC10000001")
    assert doc.article_type == "protocol"
    assert not doc.included_studies
    dbs = {s.database for s in doc.search_strategies}
    assert "MEDLINE" in dbs
    assert "Embase" in dbs
    medline = next(s for s in doc.search_strategies if s.database == "MEDLINE")
    assert medline.lines == ["1. vitamin D.mp.", "2. falls.mp."]


_ABSTRACT_ONLY_PROTOCOL_XML = (
    "<article article-type='systematic-review'>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC12994130</article-id>"
    "<subject>Medicine General &amp; Introductory Medical Sciences</subject>"
    "<title-group><article-title>Interventions to change the school food "
    "environment for improving child health</article-title></title-group>"
    "<abstract><sec><title>Objectives</title>"
    "<p>This is a protocol for a Cochrane Review (intervention). The objectives "
    "are as follows: To assess the effects of interventions.</p>"
    "</sec></abstract>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "</article>"
)


def test_protocol_detected_from_abstract_boilerplate():
    """Regression (REMAINING_WORK.md §1.5): a genuine protocol whose *title*
    lacks the word "protocol" and whose JATS ``article-type`` is
    ``systematic-review`` must still be classified as a protocol via its
    abstract boilerplate -- and must not warn about missing included
    studies/characteristics, which a protocol legitimately lacks."""
    doc = parse_review_xml(_ABSTRACT_ONLY_PROTOCOL_XML, "PMC12994130")
    assert doc.article_type == "protocol"
    assert not doc.included_studies
    assert "studies: no included studies parsed" not in doc.parse_warnings
    assert (
        "characteristics: no included-study tables parsed"
        not in doc.parse_warnings
    )


def test_study_data_lives_in_back():
    """Regression: study ref-lists, Characteristics tables, and the search
    appendix live under <back> in real Cochrane JATS -- the parser must scope
    there, not only <body>."""
    from tests.conftest import FIXTURES

    xml = (FIXTURES / "review_sample.xml").read_text(encoding="utf-8")
    assert "</body>" in xml and "<back>" in xml
    # The characteristics/study/search markup must sit after <body> closes.
    back_start = xml.index("<back>")
    assert xml.index("References to studies included in this review") > back_start
    assert xml.index("Characteristics of included studies") > back_start
    doc = parse_review_xml(xml, "PMC12994130")
    assert doc.included_studies and doc.characteristics_included and doc.search_strategies


_U2028 = " "
_SEARCH_TABLE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7000001</article-id>"
    "<title-group><article-title>Table search review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategies</title><p><table-wrap><table><tbody>"
    "<tr><td><bold>CENTRAL (CRS)</bold></td><td><bold>MEDLINE (Ovid)</bold></td></tr>"
    "<tr>"
    f"<td>1 MeSH descriptor Dizziness{_U2028}2 vertigo{_U2028}3 #1 OR #2</td>"
    f"<td>1 exp Vertigo/{_U2028}2 dizziness.mp.{_U2028}3 1 or 2</td>"
    "</tr>"
    "</tbody></table></table-wrap></p></app>"
    "</back></article>"
)


def test_search_strategies_table_layout():
    """Regression: databases-as-columns table with U+2028-separated lines."""
    doc = parse_review_xml(_SEARCH_TABLE_XML, "PMC7000001")
    dbs = {s.database for s in doc.search_strategies}
    assert any("CENTRAL" in d for d in dbs)
    assert any("MEDLINE" in d for d in dbs)
    central = next(s for s in doc.search_strategies if "CENTRAL" in s.database)
    # U+2028 must be split into separate lines, not collapsed into one blob.
    assert central.lines == ["1 MeSH descriptor Dizziness", "2 vertigo", "3 #1 OR #2"]


_OVERVIEW_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC9000001</article-id>"
    "<title-group><article-title>Interventions for X: an overview of Cochrane Reviews</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<ref-list><title>References to included reviews</title>"
    "<ref-list><title>Foo 2020</title><mixed-citation>"
    "<pub-id pub-id-type='pmid'>11111111</pub-id></mixed-citation></ref-list>"
    "<ref-list><title>Bar 2021</title><mixed-citation>"
    "<pub-id pub-id-type='pmid'>22222222</pub-id></mixed-citation></ref-list>"
    "</ref-list>"
    "<ref-list><title>References to excluded reviews</title>"
    "<ref-list><title>Baz 2019</title><mixed-citation>"
    "<pub-id pub-id-type='pmid'>33333333</pub-id></mixed-citation></ref-list>"
    "</ref-list>"
    "</back></article>"
)


def test_overview_of_reviews_classified_not_empty():
    """Regression: an overview-of-reviews article's "References to included
    reviews" ref-list (the included unit is a *review*, not a primary study)
    must not be misread as "no included studies parsed"."""
    doc = parse_review_xml(_OVERVIEW_XML, "PMC9000001")
    assert doc.article_type == "overview"
    assert not doc.included_studies  # no primary-study ref-list -- correct
    assert {r.study_id for r in doc.included_reviews} == {"Foo 2020", "Bar 2021"}
    assert {r.study_id for r in doc.excluded_reviews} == {"Baz 2019"}
    assert "studies: no included studies parsed" not in doc.parse_warnings
    assert "characteristics: no included-study tables parsed" not in doc.parse_warnings


_RECONCILE_MISMATCH_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7100001</article-id>"
    "<title-group><article-title>Intervention review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<ref-list><title>References to studies included in this review</title>"
    "<ref-list><title>Smith 2019</title><mixed-citation>"
    "<pub-id pub-id-type='pmid'>11111111</pub-id></mixed-citation></ref-list>"
    "<ref-list><title>Jones 2020</title><mixed-citation>"
    "<pub-id pub-id-type='pmid'>22222222</pub-id></mixed-citation></ref-list>"
    "</ref-list>"
    "<sec><title>Characteristics of included studies</title>"
    "<table-wrap><caption><title>Smith 2019</title></caption><table><tbody>"
    "<tr><td>Methods</td><td>RCT</td></tr></tbody></table></table-wrap>"
    "</sec>"
    "</back></article>"
)


def test_study_id_reconciliation_warns_on_mismatch():
    """Regression (REMAINING_WORK.md §4): a study in the included ref-list with
    no matching Characteristics table (or vice versa) is surfaced as a
    ``reconcile:`` warning for a validator, not silently dropped. "Jones 2020"
    vs "Smith 2019" is a genuinely different study -- no keys_reconcile_loose
    pattern covers it, so this must stay green under the loosened comparison
    too (verified: no shared prefix, no particle, no attached year letter, no
    year token to key a middle-initial drop off)."""
    doc = parse_review_xml(_RECONCILE_MISMATCH_XML, "PMC7100001")
    # Jones 2020 is in the ref-list but has no Characteristics table.
    assert any(
        w.startswith("reconcile:") and "no Characteristics table" in w
        for w in doc.parse_warnings
    )


_RECONCILE_LOOSE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7100002</article-id>"
    "<title-group><article-title>Loose reconcile review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<ref-list><title>References to studies included in this review</title>"
    "<ref-list><title>Drain 2014</title><mixed-citation>"
    "<pub-id pub-id-type='pmid'>11111111</pub-id></mixed-citation></ref-list>"
    "<ref-list><title>Peñata 2016</title><mixed-citation>"
    "<pub-id pub-id-type='pmid'>22222222</pub-id></mixed-citation></ref-list>"
    "</ref-list>"
    "<sec><title>Characteristics of included studies</title>"
    "<table-wrap><caption><title>Drain 2014a</title></caption><table><tbody>"
    "<tr><td>Methods</td><td>RCT (site A)</td></tr></tbody></table></table-wrap>"
    "<table-wrap><caption><title>Drain 2014b</title></caption><table><tbody>"
    "<tr><td>Methods</td><td>RCT (site B)</td></tr></tbody></table></table-wrap>"
    "<table-wrap><caption><title>Penata 2016</title></caption><table><tbody>"
    "<tr><td>Methods</td><td>RCT</td></tr></tbody></table></table-wrap>"
    "</sec>"
    "</back></article>"
)


def test_study_id_reconciliation_tolerates_loose_mismatch_patterns():
    """Issue #11 Turn C: a single reference ("Drain 2014") covering several
    per-site Characteristics tables ("Drain 2014a"/"2014b", the year-letter
    suffix pattern) and a diacritic-only spelling difference ("Peñata 2016"
    vs "Penata 2016") must NOT trigger a reconcile: warning -- these are
    exactly the loose patterns keys_reconcile_loose exists to absorb, not
    genuine mismatches for a validator to chase."""
    doc = parse_review_xml(_RECONCILE_LOOSE_XML, "PMC7100002")
    assert not any(w.startswith("reconcile:") for w in doc.parse_warnings)


_NON_STUDY_TABLE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7200001</article-id>"
    "<title-group><article-title>Intervention review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<sec><title>Characteristics of included studies</title>"
    # A genuine per-study Characteristics table (has standard fields).
    "<table-wrap><caption><title>Smith 2019</title></caption><table><tbody>"
    "<tr><td>Methods</td><td>RCT</td></tr>"
    "<tr><td>Participants</td><td>100 adults</td></tr>"
    "</tbody></table></table-wrap>"
    # A descriptive summary table nested in the same section: studies as
    # columns, no standard field labels -> must NOT be captured as a study row.
    "<table-wrap><caption><title>Details of study participants</title></caption>"
    "<table><tbody>"
    "<tr><td>Study</td><td>Smith 2019</td><td>Jones 2020</td></tr>"
    "<tr><td>N randomised</td><td>100</td><td>80</td></tr>"
    "</tbody></table></table-wrap>"
    "</sec>"
    "</back></article>"
)


def test_non_study_table_not_captured_as_characteristics():
    """Regression (REMAINING_WORK.md §4 follow-on): a descriptive summary table
    (studies-as-columns, no Methods/Participants/... field labels) sitting in
    the Characteristics-of-included-studies section must not be captured as a
    bogus study row."""
    doc = parse_review_xml(_NON_STUDY_TABLE_XML, "PMC7200001")
    ids = {r.study_id for r in doc.characteristics_included}
    assert ids == {"Smith 2019"}
    assert not any("Details of study" in i for i in ids)


def test_study_id_reconciliation_silent_when_aligned(review_xml):
    """No ``reconcile:`` warning when the ref-list and Characteristics tables
    describe the same studies (the good-review fixture)."""
    doc = parse_review_xml(review_xml, "PMC12994130")
    assert not any(w.startswith("reconcile:") for w in doc.parse_warnings)


_FLAT_REFLIST_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7300001</article-id>"
    "<title-group><article-title>Diabetes as a risk factor for tuberculosis"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    # A single flat, UNcategorized reference list (no "included in this review").
    "<ref-list><title>References</title>"
    "<ref><mixed-citation>Some ref</mixed-citation></ref></ref-list>"
    # ...but Characteristics-of-included-studies tables ARE present.
    "<sec><title>Characteristics of included studies</title>"
    "<table-wrap><caption><title>Agarwal 2017</title></caption><table><tbody>"
    "<tr><td>Methods</td><td>RCT</td></tr></tbody></table></table-wrap>"
    "<table-wrap><caption><title>Aibana 2016</title></caption><table><tbody>"
    "<tr><td>Methods</td><td>cohort</td></tr></tbody></table></table-wrap>"
    "</sec>"
    "</back></article>"
)


def test_included_derived_from_characteristics_when_reflist_flat():
    """Regression (REMAINING_WORK.md §2/§4): a review with a flat/uncategorized
    ref-list but populated Characteristics-of-included-studies tables must
    recover its included studies from those tables -- fixing coverage and
    article-type -- rather than being flagged as having no included studies."""
    doc = parse_review_xml(_FLAT_REFLIST_XML, "PMC7300001")
    assert {s.study_id for s in doc.included_studies} == {"Agarwal 2017", "Aibana 2016"}
    # derived studies carry no PMIDs (the flat ref-list doesn't key them)
    assert all(not s.pmids for s in doc.included_studies)
    # misfiled "unknown" is corrected to systematic-review once studies are known
    assert doc.article_type == "systematic-review"
    assert "studies: no included studies parsed" not in doc.parse_warnings
    assert any(w.startswith("studies-derived:") for w in doc.parse_warnings)


def test_included_not_derived_for_empty_review():
    """No derivation when there are genuinely no Characteristics tables either
    (a truly empty/gap review stays flagged, not silently fabricated)."""
    xml = _FLAT_REFLIST_XML.replace(
        "<sec><title>Characteristics of included studies</title>", "<sec><title>Nothing</title>"
    )
    doc = parse_review_xml(xml, "PMC7300002")
    assert not doc.included_studies
    assert "studies: no included studies parsed" in doc.parse_warnings


def _empty_review_xml(abstract_body: str) -> str:
    return (
        "<article>"
        "<front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7400001</article-id>"
        "<title-group><article-title>Interventions for a rare condition"
        "</article-title></title-group>"
        f"<abstract><sec><title>Main results</title><p>{abstract_body}</p></sec></abstract>"
        "</article-meta></front>"
        "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
        "<back><ref-list><title>References</title>"
        "<ref><mixed-citation>x</mixed-citation></ref></ref-list></back>"
        "</article>"
    )


def test_legitimate_empty_review_flagged_distinctly():
    """Regression (REMAINING_WORK.md §2/§3): a completed review whose abstract
    states no studies met the inclusion criteria is a legitimate empty review
    (0 included studies expected), flagged `empty-review:` rather than sitting in
    the actionable `studies:` bucket."""
    doc = parse_review_xml(
        _empty_review_xml("We found no studies that met our inclusion criteria."),
        "PMC7400001",
    )
    assert not doc.included_studies
    assert any(w.startswith("empty-review:") for w in doc.parse_warnings)
    assert "studies: no included studies parsed" not in doc.parse_warnings
    # A2: 0 included studies is expected here, so there are legitimately no
    # Characteristics-of-included tables either -- not a second, separate gap.
    assert "characteristics: no included-study tables parsed" not in doc.parse_warnings


def test_empty_bucket_kept_when_no_abstract_signal():
    """A structurally-empty review with no 'no studies met criteria' abstract
    phrase stays in the `studies:` bucket (genuine gap, e.g. a miscategorised or
    non-review article) — the empty-review label is not applied speculatively."""
    doc = parse_review_xml(
        _empty_review_xml("This review examines the effects of the intervention."),
        "PMC7400002",
    )
    assert "studies: no included studies parsed" in doc.parse_warnings
    assert not any(w.startswith("empty-review:") for w in doc.parse_warnings)


_EDITORIAL_XML = (
    "<article article-type='editorial'>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7500001</article-id>"
    "<title-group><article-title>Show me the evidence: an approach"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><p>Some commentary prose with no review structure.</p></body>"
    "</article>"
)


def test_non_review_detected_from_jats_article_type():
    """Regression (REMAINING_WORK.md §3): an editorial swept up by the CDSR
    enumeration is classified `non-review` from its JATS ``article-type`` and
    flagged distinctly, not left in the actionable `studies:` bucket."""
    doc = parse_review_xml(_EDITORIAL_XML, "PMC7500001")
    assert doc.article_type == "non-review"
    assert any(w.startswith("non-review:") for w in doc.parse_warnings)
    assert "studies: no included studies parsed" not in doc.parse_warnings
    assert not any(
        w.startswith("characteristics:") for w in doc.parse_warnings
    )
    # A1: an editorial legitimately has no criteria or search strategy either
    # -- the review-shaped warnings _parse_eligibility/_parse_search_strategies
    # collected before article_type was known must be dropped, leaving only
    # the one distinct `non-review:` flag.
    assert not any(w.startswith("eligibility:") for w in doc.parse_warnings)
    assert not any(w.startswith("search:") for w in doc.parse_warnings)
    assert not any(w.startswith("search-unpublished:") for w in doc.parse_warnings)


_FLAT_ELIGIBILITY_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7600001</article-id>"
    "<title-group><article-title>An overview of reviews</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Methods</title>"
    # Flat-prose criteria (no PICO sub-sections), as overviews use.
    "<sec><title>Criteria for considering reviews for inclusion</title>"
    "<p>We included Cochrane reviews of interventions for the condition.</p>"
    "<p>Reviews had to report the prespecified outcomes.</p>"
    "</sec>"
    "</sec></body>"
    "</article>"
)


def test_eligibility_flat_prose_captured():
    """Regression (REMAINING_WORK.md §4): a criteria section with flat prose and
    no PICO sub-sections (e.g. an overview's 'Criteria for considering reviews
    for inclusion') is captured as `inclusion_criteria_text`, so the review is
    not recorded as having empty eligibility."""
    doc = parse_review_xml(_FLAT_ELIGIBILITY_XML, "PMC7600001")
    assert not doc.eligibility.is_empty()
    assert "Cochrane reviews of interventions" in doc.eligibility.inclusion_criteria_text
    assert "prespecified outcomes" in doc.eligibility.inclusion_criteria_text
    assert "eligibility:" not in " ".join(doc.parse_warnings)


def test_eligibility_inclusion_criteria_subsection():
    """A 'Criteria for inclusion' sub-section (non-PICO) is captured as
    inclusion prose rather than dropped."""
    xml = _FLAT_ELIGIBILITY_XML.replace(
        "<sec><title>Criteria for considering reviews for inclusion</title>"
        "<p>We included Cochrane reviews of interventions for the condition.</p>"
        "<p>Reviews had to report the prespecified outcomes.</p>"
        "</sec>",
        "<sec><title>Criteria for considering studies for this review</title>"
        "<sec><title>Criteria for inclusion</title><p>RCTs of adults.</p></sec>"
        "<sec><title>Criteria for exclusion</title><p>Non-randomised.</p></sec>"
        "</sec>",
    )
    doc = parse_review_xml(xml, "PMC7600002")
    assert "RCTs of adults" in doc.eligibility.inclusion_criteria_text
    assert "Non-randomised" in doc.eligibility.exclusion_notes
    assert not doc.eligibility.is_empty()


_PECOTS_BOLD_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700001</article-id>"
    "<title-group><article-title>Prognosis of stage 1 NSCLC after "
    "resection</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Methods</title>"
    "<sec><title>Criteria for considering studies for review</title>"
    # Flat PECOTS bold-labelled paragraphs (prognostic-factor protocol shape):
    # the interventions/exposure slot has no <sec> of its own, only this <p>.
    "<p><bold>Population:</bold> adults with primary clinical stage 1A NSCLC.</p>"
    "<p><bold>Intervention:</bold> this is a review of prognosis following "
    "surgical resection, not a review of comparative studies.</p>"
    "<p><bold>Comparator:</bold> none</p>"
    "<p><bold>Outcome:</bold> recurrence-free survival.</p>"
    "<p><bold>Timing:</bold> five years or more.</p>"
    "<p><bold>Setting:</bold> all settings.</p>"
    # A real <sec> for studies still coexists and must win its own slot.
    "<sec><title>Types of studies</title><p>Longitudinal cohort studies.</p></sec>"
    "</sec>"
    "</sec></body>"
    "</article>"
)


def test_eligibility_pecots_bold_paragraphs():
    """Regression (HANDOFF20260709.md): a prognostic-factor protocol whose
    eligibility is written as flat ``<p><bold>Label:</bold> ...</p>`` PECOTS
    paragraphs — with no <sec> for the interventions/exposure slot — has that
    slot filled from the bold paragraph rather than left empty."""
    doc = parse_review_xml(_PECOTS_BOLD_XML, "PMC7700001")
    crit = doc.eligibility
    assert "adults with primary clinical stage 1A NSCLC" in crit.types_of_participants
    assert "review of prognosis following surgical resection" in crit.types_of_interventions
    # The leading "Intervention:" bold label is stripped from the stored text.
    assert not crit.types_of_interventions.lower().startswith("intervention")
    assert "recurrence-free survival" in crit.types_of_outcomes
    # The coexisting <sec> keeps ownership of its slot.
    assert "Longitudinal cohort studies" in crit.types_of_studies
    assert "eligibility:" not in " ".join(doc.parse_warnings)


def test_eligibility_prognostic_model_and_predictive_headings():
    """Regression (HANDOFF20260709.md): the interventions/exposure slot in
    prognostic reviews appears under 'Types of prognostic models' and
    'Types of prognostic/predictive factors' sub-section titles, neither of
    which contains the literal 'prognostic factor'. Both route to
    types_of_interventions; the outcome heading ('...to be predicted') does
    not."""
    for heading in ("Types of prognostic models", "Types of prognostic/predictive factors"):
        xml = (
            "<article><front><article-meta>"
            "<article-id pub-id-type='pmcid'>PMC7700002</article-id>"
            "<title-group><article-title>Prognostic review</article-title></title-group>"
            "</article-meta></front>"
            "<body><sec><title>Methods</title>"
            "<sec><title>Criteria for considering studies for this review</title>"
            "<sec><title>Types of studies</title><p>Cohort studies.</p></sec>"
            "<sec><title>Targeted population</title><p>At-risk patients.</p></sec>"
            f"<sec><title>{heading}</title><p>AI-based prognostic model X.</p></sec>"
            "<sec><title>Types of outcomes to be predicted</title>"
            "<p>The primary outcome is event Y.</p></sec>"
            "</sec></sec></body></article>"
        )
        doc = parse_review_xml(xml, "PMC7700002")
        crit = doc.eligibility
        assert "AI-based prognostic model X" in crit.types_of_interventions, heading
        assert "At-risk patients" in crit.types_of_participants, heading
        assert "event Y" in crit.types_of_outcomes, heading
        # The "...to be predicted" outcome heading must not be mistaken for the
        # exposure slot.
        assert "event Y" not in crit.types_of_interventions, heading


def test_eligibility_outcomes_sibling_of_criteria_container():
    """Regression: the newer (2024+) Cochrane template writes "Outcome
    measures" (with "Critical outcomes" / "Important outcomes" child secs) as
    a SIBLING of the "Criteria for considering studies" container under
    Methods, not as one of the container's own child secs (real shape:
    PMC11706636). types_of_outcomes must be recovered from the sibling, and
    the PICO fields found inside the container must be unaffected."""
    xml = (
        "<article><front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7800001</article-id>"
        "<title-group><article-title>Newer-template review</article-title></title-group>"
        "</article-meta></front>"
        "<body><sec><title>Methods</title>"
        "<sec><title>Criteria for considering studies for this review</title>"
        "<sec><title>Types of studies</title><p>RCTs.</p></sec>"
        "<sec><title>Types of participants</title><p>Adults with condition Z.</p></sec>"
        "<sec><title>Types of interventions</title><p>Drug A versus placebo.</p></sec>"
        "</sec>"
        "<sec><title>Outcome measures</title>"
        "<sec><title>Critical outcomes</title><p>Mortality at 30 days.</p></sec>"
        "<sec><title>Important outcomes</title><p>Quality of life.</p></sec>"
        "</sec>"
        "</sec></body></article>"
    )
    doc = parse_review_xml(xml, "PMC7800001")
    crit = doc.eligibility
    assert "Mortality at 30 days" in crit.types_of_outcomes
    assert "Quality of life" in crit.types_of_outcomes
    assert "RCTs" in crit.types_of_studies
    assert "Adults with condition Z" in crit.types_of_participants
    assert "Drug A versus placebo" in crit.types_of_interventions
    assert not crit.is_empty()


def test_eligibility_outcomes_in_container_wins_over_sibling():
    """When the container already carries a "Types of outcome measures" child
    sec, a sibling "Outcome measures" sec must be ignored -- the in-container
    route already filled the slot, so the sibling fallback must not fire."""
    xml = (
        "<article><front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7800002</article-id>"
        "<title-group><article-title>Mixed-layout review</article-title></title-group>"
        "</article-meta></front>"
        "<body><sec><title>Methods</title>"
        "<sec><title>Criteria for considering studies for this review</title>"
        "<sec><title>Types of studies</title><p>RCTs.</p></sec>"
        "<sec><title>Types of outcome measures</title><p>Primary: mortality.</p></sec>"
        "</sec>"
        "<sec><title>Outcome measures</title>"
        "<sec><title>Critical outcomes</title><p>Mortality at 30 days.</p></sec>"
        "</sec>"
        "</sec></body></article>"
    )
    doc = parse_review_xml(xml, "PMC7800002")
    crit = doc.eligibility
    assert "Primary: mortality" in crit.types_of_outcomes
    assert "Mortality at 30 days" not in crit.types_of_outcomes


def test_eligibility_sibling_secondary_outcomes_heading_not_matched():
    """A sibling titled "For secondary outcomes" must NOT be mistaken for the
    newer-template "Outcome measures" sibling -- the prefix match is deliberately
    narrower than a bare "outcome" substring check (real corpus shape: a
    sibling of "Criteria for considering..." titled "For secondary outcomes"
    whose own container already has outcomes, unlike this test's empty one)."""
    xml = (
        "<article><front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7800003</article-id>"
        "<title-group><article-title>Review with a secondary-outcomes sibling"
        "</article-title></title-group>"
        "</article-meta></front>"
        "<body><sec><title>Methods</title>"
        "<sec><title>Criteria for considering studies for this review</title>"
        "<sec><title>Types of studies</title><p>RCTs.</p></sec>"
        "</sec>"
        "<sec><title>For secondary outcomes</title>"
        "<p>Adverse events were also recorded.</p></sec>"
        "</sec></body></article>"
    )
    doc = parse_review_xml(xml, "PMC7800003")
    assert doc.eligibility.types_of_outcomes == ""


def test_eligibility_outcomes_sibling_predicted_heading():
    """The prognostic-review "Types of outcomes to be predicted" heading is
    also picked up when it sits as a sibling of the criteria container rather
    than nested inside it."""
    xml = (
        "<article><front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7800004</article-id>"
        "<title-group><article-title>Prognostic review, sibling outcomes"
        "</article-title></title-group>"
        "</article-meta></front>"
        "<body><sec><title>Methods</title>"
        "<sec><title>Criteria for considering studies for this review</title>"
        "<sec><title>Types of studies</title><p>Cohort studies.</p></sec>"
        "</sec>"
        "<sec><title>Types of outcomes to be predicted</title>"
        "<p>The primary outcome is event Y.</p></sec>"
        "</sec></body></article>"
    )
    doc = parse_review_xml(xml, "PMC7800004")
    assert "event Y" in doc.eligibility.types_of_outcomes


def test_eligibility_flat_prose_container_plus_sibling_outcomes():
    """A container with flat prose only (no PICO sub-secs) must still capture
    that prose as inclusion_criteria_text -- the sibling-outcomes lookup runs
    after the flat-prose fallback and must not suppress it -- while also
    picking up a sibling "Outcome measures" sec."""
    xml = (
        "<article><front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7800005</article-id>"
        "<title-group><article-title>Flat-prose review with sibling outcomes"
        "</article-title></title-group>"
        "</article-meta></front>"
        "<body><sec><title>Methods</title>"
        "<sec><title>Criteria for considering studies for this review</title>"
        "<p>We included studies of adults with condition Z treated with drug A.</p>"
        "</sec>"
        "<sec><title>Outcome measures</title>"
        "<sec><title>Critical outcomes</title><p>Mortality at 30 days.</p></sec>"
        "</sec>"
        "</sec></body></article>"
    )
    doc = parse_review_xml(xml, "PMC7800005")
    crit = doc.eligibility
    assert "adults with condition Z" in crit.inclusion_criteria_text
    assert "Mortality at 30 days" in crit.types_of_outcomes
    assert not crit.is_empty()
    assert "eligibility:" not in " ".join(doc.parse_warnings)


def test_eligibility_other_criteria_captures_unrouted_subsections():
    """A criteria sub-section whose heading matches none of the PICO/
    inclusion/exclusion slots (e.g. a methodology review's "Types of data"/"Target
    conditions") is captured into `other_criteria` as "<heading>: <prose>",
    one per line, keeping the reviewer's own heading casing rather than the
    normalized/lower-cased form."""
    xml = (
        "<article><front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7900001</article-id>"
        "<title-group><article-title>DTA review</article-title></title-group>"
        "</article-meta></front>"
        "<body><sec><title>Methods</title>"
        "<sec><title>Criteria for considering studies for this review</title>"
        "<sec><title>Types of studies</title><p>Cross-sectional studies.</p></sec>"
        "<sec><title>Types of data</title><p>Rapid antigen test.</p></sec>"
        "<sec><title>Types of methods</title><p>SARS-CoV-2 infection.</p></sec>"
        "</sec>"
        "</sec></body></article>"
    )
    doc = parse_review_xml(xml, "PMC7900001")
    crit = doc.eligibility
    assert crit.other_criteria == (
        "Types of data: Rapid antigen test.\nTypes of methods: SARS-CoV-2 infection."
    )
    assert "Cross-sectional studies" in crit.types_of_studies
    assert not crit.is_empty()


def test_eligibility_other_criteria_deep_prose():
    """An unrouted sub-section's own nested child secs are captured too
    (`_sec_prose_deep`'s existing behaviour), not just its direct <p>s. A
    routed "Types of studies" sibling keeps the scored fields non-empty, so
    the flat-prose fallback does not fire and swallow this into
    `inclusion_criteria_text` instead (see
    test_eligibility_other_criteria_all_unrouted_falls_back_to_flat_prose for
    that all-unrouted case)."""
    xml = (
        "<article><front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7900002</article-id>"
        "<title-group><article-title>Qualitative review</article-title></title-group>"
        "</article-meta></front>"
        "<body><sec><title>Methods</title>"
        "<sec><title>Criteria for considering studies for this review</title>"
        "<sec><title>Types of studies</title><p>Qualitative studies.</p></sec>"
        "<sec><title>Types of data</title>"
        "<p>Experiences of remote patient monitoring.</p>"
        "<sec><title>Types of mobile devices</title>"
        "<p>Smartphones and wearable sensors.</p></sec>"
        "</sec>"
        "</sec>"
        "</sec></body></article>"
    )
    doc = parse_review_xml(xml, "PMC7900002")
    crit = doc.eligibility
    assert "Qualitative studies" in crit.types_of_studies
    assert crit.other_criteria.startswith("Types of data: ")
    assert "Experiences of remote patient monitoring" in crit.other_criteria
    assert "Smartphones and wearable sensors" in crit.other_criteria
    assert crit.inclusion_criteria_text == ""


def test_eligibility_other_criteria_skips_methods_subsections():
    """Broken XML nesting (real shape: PMC10065807, PMC12489980) can put a
    Methods sub-section directly inside the criteria container. Those must
    never be captured into `other_criteria` -- they are not eligibility
    criteria at all."""
    xml = (
        "<article><front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7900003</article-id>"
        "<title-group><article-title>Broken-nesting review</article-title></title-group>"
        "</article-meta></front>"
        "<body><sec><title>Methods</title>"
        "<sec><title>Criteria for considering studies for this review</title>"
        "<sec><title>Types of studies</title><p>RCTs.</p></sec>"
        "<sec><title>Search methods for identification of studies</title>"
        "<p>We searched CENTRAL and MEDLINE.</p></sec>"
        "<sec><title>Data collection and analysis</title>"
        "<p>Two reviewers independently screened records.</p></sec>"
        "</sec>"
        "</sec></body></article>"
    )
    doc = parse_review_xml(xml, "PMC7900003")
    crit = doc.eligibility
    assert crit.other_criteria == ""
    assert "RCTs" in crit.types_of_studies


def test_eligibility_other_criteria_does_not_disturb_existing_routing():
    """Existing PICO/inclusion/exclusion routing is unaffected by the
    presence of an unrouted sub-section in the same container."""
    xml = (
        "<article><front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7900004</article-id>"
        "<title-group><article-title>Mixed review</article-title></title-group>"
        "</article-meta></front>"
        "<body><sec><title>Methods</title>"
        "<sec><title>Criteria for considering studies for this review</title>"
        "<sec><title>Types of studies</title><p>RCTs.</p></sec>"
        "<sec><title>Types of participants</title><p>Adults with condition Z.</p></sec>"
        "<sec><title>Types of interventions</title><p>Drug A versus placebo.</p></sec>"
        "<sec><title>Types of outcomes</title><p>Mortality.</p></sec>"
        "<sec><title>Criteria for exclusion</title><p>Non-randomised.</p></sec>"
        "<sec><title>Criteria for inclusion</title><p>Published in English.</p></sec>"
        "<sec><title>Types of data</title><p>Unrouted section text.</p></sec>"
        "</sec>"
        "</sec></body></article>"
    )
    doc = parse_review_xml(xml, "PMC7900004")
    crit = doc.eligibility
    assert "RCTs" in crit.types_of_studies
    assert "Adults with condition Z" in crit.types_of_participants
    assert "Drug A versus placebo" in crit.types_of_interventions
    assert "Mortality" in crit.types_of_outcomes
    assert "Non-randomised" in crit.exclusion_notes
    assert "Published in English" in crit.inclusion_criteria_text
    assert crit.other_criteria == "Types of data: Unrouted section text."


def test_eligibility_other_criteria_all_unrouted_falls_back_to_flat_prose():
    """Regression (2026-09-22 fix, real case: PMC13307068, a cc-by-nc
    protocol): when the criteria container's children are ALL unrouted
    headings, the container-level flat-prose fallback must still fire (as it
    did before `other_criteria` existed) and populate `inclusion_criteria_text`
    with the whole container's prose -- `other_criteria` must NOT swallow the
    only copy of that text and leave the scored `inclusion_criteria_text`
    field empty."""
    xml = (
        "<article><front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7900005</article-id>"
        "<title-group><article-title>All-unrouted-headings review</article-title>"
        "</title-group>"
        "</article-meta></front>"
        "<body><sec><title>Methods</title>"
        "<sec><title>Criteria for considering studies for this review</title>"
        "<sec><title>The PerSPE(C)TiF framework</title>"
        "<p>The PerSPE(C)TiF framework organized our fictional lantern selection rules.</p></sec>"
        "<sec><title>Topic of interest</title>"
        "<p>Experiences of remote patient monitoring.</p></sec>"
        "</sec>"
        "</sec></body></article>"
    )
    doc = parse_review_xml(xml, "PMC7900005")
    crit = doc.eligibility
    assert "PerSPE(C)TiF framework" in crit.inclusion_criteria_text
    assert "remote patient monitoring" in crit.inclusion_criteria_text
    assert crit.other_criteria == ""
    assert not crit.is_empty()
    assert "eligibility:" not in " ".join(doc.parse_warnings)


def test_eligibility_other_criteria_mixed_routed_and_unrouted_no_fallback():
    """When the container has at least one sub-section that routes into a
    scored field (here: "Types of studies"), the flat-prose fallback must NOT
    fire -- `inclusion_criteria_text` stays empty and the unrouted
    sub-section's text lands only in `other_criteria`, not duplicated into
    `inclusion_criteria_text` as well."""
    xml = (
        "<article><front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC7900006</article-id>"
        "<title-group><article-title>Mixed routed/unrouted review</article-title>"
        "</title-group>"
        "</article-meta></front>"
        "<body><sec><title>Methods</title>"
        "<sec><title>Criteria for considering studies for this review</title>"
        "<sec><title>Types of studies</title><p>Cross-sectional studies.</p></sec>"
        "<sec><title>Types of data</title><p>Rapid antigen test.</p></sec>"
        "</sec>"
        "</sec></body></article>"
    )
    doc = parse_review_xml(xml, "PMC7900006")
    crit = doc.eligibility
    assert "Cross-sectional studies" in crit.types_of_studies
    assert crit.other_criteria == "Types of data: Rapid antigen test."
    assert crit.inclusion_criteria_text == ""


def test_eligibility_other_criteria_omitted_from_serialization_when_empty():
    """`other_criteria` is dropped from serialized output when empty, so a
    Task 1 gold row's hash is unchanged for every review that has none --
    same pattern as `Task2Gold._drop_empty_label_conflicts`."""
    from cochrane_bench.hashing import record_sha256
    from cochrane_bench.schemas import EligibilityCriteria, SearchStrategy, Task1Gold

    crit = EligibilityCriteria(types_of_studies="RCTs")
    dumped = crit.model_dump(mode="json")
    assert "other_criteria" not in dumped

    gold = Task1Gold(
        pmcid="PMC1",
        tier="cc-by",
        eligibility=crit,
        search_strategies=[SearchStrategy(database="MEDLINE", lines=["#1 x"])],
    )
    gold_dumped = gold.model_dump(mode="json")
    assert "other_criteria" not in gold_dumped["eligibility"]

    # An old-format dict (as if written before `other_criteria` existed, with
    # no key at all) hashes identically to the current model's dump.
    old_format = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "cochrane_id": None,
        "objectives": "",
        "eligibility": {
            "types_of_studies": "RCTs",
            "types_of_participants": "",
            "types_of_interventions": "",
            "types_of_outcomes": "",
            "exclusion_notes": "",
            "inclusion_criteria_text": "",
        },
        "search_strategies": [
            {"database": "MEDLINE", "lines": ["#1 x"], "raw_text": ""}
        ],
        "needs_review": False,
    }
    assert record_sha256(old_format) == record_sha256(gold_dumped)


def test_eligibility_other_criteria_present_and_round_trips_when_nonempty():
    """A non-empty `other_criteria` IS present in the serialized output, and
    reading a gold row with no `other_criteria` key back in defaults it to
    the empty string."""
    from cochrane_bench.schemas import EligibilityCriteria

    crit = EligibilityCriteria(other_criteria="Index tests: Rapid antigen test.")
    dumped = crit.model_dump(mode="json")
    assert dumped["other_criteria"] == "Index tests: Rapid antigen test."

    # Round trip from JSON that predates this field (no key at all).
    old_json = {
        "types_of_studies": "",
        "types_of_participants": "",
        "types_of_interventions": "",
        "types_of_outcomes": "",
        "exclusion_notes": "",
        "inclusion_criteria_text": "",
    }
    restored = EligibilityCriteria.model_validate(old_json)
    assert restored.other_criteria == ""


def test_eligibility_is_empty_false_when_only_other_criteria_set():
    from cochrane_bench.schemas import EligibilityCriteria

    crit = EligibilityCriteria(other_criteria="Index tests: Rapid antigen test.")
    assert crit.is_empty() is False


_NMA_EXTERNAL_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC10495240</article-id>"
    "<title-group><article-title>Pharmacological and electronic cigarette "
    "interventions for smoking cessation in adults: component network "
    "meta-analysis</article-title></title-group>"
    "<abstract><sec><title>Main results</title>"
    "<p>We included 332 randomised controlled trials.</p></sec></abstract>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    # Real CD015226 shape: a flat "References" wrapper -> "Additional
    # references" -> one nested ref-list per background/methodology entry
    # (software, guidelines, other Cochrane reviews). No categorized
    # included/excluded/awaiting ref-list, and no Characteristics tables --
    # the 332 RCTs the abstract reports are simply not enumerated here.
    "<ref-list><title>References</title>"
    "<ref-list><title>Additional references</title>"
    "<ref-list><title>ASH 2019</title><ref><mixed-citation>"
    "ASH. Health inequalities and smoking.</mixed-citation></ref></ref-list>"
    "<ref-list><title>Covidence [Computer program]</title><ref><mixed-citation>"
    "Covidence systematic review software.</mixed-citation></ref></ref-list>"
    "</ref-list>"
    "</ref-list>"
    "</back></article>"
)


def test_nma_review_excluded_from_corpus():
    """Regression (docs/DECISIONS_NEEDED20260709.md decision 1, option D): the
    component-NMA review (PMC10495240) whose only ref-list is "Additional
    references" (a mix of software/handbook/guideline/related-review citations,
    NOT its ~332 included RCTs) is marked ``article_type == "excluded"`` with a
    single informative `excluded:` note instead of the generic actionable
    `studies:`/`characteristics:` warnings -- no studies are fabricated."""
    doc = parse_review_xml(_NMA_EXTERNAL_XML, "PMC10495240")
    assert doc.pmcid == "PMC10495240"
    assert doc.article_type == "excluded"
    assert not doc.included_studies
    assert not doc.characteristics_included
    assert any(w.startswith("excluded:") for w in doc.parse_warnings)
    assert not any(w.startswith("studies:") for w in doc.parse_warnings)
    assert not any(w.startswith("characteristics:") for w in doc.parse_warnings)


def test_corpus_exclusion_is_pmcid_limited():
    """The same empty/"Additional references only" structure for a DIFFERENT
    PMCID must NOT be excluded -- it keeps its normal article_type and the
    actionable warnings, proving the exclusion is PMCID-limited to PMC10495240."""
    xml = _NMA_EXTERNAL_XML.replace("PMC10495240", "PMC9999998")
    doc = parse_review_xml(xml, "PMC9999998")
    assert doc.pmcid == "PMC9999998"
    assert doc.article_type != "excluded"
    assert not doc.included_studies
    assert not doc.characteristics_included
    assert "studies: no included studies parsed" in doc.parse_warnings
    assert "characteristics: no included-study tables parsed" in doc.parse_warnings
    assert not any(w.startswith("excluded:") for w in doc.parse_warnings)


# ---------------------------------------------------------------------------
# _salvage_legacy_flat_ref_pmids (PMC4981642 -- the one review with no
# categorized ref-list AND no Task2Evidence data package; issue #3 PR3)
# ---------------------------------------------------------------------------
_PMC4981642_PATH = (
    Path(__file__).parent.parent / "data" / "raw" / "cc-by-nc" / "pmc_xml" / "PMC4981642.xml"
)

# The 14 real Characteristics-of-included-studies labels for PMC4981642
# (CD002959) -- see data/interim/cc-by-nc/parsed/PMC4981642.json.
_PMC4981642_INCLUDED_LABELS = [
    "Andersson 2009",
    "Banerjee 2010",
    "Barham 2005",
    "Bolam 1998",
    "Brugha 1996",
    "Dicko 2011",
    "Djibuti 2009",
    "Maluccio 2004",
    "Morris 2004",
    "Owais 2011",
    "Pandey 2007",
    "Robertson 2013",
    "Usman 2009",
    "Usman 2011",
]


def _synthetic_bare_ref(ref_id: str, surname: str, year: str, pmid: str = "") -> str:
    pmid_xml = f"<pub-id pub-id-type='pmid'>{pmid}</pub-id>" if pmid else ""
    return (
        f"<ref id='{ref_id}'><element-citation publication-type='journal'>"
        "<person-group person-group-type='author'>"
        f"<name name-style='western'><surname>{surname}</surname><given-names>X</given-names></name>"
        "</person-group>"
        f"<year>{year}</year>{pmid_xml}</element-citation></ref>"
    )


def _synthetic_pmc4981642_xml() -> str:
    """Reproduces the real PMC4981642 shape: a single flat
    ``<ref-list><title>References</title>`` (no categorization at all) plus
    Characteristics-of-included-studies tables for the same 14 labels the
    real review carries. 12 labels get exactly one uniquely-reconstructing
    ref with an embedded PMID; ``Barham 2005``/``Maluccio 2004`` each get
    TWO colliding refs (ambiguous -> correctly left unresolved), mirroring
    the real file's own two unmatched studies (used only as a fallback when
    the real, gitignored corpus file isn't present in this checkout)."""
    char_tables = "".join(
        f"<table-wrap><caption><title>{label}</title></caption><table><tbody>"
        "<tr><td>Methods</td><td>RCT</td></tr></tbody></table></table-wrap>"
        for label in _PMC4981642_INCLUDED_LABELS
    )
    refs: list[str] = []
    pmid_counter = 30000000
    for label in _PMC4981642_INCLUDED_LABELS:
        surname, year = label.rsplit(" ", 1)
        refs.append(_synthetic_bare_ref(f"r{pmid_counter}", surname, year, str(pmid_counter)))
        pmid_counter += 1
        if label in ("Barham 2005", "Maluccio 2004"):
            # A second, different citation that reconstructs to the SAME
            # "Surname Year" label -- ambiguous, must stay unmatched.
            refs.append(_synthetic_bare_ref(f"r{pmid_counter}", surname, year, str(pmid_counter)))
            pmid_counter += 1
    return (
        "<article>"
        "<front><article-meta>"
        "<article-id pub-id-type='pmcid'>PMC4981642</article-id>"
        "<title-group><article-title>Synthetic legacy flat-ref review</article-title></title-group>"
        "</article-meta></front>"
        "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
        "<back>"
        "<sec><title>Characteristics of included studies</title>"
        f"{char_tables}"
        "</sec>"
        "<ref-list><title>References</title>"
        f"{''.join(refs)}"
        "</ref-list>"
        "</back></article>"
    )


def _pmc4981642_xml_text() -> tuple[str, bool]:
    """Returns ``(xml_text, is_real)``. Prefers the real cached corpus file
    (the strongest possible acceptance test) but falls back to a synthetic
    fixture built to reproduce the same shape when the (gitignored) raw
    corpus file isn't present in this checkout."""
    if _PMC4981642_PATH.exists():
        return _PMC4981642_PATH.read_text(encoding="utf-8"), True
    return _synthetic_pmc4981642_xml(), False


def test_legacy_flat_ref_salvage_pmc4981642_recovers_12_of_14():
    """PMC4981642 (CD002959): no data package, no categorized ref-list at
    all -- just one flat <ref-list><title>References</title> with 147 (real
    fixture) or a handful (synthetic fallback) direct <ref> children.
    Confirms the issue's own established ground truth: 12/14
    Characteristics-derived included studies recover a PMID via the global
    one-to-one flat-ref match; Barham 2005 / Maluccio 2004 stay unmatched
    (both tie on author+year against a second, different citation)."""
    xml_text, is_real = _pmc4981642_xml_text()
    doc = parse_review_xml(xml_text, "PMC4981642")
    by_id = {s.study_id: s for s in doc.included_studies}
    assert set(by_id) == set(_PMC4981642_INCLUDED_LABELS)
    recovered = {sid for sid, s in by_id.items() if s.pmids}
    assert len(recovered) == 12, f"real_fixture={is_real} recovered={sorted(recovered)}"
    assert "Barham 2005" not in recovered
    assert "Maluccio 2004" not in recovered
    assert by_id["Barham 2005"].pmids == []
    assert by_id["Maluccio 2004"].pmids == []
    assert any(
        w.startswith("legacy-flat-ref-salvage:") and "12" in w for w in doc.parse_warnings
    ), doc.parse_warnings


def test_legacy_flat_ref_salvage_does_not_affect_categorized_ref_list(review_xml):
    """A review with a real, categorized included/excluded ref-list (the
    good-review fixture) is completely unaffected by the new salvage step --
    same pmids as before, no `legacy-flat-ref-salvage:` warning."""
    doc = parse_review_xml(review_xml, "PMC12994130")
    delig = next(s for s in doc.included_studies if s.study_id == "Deligiannidis 2021")
    assert set(delig.pmids) == {"34190962", "34190963"}
    kanes = next(s for s in doc.included_studies if s.study_id == "Kanes 2017")
    assert kanes.pmids == ["28619981"]
    assert not any(w.startswith("legacy-flat-ref-salvage:") for w in doc.parse_warnings)


_ADDITIONAL_REFS_FLAT_XML = "".join(
    [
        "<article>",
        "<front><article-meta>",
        "<article-id pub-id-type='pmcid'>PMC7300003</article-id>",
        "<title-group><article-title>Diabetes as a risk factor for tuberculosis",
        "</article-title></title-group>",
        "</article-meta></front>",
        "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>",
        "<back>",
        # A DIFFERENT, already-handled real corpus shape (see
        # test_nma_review_excluded_from_corpus): an "Additional references"
        # list -- NOT titled exactly "References" -- must never be salvaged,
        # even though this ref would otherwise reconstruct to a matching
        # "Surname Year" label with an embedded PMID.
        "<ref-list><title>Additional references</title>",
        _synthetic_bare_ref("radd1", "Agarwal", "2017", "11112222"),
        "</ref-list>",
        "<sec><title>Characteristics of included studies</title>",
        "<table-wrap><caption><title>Agarwal 2017</title></caption><table><tbody>",
        "<tr><td>Methods</td><td>RCT</td></tr></tbody></table></table-wrap>",
        "<table-wrap><caption><title>Aibana 2016</title></caption><table><tbody>",
        "<tr><td>Methods</td><td>cohort</td></tr></tbody></table></table-wrap>",
        "</sec>",
        "</back></article>",
    ]
)


def test_legacy_flat_ref_salvage_ignores_additional_references_list():
    """The 'Additional references' shape (PMC10495240 and others) must never
    be salvaged -- the title match is exact ('references'), not a substring
    check, so 'additional references' never qualifies."""
    doc = parse_review_xml(_ADDITIONAL_REFS_FLAT_XML, "PMC7300003")
    by_id = {s.study_id: s for s in doc.included_studies}
    assert set(by_id) == {"Agarwal 2017", "Aibana 2016"}
    assert all(not s.pmids for s in by_id.values())
    assert not any(w.startswith("legacy-flat-ref-salvage:") for w in doc.parse_warnings)


def test_malformed_xml_is_non_fatal():
    doc = parse_review_xml("<article><body>", "PMCBAD")
    assert doc.pmcid == "PMCBAD"
    assert any(w.startswith("fatal") for w in doc.parse_warnings)


def test_missing_body_is_non_fatal():
    doc = parse_review_xml("<article><front/></article>", "PMCNOBODY")
    assert doc.pmcid == "PMCNOBODY"
    assert any("no <body>" in w for w in doc.parse_warnings)


# ---------------------------------------------------------------------------
# Issue #11 part B: JATS search-strategy structural fixes
# ---------------------------------------------------------------------------
_ORDERED_LIST_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700001</article-id>"
    "<title-group><article-title>Ordered list search review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. CENTRAL Search strategy (via Ovid)</title>"
    "<p><list list-type='order'>"
    "<list-item><p>exp Fakeitis/</p></list-item>"
    "<list-item><p>(fake or sham).tw,kw.</p></list-item>"
    "<list-item><p>or/1-2</p></list-item>"
    "</list></p>"
    "</app>"
    "</back></article>"
)


def test_ordered_list_search_strategy_extracted():
    """B1: a JATS ordered list's numbering is implicit (rendered by the
    reader, not present in the text) -- extraction must reconstruct the
    1-based position prefix per <list-item>. With no separate heading
    paragraph preceding the list, the database falls back to the appendix's
    own title."""
    doc = parse_review_xml(_ORDERED_LIST_XML, "PMC7700001")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert strat.lines == [
        "1. exp Fakeitis/",
        "2. (fake or sham).tw,kw.",
        "3. or/1-2",
    ]
    assert "CENTRAL" in strat.database


_BOLD_HEADING_LIST_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700002</article-id>"
    "<title-group><article-title>Bold heading list review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategies</title>"
    "<p><bold>Fake Specialised Register</bold></p>"
    "<p><list list-type='order'>"
    "<list-item><p>MESH DESCRIPTOR Fakeness EXPLODE ALL</p></list-item>"
    "</list></p>"
    "<p><bold>CENTRAL</bold></p>"
    "<p><list list-type='order'>"
    "<list-item><p>exp Fakeitis/</p></list-item>"
    "<list-item><p>fake*.tw.</p></list-item>"
    "</list></p>"
    "</app>"
    "</back></article>"
)


def test_bold_heading_and_ordered_list_variant_yields_one_strategy_per_heading():
    """B1: an appendix that alternates a bold-paragraph heading and an
    ordered list must emit one SearchStrategy per heading, not a single
    blob."""
    doc = parse_review_xml(_BOLD_HEADING_LIST_XML, "PMC7700002")
    by_db = {s.database: s.lines for s in doc.search_strategies}
    assert set(by_db) == {"Fake Specialised Register", "CENTRAL"}
    assert by_db["Fake Specialised Register"] == [
        "1. MESH DESCRIPTOR Fakeness EXPLODE ALL"
    ]
    assert by_db["CENTRAL"] == ["1. exp Fakeitis/", "2. fake*.tw."]


_BLOB_PARAGRAPH_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700003</article-id>"
    "<title-group><article-title>Blob paragraph search review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title>"
    f"<p>Ovid FAKEBASE(R) 1946 to Present{_U2028}Search Date: 1 January 2015{_U2028}"
    f"--------------------------------{_U2028}1 exp fake-antagonists/ (76928){_U2028}"
    f"2 (fake or sham).tw.{_U2028}3 1 or 2</p>"
    "</app>"
    "</back></article>"
)


def test_blob_paragraph_split_on_u2028_skips_ruler_and_search_date():
    """B2: a whole multi-line strategy packed into ONE <p>, lines separated
    by U+2028, must be split into individual lines via the same
    _text_with_breaks/_CELL_LINE_RE machinery already used for table cells.
    The dash ruler and "Search Date:" run note are visual/metadata noise,
    not part of the strategy, and must not appear as a line OR become the
    captured database heading (which must stay the real preceding text)."""
    doc = parse_review_xml(_BLOB_PARAGRAPH_XML, "PMC7700003")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert strat.database == "Ovid FAKEBASE(R) 1946 to Present"
    assert strat.lines == [
        "1 exp fake-antagonists/ (76928)",
        "2 (fake or sham).tw.",
        "3 1 or 2",
    ]


_BLOB_PARAGRAPH_DATE_LAST_SEARCHED_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700012</article-id>"
    "<title-group><article-title>Blob paragraph date-last-searched review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title>"
    f"<p>Ovid FAKEBASE(R) 1946 to Present{_U2028}Date last searched: 13 August 2024{_U2028}"
    f"--------------------------------{_U2028}1 exp fake-antagonists/ (76928){_U2028}"
    f"2 (fake or sham).tw.{_U2028}3 1 or 2</p>"
    "</app>"
    "</back></article>"
)


def test_blob_paragraph_skips_date_last_searched_variant():
    """F3: the 2024+ export's run note reads "Date last searched: ..." rather
    than "Search Date: ..." -- must be recognised as the same noise (skipped
    entirely) rather than becoming the recorded database heading. Real-corpus
    regression: before this fix, every strategy in a 2024+ review came out
    named literally "Date last searched: 13 August 2024"."""
    doc = parse_review_xml(_BLOB_PARAGRAPH_DATE_LAST_SEARCHED_XML, "PMC7700012")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert strat.database == "Ovid FAKEBASE(R) 1946 to Present"
    assert "Date last searched" not in strat.database
    assert strat.lines == [
        "1 exp fake-antagonists/ (76928)",
        "2 (fake or sham).tw.",
        "3 1 or 2",
    ]


_BLOB_PARAGRAPH_SEARCH_STRATEGY_LABEL_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700015</article-id>"
    "<title-group><article-title>Blob paragraph search-strategy-label review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title>"
    f"<p>Ovid APA PsycInfo &lt;Inception to March Week 1 2022&gt;{_U2028}"
    f"Search Strategy:{_U2028}"
    f"--------------------------------{_U2028}1 exp fake-antagonists/ (76928){_U2028}"
    f"2 (fake or sham).tw.{_U2028}3 1 or 2</p>"
    "</app>"
    "</back></article>"
)


def test_blob_paragraph_skips_bare_search_strategy_label():
    """F6: a bare "Search Strategy:" section-label segment sits between the
    real database heading and the ruler -- being the LAST non-noise heading
    segment before the numbered lines, it would otherwise steal the heading
    slot from the real database name ("Ovid APA PsycInfo <Inception to
    March Week 1 2022>"). Must be skipped as noise, same as the ruler."""
    doc = parse_review_xml(_BLOB_PARAGRAPH_SEARCH_STRATEGY_LABEL_XML, "PMC7700015")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert strat.database == "Ovid APA PsycInfo <Inception to March Week 1 2022>"
    assert strat.lines == [
        "1 exp fake-antagonists/ (76928)",
        "2 (fake or sham).tw.",
        "3 1 or 2",
    ]


_APPENDIX_TITLE_MATCH_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700004</article-id>"
    "<title-group><article-title>Appendix title matching review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. CENTRAL</title>"
    "<p><list list-type='order'>"
    "<list-item><p>exp Fakeitis/</p></list-item>"
    "<list-item><p>fake*.tw.</p></list-item>"
    "</list></p>"
    "</app>"
    "<app><title>Appendix 2. Physical rehabilitation approaches: historical "
    "overview and named approaches</title>"
    "<p><list list-type='order'>"
    "<list-item><p>Some unrelated numbered content</p></list-item>"
    "<list-item><p>More unrelated numbered content</p></list-item>"
    "</list></p>"
    "</app>"
    "</back></article>"
)


def test_appendix_title_bare_database_name_matched_with_word_boundary():
    """B3: an appendix titled with just a bare database name ("Appendix 1.
    CENTRAL") -- no "search strateg" wording at all -- is now recognised as
    a search-strategy container. A title that merely CONTAINS a database
    token as a substring inside an unrelated word ("...and named approaches"
    contains "amed") must NOT false-positive -- word-boundary matching only."""
    doc = parse_review_xml(_APPENDIX_TITLE_MATCH_XML, "PMC7700004")
    dbs = {s.database for s in doc.search_strategies}
    assert any("CENTRAL" in d for d in dbs)
    all_lines = " ".join(ln for s in doc.search_strategies for ln in s.lines).lower()
    assert "unrelated" not in all_lines


_CAPTION_TABLE_ONLY_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700005</article-id>"
    "<title-group><article-title>Caption-only table search review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec>"
    "<sec><title>Results</title>"
    "<table-wrap><label>Table 1</label>"
    "<caption><title>Search strategy used on 25 August 2017</title></caption>"
    "<table><tbody>"
    "<tr><td><bold>CENTRAL (CRS)</bold></td></tr>"
    f"<tr><td>1 MeSH descriptor Dizziness{_U2028}2 vertigo{_U2028}3 #1 OR #2</td></tr>"
    "</tbody></table></table-wrap>"
    "</sec></body>"
    "<back></back></article>"
)


def test_caption_matched_body_table_used_when_no_appendix_matched():
    """B4: a body table-wrap CAPTIONED as the search strategy (not titled via
    any enclosing <sec>/<app>) is consulted when no appendix/sec matched --
    the strategy is not lost just because it lives outside an <app>."""
    doc = parse_review_xml(_CAPTION_TABLE_ONLY_XML, "PMC7700005")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert "CENTRAL" in strat.database
    assert strat.lines == [
        "1 MeSH descriptor Dizziness",
        "2 vertigo",
        "3 #1 OR #2",
    ]
    assert not any(w.startswith("search:") for w in doc.parse_warnings)
    assert not any(w.startswith("search-unpublished:") for w in doc.parse_warnings)


_APPENDIX_AND_CAPTION_TABLE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700006</article-id>"
    "<title-group><article-title>Appendix plus caption table review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec>"
    "<sec><title>Results</title>"
    "<table-wrap><label>Table 1</label>"
    "<caption><title>Search strategy used on 25 August 2017</title></caption>"
    "<table><tbody>"
    "<tr><td><bold>FAKEBASE</bold></td></tr>"
    f"<tr><td>1 exp Vertigo/{_U2028}2 dizziness.mp.{_U2028}3 1 or 2</td></tr>"
    "</tbody></table></table-wrap>"
    "</sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title>"
    "<p><bold>CENTRAL</bold></p>"
    "<p>1 exp Fakeitis/</p>"
    "<p>2 fake*.tw.</p>"
    "</app>"
    "</back></article>"
)


def test_caption_matched_body_table_not_consulted_when_appendix_already_yielded():
    """B4 gate: once the appendix-container pass already found strategies,
    the caption-matched body-table pass must never run at all -- otherwise a
    coincidentally-captioned body table elsewhere in the same review would
    duplicate/append extra strategies for a review that is already fully
    served by its appendix."""
    doc = parse_review_xml(_APPENDIX_AND_CAPTION_TABLE_XML, "PMC7700006")
    dbs = {s.database for s in doc.search_strategies}
    assert dbs == {"CENTRAL"}
    assert not any("FAKEBASE" in d for d in dbs)


_NUMBERED_COLUMN_TABLE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700007</article-id>"
    "<title-group><article-title>Numbered column search review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title><p><table-wrap><table><tbody>"
    "<tr><td>#</td><td>Searches</td></tr>"
    "<tr><td>1</td><td>exp Fake Neoplasms/</td></tr>"
    "<tr><td>2</td><td>fake cancer$.tw.</td></tr>"
    "<tr><td>3</td><td>or/1-2</td></tr>"
    "</tbody></table></table-wrap></p></app>"
    "</back></article>"
)


def test_numbered_column_table_fallback():
    """B5: a "# | Searches" layout has no per-line number in the query
    column itself (the number lives in column 0), so bare query cells fail
    is_search_line and the standard per-column pass yields nothing -- this is
    exactly a line-number gutter table, so :func:`_join_gutter_columns` must
    reconstruct "<num> <query>" lines by joining column 0's number onto the
    remaining column(s) (F1's restructure: this now runs unconditionally
    when a gutter is detected, not as an after-the-fact fallback -- same
    observable lines either way). "Searches" is itself a generic
    column-header word (part D/F4), not a real database name, so it is
    replaced by the enclosing appendix's own title."""
    doc = parse_review_xml(_NUMBERED_COLUMN_TABLE_XML, "PMC7700007")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert strat.database == "Appendix 1. Search strategy"
    assert strat.lines == [
        "1 exp Fake Neoplasms/",
        "2 fake cancer$.tw.",
        "3 or/1-2",
    ]


# ---------------------------------------------------------------------------
# Issue #11 real-corpus follow-up: F1/F2/F4 gutter-column table handling
# ---------------------------------------------------------------------------
_GUTTER_MULTI_DB_TABLE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700013</article-id>"
    "<title-group><article-title>Gutter multi-database search review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title><p><table-wrap><table><tbody>"
    "<tr><td>Search set</td><td>DB1</td><td>DB2</td></tr>"
    "<tr><td>1</td><td>fakeneoplasm/</td><td>fakeneoplasm.mp.</td></tr>"
    "<tr><td>2</td><td>chemotherap*.tw.</td><td>chemo*.mp.</td></tr>"
    "<tr><td>3</td><td>adjuvant*.tw.</td><td>adjuvant*.mp.</td></tr>"
    "<tr><td>4</td><td>randomi#ed.tw.</td><td>randomi#ed.mp.</td></tr>"
    "<tr><td>1 or 2 or 3 or 4</td><td>fakestudy.tw.</td><td>fakestudy.mp.</td></tr>"
    "</tbody></table></table-wrap></p></app>"
    "</back></article>"
)


def test_gutter_column_table_excludes_gutter_and_joins_correctly():
    """F1: a "Search set | DB1 | DB2" table's first column is a line-number
    gutter, not a database -- its combination cell ("1 or 2 or 3 or 4") would
    pass is_search_line on its own and, before this fix, the standard
    per-column pass accepted the gutter column itself as a bogus strategy
    (real corpus: junk strategies with database "Search set" / "#" / "1").
    Must yield exactly 2 strategies (DB1, DB2), never a "Search set" one, with
    each column's line number joined back on from the gutter."""
    doc = parse_review_xml(_GUTTER_MULTI_DB_TABLE_XML, "PMC7700013")
    by_db = {s.database: s.lines for s in doc.search_strategies}
    assert set(by_db) == {"DB1", "DB2"}
    assert by_db["DB1"] == [
        "1 fakeneoplasm/",
        "2 chemotherap*.tw.",
        "3 adjuvant*.tw.",
        "4 randomi#ed.tw.",
    ]
    assert by_db["DB2"] == [
        "1 fakeneoplasm.mp.",
        "2 chemo*.mp.",
        "3 adjuvant*.mp.",
        "4 randomi#ed.mp.",
    ]


_HEADERLESS_GUTTER_TABLE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700014</article-id>"
    "<title-group><article-title>Headerless gutter search review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 2. MEDLINE via OvidSP</title><p><table-wrap><table><tbody>"
    "<tr><td>1</td><td>exp Community Health Workers/</td></tr>"
    "<tr><td>2</td><td>fakehealth*.tw.</td></tr>"
    "<tr><td>3</td><td>1 or 2</td></tr>"
    "</tbody></table></table-wrap></p></app>"
    "</back></article>"
)


def test_headerless_gutter_table_keeps_line_one_and_uses_appendix_title():
    """F2+F4: a table whose FIRST row is already body content ("1 | exp
    Community Health Workers/") must not be misdetected as a header (which
    would drop line 1 by treating it as the header row) -- and the resulting
    "unknown"-database strategy (no header row at all) must be renamed to the
    enclosing appendix's own title rather than left as "unknown". Verified
    real shape: "Appendix 2. MEDLINE via OvidSP"."""
    doc = parse_review_xml(_HEADERLESS_GUTTER_TABLE_XML, "PMC7700014")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert strat.database == "Appendix 2. MEDLINE via OvidSP"
    assert strat.lines == [
        "1 exp Community Health Workers/",
        "2 fakehealth*.tw.",
        "3 1 or 2",
    ]


_GUTTER_HIT_COUNT_TABLE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700016</article-id>"
    "<title-group><article-title>Gutter hit-count search review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title><p><table-wrap><table><tbody>"
    "<tr><td>#</td><td>Searches</td><td>Results</td></tr>"
    "<tr><td>1</td><td>exp Fake Neoplasms/</td><td>8</td></tr>"
    "<tr><td>2</td><td>fake cancer$.tw.</td><td>1,464</td></tr>"
    "<tr><td>3</td><td>or/1-2</td><td>23 079</td></tr>"
    "</tbody></table></table-wrap></p></app>"
    "</back></article>"
)


def test_gutter_hit_count_column_excluded():
    """F7: a "# | Searches | Results" table's Results column is a per-line
    result count ("8" / "1,464" / "23 079"), not a query -- its joined "{num}
    {count}" lines pass is_search_line just like the Searches column's real
    lines do, and before this fix were accepted as a second, bogus strategy.
    Must yield exactly ONE strategy (Searches), never a Results one (real
    corpus: 41 reviews affected)."""
    doc = parse_review_xml(_GUTTER_HIT_COUNT_TABLE_XML, "PMC7700016")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert strat.database == "Appendix 1. Search strategy"
    assert strat.lines == [
        "1 exp Fake Neoplasms/",
        "2 fake cancer$.tw.",
        "3 or/1-2",
    ]
    assert not any("Results" in s.database for s in doc.search_strategies)


_NON_GUTTER_HIT_COUNT_TABLE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700017</article-id>"
    "<title-group><article-title>Non-gutter hit-count search review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title><p><table-wrap><table><tbody>"
    "<tr><td>Searches</td><td>Results</td></tr>"
    "<tr><td>1 exp Foo/</td><td>870</td></tr>"
    "<tr><td>2 foo*.tw.</td><td>1,788</td></tr>"
    "</tbody></table></table-wrap></p></app>"
    "</back></article>"
)


def test_non_gutter_hit_count_column_excluded():
    """P1a: a "Searches | Results" table whose query column is ALREADY
    numbered per-cell (no gutter to detect, so this reaches the standard
    per-column pass, not _join_gutter_columns) -- its Results column
    ("870"/"1,788") passes is_search_line via ordinary regex backtracking
    (\\d+ then \\S both consume digits) just like the gutter path's count
    column does. Must yield exactly ONE strategy, never a Results one, with
    the real query lines intact (the user's minimal repro)."""
    doc = parse_review_xml(_NON_GUTTER_HIT_COUNT_TABLE_XML, "PMC7700017")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert strat.lines == ["1 exp Foo/", "2 foo*.tw."]
    assert not any("Results" in s.database for s in doc.search_strategies)


_CINAHL_S1_GUTTER_TABLE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700018</article-id>"
    "<title-group><article-title>CINAHL S1 gutter search review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title><p><table-wrap><table><tbody>"
    "<tr><td>#</td><td>Searches</td><td>No of Hits</td></tr>"
    '<tr><td>S1</td><td>(MM "Prenatal Care")</td><td>4054</td></tr>'
    '<tr><td>S2</td><td>(MM "Perinatal Care")</td><td>1221</td></tr>'
    '<tr><td>S3</td><td>((MM "Perinatal Care")) OR (S1)</td><td>5241</td></tr>'
    "</tbody></table></table-wrap></p></app>"
    "</back></article>"
)


def test_cinahl_s1_gutter_table_recovers_query_column():
    """P1b: verified real shape, PMC6564082 -- CINAHL/EBSCO labels gutter
    lines "S1"/"S2"/"S3" rather than bare digits, so the pre-fix
    _BARE_LINE_NUMBER_RE ("^#?\\d+$") rejected the gutter entirely and the
    standard pass dropped the (unnumbered) query column while keeping the
    count column. After widening the regex to accept a single letter prefix,
    the joined query line ("S1 (MM ...)") starts with a letter and so FAILS
    is_search_line -- the gutter-join acceptance gate must fall back to
    _looks_like_query_line (line 3 passes via the uppercase "OR"). Must
    yield exactly ONE strategy (Searches), never a "No of Hits" one."""
    doc = parse_review_xml(_CINAHL_S1_GUTTER_TABLE_XML, "PMC7700018")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert strat.lines == [
        'S1 (MM "Prenatal Care")',
        'S2 (MM "Perinatal Care")',
        'S3 ((MM "Perinatal Care")) OR (S1)',
    ]
    assert not any("Hits" in s.database for s in doc.search_strategies)


_ANNOTATION_COLUMN_TABLE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700019</article-id>"
    "<title-group><article-title>Annotation column search review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title><p><table-wrap><table><tbody>"
    "<tr><td>#</td><td>Searches</td><td>Results</td><td>Annotations</td></tr>"
    "<tr><td>1</td><td>exp Foo/</td><td>870</td>"
    "<td>finds 33 of 73 marker studies</td></tr>"
    "<tr><td>2</td><td>foo*.tw.</td><td>1,788</td><td>broad recall check</td></tr>"
    "</tbody></table></table-wrap></p></app>"
    "</back></article>"
)


def test_annotation_header_column_skipped():
    """P2b: an "Annotations" header column (verified real shape, an Ovid
    export's "# | Searches | Results | Annotations" table) carries prose
    like "finds 33 of 73 marker studies" -- gutter-joined it reads "1 finds
    33 of 73..." and passes is_search_line just like a real query line.
    Must be excluded by column position (its own header text), same as the
    Results column, leaving exactly ONE strategy (Searches)."""
    doc = parse_review_xml(_ANNOTATION_COLUMN_TABLE_XML, "PMC7700019")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert strat.lines == ["1 exp Foo/", "2 foo*.tw."]
    assert not any("Results" in s.database for s in doc.search_strategies)
    assert not any("Annotations" in s.database for s in doc.search_strategies)


_SINGLE_COUNT_FLAT_APPENDIX_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700032</article-id>"
    "<title-group><article-title>Single count flat appendix review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 5. Search strategy for Epistemonikos</title>"
    "<p>Epistemonikos</p>"
    "<p>73</p>"
    "</app>"
    "</back></article>"
)


def test_single_count_flat_appendix_strategy_dropped_and_warns():
    """P2c: verified real shape, PMC11064768 -- a flat appendix whose only
    content collapses to a heading ("Epistemonikos") and ONE bare-count line
    ("73", which satisfies is_search_line via regex backtracking). With
    is_hit_count_lines now firing from a single all-numeric line, this
    strategy is dropped entirely by the final filter in
    _parse_search_strategies -- and since a titled search-strategy appendix
    DID exist (a real candidate structure), the review must fall into the
    actionable `search:` warning bucket, not silently report a found (but
    bogus) strategy, and not the informative `search-unpublished:` one."""
    doc = parse_review_xml(_SINGLE_COUNT_FLAT_APPENDIX_XML, "PMC7700032")
    assert doc.search_strategies == []
    assert any(w.startswith("search:") for w in doc.parse_warnings)
    assert not any(w.startswith("search-unpublished:") for w in doc.parse_warnings)


_MIXED_TABLE_AND_FLAT_APPENDIX_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700033</article-id>"
    "<title-group><article-title>Mixed table and flat search review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategies</title>"
    "<p><bold>Ovid MEDLINE</bold></p>"
    "<p>1 exp Fake Disease/</p>"
    "<p>2 fake*.tw.</p>"
    "<p>3 1 or 2</p>"
    "<p><table-wrap><table><tbody>"
    "<tr><td>#</td><td>Query</td></tr>"
    '<tr><td>S1</td><td>(MH "Fake Disease")</td></tr>'
    "<tr><td>S2</td><td>fake* OR sham*</td></tr>"
    "<tr><td>S3</td><td>S1 OR S2</td></tr>"
    "</tbody></table></table-wrap></p>"
    "<p><bold>CENTRAL</bold></p>"
    "<p>1 MeSH descriptor: [Fake Disease]</p>"
    "<p>2 fake*</p>"
    "</app>"
    "</back></article>"
)


def test_mixed_table_and_flat_container_merges_both():
    """P3: verified real shape, PMC11005084 -- ONE appendix holding flat
    content for 2 databases (Ovid MEDLINE, CENTRAL) AND one embedded S1-
    gutter table for a 3rd (CINAHL-style), all inside the same container.
    Before this fix the table pass's `if results: return results`
    short-circuited the container as soon as the table produced anything,
    silently dropping every flat strategy (a 57-line review fell to 3
    lines in the real corpus diff). Must yield ALL THREE strategies: the
    table's cell text appears exactly once (in the table strategy), and
    the post-table "CENTRAL" heading owns its own lines -- not stolen by
    the table <p>'s collapsed blob text, which the flat walk must skip
    entirely (double-processing guard)."""
    doc = parse_review_xml(_MIXED_TABLE_AND_FLAT_APPENDIX_XML, "PMC7700033")
    by_db = {s.database: s.lines for s in doc.search_strategies}
    assert len(doc.search_strategies) == 3

    assert by_db["Ovid MEDLINE"] == [
        "1 exp Fake Disease/",
        "2 fake*.tw.",
        "3 1 or 2",
    ]
    assert by_db["CENTRAL"] == [
        "1 MeSH descriptor: [Fake Disease]",
        "2 fake*",
    ]
    # The table's own db name ("Query") is generic -- F4 renames it to the
    # container's title, same as any other generically-headed table.
    table_strat = by_db["Appendix 1. Search strategies"]
    assert table_strat == [
        'S1 (MH "Fake Disease")',
        "S2 fake* OR sham*",
        "S3 S1 OR S2",
    ]

    # The table's cell text must appear exactly once -- not leaked into
    # either flat strategy via double processing.
    for db, lines in by_db.items():
        if db == "Appendix 1. Search strategies":
            continue
        assert not any('(MH "Fake Disease")' in ln for ln in lines)
        assert not any("fake* OR sham*" in ln for ln in lines)


# ---------------------------------------------------------------------------
# Issue #11 part A3: search: vs search-unpublished: warning classification
# ---------------------------------------------------------------------------
_NO_SEARCH_STRUCTURE_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700008</article-id>"
    "<title-group><article-title>Intervention review with no search appendix"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<ref-list><title>References to studies included in this review</title>"
    "<ref-list><title>Smith 2019</title><mixed-citation>"
    "<pub-id pub-id-type='pmid'>11111111</pub-id></mixed-citation></ref-list>"
    "</ref-list>"
    "<sec><title>Characteristics of included studies</title>"
    "<table-wrap><caption><title>Smith 2019</title></caption><table><tbody>"
    "<tr><td>Methods</td><td>RCT</td></tr></tbody></table></table-wrap>"
    "</sec>"
    "</back></article>"
)


def test_no_search_structure_flagged_search_unpublished():
    """A3: no search-strategy appendix/sec AND no caption-matched table
    candidate anywhere in the XML -- the strategy genuinely is not in this
    file, so the informative `search-unpublished:` note fires rather than
    the actionable `search:` one."""
    doc = parse_review_xml(_NO_SEARCH_STRUCTURE_XML, "PMC7700008")
    assert any(w.startswith("search-unpublished:") for w in doc.parse_warnings)
    assert not any(w.startswith("search:") for w in doc.parse_warnings)


_UNRECOGNIZED_TITLE_QUERY_APPENDIX_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700043</article-id>"
    "<title-group><article-title>BIOSIS unrecognized appendix review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. BIOSIS</title>"
    "<p>1. fake.tw.</p>"
    "<p>2. sham*.tw.</p>"
    "<p>3. 1 or 2</p>"
    "</app>"
    "</back></article>"
)


def test_unrecognized_title_with_query_lines_stays_actionable():
    """R2a: an app titled "Appendix 1. BIOSIS" is not recognised by
    _find_search_appendices ("biosis" is not in _APPENDIX_DB_TOKENS and the
    title carries no "search strateg"/"appendix"+"search" wording) --
    `containers` is empty. That must NOT be conflated with "the strategy is
    absent": its numbered <p>s are unmistakably query lines (field tags,
    wildcard), so the review must fall into the actionable `search:` bucket
    (a distinct, diagnostic message) rather than the informative
    `search-unpublished:` one -- otherwise new database names / title
    wordings would never surface in the quality report again. Strategies
    stay empty: this pass only emits a warning, it does not itself recover
    the container's content."""
    doc = parse_review_xml(_UNRECOGNIZED_TITLE_QUERY_APPENDIX_XML, "PMC7700043")
    assert doc.search_strategies == []
    assert any(w.startswith("search:") for w in doc.parse_warnings)
    assert not any(w.startswith("search-unpublished:") for w in doc.parse_warnings)


_RISK_OF_BIAS_ONLY_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700044</article-id>"
    "<title-group><article-title>Risk of bias only review</article-title>"
    "</title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Risk of bias</title>"
    "<p>1. Random sequence generation (selection bias)</p>"
    "<p>2. Allocation concealment (selection bias)</p>"
    "<p>3. Blinding of participants and personnel (performance bias)</p>"
    "</app>"
    "</back></article>"
)


def test_risk_of_bias_numbered_lines_do_not_trigger_actionable_search():
    """R2a precision guard: a Risk-of-bias appendix's numbered list passes
    is_search_line alone ("1. Random sequence generation ...") but carries
    no query syntax at all -- the AND with _looks_like_query_line must
    reject it, so this review still correctly gets the informative
    `search-unpublished:` note, not a false-positive `search:` one."""
    doc = parse_review_xml(_RISK_OF_BIAS_ONLY_XML, "PMC7700044")
    assert any(w.startswith("search-unpublished:") for w in doc.parse_warnings)
    assert not any(w.startswith("search:") for w in doc.parse_warnings)


_UNPARSEABLE_SEARCH_APPENDIX_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700009</article-id>"
    "<title-group><article-title>Intervention review with unparseable search "
    "appendix</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title>"
    "<p>We searched several databases using free-text and subject-heading "
    "terms relevant to the condition, with no date or language "
    "restrictions.</p>"
    "</app>"
    "<ref-list><title>References to studies included in this review</title>"
    "<ref-list><title>Smith 2019</title><mixed-citation>"
    "<pub-id pub-id-type='pmid'>11111111</pub-id></mixed-citation></ref-list>"
    "</ref-list>"
    "<sec><title>Characteristics of included studies</title>"
    "<table-wrap><caption><title>Smith 2019</title></caption><table><tbody>"
    "<tr><td>Methods</td><td>RCT</td></tr></tbody></table></table-wrap>"
    "</sec>"
    "</back></article>"
)


def test_unparseable_search_appendix_keeps_actionable_search_warning():
    """A3: a search-titled appendix IS present (a real candidate structure),
    but its content is free-text prose with no numbered lines at all -- this
    stays the actionable `search:` gap (a parser miss worth investigating),
    not `search-unpublished:` (which would wrongly claim nothing is there)."""
    doc = parse_review_xml(_UNPARSEABLE_SEARCH_APPENDIX_XML, "PMC7700009")
    assert not doc.search_strategies
    assert any(w.startswith("search:") for w in doc.parse_warnings)
    assert not any(w.startswith("search-unpublished:") for w in doc.parse_warnings)


# ---------------------------------------------------------------------------
# Issue #11 part D: unnumbered-strategy fallback (last resort)
# ---------------------------------------------------------------------------
_REGISTRY_UNNUMBERED_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700010</article-id>"
    "<title-group><article-title>Registry-only unnumbered search review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Synthetic search methods - ICTRP and ClinicalTrials.gov</title>"
    "<p>ICTRP</p>"
    "<p>foley AND induction</p>"
    "<p>membrane sweep AND induction</p>"
    "<p>ClinicalTrials.gov</p>"
    "<p>foley catheter AND labor</p>"
    "<p>balloon AND cervical ripening</p>"
    "</app>"
    "</back></article>"
)


def test_unnumbered_registry_appendix_fallback_groups_by_heading():
    """D1: a trial-registry appendix with NO numbered lines at all -- one
    bare query term per <p> under a short registry-name heading -- must be
    recovered as two strategies (one per registry), correctly grouped, with
    no actionable/informative search warning (the fallback found content)."""
    doc = parse_review_xml(_REGISTRY_UNNUMBERED_XML, "PMC7700010")
    by_db = {s.database: s.lines for s in doc.search_strategies}
    assert set(by_db) == {"ICTRP", "ClinicalTrials.gov"}
    assert by_db["ICTRP"] == ["foley AND induction", "membrane sweep AND induction"]
    assert by_db["ClinicalTrials.gov"] == [
        "foley catheter AND labor",
        "balloon AND cervical ripening",
    ]
    assert not any(w.startswith("search:") for w in doc.parse_warnings)
    assert not any(w.startswith("search-unpublished:") for w in doc.parse_warnings)


_SINGLE_LINE_DB_AND_QUERY_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700045</article-id>"
    "<title-group><article-title>Single line database and query review"
    "</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title>"
    "<p>Scopus TITLE-ABS-KEY ((fake OR sham*) AND random*)</p>"
    "</app>"
    "</back></article>"
)


def test_unnumbered_single_line_database_and_query_not_stolen_as_heading():
    """R2b: a single segment carries BOTH the database name and the query
    on one line ("Scopus TITLE-ABS-KEY ((fake OR sham*) AND random*)") --
    it contains "Scopus", a token _is_unnumbered_heading matches, and is
    short enough (<=80 chars) to qualify as a heading candidate. Before
    this fix the heading check ran first and swallowed the whole segment as
    a bare database heading, losing the query entirely. Must instead yield
    one strategy whose lines contain the full segment (query content wins
    over the heading heuristic), with no actionable `search:` warning."""
    doc = parse_review_xml(_SINGLE_LINE_DB_AND_QUERY_XML, "PMC7700045")
    assert len(doc.search_strategies) == 1
    strat = doc.search_strategies[0]
    assert strat.lines == ["Scopus TITLE-ABS-KEY ((fake OR sham*) AND random*)"]
    assert not any(w.startswith("search:") for w in doc.parse_warnings)


def test_unnumbered_fallback_does_not_add_extra_strategies_to_numbered_review():
    """D1 gate: the fallback only ever runs when the numbered passes found
    NOTHING at all -- a review whose appendix already parses via the ordinary
    numbered-line path must end up with exactly the numbered strategies, none
    invented on top by the unnumbered pass. Reuses B1's ordered-list fixture,
    which already asserts a single strategy; this test names that guarantee
    explicitly for part D."""
    doc = parse_review_xml(_ORDERED_LIST_XML, "PMC7700001")
    assert len(doc.search_strategies) == 1
    assert doc.search_strategies[0].lines == [
        "1. exp Fakeitis/",
        "2. (fake or sham).tw,kw.",
        "3. or/1-2",
    ]


_PROSE_WITH_EG_APPENDIX_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC7700011</article-id>"
    "<title-group><article-title>Intervention review with prose search "
    "appendix containing e.g.</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<app><title>Appendix 1. Search strategy</title>"
    "<p>We combined index terms and free text, e.g. synonyms for the "
    "condition, and screened results by hand.</p>"
    "</app>"
    "</back></article>"
)


def test_unnumbered_fallback_field_tag_gate_rejects_eg_abbreviation():
    """D1 quality-gate regression: '.g.'/'.e.' from the prose abbreviations
    "e.g."/"i.e." must NOT satisfy the ".xx."-style field-tag discriminator
    (the tag atom is 2-6 letters, not 1-6, precisely to exclude these) --
    otherwise a plain prose appendix that happens to use "e.g." would be
    admitted as a bogus single-line strategy instead of correctly falling
    through to the actionable `search:` warning."""
    doc = parse_review_xml(_PROSE_WITH_EG_APPENDIX_XML, "PMC7700011")
    assert not doc.search_strategies
    assert any(w.startswith("search:") for w in doc.parse_warnings)
    assert not any(w.startswith("search-unpublished:") for w in doc.parse_warnings)


# Small tables exercise the shared decisions through this markup front.
_TABLE_STRUCTURE_CASES = [
    ("unrecognised_query_header", '<tr><th>Database</th><th>Query</th></tr>'
     '<tr><td>MEDLINE</td><td>1 asthma</td></tr>', [("Query", ["1 asthma"])]),
    ("shared_query_rowspan", '<tr><th>Source</th><th>Search strategy</th><th>Date</th></tr>'
     '<tr><td rowspan="2">MEDLINE</td><td rowspan="2">1 asthma</td><td>May</td></tr>'
     '<tr><td>June</td></tr>', [("MEDLINE", ["1 asthma"])]),
    ("equal_query_text", '<tr><th>Source</th><th>Search strategy</th><th>Date</th></tr>'
     '<tr><td rowspan="2">MEDLINE</td><td>1 asthma</td><td>May</td></tr>'
     '<tr><td>1 asthma</td><td>June</td></tr>', [("MEDLINE", ["1 asthma", "1 asthma"])]),
    ("source_log", '<tr><th>Source</th><th>Version/Platform/url</th>'
     '<th>Date of Search</th><th>Records retrieved</th></tr>'
     '<tr><td><p>MEDLINE</p></td><td>Ovid</td><td><p>24/05/2024</p></td>'
     '<td><p>1,808</p></td></tr>', []),
    ("source_date_range", '<tr><th>Database</th><th>Anticipated dates for the search</th></tr>'
     '<tr><td>MEDLINE (Ovid)</td><td>1950 onwards</td></tr>', []),
    ("date_column", '<tr><th>Source</th><th>Date of search</th><th>Search strategy</th></tr>'
     '<tr><td>MEDLINE</td><td>12 May 2025</td><td>1 asthma</td></tr>'
     '<tr><td>CENTRAL</td><td>13 May 2025</td><td>1 wheeze</td></tr>',
     [("MEDLINE", ["1 asthma"]), ("CENTRAL", ["1 wheeze"])]),
    ("total_colspan", '<tr><th>Source</th><th>Search strategy</th><th>Hits retrieved</th></tr>'
     '<tr><td>MEDLINE</td><td>1 asthma</td><td>20</td></tr>'
     '<tr><td colspan="2">TOTAL</td><td>20</td></tr>', [("MEDLINE", ["1 asthma"])]),
    ("source_rowspan", '<tr><th>Source searched</th><th>Search strategy</th><th>Search date</th></tr>'
     '<tr><td rowspan="3">Register</td><td>asthma</td><td rowspan="3">2025</td></tr>'
     '<tr><td>wheeze</td></tr><tr><td>cough</td></tr>', [("Register", ["asthma", "wheeze", "cough"])]),
    ("equal_sources", '<tr><th>Database</th><th>Search terms:</th></tr>'
     '<tr><td>MEDLINE</td><td>asthma</td></tr><tr><td>MEDLINE</td><td>wheeze</td></tr>',
     [("MEDLINE", ["asthma", "wheeze"])]),
    ("unnumbered", '<tr><th> Name of the database </th><th> Search strategy / term </th></tr>'
     '<tr><td> Trial   registry </td><td>asthma OR wheeze</td></tr>'
     '<tr><td></td><td>cough</td></tr><tr><td>Empty</td><td></td></tr>'
     '<tr><td>Counts</td><td>123</td></tr>',
     [("Trial registry", ["asthma OR wheeze"]), ("unknown", ["cough"])]),
    ("source_only", '<tr><th>Source</th><th>Date of Search</th><th>Records retrieved</th></tr>'
     '<tr><td>MEDLINE</td><td>12 May 2025</td><td>20</td></tr>',
     []),
    ("dash_placeholders", '<tr><th>Search set</th><th>MEDLINE</th></tr>'
     '<tr><td>1</td><td>asthma</td></tr>' + ''.join(
         f'<tr><td>{i}</td><td>{dash}</td></tr>' for i, dash in enumerate(['-', '‐', '‑', '–', '—'], 2)),
     [("MEDLINE", ["1 asthma"])]),
    ("footnote_name", '<tr><th>CIDG SR<sup>1*†‡§¶#</sup> tail<sup>x</sup></th></tr>'
     '<tr><td>1 asthma<sup>2</sup></td></tr>', [("CIDG SR tail", ["1 asthma2"])]),
    ("one_row_gutter", '<tr><th>#</th><th>Searches</th><th>Results</th></tr>'
     '<tr><td>1</td><td>asthma</td><td>20</td></tr>', [("Searches", ["1 asthma"])]),
    ("one_row_without_gutter_header", '<tr><th>Search set</th><th>Searches</th><th>Results</th></tr>'
     '<tr><td>1</td><td>asthma</td><td>20</td></tr>', []),
    ("column_databases", '<tr><th>MEDLINE</th><th>CENTRAL</th></tr>'
     '<tr><td>1 asthma</td><td>1 wheeze</td></tr>'
     '<tr><td>2 cough</td><td>2 sneeze</td></tr>',
     [("MEDLINE", ["1 asthma", "2 cough"]), ("CENTRAL", ["1 wheeze", "2 sneeze"])]),
    ("gutter_colspan", '<tr><th>#</th><th>MEDLINE</th><th>CENTRAL</th><th>Results</th></tr>'
     '<tr><td>1</td><td colspan="2">asthma</td><td>20</td></tr>'
     '<tr><td>2</td><td>wheeze</td><td>cough</td><td>30</td></tr>',
     [("MEDLINE", ["1 asthma", "2 wheeze"]), ("CENTRAL", ["2 cough"])]),
    ("column_rowspan", '<tr><th>MEDLINE</th><th>CENTRAL</th></tr>'
     '<tr><td rowspan="2">1 asthma</td><td>1 cough</td></tr>'
     '<tr><td>2 wheeze</td></tr>',
     [("MEDLINE", ["1 asthma"]), ("CENTRAL", ["1 cough", "2 wheeze"])]),
    ("invalid_spans", '<tr><th>Source</th><th>Strategies</th></tr>'
     '<tr><td rowspan="bad" colspan="0">MEDLINE</td><td rowspan="-2" colspan="1.5">asthma</td></tr>',
     [("MEDLINE", ["asthma"])]),
    ("gutter_rowspan", '<tr><th>#</th><th>MEDLINE</th></tr>'
     '<tr><td>1</td><td rowspan="2">asthma</td></tr><tr><td>2</td></tr>',
     [("MEDLINE", ["1 asthma"])]),
    ("source_first_line", '<tr><th>Source</th><th>Search terms</th></tr>'
     '<tr><td>1. MEDLINE<break/>Date of search: May</td><td>asthma</td></tr>'
     '<tr><td>2) MEDLINE<break/>Another date</td><td>wheeze</td></tr>'
     '<tr><td>CENTRAL</td><td>cough</td></tr><tr><td>MEDLINE</td><td>fever</td></tr>',
     [("MEDLINE", ["asthma", "wheeze"]), ("CENTRAL", ["cough"]), ("MEDLINE", ["fever"])]),
    ("footnote_list", '<tr><th>MEDLINE<sup>1,2</sup> tail<sup>AB</sup></th></tr>'
     '<tr><td>1 asthma</td></tr>', [("MEDLINE tailAB", ["1 asthma"])]),
    ("numbered_sources_only", '<tr><th>Source</th><th>Version</th></tr>'
     '<tr><td>1</td><td>Online</td></tr><tr><td>2</td><td>Print</td></tr>', []),
    # A matrix table that restates its database-name heading row partway
    # through the body (heading row, query row, heading row, query row) --
    # read one band at a time, band order then column order, rather than
    # column-wise across the whole table (which would splice the second
    # heading row's cell text, and the wrong band's query lines, into the
    # first band's strategies). The last column of the second band carries
    # no numbered line at all (a plain registry-search condition with a
    # wildcard, matching real corpus PMC10091802's "Meniere*") and is
    # still kept, because the band's own heading row is itself structural
    # evidence the column names a database and at least one of its lines
    # still carries query syntax (the query-syntax floor).
    ("band_matrix",
     '<tr><td>CENTRAL</td><td>ENT Register</td><td>MEDLINE</td></tr>'
     '<tr><td>1 central</td><td>1 ent</td><td>1 medline</td></tr>'
     '<tr><td><bold>Embase</bold></td><td><bold>Web of Science</bold></td><td><bold>Trial Registries</bold></td></tr>'
     '<tr><td>1 embase</td><td>1 wos</td><td>Meniere*</td></tr>',
     [("CENTRAL", ["1 central"]), ("ENT Register", ["1 ent"]), ("MEDLINE", ["1 medline"]),
      ("Embase", ["1 embase"]), ("Web of Science", ["1 wos"]),
      ("Trial Registries", ["Meniere*"])]),
    # Same shape as "band_matrix", but the third band column's line has
    # neither a leading number NOR any query-syntax signal at all (plain
    # prose, unlike "Meniere*"'s wildcard) -- the query-syntax floor must
    # drop it even though the band's own heading row still qualifies as a
    # database name, guarding against a genuinely content-free column
    # (a run-date or connector-word note) sitting inside an otherwise
    # legitimate band.
    ("band_matrix_column_without_query_syntax_dropped",
     '<tr><td>CENTRAL</td><td>ENT Register</td><td>MEDLINE</td></tr>'
     '<tr><td>1 central</td><td>1 ent</td><td>1 medline</td></tr>'
     '<tr><td><bold>Embase</bold></td><td><bold>Web of Science</bold></td><td><bold>Trial Registries</bold></td></tr>'
     '<tr><td>1 embase</td><td>1 wos</td><td>see the clinical trial register</td></tr>',
     [("CENTRAL", ["1 central"]), ("ENT Register", ["1 ent"]), ("MEDLINE", ["1 medline"]),
      ("Embase", ["1 embase"]), ("Web of Science", ["1 wos"])]),
    # Same shape, with a rowspan straddling two rows inside EACH band --
    # confirms the same cell is never read twice within a band (the
    # identity-based dedup the ordinary per-column pass already uses).
    ("band_matrix_rowspan",
     '<tr><td>MEDLINE</td><td>CENTRAL</td></tr>'
     '<tr><td rowspan="2">1 asthma</td><td>1 cough</td></tr>'
     '<tr><td>2 wheeze</td></tr>'
     '<tr><td><bold>Embase</bold></td><td><bold>Web of Science</bold></td></tr>'
     '<tr><td>1 embase</td><td rowspan="2">1 wos</td></tr>'
     '<tr><td>2 embase</td></tr>',
     [("MEDLINE", ["1 asthma"]), ("CENTRAL", ["1 cough", "2 wheeze"]),
      ("Embase", ["1 embase", "2 embase"]), ("Web of Science", ["1 wos"])]),
    # Same "unnumbered column under a database heading" shape as the
    # Trial Registries column above, but with NO repeated heading row --
    # the ordinary per-column pass (not band reading) must still drop it,
    # exactly as before this change: the band relaxation is scoped to band
    # reading only.
    ("column_databases_unnumbered_column_dropped",
     '<tr><th>MEDLINE</th><th>Trial Registries</th></tr>'
     '<tr><td>1 asthma</td><td>ClinicalTrials.gov search</td></tr>'
     '<tr><td>2 wheeze</td><td>WHO ICTRP</td></tr>',
     [("MEDLINE", ["1 asthma", "2 wheeze"])]),
    # Real-corpus regression (PMC10467022): a single-column "database |
    # unnumbered notes" strategy whose body alternates numbered lines
    # ("1.", "2.") with short unbold prose rows that have no digit prefix
    # either (an enumerator label, connective words, a registry condition).
    # Read column-wise as before -- db_names has only one column, so this
    # never even reaches band detection -- and NOT split into a repeated
    # header for every unbold prose row, which would otherwise scatter this
    # single strategy's own content across several bogus one-line ones and
    # lose the real "ClinicalTrials.gov" strategy entirely.
    ("single_column_prose_rows_not_repeated_headers",
     '<tr><td>ClinicalTrials.gov, NIH</td></tr>'
     '<tr><td>Advanced search</td></tr>'
     '<tr><td>1.</td></tr>'
     '<tr><td>community health worker (in Intervention)</td></tr>'
     '<tr><td>AND</td></tr>'
     '<tr><td>wasting (in Other terms)</td></tr>'
     '<tr><td>2.</td></tr>'
     '<tr><td>traditional birth attendant (in Intervention)</td></tr>',
     [("ClinicalTrials.gov, NIH", [
         "Advanced search", "1.", "community health worker (in Intervention)",
         "AND", "wasting (in Other terms)", "2.",
         "traditional birth attendant (in Intervention)",
     ])]),
    # Same matrix shape as "band_matrix", but the SECOND heading row is
    # plain (unbold) text, exactly the typographic shape a "database |
    # value" table right after a real matrix uses for its own data rows
    # (PMC9948543's "database | date restriction applied" table). Without
    # the bold requirement this would misfire as a second band and merge
    # "Embase"/"Web of Science" (here just ordinary unbold data, not a
    # heading) into whatever content follows -- it must instead be read
    # through the plain per-column pass, exactly like "column_databases".
    ("matrix_like_row_without_bold_is_not_a_header",
     '<tr><td><bold>MEDLINE</bold></td><td><bold>CENTRAL</bold></td></tr>'
     '<tr><td>1 asthma</td><td>1 wheeze</td></tr>'
     '<tr><td>Embase</td><td>Web of Science</td></tr>'
     '<tr><td>2 cough</td><td>2 sneeze</td></tr>',
     [("MEDLINE", ["1 asthma", "Embase", "2 cough"]),
      ("CENTRAL", ["1 wheeze", "Web of Science", "2 sneeze"])]),
    # A band matrix (2 qualifying database names per heading row, so it
    # passes _is_database_name_row) whose columns are each paired with
    # their own bare line-number gutter, rather than the number sitting
    # inline in the query line itself (the shape "band_matrix" above
    # uses). Each band's own gutter column must still be excluded, or it
    # surfaces as its own bogus "#1"/"1"-only strategy per band -- see
    # _is_gutter_only_lines.
    ("band_matrix_gutter_column",
     '<tr><td></td><td>CENTRAL</td><td></td><td>Embase</td></tr>'
     '<tr><td>#1</td><td>1 asthma</td><td>#1</td><td>1 embase</td></tr>'
     '<tr><td></td><td><bold>MEDLINE</bold></td><td></td><td><bold>Web of Science</bold></td></tr>'
     '<tr><td>1</td><td>1 medline</td><td>1</td><td>1 wos</td></tr>',
     [("CENTRAL", ["1 asthma"]), ("Embase", ["1 embase"]),
      ("MEDLINE", ["1 medline"]), ("Web of Science", ["1 wos"])]),
    # Real-corpus shape (PMC5846184): each heading row (row 0 and every
    # later repeated one) names only ONE database, paired with a blank
    # gutter-column placeholder -- structurally header-shaped
    # (_is_repeated_header_row: bold, no search line), and only ONE cell
    # (never 2) that _is_database_name_cell recognizes. This is a genuine
    # matrix stacked VERTICALLY (one database per heading/query-block
    # pair) rather than laid out side by side, so _is_database_name_row's
    # single-name path accepts it: the name's own column (1) is never the
    # gutter column (0) -- checked against every other, non-header body
    # row's cell in column 1, none of which are bare numbers -- so band
    # reading proceeds and the "Embase" heading text no longer bleeds into
    # CENTRAL's own content below it.
    ("single_name_per_row_header_bands_when_its_column_is_not_the_gutter",
     '<tr><td></td><td>CENTRAL</td></tr>'
     '<tr><td>#1</td><td>MeSH descriptor: [X]</td></tr>'
     '<tr><td>#2</td><td>#1 and #2</td></tr>'
     '<tr><td></td><td><bold>Embase</bold></td></tr>'
     '<tr><td>1</td><td>exp X/</td></tr>',
     [("CENTRAL", ["MeSH descriptor: [X]", "#1 and #2"]), ("Embase", ["exp X/"])]),
    # Mirror-image real-corpus shape (PMC12216807): a single-column
    # sub-heading ("Concept 1: diabetes") whose colspan places its only
    # non-blank cell in column 0 -- the EXACT column every real data row's
    # bare "1"/"2"/"3"/... line number occupies (a "# | Query | Results"
    # table, not a "gutter | name" one). _is_database_name_row's
    # single-name path must reject this: column 0's non-header cells are
    # (checked against real data rows only, not the OTHER "Concept N:"
    # label, which would itself dilute the ratio) entirely bare numbers,
    # so the row is never recognized as naming a database and band
    # reading is declined. The query column itself (1) carries no
    # individually-numbered line either (the numbering lives in column 0
    # instead), so the plain per-column pass this falls through to drops
    # every column here too -- the query content is not recovered, but it
    # is not corrupted either, and this table shape carries no corpus
    # complaint of its own (unlike "single_name_per_row_header_bands..."
    # above, whose column 1 IS the real query column).
    ("single_name_heading_in_gutter_column_does_not_band_read",
     '<tr><td>#</td><td>Query</td><td>Results</td></tr>'
     '<tr><td colspan="3"><bold>Concept 1: diabetes</bold></td></tr>'
     '<tr><td>1</td><td>exp Diabetes Mellitus/</td><td>542298</td></tr>'
     '<tr><td>2</td><td>diabet*.tw.</td><td>844774</td></tr>'
     '<tr><td colspan="3"><bold>Concept 2: other terms</bold></td></tr>'
     '<tr><td>3</td><td>Cause of Death/</td><td>55988</td></tr>'
     '<tr><td>4</td><td>(heat adj3 death*).tw.</td><td>843</td></tr>',
     []),
]


@pytest.mark.parametrize("case,rows,expected", _TABLE_STRUCTURE_CASES, ids=[c[0] for c in _TABLE_STRUCTURE_CASES])
def test_table_structure(case, rows, expected):
    strategies = _strategies_from_table(ET.fromstring("<table>" + rows + "</table>"))
    assert [(s.database, s.lines) for s in strategies] == expected
    assert all(s.raw_text == "\n".join(s.lines) for s in strategies)


@pytest.mark.parametrize("xml,expected", [
    ("<td><!-- note --><bold>MEDLINE</bold></td>", True),
    ("<td><!-- note -->MEDLINE</td>", False),
    ("<td><bold>MEDLINE</bold><!-- note --></td>", True),
])
def test_cell_is_fully_bold_skips_comment_nodes_elementtree(xml, expected):
    """Regression test for a real crash: a comment child's ``.tag`` is a
    callable in lxml, and :func:`_cell_is_fully_bold`'s recursion used to
    call :func:`local_name` on it directly, raising ``AttributeError``.
    That crash is only reachable through the Supplementary-Material HTML
    (lxml) front end in production -- plain ``ET.fromstring`` (what
    ``parse_review_xml`` actually uses for JATS) silently drops comment
    nodes rather than keeping them in the tree, so this test builds the
    element with a comment-preserving parser
    (``ET.TreeBuilder(insert_comments=True)``) purely to exercise
    :func:`_cell_is_fully_bold`'s own ElementTree-side guard directly --
    the same ``isinstance(child.tag, str)`` check already protects both
    front ends, since they share this one function."""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    parser.feed(xml)
    cell = parser.close()
    from cochrane_bench.data_io.cochrane_xml import _cell_is_fully_bold

    assert _cell_is_fully_bold(cell, bold_tag="bold") is expected


@pytest.mark.parametrize("header", ["Query", "Search", "Search(es)", "#", "MEDLINE"])
def test_child_section_table_heading_and_no_wrapping_paragraph_duplicate(header):
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    container = ET.fromstring(
        '<app><title>Search strategies</title><sec><title>Outer</title>'
        '<sec><title>PubMed</title><p><table-wrap><table>'
        f'<tr><th>{header}</th></tr><tr><td>1 asthma</td></tr>'
        '</table></table-wrap></p></sec></sec></app>'
    )
    strategies = _strategies_from_container(container)
    assert [(s.database, s.lines) for s in strategies] == [
        ("MEDLINE" if header == "MEDLINE" else "PubMed", ["1 asthma"])
    ]


@pytest.mark.parametrize("preceding,expected", [
    ("<p>Ovid MEDLINE</p>", "Ovid MEDLINE"),
    ("<p>1 asthma</p>", "Search strategies"),
    ("<p>Date of search: May</p>", "Search strategies"),
    ("<p> </p>", "Search strategies"),
    ("<p><table><tr><td>Other</td></tr></table></p>", "Search strategies"),
])
@pytest.mark.parametrize("wrapped", [True, False])
def test_flat_table_uses_preceding_heading(preceding, expected, wrapped):
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    table = ('<table><tr><th>#</th><th>Search(es)</th><th>Results</th></tr>'
             '<tr><td>1</td><td>wheeze</td><td>20</td></tr></table>')
    if wrapped:
        table = '<p><table-wrap>' + table + '</table-wrap></p>'
    strategies = _strategies_from_container(ET.fromstring(
        '<app><title>Search strategies</title>' + preceding + table + '</app>'
    ))
    assert strategies[0].database == expected
    assert strategies[0].lines == ["1 wheeze"]


@pytest.mark.parametrize("text,expected", [
    ('S1 TI tuberculosis', True), ('S123 (MH "Falls") (26,774)', True),
    ('s1 asthma', False), ('A1 asthma', False), ('S1234 asthma', False),
    ('S1asthma', False), ('S1', False), ('S1 ', False), ('S 1 asthma', False),
])
def test_ebsco_search_line_exact_prefix(text, expected):
    from cochrane_bench.text_utils import is_search_line

    assert is_search_line(text) is expected


@pytest.mark.parametrize("label", ["Date search conducted", "Date of search"])
def test_search_date_noise_in_flat_jats(label):
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container
    from cochrane_bench.text_utils import is_search_noise_line

    assert is_search_noise_line(label + ': May 2025')
    strategies = _strategies_from_container(ET.fromstring(
        '<app><p>CINAHL</p><p>' + label + ': May 2025</p><p>1 asthma</p></app>'
    ))
    assert [(s.database, s.lines) for s in strategies] == [("CINAHL", ["1 asthma"])]



def test_search_appendix_title_word_boundary():
    from cochrane_bench.data_io.cochrane_xml import _find_search_appendices

    root = ET.fromstring('<back><app><title>Appendix 1. Research</title></app>'
                         '<app><title>Appendix 1. Search strategies</title></app></back>')
    assert _find_search_appendices(root) == [root[1]]


@pytest.mark.parametrize("candidate", [
    "Strategy:", "Strategies", "Search terms", "Query", "Search 2 (top-up search)",
    "Top of Form", "Bottom of Form", "[750]", "AB", "30 November 2016", "May 2025",
])
def test_table_heading_candidate_falls_back(candidate):
    test_flat_table_uses_preceding_heading(f"<p>{candidate}</p>", "Search strategies", True)


@pytest.mark.parametrize("candidate", [
    "The fictional lantern query illustrates a detailed strategy within the Ovid interface.",
    "The fictional lantern query illustrates a detailed strategy within the Ovid interface. We conducted searches",
    "The fictional lantern query illustrates a detailed strategy within the Ovid interface. It uses both databases",
])
def test_table_heading_candidate_rejects_prose(candidate):
    test_flat_table_uses_preceding_heading(f"<p>{candidate}</p>", "Search strategies", True)


@pytest.mark.parametrize("candidate", ["Ovid MEDLINE", "A" * 57 + ". B", "A" * 59 + ".", "A" * 70])
def test_table_heading_candidate_keeps_non_prose(candidate):
    test_flat_table_uses_preceding_heading(f"<p>{candidate}</p>", candidate, True)


@pytest.mark.parametrize("header", [
    "Limiters/Expanders", "Search Options", "Search modes", "Last Run Via", "Actions",
    "Results", "Hits", "Records",
])
def test_table_export_metadata_headers_skipped(header):
    table = ET.fromstring(
        f'<table><tr><th>#</th><th>Searches</th><th>{header}</th></tr>'
        '<tr><td>1</td><td>asthma</td><td>export metadata</td></tr></table>'
    )
    assert [(s.database, s.lines) for s in _strategies_from_table(table)] == [
        ("Searches", ["1 asthma"])
    ]


@pytest.mark.parametrize("separator", ["</p><p>", "<break/>"])
def test_flat_jats_ebsco_run_metadata_ignored(separator):
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    segments = ["CINAHL (Ebsco)", "S1 TI asthma",
                "Interface - EBSCOhost Lantern Catalogue Search Screen - Expert Search",
                "Search Screen – Expert Search", "Database ‐ CINAHL Lantern Edition 982",
                "Search modes ‐ Boolean/Phrase", "Limiters - Published Date: 2016",
                "Expanders - Related words", "S2 S1 OR cough", "MEDLINE", "1 wheeze"]
    strategies = _strategies_from_container(ET.fromstring(
        '<app><p>' + separator.join(segments) + '</p></app>'
    ))
    assert [(s.database, s.lines) for s in strategies] == [
        ("CINAHL (Ebsco)", ["S1 TI asthma", "S2 S1 OR cough"]), ("MEDLINE", ["1 wheeze"])
    ]


@pytest.mark.parametrize("gutter", [True, False])
@pytest.mark.parametrize("metadata_count,skip", [(3, False), (4, True), (5, True)])
def test_table_ebsco_metadata_column_threshold(gutter, metadata_count, skip):
    rows = []
    for i in range(1, 7):
        query = f'<td>S{i}</td><td>TI asthma</td>' if gutter else f'<td>S{i} TI asthma</td>'
        metadata = "Search modes ‐ Boolean/Phrase" if i <= metadata_count else "1 export text"
        if i == 6:
            metadata = ""
        rows.append(f'<tr>{query}<td>{metadata}</td><td>(1,042)</td></tr>')
    strategies = _strategies_from_table(ET.fromstring('<table>' + ''.join(rows) + '</table>'))
    assert len(strategies) == (1 if skip else 2)
    assert strategies[0].lines == [f"S{i} TI asthma" for i in range(1, 7)]


# --- run-metadata heading rejection (WoS run settings, bare dates, CENTRAL
# issue labels) -- must never become a strategy's database name or split one
# strategy into fragments. Real corpus: PMC8890130 alternates numbered WoS
# query lines with "Indexes=...Timespan=..." paragraphs; PMC9208960 has a
# CENTRAL appendix whose numbered lines follow "Issue 10 of 12, October
# 2021" right after the real "Cochrane Central Register of Controlled
# Trials" heading.
def test_wos_run_settings_merge_flat_jats():
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    segments = [
        "Web of Science 19 October 2017",
        "# 1 TOPIC: (fake)",
        "Indexes=SCI‐EXPANDED, SSCI, CPCI‐S Timespan=1980‐2016",
        "# 2 TOPIC: (sham)",
        "Databases=SCI‐EXPANDED Timespan=1980‐2020",
        "# 3 #1 OR #2",
    ]
    strategies = _strategies_from_container(ET.fromstring(
        '<app><p>' + '</p><p>'.join(segments) + '</p></app>'
    ))
    assert [(s.database, s.lines) for s in strategies] == [
        ("Web of Science 19 October 2017",
         ["# 1 TOPIC: (fake)", "# 2 TOPIC: (sham)", "# 3 #1 OR #2"])
    ]


def test_wos_settings_line_after_unrelated_strategy_becomes_new_heading():
    """Real corpus shape (PMC9208960): a WoS run-settings line directly
    follows the LAST line of an unrelated Embase-Ovid strategy (no WoS
    query line, and no WoS heading, anywhere in between) -- it must become
    its own new heading rather than being absorbed into Embase. Treating
    every WoS settings line as metadata unconditionally would wrongly merge
    it into Embase, growing that strategy from 19 to 20 lines and losing
    the WoS database name entirely."""
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    segments = [
        "Embase 1947‐Present, updated daily",
        "18 (fake or sham).mp.",
        "19 9 and 18",
        "Indexes=SCI‐EXPANDED, SSCI, CPCI‐S, CPCI‐SSH (Web of Science)",
        "# 1 TOPIC: (fake)",
    ]
    strategies = _strategies_from_container(ET.fromstring(
        '<app><p>' + '</p><p>'.join(segments) + '</p></app>'
    ))
    assert [(s.database, s.lines) for s in strategies] == [
        ("Embase 1947‐Present, updated daily", ["18 (fake or sham).mp.", "19 9 and 18"]),
        ("Indexes=SCI‐EXPANDED, SSCI, CPCI‐S, CPCI‐SSH (Web of Science)", ["# 1 TOPIC: (fake)"]),
    ]


def test_wos_settings_line_right_after_heading_with_no_lines_is_skipped():
    """Real corpus shape (PMC12853414, via the Supplementary HTML <h3> path
    -- mirrored here for the JATS flat walk, with the heading's leading
    "6 " list number dropped so it isn't itself read as a numbered search
    line): the settings line is the VERY FIRST paragraph under a genuine
    WoS heading, with no query line yet -- it annotates that heading and
    must be skipped, not treated as a heading itself (which would
    otherwise steal the following query lines away from the real WoS
    heading and rename the strategy after the settings text)."""
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    segments = [
        "Lantern Citation Index and Glimmer Lantern Citation Index (Web of Science)",
        "Indexes=SCI‐EXPANDED, SSCI Timespan=2016‐Current",
        "#27 #5 AND #24 AND #25",
        "#26 #5 AND #24 AND #25",
    ]
    strategies = _strategies_from_container(ET.fromstring(
        '<app><p>' + '</p><p>'.join(segments) + '</p></app>'
    ))
    assert [(s.database, s.lines) for s in strategies] == [
        ("Lantern Citation Index and Glimmer Lantern Citation Index (Web of Science)",
         ["#27 #5 AND #24 AND #25", "#26 #5 AND #24 AND #25"])
    ]


def test_wos_refined_by_category_filter_not_heading():
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    segments = [
        "Web of Science",
        "# 1 TOPIC: (fake)",
        "Refined by: [excluding] WEB OF SCIENCE CATEGORIES: ( PLANT SCIENCES OR ECOLOGY )",
        "# 2 #1",
    ]
    strategies = _strategies_from_container(ET.fromstring(
        '<app><p>' + '</p><p>'.join(segments) + '</p></app>'
    ))
    assert [(s.database, s.lines) for s in strategies] == [
        ("Web of Science", ["# 1 TOPIC: (fake)", "# 2 #1"])
    ]


def test_date_range_label_after_heading_keeps_heading():
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    segments = [
        "Ovid MEDLINE",
        "Date range: from inception to 1st November 2019",
        "1 exp fake-antagonists/",
        "2 (fake or sham).tw.",
    ]
    strategies = _strategies_from_container(ET.fromstring(
        '<app><p>' + '</p><p>'.join(segments) + '</p></app>'
    ))
    assert [(s.database, s.lines) for s in strategies] == [
        ("Ovid MEDLINE", ["1 exp fake-antagonists/", "2 (fake or sham).tw."])
    ]


def test_bare_date_with_no_heading_falls_back():
    """No real heading precedes the bare date anywhere in the appendix --
    the rejected line must not invent a name; the two surrounding line
    groups merge into one strategy under the container's own fallback name."""
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    segments = ["1 exp fake-antagonists/", "26 to 31 March 2020", "2 (fake or sham).tw."]
    strategies = _strategies_from_container(ET.fromstring(
        '<app><p>' + '</p><p>'.join(segments) + '</p></app>'
    ))
    assert [(s.database, s.lines) for s in strategies] == [
        ("unknown", ["1 exp fake-antagonists/", "2 (fake or sham).tw."])
    ]


def test_central_issue_label_after_heading_keeps_heading():
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    segments = [
        "Cochrane Central Register of Controlled Trials",
        "Issue 3 of 12, March 2024",
        "#1 asthma",
        "#2 wheeze",
    ]
    strategies = _strategies_from_container(ET.fromstring(
        '<app><p>' + '</p><p>'.join(segments) + '</p></app>'
    ))
    assert [(s.database, s.lines) for s in strategies] == [
        ("Cochrane Central Register of Controlled Trials", ["#1 asthma", "#2 wheeze"])
    ]


def test_child_sec_date_title_falls_back_to_unknown():
    """Real corpus shape (PMC7386785 and sibling COVID living reviews): the
    date sits as the child <sec>'s own <title>, not a flat <p> heading --
    the same run-metadata predicate must reject it there too."""
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    container = ET.fromstring(
        '<app><title>Living search</title>'
        '<sec><title>26 to 31 March 2020</title>'
        '<p>MEDLINE: fake or sham</p><p>Embase: fake2 or sham2</p></sec></app>'
    )
    strategies = _strategies_from_container(container)
    assert [(s.database, s.lines) for s in strategies] == [
        ("unknown", ["MEDLINE: fake or sham", "Embase: fake2 or sham2"])
    ]


def test_child_sec_paragraph_u2028_lines():
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    container = ET.fromstring(
        '<app><title>Search strategies</title>'
        '<sec><title>CENTRAL (The Cochrane Library)</title>'
        '<p>#1 hip\u2028#2 arthroplasty\u2028#3 #1 AND #2</p></sec></app>'
    )
    strategies = _strategies_from_container(container)
    assert [(s.database, s.lines) for s in strategies] == [
        ("CENTRAL (The Cochrane Library)", ["#1 hip", "#2 arthroplasty", "#3 #1 AND #2"])
    ]


def test_child_sec_paragraph_break_lines():
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    container = ET.fromstring(
        '<app><title>Search strategies</title>'
        '<sec><title>CENTRAL (The Cochrane Library)</title>'
        '<p>#1 hip<break/>#2 arthroplasty<break/>#3 #1 AND #2</p></sec></app>'
    )
    strategies = _strategies_from_container(container)
    assert [(s.database, s.lines) for s in strategies] == [
        ("CENTRAL (The Cochrane Library)", ["#1 hip", "#2 arthroplasty", "#3 #1 AND #2"])
    ]


def test_child_sec_paragraph_lines_for_two_databases():
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    container = ET.fromstring(
        '<app><title>Search strategies</title>'
        '<sec><title>CENTRAL (The Cochrane Library)</title>'
        '<p>#1 hip\u2028#2 arthroplasty\u2028#3 #1 AND #2</p></sec>'
        '<sec><title>MEDLINE (Ovid)</title>'
        '<p>1. Hip/<break/>2. Arthroplasty/<break/>3. 1 and 2</p></sec></app>'
    )
    strategies = _strategies_from_container(container)
    assert [(s.database, s.lines) for s in strategies] == [
        ("CENTRAL (The Cochrane Library)", ["#1 hip", "#2 arthroplasty", "#3 #1 AND #2"]),
        ("MEDLINE (Ovid)", ["1. Hip/", "2. Arthroplasty/", "3. 1 and 2"]),
    ]


def test_child_sec_paragraph_ordinary_lines_unchanged():
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    container = ET.fromstring(
        '<app><title>Search strategies</title>'
        '<sec><title>MEDLINE (Ovid)</title>'
        '<p>1. Hip/</p><p>2. Arthroplasty/</p><p>3. 1 and 2</p></sec></app>'
    )
    strategies = _strategies_from_container(container)
    assert [(s.database, s.lines) for s in strategies] == [
        ("MEDLINE (Ovid)", ["1. Hip/", "2. Arthroplasty/", "3. 1 and 2"])
    ]


@pytest.mark.parametrize("candidate", [
    "Refined by: [excluding] WEB OF SCIENCE CATEGORIES: ( PLANT SCIENCES )",
    "Date range: from inception to 1st November 2019",
    "Date: 26 May 2016",
    "Issue 3 of 12, March 2024",
    "Issue 1, 2024",
    "26 to 31 March 2020",
    "1 January 2020 to 25 March 2020",
    "September 17 2016 15:06",
    "27 April 2016: 2884 records",
    "9 October 2019: 1 record",
    "Total: 4235 records",
])
def test_table_heading_candidate_rejects_run_metadata(candidate):
    test_flat_table_uses_preceding_heading(f"<p>{candidate}</p>", "Search strategies", True)


@pytest.mark.parametrize("text,expected", [
    ("Total: 4235 records", True),
    ("27 April 2016: 2884 records", True),
    ("6 December 2016: 336 records", True),
    ("12 January 2018: 374 records", True),
    ("9 October 2019: 93", True),
    ("TOTAL: 4,235 RECORDS", True),
    ("Cochrane Central Register of Controlled Trials", False),
    ("Appendix 1. MEDLINE search strategy", False),
    ("Embase.com (Elsevier) from inception to 17 April 2019", False),
    ("Total search results", False),
])
def test_is_run_metadata_heading_hit_count_log(text, expected):
    """A per-date run-log line or a "Total: N records" summary line must
    never become a strategy's database name -- once the log lines
    themselves are dropped as metadata line-by-line
    (tasks.task1_normalize.is_strategy_metadata_line), the total line that
    used to follow them would otherwise be the only text left standing to
    steal the heading slot from the real section title (real corpus case,
    PMC7141932)."""
    from cochrane_bench.text_utils import is_run_metadata_heading

    assert is_run_metadata_heading(text) is expected


@pytest.mark.parametrize("candidate", [
    "Indexes=SCI‐EXPANDED, SSCI, CPCI‐S Timespan=1980‐2016",
    "Databases=SCI‐EXPANDED Timespan=1980‐2020",
])
def test_table_heading_candidate_keeps_wos_settings_line(candidate):
    """A WoS run-settings line is NOT one of is_run_metadata_heading's
    context-free members -- the table-heading-above-a-table check has no
    notion of "the strategy in progress", so it reads this text like any
    other non-query heading candidate. Real corpus case this guards:
    PMC8642787/PMC9536247's "Indexes=CAB Abstracts Timespan=All years" sits
    directly above a <table-wrap> of WoS query lines with no other heading
    in between -- rejecting it here would fall back to the container's own
    title ("Appendix 1. Detailed search strategies"), losing the real
    per-database name entirely."""
    test_flat_table_uses_preceding_heading(f"<p>{candidate}</p>", candidate, True)


@pytest.mark.parametrize("heading", [
    "The Cochrane Library (Wiley) 2018, Issue 10",
    "Cochrane Library, Issue 1, 2024",
    "CINAHL, EbscoHost <1980 to present> (searched 6 August 2019).",
    "Embase.com (Elsevier) from inception to 17 April 2019",
    "PubMed 24 May 2018 ‐ 9 March 2020 (searched 9 March 2020)",
])
def test_real_database_name_with_date_qualifier_kept_as_heading(heading):
    """Negative: a genuine database name that merely CONTAINS a date/issue
    qualifier must be kept verbatim -- the run-metadata predicate rejects
    only text that is ENTIRELY metadata, never a real name with a date tail."""
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    escaped = heading.replace("<", "&lt;").replace(">", "&gt;")
    strategies = _strategies_from_container(ET.fromstring(
        f'<app><p>{escaped}</p><p>1 asthma</p></app>'
    ))
    assert [(s.database, s.lines) for s in strategies] == [(heading, ["1 asthma"])]


@pytest.mark.parametrize("label", [
    "Searched: 1946 to 25 June 2021",
    "Number of results: 131",
    "Original search executed: 1st April 2019, records retrieved = 64037",
    "Updated search executed: 23rd August 2020, records retrieved = 15296",
    "Updated search executed (in EBSCOhost): 23rd August 2020, records retrieved = 9378",
    "Date limit 2015 to date",
    "Methodological filters: none",
    "Limits: no limits were used",
])
def test_run_labels_preserve_database_heading(label):
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container
    from cochrane_bench.text_utils import is_run_metadata_heading

    assert is_run_metadata_heading(label)
    assert not is_run_metadata_heading(f"MEDLINE ({label})")
    strategies = _strategies_from_container(ET.fromstring(
        f"<app><p>MEDLINE (Ovid)</p><p>{label}</p><p>1 asthma/</p></app>"
    ))
    assert [(s.database, s.lines) for s in strategies] == [("MEDLINE (Ovid)", ["1 asthma/"])]


@pytest.mark.parametrize("label", ["Strategy:", "Searches", "# Searches", "Most recent queries"])
def test_bare_search_labels_do_not_replace_database(label):
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container
    from cochrane_bench.text_utils import is_search_noise_line

    assert is_search_noise_line(label)
    assert not is_search_noise_line(f"MEDLINE {label}")
    strategies = _strategies_from_container(ET.fromstring(
        f"<app><p>MEDLINE</p><p>{label}</p><p>1 asthma/</p></app>"
    ))
    assert [(s.database, s.lines) for s in strategies] == [("MEDLINE", ["1 asthma/"])]


@pytest.mark.parametrize("label", ["# Searches", "Most recent queries"])
def test_generic_table_labels_use_database_heading(label):
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    strategies = _strategies_from_container(ET.fromstring(
        f"<app><p>MEDLINE</p><table><tr><th>{label}</th></tr>"
        "<tr><td>1 asthma/</td></tr></table></app>"
    ))
    assert [(s.database, s.lines) for s in strategies] == [("MEDLINE", ["1 asthma/"])]


@pytest.mark.parametrize("notes", [
    "<p>Search date: 24 February 2022</p>",
    "<p>Strategy:</p>",
    "<p>Limits: no limits were used</p><p>Methodological filters: none</p>",
])
def test_table_heading_looks_past_run_notes(notes):
    test_flat_table_uses_preceding_heading(f"<p>MEDLINE</p>{notes}", "MEDLINE", True)


@pytest.mark.parametrize("barrier", [
    "<p>1 asthma/</p>",
    "<p><table-wrap><table><tr><td>1 asthma/</td></tr></table></table-wrap></p>",
    "<sec><title>Other content</title></sec>",
    "<p>This explanatory sentence is not a database heading. It must stop the walk.</p>",
])
def test_table_heading_does_not_cross_content(barrier):
    from cochrane_bench.data_io.cochrane_xml import _strategies_from_container

    strategies = _strategies_from_container(ET.fromstring(
        f"<app><title>Search strategies</title><p>MEDLINE</p>{barrier}"
        "<p>Search date: 24 February 2022</p><p><table-wrap><table>"
        "<tr><th>Searches</th></tr><tr><td>1 wheeze/</td></tr>"
        "</table></table-wrap></p></app>"
    ))
    target = next(s for s in strategies if s.lines == ["1 wheeze/"])
    assert target.database == "Search strategies"


@pytest.mark.parametrize("heading,field", [
    ("Index tests", "index_tests"),
    ("Target conditions", "target_conditions"),
    ("Reference standards", "reference_standards"),
    ("Topic of interest", "phenomena_of_interest"),
    ("Topics of interest", "phenomena_of_interest"),
    ("Phenomena of interest", "phenomena_of_interest"),
    ("Phenomenon of interest", "phenomena_of_interest"),
    ("Types of phenomena of interest", "phenomena_of_interest"),
    ("Setting", "settings"),
    ("Settings", "settings"),
    ("Types of settings", "settings"),
    ("Setting and care provider", "settings"),
])
def test_design_criteria_routing_append_and_empty(heading, field):
    from xml.etree import ElementTree as ET
    from cochrane_bench.data_io.cochrane_xml import _apply_eligibility_sub
    from cochrane_bench.schemas import EligibilityCriteria

    crit = EligibilityCriteria(types_of_studies="RCTs")
    for text in ("First prose.", "Second prose.", ""):
        sub = ET.fromstring(f"<sec><title>{heading}</title><p>{text}</p></sec>")
        _apply_eligibility_sub(crit, sub)
    assert getattr(crit, field) == "First prose.\nSecond prose."
    assert crit.types_of_studies == "RCTs"
    assert crit.other_criteria == ""


@pytest.mark.parametrize("field,heading", [
    ("index_tests", "Index tests"),
    ("target_conditions", "Target conditions"),
    ("reference_standards", "Reference standards"),
    ("phenomena_of_interest", "Topic of interest"),
    ("settings", "Settings"),
])
def test_design_criteria_fallback_and_serialization(field, heading):
    import json
    from xml.etree import ElementTree as ET
    from cochrane_bench.data_io.cochrane_xml import _parse_eligibility
    from cochrane_bench.schemas import EligibilityCriteria

    body = ET.fromstring(
        "<body><sec><title>Selection criteria</title>"
        f"<sec><title>{heading}</title><p>Criteria prose.</p></sec></sec></body>"
    )
    crit = _parse_eligibility(body, [])
    assert crit.inclusion_criteria_text == "Criteria prose."
    assert getattr(crit, field) == ""
    assert crit.other_criteria == ""
    empty = EligibilityCriteria()
    for dumped in (empty.model_dump(), empty.model_dump(mode="json"),
                   json.loads(empty.model_dump_json())):
        assert field not in dumped
    assert empty.is_empty()
    populated = EligibilityCriteria(**{field: "Criteria prose."})
    assert not populated.is_empty()
    assert populated.model_dump()[field] == "Criteria prose."
    assert EligibilityCriteria.model_validate_json(populated.model_dump_json()) == populated
