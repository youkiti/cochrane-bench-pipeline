"""Unit tests for baseline/inputs.py: the two pure XML-tree transforms
(strip_ref_list / strip_characteristics_tables), the truncation policy, and
the three per-task input builders. Fully offline -- uses
tests/fixtures/review_sample.xml (see conftest.py's review_xml fixture)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from cochrane_bench.baseline.inputs import (
    Task1Input,
    Task2Input,
    Task3Input,
    _format_eligibility,
    _read_supplementary_search_text,
    _truncate_head,
    build_task1_input,
    build_task2_input,
    build_task3_input,
    strip_characteristics_tables,
    strip_ref_list,
)
from cochrane_bench.data_io.pmc_client import iter_local
from cochrane_bench.schemas import EligibilityCriteria, ScreeningRecord


def _root(xml_text: str) -> ET.Element:
    return ET.fromstring(xml_text)


# ---------------------------------------------------------------------------
# strip_ref_list
# ---------------------------------------------------------------------------
def test_strip_ref_list_removes_every_ref_list_element(review_xml):
    root = _root(review_xml)
    assert sum(1 for _ in iter_local(root, "ref-list")) > 0  # sanity: fixture has some

    stripped = strip_ref_list(root)
    assert sum(1 for _ in iter_local(stripped, "ref-list")) == 0


def test_strip_ref_list_removes_nested_per_study_ref_lists_too(review_xml):
    """The fixture nests per-study <ref-list id="s1"/"s2"/"s3"> INSIDE the
    categorized <ref-list id="bbs1"/"bbs2"> -- removing the outer instance
    must not leave the inner ones' citation text behind."""
    root = _root(review_xml)
    stripped = strip_ref_list(root)
    text = "".join(stripped.itertext())
    assert "Deligiannidis KM, et al. Effect of zuranolone" not in text
    assert "Kanes S, et al. Brexanolone trial" not in text
    assert "Meltzer-Brody S, et al. Observational cohort" not in text
    assert "Some background reference" not in text  # the flat bbs3 ref-list


def test_strip_ref_list_keeps_everything_else(review_xml):
    root = _root(review_xml)
    stripped = strip_ref_list(root)
    text = "".join(stripped.itertext())
    # Eligibility / search-strategy / Characteristics content all untouched.
    assert "Randomised controlled trials" in text
    assert "Brexanolone or Zulresso" in text
    assert "Characteristics of included studies" in text


def test_strip_ref_list_is_pure(review_xml):
    root = _root(review_xml)
    before = sum(1 for _ in iter_local(root, "ref-list"))
    strip_ref_list(root)
    after = sum(1 for _ in iter_local(root, "ref-list"))
    assert before == after > 0


# ---------------------------------------------------------------------------
# strip_characteristics_tables
# ---------------------------------------------------------------------------
def test_strip_characteristics_tables_removes_included_and_excluded_sections(review_xml):
    root = _root(review_xml)
    stripped = strip_characteristics_tables(root)
    text = "".join(stripped.itertext())
    assert "Characteristics of included studies" not in text
    assert "Characteristics of excluded studies" not in text
    # The table CELL content (the actual extracted-data answer) must be gone too.
    assert "HAM-D at 30 days" not in text
    assert "Funded by manufacturer" not in text
    assert "Not an RCT" not in text


def test_strip_characteristics_tables_keeps_ref_list_and_search_strategy(review_xml):
    root = _root(review_xml)
    stripped = strip_characteristics_tables(root)
    text = "".join(stripped.itertext())
    assert "Deligiannidis KM, et al. Effect of zuranolone" in text
    assert "Brexanolone or Zulresso" in text
    assert "Randomised controlled trials" in text


def test_strip_characteristics_tables_is_pure(review_xml):
    root = _root(review_xml)
    before = "".join(root.itertext())
    strip_characteristics_tables(root)
    after = "".join(root.itertext())
    assert before == after
    assert "Characteristics of included studies" in before


# ---------------------------------------------------------------------------
# _truncate_head
# ---------------------------------------------------------------------------
def test_truncate_head_no_truncation_when_short():
    text, truncated = _truncate_head("hello world", max_chars=100)
    assert text == "hello world"
    assert truncated is False


def test_truncate_head_truncates_and_flags():
    text, truncated = _truncate_head("abcdefghij", max_chars=4)
    assert text == "abcd"
    assert truncated is True


def test_truncate_head_exact_boundary_not_flagged():
    text, truncated = _truncate_head("abcd", max_chars=4)
    assert text == "abcd"
    assert truncated is False


# ---------------------------------------------------------------------------
# build_task1_input / build_task3_input
# ---------------------------------------------------------------------------
def test_build_task1_input_has_eligibility_and_search_but_no_bibliography(review_xml):
    root = _root(review_xml)
    result = build_task1_input(root, "PMC12994130", "cc-by")
    assert isinstance(result, Task1Input)
    assert result.pmcid == "PMC12994130"
    assert result.tier == "cc-by"
    assert result.truncated is False
    assert "Randomised controlled trials" in result.text
    assert "Brexanolone or Zulresso" in result.text
    assert "Deligiannidis KM, et al. Effect of zuranolone" not in result.text


def test_build_task1_input_truncates_when_over_limit(review_xml):
    root = _root(review_xml)
    result = build_task1_input(root, "PMC12994130", "cc-by", max_chars=50)
    assert result.truncated is True
    assert len(result.text) == 50
    assert result.source_char_count > 50


def test_build_task3_input_has_ref_list_but_no_characteristics_cells(review_xml):
    root = _root(review_xml)
    result = build_task3_input(root, "PMC12994130", "cc-by")
    assert isinstance(result, Task3Input)
    assert "Deligiannidis KM, et al. Effect of zuranolone" in result.text
    assert "Kanes S, et al. Brexanolone trial" in result.text
    assert "HAM-D at 30 days" not in result.text
    assert "Funded by manufacturer" not in result.text
    assert result.truncated is False


def test_build_task3_input_truncates_when_over_limit(review_xml):
    root = _root(review_xml)
    result = build_task3_input(root, "PMC12994130", "cc-by", max_chars=30)
    assert result.truncated is True
    assert len(result.text) == 30


def test_build_task1_input_used_supplementary_defaults_to_false(review_xml):
    """No ``supplementary_dir`` passed at all -- existing callers/tests
    unaffected by the new field."""
    root = _root(review_xml)
    result = build_task1_input(root, "PMC12994130", "cc-by")
    assert result.used_supplementary is False


# ---------------------------------------------------------------------------
# build_task1_input(supplementary_dir=...) -- Supplementary Material search-
# strategy text (owner decision 2026-09-09).
# ---------------------------------------------------------------------------
# Trimmed 2024+-template search-strategy Supplementary Material export, same
# shape as data_io/cochrane_supplementary_html.py's own test fixture -- one
# line carries a distinctive marker so a test can prove it reached the input
# text without needing to re-derive the module's own HTML-parsing rules.
_SUPPLEMENTARY_SEARCH_HTML = """
<html><body>
  <h1>Search strategies</h1>
  <p><b>MEDLINE (Ovid)</b></p>
  <p>1. SUPPLEMENTARY-SEARCH-MARKER-XYZ.mp.</p>
  <p>2. 1</p>
</body></html>
"""

_SUPPLEMENTARY_CHARACTERISTICS_HTML = """
<html><body>
  <h1>Characteristics of included studies</h1>
  <div><table>
    <caption>Foo 2020</caption>
    <tr><td>Methods</td><td>RCT</td></tr>
  </table></div>
</body></html>
"""


def test_read_supplementary_search_text_extracts_plain_text(tmp_path: Path):
    supp_dir = tmp_path / "PMC1"
    supp_dir.mkdir()
    (supp_dir / "CD000001-SUP-01-searchStrategy.html").write_text(
        _SUPPLEMENTARY_SEARCH_HTML, encoding="utf-8"
    )
    text = _read_supplementary_search_text(supp_dir)
    assert text is not None
    assert "SUPPLEMENTARY-SEARCH-MARKER-XYZ" in text
    # Plain text, not a structured SearchStrategy -- no such object exists
    # on this return value at all, it is a bare str.
    assert isinstance(text, str)


def test_read_supplementary_search_text_missing_dir_returns_none(tmp_path: Path):
    assert _read_supplementary_search_text(tmp_path / "does-not-exist") is None
    assert _read_supplementary_search_text(None) is None


def test_read_supplementary_search_text_no_search_file_returns_none(tmp_path: Path):
    """A review with a Supplementary Material directory that holds OTHER
    exports (Characteristics tables) but no search-strategy file -- must not
    be treated as having supplementary search content."""
    supp_dir = tmp_path / "PMC2"
    supp_dir.mkdir()
    (supp_dir / "CD000002-SUP-02-characteristicsOfIncludedStudies.html").write_text(
        _SUPPLEMENTARY_CHARACTERISTICS_HTML, encoding="utf-8"
    )
    assert _read_supplementary_search_text(supp_dir) is None


def test_build_task1_input_appends_supplementary_search_text(review_xml, tmp_path: Path):
    supp_dir = tmp_path / "PMC12994130"
    supp_dir.mkdir()
    (supp_dir / "CD000001-SUP-01-searchStrategy.html").write_text(
        _SUPPLEMENTARY_SEARCH_HTML, encoding="utf-8"
    )
    root = _root(review_xml)
    result = build_task1_input(root, "PMC12994130", "cc-by", supplementary_dir=supp_dir)
    assert result.used_supplementary is True
    assert "SUPPLEMENTARY-SEARCH-MARKER-XYZ" in result.text
    # A heading separates the XML-derived and supplementary-derived halves.
    assert "SUPPLEMENTARY MATERIAL" in result.text
    # The XML-derived content (eligibility text) is still there too --
    # additive, not a replacement.
    assert "Randomised controlled trials" in result.text


def test_build_task1_input_no_supplementary_file_is_noop(review_xml, tmp_path: Path):
    """A review whose Supplementary Material directory exists (e.g. the
    per-PMCID dir was created during fetch) but never got a search-strategy
    export -- behaves exactly like passing no directory at all (real corpus:
    most cc-by pmc_supplementary/{pmcid} dirs are empty placeholders)."""
    supp_dir = tmp_path / "PMC12994130"
    supp_dir.mkdir()
    root = _root(review_xml)
    with_dir = build_task1_input(root, "PMC12994130", "cc-by", supplementary_dir=supp_dir)
    without_dir = build_task1_input(root, "PMC12994130", "cc-by")
    assert with_dir.used_supplementary is False
    assert with_dir.text == without_dir.text


def test_build_task1_input_missing_supplementary_dir_is_noop(review_xml, tmp_path: Path):
    root = _root(review_xml)
    result = build_task1_input(
        root, "PMC12994130", "cc-by", supplementary_dir=tmp_path / "does-not-exist"
    )
    assert result.used_supplementary is False


def test_build_task3_input_has_no_supplementary_dir_parameter(review_xml, tmp_path: Path):
    """Task 3 deliberately does not accept a supplementary_dir argument at
    all -- its own Supplementary Material export carries the Characteristics
    tables that ARE Task 3's gold (see build_task3_input's docstring)."""
    root = _root(review_xml)
    supp_dir = tmp_path / "PMC12994130"
    supp_dir.mkdir()
    try:
        build_task3_input(root, "PMC12994130", "cc-by", supplementary_dir=supp_dir)  # type: ignore[call-arg]
    except TypeError:
        pass
    else:
        raise AssertionError("build_task3_input unexpectedly accepted supplementary_dir")


# ---------------------------------------------------------------------------
# <front><article-meta><abstract> is included; the rest of <front> is not.
# ---------------------------------------------------------------------------
_XML_WITH_ABSTRACT = """<?xml version="1.0" encoding="UTF-8"?>
<article article-type="research-article">
  <front>
    <journal-meta>
      <journal-title>Cochrane Database of Systematic Reviews</journal-title>
    </journal-meta>
    <article-meta>
      <article-id pub-id-type="pmcid">PMC9999999</article-id>
      <title-group>
        <article-title>A review with a structured abstract</article-title>
      </title-group>
      <contrib-group>
        <contrib contrib-type="author">
          <name><surname>Nakamura</surname><given-names>Yuki</given-names></name>
          <aff>Department of Non-Substantive Affiliation</aff>
        </contrib>
      </contrib-group>
      <abstract>
        <sec>
          <title>Background</title>
          <p>Structured-abstract background text.</p>
        </sec>
        <sec>
          <title>Selection criteria</title>
          <p>Only randomised trials of ABSTRACT-ELIGIBILITY-MARKER were eligible.</p>
        </sec>
        <sec>
          <title>Search methods</title>
          <p>We searched ABSTRACT-SEARCH-MARKER databases from inception.</p>
        </sec>
      </abstract>
      <abstract abstract-type="plain-language-summary">
        <title>Plain language summary</title>
        <p>ABSTRACT-PLS-MARKER in everyday language.</p>
      </abstract>
    </article-meta>
  </front>
  <body>
    <sec>
      <title>Objectives</title>
      <p>Body text unrelated to the abstract markers.</p>
    </sec>
  </body>
  <back>
    <sec>
      <title>Characteristics of included studies</title>
      <table-wrap id="tbl1">
        <table><tbody><tr><td>Some extracted data cell.</td></tr></tbody></table>
      </table-wrap>
    </sec>
    <ref-list id="bbs1">
      <title>References to studies included in this review</title>
      <ref>
        <mixed-citation>Some Author. Some trial. 2020.</mixed-citation>
      </ref>
    </ref-list>
  </back>
</article>
"""


def test_build_task1_input_includes_front_abstract_text():
    root = _root(_XML_WITH_ABSTRACT)
    result = build_task1_input(root, "PMC9999999", "cc-by")
    assert "ABSTRACT-ELIGIBILITY-MARKER" in result.text
    assert "ABSTRACT-SEARCH-MARKER" in result.text
    assert "ABSTRACT-PLS-MARKER" in result.text
    # Author/affiliation front-matter (not the abstract) stays excluded.
    assert "Nakamura" not in result.text
    assert "Non-Substantive Affiliation" not in result.text


def test_build_task3_input_includes_front_abstract_text():
    root = _root(_XML_WITH_ABSTRACT)
    result = build_task3_input(root, "PMC9999999", "cc-by")
    assert "ABSTRACT-ELIGIBILITY-MARKER" in result.text
    assert "ABSTRACT-SEARCH-MARKER" in result.text
    assert "ABSTRACT-PLS-MARKER" in result.text
    assert "Nakamura" not in result.text
    assert "Non-Substantive Affiliation" not in result.text
    # Task 3's own exclusion (Characteristics tables) still holds.
    assert "Some extracted data cell." not in result.text


# ---------------------------------------------------------------------------
# build_task2_input
# ---------------------------------------------------------------------------
def test_build_task2_input_carries_only_pmid_title_abstract_never_the_label():
    eligibility = EligibilityCriteria(
        types_of_studies="RCTs only",
        types_of_participants="Adults with postpartum depression",
    )
    record = ScreeningRecord(
        pmid="12345678",
        title="A trial of brexanolone",
        abstract="We randomised 200 participants.",
        label="excluded",
        exclusion_reason="wrong population -- must never leak into the prompt input",
    )
    result = build_task2_input(eligibility, record, "PMC1", "cc-by")
    assert isinstance(result, Task2Input)
    assert result.pmid == "12345678"
    assert result.title == "A trial of brexanolone"
    assert result.abstract == "We randomised 200 participants."
    assert "RCTs only" in result.eligibility_text
    assert "Adults with postpartum depression" in result.eligibility_text
    # No field on Task2Input can carry the gold label/reason at all.
    assert not hasattr(result, "label")
    assert not hasattr(result, "exclusion_reason")
    assert "must never leak" not in result.eligibility_text
    assert result.truncated is False


def test_build_task2_input_truncates_eligibility_when_over_limit():
    eligibility = EligibilityCriteria(types_of_studies="x" * 100)
    record = ScreeningRecord(pmid="1", title="t", abstract="a", label="included")
    result = build_task2_input(eligibility, record, "PMC1", "cc-by", max_chars=20)
    assert result.truncated is True
    assert len(result.eligibility_text) == 20


def test_format_eligibility_other_criteria_before_exclusion_notes():
    """`other_criteria` (a DTA review's Index tests/Target conditions, etc.)
    is shown to the model, and its line comes before "Exclusion notes:" --
    the exclusion caveat still reads last, as before this field existed."""
    eligibility = EligibilityCriteria(
        types_of_studies="RCTs only",
        other_criteria="Index tests: Rapid antigen test.",
        exclusion_notes="Studies without a reference standard were excluded.",
    )
    text = _format_eligibility(eligibility)
    other_idx = text.index("Other criteria:")
    exclusion_idx = text.index("Exclusion notes:")
    assert other_idx < exclusion_idx
    assert "Index tests: Rapid antigen test." in text


def test_format_design_criteria_order():
    fields = [
        ("inclusion_criteria_text", "Inclusion criteria"),
        ("index_tests", "Index tests"), ("target_conditions", "Target conditions"),
        ("reference_standards", "Reference standards"),
        ("phenomena_of_interest", "Phenomena of interest"), ("settings", "Settings"),
        ("other_criteria", "Other criteria"), ("exclusion_notes", "Exclusion notes"),
    ]
    text = _format_eligibility(EligibilityCriteria(**{
        field: f"prose {i}" for i, (field, _) in enumerate(fields)
    }))
    positions = [text.index(f"{label}:") for _, label in fields]
    assert positions == sorted(positions)
    for i in range(len(fields)):
        assert f"prose {i}" in text
