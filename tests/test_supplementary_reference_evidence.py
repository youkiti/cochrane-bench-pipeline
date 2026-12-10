import hashlib
import logging

import pytest
from typer.testing import CliRunner

from cochrane_bench.cli.main import app
from cochrane_bench.data_io.supplementary_reference_evidence import build_supplementary_reference_evidence
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    CharacteristicsRow, CorpusManifestEntry, PackageStudyEvidence,
    ReferenceResolution, ReviewDocument, StudyReference, Task2Evidence,
)
from cochrane_bench.tasks.search_screen import build_task2_gold, match_excluded_reasons


CITATION = b'''<li class="ref"><span publication-type="journal">
<span person-group-type="author"><span><span>Ali</span> <span>RH</span></span>,
<span>Plain AB</span>, et al</span>. <span>A diagnostic study</span>.
<span>Journal</span> <span>2017</span>;<span>7</span>(<span>2</span>):<span>42-9</span>.
[DOI: <a href="https://doi.org/10.1234/ABC">10.1234/ABC</a>]</span></li>'''
INCLUDED = b'<h2 id="references">References to studies</h2><div><h3>Ali 2017 {published data only}</h3><ul>' + CITATION + CITATION.replace(b'(<span>2</span>)', b'') + b'</ul></div>'
EXCLUDED = b'''<table><tr><th>Study</th><th>Reason for exclusion</th></tr>
<tr><td>Baker  2018</td><td>Adult population</td></tr></table>
<h2 id="references">References to studies</h2><div><h3>Baker 2018 {published data only}</h3><ul>''' + CITATION + b'</ul></div>'


def review():
    return ReviewDocument(
        pmcid="PMC12548016", tier="cc-by-nc",
        included_studies=[StudyReference(study_id="Ali 2017")],
        characteristics_included=[CharacteristicsRow(study_id="Ali 2017")],
        characteristics_excluded=[CharacteristicsRow(
            study_id="Baker 2018", raw_fields={"reason for exclusion": "Adult population"}
        )],
    )


def build(doc):
    return build_supplementary_reference_evidence(doc.pmcid, doc.tier, INCLUDED, EXCLUDED, doc)


def test_parser_and_reason_join():
    evidence = build(review())
    assert evidence.source == "supplementary_references"
    assert evidence.package_sha256 == hashlib.sha256(INCLUDED + EXCLUDED).hexdigest()
    inc, exc = evidence.studies
    assert inc.study_id == "Ali 2017"
    ref, no_issue = inc.references
    assert ref.authors == ["Ali RH", "Plain AB"]
    assert (ref.title, ref.source, ref.pub_year, ref.volume, ref.issue, ref.pages) == (
        "A diagnostic study", "Journal", 2017, "7", "2", "42-9"
    )
    assert no_issue.issue == "" and no_issue.pages == "42-9"
    assert ref.reference_type == "JOURNAL_ARTICLE"
    assert ref.doi == "10.1234/abc"
    assert "et al" in ref.raw_citation and "\n" not in ref.raw_citation
    assert exc.kind == "excluded" and exc.exclusion_reason == "Adult population"
    assert evidence.unmatched_package_study_names == []
    assert evidence.unmatched_characteristics_study_ids == []


def test_unmatched_studies_retained():
    doc = review()
    doc.characteristics_included = [CharacteristicsRow(study_id="Missing 2020")]
    evidence = build(doc)
    assert len(evidence.studies) == 2
    assert evidence.unmatched_package_study_names == ["Ali 2017"]
    assert evidence.unmatched_characteristics_study_ids == ["Missing 2020"]


def test_reason_fallback_and_nonempty_ref_list():
    doc = review()
    doc.characteristics_excluded.append(CharacteristicsRow(study_id="No reason"))
    assert match_excluded_reasons([], doc.characteristics_excluded) == []
    reasons = match_excluded_reasons(
        [], doc.characteristics_excluded, allow_characteristics_fallback=True
    )
    assert len(reasons) == 1
    assert reasons[0].study_id == "Baker 2018" and reasons[0].ref_id == ""
    assert reasons[0].pmids == []
    assert match_excluded_reasons([StudyReference(study_id="Unmatched")], doc.characteristics_excluded) == []


@pytest.mark.parametrize("source,prefix", [("supplementary_references", "supp"), ("data_package", "package")])
def test_merge_without_duplicate_reasons(source, prefix):
    doc = review()
    evidence = build(doc).model_copy(update={"source": source})
    resolutions = [ReferenceResolution(
        pmcid=doc.pmcid, tier=doc.tier, study_id="Baker 2018", kind="excluded",
        reference_index=0, cache_key="test", status="resolved", resolved_pmid="12345", method="title_year",
    )]
    gold = build_task2_gold(doc, evidence, resolutions)
    assert len(gold.excluded_reasons) == 1
    assert gold.excluded_reasons[0].pmids == ["12345"]
    assert gold.pmid_provenance == {"12345": f"{prefix}_title_year"}
    assert gold.needs_review
    if source == "supplementary_references":
        doc.pmcid = "PMC_OTHER"
        resolutions[0].pmcid = doc.pmcid
        evidence.pmcid = doc.pmcid
        assert build_task2_gold(doc, evidence, resolutions).excluded_pmids == []


def test_data_package_preserves_reason_text_order_and_study_labels():
    doc = review()
    doc.pmcid = "PMC11706636"
    doc.tier = "cc-by"
    doc.characteristics_excluded = [
        CharacteristicsRow(study_id="Brennan 2002", raw_fields={
            "reason for exclusion": "Wrong population"
        }),
        CharacteristicsRow(study_id="[Anonymous] 2019", raw_fields={
            "reason for exclusion": "Wrong design"
        }),
        CharacteristicsRow(study_id="Characteristics only", raw_fields={
            "reason for exclusion": "No package row"
        }),
    ]
    evidence = Task2Evidence(pmcid=doc.pmcid, tier=doc.tier, source="data_package", studies=[
        PackageStudyEvidence(study_id="Anonymous 2019", kind="excluded",
                             exclusion_reason="<p>Wrong  design</p>"),
        PackageStudyEvidence(study_id="Brennan  2002", kind="excluded",
                             exclusion_reason="Wrong  population"),
    ])
    assert doc.excluded_studies == []
    gold = build_task2_gold(doc, evidence)
    assert [row.model_dump() for row in gold.excluded_reasons] == [
        {"ref_id": "", "study_id": "Anonymous 2019", "pmids": [],
         "reason": "<p>Wrong  design</p>"},
        {"ref_id": "", "study_id": "Brennan  2002", "pmids": [],
         "reason": "Wrong  population"},
    ]


@pytest.mark.parametrize("existing", [None, "empty_package", "package", "jats_references", "supplementary_references", "none"])
def test_cli_overwrite_rule(tmp_path, monkeypatch, caplog, existing):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    paths = tier_paths("cc-by-nc", root=tmp_path)
    doc = review()
    paths["manifest"].parent.mkdir(parents=True, exist_ok=True)
    paths["manifest"].write_text(CorpusManifestEntry(pmcid=doc.pmcid, tier=doc.tier).model_dump_json() + "\n", encoding="utf-8")
    paths["parsed"].mkdir(parents=True)
    (paths["parsed"] / f"{doc.pmcid}.json").write_text(doc.model_dump_json(), encoding="utf-8")
    supp = paths["pmc_supplementary"] / doc.pmcid
    supp.mkdir(parents=True)
    (supp / "X-characteristicsOfIncludedStudies.html").write_bytes(INCLUDED)
    (supp / "X-characteristicsOfExcludedStudies.html").write_bytes(EXCLUDED)
    # A cached zip must not let the package branch overwrite protected evidence.
    (supp / "X-dataPackage.zip").write_bytes(b"unused")
    out = paths["task2_evidence"] / f"{doc.pmcid}.json"
    before = None
    if existing:
        source = "data_package" if existing in ("empty_package", "package") else existing
        studies = [PackageStudyEvidence(study_id="Keep", kind="included")] if existing == "package" else []
        old = Task2Evidence(pmcid=doc.pmcid, tier=doc.tier, source=source, studies=studies)
        out.parent.mkdir(parents=True)
        out.write_text(old.model_dump_json(), encoding="utf-8")
        before = out.read_bytes()
    with caplog.at_level(logging.INFO):
        result = CliRunner().invoke(app, ["build-task2-evidence", "--tier", "cc-by-nc"])
    assert result.exit_code == 0, result.output
    if existing in (None, "empty_package"):
        assert Task2Evidence.model_validate_json(out.read_text(encoding="utf-8")).source == "supplementary_references"
        if existing:
            assert "replaced empty data_package" in caplog.text
    else:
        assert out.read_bytes() == before


def test_nested_encoded_doi_and_short_preprint():
    citation = CITATION.replace(b'https://doi.org/10.1234/ABC', b'https://doi.org/https://doi.org/10.1093%2Fcid%2Fciaa1052')
    citation = citation.replace(b'publication-type="journal"', b'publication-type="other"')
    citation = citation.replace(b';<span>7</span>(<span>2</span>):', b'')
    content = b'<h2 id="references">References to studies</h2><div><h3>Ali 2017</h3><ul>' + citation + b'</ul></div>'
    evidence = build_supplementary_reference_evidence("PMC12548016", "cc-by-nc", content, EXCLUDED, review())
    ref = evidence.studies[0].references[0]
    assert ref.doi == "10.1093/cid/ciaa1052"
    assert (ref.reference_type, ref.volume, ref.issue, ref.pages) == ("OTHER", "", "", "42-9")


@pytest.mark.parametrize("fixture_name,pmcid,count", [
    ("_WIDE_EXCLUDED_TABLE_XML", "PMC7800001", 2),
    ("_WIDE_EXCLUDED_TABLE_BIBR_XML", "PMC4916932", 2),
    ("_WIDE_EXCLUDED_TABLE_NO_XREF_XML", "PMC4981642", 2),
    ("_MERGED_VERTICAL_AND_WIDE_EXCLUDED_XML", "PMC7800002", 3),
])
def test_old_format_excluded_table_gold(fixture_name, pmcid, count):
    from tests import test_cochrane_xml
    from cochrane_bench.data_io.cochrane_xml import parse_review_xml

    doc = parse_review_xml(getattr(test_cochrane_xml, fixture_name), pmcid)
    gold = build_task2_gold(doc)
    assert not doc.excluded_studies
    assert len(gold.excluded_reasons) == len(doc.characteristics_excluded) == count
