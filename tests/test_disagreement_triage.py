"""Offline triage fixtures: all artifacts are confined to tmp_path."""

import hashlib
import json
import random

import pytest
from typer.testing import CliRunner

from cochrane_bench.baseline.inputs import Task2ReviewInput
from cochrane_bench.baseline.review_batch import Task2ReviewDecision
from cochrane_bench.cli.main import app
from cochrane_bench.corrections_data import LICENSE_DIRS, corrections_root
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.eval import disagreement_triage as triage
from cochrane_bench.paths import baseline_dir, predictions_path, tier_paths
from cochrane_bench.schemas import (
    PackageReferenceEvidence, PackageStudyEvidence, Task2Evidence,
    ReferenceResolution, ReviewDocument, ScreeningDataset, ScreeningRecord, StudyReference, Task2Gold,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES

TIER = "cc-by"


SYNTHETIC_PARENTHETICALS = (
    "reported as poster", "reported only as poster", "lantern glow analysis",
    "synthetic-efficiency analysis", "paper kite analysis",
    "only synthetic %brightness was reported using LUX",
    "only reported change/end point in %glowing lanterns in synthetic vs control groups",
)


@pytest.fixture(autouse=True)
def parenthetical_corrections(request, synthetic_corrections):
    if request.node.name == "test_real_outcome_only_parentheticals":
        return
    synthetic_corrections({"outcome_only_parentheticals": {"cc-by": [
        dict(tier=TIER, pmcid="PMC1", comment="", value=list(SYNTHETIC_PARENTHETICALS)),
    ]}})


def test_real_outcome_only_parentheticals():
    root = corrections_root()
    if not all((root / directory / "outcome_only_parentheticals.json").is_file() for directory in LICENSE_DIRS):
        pytest.skip("Review correction data ships separately with the matching data records")
    assert triage.load_outcome_only_parentheticals("cc-by") == ()
    t = triage.load_outcome_only_parentheticals("cc-by-nc")
    assert len(t) == 7
    assert hashlib.sha256(json.dumps(sorted(t), ensure_ascii=False).encode()).hexdigest() == (
        "8cce4bdcb6770183549600a8b09c7fd4ccb2a46281da6a3186282e40bc32ae8b"
    )


def put_json(path, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(), encoding="utf-8")


def frozen_row(pmid="1", pmcid="PMC1", **kwargs):
    fields = dict(pmcid=pmcid, pmid=pmid, cochrane_id="CD999999", gold_label="included",
                  model_label="excluded", title=f"TITLE SENTINEL {pmid}", abstract="ABSTRACT SENTINEL",
                  reason_a="MODEL A REASON SENTINEL", reason_b="MODEL B REASON SENTINEL",
                  gold_exclusion_reason="GOLD REASON SENTINEL", objectives="OBJECTIVES SENTINEL",
                  eligibility_text="CRITERIA SENTINEL", study_references=["REFERENCE SENTINEL"])
    fields.update(kwargs)
    return triage.TriageRow(**fields)


def answer(pmid="1", category="M", **kwargs):
    fields = dict(pmid=pmid, category=category, confidence="high", evidence_source="title",
                  evidence_quote=f"TITLE SENTINEL {pmid}", note="NOTE SENTINEL")
    fields.update(kwargs)
    return fields


def judgment(pmid="1", category="M", verified=True, reader="a", **kwargs):
    return triage.Judgment(**answer(pmid, category, **kwargs), pmcid="PMC1", reader=reader,
                          quote_verified=verified)


@pytest.fixture
def population(tmp_path):
    paths = tier_paths(TIER, tmp_path)
    gold, predictions, search = [], [], []
    # PMC1: weak A, rate B, multi-report excluded from priority A, and no abstract.
    # PMC2: one worklist included / five gold included, so stratum C.
    for pmcid, n in (("PMC1", 4), ("PMC2", 5)):
        records = [ScreeningRecord(pmid=str(i), label="included", title=f"title {pmcid} {i}",
                                   abstract="abstract source" if i != 4 or pmcid == "PMC2" else "")
                   for i in range(1, n + 1)]
        pred = [r.model_copy(update={"label": "excluded" if pmcid == "PMC1" or r.pmid == "1" else "included"})
                for r in records]
        gold.append(ScreeningDataset(pmcid=pmcid, tier=TIER, records=records))
        predictions.append(ScreeningDataset(pmcid=pmcid, tier=TIER, records=pred))
        search.append(Task2Gold(pmcid=pmcid, tier=TIER,
                                pmid_to_study_id={"1": ["single", "also-single"], "2": ["solo"],
                                                  "3": ["solo-three", "multi"], "99": ["multi", "multi"]},
                                pmid_provenance={"1": "jats_citation_matcher"}))
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], gold)
    write_jsonl(paths["gold"] / GOLD_FILES["task2"], search)
    for system in ("a", "b"):
        write_jsonl(predictions_path(TIER, system, "task2_review", tmp_path), predictions)
        write_jsonl(baseline_dir(TIER, system, "task2_review", tmp_path) / "decisions.jsonl",
                    [Task2ReviewDecision(pmcid=d.pmcid, pmid=r.pmid, label=r.label, reason=f"reason {system}")
                     for d in predictions for r in d.records])
    put_json(paths["parsed"] / "PMC1.json", ReviewDocument(
        pmcid="PMC1", tier=TIER,
        included_studies=[StudyReference(study_id="Single", raw_citation="first citation"),
                          StudyReference(study_id="else", raw_citation="not selected"),
                          StudyReference(study_id="also-single", raw_citation="second citation")],
        excluded_studies=[StudyReference(study_id="single", raw_citation="third citation")],
    ))
    put_json(baseline_dir(TIER, "a", "task2_review", tmp_path) / "inputs" / "PMC1.json",
             Task2ReviewInput(pmcid="PMC1", tier=TIER, objectives="frozen objectives",
                              eligibility_text="frozen criteria", truncated=True, max_chars=500,
                              records=[], chunks=[]))
    resolution = ReferenceResolution(pmcid="PMC1", tier=TIER, study_id="single", kind="included",
                                     reference_index=0, cache_key="k", resolved_pmid="1", method="title_words")
    write_jsonl(paths["pmid_resolution_cache"], [
        resolution.model_copy(update={"method": "bibliographic_search"}), resolution,
        resolution.model_copy(update={"reference_index": 1, "method": "doi"}),
        resolution.model_copy(update={"reference_index": 2, "resolved_pmid": None}),
    ])
    return tmp_path


@pytest.mark.parametrize("citation_tag", ["mixed-citation", "element-citation"])
def test_freeze_all_xml_citations(population, citation_tag, monkeypatch):
    paths = tier_paths(TIER, population)
    put_json(paths["parsed"] / "PMC1.json", ReviewDocument(
        pmcid="PMC1", tier=TIER,
        included_studies=[StudyReference(study_id="Single", ref_id="study", raw_citation="old first"),
                          StudyReference(study_id="also-single", raw_citation="empty id fallback")],
        excluded_studies=[StudyReference(study_id="Single", ref_id="absent", raw_citation="missing id fallback")],
    ))
    citations = (f"<{citation_tag}>First <pub-id pub-id-type='doi'>1</pub-id></{citation_tag}>"
                 f"<{citation_tag}>Second <pub-id pub-id-type='PMID'>1</pub-id></{citation_tag}>"
                 f"<{citation_tag}>Third <pub-id pub-id-type='pmid'>99</pub-id></{citation_tag}>")
    raw = paths["raw"] / "PMC1.xml"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("<article xmlns='urn:jats'><ref-list id='study'>" + citations + citations +
                   f"<{citation_tag}> </{citation_tag}>" +
                   ("<element-citation>ignored fallback</element-citation>" if citation_tag == "mixed-citation" else "") +
                   "</ref-list></article>", encoding="utf-8")
    parsed = []
    original_parse = triage.ET.parse

    def parse(path):
        parsed.append(path)
        return original_parse(path)

    monkeypatch.setattr(triage.ET, "parse", parse)
    triage.freeze_disagreement_triage(TIER, "a", "b", population)
    rows = read_jsonl(triage.triage_dir(TIER, population) / "frozen.jsonl", triage.TriageRow)
    row = next(r for r in rows if (r.pmcid, r.pmid) == ("PMC1", "1"))
    assert row.study_references == ["First 1", "[this record] Second 1", "Third 99",
                                    "empty id fallback", "missing id fallback"]
    assert parsed.count(raw) == 1


@pytest.mark.parametrize("raw_text", [None, "<broken"])
def test_freeze_xml_fallback_warning(population, caplog, raw_text):
    raw = tier_paths(TIER, population)["raw"] / "PMC1.xml"
    if raw_text is not None:
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(raw_text, encoding="utf-8")
    triage.freeze_disagreement_triage(TIER, "a", "b", population)
    rows = read_jsonl(triage.triage_dir(TIER, population) / "frozen.jsonl", triage.TriageRow)
    row = next(r for r in rows if (r.pmcid, r.pmid) == ("PMC1", "1"))
    assert row.study_references == ["first citation", "second citation", "third citation"]
    warnings = [r for r in caplog.records if "raw XML" in r.message and str(raw) in r.message]
    assert len(warnings) == 1 and warnings[0].levelname == "WARNING"


@pytest.mark.parametrize("source", ["data_package", "jats_references", "supplementary_references", "none"])
def test_freeze_package_references(population, source):
    paths = tier_paths(TIER, population)
    put_json(paths["task2_evidence"] / "PMC1.json", Task2Evidence(
        pmcid="PMC1", tier=TIER, source=source, studies=[
            PackageStudyEvidence(study_id="Single", kind="included", references=[
                PackageReferenceEvidence(raw_citation="first citation"),
                PackageReferenceEvidence(raw_citation="package report", embedded_pubmed_raw="1"),
                PackageReferenceEvidence(raw_citation="package report", embedded_pubmed_raw="1"),
            ]),
            PackageStudyEvidence(study_id="Solo", kind="excluded", references=[
                PackageReferenceEvidence(raw_citation="absent study report", embedded_pubmed_raw="2"),
            ]),
            PackageStudyEvidence(study_id="unlinked", kind="excluded", references=[
                PackageReferenceEvidence(raw_citation="not selected"),
            ]),
        ],
    ))
    triage.freeze_disagreement_triage(TIER, "a", "b", population)
    rows = read_jsonl(triage.triage_dir(TIER, population) / "frozen.jsonl", triage.TriageRow)
    by_key = {(r.pmcid, r.pmid): r for r in rows}
    assert by_key["PMC1", "1"].study_references == ["first citation", "second citation", "third citation"] + (
        ["[this record] package report"] if source == "data_package" else [])
    assert by_key["PMC1", "2"].study_references == (
        ["[this record] absent study report"] if source == "data_package" else [])


def test_freeze_rules_and_sources(population, caplog):
    counts = triage.freeze_disagreement_triage(TIER, "a", "b", population)
    rows = read_jsonl(triage.triage_dir(TIER, population) / "frozen.jsonl", triage.TriageRow)
    by_key = {(r.pmcid, r.pmid): r for r in rows}
    assert counts["rows"] == 5
    assert counts["strata"] == {"A": 1, "B": 1, "C": 1}
    a = by_key["PMC1", "1"]
    assert a.study_report_count == 1
    assert a.study_ids == ["single", "also-single"]
    assert a.resolution_methods == ["doi", "title_words"]
    assert a.study_references == ["first citation", "second citation", "third citation"]
    assert a.objectives == "frozen objectives" and a.eligibility_text == "frozen criteria"
    assert a.reason_a == "reason a" and a.reason_b == "reason b"
    assert a.abstract == "abstract source"
    assert a.machine_flags == ["criteria_truncated", "machine_resolved_pmid", "weak_resolution_method"]
    assert a.candidate_categories == ["C", "G1"]
    multi = by_key["PMC1", "3"]
    assert multi.study_report_count == 2 and multi.priority_a_stratum is None
    assert "G2" in multi.candidate_categories
    missing = by_key["PMC1", "4"]
    assert missing.study_report_count == 0 and missing.study_ids == []
    assert missing.priority_a_stratum is None and "I" in missing.candidate_categories
    c = by_key["PMC2", "1"]
    assert c.priority_a_stratum == "C" and c.study_references == []
    assert c.objectives == c.eligibility_text == "" and not c.criteria_truncated
    assert "missing parsed review" in caplog.text and "missing frozen Task2ReviewInput" in caplog.text
    path = triage.triage_dir(TIER, population) / "frozen.jsonl"
    before = path.read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        triage.freeze_disagreement_triage(TIER, "a", "b", population)
    assert path.read_bytes() == before


@pytest.mark.parametrize("reason", [
    "Retrospectively registered trial", "Unregistered trial: author confirmed trial not registered",
    "Retrospective registration", "Author confirmed trial was not registered",
    "Unregistered trial: author confirmed trial was not prospectively registered", "Retrospectively registered",
    "Birth defect register study",
])
def test_registration_reasons(tmp_path, reason):
    paths = tier_paths(TIER, tmp_path)
    record = ScreeningRecord(pmid="1", label="excluded", exclusion_reason=reason)
    dataset = ScreeningDataset(pmcid="PMC1", tier=TIER, records=[record])
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    for system in ("a", "b"):
        write_jsonl(predictions_path(TIER, system, "task2_review", tmp_path),
                    [dataset.model_copy(update={"records": [record.model_copy(update={"label": "included"})]})])
    triage.freeze_disagreement_triage(TIER, "a", "b", tmp_path)
    row = read_jsonl(triage.triage_dir(TIER, tmp_path) / "frozen.jsonl", triage.TriageRow)[0]
    assert ("registration_reason" in row.machine_flags) == (reason != "Birth defect register study")


def test_zero_population(tmp_path, caplog):
    caplog.set_level("INFO")
    assert triage.freeze_disagreement_triage(TIER, "a", "b", tmp_path)["rows"] == 0
    assert "zero rows" in caplog.text
    assert triage.emit_triage_prompts(TIER, "reader", root=tmp_path)["written"] == 0
    assert triage.ingest_triage_responses(TIER, "reader", tmp_path)["judged"] == 0
    write_jsonl(triage.triage_dir(TIER, tmp_path) / "other" / "judgments.jsonl", [])
    result = triage.summarize_disagreement_triage(TIER, "reader", "other", root=tmp_path)
    assert result["n_rows"] == 0 and result["cohen_kappa"] is None


def test_prompt_budget_immutability_and_content(tmp_path):
    directory = triage.triage_dir(TIER, tmp_path)
    rows = [frozen_row("2"), frozen_row("1"), frozen_row("3", "PMC2")]
    write_jsonl(directory / "frozen.jsonl", rows)
    result = triage.emit_triage_prompts(TIER, "reader", max_chars=1, root=tmp_path)
    assert result == {"written": 3, "unchanged": 0, "conflicting": 0}
    prompts = directory / "reader" / "prompts"
    assert sorted(p.name for p in prompts.iterdir()) == ["PMC1__c01.txt", "PMC1__c02.txt", "PMC2.txt"]
    text = (prompts / "PMC1__c01.txt").read_text(encoding="utf-8")
    assert "Record PMID: 2" in text and "Record PMID: 1" not in text
    assert text.count("OBJECTIVES SENTINEL") == text.count("CRITERIA SENTINEL") == 1
    context = ("Gold is the review authors' final decision for this record, made after reading the full text. "
               "The two baseline models saw only the record's title and abstract plus the objectives and "
               "eligibility text shown below; they did not see the full text, the gold label, or the study "
               "references. Study references list every citation the review (and, when available, its RevMan "
               "data package) attributes to the study this PMID is linked to; the line marked [this record] "
               "is the citation that carries this record's PMID when the source marks one. "
               "Use them to judge whether the record is a report of that study (G1) "
               "and whether it is its main or a secondary report (G2).")
    assert context in text and text.index(context) < text.index("G1 — gold link error")
    for value in (rows[0].title, rows[0].abstract, rows[0].reason_a, rows[0].reason_b,
                  rows[0].study_references[0], rows[0].gold_exclusion_reason,
                  "hint that may be wrong", "Do not open, read, or search any other file"):
        assert value in text
    assert triage.emit_triage_prompts(TIER, "reader", 1, tmp_path)["unchanged"] == 3
    (prompts / "PMC1__c01.txt").write_text("changed", encoding="utf-8")
    result = triage.emit_triage_prompts(TIER, "reader", 1, tmp_path)
    assert result == {"written": 0, "unchanged": 2, "conflicting": 1}
    assert (prompts / "PMC1__c01.txt").read_text(encoding="utf-8") == "changed"
    assert triage.emit_triage_prompts(TIER, "reader", 60000, tmp_path)["conflicting"] == 3
    assert len(list(prompts.iterdir())) == 3
    chunks = triage._plan_prompts(rows[:2], 60000)
    assert len(chunks) == 1 and chunks[0].pmids == ["2", "1"]
    assert len(chunks[0].content) <= 60000


@pytest.mark.parametrize("reader", ["../escape", "a/b", "a\\b", "", ".", "..", "reader."])
def test_reader_path_validation(tmp_path, reader):
    with pytest.raises(ValueError, match="reader"):
        triage.emit_triage_prompts(TIER, reader, root=tmp_path)


@pytest.mark.parametrize("raw", ["broken JSON", "{}", '[{"pmid": "1"}]',
                                  json.dumps([answer(category="Z")]),
                                  json.dumps([answer(confidence="medium")]),
                                  json.dumps([answer(evidence_source="file")]),
                                  json.dumps([answer(note=5)]),
                                  json.dumps([answer(pmid=True)]),
                                  json.dumps([answer(pmid=1.0)]),
                                  json.dumps([answer(), answer()])])
def test_invalid_response_abstains_whole_chunk(tmp_path, raw):
    directory = triage.triage_dir(TIER, tmp_path)
    write_jsonl(directory / "frozen.jsonl", [frozen_row("1"), frozen_row("2")])
    triage.emit_triage_prompts(TIER, "a", root=tmp_path)
    responses = directory / "a" / "responses"
    responses.mkdir()
    (responses / "PMC1.txt").write_text(raw, encoding="utf-8")
    assert triage.ingest_triage_responses(TIER, "a", tmp_path) == {
        "missing": 0, "abstained": 2, "unexpected_pmid": 0, "judged": 0,
    }
    assert len(read_jsonl(directory / "a" / "abstentions.jsonl", triage.TriageAbstention)) == 1


def test_ingest_counts_quotes_and_idempotence(tmp_path):
    directory = triage.triage_dir(TIER, tmp_path)
    write_jsonl(directory / "frozen.jsonl", [frozen_row("1"), frozen_row("2"),
                                             frozen_row("3", "PMC2"), frozen_row("4", "PMC3")])
    triage.emit_triage_prompts(TIER, "a", root=tmp_path)
    responses = directory / "a" / "responses"
    responses.mkdir()
    (responses / "PMC1.json").write_text("```json\n" + json.dumps([
        answer("1", evidence_quote="invented quote"), answer("unexpected"),
    ]) + "\n```", encoding="utf-8")
    (responses / "PMC1.txt").write_text("invalid ignored txt", encoding="utf-8")
    (responses / "PMC3.txt").write_text("not a response", encoding="utf-8")
    expected = {"missing": 2, "abstained": 1, "unexpected_pmid": 1, "judged": 1}
    assert triage.ingest_triage_responses(TIER, "a", tmp_path) == expected
    path = directory / "a" / "judgments.jsonl"
    before = path.read_bytes()
    abstentions = directory / "a" / "abstentions.jsonl"
    abstentions_before = abstentions.read_bytes()
    assert not read_jsonl(path, triage.Judgment)[0].quote_verified
    assert triage.ingest_triage_responses(TIER, "a", tmp_path) == expected
    assert path.read_bytes() == before
    assert abstentions.read_bytes() == abstentions_before
    (responses / "PMC1.json").unlink()
    (responses / "PMC1.txt").write_text(json.dumps([answer("2")]), encoding="utf-8")
    triage.ingest_triage_responses(TIER, "a", tmp_path)
    assert [r.pmid for r in read_jsonl(path, triage.Judgment)] == ["2"]
    (responses / "PMC3.txt").write_text(json.dumps([answer("4")]), encoding="utf-8")
    triage.ingest_triage_responses(TIER, "a", tmp_path)
    assert abstentions.read_bytes() == b""


def test_integer_pmid_response(tmp_path):
    directory = triage.triage_dir(TIER, tmp_path)
    write_jsonl(directory / "frozen.jsonl", [frozen_row("12345")])
    triage.emit_triage_prompts(TIER, "a", root=tmp_path)
    responses = directory / "a" / "responses"
    responses.mkdir()
    (responses / "PMC1.json").write_text(json.dumps([answer(12345)]), encoding="utf-8")
    assert triage.ingest_triage_responses(TIER, "a", tmp_path)["judged"] == 1
    assert read_jsonl(directory / "a" / "judgments.jsonl", triage.Judgment)[0].pmid == "12345"


@pytest.mark.parametrize("change", ["missing", "changed", "unplanned"])
def test_ingest_requires_planned_prompts(tmp_path, change):
    directory = triage.triage_dir(TIER, tmp_path)
    write_jsonl(directory / "frozen.jsonl", [frozen_row()])
    triage.emit_triage_prompts(TIER, "a", root=tmp_path)
    path = directory / "a" / "prompts" / "PMC1.txt"
    if change == "missing":
        path.unlink()
    else:
        if change == "unplanned":
            path = path.with_name("extra.txt")
        path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        triage.ingest_triage_responses(TIER, "a", tmp_path)
    assert str(path) in str(exc.value)


def test_summary_rejects_same_reader_before_io(tmp_path, monkeypatch):
    directory = triage.triage_dir(TIER, tmp_path)
    write_jsonl(directory / "frozen.jsonl", [frozen_row()])
    write_jsonl(directory / "a" / "judgments.jsonl", [judgment()])
    before = sorted(p for p in tmp_path.rglob("*") if p.is_file())

    def unexpected_read(*args, **kwargs):
        pytest.fail("same-reader summary must not read files")

    monkeypatch.setattr(triage, "read_jsonl", unexpected_read)
    with pytest.raises(ValueError, match="different readers"):
        triage.summarize_disagreement_triage(TIER, "a", "a", root=tmp_path)
    assert sorted(p for p in tmp_path.rglob("*") if p.is_file()) == before
    assert not (directory / "final.jsonl").exists()
    assert not (directory / "owner_review.md").exists()


@pytest.mark.parametrize("missing_reader", ["a", "b"])
def test_summary_requires_reader_file(tmp_path, missing_reader):
    directory = triage.triage_dir(TIER, tmp_path)
    write_jsonl(directory / "frozen.jsonl", [frozen_row()])
    for reader in ("a", "b"):
        if reader != missing_reader:
            write_jsonl(directory / reader / "judgments.jsonl", [])
    with pytest.raises(FileNotFoundError) as exc:
        triage.summarize_disagreement_triage(TIER, "a", "b", root=tmp_path)
    assert str(directory / missing_reader / "judgments.jsonl") in str(exc.value)


@pytest.mark.parametrize("unknown", [False, True])
def test_adjudication_json_lines_and_population(tmp_path, unknown):
    directory = triage.triage_dir(TIER, tmp_path)
    write_jsonl(directory / "frozen.jsonl", [frozen_row()])
    for reader in ("a", "b"):
        write_jsonl(directory / reader / "judgments.jsonl", [])
    item = triage.Adjudication(pmcid="PMC1", pmid="unknown" if unknown else "1",
                              category="I", note="first\u2028second", adjudicated_by="owner")
    path = directory / "adjudications.jsonl"
    path.write_text("\n" + item.model_dump_json() + "\n", encoding="utf-8")
    if unknown:
        with pytest.raises(ValueError) as exc:
            triage.summarize_disagreement_triage(TIER, "a", "b", root=tmp_path)
        assert str(path) in str(exc.value) and "line 2" in str(exc.value)
        assert "not in frozen" in str(exc.value)
    else:
        result = triage.summarize_disagreement_triage(TIER, "a", "b", root=tmp_path)
        assert result["by_status"] == {"adjudicated": 1}
        assert item.note in (directory / "owner_review.md").read_text(encoding="utf-8")


def test_triage_docstrings(tmp_path):
    assert all(category in triage.__doc__ for category in triage.CATEGORIES)
    assert "2026-09-22" in triage.__doc__ and "copyright" in triage.__doc__
    for function in (triage.freeze_disagreement_triage, triage.emit_triage_prompts,
                     triage.verify_quote, triage.ingest_triage_responses,
                     triage.assign_status, triage.summarize_disagreement_triage):
        assert function.__doc__


@pytest.mark.parametrize("source,quote,expected", [
    ("abstract", "LONG-term\n follow UP", True), ("title", "long-term follow up", False),
    ("abstract", "   ", False), ("title", "TITLE sentinel 1", True),
    ("criteria", "OBJECTIVES SENTINEL CRITERIA SENTINEL", True),
    ("study_reference", "REFERENCE SENTINEL", True), ("gold_reason", "GOLD REASON SENTINEL", True),
])
def test_quote_normalization(tmp_path, source, quote, expected):
    row = frozen_row(abstract="Long–term\t follow  up")
    result = triage.verify_quote(row, triage.ReaderAnswer(**answer(evidence_source=source, evidence_quote=quote)))
    assert result is expected


@pytest.mark.parametrize("a,b,adjudication,status,category", [
    (None, None, None, "not_judged", None),
    (judgment(), None, None, "not_judged", None),
    (None, judgment(), None, "not_judged", None),
    (judgment(), judgment(category="I"), None, "readers_disagree", None),
    (judgment(verified=False), judgment(category="I"), None, "readers_disagree", None),
    (judgment(verified=False), judgment(), None, "quote_unverified", None),
    (judgment(), judgment(verified=False), None, "quote_unverified", None),
    (judgment(), judgment(), None, "agreed", "M"),
    (None, None, triage.Adjudication(pmcid="PMC1", pmid="1", category="G1", note="n", adjudicated_by="o"),
     "adjudicated", "G1"),
])
def test_total_status(tmp_path, a, b, adjudication, status, category):
    assert triage.assign_status(a, b, adjudication) == (status, category)


@pytest.mark.parametrize("reason,expected", [
    ("No relevant outcome measures", True),
    ("No relevant outcomes.", True),
    ("Outcome of interest not measured", True),
    ("The study did not measure any relevant trial outcomes", True),
    ("The outcomes of interest were not addressed.", True),
    ("Ineligible outcome (no outcome of interest was measured)", True),
    ("No relevant outcomes measured/recorded (synthetic‐efficiency analysis)", True),
    ("No relevant outcomes measured/recorded (lantern glow analysis)", True),
    ("No clinical outcome was reported (reported only as poster).", True),
    ("Outcome of interest not measured (only synthetic %brightness was reported using LUX)", True),
    ("No relevant outcomes (reported as poster)", True),
    ("No relevant outcomes (paper kite analysis)", True),
    ("No relevant outcomes (only reported change/end point in %glowing lanterns in synthetic vs control groups)", True),
    ("No relevant outcomes ( <b>REPORTED</b>\t AS\n POSTER )", True),
    ("Did not report our outcomes of interest", True),
    ("<p>No relevant outcomes</p>", True),
    ("  NO\tRELEVANT\nOUTCOMES.  ", True),
    ("Wrong outcomes", False),
    ("Ineligible outcomes", False),
    ("Outcome not eligible", False),
    ("Outcome of interest was not measured (follow‐up interval < 19 weeks)", False),
    ("No relevant outcomes (wrong population)", False),
    ("Outcome of interest not measured (not randomised)", False),
    ("Outcome of interest not measured (intervention focus on corvatide beads in lantern sessions).", False),
    ("No relevant outcomes (reported as poster; wrong population)", False),
    ("Outcome of interest not measured (also only 3 clusters and allocation by lantern colour).", False),
    ("No relevant outcomes ( ALSO wrong population)", False),
    ("No relevant outcomes: only glimmer measurements for previously included Quandry 2019‐VEL", False),
    ("Not a RCT; cross‐sectional sample; no relevant outcomes, only glimmer readings", False),
    ("No outcome of interest. No intervention of interest: no corvatide or lumetrin", False),
    ("Reports on immunogenicity only (no safety or efficacy outcomes)", False),
    ("Wrong outcomes; no falls outcomes", False),
    ("No relevant outcomes (follow-up) (another ground)", False),
    ("", False),
])
def test_outcome_not_measured_rule(reason, expected):
    row = frozen_row(gold_label="excluded", model_label="included", gold_exclusion_reason=reason)
    assert triage.outcome_not_measured_rule(row, SYNTHETIC_PARENTHETICALS) is expected


@pytest.mark.parametrize("labels", [{"gold_label": "included"}, {"model_label": "excluded"}])
def test_outcome_rule_requires_excluded_gold_and_included_model(labels):
    row = frozen_row(gold_label="excluded", model_label="included",
                     gold_exclusion_reason="No relevant outcome measures")
    assert not triage.outcome_not_measured_rule(row.model_copy(update=labels), SYNTHETIC_PARENTHETICALS)


@pytest.mark.parametrize("full,samples", [(('C',), ('I',)), (('C', 'I'), ())])
def test_summary_outcome_rule_overrides_and_preserves_reader_statistics(tmp_path, full, samples):
    directory = triage.triage_dir(TIER, tmp_path)
    rows = [frozen_row(str(i), gold_label="excluded", model_label="included") for i in range(1, 4)]
    write_jsonl(directory / "frozen.jsonl", rows)
    a = [judgment("1", "C"), judgment("2", "C"), judgment("3", "I")]
    b = [judgment("1", "C", reader="b"), judgment("2", "M", reader="b"),
         judgment("3", "I", reader="b")]
    for reader, judgments in (("a", a), ("b", b)):
        write_jsonl(directory / reader / "judgments.jsonl", judgments)
    write_jsonl(directory / "adjudications.jsonl", [
        triage.Adjudication(pmcid="PMC1", pmid="2", category="M", note="ADJ NOTE SENTINEL",
                           adjudicated_by="OWNER SENTINEL"),
    ])
    baseline = triage.summarize_disagreement_triage(TIER, "a", "b", root=tmp_path)
    baseline_final = read_jsonl(directory / "final.jsonl", triage.FinalRow)
    rows[:2] = [r.model_copy(update={"gold_exclusion_reason": "No relevant outcome measures"})
                for r in rows[:2]]
    write_jsonl(directory / "frozen.jsonl", rows)
    summary = triage.summarize_disagreement_triage(TIER, "a", "b", root=tmp_path,
                                                full_categories=full, sample_categories=samples)
    final = read_jsonl(directory / "final.jsonl", triage.FinalRow)
    for item, ja, jb in zip(final[:2], a, b):
        assert (item.status, item.final_category) == ("outcome_rule", "I")
        assert (item.reader_a_category, item.reader_b_category) == (ja.category, jb.category)
    assert final[2] == baseline_final[2]
    assert summary["outcome_rule_rows"] == 2
    assert summary["by_status"] == {"outcome_rule": 2, "agreed": 1}
    for field in ("reader_agreement_rate", "cohen_kappa", "quote_verified_rate"):
        assert summary[field] == baseline[field]
    assert summary["cohen_kappa"] == pytest.approx(0.5)
    assert summary["reader_agreement_rate"] == 2 / 3
    assert summary["quote_verified_rate"] == {"reader_a": 1, "reader_b": 1}
    owner = (directory / "owner_review.md").read_text(encoding="utf-8")
    assert "Rows fixed to I by outcome rule: 2\n" in owner.split("## ")[0]
    for pmid in ("1", "2"):
        assert f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" not in owner
    assert "https://pubmed.ncbi.nlm.nih.gov/3/" in owner
    report = (tier_paths(TIER, tmp_path)["reports"] / "disagreement_triage_a_vs_b.json").read_text(encoding="utf-8")
    assert json.loads(report) == summary
    assert "No relevant outcome measures" not in report
    assert "ADJ NOTE SENTINEL" not in report


def test_summary_owner_review_counts_and_no_prose(tmp_path):
    directory = triage.triage_dir(TIER, tmp_path)
    rows = [frozen_row(str(i), priority_a_stratum="A", machine_flags=["criteria_truncated"])
            for i in range(1, 13)]
    write_jsonl(directory / "frozen.jsonl", list(reversed(rows)))
    a = [judgment(str(i), "I" if i < 9 else "M") for i in range(1, 13)]
    b = [j.model_copy(update={"reader": "b"}) for j in a]
    b[1] = judgment("2", "G2", reader="b")
    b[2] = judgment("3", "I", verified=False, reader="b")
    b = [j for j in b if j.pmid != "4"]
    write_jsonl(directory / "a" / "judgments.jsonl", a)
    write_jsonl(directory / "b" / "judgments.jsonl", b)
    write_jsonl(directory / "adjudications.jsonl", [
        triage.Adjudication(pmcid="PMC1", pmid="1", category=c, note="ADJ NOTE SENTINEL", adjudicated_by="OWNER SENTINEL")
        for c in ("M", "G1")
    ] + [triage.Adjudication(pmcid="PMC1", pmid=p, category=c, note="ADJ NOTE SENTINEL", adjudicated_by="OWNER SENTINEL")
         for p, c in (("5", "G2"), ("6", "C"))])
    summary = triage.summarize_disagreement_triage(TIER, "a", "b", sample_per_category=1, seed=9, root=tmp_path)
    assert summary["n_rows"] == 12
    assert summary["by_status"] == {"adjudicated": 3, "readers_disagree": 1, "quote_unverified": 1,
                                     "not_judged": 1, "agreed": 6}
    assert summary["by_final_category"] == {"G1": 1, "G2": 1, "C": 1, "null": 3, "I": 2, "M": 4}
    assert summary["reader_agreement_rate"] == 10 / 11
    assert summary["quote_verified_rate"] == {"reader_a": 1, "reader_b": 10 / 11}
    assert summary["final_category_by_gold_label"]["M"] == {"included": 4}
    assert summary["final_category_by_priority_a_stratum"]["null"] == {"A": 3}
    assert summary["machine_flag_by_final_category"]["criteria_truncated"] == summary["by_final_category"]
    final = read_jsonl(directory / "final.jsonl", triage.FinalRow)
    assert len(final) == 12 and next(r for r in final if r.pmid == "1").final_category == "G1"
    report = (tier_paths(TIER, tmp_path)["reports"] / "disagreement_triage_a_vs_b.json").read_text(encoding="utf-8")
    for row in rows:
        for field in ("title", "abstract", "reason_a", "reason_b", "gold_exclusion_reason", "objectives", "eligibility_text"):
            assert getattr(row, field) not in report
        assert all(reference not in report for reference in row.study_references)
    for j in a + b:
        assert j.note not in report and j.evidence_quote not in report
    assert "ADJ NOTE SENTINEL" not in report and "OWNER SENTINEL" not in report
    owner = (directory / "owner_review.md").read_text(encoding="utf-8")
    headings = ["## G1 / G2 / C", "## readers_disagree", "## quote_unverified", "## not_judged", "## I", "## M"]
    assert [owner.index(h) for h in headings] == sorted(owner.index(h) for h in headings)
    assert owner.count("https://pubmed.ncbi.nlm.nih.gov/") == 8
    rng = random.Random(9)
    selected = rng.sample(["7", "8"], 1) + rng.sample(["10", "11", "12", "9"], 1)
    for pmid in selected:
        assert f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" in owner
    before = (directory / "owner_review.md").read_bytes()
    write_jsonl(directory / "frozen.jsonl", rows)
    triage.summarize_disagreement_triage(TIER, "a", "b", 1, 9, tmp_path)
    assert (directory / "owner_review.md").read_bytes() == before
    with (directory / "adjudications.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"pmcid":"PMC1","pmid":"1","category":"BAD","note":"n","adjudicated_by":"o"}\n')
    with pytest.raises(ValueError, match="line 5"):
        triage.summarize_disagreement_triage(TIER, "a", "b", root=tmp_path)


def test_multiclass_kappa(tmp_path):
    assert triage._agreement([]) == (None, None)
    assert triage._agreement([("I", "I")]) == (1, None)
    assert triage._agreement([(c, c) for c in triage.CATEGORIES]) == (1, 1)
    rate, kappa = triage._agreement([("I", "I"), ("I", "M"), ("M", "M"), ("C", "C")])
    assert rate == 0.75 and kappa == pytest.approx((0.75 - 5 / 16) / (1 - 5 / 16))


def test_cli_wiring_and_rejections(population, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(population))
    calls = []
    monkeypatch.setattr("cochrane_bench.cli.main._require_settings", lambda **kwargs: calls.append(kwargs))
    runner = CliRunner()
    write_jsonl(triage.triage_dir(TIER, population) / "b" / "judgments.jsonl", [])
    commands = [
        ["freeze-disagreement-triage", "--system-a", "a", "--system-b", "b"],
        ["emit-triage-prompts", "--reader", "a"],
        ["ingest-triage-responses", "--reader", "a"],
        ["summarize-disagreement-triage", "--reader-a", "a", "--reader-b", "b"],
    ]
    for command in commands:
        result = runner.invoke(app, command + ["--tier", "all"])
        assert result.exit_code != 0 and "--tier must be" in result.stdout
        result = runner.invoke(app, command + ["--tier", TIER])
        assert result.exit_code == 0, result.output
    result = runner.invoke(app, commands[0] + ["--tier", TIER])
    assert result.exit_code != 0 and "already exists" in result.stdout
    assert all(c == {"need_network": False} for c in calls)


@pytest.fixture
def summary_population(tmp_path):
    directory = triage.triage_dir(TIER, tmp_path)
    rows = [frozen_row(str(i)) for i in range(18)]
    write_jsonl(directory / "frozen.jsonl", list(reversed(rows)))
    a = [judgment(str(i), triage.CATEGORIES[i // 3]) for i in range(15)]
    a += [judgment("15"), judgment("16", verified=False)]
    b = [j.model_copy(update={"reader": "b"}) for j in a]
    b[-2] = judgment("15", "I", reader="b")
    for reader, judgments in (("a", a), ("b", b)):
        write_jsonl(directory / reader / "judgments.jsonl", judgments)
    return tmp_path


def test_summary_default_golden(summary_population):
    import hashlib

    root = summary_population
    triage.summarize_disagreement_triage(TIER, "a", "b", 2, 9, root)
    directory = triage.triage_dir(TIER, root)
    paths = [directory / "final.jsonl", directory / "owner_review.md",
             tier_paths(TIER, root)["reports"] / "disagreement_triage_a_vs_b.json"]
    import os

    # Captured from the original summarizer; text writes use platform newlines.
    expected = ([
        "cd25ac86e2221ea63ae7562d040db32396280ec546558c78c006d377fd259766",
        "7538e2d62bc468187a56b34b685264d34a73a3f272b66e9cdcc2b4df9dfe6341",
        "b78489e7e075ed3430551a8ec7190328db7e74748914756fafee8ad863959eb8",
    ] if os.linesep == "\r\n" else [
        "87dfa4091ea25ca0210746a0613191a32b8d061384b602b1f5476ce04adfda4a",
        "290b1026f8ee4fcfbda6df0b58982f4a9f67994076d9ee118d615c2efd6383d2",
        "ebb602e9e24611e7f4990a64564de885f7480a326a9e15cf4c34cfe5d47b7afc",
    ])
    contents = [p.read_bytes() for p in paths]
    count_line = f"Rows fixed to I by outcome rule: 0{os.linesep}{os.linesep}".encode()
    count_key = f'  "outcome_rule_rows": 0,{os.linesep}'.encode()
    assert contents[1].count(count_line) == 1
    assert contents[2].count(count_key) == 1
    # Keep the original golden hashes for all output except the new count fields.
    contents[1] = contents[1].replace(count_line, b"")
    contents[2] = contents[2].replace(count_key, b"")
    assert [hashlib.sha256(content).hexdigest() for content in contents] == expected


@pytest.mark.parametrize("full", [("G1",), ()])
def test_summary_custom_categories(summary_population, full):
    root = summary_population
    samples = ("C", "I", "M", "G2")
    triage.summarize_disagreement_triage(TIER, "a", "b", 2, 9, root,
                                        full_categories=full, sample_categories=samples)
    owner = (triage.triage_dir(TIER, root) / "owner_review.md").read_text(encoding="utf-8")
    sections = owner.split("\n## ")[1:]
    assert sections[0].startswith(" / ".join(full) + " — owner review")
    assert sections[0].count("https://pubmed.ncbi.nlm.nih.gov/") == (3 if full else 0)
    assert [s.split("\n")[0] for s in sections[1:4]] == ["readers_disagree", "quote_unverified", "not_judged"]
    rng = random.Random(9)
    for section, category in zip(sections[4:], samples):
        assert section.startswith(f"{category} — sample")
        pool = sorted(str(i) for i in range(15) if triage.CATEGORIES[i // 3] == category)
        selected = rng.sample(pool, 2)
        assert section.count("https://pubmed.ncbi.nlm.nih.gov/") == 2
        assert [section.index(f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/") for pmid in selected] == sorted(
            section.index(f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/") for pmid in selected)


@pytest.mark.parametrize("full,samples,message", [
    (("BAD",), ("I",), "only"), (("G1",), ("BAD",), "only"),
    (("G1", "G1"), ("I",), "duplicates"), (("G1",), ("I", "I"), "duplicates"),
    (("G1",), ("G1",), "disjoint"),
])
def test_summary_category_validation_before_writes(tmp_path, full, samples, message):
    with pytest.raises(ValueError, match=message):
        triage.summarize_disagreement_triage(TIER, "a", "b", root=tmp_path,
                                            full_categories=full, sample_categories=samples)
    assert list(tmp_path.rglob("*")) == []


def test_summary_cli_categories(summary_population, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(summary_population))
    monkeypatch.setattr("cochrane_bench.cli.main._require_settings", lambda **kwargs: None)
    command = ["summarize-disagreement-triage", "--tier", TIER, "--reader-a", "a", "--reader-b", "b"]
    runner = CliRunner()
    result = runner.invoke(app, command + ["--full-categories", "G1", "--sample-categories", "C,I,M,G2"])
    assert result.exit_code == 0, result.output
    owner = (triage.triage_dir(TIER, summary_population) / "owner_review.md").read_text(encoding="utf-8")
    assert "## G1 — owner review" in owner and "## G2 — sample" in owner
    result = runner.invoke(app, command + ["--full-categories", "", "--sample-categories", ""])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, command + ["--full-categories", "G1,G1"])
    assert result.exit_code != 0 and "duplicates" in result.output


@pytest.mark.parametrize("value", [{}, "synthetic", [None], [1], [""], ["  "], ["valid", ""]])
def test_parenthetical_loader_validation(synthetic_corrections, value):
    root = synthetic_corrections({"outcome_only_parentheticals": {"cc-by": [
        dict(tier=TIER, pmcid="PMC1", comment="", value=value),
    ]}})
    with pytest.raises(ValueError, match="list of non-empty strings"):
        triage.load_outcome_only_parentheticals(TIER, root=root)


def test_parenthetical_loader_order_and_deduplication(synthetic_corrections):
    root = synthetic_corrections({"outcome_only_parentheticals": {
        "cc-by-nc": [dict(tier="cc-by-nc", pmcid="PMC1", comment="", value=["first", "second", "first"])],
        "cc-by-nc-nd": [dict(tier="cc-by-nc", pmcid="PMC2", comment="", value=["second", "third"])],
    }})
    assert triage.load_outcome_only_parentheticals("cc-by-nc", root=root) == ("first", "second", "third")


@pytest.mark.parametrize("reason,expected", [
    ("No relevant outcomes", True),
    ("No relevant outcome measures.", True),
    ("No relevant outcomes (lantern glow analysis)", False),
    ("No relevant outcomes ()", False),
])
def test_empty_parentheticals(reason, expected):
    row = frozen_row(gold_label="excluded", model_label="included", gold_exclusion_reason=reason)
    assert triage.outcome_not_measured_rule(row, ()) is expected


def test_parenthetical_pattern_escapes_and_caches():
    pattern = triage.outcome_not_measured_pattern(("synthetic [glow]+",))
    assert pattern is triage.outcome_not_measured_pattern(("synthetic [glow]+",))
    assert pattern.fullmatch("No relevant outcomes (synthetic [glow]+)")
    assert not pattern.fullmatch("No relevant outcomes (synthetic ggg)")


def test_parenthetical_phrases_are_normalized_like_reasons():
    row = frozen_row(gold_label="excluded", model_label="included",
                     gold_exclusion_reason="No relevant outcomes (synthetic-efficiency  analysis)")
    assert triage.outcome_not_measured_rule(row, ("synthetic\u2010efficiency analysis",))
