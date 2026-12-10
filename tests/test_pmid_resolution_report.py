"""Tests for `eval/pmid_resolution_report.py` (issue #3 PR3): per-pmcid
counts crossing PR1's Task2Evidence with PR2's ReferenceResolution cache and
the review's actual built Task2Gold.needs_review. Fixtures are tiny
synthetic JSON/JSONL written under a tmp COCHRANE_BENCH_DATA_ROOT, same
convention as tests/test_audit_worklist.py / tests/test_build_gold.py.
"""

from __future__ import annotations

import json

import pytest

from cochrane_bench.corpus.manifest import append_jsonl, write_jsonl
from cochrane_bench.eval.pmid_resolution_report import (
    pmid_resolution_report,
    write_pmid_resolution_reports,
)
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    PackageReferenceEvidence,
    PackageStudyEvidence,
    ReferenceResolution,
    Task2Evidence,
    Task2Gold,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


def _write_evidence(tier: str, evidence: Task2Evidence) -> None:
    evidence_dir = tier_paths(tier)["task2_evidence"]
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / f"{evidence.pmcid}.json").write_text(
        evidence.model_dump_json(indent=2), encoding="utf-8"
    )


def _seed(tier: str) -> None:
    evidence_a = Task2Evidence(
        pmcid="PMCA",
        tier=tier,
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Foo 2020",
                kind="included",
                references=[
                    PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE"),
                    PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE"),
                ],
            ),
            PackageStudyEvidence(
                study_id="Bar 2019",
                kind="excluded",
                exclusion_reason="Wrong population.",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
        unmatched_package_study_names=["Orphan 2021"],
        unmatched_characteristics_study_ids=["Missing 2018", "AlsoMissing 2017"],
    )
    _write_evidence(tier, evidence_a)

    evidence_b = Task2Evidence(
        pmcid="PMCB",
        tier=tier,
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Baz 2021",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
    )
    _write_evidence(tier, evidence_b)

    cache_path = tier_paths(tier)["pmid_resolution_cache"]
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid="PMCA", tier=tier, study_id="Foo 2020", kind="included",
            reference_index=0, cache_key="v1:doi:x", status="resolved",
            resolved_pmid="11111111", method="doi",
        ),
    )
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid="PMCA", tier=tier, study_id="Foo 2020", kind="included",
            reference_index=1, cache_key="v1:title_year:y", status="unresolved",
        ),
    )
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid="PMCA", tier=tier, study_id="Bar 2019", kind="excluded",
            reference_index=0, cache_key="v1:citation_matcher:z", status="ambiguous",
        ),
    )
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid="PMCB", tier=tier, study_id="Baz 2021", kind="included",
            reference_index=0, cache_key="v1:embedded:22222222", status="resolved",
            resolved_pmid="22222222", method="embedded",
        ),
    )

    gold_dir = tier_paths(tier)["gold"]
    write_jsonl(
        gold_dir / GOLD_FILES["task2"],
        [Task2Gold(pmcid="PMCA", tier=tier, needs_review=True)],
        # PMCB deliberately has no gold row -- `build-gold` hasn't been run
        # for it yet; the report must not crash, just report needs_review=None.
    )


def test_pmid_resolution_report_per_pmcid_counts(data_root):
    _seed("cc-by-nc")
    report = pmid_resolution_report("cc-by-nc")

    assert report["tier"] == "cc-by-nc"
    reviews = {r["pmcid"]: r for r in report["reviews"]}
    assert set(reviews) == {"PMCA", "PMCB"}

    a = reviews["PMCA"]
    assert a["package_studies_joined"] == 2
    assert a["reference_candidates_seen"] == 3
    assert a["accepted_pmids_by_method"] == {"doi": 1}
    assert a["unresolved"] == 1
    assert a["ambiguous"] == 1
    assert a["unmatched_studies"] == 3  # 1 package-side + 2 characteristics-side
    assert a["needs_review"] is True

    b = reviews["PMCB"]
    assert b["package_studies_joined"] == 1
    assert b["reference_candidates_seen"] == 1
    assert b["accepted_pmids_by_method"] == {"embedded": 1}
    assert b["unresolved"] == 0
    assert b["ambiguous"] == 0
    assert b["unmatched_studies"] == 0
    # No Task2Gold row for PMCB -- build-gold hasn't run for it -> None, not
    # a guessed False.
    assert b["needs_review"] is None


def test_pmid_resolution_report_totals(data_root):
    _seed("cc-by-nc")
    report = pmid_resolution_report("cc-by-nc")
    totals = report["totals"]
    assert totals["reviews_with_evidence"] == 2
    assert totals["package_studies_joined"] == 3
    assert totals["reference_candidates_seen"] == 4
    assert totals["accepted_pmids_by_method"] == {"doi": 1, "embedded": 1}
    assert totals["unresolved"] == 1
    assert totals["ambiguous"] == 1
    assert totals["unmatched_studies"] == 3
    # Only PMCA's needs_review is actually True; PMCB's unknown (None) must
    # not be silently counted as either True or False.
    assert totals["needs_review"] == 1


def test_pmid_resolution_report_empty_tier_is_not_an_error(data_root):
    """A tier where `build-task2-evidence` has never been run (no
    task2_evidence dir, no resolution cache, no gold) must report an empty,
    zeroed-out structure -- not raise."""
    report = pmid_resolution_report("cc-by")
    assert report["reviews"] == []
    assert report["totals"]["reviews_with_evidence"] == 0
    assert report["totals"]["needs_review"] == 0


def test_write_pmid_resolution_reports_writes_json_file(data_root):
    _seed("cc-by-nc")
    out = write_pmid_resolution_reports(tier="cc-by-nc")
    assert set(out) == {"cc-by-nc"}

    path = tier_paths("cc-by-nc")["reports"] / "pmid_resolution.json"
    assert path.exists()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == out["cc-by-nc"]
    assert on_disk["totals"]["reviews_with_evidence"] == 2


def test_write_pmid_resolution_reports_all_tiers(data_root):
    _seed("cc-by")
    out = write_pmid_resolution_reports(tier="all")
    assert set(out) == {"cc-by", "cc-by-nc"}
    assert out["cc-by"]["totals"]["reviews_with_evidence"] == 2
    assert out["cc-by-nc"]["totals"]["reviews_with_evidence"] == 0


# ---------------------------------------------------------------------------
# P3: unresolved_by_reason breakdown, and resolved(title_words) folded into
# accepted_pmids_by_method. Independent fixtures (not `_seed`) so the
# existing exact-count assertions above stay untouched.
# ---------------------------------------------------------------------------


def test_pmid_resolution_report_breaks_out_unresolved_by_reason_and_title_words(data_root):
    tier = "cc-by-nc"
    evidence = Task2Evidence(
        pmcid="PMCC",
        tier=tier,
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Reason Study",
                kind="included",
                references=[
                    PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE"),
                    PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE"),
                    PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE"),
                    PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE"),
                ],
            ),
        ],
    )
    _write_evidence(tier, evidence)

    cache_path = tier_paths(tier)["pmid_resolution_cache"]
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid="PMCC", tier=tier, study_id="Reason Study", kind="included",
            reference_index=0, cache_key="v1:x:1", status="unresolved",
            unresolved_reason="not_in_pubmed",
        ),
    )
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid="PMCC", tier=tier, study_id="Reason Study", kind="included",
            reference_index=1, cache_key="v1:x:2", status="unresolved",
            unresolved_reason="insufficient_metadata",
        ),
    )
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid="PMCC", tier=tier, study_id="Reason Study", kind="included",
            reference_index=2, cache_key="v1:x:3", status="unresolved",
            unresolved_reason="no_match_found",
        ),
    )
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid="PMCC", tier=tier, study_id="Reason Study", kind="included",
            reference_index=3, cache_key="v1:title_words:4", status="resolved",
            resolved_pmid="99999999", method="title_words",
        ),
    )

    report = pmid_resolution_report(tier)
    row = next(r for r in report["reviews"] if r["pmcid"] == "PMCC")
    assert row["unresolved"] == 3
    assert row["unresolved_by_reason"] == {
        "not_in_pubmed": 1,
        "insufficient_metadata": 1,
        "no_match_found": 1,
    }
    assert row["accepted_pmids_by_method"] == {"title_words": 1}

    totals = report["totals"]
    assert totals["unresolved_by_reason"] == {
        "not_in_pubmed": 1,
        "insufficient_metadata": 1,
        "no_match_found": 1,
    }
    assert totals["accepted_pmids_by_method"]["title_words"] == 1


def test_pmid_resolution_report_counts_legacy_not_in_pubmed_reason_under_its_own_key(data_root):
    # issue #17 item 6: classify_unresolved no longer writes "not_in_pubmed"
    # (it now writes registry_record / non_journal_version /
    # preprint_version), but a pre-rename cache row carrying the legacy
    # string must keep being counted under its own "not_in_pubmed" key --
    # the report counts whatever string a row carries (no logic change here)
    # -- never silently merged into one of the new labels, and never
    # dropped as "unclassified".
    tier = "cc-by-nc"
    evidence = Task2Evidence(
        pmcid="PMCD",
        tier=tier,
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Legacy Study",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
    )
    _write_evidence(tier, evidence)

    cache_path = tier_paths(tier)["pmid_resolution_cache"]
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid="PMCD", tier=tier, study_id="Legacy Study", kind="included",
            reference_index=0, cache_key="v1:x:1", status="unresolved",
            unresolved_reason="not_in_pubmed",
        ),
    )

    report = pmid_resolution_report(tier)
    row = next(r for r in report["reviews"] if r["pmcid"] == "PMCD")
    assert row["unresolved_by_reason"] == {"not_in_pubmed": 1}
    assert report["totals"]["unresolved_by_reason"] == {"not_in_pubmed": 1}


def test_pmid_resolution_report_legacy_row_without_reason_buckets_as_unclassified(data_root):
    """A cache row written before P2a (unresolved_reason defaults to "")
    must still be counted somewhere in the breakdown, not silently dropped
    or merged into one of the three real reasons."""
    tier = "cc-by-nc"
    evidence = Task2Evidence(
        pmcid="PMCD",
        tier=tier,
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Legacy Study",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
    )
    _write_evidence(tier, evidence)

    cache_path = tier_paths(tier)["pmid_resolution_cache"]
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid="PMCD", tier=tier, study_id="Legacy Study", kind="included",
            reference_index=0, cache_key="v1:x:legacy", status="unresolved",
            # unresolved_reason intentionally left unset -> "" default.
        ),
    )

    report = pmid_resolution_report(tier)
    row = next(r for r in report["reviews"] if r["pmcid"] == "PMCD")
    assert row["unresolved_by_reason"] == {"unclassified": 1}
    assert report["totals"]["unresolved_by_reason"] == {"unclassified": 1}


# ---------------------------------------------------------------------------
# Duplicate-file regression (2026-08-27 incident): a normal-mode
# `resolve-task2-pmids` run that predates end-of-run compaction (or any
# other future writer that breaks the one-row-per-reference invariant)
# leaves every row in pmid_resolution_cache.jsonl duplicated. This report
# must dedupe on read (via compact_resolution_rows) rather than double every
# count with the file.
# ---------------------------------------------------------------------------


def test_pmid_resolution_report_totals_unaffected_by_a_duplicated_cache_file(data_root):
    _seed("cc-by-nc")
    cache_path = tier_paths("cc-by-nc")["pmid_resolution_cache"]

    # Simulate the incident: append every row already written by _seed()
    # again, same identity, so the file is exactly twice as long.
    rows = [
        json.loads(line)
        for line in cache_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with cache_path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    assert len(cache_path.read_text(encoding="utf-8").splitlines()) == 2 * len(rows)

    report = pmid_resolution_report("cc-by-nc")

    # Same expected values as test_pmid_resolution_report_per_pmcid_counts /
    # test_pmid_resolution_report_totals on the single-copy file -- every
    # count must come out identical, not doubled.
    reviews = {r["pmcid"]: r for r in report["reviews"]}
    a = reviews["PMCA"]
    assert a["reference_candidates_seen"] == 3
    assert a["accepted_pmids_by_method"] == {"doi": 1}
    assert a["unresolved"] == 1
    assert a["ambiguous"] == 1

    b = reviews["PMCB"]
    assert b["reference_candidates_seen"] == 1
    assert b["accepted_pmids_by_method"] == {"embedded": 1}

    totals = report["totals"]
    assert totals["reference_candidates_seen"] == 4
    assert totals["accepted_pmids_by_method"] == {"doi": 1, "embedded": 1}
    assert totals["unresolved"] == 1
    assert totals["ambiguous"] == 1
