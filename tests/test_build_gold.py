"""Tests for `tasks/build_gold.py::build_gold_for_tier`'s wiring of PR1's
Task2Evidence + PR2's ReferenceResolution cache into Task2Gold (issue #3
PR3). Uses a small tier fixture written directly to disk (via
`COCHRANE_BENCH_DATA_ROOT`) rather than mocking `tier_paths`/`load_parsed_reviews`
-- this exercises the real once-per-tier file-loading path
(`_load_task2_evidence_by_pmcid` / `_load_resolutions_by_pmcid`), not just
`build_task2_gold` in isolation (already covered by tests/test_tasks.py).
"""

from __future__ import annotations

import pytest

from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    PackageReferenceEvidence,
    PackageStudyEvidence,
    ReferenceResolution,
    ReviewDocument,
    StudyReference,
    Task1Gold,
    Task2AdjudicationLedgerEntry,
    Task2CandidateRejection,
    Task2Evidence,
    Task2Gold,
    Task2StudyClosure,
)
from cochrane_bench.tasks.build_gold import build_gold_for_tier


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


def _write_parsed_review(tier: str, review: ReviewDocument) -> None:
    parsed_dir = tier_paths(tier)["parsed"]
    parsed_dir.mkdir(parents=True, exist_ok=True)
    (parsed_dir / f"{review.pmcid}.json").write_text(
        review.model_dump_json(indent=2), encoding="utf-8"
    )


def _write_evidence(tier: str, evidence: Task2Evidence) -> None:
    evidence_dir = tier_paths(tier)["task2_evidence"]
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / f"{evidence.pmcid}.json").write_text(
        evidence.model_dump_json(indent=2), encoding="utf-8"
    )


def test_build_gold_for_tier_merges_task2_evidence_and_resolutions(data_root, empty_task1_corrections):
    pmcid = "PMC9100001"
    review = ReviewDocument(
        pmcid=pmcid,
        tier="cc-by-nc",
        article_type="systematic-review",
        included_studies=[StudyReference(study_id="Foo 2020")],  # characteristics-derived, empty pmids
        excluded_studies=[],
    )
    _write_parsed_review("cc-by-nc", review)

    evidence = Task2Evidence(
        pmcid=pmcid,
        tier="cc-by-nc",
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Foo 2020",
                kind="included",
                references=[
                    PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE", doi="10.1/foo"),
                ],
            ),
            PackageStudyEvidence(
                study_id="Bar 2019",
                kind="excluded",
                exclusion_reason="Wrong population.",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
    )
    _write_evidence("cc-by-nc", evidence)

    cache_path = tier_paths("cc-by-nc")["pmid_resolution_cache"]
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid=pmcid,
            tier="cc-by-nc",
            study_id="Foo 2020",
            kind="included",
            reference_index=0,
            cache_key="v1:doi:10.1/foo",
            status="resolved",
            resolved_pmid="12345678",
            method="doi",
        ),
    )
    append_jsonl(
        cache_path,
        ReferenceResolution(
            pmcid=pmcid,
            tier="cc-by-nc",
            study_id="Bar 2019",
            kind="excluded",
            reference_index=0,
            cache_key="v1:citation_matcher:x",
            status="resolved",
            resolved_pmid="87654321",
            method="citation_matcher",
        ),
    )

    counts = build_gold_for_tier("cc-by-nc")
    assert counts["task2"] == 1

    gold_rows = read_jsonl(tier_paths("cc-by-nc")["gold"] / "task2_search_screen.jsonl", Task2Gold)
    assert len(gold_rows) == 1
    gold = gold_rows[0]
    assert gold.pmcid == pmcid
    assert gold.included_pmids == ["12345678"]
    assert gold.excluded_pmids == ["87654321"]
    assert gold.pmid_provenance == {
        "12345678": "package_doi",
        "87654321": "package_citation_matcher",
    }
    assert len(gold.excluded_reasons) == 1
    assert gold.excluded_reasons[0].reason == "Wrong population."
    # citation_matcher forces needs_review.
    assert gold.needs_review is True


def test_build_gold_for_tier_nc_protocol_excluded_by_policy(data_root, empty_task1_corrections):
    """corpus/policy.py (owner decision 2026-08-13) drops cc-by-nc protocols
    from the corpus entirely -- before this change, `build_gold_for_tier`
    only skipped `protocol`/`overview` for Task 2/3 and still built a Task 1
    row for every protocol, so this assertion (`task1 == []`) would FAIL
    against pre-change code (it would instead see `task1 == 1` for the NC
    protocol below, since nothing dropped it upstream of `build_task1_gold`).
    """
    pmcid = "PMC9100003"
    review = ReviewDocument(
        pmcid=pmcid,
        tier="cc-by-nc",
        article_type="protocol",
        included_studies=[],
        excluded_studies=[],
    )
    _write_parsed_review("cc-by-nc", review)

    counts = build_gold_for_tier("cc-by-nc")
    assert counts["task1"] == 0
    assert counts["policy_excluded"] == 1

    task1_rows = read_jsonl(tier_paths("cc-by-nc")["gold"] / "task1_protocol.jsonl", Task1Gold)
    assert task1_rows == []


def test_build_gold_for_tier_by_protocol_excluded_by_policy(data_root, empty_task1_corrections):
    """Owner decision 2026-09-15: the cc-by tier's protocol is excluded by
    policy too -- corpus/policy.py's cc-by entry now includes "protocol",
    matching cc-by-nc exactly, so cc-by must behave identically to
    test_build_gold_for_tier_nc_protocol_excluded_by_policy above. This
    replaces the old guard against an under-broad implementation (cc-by
    protocol wrongly excluded) with a guard against the opposite mistake:
    an implementation that reverted or forgot the 2026-09-15 policy change
    and left cc-by still producing a Task 1 row for its protocol."""
    pmcid = "PMC9100004"
    review = ReviewDocument(
        pmcid=pmcid,
        tier="cc-by",
        article_type="protocol",
        included_studies=[],
        excluded_studies=[],
    )
    _write_parsed_review("cc-by", review)

    counts = build_gold_for_tier("cc-by")
    assert counts["task1"] == 0
    assert counts["policy_excluded"] == 1

    task1_rows = read_jsonl(tier_paths("cc-by")["gold"] / "task1_protocol.jsonl", Task1Gold)
    assert task1_rows == []


def test_build_gold_for_tier_no_evidence_directory_is_a_noop(data_root, empty_task1_corrections):
    """A tier where `build-task2-evidence`/`resolve-task2-pmids` have never
    been run (no task2_evidence dir, no resolution cache file) must build
    gold exactly as before -- `_load_task2_evidence_by_pmcid`/
    `_load_resolutions_by_pmcid` degrade to `{}`, not an error."""
    pmcid = "PMC9100002"
    review = ReviewDocument(
        pmcid=pmcid,
        tier="cc-by",
        article_type="systematic-review",
        included_studies=[StudyReference(study_id="Smith 2019", pmids=["11112222"])],
        excluded_studies=[],
    )
    _write_parsed_review("cc-by", review)

    counts = build_gold_for_tier("cc-by")
    assert counts["task2"] == 1
    gold_rows = read_jsonl(tier_paths("cc-by")["gold"] / "task2_search_screen.jsonl", Task2Gold)
    assert gold_rows[0].included_pmids == ["11112222"]
    assert gold_rows[0].pmid_provenance == {}


def test_build_gold_for_tier_merges_task2_adjudication_ledger(data_root, empty_task1_corrections):
    """Issue #17 wiring: a row in task2_adjudication_ledger.jsonl reaches
    Task2Gold via build_gold_for_tier -- the same once-per-tier load pattern
    as task2_evidence/pmid_resolution_cache above, just for the ledger."""
    pmcid = "PMC9100005"
    review = ReviewDocument(
        pmcid=pmcid,
        tier="cc-by-nc",
        article_type="systematic-review",
        included_studies=[
            StudyReference(study_id="Smith 2019", pmids=["11112222"]),
            StudyReference(study_id="Jones 2020"),  # no native pmid
        ],
        excluded_studies=[],
    )
    _write_parsed_review("cc-by-nc", review)

    ledger_path = tier_paths("cc-by-nc")["task2_adjudication_ledger"]
    append_jsonl(
        ledger_path,
        Task2AdjudicationLedgerEntry(
            pmcid=pmcid,
            tier="cc-by-nc",
            study_id="Jones 2020",
            kind="included",
            pmid="55556666",
            relation="same_report",
            rationale="Matched by hand via title+year.",
            adjudicated_by="reviewer_a",
            adjudicated_on="2026-08-28",
        ),
    )

    counts = build_gold_for_tier("cc-by-nc")
    assert counts["task2"] == 1

    gold_rows = read_jsonl(tier_paths("cc-by-nc")["gold"] / "task2_search_screen.jsonl", Task2Gold)
    gold = gold_rows[0]
    assert gold.included_pmids == ["11112222", "55556666"]
    assert gold.pmid_provenance == {"55556666": "ledger_same_report"}
    assert gold.pmid_to_study_id["55556666"] == ["jones 2020"]


def test_build_gold_for_tier_no_ledger_file_is_a_noop(data_root, empty_task1_corrections):
    """A tier where no ledger has ever been written builds gold exactly as
    before this feature -- `_load_task2_ledger_by_pmcid` degrades to `{}`,
    not an error, so a tier that has never used the ledger at all keeps
    building gold correctly."""
    pmcid = "PMC9100006"
    review = ReviewDocument(
        pmcid=pmcid,
        tier="cc-by",
        article_type="systematic-review",
        included_studies=[StudyReference(study_id="Smith 2019", pmids=["11112222"])],
        excluded_studies=[],
    )
    _write_parsed_review("cc-by", review)
    assert not tier_paths("cc-by")["task2_adjudication_ledger"].exists()

    counts = build_gold_for_tier("cc-by")
    assert counts["task2"] == 1
    gold_rows = read_jsonl(tier_paths("cc-by")["gold"] / "task2_search_screen.jsonl", Task2Gold)
    assert gold_rows[0].included_pmids == ["11112222"]
    assert gold_rows[0].pmid_provenance == {}
    assert gold_rows[0].pmid_to_study_id == {"11112222": ["smith 2019"]}


def test_build_gold_for_tier_ignores_task2_candidate_rejection_file(data_root, empty_task1_corrections):
    """A candidate-PMID rejection is a verdict about one candidate, never a
    claim that a study has no PubMed record -- it must never reach gold.
    `build_gold_for_tier`'s output with a populated rejection file present
    must be byte-for-byte identical to its output with none at all."""
    pmcid = "PMC9100007"
    review = ReviewDocument(
        pmcid=pmcid,
        tier="cc-by",
        article_type="systematic-review",
        included_studies=[
            StudyReference(study_id="Smith 2019", pmids=["11112222"]),
            StudyReference(study_id="Jones 2020"),
        ],
        excluded_studies=[],
    )
    _write_parsed_review("cc-by", review)

    counts_without = build_gold_for_tier("cc-by")
    gold_without = read_jsonl(
        tier_paths("cc-by")["gold"] / "task2_search_screen.jsonl", Task2Gold
    )

    rejection_path = tier_paths("cc-by")["task2_candidate_rejection"]
    append_jsonl(
        rejection_path,
        Task2CandidateRejection(
            pmcid=pmcid,
            tier="cc-by",
            study_id="Jones 2020",
            kind="included",
            pmid="99998888",
            rationale="Different population; not the same study.",
            adjudicated_by="reviewer_a",
            adjudicated_on="2026-08-28",
        ),
    )

    counts_with = build_gold_for_tier("cc-by")
    gold_with = read_jsonl(tier_paths("cc-by")["gold"] / "task2_search_screen.jsonl", Task2Gold)

    assert counts_with == counts_without
    assert [g.model_dump() for g in gold_with] == [g.model_dump() for g in gold_without]


def test_build_gold_for_tier_ignores_task2_study_closure_file(data_root, empty_task1_corrections):
    """A study closure (schemas.Task2StudyClosure) is a study-level terminal
    determination, PMID-free by construction -- it must never reach gold,
    the same guarantee test_build_gold_for_tier_ignores_task2_candidate_rejection_file
    pins for its mirror-image file. build_gold_for_tier's output with a
    populated closure file present must be byte-for-byte identical to its
    output with none at all."""
    pmcid = "PMC9100008"
    review = ReviewDocument(
        pmcid=pmcid,
        tier="cc-by",
        article_type="systematic-review",
        included_studies=[
            StudyReference(study_id="Smith 2019", pmids=["11112222"]),
            StudyReference(study_id="Jones 2020"),
        ],
        excluded_studies=[],
    )
    _write_parsed_review("cc-by", review)

    counts_without = build_gold_for_tier("cc-by")
    gold_without = read_jsonl(
        tier_paths("cc-by")["gold"] / "task2_search_screen.jsonl", Task2Gold
    )

    closure_path = tier_paths("cc-by")["task2_study_closure"]
    append_jsonl(
        closure_path,
        Task2StudyClosure(
            pmcid=pmcid,
            tier="cc-by",
            study_id="Jones 2020",
            kind="included",
            reason="no_verified_pmid",
            rationale="Every known candidate was rejected; nothing else found.",
            search_attestations=["PubMed title phrase", "author + journal"],
            adjudicated_by="reviewer_a",
            adjudicated_on="2026-08-28",
        ),
    )

    counts_with = build_gold_for_tier("cc-by")
    gold_with = read_jsonl(tier_paths("cc-by")["gold"] / "task2_search_screen.jsonl", Task2Gold)

    assert counts_with == counts_without
    assert [g.model_dump() for g in gold_with] == [g.model_dump() for g in gold_without]
