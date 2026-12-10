"""Tests for issue #17 step 0: the frozen "no verified PubMed PMID" study
worklist (tasks/task2_study_worklist.py).

Fully offline/synthetic -- no dependency on data/, no network. Fixture
builders (`_ref`/`_study`/`_evidence`) mirror
tests/test_resolve_task2_pmids.py's convention of the same name.
"""

from __future__ import annotations

from typing import Optional

import pytest

from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    CorpusManifestEntry,
    PackageReferenceEvidence,
    PackageStudyEvidence,
    ReferenceResolution,
    Task2Evidence,
    Task2PmidCandidate,
    Task2StudyWorklistEntry,
)
from cochrane_bench.tasks.task2_study_worklist import (
    build_and_freeze,
    build_study_worklist,
    freeze_study_worklist,
    load_inputs,
)

TIER = "cc-by-nc"


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------
def _ref(**kwargs) -> PackageReferenceEvidence:
    defaults = dict(
        reference_type="JOURNAL_ARTICLE",
        authors=["Smith JA"],
        title="A Trial of X",
        source="Journal of Tests",
        pub_year=2020,
        volume="10",
        pages="100-110",
    )
    defaults.update(kwargs)
    return PackageReferenceEvidence(**defaults)


def _study(
    study_id: str,
    kind: str,
    references: list[PackageReferenceEvidence],
    exclusion_reason: str = "",
) -> PackageStudyEvidence:
    return PackageStudyEvidence(
        study_id=study_id, kind=kind, references=references, exclusion_reason=exclusion_reason
    )


def _evidence(pmcid: str, studies: list[PackageStudyEvidence], tier: str = TIER) -> Task2Evidence:
    return Task2Evidence(pmcid=pmcid, tier=tier, source="data_package", studies=studies)


def _row(
    pmcid: str,
    study_id: str,
    kind: str,
    reference_index: int,
    status: str = "unresolved",
    unresolved_reason: str = "no_match_found",
    resolved_pmid: Optional[str] = None,
    tier: str = TIER,
    candidates: Optional[list[Task2PmidCandidate]] = None,
) -> ReferenceResolution:
    return ReferenceResolution(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        reference_index=reference_index,
        cache_key=f"v1:test:{pmcid}:{study_id}:{reference_index}",
        status=status,
        resolved_pmid=resolved_pmid,
        unresolved_reason=unresolved_reason if status == "unresolved" else "",
        candidates=candidates or [],
    )


def _single_study_worklist(
    references: list[PackageReferenceEvidence], kind: str = "included", exclusion_reason: str = ""
) -> Task2StudyWorklistEntry:
    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", kind, references, exclusion_reason)])
    rows = [_row(pmcid, "Foo 2020", kind, i) for i in range(len(references))]
    entries, _ = build_study_worklist(TIER, rows, [evidence])
    assert len(entries) == 1
    return entries[0]


# ---------------------------------------------------------------------------
# Population rule
# ---------------------------------------------------------------------------
def test_study_with_resolved_sibling_is_excluded_from_worklist():
    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref(), _ref()])])
    rows = [
        _row(pmcid, "Foo 2020", "included", 0, status="unresolved"),
        _row(pmcid, "Foo 2020", "included", 1, status="resolved", resolved_pmid="12345"),
    ]
    entries, summary = build_study_worklist(TIER, rows, [evidence])
    assert entries == []
    assert summary["study_count"] == 0


def test_study_without_resolved_sibling_is_included_in_worklist():
    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows = [_row(pmcid, "Foo 2020", "included", 0)]
    entries, summary = build_study_worklist(TIER, rows, [evidence])
    assert len(entries) == 1
    assert entries[0].study_id == "Foo 2020"
    assert summary["study_count"] == 1


def test_resolved_sibling_with_empty_pmid_does_not_exempt_study():
    # ReferenceResolution reserves resolved_pmid == None for "ambiguous" --
    # the population rule requires a NON-EMPTY resolved_pmid to exempt a
    # study, so an ambiguous sibling must not shrink the worklist.
    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref(), _ref()])])
    rows = [
        _row(pmcid, "Foo 2020", "included", 0, status="unresolved"),
        _row(pmcid, "Foo 2020", "included", 1, status="ambiguous", resolved_pmid=None),
    ]
    entries, _ = build_study_worklist(TIER, rows, [evidence])
    assert len(entries) == 1


def test_study_with_no_no_match_found_reference_is_never_in_population():
    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows = [_row(pmcid, "Foo 2020", "included", 0, unresolved_reason="registry_record")]
    entries, _ = build_study_worklist(TIER, rows, [evidence])
    assert entries == []


# ---------------------------------------------------------------------------
# Stratum rule
# ---------------------------------------------------------------------------
def test_stratum_a_has_doi():
    entry = _single_study_worklist([_ref(doi="10.1/x", reference_type="OTHER")])
    assert entry.stratum == "A"


def test_stratum_b_rich_and_journalish():
    entry = _single_study_worklist([_ref(doi=None, reference_type="JOUR")])
    assert entry.stratum == "B"


def test_stratum_c_rich_but_not_journalish():
    entry = _single_study_worklist([_ref(doi=None, reference_type="CPAPER")])
    assert entry.stratum == "C"


def test_stratum_d_neither_doi_nor_rich():
    entry = _single_study_worklist(
        [_ref(doi=None, reference_type="GEN", title="", source="", authors=[], pub_year=None)]
    )
    assert entry.stratum == "D"


def test_stratum_a_beats_b_precedence():
    # Ref 0 carries the DOI (stratum-A signal) but is NOT itself rich; ref 1
    # is rich+journalish (stratum-B signal) but carries no DOI. Each signal
    # is "any reference", computed independently -- has_doi wins, so the
    # study is A even though no single reference is both.
    refs = [
        _ref(doi="10.1/x", reference_type="OTHER", title="", source="", authors=[], pub_year=None),
        _ref(doi=None, reference_type="JOUR"),
    ]
    entry = _single_study_worklist(refs)
    assert entry.stratum == "A"


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------
def test_build_is_deterministic_and_sorted():
    pmcid = "PMC1"
    evidence = _evidence(
        pmcid,
        [
            _study("Zeta 2020", "included", [_ref()]),
            _study("Alpha 2019", "excluded", [_ref()]),
        ],
    )
    rows = [
        _row(pmcid, "Zeta 2020", "included", 0),
        _row(pmcid, "Alpha 2019", "excluded", 0),
    ]
    entries1, summary1 = build_study_worklist(TIER, rows, [evidence])
    entries2, summary2 = build_study_worklist(TIER, rows, [evidence])
    assert [e.model_dump_json() for e in entries1] == [e.model_dump_json() for e in entries2]
    assert summary1 == summary2
    # Sorted by (pmcid, kind, study_id) -- "excluded" < "included" lexically.
    assert [(e.kind, e.study_id) for e in entries1] == [
        ("excluded", "Alpha 2019"),
        ("included", "Zeta 2020"),
    ]


def test_references_within_entry_sorted_by_reference_index():
    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref(), _ref(title="Second")])])
    # Rows deliberately supplied out of order.
    rows = [
        _row(pmcid, "Foo 2020", "included", 1),
        _row(pmcid, "Foo 2020", "included", 0),
    ]
    entries, _ = build_study_worklist(TIER, rows, [evidence])
    assert [r.reference_index for r in entries[0].references] == [0, 1]


# ---------------------------------------------------------------------------
# Reference/study evidence content
# ---------------------------------------------------------------------------
def test_exclusion_reason_populated_for_excluded_studies_only():
    pmcid = "PMC1"
    evidence = _evidence(
        pmcid, [_study("Foo 2020", "excluded", [_ref()], exclusion_reason="wrong population")]
    )
    rows = [_row(pmcid, "Foo 2020", "excluded", 0)]
    entries, _ = build_study_worklist(TIER, rows, [evidence])
    assert entries[0].exclusion_reason == "wrong population"


def test_candidate_pmids_deduplicated_preserving_order():
    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    candidates = [
        Task2PmidCandidate(
            method="title_year", candidate_pmid="111", verified=False, reject_reason="year mismatch"
        ),
        Task2PmidCandidate(method="doi", candidate_pmid="", verified=False),
        Task2PmidCandidate(
            method="title_words", candidate_pmid="111", verified=False, reject_reason="dup"
        ),
        Task2PmidCandidate(method="author_journal_search", candidate_pmid="222", verified=False),
    ]
    rows = [_row(pmcid, "Foo 2020", "included", 0, candidates=candidates)]
    entries, _ = build_study_worklist(TIER, rows, [evidence])
    assert entries[0].references[0].candidate_pmids == ["111", "222"]


def test_missing_evidence_join_raises_loudly():
    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    # Every evidence reference (just index 0) has a resolution row, so
    # _assert_resolution_cache_complete's reverse-direction check passes
    # cleanly -- the extra row at index 1, which evidence does NOT have, is
    # what must trip the per-row RuntimeError inside the build loop instead.
    # A fixture that leaves an evidence reference unresolved (as the old
    # version did) trips the OTHER guard first and never exercises this one.
    rows = [
        _row(pmcid, "Foo 2020", "included", 0),
        _row(pmcid, "Foo 2020", "included", 1),
    ]
    with pytest.raises(RuntimeError, match="no task2_evidence reference for resolution row"):
        build_study_worklist(TIER, rows, [evidence])


# ---------------------------------------------------------------------------
# Resolution-cache completeness (issue #17 PR #37 review, P1): a resolution
# cache built with `resolve-task2-pmids --limit`, or interrupted mid-run, is
# a normal intermediate state (CLAUDE.md: --limit is NOT chunk-resumable) --
# and it must never be silently frozen as if it were the whole tier.
# ---------------------------------------------------------------------------
def test_missing_resolution_row_raises_and_names_affected_study():
    pmcid = "PMC1"
    # Two studies, one reference each. Only Foo 2020's reference has a
    # resolution row -- Bar 2021's was never attempted (e.g. an interrupted
    # resolve-task2-pmids run). Bar 2021 must not silently vanish from the
    # population; it must abort the whole build instead.
    evidence = _evidence(
        pmcid,
        [
            _study("Foo 2020", "included", [_ref()]),
            _study("Bar 2021", "included", [_ref()]),
        ],
    )
    rows = [_row(pmcid, "Foo 2020", "included", 0)]
    # Match on a fragment distinctive to THIS guard's own message (not the
    # per-row join guard's, which test_missing_evidence_join_raises_loudly
    # pins separately) so the two can never silently trade places again.
    with pytest.raises(RuntimeError, match="resolution cache is INCOMPLETE") as exc_info:
        build_study_worklist(TIER, rows, [evidence])
    assert "Bar 2021" in str(exc_info.value)


def test_complete_resolution_cache_does_not_raise():
    pmcid = "PMC1"
    evidence = _evidence(
        pmcid,
        [
            _study("Foo 2020", "included", [_ref()]),
            _study("Bar 2021", "included", [_ref()]),
        ],
    )
    rows = [
        _row(pmcid, "Foo 2020", "included", 0),
        _row(pmcid, "Bar 2021", "included", 0, status="resolved", resolved_pmid="123"),
    ]
    entries, _ = build_study_worklist(TIER, rows, [evidence])
    # Every reference has a row -- no RuntimeError -- and the population rule
    # still applies normally (Bar 2021 is resolved, so only Foo 2020 qualifies).
    assert [e.study_id for e in entries] == ["Foo 2020"]


# ---------------------------------------------------------------------------
# Kind isolation (issue #17 PR #37 review, P2): an included/excluded pair
# sharing one study_id must never share a bibliography.
# ---------------------------------------------------------------------------
def test_same_study_id_across_included_and_excluded_keeps_own_references():
    pmcid = "PMC1"
    included_ref = _ref(title="Included Version Title")
    excluded_ref = _ref(title="Excluded Version Title")
    evidence = _evidence(
        pmcid,
        [
            _study("Shared 2020", "included", [included_ref]),
            _study(
                "Shared 2020", "excluded", [excluded_ref], exclusion_reason="wrong population"
            ),
        ],
    )
    rows = [
        _row(pmcid, "Shared 2020", "included", 0),
        _row(pmcid, "Shared 2020", "excluded", 0),
    ]
    entries, _ = build_study_worklist(TIER, rows, [evidence])
    assert len(entries) == 2
    by_kind = {e.kind: e for e in entries}
    assert by_kind["included"].references[0].title == "Included Version Title"
    assert by_kind["excluded"].references[0].title == "Excluded Version Title"
    assert by_kind["excluded"].exclusion_reason == "wrong population"


# ---------------------------------------------------------------------------
# load_inputs: compaction + cochrane_id lookup
# ---------------------------------------------------------------------------
def test_load_inputs_compacts_duplicated_cache_rows(tmp_path):
    pmcid = "PMC1"
    cache_path = tier_paths(TIER, tmp_path)["pmid_resolution_cache"]
    append_jsonl(cache_path, _row(pmcid, "Foo 2020", "included", 0, status="unresolved"))
    append_jsonl(
        cache_path, _row(pmcid, "Foo 2020", "included", 0, status="resolved", resolved_pmid="123")
    )

    rows, _evidence_list, _cochrane_ids = load_inputs(TIER, root=tmp_path)
    assert len(rows) == 1
    assert rows[0].status == "resolved"
    assert rows[0].resolved_pmid == "123"


def test_load_inputs_populates_cochrane_id_from_manifest(tmp_path):
    pmcid = "PMC1"
    manifest_path = tier_paths(TIER, tmp_path)["manifest"]
    append_jsonl(
        manifest_path, CorpusManifestEntry(pmcid=pmcid, tier=TIER, cochrane_id="CD000001")
    )

    _rows, _evidence_list, cochrane_ids = load_inputs(TIER, root=tmp_path)
    assert cochrane_ids[pmcid] == "CD000001"


# ---------------------------------------------------------------------------
# Freeze guard
# ---------------------------------------------------------------------------
def test_freeze_writes_worklist_atomically(tmp_path, monkeypatch):
    # Issue #17 PR #37 review, P2: this file accumulates human adjudication
    # found nowhere else in the repo, so both write paths must go through
    # write_jsonl_atomic (never the truncate-in-place write_jsonl) -- assert
    # it is the function actually called, for the first freeze AND a
    # same-population rewrite.
    from cochrane_bench.tasks import task2_study_worklist as worklist_module

    calls: list = []
    original = worklist_module.write_jsonl_atomic

    def spy(path, models):
        calls.append(path)
        return original(path, models)

    monkeypatch.setattr(worklist_module, "write_jsonl_atomic", spy)

    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows = [_row(pmcid, "Foo 2020", "included", 0)]
    entries, _ = build_study_worklist(TIER, rows, [evidence])
    path = tier_paths(TIER, tmp_path)["task2_study_worklist"]

    freeze_study_worklist(TIER, entries, root=tmp_path)
    assert calls == [path]

    freeze_study_worklist(TIER, entries, root=tmp_path)
    assert calls == [path, path]


def test_freeze_writes_new_manifest_when_none_exists(tmp_path):
    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows = [_row(pmcid, "Foo 2020", "included", 0)]
    entries, _ = build_study_worklist(TIER, rows, [evidence])

    result = freeze_study_worklist(TIER, entries, root=tmp_path)
    assert result == {
        "written": True,
        "first_freeze": True,
        "refrozen": False,
        "drifted": False,
        "added": [],
        "removed": [],
        "added_count": 0,
        "removed_count": 0,
        "dropped_adjudicated_count": 0,
        "sidecar_appended_count": 0,
        "dropped_sidecar_path": None,
        "entry_count": 1,
    }
    written = read_jsonl(tier_paths(TIER, tmp_path)["task2_study_worklist"], Task2StudyWorklistEntry)
    assert len(written) == 1
    assert written[0].state == "pending"


def test_rerun_on_unchanged_population_is_a_no_op(tmp_path):
    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows = [_row(pmcid, "Foo 2020", "included", 0)]
    entries, _ = build_study_worklist(TIER, rows, [evidence])
    path = tier_paths(TIER, tmp_path)["task2_study_worklist"]

    freeze_study_worklist(TIER, entries, root=tmp_path)
    before = path.read_text(encoding="utf-8")

    entries2, _ = build_study_worklist(TIER, rows, [evidence])
    result = freeze_study_worklist(TIER, entries2, root=tmp_path)

    assert result["drifted"] is False
    assert result["written"] is True
    assert path.read_text(encoding="utf-8") == before


def test_adjudication_fields_survive_rebuild_on_unchanged_population(tmp_path):
    pmcid = "PMC1"
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows = [_row(pmcid, "Foo 2020", "included", 0)]
    entries, _ = build_study_worklist(TIER, rows, [evidence])
    path = tier_paths(TIER, tmp_path)["task2_study_worklist"]
    freeze_study_worklist(TIER, entries, root=tmp_path)

    saved = read_jsonl(path, Task2StudyWorklistEntry)
    saved[0].state = "no_verified_pmid"
    saved[0].verified_pmids = []
    saved[0].rationale = "checked manually, not on PubMed"
    saved[0].adjudicated_by = "youki"
    saved[0].adjudicated_on = "2026-08-28"
    write_jsonl(path, saved)

    entries2, _ = build_study_worklist(TIER, rows, [evidence])
    result = freeze_study_worklist(TIER, entries2, root=tmp_path)
    assert result["drifted"] is False
    assert result["written"] is True

    reloaded = read_jsonl(path, Task2StudyWorklistEntry)
    assert reloaded[0].state == "no_verified_pmid"
    assert reloaded[0].rationale == "checked manually, not on PubMed"
    assert reloaded[0].adjudicated_by == "youki"
    assert reloaded[0].adjudicated_on == "2026-08-28"


def test_drift_without_refreeze_refuses_to_write_and_leaves_file_untouched(tmp_path):
    pmcid = "PMC1"
    evidence1 = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows1 = [_row(pmcid, "Foo 2020", "included", 0)]
    entries1, _ = build_study_worklist(TIER, rows1, [evidence1])
    path = tier_paths(TIER, tmp_path)["task2_study_worklist"]
    freeze_study_worklist(TIER, entries1, root=tmp_path)
    before = path.read_text(encoding="utf-8")

    # New population: Foo 2020 no longer qualifies (now resolved); a new
    # study Bar 2021 qualifies instead. Net: 1 added, 1 removed.
    evidence2 = _evidence(
        pmcid,
        [
            _study("Foo 2020", "included", [_ref()]),
            _study("Bar 2021", "included", [_ref()]),
        ],
    )
    rows2 = [
        _row(pmcid, "Foo 2020", "included", 0, status="resolved", resolved_pmid="999"),
        _row(pmcid, "Bar 2021", "included", 0),
    ]
    entries2, _ = build_study_worklist(TIER, rows2, [evidence2])
    result = freeze_study_worklist(TIER, entries2, root=tmp_path)

    assert result["written"] is False
    assert result["drifted"] is True
    assert result["added_count"] == 1
    assert result["removed_count"] == 1
    assert result["added"] == [(pmcid, "included", "Bar 2021")]
    assert result["removed"] == [(pmcid, "included", "Foo 2020")]
    assert path.read_text(encoding="utf-8") == before


def test_refreeze_writes_and_reports_dropped_adjudicated_rows(tmp_path):
    pmcid = "PMC1"
    evidence1 = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows1 = [_row(pmcid, "Foo 2020", "included", 0)]
    entries1, _ = build_study_worklist(TIER, rows1, [evidence1])
    path = tier_paths(TIER, tmp_path)["task2_study_worklist"]
    sidecar_path = tier_paths(TIER, tmp_path)["task2_study_worklist_dropped"]
    freeze_study_worklist(TIER, entries1, root=tmp_path)

    saved = read_jsonl(path, Task2StudyWorklistEntry)
    saved[0].state = "no_verified_pmid"
    saved[0].verified_pmids = ["777"]
    saved[0].rationale = "adjudicated"
    saved[0].adjudicated_by = "youki"
    saved[0].adjudicated_on = "2026-08-28"
    write_jsonl(path, saved)

    evidence2 = _evidence(pmcid, [_study("Bar 2021", "included", [_ref()])])
    rows2 = [_row(pmcid, "Bar 2021", "included", 0)]
    entries2, _ = build_study_worklist(TIER, rows2, [evidence2])
    result = freeze_study_worklist(TIER, entries2, root=tmp_path, refreeze=True)

    assert result["written"] is True
    assert result["refrozen"] is True
    assert result["dropped_adjudicated_count"] == 1
    assert result["dropped_sidecar_path"] == sidecar_path
    reloaded = read_jsonl(path, Task2StudyWorklistEntry)
    assert [e.study_id for e in reloaded] == ["Bar 2021"]
    assert reloaded[0].state == "pending"  # a genuinely new study, nothing to preserve

    # The dropped row's full adjudication payload survives in the sidecar --
    # not just a count.
    sidecar = read_jsonl(sidecar_path, Task2StudyWorklistEntry)
    assert len(sidecar) == 1
    assert sidecar[0].study_id == "Foo 2020"
    assert sidecar[0].state == "no_verified_pmid"
    assert sidecar[0].verified_pmids == ["777"]
    assert sidecar[0].rationale == "adjudicated"
    assert sidecar[0].adjudicated_by == "youki"
    assert sidecar[0].adjudicated_on == "2026-08-28"


def test_second_refreeze_appends_to_sidecar_rather_than_overwriting(tmp_path):
    pmcid = "PMC1"
    sidecar_path = tier_paths(TIER, tmp_path)["task2_study_worklist_dropped"]

    # First refreeze: Foo 2020 (adjudicated) drops out, Bar 2021 arrives.
    evidence1 = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows1 = [_row(pmcid, "Foo 2020", "included", 0)]
    entries1, _ = build_study_worklist(TIER, rows1, [evidence1])
    path = tier_paths(TIER, tmp_path)["task2_study_worklist"]
    freeze_study_worklist(TIER, entries1, root=tmp_path)
    saved = read_jsonl(path, Task2StudyWorklistEntry)
    saved[0].state = "no_verified_pmid"
    saved[0].rationale = "first adjudication"
    write_jsonl(path, saved)

    evidence2 = _evidence(pmcid, [_study("Bar 2021", "included", [_ref()])])
    rows2 = [_row(pmcid, "Bar 2021", "included", 0)]
    entries2, _ = build_study_worklist(TIER, rows2, [evidence2])
    freeze_study_worklist(TIER, entries2, root=tmp_path, refreeze=True)
    assert len(read_jsonl(sidecar_path, Task2StudyWorklistEntry)) == 1

    # Second refreeze: Bar 2021 (now adjudicated) drops out too.
    saved2 = read_jsonl(path, Task2StudyWorklistEntry)
    saved2[0].state = "no_verified_pmid"
    saved2[0].rationale = "second adjudication"
    write_jsonl(path, saved2)

    evidence3 = _evidence(pmcid, [_study("Baz 2022", "included", [_ref()])])
    rows3 = [_row(pmcid, "Baz 2022", "included", 0)]
    entries3, _ = build_study_worklist(TIER, rows3, [evidence3])
    result = freeze_study_worklist(TIER, entries3, root=tmp_path, refreeze=True)

    assert result["dropped_adjudicated_count"] == 1
    # Accumulated, not overwritten -- both drops are still present.
    sidecar = read_jsonl(sidecar_path, Task2StudyWorklistEntry)
    assert [e.study_id for e in sidecar] == ["Foo 2020", "Bar 2021"]
    assert sidecar[1].rationale == "second adjudication"


def test_retried_refreeze_does_not_duplicate_sidecar_rows(tmp_path):
    # Issue #17 PR #37 review, P2: the sidecar append happens BEFORE the
    # main worklist file is rewritten. If a crash happens in between, a
    # caller retries by calling freeze_study_worklist again with the same
    # inputs -- and since the main file was never rewritten, the retry sees
    # the exact same "existing" state and would recompute the identical
    # dropped-adjudicated row. That must append to the sidecar only once.
    pmcid = "PMC1"
    evidence1 = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows1 = [_row(pmcid, "Foo 2020", "included", 0)]
    entries1, _ = build_study_worklist(TIER, rows1, [evidence1])
    path = tier_paths(TIER, tmp_path)["task2_study_worklist"]
    sidecar_path = tier_paths(TIER, tmp_path)["task2_study_worklist_dropped"]
    freeze_study_worklist(TIER, entries1, root=tmp_path)

    saved = read_jsonl(path, Task2StudyWorklistEntry)
    saved[0].state = "no_verified_pmid"
    saved[0].rationale = "adjudicated"
    write_jsonl(path, saved)

    evidence2 = _evidence(pmcid, [_study("Bar 2021", "included", [_ref()])])
    rows2 = [_row(pmcid, "Bar 2021", "included", 0)]
    entries2, _ = build_study_worklist(TIER, rows2, [evidence2])

    result1 = freeze_study_worklist(TIER, entries2, root=tmp_path, refreeze=True)
    assert result1["dropped_adjudicated_count"] == 1
    assert result1["sidecar_appended_count"] == 1
    assert result1["dropped_sidecar_path"] == sidecar_path
    assert len(read_jsonl(sidecar_path, Task2StudyWorklistEntry)) == 1

    # Simulate "the crash happened before the main file was rewritten": put
    # the main file back to the pre-call state, then retry the same call.
    write_jsonl(path, saved)
    result2 = freeze_study_worklist(TIER, entries2, root=tmp_path, refreeze=True)
    assert result2["dropped_adjudicated_count"] == 1
    # Nothing was actually appended this time (the row was already there,
    # byte-identical) -- sidecar_appended_count and dropped_sidecar_path must
    # say so honestly rather than implying a fresh append.
    assert result2["sidecar_appended_count"] == 0
    assert result2["dropped_sidecar_path"] is None
    sidecar = read_jsonl(sidecar_path, Task2StudyWorklistEntry)
    assert len(sidecar) == 1  # not duplicated


def test_re_drop_of_same_study_with_different_adjudication_appends_second_row(tmp_path):
    # Issue #17 PR #37 review, P2: unlike the retry case above, a genuinely
    # different re-drop of the SAME study (re-entered the population,
    # re-adjudicated with different content, dropped again) is a distinct
    # historical record and must NOT be deduped away.
    pmcid = "PMC1"
    path = tier_paths(TIER, tmp_path)["task2_study_worklist"]
    sidecar_path = tier_paths(TIER, tmp_path)["task2_study_worklist_dropped"]

    evidence1 = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows1 = [_row(pmcid, "Foo 2020", "included", 0)]
    entries1, _ = build_study_worklist(TIER, rows1, [evidence1])
    freeze_study_worklist(TIER, entries1, root=tmp_path)
    saved = read_jsonl(path, Task2StudyWorklistEntry)
    saved[0].state = "no_verified_pmid"
    saved[0].rationale = "first adjudication"
    write_jsonl(path, saved)

    evidence2 = _evidence(pmcid, [_study("Bar 2021", "included", [_ref()])])
    rows2 = [_row(pmcid, "Bar 2021", "included", 0)]
    entries2, _ = build_study_worklist(TIER, rows2, [evidence2])
    freeze_study_worklist(TIER, entries2, root=tmp_path, refreeze=True)
    assert len(read_jsonl(sidecar_path, Task2StudyWorklistEntry)) == 1

    # Foo 2020 re-enters the population (e.g. a later resolve run reopened
    # its resolution), survives one freeze, gets adjudicated AGAIN with
    # DIFFERENT content, then drops out a second time.
    evidence3 = _evidence(
        pmcid,
        [
            _study("Foo 2020", "included", [_ref()]),
            _study("Bar 2021", "included", [_ref()]),
        ],
    )
    rows3 = [
        _row(pmcid, "Foo 2020", "included", 0),
        _row(pmcid, "Bar 2021", "included", 0),
    ]
    entries3, _ = build_study_worklist(TIER, rows3, [evidence3])
    freeze_study_worklist(TIER, entries3, root=tmp_path, refreeze=True)
    saved2 = read_jsonl(path, Task2StudyWorklistEntry)
    for entry in saved2:
        if entry.study_id == "Foo 2020":
            entry.state = "no_verified_pmid"
            entry.rationale = "second adjudication"
    write_jsonl(path, saved2)

    evidence4 = _evidence(pmcid, [_study("Bar 2021", "included", [_ref()])])
    rows4 = [_row(pmcid, "Bar 2021", "included", 0)]
    entries4, _ = build_study_worklist(TIER, rows4, [evidence4])
    result = freeze_study_worklist(TIER, entries4, root=tmp_path, refreeze=True)

    assert result["dropped_adjudicated_count"] == 1
    sidecar = read_jsonl(sidecar_path, Task2StudyWorklistEntry)
    # Both drops of Foo 2020 survive, as two distinct records.
    assert [e.study_id for e in sidecar] == ["Foo 2020", "Foo 2020"]
    assert [e.rationale for e in sidecar] == ["first adjudication", "second adjudication"]


def test_refreeze_dropping_only_pending_rows_writes_no_sidecar(tmp_path):
    pmcid = "PMC1"
    evidence1 = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    rows1 = [_row(pmcid, "Foo 2020", "included", 0)]
    entries1, _ = build_study_worklist(TIER, rows1, [evidence1])
    sidecar_path = tier_paths(TIER, tmp_path)["task2_study_worklist_dropped"]
    freeze_study_worklist(TIER, entries1, root=tmp_path)
    # Foo 2020 is left untouched -- still state == "pending".

    evidence2 = _evidence(pmcid, [_study("Bar 2021", "included", [_ref()])])
    rows2 = [_row(pmcid, "Bar 2021", "included", 0)]
    entries2, _ = build_study_worklist(TIER, rows2, [evidence2])
    result = freeze_study_worklist(TIER, entries2, root=tmp_path, refreeze=True)

    assert result["dropped_adjudicated_count"] == 0
    assert result["dropped_sidecar_path"] is None
    assert not sidecar_path.exists()


def test_refreeze_preserves_adjudication_for_surviving_studies(tmp_path):
    pmcid = "PMC1"
    evidence1 = _evidence(
        pmcid,
        [
            _study("Foo 2020", "included", [_ref()]),
            _study("Kept 2021", "included", [_ref()]),
        ],
    )
    rows1 = [
        _row(pmcid, "Foo 2020", "included", 0),
        _row(pmcid, "Kept 2021", "included", 0),
    ]
    entries1, _ = build_study_worklist(TIER, rows1, [evidence1])
    path = tier_paths(TIER, tmp_path)["task2_study_worklist"]
    freeze_study_worklist(TIER, entries1, root=tmp_path)

    saved = read_jsonl(path, Task2StudyWorklistEntry)
    for entry in saved:
        if entry.study_id == "Kept 2021":
            entry.state = "resolved_same_report"
            entry.verified_pmids = ["555"]
            entry.rationale = "confirmed via title match"
    write_jsonl(path, saved)

    # Foo 2020 drops out (now resolved); Kept 2021 survives unchanged.
    evidence2 = _evidence(
        pmcid,
        [
            _study("Foo 2020", "included", [_ref()]),
            _study("Kept 2021", "included", [_ref()]),
        ],
    )
    rows2 = [
        _row(pmcid, "Foo 2020", "included", 0, status="resolved", resolved_pmid="999"),
        _row(pmcid, "Kept 2021", "included", 0),
    ]
    entries2, _ = build_study_worklist(TIER, rows2, [evidence2])
    result = freeze_study_worklist(TIER, entries2, root=tmp_path, refreeze=True)

    assert result["dropped_adjudicated_count"] == 0  # Foo 2020 was never adjudicated
    reloaded = {e.study_id: e for e in read_jsonl(path, Task2StudyWorklistEntry)}
    assert reloaded["Kept 2021"].state == "resolved_same_report"
    assert reloaded["Kept 2021"].verified_pmids == ["555"]
    assert reloaded["Kept 2021"].rationale == "confirmed via title match"


# ---------------------------------------------------------------------------
# build_and_freeze: end-to-end I/O wiring
# ---------------------------------------------------------------------------
def test_build_and_freeze_end_to_end_then_no_op_rerun(tmp_path):
    pmcid = "PMC1"
    paths = tier_paths(TIER, tmp_path)
    evidence = _evidence(pmcid, [_study("Foo 2020", "included", [_ref()])])
    paths["task2_evidence"].mkdir(parents=True, exist_ok=True)
    (paths["task2_evidence"] / f"{pmcid}.json").write_text(
        evidence.model_dump_json(), encoding="utf-8"
    )
    append_jsonl(paths["pmid_resolution_cache"], _row(pmcid, "Foo 2020", "included", 0))

    result = build_and_freeze(TIER, root=tmp_path)
    assert result["freeze"]["written"] is True
    assert result["freeze"]["first_freeze"] is True
    assert result["summary"]["study_count"] == 1

    result2 = build_and_freeze(TIER, root=tmp_path)
    assert result2["freeze"]["drifted"] is False
    assert result2["freeze"]["written"] is True
