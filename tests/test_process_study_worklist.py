"""Tests for issue #17 study-level chunk A
(tasks/process_study_worklist.py): offline state update of
task2_study_worklist.jsonl + regeneration of task2_adjudication_queue.jsonl.

Fully offline/synthetic -- no dependency on data/, no network. Fixture
builders mirror tests/test_task2_study_worklist.py's and
tests/test_task2_adjudication_ledger.py's own conventions.
"""

from __future__ import annotations

from typing import Optional

import pytest

from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    ArticleRecord,
    ReferenceResolution,
    Task2AdjudicationLedgerEntry,
    Task2AdjudicationQueueRow,
    Task2DiscoveryCandidate,
    Task2DiscoveryRow,
    Task2PmidCandidate,
    Task2StudyClosure,
    Task2StudyWorklistEntry,
    Task2WorklistReference,
)
from cochrane_bench.tasks.discover_study_candidates import DISCOVERY_METHOD_LABEL
from cochrane_bench.tasks.process_study_worklist import (
    HUMAN_TERMINAL_STATES,
    MACHINE_RESOLVED_STATES,
    _STATE_RANK,
    build_adjudication_queue,
    compute_updated_entry,
    process_tier,
    update_worklist_entries,
)

TIER = "cc-by-nc"
TODAY = "2026-08-30"


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------
def _worklist_ref(reference_index: int = 0, **kwargs) -> Task2WorklistReference:
    defaults = dict(
        reference_index=reference_index,
        title="A Trial of X",
        authors=["Smith JA"],
        source="Journal of Tests",
        pub_year=2020,
        volume="10",
        issue="2",
        pages="100-110",
        doi=None,
        candidate_pmids=[],
    )
    defaults.update(kwargs)
    return Task2WorklistReference(**defaults)


def _entry(
    study_id: str = "Foo 2020",
    kind: str = "included",
    references: Optional[list[Task2WorklistReference]] = None,
    state: str = "pending",
    verified_pmids: Optional[list[str]] = None,
    rationale: str = "",
    adjudicated_by: str = "",
    adjudicated_on: str = "",
    pmcid: str = "PMC1",
    stratum: str = "B",
    exclusion_reason: str = "",
    tier: str = TIER,
) -> Task2StudyWorklistEntry:
    return Task2StudyWorklistEntry(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        stratum=stratum,
        exclusion_reason=exclusion_reason,
        references=references if references is not None else [_worklist_ref()],
        state=state,
        verified_pmids=verified_pmids or [],
        rationale=rationale,
        adjudicated_by=adjudicated_by,
        adjudicated_on=adjudicated_on,
    )


def _resolution_row(
    pmcid: str = "PMC1",
    study_id: str = "Foo 2020",
    kind: str = "included",
    reference_index: int = 0,
    status: str = "unresolved",
    resolved_pmid: Optional[str] = None,
    method: str = "",
    candidates: Optional[list[Task2PmidCandidate]] = None,
    tier: str = TIER,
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
        method=method,
        candidates=candidates or [],
        unresolved_reason="no_match_found" if status == "unresolved" else "",
    )


def _ledger_entry(
    pmcid: str = "PMC1",
    study_id: str = "Foo 2020",
    kind: str = "included",
    pmid: str = "999",
    relation: str = "same_report",
    rationale: str = "confirmed by hand",
    adjudicated_by: str = "reviewer_a",
    adjudicated_on: str = "2026-08-20",
    tier: str = TIER,
) -> Task2AdjudicationLedgerEntry:
    return Task2AdjudicationLedgerEntry(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        pmid=pmid,
        relation=relation,
        rationale=rationale,
        adjudicated_by=adjudicated_by,
        adjudicated_on=adjudicated_on,
    )


def _candidate(
    method: str = "title_year",
    candidate_pmid: str = "111",
    verified: bool = False,
    reject_reason: str = "",
) -> Task2PmidCandidate:
    return Task2PmidCandidate(
        method=method, candidate_pmid=candidate_pmid, verified=verified, reject_reason=reject_reason
    )


def _record(pmid: str = "111", **kwargs) -> ArticleRecord:
    defaults = dict(
        pmid=pmid,
        title="Record Title",
        journal="Journal X",
        pub_year=2020,
        authors=["Smith J", "Doe A", "Lee K", "Extra Author"],
        doi="10.1/y",
        volume="10",
        first_page="100",
    )
    defaults.update(kwargs)
    return ArticleRecord(**defaults)


def _discovery_candidate(pmid: str = "333", verify_accepted: bool = False, reject_reason: str = "") -> Task2DiscoveryCandidate:
    return Task2DiscoveryCandidate(pmid=pmid, verify_accepted=verify_accepted, reject_reason=reject_reason)


def _discovery_row(
    pmcid: str = "PMC1",
    study_id: str = "Foo 2020",
    kind: str = "included",
    reference_index: int = 0,
    outcome: str = "no_hits",
    query_version: int = 1,
    candidates: Optional[list[Task2DiscoveryCandidate]] = None,
    tier: str = TIER,
) -> Task2DiscoveryRow:
    return Task2DiscoveryRow(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        reference_index=reference_index,
        query_version=query_version,
        searched_on="2026-08-30",
        outcome=outcome,
        queries=["dummy query"],
        candidates=candidates or [],
    )


# ---------------------------------------------------------------------------
# pending -> candidate_found
# ---------------------------------------------------------------------------
def test_pending_to_candidate_found_from_frozen_snapshot():
    entry = _entry(references=[_worklist_ref(candidate_pmids=["111"])])
    updated = compute_updated_entry(entry, [], [], TODAY)
    assert updated is not entry
    assert updated.state == "candidate_found"
    assert updated.adjudicated_on == TODAY


def test_pending_to_candidate_found_from_live_cache_only():
    # Frozen snapshot has no candidates -- only the LIVE cache row does.
    entry = _entry(references=[_worklist_ref(candidate_pmids=[])])
    cache_rows = [_resolution_row(candidates=[_candidate(candidate_pmid="222")])]
    updated = compute_updated_entry(entry, [], cache_rows, TODAY)
    assert updated.state == "candidate_found"


def test_pending_stays_pending_with_no_signal():
    entry = _entry()
    updated = compute_updated_entry(entry, [], [], TODAY)
    assert updated is entry
    assert updated.state == "pending"


# ---------------------------------------------------------------------------
# pending -> resolved_same_report (cache)
# ---------------------------------------------------------------------------
def test_pending_to_resolved_same_report_from_cache():
    entry = _entry(verified_pmids=["555"])
    cache_rows = [_resolution_row(status="resolved", resolved_pmid="777", method="title_year")]
    updated = compute_updated_entry(entry, [], cache_rows, TODAY)
    assert updated.state == "resolved_same_report"
    # union with the row's existing verified_pmids, not a replacement.
    assert updated.verified_pmids == ["555", "777"]
    assert updated.rationale == "title_year"
    assert updated.adjudicated_by == "machine:resolve-task2-pmids"
    assert updated.adjudicated_on == TODAY


def test_cache_resolved_rationale_lists_multiple_methods():
    entry = _entry(
        references=[_worklist_ref(reference_index=0), _worklist_ref(reference_index=1)]
    )
    cache_rows = [
        _resolution_row(reference_index=0, status="resolved", resolved_pmid="1", method="doi"),
        _resolution_row(
            reference_index=1, status="resolved", resolved_pmid="2", method="citation_matcher"
        ),
    ]
    updated = compute_updated_entry(entry, [], cache_rows, TODAY)
    assert updated.rationale == "citation_matcher, doi"  # sorted, deterministic
    assert updated.verified_pmids == ["1", "2"]


# ---------------------------------------------------------------------------
# Ledger reflection
# ---------------------------------------------------------------------------
def test_ledger_same_report_relation_sets_resolved_same_report():
    entry = _entry()
    ledger_rows = [_ledger_entry(pmid="999", relation="same_report")]
    updated = compute_updated_entry(entry, ledger_rows, [], TODAY)
    assert updated.state == "resolved_same_report"
    assert updated.verified_pmids == ["999"]
    assert updated.adjudicated_by == "reviewer_a"
    assert updated.adjudicated_on == "2026-08-20"  # the LEDGER's own date, not today
    assert updated.rationale == "confirmed by hand"


def test_ledger_only_other_report_relation_sets_other_report_state():
    entry = _entry()
    ledger_rows = [_ledger_entry(pmid="999", relation="same_study_other_report")]
    updated = compute_updated_entry(entry, ledger_rows, [], TODAY)
    assert updated.state == "resolved_same_study_other_report"


def test_ledger_any_same_report_wins_over_other_report():
    entry = _entry()
    ledger_rows = [
        _ledger_entry(pmid="111", relation="same_study_other_report", adjudicated_on="2026-08-19"),
        _ledger_entry(pmid="222", relation="same_report", adjudicated_on="2026-08-21"),
    ]
    updated = compute_updated_entry(entry, ledger_rows, [], TODAY)
    assert updated.state == "resolved_same_report"


def test_ledger_verified_pmids_are_union_not_replacement():
    entry = _entry(verified_pmids=["555"])
    ledger_rows = [_ledger_entry(pmid="999")]
    updated = compute_updated_entry(entry, ledger_rows, [], TODAY)
    assert updated.verified_pmids == ["555", "999"]


def test_ledger_multiple_entries_rationale_names_representative_and_count():
    entry = _entry()
    ledger_rows = [
        _ledger_entry(pmid="111", adjudicated_on="2026-08-19", rationale="first"),
        _ledger_entry(pmid="222", adjudicated_on="2026-08-15", rationale="second"),
    ]
    updated = compute_updated_entry(entry, ledger_rows, [], TODAY)
    # Representative = earliest adjudicated_on -> the "222" row ("second").
    assert updated.adjudicated_on == "2026-08-15"
    assert updated.rationale == "second (+1 more ledger entries)"
    assert set(updated.verified_pmids) == {"111", "222"}


def test_ledger_takes_precedence_over_cache_when_both_present():
    entry = _entry()
    ledger_rows = [_ledger_entry(pmid="999", relation="same_study_other_report")]
    cache_rows = [_resolution_row(status="resolved", resolved_pmid="777", method="title_year")]
    updated = compute_updated_entry(entry, ledger_rows, cache_rows, TODAY)
    assert updated.state == "resolved_same_study_other_report"
    assert updated.verified_pmids == ["999"]  # cache's 777 never enters -- ledger branch only


# ---------------------------------------------------------------------------
# Human ownership gate -- and its one exception, the ledger branch
# (2026-08-30, issue #17 review point 2).
# ---------------------------------------------------------------------------
def test_human_direct_row_without_ledger_entry_is_never_touched():
    """A row a human wrote directly, with NO ledger entry for its study, hits
    the no-ledger path -- the ownership gate (`_is_machine_owned`) still
    applies exactly as before and returns the row unchanged regardless of
    what the cache says."""
    entry = _entry(
        state="no_verified_pmid",
        rationale="checked by hand, not on PubMed",
        adjudicated_by="youkiti",
        adjudicated_on="2026-08-01",
    )
    cache_rows = [_resolution_row(status="resolved", resolved_pmid="777")]
    updated = compute_updated_entry(entry, [], cache_rows, TODAY)
    assert updated is entry
    assert updated.state == "no_verified_pmid"
    assert updated.rationale == "checked by hand, not on PubMed"
    assert updated.adjudicated_by == "youkiti"
    assert updated.adjudicated_on == "2026-08-01"


def test_human_terminal_state_survives_a_ledger_entry_via_monotonicity_not_the_gate():
    """A human-set rank-3 terminal state (here `no_verified_pmid`) is still
    left unchanged when a ledger entry arrives for its study -- but as of
    2026-08-30 that protection comes from the monotonicity guard
    (`_STATE_RANK`: rank 3 > the ledger target's rank 2), NOT from the
    ownership gate, because the ledger branch is now exempt from that gate
    (see `test_ledger_branch_updates_a_previously_ledger_resolved_row_with_a_second_entry`
    below for the case where it is NOT protected). This replaces the old
    `test_human_row_is_never_touched`, which asserted the same outcome but
    attributed it to the ownership gate -- that reasoning no longer holds."""
    entry = _entry(
        state="no_verified_pmid",
        rationale="checked by hand, not on PubMed",
        adjudicated_by="youkiti",
        adjudicated_on="2026-08-01",
    )
    ledger_rows = [_ledger_entry(pmid="999")]
    cache_rows = [_resolution_row(status="resolved", resolved_pmid="777")]
    updated = compute_updated_entry(entry, ledger_rows, cache_rows, TODAY)
    assert updated is entry
    assert updated.state == "no_verified_pmid"
    assert updated.rationale == "checked by hand, not on PubMed"
    assert updated.adjudicated_by == "youkiti"
    assert updated.adjudicated_on == "2026-08-01"


def test_ledger_entry_does_not_downgrade_a_human_ambiguous_state():
    """Same monotonicity protection as above, exercised on `ambiguous`
    specifically (the issue brief calls this state out by name alongside
    `no_verified_pmid`/`insufficient_metadata`)."""
    entry = _entry(
        state="ambiguous",
        rationale="conflicting reports, needs a second reviewer",
        adjudicated_by="youkiti",
        adjudicated_on="2026-08-01",
    )
    ledger_rows = [_ledger_entry(pmid="999")]
    updated = compute_updated_entry(entry, ledger_rows, [], TODAY)
    assert updated is entry
    assert updated.state == "ambiguous"


def test_ledger_branch_updates_a_previously_ledger_resolved_row_with_a_second_entry():
    """The scenario this fix exists for: a row already resolved via the
    ledger (so `adjudicated_by` carries a human's name, not "machine:...")
    must still pick up a SECOND, later ledger entry for the same study on the
    next run -- verified_pmids grows by union. Before this fix, the ownership
    gate fired first and this row -- indistinguishable from an untouchable
    human row -- would never see the second entry."""
    entry = _entry(
        state="resolved_same_report",
        verified_pmids=["999"],
        rationale="confirmed by hand",
        adjudicated_by="reviewer_a",
        adjudicated_on="2026-08-20",
    )
    ledger_rows = [
        _ledger_entry(pmid="999", adjudicated_on="2026-08-20", rationale="confirmed by hand"),
        _ledger_entry(
            pmid="1234",
            adjudicated_on="2026-08-25",
            rationale="second look, other report",
            adjudicated_by="reviewer_b",
        ),
    ]
    updated = compute_updated_entry(entry, ledger_rows, [], TODAY)
    assert updated is not entry
    assert updated.verified_pmids == ["1234", "999"]


def test_machine_prefixed_row_remains_machine_owned():
    entry = _entry(
        state="candidate_found",
        adjudicated_by="machine:process-study-worklist",
        references=[_worklist_ref(candidate_pmids=["111"])],
    )
    cache_rows = [_resolution_row(status="resolved", resolved_pmid="777", method="title_year")]
    updated = compute_updated_entry(entry, [], cache_rows, TODAY)
    assert updated.state == "resolved_same_report"


# ---------------------------------------------------------------------------
# Monotonicity
# ---------------------------------------------------------------------------
def test_candidate_found_does_not_revert_to_pending_when_candidates_disappear():
    # Frozen snapshot never had candidates (only the LIVE cache did, on an
    # earlier run) -- this run's cache no longer carries any.
    entry = _entry(state="candidate_found", references=[_worklist_ref(candidate_pmids=[])])
    updated = compute_updated_entry(entry, [], [], TODAY)
    assert updated is entry
    assert updated.state == "candidate_found"


def test_resolved_does_not_downgrade_to_candidate_found():
    entry = _entry(
        state="resolved_same_report",
        verified_pmids=["777"],
        rationale="title_year",
        adjudicated_by="machine:resolve-task2-pmids",
        adjudicated_on="2026-08-25",
        references=[_worklist_ref(candidate_pmids=["111"])],
    )
    # No ledger, no resolved cache row this time -- only a lingering candidate.
    updated = compute_updated_entry(entry, [], [], TODAY)
    assert updated is entry
    assert updated.state == "resolved_same_report"


def test_resolved_same_report_can_be_relabeled_by_a_later_ledger_entry():
    # Same "resolved" tier, so this is a relabel, not a downgrade -- allowed.
    entry = _entry(
        state="resolved_same_report",
        verified_pmids=["777"],
        adjudicated_by="machine:resolve-task2-pmids",
    )
    ledger_rows = [_ledger_entry(pmid="999", relation="same_study_other_report")]
    updated = compute_updated_entry(entry, ledger_rows, [], TODAY)
    assert updated.state == "resolved_same_study_other_report"
    assert updated.verified_pmids == ["777", "999"]


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------
def test_second_call_with_unchanged_inputs_is_a_no_op():
    entry = _entry()
    cache_rows = [_resolution_row(status="resolved", resolved_pmid="777", method="title_year")]
    first = compute_updated_entry(entry, [], cache_rows, TODAY)
    assert first is not entry
    second = compute_updated_entry(first, [], cache_rows, "2026-09-15")  # even a later "today"
    assert second is first  # untouched -- no re-stamp of adjudicated_on


def test_update_worklist_entries_reports_transitions_and_state_counts():
    pending_entry = _entry(study_id="A")
    already_resolved = _entry(
        study_id="B",
        state="resolved_same_report",
        verified_pmids=["1"],
        adjudicated_by="machine:resolve-task2-pmids",
    )
    entries = [pending_entry, already_resolved]
    cache_rows = [_resolution_row(study_id="A", status="resolved", resolved_pmid="2", method="doi")]
    updated, summary = update_worklist_entries(entries, [], cache_rows, TODAY)
    assert summary["changed_count"] == 1
    assert summary["transitions"] == {"pending->resolved_same_report": 1}
    assert summary["state_counts"] == {"resolved_same_report": 2}
    assert [e.study_id for e in updated] == ["A", "B"]  # order preserved


# ---------------------------------------------------------------------------
# Never derives the human-only terminal states.
# ---------------------------------------------------------------------------
def test_machine_never_derives_no_verified_pmid_or_insufficient_metadata():
    scenarios = [
        ([], [], []),
        ([], [_resolution_row(status="resolved", resolved_pmid="1", method="doi")], []),
        ([_ledger_entry(pmid="1")], [], []),
        ([], [], [_worklist_ref(candidate_pmids=["1"])]),
    ]
    for ledger_rows, cache_rows, refs in scenarios:
        entry = _entry(references=refs or [_worklist_ref()])
        updated = compute_updated_entry(entry, ledger_rows, cache_rows, TODAY)
        assert updated.state not in ("no_verified_pmid", "insufficient_metadata")


# ---------------------------------------------------------------------------
# Adjudication queue: edge-driven generation
# ---------------------------------------------------------------------------
def test_queue_edge_survives_for_still_unresolved_reference_of_a_resolved_study():
    entry = _entry(
        state="resolved_same_report",
        adjudicated_by="machine:resolve-task2-pmids",
        references=[
            _worklist_ref(reference_index=0),
            _worklist_ref(reference_index=1, candidate_pmids=["222"]),
        ],
    )
    cache_rows = [
        _resolution_row(reference_index=0, status="resolved", resolved_pmid="111"),
        _resolution_row(reference_index=1, status="unresolved"),
    ]
    queue = build_adjudication_queue([entry], cache_rows, {})
    assert [r.reference_index for r in queue] == [1]
    assert queue[0].candidate_pmid == "222"


def test_queue_skips_reference_already_resolved_in_live_cache():
    entry = _entry(references=[_worklist_ref(reference_index=0, candidate_pmids=["111"])])
    cache_rows = [_resolution_row(reference_index=0, status="resolved", resolved_pmid="111")]
    queue = build_adjudication_queue([entry], cache_rows, {})
    assert queue == []


def test_queue_candidates_are_union_of_frozen_snapshot_and_live_cache():
    entry = _entry(references=[_worklist_ref(reference_index=0, candidate_pmids=["111"])])
    cache_rows = [
        _resolution_row(
            reference_index=0,
            candidates=[_candidate(candidate_pmid="222", method="title_year")],
        )
    ]
    queue = build_adjudication_queue([entry], cache_rows, {})
    assert {r.candidate_pmid for r in queue} == {"111", "222"}
    frozen_only = next(r for r in queue if r.candidate_pmid == "111")
    live_candidate = next(r for r in queue if r.candidate_pmid == "222")
    # A candidate that exists ONLY in the frozen snapshot carries no method
    # attribution -- that information is only ever live in the cache.
    assert frozen_only.proposed_by_methods == []
    assert live_candidate.proposed_by_methods == ["title_year"]


def test_queue_reject_reasons_aggregated_and_deduplicated():
    entry = _entry(references=[_worklist_ref(reference_index=0)])
    cache_rows = [
        _resolution_row(
            reference_index=0,
            candidates=[
                _candidate(candidate_pmid="111", method="title_year", reject_reason="year mismatch"),
                _candidate(candidate_pmid="111", method="title_words", reject_reason="year mismatch"),
                _candidate(candidate_pmid="111", method="doi", reject_reason="author mismatch"),
            ],
        )
    ]
    queue = build_adjudication_queue([entry], cache_rows, {})
    assert len(queue) == 1
    assert queue[0].proposed_by_methods == ["doi", "title_words", "title_year"]
    assert queue[0].reject_reasons == ["author mismatch", "year mismatch"]


def test_queue_efetch_snapshot_joined_when_present_else_empty():
    entry = _entry(
        references=[_worklist_ref(reference_index=0, candidate_pmids=["111", "222"])]
    )
    cache_rows = [_resolution_row(reference_index=0)]
    records = {"111": _record(pmid="111", title="Real Title", authors=["A", "B", "C", "D"])}
    queue = build_adjudication_queue([entry], cache_rows, records)
    by_pmid = {r.candidate_pmid: r for r in queue}
    assert by_pmid["111"].record_title == "Real Title"
    assert by_pmid["111"].record_authors == ["A", "B", "C", "D"]  # full list, not truncated
    assert by_pmid["222"].record_title == ""
    assert by_pmid["222"].record_doi is None


def test_queue_joins_collective_authors_alongside_authors():
    entry = _entry(references=[_worklist_ref(reference_index=0, candidate_pmids=["111"])])
    cache_rows = [_resolution_row(reference_index=0)]
    records = {
        "111": _record(pmid="111", authors=[], collective_authors=["Some Study Group"])
    }
    queue = build_adjudication_queue([entry], cache_rows, records)
    row = queue[0]
    assert row.record_authors == []
    assert row.record_collective_authors == ["Some Study Group"]


def test_machine_resolved_and_human_terminal_states_derived_from_state_rank():
    # review_app/adjudication.py imports these two constants rather than
    # hardcoding its own copy of the state vocabulary -- this pins them to
    # _STATE_RANK so a new state added there is caught here too.
    assert MACHINE_RESOLVED_STATES == {
        s for s, r in _STATE_RANK.items() if r == 2
    } == {"resolved_same_report", "resolved_same_study_other_report"}
    assert HUMAN_TERMINAL_STATES == {
        s for s, r in _STATE_RANK.items() if r == 3
    } == {"ambiguous", "insufficient_metadata", "no_verified_pmid"}


def test_queue_is_sorted_deterministically():
    entry_b = _entry(
        pmcid="PMC1",
        study_id="Zeta",
        kind="included",
        references=[_worklist_ref(reference_index=0, candidate_pmids=["9", "1"])],
    )
    entry_a = _entry(
        pmcid="PMC1",
        study_id="Alpha",
        kind="excluded",
        references=[_worklist_ref(reference_index=0, candidate_pmids=["3"])],
    )
    cache_rows = [
        _resolution_row(study_id="Zeta", reference_index=0),
        _resolution_row(study_id="Alpha", kind="excluded", reference_index=0),
    ]
    queue = build_adjudication_queue([entry_b, entry_a], cache_rows, {})
    assert [(r.study_id, r.kind, r.candidate_pmid) for r in queue] == [
        ("Alpha", "excluded", "3"),
        ("Zeta", "included", "1"),
        ("Zeta", "included", "9"),
    ]


# ---------------------------------------------------------------------------
# process_tier: end-to-end I/O wiring + idempotency at the file level
# ---------------------------------------------------------------------------
def test_process_tier_end_to_end_and_second_run_is_byte_identical(tmp_path):
    paths = tier_paths(TIER, tmp_path)
    entry = _entry(
        references=[
            _worklist_ref(reference_index=0),
            _worklist_ref(reference_index=1, candidate_pmids=["222"]),
        ]
    )
    write_jsonl(paths["task2_study_worklist"], [entry])
    append_jsonl(
        paths["pmid_resolution_cache"],
        _resolution_row(reference_index=0, status="resolved", resolved_pmid="111", method="doi"),
    )
    append_jsonl(paths["pmid_resolution_cache"], _resolution_row(reference_index=1, status="unresolved"))
    append_jsonl(paths["efetch_record_cache"], _record(pmid="222"))

    summary1 = process_tier(TIER, root=tmp_path)
    assert summary1["state_counts"] == {"resolved_same_report": 1}
    assert summary1["queue_row_count"] == 1  # reference 1's candidate "222"
    assert summary1["queue_pmid_count"] == 1

    worklist_bytes_1 = paths["task2_study_worklist"].read_bytes()
    queue_bytes_1 = paths["task2_adjudication_queue"].read_bytes()

    summary2 = process_tier(TIER, root=tmp_path)
    assert summary2["changed_count"] == 0

    assert paths["task2_study_worklist"].read_bytes() == worklist_bytes_1
    assert paths["task2_adjudication_queue"].read_bytes() == queue_bytes_1

    reloaded = read_jsonl(paths["task2_study_worklist"], Task2StudyWorklistEntry)
    assert reloaded[0].state == "resolved_same_report"
    assert reloaded[0].verified_pmids == ["111"]

    queue = read_jsonl(paths["task2_adjudication_queue"], Task2AdjudicationQueueRow)
    assert len(queue) == 1
    assert queue[0].candidate_pmid == "222"
    assert queue[0].record_journal == "Journal X"


def test_process_tier_raises_if_worklist_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="build-task2-study-worklist"):
        process_tier(TIER, root=tmp_path)


def test_process_tier_ignores_task2_study_closure_file(tmp_path):
    """A study closure (schemas.Task2StudyClosure) is a study-level terminal
    determination that is deliberately NEVER folded back into
    task2_study_worklist.jsonl's own `state` column -- see that model's
    docstring and tasks/task2_study_status.py, where a closure's effect
    actually surfaces. process_tier's two outputs (the worklist file and the
    adjudication queue) must be byte-for-byte identical whether or not a
    closure file exists for this tier."""
    paths = tier_paths(TIER, tmp_path)
    entry = _entry(
        references=[
            _worklist_ref(reference_index=0),
            _worklist_ref(reference_index=1, candidate_pmids=["222"]),
        ]
    )
    write_jsonl(paths["task2_study_worklist"], [entry])
    append_jsonl(
        paths["pmid_resolution_cache"],
        _resolution_row(reference_index=0, status="resolved", resolved_pmid="111", method="doi"),
    )
    append_jsonl(paths["pmid_resolution_cache"], _resolution_row(reference_index=1, status="unresolved"))
    append_jsonl(paths["efetch_record_cache"], _record(pmid="222"))

    process_tier(TIER, root=tmp_path)
    worklist_bytes_without = paths["task2_study_worklist"].read_bytes()
    queue_bytes_without = paths["task2_adjudication_queue"].read_bytes()

    append_jsonl(
        paths["task2_study_closure"],
        Task2StudyClosure(
            pmcid=entry.pmcid,
            tier=TIER,
            study_id=entry.study_id,
            kind=entry.kind,
            reason="no_verified_pmid",
            rationale="Every known candidate was rejected; nothing else found.",
            search_attestations=["PubMed title phrase", "author + journal"],
            adjudicated_by="reviewer_a",
            adjudicated_on="2026-08-31",
        ),
    )
    # Re-seed the worklist/cache exactly as before (process_tier already
    # rewrote the worklist file above) so this second run starts from the
    # SAME inputs as the first, differing only by the closure file's
    # existence.
    write_jsonl(paths["task2_study_worklist"], [entry])

    process_tier(TIER, root=tmp_path)
    assert paths["task2_study_worklist"].read_bytes() == worklist_bytes_without
    assert paths["task2_adjudication_queue"].read_bytes() == queue_bytes_without


# ---------------------------------------------------------------------------
# Issue #17 study-level chunk B: discovery candidates as a third source --
# state transitions, queue rows, and verifier_accepted propagation.
# ---------------------------------------------------------------------------
def test_pending_to_candidate_found_from_discovery_only():
    # Frozen snapshot and live cache both carry no candidates -- only a
    # discovery row does. Discovery is triage material, but a lead is still
    # a lead: this must still push pending -> candidate_found (never further
    # -- see the next test).
    entry = _entry(references=[_worklist_ref(candidate_pmids=[])])
    discovery_rows = [_discovery_row(outcome="candidates_found", candidates=[_discovery_candidate()])]
    updated = compute_updated_entry(entry, [], [], TODAY, discovery_rows)
    assert updated is not entry
    assert updated.state == "candidate_found"


def test_discovery_alone_never_resolves_a_study():
    # A discovery candidate, even a verify_accepted one, must never move a
    # study past candidate_found -- discovery NEVER auto-adopts (module
    # docstring). Only the resolution cache or the ledger can reach
    # resolved_*.
    entry = _entry()
    discovery_rows = [
        _discovery_row(outcome="candidates_found", candidates=[_discovery_candidate(verify_accepted=True)])
    ]
    updated = compute_updated_entry(entry, [], [], TODAY, discovery_rows)
    assert updated.state == "candidate_found"


def test_discovery_no_hits_row_does_not_advance_state():
    entry = _entry()
    discovery_rows = [_discovery_row(outcome="no_hits", candidates=[])]
    updated = compute_updated_entry(entry, [], [], TODAY, discovery_rows)
    assert updated is entry
    assert updated.state == "pending"


def test_update_worklist_entries_threads_discovery_rows_by_study():
    pending_entry = _entry(study_id="A", pmcid="PMC1")
    other_entry = _entry(study_id="B", pmcid="PMC1")
    entries = [pending_entry, other_entry]
    # Only study A's discovery row carries a candidate -- study B must stay
    # pending, proving the grouping is per-study, not a blanket signal.
    discovery_rows = [
        _discovery_row(pmcid="PMC1", study_id="A", outcome="candidates_found", candidates=[_discovery_candidate()])
    ]
    updated, summary = update_worklist_entries(entries, [], [], TODAY, discovery_rows)
    by_id = {e.study_id: e for e in updated}
    assert by_id["A"].state == "candidate_found"
    assert by_id["B"].state == "pending"
    assert summary["transitions"] == {"pending->candidate_found": 1}


# ---------------------------------------------------------------------------
# Adjudication queue: discovery candidates folded in alongside the cache's.
# ---------------------------------------------------------------------------
def test_queue_includes_discovery_only_candidate():
    entry = _entry(references=[_worklist_ref(reference_index=0)])
    discovery_rows = [
        _discovery_row(
            reference_index=0,
            outcome="candidates_found",
            candidates=[_discovery_candidate(pmid="333", verify_accepted=False, reject_reason="year mismatch")],
        )
    ]
    queue = build_adjudication_queue([entry], [], {}, discovery_rows)
    assert len(queue) == 1
    assert queue[0].candidate_pmid == "333"
    assert queue[0].proposed_by_methods == [DISCOVERY_METHOD_LABEL]
    assert queue[0].reject_reasons == ["year mismatch"]
    assert queue[0].verifier_accepted is False


def test_queue_discovery_and_cache_candidates_are_unioned():
    entry = _entry(references=[_worklist_ref(reference_index=0)])
    cache_rows = [
        _resolution_row(
            reference_index=0,
            candidates=[_candidate(candidate_pmid="111", method="title_year")],
        )
    ]
    discovery_rows = [
        _discovery_row(reference_index=0, outcome="candidates_found", candidates=[_discovery_candidate(pmid="333")])
    ]
    queue = build_adjudication_queue([entry], cache_rows, {}, discovery_rows)
    assert {r.candidate_pmid for r in queue} == {"111", "333"}
    cache_only = next(r for r in queue if r.candidate_pmid == "111")
    discovery_only = next(r for r in queue if r.candidate_pmid == "333")
    assert cache_only.proposed_by_methods == ["title_year"]
    assert discovery_only.proposed_by_methods == [DISCOVERY_METHOD_LABEL]


def test_queue_same_pmid_from_both_sources_merges_methods():
    entry = _entry(references=[_worklist_ref(reference_index=0)])
    cache_rows = [
        _resolution_row(
            reference_index=0,
            candidates=[_candidate(candidate_pmid="333", method="title_words", verified=False)],
        )
    ]
    discovery_rows = [
        _discovery_row(
            reference_index=0,
            outcome="candidates_found",
            candidates=[_discovery_candidate(pmid="333", verify_accepted=False)],
        )
    ]
    queue = build_adjudication_queue([entry], cache_rows, {}, discovery_rows)
    assert len(queue) == 1
    assert queue[0].proposed_by_methods == [DISCOVERY_METHOD_LABEL, "title_words"]


def test_queue_verifier_accepted_true_from_cache_verified_flag():
    entry = _entry(references=[_worklist_ref(reference_index=0)])
    cache_rows = [
        _resolution_row(
            reference_index=0,
            candidates=[_candidate(candidate_pmid="111", method="doi", verified=True)],
        )
    ]
    queue = build_adjudication_queue([entry], cache_rows, {}, [])
    assert queue[0].verifier_accepted is True


def test_queue_verifier_accepted_true_from_discovery_verify_accepted_flag():
    entry = _entry(references=[_worklist_ref(reference_index=0)])
    discovery_rows = [
        _discovery_row(
            reference_index=0,
            outcome="candidates_found",
            candidates=[_discovery_candidate(pmid="333", verify_accepted=True)],
        )
    ]
    queue = build_adjudication_queue([entry], [], {}, discovery_rows)
    assert queue[0].verifier_accepted is True


def test_queue_verifier_accepted_true_when_either_source_accepts():
    # Cache rejects this pmid, discovery accepts it -- the union must still
    # read as accepted (a candidate independently confirmed by either route
    # is a priority signal either way).
    entry = _entry(references=[_worklist_ref(reference_index=0)])
    cache_rows = [
        _resolution_row(
            reference_index=0,
            candidates=[_candidate(candidate_pmid="333", method="title_words", verified=False)],
        )
    ]
    discovery_rows = [
        _discovery_row(
            reference_index=0,
            outcome="candidates_found",
            candidates=[_discovery_candidate(pmid="333", verify_accepted=True)],
        )
    ]
    queue = build_adjudication_queue([entry], cache_rows, {}, discovery_rows)
    assert len(queue) == 1
    assert queue[0].verifier_accepted is True


def test_queue_discovery_candidates_suppressed_once_reference_resolved():
    entry = _entry(references=[_worklist_ref(reference_index=0)])
    cache_rows = [_resolution_row(reference_index=0, status="resolved", resolved_pmid="111")]
    discovery_rows = [
        _discovery_row(reference_index=0, outcome="candidates_found", candidates=[_discovery_candidate(pmid="333")])
    ]
    queue = build_adjudication_queue([entry], cache_rows, {}, discovery_rows)
    assert queue == []


def test_queue_default_discovery_rows_matches_prior_behaviour():
    # build_adjudication_queue called the old way (no discovery_rows arg at
    # all) must behave exactly as before this feature existed.
    entry = _entry(references=[_worklist_ref(reference_index=0, candidate_pmids=["111"])])
    queue = build_adjudication_queue([entry], [], {})
    assert len(queue) == 1
    assert queue[0].candidate_pmid == "111"
    assert queue[0].verifier_accepted is False


# ---------------------------------------------------------------------------
# process_tier: discovery file is optional and gets folded in end-to-end.
# ---------------------------------------------------------------------------
def test_process_tier_folds_in_discovery_candidates(tmp_path):
    paths = tier_paths(TIER, tmp_path)
    entry = _entry(references=[_worklist_ref(reference_index=0)])
    write_jsonl(paths["task2_study_worklist"], [entry])
    append_jsonl(
        paths["study_worklist_discovery"],
        _discovery_row(
            reference_index=0,
            outcome="candidates_found",
            candidates=[_discovery_candidate(pmid="333", verify_accepted=True)],
        ),
    )

    summary = process_tier(TIER, root=tmp_path)

    assert summary["state_counts"] == {"candidate_found": 1}
    assert summary["queue_row_count"] == 1

    queue = read_jsonl(paths["task2_adjudication_queue"], Task2AdjudicationQueueRow)
    assert queue[0].candidate_pmid == "333"
    assert queue[0].proposed_by_methods == [DISCOVERY_METHOD_LABEL]
    assert queue[0].verifier_accepted is True

    reloaded = read_jsonl(paths["task2_study_worklist"], Task2StudyWorklistEntry)
    assert reloaded[0].state == "candidate_found"


def test_process_tier_with_no_discovery_file_is_unchanged(tmp_path):
    # No study_worklist_discovery.jsonl at all for this tier -- process_tier
    # must behave exactly as it did before this feature existed (missing-file
    # read_jsonl convention: empty list, not an error). This is
    # test_process_tier_end_to_end_and_second_run_is_byte_identical's own
    # setup, which never writes a discovery file, re-asserted here to name
    # the guarantee explicitly for this feature.
    paths = tier_paths(TIER, tmp_path)
    entry = _entry(references=[_worklist_ref(reference_index=0, candidate_pmids=["111"])])
    write_jsonl(paths["task2_study_worklist"], [entry])
    assert not paths["study_worklist_discovery"].exists()

    summary = process_tier(TIER, root=tmp_path)

    assert summary["state_counts"] == {"candidate_found": 1}
    queue = read_jsonl(paths["task2_adjudication_queue"], Task2AdjudicationQueueRow)
    assert queue[0].candidate_pmid == "111"
    assert queue[0].proposed_by_methods == []


# ---------------------------------------------------------------------------
# CLI regression test (review fix): process-study-worklist's read-only
# "effective study status" summary table must not double-report a
# ledger+closure conflict -- a study with a ledger-confirmed PMID must never
# be counted as "no_verified_pmid" just because a (data-corruption) closure
# also exists for it. cli/main.py's own process_study_worklist_cmd is what
# this test drives (via CliRunner), not process_tier/effective_study_status
# themselves (already covered above / in tests/test_task2_study_status.py) --
# this is specifically about the CLI's own aggregation loop.
# ---------------------------------------------------------------------------
def test_cli_effective_status_table_does_not_double_count_conflict(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import rich.table as rich_table_module

    from cochrane_bench.cli.main import app

    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))

    entry = _entry(
        study_id="Conflicted 2020",
        state="candidate_found",
        references=[_worklist_ref(reference_index=0)],
    )
    paths = tier_paths(TIER, tmp_path)
    write_jsonl(paths["task2_study_worklist"], [entry])
    append_jsonl(
        paths["task2_adjudication_ledger"],
        Task2AdjudicationLedgerEntry(
            pmcid=entry.pmcid,
            tier=TIER,
            study_id=entry.study_id,
            kind=entry.kind,
            pmid="12345678",
            relation="same_report",
            rationale="all fields match",
            adjudicated_by="youkiti",
            adjudicated_on="2026-08-31",
        ),
    )
    append_jsonl(
        paths["task2_study_closure"],
        Task2StudyClosure(
            pmcid=entry.pmcid,
            tier=TIER,
            study_id=entry.study_id,
            kind=entry.kind,
            reason="no_verified_pmid",
            rationale="every known candidate rejected; nothing else found",
            search_attestations=["PubMed title phrase"],
            adjudicated_by="youkiti",
            adjudicated_on="2026-08-31",
        ),
    )

    # (table_title, row) pairs -- several tables get printed by this one
    # command (worklist state, transitions, effective study status,
    # closures by reason), so rows must be scoped to the SPECIFIC table
    # under test rather than checked as one flat pool: "closures by reason"
    # legitimately shows "no_verified_pmid": 1 for this study too (the
    # closure row itself genuinely has that reason on file) -- that is NOT
    # the double-count this test guards against; only the "effective study
    # status" table's own bucketing is.
    added_rows: list = []
    original_add_row = rich_table_module.Table.add_row

    def _record_add_row(self, *renderables, **kwargs):
        added_rows.append((self.title, tuple(renderables)))
        return original_add_row(self, *renderables, **kwargs)

    monkeypatch.setattr(rich_table_module.Table, "add_row", _record_add_row)

    runner = CliRunner()
    result = runner.invoke(app, ["process-study-worklist", "--tier", TIER])
    assert result.exit_code == 0, result.output

    status_title = f"effective study status — {TIER}"
    status_rows = [row for title, row in added_rows if title == status_title]

    # The conflicted study must NOT appear under "no_verified_pmid" in the
    # EFFECTIVE STATUS table -- that would silently claim "no verified
    # PMID" for a study that in fact has a ledger-confirmed one.
    assert ("no_verified_pmid", "1") not in status_rows
    # It IS counted, exactly once, under its own dedicated bucket, in THAT
    # SAME table.
    assert ("[red]conflict (ledger+closure)[/red]", "1") in status_rows

    # The printed stale/conflict/orphan summary line still reports the
    # conflict too -- this is a separate, non-table signal, not itself the
    # double-count this test guards against.
    assert "conflict=1" in result.output


# ---------------------------------------------------------------------------
# Integration test (2026-08-31 owner-review fixes): proves the two fixes
# actually mesh -- discover_study_candidates.py no longer skipping a CLOSED
# study's references, and effective_study_status's
# known_candidate_pmids-based staleness for insufficient_metadata/ambiguous.
# Discovery itself is not driven here (no fake network session) -- a
# Task2DiscoveryRow is written directly, since the piece under test is what
# happens AFTER a discovery candidate exists for a closed study, not
# discovery's own network/query mechanics (already covered in
# tests/test_discover_study_candidates.py).
# ---------------------------------------------------------------------------
def test_discovery_candidate_for_closed_study_flows_through_to_stale_and_actionable(tmp_path):
    paths = tier_paths(TIER, tmp_path)
    entry = _entry(state="pending", references=[_worklist_ref(reference_index=0, candidate_pmids=[])])
    write_jsonl(paths["task2_study_worklist"], [entry])

    # The study was closed with NO candidates known at all -- the common
    # shape for a candidate-zero pending study.
    closure = Task2StudyClosure(
        pmcid=entry.pmcid,
        tier=TIER,
        study_id=entry.study_id,
        kind=entry.kind,
        reason="insufficient_metadata",
        rationale="Title/authors too sparse to search at the time.",
        search_attestations=["PubMed title phrase"],
        known_candidate_pmids=[],
        adjudicated_by="reviewer_a",
        adjudicated_on="2026-08-31",
    )
    append_jsonl(paths["task2_study_closure"], closure)

    # A later discovery run (e.g. after a parser fix recovers the title)
    # surfaces a brand-new candidate for the study's only reference -- the
    # discovery-no-longer-skips-closed-studies fix is what lets this row
    # exist for a CLOSED study at all.
    append_jsonl(
        paths["study_worklist_discovery"],
        _discovery_row(
            reference_index=0,
            outcome="candidates_found",
            query_version=1,
            candidates=[_discovery_candidate(pmid="555", verify_accepted=True)],
        ),
    )

    summary = process_tier(TIER, root=tmp_path)
    # process_tier itself is untouched by either fix -- the worklist row's
    # own `state` updates normally (pending -> candidate_found) from the new
    # discovery candidate, same as it always has.
    assert summary["state_counts"] == {"candidate_found": 1}

    queue = read_jsonl(paths["task2_adjudication_queue"], Task2AdjudicationQueueRow)
    # It got into the queue at all -- proves discovery was not skipped for
    # this CLOSED study.
    assert [row.candidate_pmid for row in queue] == ["555"]

    from cochrane_bench.tasks.task2_study_status import effective_study_status

    reloaded_entry = read_jsonl(paths["task2_study_worklist"], Task2StudyWorklistEntry)[0]
    status = effective_study_status(reloaded_entry, queue, [], [], closure)
    # "555" is absent from known_candidate_pmids ([]) -- reads as new, so
    # the closure goes stale.
    assert status["closed"] is True
    assert status["closure_stale"] is True
    assert status["actionable"] is True
