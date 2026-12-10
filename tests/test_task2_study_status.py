"""Tests for tasks/task2_study_status.py -- the single place that projects a
study's EFFECTIVE status from its frozen worklist row, queue edges, ledger
rows, rejection rows, and (optional) closure.

Fully offline/pure -- effective_study_status/orphan_closures/_sort_rank take
already-loaded models, no I/O. load_status_inputs (the one I/O function) is
exercised separately via tmp_path, mirroring tests/test_task2_candidate_rejection.py's
convention.
"""

from __future__ import annotations

from cochrane_bench.corpus.manifest import write_jsonl
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    Task2AdjudicationLedgerEntry,
    Task2AdjudicationQueueRow,
    Task2CandidateRejection,
    Task2StudyClosure,
    Task2StudyWorklistEntry,
    Task2WorklistReference,
)
from cochrane_bench.tasks.task2_study_status import (
    _sort_rank,
    effective_study_status,
    load_status_inputs,
    orphan_closures,
)

TIER = "cc-by"


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------
def _ref(index=0, **overrides):
    base = dict(
        reference_index=index,
        title="Effect of X on Y",
        authors=["Smith JD"],
        source="Lancet",
        pub_year=2020,
        volume="12",
        pages="151-9",
        doi="10.1000/abc",
        unresolved_reason="no_match_found",
        candidate_pmids=[],
    )
    base.update(overrides)
    return Task2WorklistReference(**base)


def _entry(study_id="Smith 2020", kind="included", state="pending", refs=None, **overrides):
    base = dict(
        pmcid="PMC1",
        tier=TIER,
        study_id=study_id,
        kind=kind,
        stratum="A",
        state=state,
        references=refs if refs is not None else [_ref()],
    )
    base.update(overrides)
    return Task2StudyWorklistEntry(**base)


def _queue_row(study_id, pmid, verifier_accepted=False, **overrides):
    base = dict(
        pmcid="PMC1",
        tier=TIER,
        study_id=study_id,
        kind="included",
        stratum="A",
        reference_index=0,
        title="Effect of X on Y",
        authors=["Smith JD"],
        source="Lancet",
        pub_year=2020,
        volume="12",
        pages="151-9",
        doi="10.1000/abc",
        candidate_pmid=pmid,
        verifier_accepted=verifier_accepted,
    )
    base.update(overrides)
    return Task2AdjudicationQueueRow(**base)


def _ledger_row(study_id, pmid, **overrides):
    base = dict(
        pmcid="PMC1",
        tier=TIER,
        study_id=study_id,
        kind="included",
        pmid=pmid,
        relation="same_report",
        rationale="all fields match",
        adjudicated_by="youkiti",
        adjudicated_on="2026-08-30",
    )
    base.update(overrides)
    return Task2AdjudicationLedgerEntry(**base)


def _rejection_row(study_id, pmid, **overrides):
    base = dict(
        pmcid="PMC1",
        tier=TIER,
        study_id=study_id,
        kind="included",
        pmid=pmid,
        rationale="different population, not this study",
        adjudicated_by="youkiti",
        adjudicated_on="2026-08-30",
    )
    base.update(overrides)
    return Task2CandidateRejection(**base)


def _closure(study_id="Smith 2020", reason="no_verified_pmid", **overrides):
    base = dict(
        pmcid="PMC1",
        tier=TIER,
        study_id=study_id,
        kind="included",
        reason=reason,
        rationale="every known candidate rejected; nothing else found",
        search_attestations=["PubMed title phrase", "author + journal"],
        adjudicated_by="youkiti",
        adjudicated_on="2026-08-30",
    )
    base.update(overrides)
    return Task2StudyClosure(**base)


# ---------------------------------------------------------------------------
# _sort_rank -- unchanged semantics (moved verbatim from
# review_app/adjudication.py).
# ---------------------------------------------------------------------------
def test_sort_rank_human_terminal_state_wins():
    assert _sort_rank("ambiguous", n_pending_edges=1, has_pending_accepted=True, adjudicated=False) == 3


def test_sort_rank_pending_accepted_is_rank_0():
    assert _sort_rank("pending", n_pending_edges=1, has_pending_accepted=True, adjudicated=False) == 0


def test_sort_rank_pending_edges_no_accept_is_rank_1():
    assert _sort_rank("pending", n_pending_edges=1, has_pending_accepted=False, adjudicated=False) == 1


def test_sort_rank_nothing_pending_untouched_is_rank_2():
    assert _sort_rank("pending", n_pending_edges=0, has_pending_accepted=False, adjudicated=False) == 2


def test_sort_rank_adjudicated_with_nothing_pending_is_rank_3():
    assert _sort_rank("candidate_found", n_pending_edges=0, has_pending_accepted=False, adjudicated=True) == 3


def test_sort_rank_machine_resolved_state_is_rank_3():
    assert (
        _sort_rank("resolved_same_report", n_pending_edges=0, has_pending_accepted=False, adjudicated=False)
        == 3
    )


# ---------------------------------------------------------------------------
# effective_study_status -- no closure at all: must reproduce exactly the
# pre-closure sort_rank/actionable/adjudicated behavior (the same five
# scenarios tests/test_adjudication_helpers.py already pins at the
# build_adjudication_worklist layer).
# ---------------------------------------------------------------------------
def test_no_closure_pending_accepted_edge_is_rank_0():
    entry = _entry(state="resolved_same_report")
    edges = [_queue_row("Smith 2020", "999", verifier_accepted=True)]
    status = effective_study_status(entry, edges, [], [], None)
    assert status["sort_rank"] == 0
    assert status["actionable"] is True
    assert status["closed"] is False
    assert status["closure_stale"] is False
    assert status["conflict"] is False
    assert status["effective_state"] == "resolved_same_report"


def test_no_closure_ledger_covering_pending_edge_is_rank_3():
    entry = _entry(state="resolved_same_report")
    edges = [_queue_row("Smith 2020", "999", verifier_accepted=True)]
    ledger = [_ledger_row("Smith 2020", "999")]
    status = effective_study_status(entry, edges, ledger, [], None)
    assert status["sort_rank"] == 3
    assert status["actionable"] is False
    assert status["adjudicated"] is True


def test_no_closure_human_terminal_worklist_state_is_never_actionable():
    entry = _entry(state="ambiguous")
    edges = [_queue_row("Smith 2020", "999", verifier_accepted=True)]
    status = effective_study_status(entry, edges, [], [], None)
    assert status["sort_rank"] == 3
    assert status["actionable"] is False


def test_no_closure_plain_pending_study_ranks_2():
    entry = _entry(state="pending")
    status = effective_study_status(entry, [], [], [], None)
    assert status["sort_rank"] == 2
    assert status["actionable"] is True
    assert status["pending_edges"] == []


# ---------------------------------------------------------------------------
# closure present, no ledger -- the study becomes rank 3/non-actionable
# unless the closure is stale.
# ---------------------------------------------------------------------------
def test_closure_no_verified_pmid_with_all_candidates_rejected_is_closed_rank_3():
    entry = _entry(state="candidate_found")
    edges = [_queue_row("Smith 2020", "111")]
    rejections = [_rejection_row("Smith 2020", "111")]
    closure = _closure(reason="no_verified_pmid")
    status = effective_study_status(entry, edges, [], rejections, closure)
    assert status["closed"] is True
    assert status["closure_stale"] is False
    assert status["sort_rank"] == 3
    assert status["actionable"] is False
    assert status["effective_state"] == "no_verified_pmid"


def test_closure_no_verified_pmid_stale_when_new_pending_edge_appears():
    # The closure's premise -- "every known candidate rejected" -- no longer
    # holds once a NEW candidate (unrejected) shows up on the queue. The
    # study must become actionable again, ranked by the plain rule.
    entry = _entry(state="candidate_found")
    edges = [
        _queue_row("Smith 2020", "111"),  # rejected, settled
        _queue_row("Smith 2020", "222", reference_index=1, verifier_accepted=True),  # new, pending
    ]
    rejections = [_rejection_row("Smith 2020", "111")]
    closure = _closure(reason="no_verified_pmid")
    status = effective_study_status(entry, edges, [], rejections, closure)
    assert status["closed"] is True
    assert status["closure_stale"] is True
    # Stale -> treated as if not closed: ranked by the plain rule. A
    # verifier-accepted pending edge exists, so rank 0 (not 1) -- see
    # effective_study_status's own docstring for this rule.
    assert status["sort_rank"] == 0
    assert status["actionable"] is True
    # effective_state still reports the closure's reason -- staleness is a
    # SEPARATE warning flag, not a reason to suppress the label.
    assert status["effective_state"] == "no_verified_pmid"


def test_closure_no_verified_pmid_stale_without_verifier_accepted_is_rank_1():
    entry = _entry(state="candidate_found")
    edges = [
        _queue_row("Smith 2020", "111"),
        _queue_row("Smith 2020", "222", reference_index=1, verifier_accepted=False),
    ]
    rejections = [_rejection_row("Smith 2020", "111")]
    closure = _closure(reason="no_verified_pmid")
    status = effective_study_status(entry, edges, [], rejections, closure)
    assert status["closure_stale"] is True
    assert status["sort_rank"] == 1
    assert status["actionable"] is True


def test_no_verified_pmid_ignores_known_candidate_pmids_stays_strict():
    # 2026-08-31 fix (issue #17 owner review): no_verified_pmid's staleness
    # rule is deliberately NOT known_candidate_pmids-based (unlike the two
    # reasons below) -- ANY pending edge is stale, even one that WAS already
    # in known_candidate_pmids at closure time. Guards against a hand-edited
    # rejection row disappearing and staleness silently going undetected.
    entry = _entry(state="candidate_found")
    edges = [_queue_row("Smith 2020", "222", verifier_accepted=True)]  # pending
    closure = _closure(reason="no_verified_pmid", known_candidate_pmids=["222"])
    status = effective_study_status(entry, edges, [], [], closure)
    assert status["closure_stale"] is True


# ---------------------------------------------------------------------------
# insufficient_metadata / ambiguous staleness (2026-08-31 fix, issue #17
# owner review): NEITHER reason claims "every candidate was rejected" (see
# review_app/app.py's post_adjudication_close -- neither requires settling
# every known candidate to close). A pending edge the closure ALREADY knew
# about (Task2StudyClosure.known_candidate_pmids, the machine-observed
# snapshot taken at closure time) must NOT flip it stale; only a candidate
# that showed up AFTER closure can. Three cases per reason: (a) a known
# candidate staying unsettled does not go stale, (b) a genuinely new
# candidate (absent from known_candidate_pmids) does, (c) an empty
# known_candidate_pmids (legacy row, or zero queue edges at closure time)
# means every pending candidate reads as new. Written as two fully separate
# test groups (never a shared parametrization) mirroring
# effective_study_status's own two independent, deliberately-not-merged
# code branches for these reasons.
# ---------------------------------------------------------------------------
def test_insufficient_metadata_known_candidate_pending_is_not_stale():
    entry = _entry(state="candidate_found")
    edges = [_queue_row("Smith 2020", "222", verifier_accepted=True)]  # pending, but KNOWN
    closure = _closure(reason="insufficient_metadata", known_candidate_pmids=["222"])
    status = effective_study_status(entry, edges, [], [], closure)
    assert status["closed"] is True
    assert status["closure_stale"] is False
    assert status["sort_rank"] == 3
    assert status["actionable"] is False
    assert status["effective_state"] == "insufficient_metadata"


def test_insufficient_metadata_new_candidate_pending_is_stale():
    entry = _entry(
        state="candidate_found",
        refs=[_ref(index=0), _ref(index=1)],
    )
    edges = [
        _queue_row("Smith 2020", "111", reference_index=0),  # known, still pending -- not new
        _queue_row("Smith 2020", "222", reference_index=1, verifier_accepted=True),  # NOT known -- new
    ]
    closure = _closure(reason="insufficient_metadata", known_candidate_pmids=["111"])
    status = effective_study_status(entry, edges, [], [], closure)
    assert status["closure_stale"] is True
    # Stale -> treated as if not closed: ranked by the plain rule (same
    # mechanics as no_verified_pmid's own stale case).
    assert status["sort_rank"] == 0
    assert status["actionable"] is True


def test_insufficient_metadata_empty_known_candidates_is_conservative():
    # Legacy row (predates known_candidate_pmids) or a study with zero
    # queue edges at closure time -- an EMPTY known_candidate_pmids means
    # every pending candidate reads as new, per that field's own
    # conservative-default docstring.
    entry = _entry(state="candidate_found")
    edges = [_queue_row("Smith 2020", "222")]  # pending
    closure = _closure(reason="insufficient_metadata", known_candidate_pmids=[])
    status = effective_study_status(entry, edges, [], [], closure)
    assert status["closure_stale"] is True


def test_ambiguous_known_candidate_pending_is_not_stale():
    entry = _entry(state="candidate_found")
    edges = [_queue_row("Smith 2020", "222", verifier_accepted=True)]
    closure = _closure(reason="ambiguous", known_candidate_pmids=["222"])
    status = effective_study_status(entry, edges, [], [], closure)
    assert status["closed"] is True
    assert status["closure_stale"] is False
    assert status["sort_rank"] == 3
    assert status["actionable"] is False
    assert status["effective_state"] == "ambiguous"


def test_ambiguous_new_candidate_pending_is_stale():
    entry = _entry(
        state="candidate_found",
        refs=[_ref(index=0), _ref(index=1)],
    )
    edges = [
        _queue_row("Smith 2020", "111", reference_index=0),
        _queue_row("Smith 2020", "222", reference_index=1, verifier_accepted=True),
    ]
    closure = _closure(reason="ambiguous", known_candidate_pmids=["111"])
    status = effective_study_status(entry, edges, [], [], closure)
    assert status["closure_stale"] is True
    assert status["sort_rank"] == 0
    assert status["actionable"] is True


def test_ambiguous_empty_known_candidates_is_conservative():
    entry = _entry(state="candidate_found")
    edges = [_queue_row("Smith 2020", "222")]
    closure = _closure(reason="ambiguous", known_candidate_pmids=[])
    status = effective_study_status(entry, edges, [], [], closure)
    assert status["closure_stale"] is True


def test_closure_with_zero_edges_is_closed_rank_3():
    # The common case for the 458 zero-candidate pending studies: a closure
    # with no queue edges at all must still close the study.
    entry = _entry(state="pending")
    closure = _closure(reason="no_verified_pmid")
    status = effective_study_status(entry, [], [], [], closure)
    assert status["closed"] is True
    assert status["closure_stale"] is False  # no pending edges -> not stale
    assert status["sort_rank"] == 3
    assert status["actionable"] is False


# ---------------------------------------------------------------------------
# Ledger vs. closure precedence + conflict reporting.
# ---------------------------------------------------------------------------
def test_ledger_wins_over_closure_for_ranking():
    # A (data-corruption) state where both a ledger row and a closure exist
    # for the same study -- the ledger must win for ranking, exactly as if
    # no closure existed.
    entry = _entry(state="candidate_found")
    ledger = [_ledger_row("Smith 2020", "111")]
    closure = _closure(reason="no_verified_pmid")
    status = effective_study_status(entry, [], ledger, [], closure)
    assert status["adjudicated"] is True
    assert status["sort_rank"] == 3  # same as the no-closure adjudicated case
    assert status["conflict"] is True  # but the contradiction is still reported


def test_no_conflict_when_only_one_of_ledger_or_closure_exists():
    entry = _entry(state="candidate_found")
    ledger_only = effective_study_status(entry, [], [_ledger_row("Smith 2020", "111")], [], None)
    assert ledger_only["conflict"] is False
    closure_only = effective_study_status(entry, [], [], [], _closure())
    assert closure_only["conflict"] is False


def test_conflict_reported_even_when_closure_is_stale():
    entry = _entry(state="candidate_found")
    edges = [_queue_row("Smith 2020", "222", verifier_accepted=True)]  # unsettled -> stale
    ledger = [_ledger_row("Smith 2020", "111")]
    closure = _closure(reason="no_verified_pmid")
    status = effective_study_status(entry, edges, ledger, [], closure)
    assert status["conflict"] is True
    assert status["closure_stale"] is True
    # Ledger still wins for ranking regardless of staleness.
    assert status["sort_rank"] == 0  # pending verifier-accepted edge, unsettled


# ---------------------------------------------------------------------------
# effective_state -- vocabulary and precedence.
# ---------------------------------------------------------------------------
def test_effective_state_is_closure_reason_when_closed():
    entry = _entry(state="candidate_found")
    status = effective_study_status(entry, [], [], [], _closure(reason="insufficient_metadata"))
    assert status["effective_state"] == "insufficient_metadata"


def test_effective_state_is_worklist_state_when_not_closed():
    entry = _entry(state="candidate_found")
    status = effective_study_status(entry, [], [], [], None)
    assert status["effective_state"] == "candidate_found"


# ---------------------------------------------------------------------------
# orphan_closures
# ---------------------------------------------------------------------------
def test_orphan_closures_flags_closure_with_no_matching_worklist_entry():
    entries = [_entry(study_id="Smith 2020")]
    closures = [_closure(study_id="Smith 2020"), _closure(study_id="Ghost 1999")]
    orphans = orphan_closures(entries, closures)
    assert [c.study_id for c in orphans] == ["Ghost 1999"]


def test_orphan_closures_empty_when_every_closure_matches():
    entries = [_entry(study_id="Smith 2020")]
    closures = [_closure(study_id="Smith 2020")]
    assert orphan_closures(entries, closures) == []


def test_orphan_closures_empty_input():
    assert orphan_closures([], []) == []


# ---------------------------------------------------------------------------
# load_status_inputs -- the one I/O function.
# ---------------------------------------------------------------------------
def test_load_status_inputs_empty_when_no_files(tmp_path):
    inputs = load_status_inputs(TIER, root=tmp_path)
    assert inputs["entries"] == []
    assert inputs["edges_by_study"] == {}
    assert inputs["ledger_by_study"] == {}
    assert inputs["rejection_by_study"] == {}
    assert inputs["closure_by_study"] == {}
    assert inputs["closures"] == []


def test_load_status_inputs_reads_and_groups_every_file(tmp_path):
    paths = tier_paths(TIER, root=tmp_path)
    entry = _entry(study_id="Smith 2020")
    write_jsonl(paths["task2_study_worklist"], [entry])
    write_jsonl(paths["task2_adjudication_queue"], [_queue_row("Smith 2020", "111")])
    write_jsonl(paths["task2_adjudication_ledger"], [_ledger_row("Smith 2020", "222")])
    write_jsonl(paths["task2_candidate_rejection"], [_rejection_row("Smith 2020", "333")])
    write_jsonl(paths["task2_study_closure"], [_closure(study_id="Jones 2020", reason="ambiguous")])

    inputs = load_status_inputs(TIER, root=tmp_path)
    key = ("PMC1", "included", "Smith 2020")
    assert [e.study_id for e in inputs["entries"]] == ["Smith 2020"]
    assert [r.candidate_pmid for r in inputs["edges_by_study"][key]] == ["111"]
    assert [r.pmid for r in inputs["ledger_by_study"][key]] == ["222"]
    assert [r.pmid for r in inputs["rejection_by_study"][key]] == ["333"]
    # This closure is for a DIFFERENT study ("Jones 2020") -- an orphan.
    jones_key = ("PMC1", "included", "Jones 2020")
    assert inputs["closure_by_study"][jones_key].reason == "ambiguous"
    assert key not in inputs["closure_by_study"]
    assert len(orphan_closures(inputs["entries"], inputs["closures"])) == 1
