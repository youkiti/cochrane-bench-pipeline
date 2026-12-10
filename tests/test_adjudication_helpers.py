"""review_app/adjudication.py's pure helpers + offline builders.

Deliberately independent of the 'review' extra: nothing here imports fastapi,
so these run in the core CI environment (unlike tests/test_review_app.py,
which drives the HTTP endpoints and importorskips fastapi).
"""

from __future__ import annotations

import pytest

from cochrane_bench.corpus.manifest import write_jsonl
from cochrane_bench.paths import tier_paths
from cochrane_bench.review_app import adjudication as adj
from cochrane_bench.schemas import (
    ArticleRecord,
    Task2AdjudicationLedgerEntry,
    Task2AdjudicationQueueRow,
    Task2CandidateRejection,
    Task2StudyClosure,
    Task2StudyWorklistEntry,
    Task2WorklistReference,
)


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


# ---------------------------------------------------------------- flag rules


_LONG_TITLE = "Effect of early postoperative mobilization on recovery"  # >=30 chars, see _TITLE_PREFIX_MIN_LEN


def _flags(**overrides):
    base = dict(
        ref_title=_LONG_TITLE,
        ref_authors=["Smith JD"],
        ref_source="Lancet",
        ref_year=2020,
        ref_volume="12",
        ref_pages="151-9",
        ref_doi="10.1000/abc",
        rec_title=_LONG_TITLE + ".",  # PubMed trailing period
        rec_authors=["Smith JD", "Jones A"],
        rec_journal="Lancet",
        rec_year=2020,
        rec_volume="12",
        rec_first_page="151",
        rec_doi="https://doi.org/10.1000/ABC",
    )
    base.update(overrides)
    return adj.field_match_flags(**base)


def test_all_fields_match_despite_pubmed_formatting():
    # Trailing period, page-range abbreviation, DOI URL prefix/case -- the
    # exact formatting differences CLAUDE.md documents as never matching
    # byte-for-byte -- must all still read as "match".
    flags = _flags()
    assert flags == {
        "title": adj.FLAG_MATCH,
        "author": adj.FLAG_MATCH,
        "journal": adj.FLAG_MATCH,
        "year": adj.FLAG_MATCH,
        "volume": adj.FLAG_MATCH,
        "pages": adj.FLAG_MATCH,
        "doi": adj.FLAG_MATCH,
    }


def test_year_off_by_one_is_close_not_diff():
    assert _flags(rec_year=2021)["year"] == adj.FLAG_CLOSE
    assert _flags(rec_year=2023)["year"] == adj.FLAG_DIFF


def test_missing_side_is_missing_not_diff():
    flags = _flags(rec_title="", rec_year=None, rec_volume="", rec_doi=None)
    assert flags["title"] == adj.FLAG_MISSING
    assert flags["year"] == adj.FLAG_MISSING
    assert flags["volume"] == adj.FLAG_MISSING
    assert flags["doi"] == adj.FLAG_MISSING


def test_different_title_is_diff():
    assert (
        _flags(rec_title="A completely unrelated randomized trial of Z")["title"]
        == adj.FLAG_DIFF
    )


def test_title_prefix_is_close():
    # PubMed appends a collective-author group name to the title.
    flags = _flags(rec_title=_LONG_TITLE + " the COLLABORATIVE group.")
    assert flags["title"] == adj.FLAG_CLOSE


def test_short_title_prefix_is_not_close():
    # _TITLE_PREFIX_MIN_LEN guard (mirrors
    # resolve_task2_pmids._BIBLIOGRAPHIC_PREFIX_MIN_LEN): a short, generic
    # title must not trivially prefix-match an unrelated longer one just
    # because it happens to be a textual prefix.
    flags = _flags(
        ref_title="Letter",
        rec_title="Letter to the editor regarding vaccine effectiveness",
    )
    assert flags["title"] == adj.FLAG_DIFF


def test_title_prefix_min_len_matches_the_pipeline_constant_it_mirrors():
    # adjudication.py deliberately hardcodes its own copy rather than
    # importing resolve_task2_pmids (a heavy module this app doesn't
    # otherwise need) -- this test exists purely to catch the two constants
    # drifting apart if the pipeline's value ever changes.
    from cochrane_bench.tasks.resolve_task2_pmids import _BIBLIOGRAPHIC_PREFIX_MIN_LEN

    assert adj._TITLE_PREFIX_MIN_LEN == _BIBLIOGRAPHIC_PREFIX_MIN_LEN


def test_first_author_elsewhere_in_list_is_close():
    flags = _flags(rec_authors=["Jones A", "Smith JD"])
    assert flags["author"] == adj.FLAG_CLOSE


def test_auto_rationale_mentions_signals_and_skips_missing():
    flags = _flags(rec_year=2021, rec_volume="", rec_journal="BMJ")
    text = adj.auto_rationale(flags)
    assert "title match" in text
    assert "year near-match" in text
    assert "journal MISMATCH" in text
    assert "volume" not in text  # missing on one side -> not a signal


def test_is_valid_pmid():
    assert adj.is_valid_pmid("38531658")
    assert not adj.is_valid_pmid("")
    assert not adj.is_valid_pmid("10.1000/abc")
    assert not adj.is_valid_pmid("PMC123")


def test_is_valid_pmid_rejects_trailing_newline():
    # Python's `$` in the regex matches just before a trailing newline, so
    # `.match()` used to accept this; `.fullmatch()` must not.
    assert not adj.is_valid_pmid("123\n")


def test_normalize_doi_removes_internal_whitespace():
    # Delegates to data_io.cochrane_data_package.normalize_doi -- the corpus
    # has DOIs with a stray internal space, e.g.
    # '10.1016/ S2213-2600(21)00022-9' (see that function's docstring).
    flags = _flags(
        ref_doi="10.1016/s2213-2600(21)00022-9",
        rec_doi="10.1016/ S2213-2600(21)00022-9",
    )
    assert flags["doi"] == adj.FLAG_MATCH


# ------------------------------------------------------------ fixture corpus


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


def _entry(study_id, kind="included", state="pending", refs=None, **overrides):
    base = dict(
        pmcid="PMC1",
        tier="cc-by",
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
        tier="cc-by",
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
        record_title="Effect of X on Y.",
        record_journal="Lancet",
        record_year=2020,
        record_volume="12",
        record_first_page="151",
        record_authors=["Smith JD"],
        record_doi="10.1000/abc",
    )
    base.update(overrides)
    return Task2AdjudicationQueueRow(**base)


def _seed(
    tier="cc-by",
    entries=(),
    queue_rows=(),
    ledger_rows=(),
    rejection_rows=(),
    closure_rows=(),
):
    paths = tier_paths(tier)
    write_jsonl(paths["task2_study_worklist"], list(entries))
    write_jsonl(paths["task2_adjudication_queue"], list(queue_rows))
    if ledger_rows:
        write_jsonl(paths["task2_adjudication_ledger"], list(ledger_rows))
    if rejection_rows:
        write_jsonl(paths["task2_candidate_rejection"], list(rejection_rows))
    if closure_rows:
        write_jsonl(paths["task2_study_closure"], list(closure_rows))


def _ledger_row(study_id, pmid, **overrides):
    base = dict(
        pmcid="PMC1",
        tier="cc-by",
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
        tier="cc-by",
        study_id=study_id,
        kind="included",
        pmid=pmid,
        rationale="different population, not this study",
        adjudicated_by="youkiti",
        adjudicated_on="2026-08-30",
    )
    base.update(overrides)
    return Task2CandidateRejection(**base)


def _closure_row(study_id, reason="no_verified_pmid", **overrides):
    base = dict(
        pmcid="PMC1",
        tier="cc-by",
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


# --------------------------------------------------------- worklist builder


def test_build_adjudication_worklist_empty_when_no_files(data_root):
    result = adj.build_adjudication_worklist("cc-by")
    assert result["total_count"] == 0
    assert result["studies"] == []


def test_build_adjudication_worklist_orders_by_priority(data_root):
    _seed(
        entries=[
            _entry("Pending 2020"),
            _entry("Accepted 2020", state="candidate_found"),
            _entry("Candidates 2020", state="candidate_found"),
            _entry("Done 2020", state="resolved_same_report"),
        ],
        queue_rows=[
            _queue_row("Accepted 2020", "111", verifier_accepted=True),
            _queue_row("Candidates 2020", "222"),
        ],
        ledger_rows=[_ledger_row("Adjudicated 2020", pmid="333")],
    )
    result = adj.build_adjudication_worklist("cc-by")
    order = [s["study_id"] for s in result["studies"]]
    # verifier-accepted first, then plain candidates, then pending, then done.
    assert order == ["Accepted 2020", "Candidates 2020", "Pending 2020", "Done 2020"]
    by_id = {s["study_id"]: s for s in result["studies"]}
    assert by_id["Accepted 2020"]["has_verifier_accepted"] is True
    assert by_id["Candidates 2020"]["n_queue_edges"] == 1
    assert result["adjudicated_count"] == 0  # ledger row's study not in worklist
    assert result["with_candidates_count"] == 2


def test_worklist_adjudicated_comes_from_ledger_not_state(data_root):
    # A verdict saved seconds ago must show up before the next
    # process-study-worklist run updates the entry's state.
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[_queue_row("Smith 2020", "111")],
        ledger_rows=[_ledger_row("Smith 2020", "111")],
    )
    result = adj.build_adjudication_worklist("cc-by")
    study = result["studies"][0]
    assert study["adjudicated"] is True
    assert study["ledger_pmids"] == ["111"]
    assert study["sort_rank"] == 3
    assert result["adjudicated_count"] == 1


# ------------------------------------------------- sort_rank / actionable
#
# Task2AdjudicationQueueRow's own docstring designs the queue so a study
# already resolved via one reference still surfaces OTHER, still-unresolved
# references' candidates -- these five cases pin the ranking that keeps
# those pending edges visible instead of hiding them behind "already
# resolved"/"already adjudicated".


def test_machine_resolved_study_with_pending_accepted_edge_is_actionable(data_root):
    # (a) resolved via one reference; a DIFFERENT reference's
    # verifier-accepted candidate is still pending (no ledger row covers it).
    _seed(
        entries=[_entry("Smith 2020", state="resolved_same_report")],
        queue_rows=[_queue_row("Smith 2020", "999", verifier_accepted=True)],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["sort_rank"] == 0
    assert study["actionable"] is True


def test_ledger_covering_the_pending_edge_stops_being_actionable(data_root):
    # (b) same study as above, once a ledger row confirms that exact
    # candidate PMID -- nothing pending remains.
    _seed(
        entries=[_entry("Smith 2020", state="resolved_same_report")],
        queue_rows=[_queue_row("Smith 2020", "999", verifier_accepted=True)],
        ledger_rows=[_ledger_row("Smith 2020", "999")],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["sort_rank"] == 3
    assert study["actionable"] is False


def test_human_terminal_state_is_never_actionable_despite_pending_edges(data_root):
    # (c) a human explicitly closed this study -- its existing candidates
    # were already seen, so it must not resurface regardless of the queue.
    _seed(
        entries=[_entry("Smith 2020", state="ambiguous")],
        queue_rows=[_queue_row("Smith 2020", "999", verifier_accepted=True)],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["sort_rank"] == 3
    assert study["actionable"] is False


def test_adjudicated_study_stays_actionable_via_a_different_pending_edge(data_root):
    # (d) one reference already confirmed via the ledger; a DIFFERENT
    # reference's verifier-accepted candidate is still pending.
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[
            _queue_row("Smith 2020", "111"),  # covered by the ledger row below
            _queue_row("Smith 2020", "999", verifier_accepted=True, reference_index=1),
        ],
        ledger_rows=[_ledger_row("Smith 2020", "111")],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["adjudicated"] is True
    assert study["sort_rank"] == 0
    assert study["actionable"] is True


def test_plain_pending_study_no_candidates_ranks_2(data_root):
    # (e) untouched, nothing queued yet -- manual search from scratch.
    _seed(entries=[_entry("Smith 2020", state="pending")])
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["sort_rank"] == 2
    assert study["actionable"] is True
    assert study["n_pending_edges"] == 0


# ------------------------------------------------------- candidate rejection


def test_rejected_pmid_is_removed_from_pending_edges(data_root):
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[_queue_row("Smith 2020", "999", verifier_accepted=True)],
        rejection_rows=[_rejection_row("Smith 2020", "999")],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["n_pending_edges"] == 0
    assert study["rejected_pmids"] == ["999"]
    assert study["n_rejected_edges"] == 1
    # A rejection is not a confirmation -- it must never flip `adjudicated`
    # (that comes from the ledger only).
    assert study["adjudicated"] is False


def test_all_candidates_rejected_true_only_when_every_pending_edge_is_rejected(data_root):
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[
            _queue_row("Smith 2020", "111"),
            _queue_row("Smith 2020", "222", reference_index=1),
        ],
        rejection_rows=[_rejection_row("Smith 2020", "111")],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    # One of two candidates rejected -- the other is still pending, so this
    # must NOT read as "all candidates rejected".
    assert study["n_pending_edges"] == 1
    assert study["all_candidates_rejected"] is False

    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[
            _queue_row("Smith 2020", "111"),
            _queue_row("Smith 2020", "222", reference_index=1),
        ],
        rejection_rows=[_rejection_row("Smith 2020", "111"), _rejection_row("Smith 2020", "222")],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["n_pending_edges"] == 0
    assert study["all_candidates_rejected"] is True


def test_all_candidates_rejected_is_false_for_a_study_with_zero_candidates(data_root):
    # A study that never had any queue edges at all must never read as
    # "everything about it was rejected" -- it simply has nothing queued.
    _seed(entries=[_entry("Smith 2020", state="pending")])
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["n_queue_edges"] == 0
    assert study["rejected_pmids"] == []
    assert study["all_candidates_rejected"] is False


def test_rejection_leaves_a_machine_resolved_study_at_its_own_rank(data_root):
    # A rejection never sets `adjudicated` (only a ledger row does), so
    # rank 3 here comes from `state="resolved_same_report"` being in
    # MACHINE_RESOLVED_STATES -- NOT from the rejection itself. The
    # rejection is still load-bearing: without it, the verifier-accepted
    # candidate would still be pending and `_sort_rank` would return 0
    # (has_pending_accepted), not 3 -- see
    # test_machine_resolved_study_with_pending_accepted_edge_is_actionable.
    _seed(
        entries=[_entry("Smith 2020", state="resolved_same_report")],
        queue_rows=[_queue_row("Smith 2020", "999", verifier_accepted=True)],
        rejection_rows=[_rejection_row("Smith 2020", "999")],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["sort_rank"] == 3
    assert study["actionable"] is False
    assert study["all_candidates_rejected"] is True


def test_all_candidates_rejected_stays_actionable_when_state_is_not_resolved(data_root):
    # The actual common shape in the corpus: a study whose state is still
    # "candidate_found" (never reached a machine-resolved/human-terminal
    # state) with every queued candidate rejected. Unlike the
    # `resolved_same_report` case above, nothing here sets `adjudicated` or
    # puts `state` in MACHINE_RESOLVED_STATES/HUMAN_TERMINAL_STATES, so
    # `_sort_rank` falls through to its last branch -- rank 2, same bucket
    # as a study with zero candidates, still `actionable`. Rejecting every
    # candidate seen so far does not mean nothing more could turn up, so it
    # deliberately does not make the study look done.
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[_queue_row("Smith 2020", "999")],
        rejection_rows=[_rejection_row("Smith 2020", "999")],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["sort_rank"] == 2
    assert study["actionable"] is True
    assert study["all_candidates_rejected"] is True


def test_n_rejected_edges_counts_edges_not_distinct_pmids(data_root):
    # The same candidate PMID can be queued against more than one reference
    # of the same study -- n_rejected_edges counts edges, like
    # n_queue_edges/n_pending_edges, not distinct rejected pmids.
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[
            _queue_row("Smith 2020", "111", reference_index=0),
            _queue_row("Smith 2020", "111", reference_index=1),
        ],
        rejection_rows=[_rejection_row("Smith 2020", "111")],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["rejected_pmids"] == ["111"]
    assert study["n_rejected_edges"] == 2


# --------------------------------------------------------------- no closure
#
# When no closure file exists at all, build_adjudication_worklist's EXISTING
# fields must be exactly what they were before this feature existed -- every
# test above this point already seeds no closure_rows and pins those
# existing fields, so their continuing to pass unmodified is itself evidence
# of that. This test additionally pins the DEFAULT VALUES of the new fields
# for that same no-closure case.
def test_new_closure_fields_default_when_no_closure_file_exists(data_root):
    _seed(entries=[_entry("Smith 2020", state="candidate_found")])
    result = adj.build_adjudication_worklist("cc-by")
    study = result["studies"][0]
    assert study["closed"] is False
    assert study["closure"] is None
    assert study["closure_stale"] is False
    assert study["conflict"] is False
    assert study["effective_state"] == study["state"]
    assert result["closed_count"] == 0
    assert result["closed_by_reason"] == {}
    assert result["stale_closure_count"] == 0
    assert result["conflict_count"] == 0
    assert result["orphan_closure_count"] == 0


# ------------------------------------------------------------ study closure


def test_closed_study_reports_closure_fields_and_leaves_worklist_state_alone(data_root):
    # A study still `state="candidate_found"` on the frozen worklist row
    # (process-study-worklist hasn't re-run since the closure was written)
    # must still read as closed via the projection -- `state` itself is
    # untouched (the worklist row is never folded into by a closure).
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[_queue_row("Smith 2020", "111")],
        rejection_rows=[_rejection_row("Smith 2020", "111")],
        closure_rows=[_closure_row("Smith 2020", reason="no_verified_pmid")],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["state"] == "candidate_found"  # worklist row untouched
    assert study["closed"] is True
    assert study["closure"]["reason"] == "no_verified_pmid"
    assert study["closure_stale"] is False
    assert study["effective_state"] == "no_verified_pmid"
    assert study["sort_rank"] == 3
    assert study["actionable"] is False


def test_closed_study_is_stale_when_a_new_unsettled_candidate_appears(data_root):
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[
            _queue_row("Smith 2020", "111"),  # rejected, settled
            _queue_row("Smith 2020", "222", reference_index=1, verifier_accepted=True),  # new
        ],
        rejection_rows=[_rejection_row("Smith 2020", "111")],
        closure_rows=[_closure_row("Smith 2020", reason="no_verified_pmid")],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["closure_stale"] is True
    assert study["actionable"] is True  # stale closure -> actionable again
    assert study["sort_rank"] == 0  # verifier-accepted pending edge


def test_ambiguous_closure_with_known_candidate_pending_stays_actionable_false(data_root):
    # 2026-08-31 fix (issue #17 owner review): ambiguous/insufficient_metadata
    # are stale only for a candidate that is NEW since closure (absent from
    # Task2StudyClosure.known_candidate_pmids) -- a candidate the closure
    # already knew about staying unsettled does not by itself flip it stale
    # (see tasks/task2_study_status.effective_study_status's own docstring
    # for the full 3-way rule; the pure-function matrix lives in
    # tests/test_task2_study_status.py, this is just the view-layer wiring).
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[_queue_row("Smith 2020", "222", verifier_accepted=True)],  # unsettled, but KNOWN
        closure_rows=[_closure_row("Smith 2020", reason="ambiguous", known_candidate_pmids=["222"])],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["closure_stale"] is False
    assert study["actionable"] is False
    assert study["effective_state"] == "ambiguous"


def test_ambiguous_closure_with_new_candidate_becomes_stale(data_root):
    # Mirror of the test above: a candidate ABSENT from known_candidate_pmids
    # (i.e. one that appeared AFTER the closure was written) does flip the
    # closure stale, unlike the known-candidate case just above.
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[_queue_row("Smith 2020", "222", verifier_accepted=True)],  # unsettled, NOT known
        closure_rows=[_closure_row("Smith 2020", reason="ambiguous", known_candidate_pmids=["999"])],
    )
    study = adj.build_adjudication_worklist("cc-by")["studies"][0]
    assert study["closure_stale"] is True
    assert study["actionable"] is True
    assert study["effective_state"] == "ambiguous"


def test_closed_count_and_closed_by_reason_aggregate(data_root):
    _seed(
        entries=[
            _entry("Smith 2020", state="pending"),
            _entry("Jones 2020", state="pending"),
            _entry("Doe 2019", state="pending"),
        ],
        closure_rows=[
            _closure_row("Smith 2020", reason="no_verified_pmid"),
            _closure_row("Jones 2020", reason="no_verified_pmid"),
            _closure_row("Doe 2019", reason="insufficient_metadata"),
        ],
    )
    result = adj.build_adjudication_worklist("cc-by")
    assert result["closed_count"] == 3
    assert result["closed_by_reason"] == {"no_verified_pmid": 2, "insufficient_metadata": 1}


def test_conflict_count_and_stale_closure_count_aggregate(data_root):
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[_queue_row("Smith 2020", "111")],
        ledger_rows=[_ledger_row("Smith 2020", "111")],
        closure_rows=[_closure_row("Smith 2020", reason="no_verified_pmid")],
    )
    result = adj.build_adjudication_worklist("cc-by")
    assert result["conflict_count"] == 1
    study = result["studies"][0]
    assert study["adjudicated"] is True
    assert study["sort_rank"] == 3  # ledger wins


def test_orphan_closure_count_reports_closure_with_no_matching_worklist_entry(data_root):
    _seed(
        entries=[_entry("Smith 2020", state="pending")],
        closure_rows=[_closure_row("Ghost 1999", reason="no_verified_pmid")],
    )
    result = adj.build_adjudication_worklist("cc-by")
    assert result["orphan_closure_count"] == 1
    # The orphan never appears among the rendered studies (it has no
    # matching worklist entry to attach to) -- only the count surfaces it.
    assert len(result["studies"]) == 1
    assert result["studies"][0]["study_id"] == "Smith 2020"
    assert result["studies"][0]["closed"] is False


def test_study_detail_reflects_closure(data_root):
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[_queue_row("Smith 2020", "111")],
        rejection_rows=[_rejection_row("Smith 2020", "111")],
        closure_rows=[_closure_row("Smith 2020", reason="no_verified_pmid")],
    )
    detail = adj.study_detail("cc-by", "PMC1", "included", "Smith 2020")
    assert detail["closed"] is True
    assert detail["closure"]["reason"] == "no_verified_pmid"
    assert detail["closure_stale"] is False
    assert detail["conflict"] is False
    assert detail["effective_state"] == "no_verified_pmid"


def test_study_detail_defaults_when_no_closure_file_exists(data_root):
    _seed(entries=[_entry("Smith 2020")])
    detail = adj.study_detail("cc-by", "PMC1", "included", "Smith 2020")
    assert detail["closed"] is False
    assert detail["closure"] is None
    assert detail["closure_stale"] is False
    assert detail["conflict"] is False
    assert detail["effective_state"] == detail["study"]["state"]


# ------------------------------------------------------------- study detail


def test_study_detail_none_for_unknown_study(data_root):
    _seed(entries=[_entry("Smith 2020")])
    assert adj.study_detail("cc-by", "PMC1", "included", "Nope 1999") is None


def test_study_detail_edges_carry_flags_and_sort_accepted_first(data_root):
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[
            _queue_row("Smith 2020", "222", record_title="Unrelated paper", record_year=1999),
            _queue_row("Smith 2020", "111", verifier_accepted=True),
        ],
    )
    detail = adj.study_detail("cc-by", "PMC1", "included", "Smith 2020")
    assert [e["candidate_pmid"] for e in detail["edges"]] == ["111", "222"]
    good, bad = detail["edges"]
    assert good["match_flags"]["title"] == adj.FLAG_MATCH
    assert "title match" in good["auto_rationale"]
    assert bad["match_flags"]["title"] == adj.FLAG_DIFF
    assert bad["match_flags"]["year"] == adj.FLAG_DIFF
    assert detail["source_url"] == "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"
    assert detail["ledger"] == []
    assert detail["rejections"] == []


def test_study_detail_rejected_edge_carries_rejection_unrejected_is_none(data_root):
    _seed(
        entries=[_entry("Smith 2020", state="candidate_found")],
        queue_rows=[
            _queue_row("Smith 2020", "111"),
            _queue_row("Smith 2020", "222", reference_index=1),
        ],
        rejection_rows=[_rejection_row("Smith 2020", "111", rationale="wrong population")],
    )
    detail = adj.study_detail("cc-by", "PMC1", "included", "Smith 2020")
    by_pmid = {e["candidate_pmid"]: e for e in detail["edges"]}
    assert by_pmid["111"]["rejection"]["rationale"] == "wrong population"
    assert by_pmid["111"]["rejection"]["pmid"] == "111"
    assert by_pmid["222"]["rejection"] is None
    assert [r["pmid"] for r in detail["rejections"]] == ["111"]


# ------------------------------------------------------------- pmid preview


def test_pmid_preview_offline_hit_and_miss(data_root):
    entry = _entry("Smith 2020")
    record = ArticleRecord(
        pmid="111",
        title="Effect of X on Y.",
        abstract="THIRD-PARTY TEXT",
        journal="Lancet",
        pub_year=2020,
        authors=["Smith JD"],
        volume="12",
        first_page="151",
        doi="10.1000/abc",
    )
    cache = {"111": record}

    hit = adj.pmid_preview("cc-by", "111", entry, cache, allow_fetch=False)
    assert hit["found"] is True
    assert hit["fetched_live"] is False
    assert hit["per_reference"][0]["match_flags"]["title"] == adj.FLAG_MATCH
    # abstract text (publisher copyright) never reaches the page payload
    assert "abstract" not in hit["record"]

    miss = adj.pmid_preview("cc-by", "999", entry, cache, allow_fetch=False)
    assert miss["found"] is False
    assert miss["per_reference"] == []


def test_pmid_preview_live_fetch_error_is_sanitized(data_root, monkeypatch):
    # A requests HTTPError/ConnectionError str() embeds the full request URL
    # -- api_key=... and email=... included -- since efetch_by_pmids puts
    # both in query params and calls raise_for_status.
    entry = _entry("Smith 2020")

    class _FakeEfetchError(Exception):
        pass

    def _fake_efetch(pmids, email, api_key=None, api_delay=0.34):
        raise _FakeEfetchError(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
            "db=pubmed&id=999&api_key=SECRETKEY123&email=x@y.z - 400 Client Error"
        )

    monkeypatch.setattr("cochrane_bench.data_io.pubmed_client.efetch_by_pmids", _fake_efetch)

    result = adj.pmid_preview(
        "cc-by",
        "999",
        entry,
        {},
        allow_fetch=True,
        fetch_email="x@y.z",
        fetch_api_key="SECRETKEY123",
        root=data_root,
    )
    assert result["found"] is False
    payload = repr(result)
    assert "SECRETKEY123" not in payload
    assert "x@y.z" not in payload
    assert "api_key=REDACTED" in payload
    assert "email=REDACTED" in payload
    assert "_FakeEfetchError" in result["error"]


def test_pmid_preview_live_fetch_caches_under_requested_key_too(data_root, monkeypatch):
    # NCBI's canonical pmid ("111") can differ from what was pasted/requested
    # ("0000111", a zero-padded id the regex still accepts) -- without also
    # caching under the requested key, every re-check misses the cache,
    # re-fetches live, and appends another duplicate row to disk.
    entry = _entry("Smith 2020")
    canonical = ArticleRecord(
        pmid="111",
        title="Effect of X on Y.",
        journal="Lancet",
        pub_year=2020,
        authors=["Smith JD"],
        volume="12",
        first_page="151",
        doi="10.1000/abc",
    )
    calls = []

    def _fake_efetch(pmids, email, api_key=None, api_delay=0.34):
        calls.append(list(pmids))
        return [canonical]

    monkeypatch.setattr("cochrane_bench.data_io.pubmed_client.efetch_by_pmids", _fake_efetch)
    record_cache: dict = {}

    first = adj.pmid_preview(
        "cc-by", "0000111", entry, record_cache, allow_fetch=True, fetch_email="a@b.c", root=data_root
    )
    second = adj.pmid_preview(
        "cc-by", "0000111", entry, record_cache, allow_fetch=True, fetch_email="a@b.c", root=data_root
    )

    assert first["found"] is True and second["found"] is True
    assert len(calls) == 1  # second call hit the in-memory cache under the requested key
    cache_path = tier_paths("cc-by", root=data_root)["efetch_record_cache"]
    lines = [line for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1  # only the canonical record was ever appended to disk


# -------------------------------------------------------- author flag parity


def test_collective_only_record_matches_manual_and_queue_paths(data_root):
    # Both the manual pmid_preview path (_flags_for_reference) and the
    # queue-edge path (_flags_for_queue_row) must apply the SAME
    # collective-author fallback -- whatever verdict one yields, the other
    # must yield too, so a candidate whose only author is a PubMed
    # <CollectiveName> doesn't read differently in the two views.
    ref = _ref(authors=["Smith JD"])
    record = ArticleRecord(
        pmid="111",
        title="Effect of X on Y",
        journal="Lancet",
        pub_year=2020,
        authors=[],
        collective_authors=["Some Study Group"],
    )
    reference_flags = adj._flags_for_reference(ref, record)

    row = _queue_row(
        "Smith 2020",
        "111",
        authors=["Smith JD"],
        record_authors=[],
        record_collective_authors=["Some Study Group"],
    )
    queue_flags = adj._flags_for_queue_row(row)

    assert reference_flags["author"] == queue_flags["author"]


def test_first_author_at_position_four_is_close_not_diff():
    row = _queue_row(
        "Smith 2020",
        "111",
        authors=["Smith JD"],
        record_authors=["A B", "C D", "E F", "Smith JD"],
    )
    flags = adj._flags_for_queue_row(row)
    assert flags["author"] == adj.FLAG_CLOSE
    assert flags["author"] != adj.FLAG_DIFF
