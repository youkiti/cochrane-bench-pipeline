"""Tests for the 2026-09-15 owner-decided machine closure of a narrow class
of issue #17 study-worklist studies (tasks/doi_zero_closure.py): a study
with NO candidate PMID anywhere, every reference carrying a DOI, and every
reference's cached PubMed DOI search returning zero hits.

Fully offline/synthetic -- no dependency on data/, no network. Fixture
builders mirror tests/test_process_study_worklist.py's own conventions.
"""

from __future__ import annotations

from typing import Optional

import pytest

from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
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
from cochrane_bench.tasks.doi_zero_closure import (
    ADJUDICATED_BY,
    CLOSURE_REASON,
    DOI_ZERO_HITS_REASON,
    SEARCH_ATTESTATIONS,
    apply_tier,
    select_studies,
    select_tier,
)
from cochrane_bench.tasks.task2_study_closure import load_closures

TIER = "cc-by-nc"


# ---------------------------------------------------------------------------
# Fixture builders -- mirror tests/test_process_study_worklist.py's own.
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
        doi="10.1000/test.1",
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
    pmcid: str = "PMC1",
    stratum: str = "B",
    tier: str = TIER,
) -> Task2StudyWorklistEntry:
    return Task2StudyWorklistEntry(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        stratum=stratum,
        references=references if references is not None else [_worklist_ref()],
        state=state,
        verified_pmids=verified_pmids or [],
    )


def _doi_zero_candidate() -> Task2PmidCandidate:
    return Task2PmidCandidate(
        method="doi", candidate_pmid="", verified=False, reject_reason=DOI_ZERO_HITS_REASON
    )


def _resolution_row(
    pmcid: str = "PMC1",
    study_id: str = "Foo 2020",
    kind: str = "included",
    reference_index: int = 0,
    candidates: Optional[list[Task2PmidCandidate]] = None,
    status: str = "unresolved",
    resolved_pmid: Optional[str] = None,
    method: str = "",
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
        candidates=candidates if candidates is not None else [_doi_zero_candidate()],
        unresolved_reason="no_match_found" if status == "unresolved" else "",
    )


def _ledger_entry(
    pmcid: str = "PMC1",
    study_id: str = "Foo 2020",
    kind: str = "included",
    pmid: str = "999",
    tier: str = TIER,
) -> Task2AdjudicationLedgerEntry:
    return Task2AdjudicationLedgerEntry(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        pmid=pmid,
        relation="same_report",
        rationale="confirmed by hand",
        adjudicated_by="reviewer_a",
        adjudicated_on="2026-08-20",
    )


def _closure(
    pmcid: str = "PMC1",
    study_id: str = "Foo 2020",
    kind: str = "included",
    tier: str = TIER,
) -> Task2StudyClosure:
    return Task2StudyClosure(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        reason="no_verified_pmid",
        rationale="human closed this already",
        search_attestations=["PubMed title phrase"],
        adjudicated_by="reviewer_a",
        adjudicated_on="2026-08-20",
    )


def _queue_row(
    pmcid: str = "PMC1",
    study_id: str = "Foo 2020",
    kind: str = "included",
    reference_index: int = 0,
    candidate_pmid: str = "111",
    tier: str = TIER,
) -> Task2AdjudicationQueueRow:
    return Task2AdjudicationQueueRow(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        stratum="B",
        reference_index=reference_index,
        candidate_pmid=candidate_pmid,
    )


def _discovery_row(
    pmcid: str = "PMC1",
    study_id: str = "Foo 2020",
    kind: str = "included",
    reference_index: int = 0,
    candidates: Optional[list[Task2DiscoveryCandidate]] = None,
    outcome: str = "candidates_found",
    tier: str = TIER,
) -> Task2DiscoveryRow:
    return Task2DiscoveryRow(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        reference_index=reference_index,
        query_version=1,
        searched_on="2026-09-01",
        outcome=outcome,
        candidates=candidates if candidates is not None else [],
    )


def _select(
    entries,
    ledger_rows=(),
    closures=(),
    queue_rows=(),
    cache_rows=(),
    discovery_rows=(),
):
    return select_studies(
        list(entries),
        list(ledger_rows),
        list(closures),
        list(queue_rows),
        list(cache_rows),
        list(discovery_rows),
    )


# ---------------------------------------------------------------------------
# Baseline: a fully-eligible study is selected.
# ---------------------------------------------------------------------------
def test_fully_eligible_study_is_selected():
    entry = _entry()
    cache = [_resolution_row()]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert skip_counts == {}
    assert len(selected) == 1
    assert selected[0].pmcid == "PMC1"
    assert selected[0].study_id == "Foo 2020"
    assert selected[0].kind == "included"
    assert selected[0].dois == ["10.1000/test.1"]


# ---------------------------------------------------------------------------
# Rule 1: state == "pending" and verified_pmids empty.
# ---------------------------------------------------------------------------
def test_skips_when_state_is_not_pending():
    entry = _entry(state="candidate_found")
    cache = [_resolution_row()]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"not_pending_or_has_verified_pmids": 1}


def test_skips_when_verified_pmids_nonempty():
    entry = _entry(verified_pmids=["12345"])
    cache = [_resolution_row()]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"not_pending_or_has_verified_pmids": 1}


# ---------------------------------------------------------------------------
# Rule 2: no ledger row, no existing closure.
# ---------------------------------------------------------------------------
def test_skips_when_ledger_row_exists():
    entry = _entry()
    cache = [_resolution_row()]
    ledger = [_ledger_entry()]
    selected, skip_counts = _select([entry], ledger_rows=ledger, cache_rows=cache)
    assert selected == []
    assert skip_counts == {"has_ledger_row": 1}


def test_skips_when_already_closed():
    entry = _entry()
    cache = [_resolution_row()]
    closures = [_closure()]
    selected, skip_counts = _select([entry], closures=closures, cache_rows=cache)
    assert selected == []
    assert skip_counts == {"already_closed": 1}


# ---------------------------------------------------------------------------
# Rule 3: no adjudication-queue edge for the study.
# ---------------------------------------------------------------------------
def test_skips_when_adjudication_queue_edge_exists():
    entry = _entry()
    cache = [_resolution_row()]
    queue = [_queue_row()]
    selected, skip_counts = _select([entry], queue_rows=queue, cache_rows=cache)
    assert selected == []
    assert skip_counts == {"has_adjudication_queue_edge": 1}


# ---------------------------------------------------------------------------
# Rule 4: no reference in the frozen worklist snapshot carries a candidate.
# ---------------------------------------------------------------------------
def test_skips_when_worklist_snapshot_has_candidate():
    entry = _entry(references=[_worklist_ref(candidate_pmids=["222"])])
    cache = [_resolution_row()]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"worklist_snapshot_has_candidate": 1}


# ---------------------------------------------------------------------------
# Rule 5: cache row must exist, carry no non-empty candidate_pmid anywhere,
# and carry >=1 "doi" candidate all rejected with DOI_ZERO_HITS_REASON.
# ---------------------------------------------------------------------------
def test_skips_when_cache_row_missing():
    entry = _entry()
    selected, skip_counts = _select([entry], cache_rows=[])
    assert selected == []
    assert skip_counts == {"missing_cache_row": 1}


def test_skips_when_cache_row_has_a_candidate_pmid():
    entry = _entry()
    cache = [
        _resolution_row(
            candidates=[
                _doi_zero_candidate(),
                Task2PmidCandidate(
                    method="title_year", candidate_pmid="555", verified=False, reject_reason=""
                ),
            ]
        )
    ]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"cache_study_has_candidate_pmid": 1}


def test_skips_when_no_doi_attempt_on_cache_row():
    entry = _entry()
    cache = [
        _resolution_row(
            candidates=[
                Task2PmidCandidate(
                    method="title_year", candidate_pmid="", verified=False, reject_reason="no hits"
                )
            ]
        )
    ]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"missing_doi_attempt": 1}


def test_skips_when_doi_attempt_reject_reason_is_not_zero_hits():
    entry = _entry()
    cache = [
        _resolution_row(
            candidates=[
                Task2PmidCandidate(
                    method="doi", candidate_pmid="", verified=False, reject_reason="malformed doi"
                )
            ]
        )
    ]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"doi_attempt_not_zero_hits": 1}


def test_two_references_one_resolved_via_other_method_is_skipped():
    """A study whose second reference's doi attempt actually found a PubMed
    hit must stay in the human queue even though the first reference looks
    exactly like a clean doi-zero-hits case."""
    entry = _entry(
        references=[
            _worklist_ref(reference_index=0, doi="10.1000/a"),
            _worklist_ref(reference_index=1, doi="10.1000/b"),
        ]
    )
    cache = [
        _resolution_row(reference_index=0),
        _resolution_row(
            reference_index=1,
            candidates=[
                Task2PmidCandidate(
                    method="doi", candidate_pmid="777", verified=True, reject_reason=""
                )
            ],
        ),
    ]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"cache_study_has_candidate_pmid": 1}


# ---------------------------------------------------------------------------
# Rule 5(a): the live cache is checked STUDY-WIDE, across every
# reference_index -- not only the ones the frozen worklist snapshot knows
# about. Regression coverage for the finding that a reference the cache
# learned about AFTER the freeze (so it never reaches the adjudication
# queue, and a closure ignoring it could never go stale) could otherwise
# slip a candidate-bearing study through.
# ---------------------------------------------------------------------------
def test_skips_when_extra_untracked_cache_row_has_a_candidate_pmid():
    """The frozen entry has exactly one reference (reference_index 0), a
    clean doi-zero-hits case. The live cache ALSO carries a row for the
    same study at reference_index 1 -- a reference the worklist snapshot
    never saw -- with a non-empty candidate_pmid. That must block
    selection even though every FROZEN reference looks clean."""
    entry = _entry()  # single reference, reference_index 0
    cache = [
        _resolution_row(reference_index=0),  # clean doi-zero-hits
        _resolution_row(
            reference_index=1,
            candidates=[
                Task2PmidCandidate(
                    method="title_year", candidate_pmid="999", verified=False, reject_reason=""
                )
            ],
        ),
    ]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"cache_study_has_candidate_pmid": 1}


def test_skips_when_extra_untracked_cache_row_has_a_resolved_pmid():
    """Same shape as above, but the extra untracked row carries only a
    non-empty resolved_pmid (no candidate with a non-empty candidate_pmid)
    -- resolved_pmid alone must also block selection."""
    entry = _entry()
    cache = [
        _resolution_row(reference_index=0),
        _resolution_row(reference_index=1, status="resolved", resolved_pmid="888", method="doi"),
    ]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"cache_study_has_candidate_pmid": 1}


def test_extra_untracked_cache_row_with_no_pmid_does_not_block_selection():
    """An extra cache row for the same study at an untracked
    reference_index, but with no candidate_pmid and no resolved_pmid
    anywhere on it, is exactly as uninformative as a clean doi-zero-hits
    row and must NOT block selection."""
    entry = _entry()
    cache = [
        _resolution_row(reference_index=0),
        _resolution_row(reference_index=1),  # also a clean doi-zero-hits row
    ]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert skip_counts == {}
    assert len(selected) == 1


def test_candidate_on_a_different_studys_cache_row_does_not_block_selection():
    """A candidate_pmid on a cache row for a DIFFERENT study (different
    study_id) must never leak into this study's selection."""
    entry = _entry(study_id="Foo 2020")
    cache = [
        _resolution_row(study_id="Foo 2020", reference_index=0),
        _resolution_row(
            study_id="Bar 2021",
            reference_index=0,
            candidates=[
                Task2PmidCandidate(
                    method="title_year", candidate_pmid="777", verified=False, reject_reason=""
                )
            ],
        ),
    ]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert skip_counts == {}
    assert len(selected) == 1
    assert selected[0].study_id == "Foo 2020"


# ---------------------------------------------------------------------------
# Rule 6: every reference has a non-blank DOI.
# ---------------------------------------------------------------------------
def test_skips_when_reference_doi_is_blank():
    entry = _entry(references=[_worklist_ref(doi=None)])
    cache = [_resolution_row()]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"missing_doi": 1}


def test_skips_when_reference_doi_is_empty_string():
    entry = _entry(references=[_worklist_ref(doi="  ")])
    cache = [_resolution_row()]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"missing_doi": 1}


# ---------------------------------------------------------------------------
# Rule 7: no discovery row for the study with any candidate.
# ---------------------------------------------------------------------------
def test_skips_when_discovery_row_has_a_candidate():
    entry = _entry()
    cache = [_resolution_row()]
    discovery = [
        _discovery_row(candidates=[Task2DiscoveryCandidate(pmid="333", verify_accepted=False)])
    ]
    selected, skip_counts = _select([entry], cache_rows=cache, discovery_rows=discovery)
    assert selected == []
    assert skip_counts == {"has_discovery_candidate": 1}


def test_discovery_row_with_no_hits_outcome_does_not_block_selection():
    entry = _entry()
    cache = [_resolution_row()]
    discovery = [_discovery_row(outcome="no_hits", candidates=[])]
    selected, skip_counts = _select([entry], cache_rows=cache, discovery_rows=discovery)
    assert skip_counts == {}
    assert len(selected) == 1


# ---------------------------------------------------------------------------
# Selection over several studies: independent skip reasons are all counted.
# ---------------------------------------------------------------------------
def test_multiple_studies_count_skip_reasons_independently():
    eligible = _entry(study_id="Eligible 2020")
    blocked = _entry(study_id="Blocked 2020", state="candidate_found")
    cache = [
        _resolution_row(study_id="Eligible 2020"),
        _resolution_row(study_id="Blocked 2020"),
    ]
    selected, skip_counts = _select([eligible, blocked], cache_rows=cache)
    assert len(selected) == 1
    assert selected[0].study_id == "Eligible 2020"
    assert skip_counts == {"not_pending_or_has_verified_pmids": 1}


# ---------------------------------------------------------------------------
# I/O: select_tier (dry run) vs apply_tier (writes).
# ---------------------------------------------------------------------------
def test_select_tier_dry_run_writes_nothing(tmp_path):
    paths = tier_paths(TIER, tmp_path)
    entry = _entry()
    write_jsonl(paths["task2_study_worklist"], [entry])
    append_jsonl(paths["pmid_resolution_cache"], _resolution_row())

    selected, skip_counts = select_tier(TIER, root=tmp_path)
    assert skip_counts == {}
    assert len(selected) == 1
    assert not paths["task2_study_closure"].exists()


def test_apply_tier_writes_expected_closure_fields_and_stamps_date(tmp_path):
    paths = tier_paths(TIER, tmp_path)
    entry = _entry()
    write_jsonl(paths["task2_study_worklist"], [entry])
    append_jsonl(paths["pmid_resolution_cache"], _resolution_row())

    result = apply_tier(TIER, root=tmp_path)
    assert len(result["selected"]) == 1
    assert result["skip_counts"] == {}

    written = load_closures(TIER, root=tmp_path)
    assert len(written) == 1
    closure = written[0]
    assert closure.pmcid == "PMC1"
    assert closure.study_id == "Foo 2020"
    assert closure.kind == "included"
    assert closure.reason == CLOSURE_REASON
    assert closure.search_attestations == SEARCH_ATTESTATIONS
    assert closure.known_candidate_pmids == []
    assert closure.adjudicated_by == ADJUDICATED_BY
    assert closure.adjudicated_on  # append_closure stamps today's date
    import datetime as _dt

    assert closure.adjudicated_on == _dt.date.today().isoformat()


def test_second_apply_is_a_noop_already_closed(tmp_path):
    paths = tier_paths(TIER, tmp_path)
    entry = _entry()
    write_jsonl(paths["task2_study_worklist"], [entry])
    append_jsonl(paths["pmid_resolution_cache"], _resolution_row())

    first = apply_tier(TIER, root=tmp_path)
    assert len(first["selected"]) == 1

    second = apply_tier(TIER, root=tmp_path)
    assert second["selected"] == []
    assert second["skip_counts"] == {"already_closed": 1}

    # Still exactly one closure row on disk -- the second run wrote nothing.
    assert len(load_closures(TIER, root=tmp_path)) == 1


def test_select_tier_raises_if_worklist_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="build-task2-study-worklist"):
        select_tier(TIER, root=tmp_path)


# ---------------------------------------------------------------------------
# CLI: --tier handling (pattern mirrors
# tests/test_process_study_worklist.py's own CLI test).
# ---------------------------------------------------------------------------
def test_cli_dry_run_then_apply_for_one_tier(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app as cli_app

    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))

    paths = tier_paths(TIER, tmp_path)
    entry = _entry()
    write_jsonl(paths["task2_study_worklist"], [entry])
    append_jsonl(paths["pmid_resolution_cache"], _resolution_row())

    # A sibling tier's worklist doesn't exist -- --tier all must skip it with
    # a pointer rather than aborting the whole run (same convention as
    # process-study-worklist).
    runner = CliRunner()
    dry_result = runner.invoke(cli_app, ["close-doi-zero-studies", "--tier", "all"])
    assert dry_result.exit_code == 0, dry_result.output
    assert "cc-by" in dry_result.output
    assert "build-task2-study-worklist" in dry_result.output  # the skipped tier
    assert not paths["task2_study_closure"].exists()

    apply_result = runner.invoke(
        cli_app, ["close-doi-zero-studies", "--tier", TIER, "--apply"]
    )
    assert apply_result.exit_code == 0, apply_result.output
    assert len(load_closures(TIER, root=tmp_path)) == 1

    # A second --apply for the same tier is idempotent and reports it.
    second_apply = runner.invoke(
        cli_app, ["close-doi-zero-studies", "--tier", TIER, "--apply"]
    )
    assert second_apply.exit_code == 0, second_apply.output
    assert "already_closed" in second_apply.output
    assert len(load_closures(TIER, root=tmp_path)) == 1
