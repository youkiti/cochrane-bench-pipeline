"""Offline synthetic tests for owner-listed unindexed-source closure."""

from __future__ import annotations


import hashlib
import json
from typing import Optional

from cochrane_bench.corrections_data import LICENSE_DIRS, corrections_root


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


from cochrane_bench.tasks.unindexed_source_closure import (
    ADJUDICATED_BY,
    CLOSURE_REASON,
    CLOSURE_RATIONALE,
    NOT_A_JOURNAL,
    NOT_INDEXED_JOURNAL,
    load_unindexed_sources,
    build_closure,
    SEARCH_ATTESTATIONS,
    apply_tier,
    select_studies,
    select_tier,
)


from cochrane_bench.tasks.task2_study_closure import load_closures


TIER = "cc-by-nc"


SYNTHETIC_SOURCES = {
    "Synthetic Unindexed Journal": NOT_INDEXED_JOURNAL,
    "Synthetic Organisation Report": NOT_A_JOURNAL,
}


@pytest.fixture(autouse=True)
def source_corrections(request, synthetic_corrections):
    if request.node.name == "test_real_source_list_categories_and_count":
        return
    synthetic_corrections({"unindexed_sources": {"cc-by-nc": [
        dict(tier=TIER, pmcid=None, comment="", value=SYNTHETIC_SOURCES),
    ]}})


def test_real_source_list_categories_and_count():
    root = corrections_root()
    if not all((root / directory / "unindexed_sources.json").is_file() for directory in LICENSE_DIRS):
        pytest.skip("Review correction data ships separately with the matching data records")
    assert load_unindexed_sources("cc-by") == {}
    d = load_unindexed_sources("cc-by-nc")
    assert len(d) == 105
    assert set(d.values()) == {NOT_A_JOURNAL, NOT_INDEXED_JOURNAL}
    assert hashlib.sha256(json.dumps(d, ensure_ascii=False, sort_keys=True).encode()).hexdigest() == (
        "e139a184b1bf1870ac89b85c5de4c83b657cb60c833aaa1997448d08d530fd22"
    )


@pytest.mark.parametrize("source", [
    "Synthetic Unindexed Journal",
    "Synthetic Organisation Report",
    "  Synthetic Unindexed Journal \t",
])
def test_listed_source_selected(source):
    selected, skips = _select([_entry(references=[_worklist_ref(source=source)])])
    assert skips == {}
    assert len(selected) == 1
    assert selected[0].sources == [source.strip()]
    assert selected[0][:4] == ("PMC1", TIER, "Foo 2020", "included")


@pytest.mark.parametrize("reason", [
    "registry_record", "non_journal_version", "preprint_version",
])
def test_positive_structural_reason_selected(reason):
    selected, skips = _select([_entry(references=[
        _worklist_ref(source="Unlisted source", unresolved_reason=reason),
    ])])
    assert skips == {}
    assert selected[0].sources == ["Unlisted source"]


@pytest.mark.parametrize("source", [
    "Journal of Tests", "synthetic unindexed journal", "",
])
def test_unlisted_reference_blocks_mixed_study(source):
    selected, skips = _select([_entry(references=[
        _worklist_ref(),
        _worklist_ref(reference_index=1, source=source, unresolved_reason="no_match_found"),
    ])])
    assert selected == []
    assert skips == {"source_not_listed": 1}


def test_no_references():
    assert _select([_entry(references=[])]) == ([], {"no_references": 1})


def test_sources_are_sorted_unique_stripped_and_nonempty():
    selected, skips = _select([_entry(references=[
        _worklist_ref(source=" Synthetic Organisation Report "),
        _worklist_ref(reference_index=1),
        _worklist_ref(reference_index=2, source="Synthetic Organisation Report"),
        _worklist_ref(reference_index=3, source="  ", unresolved_reason="registry_record"),
    ])])
    assert skips == {}
    assert selected[0].sources == ["Synthetic Organisation Report", "Synthetic Unindexed Journal"]
    closure = build_closure(selected[0])
    assert closure.adjudicated_on == ""
    assert closure.known_candidate_pmids == []


@pytest.mark.parametrize(("first_failure", "expected"), [
    (0, "not_pending_or_has_verified_pmids"),
    (1, "has_ledger_row"),
    (2, "already_closed"),
    (3, "has_adjudication_queue_edge"),
    (4, "worklist_snapshot_has_candidate"),
    (5, "cache_study_has_candidate_pmid"),
    (6, "source_not_listed"),
    (7, "has_discovery_candidate"),
])
def test_only_first_failed_rule_is_counted(first_failure, expected):
    entry = _entry(
        state="candidate_found" if first_failure == 0 else "pending",
        references=[_worklist_ref(
            source="Unlisted source" if first_failure <= 6 else "Synthetic Organisation Report",
            candidate_pmids=["123"] if first_failure <= 4 else [],
        )],
    )
    selected, skips = _select(
        [entry],
        ledger_rows=[_ledger_entry()] if first_failure <= 1 else [],
        closures=[_closure()] if first_failure <= 2 else [],
        queue_rows=[_queue_row()] if first_failure <= 3 else [],
        cache_rows=[_resolution_row(resolved_pmid="123")] if first_failure <= 5 else [],
        discovery_rows=[_discovery_row(candidates=[Task2DiscoveryCandidate(pmid="333")])],
    )
    assert selected == []
    assert skips == {expected: 1}


def _worklist_ref(reference_index: int = 0, **kwargs) -> Task2WorklistReference:
    defaults = dict(
        reference_index=reference_index,
        title="A Trial of X",
        authors=["Smith JA"],
        source="Synthetic Unindexed Journal",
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
        candidates=candidates if candidates is not None else [],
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
        unindexed_sources=SYNTHETIC_SOURCES,
    )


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


def test_skips_when_adjudication_queue_edge_exists():
    entry = _entry()
    cache = [_resolution_row()]
    queue = [_queue_row()]
    selected, skip_counts = _select([entry], queue_rows=queue, cache_rows=cache)
    assert selected == []
    assert skip_counts == {"has_adjudication_queue_edge": 1}


def test_skips_when_worklist_snapshot_has_candidate():
    entry = _entry(references=[_worklist_ref(candidate_pmids=["222"])])
    cache = [_resolution_row()]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"worklist_snapshot_has_candidate": 1}


def test_skips_when_cache_row_has_a_candidate_pmid():
    entry = _entry()
    cache = [
        _resolution_row(
            candidates=[
                Task2PmidCandidate(
                    method="title_year", candidate_pmid="555", verified=False, reject_reason=""
                ),
            ]
        )
    ]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"cache_study_has_candidate_pmid": 1}


def test_two_references_one_resolved_via_other_method_is_skipped():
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


def test_skips_when_extra_untracked_cache_row_has_a_candidate_pmid():
    entry = _entry()  # single reference, reference_index 0
    cache = [
        _resolution_row(reference_index=0),  # no candidate PMID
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
    entry = _entry()
    cache = [
        _resolution_row(reference_index=0),
        _resolution_row(reference_index=1, status="resolved", resolved_pmid="888", method="doi"),
    ]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert selected == []
    assert skip_counts == {"cache_study_has_candidate_pmid": 1}


def test_extra_untracked_cache_row_with_no_pmid_does_not_block_selection():
    entry = _entry()
    cache = [
        _resolution_row(reference_index=0),
        _resolution_row(reference_index=1),  # also no candidate PMID
    ]
    selected, skip_counts = _select([entry], cache_rows=cache)
    assert skip_counts == {}
    assert len(selected) == 1


def test_candidate_on_a_different_studys_cache_row_does_not_block_selection():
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
    assert closure.tier == TIER
    assert closure.rationale == CLOSURE_RATIONALE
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
    assert len(read_jsonl(paths["task2_study_closure"], Task2StudyClosure)) == 1


def test_select_tier_raises_if_worklist_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="build-task2-study-worklist"):
        select_tier(TIER, root=tmp_path)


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
    dry_result = runner.invoke(cli_app, ["close-unindexed-source-studies", "--tier", "all"])
    assert dry_result.exit_code == 0, dry_result.output
    assert "cc-by" in dry_result.output
    assert "build-task2-study-worklist" in dry_result.output  # the skipped tier
    assert not paths["task2_study_closure"].exists()

    apply_result = runner.invoke(
        cli_app, ["close-unindexed-source-studies", "--tier", TIER, "--apply"]
    )
    assert apply_result.exit_code == 0, apply_result.output
    assert len(load_closures(TIER, root=tmp_path)) == 1
    assert len(read_jsonl(paths["task2_study_closure"], Task2StudyClosure)) == 1

    # A second --apply for the same tier is idempotent and reports it.
    second_apply = runner.invoke(
        cli_app, ["close-unindexed-source-studies", "--tier", TIER, "--apply"]
    )
    assert second_apply.exit_code == 0, second_apply.output
    assert "already_closed" in second_apply.output
    assert len(load_closures(TIER, root=tmp_path)) == 1
    assert len(read_jsonl(paths["task2_study_closure"], Task2StudyClosure)) == 1


@pytest.mark.parametrize("value,message", [
    ([], "dict"), ({1: NOT_A_JOURNAL}, "source must be a string"),
    ({"Synthetic source": "unknown"}, "invalid kind"),
    ({"Synthetic source": []}, "invalid kind"),
    ({"": NOT_A_JOURNAL}, "non-blank and stripped"),
    ({"   ": NOT_A_JOURNAL}, "non-blank and stripped"),
    ({" Synthetic source": NOT_A_JOURNAL}, "non-blank and stripped"),
])
def test_unindexed_loader_validation(monkeypatch, value, message):
    from cochrane_bench.tasks import unindexed_source_closure as module

    monkeypatch.setattr(module, "load_list", lambda *args, **kwargs: [{"value": value}])
    with pytest.raises(ValueError, match=message):
        load_unindexed_sources(TIER)


def test_unindexed_loader_merges_and_rejects_conflicting_kind(synthetic_corrections):
    first = dict(tier=TIER, pmcid="PMC1", comment="", value={"Synthetic first": NOT_A_JOURNAL})
    second = dict(tier=TIER, pmcid="PMC2", comment="", value={"Synthetic second": NOT_INDEXED_JOURNAL})
    root = synthetic_corrections({"unindexed_sources": {
        "cc-by-nc": [first], "cc-by-nc-nd": [second],
    }})
    assert list(load_unindexed_sources(TIER, root=root)) == ["Synthetic first", "Synthetic second"]
    second["value"] = dict(first["value"])
    synthetic_corrections({"unindexed_sources": {"cc-by-nc": [first], "cc-by-nc-nd": [second]}})
    assert load_unindexed_sources(TIER, root=root) == {"Synthetic first": NOT_A_JOURNAL}
    second["value"] = {"Synthetic first": NOT_INDEXED_JOURNAL}
    synthetic_corrections({"unindexed_sources": {"cc-by-nc": [first], "cc-by-nc-nd": [second]}})
    with pytest.raises(ValueError, match="conflicting kinds"):
        load_unindexed_sources(TIER, root=root)
