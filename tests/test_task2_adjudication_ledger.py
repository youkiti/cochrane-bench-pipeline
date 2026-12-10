"""Tests for issue #17's curated adjudication ledger
(tasks/task2_adjudication_ledger.py, schemas.Task2AdjudicationLedgerEntry).

Fully offline/synthetic -- no dependency on data/, no network. `root=tmp_path`
throughout (mirrors tests/test_task2_study_worklist.py's convention) so
nothing here ever touches the real repo's data/ directory.
"""

from __future__ import annotations

import datetime as _dt

import pytest
from pydantic import ValidationError

from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import Task2AdjudicationLedgerEntry
from cochrane_bench.tasks.task2_adjudication_ledger import (
    append_ledger_entry,
    dedupe_ledger_entries,
    group_by_pmcid,
    load_ledger_entries,
    write_ledger_entries,
)

TIER = "cc-by-nc"


def _entry(**kwargs) -> Task2AdjudicationLedgerEntry:
    defaults = dict(
        pmcid="PMC1",
        tier=TIER,
        study_id="Smith 2019",
        kind="included",
        pmid="11112222",
        relation="same_report",
        rationale="Title/author/year match confirmed by hand.",
        adjudicated_by="reviewer_a",
        adjudicated_on="2026-08-28",
    )
    defaults.update(kwargs)
    return Task2AdjudicationLedgerEntry(**defaults)


# ---------------------------------------------------------------------------
# dedupe_ledger_entries
# ---------------------------------------------------------------------------
def test_dedupe_ledger_entries_keeps_last_for_same_identity():
    first = _entry(relation="same_study_other_report", rationale="initial guess")
    second = _entry(relation="same_report", rationale="corrected after review")
    out = dedupe_ledger_entries([first, second])
    assert len(out) == 1
    assert out[0].relation == "same_report"
    assert out[0].rationale == "corrected after review"


def test_dedupe_ledger_entries_keeps_distinct_identities():
    a = _entry(pmid="111")
    b = _entry(pmid="222")
    c = _entry(study_id="Jones 2020", pmid="333")
    out = dedupe_ledger_entries([a, b, c])
    assert {e.pmid for e in out} == {"111", "222", "333"}


def test_dedupe_ledger_entries_is_idempotent_on_already_deduped_input():
    entries = [_entry(pmid="111"), _entry(pmid="222")]
    once = dedupe_ledger_entries(entries)
    twice = dedupe_ledger_entries(once)
    assert [e.model_dump() for e in once] == [e.model_dump() for e in twice]


# ---------------------------------------------------------------------------
# load_ledger_entries / group_by_pmcid
# ---------------------------------------------------------------------------
def test_load_ledger_entries_empty_when_file_missing(tmp_path):
    assert load_ledger_entries(TIER, root=tmp_path) == []


def test_load_ledger_entries_reads_and_dedupes_from_disk(tmp_path):
    path = tier_paths(TIER, root=tmp_path)["task2_adjudication_ledger"]
    append_ledger_entry(TIER, _entry(pmid="111", relation="same_study_other_report"), root=tmp_path)
    append_ledger_entry(TIER, _entry(pmid="111", relation="same_report"), root=tmp_path)
    append_ledger_entry(TIER, _entry(pmid="222"), root=tmp_path)
    assert path.exists()

    loaded = load_ledger_entries(TIER, root=tmp_path)
    by_pmid = {e.pmid: e for e in loaded}
    assert set(by_pmid) == {"111", "222"}
    # Re-appended row (last-wins) supersedes the first.
    assert by_pmid["111"].relation == "same_report"


def test_group_by_pmcid():
    entries = [
        _entry(pmcid="PMC1", pmid="111"),
        _entry(pmcid="PMC1", pmid="222"),
        _entry(pmcid="PMC2", pmid="333"),
    ]
    grouped = group_by_pmcid(entries)
    assert set(grouped) == {"PMC1", "PMC2"}
    assert {e.pmid for e in grouped["PMC1"]} == {"111", "222"}
    assert [e.pmid for e in grouped["PMC2"]] == ["333"]


def test_group_by_pmcid_empty_input():
    assert group_by_pmcid([]) == {}


# ---------------------------------------------------------------------------
# append_ledger_entry / write_ledger_entries
# ---------------------------------------------------------------------------
def test_append_ledger_entry_creates_file_and_parent_dirs(tmp_path):
    path = tier_paths(TIER, root=tmp_path)["task2_adjudication_ledger"]
    assert not path.exists()
    append_ledger_entry(TIER, _entry(), root=tmp_path)
    assert path.exists()
    assert len(load_ledger_entries(TIER, root=tmp_path)) == 1


def test_write_ledger_entries_atomically_rewrites_whole_file(tmp_path):
    append_ledger_entry(TIER, _entry(pmid="111"), root=tmp_path)
    append_ledger_entry(TIER, _entry(pmid="222"), root=tmp_path)
    assert len(load_ledger_entries(TIER, root=tmp_path)) == 2

    write_ledger_entries(TIER, [_entry(pmid="999")], root=tmp_path)
    loaded = load_ledger_entries(TIER, root=tmp_path)
    assert [e.pmid for e in loaded] == ["999"]


def test_ledger_entry_kind_and_relation_round_trip(tmp_path):
    entry = _entry(kind="excluded", relation="same_study_other_report", pmid="555")
    append_ledger_entry(TIER, entry, root=tmp_path)
    [loaded] = load_ledger_entries(TIER, root=tmp_path)
    assert loaded.kind == "excluded"
    assert loaded.relation == "same_study_other_report"


# ---------------------------------------------------------------------------
# append_ledger_entry is the write chokepoint: stamps a blank adjudicated_on
# and returns the entry actually written.
# ---------------------------------------------------------------------------
def test_append_ledger_entry_stamps_blank_adjudicated_on_and_returns_it(tmp_path):
    entry = _entry(pmid="777", adjudicated_on="")
    returned = append_ledger_entry(TIER, entry, root=tmp_path)

    today = _dt.date.today().isoformat()
    assert returned.adjudicated_on == today
    [loaded] = load_ledger_entries(TIER, root=tmp_path)
    assert loaded.adjudicated_on == today


def test_write_ledger_entries_never_restamps_a_historical_date(tmp_path):
    # A full rewrite (e.g. retract's load-filter-rewrite of every OTHER row)
    # must leave an already-dated row byte-identical -- restamping here
    # would silently overwrite a human's real adjudication date.
    entry = _entry(pmid="888", adjudicated_on="2020-01-01")
    write_ledger_entries(TIER, [entry], root=tmp_path)
    [loaded] = load_ledger_entries(TIER, root=tmp_path)
    assert loaded.model_dump() == entry.model_dump()
    assert loaded.adjudicated_on == "2020-01-01"


# ---------------------------------------------------------------------------
# Task2AdjudicationLedgerEntry.pmid schema hardening: constrained to a plain
# digit string so a writer that bypasses the HTTP endpoint's own check
# cannot append a DOI/accession-shaped "pmid" that flows unchecked into gold.
# ---------------------------------------------------------------------------
def test_pmid_must_be_digits_only():
    with pytest.raises(ValidationError):
        _entry(pmid="10.1000/xyz")
    with pytest.raises(ValidationError):
        _entry(pmid="123\n")
