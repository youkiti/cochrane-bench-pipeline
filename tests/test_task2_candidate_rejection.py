"""Tests for issue #17's curated candidate-PMID rejections
(tasks/task2_candidate_rejection.py, schemas.Task2CandidateRejection).

Fully offline/synthetic -- no dependency on data/, no network. `root=tmp_path`
throughout (mirrors tests/test_task2_adjudication_ledger.py's convention) so
nothing here ever touches the real repo's data/ directory.
"""

from __future__ import annotations

import datetime as _dt

import pytest
from pydantic import ValidationError

from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import Task2CandidateRejection
from cochrane_bench.tasks.task2_candidate_rejection import (
    append_rejection,
    dedupe_rejections,
    group_by_study,
    load_rejections,
    write_rejections,
)

TIER = "cc-by-nc"


def _entry(**kwargs) -> Task2CandidateRejection:
    defaults = dict(
        pmcid="PMC1",
        tier=TIER,
        study_id="Smith 2019",
        kind="included",
        pmid="11112222",
        rationale="Different population; not the same study.",
        adjudicated_by="reviewer_a",
        adjudicated_on="2026-08-28",
    )
    defaults.update(kwargs)
    return Task2CandidateRejection(**defaults)


# ---------------------------------------------------------------------------
# dedupe_rejections
# ---------------------------------------------------------------------------
def test_dedupe_rejections_keeps_last_for_same_identity():
    first = _entry(rationale="initial guess")
    second = _entry(rationale="corrected after review")
    out = dedupe_rejections([first, second])
    assert len(out) == 1
    assert out[0].rationale == "corrected after review"


def test_dedupe_rejections_keeps_distinct_identities():
    a = _entry(pmid="111")
    b = _entry(pmid="222")
    c = _entry(study_id="Jones 2020", pmid="333")
    out = dedupe_rejections([a, b, c])
    assert {e.pmid for e in out} == {"111", "222", "333"}


def test_dedupe_rejections_is_idempotent_on_already_deduped_input():
    entries = [_entry(pmid="111"), _entry(pmid="222")]
    once = dedupe_rejections(entries)
    twice = dedupe_rejections(once)
    assert [e.model_dump() for e in once] == [e.model_dump() for e in twice]


# ---------------------------------------------------------------------------
# load_rejections / group_by_study
# ---------------------------------------------------------------------------
def test_load_rejections_empty_when_file_missing(tmp_path):
    assert load_rejections(TIER, root=tmp_path) == []


def test_load_rejections_reads_and_dedupes_from_disk(tmp_path):
    path = tier_paths(TIER, root=tmp_path)["task2_candidate_rejection"]
    append_rejection(TIER, _entry(pmid="111", rationale="first pass"), root=tmp_path)
    append_rejection(TIER, _entry(pmid="111", rationale="second look"), root=tmp_path)
    append_rejection(TIER, _entry(pmid="222"), root=tmp_path)
    assert path.exists()

    loaded = load_rejections(TIER, root=tmp_path)
    by_pmid = {e.pmid: e for e in loaded}
    assert set(by_pmid) == {"111", "222"}
    # Re-appended row (last-wins) supersedes the first.
    assert by_pmid["111"].rationale == "second look"


def test_group_by_study():
    entries = [
        _entry(pmcid="PMC1", study_id="Smith 2019", pmid="111"),
        _entry(pmcid="PMC1", study_id="Smith 2019", pmid="222"),
        _entry(pmcid="PMC1", study_id="Jones 2020", pmid="333"),
        _entry(pmcid="PMC2", study_id="Smith 2019", pmid="444"),
    ]
    grouped = group_by_study(entries)
    assert set(grouped) == {
        ("PMC1", "included", "Smith 2019"),
        ("PMC1", "included", "Jones 2020"),
        ("PMC2", "included", "Smith 2019"),
    }
    assert {e.pmid for e in grouped[("PMC1", "included", "Smith 2019")]} == {"111", "222"}
    assert [e.pmid for e in grouped[("PMC1", "included", "Jones 2020")]] == ["333"]


def test_group_by_study_empty_input():
    assert group_by_study([]) == {}


# ---------------------------------------------------------------------------
# append_rejection / write_rejections
# ---------------------------------------------------------------------------
def test_append_rejection_creates_file_and_parent_dirs(tmp_path):
    path = tier_paths(TIER, root=tmp_path)["task2_candidate_rejection"]
    assert not path.exists()
    append_rejection(TIER, _entry(), root=tmp_path)
    assert path.exists()
    assert len(load_rejections(TIER, root=tmp_path)) == 1


def test_write_rejections_atomically_rewrites_whole_file(tmp_path):
    append_rejection(TIER, _entry(pmid="111"), root=tmp_path)
    append_rejection(TIER, _entry(pmid="222"), root=tmp_path)
    assert len(load_rejections(TIER, root=tmp_path)) == 2

    write_rejections(TIER, [_entry(pmid="999")], root=tmp_path)
    loaded = load_rejections(TIER, root=tmp_path)
    assert [e.pmid for e in loaded] == ["999"]


def test_rejection_kind_round_trips(tmp_path):
    entry = _entry(kind="excluded", pmid="555")
    append_rejection(TIER, entry, root=tmp_path)
    [loaded] = load_rejections(TIER, root=tmp_path)
    assert loaded.kind == "excluded"


# ---------------------------------------------------------------------------
# append_rejection is the write chokepoint: stamps a blank adjudicated_on
# and returns the entry actually written.
# ---------------------------------------------------------------------------
def test_append_rejection_stamps_blank_adjudicated_on_and_returns_it(tmp_path):
    entry = _entry(pmid="777", adjudicated_on="")
    returned = append_rejection(TIER, entry, root=tmp_path)

    today = _dt.date.today().isoformat()
    assert returned.adjudicated_on == today
    [loaded] = load_rejections(TIER, root=tmp_path)
    assert loaded.adjudicated_on == today


def test_write_rejections_never_restamps_a_historical_date(tmp_path):
    # A full rewrite must leave an already-dated row byte-identical --
    # restamping here would silently overwrite a human's real rejection
    # date.
    entry = _entry(pmid="888", adjudicated_on="2020-01-01")
    write_rejections(TIER, [entry], root=tmp_path)
    [loaded] = load_rejections(TIER, root=tmp_path)
    assert loaded.model_dump() == entry.model_dump()
    assert loaded.adjudicated_on == "2020-01-01"


# ---------------------------------------------------------------------------
# Task2CandidateRejection.pmid schema hardening: constrained to a plain
# digit string so a writer that bypasses the HTTP endpoint's own check
# cannot append a DOI/accession-shaped "pmid".
# ---------------------------------------------------------------------------
def test_pmid_must_be_digits_only():
    with pytest.raises(ValidationError):
        _entry(pmid="10.1000/xyz")
    with pytest.raises(ValidationError):
        _entry(pmid="123\n")


# ---------------------------------------------------------------------------
# Task2CandidateRejection.rationale schema: optional (2026-09-15 owner
# decision) -- the positive determination this model records is the human's
# explicit rejection of one specific candidate PMID, not the presence of
# free text, so an empty/omitted rationale is accepted. pmid stays
# pattern-constrained (see test_pmid_must_be_digits_only above).
# ---------------------------------------------------------------------------
def test_rationale_is_optional():
    entry = Task2CandidateRejection(
        pmcid="PMC1",
        tier=TIER,
        study_id="Smith 2019",
        kind="included",
        pmid="11112222",
        adjudicated_by="reviewer_a",
        adjudicated_on="2026-08-28",
    )  # no rationale kwarg at all
    assert entry.rationale == ""


def test_rationale_accepts_empty_string():
    entry = _entry(rationale="")
    assert entry.rationale == ""


def test_rationale_accepts_whitespace_only():
    # No normalization/stripping -- a human's rationale (or lack of one) is
    # stored exactly as typed, same as every other free-text field.
    entry = _entry(rationale="   ")
    assert entry.rationale == "   "


def test_rationale_accepts_real_text():
    entry = _entry(rationale="different population; excluded on PICO grounds")
    assert entry.rationale == "different population; excluded on PICO grounds"
