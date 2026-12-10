"""Tests for issue #17's study-level terminal determination
(tasks/task2_study_closure.py, schemas.Task2StudyClosure).

Fully offline/synthetic -- no dependency on data/, no network. `root=tmp_path`
throughout (mirrors tests/test_task2_candidate_rejection.py's convention) so
nothing here ever touches the real repo's data/ directory.
"""

from __future__ import annotations

import datetime as _dt

import pytest
from pydantic import ValidationError

from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import Task2StudyClosure
from cochrane_bench.tasks.task2_study_closure import (
    append_closure,
    closure_by_study,
    dedupe_closures,
    load_closures,
    write_closures,
)

TIER = "cc-by-nc"


def _entry(**kwargs) -> Task2StudyClosure:
    defaults = dict(
        pmcid="PMC1",
        tier=TIER,
        study_id="Smith 2019",
        kind="included",
        reason="no_verified_pmid",
        rationale="Every known candidate was rejected; nothing else found.",
        search_attestations=["PubMed title phrase", "author + journal"],
        adjudicated_by="reviewer_a",
        adjudicated_on="2026-08-28",
    )
    defaults.update(kwargs)
    return Task2StudyClosure(**defaults)


# ---------------------------------------------------------------------------
# dedupe_closures
# ---------------------------------------------------------------------------
def test_dedupe_closures_keeps_last_for_same_identity():
    first = _entry(rationale="initial guess")
    second = _entry(rationale="corrected after review")
    out = dedupe_closures([first, second])
    assert len(out) == 1
    assert out[0].rationale == "corrected after review"


def test_dedupe_closures_keeps_distinct_identities():
    a = _entry(study_id="Smith 2019")
    b = _entry(study_id="Jones 2020")
    c = _entry(pmcid="PMC2", study_id="Smith 2019")
    out = dedupe_closures([a, b, c])
    assert {e.study_id for e in out} == {"Smith 2019", "Jones 2020"}
    assert len(out) == 3


def test_dedupe_closures_is_idempotent_on_already_deduped_input():
    entries = [_entry(study_id="Smith 2019"), _entry(study_id="Jones 2020")]
    once = dedupe_closures(entries)
    twice = dedupe_closures(once)
    assert [e.model_dump() for e in once] == [e.model_dump() for e in twice]


# ---------------------------------------------------------------------------
# load_closures / closure_by_study
# ---------------------------------------------------------------------------
def test_load_closures_empty_when_file_missing(tmp_path):
    assert load_closures(TIER, root=tmp_path) == []


def test_load_closures_reads_and_dedupes_from_disk(tmp_path):
    path = tier_paths(TIER, root=tmp_path)["task2_study_closure"]
    append_closure(TIER, _entry(study_id="Smith 2019", rationale="first pass"), root=tmp_path)
    append_closure(TIER, _entry(study_id="Smith 2019", rationale="second look"), root=tmp_path)
    append_closure(TIER, _entry(study_id="Jones 2020"), root=tmp_path)
    assert path.exists()

    loaded = load_closures(TIER, root=tmp_path)
    by_study = {e.study_id: e for e in loaded}
    assert set(by_study) == {"Smith 2019", "Jones 2020"}
    # Re-appended row (last-wins) supersedes the first.
    assert by_study["Smith 2019"].rationale == "second look"


def test_closure_by_study():
    entries = [
        _entry(pmcid="PMC1", study_id="Smith 2019"),
        _entry(pmcid="PMC1", study_id="Jones 2020"),
        _entry(pmcid="PMC2", study_id="Smith 2019"),
    ]
    by_study = closure_by_study(entries)
    assert set(by_study) == {
        ("PMC1", "included", "Smith 2019"),
        ("PMC1", "included", "Jones 2020"),
        ("PMC2", "included", "Smith 2019"),
    }
    assert by_study[("PMC1", "included", "Jones 2020")].study_id == "Jones 2020"
    # A study with no closure simply isn't a key -- callers use .get().
    assert by_study.get(("PMC3", "included", "Nope 1999")) is None


def test_closure_by_study_empty_input():
    assert closure_by_study([]) == {}


# ---------------------------------------------------------------------------
# append_closure / write_closures
# ---------------------------------------------------------------------------
def test_append_closure_creates_file_and_parent_dirs(tmp_path):
    path = tier_paths(TIER, root=tmp_path)["task2_study_closure"]
    assert not path.exists()
    append_closure(TIER, _entry(), root=tmp_path)
    assert path.exists()
    assert len(load_closures(TIER, root=tmp_path)) == 1


def test_write_closures_atomically_rewrites_whole_file(tmp_path):
    append_closure(TIER, _entry(study_id="Smith 2019"), root=tmp_path)
    append_closure(TIER, _entry(study_id="Jones 2020"), root=tmp_path)
    assert len(load_closures(TIER, root=tmp_path)) == 2

    write_closures(TIER, [_entry(study_id="Doe 2021")], root=tmp_path)
    loaded = load_closures(TIER, root=tmp_path)
    assert [e.study_id for e in loaded] == ["Doe 2021"]


def test_closure_kind_round_trips(tmp_path):
    entry = _entry(kind="excluded", study_id="Smith 2019")
    append_closure(TIER, entry, root=tmp_path)
    [loaded] = load_closures(TIER, root=tmp_path)
    assert loaded.kind == "excluded"


# ---------------------------------------------------------------------------
# append_closure is the write chokepoint: stamps a blank adjudicated_on and
# returns the entry actually written.
# ---------------------------------------------------------------------------
def test_append_closure_stamps_blank_adjudicated_on_and_returns_it(tmp_path):
    entry = _entry(study_id="Smith 2019", adjudicated_on="")
    returned = append_closure(TIER, entry, root=tmp_path)

    today = _dt.date.today().isoformat()
    assert returned.adjudicated_on == today
    [loaded] = load_closures(TIER, root=tmp_path)
    assert loaded.adjudicated_on == today


def test_write_closures_never_restamps_a_historical_date(tmp_path):
    # A full rewrite must leave an already-dated row byte-identical --
    # restamping here would silently overwrite a human's real closure date.
    entry = _entry(study_id="Smith 2019", adjudicated_on="2020-01-01")
    write_closures(TIER, [entry], root=tmp_path)
    [loaded] = load_closures(TIER, root=tmp_path)
    assert loaded.model_dump() == entry.model_dump()
    assert loaded.adjudicated_on == "2020-01-01"


# ---------------------------------------------------------------------------
# Task2StudyClosure schema hardening.
# ---------------------------------------------------------------------------
def test_invalid_reason_rejected():
    with pytest.raises(ValidationError):
        _entry(reason="not_in_pubmed")  # legacy label, not part of this model's vocabulary


def test_rationale_is_optional():
    # 2026-09-15 owner decision: the "positive determination, not an
    # empty-search inference" guarantee is already carried by `reason` +
    # `search_attestations`, so rationale may be omitted entirely.
    entry = Task2StudyClosure(
        pmcid="PMC1",
        tier=TIER,
        study_id="Smith 2019",
        kind="included",
        reason="no_verified_pmid",
        search_attestations=["PubMed title phrase"],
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
    entry = _entry(rationale="exhausted every candidate; none matched on any field")
    assert entry.rationale == "exhausted every candidate; none matched on any field"


def test_search_attestations_is_optional():
    # 2026-09-15 owner decision: the "positive determination, not an
    # empty-search inference" guarantee is carried by `reason` plus the
    # human's explicit close action in the UI, so search_attestations may
    # be omitted entirely.
    entry = Task2StudyClosure(
        pmcid="PMC1",
        tier=TIER,
        study_id="Smith 2019",
        kind="included",
        reason="no_verified_pmid",
        rationale="exhausted every candidate",
        adjudicated_by="reviewer_a",
        adjudicated_on="2026-08-28",
    )  # no search_attestations kwarg at all
    assert entry.search_attestations == []


def test_search_attestations_accepts_empty_list():
    entry = _entry(search_attestations=[])
    assert entry.search_attestations == []


def test_search_attestations_rejects_blank_entries():
    with pytest.raises(ValidationError):
        _entry(search_attestations=["PubMed title phrase", "   "])
    with pytest.raises(ValidationError):
        _entry(search_attestations=[""])


def test_search_attestations_accepts_real_entries():
    entry = _entry(search_attestations=["PubMed title phrase", "registry accession"])
    assert entry.search_attestations == ["PubMed title phrase", "registry accession"]


def test_search_attestations_stored_verbatim_no_dedup():
    # The model trusts the self-report as-is -- no normalization/dedup.
    entry = _entry(search_attestations=["PubMed", "PubMed", "  PubMed  "])
    assert entry.search_attestations == ["PubMed", "PubMed", "  PubMed  "]


# ---------------------------------------------------------------------------
# known_candidate_pmids (2026-08-31 fix, issue #17 owner review): schema
# default value and round-trip. Server-side stamping (POST
# /api/adjudication/close discarding whatever a client sends and replacing
# it with the queue's own candidate PMIDs) is a review_app/app.py concern,
# tested in tests/test_review_app.py -- this file only covers the schema
# itself.
# ---------------------------------------------------------------------------
def test_known_candidate_pmids_defaults_to_empty_list():
    # Existing on-disk rows all predate this field (measured 2026-08-31: the
    # closure file has zero rows in the real corpus, so there is no
    # migration burden) -- every one must still parse, with this field
    # reading as [].
    entry = _entry()
    assert entry.known_candidate_pmids == []


def test_known_candidate_pmids_round_trips_through_append_and_load(tmp_path):
    entry = _entry(known_candidate_pmids=["111", "222"])
    append_closure(TIER, entry, root=tmp_path)
    [loaded] = load_closures(TIER, root=tmp_path)
    assert loaded.known_candidate_pmids == ["111", "222"]


def test_known_candidate_pmids_empty_list_round_trips(tmp_path):
    # The common case (a candidate-zero pending study at closure time) --
    # an empty list must round-trip as an empty list, not vanish/default
    # away into something read-time ambiguous.
    entry = _entry(known_candidate_pmids=[])
    append_closure(TIER, entry, root=tmp_path)
    [loaded] = load_closures(TIER, root=tmp_path)
    assert loaded.known_candidate_pmids == []
