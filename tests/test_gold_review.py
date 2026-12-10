"""Task B: GoldReviewVerdict persistence -- save/load round-trip and the
incremental-flush rule (one file per review, written immediately, never
batched in memory)."""

from __future__ import annotations

import pytest

from cochrane_bench.eval.gold_review import (
    classify_verdict_tasks,
    load_verdict,
    merge_verdict,
    save_verdict,
    verdict_path,
    verdict_state,
)
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import GoldReviewVerdict, TaskVerdict


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


def test_save_flushes_to_disk_immediately(data_root):
    verdict = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        verdicts=[TaskVerdict(task="task1", status="ok", note="looks right")],
    )
    assert not verdict_path("cc-by", "PMC1").exists()
    save_verdict(verdict, reviewed_at="2026-07-08T00:00:00+00:00")
    # file exists after exactly one save call -- no batching.
    assert verdict_path("cc-by", "PMC1").exists()
    path = verdict_path("cc-by", "PMC1")
    assert path.exists()
    assert path.parent == tier_paths("cc-by")["gold_review"]


def test_save_load_round_trip(data_root):
    verdict = GoldReviewVerdict(
        pmcid="PMC2",
        tier="cc-by-nc",
        reviewer="youkiti",
        verdicts=[
            TaskVerdict(task="task1", status="ok"),
            TaskVerdict(task="task2", status="needs_fix", note="pmid mismatch"),
        ],
        overall_note="looks mostly fine",
    )
    save_verdict(verdict, reviewed_at="2026-07-08T00:00:00+00:00")

    loaded = load_verdict("cc-by-nc", "PMC2")
    assert loaded is not None
    assert loaded.pmcid == "PMC2"
    assert loaded.tier == "cc-by-nc"
    assert loaded.reviewer == "youkiti"
    assert loaded.overall_note == "looks mostly fine"
    assert loaded.reviewed_at == "2026-07-08T00:00:00+00:00"
    assert [v.model_dump() for v in loaded.verdicts] == [v.model_dump() for v in verdict.verdicts]

    # tiers stay separated: nothing was written under cc-by.
    assert load_verdict("cc-by", "PMC2") is None


def test_load_missing_returns_none(data_root):
    assert load_verdict("cc-by", "PMCNOPE") is None
    assert verdict_path("cc-by", "PMCNOPE").exists() is False


def test_save_stamps_reviewed_at_server_side_by_default(data_root):
    verdict = GoldReviewVerdict(pmcid="PMC3", tier="cc-by")
    assert verdict.reviewed_at == ""
    saved = save_verdict(verdict)  # no explicit reviewed_at -> stamped with "now"
    assert saved.reviewed_at != ""
    assert load_verdict("cc-by", "PMC3").reviewed_at == saved.reviewed_at


def test_resave_overwrites_single_file_no_duplicates(data_root):
    v1 = GoldReviewVerdict(pmcid="PMC4", tier="cc-by", verdicts=[TaskVerdict(task="task1", status="unsure")])
    save_verdict(v1, reviewed_at="t1")
    v2 = GoldReviewVerdict(pmcid="PMC4", tier="cc-by", verdicts=[TaskVerdict(task="task1", status="ok")])
    save_verdict(v2, reviewed_at="t2")

    loaded = load_verdict("cc-by", "PMC4")
    assert loaded.verdicts[0].status == "ok"
    assert loaded.reviewed_at == "t2"

    gold_review_dir = tier_paths("cc-by")["gold_review"]
    assert list(gold_review_dir.glob("PMC4*.json")) == [gold_review_dir / "PMC4.json"]


# ---------------------------------------------------------------------------
# merge_verdict -- pure function, no I/O. See its docstring in
# eval/gold_review.py for why this exists: saving one task's judgement must
# never silently re-stamp "verified against current gold" onto a DIFFERENT
# task the human never looked at this save.
# ---------------------------------------------------------------------------


def test_merge_verdict_no_existing_stamps_every_posted_task(data_root):
    posted = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        reviewer="youkiti",
        verdicts=[TaskVerdict(task="task1", status="ok"), TaskVerdict(task="task2", status="unsure")],
        overall_note="first pass",
    )
    gold_hashes = {"task1": "hash-t1", "task2": "hash-t2"}

    merged = merge_verdict(None, posted, gold_hashes, reviewed_at="2026-08-31T00:00:00+00:00")

    assert merged.pmcid == "PMC1"
    assert merged.tier == "cc-by"
    assert merged.reviewer == "youkiti"
    assert merged.overall_note == "first pass"
    by_task = {v.task: v for v in merged.verdicts}
    assert by_task["task1"].gold_hash == "hash-t1"
    assert by_task["task2"].gold_hash == "hash-t2"
    # Every posted task also gets the POSTed file-level reviewer and the
    # injected timestamp stamped onto its own per-task fields.
    assert by_task["task1"].reviewer == "youkiti"
    assert by_task["task2"].reviewer == "youkiti"
    assert by_task["task1"].reviewed_at == "2026-08-31T00:00:00+00:00"
    assert by_task["task2"].reviewed_at == "2026-08-31T00:00:00+00:00"


def test_merge_verdict_preserves_existing_task_gold_hash_untouched(data_root):
    """A task present ONLY in `existing` (not re-posted) must survive the
    merge with its gold_hash UNCHANGED -- an untouched task's provenance
    (fresh or stale) must not be silently reset by an unrelated save."""
    existing = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        reviewer="alice",
        verdicts=[
            TaskVerdict(
                task="task1",
                status="ok",
                note="looks right",
                gold_hash="stale-hash-t1",
                reviewer="alice",
                reviewed_at="2026-01-01T00:00:00+00:00",
            )
        ],
        overall_note="old note",
    )
    # This save only judges task2; task1 is untouched.
    posted = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        reviewer="bob",
        verdicts=[TaskVerdict(task="task2", status="needs_fix", note="pmid mismatch")],
        overall_note="new note",
    )
    # Even if the caller (wrongly) supplied a gold_hash for task2, and even
    # though `gold_hashes` here has a DIFFERENT value for task1 than what's
    # stored -- task1 must come back completely unchanged, not re-hashed.
    gold_hashes = {"task1": "current-hash-t1-DIFFERENT", "task2": "current-hash-t2"}

    merged = merge_verdict(
        existing, posted, gold_hashes, reviewed_at="2026-08-31T00:00:00+00:00"
    )

    by_task = {v.task: v for v in merged.verdicts}
    assert set(by_task) == {"task1", "task2"}
    # task1: untouched, byte-for-byte -- including its stale gold_hash, its
    # OWN reviewer (alice, not bob who is saving now), and its OWN
    # reviewed_at (never re-stamped "now" by bob's unrelated save).
    assert by_task["task1"].gold_hash == "stale-hash-t1"
    assert by_task["task1"].status == "ok"
    assert by_task["task1"].note == "looks right"
    assert by_task["task1"].reviewer == "alice"
    assert by_task["task1"].reviewed_at == "2026-01-01T00:00:00+00:00"
    # task2: re-stamped with the CURRENT gold_hash from `gold_hashes`, the
    # POSTing reviewer (bob), and this save's injected timestamp.
    assert by_task["task2"].gold_hash == "current-hash-t2"
    assert by_task["task2"].status == "needs_fix"
    assert by_task["task2"].reviewer == "bob"
    assert by_task["task2"].reviewed_at == "2026-08-31T00:00:00+00:00"
    # reviewer/overall_note come from `posted` (what's on screen right now).
    assert merged.reviewer == "bob"
    assert merged.overall_note == "new note"


def test_merge_verdict_resets_carry_forward_provenance_only_for_reposted_tasks(data_root):
    """A task that eval.carry_forward_verdicts.apply_tier previously advanced
    (carried_forward_from_gold_hash/carried_forward_at both non-empty) must
    lose that provenance the moment a HUMAN re-judges it this save -- those
    two fields claim "gold_hash was advanced without a human looking at the
    gold", and a re-post through the review app is exactly a human looking
    at the (current, gold_hashes-confirmed) gold. A DIFFERENT task in the
    same file that is NOT re-posted this save must keep its carry-forward
    provenance completely untouched, the same as its gold_hash/reviewer/
    reviewed_at already are (see the sibling test above)."""
    existing = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        reviewer="alice",
        verdicts=[
            TaskVerdict(
                task="task1",
                status="ok",
                gold_hash="carried-hash-t1",
                carried_forward_from_gold_hash="old-hash-t1",
                carried_forward_at="2026-09-20T00:00:00+00:00",
            ),
            TaskVerdict(
                task="task2",
                status="ok",
                gold_hash="carried-hash-t2",
                carried_forward_from_gold_hash="old-hash-t2",
                carried_forward_at="2026-09-20T00:00:00+00:00",
            ),
        ],
    )
    # This save re-judges task1 only; task2 is left alone.
    posted = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        reviewer="bob",
        verdicts=[TaskVerdict(task="task1", status="needs_fix", note="actually wrong")],
    )
    gold_hashes = {"task1": "carried-hash-t1", "task2": "carried-hash-t2"}

    merged = merge_verdict(
        existing, posted, gold_hashes, reviewed_at="2026-09-21T00:00:00+00:00"
    )
    by_task = {v.task: v for v in merged.verdicts}

    # task1: re-judged this save -- carry-forward provenance is gone.
    assert by_task["task1"].carried_forward_from_gold_hash == ""
    assert by_task["task1"].carried_forward_at == ""
    assert by_task["task1"].status == "needs_fix"

    # task2: untouched this save -- carry-forward provenance survives.
    assert by_task["task2"].carried_forward_from_gold_hash == "old-hash-t2"
    assert by_task["task2"].carried_forward_at == "2026-09-20T00:00:00+00:00"


def test_merge_verdict_posted_task_gold_hash_is_always_overwritten(data_root):
    """The server-trust rule documented in merge_verdict's own docstring:
    whatever gold_hash a client sends for a task it IS posting must be
    discarded -- merge_verdict decides the value from `gold_hashes`, never
    from `posted`."""
    posted = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        verdicts=[TaskVerdict(task="task1", status="ok", gold_hash="client-supplied-and-wrong")],
    )
    gold_hashes = {"task1": "server-computed-correct"}

    merged = merge_verdict(None, posted, gold_hashes, reviewed_at="2026-08-31T00:00:00+00:00")

    assert merged.verdicts[0].gold_hash == "server-computed-correct"


def test_merge_verdict_task_missing_from_gold_hashes_gets_empty_string(data_root):
    """A task posted but with no current gold (gold_hashes has no entry for
    it) gets gold_hash == "" -- the same "out of provenance" signal an
    orphaned verdict gets everywhere else, not a KeyError and not a stale
    leftover value."""
    posted = GoldReviewVerdict(
        pmcid="PMC1", tier="cc-by", verdicts=[TaskVerdict(task="task1", status="ok")]
    )
    merged = merge_verdict(
        None, posted, gold_hashes={}, reviewed_at="2026-08-31T00:00:00+00:00"
    )
    assert merged.verdicts[0].gold_hash == ""


def test_merge_verdict_result_sorted_by_task(data_root):
    existing = GoldReviewVerdict(
        pmcid="PMC1", tier="cc-by", verdicts=[TaskVerdict(task="task3", status="ok")]
    )
    posted = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        verdicts=[TaskVerdict(task="task1", status="ok"), TaskVerdict(task="task2", status="ok")],
    )
    merged = merge_verdict(
        existing,
        posted,
        gold_hashes={"task1": "h1", "task2": "h2"},
        reviewed_at="2026-08-31T00:00:00+00:00",
    )
    assert [v.task for v in merged.verdicts] == ["task1", "task2", "task3"]


def test_merge_verdict_is_pure_no_io(data_root, tmp_path):
    """No file is written and nothing is read from disk -- merge_verdict is
    the pure decision function; save_verdict is the I/O boundary. Runs
    entirely offline against in-memory models with no verdict file present
    anywhere under data_root."""
    posted = GoldReviewVerdict(
        pmcid="PMCNOPE", tier="cc-by", verdicts=[TaskVerdict(task="task1", status="ok")]
    )
    merge_verdict(None, posted, gold_hashes={"task1": "h1"}, reviewed_at="2026-08-31T00:00:00+00:00")
    assert not verdict_path("cc-by", "PMCNOPE").exists()  # nothing was written


# ---------------------------------------------------------------------------
# classify_verdict_tasks -- pure function, no I/O. The single source of
# truth for per-task staleness, shared by eval.audit_worklist.
# annotate_reviewed and eval.gold_review_report (see its own docstring).
# ---------------------------------------------------------------------------


def test_classify_verdict_tasks_fresh_task_is_absent_from_result(data_root):
    verdict = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        verdicts=[TaskVerdict(task="task1", status="ok", gold_hash="current-hash")],
    )
    stale = classify_verdict_tasks(verdict, {"task1": "current-hash"})
    assert stale == {}


def test_classify_verdict_tasks_orphaned_when_no_current_gold(data_root):
    """A verdict exists for a task, but that task has no gold row at all
    right now (missing from current_hashes) -- "orphaned", not "fresh"."""
    verdict = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        verdicts=[TaskVerdict(task="task2", status="ok", gold_hash="whatever")],
    )
    stale = classify_verdict_tasks(verdict, {})
    assert stale == {"task2": "orphaned"}


def test_classify_verdict_tasks_no_provenance_when_gold_hash_empty(data_root):
    """Gold exists now, but the verdict's gold_hash is "" -- it predates the
    field (or was built without it). Never assumed fresh."""
    verdict = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        verdicts=[TaskVerdict(task="task1", status="ok", gold_hash="")],
    )
    stale = classify_verdict_tasks(verdict, {"task1": "current-hash"})
    assert stale == {"task1": "no_provenance"}


def test_classify_verdict_tasks_gold_changed_when_hash_mismatch(data_root):
    verdict = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        verdicts=[TaskVerdict(task="task1", status="ok", gold_hash="old-hash")],
    )
    stale = classify_verdict_tasks(verdict, {"task1": "new-hash"})
    assert stale == {"task1": "gold_changed"}


def test_classify_verdict_tasks_mixed_tasks_only_reports_stale_ones(data_root):
    verdict = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        verdicts=[
            TaskVerdict(task="task1", status="ok", gold_hash="h1"),
            TaskVerdict(task="task2", status="ok", gold_hash="stale-h2"),
            TaskVerdict(task="task3", status="unsure", gold_hash=""),
        ],
    )
    stale = classify_verdict_tasks(
        verdict, {"task1": "h1", "task2": "h2-current", "task3": "h3-current"}
    )
    assert stale == {"task2": "gold_changed", "task3": "no_provenance"}


def test_classify_verdict_tasks_is_pure_no_io(data_root):
    """No file is read or written -- purely a function of its two
    arguments."""
    verdict = GoldReviewVerdict(
        pmcid="PMCNOPE",
        tier="cc-by",
        verdicts=[TaskVerdict(task="task1", status="ok", gold_hash="h1")],
    )
    classify_verdict_tasks(verdict, {"task1": "h1"})
    assert not verdict_path("cc-by", "PMCNOPE").exists()  # nothing was written


# ---------------------------------------------------------------------------
# verdict_state -- pure function, no I/O. The single source of truth for the
# stale/partial/complete priority order, shared by eval.audit_worklist.
# annotate_reviewed and eval.gold_review_report (see its own docstring).
# "unreviewed" is deliberately out of scope -- callers decide that
# themselves, before ever calling this function.
# ---------------------------------------------------------------------------


def test_verdict_state_stale_wins_over_partial(data_root):
    """Any stale task outranks an unjudged-but-required task."""
    state = verdict_state(
        stale_tasks={"task1": "gold_changed"},
        judged_tasks={"task1"},
        required_tasks=["task1", "task2"],  # task2 required but not judged
    )
    assert state == "stale"


def test_verdict_state_partial_when_a_required_task_is_unjudged(data_root):
    state = verdict_state(
        stale_tasks={},
        judged_tasks={"task1"},
        required_tasks=["task1", "task2"],
    )
    assert state == "partial"


def test_verdict_state_complete_when_every_required_task_judged_and_fresh(data_root):
    state = verdict_state(
        stale_tasks={},
        judged_tasks={"task1", "task2"},
        required_tasks=["task1", "task2"],
    )
    assert state == "complete"


def test_verdict_state_never_returns_unreviewed(data_root):
    """verdict_state has no "no verdict at all" branch -- even with empty
    judged/required tasks (nothing judged, nothing required), it returns
    "complete", not "unreviewed". Callers own that distinction themselves."""
    state = verdict_state(stale_tasks={}, judged_tasks=set(), required_tasks=[])
    assert state == "complete"


def test_verdict_state_is_pure_no_io(data_root):
    verdict_state(stale_tasks={}, judged_tasks={"task1"}, required_tasks=["task1"])
    assert not verdict_path("cc-by", "PMCNOPE").exists()  # nothing was written
