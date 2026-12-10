"""Tests for the 2026-09-20 owner-decided verdict carry-forward
(eval/carry_forward_verdicts.py): letting a stale gold-review verdict's
`TaskVerdict.gold_hash` advance to the CURRENT gold hash WITHOUT a human
re-judging it, but only for a task whose gold row changed by whitespace
alone since it was judged (the motivating case: PR #73's `<break/>` fix).

Fully offline/synthetic -- no dependency on data/, no network. Every gold
row and verdict file lives under a tmp COCHRANE_BENCH_DATA_ROOT (the
"current" gold) plus one or more separately-rooted "old gold" directories
that stand in for a rebuilt-at-an-earlier-commit snapshot.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import cochrane_bench.eval.carry_forward_verdicts as carry_forward_verdicts_module
from cochrane_bench.corpus.manifest import append_jsonl, write_jsonl
from cochrane_bench.eval.carry_forward_verdicts import (
    STATES,
    CarryForwardPlan,
    apply_tier,
    plan_tier,
    strip_whitespace,
)
from cochrane_bench.eval.gold_review import load_verdict, save_verdict
from cochrane_bench.hashing import record_sha256
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    EligibilityCriteria,
    GoldReviewVerdict,
    Task1Gold,
    Task2Gold,
    Task3Gold,
    TaskVerdict,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES

TIER = "cc-by"


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


def _gold_dir(tier: str = TIER) -> Path:
    return tier_paths(tier)["gold"]


def _task1(pmcid: str, outcomes: str, tier: str = TIER) -> Task1Gold:
    return Task1Gold(
        pmcid=pmcid,
        tier=tier,
        eligibility=EligibilityCriteria(types_of_outcomes=outcomes),
        search_strategies=[],
    )


def _task2(pmcid: str, tier: str = TIER) -> Task2Gold:
    return Task2Gold(pmcid=pmcid, tier=tier)


def _hash(row) -> str:
    return record_sha256(row.model_dump(mode="json"))


def _gold_review_dir(tier: str = TIER) -> Path:
    return tier_paths(tier)["gold_review"]


# ---------------------------------------------------------------------------
# strip_whitespace -- pure-function tests of the whitespace-only-change rule.
# ---------------------------------------------------------------------------
def test_strip_whitespace_scalars_pass_through():
    assert strip_whitespace(None) is None
    assert strip_whitespace(True) is True
    assert strip_whitespace(False) is False
    assert strip_whitespace(3) == 3
    assert strip_whitespace(3.5) == 3.5


def test_strip_whitespace_treats_a_gained_word_boundary_space_as_no_change():
    # The exact PR #73 <break/> shape: a space inserted where none existed.
    assert strip_whitespace("randomisedParticipants") == strip_whitespace(
        "randomised Participants"
    )


def test_strip_whitespace_rejects_a_real_word_change():
    assert strip_whitespace("randomised") != strip_whitespace("randomized")


def test_strip_whitespace_is_order_sensitive():
    assert strip_whitespace("a b") != strip_whitespace("b a")


def test_strip_whitespace_recurses_into_nested_list_and_dict():
    old = {
        "database": "MEDLINE",
        "lines": ["#1 randomisedParticipants", "#2 foo"],
    }
    new = {
        "database": "MEDLINE",
        "lines": ["#1 randomised Participants", "#2 foo"],
    }
    assert strip_whitespace(old) == strip_whitespace(new)


def test_strip_whitespace_nested_real_change_still_differs():
    old = {"lines": ["#1 randomised trial"]}
    new = {"lines": ["#1 randomized trial"]}
    assert strip_whitespace(old) != strip_whitespace(new)


def test_strip_whitespace_dict_key_set_change_is_not_equal():
    # A gold row that gained/lost a field must never be treated as a match,
    # even if every shared key's value is whitespace-identical.
    a = {"database": "MEDLINE"}
    b = {"database": "MEDLINE", "extra": ""}
    assert strip_whitespace(a) != strip_whitespace(b)


# ---------------------------------------------------------------------------
# plan_tier: the seven-state classification. One shared fixture builds all
# seven states at once so the carry_forward review can also carry an
# untouched sibling task (task2), which doubles as the "selective update,
# other tasks in the same file are left alone" check used by the
# apply_tier tests below.
# ---------------------------------------------------------------------------
def _build_seven_state_fixture(tmp_path: Path) -> dict:
    gold_dir = _gold_dir()

    # PMCFRESH/task1: verdict already matches current gold.
    fresh_row = _task1("PMCFRESH", "fresh outcomes text")

    # PMCNOPROV/task1: current gold exists, verdict has gold_hash == "".
    noprov_row = _task1("PMCNOPROV", "no provenance text")

    # PMCORPHAN/task1: verdict names a task with NO current gold row at all
    # -- deliberately absent from the current gold file below.

    # PMCCARRY/task1: whitespace-only change since judged -> carry_forward.
    carry_old = _task1("PMCCARRY", "randomisedParticipants")
    carry_current = _task1("PMCCARRY", "randomised Participants")
    # PMCCARRY/task2: already fresh -- must stay untouched by apply_tier
    # even though task1 in the SAME file gets rewritten.
    carry_task2 = _task2("PMCCARRY")

    # PMCCHANGED/task1: old row locatable by hash, but a REAL content
    # change (not just whitespace) since judged -> content_changed.
    changed_old = _task1("PMCCHANGED", "randomised trial")
    changed_current = _task1("PMCCHANGED", "randomized trial")

    # PMCNOTREPR/task2: current gold exists, but no supplied old-gold
    # directory has a task2 file at all (let alone a matching row) ->
    # not_reproduced. Also exercises "a directory missing this task's file
    # is silently skipped".
    notrepr_current = _task2("PMCNOTREPR")

    write_jsonl(
        gold_dir / GOLD_FILES["task1"],
        [fresh_row, noprov_row, carry_current, changed_current],
    )
    write_jsonl(
        gold_dir / GOLD_FILES["task2"],
        [carry_task2, notrepr_current],
    )

    old_dir = tmp_path / "old_gold_v1"
    old_dir.mkdir()
    # Only task1 exists in this snapshot -- task2 is absent entirely, which
    # is what makes PMCNOTREPR's task2 verdict unreproducible.
    write_jsonl(old_dir / GOLD_FILES["task1"], [carry_old, changed_old])

    reviewed_at = "2026-01-01T00:00:00+00:00"

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMCFRESH",
            tier=TIER,
            verdicts=[TaskVerdict(task="task1", status="ok", gold_hash=_hash(fresh_row))],
        ),
        reviewed_at=reviewed_at,
    )
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMCNOPROV",
            tier=TIER,
            verdicts=[TaskVerdict(task="task1", status="ok", gold_hash="")],
        ),
        reviewed_at=reviewed_at,
    )
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMCORPHAN",
            tier=TIER,
            verdicts=[
                TaskVerdict(task="task1", status="ok", gold_hash="a" * 64)
            ],
        ),
        reviewed_at=reviewed_at,
    )
    # PMCEMPTYORPHAN/task1: gold_hash == "" AND no current gold row either
    # -- must classify as orphaned, matching eval.gold_review.
    # classify_verdict_tasks's own priority (current_hash is None wins
    # before an empty gold_hash is even considered), not as no_provenance.
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMCEMPTYORPHAN",
            tier=TIER,
            verdicts=[TaskVerdict(task="task1", status="ok", gold_hash="")],
        ),
        reviewed_at=reviewed_at,
    )
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMCCARRY",
            tier=TIER,
            reviewer="alice",
            overall_note="looks fine overall",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="needs_fix",
                    note="check wording",
                    reviewer="alice",
                    reviewed_at=reviewed_at,
                    gold_hash=_hash(carry_old),
                ),
                TaskVerdict(
                    task="task2",
                    status="ok",
                    note="fine",
                    reviewer="alice",
                    reviewed_at=reviewed_at,
                    gold_hash=_hash(carry_task2),
                ),
            ],
        ),
        reviewed_at=reviewed_at,
    )
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMCCHANGED",
            tier=TIER,
            verdicts=[
                TaskVerdict(task="task1", status="ok", gold_hash=_hash(changed_old))
            ],
        ),
        reviewed_at=reviewed_at,
    )
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMCNOTREPR",
            tier=TIER,
            verdicts=[TaskVerdict(task="task2", status="ok", gold_hash="b" * 64)],
        ),
        reviewed_at=reviewed_at,
    )

    # A verdict file that isn't valid JSON at all.
    gold_review_dir = _gold_review_dir()
    gold_review_dir.mkdir(parents=True, exist_ok=True)
    (gold_review_dir / "PMCBAD.json").write_text("{not valid json", encoding="utf-8")

    return {
        "old_dir": old_dir,
        "carry_old_hash": _hash(carry_old),
        "carry_current_hash": _hash(carry_current),
    }


def test_plan_tier_classifies_all_seven_states(data_root, tmp_path):
    fixture = _build_seven_state_fixture(tmp_path)
    plan = plan_tier(TIER, [fixture["old_dir"]])

    assert isinstance(plan, CarryForwardPlan)
    assert set(plan.counts) == set(STATES)
    # PMCFRESH/task1 and PMCCARRY/task2 (already matching current gold).
    assert plan.counts["fresh"] == 2
    assert plan.counts["no_provenance"] == 1  # PMCNOPROV/task1
    # PMCORPHAN/task1 (non-empty gold_hash) and PMCEMPTYORPHAN/task1
    # (empty gold_hash) -- both orphaned because neither has a current
    # gold row; the empty-hash one proves "current gold row missing" is
    # checked before "gold_hash empty", matching classify_verdict_tasks.
    assert plan.counts["orphaned"] == 2
    assert plan.counts["carry_forward"] == 1  # PMCCARRY/task1
    assert plan.counts["content_changed"] == 1  # PMCCHANGED/task1
    assert plan.counts["not_reproduced"] == 1  # PMCNOTREPR/task2
    assert plan.counts["unreadable_verdict_file"] == 1  # PMCBAD.json

    row = plan.carry_forward[0]
    assert row.pmcid == "PMCCARRY"
    assert row.task == "task1"
    assert row.old_gold_hash == fixture["carry_old_hash"]
    assert row.new_gold_hash == fixture["carry_current_hash"]
    assert row.found_in == str(fixture["old_dir"])

    assert [ct.pmcid for ct in plan.content_changed] == ["PMCCHANGED"]
    assert [nr.pmcid for nr in plan.not_reproduced] == ["PMCNOTREPR"]
    assert plan.unreadable_files == [str(_gold_review_dir() / "PMCBAD.json")]


def test_plan_tier_raises_for_missing_old_gold_dir(data_root, tmp_path):
    missing = tmp_path / "does_not_exist"
    with pytest.raises(ValueError, match=re.escape(str(missing))):
        plan_tier(TIER, [missing])


def test_old_gold_dirs_searched_in_order_first_match_wins(data_root, tmp_path):
    pmcid = "PMCORDER"
    old_row = _task1(pmcid, "randomisedParticipants")
    current_row = _task1(pmcid, "randomised Participants")
    write_jsonl(_gold_dir() / GOLD_FILES["task1"], [current_row])

    dir_a = tmp_path / "old_a"  # does not contain this pmcid's row at all
    dir_a.mkdir()
    write_jsonl(dir_a / GOLD_FILES["task1"], [_task1("OTHER", "unrelated text")])

    dir_b = tmp_path / "old_b"  # contains the matching row
    dir_b.mkdir()
    write_jsonl(dir_b / GOLD_FILES["task1"], [old_row])

    save_verdict(
        GoldReviewVerdict(
            pmcid=pmcid,
            tier=TIER,
            verdicts=[TaskVerdict(task="task1", status="ok", gold_hash=_hash(old_row))],
        ),
        reviewed_at="2026-01-01T00:00:00+00:00",
    )

    plan = plan_tier(TIER, [dir_a, dir_b])
    assert plan.counts["carry_forward"] == 1
    assert plan.carry_forward[0].found_in == str(dir_b)


def test_plan_tier_flags_pmcid_filename_mismatch_as_unreadable(data_root, tmp_path):
    """apply_tier's writer (eval.gold_review.save_verdict) decides its
    output path from the MODEL's own pmcid, never from the filename this
    plan found it at -- so a file whose pmcid disagrees with its own name
    must be treated as unsafe to act on, the same as an unparseable file,
    rather than classified under whatever pmcid the filename suggests."""
    gold_review_dir = _gold_review_dir()
    gold_review_dir.mkdir(parents=True, exist_ok=True)
    verdict = GoldReviewVerdict(
        pmcid="PMCREAL",
        tier=TIER,
        verdicts=[TaskVerdict(task="task1", status="ok", gold_hash="a" * 64)],
    )
    mismatched_path = gold_review_dir / "PMCWRONG.json"
    mismatched_path.write_text(verdict.model_dump_json(indent=2), encoding="utf-8")
    before = mismatched_path.read_bytes()

    old_dir = tmp_path / "old"
    old_dir.mkdir()

    plan = plan_tier(TIER, [old_dir])
    assert plan.counts["unreadable_verdict_file"] == 1
    assert plan.unreadable_files == [str(mismatched_path)]
    assert plan.counts["carry_forward"] == 0

    result = apply_tier(TIER, [old_dir], now="2026-09-22T00:00:00+00:00")
    assert result["written"] == []
    # The mismatched file itself is untouched...
    assert mismatched_path.read_bytes() == before
    # ...and nothing was created at the path save_verdict WOULD have used
    # for this verdict's own pmcid (PMCREAL.json).
    assert not (gold_review_dir / "PMCREAL.json").exists()


def test_plan_tier_flags_tier_mismatch_as_unreadable(data_root, tmp_path):
    """Same guard as the filename-mismatch test above, for the OTHER half
    of save_verdict's write-path decision: a verdict file physically sitting
    under cc-by's gold_review/ but whose own `tier` field says cc-by-nc
    must not be classified against cc-by's gold -- acting on it would let
    apply_tier plan against this file but write under the OTHER tier's
    directory, crossing the cc-by/cc-by-nc separation this repo never
    allows."""
    gold_review_dir = _gold_review_dir(TIER)
    gold_review_dir.mkdir(parents=True, exist_ok=True)
    pmcid = "PMCTIERX"
    verdict = GoldReviewVerdict(
        pmcid=pmcid,
        tier="cc-by-nc",
        verdicts=[TaskVerdict(task="task1", status="ok", gold_hash="b" * 64)],
    )
    mismatched_path = gold_review_dir / f"{pmcid}.json"
    mismatched_path.write_text(verdict.model_dump_json(indent=2), encoding="utf-8")
    before = mismatched_path.read_bytes()

    old_dir = tmp_path / "old"
    old_dir.mkdir()

    plan = plan_tier(TIER, [old_dir])
    assert plan.counts["unreadable_verdict_file"] == 1
    assert plan.unreadable_files == [str(mismatched_path)]

    result = apply_tier(TIER, [old_dir], now="2026-09-22T00:00:00+00:00")
    assert result["written"] == []
    assert mismatched_path.read_bytes() == before
    # Nothing was created under the OTHER tier's gold_review dir either --
    # save_verdict would have written there for this verdict's own tier.
    assert not (tier_paths("cc-by-nc")["gold_review"] / f"{pmcid}.json").exists()


def test_old_index_only_retains_wanted_hashes(data_root, tmp_path):
    """_build_old_index must not hold a row in memory unless its hash is
    one plan_tier actually asked for -- every other row is hashed (there is
    no other way to know it doesn't match) but discarded immediately."""
    from cochrane_bench.eval.carry_forward_verdicts import _build_old_index

    wanted_row = _task1("PMCWANTED", "randomisedParticipants")
    unrelated_row = _task1("PMCUNRELATED", "totally unrelated content")
    old_dir = tmp_path / "old"
    old_dir.mkdir()
    write_jsonl(old_dir / GOLD_FILES["task1"], [wanted_row, unrelated_row])

    wanted_hash = _hash(wanted_row)
    index = _build_old_index("task1", [old_dir], {wanted_hash})

    assert set(index) == {wanted_hash}
    assert index[wanted_hash][0]["pmcid"] == "PMCWANTED"

    # An empty wanted set means nothing is read/retained at all.
    assert _build_old_index("task1", [old_dir], set()) == {}


def test_plan_tier_classification_unaffected_by_unrelated_old_rows(data_root, tmp_path):
    """An old-gold snapshot in real use holds every review's row, not just
    the handful a stale verdict cares about -- an unrelated row sitting
    alongside the wanted ones in the same file must not change the
    classification (proves the restricted index keys strictly off hash,
    not off position or pmcid ordering)."""
    fixture = _build_seven_state_fixture(tmp_path)
    append_jsonl(
        fixture["old_dir"] / GOLD_FILES["task1"],
        _task1("PMCUNRELATED", "some unrelated text nobody references"),
    )

    plan = plan_tier(TIER, [fixture["old_dir"]])
    assert plan.counts["carry_forward"] == 1
    assert plan.carry_forward[0].pmcid == "PMCCARRY"
    assert plan.counts["content_changed"] == 1


# ---------------------------------------------------------------------------
# apply_tier: writing, preservation, idempotency, dry-run-writes-nothing.
# ---------------------------------------------------------------------------
def test_apply_tier_updates_only_carry_forward_and_preserves_everything_else(
    data_root, tmp_path
):
    fixture = _build_seven_state_fixture(tmp_path)

    # Snapshot every verdict file's bytes before apply, so the
    # content_changed / not_reproduced / no_provenance files can be proven
    # byte-for-byte untouched afterward.
    gold_review_dir = _gold_review_dir()
    before = {
        p.name: p.read_bytes() for p in gold_review_dir.glob("*.json")
    }

    result = apply_tier(TIER, [fixture["old_dir"]], now="2026-09-20T12:00:00+00:00")
    assert len(result["written"]) == 1
    assert result["written"][0].pmcid == "PMCCARRY"

    after = {p.name: p.read_bytes() for p in gold_review_dir.glob("*.json")}

    # Every file except PMCCARRY.json is byte-for-byte identical.
    for name in before:
        if name == "PMCCARRY.json":
            continue
        assert after[name] == before[name], f"{name} changed but should not have"

    updated = load_verdict(TIER, "PMCCARRY")
    by_task = {v.task: v for v in updated.verdicts}

    task1 = by_task["task1"]
    assert task1.gold_hash == fixture["carry_current_hash"]
    assert task1.carried_forward_from_gold_hash == fixture["carry_old_hash"]
    assert task1.carried_forward_at == "2026-09-20T12:00:00+00:00"
    # The human judgement itself is untouched.
    assert task1.status == "needs_fix"
    assert task1.note == "check wording"
    assert task1.reviewer == "alice"
    assert task1.reviewed_at == "2026-01-01T00:00:00+00:00"

    task2 = by_task["task2"]
    assert task2.carried_forward_from_gold_hash == ""
    assert task2.carried_forward_at == ""
    assert task2.status == "ok"
    assert task2.note == "fine"
    assert task2.reviewer == "alice"
    assert task2.reviewed_at == "2026-01-01T00:00:00+00:00"

    # File-level fields preserved -- save_verdict was told the file's own
    # existing reviewed_at explicitly, not re-stamped with "now".
    assert updated.reviewer == "alice"
    assert updated.overall_note == "looks fine overall"
    assert updated.reviewed_at == "2026-01-01T00:00:00+00:00"


def test_dry_run_writes_nothing(data_root, tmp_path):
    fixture = _build_seven_state_fixture(tmp_path)
    gold_review_dir = _gold_review_dir()
    before = {p.name: p.read_bytes() for p in gold_review_dir.glob("*.json")}

    plan_tier(TIER, [fixture["old_dir"]])  # dry run: no writes

    after = {p.name: p.read_bytes() for p in gold_review_dir.glob("*.json")}
    assert after == before


def test_apply_is_idempotent(data_root, tmp_path):
    fixture = _build_seven_state_fixture(tmp_path)

    first = apply_tier(TIER, [fixture["old_dir"]], now="2026-09-20T12:00:00+00:00")
    assert len(first["written"]) == 1

    after_first = (_gold_review_dir() / "PMCCARRY.json").read_bytes()

    second = apply_tier(TIER, [fixture["old_dir"]], now="2026-09-21T00:00:00+00:00")
    assert second["written"] == []
    assert second["plan"].counts["carry_forward"] == 0

    after_second = (_gold_review_dir() / "PMCCARRY.json").read_bytes()
    assert after_second == after_first


def test_apply_tier_skips_task_changed_since_plan_but_still_writes_sibling_task(
    data_root, tmp_path, monkeypatch
):
    """Running this CLI while the review app is open is an ordinary use of
    this tool, not a contrived scenario -- a human can re-judge the exact
    task apply_tier is about to carry forward in the window between
    apply_tier's own internal plan_tier() call (a direct file read, at the
    very top of apply_tier) and its later load_verdict() call for that same
    pmcid (in the write loop). This simulates exactly that window: the
    review's file starts with TWO carry_forward-eligible tasks (task1,
    task3); apply_tier's `load_verdict` is patched so that the FIRST time
    it is asked for this pmcid, it first ACTUALLY REWRITES the on-disk file
    (via the real save_verdict) the way review_app's post_verdict/
    merge_verdict would for a live re-judgement of task1 -- gold_hash set
    to the current confirmed hash, carry-forward provenance reset to "",
    a new reviewer/status/note/reviewed_at -- leaving task3 untouched, and
    only THEN returns the (now genuinely changed) verdict, so apply_tier's
    write step sees real post-race content, not a synthetic stand-in."""
    pmcid = "PMCRACE"
    gold_dir = _gold_dir()

    task1_old = _task1(pmcid, "randomisedParticipants")
    task1_current = _task1(pmcid, "randomised Participants")
    task3_old = Task3Gold(pmcid=pmcid, tier=TIER, included_study_ids=["StudyXrandomised"])
    task3_current = Task3Gold(pmcid=pmcid, tier=TIER, included_study_ids=["StudyX randomised"])

    write_jsonl(gold_dir / GOLD_FILES["task1"], [task1_current])
    write_jsonl(gold_dir / GOLD_FILES["task3"], [task3_current])

    old_dir = tmp_path / "old"
    old_dir.mkdir()
    write_jsonl(old_dir / GOLD_FILES["task1"], [task1_old])
    write_jsonl(old_dir / GOLD_FILES["task3"], [task3_old])

    reviewed_at = "2026-01-01T00:00:00+00:00"
    task1_old_hash = _hash(task1_old)
    task1_current_hash = _hash(task1_current)
    task3_old_hash = _hash(task3_old)
    task3_current_hash = _hash(task3_current)

    save_verdict(
        GoldReviewVerdict(
            pmcid=pmcid,
            tier=TIER,
            reviewer="alice",
            overall_note="both look right",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="ok",
                    note="fine",
                    reviewer="alice",
                    reviewed_at=reviewed_at,
                    gold_hash=task1_old_hash,
                ),
                TaskVerdict(
                    task="task3",
                    status="ok",
                    note="also fine",
                    reviewer="alice",
                    reviewed_at=reviewed_at,
                    gold_hash=task3_old_hash,
                ),
            ],
        ),
        reviewed_at=reviewed_at,
    )

    # Sanity: before any race, both tasks plan as carry_forward.
    plan_before_race = plan_tier(TIER, [old_dir])
    assert {row.task for row in plan_before_race.carry_forward} == {"task1", "task3"}

    real_load_verdict = carry_forward_verdicts_module.load_verdict
    raced = False

    def racy_load_verdict(t, p):
        nonlocal raced
        if p == pmcid and not raced:
            raced = True
            existing = real_load_verdict(t, p)
            by_task = {v.task: v for v in existing.verdicts}
            by_task["task1"] = by_task["task1"].model_copy(
                update={
                    "status": "needs_fix",
                    "note": "actually wrong, re-judged live",
                    "reviewer": "bob",
                    "reviewed_at": "2026-09-22T00:00:00+00:00",
                    "gold_hash": task1_current_hash,
                    "carried_forward_from_gold_hash": "",
                    "carried_forward_at": "",
                }
            )
            raced_verdict = existing.model_copy(
                update={
                    "verdicts": [by_task["task1"], by_task["task3"]],
                    "reviewer": "bob",
                }
            )
            save_verdict(raced_verdict, reviewed_at="2026-09-22T00:00:00+00:00")
        return real_load_verdict(t, p)

    monkeypatch.setattr(carry_forward_verdicts_module, "load_verdict", racy_load_verdict)

    result = apply_tier(TIER, [old_dir], now="2026-09-22T12:00:00+00:00")

    # (1) task1 was NOT updated by apply_tier -- its final gold_hash is
    # exactly what the race set it to, not row.new_gold_hash.
    # (3) it is reported in skipped_changed_since_plan.
    skipped = result["skipped_changed_since_plan"]
    assert [(row.pmcid, row.task) for row in skipped] == [(pmcid, "task1")]
    assert skipped[0].old_gold_hash == task1_old_hash

    # (4) task3 -- the OTHER, unrelated carry_forward task in the SAME
    # file -- was still applied correctly.
    written = result["written"]
    assert [(row.pmcid, row.task) for row in written] == [(pmcid, "task3")]

    final = load_verdict(TIER, pmcid)
    by_task = {v.task: v for v in final.verdicts}

    # task1: untouched by apply_tier -- exactly the raced state survives.
    t1 = by_task["task1"]
    assert t1.gold_hash == task1_current_hash
    assert t1.status == "needs_fix"
    assert t1.note == "actually wrong, re-judged live"
    assert t1.reviewer == "bob"
    assert t1.reviewed_at == "2026-09-22T00:00:00+00:00"
    # (2) carried_forward_* stay empty -- apply_tier must never stamp a
    # false "advanced without a human looking" claim onto a task a human
    # just judged.
    assert t1.carried_forward_from_gold_hash == ""
    assert t1.carried_forward_at == ""

    # task3: correctly carried forward, untouched by the race.
    t3 = by_task["task3"]
    assert t3.gold_hash == task3_current_hash
    assert t3.carried_forward_from_gold_hash == task3_old_hash
    assert t3.carried_forward_at == "2026-09-22T12:00:00+00:00"
    assert t3.status == "ok"
    assert t3.note == "also fine"
    assert t3.reviewer == "alice"
    assert t3.reviewed_at == reviewed_at

    # File-level fields reflect the race's own save (apply_tier passed the
    # race's own reviewed_at straight through, per save_verdict's contract).
    assert final.reviewer == "bob"
    assert final.overall_note == "both look right"
    assert final.reviewed_at == "2026-09-22T00:00:00+00:00"


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------
def test_cli_requires_at_least_one_old_gold(data_root):
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app as cli_app

    runner = CliRunner()
    result = runner.invoke(cli_app, ["carry-forward-verdicts", "--tier", TIER])
    assert result.exit_code != 0


def test_cli_missing_old_gold_dir_names_the_path(data_root, tmp_path):
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app as cli_app

    missing = tmp_path / "nope"
    runner = CliRunner()
    result = runner.invoke(
        cli_app,
        ["carry-forward-verdicts", "--tier", TIER, "--old-gold", str(missing)],
    )
    assert result.exit_code != 0
    # rich may line-wrap the long path across the CliRunner's narrow
    # default terminal width, so compare with whitespace collapsed rather
    # than requiring the path substring to appear unbroken.
    collapsed_output = "".join(result.output.split())
    collapsed_path = "".join(str(missing).split())
    assert collapsed_path in collapsed_output


def test_cli_dry_run_then_apply(data_root, tmp_path):
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app as cli_app

    fixture = _build_seven_state_fixture(tmp_path)
    runner = CliRunner()

    dry = runner.invoke(
        cli_app,
        ["carry-forward-verdicts", "--tier", TIER, "--old-gold", str(fixture["old_dir"])],
    )
    assert dry.exit_code == 0, dry.output
    assert "PMCCARRY" in dry.output
    assert "would carry forward 1 task verdicts" in dry.output
    # Dry run must not have written anything.
    updated = load_verdict(TIER, "PMCCARRY")
    task1 = {v.task: v for v in updated.verdicts}["task1"]
    assert task1.carried_forward_at == ""

    applied = runner.invoke(
        cli_app,
        [
            "carry-forward-verdicts",
            "--tier",
            TIER,
            "--old-gold",
            str(fixture["old_dir"]),
            "--apply",
        ],
    )
    assert applied.exit_code == 0, applied.output
    assert "carried forward 1 task verdicts" in applied.output

    updated = load_verdict(TIER, "PMCCARRY")
    task1 = {v.task: v for v in updated.verdicts}["task1"]
    assert task1.gold_hash == fixture["carry_current_hash"]
    assert task1.carried_forward_from_gold_hash == fixture["carry_old_hash"]
    assert task1.carried_forward_at != ""

    # A second --apply is idempotent through the CLI too.
    second = runner.invoke(
        cli_app,
        [
            "carry-forward-verdicts",
            "--tier",
            TIER,
            "--old-gold",
            str(fixture["old_dir"]),
            "--apply",
        ],
    )
    assert second.exit_code == 0, second.output
    assert "carried forward 0 task verdicts" in second.output
