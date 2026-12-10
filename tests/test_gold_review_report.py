"""Issue #13's gold-review agreement-rate report (eval/gold_review_report.py).

Pure-logic tests against tiny synthetic fixtures under a tmp
COCHRANE_BENCH_DATA_ROOT -- no dependency on the real data/ tree. The single
fact this module exists to prove: the report's population is every
GoldReviewVerdict file on disk, NOT the review-ui worklist -- see the
module's own docstring for why the two must never be conflated.
"""

from __future__ import annotations

import json

import pytest

from cochrane_bench.corpus.manifest import write_jsonl
from cochrane_bench.eval.gold_review import load_verdict, merge_verdict, save_verdict
from cochrane_bench.eval.gold_review_report import (
    build_gold_review_reports,
    gold_review_report,
)
from cochrane_bench.hashing import record_sha256
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    EligibilityCriteria,
    GoldReviewVerdict,
    ReviewDocument,
    Task1Gold,
    Task2Gold,
    TaskVerdict,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


def _write_review(tier: str, pmcid: str, article_type: str = "systematic-review") -> ReviewDocument:
    parsed_dir = tier_paths(tier)["parsed"]
    parsed_dir.mkdir(parents=True, exist_ok=True)
    review = ReviewDocument(pmcid=pmcid, tier=tier, title="Example review", article_type=article_type)
    (parsed_dir / f"{pmcid}.json").write_text(review.model_dump_json(), encoding="utf-8")
    return review


def _task1_gold(pmcid: str, tier: str = "cc-by") -> Task1Gold:
    return Task1Gold(
        pmcid=pmcid,
        tier=tier,
        eligibility=EligibilityCriteria(types_of_studies="RCTs"),
        search_strategies=[],
    )


def test_verdict_count_includes_reviews_outside_the_worklist_sample(data_root):
    """A review the CURRENT worklist never samples at all (green,
    sample_green=0, no warnings/needs_review) must still be counted here --
    this is the whole reason gold_review/*.json is read directly instead of
    going through the worklist (real corpus PMC10164701 is exactly this
    shape: green, unsampled, but has a saved verdict)."""
    _write_review("cc-by", "PMC1")
    gold_dir = tier_paths("cc-by")["gold"]
    task1 = _task1_gold("PMC1")
    write_jsonl(gold_dir / GOLD_FILES["task1"], [task1])

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            reviewer="alice",
            verdicts=[
                TaskVerdict(
                    task="task1", status="ok", gold_hash=record_sha256(task1.model_dump(mode="json"))
                )
            ],
        )
    )

    report = gold_review_report("cc-by", sample_green=0, seed=0)
    assert report["verdict_count"] == 1
    assert report["state_counts"]["complete"] == 1
    # ...even though the worklist itself never surfaces PMC1 at all.
    assert report["worklist_progress"]["total_count"] == 0


def test_rate_is_none_when_denominator_is_zero(data_root):
    """No verdicts anywhere in this tier -> every rate is None, never 0.0 --
    "zero judgements" must never read as "zero agreement"."""
    report = gold_review_report("cc-by", sample_green=0, seed=0)
    assert report["verdict_count"] == 0
    assert report["overall"]["all"]["agreement_rate"] is None
    assert report["overall"]["all"]["agreement_rate_excluding_unsure"] is None
    assert report["overall"]["fresh"]["agreement_rate"] is None
    for task in ("task1", "task2", "task3"):
        assert report["by_task"]["all"][task]["agreement_rate"] is None
        assert report["by_task"]["fresh"][task]["agreement_rate"] is None


def test_agreement_rate_excluding_unsure_is_none_when_only_unsure_judged(data_root):
    """ok + needs_fix == 0 (only unsure judgements exist) -> the
    excluding-unsure rate is None, not a ZeroDivisionError and not 0.0."""
    _write_review("cc-by", "PMC1")
    gold_dir = tier_paths("cc-by")["gold"]
    task1 = _task1_gold("PMC1")
    write_jsonl(gold_dir / GOLD_FILES["task1"], [task1])
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="unsure",
                    gold_hash=record_sha256(task1.model_dump(mode="json")),
                )
            ],
        )
    )
    report = gold_review_report("cc-by", sample_green=0, seed=0)
    overall = report["overall"]["all"]
    assert overall["judged"] == 1
    assert overall["agreement_rate"] == 0.0  # 0 ok / 1 judged is a real 0%
    assert overall["agreement_rate_excluding_unsure"] is None  # 0/0 is not


def test_state_counts_has_no_unreviewed_key(data_root):
    """This population (verdict files on disk) can never contain an
    "unreviewed" review by construction -- a review with no verdict file
    simply isn't in the population at all. Contrast with
    audit_worklist_report's state_counts, which walks the worklist and DOES
    need that bucket."""
    _write_review("cc-by", "PMC1")
    gold_dir = tier_paths("cc-by")["gold"]
    task1 = _task1_gold("PMC1")
    write_jsonl(gold_dir / GOLD_FILES["task1"], [task1])
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            verdicts=[
                TaskVerdict(
                    task="task1", status="ok", gold_hash=record_sha256(task1.model_dump(mode="json"))
                )
            ],
        )
    )
    report = gold_review_report("cc-by", sample_green=0, seed=0)
    assert "unreviewed" not in report["state_counts"]
    assert set(report["state_counts"]) == {"stale", "partial", "complete"}


def test_by_task_overall_and_by_reviewer_counts_and_rates(data_root):
    """Two reviews, two reviewers, one review with a fresh task1 verdict and
    a task2 verdict made stale by a gold rebuild, one review with a single
    unsure task1 verdict -- exercises state_counts, stale_reviews, the
    all/fresh split, and by_reviewer all at once."""
    _write_review("cc-by", "PMC1")
    _write_review("cc-by", "PMC2")
    gold_dir = tier_paths("cc-by")["gold"]

    pmc1_task1 = _task1_gold("PMC1")
    pmc1_task2_v1 = Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1"])
    pmc2_task1 = _task1_gold("PMC2")
    write_jsonl(gold_dir / GOLD_FILES["task1"], [pmc1_task1, pmc2_task1])
    write_jsonl(gold_dir / GOLD_FILES["task2"], [pmc1_task2_v1])

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            reviewer="alice",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="ok",
                    gold_hash=record_sha256(pmc1_task1.model_dump(mode="json")),
                ),
                TaskVerdict(
                    task="task2",
                    status="needs_fix",
                    gold_hash=record_sha256(pmc1_task2_v1.model_dump(mode="json")),
                ),
            ],
        )
    )
    # Rebuild PMC1's task2 gold AFTER it was judged -- makes that one task
    # verdict stale without touching task1's.
    pmc1_task2_v2 = Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1", "2"])
    write_jsonl(gold_dir / GOLD_FILES["task2"], [pmc1_task2_v2])

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC2",
            tier="cc-by",
            reviewer="bob",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="unsure",
                    gold_hash=record_sha256(pmc2_task1.model_dump(mode="json")),
                )
            ],
        )
    )

    report = gold_review_report("cc-by", sample_green=0, seed=0)

    assert report["verdict_count"] == 2
    assert report["state_counts"] == {"stale": 1, "partial": 0, "complete": 1}
    assert [r["pmcid"] for r in report["stale_reviews"]] == ["PMC1"]
    assert report["stale_reviews"][0]["stale_tasks"] == {"task2": "gold_changed"}

    overall_all = report["overall"]["all"]
    assert overall_all == {
        "judged": 3,
        "ok": 1,
        "needs_fix": 1,
        "unsure": 1,
        "agreement_rate": pytest.approx(1 / 3),
        "agreement_rate_excluding_unsure": pytest.approx(1 / 2),
    }

    overall_fresh = report["overall"]["fresh"]
    # PMC1's stale task2 (needs_fix) is excluded; its fresh task1 (ok) and
    # PMC2's task1 (unsure) remain.
    assert overall_fresh["judged"] == 2
    assert overall_fresh["ok"] == 1
    assert overall_fresh["needs_fix"] == 0
    assert overall_fresh["unsure"] == 1

    assert report["by_task"]["all"]["task1"]["judged"] == 2
    assert report["by_task"]["all"]["task2"]["judged"] == 1
    assert report["by_task"]["all"]["task3"]["judged"] == 0

    assert set(report["by_reviewer"]) == {"alice", "bob"}
    assert report["by_reviewer"]["alice"]["judged"] == 2
    assert report["by_reviewer"]["alice"]["ok"] == 1
    assert report["by_reviewer"]["alice"]["needs_fix"] == 1
    assert report["by_reviewer"]["bob"]["judged"] == 1
    assert report["by_reviewer"]["bob"]["unsure"] == 1


def test_by_reviewer_groups_empty_reviewer_as_legacy_key(data_root):
    """save_verdict has no reviewer-required guard of its own (only the
    review-app HTTP endpoint enforces that, and only going forward) --
    mirrors the real corpus's pre-existing gold_review/*.json rows, all of
    which have reviewer=="". These must land under the "" key, clearly
    readable as legacy/unattributed rows, never silently dropped."""
    _write_review("cc-by", "PMC1")
    gold_dir = tier_paths("cc-by")["gold"]
    task1 = _task1_gold("PMC1")
    write_jsonl(gold_dir / GOLD_FILES["task1"], [task1])
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            verdicts=[
                TaskVerdict(
                    task="task1", status="ok", gold_hash=record_sha256(task1.model_dump(mode="json"))
                )
            ],
        )
    )
    report = gold_review_report("cc-by", sample_green=0, seed=0)
    assert set(report["by_reviewer"]) == {""}
    assert report["by_reviewer"][""]["judged"] == 1


def test_by_reviewer_attributes_each_task_to_its_own_reviewer_even_within_one_file(data_root):
    """Per-task attribution, not per-file. One review, one verdict FILE,
    but task1 was judged by alice and task2 by bob (two separate saves --
    the second save's file-level `reviewer` is "bob", the most recent
    saver, but task1's OWN `TaskVerdict.reviewer` stays "alice"). Before
    per-task attribution existed, `by_reviewer_counts.setdefault` was keyed
    once per FILE by the file-level `reviewer`, so alice's task1 judgement
    would have been silently counted under bob's name and alice would never
    appear in `by_reviewer` at all."""
    _write_review("cc-by", "PMC1")
    gold_dir = tier_paths("cc-by")["gold"]
    task1 = _task1_gold("PMC1")
    task2 = Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1"])
    write_jsonl(gold_dir / GOLD_FILES["task1"], [task1])
    write_jsonl(gold_dir / GOLD_FILES["task2"], [task2])

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            reviewer="alice",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="ok",
                    reviewer="alice",
                    gold_hash=record_sha256(task1.model_dump(mode="json")),
                )
            ],
        )
    )
    # A second save, by a different reviewer, judging a DIFFERENT task --
    # mirrors merge_verdict's real usage (review_app/app.py's post_verdict):
    # the file-level `reviewer` becomes "bob" (most recent saver), but
    # task1's own `reviewer` (set on the first save) must survive untouched.
    existing = load_verdict("cc-by", "PMC1")
    posted = GoldReviewVerdict(
        pmcid="PMC1",
        tier="cc-by",
        reviewer="bob",
        verdicts=[TaskVerdict(task="task2", status="needs_fix", reviewer="bob")],
    )
    merged = merge_verdict(
        existing,
        posted,
        gold_hashes={"task1": record_sha256(task1.model_dump(mode="json")),
                      "task2": record_sha256(task2.model_dump(mode="json"))},
        reviewed_at="2026-08-31T00:00:00+00:00",
    )
    save_verdict(merged)

    report = gold_review_report("cc-by", sample_green=0, seed=0)
    assert set(report["by_reviewer"]) == {"alice", "bob"}
    assert report["by_reviewer"]["alice"]["judged"] == 1
    assert report["by_reviewer"]["alice"]["ok"] == 1
    assert report["by_reviewer"]["bob"]["judged"] == 1
    assert report["by_reviewer"]["bob"]["needs_fix"] == 1


def test_skipped_verdict_files_reported_and_report_still_completes(data_root):
    """One unreadable verdict file (a truncated write, a stray backup
    file) must not take down the whole report -- it is excluded from the
    population and surfaced in `skipped_verdict_files` instead. A verdict
    file with an empty `verdicts` list (post_verdict's empty-verdicts guard
    means this should never be written going forward, but an old/hand-
    crafted file might still have one) is excluded the same way, with
    reason "empty".

    Crucially, the broken file belongs to PMC2 -- a review the CURRENT
    worklist actually surfaces (via green sampling, sample_green=2 below
    covers the whole 2-review green pool deterministically) -- not some
    pmcid the worklist never looks at. `gold_review_report` reads verdicts
    through TWO paths: `_load_all_verdicts` (this report's own population)
    AND `_worklist_progress` -> `annotate_reviewed`'s OWN `load_verdict`
    call (a completely separate read, for `worklist_progress`). A fix that
    only guards the first path still crashes the whole report the moment a
    broken file belongs to a worklist-visible review -- this test pins that
    the SECOND path is guarded too, by asserting the report completes AND
    that PMC2 comes back "unreviewed" in `worklist_progress` rather than
    raising."""
    _write_review("cc-by", "PMC1")
    _write_review("cc-by", "PMC2")
    gold_dir = tier_paths("cc-by")["gold"]
    task1 = _task1_gold("PMC1")
    write_jsonl(gold_dir / GOLD_FILES["task1"], [task1])

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            reviewer="alice",
            verdicts=[
                TaskVerdict(
                    task="task1", status="ok", gold_hash=record_sha256(task1.model_dump(mode="json"))
                )
            ],
        )
    )
    gold_review_dir = tier_paths("cc-by")["gold_review"]
    # A truncated/corrupted verdict file, for a review the worklist DOES
    # surface (see docstring above).
    (gold_review_dir / "PMC2.json").write_text("{not valid json", encoding="utf-8")
    # A file that parses fine but carries no judged tasks at all.
    (gold_review_dir / "PMC_EMPTY.json").write_text(
        GoldReviewVerdict(pmcid="PMC_EMPTY", tier="cc-by", verdicts=[]).model_dump_json(),
        encoding="utf-8",
    )

    report = gold_review_report("cc-by", sample_green=2, seed=0)
    # The one healthy verdict is still counted -- a bad neighbor file
    # doesn't erase it.
    assert report["verdict_count"] == 1
    assert report["by_reviewer"]["alice"]["judged"] == 1

    skipped_by_file = {s["file"]: s["reason"] for s in report["skipped_verdict_files"]}
    assert skipped_by_file["PMC_EMPTY.json"] == "empty"
    assert skipped_by_file["PMC2.json"].startswith("unreadable:")

    # ...and the worklist-progress path (annotate_reviewed's OWN
    # load_verdict call, separate from _load_all_verdicts) also survived
    # PMC2's broken file, reading it as "unreviewed" rather than crashing.
    assert report["worklist_progress"]["total_count"] == 2
    assert report["worklist_progress"]["state_counts"]["unreviewed"] == 1


def test_annotate_reviewed_survives_unparseable_verdict_file(data_root):
    """The same guarantee, exercised directly against
    eval.audit_worklist.annotate_reviewed / build_worklist (not through
    gold_review_report) -- this is also exactly the path GET /api/worklist
    calls, so this pins that endpoint against the same crash independent of
    the gold-review-report test above."""
    from cochrane_bench.eval.audit_worklist import annotate_reviewed, build_worklist

    _write_review("cc-by", "PMC1", article_type="systematic-review")
    gold_review_dir = tier_paths("cc-by")["gold_review"]
    gold_review_dir.mkdir(parents=True, exist_ok=True)
    (gold_review_dir / "PMC1.json").write_text("{not valid json", encoding="utf-8")

    entries, _dropped = build_worklist("cc-by", sample_green=1, seed=0)
    annotate_reviewed(entries, "cc-by")  # must not raise
    assert entries[0].pmcid == "PMC1"
    assert entries[0].validation_state == "unreviewed"
    assert entries[0].reviewed is False


def test_build_gold_review_reports_expands_all_tiers(data_root):
    _write_review("cc-by", "PMC1")
    _write_review("cc-by-nc", "PMC2")
    reports = build_gold_review_reports("all", sample_green=0, seed=0)
    assert set(reports) == {"cc-by", "cc-by-nc"}
    assert reports["cc-by"]["tier"] == "cc-by"
    assert reports["cc-by-nc"]["tier"] == "cc-by-nc"


def test_build_gold_review_reports_never_writes_to_disk(data_root):
    """Pure computation -- the function itself must not create reports/ or
    anything else; only the CLI's --out flag writes anywhere."""
    _write_review("cc-by", "PMC1")
    build_gold_review_reports("cc-by", sample_green=0, seed=0)
    assert not tier_paths("cc-by")["reports"].exists()


# ---------------------------------------------------------------------------
# CLI: gold-review-report must never write under reports/{tier}/ by default
# (that directory is git-tracked -- see the module docstring), only when
# --out is passed explicitly.
# ---------------------------------------------------------------------------


def test_cli_default_writes_nothing_under_reports(data_root):
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app

    _write_review("cc-by", "PMC1")
    runner = CliRunner()
    result = runner.invoke(app, ["gold-review-report", "--tier", "cc-by"])
    assert result.exit_code == 0, result.output
    assert not tier_paths("cc-by")["reports"].exists()


def test_cli_with_out_writes_combined_tier_report(data_root, tmp_path):
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app

    _write_review("cc-by", "PMC1")
    out_path = tmp_path / "out" / "gold_review.json"
    runner = CliRunner()
    result = runner.invoke(
        app, ["gold-review-report", "--tier", "cc-by", "--out", str(out_path)]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(data) == {"cc-by"}
    assert data["cc-by"]["verdict_count"] == 0
    # --out still must not ALSO write under reports/ -- --out is the only
    # write path this command has.
    assert not tier_paths("cc-by")["reports"].exists()
