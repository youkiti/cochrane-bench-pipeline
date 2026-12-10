"""Task B: FastAPI review app endpoints, driven via TestClient (no live
server, no network). Requires the optional 'review' extra
(fastapi/uvicorn/httpx); skipped automatically if it isn't installed."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")
TestClient = fastapi_testclient.TestClient

from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.eval.gold_review import load_verdict, save_verdict
from cochrane_bench.hashing import record_sha256
from cochrane_bench.paths import tier_paths
from cochrane_bench.review_app.app import create_app
from cochrane_bench.schemas import (
    ArticleRecord,
    EligibilityCriteria,
    ExcludedStudyReason,
    GoldReviewVerdict,
    ReviewDocument,
    Task1Gold,
    Task2AdjudicationQueueRow,
    Task2Gold,
    Task2StudyWorklistEntry,
    Task2WorklistReference,
    Task3Gold,
    TaskVerdict,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES
from cochrane_bench.tasks.task2_adjudication_ledger import load_ledger_entries
from cochrane_bench.tasks.task2_candidate_rejection import load_rejections
from cochrane_bench.tasks.task2_study_closure import load_closures


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


def _seed_review(tier: str, pmcid: str, warnings=None) -> ReviewDocument:
    parsed_dir = tier_paths(tier)["parsed"]
    parsed_dir.mkdir(parents=True, exist_ok=True)
    review = ReviewDocument(
        pmcid=pmcid,
        tier=tier,
        title="Example review",
        article_type="systematic-review",
        objectives="To assess X versus Y.",
        eligibility=EligibilityCriteria(types_of_studies="RCTs"),
        parse_warnings=list(warnings or []),
    )
    (parsed_dir / f"{pmcid}.json").write_text(review.model_dump_json(), encoding="utf-8")

    gold_dir = tier_paths(tier)["gold"]
    write_jsonl(
        gold_dir / GOLD_FILES["task1"],
        [Task1Gold(pmcid=pmcid, tier=tier, eligibility=review.eligibility, search_strategies=[])],
    )
    write_jsonl(
        gold_dir / GOLD_FILES["task2"],
        [Task2Gold(pmcid=pmcid, tier=tier, included_pmids=["111"])],
    )
    write_jsonl(gold_dir / GOLD_FILES["task3"], [Task3Gold(pmcid=pmcid, tier=tier)])
    return review


def test_create_app_rejects_bad_tier():
    with pytest.raises(ValueError):
        create_app("cc-by-sa")


def test_pages_and_static_files_revalidate(data_root):
    client = TestClient(create_app("cc-by"))

    for path in ("/", "/adjudication", "/static/adjudication.js", "/static/app.js"):
        res = client.get(path)
        assert res.status_code == 200
        assert res.headers["cache-control"] == "no-cache"

    res = client.get("/api/worklist")
    assert res.status_code == 200
    assert "cache-control" not in res.headers


def test_worklist_endpoint(data_root):
    _seed_review("cc-by", "PMC1", warnings=["studies: no included studies parsed"])
    client = TestClient(create_app("cc-by", sample_green=0, seed=0))

    res = client.get("/api/worklist")
    assert res.status_code == 200
    data = res.json()
    assert data["tier"] == "cc-by"
    assert data["total_count"] == 1
    assert data["reviewed_count"] == 0
    assert data["entries"][0]["pmcid"] == "PMC1"
    assert data["entries"][0]["reviewed"] is False
    assert data["entries"][0]["warning_buckets"] == ["studies"]



@pytest.mark.parametrize(
    "reviewer, timestamp, complete, expected",
    [
        ("alice", "today", True, True),
        ("machine:validator", "today", True, False),
        ("alice", "yesterday", True, False),
        ("alice", "today", False, False),
        ("alice", "", True, True),
        ("alice", "invalid", True, False),
        ("alice", "offset", True, True),
    ],
)
def test_worklist_today_completed(data_root, monkeypatch, reviewer, timestamp, complete, expected):
    from cochrane_bench.review_app import app as app_module

    fixed_now = dt.datetime(2026, 9, 28, 12).astimezone()

    class FixedDatetime(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

    monkeypatch.setattr(
        app_module, "_dt", SimpleNamespace(datetime=FixedDatetime, timezone=dt.timezone)
    )
    _seed_review("cc-by", "PMC1", warnings=["studies: no included studies parsed"])
    client = TestClient(create_app("cc-by", sample_green=0, seed=0))
    hashes = client.get("/api/review/PMC1").json()["gold_hashes"]
    timestamps = {
        "today": fixed_now.astimezone(dt.timezone.utc).isoformat(),
        "yesterday": (fixed_now - dt.timedelta(days=1)).isoformat(),
        "": "",
        "invalid": "not-a-timestamp",
        "offset": fixed_now.astimezone(dt.timezone(dt.timedelta(hours=-12))).isoformat(),
    }
    verdicts = [
        TaskVerdict(
            task=task,
            status="ok",
            gold_hash=gold_hash,
            reviewer=reviewer if task == "task1" else "machine:validator",
            reviewed_at=timestamps[timestamp] if task == "task1" else timestamps["today"],
        )
        for task, gold_hash in hashes.items()
        if complete or task == "task1"
    ]
    save_verdict(
        GoldReviewVerdict(pmcid="PMC1", tier="cc-by", reviewer="alice", verdicts=verdicts),
        reviewed_at=timestamps["today"],
    )
    actual_load = app_module.load_verdict
    loaded = []

    def tracked_load(tier, pmcid):
        loaded.append(pmcid)
        return actual_load(tier, pmcid)

    monkeypatch.setattr(app_module, "load_verdict", tracked_load)
    res = client.get("/api/worklist")
    assert res.status_code == 200
    data = res.json()
    assert data["today_date"] == fixed_now.date().isoformat()
    assert data["today_completed_pmcids"] == (["PMC1"] if expected else [])
    assert data["entries"][0]["validation_state"] == ("complete" if complete else "partial")
    assert loaded == (["PMC1"] if complete else [])


def test_review_endpoint(data_root):
    _seed_review("cc-by", "PMC1")
    client = TestClient(create_app("cc-by"))

    res = client.get("/api/review/PMC1")
    assert res.status_code == 200
    data = res.json()
    assert data["review"]["pmcid"] == "PMC1"
    assert data["review"]["objectives"] == "To assess X versus Y."
    assert data["gold"]["task1"]["pmcid"] == "PMC1"
    assert data["gold"]["task2"]["included_pmids"] == ["111"]
    assert data["source_url"] == "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"
    assert data["existing_verdict"] is None
    # The client is expected to read `gold_hashes` back into each
    # TaskVerdict it later POSTs (its `gold_hash` DECLARATION) -- one entry
    # per task that currently has gold, matching what the corresponding
    # gold model actually hashes to right now.
    task1_gold = next(
        g
        for g in read_jsonl(tier_paths("cc-by")["gold"] / GOLD_FILES["task1"], Task1Gold)
        if g.pmcid == "PMC1"
    )
    task2_gold = next(
        g
        for g in read_jsonl(tier_paths("cc-by")["gold"] / GOLD_FILES["task2"], Task2Gold)
        if g.pmcid == "PMC1"
    )
    assert data["gold_hashes"]["task1"] == record_sha256(task1_gold.model_dump(mode="json"))
    assert data["gold_hashes"]["task2"] == record_sha256(task2_gold.model_dump(mode="json"))
    assert set(data["gold_hashes"]) == {"task1", "task2", "task3"}


def test_review_endpoint_404_for_unknown_pmcid(data_root):
    client = TestClient(create_app("cc-by"))
    res = client.get("/api/review/PMCNOPE")
    assert res.status_code == 404


def test_post_verdict_then_worklist_and_review_reflect_it(data_root):
    """Round-trip: a saved verdict is flushed to disk and reflected by both
    the worklist and review endpoints. NOTE: `_seed_review` writes gold for
    ALL THREE tasks, and this save only judges task1 -- under the
    completeness/provenance work this is a "partial" review, not
    "reviewed"/"complete" (a single task's verdict no longer marks a whole
    multi-task review reviewed; see test_post_verdict_task1_save_does_not_
    clear_stale_task2 below for the merge behavior itself). Before that
    change this test asserted `reviewed is True` here -- that expectation is
    intentionally invalidated by the same validation_state semantics change
    documented in eval/audit_worklist.py's annotate_reviewed (and applied
    identically to test_audit_worklist.py). Also exercises the gold_hash
    DECLARATION contract: the POST body must declare the CURRENT gold_hash
    for every task it judges (mirroring what a real client reads from
    GET /api/review's `gold_hashes` field first), or post_verdict rejects
    the save with 409 -- see test_post_verdict_gold_hash_mismatch_
    is_rejected_and_nothing_written below for that rejection path itself."""
    _seed_review("cc-by", "PMC1", warnings=["studies: no included studies parsed"])
    client = TestClient(create_app("cc-by", sample_green=0, seed=0))

    task1_gold = next(
        g
        for g in read_jsonl(tier_paths("cc-by")["gold"] / GOLD_FILES["task1"], Task1Gold)
        if g.pmcid == "PMC1"
    )
    body = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "reviewer": "alice",
        "verdicts": [
            {
                "task": "task1",
                "status": "ok",
                "note": "fine",
                "gold_hash": record_sha256(task1_gold.model_dump(mode="json")),
            }
        ],
        "overall_note": "",
        "reviewed_at": "",
    }
    res = client.post("/api/verdict/PMC1", json=body)
    assert res.status_code == 200
    saved = res.json()["verdict"]
    assert saved["reviewed_at"] != ""  # stamped server-side
    assert saved["verdicts"][0]["gold_hash"] != ""  # gold_hash stamped server-side too

    # worklist reflects the save, but task2/task3 gold is still unjudged.
    worklist = client.get("/api/worklist").json()
    assert worklist["entries"][0]["reviewed"] is False
    assert worklist["entries"][0]["validation_state"] == "partial"
    assert worklist["reviewed_count"] == 0

    # review endpoint now returns the existing verdict
    review = client.get("/api/review/PMC1").json()
    assert review["existing_verdict"]["verdicts"][0]["status"] == "ok"

    # and it was actually flushed to disk (not just in the response)
    loaded = load_verdict("cc-by", "PMC1")
    assert loaded.verdicts[0].status == "ok"


def test_post_verdict_task1_save_does_not_clear_stale_task2(data_root):
    """The crux of the merge-not-overwrite design (see eval/gold_review.py's
    merge_verdict docstring): saving ONE task's
    verdict must not silently mark a DIFFERENT, untouched task fresh. Seeds
    an existing on-disk verdict for task1+task2 where task2 has no gold_hash
    at all (the pre-gold_hash-field shape -- matches the real PMC10091483/
    PMC10495240 rows, whose task2 verdict predates this field and is exactly
    the "no_provenance" case eval/audit_worklist.py's annotate_reviewed
    handles), then POSTs a NEW task1 verdict only (mirroring app.js: the
    client only ever sends the task(s) judged this session, never the whole
    verdicts array). task2's no_provenance staleness must survive the save
    untouched."""
    # A warning bucket forces this review into the worklist's priority set
    # regardless of sample_green (a plain green review with sample_green=0
    # would be dropped from the worklist entirely) -- irrelevant to what
    # this test actually checks (stale-task preservation across a save).
    _seed_review("cc-by", "PMC1", warnings=["studies: no included studies parsed"])
    gold_dir = tier_paths("cc-by")["gold"]
    task1_gold = next(
        g for g in read_jsonl(gold_dir / GOLD_FILES["task1"], Task1Gold) if g.pmcid == "PMC1"
    )

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            reviewer="alice",
            verdicts=[
                TaskVerdict(task="task1", status="unsure", note="old"),
                TaskVerdict(task="task2", status="ok", note="looked fine once"),  # gold_hash=""
            ],
        )
    )

    client = TestClient(create_app("cc-by", sample_green=0, seed=0))
    body = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "reviewer": "bob",
        "verdicts": [
            {
                "task": "task1",
                "status": "ok",
                "note": "re-checked",
                # Declares the CURRENT task1 gold_hash -- see the
                # declare-and-verify contract explained in
                # test_post_verdict_then_worklist_and_review_reflect_it's
                # docstring.
                "gold_hash": record_sha256(task1_gold.model_dump(mode="json")),
            }
        ],
        "overall_note": "",
        "reviewed_at": "",
    }
    res = client.post("/api/verdict/PMC1", json=body)
    assert res.status_code == 200

    loaded = load_verdict("cc-by", "PMC1")
    by_task = {v.task: v for v in loaded.verdicts}
    # task1: re-stamped fresh by this save.
    assert by_task["task1"].status == "ok"
    assert by_task["task1"].note == "re-checked"
    assert by_task["task1"].gold_hash == record_sha256(task1_gold.model_dump(mode="json"))
    # ...and also re-stamped with the posting reviewer and a fresh
    # reviewed_at, both stored per-task now (not just file-level).
    assert by_task["task1"].reviewer == "bob"
    assert by_task["task1"].reviewed_at != ""
    # task2: completely untouched by a save that never mentioned it -- its
    # gold_hash, reviewer AND per-task reviewed_at all stay exactly what the
    # FIRST (direct, pre-HTTP) save_verdict call above left them: "" for all
    # three, the "predates these fields" shape (that direct call built its
    # TaskVerdict objects without setting reviewer/reviewed_at at all). This
    # is the fixture-level twin of test_gold_review.py's
    # test_merge_verdict_preserves_existing_task_gold_hash_untouched, which
    # pins the same "existing-only task's reviewed_at survives untouched"
    # rule with a NON-empty starting value.
    assert by_task["task2"].status == "ok"
    assert by_task["task2"].note == "looked fine once"
    assert by_task["task2"].gold_hash == ""
    assert by_task["task2"].reviewer == ""
    assert by_task["task2"].reviewed_at == ""
    # reviewer/overall_note reflect the posted save (whoever is looking now).
    assert loaded.reviewer == "bob"

    worklist = client.get("/api/worklist").json()
    entry = worklist["entries"][0]
    assert entry["stale_tasks"] == {"task2": "no_provenance"}
    assert entry["validation_state"] == "stale"  # task2's staleness survived
    assert entry["reviewed"] is False


def test_post_verdict_for_task_with_no_gold_is_orphaned(data_root):
    """A task can be judged even when it currently has no gold at all --
    app.js's task cards keep their decision buttons live and just render
    "(このタスクのgoldなし)" in the body (renderTaskCard). merge_verdict
    still accepts the save and stamps gold_hash="" (gold_hashes.get(task, ""))
    since there's nothing to hash it against, and annotate_reviewed's
    `current_hash is None` branch then classifies that verdict as
    "orphaned" rather than fresh -- real corpus rows hit this exact shape
    (e.g. PMC10091483 has task1 gold only, PMC10495240 has none at all)."""
    _seed_review("cc-by", "PMC1", warnings=["studies: no included studies parsed"])
    # _seed_review writes gold for all three tasks by default -- drop task2's
    # so has_task2_gold is False for this review.
    gold_dir = tier_paths("cc-by")["gold"]
    (gold_dir / GOLD_FILES["task2"]).unlink()

    client = TestClient(create_app("cc-by", sample_green=0, seed=0))
    body = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "reviewer": "bob",
        "verdicts": [{"task": "task2", "status": "ok", "note": "nothing to check"}],
        "overall_note": "",
        "reviewed_at": "",
    }
    res = client.post("/api/verdict/PMC1", json=body)
    assert res.status_code == 200
    # gold_hashes has no "task2" entry (no current gold), so merge_verdict's
    # gold_hashes.get(task, "") stamps the empty string, not a KeyError.
    assert res.json()["verdict"]["verdicts"][0]["gold_hash"] == ""

    worklist = client.get("/api/worklist").json()
    entry = worklist["entries"][0]
    assert entry["has_task2_gold"] is False
    assert entry["stale_tasks"] == {"task2": "orphaned"}
    assert entry["validation_state"] == "stale"
    assert entry["reviewed"] is False


# ---------------------------------------------------------------------------
# gold_hash is now a CLIENT DECLARATION the server verifies (not a value it
# silently overwrites) -- a mismatch rejects the WHOLE save.
# ---------------------------------------------------------------------------


def test_post_verdict_gold_hash_mismatch_is_rejected_and_nothing_written(data_root):
    """A stale gold_hash declaration (the gold on screen when the human
    judged it is no longer the gold on disk -- e.g. a build-gold ran mid-
    session) must reject the WHOLE save with 409 and write nothing at all,
    never a partial merge."""
    _seed_review("cc-by", "PMC1")
    client = TestClient(create_app("cc-by"))

    body = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "reviewer": "alice",
        "verdicts": [
            {
                "task": "task1",
                "status": "ok",
                "note": "fine",
                "gold_hash": "stale-declared-hash-does-not-match-current",
            }
        ],
        "overall_note": "",
        "reviewed_at": "",
    }
    res = client.post("/api/verdict/PMC1", json=body)
    assert res.status_code == 409
    assert res.json()["detail"]["tasks"] == ["task1"]

    # Nothing was written at all -- no file, not even a partial one.
    assert load_verdict("cc-by", "PMC1") is None


def test_post_verdict_gold_hash_mismatch_does_not_clobber_existing_file(data_root):
    """The same all-or-nothing rule, starting from an EXISTING verdict file:
    a rejected save must leave that file byte-for-byte as it was before the
    request, not partially merged."""
    _seed_review("cc-by", "PMC1")
    gold_dir = tier_paths("cc-by")["gold"]
    task1_gold = next(
        g for g in read_jsonl(gold_dir / GOLD_FILES["task1"], Task1Gold) if g.pmcid == "PMC1"
    )
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            reviewer="alice",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="ok",
                    note="first pass",
                    gold_hash=record_sha256(task1_gold.model_dump(mode="json")),
                )
            ],
        ),
        reviewed_at="2026-01-01T00:00:00+00:00",
    )
    verdict_file = tier_paths("cc-by")["gold_review"] / "PMC1.json"
    before = verdict_file.read_text(encoding="utf-8")

    client = TestClient(create_app("cc-by"))
    body = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "reviewer": "bob",
        "verdicts": [
            {"task": "task1", "status": "needs_fix", "note": "wrong", "gold_hash": "wrong-hash"}
        ],
        "overall_note": "",
        "reviewed_at": "",
    }
    res = client.post("/api/verdict/PMC1", json=body)
    assert res.status_code == 409

    after = verdict_file.read_text(encoding="utf-8")
    assert after == before


# ---------------------------------------------------------------------------
# An empty `verdicts` list must never reach save_verdict.
# ---------------------------------------------------------------------------


def test_post_verdict_empty_verdicts_rejected(data_root):
    """verdict_state() returns "complete" for empty required_tasks AND empty
    judged_tasks (its own docstring says so), so a saved-but-empty verdict
    file would read as a fully validated review with zero human judgement
    in it -- reject at the boundary, mirroring the empty-reviewer guard."""
    _seed_review("cc-by", "PMC1")
    client = TestClient(create_app("cc-by"))
    body = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "reviewer": "alice",
        "verdicts": [],
        "overall_note": "",
        "reviewed_at": "",
    }
    res = client.post("/api/verdict/PMC1", json=body)
    assert res.status_code == 400
    assert load_verdict("cc-by", "PMC1") is None


# ---------------------------------------------------------------------------
# DELETE /api/verdict/{pmcid}/{task} -- the orphaned-verdict escape hatch. A
# task whose gold no longer exists can never become fresh again by
# re-judging, so without this a review can be trapped in "stale" forever.
# ---------------------------------------------------------------------------


def test_delete_verdict_task_orphaned_lets_review_leave_stale(data_root):
    _seed_review("cc-by", "PMC1", warnings=["studies: no included studies parsed"])
    gold_dir = tier_paths("cc-by")["gold"]
    task1_gold = next(
        g for g in read_jsonl(gold_dir / GOLD_FILES["task1"], Task1Gold) if g.pmcid == "PMC1"
    )
    task3_gold = next(
        g for g in read_jsonl(gold_dir / GOLD_FILES["task3"], Task3Gold) if g.pmcid == "PMC1"
    )
    # Drop task2's gold entirely -- its judged verdict becomes orphaned.
    (gold_dir / GOLD_FILES["task2"]).unlink()

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            reviewer="alice",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="ok",
                    gold_hash=record_sha256(task1_gold.model_dump(mode="json")),
                ),
                TaskVerdict(task="task2", status="ok", gold_hash=""),  # orphaned
                TaskVerdict(
                    task="task3",
                    status="ok",
                    gold_hash=record_sha256(task3_gold.model_dump(mode="json")),
                ),
            ],
        )
    )

    client = TestClient(create_app("cc-by", sample_green=0, seed=0))
    worklist = client.get("/api/worklist").json()
    entry = worklist["entries"][0]
    assert entry["stale_tasks"] == {"task2": "orphaned"}
    assert entry["validation_state"] == "stale"

    res = client.delete("/api/verdict/PMC1/task2")
    assert res.status_code == 200
    data = res.json()
    assert data["deleted"] is True
    assert {v["task"] for v in data["verdict"]["verdicts"]} == {"task1", "task3"}

    loaded = load_verdict("cc-by", "PMC1")
    assert {v.task for v in loaded.verdicts} == {"task1", "task3"}

    # ...and the review can now reach "complete" -- no longer trapped stale.
    worklist2 = client.get("/api/worklist").json()
    entry2 = worklist2["entries"][0]
    assert entry2["stale_tasks"] == {}
    assert entry2["validation_state"] == "complete"
    assert entry2["reviewed"] is True


def test_delete_verdict_task_rejected_when_gold_still_exists(data_root):
    """The safety valve: a task whose gold is STILL alive must be
    re-judged (POST), never deleted -- deleting it would silently erase a
    live disagreement rather than resolve it."""
    _seed_review("cc-by", "PMC1")
    gold_dir = tier_paths("cc-by")["gold"]
    task1_gold = next(
        g for g in read_jsonl(gold_dir / GOLD_FILES["task1"], Task1Gold) if g.pmcid == "PMC1"
    )
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            reviewer="alice",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="needs_fix",
                    gold_hash=record_sha256(task1_gold.model_dump(mode="json")),
                )
            ],
        )
    )

    client = TestClient(create_app("cc-by"))
    res = client.delete("/api/verdict/PMC1/task1")
    assert res.status_code == 400

    loaded = load_verdict("cc-by", "PMC1")
    assert loaded.verdicts[0].task == "task1"
    assert loaded.verdicts[0].status == "needs_fix"


def test_delete_verdict_task_404_when_no_verdict_file(data_root):
    _seed_review("cc-by", "PMC1")
    client = TestClient(create_app("cc-by"))
    res = client.delete("/api/verdict/PMC1/task1")
    assert res.status_code == 404


def test_delete_verdict_task_404_when_task_not_judged(data_root):
    _seed_review("cc-by", "PMC1")
    gold_dir = tier_paths("cc-by")["gold"]
    task1_gold = next(
        g for g in read_jsonl(gold_dir / GOLD_FILES["task1"], Task1Gold) if g.pmcid == "PMC1"
    )
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            reviewer="alice",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="ok",
                    gold_hash=record_sha256(task1_gold.model_dump(mode="json")),
                )
            ],
        )
    )
    client = TestClient(create_app("cc-by"))
    res = client.delete("/api/verdict/PMC1/task2")
    assert res.status_code == 404


def test_delete_verdict_task_invalid_pmcid_format_rejected(data_root):
    """The same syntactic pmcid guard as post_verdict, checked BEFORE this
    handler ever calls verdict_path(...).unlink() on a path built from the
    URL segment."""
    client = TestClient(create_app("cc-by"))
    res = client.delete("/api/verdict/not-a-pmcid/task1")
    assert res.status_code == 400


def test_review_endpoint_excluded_reason_coverage_partial(data_root):
    _seed_review("cc-by", "PMC1")
    gold_dir = tier_paths("cc-by")["gold"]
    write_jsonl(
        gold_dir / GOLD_FILES["task2"],
        [
            Task2Gold(
                pmcid="PMC1",
                tier="cc-by",
                included_pmids=["111"],
                excluded_pmids=["201", "202", "203"],
                excluded_reasons=[
                    ExcludedStudyReason(
                        study_id="Smith 2020",
                        pmids=["201", "202"],
                        reason="Wrong population",
                    )
                ],
            )
        ],
    )
    client = TestClient(create_app("cc-by"))

    res = client.get("/api/review/PMC1")
    assert res.status_code == 200
    data = res.json()
    assert data["gold"]["task2"]["excluded_reason_coverage"] == pytest.approx(2 / 3)
    assert data["gold"]["task2"]["excluded_reasons"][0]["study_id"] == "Smith 2020"


def test_review_endpoint_excluded_reason_coverage_none_when_no_excluded_pmids(data_root):
    _seed_review("cc-by", "PMC1")
    gold_dir = tier_paths("cc-by")["gold"]
    write_jsonl(
        gold_dir / GOLD_FILES["task2"],
        [Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["111"], excluded_pmids=[])],
    )
    client = TestClient(create_app("cc-by"))

    data = client.get("/api/review/PMC1").json()
    assert data["gold"]["task2"]["excluded_reason_coverage"] is None


def test_post_verdict_pmcid_mismatch_rejected(data_root):
    _seed_review("cc-by", "PMC1")
    client = TestClient(create_app("cc-by"))
    body = {"pmcid": "PMC2", "tier": "cc-by", "verdicts": []}
    res = client.post("/api/verdict/PMC1", json=body)
    assert res.status_code == 400


def test_post_verdict_invalid_pmcid_format_rejected(data_root):
    """The path segment is checked against a bare syntactic "PMC"+digits
    shape BEFORE anything else touches the filesystem -- a malformed value
    here would otherwise flow straight into verdict_path/load_verdict/
    save_verdict."""
    client = TestClient(create_app("cc-by"))
    body = {"pmcid": "not-a-pmcid", "tier": "cc-by", "verdicts": []}
    res = client.post("/api/verdict/not-a-pmcid", json=body)
    assert res.status_code == 400
    assert load_verdict("cc-by", "not-a-pmcid") is None


def test_post_verdict_tier_mismatch_rejected(data_root):
    _seed_review("cc-by", "PMC1")
    client = TestClient(create_app("cc-by"))
    body = {"pmcid": "PMC1", "tier": "cc-by-nc", "verdicts": []}
    res = client.post("/api/verdict/PMC1", json=body)
    assert res.status_code == 400


def test_post_verdict_empty_reviewer_rejected(data_root):
    """A verdict with no named reviewer is unattributable forever once
    written (nothing downstream ever fills this in) -- post_verdict must
    reject it with 400, mirroring post_adjudication_verdict's adjudicated_by
    guard, rather than silently persisting a "" reviewer the way the app did
    before this guard existed (every real gold_review/*.json verdict on disk
    today has reviewer=="")."""
    _seed_review("cc-by", "PMC1")
    client = TestClient(create_app("cc-by"))
    body = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "reviewer": "",
        "verdicts": [{"task": "task1", "status": "ok", "note": "fine"}],
        "overall_note": "",
        "reviewed_at": "",
    }
    res = client.post("/api/verdict/PMC1", json=body)
    assert res.status_code == 400

    # whitespace-only is rejected the same way (not just literally "").
    body["reviewer"] = "   "
    res2 = client.post("/api/verdict/PMC1", json=body)
    assert res2.status_code == 400

    # nothing was written to disk by either rejected attempt.
    assert load_verdict("cc-by", "PMC1") is None


# ---------------------------------------------------------------------------
# Adjudication mode (issue #17) -- see review_app/adjudication.py for the
# pure-helper coverage; these tests drive the HTTP layer.
# ---------------------------------------------------------------------------


def _seed_adjudication(tier: str = "cc-by") -> None:
    paths = tier_paths(tier)
    ref = Task2WorklistReference(
        reference_index=0,
        title="Effect of X on Y",
        authors=["Smith JD"],
        source="Lancet",
        pub_year=2020,
        volume="12",
        pages="151-9",
        doi="10.1000/abc",
        unresolved_reason="no_match_found",
    )
    write_jsonl(
        paths["task2_study_worklist"],
        [
            Task2StudyWorklistEntry(
                pmcid="PMC1",
                tier=tier,
                study_id="Smith 2020",
                kind="included",
                stratum="A",
                state="candidate_found",
                references=[ref],
            ),
            Task2StudyWorklistEntry(
                pmcid="PMC1",
                tier=tier,
                study_id="Doe 2019",
                kind="excluded",
                stratum="D",
                state="pending",
                exclusion_reason="Wrong population",
                references=[ref.model_copy(update={"title": "Z trial", "authors": ["Doe A"]})],
            ),
        ],
    )
    write_jsonl(
        paths["task2_adjudication_queue"],
        [
            Task2AdjudicationQueueRow(
                pmcid="PMC1",
                tier=tier,
                study_id="Smith 2020",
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
                candidate_pmid="111",
                verifier_accepted=True,
                record_title="Effect of X on Y.",
                record_journal="Lancet",
                record_year=2020,
                record_volume="12",
                record_first_page="151",
                record_authors=["Smith JD"],
                record_doi="10.1000/abc",
            )
        ],
    )
    write_jsonl(
        paths["efetch_record_cache"],
        [
            ArticleRecord(
                pmid="222",
                title="Z trial.",
                abstract="do not ship",
                journal="BMJ",
                pub_year=2019,
                authors=["Doe A"],
            )
        ],
    )


def _verdict_body(**overrides):
    body = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "study_id": "Smith 2020",
        "kind": "included",
        "pmid": "111",
        "relation": "same_report",
        "rationale": "all fields match",
        "adjudicated_by": "youkiti",
        "adjudicated_on": "",
    }
    body.update(overrides)
    return body


def _reject_body(**overrides):
    body = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "study_id": "Smith 2020",
        "kind": "included",
        "pmid": "111",
        "rationale": "different population, not this study",
        "adjudicated_by": "youkiti",
        "adjudicated_on": "",
    }
    body.update(overrides)
    return body


def _close_body(**overrides):
    # Defaults target "Doe 2019" (excluded, stratum D, state=pending, ZERO
    # queue candidates -- see _seed_adjudication) -- the common case: a
    # human closes a candidate-free study after a manual search found
    # nothing.
    body = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "study_id": "Doe 2019",
        "kind": "excluded",
        "reason": "no_verified_pmid",
        "rationale": "Manual PubMed/Scholar search found nothing matching.",
        "search_attestations": ["PubMed title phrase", "author + journal"],
        "adjudicated_by": "youkiti",
        "adjudicated_on": "",
    }
    body.update(overrides)
    return body


def test_adjudication_pages_served(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    assert client.get("/adjudication").status_code == 200
    assert "PMID判定" in client.get("/adjudication").text


def test_adjudication_worklist_endpoint(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    data = client.get("/api/adjudication/worklist").json()
    assert data["tier"] == "cc-by"
    assert data["total_count"] == 2
    assert data["adjudicated_count"] == 0
    # verifier-accepted study sorts before the pending one
    assert [s["study_id"] for s in data["studies"]] == ["Smith 2020", "Doe 2019"]
    assert data["studies"][0]["has_verifier_accepted"] is True


def test_adjudication_study_endpoint(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    res = client.get(
        "/api/adjudication/study",
        params={"pmcid": "PMC1", "kind": "included", "study_id": "Smith 2020"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["study"]["study_id"] == "Smith 2020"
    assert data["edges"][0]["candidate_pmid"] == "111"
    assert data["edges"][0]["match_flags"]["title"] == "match"
    assert data["edges"][0]["auto_rationale"] != ""

    missing = client.get(
        "/api/adjudication/study",
        params={"pmcid": "PMC1", "kind": "included", "study_id": "Nope 1999"},
    )
    assert missing.status_code == 404


def test_adjudication_verdict_roundtrip(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))

    res = client.post("/api/adjudication/verdict", json=_verdict_body())
    assert res.status_code == 200
    saved = res.json()["entry"]
    assert saved["adjudicated_on"] != ""  # stamped server-side

    # flushed to the real ledger file, and reflected by worklist + study
    ledger = load_ledger_entries("cc-by")
    assert len(ledger) == 1 and ledger[0].pmid == "111"
    worklist = client.get("/api/adjudication/worklist").json()
    smith = next(s for s in worklist["studies"] if s["study_id"] == "Smith 2020")
    assert smith["adjudicated"] is True and smith["ledger_pmids"] == ["111"]
    detail = client.get(
        "/api/adjudication/study",
        params={"pmcid": "PMC1", "kind": "included", "study_id": "Smith 2020"},
    ).json()
    assert detail["ledger"][0]["pmid"] == "111"


def test_adjudication_verdict_validation(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    assert (
        client.post("/api/adjudication/verdict", json=_verdict_body(tier="cc-by-nc")).status_code
        == 400
    )
    # Task2AdjudicationLedgerEntry.pmid now carries its own schema pattern
    # (PR #43 code review), so FastAPI rejects a non-digit pmid with 422
    # before the handler's own is_valid_pmid check ever runs -- not the
    # handler's 400. The effect the handler's check used to provide
    # (rejected, nothing written) is unchanged; only the status code moved
    # up a layer.
    assert (
        client.post("/api/adjudication/verdict", json=_verdict_body(pmid="10.1000/x")).status_code
        == 422
    )
    assert (
        client.post("/api/adjudication/verdict", json=_verdict_body(adjudicated_by="  ")).status_code
        == 400
    )
    assert (
        client.post(
            "/api/adjudication/verdict", json=_verdict_body(study_id="Nope 1999")
        ).status_code
        == 404
    )
    assert load_ledger_entries("cc-by") == []  # nothing leaked through


def test_adjudication_retract(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    client.post("/api/adjudication/verdict", json=_verdict_body())
    assert len(load_ledger_entries("cc-by")) == 1

    res = client.post(
        "/api/adjudication/retract",
        json={"pmcid": "PMC1", "kind": "included", "study_id": "Smith 2020", "pmid": "111"},
    )
    assert res.status_code == 200
    assert res.json()["removed"] == 1
    assert load_ledger_entries("cc-by") == []

    # retracting again is a no-op, not an error
    res2 = client.post(
        "/api/adjudication/retract",
        json={"pmcid": "PMC1", "kind": "included", "study_id": "Smith 2020", "pmid": "111"},
    )
    assert res2.json()["removed"] == 0


def test_adjudication_reject_validation(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    assert (
        client.post("/api/adjudication/reject", json=_reject_body(tier="cc-by-nc")).status_code
        == 400
    )
    # Task2CandidateRejection.pmid carries the same digit-only schema
    # pattern as the ledger entry's pmid (see post_adjudication_reject's own
    # comment) -- both a non-digit pmid AND a whitespace-padded one are
    # rejected by FastAPI's own validation (422) before the handler's
    # is_valid_pmid/strip checks ever run, same as
    # test_adjudication_verdict_validation's pmid case above.
    assert (
        client.post("/api/adjudication/reject", json=_reject_body(pmid="10.1000/x")).status_code
        == 422
    )
    assert (
        client.post("/api/adjudication/reject", json=_reject_body(pmid=" 111 ")).status_code
        == 422
    )
    assert (
        client.post(
            "/api/adjudication/reject", json=_reject_body(adjudicated_by="  ")
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/adjudication/reject", json=_reject_body(study_id="Nope 1999")
        ).status_code
        == 404
    )
    assert load_rejections("cc-by") == []  # nothing leaked through


def test_adjudication_reject_accepts_empty_rationale(data_root):
    # 2026-09-15 owner decision: rationale is optional -- the positive
    # determination is the human's explicit rejection of this one candidate
    # PMID, not the presence of free text.
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    res = client.post("/api/adjudication/reject", json=_reject_body(rationale=""))
    assert res.status_code == 200
    saved = res.json()["entry"]
    assert saved["rationale"] == ""

    [loaded] = load_rejections("cc-by")
    assert loaded.rationale == ""


def test_adjudication_reject_then_worklist_and_study_reflect_it(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    before = client.get("/api/adjudication/worklist").json()
    smith_before = next(s for s in before["studies"] if s["study_id"] == "Smith 2020")
    assert smith_before["n_pending_edges"] == 1

    res = client.post("/api/adjudication/reject", json=_reject_body())
    assert res.status_code == 200
    saved = res.json()["entry"]
    assert saved["adjudicated_on"] != ""  # stamped server-side

    # flushed to the real rejection file, and reflected by worklist + study
    rejections = load_rejections("cc-by")
    assert len(rejections) == 1 and rejections[0].pmid == "111"
    worklist = client.get("/api/adjudication/worklist").json()
    smith = next(s for s in worklist["studies"] if s["study_id"] == "Smith 2020")
    assert smith["n_pending_edges"] == 0  # the rejected candidate is no longer pending
    assert smith["rejected_pmids"] == ["111"]
    assert smith["adjudicated"] is False  # a rejection is not a confirmation

    detail = client.get(
        "/api/adjudication/study",
        params={"pmcid": "PMC1", "kind": "included", "study_id": "Smith 2020"},
    ).json()
    assert detail["rejections"][0]["pmid"] == "111"
    by_pmid = {e["candidate_pmid"]: e for e in detail["edges"]}
    assert by_pmid["111"]["rejection"]["pmid"] == "111"


def test_adjudication_reject_retract(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    client.post("/api/adjudication/reject", json=_reject_body())
    assert len(load_rejections("cc-by")) == 1

    res = client.post(
        "/api/adjudication/reject/retract",
        json={"pmcid": "PMC1", "kind": "included", "study_id": "Smith 2020", "pmid": "111"},
    )
    assert res.status_code == 200
    assert res.json()["removed"] == 1
    assert load_rejections("cc-by") == []

    # the candidate is pending again once the rejection is retracted
    worklist = client.get("/api/adjudication/worklist").json()
    smith = next(s for s in worklist["studies"] if s["study_id"] == "Smith 2020")
    assert smith["n_pending_edges"] == 1

    # retracting again is a no-op, not an error (mirrors the ledger retract)
    res2 = client.post(
        "/api/adjudication/reject/retract",
        json={"pmcid": "PMC1", "kind": "included", "study_id": "Smith 2020", "pmid": "111"},
    )
    assert res2.json()["removed"] == 0


def test_adjudication_verdict_conflicts_with_existing_rejection(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    reject_res = client.post("/api/adjudication/reject", json=_reject_body())
    assert reject_res.status_code == 200

    verdict_res = client.post("/api/adjudication/verdict", json=_verdict_body())
    assert verdict_res.status_code == 409
    assert load_ledger_entries("cc-by") == []  # nothing written by the failed confirm
    assert len(load_rejections("cc-by")) == 1  # the rejection itself is untouched


def test_adjudication_reject_conflicts_with_existing_ledger_entry(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    verdict_res = client.post("/api/adjudication/verdict", json=_verdict_body())
    assert verdict_res.status_code == 200

    reject_res = client.post("/api/adjudication/reject", json=_reject_body())
    assert reject_res.status_code == 409
    assert load_rejections("cc-by") == []  # nothing written by the failed reject
    assert len(load_ledger_entries("cc-by")) == 1  # the confirmation itself is untouched


# ---------------------------------------------------------------------------
# Study closure (issue #17's study-level terminal determination -- see
# schemas.Task2StudyClosure / review_app/app.py's post_adjudication_close).
# ---------------------------------------------------------------------------


def test_adjudication_close_roundtrip(data_root):
    # "Doe 2019" has ZERO queue candidates (see _seed_adjudication) -- the
    # common case for the 458 candidate-free pending studies.
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))

    res = client.post("/api/adjudication/close", json=_close_body())
    assert res.status_code == 200
    saved = res.json()["entry"]
    assert saved["adjudicated_on"] != ""  # stamped server-side
    # "Doe 2019" has ZERO queue candidates -- the server-derived
    # known_candidate_pmids (see test below for the non-empty case) is [].
    assert saved["known_candidate_pmids"] == []

    closures = load_closures("cc-by")
    assert len(closures) == 1 and closures[0].study_id == "Doe 2019"

    worklist = client.get("/api/adjudication/worklist").json()
    doe = next(s for s in worklist["studies"] if s["study_id"] == "Doe 2019")
    assert doe["closed"] is True
    assert doe["closure"]["reason"] == "no_verified_pmid"
    assert doe["effective_state"] == "no_verified_pmid"
    assert doe["state"] == "pending"  # the worklist row itself is untouched
    assert worklist["closed_count"] == 1
    assert worklist["closed_by_reason"] == {"no_verified_pmid": 1}

    detail = client.get(
        "/api/adjudication/study",
        params={"pmcid": "PMC1", "kind": "excluded", "study_id": "Doe 2019"},
    ).json()
    assert detail["closed"] is True
    assert detail["closure"]["reason"] == "no_verified_pmid"


def test_adjudication_close_stamps_known_candidate_pmids_from_queue_not_client(data_root):
    # 2026-08-31 fix (issue #17 owner review): known_candidate_pmids is a
    # machine-observed fact, not a client-supplied field -- same treatment
    # as TaskVerdict.gold_hash. "Smith 2020" has ONE queue candidate ("111",
    # see _seed_adjudication); reason="ambiguous" is used because it does
    # NOT require settling that candidate first (unlike no_verified_pmid),
    # keeping this test focused on the stamping behavior alone.
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))

    res = client.post(
        "/api/adjudication/close",
        json=_close_body(
            study_id="Smith 2020",
            kind="included",
            reason="ambiguous",
            known_candidate_pmids=["99999999"],  # bogus client value -- must be discarded
        ),
    )
    assert res.status_code == 200
    saved = res.json()["entry"]
    assert saved["known_candidate_pmids"] == ["111"]  # server-derived, not the client's "99999999"

    [loaded] = load_closures("cc-by")
    assert loaded.known_candidate_pmids == ["111"]


def test_adjudication_close_validation(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    assert (
        client.post("/api/adjudication/close", json=_close_body(tier="cc-by-nc")).status_code == 400
    )
    assert (
        client.post("/api/adjudication/close", json=_close_body(adjudicated_by="  ")).status_code
        == 400
    )
    assert (
        client.post(
            "/api/adjudication/close", json=_close_body(study_id="Nope 1999")
        ).status_code
        == 404
    )
    # Schema-level validation (reason constrained to the three-value
    # Literal; a search_attestations ENTRY that is present must be
    # non-blank) is FastAPI's own 422, same layering as the ledger/rejection
    # endpoints above. Neither rationale nor an empty search_attestations
    # list is part of this validation any more (2026-09-15 owner decision)
    # -- see test_adjudication_close_accepts_empty_rationale_and_attestations
    # below.
    assert (
        client.post(
            "/api/adjudication/close", json=_close_body(search_attestations=["   "])
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/adjudication/close", json=_close_body(reason="not_in_pubmed")
        ).status_code
        == 422
    )
    assert load_closures("cc-by") == []  # nothing leaked through


def test_adjudication_close_accepts_empty_rationale_and_attestations(data_root):
    # 2026-09-15 owner decision: both rationale and search_attestations are
    # optional for a closure -- the "positive determination, not an
    # empty-search inference" guarantee is already carried by the required
    # `reason` Literal plus the human's explicit close action in the UI
    # (and, for no_verified_pmid, the server's own guard just above that
    # every known candidate is settled before closing).
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    res = client.post(
        "/api/adjudication/close",
        json=_close_body(rationale="", search_attestations=[]),
    )
    assert res.status_code == 200
    saved = res.json()["entry"]
    assert saved["rationale"] == ""
    assert saved["search_attestations"] == []

    [loaded] = load_closures("cc-by")
    assert loaded.rationale == ""
    assert loaded.search_attestations == []


def test_adjudication_close_conflicts_with_existing_ledger_entry(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    verdict_res = client.post(
        "/api/adjudication/verdict",
        json=_verdict_body(study_id="Doe 2019", kind="excluded", pmid="555"),
    )
    assert verdict_res.status_code == 200

    close_res = client.post("/api/adjudication/close", json=_close_body())
    assert close_res.status_code == 409
    assert load_closures("cc-by") == []  # nothing written by the failed close
    assert len(load_ledger_entries("cc-by")) == 1  # the confirmation itself is untouched


def test_adjudication_close_conflicts_with_existing_closure(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    first = client.post("/api/adjudication/close", json=_close_body())
    assert first.status_code == 200

    second = client.post("/api/adjudication/close", json=_close_body(rationale="trying again"))
    assert second.status_code == 409
    closures = load_closures("cc-by")
    assert len(closures) == 1  # the second attempt did not double-write
    assert closures[0].rationale != "trying again"


def test_adjudication_close_rejected_when_worklist_row_is_machine_resolved_or_has_verified_pmids(
    data_root,
):
    _seed_adjudication()
    paths = tier_paths("cc-by")
    entries = read_jsonl(paths["task2_study_worklist"], Task2StudyWorklistEntry)
    entries.append(
        Task2StudyWorklistEntry(
            pmcid="PMC1",
            tier="cc-by",
            study_id="Jones 2021",
            kind="included",
            stratum="A",
            state="resolved_same_report",
            verified_pmids=["999"],
        )
    )
    write_jsonl(paths["task2_study_worklist"], entries)
    client = TestClient(create_app("cc-by"))

    res = client.post(
        "/api/adjudication/close",
        json=_close_body(study_id="Jones 2021", kind="included", reason="ambiguous"),
    )
    assert res.status_code == 409
    assert load_closures("cc-by") == []


def test_adjudication_close_no_verified_pmid_requires_every_known_candidate_settled(data_root):
    # "Smith 2020" has ONE queue candidate ("111") that is neither confirmed
    # nor rejected -- closing with reason="no_verified_pmid" must be refused
    # until that candidate is settled.
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))

    blocked = client.post(
        "/api/adjudication/close",
        json=_close_body(study_id="Smith 2020", kind="included", reason="no_verified_pmid"),
    )
    assert blocked.status_code == 409
    assert load_closures("cc-by") == []

    # ...but "ambiguous"/"insufficient_metadata" carry no such requirement.
    ambiguous_ok = client.post(
        "/api/adjudication/close",
        json=_close_body(study_id="Smith 2020", kind="included", reason="ambiguous"),
    )
    assert ambiguous_ok.status_code == 200


def test_adjudication_close_no_verified_pmid_succeeds_once_candidate_is_rejected(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    reject_res = client.post(
        "/api/adjudication/reject",
        json=_reject_body(study_id="Smith 2020", kind="included", pmid="111"),
    )
    assert reject_res.status_code == 200

    close_res = client.post(
        "/api/adjudication/close",
        json=_close_body(study_id="Smith 2020", kind="included", reason="no_verified_pmid"),
    )
    assert close_res.status_code == 200


def test_adjudication_close_retract(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    client.post("/api/adjudication/close", json=_close_body())
    assert len(load_closures("cc-by")) == 1

    res = client.post(
        "/api/adjudication/close/retract",
        json={"pmcid": "PMC1", "kind": "excluded", "study_id": "Doe 2019"},
    )
    assert res.status_code == 200
    assert res.json()["removed"] == 1
    assert load_closures("cc-by") == []

    worklist = client.get("/api/adjudication/worklist").json()
    doe = next(s for s in worklist["studies"] if s["study_id"] == "Doe 2019")
    assert doe["closed"] is False
    assert doe["actionable"] is True

    # retracting again is a no-op, not an error (mirrors the ledger/rejection
    # retract endpoints).
    res2 = client.post(
        "/api/adjudication/close/retract",
        json={"pmcid": "PMC1", "kind": "excluded", "study_id": "Doe 2019"},
    )
    assert res2.json()["removed"] == 0


def test_closed_study_freezes_verdict_reject_and_reject_retract(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    close_res = client.post("/api/adjudication/close", json=_close_body())
    assert close_res.status_code == 200

    verdict_res = client.post(
        "/api/adjudication/verdict",
        json=_verdict_body(study_id="Doe 2019", kind="excluded", pmid="555"),
    )
    assert verdict_res.status_code == 409
    assert load_ledger_entries("cc-by") == []

    reject_res = client.post(
        "/api/adjudication/reject",
        json=_reject_body(study_id="Doe 2019", kind="excluded", pmid="555"),
    )
    assert reject_res.status_code == 409
    assert load_rejections("cc-by") == []

    reject_retract_res = client.post(
        "/api/adjudication/reject/retract",
        json={"pmcid": "PMC1", "kind": "excluded", "study_id": "Doe 2019", "pmid": "555"},
    )
    assert reject_retract_res.status_code == 409

    # The closure itself is completely untouched by any of the three
    # rejected attempts above.
    closures = load_closures("cc-by")
    assert len(closures) == 1 and closures[0].study_id == "Doe 2019"


def test_pmid_preview_from_cache_offline(data_root):
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    res = client.get(
        "/api/adjudication/pmid_preview",
        params={"pmid": "222", "pmcid": "PMC1", "kind": "excluded", "study_id": "Doe 2019"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["found"] is True and data["fetched_live"] is False
    assert data["record"]["journal"] == "BMJ"
    assert "abstract" not in data["record"]
    assert data["per_reference"][0]["match_flags"]["title"] == "match"

    miss = client.get(
        "/api/adjudication/pmid_preview",
        params={"pmid": "999", "pmcid": "PMC1", "kind": "excluded", "study_id": "Doe 2019"},
    ).json()
    assert miss["found"] is False

    bad = client.get(
        "/api/adjudication/pmid_preview",
        params={"pmid": "abc", "pmcid": "PMC1", "kind": "excluded", "study_id": "Doe 2019"},
    )
    assert bad.status_code == 400


def test_pmid_preview_live_without_email_returns_clear_error(data_root, monkeypatch):
    # No PUBMED_EMAIL configured -> live request must fail softly with a
    # message, never attempt the network. Settings is stubbed (not just the
    # env var) so the test can't pick up a real .env on a dev machine and
    # silently turn into a live NCBI call.
    class _NoEmailSettings:
        pubmed_email = ""
        pubmed_api_key = None

    monkeypatch.setattr("cochrane_bench.config.settings.Settings", _NoEmailSettings)
    _seed_adjudication()
    client = TestClient(create_app("cc-by"))
    data = client.get(
        "/api/adjudication/pmid_preview",
        params={
            "pmid": "999",
            "pmcid": "PMC1",
            "kind": "excluded",
            "study_id": "Doe 2019",
            "live": "true",
        },
    ).json()
    assert data["found"] is False
    assert "PUBMED_EMAIL" in (data["error"] or "")

    # ...but a CACHED pmid must still resolve with live=true and no email:
    # cache-first, credentials only gate the actual fetch (regression -- the
    # first cut returned the email error before consulting the cache).
    cached = client.get(
        "/api/adjudication/pmid_preview",
        params={
            "pmid": "222",
            "pmcid": "PMC1",
            "kind": "excluded",
            "study_id": "Doe 2019",
            "live": "true",
        },
    ).json()
    assert cached["found"] is True
    assert cached["fetched_live"] is False


# ---------------------------------------------------------------------------
# Concurrency: the ledger write lock and the record-cache lazy init both
# guard against lost updates from concurrent requests (FastAPI runs sync
# endpoints on a threadpool). Tests below are deterministic via
# threading.Event, never a timing-based sleep race.
# ---------------------------------------------------------------------------


def test_ledger_write_lock_serializes_retract_and_verdict(data_root, monkeypatch):
    """Both post_adjudication_verdict and post_adjudication_retract must hold
    app.py's shared ``_ledger_write_lock`` for their WHOLE read-modify-write,
    or a retract's load can snapshot the ledger before a concurrent verdict's
    append lands, and its rewrite then clobbers that just-appended row (a
    lost update)."""
    import threading

    from cochrane_bench.review_app import app as app_module

    _seed_adjudication()
    client = TestClient(create_app("cc-by"))

    entered = threading.Event()
    release = threading.Event()
    real_load = app_module.load_ledger_entries

    def _blocking_load(*args, **kwargs):
        entered.set()
        release.wait(timeout=2)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(app_module, "load_ledger_entries", _blocking_load)

    def _do_retract():
        client.post(
            "/api/adjudication/retract",
            json={"pmcid": "PMC1", "kind": "excluded", "study_id": "Doe 2019", "pmid": "000000"},
        )

    t = threading.Thread(target=_do_retract)
    t.start()
    assert entered.wait(timeout=2)  # retract is now inside the locked section

    # The lock must be held right now: a non-blocking acquire must fail.
    assert app_module._ledger_write_lock.acquire(blocking=False) is False

    release.set()
    t.join()

    # ...and released once retract's locked section is done.
    assert app_module._ledger_write_lock.acquire(blocking=False) is True
    app_module._ledger_write_lock.release()


def test_record_cache_lazy_init_loads_exactly_once_under_concurrency(data_root, monkeypatch):
    """The record cache's lazy init must be lock-guarded (double-checked):
    an unguarded check-then-act lets two first requests both parse the whole
    cache file, and last-wins assignment can then discard a record the
    other thread's concurrent live-fetch already added."""
    import threading
    import time

    from cochrane_bench.review_app import app as app_module

    _seed_adjudication()
    client = TestClient(create_app("cc-by"))

    load_calls = []
    real_load_record_cache = app_module.adj.load_record_cache

    def _slow_load_record_cache(*args, **kwargs):
        load_calls.append(1)
        time.sleep(0.05)
        return real_load_record_cache(*args, **kwargs)

    monkeypatch.setattr(app_module.adj, "load_record_cache", _slow_load_record_cache)

    def _do_preview():
        client.get(
            "/api/adjudication/pmid_preview",
            params={"pmid": "222", "pmcid": "PMC1", "kind": "excluded", "study_id": "Doe 2019"},
        )

    threads = [threading.Thread(target=_do_preview) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(load_calls) == 1
