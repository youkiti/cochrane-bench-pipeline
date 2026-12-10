"""Task B: audit-worklist builder tests (pure logic, offline).

Priority (warning / needs_review) reviews must always be included; the green
sample must be seeded/deterministic; the count of green reviews *not* sampled
must always be reported (never silently dropped). Fixtures are tiny synthetic
ReviewDocument/gold JSON written under a tmp COCHRANE_BENCH_DATA_ROOT -- no
dependency on the real data/ tree.
"""

from __future__ import annotations

import pytest

from cochrane_bench.corpus.manifest import write_jsonl
from cochrane_bench.eval.audit_worklist import (
    NON_PRIORITY_WARNING_BUCKETS,
    annotate_reviewed,
    audit_worklist_report,
    build_worklist,
    is_priority_entry,
)
from cochrane_bench.eval.gold_review import save_verdict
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


def _write_review(
    tier: str,
    pmcid: str,
    warnings=None,
    title: str = "Some review",
    article_type: str = "unknown",
) -> ReviewDocument:
    parsed_dir = tier_paths(tier)["parsed"]
    parsed_dir.mkdir(parents=True, exist_ok=True)
    review = ReviewDocument(
        pmcid=pmcid,
        tier=tier,
        title=title,
        article_type=article_type,
        parse_warnings=list(warnings or []),
    )
    (parsed_dir / f"{pmcid}.json").write_text(review.model_dump_json(), encoding="utf-8")
    return review


def _seed_corpus(tier="cc-by", n_warning=3, n_needs_review=2, n_green=10):
    """n_warning reviews with a parse_warning, n_needs_review reviews flagged
    needs_review in their task1 gold (no parse_warning), n_green clean
    reviews. Returns (warning_pmcids, needs_review_pmcids, green_pmcids)."""
    warning_pmcids = [f"PMC{i:03d}W" for i in range(n_warning)]
    needs_pmcids = [f"PMC{i:03d}N" for i in range(n_needs_review)]
    green_pmcids = [f"PMC{i:03d}G" for i in range(n_green)]

    for pmcid in warning_pmcids:
        _write_review(tier, pmcid, warnings=["studies-derived: recovered 1 study from X"])
    for pmcid in needs_pmcids:
        _write_review(tier, pmcid)
    for pmcid in green_pmcids:
        _write_review(tier, pmcid)

    gold_dir = tier_paths(tier)["gold"]
    task1_rows = [
        Task1Gold(
            pmcid=pmcid,
            tier=tier,
            eligibility=EligibilityCriteria(),
            search_strategies=[],
            needs_review=True,
        )
        for pmcid in needs_pmcids
    ]
    write_jsonl(gold_dir / GOLD_FILES["task1"], task1_rows)
    return warning_pmcids, needs_pmcids, green_pmcids


def test_warning_and_needs_review_always_included_no_green(data_root):
    warn, needs, green = _seed_corpus(n_warning=3, n_needs_review=2, n_green=10)
    entries, dropped = build_worklist("cc-by", sample_green=0, seed=0)

    pmcids = {e.pmcid for e in entries}
    assert set(warn) <= pmcids
    assert set(needs) <= pmcids
    assert len(entries) == len(warn) + len(needs)  # no green sampled
    assert dropped == len(green)
    for e in entries:
        assert e.warning_buckets or e.needs_review
        assert not e.is_green_sample


def test_warning_buckets_split_from_prefix(data_root):
    _write_review(
        "cc-by",
        "PMC1",
        warnings=["studies-derived: recovered 1 study", "studies-derived: another note", "search: missing db"],
    )
    entries, _ = build_worklist("cc-by", sample_green=0, seed=0)
    assert len(entries) == 1
    # de-duplicated, order-preserved bucket prefixes
    assert entries[0].warning_buckets == ["studies-derived", "search"]


def test_green_sampling_is_seeded_and_deterministic(data_root):
    _seed_corpus(n_warning=1, n_needs_review=1, n_green=20)
    entries1, dropped1 = build_worklist("cc-by", sample_green=5, seed=42)
    entries2, dropped2 = build_worklist("cc-by", sample_green=5, seed=42)

    green1 = sorted(e.pmcid for e in entries1 if e.is_green_sample)
    green2 = sorted(e.pmcid for e in entries2 if e.is_green_sample)
    assert green1 == green2
    assert len(green1) == 5
    assert dropped1 == dropped2 == 20 - 5


def test_different_seed_can_change_sample(data_root):
    _seed_corpus(n_warning=0, n_needs_review=0, n_green=30)
    entries_a, _ = build_worklist("cc-by", sample_green=5, seed=0)
    entries_b, _ = build_worklist("cc-by", sample_green=5, seed=1)
    green_a = sorted(e.pmcid for e in entries_a)
    green_b = sorted(e.pmcid for e in entries_b)
    assert green_a != green_b  # different seeds -> (overwhelmingly likely) different sample


def test_sample_green_capped_at_pool_size(data_root):
    _seed_corpus(n_warning=0, n_needs_review=0, n_green=3)
    entries, dropped = build_worklist("cc-by", sample_green=100, seed=0)
    assert len(entries) == 3
    assert dropped == 0
    assert all(e.is_green_sample for e in entries)


def test_dropped_green_count_reported(data_root):
    _seed_corpus(n_warning=0, n_needs_review=0, n_green=10)
    entries, dropped = build_worklist("cc-by", sample_green=4, seed=1)
    assert dropped == 6
    assert sum(1 for e in entries if e.is_green_sample) == 4


def test_annotate_reviewed_reflects_saved_verdicts(data_root):
    """annotate_reviewed reads LIVE state on every call, not something
    build_worklist's static (tier, seed) inputs determined -- a save changes
    what the next annotate_reviewed call sees.

    Before the completeness/provenance work, "reviewed" meant only "a
    verdict file exists", so saving a task1 verdict here made e.reviewed
    True. It no longer does: `_seed_corpus`'s "warning" reviews carry no
    gold at all (only `needs_pmcids` get task1 gold), so a task1 verdict on
    one of them is *orphaned* (WorklistEntry.stale_tasks' third reason --
    gold nonexistent for the judged task) and must route to
    validation_state == "stale", never "complete". This still proves
    liveness (unreviewed -> stale is itself a live-state change); the
    "stale" classification's three reasons each get their own dedicated
    test below (test_stale_*)."""
    warn, _needs, _green = _seed_corpus(n_warning=1, n_needs_review=0, n_green=0)
    entries, _ = build_worklist("cc-by", sample_green=0, seed=0)
    assert all(e.validation_state == "unreviewed" for e in entries)

    save_verdict(
        GoldReviewVerdict(
            pmcid=warn[0], tier="cc-by", verdicts=[TaskVerdict(task="task1", status="ok")]
        )
    )
    annotate_reviewed(entries, "cc-by")
    entry = {e.pmcid: e for e in entries}[warn[0]]
    assert entry.reviewed is False
    assert entry.validation_state == "stale"
    assert entry.stale_tasks == {"task1": "orphaned"}


def _task1_gold(pmcid: str, tier: str = "cc-by", **overrides) -> Task1Gold:
    defaults = dict(pmcid=pmcid, tier=tier, eligibility=EligibilityCriteria(), search_strategies=[])
    defaults.update(overrides)
    return Task1Gold(**defaults)


def test_stale_gold_changed_when_gold_rebuilt(data_root):
    """gold_changed: a verdict was saved with the gold_hash of the gold row
    AT THAT TIME; the gold is later rebuilt with different content (same
    pmcid, same task) -- the stored hash no longer matches, so the verdict
    must be flagged stale with reason "gold_changed", not silently trusted."""
    _write_review("cc-by", "PMC1", warnings=["studies-derived: recovered 1 study"])
    gold_dir = tier_paths("cc-by")["gold"]
    original = _task1_gold("PMC1", eligibility=EligibilityCriteria(types_of_studies="RCTs"))
    write_jsonl(gold_dir / GOLD_FILES["task1"], [original])
    original_hash = record_sha256(original.model_dump(mode="json"))

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            verdicts=[TaskVerdict(task="task1", status="ok", gold_hash=original_hash)],
        )
    )

    # Gold is rebuilt with different content for the same pmcid/task.
    rebuilt = _task1_gold("PMC1", eligibility=EligibilityCriteria(types_of_studies="Cohort studies"))
    write_jsonl(gold_dir / GOLD_FILES["task1"], [rebuilt])
    assert record_sha256(rebuilt.model_dump(mode="json")) != original_hash

    entries, _ = build_worklist("cc-by", sample_green=0, seed=0)
    annotate_reviewed(entries, "cc-by")
    entry = entries[0]
    assert entry.stale_tasks == {"task1": "gold_changed"}
    assert entry.validation_state == "stale"
    assert entry.reviewed is False


def test_stale_no_provenance_when_gold_hash_empty(data_root):
    """no_provenance: a verdict with an empty gold_hash (either it predates
    the field, or was constructed without knowing the gold's hash) must be
    treated as untrustworthy even when the CURRENT gold would in fact match
    it byte-for-byte -- an unknown provenance is never silently assumed
    fresh."""
    _write_review("cc-by", "PMC1", warnings=["studies-derived: recovered 1 study"])
    gold_dir = tier_paths("cc-by")["gold"]
    write_jsonl(gold_dir / GOLD_FILES["task1"], [_task1_gold("PMC1")])

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            verdicts=[TaskVerdict(task="task1", status="ok")],  # gold_hash left at its "" default
        )
    )

    entries, _ = build_worklist("cc-by", sample_green=0, seed=0)
    annotate_reviewed(entries, "cc-by")
    entry = entries[0]
    assert entry.stale_tasks == {"task1": "no_provenance"}
    assert entry.validation_state == "stale"


def test_stale_orphaned_when_gold_removed(data_root):
    """orphaned: a verdict was saved (with correct provenance) against gold
    that has SINCE been removed entirely for that task -- the judged-against
    gold no longer exists at all, distinct from gold_changed (still exists,
    different content) and no_provenance (exists, unknown provenance)."""
    _write_review("cc-by", "PMC1", warnings=["studies-derived: recovered 1 study"])
    gold_dir = tier_paths("cc-by")["gold"]
    original = _task1_gold("PMC1")
    write_jsonl(gold_dir / GOLD_FILES["task1"], [original])
    original_hash = record_sha256(original.model_dump(mode="json"))

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            verdicts=[TaskVerdict(task="task1", status="ok", gold_hash=original_hash)],
        )
    )

    # Gold for this task is removed entirely (e.g. dropped in a later build).
    write_jsonl(gold_dir / GOLD_FILES["task1"], [])

    entries, _ = build_worklist("cc-by", sample_green=0, seed=0)
    annotate_reviewed(entries, "cc-by")
    entry = entries[0]
    assert entry.stale_tasks == {"task1": "orphaned"}
    assert entry.validation_state == "stale"


def test_partial_when_only_some_required_tasks_judged(data_root):
    """partial: gold exists for two tasks (task1, task2), only task1 is
    judged (with correct provenance) -- must be "partial", never
    "complete", because a required task (task2) has no verdict at all."""
    _write_review("cc-by", "PMC1", warnings=["studies-derived: recovered 1 study"])
    gold_dir = tier_paths("cc-by")["gold"]
    task1 = _task1_gold("PMC1")
    task2 = Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["111"])
    write_jsonl(gold_dir / GOLD_FILES["task1"], [task1])
    write_jsonl(gold_dir / GOLD_FILES["task2"], [task2])
    task1_hash = record_sha256(task1.model_dump(mode="json"))

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            verdicts=[TaskVerdict(task="task1", status="ok", gold_hash=task1_hash)],
        )
    )

    entries, _ = build_worklist("cc-by", sample_green=0, seed=0)
    annotate_reviewed(entries, "cc-by")
    entry = entries[0]
    assert entry.stale_tasks == {}
    assert entry.validation_state == "partial"
    assert entry.reviewed is False


def test_complete_when_every_required_task_judged_with_current_hash(data_root):
    """complete: every task with gold (task1, task2 here; task3 has none)
    is judged with a gold_hash matching the CURRENT gold -- no partial gap,
    no staleness -- and only then is validation_state "complete" /
    reviewed True."""
    _write_review("cc-by", "PMC1", warnings=["studies-derived: recovered 1 study"])
    gold_dir = tier_paths("cc-by")["gold"]
    task1 = _task1_gold("PMC1")
    task2 = Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["111"])
    write_jsonl(gold_dir / GOLD_FILES["task1"], [task1])
    write_jsonl(gold_dir / GOLD_FILES["task2"], [task2])
    task1_hash = record_sha256(task1.model_dump(mode="json"))
    task2_hash = record_sha256(task2.model_dump(mode="json"))

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC1",
            tier="cc-by",
            verdicts=[
                TaskVerdict(task="task1", status="ok", gold_hash=task1_hash),
                TaskVerdict(task="task2", status="ok", gold_hash=task2_hash),
            ],
        )
    )

    entries, _ = build_worklist("cc-by", sample_green=0, seed=0)
    annotate_reviewed(entries, "cc-by")
    entry = entries[0]
    assert entry.stale_tasks == {}
    assert entry.reviewed_tasks == ["task1", "task2"]
    assert entry.validation_state == "complete"
    assert entry.reviewed is True


def test_state_counts_partition_total_count(data_root):
    """Invariant: the four validation_state buckets are exclusive and
    exhaustive -- state_counts must always sum to total_count, across a
    worklist that actually has entries in every state (unreviewed, partial,
    stale, complete)."""
    # PMC_UNREVIEWED: has gold, never judged -> "unreviewed".
    _write_review("cc-by", "PMC_UNREVIEWED", warnings=["studies-derived: recovered 1 study"])
    gold_dir = tier_paths("cc-by")["gold"]
    unrev_gold = _task1_gold("PMC_UNREVIEWED")

    # PMC_PARTIAL: task1+task2 gold, only task1 judged -> "partial".
    _write_review("cc-by", "PMC_PARTIAL", warnings=["studies-derived: recovered 1 study"])
    partial_task1 = _task1_gold("PMC_PARTIAL")
    partial_task2 = Task2Gold(pmcid="PMC_PARTIAL", tier="cc-by", included_pmids=["1"])

    # PMC_STALE: task1 gold, judged, then gold rebuilt -> "stale".
    _write_review("cc-by", "PMC_STALE", warnings=["studies-derived: recovered 1 study"])
    stale_task1_v1 = _task1_gold("PMC_STALE", eligibility=EligibilityCriteria(types_of_studies="RCTs"))

    # PMC_COMPLETE: task1 gold, judged with current hash -> "complete".
    _write_review("cc-by", "PMC_COMPLETE", warnings=["studies-derived: recovered 1 study"])
    complete_task1 = _task1_gold("PMC_COMPLETE")

    write_jsonl(
        gold_dir / GOLD_FILES["task1"],
        [unrev_gold, partial_task1, stale_task1_v1, complete_task1],
    )
    write_jsonl(gold_dir / GOLD_FILES["task2"], [partial_task2])

    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC_PARTIAL",
            tier="cc-by",
            verdicts=[
                TaskVerdict(
                    task="task1", status="ok", gold_hash=record_sha256(partial_task1.model_dump(mode="json"))
                )
            ],
        )
    )
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC_STALE",
            tier="cc-by",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="ok",
                    gold_hash=record_sha256(stale_task1_v1.model_dump(mode="json")),
                )
            ],
        )
    )
    save_verdict(
        GoldReviewVerdict(
            pmcid="PMC_COMPLETE",
            tier="cc-by",
            verdicts=[
                TaskVerdict(
                    task="task1",
                    status="ok",
                    gold_hash=record_sha256(complete_task1.model_dump(mode="json")),
                )
            ],
        )
    )
    # Rebuild PMC_STALE's task1 gold with different content AFTER its
    # verdict was saved against the original -- makes it stale, not fresh.
    stale_task1_v2 = _task1_gold("PMC_STALE", eligibility=EligibilityCriteria(types_of_studies="Cohort studies"))
    write_jsonl(
        gold_dir / GOLD_FILES["task1"],
        [unrev_gold, partial_task1, stale_task1_v2, complete_task1],
    )

    report = audit_worklist_report("cc-by", sample_green=0, seed=0)
    assert report["total_count"] == 4
    assert sum(report["state_counts"].values()) == report["total_count"]
    assert report["state_counts"] == {
        "unreviewed": 1,
        "partial": 1,
        "stale": 1,
        "complete": 1,
    }
    assert report["reviewed_count"] == 1  # only the "complete" one


def test_audit_worklist_report_shape_and_counts(data_root):
    _seed_corpus(n_warning=2, n_needs_review=1, n_green=5)
    report = audit_worklist_report("cc-by", sample_green=2, seed=0)

    assert report["tier"] == "cc-by"
    assert report["seed"] == 0
    assert report["sample_green_requested"] == 2
    assert report["priority_count"] == 3
    assert report["green_sample_count"] == 2
    assert report["dropped_green_count"] == 3
    assert report["total_count"] == 5
    assert len(report["entries"]) == 5
    assert report["reviewed_count"] == 0


def test_source_url_points_at_pmc(data_root):
    _write_review("cc-by", "PMC999", warnings=["eligibility: empty"])
    entries, _ = build_worklist("cc-by", sample_green=0, seed=0)
    assert entries[0].source_url == "https://pmc.ncbi.nlm.nih.gov/articles/PMC999/"


def test_nc_protocol_never_enters_worklist(data_root):
    """corpus/policy.py (owner decision 2026-08-13) drops cc-by-nc protocols
    before priority/green routing -- a human validator must never be handed
    one. Before this change `build_worklist` had no policy filter at all, so
    the protocol below (carrying a warning, which would otherwise force it
    into the priority set) would have appeared in `entries`; this assertion
    would FAIL against pre-change code."""
    _write_review(
        "cc-by-nc",
        "PMC_PROTO",
        warnings=["eligibility: empty"],
        article_type="protocol",
    )
    _write_review("cc-by-nc", "PMC_REVIEW", article_type="systematic-review")

    entries, dropped = build_worklist("cc-by-nc", sample_green=5, seed=0)

    pmcids = {e.pmcid for e in entries}
    assert "PMC_PROTO" not in pmcids
    assert "PMC_REVIEW" in pmcids
    # The green pool/dropped-green accounting is untouched by the policy
    # exclusion -- PMC_REVIEW is the only candidate and it's green, so it's
    # sampled outright (sample_green=5 exceeds the pool of 1).
    assert dropped == 0


def test_non_review_never_enters_worklist(data_root):
    """corpus/policy.py (owner decision 2026-09-02) drops non-review
    article_types in every tier before priority/green routing -- surfaced by
    PMC11580791, a `non-review` CDSR editorial, appearing in the cc-by
    gold-validation worklist. Before this change `non-review` was only
    filtered by `tasks/build_gold.py`'s inline check, which
    `build_worklist` never consulted, so the editorial below (carrying a
    warning, which would otherwise force it into the priority set) would
    have appeared in `entries`; this assertion would FAIL against
    pre-change code."""
    _write_review(
        "cc-by",
        "PMC_NONREVIEW",
        warnings=["eligibility: empty"],
        article_type="non-review",
    )
    _write_review("cc-by", "PMC_REVIEW", article_type="systematic-review")

    entries, dropped = build_worklist("cc-by", sample_green=5, seed=0)

    pmcids = {e.pmcid for e in entries}
    assert "PMC_NONREVIEW" not in pmcids
    assert "PMC_REVIEW" in pmcids
    assert dropped == 0


def test_by_protocol_never_enters_worklist(data_root):
    """Owner decision 2026-09-15: the cc-by tier's protocol is excluded from
    the corpus too (corpus/policy.py's cc-by entry now includes "protocol",
    matching cc-by-nc) -- a human validator must never be handed one, same
    as test_nc_protocol_never_enters_worklist above. Before this change
    cc-by's policy entry excluded nothing, so this protocol would have
    appeared in `entries`; this assertion would FAIL against pre-change
    code."""
    _write_review("cc-by", "PMC_PROTO", article_type="protocol")
    _write_review("cc-by", "PMC_REVIEW", article_type="systematic-review")

    entries, dropped = build_worklist("cc-by", sample_green=5, seed=0)

    pmcids = {e.pmcid for e in entries}
    assert "PMC_PROTO" not in pmcids
    assert "PMC_REVIEW" in pmcids
    assert dropped == 0


def test_characteristics_excluded_only_review_is_not_priority(data_root):
    """`characteristics_excluded` is the corpus's majority warning bucket and
    is deliberately non-prioritizable (pure shape provenance -- see
    NON_PRIORITY_WARNING_BUCKETS in audit_worklist.py). A review whose only
    warning is that bucket must be routed to the green pool, must be eligible
    for -- and correctly counted after -- the green sample, and must never be
    counted in priority_count even though `warning_buckets` is non-empty.

    Before the priority_count fix, `audit_worklist_report` counted
    `e.warning_buckets or e.needs_review` directly, so this review would have
    been double-counted: sampled into the green pool (is_green_sample=True)
    *and* counted in priority_count (because warning_buckets is non-empty),
    breaking `priority_count + green_sample_count == total_count`. This test
    fails against that pre-fix formula."""
    bucket = next(iter(NON_PRIORITY_WARNING_BUCKETS))
    _write_review("cc-by", "PMC_CE1", warnings=[f"{bucket}: wide-table shape"])
    _write_review("cc-by", "PMC_CE2", warnings=[f"{bucket}: wide-table shape"])
    _write_review("cc-by", "PMC_WARN", warnings=["studies-derived: recovered 1 study"])

    report = audit_worklist_report("cc-by", sample_green=2, seed=0)
    by_pmcid = {e["pmcid"]: e for e in report["entries"]}

    # Both characteristics_excluded-only reviews are green (and, since
    # sample_green=2 covers the whole 2-review green pool, both get sampled).
    assert by_pmcid["PMC_CE1"]["is_priority"] is False
    assert by_pmcid["PMC_CE1"]["is_green_sample"] is True
    assert by_pmcid["PMC_CE2"]["is_priority"] is False
    assert by_pmcid["PMC_CE2"]["is_green_sample"] is True
    assert by_pmcid["PMC_WARN"]["is_priority"] is True

    assert report["priority_count"] == 1
    assert report["green_sample_count"] == 2
    assert report["total_count"] == 3
    assert report["priority_count"] + report["green_sample_count"] == report["total_count"]


def test_priority_count_plus_green_sample_count_equals_total(data_root):
    """Invariant: every entry is either priority or a sampled green review,
    never both, never neither -- across a spread of sample_green sizes."""
    _seed_corpus(n_warning=3, n_needs_review=2, n_green=10)
    for sample_green in (0, 3, 10, 100):
        report = audit_worklist_report("cc-by", sample_green=sample_green, seed=0)
        assert (
            report["priority_count"] + report["green_sample_count"]
            == report["total_count"]
        )


def test_is_priority_entry_is_the_single_routing_predicate(data_root):
    """build_worklist's priority/green routing and audit_worklist_report's
    priority_count must agree with is_priority_entry for every entry -- i.e.
    there is exactly one predicate, not two independently-maintained copies
    of it."""
    bucket = next(iter(NON_PRIORITY_WARNING_BUCKETS))
    _write_review("cc-by", "PMC_CE", warnings=[f"{bucket}: wide-table shape"])
    _seed_corpus(n_warning=2, n_needs_review=1, n_green=3)

    entries, _dropped = build_worklist("cc-by", sample_green=100, seed=0)
    for entry in entries:
        assert entry.is_priority == is_priority_entry(entry)
