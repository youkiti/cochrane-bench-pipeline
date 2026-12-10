"""Task B: build the gold-validation worklist (decision 1 / option B).

Priority set = every review that has a *prioritizable* ``parse_warnings``
entry (see :data:`NON_PRIORITY_WARNING_BUCKETS`) *or* a gold row (task1/2/3)
with ``needs_review == True``. On top of that, a seeded random sample of
"green" reviews is added for spot-audit -- the machine-assigned fields are
already verified clean (see ``docs/DECISIONS_NEEDED.md`` decision 1), so only
a random slice needs a human second look.

The pure builder (:func:`build_worklist`) does no printing/logging itself --
callers (the CLI, the review app) decide how to surface the "how many green
reviews were dropped" count so it's never silently lost.

Policy-excluded reviews (``corpus/policy.py`` -- e.g. cc-by-nc protocols,
owner decision 2026-08-13; overviews in both tiers and non-review/excluded
article_types in every tier, owner decision 2026-09-02) are dropped right
after ``load_parsed_reviews``
and never enter the worklist at all: they are not benchmark-corpus members
in this tier, so a human validator should never be handed one to review.
This is a separate count from ``dropped_green_count`` (see
:func:`build_worklist`) -- policy-excluded reviews are not "green reviews
that weren't sampled", they were never candidates in the first place, and
folding the two together would corrupt what ``dropped_green_count`` means.
"""

from __future__ import annotations

import random
from collections.abc import Collection

from cochrane_bench.corpus.build_corpus import load_parsed_reviews
from cochrane_bench.corpus.manifest import read_jsonl
from cochrane_bench.corpus.policy import split_by_policy
from cochrane_bench.eval.gold_review import classify_verdict_tasks, load_verdict, verdict_state
from cochrane_bench.hashing import record_sha256
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    ReviewDocument,
    Task1Gold,
    Task2Gold,
    Task3Gold,
    WorklistEntry,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES

_GOLD_MODELS = {
    "task1": Task1Gold,
    "task2": Task2Gold,
    "task3": Task3Gold,
}

# Warning buckets that must NOT, on their own, pull a review into the human
# validation queue.
#
# Deliberately a SUBSET of ``eval.quality.INFORMATIVE_WARNING_PREFIXES``, not
# an alias for it: the two questions differ. quality.py asks "is this an
# actionable parser gap?"; this module asks "should a human open this review?"
# -- and several informative notes still warrant a look. "studies-derived"
# reviews, for instance, carry no PMIDs at all, which is exactly the kind of
# thing a validator should see.
#
# "characteristics_excluded" is pure provenance: it records only that the
# excluded-study rows came from Cochrane's wide single-table shape rather than
# the vertical one, and both shapes are parsed and merged (see
# cochrane_xml._characteristics_rows). It is also the corpus's majority shape
# (289 of 531 reviews), so treating it as prioritizable buried the genuinely
# flagged reviews under reviews with nothing wrong with them.
#
# The bucket still appears in each entry's ``warning_buckets`` -- this only
# affects priority-vs-green routing, never what a reviewer gets to see.
NON_PRIORITY_WARNING_BUCKETS = frozenset({"characteristics_excluded"})


def is_priority_entry(entry: WorklistEntry) -> bool:
    """True if ``entry`` belongs in the priority set.

    Single source of truth for priority routing: :func:`build_worklist`'s
    priority/green split and :func:`audit_worklist_report`'s
    ``priority_count`` both call this and only this -- they must never grow
    their own copy of the predicate again (that duplication is exactly what
    made ``priority_count`` count non-priority ``characteristics_excluded``
    reviews as priority before this function existed).

    NOT the same test as ``entry.warning_buckets`` being non-empty: a bucket
    in :data:`NON_PRIORITY_WARNING_BUCKETS` (e.g. ``characteristics_excluded``,
    pure shape provenance) is still shown in ``warning_buckets`` but must not,
    on its own, make the review priority.
    """
    prioritizable = [b for b in entry.warning_buckets if b not in NON_PRIORITY_WARNING_BUCKETS]
    return bool(prioritizable) or entry.needs_review


def _warning_buckets(review: ReviewDocument) -> list[str]:
    """Bucket each ``parse_warnings`` entry by its ``bucket:`` prefix.

    This mirrors ``eval.quality.quality_report``'s ``w.split(":", 1)[0]``
    bucketing exactly (same source of truth, just de-duplicated per review
    and order-preserved instead of counted tier-wide).
    """
    buckets: list[str] = []
    seen: set[str] = set()
    for warning in review.parse_warnings:
        bucket = warning.split(":", 1)[0]
        if bucket not in seen:
            seen.add(bucket)
            buckets.append(bucket)
    return buckets


def _needs_review_pmcids(tier: str) -> set[str]:
    """PMCIDs with at least one gold row (any task) flagged needs_review."""
    gold_dir = tier_paths(tier)["gold"]
    pmcids: set[str] = set()
    for task, model_cls in _GOLD_MODELS.items():
        for row in read_jsonl(gold_dir / GOLD_FILES[task], model_cls):
            if row.needs_review:
                pmcids.add(row.pmcid)
    return pmcids


def _gold_presence(tier: str) -> dict[str, dict[str, bool]]:
    """pmcid -> {"task1": bool, "task2": bool, "task3": bool} gold presence."""
    gold_dir = tier_paths(tier)["gold"]
    presence: dict[str, dict[str, bool]] = {}
    for task, model_cls in _GOLD_MODELS.items():
        for row in read_jsonl(gold_dir / GOLD_FILES[task], model_cls):
            presence.setdefault(
                row.pmcid, {"task1": False, "task2": False, "task3": False}
            )
            presence[row.pmcid][task] = True
    return presence


def gold_hashes(
    tier: str, pmcids: Collection[str] | None = None
) -> dict[str, dict[str, str]]:
    """pmcid -> {task: sha256} for every gold row that currently exists.

    A task missing from a pmcid's inner dict means "no gold for that task
    right now" -- distinct from a present-but-empty-string hash, which never
    happens (record_sha256 always returns a 64-char hex digest). Reads each
    of the three gold files exactly once, tier-wide (same shape as
    :func:`_gold_presence`), rather than being called per-entry -- annotating
    a whole worklist must not linearly re-scan the gold files once per
    review.

    ``pmcids``, when given, restricts which rows get HASHED to that set --
    every row is still read (``read_jsonl`` streams the whole file
    regardless), but ``record_sha256`` (the expensive part: a task3 row can
    carry a review's full Characteristics-of-studies extraction) only runs
    for pmcids in the set. ``None`` (the default) hashes every row,
    unchanged from before this parameter existed. Both of this function's
    two callers pass a scoped set, never ``None``: :func:`annotate_reviewed`
    scopes to the pmcids that actually have a verdict file on disk, and
    ``eval.gold_review_report.gold_review_report`` scopes to the pmcids of
    the verdicts it already loaded -- see each caller's own docstring for
    why that set is sufficient for what it does with the result.

    Public (not prefixed with ``_``) because it is used across module
    boundaries by design; ``_gold_presence`` above stays private since it
    has exactly one caller, this module's own :func:`build_worklist`.
    """
    gold_dir = tier_paths(tier)["gold"]
    hashes: dict[str, dict[str, str]] = {}
    for task, model_cls in _GOLD_MODELS.items():
        for row in read_jsonl(gold_dir / GOLD_FILES[task], model_cls):
            if pmcids is not None and row.pmcid not in pmcids:
                continue
            hashes.setdefault(row.pmcid, {})[task] = record_sha256(row.model_dump(mode="json"))
    return hashes


def build_worklist(
    tier: str, sample_green: int = 0, seed: int = 0
) -> tuple[list[WorklistEntry], int]:
    """Build the worklist for ``tier``.

    Returns ``(entries, dropped_green_count)``. ``entries`` holds every
    warning/needs_review review plus a seeded random sample (size
    ``sample_green``, capped at the pool size) of the remaining green
    reviews; ``dropped_green_count`` is how many green reviews were *not*
    sampled (never silently dropped -- callers must surface this).

    Sampling is deterministic for a given ``(tier, sample_green, seed)`` and
    parsed-review set: the green pool is sorted by pmcid before
    ``random.Random(seed).sample(...)`` is applied, so re-runs (and tests)
    reproduce the exact same worklist.
    """
    reviews = load_parsed_reviews(tier)
    # Policy-excluded reviews (e.g. cc-by-nc protocols, non-review/excluded
    # article_types) are not benchmark-corpus members in this tier -- drop
    # them before priority/green routing so they can never reach a human
    # validator. Intentionally NOT folded into `dropped_green_count` below;
    # see the module docstring.
    reviews, _policy_dropped = split_by_policy(reviews, tier)
    needs_review_pmcids = _needs_review_pmcids(tier)
    presence = _gold_presence(tier)

    priority: list[WorklistEntry] = []
    green_pool: list[WorklistEntry] = []
    for review in reviews:
        buckets = _warning_buckets(review)
        needs_review = review.pmcid in needs_review_pmcids
        gold = presence.get(
            review.pmcid, {"task1": False, "task2": False, "task3": False}
        )
        entry = WorklistEntry(
            pmcid=review.pmcid,
            tier=review.tier,
            cochrane_id=review.cochrane_id,
            title=review.title,
            warning_buckets=buckets,
            needs_review=needs_review,
            source_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{review.pmcid}/",
            has_task1_gold=gold["task1"],
            has_task2_gold=gold["task2"],
            has_task3_gold=gold["task3"],
        )
        if is_priority_entry(entry):
            entry.is_priority = True
            priority.append(entry)
        else:
            green_pool.append(entry)

    # Sort explicitly for determinism -- don't rely on glob/dict iteration order.
    priority.sort(key=lambda e: e.pmcid)
    green_pool.sort(key=lambda e: e.pmcid)

    k = min(max(sample_green, 0), len(green_pool))
    sampled = random.Random(seed).sample(green_pool, k) if k else []
    for entry in sampled:
        entry.is_green_sample = True
    dropped_green_count = len(green_pool) - len(sampled)

    worklist = priority + sorted(sampled, key=lambda e: e.pmcid)
    return worklist, dropped_green_count


def annotate_reviewed(
    entries: list[WorklistEntry],
    tier: str,
    gold_hashes_by_pmcid: dict[str, dict[str, str]] | None = None,
) -> None:
    """Mutate ``entries`` in place: fill ``reviewed_tasks``, ``stale_tasks``,
    ``validation_state`` and ``reviewed`` from live state -- the review's
    ``GoldReviewVerdict`` file (if any) plus its CURRENT gold. Separate from
    :func:`build_worklist` because this is live state, not something the
    (tier, seed) inputs determine.

    ``reviewed`` is no longer "a verdict file exists" -- see
    ``WorklistEntry``'s docstring. This function is the single place that
    decides ``validation_state`` (the review app's ``post_verdict`` never
    recomputes it; it just re-fetches the worklist, which re-runs this).

    A verdict file with an empty ``verdicts`` list (nobody has actually
    judged anything in it -- see :func:`~cochrane_bench.review_app.app`'s
    ``post_verdict`` guard against ever writing one) is treated exactly like
    "no verdict file at all": ``verdict_state`` would otherwise return
    ``"complete"`` for empty ``required_tasks``/``judged_tasks`` (its own
    docstring says so), which would read as a fully validated review with
    zero human judgement in it. A verdict file that exists but FAILS TO
    PARSE gets the same "unreviewed" treatment, not a propagated exception
    -- see the ``try``/``except`` around ``load_verdict`` below for why
    that's safe to swallow here (short version: ``eval.gold_review_report``
    surfaces the same broken file in ``skipped_verdict_files`` separately,
    so nothing is silently lost tier-wide, and a single corrupt file must
    not take down ``GET /api/worklist`` or a whole ``gold-review-report``
    run for every OTHER review).

    ``gold_hashes_by_pmcid``, when given, is used AS-IS instead of computing
    it here -- ``eval.gold_review_report.gold_review_report`` already
    computes the tier-wide hash dict for its own population and passes that
    same dict through so the SAME tier's gold is never hashed twice within
    one report run (previously: once here, once in that module, every
    invocation). ``None`` (the default, and every other caller's usage,
    including the review app) computes it here instead, scoped to only the
    pmcids that actually have a verdict file on disk (see below).

    :func:`~cochrane_bench.eval.gold_review.load_verdict` is still called
    once per entry -- verdict files are one-per-review, so there is no
    tier-wide batch read the way gold rows have.
    """
    if gold_hashes_by_pmcid is None:
        # Scope the hash computation to only the pmcids that actually HAVE a
        # verdict file: every entry with no verdict file hits the early
        # "unreviewed" branch below and never looks at a hash at all, so
        # computing one for it is pure waste. Measured on the real corpus:
        # cc-by-nc has verdict files for 0 of 463 reviews (cc-by has 3 of
        # 68), so hashing every pmcid's gold (task3 rows especially --
        # sha256 over a full Characteristics-of-studies extraction) was
        # >99% wasted work on that tier before this scoping existed.
        gold_review_dir = tier_paths(tier)["gold_review"]
        reviewed_pmcids = (
            {p.stem for p in gold_review_dir.glob("*.json")}
            if gold_review_dir.exists()
            else set()
        )
        gold_hashes_by_pmcid = gold_hashes(tier, reviewed_pmcids)

    for entry in entries:
        try:
            verdict = load_verdict(tier, entry.pmcid)
        except Exception:
            # A verdict file that exists but fails to parse (truncated
            # write -- save_verdict's write_text is non-atomic; a stray
            # backup/editor file; a future schema change) must not crash
            # this worklist annotation. The parse failure ITSELF is not
            # silently lost: eval.gold_review_report._load_all_verdicts
            # reads the same directory and surfaces exactly this file in
            # `skipped_verdict_files`, so a reader who needs to know a file
            # is broken can still find out -- this function just isn't the
            # place that reports it. Treating it as "unreviewed" (same as
            # verdict is None below) is the least-damaging read: a
            # worklist entry with no trustworthy verdict at all should not
            # be trusted as reviewed just because a filename exists,
            # and a single corrupt file must not take down the ENTIRE
            # /api/worklist response or gold-review-report run for every
            # OTHER review.
            verdict = None
        if verdict is None or not verdict.verdicts:
            entry.reviewed_tasks = []
            entry.stale_tasks = {}
            entry.validation_state = "unreviewed"
            entry.reviewed = False
            continue

        current_hashes = gold_hashes_by_pmcid.get(entry.pmcid, {})
        # Derived from `current_hashes`'s own key set, not
        # `entry.has_taskN_gold` (a separate read of the same three gold
        # files, via `_gold_presence`) -- one source for "does this task
        # have gold right now" rather than two reads that happen to agree
        # only because both run inside this same call. Computed AFTER the
        # early-return above so an unreviewed entry never pays for it.
        required_tasks = [task for task in ("task1", "task2", "task3") if task in current_hashes]

        by_task = {v.task: v for v in verdict.verdicts}
        # Single source of truth for per-task staleness -- see
        # eval.gold_review.classify_verdict_tasks's docstring; this function
        # must never grow its own second copy of that classification.
        stale_tasks = classify_verdict_tasks(verdict, current_hashes)

        entry.reviewed_tasks = sorted(by_task)
        entry.stale_tasks = stale_tasks
        # Single source of truth for the stale/partial/complete priority
        # order too -- see eval.gold_review.verdict_state's docstring. The
        # "unreviewed" branch above (verdict is None or empty) stays here:
        # it's a fact about a MISSING/empty verdict file, which
        # verdict_state never sees.
        entry.validation_state = verdict_state(stale_tasks, by_task, required_tasks)
        entry.reviewed = entry.validation_state == "complete"


def count_validation_states(entries: list[WorklistEntry]) -> dict[str, int]:
    """``{"unreviewed": n, "partial": n, "stale": n, "complete": n}`` across
    ``entries`` -- the single source of truth for this four-bucket
    breakdown, shared by :func:`audit_worklist_report` (below) and
    ``eval.gold_review_report``'s ``_worklist_progress`` (both walk a
    ``WorklistEntry`` list produced the same way, via :func:`build_worklist`
    + :func:`annotate_reviewed`). Mirrors :func:`is_priority_entry`'s own
    docstring: growing a second copy of this loop is exactly the kind of
    duplication that let ``priority_count`` drift wrong before that function
    existed.
    """
    state_counts = {"unreviewed": 0, "partial": 0, "stale": 0, "complete": 0}
    for entry in entries:
        state_counts[entry.validation_state] += 1
    return state_counts


def audit_worklist_report(tier: str, sample_green: int = 0, seed: int = 0) -> dict:
    """CLI-facing wrapper around :func:`build_worklist`: adds the
    reviewed/stale/validation-state annotation and summary counts, and
    returns a plain JSON-able dict.

    ``reviewed_count`` counts ``entry.reviewed`` -- the boolean
    :func:`annotate_reviewed` sets from ``validation_state == "complete"``
    (see ``WorklistEntry.reviewed``'s docstring, which names that predicate
    as reviewed's one definition). ``state_counts``
    (:func:`count_validation_states`) breaks the same entries down into all
    four ``validation_state`` buckets; ``sum(state_counts.values()) ==
    total_count`` always holds because every entry has exactly one
    ``validation_state`` (see ``eval.gold_review.verdict_state``'s docstring
    for the stale/partial/complete priority order, and
    :func:`annotate_reviewed` for where ``"unreviewed"`` itself gets
    decided).
    """
    entries, dropped_green_count = build_worklist(tier, sample_green, seed)
    annotate_reviewed(entries, tier)
    return {
        "tier": tier,
        "seed": seed,
        "sample_green_requested": sample_green,
        "total_count": len(entries),
        "priority_count": sum(1 for e in entries if is_priority_entry(e)),
        "green_sample_count": sum(1 for e in entries if e.is_green_sample),
        "dropped_green_count": dropped_green_count,
        "reviewed_count": sum(1 for e in entries if e.reviewed),
        "state_counts": count_validation_states(entries),
        "entries": [e.model_dump() for e in entries],
    }
