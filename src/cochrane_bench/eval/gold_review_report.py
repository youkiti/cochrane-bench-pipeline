"""Issue #13's gold-review agreement-rate report (review completeness &
provenance follow-on work).

**Population: every ``GoldReviewVerdict`` file currently on disk**, under
``data/processed/{tier}/gold_review/*.json`` -- NOT the review app's
worklist. A verdict can exist for a review the CURRENT worklist never
surfaces at all (a green review that fell outside this run's
``--sample-green`` random sample -- e.g. the real cc-by corpus has a verdict
for PMC10164701, which ``build_worklist(..., seed=0, sample_green=10)``
never samples). Anchoring this report on the worklist would silently drop
that human judgement from every count. So this module reads the
``gold_review`` directory directly; the worklist's own progress (how much of
the CURRENT priority set + green sample is complete) is a separate,
non-overlapping concern reported under ``worklist_progress`` -- the two
populations are never merged into one count.

Freshness reuses :func:`eval.gold_review.classify_verdict_tasks` -- the same
pure function :func:`eval.audit_worklist.annotate_reviewed` calls -- so
"is this task's verdict stale against the CURRENT gold" has exactly one
implementation in the codebase, not a third copy grown here. The review-level
``stale``/``partial``/``complete`` state built on top of that also reuses a
single shared function, :func:`eval.gold_review.verdict_state`, for the same
reason: two independently-maintained copies of that priority order is
exactly how this report's own numbers could end up disagreeing with
``audit_worklist_report``'s.

``agreement_rate`` means "the share of judged tasks where the human accepted
the machine-generated gold as-is (``status == 'ok'``)". This is a
SINGLE-REVIEWER local tool (see ``eval.gold_review.save_verdict``'s
docstring -- there has never been a second reviewer anywhere in this
pipeline), so this number is NEVER inter-rater agreement / Cohen's kappa --
it is a plain human-accepted-machine-output acceptance rate. ``unsure`` is
deliberately not treated as agreement (it isn't one), but it still counts
toward ``agreement_rate``'s denominator (a judgement was made, just not a
confident one); ``agreement_rate_excluding_unsure`` drops ``unsure`` rows
from BOTH numerator and denominator entirely, for a reader who wants the
rate among only the confident judgements.

Any rate whose denominator is 0 is reported as ``None``, never ``0.0`` --
"zero judgements" and "zero agreement" are different facts and must not be
conflated.

This module never writes to disk on its own; see ``cli/main.py``'s
``gold-review-report`` command for the ``--out``-gated write.
"""

from __future__ import annotations

from cochrane_bench.eval.audit_worklist import (
    annotate_reviewed,
    build_worklist,
    count_validation_states,
    gold_hashes,
    is_priority_entry,
)
from cochrane_bench.eval.gold_review import classify_verdict_tasks, verdict_state
from cochrane_bench.paths import resolve_tiers, tier_paths
from cochrane_bench.schemas import GoldReviewVerdict

_TASKS = ("task1", "task2", "task3")


def _load_all_verdicts(tier: str) -> tuple[list[GoldReviewVerdict], list[dict]]:
    """Every verdict file currently on disk for ``tier`` that is BOTH
    readable AND carries at least one task verdict, sorted by pmcid for
    deterministic output. THIS -- not the worklist -- is the report's
    population; see the module docstring.

    A file that fails to parse (``save_verdict``'s ``write_text`` is
    non-atomic, so a crash mid-write can leave a truncated file; a future
    schema change; a stray backup/editor file dropped in the directory) or
    that parses cleanly but carries an empty ``verdicts`` list (nobody has
    actually judged anything in it -- see review_app/app.py's
    ``post_verdict`` guard against ever writing one) is EXCLUDED from the
    returned population rather than either crashing the whole report or
    silently being counted as a real judged review. Before this existed, one
    unreadable file anywhere under the directory took down the ENTIRE
    report -- including the OTHER tier, since ``--tier all`` builds cc-by
    first and a crash there means cc-by-nc's numbers, healthy or not, never
    get produced either.

    Returns ``(verdicts, skipped)`` where ``skipped`` is
    ``[{"file": <filename>, "reason": <"unreadable: ..." | "empty">}]`` --
    surfaced verbatim as ``gold_review_report``'s ``skipped_verdict_files``.
    """
    gold_review_dir = tier_paths(tier)["gold_review"]
    if not gold_review_dir.exists():
        return [], []
    verdicts: list[GoldReviewVerdict] = []
    skipped: list[dict] = []
    for path in sorted(gold_review_dir.glob("*.json")):
        try:
            verdict = GoldReviewVerdict.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:
            skipped.append({"file": path.name, "reason": f"unreadable: {exc}"})
            continue
        if not verdict.verdicts:
            skipped.append({"file": path.name, "reason": "empty"})
            continue
        verdicts.append(verdict)
    return verdicts, skipped


def _rate(numerator: int, denominator: int) -> float | None:
    """None (never 0.0) when ``denominator`` is 0 -- see module docstring."""
    return numerator / denominator if denominator else None


def _empty_task_counts() -> dict:
    return {"judged": 0, "ok": 0, "needs_fix": 0, "unsure": 0}


def _accumulate(counts: dict, status: str) -> None:
    counts["judged"] += 1
    counts[status] += 1


def _counts_with_rates(counts: dict) -> dict:
    """Attach the two derived rates to a raw judged/ok/needs_fix/unsure
    dict, without mutating the input (callers keep accumulating into the
    plain counts dict across the whole report)."""
    return {
        **counts,
        "agreement_rate": _rate(counts["ok"], counts["judged"]),
        "agreement_rate_excluding_unsure": _rate(counts["ok"], counts["ok"] + counts["needs_fix"]),
    }


def _worklist_progress(
    tier: str,
    sample_green: int,
    seed: int,
    gold_hashes_by_pmcid: dict[str, dict[str, str]],
) -> dict:
    """The CURRENT worklist's own completeness -- a separate, non-overlapping
    concern from this report's verdict-file population (see module
    docstring). Deliberately does not reuse
    ``audit_worklist.audit_worklist_report`` wholesale: that function also
    dumps every entry's full ``model_dump()``, which this report has no use
    for and which is expensive to build tier-wide for no reason.

    ``gold_hashes_by_pmcid`` is the caller's (:func:`gold_review_report`)
    already-computed tier-wide hash dict, passed straight through to
    :func:`~cochrane_bench.eval.audit_worklist.annotate_reviewed` so this
    call doesn't hash the SAME tier's gold a second time within one report
    run -- see that function's own docstring.
    """
    entries, _dropped_green_count = build_worklist(tier, sample_green, seed)
    annotate_reviewed(entries, tier, gold_hashes_by_pmcid)
    return {
        "total_count": len(entries),
        "priority_count": sum(1 for e in entries if is_priority_entry(e)),
        "green_sample_count": sum(1 for e in entries if e.is_green_sample),
        "state_counts": count_validation_states(entries),
    }


def gold_review_report(tier: str, sample_green: int = 10, seed: int = 0) -> dict:
    """Build the issue #13 agreement-rate report for one tier. Offline --
    reads whatever gold/gold_review files are already on disk; run
    ``build-gold`` first for the gold hashes to reflect the current build.

    Returns a dict:

    - ``verdict_count`` -- number of ``gold_review/*.json`` files that are
      BOTH readable AND carry at least one task verdict (the report's whole
      population -- see :func:`_load_all_verdicts`). NOT a raw count of
      every ``*.json`` file in the directory: a file excluded for either
      reason is reported instead in ``skipped_verdict_files`` (below), never
      silently folded into this count. ``sum(state_counts.values()) ==
      verdict_count`` always holds, over this same population.
    - ``state_counts`` -- verdict-carrying reviews classified into
      ``stale`` / ``partial`` / ``complete`` by
      ``eval.gold_review.verdict_state`` (stale wins over partial) -- the
      SAME function ``eval.audit_worklist.annotate_reviewed`` calls for its
      own ``validation_state``, so the two reports' priority order can never
      drift apart. There is deliberately no ``unreviewed`` key: a review
      with no verdict file at all isn't part of this population in the
      first place, so "unreviewed" can never occur here (contrast with
      ``audit_worklist_report``'s ``state_counts``, which walks the
      worklist and so DOES need that bucket).
    - ``by_task`` / ``overall`` -- each has an ``"all"`` and a ``"fresh"``
      sub-dict (fresh = judged tasks whose verdict is NOT in
      ``classify_verdict_tasks``'s stale-reasons output for that review).
      ``by_task`` breaks this down per task1/task2/task3; ``overall`` sums
      across all three. Each leaf is
      ``{judged, ok, needs_fix, unsure, agreement_rate,
      agreement_rate_excluding_unsure}`` -- see the module docstring for
      what ``agreement_rate`` means (and does NOT mean).
    - ``by_reviewer`` -- reviewer name -> the same
      ``{judged, ok, needs_fix, unsure, agreement_rate, ...}`` breakdown,
      aggregated across all three tasks and the "all" (not fresh-only)
      population -- one number per reviewer is what a validator actually
      wants to see, not a further all/fresh split. Keyed by EACH TASK
      VERDICT's own ``reviewer`` (falling back to the enclosing file's
      ``GoldReviewVerdict.reviewer`` when a task verdict's own field is ""
      -- see ``TaskVerdict.reviewer``'s docstring for that fallback), never
      by the file-level ``reviewer`` alone: a file's tasks can have been
      judged by DIFFERENT people across different saves (alice judges task1
      today, bob judges task2 tomorrow), and the file-level ``reviewer`` only
      ever reflects whoever saved most recently -- attributing every task in
      such a file to that one name would silently merge alice's judgements
      into bob's row and drop alice from this breakdown entirely. A verdict
      with no recoverable reviewer name at all (both the task's own and the
      file's own are ``""``) is folded into the ``""`` key rather than
      dropped, so a reader can see it as exactly what it is: a legacy row
      with no provenance of who judged it, not a row that silently vanished
      from the count.
    - ``stale_reviews`` -- ``[{"pmcid": ..., "stale_tasks": {...}}]`` for
      every review with >=1 stale task, sorted by pmcid -- the concrete
      re-verification worklist this report exists to produce.
    - ``worklist_progress`` -- the CURRENT worklist's (``sample_green``/
      ``seed``-determined) own ``total_count`` / ``priority_count`` /
      ``green_sample_count`` / ``state_counts``. A DIFFERENT population from
      everything above (see module docstring) -- never combine the two.
    - ``skipped_verdict_files`` -- ``[{"file": ..., "reason": ...}]`` for
      every ``gold_review/*.json`` file that exists but was excluded from
      this report's population, either because it failed to parse
      (``"unreadable: ..."``) or because it parsed but carried an empty
      ``verdicts`` list (``"empty"``) -- see :func:`_load_all_verdicts`'s
      docstring. A single bad file no longer takes down the whole report;
      this list is how a reader finds out it happened.
    """
    all_verdicts, skipped_verdict_files = _load_all_verdicts(tier)
    # Scoped to `all_verdicts`'s own pmcids -- NOT the whole tier -- and
    # computed ONCE, reused below by `_worklist_progress` too (passed
    # through as `gold_hashes_by_pmcid`) so this tier's gold is never hashed
    # twice (once here, once inside `_worklist_progress` ->
    # `annotate_reviewed`) AND never hashed for a pmcid nothing below
    # actually needs. `all_verdicts`'s pmcid set is sufficient for BOTH
    # readers:
    #   - the loop right below only ever looks up
    #     `current_hashes_by_pmcid.get(verdict.pmcid, {})` for `verdict in
    #     all_verdicts` -- no other pmcid is ever queried.
    #   - `_worklist_progress` -> `annotate_reviewed` looks up a hash ONLY
    #     for an entry whose OWN `load_verdict` call just returned a
    #     verdict with a non-empty `verdicts` list (every other entry hits
    #     an early "unreviewed" return before ever touching the hash dict
    #     -- see that function's docstring) -- and a healthy, non-empty
    #     verdict file for pmcid P is exactly the condition that puts P
    #     into `all_verdicts` in the first place (`_load_all_verdicts`
    #     applies the identical readable-and-non-empty test). So every
    #     pmcid `annotate_reviewed` can possibly look up here is already in
    #     this set.
    # This invariant is worth keeping explicit: if it ever breaks (e.g. a
    # future change makes `annotate_reviewed` look up a hash for some OTHER
    # pmcid), that lookup silently gets `{}` back -- every task on that
    # entry reads as "orphaned" instead of raising, which is exactly the
    # kind of quiet wrong-answer this comment exists to prevent by keeping
    # the dependency visible.
    current_hashes_by_pmcid = gold_hashes(tier, {v.pmcid for v in all_verdicts})

    state_counts = {"stale": 0, "partial": 0, "complete": 0}
    by_task_all = {t: _empty_task_counts() for t in _TASKS}
    by_task_fresh = {t: _empty_task_counts() for t in _TASKS}
    overall_all = _empty_task_counts()
    overall_fresh = _empty_task_counts()
    by_reviewer_counts: dict[str, dict] = {}
    stale_reviews: list[dict] = []

    for verdict in all_verdicts:
        current_hashes = current_hashes_by_pmcid.get(verdict.pmcid, {})
        stale_tasks = classify_verdict_tasks(verdict, current_hashes)
        judged_tasks = {v.task for v in verdict.verdicts}
        required_tasks = [t for t in _TASKS if t in current_hashes]

        # Single source of truth for the stale/partial/complete priority
        # order -- see eval.gold_review.verdict_state's docstring. This
        # population never needs "unreviewed" (a verdict file exists AND
        # carries >=1 task verdict by construction for every row in
        # `all_verdicts` -- see `_load_all_verdicts`), so verdict_state's
        # three-state return covers every case here.
        review_state = verdict_state(stale_tasks, judged_tasks, required_tasks)
        state_counts[review_state] += 1
        if stale_tasks:
            stale_reviews.append({"pmcid": verdict.pmcid, "stale_tasks": dict(stale_tasks)})

        for task_verdict in verdict.verdicts:
            task = task_verdict.task
            # Per-TASK attribution, not per-file: `setdefault` is called
            # once per task verdict (keyed by that task's own `reviewer`,
            # falling back to the file-level one), not once per file keyed
            # by the file's `reviewer` -- see `by_reviewer`'s own docstring
            # above for why a file-level key would misattribute a
            # multi-reviewer file's tasks.
            reviewer_counts = by_reviewer_counts.setdefault(
                task_verdict.reviewer or verdict.reviewer, _empty_task_counts()
            )
            _accumulate(by_task_all[task], task_verdict.status)
            _accumulate(overall_all, task_verdict.status)
            _accumulate(reviewer_counts, task_verdict.status)
            if task not in stale_tasks:
                _accumulate(by_task_fresh[task], task_verdict.status)
                _accumulate(overall_fresh, task_verdict.status)

    stale_reviews.sort(key=lambda r: r["pmcid"])

    return {
        "tier": tier,
        "verdict_count": len(all_verdicts),
        "state_counts": state_counts,
        "by_task": {
            "all": {t: _counts_with_rates(c) for t, c in by_task_all.items()},
            "fresh": {t: _counts_with_rates(c) for t, c in by_task_fresh.items()},
        },
        "overall": {
            "all": _counts_with_rates(overall_all),
            "fresh": _counts_with_rates(overall_fresh),
        },
        "by_reviewer": {
            name: _counts_with_rates(counts) for name, counts in sorted(by_reviewer_counts.items())
        },
        "stale_reviews": stale_reviews,
        "worklist_progress": _worklist_progress(tier, sample_green, seed, current_hashes_by_pmcid),
        "skipped_verdict_files": skipped_verdict_files,
    }


def build_gold_review_reports(
    tier: str, sample_green: int = 10, seed: int = 0
) -> dict[str, dict]:
    """``tier`` -> report, for every tier ``tier`` expands to via
    :func:`paths.resolve_tiers` (``"all"`` -> both). Pure computation over
    already-built files -- writing this to disk, if the caller wants that
    at all, is the CLI's job via ``--out`` (see ``cli/main.py``'s
    ``gold-review-report`` command); this function never writes anything
    itself, and in particular never writes under ``reports/`` by default the
    way ``report``/``pmid-resolution-report`` do. ``reports/cc-by/*.json`` is
    git-tracked, so a default write here would dirty a tracked file every
    time a single human verdict gets saved -- one more reason this report is
    opt-in-write only.
    """
    return {t: gold_review_report(t, sample_green, seed) for t in resolve_tiers(tier)}
