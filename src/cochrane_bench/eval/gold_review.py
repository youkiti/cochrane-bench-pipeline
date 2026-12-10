"""Verdict persistence for the Task B human gold-validation app.

One file per review under ``data/processed/{tier}/gold_review/{pmcid}.json``.
Saves flush to disk immediately (the project's incremental-persistence rule):
there is no in-memory accumulation of verdicts anywhere -- every
:func:`save_verdict` call is a complete, independent write.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable
from pathlib import Path

from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import GoldReviewVerdict, TaskVerdict


def verdict_path(tier: str, pmcid: str) -> Path:
    """The single file a review's verdict lives at. Routed through
    ``tier_paths`` like every other data path so cc-by / cc-by-nc never mix."""
    return tier_paths(tier)["gold_review"] / f"{pmcid}.json"


def save_verdict(
    verdict: GoldReviewVerdict, *, reviewed_at: str | None = None
) -> GoldReviewVerdict:
    """Persist one review's verdict, unconditionally REPLACING the file for
    the same PMCID with exactly the model it is given (plus the
    ``reviewed_at`` re-stamp below) -- this function does no merging of its
    own. A caller that wants to preserve untouched tasks from whatever is
    already on disk (review_app/app.py's ``post_verdict``, the review app's
    only production caller) is responsible for building that merged model
    itself FIRST -- via :func:`merge_verdict` -- and handing the result
    here; ``save_verdict`` has no way to see, and does not need to see,
    what was on disk before this call. This file is also not an
    append-only log: only the state of the model just written survives,
    never a history of prior saves (a task carried over unchanged by
    ``merge_verdict`` keeps ITS OWN prior ``reviewer``/``reviewed_at`` --
    see that function's docstring -- but a task this call actually
    overwrites leaves no trace of what it looked like before).

    ``reviewed_at`` is always re-stamped with the current UTC time unless an
    explicit value is supplied -- review_app/app.py's ``post_verdict``
    generates one timestamp per POST and passes it explicitly here (the same
    value it also passes to :func:`merge_verdict`, so the file-level and
    per-task ``reviewed_at`` values agree about when the save happened);
    tests are the other caller that pin an explicit value. Returns the
    stamped model that was actually written.
    """
    stamped = verdict.model_copy(
        update={
            "reviewed_at": reviewed_at
            if reviewed_at is not None
            else _dt.datetime.now(_dt.timezone.utc).isoformat()
        }
    )
    path = verdict_path(stamped.tier, stamped.pmcid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stamped.model_dump_json(indent=2), encoding="utf-8")
    return stamped


def load_verdict(tier: str, pmcid: str) -> GoldReviewVerdict | None:
    """Round-trip the verdict previously written by :func:`save_verdict`, or
    ``None`` if this review hasn't been judged yet."""
    path = verdict_path(tier, pmcid)
    if not path.exists():
        return None
    return GoldReviewVerdict.model_validate_json(path.read_text(encoding="utf-8"))


def merge_verdict(
    existing: GoldReviewVerdict | None,
    posted: GoldReviewVerdict,
    gold_hashes: dict[str, str],
    *,
    reviewed_at: str,
) -> GoldReviewVerdict:
    """Merge a freshly-POSTed verdict onto whatever verdict file already
    exists on disk for the same review, so that saving one task's judgement
    can never silently stamp "verified against the current gold" onto a
    DIFFERENT task the human never looked at this session.

    The client only sends the task(s) it actually judged this save (see
    review_app/static/app.js's ``state.judgedNow`` / ``saveVerdicts``) --
    ``state.verdicts`` is restored wholesale from the existing verdict file
    on load for display, so posting it back in full would re-stamp every
    task's provenance as "current" even for tasks nobody re-examined,
    destroying the very staleness signal this feature exists to preserve.

    Verifying that each posted task's declared ``gold_hash`` actually
    matches the current on-disk gold is the CALLER's job (review_app/
    app.py's ``post_verdict``, which rejects the whole save with 409 before
    this function is ever invoked if any task's declaration disagrees) --
    this function trusts that check already passed and just performs the
    merge; it does not itself validate ``gold_hashes`` against anything.

    Rules:
    - Every task present in ``posted.verdicts`` (i.e. judged THIS save) is
      kept with ``gold_hash`` OVERWRITTEN to ``gold_hashes.get(task, "")``
      (the server-confirmed current hash -- see above), ``reviewer``
      OVERWRITTEN to ``posted.reviewer`` (who is judging right now), and
      ``reviewed_at`` OVERWRITTEN to this function's ``reviewed_at``
      argument (this save's timestamp) -- see ``TaskVerdict.reviewer``/
      ``TaskVerdict.reviewed_at``'s docstrings.
    - Every task present ONLY in ``existing.verdicts`` (not re-judged this
      save) is carried over completely UNCHANGED -- ``gold_hash``,
      ``reviewer`` and ``reviewed_at`` all included -- its provenance (fresh
      or stale) must not be silently reset by an unrelated save.
    - A task present in ``posted.verdicts`` also has
      ``carried_forward_from_gold_hash``/``carried_forward_at`` RESET to
      ``""`` -- those two fields mean "this ``gold_hash`` was advanced by
      ``eval.carry_forward_verdicts`` without a human looking at the gold",
      and this save IS a human looking at the gold (the same
      ``gold_hashes``-confirmed-current value the client had on screen), so
      that provenance is no longer true and must not linger as a false
      claim about a judgement a human just made. A task carried over
      unchanged from ``existing`` (the branch above) keeps whatever value
      it already had -- unlike ``gold_hash``/``reviewer``/``reviewed_at``,
      this reset only ever applies to a task actually re-judged this save.
    - The FILE-LEVEL ``reviewer``/``overall_note`` are taken from
      ``posted`` -- whatever is showing in those fields right now is
      authoritative. The file-level ``reviewer`` means "whoever saved this
      file most recently" (see ``GoldReviewVerdict.reviewer``'s docstring),
      a different value from any individual task's own ``reviewer``.
    - The returned ``verdicts`` list is sorted by task name so the on-disk
      file has a deterministic, diffable order regardless of save order.

    ``reviewed_at`` is a required keyword-only argument rather than read off
    ``posted`` or generated here, so this stays a pure function of its
    inputs (no wall-clock read): the caller (``post_verdict``) generates ONE
    timestamp per POST and passes that same value into both this function
    and :func:`save_verdict`, so a task's per-task ``reviewed_at`` and the
    file-level ``reviewed_at`` always agree about when a given save
    happened.

    Pure function (no I/O, no wall-clock read) so it's cheap to unit-test in
    isolation; :func:`save_verdict` is the one that (re-)stamps the
    file-level ``reviewed_at`` and writes to disk, and callers
    (review_app/app.py's ``post_verdict``) are expected to call this first
    and pass the result to that.
    """
    existing_by_task: dict[str, TaskVerdict] = (
        {v.task: v for v in existing.verdicts} if existing is not None else {}
    )
    posted_by_task: dict[str, TaskVerdict] = {v.task: v for v in posted.verdicts}

    merged_by_task: dict[str, TaskVerdict] = dict(existing_by_task)
    for task, verdict in posted_by_task.items():
        merged_by_task[task] = verdict.model_copy(
            update={
                "gold_hash": gold_hashes.get(task, ""),
                "reviewer": posted.reviewer,
                "reviewed_at": reviewed_at,
                "carried_forward_from_gold_hash": "",
                "carried_forward_at": "",
            }
        )

    return GoldReviewVerdict(
        pmcid=posted.pmcid,
        tier=posted.tier,
        reviewer=posted.reviewer,
        verdicts=[merged_by_task[task] for task in sorted(merged_by_task)],
        overall_note=posted.overall_note,
        reviewed_at=posted.reviewed_at,
    )


def classify_verdict_tasks(
    verdict: GoldReviewVerdict, current_hashes: dict[str, str]
) -> dict[str, str]:
    """For every task judged in ``verdict``, decide whether that judgement is
    STALE against ``current_hashes`` (task -> sha256 of that task's CURRENT
    gold row; a task with no entry in this dict has no gold at all right
    now). Returns ``{task: reason}`` for stale tasks only -- a task whose
    judgement is still fresh is simply absent from the returned dict.

    Three reasons, each a positive determination (never inferred from the
    others -- see ``TaskVerdict.gold_hash``'s docstring):
    - ``"orphaned"``: a verdict exists for this task but this task has no
      gold at all right now -- the judged-against gold is gone.
    - ``"no_provenance"``: gold exists now, but this verdict's ``gold_hash``
      is empty -- it predates the ``gold_hash`` field (or was otherwise
      constructed without it). Treated as untrustworthy, never as "assumed
      fresh": an unknown provenance must never be silently read as verified
      against the current gold.
    - ``"gold_changed"``: this verdict's ``gold_hash`` no longer matches the
      current gold row's hash (the gold was rebuilt/edited since it was
      judged).

    Pure function (no I/O) -- this is the SINGLE source of truth for
    "is this task's verdict stale", shared by
    ``eval.audit_worklist.annotate_reviewed`` and ``eval.gold_review_report``
    (issue #13's aggregate agreement-rate report, which needs the identical
    per-task classification to split its ``all`` vs. ``fresh`` populations).
    Neither caller may grow its own copy of this logic. See
    :func:`verdict_state` (below, in this same module) for the second half
    of the same "don't duplicate the state machine" rule: this function only
    classifies individual TASKS, not a whole review's ``validation_state``.
    """
    stale_tasks: dict[str, str] = {}
    for task_verdict in verdict.verdicts:
        task = task_verdict.task
        current_hash = current_hashes.get(task)
        if current_hash is None:
            stale_tasks[task] = "orphaned"
        elif not task_verdict.gold_hash:
            stale_tasks[task] = "no_provenance"
        elif task_verdict.gold_hash != current_hash:
            stale_tasks[task] = "gold_changed"
    return stale_tasks


def verdict_state(
    stale_tasks: dict[str, str],
    judged_tasks: Iterable[str],
    required_tasks: Iterable[str],
) -> str:
    """Decide ONE review's validation state from three already-computed
    facts: ``stale_tasks`` (this review's :func:`classify_verdict_tasks`
    output), ``judged_tasks`` (task names this review's ``GoldReviewVerdict``
    has an entry for -- any ``Iterable[str]``/``set[str]``), and
    ``required_tasks`` (task names that currently have gold at all, i.e.
    what "every task judged" means for THIS review right now).

    Returns exactly one of ``"stale"`` / ``"partial"`` / ``"complete"``, in
    that priority order: any stale task wins over an unjudged-but-required
    task, which in turn wins over "every required task judged with current
    gold".

    Deliberately does NOT return ``"unreviewed"`` -- that state means "no
    ``GoldReviewVerdict`` file exists for this review at all", which is a
    fact about a review having no verdict, not about any task WITHIN a
    verdict. Callers decide that case themselves, before ever calling this
    function (see ``eval.audit_worklist.annotate_reviewed``'s early-return
    on ``verdict is None`` -- ``eval.gold_review_report`` never needs that
    branch at all, since its population is verdict files that exist by
    construction).

    Pure function (no I/O) -- the SINGLE source of truth for this priority
    order, shared by ``eval.audit_worklist.annotate_reviewed`` (per-entry
    ``validation_state``, across the WORKLIST population) and
    ``eval.gold_review_report`` (per-verdict-file ``review_state``, across
    the verdict-file population -- see that module's docstring for why the
    two populations differ). Before this function existed the two modules
    each carried their own copy of this if/elif/else, which is exactly the
    kind of duplication issue #13's own "the progress numbers can't be
    trusted" complaint is about: fix one copy and the two reports silently
    disagree. Neither caller may grow a third copy.
    """
    judged = set(judged_tasks)
    if stale_tasks:
        return "stale"
    if any(task not in judged for task in required_tasks):
        return "partial"
    return "complete"
