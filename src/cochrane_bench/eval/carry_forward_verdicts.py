"""Carry a stale gold-review verdict's ``TaskVerdict.gold_hash`` forward
across a WHITESPACE-ONLY gold change, so a human never has to re-judge a
task whose gold text did not actually change.

Background: a ``TaskVerdict`` records its ``gold_hash`` -- the sha256 of the
gold row the human had on screen when they judged it (see that field's
docstring in schemas.py). Rebuilding gold (a parser fix, a corpus policy
change, ...) changes that hash for every affected review, and the verdict
then reads as STALE (``eval.gold_review.classify_verdict_tasks`` reason
``"gold_changed"``) even when nothing a human would need to re-read has
changed. The 2026-09-17 ``<break/>`` fix (PR #73) is the motivating case:
it inserted a space at every JATS ``<break/>`` boundary that previously
glued two words together (``"randomisedParticipants"`` ->
``"randomised Participants"``), so the gold TEXT is different byte-for-byte
but carries the exact same information -- re-reading Task 3's large
Characteristics-of-studies tables for such a review gets a human nothing
they didn't already verify.

This module is an EXCEPTION to normal review discipline: it lets a
verdict's ``gold_hash`` advance to the current value WITHOUT a human
re-looking at the gold. That is only acceptable when two conditions hold at
once, both checked here, never assumed:

1. The OLD gold row the verdict was actually judged against can be located
   by hash -- i.e. some caller-supplied "old gold" snapshot directory still
   contains a row whose sha256 equals the verdict's recorded ``gold_hash``.
   Without this, there is nothing to compare the current row against, and
   the verdict must stay stale (see ``"not_reproduced"`` below).
2. That old row and the CURRENT gold row are identical once every
   whitespace character is stripped from both (:func:`strip_whitespace`).
   A single differing character anywhere outside whitespace means real
   content changed, and the verdict must stay stale for a human to re-judge
   (``"content_changed"`` below).

Only when BOTH hold does :func:`apply_tier` touch the verdict file at all,
and even then it only ever updates ``TaskVerdict.gold_hash``,
``carried_forward_from_gold_hash`` and ``carried_forward_at`` -- never
``status``/``note``/``reviewer``/``reviewed_at``, which stay exactly what
the human recorded (see ``TaskVerdict``'s own docstring for those two new
fields). Every other verdict state this module can observe (fresh,
no-provenance, orphaned, content-changed, not-reproduced, an unreadable
verdict file) is left byte-for-byte untouched on disk.

"Old gold directories" are built by the caller BEFORE calling this module
-- typically by checking out the commit the verdict was judged under (or
close to it) and running ``reparse-all`` then ``build-gold`` into a scratch
``COCHRANE_BENCH_DATA_ROOT``, so its ``data/processed/{tier}/gold/`` holds
the three ``task*.jsonl`` files as they looked at that point in time.
Several such directories may be supplied (one per candidate "as of" point);
they are searched in the order given, and the first directory that contains
a row hashing to a given verdict's recorded ``gold_hash`` wins.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from cochrane_bench.eval.audit_worklist import gold_hashes
from cochrane_bench.eval.gold_review import load_verdict, save_verdict
from cochrane_bench.hashing import record_sha256
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import GoldReviewVerdict
from cochrane_bench.tasks.build_gold import GOLD_FILES

# The three model-facing tasks a TaskVerdict can name (schemas.TaskVerdict's
# own `task: Literal["task1", "task2", "task3"]`). Deliberately NOT
# "task2_fulltext" -- that GOLD_FILES entry scores a different (screening)
# shape and no TaskVerdict ever names it.
_TASKS = ("task1", "task2", "task3")

# Every state plan_tier's classification can produce, in a fixed display
# order -- counts.keys() always has exactly these seven entries, even when
# a state's count is 0, so a caller printing "how many of each" never has
# to guess which states exist (CLAUDE.md's "no silent success": a 0-count
# state is still a reported fact, not an absent key).
#
# Units differ across these seven: "unreadable_verdict_file" counts FILES
# (a whole gold_review/*.json this plan could not even read/trust); the
# other six count TASK VERDICTS (one TaskVerdict entry inside a file that
# WAS readable). A single unreadable file can never contribute more than
# one to "unreadable_verdict_file", regardless of how many tasks it would
# otherwise have held -- a caller that sums counts across all seven states
# (e.g. a CLI "N other" total) is therefore mixing file-counts and
# task-counts in that sum, not double-counting a bug.
STATES = (
    "fresh",
    "no_provenance",
    "orphaned",
    "carry_forward",
    "content_changed",
    "not_reproduced",
    "unreadable_verdict_file",
)

_WHITESPACE_RE = re.compile(r"\s+")


def strip_whitespace(value: Any) -> Any:
    """Recursively remove EVERY whitespace character from ``value``.

    Strings: ``re.sub(r"\\s+", "", value)``. Lists: each element recursed.
    Dicts: KEYS are left untouched (a gold row's dict keys are field names,
    never containing whitespace) and only VALUES are recursed. Anything
    else (numbers, booleans, ``None``) is returned unchanged.

    Deliberately full removal, not whitespace COLLAPSING
    (``" ".join(value.split())``, which folds runs of whitespace down to a
    single space but never removes a lone one). Collapsing cannot detect
    the 2026-09-17 ``<break/>`` fix this module exists for: that change
    inserted a space where NONE existed before
    (``"randomisedParticipants"`` -> ``"randomised Participants"``), so the
    two strings disagree even after collapsing -- there was no run of
    whitespace to collapse, a single character was inserted into the middle
    of what collapsing would still read as one word. Full removal treats
    "a word boundary gained or lost a space" as a non-change, which is
    exactly the class of edit this module exists to wave through without a
    human re-judging it -- and nothing more: two strings that differ by
    anything other than whitespace placement (``"randomised"`` vs
    ``"randomized"``) still compare unequal, and two dicts whose KEY SETS
    differ (the gold row itself gained or lost a field) also compare
    unequal, since ``dict.__eq__`` already requires equal keys before values
    are ever compared -- both are treated as real content changes, never a
    false carry-forward. That "key set changed = not a match" behaviour is
    conservative by construction, not a special case coded in here.
    """
    if isinstance(value, str):
        return _WHITESPACE_RE.sub("", value)
    if isinstance(value, list):
        return [strip_whitespace(item) for item in value]
    if isinstance(value, dict):
        return {key: strip_whitespace(item) for key, item in value.items()}
    return value


def _read_raw_jsonl(path: Path):
    """Yield each line of ``path`` as a raw ``dict`` -- NEVER through a
    Pydantic model. An "old" gold snapshot may predate fields the CURRENT
    schema requires, or carry fields the current schema has since dropped;
    round-tripping either side through a model would coerce/drop fields and
    change the row's shape before the whitespace-only comparison this
    module exists to make ever runs. Yields nothing if ``path`` doesn't
    exist.

    Iterates the OPEN FILE OBJECT line by line, never
    ``path.read_text().splitlines()`` on the whole content -- ``splitlines``
    also breaks on the Unicode line separators U+2028/U+2029, which can
    legitimately appear inside a JSON string value (review prose), and
    would wrongly cut one JSON record into two (see this repo's own
    "JSONL gold splitlines bug" lesson).
    """
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _build_old_index(
    task: str, old_gold_dirs: Sequence[Path], wanted_hashes: Collection[str]
) -> dict[str, tuple[dict, str]]:
    """hash -> (row, directory) for ``task``'s gold file across
    ``old_gold_dirs``, searched in the given order, RESTRICTED to
    ``wanted_hashes``. A directory missing this task's file is silently
    skipped -- it simply doesn't provide this task (the caller,
    :func:`plan_tier`, has already verified every directory itself exists).
    The first directory (in order) holding a row that hashes to a given
    value wins; a later directory's row with the same hash, if any, is
    never consulted. Within one file, the first line hashing to a given
    value wins for the same reason -- content that hashes identically is,
    by construction, identical content.

    The index only ever HOLDS rows whose hash is in ``wanted_hashes`` --
    every other row is hashed and immediately discarded. Hashing every row
    is unavoidable (a hash is the only way to recognize the specific row a
    stale verdict was judged against -- there is no other key to look it up
    by), but RETAINING every row is not: a real cc-by-nc
    ``task3_data_extraction.jsonl`` snapshot runs to tens of MB on its own,
    :func:`plan_tier` is typically called with more than one such snapshot,
    and only a small fraction of a tier's rows are ever the OLD row behind
    a currently-stale verdict -- so this keeps memory proportional to the
    number of stale verdicts, not to the size of the snapshots supplied. An
    empty ``wanted_hashes`` skips reading this task's files entirely across
    every directory (nothing could ever match).
    """
    if not wanted_hashes:
        return {}
    index: dict[str, tuple[dict, str]] = {}
    filename = GOLD_FILES[task]
    for directory in old_gold_dirs:
        file_path = directory / filename
        if not file_path.exists():
            continue
        for row in _read_raw_jsonl(file_path):
            row_hash = record_sha256(row)
            if row_hash not in wanted_hashes:
                continue
            if row_hash not in index:
                index[row_hash] = (row, str(directory))
    return index


def _load_current_raw_rows(tier: str, task: str, pmcids: Collection[str]) -> dict[str, dict]:
    """pmcid -> raw CURRENT gold row for ``task``, restricted to ``pmcids``.
    :func:`plan_tier` passes only the pmcids that actually need a
    whitespace-only comparison for this task (a task already classified
    fresh/orphaned/no_provenance never reaches the comparison, so its
    current row is never worth holding) -- a further narrowing on top of
    ``eval.audit_worklist.gold_hashes``'s own ``pmcids`` scoping, for the
    same reason :func:`_build_old_index` restricts to ``wanted_hashes``:
    the file is still read in full (JSONL has no index), but only rows this
    plan can possibly use are kept in memory afterward."""
    path = tier_paths(tier)["gold"] / GOLD_FILES[task]
    if not pmcids:
        return {}
    rows: dict[str, dict] = {}
    for row in _read_raw_jsonl(path):
        pmcid = row.get("pmcid")
        if pmcid in pmcids and pmcid not in rows:
            rows[pmcid] = row
    return rows


class PmcidTask(BaseModel):
    """One (review, task) pair -- the identity a stale ``TaskVerdict``
    carries, without the verdict's other fields."""

    pmcid: str
    task: str


class CarryForwardRow(BaseModel):
    """One task verdict :func:`plan_tier` classified as ``"carry_forward"``
    -- the ONLY state :func:`apply_tier` ever writes."""

    pmcid: str
    task: str
    old_gold_hash: str
    new_gold_hash: str
    # The old-gold directory (as given to plan_tier/apply_tier, stringified)
    # whose row matched `old_gold_hash` -- which of the caller-supplied
    # directories actually supplied provenance for this row.
    found_in: str


class CarryForwardPlan(BaseModel):
    """The read-only result of classifying every judged task, across every
    ``gold_review/*.json`` file in one tier, into exactly one of the seven
    states in :data:`STATES`. Produced by :func:`plan_tier`; never mutated
    after construction. :func:`apply_tier` re-derives this (it calls
    :func:`plan_tier` itself) rather than accepting one as an argument, so
    a plan can never go stale between being computed and being acted on."""

    counts: dict[str, int]
    carry_forward: list[CarryForwardRow] = Field(default_factory=list)
    content_changed: list[PmcidTask] = Field(default_factory=list)
    not_reproduced: list[PmcidTask] = Field(default_factory=list)
    unreadable_files: list[str] = Field(default_factory=list)


def plan_tier(tier: str, old_gold_dirs: Sequence[Path]) -> CarryForwardPlan:
    """Read-only: classify every task verdict in ``tier``'s
    ``gold_review/*.json`` files into exactly one of :data:`STATES`. Makes
    no changes to any file -- see :func:`apply_tier` for the writer built on
    top of this.

    Raises ``ValueError`` naming the path if any of ``old_gold_dirs`` does
    not exist as a directory (a caller typo here would otherwise silently
    look like "nothing reproduces", which is indistinguishable from a real
    ``not_reproduced`` result -- the two must not be confused).

    A verdict FILE is counted under ``"unreadable_verdict_file"`` (path
    recorded in ``unreadable_files``, loop moves on to the next file rather
    than raising -- one bad file must not stop every other review in the
    tier from being classified) in TWO cases: (a) it cannot even be parsed
    (invalid JSON, or JSON that doesn't fit ``GoldReviewVerdict``'s
    schema), or (b) it parses fine but its own ``pmcid``/``tier`` disagree
    with the filename it was found at / the ``tier`` this call is
    planning. Case (b) exists because :func:`apply_tier`'s writer,
    ``eval.gold_review.save_verdict``, decides where to WRITE from the
    MODEL's ``pmcid``/``tier`` (``verdict_path(stamped.tier,
    stamped.pmcid)``), never from the file this plan read it from -- so a
    file whose contents disagree with its own name/tier would let
    :func:`apply_tier` classify against one file but write to a different
    path, leaving the file this plan actually read permanently stale (and,
    for a tier mismatch, crossing the cc-by/cc-by-nc separation this repo
    never allows). This plan therefore always classifies by the verdict
    MODEL's own ``pmcid`` (never the filename stem) once a file has passed
    this check.
    """
    old_dirs = [Path(d) for d in old_gold_dirs]
    for directory in old_dirs:
        if not directory.is_dir():
            raise ValueError(f"old gold directory does not exist: {directory}")

    gold_review_dir = tier_paths(tier)["gold_review"]
    verdict_files = sorted(gold_review_dir.glob("*.json")) if gold_review_dir.exists() else []

    counts: dict[str, int] = {state: 0 for state in STATES}
    carry_forward: list[CarryForwardRow] = []
    content_changed: list[PmcidTask] = []
    not_reproduced: list[PmcidTask] = []
    unreadable_files: list[str] = []

    verdicts_by_pmcid: dict[str, GoldReviewVerdict] = {}
    for verdict_file in verdict_files:
        try:
            verdict = GoldReviewVerdict.model_validate_json(
                verdict_file.read_text(encoding="utf-8")
            )
        except ValueError:
            counts["unreadable_verdict_file"] += 1
            unreadable_files.append(str(verdict_file))
            continue
        if verdict.pmcid != verdict_file.stem or verdict.tier != tier:
            # apply_tier's writer, eval.gold_review.save_verdict, decides
            # its OUTPUT path from the MODEL's own pmcid/tier
            # (verdict_path(stamped.tier, stamped.pmcid)) -- never from
            # this file's name. A file whose contents disagree with its own
            # filename (or claim a different tier than the one we're
            # planning) is therefore unsafe to classify at all: acting on
            # it would let apply_tier plan against THIS file but write to a
            # DIFFERENT path, leaving this file stale forever and, for a
            # tier mismatch, crossing the cc-by/cc-by-nc separation this
            # repo never allows. Treated identically to a file that can't
            # even be parsed -- same counter, same list, same "skip and
            # keep going" behaviour.
            counts["unreadable_verdict_file"] += 1
            unreadable_files.append(str(verdict_file))
            continue
        verdicts_by_pmcid[verdict.pmcid] = verdict

    pmcids = set(verdicts_by_pmcid)
    current_hashes = gold_hashes(tier, pmcids)

    # Which OLD hashes -- and which pmcids' CURRENT rows -- are worth even
    # looking for, per task. Only a task whose recorded gold_hash is
    # non-empty, doesn't already equal the current hash (fresh), and has a
    # current gold row at all (not orphaned) can ever reach the
    # carry_forward/content_changed/not_reproduced comparison below; a
    # no_provenance/orphaned/fresh task never needs an old row or a raw
    # current row. Computed BEFORE reading the old directories or the
    # current gold files so _build_old_index/_load_current_raw_rows can
    # discard everything outside this set as they read, rather than
    # building a full-tier index first and filtering after.
    wanted_hashes_by_task: dict[str, set[str]] = {task: set() for task in _TASKS}
    wanted_pmcids_by_task: dict[str, set[str]] = {task: set() for task in _TASKS}
    for pmcid, verdict in verdicts_by_pmcid.items():
        for task_verdict in verdict.verdicts:
            task = task_verdict.task
            old_hash = task_verdict.gold_hash
            current_hash = current_hashes.get(pmcid, {}).get(task)
            if old_hash and current_hash is not None and old_hash != current_hash:
                wanted_hashes_by_task[task].add(old_hash)
                wanted_pmcids_by_task[task].add(pmcid)

    old_index_by_task = {
        task: _build_old_index(task, old_dirs, wanted_hashes_by_task[task])
        for task in _TASKS
    }
    current_raw_by_task = {
        task: _load_current_raw_rows(tier, task, wanted_pmcids_by_task[task])
        for task in _TASKS
    }

    for pmcid, verdict in verdicts_by_pmcid.items():
        for task_verdict in verdict.verdicts:
            task = task_verdict.task
            old_hash = task_verdict.gold_hash
            current_hash = current_hashes.get(pmcid, {}).get(task)

            # This order (orphaned before no_provenance) matches
            # eval.gold_review.classify_verdict_tasks exactly -- that
            # function is the single source of truth for this
            # classification, shared by the review app and
            # eval.gold_review_report. Checking `not old_hash` first would
            # classify a task with BOTH an empty gold_hash AND no current
            # gold row as no_provenance here while the review app calls the
            # identical task orphaned -- the two tools would disagree about
            # the same task. Swap this back and that drift returns.
            if current_hash is None:
                counts["orphaned"] += 1
                continue
            if not old_hash:
                counts["no_provenance"] += 1
                continue
            if old_hash == current_hash:
                counts["fresh"] += 1
                continue

            match = old_index_by_task[task].get(old_hash)
            if match is None:
                counts["not_reproduced"] += 1
                not_reproduced.append(PmcidTask(pmcid=pmcid, task=task))
                continue

            old_row, found_in = match
            current_row = current_raw_by_task[task].get(pmcid)
            if current_row is None:
                # gold_hashes and _load_current_raw_rows read the SAME
                # current gold file for this (tier, task); current_hash was
                # not None above, so a row for this pmcid must exist. If
                # this ever fires it means the two readers disagree about
                # what's on disk, not that the row is legitimately absent
                # -- raise loudly rather than silently misclassify.
                raise RuntimeError(
                    f"{pmcid}/{task}: gold_hashes reports a current hash but "
                    "no raw current row was found -- internal inconsistency"
                )

            if strip_whitespace(old_row) == strip_whitespace(current_row):
                counts["carry_forward"] += 1
                carry_forward.append(
                    CarryForwardRow(
                        pmcid=pmcid,
                        task=task,
                        old_gold_hash=old_hash,
                        new_gold_hash=current_hash,
                        found_in=found_in,
                    )
                )
            else:
                counts["content_changed"] += 1
                content_changed.append(PmcidTask(pmcid=pmcid, task=task))

    return CarryForwardPlan(
        counts=counts,
        carry_forward=carry_forward,
        content_changed=content_changed,
        not_reproduced=not_reproduced,
        unreadable_files=unreadable_files,
    )


def apply_tier(
    tier: str, old_gold_dirs: Sequence[Path], *, now: str | None = None
) -> dict:
    """Plan ``tier`` (:func:`plan_tier`) and WRITE only the tasks classified
    ``"carry_forward"`` -- SUBJECT to the re-check described below. Every
    other state -- fresh, no-provenance, orphaned, content-changed,
    not-reproduced, or a verdict file that couldn't even be read -- is left
    byte-for-byte untouched: this function never opens a file it isn't
    about to update.

    For each review with at least one carry-forward task, loads the
    existing ``GoldReviewVerdict`` via ``eval.gold_review.load_verdict`` --
    at THIS moment, not at the (possibly much earlier) moment
    :func:`plan_tier` read the same file. Between planning and this write,
    a human can have reopened the review app and re-judged the very task
    this call is about to carry forward -- that is an ordinary, expected
    use of this tool, not a contrived race: nothing stops someone from
    running this CLI while the review app is open. For every task this
    call was about to update, it therefore re-checks that the JUST-LOADED
    verdict's CURRENT ``gold_hash`` still equals the planned row's
    ``old_gold_hash`` (the hash :func:`plan_tier` saw when it built the
    plan). If it still matches, nobody has touched this task since
    planning and the carry-forward proceeds as planned. If it does NOT
    match -- gone (task removed from the file), or changed to some other
    value -- a human's fresh judgement (or something else) is now on disk,
    and applying the stale plan would silently overwrite it while ALSO
    stamping a false claim onto it (``carried_forward_from_gold_hash``/
    ``carried_forward_at`` mean "this ``gold_hash`` advanced WITHOUT a
    human looking", which becomes a lie the instant a human's own save
    already advanced it). Such a task is left completely untouched and
    reported back in ``skipped_changed_since_plan`` instead -- this is a
    property of ``apply_tier``'s WRITE step only, deliberately NOT folded
    into :data:`STATES`/``plan.counts``: those seven states describe what
    :func:`plan_tier` observed at planning time, a pure read with no
    concept of "changed since", and must stay reproducible from the gold +
    verdict files alone; "skipped because it changed while we were
    writing" only exists once a write is actually attempted, so it is
    surfaced as its own key in this function's return value, checked
    separately by the CLI (CLAUDE.md's "no silent success": a caller that
    ignores this key would silently drop a human's just-made judgement).

    A review whose EVERY planned task was skipped this way ends up with
    ``applicable_rows`` empty -- ``save_verdict`` is then never called for
    that pmcid at all, not even with the review's otherwise-unchanged
    content, so a race that invalidates a whole review's plan cannot even
    touch that file's mtime.

    For every task that DOES still match, this replaces ONLY that
    ``TaskVerdict``'s ``gold_hash`` (to the current hash),
    ``carried_forward_from_gold_hash`` (the just-replaced old hash) and
    ``carried_forward_at`` (``now``, defaulting to the current UTC time --
    pass an explicit value from a test for a deterministic timestamp) via
    ``model_copy(update=...)``, and writes the result back through
    ``eval.gold_review.save_verdict`` -- the same chokepoint every other
    verdict writer uses. Every other field on every ``TaskVerdict``
    (including a non-carried task's own ``gold_hash``) and on the enclosing
    ``GoldReviewVerdict`` (``overall_note``, file-level ``reviewer``) is
    copied through unchanged. ``save_verdict`` re-stamps ``reviewed_at``
    with "now" unless told otherwise, so this function always passes the
    file's OWN existing ``reviewed_at`` back in explicitly -- a machine
    carry-forward must never overwrite the timestamp of when a HUMAN
    actually judged this review. If a review has several still-applicable
    carry-forward tasks, they are all applied in ONE ``save_verdict`` call,
    not one call per task.

    Idempotent (absent a concurrent re-judgement): re-running this
    immediately after a successful apply reclassifies every just-carried
    task as ``"fresh"`` (its ``gold_hash`` now equals the current hash), so
    the second run's ``result["plan"].carry_forward`` is empty and nothing
    is written.

    Returns ``{"plan": CarryForwardPlan, "written": list[CarryForwardRow],
    "skipped_changed_since_plan": list[CarryForwardRow]}`` -- ``written``
    is the subset of ``plan.carry_forward`` that actually passed the
    re-check and was written (equal to ``plan.carry_forward`` whenever no
    race occurred); ``skipped_changed_since_plan`` is the remainder, kept
    as its own key so a caller doesn't have to diff ``written`` against
    ``plan.carry_forward`` to know what happened.
    """
    plan = plan_tier(tier, old_gold_dirs)
    if not plan.carry_forward:
        return {"plan": plan, "written": [], "skipped_changed_since_plan": []}

    timestamp = now if now is not None else _dt.datetime.now(_dt.timezone.utc).isoformat()

    rows_by_pmcid: dict[str, list[CarryForwardRow]] = {}
    for row in plan.carry_forward:
        rows_by_pmcid.setdefault(row.pmcid, []).append(row)

    written: list[CarryForwardRow] = []
    skipped_changed_since_plan: list[CarryForwardRow] = []

    for pmcid, rows in rows_by_pmcid.items():
        verdict = load_verdict(tier, pmcid)
        if verdict is None:
            # plan_tier just read this exact file to produce these rows --
            # its disappearance between plan and apply is a caller-side
            # race, not a state this module can classify silently.
            raise RuntimeError(f"{pmcid}: verdict file disappeared between plan and apply")

        current_by_task = {tv.task: tv for tv in verdict.verdicts}

        applicable_rows: list[CarryForwardRow] = []
        for row in rows:
            current_task_verdict = current_by_task.get(row.task)
            if (
                current_task_verdict is not None
                and current_task_verdict.gold_hash == row.old_gold_hash
            ):
                applicable_rows.append(row)
            else:
                skipped_changed_since_plan.append(row)

        if not applicable_rows:
            # Every planned task for this review was overtaken by a newer
            # judgement -- nothing to write, and skipping save_verdict
            # entirely (rather than saving unchanged content) means the
            # file's mtime/content are not touched by a race that
            # invalidated its whole plan.
            continue

        applicable_by_task = {row.task: row for row in applicable_rows}
        new_verdicts = []
        for task_verdict in verdict.verdicts:
            row = applicable_by_task.get(task_verdict.task)
            if row is None:
                new_verdicts.append(task_verdict)
                continue
            new_verdicts.append(
                task_verdict.model_copy(
                    update={
                        "gold_hash": row.new_gold_hash,
                        "carried_forward_from_gold_hash": row.old_gold_hash,
                        "carried_forward_at": timestamp,
                    }
                )
            )

        updated = verdict.model_copy(update={"verdicts": new_verdicts})
        save_verdict(updated, reviewed_at=verdict.reviewed_at)
        written.extend(applicable_rows)

    return {
        "plan": plan,
        "written": written,
        "skipped_changed_since_plan": skipped_changed_since_plan,
    }
