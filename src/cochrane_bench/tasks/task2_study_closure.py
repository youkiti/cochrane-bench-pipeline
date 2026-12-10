"""Issue #17's study-level terminal determination: read/write helpers for
``data/processed/{tier}/task2_study_closure.jsonl``
(``schemas.Task2StudyClosure``).

Offline and deterministic only -- no network, no dependency on any other
issue #17 output beyond the schema itself. Mirrors
``tasks/task2_candidate_rejection.py``'s shape closely (dedupe/load/append/
write) -- the difference is the identity key: a rejection is keyed by
``(pmcid, kind, study_id, pmid)`` (one candidate PMID); a closure is keyed by
``(pmcid, kind, study_id)`` alone, because ``Task2StudyClosure`` is PMID-free
by design (see that model's docstring) -- it is a verdict about the STUDY,
not about any one candidate.

This file is read directly by ``review_app/adjudication.py`` and
``tasks/task2_study_status.py`` (the single place that projects a study's
EFFECTIVE status from worklist + ledger + rejection + closure -- see that
module) so a closed study reads as closed without waiting for a future
worklist rebuild. It is never read by ``tasks/build_gold.py`` or
``tasks/search_screen.py`` -- closing a study never adds or removes a PMID,
so it has zero effect on ``Task2Gold``, the same guarantee
``task2_candidate_rejection.py``'s own module docstring gives for
rejections. It is also never read or written by
``tasks/process_study_worklist.py`` -- that module's own state machine
(``task2_study_worklist.jsonl``'s ``state`` column) is deliberately left
untouched by this feature; see ``tasks/task2_study_status.py`` for where a
closure's effect actually surfaces.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Optional

from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl_atomic
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import Task2StudyClosure

StudyKey = tuple[str, str, str]  # (pmcid, kind, study_id)


def dedupe_closures(entries: list[Task2StudyClosure]) -> list[Task2StudyClosure]:
    """Collapse ``entries`` to one row per ``(pmcid, kind, study_id)``,
    keeping the LAST row seen for each identity (first-seen order of
    identities preserved, same as a plain dict-overwrite loop).

    Last-wins, mirroring ``task2_candidate_rejection.dedupe_rejections`` for
    the same reason: an appended re-closure (a human revising an earlier
    reason/rationale for the same study, e.g. after a retract-then-reclose)
    supersedes the earlier row rather than the two living on as conflicting
    rows about the same study. Pure, offline; safe to call on an
    already-deduped list."""
    by_identity: dict[StudyKey, Task2StudyClosure] = {}
    for entry in entries:
        by_identity[(entry.pmcid, entry.kind, entry.study_id)] = entry
    return list(by_identity.values())


def load_closures(tier: str, root: Optional[Path] = None) -> list[Task2StudyClosure]:
    """Load and de-duplicate one tier's curated study closures.

    Empty list when the file doesn't exist yet (no study has been closed for
    this tier) -- ``corpus.manifest.read_jsonl``'s own missing-file
    convention, propagated here unchanged."""
    path = tier_paths(tier, root)["task2_study_closure"]
    return dedupe_closures(read_jsonl(path, Task2StudyClosure))


def append_closure(
    tier: str, entry: Task2StudyClosure, root: Optional[Path] = None
) -> Task2StudyClosure:
    """Append one study closure to the tier's file.

    This is the write CHOKEPOINT for every writer (see module docstring): a
    blank ``entry.adjudicated_on`` is stamped with today's ISO date HERE,
    not by an HTTP endpoint and not by a schema validator -- so a future
    writer that bypasses any endpoint (e.g. a batch-import CLI) still gets a
    real date. Mirrors ``task2_candidate_rejection.append_rejection``.
    Returns the entry actually written (stamped or not) so the caller can
    report/echo what landed on disk instead of re-deriving it.

    A plain append, not dedup-on-write: two rows for the same
    ``(pmcid, kind, study_id)`` are expected to coexist on disk (an appended
    re-closure supersedes an earlier one -- see :func:`dedupe_closures`), and
    every reader dedupes on read."""
    if not entry.adjudicated_on.strip():
        entry = entry.model_copy(update={"adjudicated_on": _dt.date.today().isoformat()})
    path = tier_paths(tier, root)["task2_study_closure"]
    append_jsonl(path, entry)
    return entry


def write_closures(
    tier: str, entries: list[Task2StudyClosure], root: Optional[Path] = None
) -> None:
    """Atomically rewrite the tier's whole closure file from ``entries`` --
    the retract flow's load -> filter -> rewrite, the same role
    ``task2_candidate_rejection.write_rejections`` plays for rejections.

    Atomic (``write_jsonl_atomic``, not ``corpus.manifest.write_jsonl``)
    because this file holds human judgment that exists nowhere else in the
    repo. Deliberately does NOT stamp ``adjudicated_on`` (unlike
    :func:`append_closure`): this is a full rewrite of rows that may already
    carry a real historical date, and re-stamping here would silently
    overwrite when a human actually closed an untouched row."""
    path = tier_paths(tier, root)["task2_study_closure"]
    write_jsonl_atomic(path, entries)


def closure_by_study(
    entries: list[Task2StudyClosure],
) -> dict[StudyKey, Task2StudyClosure]:
    """Already-deduped closures indexed by ``(pmcid, kind, study_id)`` -- at
    most one entry per key by construction (see :func:`dedupe_closures`), so
    this returns the single closure directly rather than a one-element list.
    Same per-study key ``review_app.adjudication``/
    ``tasks/task2_study_status.py`` already group worklist/queue/ledger/
    rejection rows by, so a study's closure joins those other per-study
    lookups without a re-key. Empty dict for an empty input, never a
    ``KeyError`` for a study with no closure (callers use ``.get(key)``,
    which returns ``None``)."""
    return {(entry.pmcid, entry.kind, entry.study_id): entry for entry in entries}
