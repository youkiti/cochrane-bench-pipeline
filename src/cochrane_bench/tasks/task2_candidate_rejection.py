"""Issue #17's curated candidate-PMID rejections: read/write helpers for
``data/processed/{tier}/task2_candidate_rejection.jsonl``
(``schemas.Task2CandidateRejection``).

Offline and deterministic only -- no network, no dependency on any other
issue #17 output beyond the schema itself. Mirrors
``tasks/task2_adjudication_ledger.py``'s shape closely (dedupe/load/append/
write), because the two files record opposite verdicts about the same kind
of pair -- see ``Task2CandidateRejection``'s docstring for why "opposite"
does not mean "logical negation" of the ledger. Kept as a separate module
rather than folded into the ledger one so the ledger's own tests stay
untouched.

This file is read directly by ``review_app/adjudication.py`` (the
adjudication view builder) to remove rejected candidates from what still
needs a human's attention. It is never read by ``tasks/build_gold.py`` or
``tasks/search_screen.py`` -- a rejection narrows what a human still has to
look at, it never adds to or subtracts from ``Task2Gold``.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Optional

from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl_atomic
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import Task2CandidateRejection

RejectionKey = tuple[str, str, str, str]  # (pmcid, kind, study_id, pmid)
StudyKey = tuple[str, str, str]  # (pmcid, kind, study_id)


def dedupe_rejections(
    entries: list[Task2CandidateRejection],
) -> list[Task2CandidateRejection]:
    """Collapse ``entries`` to one row per ``(pmcid, kind, study_id, pmid)``,
    keeping the LAST row seen for each identity (first-seen order of
    identities preserved, same as a plain dict-overwrite loop).

    Last-wins, mirroring ``task2_adjudication_ledger.dedupe_ledger_entries``
    for the same reason: an appended re-adjudication (a human revising an
    earlier rationale for the same candidate PMID) supersedes the earlier
    row rather than the two living on as conflicting rows about the same
    pair. Pure, offline; safe to call on an already-deduped list."""
    by_identity: dict[RejectionKey, Task2CandidateRejection] = {}
    for entry in entries:
        by_identity[(entry.pmcid, entry.kind, entry.study_id, entry.pmid)] = entry
    return list(by_identity.values())


def load_rejections(
    tier: str, root: Optional[Path] = None
) -> list[Task2CandidateRejection]:
    """Load and de-duplicate one tier's curated candidate rejections.

    Empty list when the file doesn't exist yet (no candidate has been
    rejected for this tier) -- ``corpus.manifest.read_jsonl``'s own
    missing-file convention, propagated here unchanged."""
    path = tier_paths(tier, root)["task2_candidate_rejection"]
    return dedupe_rejections(read_jsonl(path, Task2CandidateRejection))


def append_rejection(
    tier: str, entry: Task2CandidateRejection, root: Optional[Path] = None
) -> Task2CandidateRejection:
    """Append one candidate-PMID rejection to the tier's file.

    This is the write CHOKEPOINT for every writer (see module docstring): a
    blank ``entry.adjudicated_on`` is stamped with today's ISO date HERE,
    not by an HTTP endpoint and not by a schema validator -- so a future
    writer that bypasses any endpoint (e.g. a batch-import CLI) still gets a
    real date. Mirrors ``task2_adjudication_ledger.append_ledger_entry``.
    Returns the entry actually written (stamped or not) so the caller can
    report/echo what landed on disk instead of re-deriving it.

    A plain append, not dedup-on-write: two rows for the same
    ``(pmcid, kind, study_id, pmid)`` are expected to coexist on disk (an
    appended re-adjudication supersedes an earlier one -- see
    :func:`dedupe_rejections`), and every reader dedupes on read."""
    if not entry.adjudicated_on.strip():
        entry = entry.model_copy(update={"adjudicated_on": _dt.date.today().isoformat()})
    path = tier_paths(tier, root)["task2_candidate_rejection"]
    append_jsonl(path, entry)
    return entry


def write_rejections(
    tier: str, entries: list[Task2CandidateRejection], root: Optional[Path] = None
) -> None:
    """Atomically rewrite the tier's whole rejection file from ``entries`` --
    e.g. for a future retract flow, the same role
    ``task2_adjudication_ledger.write_ledger_entries`` plays for the ledger.

    Atomic (``write_jsonl_atomic``, not ``corpus.manifest.write_jsonl``)
    because this file holds human judgment that exists nowhere else in the
    repo. Deliberately does NOT stamp ``adjudicated_on`` (unlike
    :func:`append_rejection`): this is a full rewrite of rows that may
    already carry a real historical date, and re-stamping here would
    silently overwrite when a human actually rejected an untouched row."""
    path = tier_paths(tier, root)["task2_candidate_rejection"]
    write_jsonl_atomic(path, entries)


def group_by_study(
    entries: list[Task2CandidateRejection],
) -> dict[StudyKey, list[Task2CandidateRejection]]:
    """Group already-deduped rejections by ``(pmcid, kind, study_id)`` --
    the same key ``review_app.adjudication`` groups worklist/queue/ledger
    rows by, so a study's rejections join those other per-study groupings
    without a re-key. Empty dict for an empty input, never a ``KeyError``
    for a study with no rejections (callers use ``.get(key, [])``)."""
    grouped: dict[StudyKey, list[Task2CandidateRejection]] = {}
    for entry in entries:
        grouped.setdefault((entry.pmcid, entry.kind, entry.study_id), []).append(entry)
    return grouped
