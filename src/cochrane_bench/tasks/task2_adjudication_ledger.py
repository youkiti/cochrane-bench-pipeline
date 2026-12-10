"""Issue #17's curated adjudication ledger: read/write helpers for
``data/processed/{tier}/task2_adjudication_ledger.jsonl``
(``schemas.Task2AdjudicationLedgerEntry``).

Offline and deterministic only -- no network, no dependency on any other
issue #17 chunk's output beyond the schema itself. This module owns the
ledger file's on-disk shape; ``tasks/build_gold.py`` is the only consumer
that merges its contents into gold (see
``tasks/search_screen.build_task2_gold``'s ledger-merge block), and it does
so via its own ``tier_paths``-scoped loader (mirroring how it already loads
``task2_evidence``/``pmid_resolution_cache``) rather than by calling
:func:`load_ledger_entries` directly -- see
``tasks/build_gold.py::_load_task2_ledger_by_pmcid`` for why.

The hand-adjudication surface that writes through
:func:`append_ledger_entry`/:func:`write_ledger_entries` is the review app's
adjudication mode (``review_app/app.py``'s ``/api/adjudication/verdict`` and
``/api/adjudication/retract``, launched by ``cochrane-bench review-ui``) --
the "later chunk" this docstring used to promise. No other CLI writes here.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Optional

from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl_atomic
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import Task2AdjudicationLedgerEntry

LedgerKey = tuple[str, str, str, str]  # (pmcid, kind, study_id, pmid)


def dedupe_ledger_entries(
    entries: list[Task2AdjudicationLedgerEntry],
) -> list[Task2AdjudicationLedgerEntry]:
    """Collapse ``entries`` to one row per ``(pmcid, kind, study_id, pmid)``,
    keeping the LAST row seen for each identity (first-seen order of
    identities preserved, same as a plain dict-overwrite loop).

    Last-wins, mirroring ``tasks.resolve_task2_pmids.compact_resolution_rows``'s
    identical rule for ``pmid_resolution_cache.jsonl``, for the same reason:
    an appended re-adjudication (a human revising an earlier
    rationale/relation for the same pmid<->study pair, e.g. after realizing
    it is ``same_report`` rather than ``same_study_other_report``)
    supersedes the earlier row rather than the two living on as conflicting
    claims about the same pair. Pure, offline; safe to call on an
    already-deduped list."""
    by_identity: dict[LedgerKey, Task2AdjudicationLedgerEntry] = {}
    for entry in entries:
        by_identity[(entry.pmcid, entry.kind, entry.study_id, entry.pmid)] = entry
    return list(by_identity.values())


def load_ledger_entries(
    tier: str, root: Optional[Path] = None
) -> list[Task2AdjudicationLedgerEntry]:
    """Load and de-duplicate one tier's curated adjudication ledger.

    Empty list when the file doesn't exist yet (no adjudication has been
    written for this tier) -- ``corpus.manifest.read_jsonl``'s own
    missing-file convention, propagated here unchanged."""
    path = tier_paths(tier, root)["task2_adjudication_ledger"]
    return dedupe_ledger_entries(read_jsonl(path, Task2AdjudicationLedgerEntry))


def group_by_pmcid(
    entries: list[Task2AdjudicationLedgerEntry],
) -> dict[str, list[Task2AdjudicationLedgerEntry]]:
    """Group already-deduped ledger entries by ``pmcid``, so a gold builder
    can hand each review only its own rows -- same shape as
    ``tasks/build_gold.py``'s ``_load_task2_evidence_by_pmcid``. Empty dict
    for an empty input, never a ``KeyError`` for a pmcid with no entries
    (callers use ``.get(pmcid, [])``)."""
    grouped: dict[str, list[Task2AdjudicationLedgerEntry]] = {}
    for entry in entries:
        grouped.setdefault(entry.pmcid, []).append(entry)
    return grouped


def append_ledger_entry(
    tier: str, entry: Task2AdjudicationLedgerEntry, root: Optional[Path] = None
) -> Task2AdjudicationLedgerEntry:
    """Append one adjudicated pmid<->study confirmation to the tier's ledger.

    This is the write CHOKEPOINT for every writer (see module docstring):
    a blank ``entry.adjudicated_on`` is stamped with today's ISO date HERE,
    not by the HTTP endpoint that used to do it and not by a schema
    validator -- so a future writer that bypasses the endpoint (e.g. a
    batch-import CLI) still gets a real date. Returns the entry actually
    written (stamped or not) so the caller can report/echo what landed on
    disk instead of re-deriving it.

    A plain append, not dedup-on-write: two rows for the same
    ``(pmcid, kind, study_id, pmid)`` are expected to coexist on disk (an
    appended re-adjudication supersedes an earlier one -- see
    :func:`dedupe_ledger_entries`), and every reader dedupes on read. This
    is the same resilience pattern ``pmid_resolution_cache.jsonl`` uses
    (CLAUDE.md: "every reader... also dedupes on read via the same
    helper, so a duplicated file self-heals wherever it's touched")."""
    if not entry.adjudicated_on.strip():
        entry = entry.model_copy(update={"adjudicated_on": _dt.date.today().isoformat()})
    path = tier_paths(tier, root)["task2_adjudication_ledger"]
    append_jsonl(path, entry)
    return entry


def write_ledger_entries(
    tier: str, entries: list[Task2AdjudicationLedgerEntry], root: Optional[Path] = None
) -> None:
    """Atomically rewrite the tier's whole ledger file from ``entries`` --
    e.g. for a future compaction step, the same role
    ``write_jsonl_atomic``/``compact_resolution_rows`` play for
    ``pmid_resolution_cache.jsonl``.

    Atomic (``write_jsonl_atomic``, not ``corpus.manifest.write_jsonl``)
    because this file holds human judgment that exists nowhere else in the
    repo -- the same argument ``freeze_study_worklist``'s docstring makes
    for ``task2_study_worklist.jsonl`` -- so a crash partway through a full
    rewrite must never leave a truncated file in its place.

    Deliberately does NOT stamp ``adjudicated_on`` (unlike
    :func:`append_ledger_entry`): this is a full rewrite of rows that may
    already carry a real historical date (e.g. retract's load-filter-rewrite
    of every OTHER row), and re-stamping here would silently overwrite when
    a human actually adjudicated an untouched row."""
    path = tier_paths(tier, root)["task2_adjudication_ledger"]
    write_jsonl_atomic(path, entries)
