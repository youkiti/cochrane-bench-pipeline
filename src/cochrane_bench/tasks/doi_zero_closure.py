"""Owner decision 2026-09-15 (issue #17 study-level adjudication queue):
machine-close a NARROW class of ``task2_study_worklist.jsonl`` studies --
see this repo's CLAUDE.md dated Decisions entry for the full rationale and
the measured risk the owner accepted before approving this exception to
CLAUDE.md's own "never record 'this reference is not in PubMed' because a
search came back empty" rule.

A study qualifies for machine closure ONLY when ALL of the following hold
(a study failing any one stays in the human queue, counted by the FIRST
rule it fails):

1. The worklist row itself is untouched: ``state == "pending"`` and
   ``verified_pmids`` is empty.
2. No ``task2_adjudication_ledger.jsonl`` row and no existing
   ``task2_study_closure.jsonl`` row for the study -- the latter makes a
   re-run of :func:`apply_tier` idempotent.
3. No edge for the study in the CURRENT ``task2_adjudication_queue.jsonl``
   -- a human queue edge, settled or not, keeps the study human material.
4. No reference in the FROZEN worklist snapshot carries a candidate PMID.
5. In the CURRENT (compacted) ``pmid_resolution_cache.jsonl``: (a) across
   EVERY row that matches the study's ``(pmcid, kind, study_id)`` --
   REGARDLESS of ``reference_index``, so a reference the cache has learned
   about AFTER the worklist was frozen still counts -- no row carries a
   non-empty ``resolved_pmid`` and no candidate on any row (of any method)
   carries a non-empty ``candidate_pmid``; (b) every reference named in the
   FROZEN worklist snapshot has a cache row, and that row carries >=1
   ``method == "doi"`` candidate, every one of which has
   ``reject_reason == "no PubMed hits"`` (and, by (a), an empty
   ``candidate_pmid``).
6. Every reference carries a non-blank DOI.
7. No ``study_worklist_discovery.jsonl`` row for the study with any
   candidate.

This module never calls the network -- it only reads the four already-durable
offline sources above (worklist, ledger, closures, queue) plus the resolution
and discovery caches, the same inputs ``tasks/process_study_worklist.py`` and
``tasks/task2_study_status.py`` already read for this issue. The resolution
cache is read at STUDY granularity, not per-reference (rule 5(a) above) --
``tasks/process_study_worklist.build_adjudication_queue`` only ever surfaces
candidates for references the FROZEN worklist snapshot already knows about,
so a reference the live cache has learned about since the freeze (a new
``reference_index`` for the same study) would otherwise never appear in the
adjudication queue at all, and a closure built while ignoring it could never
go stale via ``tasks/task2_study_status.effective_study_status`` either --
this module has to check the cache itself, study-wide, rather than lean on
the queue the way rule 3 does for already-known references. Writing follows
the SAME chokepoint every other
issue #17 writer uses -- ``tasks/task2_study_closure.append_closure`` -- so a
machine closure is indistinguishable on disk from a human one except for its
``adjudicated_by`` value (``"machine:doi-zero-hits"``, see
:data:`ADJUDICATED_BY`), which stays deliberately outside
``tasks/process_study_worklist.py``'s own ``_is_machine_owned`` vocabulary:
that function only ever gates ``Task2StudyWorklistEntry.adjudicated_by``
(a different file, a different field), and closures are never read by that
module at all (``tasks/process_study_worklist.py``'s own module docstring),
so a ``"machine:"``-prefixed closure cannot trip it.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, Optional

from cochrane_bench.corpus.manifest import read_jsonl
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    ReferenceResolution,
    Task2AdjudicationLedgerEntry,
    Task2AdjudicationQueueRow,
    Task2DiscoveryRow,
    Task2StudyClosure,
    Task2StudyWorklistEntry,
)
from cochrane_bench.tasks.discover_study_candidates import compact_discovery_rows
from cochrane_bench.tasks.resolve_task2_pmids import compact_resolution_rows
from cochrane_bench.tasks.task2_adjudication_ledger import load_ledger_entries
from cochrane_bench.tasks.task2_study_closure import append_closure, load_closures

StudyKey = tuple[str, str, str]  # (pmcid, kind, study_id)
ReferenceKey = tuple[str, str, str, int]  # (pmcid, kind, study_id, reference_index)

# The exact reject_reason resolve_task2_pmids.py's own DOI attempt (method
# "doi") writes for a live ESearch that returned zero hits -- see that
# module's `_attempt_doi`. Matched verbatim, not re-derived, so a future
# wording change there surfaces as a loud "everything skips" here rather
# than a silent drift.
DOI_ZERO_HITS_REASON = "no PubMed hits"

# Constants for the closure this module writes -- see module docstring and
# CLAUDE.md's dated Decisions entry for why these exact values.
CLOSURE_REASON = "no_verified_pmid"
CLOSURE_RATIONALE = (
    "PubMed DOI検索が0件で、他の検索手法でも候補PMIDなし（機械判定）"
)
SEARCH_ATTESTATIONS = ["PubMed DOI検索（機械、0件）"]
ADJUDICATED_BY = "machine:doi-zero-hits"


class SelectedStudy(NamedTuple):
    """One study machine-selected for closure -- just enough to print a
    dry-run table and to build the :class:`~cochrane_bench.schemas.Task2StudyClosure`
    row for it."""

    pmcid: str
    tier: str
    study_id: str
    kind: str
    dois: list[str]


# ---------------------------------------------------------------------------
# Grouping helpers -- same local-grouper convention
# ``tasks/process_study_worklist.py``'s own module docstring uses, kept local
# rather than imported (this module's own key shape, StudyKey, matches
# theirs, but re-exporting would tie two independently-evolving modules
# together for no benefit).
# ---------------------------------------------------------------------------
def _group_by_study(rows) -> dict[StudyKey, list]:
    grouped: dict[StudyKey, list] = {}
    for row in rows:
        grouped.setdefault((row.pmcid, row.kind, row.study_id), []).append(row)
    return grouped


# ---------------------------------------------------------------------------
# Pure selection -- no I/O.
# ---------------------------------------------------------------------------
def _study_cache_has_any_pmid(cache_rows_for_study: list[ReferenceResolution]) -> bool:
    """Rule 5(a): true if ANY cache row for this study -- across every
    ``reference_index``, not only the ones the frozen worklist snapshot
    knows about -- carries a non-empty ``resolved_pmid`` or any candidate
    with a non-empty ``candidate_pmid``. Checked once per study, before the
    per-reference rule 5(b)/6 loop below, so a reference the cache learned
    about AFTER the worklist was frozen still blocks machine closure (see
    module docstring)."""
    for row in cache_rows_for_study:
        if row.resolved_pmid:
            return True
        if any(candidate.candidate_pmid for candidate in row.candidates):
            return True
    return False


def _reference_skip_reason(
    ref, cache_by_reference: dict[ReferenceKey, ReferenceResolution], ref_key: ReferenceKey
) -> Optional[str]:
    """Rule 5(b) and rule 6, applied to ONE FROZEN reference. Returns
    ``None`` when this reference clears both; otherwise the skip-reason
    string naming which one it failed. Does NOT re-check for a non-empty
    ``candidate_pmid`` -- :func:`_study_cache_has_any_pmid` already covers
    that, study-wide, before this function is ever called (see
    :func:`select_studies`)."""
    if not (ref.doi or "").strip():
        return "missing_doi"
    cache_row = cache_by_reference.get(ref_key)
    if cache_row is None:
        return "missing_cache_row"
    doi_candidates = [c for c in cache_row.candidates if c.method == "doi"]
    if not doi_candidates:
        return "missing_doi_attempt"
    if any(
        candidate.candidate_pmid or candidate.reject_reason != DOI_ZERO_HITS_REASON
        for candidate in doi_candidates
    ):
        return "doi_attempt_not_zero_hits"
    return None


def select_studies(
    entries: list[Task2StudyWorklistEntry],
    ledger_rows: list[Task2AdjudicationLedgerEntry],
    closures: list[Task2StudyClosure],
    queue_rows: list[Task2AdjudicationQueueRow],
    cache_rows: list[ReferenceResolution],
    discovery_rows: list[Task2DiscoveryRow],
) -> tuple[list[SelectedStudy], dict[str, int]]:
    """Pure, whole-tier selection pass over the module docstring's seven
    rules. ``cache_rows``/``discovery_rows`` must already be compacted
    (``resolve_task2_pmids.compact_resolution_rows`` /
    ``discover_study_candidates.compact_discovery_rows``) -- this function
    does not compact them itself, matching ``tasks/process_study_worklist.py``'s
    own convention of compacting at the I/O boundary, not inside the pure
    pass.

    Returns ``(selected, skip_counts)``: ``selected`` in the same order as
    ``entries``; ``skip_counts`` keyed by the FIRST rule a skipped study
    failed (rules are checked in the module docstring's order 1..7, so a
    study failing several rules is counted only once, under the earliest)."""
    ledger_by_study = _group_by_study(ledger_rows)
    closure_by_study = _group_by_study(closures)
    queue_by_study = _group_by_study(queue_rows)
    discovery_by_study = _group_by_study(discovery_rows)
    cache_by_study = _group_by_study(cache_rows)
    cache_by_reference: dict[ReferenceKey, ReferenceResolution] = {
        (row.pmcid, row.kind, row.study_id, row.reference_index): row for row in cache_rows
    }

    selected: list[SelectedStudy] = []
    skip_counts: dict[str, int] = {}

    def _skip(reason: str) -> None:
        skip_counts[reason] = skip_counts.get(reason, 0) + 1

    for entry in entries:
        key: StudyKey = (entry.pmcid, entry.kind, entry.study_id)

        # Rule 1
        if entry.state != "pending" or entry.verified_pmids:
            _skip("not_pending_or_has_verified_pmids")
            continue
        # Rule 2
        if key in ledger_by_study:
            _skip("has_ledger_row")
            continue
        if key in closure_by_study:
            _skip("already_closed")
            continue
        # Rule 3
        if key in queue_by_study:
            _skip("has_adjudication_queue_edge")
            continue
        # Rule 4
        if any(ref.candidate_pmids for ref in entry.references):
            _skip("worklist_snapshot_has_candidate")
            continue

        # Rule 5(a): every cache row for this study, regardless of
        # reference_index -- catches a reference the live cache has learned
        # about since the worklist was frozen (module docstring).
        if _study_cache_has_any_pmid(cache_by_study.get(key, [])):
            _skip("cache_study_has_candidate_pmid")
            continue

        # Rule 5(b) and 6, per FROZEN reference -- first failure wins.
        reference_skip_reason: Optional[str] = None
        for ref in entry.references:
            ref_key: ReferenceKey = (entry.pmcid, entry.kind, entry.study_id, ref.reference_index)
            reference_skip_reason = _reference_skip_reason(ref, cache_by_reference, ref_key)
            if reference_skip_reason is not None:
                break
        if reference_skip_reason is not None:
            _skip(reference_skip_reason)
            continue

        # Rule 7
        if any(row.candidates for row in discovery_by_study.get(key, [])):
            _skip("has_discovery_candidate")
            continue

        dois = sorted({(ref.doi or "").strip() for ref in entry.references})
        selected.append(SelectedStudy(entry.pmcid, entry.tier, entry.study_id, entry.kind, dois))

    return selected, skip_counts


def build_closure(study: SelectedStudy) -> Task2StudyClosure:
    """One :class:`~cochrane_bench.schemas.Task2StudyClosure` for a selected
    study, using this module's own constants (module docstring). Always
    ``known_candidate_pmids=[]`` -- rule 3 guarantees the study has no
    adjudication-queue edge at selection time, the same fact
    ``review_app/app.py``'s ``post_adjudication_close`` stamps from a live
    queue read, so there is nothing to record here either. ``adjudicated_on``
    is left blank; :func:`~cochrane_bench.tasks.task2_study_closure.append_closure`
    is the sole chokepoint that stamps today's date, same as every other
    closure writer."""
    return Task2StudyClosure(
        pmcid=study.pmcid,
        tier=study.tier,
        study_id=study.study_id,
        kind=study.kind,
        reason=CLOSURE_REASON,
        rationale=CLOSURE_RATIONALE,
        search_attestations=list(SEARCH_ATTESTATIONS),
        known_candidate_pmids=[],
        adjudicated_by=ADJUDICATED_BY,
        adjudicated_on="",
    )


# ---------------------------------------------------------------------------
# I/O: load inputs, run the pure pass, and (apply_tier only) write.
# ---------------------------------------------------------------------------
def load_selection_inputs(tier: str, root: Optional[Path] = None) -> dict:
    """Load every input :func:`select_studies` needs for one tier. Read-only.
    Raises ``FileNotFoundError`` if the tier's worklist hasn't been frozen
    yet -- same guard and message shape as
    ``tasks/process_study_worklist.process_tier``, so the CLI's existing
    per-tier skip-with-a-pointer pattern applies unchanged."""
    paths = tier_paths(tier, root)
    worklist_path = paths["task2_study_worklist"]
    if not worklist_path.exists():
        raise FileNotFoundError(
            f"{worklist_path} does not exist -- run build-task2-study-worklist "
            f"--tier {tier} first"
        )
    entries = read_jsonl(worklist_path, Task2StudyWorklistEntry)
    ledger_rows = load_ledger_entries(tier, root)
    closures = load_closures(tier, root)
    queue_rows = read_jsonl(paths["task2_adjudication_queue"], Task2AdjudicationQueueRow)
    cache_rows = compact_resolution_rows(
        read_jsonl(paths["pmid_resolution_cache"], ReferenceResolution)
    )
    discovery_rows = compact_discovery_rows(
        read_jsonl(paths["study_worklist_discovery"], Task2DiscoveryRow)
    )
    return {
        "entries": entries,
        "ledger_rows": ledger_rows,
        "closures": closures,
        "queue_rows": queue_rows,
        "cache_rows": cache_rows,
        "discovery_rows": discovery_rows,
    }


def select_tier(tier: str, root: Optional[Path] = None) -> tuple[list[SelectedStudy], dict[str, int]]:
    """Load one tier's inputs and run :func:`select_studies` -- the DRY-RUN
    path; writes nothing."""
    inputs = load_selection_inputs(tier, root)
    return select_studies(
        inputs["entries"],
        inputs["ledger_rows"],
        inputs["closures"],
        inputs["queue_rows"],
        inputs["cache_rows"],
        inputs["discovery_rows"],
    )


def apply_tier(tier: str, root: Optional[Path] = None) -> dict:
    """Select one tier's studies and WRITE a
    :class:`~cochrane_bench.schemas.Task2StudyClosure` for each, via
    :func:`~cochrane_bench.tasks.task2_study_closure.append_closure` (the
    same chokepoint every other closure writer uses). A study already closed
    (rule 2) is never re-selected, so a second run is a no-op -- it simply
    re-counts that study under ``"already_closed"``.

    Returns a dict with ``"selected"`` (the studies just closed, in
    selection order) and ``"skip_counts"`` -- the same shape :func:`select_tier`
    implicitly returns, so the CLI can render both dry-run and ``--apply``
    output through one code path."""
    selected, skip_counts = select_tier(tier, root)
    for study in selected:
        append_closure(tier, build_closure(study), root)
    return {"selected": selected, "skip_counts": skip_counts}
