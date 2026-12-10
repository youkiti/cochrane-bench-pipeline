"""Owner decision 2026-09-29: close candidate-free studies whose cited
versions all come from owner-listed unindexed sources or have a positive
structural determination that they are not journal publications.

Offline selection checks these rules in order, counting only the first failure:
1. The frozen worklist state is pending and verified_pmids is empty.
2. There is no ledger row and no existing closure for the study.
3. There is no current adjudication-queue edge for the study.
4. No frozen reference carries candidate_pmids.
5. No cache row for (pmcid, kind, study_id), regardless of reference_index,
   carries a resolved_pmid or any non-empty candidate_pmid.
6. At least one frozen reference exists, and every reference's stripped source
   exactly matches a source loaded from the unindexed_sources correction data
   for that tier, or its unresolved_reason is a positive
   structural determination in POSITIVE_UNRESOLVED_REASONS.
7. No discovery row for the study carries any candidate.

The source list is explicit, case-sensitive, and never a fuzzy match or a
threshold. Closures are written only through append_closure; an existing
closure prevents selection on a subsequent run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, NamedTuple, Optional

from cochrane_bench.corrections_data import load_list
from cochrane_bench.schemas import (
    ReferenceResolution,
    Task2AdjudicationLedgerEntry,
    Task2AdjudicationQueueRow,
    Task2DiscoveryRow,
    Task2StudyClosure,
    Task2StudyWorklistEntry,
)
from cochrane_bench.tasks.doi_zero_closure import (
    _study_cache_has_any_pmid,
    load_selection_inputs,
)
from cochrane_bench.tasks.task2_study_closure import append_closure

StudyKey = tuple[str, str, str]  # (pmcid, kind, study_id)

NOT_A_JOURNAL = "not_a_journal"
NOT_INDEXED_JOURNAL = "not_indexed_journal"
CLOSURE_REASON = "no_verified_pmid"
CLOSURE_RATIONALE = "引用元がすべてPubMed未収載誌または雑誌でない出典（機械判定）"
SEARCH_ATTESTATIONS = ["雑誌名のPubMed [Journal] 照合・NLM Catalog 照合（機械、未収載）"]
ADJUDICATED_BY = "machine:unindexed-source"
POSITIVE_UNRESOLVED_REASONS = frozenset({"registry_record", "non_journal_version", "preprint_version"})


def load_unindexed_sources(tier, *, root=None) -> dict[str, str]:
    sources = {}
    for entry in load_list("unindexed_sources", root=root, tier=tier):
        value = entry["value"]
        if not isinstance(value, dict):
            raise ValueError("unindexed_sources: value must be a dict")
        for source, kind in value.items():
            if not isinstance(source, str):
                raise ValueError("unindexed_sources: source must be a string")
            if not source.strip() or source != source.strip():
                # Rule 6 compares stripped reference sources, so a blank key would
                # match a missing source and a padded key could never match.
                raise ValueError(f"unindexed_sources: source must be non-blank and stripped: {source!r}")
            if kind not in (NOT_A_JOURNAL, NOT_INDEXED_JOURNAL):
                raise ValueError(f"unindexed_sources: invalid kind for {source!r}")
            if sources.get(source, kind) != kind:
                # One source may be listed under several reviews, but always as the same kind.
                raise ValueError(f"unindexed_sources: conflicting kinds for {source!r}")
            sources[source] = kind
    return sources


class SelectedStudy(NamedTuple):
    """One selected study, with its unique non-empty stripped sources."""

    pmcid: str
    tier: str
    study_id: str
    kind: str
    sources: list[str]


def _group_by_study(rows) -> dict[StudyKey, list]:
    grouped: dict[StudyKey, list] = {}
    for row in rows:
        grouped.setdefault((row.pmcid, row.kind, row.study_id), []).append(row)
    return grouped


def select_studies(
    entries: list[Task2StudyWorklistEntry],
    ledger_rows: list[Task2AdjudicationLedgerEntry],
    closures: list[Task2StudyClosure],
    queue_rows: list[Task2AdjudicationQueueRow],
    cache_rows: list[ReferenceResolution],
    discovery_rows: list[Task2DiscoveryRow],
    *,
    unindexed_sources: Mapping[str, str],
) -> tuple[list[SelectedStudy], dict[str, int]]:
    """Pure selection in entry order; each skip counts its first failed rule.

    Cache and discovery inputs are compacted at the loading boundary.
    """
    ledger_by_study = _group_by_study(ledger_rows)
    closure_by_study = _group_by_study(closures)
    queue_by_study = _group_by_study(queue_rows)
    cache_by_study = _group_by_study(cache_rows)
    discovery_by_study = _group_by_study(discovery_rows)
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
        # Rule 5: study-wide, including references absent from the snapshot.
        if _study_cache_has_any_pmid(cache_by_study.get(key, [])):
            _skip("cache_study_has_candidate_pmid")
            continue
        # Rule 6
        if not entry.references:
            _skip("no_references")
            continue
        if any(
            ref.source.strip() not in unindexed_sources
            and ref.unresolved_reason not in POSITIVE_UNRESOLVED_REASONS
            for ref in entry.references
        ):
            _skip("source_not_listed")
            continue
        # Rule 7
        if any(row.candidates for row in discovery_by_study.get(key, [])):
            _skip("has_discovery_candidate")
            continue

        sources = sorted({ref.source.strip() for ref in entry.references if ref.source.strip()})
        selected.append(SelectedStudy(entry.pmcid, entry.tier, entry.study_id, entry.kind, sources))

    return selected, skip_counts


def build_closure(study: SelectedStudy) -> Task2StudyClosure:
    """Build a closure; append_closure stamps its blank adjudication date."""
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


def select_tier(
    tier: str, root: Optional[Path] = None, corrections_root: Optional[Path] = None,
) -> tuple[list[SelectedStudy], dict[str, int]]:
    """Load one tier and select studies without writing anything."""
    return select_studies(
        **load_selection_inputs(tier, root),
        unindexed_sources=load_unindexed_sources(tier, root=corrections_root),
    )


def apply_tier(
    tier: str, root: Optional[Path] = None, corrections_root: Optional[Path] = None,
) -> dict:
    """Write selected closures via append_closure; repeated application is a no-op."""
    selected, skip_counts = select_tier(tier, root, corrections_root)
    for study in selected:
        append_closure(tier, build_closure(study), root)
    return {"selected": selected, "skip_counts": skip_counts}
