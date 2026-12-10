"""Task 2 enrichment (guide §7.2): attach PubMed title/abstract to each
included/excluded PMID so a screening dataset can be produced.

A model is scored on Task 2 by screening these bibliographic records into
include/exclude from the review's search strategy. This module turns the
PMID-only :class:`Task2Gold` into a title/abstract-bearing
:class:`ScreeningDataset`.

The fetch is network-dependent (NCBI EFetch), so the orchestrator takes an
injectable ``fetch_fn`` -- the pure builder :func:`build_screening_dataset` needs
no network and is what the tests exercise. Screening datasets are **never
exported, in EITHER tier** (see ``release/export.py``'s module docstring, rule
1, which points back here as the authority for why): they embed PubMed
title/abstract text whose copyright sits with each article's publisher, not
Cochrane, regardless of the review's own licence. Both tiers' datasets land
under ``data/processed/{tier}/gold/task2_screening.jsonl``; the NC-tier copy
also happens to sit under the gitignored ``data/processed/cc-by-nc/`` tree
like the rest of NC, but that is incidental -- the reason neither tier's
dataset ships is the embedded copyrighted text, not version-control status.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import requests

from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.data_io.pubmed_client import efetch_by_pmids
from cochrane_bench.paths import resolve_tiers, tier_paths
from cochrane_bench.schemas import (
    ArticleRecord,
    ScreeningDataset,
    ScreeningRecord,
    Task2Gold,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES

logger = logging.getLogger(__name__)

SCREENING_FILE = "task2_screening.jsonl"


def build_screening_dataset(
    gold: Task2Gold, records_by_pmid: dict[str, ArticleRecord]
) -> ScreeningDataset:
    """Pure transformation: pair each included/excluded PMID with its fetched
    PubMed record. PMIDs with no record are listed in ``unresolved_pmids``.
    Deterministic and network-free (all fetching happens in the orchestrator).

    A PMID present in BOTH ``included_pmids`` and ``excluded_pmids`` is
    normally impossible in gold built through ``tasks/build_gold.py``'s
    Phase D any more: ``tasks/task2_label_conflicts.resolve_task2_label_conflicts``
    resolves every such conflict to one label before gold is written, and
    records the resolution in ``gold.label_conflicts`` (see
    ``schemas.Task2LabelConflict``, owner decision 2026-09-22). For a PMID
    resolved that way, this function emits exactly ONE ``ScreeningRecord``
    under its ``resolved_label``, with ``label_conflict_kind`` and
    ``conflicting_study_ids`` filled from the opposite side's pre-resolution
    study ids -- it is NOT skipped or listed in ``ambiguous_label_pmids``.

    The old "skip and list in ``ambiguous_label_pmids``" path still exists,
    for a PMID that is in both label sets but has NO corresponding
    ``Task2LabelConflict`` row -- i.e. a conflict ``resolve_task2_label_conflicts``
    never saw (gold built before this feature existed, or a future producer
    of ``Task2Gold`` that doesn't call it). It should be empty for any gold
    built through the current ``build-gold`` pipeline.

    Excluded PMIDs are additionally annotated with ``exclusion_reason`` from
    ``gold.excluded_reasons`` when exactly one distinct reason resolves to
    that PMID; PMIDs with more than one conflicting reason are left with
    ``exclusion_reason=""`` and listed in ``ambiguous_reason_pmids``."""
    dupe_pmids = set(gold.included_pmids) & set(gold.excluded_pmids)
    conflict_by_pmid = {c.pmid: c for c in gold.label_conflicts}
    unhandled_dupe_pmids = dupe_pmids - set(conflict_by_pmid)

    reasons_by_pmid: dict[str, set[str]] = {}
    for excluded_reason in gold.excluded_reasons:
        if not excluded_reason.reason:
            continue
        for pmid in excluded_reason.pmids:
            reasons_by_pmid.setdefault(pmid, set()).add(excluded_reason.reason)

    records: list[ScreeningRecord] = []
    unresolved: list[str] = []
    ambiguous_reason_pmids: set[str] = set()
    seen_conflict_pmids: set[str] = set()
    for label, pmids in (
        ("included", gold.included_pmids),
        ("excluded", gold.excluded_pmids),
    ):
        for pmid in pmids:
            conflict = conflict_by_pmid.get(pmid)
            if conflict is not None:
                # Emitted exactly once, under its resolved_label. Gold built
                # through resolve_task2_label_conflicts already dropped this
                # pmid from the LOSING side's list, so only one of the two
                # (label, pmids) passes above will ever reach this pmid at
                # all -- but the guard below is kept defensive (skip the
                # wrong-label pass, de-dupe the matching one) in case a
                # caller hands in a gold where the pmid is still, or again,
                # present in both lists.
                if label != conflict.resolved_label or pmid in seen_conflict_pmids:
                    continue
                seen_conflict_pmids.add(pmid)
            elif pmid in unhandled_dupe_pmids:
                continue
            art = records_by_pmid.get(pmid)
            if art is None:
                unresolved.append(pmid)
                continue
            exclusion_reason = ""
            if label == "excluded":
                reasons = reasons_by_pmid.get(pmid, set())
                if len(reasons) == 1:
                    exclusion_reason = next(iter(reasons))
                elif len(reasons) > 1:
                    ambiguous_reason_pmids.add(pmid)
            label_conflict_kind = ""
            conflicting_study_ids: list[str] = []
            if conflict is not None:
                label_conflict_kind = conflict.kind
                conflicting_study_ids = (
                    conflict.excluded_study_ids
                    if conflict.resolved_label == "included"
                    else conflict.included_study_ids
                )
            records.append(
                ScreeningRecord(
                    pmid=pmid,
                    title=art.title,
                    abstract=art.abstract,
                    label=label,  # type: ignore[arg-type]
                    exclusion_reason=exclusion_reason,
                    label_conflict_kind=label_conflict_kind,
                    conflicting_study_ids=conflicting_study_ids,
                )
            )
    return ScreeningDataset(
        pmcid=gold.pmcid,
        tier=gold.tier,
        cochrane_id=gold.cochrane_id,
        records=records,
        unresolved_pmids=unresolved,
        ambiguous_label_pmids=sorted(unhandled_dupe_pmids),
        ambiguous_reason_pmids=sorted(ambiguous_reason_pmids),
    )


def enrich_tier_screening(
    settings: Settings,
    tier: str,
    session: Optional[requests.Session] = None,
    fetch_fn: Callable[..., list[ArticleRecord]] = efetch_by_pmids,
) -> dict[str, int]:
    """Fetch PubMed metadata for every Task2 PMID in a tier and write the
    screening dataset to ``data/processed/{tier}/gold/task2_screening.jsonl``.

    One batched EFetch pass over the tier's *unique* PMIDs (not per-review), so
    a PMID shared across reviews is fetched once. Returns
    ``{'reviews', 'records', 'unresolved'}`` counts."""
    paths = tier_paths(tier)
    gold_path = paths["gold"] / GOLD_FILES["task2"]
    golds = read_jsonl(gold_path, Task2Gold)

    all_pmids: list[str] = []
    seen: set[str] = set()
    for g in golds:
        for pmid in [*g.included_pmids, *g.excluded_pmids]:
            if pmid not in seen:
                seen.add(pmid)
                all_pmids.append(pmid)

    logger.info("tier %s: fetching %d unique PMIDs", tier, len(all_pmids))
    records = (
        fetch_fn(
            all_pmids,
            email=settings.pubmed_email,
            api_key=settings.pubmed_api_key,
            api_delay=settings.effective_api_delay,
            session=session,
        )
        if all_pmids
        else []
    )
    records_by_pmid = {r.pmid: r for r in records}

    datasets = [build_screening_dataset(g, records_by_pmid) for g in golds]
    write_jsonl(paths["gold"] / SCREENING_FILE, datasets)

    return {
        "reviews": len(datasets),
        "records": sum(len(d.records) for d in datasets),
        "unresolved": sum(len(d.unresolved_pmids) for d in datasets),
    }


def enrich_screening(
    settings: Settings,
    tier: str = "all",
    session: Optional[requests.Session] = None,
    fetch_fn: Callable[..., list[ArticleRecord]] = efetch_by_pmids,
) -> dict[str, dict[str, int]]:
    return {
        t: enrich_tier_screening(settings, t, session=session, fetch_fn=fetch_fn)
        for t in resolve_tiers(tier)
    }
