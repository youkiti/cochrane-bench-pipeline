"""Issue #17 study-level chunk B: network candidate DISCOVERY for the frozen
study worklist (``tasks/task2_study_worklist.py``).

``resolve-task2-pmids`` (``tasks/resolve_task2_pmids.py``) exhausts a
year-anchored (or year-corroborated) pipeline before giving up on a
reference. A reference whose source citation carries a WRONG or MISSING year
can defeat every one of those methods even when its title/author are
perfectly intact -- ``title_year``/``title_words`` both AND a ``[pdat]``
clause onto their query whenever a year is present, and even the year-less
branches still lean on other corroboration. This module runs the one search
those methods never try: a plain title+first-author search with **no year
term anywhere**, against every still-unresolved reference of a
``pending``/``candidate_found`` worklist study.

Deliberately narrow in scope, per a 2026-08-30 measurement (reported in
issue #17): probing one stratum-A DOI from each of 20 distinct reviews
(both tiers) against PubMed's untagged/[LID] DOI search AND OpenAlex's
DOI->PMID mapping found zero hits either way -- the stratum's DOIs are
conference-abstract DOIs and non-indexed regional journals, not
recoverable through any identifier route. The one route that DOES have value is
title+author discovery, which is what this module does; it does not attempt
a DOI-based search at all.

**NEVER auto-adopts a candidate.** Every row this module writes is triage
material for a human -- ``verify_candidate`` (``tasks/resolve_task2_pmids.py``,
imported here UNMODIFIED, never re-implemented) is run purely as a priority
signal (``Task2DiscoveryCandidate.verify_accepted``), not as an acceptance
gate. ``tasks/process_study_worklist.py`` folds every candidate this module
finds -- accepted or not -- into ``task2_adjudication_queue.jsonl`` for a
human to work through. A loosened *search* must never become a loosened
*match* (CLAUDE.md) -- this module loosens only the search (no year term);
the matching rule stays exactly what ``resolve-task2-pmids`` already uses.

CLAUDE.md's "never record 'this reference is not in PubMed' because a search
came back empty" governs ``Task2DiscoveryRow.outcome`` the same way it
governs ``ReferenceResolution.unresolved_reason`` elsewhere in this repo --
see that field's docstring in ``schemas.py`` for the three-way
``candidates_found``/``no_hits``/``query_too_broad`` split and what each
does and does not claim.

Incremental persistence (CLAUDE.md network-loop rules): one
``append_jsonl`` per reference, immediately after that reference's discovery
attempt completes -- a crash mid-run loses at most the reference in flight.
Resume is BY REFERENCE, not by file presence: a reference whose discovery
cache row already carries the CURRENT ``DISCOVERY_QUERY_VERSION`` is skipped
outright (unless ``--refresh``), which is what makes this module's own
``--limit`` genuinely chunk-resumable in a way ``resolve-task2-pmids``'s own
``--limit`` for stale ``unresolved`` rows is not (that command's own
docstring: "an indeterminate ... run re-spend[s] the budget on every run
instead of advancing" -- this module's per-reference cache avoids exactly
that). A transient network failure (a raised exception from
``esearch_bounded``/EFetch, after their own internal retries are exhausted)
propagates uncaught -- the in-flight reference's row is simply never written,
and is retried whole on the next run. Never record a transient miss as a
negative "no_hits" outcome.
"""

from __future__ import annotations

import datetime as _dt
import logging
from typing import Optional

import requests

from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl
from cochrane_bench.data_io.pubmed_client import esearch_bounded
from cochrane_bench.paths import resolve_tiers, tier_paths
from cochrane_bench.schemas import (
    ArticleRecord,
    PackageReferenceEvidence,
    ReferenceResolution,
    Task2DiscoveryCandidate,
    Task2DiscoveryRow,
    Task2StudyClosure,
    Task2StudyWorklistEntry,
    Task2WorklistReference,
)
from cochrane_bench.tasks.resolve_task2_pmids import (
    _fetch_missing_records,
    _first_author_surname,
    _title_words_stages,
    compact_resolution_rows,
    verify_candidate,
)
from cochrane_bench.tasks.task2_study_closure import dedupe_closures

logger = logging.getLogger(__name__)

# Bumped whenever the query-building STRATEGY below changes materially (new
# query shape, different hit cap, different word-selection rule) -- see
# Task2DiscoveryRow's docstring. A row computed under an older version is
# treated as stale and re-attempted even without --refresh.
DISCOVERY_QUERY_VERSION = 1

# Same reasoning/value as _TITLE_WORDS_MAX_HITS /
# _BIBLIOGRAPHIC_SEARCH_MAX_HITS in resolve_task2_pmids.py: a generic-enough
# title+author query can still match broadly, so results above this cap are
# treated as "too broad to safely EFetch-verify", never paged through or
# fetched.
_DISCOVERY_MAX_HITS = 50

# The states worth spending a discovery search on -- a study already
# resolved_* (via cache or ledger) or a human-only terminal state
# (no_verified_pmid/ambiguous/insufficient_metadata) needs no more candidate
# generation. NOTE: a study a human has since CLOSED via
# task2_study_closure.jsonl (schemas.Task2StudyClosure) is NOT reflected
# here at all -- a closure is deliberately never folded back into this
# worklist row's own `state` (see that model's docstring). Unlike the
# states above, a closure is deliberately NOT an additional filter here
# either (2026-08-31 fix, issue #17 owner review): discovery is the ONLY
# mechanism that can ever surface a NEW candidate for an already-closed
# study, and `closure_stale` (tasks/task2_study_status.py) exists
# specifically to detect that new candidate once it lands in the queue.
# Gating discovery on closure would permanently wall off the one input
# `closure_stale` depends on -- a bump of DISCOVERY_QUERY_VERSION or an
# explicit --refresh could then never re-open a `no_verified_pmid` closure
# again, no matter how the search logic improves. The ordinary per-
# reference resume rule below (same query_version, no --refresh -> skipped)
# already avoids re-searching a closed study's already-tried references in
# the steady state, so removing the closure gate costs nothing there.
_ELIGIBLE_STATES = frozenset({"pending", "candidate_found"})

# proposed_by_methods label this module's candidates carry into
# tasks/process_study_worklist.build_adjudication_queue -- distinct from
# every _METHOD_ORDER value in resolve_task2_pmids.py (never collides with a
# real resolution method name).
DISCOVERY_METHOD_LABEL = "discovery:title_author_noyear"


# ---------------------------------------------------------------------------
# Row-identity compaction -- same convention as
# resolve_task2_pmids.compact_resolution_rows (see that function's docstring
# for the full rationale: last-wins, first-seen order preserved, a reader-side
# safety net independent of how carefully the writer avoids duplicates).
# ---------------------------------------------------------------------------
def compact_discovery_rows(rows: list[Task2DiscoveryRow]) -> list[Task2DiscoveryRow]:
    """Collapse ``rows`` to one row per reference identity
    (``pmcid``/``study_id``/``kind``/``reference_index``), keeping the LAST
    row seen for each identity. Pure and offline; safe to call on an
    already-compact list."""
    by_identity: dict[tuple[str, str, str, int], Task2DiscoveryRow] = {}
    for row in rows:
        by_identity[(row.pmcid, row.study_id, row.kind, row.reference_index)] = row
    return list(by_identity.values())


# ---------------------------------------------------------------------------
# Eligibility + query construction -- pure, no I/O.
# ---------------------------------------------------------------------------
def _is_reference_eligible(ref: Task2WorklistReference) -> tuple[bool, str]:
    """``(eligible, first_author_surname)`` -- title and authors must both be
    non-empty AND yield a non-empty first-author surname (see
    ``_first_author_surname``); every discovery query below is anchored on
    that surname, so a reference with authors but no extractable surname has
    nothing this method's queries can use."""
    if not ref.title.strip() or not ref.authors:
        return False, ""
    surname = _first_author_surname(ref.authors)
    return bool(surname), surname


def _build_discovery_queries(title: str, surname: str) -> list[str]:
    """Ordered list of ESearch terms this method tries for one reference --
    deliberately NO year term in any of them (the entire reason this module
    exists; see the module docstring). First the exact title phrase ANDed
    with the first author's surname; then, only as a fallback if that finds
    nothing, each staged AND-of-title-words query
    (``resolve_task2_pmids._title_words_stages`` -- reused, not
    reimplemented, so this module's word-selection/complementary-subset logic
    never drifts from the one ``resolve-task2-pmids`` itself uses) ANDed with
    the same surname. Every term shares the ``[Title]``/``[Author]`` field
    tags ``_attempt_title_words`` already uses (``[Author]`` is PubMed's tag
    alias for ``[au]``)."""
    queries = [f'"{title}"[Title] AND {surname}[Author]']
    for words in _title_words_stages(title):
        word_terms = " AND ".join(f"{w}[Title]" for w in words)
        queries.append(f"{word_terms} AND {surname}[Author]")
    return queries


def _reference_to_package_evidence(ref: Task2WorklistReference) -> PackageReferenceEvidence:
    """Adapt a frozen ``Task2WorklistReference`` into the
    ``PackageReferenceEvidence`` shape ``verify_candidate`` (imported
    UNMODIFIED from ``resolve_task2_pmids``) expects. Every field
    ``verify_candidate`` actually reads (doi/title/authors/pub_year/source/
    volume/pages) exists on both models under the identical name -- this is a
    pure field copy, never a re-derivation."""
    return PackageReferenceEvidence(
        reference_type=ref.reference_type,
        authors=list(ref.authors),
        title=ref.title,
        source=ref.source,
        pub_year=ref.pub_year,
        volume=ref.volume,
        issue=ref.issue,
        pages=ref.pages,
        doi=ref.doi,
    )


def _run_discovery_queries(
    ref: Task2WorklistReference,
    surname: str,
    email: str,
    api_key: Optional[str],
    search_delay: float,
    session: Optional[requests.Session],
) -> tuple[str, list[str], list[str]]:
    """Try ``_build_discovery_queries``'s terms in order, stopping at the
    FIRST that returns 1..``_DISCOVERY_MAX_HITS`` hits. Returns ``(outcome,
    queries_tried, pmids)`` -- ``pmids`` is only ever non-empty when
    ``outcome == "candidates_found"``.

    An over-cap query does not stop the loop (the next, narrower fallback
    stage may still resolve it) -- but IS remembered, so a row where every
    query either found nothing or was too broad to check is reported as
    ``"query_too_broad"`` rather than being folded into ``"no_hits"``: unlike
    a genuine zero-hit query, an over-cap query never actually looked at its
    results (CLAUDE.md-style distinction -- see ``Task2DiscoveryRow``'s
    docstring)."""
    queries_tried: list[str] = []
    saw_over_cap = False
    for term in _build_discovery_queries(ref.title, surname):
        queries_tried.append(term)
        count, pmids = esearch_bounded(
            term,
            email=email,
            api_key=api_key,
            api_delay=search_delay,
            session=session,
            max_ids=_DISCOVERY_MAX_HITS,
        )
        if count > _DISCOVERY_MAX_HITS:
            saw_over_cap = True
            continue
        if count > 0:
            return "candidates_found", queries_tried, pmids
    return ("query_too_broad" if saw_over_cap else "no_hits"), queries_tried, []


def _discover_reference(
    pmcid: str,
    tier: str,
    study_id: str,
    kind: str,
    ref: Task2WorklistReference,
    surname: str,
    email: str,
    api_key: Optional[str],
    search_delay: float,
    efetch_delay: float,
    session: Optional[requests.Session],
    record_cache: dict[str, ArticleRecord],
    record_cache_path,
) -> Task2DiscoveryRow:
    """Run discovery for one reference and return its (not-yet-persisted)
    ``Task2DiscoveryRow``. EFetches (and caches, via the SAME shared
    ``efetch_record_cache.jsonl`` ``resolve-task2-pmids`` uses --
    ``_fetch_missing_records`` is reused unmodified, including its
    double-fetch guard) only the PMIDs a successful query actually found, then
    runs each through the unmodified ``verify_candidate`` purely as a
    priority signal -- see the module docstring."""
    outcome, queries_tried, pmids = _run_discovery_queries(
        ref, surname, email, api_key, search_delay, session
    )
    candidates: list[Task2DiscoveryCandidate] = []
    if outcome == "candidates_found":
        _fetch_missing_records(pmids, record_cache, record_cache_path, email, api_key, efetch_delay, session)
        package_ref = _reference_to_package_evidence(ref)
        for pmid in pmids:
            record = record_cache.get(pmid)
            if record is None:
                candidates.append(
                    Task2DiscoveryCandidate(
                        pmid=pmid, verify_accepted=False, reject_reason="PMID not found via EFetch"
                    )
                )
                continue
            accepted = verify_candidate(record, package_ref, bibliographic_match=False)
            candidates.append(
                Task2DiscoveryCandidate(
                    pmid=pmid,
                    verify_accepted=accepted,
                    reject_reason=(
                        "" if accepted else "EFetch record did not match reference (DOI/year/author/title)"
                    ),
                )
            )

    return Task2DiscoveryRow(
        pmcid=pmcid,
        tier=tier,  # type: ignore[arg-type]
        study_id=study_id,
        kind=kind,  # type: ignore[arg-type]
        reference_index=ref.reference_index,
        query_version=DISCOVERY_QUERY_VERSION,
        searched_on=_dt.date.today().isoformat(),
        outcome=outcome,  # type: ignore[arg-type]
        queries=queries_tried,
        candidates=candidates,
    )


# ---------------------------------------------------------------------------
# Orchestrator -- I/O + incremental persistence.
# ---------------------------------------------------------------------------
def discover_tier_candidates(
    settings: Settings,
    tier: str,
    session: Optional[requests.Session] = None,
    limit: Optional[int] = None,
    refresh: bool = False,
) -> dict[str, int]:
    """Run discovery over one tier's frozen worklist. Raises
    ``FileNotFoundError`` if the tier's worklist hasn't been frozen yet (run
    ``build-task2-study-worklist`` first) -- same defensive contract as
    ``tasks/process_study_worklist.process_tier``; the CLI itself pre-checks
    this so ``--tier all`` can skip just this one tier with a clear message.

    ``limit`` bounds the number of NEW (non-cache-hit) discovery ATTEMPTS
    this call makes -- genuinely chunk-resumable (see module docstring): a
    reference left unattempted this run because the budget ran out is simply
    picked up by a later call, at zero extra network cost, because nothing
    about it was written yet."""
    paths = tier_paths(tier)
    worklist_path = paths["task2_study_worklist"]
    if not worklist_path.exists():
        raise FileNotFoundError(
            f"{worklist_path} does not exist -- run build-task2-study-worklist "
            f"--tier {tier} first"
        )

    entries = read_jsonl(worklist_path, Task2StudyWorklistEntry)
    cache_rows = compact_resolution_rows(
        read_jsonl(paths["pmid_resolution_cache"], ReferenceResolution)
    )
    resolved_keys = {
        (row.pmcid, row.study_id, row.kind, row.reference_index)
        for row in cache_rows
        if row.status == "resolved"
    }
    # Issue #17 study-level closure (schemas.Task2StudyClosure): loaded here
    # NOT to gate which references get searched (see _ELIGIBLE_STATES's own
    # comment above for why a closure must never do that) -- purely so the
    # `closed_study_references_searched` stat below can tell an operator
    # when a closure actually became re-evaluation material.
    closed_keys = {
        (c.pmcid, c.kind, c.study_id)
        for c in dedupe_closures(read_jsonl(paths["task2_study_closure"], Task2StudyClosure))
    }

    discovery_path = paths["study_worklist_discovery"]
    existing_index: dict[tuple[str, str, str, int], Task2DiscoveryRow] = {
        (row.pmcid, row.study_id, row.kind, row.reference_index): row
        for row in compact_discovery_rows(read_jsonl(discovery_path, Task2DiscoveryRow))
    }

    record_cache_path = paths["efetch_record_cache"]
    record_cache: dict[str, ArticleRecord] = {
        r.pmid: r for r in read_jsonl(record_cache_path, ArticleRecord)
    }

    session = session or requests.Session()
    search_delay = settings.effective_api_delay
    efetch_delay = settings.effective_api_delay

    stats: dict[str, int] = {
        "eligible_references": 0,
        "skipped_already_run": 0,
        "candidates_found": 0,
        "no_hits": 0,
        "query_too_broad": 0,
        "candidate_pmids_found": 0,
        "verify_accepted": 0,
        # References this run actually searched (not just skipped by the
        # ordinary resume rule) that belong to a CLOSED study -- an
        # operator-visible signal that a closure became re-evaluation
        # material this run (see closed_keys' own comment above).
        "closed_study_references_searched": 0,
    }

    attempted = 0
    for entry in entries:
        if entry.state not in _ELIGIBLE_STATES:
            continue
        for ref in entry.references:
            key = (entry.pmcid, entry.study_id, entry.kind, ref.reference_index)
            if key in resolved_keys:
                continue
            eligible, surname = _is_reference_eligible(ref)
            if not eligible:
                continue
            stats["eligible_references"] += 1

            existing = existing_index.get(key)
            if existing is not None and not refresh and existing.query_version == DISCOVERY_QUERY_VERSION:
                stats["skipped_already_run"] += 1
                continue

            if limit is not None and attempted >= limit:
                # Budget spent -- leave this (and every later) reference for a
                # future run. Nothing written for it, so resume costs nothing.
                continue

            row = _discover_reference(
                entry.pmcid,
                entry.tier,
                entry.study_id,
                entry.kind,
                ref,
                surname,
                settings.pubmed_email,
                settings.pubmed_api_key,
                search_delay,
                efetch_delay,
                session,
                record_cache,
                record_cache_path,
            )
            append_jsonl(discovery_path, row)
            existing_index[key] = row
            attempted += 1
            if (entry.pmcid, entry.kind, entry.study_id) in closed_keys:
                stats["closed_study_references_searched"] += 1

            stats[row.outcome] += 1
            stats["candidate_pmids_found"] += len(row.candidates)
            stats["verify_accepted"] += sum(1 for c in row.candidates if c.verify_accepted)
            logger.info(
                "discover-study-candidates: %s/%s/%s ref %d -> %s (%d candidates)",
                entry.pmcid,
                entry.kind,
                entry.study_id,
                ref.reference_index,
                row.outcome,
                len(row.candidates),
            )

    return stats


def discover_task2_candidates(
    settings: Settings,
    tier: str = "all",
    session: Optional[requests.Session] = None,
    limit: Optional[int] = None,
    refresh: bool = False,
) -> dict[str, dict[str, int]]:
    """``--tier all`` fan-out, mirroring ``resolve_task2_pmids``'s own plural
    wrapper. Callers that need to skip a tier with a friendly message instead
    of raising (the CLI) should call :func:`discover_tier_candidates` per
    tier directly -- see ``cli/main.py``'s ``discover-study-candidates``
    command, which follows ``process-study-worklist``'s pre-check style
    rather than this function's raise-on-missing-worklist behaviour."""
    return {
        t: discover_tier_candidates(settings, t, session=session, limit=limit, refresh=refresh)
        for t in resolve_tiers(tier)
    }
