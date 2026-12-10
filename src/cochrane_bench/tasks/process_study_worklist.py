"""Issue #17 study-level chunk A: update the frozen study worklist's
adjudication STATE offline, and regenerate the human-adjudication queue.

Two things this module does, both entirely offline/deterministic (no
network, ever):

1. **State update** (:func:`update_worklist_entries` / :func:`process_tier`):
   re-derive each ``Task2StudyWorklistEntry``'s ``state``/``verified_pmids``/
   ``rationale``/``adjudicated_by``/``adjudicated_on`` from the CURRENT
   ``pmid_resolution_cache.jsonl`` and ``task2_adjudication_ledger.jsonl``,
   monotonically and idempotently, and write the result back to
   ``data/processed/{tier}/task2_study_worklist.jsonl``. A row a human (or a
   prior machine pass under a *different* attribution) already adjudicated
   is left byte-for-byte untouched -- see :func:`_is_machine_owned` -- with
   **one exception**: a study that has >=1 ``task2_adjudication_ledger.jsonl``
   entry is always re-derived from the ledger, regardless of who last touched
   the worklist row. The ledger is itself the append-only human record (the
   architectural authority), it only ever contributes a ``verified_pmids``
   union, and the monotonicity guard (:data:`_STATE_RANK`) still applies --
   so a *second* ledger entry for a study a human already adjudicated once
   can still reach the worklist row on a later run instead of being locked
   out for good (2026-08-30, issue #17 review point 2).

2. **Adjudication queue** (:func:`build_adjudication_queue`): rebuild
   ``data/processed/{tier}/task2_adjudication_queue.jsonl`` from scratch --
   one row per still-unresolved ``(study, reference, candidate PMID)`` edge
   (``schemas.Task2AdjudicationQueueRow``), for a human to work through. This
   file is always fully regenerated, never hand-edited; a human's decision
   goes to ``task2_adjudication_ledger.jsonl`` instead, which step 1 above
   folds back into the worklist on the NEXT run.

CLAUDE.md's "never record 'this reference is not in PubMed' because a search
came back empty" governs this module as much as it governs
``resolve_task2_pmids.py``: nothing here EVER derives ``no_verified_pmid`` or
``insufficient_metadata`` -- both are human-only terminal states reached
solely by a person writing the worklist row directly (which then also stamps
``adjudicated_by`` with their own name, taking the row out of this module's
reach for good, per :func:`_is_machine_owned`).

A third candidate source (issue #17 study-level chunk B, still entirely
offline here -- the network call lives in
``tasks/discover_study_candidates.py``): both functions above ALSO read
``data/interim/{tier}/study_worklist_discovery.jsonl`` when it exists.
Step 1 lets a discovery candidate push a study from ``pending`` to
``candidate_found`` (never further -- discovery is triage material only,
never an auto-adopt source, see that module's docstring); step 2 folds every
discovery candidate into the adjudication queue alongside the resolution
cache's own, tagged with
``discover_study_candidates.DISCOVERY_METHOD_LABEL`` and carrying the new
``Task2AdjudicationQueueRow.verifier_accepted`` priority signal.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Optional

from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl_atomic
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    ArticleRecord,
    ReferenceResolution,
    Task2AdjudicationLedgerEntry,
    Task2AdjudicationQueueRow,
    Task2DiscoveryRow,
    Task2StudyWorklistEntry,
    Task2WorklistReference,
)
from cochrane_bench.tasks.discover_study_candidates import (
    DISCOVERY_METHOD_LABEL,
    compact_discovery_rows,
)
from cochrane_bench.tasks.resolve_task2_pmids import compact_resolution_rows
from cochrane_bench.tasks.task2_adjudication_ledger import load_ledger_entries

StudyKey = tuple[str, str, str]  # (pmcid, kind, study_id)
ReferenceKey = tuple[str, str, str, int]  # (pmcid, kind, study_id, reference_index)

# Ordering used to enforce "machine only moves a row FORWARD" (CLAUDE.md-style
# monotonicity, spelled out in this issue's own brief): pending ->
# candidate_found -> resolved_* . The two resolved_* labels are the SAME
# tier -- neither out-ranks the other, so a ledger arriving after a
# cache-derived resolution (or vice versa) can still relabel the row, just
# never fall back to candidate_found/pending. The three human-only states are
# ranked above "resolved_*" purely so an unusual on-disk row (e.g. a
# hand-authored test fixture) can never be read as demotable by this table --
# in practice `_is_machine_owned` already keeps every real instance of these
# three out of this module's reach, since a human who writes one also stamps
# `adjudicated_by` with their own name.
_STATE_RANK: dict[str, int] = {
    "pending": 0,
    "candidate_found": 1,
    "resolved_same_report": 2,
    "resolved_same_study_other_report": 2,
    "ambiguous": 3,
    "insufficient_metadata": 3,
    "no_verified_pmid": 3,
}

# Derived from _STATE_RANK so a state added there propagates automatically
# to every other consumer of the "machine-resolved" / "human-terminal" split
# -- review_app/adjudication.py's worklist sort rank imports these two
# constants rather than hardcoding its own copy of the state vocabulary.
MACHINE_RESOLVED_STATES = frozenset(s for s, r in _STATE_RANK.items() if r == 2)
HUMAN_TERMINAL_STATES = frozenset(s for s, r in _STATE_RANK.items() if r == 3)


# ---------------------------------------------------------------------------
# Grouping helpers. Deliberately local to this module rather than reused from
# tasks/task2_study_worklist.py or tasks/task2_adjudication_ledger.py (both
# out of scope for this chunk) -- task2_adjudication_ledger.py's own
# group_by_pmcid groups by pmcid alone, which is not fine-grained enough to
# address one study.
# ---------------------------------------------------------------------------
def _group_ledger_by_study(
    rows: list[Task2AdjudicationLedgerEntry],
) -> dict[StudyKey, list[Task2AdjudicationLedgerEntry]]:
    grouped: dict[StudyKey, list[Task2AdjudicationLedgerEntry]] = {}
    for row in rows:
        grouped.setdefault((row.pmcid, row.kind, row.study_id), []).append(row)
    return grouped


def _group_cache_by_study(
    rows: list[ReferenceResolution],
) -> dict[StudyKey, list[ReferenceResolution]]:
    grouped: dict[StudyKey, list[ReferenceResolution]] = {}
    for row in rows:
        grouped.setdefault((row.pmcid, row.kind, row.study_id), []).append(row)
    return grouped


def _group_discovery_by_study(
    rows: list[Task2DiscoveryRow],
) -> dict[StudyKey, list[Task2DiscoveryRow]]:
    """Same grouping convention as :func:`_group_cache_by_study`, over issue
    #17 study-level chunk B's discovery rows (see
    ``tasks/discover_study_candidates.py``)."""
    grouped: dict[StudyKey, list[Task2DiscoveryRow]] = {}
    for row in rows:
        grouped.setdefault((row.pmcid, row.kind, row.study_id), []).append(row)
    return grouped


# ---------------------------------------------------------------------------
# Pure state derivation -- no I/O.
# ---------------------------------------------------------------------------
def _is_machine_owned(entry: Task2StudyWorklistEntry) -> bool:
    """Whether this module is allowed to touch ``entry`` via the CACHE/
    candidate branch: only a row with no attribution yet, or one this module
    itself previously stamped (``"machine:..."``), is fair game there.
    Anything else -- a human's own name, or any other attribution string --
    is left completely alone, field by field, no matter what the cache
    currently says.

    NOT consulted by the ledger branch (see :func:`compute_updated_entry`):
    a study with >=1 ledger entry is always re-derived from the ledger
    regardless of ``adjudicated_by``, because the ledger entry is itself the
    human's own append-only record, not something this module invented --
    gating on it would only prevent a study's SECOND ledger entry from ever
    reaching the worklist row once the first one stamped a human name here."""
    return entry.adjudicated_by == "" or entry.adjudicated_by.startswith("machine:")


def _study_has_any_candidate(
    entry: Task2StudyWorklistEntry,
    cache_rows: list[ReferenceResolution],
    discovery_rows: list[Task2DiscoveryRow] = (),
) -> bool:
    """True if any reference in this study carries a candidate PMID, in the
    worklist's frozen snapshot (built once, never changes here), the CURRENT
    resolution-cache row for that reference, or (issue #17 study-level chunk
    B) the CURRENT discovery row for that reference. Checking all three is
    what makes the ``candidate_found`` transition monotonic against a cache
    that later loses its candidates (see ``_STATE_RANK``'s docstring) while
    still catching a candidate the frozen snapshot never had, because it
    only turned up in a LATER resolve/reverify/discover run.

    A discovery row's own ``candidates`` list is non-empty ONLY when its
    ``outcome == "candidates_found"`` (see ``Task2DiscoveryRow``'s
    docstring), so this needs no separate outcome check -- same as the cache
    branch above, presence of a non-empty ``candidate_pmid``/``pmid`` is
    checked regardless of whether ``verify_candidate`` accepted it: a
    rejected discovery candidate is still a lead worth a human's look, so it
    still counts as "found"."""
    if any(ref.candidate_pmids for ref in entry.references):
        return True
    for row in cache_rows:
        if any(candidate.candidate_pmid for candidate in row.candidates):
            return True
    for row in discovery_rows:
        if any(candidate.pmid for candidate in row.candidates):
            return True
    return False


def _derive_ledger_target(
    entry: Task2StudyWorklistEntry, ledger_rows: list[Task2AdjudicationLedgerEntry]
) -> dict:
    """Target fields when this study has >=1 curated ledger entry -- the
    authoritative, human-confirmed source, so it is always consulted before
    the cache (see :func:`compute_updated_entry`). ``verified_pmids`` is the
    sorted union with whatever the row already carries (CLAUDE.md: never
    replace, only add). When several ledger rows exist for the same study, a
    single deterministic representative (earliest ``adjudicated_on``, tied on
    ``pmid``) supplies ``adjudicated_by``/``adjudicated_on``/the base
    ``rationale``, and the count of the rest is appended to the rationale so
    that information is not silently dropped."""
    state = (
        "resolved_same_report"
        if any(row.relation == "same_report" for row in ledger_rows)
        else "resolved_same_study_other_report"
    )
    verified_pmids = sorted(set(entry.verified_pmids) | {row.pmid for row in ledger_rows})
    representative = min(ledger_rows, key=lambda row: (row.adjudicated_on, row.pmid, row.adjudicated_by))
    rationale = representative.rationale
    if len(ledger_rows) > 1:
        note = f"(+{len(ledger_rows) - 1} more ledger entries)"
        rationale = f"{rationale} {note}".strip()
    return {
        "state": state,
        "verified_pmids": verified_pmids,
        "rationale": rationale,
        "adjudicated_by": representative.adjudicated_by,
        "adjudicated_on": representative.adjudicated_on,
    }


def _derive_cache_target(
    entry: Task2StudyWorklistEntry, cache_rows: list[ReferenceResolution]
) -> Optional[dict]:
    """Target fields from the CURRENT resolution cache, consulted only when
    this study has no ledger entry at all. ``None`` when no reference of
    this study is ``status == "resolved"`` with a non-empty
    ``resolved_pmid`` -- the caller then falls through to the
    candidate/pending check. ``resolved_same_report`` is the correct label
    here (not ``..._other_report``) because ``verify_candidate``'s
    acceptance IS same-report identification, per CLAUDE.md's own note on
    this. Does not set ``adjudicated_on`` -- the caller stamps that only
    when the derived row is actually different from what's on disk."""
    resolved_rows = [row for row in cache_rows if row.status == "resolved" and row.resolved_pmid]
    if not resolved_rows:
        return None
    verified_pmids = sorted(
        set(entry.verified_pmids) | {row.resolved_pmid for row in resolved_rows if row.resolved_pmid}
    )
    methods = sorted({row.method for row in resolved_rows if row.method})
    return {
        "state": "resolved_same_report",
        "verified_pmids": verified_pmids,
        "rationale": ", ".join(methods),
        "adjudicated_by": "machine:resolve-task2-pmids",
    }


def compute_updated_entry(
    entry: Task2StudyWorklistEntry,
    ledger_rows: list[Task2AdjudicationLedgerEntry],
    cache_rows: list[ReferenceResolution],
    today: str,
    discovery_rows: list[Task2DiscoveryRow] = (),
) -> Task2StudyWorklistEntry:
    """Pure, per-study state derivation. Returns ``entry`` UNCHANGED (the
    same object, not an equal copy) whenever nothing this module is allowed
    to do would actually change it -- a human-owned row with no ledger entry
    to reflect, a would-be downgrade, or a recompute that lands on the same
    values -- so a caller can tell "touched" from "untouched" via identity,
    and so a full file-rewrite is byte-identical to what was already on
    disk.

    Precedence, matching the issue's brief: a ledger entry (human-confirmed)
    always wins over the cache when both exist for this study; the cache is
    consulted only when there is no ledger entry at all; failing both, a
    lingering candidate (frozen snapshot, live cache, OR -- issue #17
    study-level chunk B -- a discovery row) means ``candidate_found``;
    otherwise the row stays ``pending``. ``discovery_rows`` never feeds the
    ledger/cache-resolved branches above -- a discovery candidate is triage
    material only (see ``tasks/discover_study_candidates.py``'s module
    docstring: it NEVER auto-adopts), so it can only ever push a study from
    ``pending`` to ``candidate_found``, never further.

    Ownership gate (:func:`_is_machine_owned`) applies ONLY on the no-ledger
    path -- a human-authored row with no ledger entry for its study is
    returned unchanged before the cache/candidate branch even runs. The
    ledger branch is deliberately EXEMPT from that gate (2026-08-30, issue
    #17 review point 2): the ledger itself is the append-only human record,
    so re-deriving from it is not this module inventing a verdict, only
    reflecting one that already exists on disk. Without the exemption, a
    study's first ledger entry stamps a human name into ``adjudicated_by``
    and every SUBSEQUENT ledger entry for that same study would then be
    silently refused forever. ``verified_pmids`` staying a pure union (never
    replaced) and the monotonicity guard below (unaffected by this
    exemption) are what keep the exemption safe: the ledger branch can only
    ever add pmids or relabel within the same rank, never erase or downgrade
    a human's terminal call.

    Monotonicity: the derived state can never rank below the row's current
    state (``_STATE_RANK``) -- a cache/ledger regression (candidates that
    later disappear, a resolution that gets un-resolved) never un-does an
    earlier advance, and a rank-3 human terminal state
    (``ambiguous``/``no_verified_pmid``/``insufficient_metadata``) is never
    demoted by a ledger entry's rank-2 ``resolved_*`` target -- though the
    row is then returned unchanged, since neither state nor any other field
    is allowed to move.

    Date-stamping: ``adjudicated_on`` reflects the ledger row's OWN date when
    the ledger branch fires (that is when the human actually adjudicated it,
    not when this command happened to run); every other real change stamps
    ``today``. No change at all -- content identical but for `adjudicated_on`
    -- never re-stamps a date, matching the freeze-idempotency contract
    elsewhere in this repo (task2_study_worklist.py's own no-op re-run).
    """
    is_ledger_branch = bool(ledger_rows)
    if is_ledger_branch:
        target = _derive_ledger_target(entry, ledger_rows)
    else:
        if not _is_machine_owned(entry):
            return entry
        target = _derive_cache_target(entry, cache_rows)
        if target is None:
            target = (
                {"state": "candidate_found"}
                if _study_has_any_candidate(entry, cache_rows, discovery_rows)
                else {"state": "pending"}
            )

    target_state = target["state"]
    if _STATE_RANK.get(target_state, 0) < _STATE_RANK.get(entry.state, 0):
        return entry

    new_verified_pmids = target.get("verified_pmids", list(entry.verified_pmids))
    new_rationale = target.get("rationale", entry.rationale)
    new_adjudicated_by = target.get("adjudicated_by", entry.adjudicated_by)

    content_changed = (
        target_state != entry.state
        or new_verified_pmids != entry.verified_pmids
        or new_rationale != entry.rationale
        or new_adjudicated_by != entry.adjudicated_by
    )
    if not content_changed:
        return entry

    new_adjudicated_on = target["adjudicated_on"] if is_ledger_branch else today
    return entry.model_copy(
        update={
            "state": target_state,
            "verified_pmids": new_verified_pmids,
            "rationale": new_rationale,
            "adjudicated_by": new_adjudicated_by,
            "adjudicated_on": new_adjudicated_on,
        }
    )


def update_worklist_entries(
    entries: list[Task2StudyWorklistEntry],
    ledger_rows: list[Task2AdjudicationLedgerEntry],
    cache_rows: list[ReferenceResolution],
    today: str,
    discovery_rows: list[Task2DiscoveryRow] = (),
) -> tuple[list[Task2StudyWorklistEntry], dict]:
    """Pure, whole-tier pass over :func:`compute_updated_entry`. Returns
    ``(updated_entries, summary)`` -- ``updated_entries`` in the SAME order
    as ``entries`` (the worklist is already sorted at freeze time; this
    function never re-sorts), ``summary`` a plain dict of state counts and
    ``"old->new"`` transition counts for the CLI to print."""
    ledger_by_study = _group_ledger_by_study(ledger_rows)
    cache_by_study = _group_cache_by_study(cache_rows)
    discovery_by_study = _group_discovery_by_study(discovery_rows)

    updated: list[Task2StudyWorklistEntry] = []
    state_counts: dict[str, int] = {}
    transitions: dict[str, int] = {}
    changed_count = 0
    for entry in entries:
        key = (entry.pmcid, entry.kind, entry.study_id)
        new_entry = compute_updated_entry(
            entry,
            ledger_by_study.get(key, []),
            cache_by_study.get(key, []),
            today,
            discovery_by_study.get(key, []),
        )
        if new_entry is not entry:
            changed_count += 1
        if new_entry.state != entry.state:
            label = f"{entry.state}->{new_entry.state}"
            transitions[label] = transitions.get(label, 0) + 1
        state_counts[new_entry.state] = state_counts.get(new_entry.state, 0) + 1
        updated.append(new_entry)

    summary = {
        "entry_count": len(updated),
        "changed_count": changed_count,
        "state_counts": state_counts,
        "transitions": transitions,
    }
    return updated, summary


# ---------------------------------------------------------------------------
# Adjudication queue -- pure builder.
# ---------------------------------------------------------------------------
def _reference_edges(
    ref: Task2WorklistReference,
    cache_row: Optional[ReferenceResolution],
    discovery_row: Optional[Task2DiscoveryRow] = None,
) -> list[tuple[str, list[str], list[str], bool]]:
    """Every ``(candidate_pmid, proposed_by_methods, reject_reasons,
    verifier_accepted)`` edge for one reference, sorted by ``candidate_pmid``.
    Empty once the reference's OWN current cache row is already ``status ==
    "resolved"`` -- that reference no longer needs a human, and a discovery
    row's candidates are suppressed along with the cache's for the same
    reason. ``candidate_pmid`` values are the union of the worklist's frozen
    snapshot, the live cache row's candidates, AND (issue #17 study-level
    chunk B) the live discovery row's candidates;
    ``proposed_by_methods``/``reject_reasons``/``verifier_accepted`` can only
    be read off the LIVE cache/discovery rows (the frozen snapshot keeps
    pmids only), so a frozen-only candidate carries none of them.

    A discovery candidate contributes
    ``discover_study_candidates.DISCOVERY_METHOD_LABEL`` to
    ``proposed_by_methods`` (distinct from every real resolution method name,
    never colliding with one) and its own ``reject_reason`` when
    ``verify_accepted`` is False. ``verifier_accepted`` is True for a
    ``candidate_pmid`` the CURRENT ``verify_candidate`` accepts from EITHER
    source -- a cache candidate's ``verified`` flag or a discovery
    candidate's ``verify_accepted`` flag -- so a candidate proposed by one
    method and independently accepted via the other still reads as
    accepted."""
    if cache_row is not None and cache_row.status == "resolved":
        return []

    pmids: set[str] = set(ref.candidate_pmids)
    methods_by_pmid: dict[str, set[str]] = {}
    reject_reasons_by_pmid: dict[str, set[str]] = {}
    verifier_accepted_by_pmid: dict[str, bool] = {}
    if cache_row is not None:
        for candidate in cache_row.candidates:
            if not candidate.candidate_pmid:
                continue
            pmids.add(candidate.candidate_pmid)
            methods_by_pmid.setdefault(candidate.candidate_pmid, set()).add(candidate.method)
            if candidate.reject_reason:
                reject_reasons_by_pmid.setdefault(candidate.candidate_pmid, set()).add(
                    candidate.reject_reason
                )
            if candidate.verified:
                verifier_accepted_by_pmid[candidate.candidate_pmid] = True
    if discovery_row is not None:
        for candidate in discovery_row.candidates:
            if not candidate.pmid:
                continue
            pmids.add(candidate.pmid)
            methods_by_pmid.setdefault(candidate.pmid, set()).add(DISCOVERY_METHOD_LABEL)
            if candidate.reject_reason:
                reject_reasons_by_pmid.setdefault(candidate.pmid, set()).add(candidate.reject_reason)
            if candidate.verify_accepted:
                verifier_accepted_by_pmid[candidate.pmid] = True

    return [
        (
            pmid,
            sorted(methods_by_pmid.get(pmid, set())),
            sorted(reject_reasons_by_pmid.get(pmid, set())),
            verifier_accepted_by_pmid.get(pmid, False),
        )
        for pmid in sorted(pmids)
    ]


def build_adjudication_queue(
    entries: list[Task2StudyWorklistEntry],
    cache_rows: list[ReferenceResolution],
    records: dict[str, ArticleRecord],
    discovery_rows: list[Task2DiscoveryRow] = (),
) -> list[Task2AdjudicationQueueRow]:
    """Pure builder for the whole human-adjudication queue -- one row per
    ``(study, reference, candidate PMID)`` edge, driven entirely by
    references (see :func:`_reference_edges`), independent of the owning
    study's ``state``. ``records`` is a pmid -> ``ArticleRecord`` lookup
    (already loaded, e.g. from ``efetch_record_cache.jsonl``) -- never
    fetched here. Sorted deterministically by
    ``(pmcid, kind, study_id, reference_index, candidate_pmid)``."""
    cache_by_reference: dict[ReferenceKey, ReferenceResolution] = {
        (row.pmcid, row.kind, row.study_id, row.reference_index): row for row in cache_rows
    }
    discovery_by_reference: dict[ReferenceKey, Task2DiscoveryRow] = {
        (row.pmcid, row.kind, row.study_id, row.reference_index): row for row in discovery_rows
    }

    rows: list[Task2AdjudicationQueueRow] = []
    for entry in entries:
        for ref in entry.references:
            ref_key = (entry.pmcid, entry.kind, entry.study_id, ref.reference_index)
            cache_row = cache_by_reference.get(ref_key)
            discovery_row = discovery_by_reference.get(ref_key)
            for candidate_pmid, methods, reject_reasons, verifier_accepted in _reference_edges(
                ref, cache_row, discovery_row
            ):
                record = records.get(candidate_pmid)
                rows.append(
                    Task2AdjudicationQueueRow(
                        pmcid=entry.pmcid,
                        tier=entry.tier,
                        study_id=entry.study_id,
                        kind=entry.kind,
                        cochrane_id=entry.cochrane_id,
                        stratum=entry.stratum,
                        exclusion_reason=entry.exclusion_reason,
                        reference_index=ref.reference_index,
                        title=ref.title,
                        authors=list(ref.authors),
                        source=ref.source,
                        pub_year=ref.pub_year,
                        volume=ref.volume,
                        issue=ref.issue,
                        pages=ref.pages,
                        doi=ref.doi,
                        candidate_pmid=candidate_pmid,
                        proposed_by_methods=methods,
                        reject_reasons=reject_reasons,
                        verifier_accepted=verifier_accepted,
                        record_title=record.title if record else "",
                        record_journal=record.journal if record else "",
                        record_year=record.pub_year if record else None,
                        record_volume=record.volume if record else "",
                        record_first_page=record.first_page if record else "",
                        # Full list, not a first-3 snapshot: the human queue
                        # must be able to find a cited first author who only
                        # appears at position 4+ of the PubMed record's
                        # author list (see review_app/adjudication.py's
                        # shared author-flag helper, which needs the whole
                        # list to do that check the same way the manual
                        # pmid_preview path already does).
                        record_authors=list(record.authors) if record else [],
                        record_collective_authors=(
                            list(record.collective_authors) if record else []
                        ),
                        record_doi=record.doi if record else None,
                    )
                )

    rows.sort(key=lambda row: (row.pmcid, row.kind, row.study_id, row.reference_index, row.candidate_pmid))
    return rows


# ---------------------------------------------------------------------------
# I/O: load inputs, run both pure passes, write both outputs.
# ---------------------------------------------------------------------------
def process_tier(tier: str, root: Optional[Path] = None) -> dict:
    """CLI-facing wrapper for one tier: load the worklist + resolution cache
    + adjudication ledger + EFetch record cache, update worklist state, write
    it back, rebuild the adjudication queue, write that too. Returns a
    summary dict for the CLI to print.

    Raises ``FileNotFoundError`` if the tier's worklist hasn't been frozen
    yet -- run ``build-task2-study-worklist`` first. The CLI itself
    pre-checks this so it can skip just this one tier with a clear message
    rather than aborting the whole ``--tier all`` run; this function raises
    too, defensively, for any other caller."""
    paths = tier_paths(tier, root)
    worklist_path = paths["task2_study_worklist"]
    if not worklist_path.exists():
        raise FileNotFoundError(
            f"{worklist_path} does not exist -- run build-task2-study-worklist "
            f"--tier {tier} first"
        )

    entries = read_jsonl(worklist_path, Task2StudyWorklistEntry)
    ledger_rows = load_ledger_entries(tier, root)
    cache_rows = compact_resolution_rows(
        read_jsonl(paths["pmid_resolution_cache"], ReferenceResolution)
    )
    # Issue #17 study-level chunk B: discover-study-candidates' own cache --
    # optional (a tier that never ran that command simply has no file, same
    # missing-file convention as every other read_jsonl call here), read
    # through the SAME same-key-last-wins compaction its own module provides.
    discovery_rows = compact_discovery_rows(
        read_jsonl(paths["study_worklist_discovery"], Task2DiscoveryRow)
    )
    today = _dt.date.today().isoformat()

    updated_entries, summary = update_worklist_entries(
        entries, ledger_rows, cache_rows, today, discovery_rows
    )
    write_jsonl_atomic(worklist_path, updated_entries)

    records = {record.pmid: record for record in read_jsonl(paths["efetch_record_cache"], ArticleRecord)}
    queue_rows = build_adjudication_queue(updated_entries, cache_rows, records, discovery_rows)
    write_jsonl_atomic(paths["task2_adjudication_queue"], queue_rows)

    summary["queue_row_count"] = len(queue_rows)
    summary["queue_study_count"] = len({(row.pmcid, row.kind, row.study_id) for row in queue_rows})
    summary["queue_pmid_count"] = len({row.candidate_pmid for row in queue_rows})
    return summary
