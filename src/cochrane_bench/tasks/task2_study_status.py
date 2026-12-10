"""Issue #17's EFFECTIVE study status projection -- the single place that
combines a frozen ``Task2StudyWorklistEntry`` with the three human-written
overlays (the adjudication ledger, candidate rejections, and study closures)
into the ranking/actionability/display facts the adjudication UI and the
``process-study-worklist`` CLI both need.

This module exists so that logic never lives in two places at once. Before
it existed, ``review_app/adjudication.py``'s ``build_adjudication_worklist``
computed settled/pending edges and a ``_sort_rank`` INLINE; that logic has
moved here unchanged in meaning (see :func:`_sort_rank`'s docstring for the
exact rank semantics it preserves), and the view layer now calls
:func:`effective_study_status` instead of re-deriving it. The CLI's
``process-study-worklist`` summary table (``cli/main.py``) uses the same
function via :func:`load_status_inputs`, so the view and the CLI can never
disagree about what "actionable" or "closed" means for a study.

Deliberately offline and read-only: nothing here writes any file. It reads
four already-durable sources -- the frozen worklist, the regenerated
adjudication queue, the curated ledger, and the curated
rejection/closure files -- and never mutates any of them.

Precedence when both a ledger confirmation AND a study closure exist for the
same study (a state that should never arise through the HTTP endpoints,
which each refuse to write into the other's territory -- see
``review_app/app.py``'s ``/api/adjudication/close`` and its guards -- but a
hand-edited file could still produce it): the LEDGER wins for every
ranking/actionability decision, exactly as if no closure existed at all.
:func:`effective_study_status` never picks a winner silently, though -- it
reports the conflict via its own ``conflict`` field so a caller can surface
it rather than have it disappear.

``Task2StudyClosure`` is deliberately NEVER folded back into
``Task2StudyWorklistEntry.state`` -- see that model's own docstring for why
(provenance: which record produced this fact) and
``tasks/process_study_worklist.py``'s own module docstring for the sibling
guarantee (that module's byte-identical output is untouched by this
feature). This module is where a closure's effect actually surfaces instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from cochrane_bench.corpus.manifest import read_jsonl
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    Task2AdjudicationLedgerEntry,
    Task2AdjudicationQueueRow,
    Task2CandidateRejection,
    Task2StudyClosure,
    Task2StudyWorklistEntry,
)
from cochrane_bench.tasks.process_study_worklist import (
    HUMAN_TERMINAL_STATES,
    MACHINE_RESOLVED_STATES,
)
from cochrane_bench.tasks.task2_adjudication_ledger import load_ledger_entries
from cochrane_bench.tasks.task2_candidate_rejection import load_rejections
from cochrane_bench.tasks.task2_study_closure import closure_by_study, load_closures

StudyKey = tuple[str, str, str]  # (pmcid, kind, study_id)


# ---------------------------------------------------------------------------
# Ranking -- moved here unchanged from review_app/adjudication.py's own
# module-private `_sort_rank`. Nothing outside this module (and
# review_app/adjudication.py, via effective_study_status) imported it under
# its old name, so this move needed no re-export.
# ---------------------------------------------------------------------------
def _sort_rank(state: str, n_pending_edges: int, has_pending_accepted: bool, adjudicated: bool) -> int:
    """Default worklist ordering: what a human should look at first. Ranking
    is driven by PENDING edges (queue edges whose candidate_pmid is NOT
    already covered by a ledger row for this study), not raw edge counts --
    because ``Task2AdjudicationQueueRow``'s own docstring designs the queue
    so a study already resolved via ONE reference still surfaces OTHER,
    still-unresolved references' candidates, and hiding those behind
    "already resolved" would bury real work a human should keep doing. Rank
    0 = a pending edge is verifier-accepted (the queue's own priority
    signal); 1 = any other pending edge exists; 2 = a plain not-yet-touched
    study with nothing pending at all (manual search from scratch); 3 =
    nothing left for a human to act on right now -- EITHER a human-terminal
    state (ambiguous/no_verified_pmid/insufficient_metadata: a human
    explicitly closed this study via the worklist row itself, so its
    existing candidates were already seen and reviewed) OR a study that is
    adjudicated/machine-resolved with no pending edges remaining. A
    human-terminal state always wins (checked first) even if somehow paired
    with a "pending" edge on disk, because a human closing the study is a
    stronger signal than any edge accounting. Ties break on
    (pmcid, kind, study_id) for a deterministic order (the caller's own
    sort key, not this function's business).

    Unchanged in meaning since its review_app/adjudication.py days: a study
    CLOSED via ``Task2StudyClosure`` (as opposed to a human-terminal
    ``state`` on the worklist row itself) is NOT considered here at all --
    :func:`effective_study_status` decides whether to call this function or
    short-circuit to rank 3 on its own, based on the closure/staleness
    rules described in that function's docstring."""
    if state in HUMAN_TERMINAL_STATES:
        return 3
    if has_pending_accepted:
        return 0
    if n_pending_edges:
        return 1
    if adjudicated or state in MACHINE_RESOLVED_STATES:
        return 3
    return 2


# ---------------------------------------------------------------------------
# The projection itself -- pure, no I/O.
# ---------------------------------------------------------------------------
def effective_study_status(
    entry: Task2StudyWorklistEntry,
    edges: list[Task2AdjudicationQueueRow],
    ledger_rows: list[Task2AdjudicationLedgerEntry],
    rejection_rows: list[Task2CandidateRejection],
    closure: Optional[Task2StudyClosure],
) -> dict:
    """Combine one study's frozen worklist row with its queue edges and the
    three human overlays into the facts a caller needs to render/rank it.

    ``closure_stale`` fires under THREE INDEPENDENT rules, one per
    ``reason`` (2026-08-31 fix, issue #17 owner review) -- deliberately kept
    as three separate branches in the code below, never merged into one
    condition, so a future change to one reason's rule can never silently
    leak into another's:

    - ``no_verified_pmid``: stale the moment ANY pending edge exists, full
      stop. This reason's premise is "every candidate a human has ever seen
      for this study has been rejected" -- a NEW pending edge (a later
      discovery/resolve run, or a rejection retracted elsewhere) falsifies
      that premise outright. Deliberately NOT narrowed to
      ``closure.known_candidate_pmids`` the way the two reasons below are:
      the plain "any pending edge" rule is the STRICTER, safer one -- if a
      rejection row is ever lost (a hand-edit to the file, a bug), this
      still catches it, where a known-candidate-pmids-based rule would
      silently miss it.
    - ``insufficient_metadata`` / ``ambiguous``: NEITHER reason claims
      "every candidate was rejected" -- ``/close``'s own guard does not even
      require settling every known candidate for these two (see
      ``review_app/app.py``'s ``post_adjudication_close``), so an
      ALREADY-KNOWN pending edge (present in ``closure.known_candidate_pmids``,
      the machine-observed snapshot taken at closure time -- see that
      field's own docstring) is not new information and must NOT flip the
      closure stale on its own. Only a pending edge whose candidate PMID is
      ABSENT from ``known_candidate_pmids`` -- i.e. one that appeared AFTER
      the closure was written -- can. An empty ``known_candidate_pmids``
      (a legacy pre-migration row, or a study with zero queue edges at
      closure time) means every pending candidate reads as new, per that
      field's own conservative-default docstring.

    Precedence when both a ledger row and a closure exist (module docstring):
    the ledger wins for ranking -- a closure is only ever consulted for
    ranking when there is NO ledger row for this study (``not adjudicated``)
    AND the closure isn't stale. A stale closure is treated exactly like "no
    closure at all": ranking falls through to the plain edge/state-driven
    rule. ``conflict`` is reported (never silently resolved) whenever both a
    ledger row and a closure exist for this study, regardless of staleness.

    ``effective_state`` is a single display word: the worklist row's own
    ``state`` normally, or ``closure.reason`` whenever a closure exists at
    all (even when ``conflict``/``closure_stale`` is also true -- those are
    separate flags a caller shows ALONGSIDE this one, not a reason to
    suppress it)."""
    ledger_pmids = sorted({row.pmid for row in ledger_rows})
    rejected_pmids = sorted({row.pmid for row in rejection_rows})
    settled_pmids = set(ledger_pmids) | set(rejected_pmids)
    pending_edges = [row for row in edges if row.candidate_pmid not in settled_pmids]
    has_verifier_accepted = any(row.verifier_accepted for row in edges)
    has_pending_accepted = any(row.verifier_accepted for row in pending_edges)
    adjudicated = bool(ledger_rows)

    closed = closure is not None
    conflict = adjudicated and closed

    closure_stale = False
    if closed and closure.reason == "no_verified_pmid":
        # Strict rule, deliberately not known_candidate_pmids-based -- see
        # this function's own docstring for why "any pending edge at all"
        # is the SAFER of the two shapes for this specific reason.
        closure_stale = bool(pending_edges)
    elif closed and closure.reason == "insufficient_metadata":
        # A pending edge the closure ALREADY knew about (recorded in
        # known_candidate_pmids when it was written) is not new information
        # -- only a candidate that showed up AFTER closure invalidates the
        # "could not be searched/judged" premise. See this function's own
        # docstring for the full argument.
        known = set(closure.known_candidate_pmids)
        closure_stale = any(row.candidate_pmid not in known for row in pending_edges)
    elif closed and closure.reason == "ambiguous":
        # Independent branch, deliberately NOT merged with
        # insufficient_metadata above even though the rule is IDENTICAL --
        # owner decision (issue #17 review): apply the same mechanism, but
        # keep the two reasons' rules separably editable. Without this
        # branch, an ambiguous closure would never go stale even after a
        # brand-new candidate appeared -- exactly the defect this feature
        # fixes for insufficient_metadata, left open for this reason alone.
        known = set(closure.known_candidate_pmids)
        closure_stale = any(row.candidate_pmid not in known for row in pending_edges)

    # A ledger confirmation always wins (module docstring); a stale closure
    # is treated as though it doesn't exist. Only a closed, non-stale
    # closure with no competing ledger row actually holds the study at rank
    # 3 here -- every other combination falls through to the plain
    # edge/state-driven rule, unchanged from before closures existed.
    if adjudicated or not closed or closure_stale:
        sort_rank = _sort_rank(entry.state, len(pending_edges), has_pending_accepted, adjudicated)
    else:
        sort_rank = 3

    effective_state = closure.reason if closed else entry.state

    return {
        "settled_pmids": sorted(settled_pmids),
        "ledger_pmids": ledger_pmids,
        "rejected_pmids": rejected_pmids,
        "pending_edges": pending_edges,
        "has_verifier_accepted": has_verifier_accepted,
        "has_pending_accepted": has_pending_accepted,
        "adjudicated": adjudicated,
        "closed": closed,
        "closure": closure,
        "closure_reason": closure.reason if closed else "",
        "closure_stale": closure_stale,
        "conflict": conflict,
        "sort_rank": sort_rank,
        "actionable": sort_rank < 3,
        "effective_state": effective_state,
    }


# ---------------------------------------------------------------------------
# Orphan detection -- never silently ignored (module docstring / CLAUDE.md
# spirit: a fact that exists on disk but is invisible to every consumer that
# only iterates the frozen worklist must be surfaced, not dropped).
# ---------------------------------------------------------------------------
def orphan_closures(
    entries: list[Task2StudyWorklistEntry], closures: list[Task2StudyClosure]
) -> list[Task2StudyClosure]:
    """Closures whose ``(pmcid, kind, study_id)`` is not in the frozen
    worklist population at all -- e.g. a study a later ``--refreeze``
    dropped (see ``task2_study_worklist_dropped.jsonl``) after it was
    closed, or a hand-edited closure file. Every OTHER consumer in this repo
    only ever iterates the worklist and would silently never see such a row
    -- this function exists so a caller (the CLI's summary table, a future
    audit) can report the mismatch instead."""
    known = {(e.pmcid, e.kind, e.study_id) for e in entries}
    return [c for c in closures if (c.pmcid, c.kind, c.study_id) not in known]


# ---------------------------------------------------------------------------
# I/O: bundle every input effective_study_status needs for a whole tier, in
# one place, so the view layer and the CLI never duplicate this wiring.
# ---------------------------------------------------------------------------
def _group_by_study(rows) -> dict[StudyKey, list]:
    """Local grouping helper, deliberately not imported from
    ``review_app/adjudication.py`` (a heavier module this one doesn't
    otherwise need) or ``tasks/process_study_worklist.py`` (out of scope for
    this feature) -- same "small grouper kept local" convention
    ``process_study_worklist.py``'s own module docstring already uses for
    its three near-identical groupers."""
    grouped: dict[StudyKey, list] = {}
    for row in rows:
        grouped.setdefault((row.pmcid, row.kind, row.study_id), []).append(row)
    return grouped


def load_status_inputs(tier: str, root: Optional[Path] = None) -> dict:
    """Load every input :func:`effective_study_status` needs for a whole
    tier. Read-only -- never writes anything. Grouped by
    ``(pmcid, kind, study_id)`` throughout (queue edges/ledger/rejection
    rows as lists via :func:`_group_by_study`; closures via
    :func:`task2_study_closure.closure_by_study`, at most one per study)."""
    paths = tier_paths(tier, root)
    entries = read_jsonl(paths["task2_study_worklist"], Task2StudyWorklistEntry)
    queue_rows = read_jsonl(paths["task2_adjudication_queue"], Task2AdjudicationQueueRow)
    ledger_rows = load_ledger_entries(tier, root)
    rejection_rows = load_rejections(tier, root)
    closures = load_closures(tier, root)
    return {
        "entries": entries,
        "edges_by_study": _group_by_study(queue_rows),
        "ledger_by_study": _group_by_study(ledger_rows),
        "rejection_by_study": _group_by_study(rejection_rows),
        "closure_by_study": closure_by_study(closures),
        "closures": closures,
    }
