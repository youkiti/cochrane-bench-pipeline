"""Adjudication-mode backend for the review app (issue #17's human queue).

Turns the machine-built adjudication queue
(``data/processed/{tier}/task2_adjudication_queue.jsonl``), the frozen study
worklist (``task2_study_worklist.jsonl``), the curated human ledger
(``task2_adjudication_ledger.jsonl``), the curated human rejections
(``task2_candidate_rejection.jsonl``) and the curated human study closures
(``task2_study_closure.jsonl``) into the study-grouped payloads the
adjudication UI renders. The one thing the UI adds on top of the raw files is
the FIELD-LEVEL MATCH FLAGS: every reference<->candidate pair is pre-compared
field by field (title/author/journal/year/volume/pages/DOI) with the same
``text_utils`` normalizations the resolution pipeline itself matches with, so
the human sees a color-coded diff instead of eyeballing raw strings for the
punctuation/diacritic/dash differences CLAUDE.md documents as never matching
byte-for-byte.

The flags are a DISPLAY AID, never an acceptance rule: nothing here adopts a
candidate. A human's decision is written to the ledger via
``tasks/task2_adjudication_ledger.append_ledger_entry`` (positive-only -- an
"I could not confirm this" verdict writes nothing, per CLAUDE.md's "never
record 'this reference is not in PubMed' because a search came back empty").
The settled/pending-edge accounting, ranking, and closed/effective-state
facts this module exposes are all computed by
``tasks.task2_study_status.effective_study_status`` -- the single place that
logic lives (see that module's own docstring); nothing here re-derives it.

Everything is offline except :func:`pmid_preview` with ``allow_fetch=True``,
which EFetches ONE pasted PMID for a pending study and appends the fetched
record to ``efetch_record_cache.jsonl`` (same append-per-record persistence as
``tasks/resolve_task2_pmids._fetch_missing_records``; a PMID EFetch returns
nothing for is left absent, never recorded as negative).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl
from cochrane_bench.data_io.cochrane_data_package import normalize_doi
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    ArticleRecord,
    Task2AdjudicationQueueRow,
    Task2StudyWorklistEntry,
    Task2WorklistReference,
)
from cochrane_bench.tasks.task2_adjudication_ledger import load_ledger_entries
from cochrane_bench.tasks.task2_candidate_rejection import load_rejections
from cochrane_bench.tasks.task2_study_closure import closure_by_study, load_closures
from cochrane_bench.tasks.task2_study_status import effective_study_status, orphan_closures
from cochrane_bench.text_utils import (
    author_names_equal,
    citation_match_key,
    citation_squash_key,
    first_page,
    journals_match,
    keys_reconcile,
    titles_near_match,
)

StudyKey = tuple[str, str, str]  # (pmcid, kind, study_id)

# Field-flag vocabulary shared with the frontend (adjudication.js colors on
# these exact strings): "match" green, "close" amber, "diff" red, "missing"
# gray (one side has no value -- absence of evidence, so never red).
FLAG_MATCH = "match"
FLAG_CLOSE = "close"
FLAG_DIFF = "diff"
FLAG_MISSING = "missing"

_PMID_RE = re.compile(r"^[0-9]{1,9}$")

_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


def is_valid_pmid(pmid: str) -> bool:
    """Syntactic check only (PubMed IDs are plain integers) -- used to reject
    a mispasted DOI/accession before it ever reaches EFetch or the ledger.

    ``.fullmatch``, not ``.match``: Python's ``$`` in ``_PMID_RE`` matches
    just before a trailing newline, so ``.match("123\\n")`` is True even
    though "123\\n" is not a bare PMID -- a ledger row written with that
    value would never equal "123" again in retract's filter, UI
    comparisons, or gold-build merges."""
    return bool(_PMID_RE.fullmatch(pmid))


def _normalize_doi(doi: Optional[str]) -> str:
    """Thin wrapper around ``data_io.cochrane_data_package.normalize_doi``
    (the exact function ``verify_candidate`` matches DOIs with, and the form
    ``Task2WorklistReference.doi`` is already stored in) -- strip the
    ``doi:``/URL prefix this module has always handled, then delegate so
    this also gets that function's internal-whitespace removal (the corpus
    has ``'10.1016/ S2213-2600(21)00022-9'``; without delegating, this used
    to paint a false DOI MISMATCH on a pair the pipeline correctly accepts)."""
    if not doi:
        return ""
    return normalize_doi(_DOI_PREFIX_RE.sub("", doi.strip()))


# Mirrors resolve_task2_pmids._BIBLIOGRAPHIC_PREFIX_MIN_LEN: a prefix
# relationship is only trusted once the SHORTER key is at least this long,
# so a short generic title (e.g. "Letter") can't trivially prefix-match an
# unrelated longer one.
_TITLE_PREFIX_MIN_LEN = 30


def _title_flag(ref_title: str, rec_title: str) -> str:
    if not ref_title.strip() or not rec_title.strip():
        return FLAG_MISSING
    key_ref, key_rec = citation_match_key(ref_title), citation_match_key(rec_title)
    if key_ref == key_rec:
        return FLAG_MATCH
    if citation_squash_key(ref_title) == citation_squash_key(rec_title):
        return FLAG_MATCH
    # Word-boundary prefix either way (PubMed often appends a collective-
    # author group name to the title) -- mirrors
    # text_utils.keys_reconcile's exact-or-prefix rule, guarded by the same
    # minimum-length rule resolve_task2_pmids.verify_candidate's rule (3)
    # applies -- close, not a mismatch.
    shorter_len = min(len(key_ref), len(key_rec))
    if shorter_len >= _TITLE_PREFIX_MIN_LEN and keys_reconcile(key_ref, key_rec):
        return FLAG_CLOSE
    if titles_near_match(ref_title, rec_title):
        return FLAG_CLOSE
    return FLAG_DIFF


def _author_flag(ref_authors: list[str], rec_authors: list[str]) -> str:
    ref_first = next((a for a in ref_authors if a.strip()), "")
    rec_nonempty = [a for a in rec_authors if a.strip()]
    if not ref_first or not rec_nonempty:
        return FLAG_MISSING
    if author_names_equal(ref_first, rec_nonempty[0], allow_swap=True):
        return FLAG_MATCH
    # First author found elsewhere in the candidate's author list (author
    # order differs between a Cochrane citation and PubMed surprisingly
    # often) -- worth amber, not red.
    if any(author_names_equal(ref_first, a, allow_swap=True) for a in rec_nonempty[1:]):
        return FLAG_CLOSE
    return FLAG_DIFF


def _year_flag(ref_year: Optional[int], rec_year: Optional[int]) -> str:
    if ref_year is None or rec_year is None:
        return FLAG_MISSING
    if ref_year == rec_year:
        return FLAG_MATCH
    if abs(ref_year - rec_year) == 1:  # online-first vs print (CLAUDE.md)
        return FLAG_CLOSE
    return FLAG_DIFF


def _journal_flag(ref_source: str, rec_journal: str) -> str:
    if not ref_source.strip() or not rec_journal.strip():
        return FLAG_MISSING
    return FLAG_MATCH if journals_match(ref_source, rec_journal) else FLAG_DIFF


def _volume_flag(ref_volume: str, rec_volume: str) -> str:
    if not ref_volume.strip() or not rec_volume.strip():
        return FLAG_MISSING
    return FLAG_MATCH if ref_volume.strip().lower() == rec_volume.strip().lower() else FLAG_DIFF


def _pages_flag(ref_pages: str, rec_first_page: str) -> str:
    # text_utils.first_page on BOTH sides (idempotent on the record side,
    # which parse_pubmed_xml already normalized) -- never a naive split, per
    # CLAUDE.md's two-page-helpers note.
    ref_fp, rec_fp = first_page(ref_pages or ""), first_page(rec_first_page or "")
    if not ref_fp or not rec_fp:
        return FLAG_MISSING
    return FLAG_MATCH if ref_fp == rec_fp else FLAG_DIFF


def _doi_flag(ref_doi: Optional[str], rec_doi: Optional[str]) -> str:
    ref_norm, rec_norm = _normalize_doi(ref_doi), _normalize_doi(rec_doi)
    if not ref_norm or not rec_norm:
        return FLAG_MISSING
    return FLAG_MATCH if ref_norm == rec_norm else FLAG_DIFF


def field_match_flags(
    *,
    ref_title: str,
    ref_authors: list[str],
    ref_source: str,
    ref_year: Optional[int],
    ref_volume: str,
    ref_pages: str,
    ref_doi: Optional[str],
    rec_title: str,
    rec_authors: list[str],
    rec_journal: str,
    rec_year: Optional[int],
    rec_volume: str,
    rec_first_page: str,
    rec_doi: Optional[str],
) -> dict[str, str]:
    """Field-by-field comparison of one Cochrane reference against one PubMed
    record, using the SAME normalizations the resolution pipeline matches
    with (``citation_match_key``, ``journals_match``, ``first_page``,
    ``author_names_equal``) so the UI's colors agree with what the pipeline
    would/did decide. Pure display metadata -- see the module docstring."""
    return {
        "title": _title_flag(ref_title, rec_title),
        "author": _author_flag(ref_authors, rec_authors),
        "journal": _journal_flag(ref_source, rec_journal),
        "year": _year_flag(ref_year, rec_year),
        "volume": _volume_flag(ref_volume, rec_volume),
        "pages": _pages_flag(ref_pages, rec_first_page),
        "doi": _doi_flag(ref_doi, rec_doi),
    }


_RATIONALE_LABELS = (
    ("title", "title"),
    ("author", "first author"),
    ("journal", "journal"),
    ("year", "year"),
    ("volume", "volume"),
    ("pages", "first page"),
    ("doi", "DOI"),
)

_RATIONALE_VERDICTS = {
    FLAG_MATCH: "match",
    FLAG_CLOSE: "near-match",
    FLAG_DIFF: "MISMATCH",
}


def auto_rationale(flags: dict[str, str]) -> str:
    """Deterministic one-line draft rationale from the match flags -- a
    starting point the human edits, never a verdict. Skips fields with no
    value on one side ("missing" is absence of evidence, not a signal)."""
    parts = []
    for field, label in _RATIONALE_LABELS:
        verdict = _RATIONALE_VERDICTS.get(flags.get(field, FLAG_MISSING))
        if verdict:
            parts.append(f"{label} {verdict}")
    return "; ".join(parts)


def _resolve_record_authors(authors: list[str], collective_authors: list[str]) -> list[str]:
    """Fallback to PubMed's ``<CollectiveName>`` when the record has no
    personal authors -- see ``ArticleRecord.collective_authors``'s docstring
    on ``verify_candidate``'s collective-author waiver. Both the manual
    ``pmid_preview`` path and the queue-edge path call this SAME helper, or a
    candidate whose only author is a CollectiveName reads correctly in one
    view and wrongly (a false first-author MISMATCH) in the other."""
    return authors or collective_authors


def _flags_for_queue_row(row: Task2AdjudicationQueueRow) -> dict[str, str]:
    return field_match_flags(
        ref_title=row.title,
        ref_authors=row.authors,
        ref_source=row.source,
        ref_year=row.pub_year,
        ref_volume=row.volume,
        ref_pages=row.pages,
        ref_doi=row.doi,
        rec_title=row.record_title,
        rec_authors=_resolve_record_authors(row.record_authors, row.record_collective_authors),
        rec_journal=row.record_journal,
        rec_year=row.record_year,
        rec_volume=row.record_volume,
        rec_first_page=row.record_first_page,
        rec_doi=row.record_doi,
    )


def _flags_for_reference(ref: Task2WorklistReference, record: ArticleRecord) -> dict[str, str]:
    return field_match_flags(
        ref_title=ref.title,
        ref_authors=ref.authors,
        ref_source=ref.source,
        ref_year=ref.pub_year,
        ref_volume=ref.volume,
        ref_pages=ref.pages,
        ref_doi=ref.doi,
        rec_title=record.title,
        rec_authors=_resolve_record_authors(record.authors, record.collective_authors),
        rec_journal=record.journal,
        rec_year=record.pub_year,
        rec_volume=record.volume,
        rec_first_page=record.first_page,
        rec_doi=record.doi,
    )


# ---------------------------------------------------------------------------
# Loading + grouping.
# ---------------------------------------------------------------------------
def _load_worklist(tier: str, root: Optional[Path] = None) -> list[Task2StudyWorklistEntry]:
    return read_jsonl(tier_paths(tier, root)["task2_study_worklist"], Task2StudyWorklistEntry)


def _load_queue(tier: str, root: Optional[Path] = None) -> list[Task2AdjudicationQueueRow]:
    return read_jsonl(tier_paths(tier, root)["task2_adjudication_queue"], Task2AdjudicationQueueRow)


def _group_by_study(rows) -> dict[StudyKey, list]:
    grouped: dict[StudyKey, list] = {}
    for row in rows:
        grouped.setdefault((row.pmcid, row.kind, row.study_id), []).append(row)
    return grouped


def build_adjudication_worklist(tier: str, root: Optional[Path] = None) -> dict:
    """Study-level worklist for the adjudication UI: every study in the
    frozen population, annotated with its queue-edge count, the
    verifier-accepted priority signal, and any ledger/rejection/closure rows
    already written for it. ``adjudicated`` comes from the LEDGER (not the
    worklist row's ``state``) so a verdict saved seconds ago shows up
    without waiting for the next ``process-study-worklist`` run to fold it
    back in -- rejections and closures are read the same way, for the same
    reason. The settled/pending-edge accounting, ranking, and
    closed/effective-state facts all come from
    ``tasks.task2_study_status.effective_study_status`` -- the single place
    that logic lives (see that module's own docstring); this function only
    loads the four input files and reshapes the projection into this
    endpoint's existing response shape."""
    entries = _load_worklist(tier, root)
    queue_by_study = _group_by_study(_load_queue(tier, root))
    ledger_by_study = _group_by_study(load_ledger_entries(tier, root))
    rejection_by_study = _group_by_study(load_rejections(tier, root))
    closures = load_closures(tier, root)
    closure_by_study_map = closure_by_study(closures)

    studies = []
    for entry in entries:
        key = (entry.pmcid, entry.kind, entry.study_id)
        edges = queue_by_study.get(key, [])
        ledger = ledger_by_study.get(key, [])
        rejections = rejection_by_study.get(key, [])
        closure = closure_by_study_map.get(key)
        status = effective_study_status(entry, edges, ledger, rejections, closure)
        # Edges whose candidate PMID has been rejected, counted at the edge
        # level (not the pmid level) like n_queue_edges/n_pending_edges --
        # the same candidate PMID can appear on more than one reference's
        # edge for a study.
        rejected_pmid_set = set(status["rejected_pmids"])
        n_rejected_edges = sum(1 for row in edges if row.candidate_pmid in rejected_pmid_set)
        # "Every candidate rejected" requires at least one queue edge to
        # begin with, or a study with zero candidates (a large share of the
        # population) would misread as "all rejected" rather than "nothing
        # queued yet". Rejecting every candidate collapses n_pending_edges to
        # 0, but -- unlike a ledger row -- a rejection never sets
        # `adjudicated`, so `effective_study_status` falls through to its
        # last branch and the study STAYS at rank 2 (the same bucket as a
        # study with zero candidates, still `actionable`) UNLESS a human has
        # separately closed it: rejecting every candidate a human has seen
        # so far says nothing about whether more candidates could still turn
        # up, so it deliberately does not make the study look done on its
        # own. `all_candidates_rejected` here is a display-only flag for the
        # UI, not a ranking input.
        all_candidates_rejected = bool(edges) and not status["pending_edges"] and bool(rejections)
        studies.append(
            {
                "pmcid": entry.pmcid,
                "tier": entry.tier,
                "kind": entry.kind,
                "study_id": entry.study_id,
                "cochrane_id": entry.cochrane_id,
                "stratum": entry.stratum,
                "state": entry.state,
                "exclusion_reason": entry.exclusion_reason,
                "n_references": len(entry.references),
                "n_queue_edges": len(edges),
                "n_pending_edges": len(status["pending_edges"]),
                "has_verifier_accepted": status["has_verifier_accepted"],
                "ledger_pmids": status["ledger_pmids"],
                "rejected_pmids": status["rejected_pmids"],
                "n_rejected_edges": n_rejected_edges,
                "all_candidates_rejected": all_candidates_rejected,
                "adjudicated": status["adjudicated"],
                "verified_pmids": list(entry.verified_pmids),
                "sort_rank": status["sort_rank"],
                # True when the study still has something for a human to
                # act on right now -- the JS worklist's default "todo"
                # filter switches to this instead of re-deriving rank<3.
                "actionable": status["actionable"],
                # --- study-level closure (new fields; all default to
                # closed=False/closure=None/closure_stale=False/
                # conflict=False/effective_state==state when no closure file
                # exists at all -- see effective_study_status's docstring). ---
                "closed": status["closed"],
                "closure": closure.model_dump() if closure is not None else None,
                "closure_stale": status["closure_stale"],
                "conflict": status["conflict"],
                "effective_state": status["effective_state"],
            }
        )
    studies.sort(key=lambda s: (s["sort_rank"], s["pmcid"], s["kind"], s["study_id"]))

    state_counts: dict[str, int] = {}
    for s in studies:
        state_counts[s["state"]] = state_counts.get(s["state"], 0) + 1
    closed_by_reason: dict[str, int] = {}
    for s in studies:
        if s["closed"]:
            closed_by_reason[s["closure"]["reason"]] = closed_by_reason.get(s["closure"]["reason"], 0) + 1
    return {
        "tier": tier,
        "total_count": len(studies),
        "adjudicated_count": sum(1 for s in studies if s["adjudicated"]),
        "with_candidates_count": sum(1 for s in studies if s["n_queue_edges"]),
        "state_counts": state_counts,
        # --- study-level closure aggregates (new; see build_adjudication_worklist's
        # own module-level docstring reference above) ---
        "closed_count": sum(1 for s in studies if s["closed"]),
        "closed_by_reason": closed_by_reason,
        "stale_closure_count": sum(1 for s in studies if s["closure_stale"]),
        "conflict_count": sum(1 for s in studies if s["conflict"]),
        "orphan_closure_count": len(orphan_closures(entries, closures)),
        "studies": studies,
    }


def find_worklist_entry(
    tier: str, pmcid: str, kind: str, study_id: str, root: Optional[Path] = None
) -> Optional[Task2StudyWorklistEntry]:
    for entry in _load_worklist(tier, root):
        if entry.pmcid == pmcid and entry.kind == kind and entry.study_id == study_id:
            return entry
    return None


def study_detail(
    tier: str, pmcid: str, kind: str, study_id: str, root: Optional[Path] = None
) -> Optional[dict]:
    """Everything the UI needs to adjudicate one study: the frozen worklist
    entry (references included), its queue edges with match flags + a draft
    rationale each, and the ledger/rejection/closure rows already written.
    ``None`` when the study is not in this tier's frozen worklist.

    Detecting a ledger/rejection conflict for the same (study, pmid) pair --
    both files disagreeing about the same candidate -- is a write-time
    concern, not this reader's: this only surfaces both verdicts (``edges``'
    per-row ``rejection`` plus the top-level ``ledger``/``rejections``
    lists) so a human looking at the study can see the contradiction. A
    ledger-vs-closure conflict is handled the same way, via the ``conflict``
    field ``tasks.task2_study_status.effective_study_status`` computes."""
    entry = find_worklist_entry(tier, pmcid, kind, study_id, root)
    if entry is None:
        return None

    key = (pmcid, kind, study_id)
    edges = _group_by_study(_load_queue(tier, root)).get(key, [])
    # Verifier-accepted first within each reference -- the queue's own
    # priority signal (never an auto-adopt; see the schema's docstring).
    edges.sort(key=lambda r: (r.reference_index, not r.verifier_accepted, r.candidate_pmid))
    ledger = _group_by_study(load_ledger_entries(tier, root)).get(key, [])
    rejections = _group_by_study(load_rejections(tier, root)).get(key, [])
    rejection_by_pmid = {row.pmid: row for row in rejections}
    closure = closure_by_study(load_closures(tier, root)).get(key)
    status = effective_study_status(entry, edges, ledger, rejections, closure)

    edge_dicts = []
    for row in edges:
        flags = _flags_for_queue_row(row)
        d = row.model_dump()
        d["match_flags"] = flags
        d["auto_rationale"] = auto_rationale(flags)
        # A human's own past rejection of this exact candidate, if any --
        # so they can see their prior call instead of re-deciding blind.
        rejection = rejection_by_pmid.get(row.candidate_pmid)
        d["rejection"] = rejection.model_dump() if rejection is not None else None
        edge_dicts.append(d)

    return {
        "study": entry.model_dump(),
        "edges": edge_dicts,
        "ledger": [row.model_dump() for row in ledger],
        "rejections": [row.model_dump() for row in rejections],
        "source_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        # --- study-level closure (new fields) ---
        "closed": status["closed"],
        "closure": closure.model_dump() if closure is not None else None,
        "closure_stale": status["closure_stale"],
        "conflict": status["conflict"],
        "effective_state": status["effective_state"],
    }


# ---------------------------------------------------------------------------
# PMID preview for pending studies (paste a PMID -> same comparison view).
# ---------------------------------------------------------------------------
def load_record_cache(tier: str, root: Optional[Path] = None) -> dict[str, ArticleRecord]:
    """pmid -> ArticleRecord from ``efetch_record_cache.jsonl`` (empty dict
    when the file doesn't exist). The app factory loads this once and keeps
    it in memory for the server's lifetime -- the file is append-only and
    entries are never invalidated (see paths.py), so staleness is not a
    concern within a session."""
    path = tier_paths(tier, root)["efetch_record_cache"]
    return {record.pmid: record for record in read_jsonl(path, ArticleRecord)}


def pmid_preview(
    tier: str,
    pmid: str,
    entry: Task2StudyWorklistEntry,
    record_cache: dict[str, ArticleRecord],
    *,
    allow_fetch: bool = False,
    fetch_email: str = "",
    fetch_api_key: Optional[str] = None,
    fetch_delay: float = 0.34,
    root: Optional[Path] = None,
) -> dict:
    """Look up ``pmid`` (cache first, then -- only with ``allow_fetch`` -- a
    single live EFetch) and compare it against every reference of ``entry``.

    A live-fetched record is appended to ``efetch_record_cache.jsonl``
    immediately (incremental-persistence rule) and added to the in-memory
    ``record_cache`` -- under BOTH the requested ``pmid`` and the fetched
    record's own (NCBI-canonical) ``record.pmid``: a zero-padded pasted PMID
    (the regex accepts it) or one NCBI has merged/replaced never populates
    under the requested key otherwise, so every re-check would miss the
    cache, re-fetch live, and append another duplicate row. Only the
    canonical record is ever written to disk -- the requested-key entry is
    in-memory only, so the file never gains a duplicate row for the same
    underlying record. A PMID that EFetch returns nothing for yields
    ``found=False`` -- never any persisted negative (CLAUDE.md).
    """
    record = record_cache.get(pmid)
    fetched_live = False
    error = None
    if record is None and allow_fetch:
        from cochrane_bench.data_io.pubmed_client import efetch_by_pmids

        try:
            fetched = efetch_by_pmids(
                [pmid], email=fetch_email, api_key=fetch_api_key, api_delay=fetch_delay
            )
        except Exception as exc:  # network trouble is a UI message, not a 500
            fetched = []
            # str(exc) on a requests HTTPError/ConnectionError embeds the
            # full request URL, including api_key=... and email=... query
            # params (efetch_by_pmids puts both there) -- redact before this
            # ever reaches the browser.
            redacted = re.sub(r"(api_key|email)=[^&\s]+", r"\1=REDACTED", str(exc))
            error = f"EFetch failed: {type(exc).__name__}: {redacted}"
        if fetched:
            record = fetched[0]
            fetched_live = True
            record_cache[record.pmid] = record
            record_cache[pmid] = record
            append_jsonl(tier_paths(tier, root)["efetch_record_cache"], record)

    if record is None:
        return {
            "pmid": pmid,
            "found": False,
            "fetched_live": False,
            "record": None,
            "per_reference": [],
            "error": error,
        }

    per_reference = []
    for ref in entry.references:
        flags = _flags_for_reference(ref, record)
        per_reference.append(
            {
                "reference_index": ref.reference_index,
                "match_flags": flags,
                "auto_rationale": auto_rationale(flags),
            }
        )
    record_dict = record.model_dump()
    record_dict.pop("abstract", None)  # never ship abstract text to the page
    return {
        "pmid": pmid,
        "found": True,
        "fetched_live": fetched_live,
        "record": record_dict,
        "per_reference": per_reference,
        "error": None,
    }
