"""Issue #17 step 0: freeze the "no verified PubMed PMID" study population.

Offline and deterministic only. This module builds and freezes
``data/processed/{tier}/task2_study_worklist.jsonl`` so that later stages
(network candidate generation, human adjudication, gold updates) all operate
on one fixed population instead of one that drifts under them as
``resolve-task2-pmids`` keeps improving recall. It never resolves a PMID,
never calls the network, and never touches scoring or gold.

Population rule (study = ``(pmcid, kind, study_id)``):

1. Take every study with >= 1 reference row that is
   ``status == "unresolved"`` and ``unresolved_reason == "no_match_found"``.
2. Drop any such study that also carries a sibling reference row with
   ``status == "resolved"`` and a non-empty ``resolved_pmid`` -- that study
   is already covered by a sibling reference and is not a gold-loss risk
   (issue #17 owner decision).

Stratum rule (over ALL of a target study's joined references, not just its
``no_match_found`` ones):

- ``has_doi``    = any reference has a non-empty ``doi``
- ``rich``       = any reference has non-empty ``source`` AND ``title`` AND
  ``authors`` AND ``pub_year``
- ``journalish`` = any reference whose ``reference_type.upper()`` is in
  ``{"JOURNAL_ARTICLE", "JOUR", ""}``

A: ``has_doi``; B: ``elif rich and journalish``; C: ``elif rich``; D: otherwise.

See ``schemas.Task2StudyWorklistEntry``/``Task2WorklistReference`` for why the
shape is what it is (in particular: ``verified_pmids`` is positive-only, and
the freeze guard below is the whole point of this chunk).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from cochrane_bench.corpus.manifest import (
    append_jsonl,
    read_jsonl,
    read_manifest,
    write_jsonl_atomic,
)
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    PackageReferenceEvidence,
    PackageStudyEvidence,
    ReferenceResolution,
    Task2Evidence,
    Task2StudyWorklistEntry,
    Task2WorklistReference,
    Tier,
)
from cochrane_bench.tasks.resolve_task2_pmids import compact_resolution_rows

# Same set resolve_task2_pmids/audit_task2_recall use for "reads like an
# ordinary journal article" -- an empty reference_type is treated as
# journalish because most legacy JATS ref-lists never populate it at all.
JOURNALISH_TYPES = frozenset({"JOURNAL_ARTICLE", "JOUR", ""})

StudyKey = tuple[str, str, str]  # (pmcid, kind, study_id)


# ---------------------------------------------------------------------------
# Pure builder -- no I/O. Callers (below, and the CLI) load inputs first.
# ---------------------------------------------------------------------------
def _study_evidence_lookup(
    evidence_list: list[Task2Evidence],
) -> dict[StudyKey, PackageStudyEvidence]:
    """``(pmcid, kind, study_id)`` -> ``PackageStudyEvidence``, across every
    evidence file. ``kind`` is part of the key here (unlike
    ``resolve_task2_pmids._build_reference_lookup``, which addresses by
    reference alone and never needs it) because a ``Task2StudyWorklistEntry``
    is itself keyed by ``(pmcid, kind, study_id)`` -- an included/excluded
    name collision, while not expected in practice, must not silently merge
    two different studies here."""
    lookup: dict[StudyKey, PackageStudyEvidence] = {}
    for evidence in evidence_list:
        for study in evidence.studies:
            lookup[(evidence.pmcid, study.kind, study.study_id)] = study
    return lookup


ReferenceKey = tuple[str, str, str, int]  # (pmcid, kind, study_id, reference_index)


def _reference_lookup(
    evidence_list: list[Task2Evidence],
) -> dict[ReferenceKey, PackageReferenceEvidence]:
    """``(pmcid, kind, study_id, reference_index)`` -> ``PackageReferenceEvidence``.

    Deliberately this module's OWN lookup rather than
    ``resolve_task2_pmids._build_reference_lookup`` (whose key is
    ``(pmcid, study_id, reference_index)`` -- no ``kind``, so on a
    same-``study_id`` included/excluded collision it lets "the later-seen
    evidence file wins", which is fine for that module because it never
    addresses a row by ``kind`` at all). This module's own entries ARE keyed
    by ``kind`` (see ``_study_evidence_lookup`` above), so reusing the
    ``kind``-less lookup would join whichever group's references were read
    last onto BOTH the included and the excluded entry -- two worklist rows
    silently sharing one bibliography. Keeping this lookup keyed by ``kind``
    keeps the module internally consistent instead. Do not "simplify" these
    two lookups back into one shared helper."""
    lookup: dict[ReferenceKey, PackageReferenceEvidence] = {}
    for evidence in evidence_list:
        for study in evidence.studies:
            for reference_index, reference in enumerate(study.references):
                lookup[(evidence.pmcid, study.kind, study.study_id, reference_index)] = reference
    return lookup


def _assert_resolution_cache_complete(
    tier: str,
    resolution_rows: list[ReferenceResolution],
    reference_lookup: dict[ReferenceKey, PackageReferenceEvidence],
) -> None:
    """Raise loudly if any reference anywhere in the tier's ``task2_evidence``
    has no corresponding row in the (already-compacted)
    ``pmid_resolution_cache.jsonl``.

    This is the mirror image of the per-row ``RuntimeError`` in
    ``build_study_worklist`` below (a resolution row with no evidence
    reference) -- together the two checks make "every reference has exactly
    one resolution row" a precondition this module enforces rather than
    assumes. A resolve-task2-pmids run that used ``--limit``, or one that was
    interrupted (CLAUDE.md: ``--limit`` is NOT chunk-resumable), leaves gaps
    that are invisible if only the rows that exist are trusted: a study whose
    OTHER references were simply never attempted looks like "no resolved
    sibling" and enters the population with a truncated ``references``
    snapshot and a stratum computed from a subset (false positive); a study
    whose EVERY reference was skipped carries no ``no_match_found`` row at
    all and never enters the population even though it may belong there
    (false negative) -- and the freeze guard then makes either mistake
    permanent. Checked over the WHOLE tier, not just studies that would enter
    the population, because the false-negative direction is exactly the
    studies the population-restricted view never sees."""
    resolved_keys = {
        (row.pmcid, row.kind, row.study_id, row.reference_index) for row in resolution_rows
    }
    missing = sorted(set(reference_lookup) - resolved_keys)
    if not missing:
        return
    affected_studies = sorted({(pmcid, kind, study_id) for pmcid, kind, study_id, _ in missing})
    examples = affected_studies[:5]
    raise RuntimeError(
        f"tier {tier!r}: {len(missing)} reference(s) across "
        f"{len(affected_studies)} stud(y/ies) in task2_evidence have NO row in "
        f"pmid_resolution_cache.jsonl -- the resolution cache is INCOMPLETE "
        f"(resolve-task2-pmids was run with --limit, or was interrupted mid-run), "
        f"so the worklist population computed from it cannot be trusted. "
        f"Affected studies (pmcid, kind, study_id), first {len(examples)} of "
        f"{len(affected_studies)}: {examples}. Remedy: finish `resolve-task2-pmids` "
        f"for this tier WITHOUT --limit, then re-run build-task2-study-worklist."
    )


def _stratum(references: list[PackageReferenceEvidence]) -> Literal["A", "B", "C", "D"]:
    has_doi = any(ref.doi for ref in references)
    rich = any(
        ref.source and ref.title and ref.authors and ref.pub_year for ref in references
    )
    journalish = any(
        (ref.reference_type or "").upper() in JOURNALISH_TYPES for ref in references
    )
    if has_doi:
        return "A"
    if rich and journalish:
        return "B"
    if rich:
        return "C"
    return "D"


def _candidate_pmids(row: ReferenceResolution) -> list[str]:
    """Every distinct, non-empty candidate PMID ``row`` recorded (order
    preserved, de-duplicated -- several methods can independently propose the
    same candidate)."""
    seen: list[str] = []
    for candidate in row.candidates:
        if candidate.candidate_pmid and candidate.candidate_pmid not in seen:
            seen.append(candidate.candidate_pmid)
    return seen


def build_study_worklist(
    tier: Tier,
    resolution_rows: list[ReferenceResolution],
    evidence_list: list[Task2Evidence],
    cochrane_ids: Optional[dict[str, str]] = None,
) -> tuple[list[Task2StudyWorklistEntry], dict]:
    """Build the frozen step-0 worklist for one tier.

    Pure: no I/O, no network. ``resolution_rows`` MUST already be compacted
    to one row per reference identity (see
    ``tasks.resolve_task2_pmids.compact_resolution_rows``) -- this function
    does not call it itself, so it stays a plain function of already-decided
    inputs that a test can drive with synthetic objects. ``evidence_list``
    is the tier's parsed ``Task2Evidence`` objects. Every row/evidence file
    passed in is assumed to already belong to ``tier`` -- callers run this
    once per tier, same as every other per-tier builder in this repo.

    A reference row that matched no evidence reference is a data-integrity
    bug, not an expected case: the join was measured complete (0 misses) on
    real data (issue #17), so this raises loudly rather than silently
    emitting a half-populated ``Task2WorklistReference``. The mirror-image
    gap -- an evidence reference with no resolution row at all, e.g. from a
    ``resolve-task2-pmids --limit`` run or an interrupted one -- is just as
    fatal to trust in the output and is checked up front, over the WHOLE
    tier, via ``_assert_resolution_cache_complete``: an incomplete cache
    silently produces both a wrong population (studies with a truncated
    ``references``/``stratum``) and a missing one (studies whose every
    reference was skipped never surface at all), and the freeze guard would
    otherwise make either mistake permanent.

    Returns ``(entries, summary)``. ``entries`` is sorted by
    ``(pmcid, kind, study_id)``, each entry's ``references`` sorted by
    ``reference_index`` -- deterministic, so two runs over an unchanged
    population are byte-identical. ``summary`` is a plain dict (stratum x
    kind counts, review/study/reference counts) for the CLI to print.
    """
    reference_lookup = _reference_lookup(evidence_list)
    _assert_resolution_cache_complete(tier, resolution_rows, reference_lookup)
    study_lookup = _study_evidence_lookup(evidence_list)
    cochrane_ids = cochrane_ids or {}

    by_study: dict[StudyKey, list[ReferenceResolution]] = {}
    for row in resolution_rows:
        by_study.setdefault((row.pmcid, row.kind, row.study_id), []).append(row)

    target_keys: list[StudyKey] = []
    for key, rows in by_study.items():
        has_no_match = any(
            r.status == "unresolved" and r.unresolved_reason == "no_match_found"
            for r in rows
        )
        if not has_no_match:
            continue
        has_resolved_sibling = any(
            r.status == "resolved" and r.resolved_pmid for r in rows
        )
        if has_resolved_sibling:
            continue
        target_keys.append(key)

    entries: list[Task2StudyWorklistEntry] = []
    for pmcid, kind, study_id in sorted(target_keys):
        rows = sorted(by_study[(pmcid, kind, study_id)], key=lambda r: r.reference_index)
        joined_refs: list[PackageReferenceEvidence] = []
        worklist_refs: list[Task2WorklistReference] = []
        for row in rows:
            ref = reference_lookup.get((pmcid, kind, study_id, row.reference_index))
            if ref is None:
                raise RuntimeError(
                    f"no task2_evidence reference for resolution row "
                    f"{tier}/{pmcid}/{kind}/{study_id}/#{row.reference_index} -- "
                    f"the reference join is expected to be complete (issue #17: "
                    f"0 misses measured); rebuild task2_evidence before retrying"
                )
            joined_refs.append(ref)
            worklist_refs.append(
                Task2WorklistReference(
                    reference_index=row.reference_index,
                    crs_id=ref.crs_id,
                    reference_type=ref.reference_type,
                    title=ref.title,
                    authors=list(ref.authors),
                    source=ref.source,
                    pub_year=ref.pub_year,
                    volume=ref.volume,
                    issue=ref.issue,
                    pages=ref.pages,
                    doi=ref.doi,
                    embedded_pubmed_raw=ref.embedded_pubmed_raw,
                    unresolved_reason=row.unresolved_reason,
                    candidate_pmids=_candidate_pmids(row),
                )
            )

        study_evidence = study_lookup.get((pmcid, kind, study_id))
        exclusion_reason = (
            study_evidence.exclusion_reason
            if study_evidence is not None and kind == "excluded"
            else ""
        )

        entries.append(
            Task2StudyWorklistEntry(
                pmcid=pmcid,
                tier=tier,
                study_id=study_id,
                kind=kind,
                cochrane_id=cochrane_ids.get(pmcid),
                stratum=_stratum(joined_refs),
                exclusion_reason=exclusion_reason,
                references=worklist_refs,
            )
        )

    return entries, _summarize(entries)


def _summarize(entries: list[Task2StudyWorklistEntry]) -> dict:
    strata: dict[str, dict[str, int]] = {}
    reviews: set[str] = set()
    reference_count = 0
    for entry in entries:
        reviews.add(entry.pmcid)
        reference_count += len(entry.references)
        bucket = strata.setdefault(entry.stratum, {"included": 0, "excluded": 0})
        bucket[entry.kind] += 1
    return {
        "study_count": len(entries),
        "review_count": len(reviews),
        "reference_count": reference_count,
        "included_count": sum(1 for e in entries if e.kind == "included"),
        "excluded_count": sum(1 for e in entries if e.kind == "excluded"),
        "strata": strata,
    }


# ---------------------------------------------------------------------------
# I/O: load inputs, then freeze-guard the write.
# ---------------------------------------------------------------------------
def load_inputs(
    tier: str, root: Optional[Path] = None
) -> tuple[list[ReferenceResolution], list[Task2Evidence], dict[str, str]]:
    """Load and compact one tier's resolution cache + evidence + a cheap
    pmcid -> cochrane_id lookup (from the already-built corpus manifest --
    no extra parsing needed)."""
    paths = tier_paths(tier, root)
    rows = compact_resolution_rows(
        read_jsonl(paths["pmid_resolution_cache"], ReferenceResolution)
    )
    evidence_dir = paths["task2_evidence"]
    evidence_list = (
        [
            Task2Evidence.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted(evidence_dir.glob("*.json"))
        ]
        if evidence_dir.exists()
        else []
    )
    cochrane_ids = {
        entry.pmcid: entry.cochrane_id
        for entry in read_manifest(paths["manifest"])
        if entry.cochrane_id
    }
    return rows, evidence_list, cochrane_ids


def _is_adjudicated(entry: Task2StudyWorklistEntry) -> bool:
    """Whether ``entry`` carries any human (or automated) adjudication
    beyond the builder's own defaults -- used only to report how many
    adjudicated rows a ``--refreeze`` would drop."""
    return (
        entry.state != "pending"
        or bool(entry.verified_pmids)
        or bool(entry.rationale)
        or bool(entry.adjudicated_by)
        or bool(entry.adjudicated_on)
    )


def freeze_study_worklist(
    tier: str,
    built_entries: list[Task2StudyWorklistEntry],
    root: Optional[Path] = None,
    refreeze: bool = False,
) -> dict:
    """Write ``built_entries`` to the tier's worklist file, guarding against
    silently mixing two different populations (CLAUDE.md / issue #17's
    "never mix results computed against different populations").

    - No existing file: write it (all rows start ``state="pending"``).
    - Existing file, SAME population (identical ``(pmcid, kind, study_id)``
      key set): rewrite it, but every adjudication field (``state``,
      ``verified_pmids``, ``rationale``, ``adjudicated_by``,
      ``adjudicated_on``) is copied over from the existing row for that key
      -- refreshing the bibliographic snapshot must never discard a human's
      judgment.
    - Existing file, DRIFTED population (keys added and/or removed) and
      ``refreeze=False``: the file is left untouched; the returned dict
      reports exactly what changed so the caller can tell the user to pass
      ``--refreeze`` if the new population is intended.
    - Existing file, drifted, ``refreeze=True``: writes the new population
      (still preserving adjudication fields for surviving keys). Any dropped
      row that already carries adjudication (``_is_adjudicated``) is first
      APPENDED to the tier's ``task2_study_worklist_dropped`` sidecar --
      never overwritten, so successive refreezes accumulate -- before the
      new manifest is written, and the count is reported. A dropped row
      that is still ``state == "pending"`` (the normal, desirable case: the
      pipeline finally resolved the study) is not worth preserving and is
      not written anywhere. The sidecar append skips a row that is already
      present with BYTE-IDENTICAL content (see the loop below), so a retry
      after this function raised/crashed between the sidecar append and the
      main-file write below cannot duplicate the same adjudication record --
      but a genuinely different re-drop of the same study (re-adjudicated
      differently since the last drop) still appends, because its content
      differs.

    Both writes below (the first-freeze branch and the rewrite/refreeze
    branch at the end) use ``write_jsonl_atomic``, not ``write_jsonl``: this
    file accumulates human adjudication that exists nowhere else in the
    repo, so a crash partway through a write must never leave a truncated
    file in its place.

    Returns a plain dict (not persisted) describing what happened, for the
    CLI to print. ``sidecar_appended_count`` is how many rows THIS call
    actually appended to the sidecar (0 when every dropped-adjudicated row
    was already present byte-identical, e.g. a retry after a crash between
    the sidecar append and the main-file write below). ``dropped_sidecar_path``
    is ``None`` unless ``sidecar_appended_count`` is non-zero -- it must not
    imply a fresh append when the retry case appended nothing.
    """
    paths = tier_paths(tier, root)
    path = paths["task2_study_worklist"]
    sidecar_path = paths["task2_study_worklist_dropped"]

    if not path.exists():
        write_jsonl_atomic(path, built_entries)
        return {
            "written": True,
            "first_freeze": True,
            "refrozen": False,
            "drifted": False,
            "added": [],
            "removed": [],
            "added_count": 0,
            "removed_count": 0,
            "dropped_adjudicated_count": 0,
            "sidecar_appended_count": 0,
            "dropped_sidecar_path": None,
            "entry_count": len(built_entries),
        }

    existing_entries = read_jsonl(path, Task2StudyWorklistEntry)
    existing_by_key: dict[StudyKey, Task2StudyWorklistEntry] = {
        (e.pmcid, e.kind, e.study_id): e for e in existing_entries
    }
    new_keys = {(e.pmcid, e.kind, e.study_id) for e in built_entries}
    existing_keys = set(existing_by_key)

    added = sorted(new_keys - existing_keys)
    removed = sorted(existing_keys - new_keys)
    drifted = bool(added or removed)

    if drifted and not refreeze:
        return {
            "written": False,
            "first_freeze": False,
            "refrozen": False,
            "drifted": True,
            "added": added,
            "removed": removed,
            "added_count": len(added),
            "removed_count": len(removed),
            "dropped_adjudicated_count": 0,
            "sidecar_appended_count": 0,
            "dropped_sidecar_path": None,
            "entry_count": len(existing_entries),
        }

    dropped_adjudicated_entries = [
        existing_by_key[key] for key in removed if _is_adjudicated(existing_by_key[key])
    ]
    dropped_sidecar_path: Optional[Path] = None
    sidecar_appended_count = 0
    if dropped_adjudicated_entries:
        # Dedup by exact serialized content, not by study key: a study can
        # legitimately be dropped, return to the population, be
        # re-adjudicated differently, and be dropped again -- those are two
        # distinct historical records and both must survive. Only an exact
        # repeat (a retry after a crash between this append and the
        # write_jsonl_atomic below) is a retry artifact worth skipping.
        existing_sidecar_lines = (
            set(sidecar_path.read_text(encoding="utf-8").splitlines())
            if sidecar_path.exists()
            else set()
        )
        for entry in dropped_adjudicated_entries:
            line = entry.model_dump_json()
            if line in existing_sidecar_lines:
                continue
            append_jsonl(sidecar_path, entry)
            existing_sidecar_lines.add(line)
            sidecar_appended_count += 1
        if sidecar_appended_count:
            dropped_sidecar_path = sidecar_path

    final_entries: list[Task2StudyWorklistEntry] = []
    for entry in built_entries:
        prior = existing_by_key.get((entry.pmcid, entry.kind, entry.study_id))
        if prior is not None:
            entry = entry.model_copy(
                update={
                    "state": prior.state,
                    "verified_pmids": list(prior.verified_pmids),
                    "rationale": prior.rationale,
                    "adjudicated_by": prior.adjudicated_by,
                    "adjudicated_on": prior.adjudicated_on,
                }
            )
        final_entries.append(entry)

    write_jsonl_atomic(path, final_entries)
    return {
        "written": True,
        "first_freeze": False,
        "refrozen": drifted and refreeze,
        "drifted": drifted,
        "added": added,
        "removed": removed,
        "added_count": len(added),
        "removed_count": len(removed),
        "dropped_adjudicated_count": len(dropped_adjudicated_entries),
        "sidecar_appended_count": sidecar_appended_count,
        "dropped_sidecar_path": dropped_sidecar_path,
        "entry_count": len(final_entries),
    }


def build_and_freeze(
    tier: str, root: Optional[Path] = None, refreeze: bool = False
) -> dict:
    """CLI-facing wrapper: load inputs, build, freeze-guard the write.
    Returns ``{"tier": tier, "summary": ..., "freeze": ...}``."""
    rows, evidence_list, cochrane_ids = load_inputs(tier, root)
    entries, summary = build_study_worklist(tier, rows, evidence_list, cochrane_ids)
    freeze = freeze_study_worklist(tier, entries, root, refreeze)
    return {"tier": tier, "summary": summary, "freeze": freeze}
