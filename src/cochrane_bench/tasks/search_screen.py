"""Task 2 gold: search & screening reconstruction.

Reproducing "the exact PubMed set a query returned at review time" is not
feasible (databases keep changing; CENTRAL/Embase are separate DBs). The gold
is therefore built from the measurable sets Cochrane records:

* ``included_pmids``  -- PMIDs of included studies.
* ``excluded_pmids``  -- PMIDs of studies that reached full-text screening and
  were then excluded (the screening-boundary label Cochrane uniquely provides).
* ``included_without_pmid`` -- included study_ids for which no PMID exists.
* ``excluded_reasons`` -- excluded_studies joined against
  characteristics_excluded to recover *why* each excluded study was excluded
  (see :func:`_match_excluded_reasons`).

``build_task2_gold`` optionally also merges in the offline
data-package-join + network-PubMed-resolution evidence built by
``data_io/cochrane_data_package.py`` (PR1) and
``tasks/resolve_task2_pmids.py`` (PR2) for the ~33 2024-2026-era reviews
whose JATS XML carries no PMID-bearing ref-list at all -- see
:func:`_evidence_contribution`. ``Task2Gold.pmid_provenance`` records which
pmids came from that merge (and by which resolution method), so a
network-verified pmid is never indistinguishable from one recovered directly
from the review's own XML.

Since 2026-09-02, ``Task2Evidence.source == "jats_references"`` (built by
``data_io/jats_reference_evidence.py``) is a second evidence source, for
reviews that have NO data package and are on the owner-maintained allowlist
``corpus/policy.py``'s ``JATS_REFERENCE_EVIDENCE_REVIEWS`` (e.g.
PMC12640735/CD015363, whose 603 JATS ``<ref>`` entries are fully structured
and carry no ``<pub-id pub-id-type="pmid">`` at all, and PMC12640750/CD015364,
the same shape apart from one embedded PMID on one excluded study).
:func:`_evidence_applies` gates the merge: the existing
``is_characteristics_derived_only`` check for ``data_package`` evidence, OR
"this is ``jats_references`` evidence and the review is on the allowlist" --
the merge is additive-only by construction, not because the review has zero
embedded PMIDs: ``build_jats_reference_evidence`` skips emitting a study that
already carries one, so a study with a native PMID keeps it untouched and
never appears in the evidence being merged. Removing a PMCID from the
allowlist switches the merge off on the very next ``build-gold`` run, without
touching any evidence file already written to disk. Provenance labels this
source's resolutions ``jats_<method>`` instead of ``package_<method>`` (see
:func:`_evidence_contribution`), and its excluded-side contribution fills
``pmids`` onto the review's own ``ExcludedStudyReason`` rows rather than
appending a second, evidence-sourced row per study -- see the merge block in
:func:`build_task2_gold`.

It also optionally merges the curated ``Task2AdjudicationLedgerEntry``
adjudication ledger (issue #17's study-level estimand, owner decision, issue
comment 5446536989) -- see the ledger-merge block in :func:`build_task2_gold`
and ``tasks/task2_adjudication_ledger.py``. Unlike the evidence/resolutions
merge above, the ledger merge is NOT gated on
``is_characteristics_derived_only`` -- that guard exists to keep *automated*
evidence merging away from reviews that already have native ref-list data; a
ledger row is a human's positive confirmation and applies to any review.

``Task2Gold.pmid_to_study_id``/``all_verified_pmids`` (the study-level
reference standard ``eval/metrics.score_task2`` scores against) are built
from the SAME three sources as ``included_pmids``/``excluded_pmids`` --
native ref-list studies, the evidence-merge ``*_by_key`` dicts, and ledger
entries -- so the two views can never drift apart. See
:func:`_collect_pmid_candidates`/:func:`_reduce_pmid_to_study_id`.
"""

from __future__ import annotations

import logging
from typing import Optional

from cochrane_bench.corpus.policy import (
    JATS_REFERENCE_EVIDENCE_REVIEWS,
    SUPPLEMENTARY_REFERENCE_EVIDENCE_REVIEWS,
)
from cochrane_bench.data_io.cochrane_data_package import is_characteristics_derived_only
from cochrane_bench.schemas import (
    CharacteristicsRow,
    ExcludedStudyReason,
    ReferenceResolution,
    ReviewDocument,
    StudyReference,
    Task2AdjudicationLedgerEntry,
    Task2Evidence,
    Task2Gold,
)
from cochrane_bench.text_utils import keys_reconcile, study_key

logger = logging.getLogger(__name__)

# ReferenceResolution.method values that are heuristic/search-based (vs.
# DOI/embedded-id, which are EFetch-verified but not a fuzzy search) --
# force needs_review, per PR2's confidence ordering. `package_title_words`
# belongs here too, and is arguably the most important member: it's the
# least-corroborated method in the pipeline (a relaxed AND-of-title-words
# search verified with bibliographic_match=False -- no independent
# bibliographic corroboration the way ECitMatch gives citation_matcher), so
# a gold PMID sourced from it must not be the one search method exempt from
# human review. `package_bibliographic_search` (issue #17 chunk A) belongs
# here for the same reason as the other three: it is a SEARCH, verified
# against verify_candidate path (e) alone with no independent corroboration
# beyond the reference's own recorded journal/volume/first-page/author --
# unlike citation_matcher, its query isn't cross-checked against NCBI's own
# bibliographic index (ECitMatch), so a gold PMID it produces still deserves
# human review, not an automatic pass. `package_author_journal_search`
# (issue #17 step 7) belongs here even more strongly than the other four: it
# has no title term at all (query is author+journal[+year] only), verified
# with bibliographic_match=False, so it is the single least-corroborated
# method in the whole pipeline -- exactly the kind of match this set exists
# to keep out of an automatic pass. `package_journal_page_search` (issue #17,
# owner's audit, comment 5445770162) belongs here for the same reason as
# `package_bibliographic_search`: it is a fuzzy SEARCH verified with
# bibliographic_match=False, so it is never corroborated against NCBI's own
# bibliographic index the way ECitMatch is -- a gold PMID it produces still
# deserves human review, not an automatic pass, regardless of which
# verify_candidate rule actually accepted it (path (e) included: this
# method's eligibility says nothing about whether the reference's OWN
# volume is correct, so an intact-volume reference can reach it and be
# accepted via path (e) exactly as for any other method's candidates --
# see resolve_task2_pmids._attempt_journal_page_search's docstring).
#
# Bare method names, without the `package_`/`jats_`/`supp_` prefix -- all prefixes
# get the SAME heuristic-ness verdict for the same underlying
# ReferenceResolution.method, since `_evidence_contribution` runs the exact
# same resolution pipeline over either evidence source and only the
# provenance-label prefix (see that function) differs. A method inserted
# here therefore applies to both a data-package-sourced AND a
# jats_references-sourced pmid built from it.
_HEURISTIC_RESOLUTION_METHOD_NAMES = (
    "citation_matcher",
    "bibliographic_search",
    "title_year",
    "title_words",
    "journal_page_search",
    "author_journal_search",
)
_HEURISTIC_RESOLUTION_METHODS = {
    f"{prefix}_{name}"
    for prefix in ("package", "jats", "supp")
    for name in _HEURISTIC_RESOLUTION_METHOD_NAMES
}


def _extract_reason(row: CharacteristicsRow) -> str:
    """Pull the exclusion-reason text out of a Characteristics-of-excluded-
    studies row. ``"reason for exclusion"`` is the exact raw_fields key both
    the vertical and wide-table parser paths use (see
    ``tests/test_cochrane_xml.py::test_characteristics_excluded``); fall back
    to joining every raw_fields value whose key merely contains "exclusion"
    for any oddly-labeled variant."""
    reason = row.raw_fields.get("reason for exclusion", "")
    if reason:
        return reason
    parts = [v for k, v in row.raw_fields.items() if "exclusion" in k and v]
    return "; ".join(parts)


def _match_excluded_reasons(
    excluded_studies: list[StudyReference],
    characteristics_excluded: list[CharacteristicsRow],
    *,
    allow_characteristics_fallback: bool = False,
) -> list[ExcludedStudyReason]:
    """Join ``excluded_studies`` (ref-list entries, carry PMIDs) against
    ``characteristics_excluded`` (Characteristics table rows, carry reason
    text) to recover why each excluded study was excluded.

    Primary match is exact ``ref_id`` equality. Any ``StudyReference`` left
    unmatched (empty ``ref_id``, or no characteristics row shares it) falls
    back to ``study_key`` equality and then :func:`keys_reconcile` fuzzy
    matching against whichever characteristics rows are still unclaimed --
    first match wins, mirroring ``_reconcile_study_ids`` in ``cochrane_xml.py``.
    ``StudyReference``s with no match at all, and rows with no recoverable
    reason text, are silently omitted (no reason data, not worth a record).
    When explicitly enabled and the ref-list is empty, retain reason-bearing
    Characteristics rows without PMIDs.
    """
    if allow_characteristics_fallback and not excluded_studies:
        return [
            ExcludedStudyReason(
                ref_id=row.ref_id or "", study_id=row.study_id, pmids=[], reason=reason
            )
            for row in characteristics_excluded
            if (reason := _extract_reason(row))
        ]

    by_ref_id: dict[str, CharacteristicsRow] = {
        row.ref_id: row for row in characteristics_excluded if row.ref_id
    }
    matched_row_ids: set[int] = set()
    results: list[ExcludedStudyReason] = []
    unmatched_studies: list[StudyReference] = []

    for study in excluded_studies:
        row = by_ref_id.get(study.ref_id) if study.ref_id else None
        if row is None:
            unmatched_studies.append(study)
            continue
        matched_row_ids.add(id(row))
        reason = _extract_reason(row)
        if reason:
            results.append(
                ExcludedStudyReason(
                    ref_id=study.ref_id,
                    study_id=study.study_id,
                    pmids=study.pmids,
                    reason=reason,
                )
            )

    for study in unmatched_studies:
        skey = study_key(study.study_id)
        candidates = [
            row for row in characteristics_excluded if id(row) not in matched_row_ids
        ]
        row = next(
            (r for r in candidates if study_key(r.study_id) == skey), None
        )
        if row is None:
            row = next(
                (r for r in candidates if keys_reconcile(skey, study_key(r.study_id))),
                None,
            )
        if row is None:
            continue
        matched_row_ids.add(id(row))
        reason = _extract_reason(row)
        if reason:
            results.append(
                ExcludedStudyReason(
                    ref_id=study.ref_id,
                    study_id=study.study_id,
                    pmids=study.pmids,
                    reason=reason,
                )
            )

    return results


# Public alias -- the `build-task2-evidence` CLI command needs the exact
# same excluded_studies-to-Characteristics-row join (so a
# jats_references-source Task2Evidence's exclusion_reason text matches what
# build_task2_gold's own `excluded_reasons` later computes for the same
# review) to pass into `data_io/jats_reference_evidence.build_jats_reference_
# evidence`, without reimplementing the join or importing a CLI-layer-private
# name across a `data_io/`-vs-`tasks/`/`cli/` layering boundary.
match_excluded_reasons = _match_excluded_reasons


def _reason_coverage(
    excluded_pmids: list[str], excluded_reasons: list[ExcludedStudyReason]
) -> float:
    """Fraction of distinct ``excluded_pmids`` covered by at least one
    recovered ``ExcludedStudyReason``. Returns 1.0 when there are no excluded
    PMIDs to cover (nothing to flag)."""
    if not excluded_pmids:
        return 1.0
    reasoned_pmids = {p for r in excluded_reasons for p in r.pmids}
    covered = sum(1 for p in set(excluded_pmids) if p in reasoned_pmids)
    return covered / len(set(excluded_pmids))


def _evidence_contribution(
    review: ReviewDocument,
    evidence: Task2Evidence,
    resolutions: list[ReferenceResolution],
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, str], list[ExcludedStudyReason]]:
    """Resolve one review's ``Task2Evidence`` + its ``ReferenceResolution``
    rows into ``(included_pmids_by_key, excluded_pmids_by_key,
    pmid_provenance, evidence_excluded_reasons)``.

    ``*_by_key`` are keyed by ``text_utils.study_key()`` (not the raw
    package study label) so they line up with ``review.included_studies``
    even when the package's own study name differs cosmetically from the
    Characteristics-row label it was joined to at PR1's evidence-build stage
    (an exact-``study_key`` join, not an exact-string one).

    Each ``PackageStudyEvidence.references[i]`` is aligned to the
    ``ReferenceResolution`` row sharing that same ``reference_index`` (plus
    ``study_id``/``kind``/``pmcid``) -- only ``status == "resolved"`` rows
    contribute a pmid; unresolved/ambiguous references contribute nothing,
    never a guess.

    ``pmid_provenance`` labels are prefixed ``package_``, ``jats_`` or ``supp_``
    depending on ``evidence.source`` (see the module docstring), never mixed
    for the same review's evidence.

    ``evidence_excluded_reasons`` is only ever populated for
    ``source in ("data_package", "supplementary_references")``: a ``jats_references``-source
    ``PackageStudyEvidence.exclusion_reason`` is a COPY of a reason already
    computed for ``review.excluded_studies`` by
    ``build_task2_gold``'s own ``_match_excluded_reasons`` call (see
    ``data_io/jats_reference_evidence.build_jats_reference_evidence``), so
    appending it here a second time would duplicate the reason row;
    ``build_task2_gold`` instead fills the resolved pmids directly onto its
    own row for that source.
    """
    res_index: dict[tuple[str, str, int], ReferenceResolution] = {
        (r.study_id, r.kind, r.reference_index): r
        for r in resolutions
        if r.pmcid == review.pmcid
    }
    prefix = {
        "jats_references": "jats",
        "supplementary_references": "supp",
    }.get(evidence.source, "package")

    included_by_key: dict[str, set[str]] = {}
    excluded_by_key: dict[str, set[str]] = {}
    pmid_provenance: dict[str, str] = {}
    evidence_excluded_reasons: list[ExcludedStudyReason] = []

    for study in evidence.studies:
        study_pmids: list[str] = []
        for reference_index in range(len(study.references)):
            res = res_index.get((study.study_id, study.kind, reference_index))
            if res is None or res.status != "resolved" or not res.resolved_pmid:
                continue
            study_pmids.append(res.resolved_pmid)
            method_label = f"{prefix}_{res.method}"
            existing = pmid_provenance.get(res.resolved_pmid)
            if existing is None or (
                method_label in _HEURISTIC_RESOLUTION_METHODS
                and existing not in _HEURISTIC_RESOLUTION_METHODS
            ):
                pmid_provenance[res.resolved_pmid] = method_label

        key = study_key(study.study_id)
        if study.kind == "included":
            if study_pmids:
                included_by_key.setdefault(key, set()).update(study_pmids)
        else:
            if study_pmids:
                excluded_by_key.setdefault(key, set()).update(study_pmids)
            if prefix in ("package", "supp") and study.exclusion_reason:
                evidence_excluded_reasons.append(
                    ExcludedStudyReason(
                        ref_id="",
                        study_id=study.study_id,
                        pmids=sorted(set(study_pmids)),
                        reason=study.exclusion_reason,
                    )
                )

    return included_by_key, excluded_by_key, pmid_provenance, evidence_excluded_reasons


def _collect_pmid_candidates(
    review: ReviewDocument,
    included_by_key: dict[str, set[str]],
    excluded_by_key: dict[str, set[str]],
) -> dict[str, list[str]]:
    """Every study-identity candidate (``text_utils.study_key()``) each PMID
    is attached to, across the native ref-list path
    (``review.included_studies``/``excluded_studies``) and the evidence-merge
    path (``included_by_key``/``excluded_by_key`` -- empty dicts when the
    evidence merge didn't run for this review). Order within a PMID's
    candidate list follows iteration order of the inputs and is NOT itself
    meaningful -- :func:`_reduce_pmid_to_study_id` sorts and dedupes them,
    so this function only needs to collect them, not order them.

    A PMID with more than one candidate is a real, expected case (not a bug
    to special-case, and not a tie to break): see
    ``Task2Gold.excluded_reasons``'s docstring for a PMID shared by two
    excluded-study refs, and ``Task2Gold.pmid_to_study_id``'s for how many
    of them the built corpus actually has. ALL of a PMID's candidates
    survive into gold.
    """
    candidates: dict[str, list[str]] = {}

    def add(pmid: str, key: str) -> None:
        candidates.setdefault(pmid, []).append(key)

    for study in review.included_studies:
        key = study_key(study.study_id)
        for pmid in study.pmids:
            add(pmid, key)
    for study in review.excluded_studies:
        key = study_key(study.study_id)
        for pmid in study.pmids:
            add(pmid, key)
    for key, pmids in included_by_key.items():
        for pmid in pmids:
            add(pmid, key)
    for key, pmids in excluded_by_key.items():
        for pmid in pmids:
            add(pmid, key)
    return candidates


def _reduce_pmid_to_study_id(candidates: dict[str, list[str]]) -> dict[str, list[str]]:
    """Deduplicate and SORT each PMID's candidate study-key list (from
    :func:`_collect_pmid_candidates`, plus any ledger-confirmed candidates
    added directly in :func:`build_task2_gold`), keeping ALL of them.

    A PMID naming more than one study is a real, expected case, not a
    tie to be broken: measured over the built corpus (531 reviews, both
    tiers), 453 PMIDs across 120 reviews carry more than one study key,
    one of them naming 7 studies. Picking a single winner -- by
    lexicographic-min or by any other rule -- would delete 580 study
    associations from the reference standard
    ``eval/metrics.score_task2`` scores against, silently shrinking the
    study population of every one of those 120 reviews. The whole point
    of issue #17's estimand is that scoring counts STUDIES, so a study
    that only ever appears via a shared PMID must still be counted.

    Sorted, not insertion-ordered, for the same determinism reason the
    single-winner version needed lexicographic-min: the candidate lists
    are built by iterating dicts/sets whose UPSTREAM order is just
    "whatever order the XML/evidence parser happened to emit them in",
    so two builds over logically-identical-but-differently-ordered
    inputs must not produce different JSON. ``sorted(set(...))`` has no
    such dependency. The same applies to the returned dict's KEY order,
    not just each value list: ``candidates`` is built by iterating
    ``included_by_key``/``excluded_by_key`` (``dict[str, set[str]]``),
    so its own key order already depends on Python's per-process hash
    seed by the time it reaches this function -- sorting only the values
    and returning them in ``candidates``'s insertion order would still
    make the output dict's key order (and hence its JSON serialization)
    vary from run to run."""
    return {pmid: sorted(set(candidates[pmid])) for pmid in sorted(candidates)}


def _evidence_applies(review: ReviewDocument, evidence: Task2Evidence) -> bool:
    """True when it is safe to merge ``evidence`` into ``review``'s Task 2
    gold without risking clobbering real, ref-list-derived data.

    ``source == "data_package"``: unchanged behaviour --
    ``is_characteristics_derived_only(review)``, PR1's original scope guard.

    ``source == "jats_references"``: applies iff ``review.pmcid`` is on the
    owner-maintained allowlist ``corpus/policy.py``'s
    ``JATS_REFERENCE_EVIDENCE_REVIEWS`` -- membership is a human's positive
    confirmation, not a fact re-derivable from the review's own parsed
    state, so this is a plain membership check rather than a predicate over
    ``review``. Safety against clobbering native data does not come from this
    gate: it comes from ``build_jats_reference_evidence`` never emitting a
    ``PackageStudyEvidence`` for a study that already carries an embedded
    PMID (see that function's docstring), so the merge below is additive-only
    -- a study with a native PMID keeps it, and evidence exists only for the
    PMID-less remainder. Removing a PMCID from the allowlist switches the
    merge off on the next ``build-gold`` run; it does not touch (or need to
    touch) any evidence file already written to disk.
    """
    # Supplementary evidence requires its own allowlist even for a review
    # that would pass the general Characteristics-only scope guard.
    if evidence.source == "supplementary_references":
        return review.pmcid in SUPPLEMENTARY_REFERENCE_EVIDENCE_REVIEWS
    if is_characteristics_derived_only(review):
        return True
    return (
        evidence.source == "jats_references"
        and review.pmcid in JATS_REFERENCE_EVIDENCE_REVIEWS
    )


def build_task2_gold(
    review: ReviewDocument,
    evidence: Optional[Task2Evidence] = None,
    resolutions: Optional[list[ReferenceResolution]] = None,
    ledger_entries: Optional[list[Task2AdjudicationLedgerEntry]] = None,
) -> Task2Gold:
    included_pmids_set = {p for s in review.included_studies for p in s.pmids}
    excluded_pmids_set = {p for s in review.excluded_studies for p in s.pmids}
    without = sorted({s.study_id for s in review.included_studies if not s.pmids})
    applicable_evidence = evidence if evidence is not None and _evidence_applies(review, evidence) else None
    # Preserve native reason matching for the established package/JATS sources.
    allow_characteristics_fallback = (
        applicable_evidence is None
        or applicable_evidence.source not in ("data_package", "jats_references")
    )
    excluded_reasons = _match_excluded_reasons(
        review.excluded_studies, review.characteristics_excluded,
        allow_characteristics_fallback=allow_characteristics_fallback,
    )
    pmid_provenance: dict[str, str] = {}
    included_by_key: dict[str, set[str]] = {}
    excluded_by_key: dict[str, set[str]] = {}

    # Scope guard: for `data_package` evidence, mirrors PR1's
    # build-task2-evidence -- never touch a review that already has native
    # ref-list-derived included/excluded data, even if a (stale/leftover)
    # evidence/resolutions pair happens to be passed in for it. For
    # `jats_references` evidence, see `_evidence_applies`.
    if applicable_evidence is not None:
        evidence = applicable_evidence
        included_by_key, excluded_by_key, pmid_provenance, evidence_excluded_reasons = (
            _evidence_contribution(review, evidence, resolutions or [])
        )
        for pmids in included_by_key.values():
            included_pmids_set |= pmids
        for pmids in excluded_by_key.values():
            excluded_pmids_set |= pmids
        if evidence.source == "supplementary_references":
            # Attach resolved PMIDs to existing Characteristics/native reason rows.
            # Only evidence studies without a matching row need a new reason row.
            excluded_reasons = [
                r.model_copy(update={
                    "pmids": sorted(set(r.pmids) | excluded_by_key.get(study_key(r.study_id), set()))
                })
                for r in excluded_reasons
            ]
            reason_keys = {study_key(r.study_id) for r in excluded_reasons}
            for reason in evidence_excluded_reasons:
                key = study_key(reason.study_id)
                if key not in reason_keys:
                    excluded_reasons.append(reason)
                    reason_keys.add(key)
        elif evidence.source == "jats_references":
            excluded_reasons = [
                r.model_copy(update={"pmids": sorted(excluded_by_key[study_key(r.study_id)])})
                if study_key(r.study_id) in excluded_by_key
                else r
                for r in excluded_reasons
            ]
        else:
            excluded_reasons = excluded_reasons + evidence_excluded_reasons
        covered_keys = set(included_by_key.keys())
        without = sorted(sid for sid in without if study_key(sid) not in covered_keys)

    # issue #17 study-level estimand: pmid_to_study_id / all_verified_pmids
    # are built from the SAME sources as included_pmids/excluded_pmids above
    # (native + evidence), so the two views cannot drift apart.
    candidates = _collect_pmid_candidates(review, included_by_key, excluded_by_key)

    # Curated human adjudication ledger (issue #17, owner decision, issue
    # comment 5446536989). Deliberately NOT gated on
    # is_characteristics_derived_only -- that guard exists to keep
    # *automated* evidence merging away from natively-derived reviews; a
    # ledger row is a human's positive confirmation and applies regardless
    # of which path built this review's included/excluded_pmids. A ledger
    # PMID is added as just another candidate into the SAME
    # `_reduce_pmid_to_study_id` collection as native/evidence pmids -- not
    # a special override path -- so a ledger-confirmed pmid that also names
    # a different native/evidence study keeps BOTH study keys, by the same
    # rule as any other multi-study pmid, rather than a second, different
    # resolution rule that would only apply to ledger-sourced pairs.
    known_included_keys = {study_key(s.study_id) for s in review.included_studies} | set(
        included_by_key
    )
    # A study may appear only as an exclusion-reason row (Characteristics-derived
    # rows carry no parsed excluded_studies entry), so those keys count as known.
    known_excluded_keys = (
        {study_key(s.study_id) for s in review.excluded_studies}
        | set(excluded_by_key)
        | {study_key(r.study_id) for r in excluded_reasons}
    )
    ledger_excluded_by_key: dict[str, set[str]] = {}
    # Studies an INCLUDED-kind ledger entry confirmed a pmid for -- pruned
    # out of `without` below, mirroring the evidence path's identical
    # `covered_keys` rule a few lines up: `included_without_pmid` means "no
    # PMID could be resolved", and a ledger confirmation is a resolved PMID,
    # so leaving the study in `without` would have this one gold record
    # simultaneously claim a study has a confirmed included pmid (via
    # pmid_to_study_id/included_pmids) and has none (via
    # included_without_pmid). An EXCLUDED-kind entry never touches `without`
    # -- that list is included-side only.
    ledger_included_covered_keys: set[str] = set()
    for entry in ledger_entries or []:
        key = study_key(entry.study_id)
        known_keys = known_included_keys if entry.kind == "included" else known_excluded_keys
        if key not in known_keys:
            # Still honored (see build_task2_gold's docstring / CLAUDE.md's
            # "never silently drop curated human work") -- it came from the
            # frozen worklist, itself built from this review's own evidence,
            # so a mismatch here means the review's own data has since
            # changed underneath the ledger (e.g. a reparse), not that the
            # ledger row is wrong.
            logger.warning(
                "%s: ledger entry pmid=%s study_id=%r (kind=%s) resolves to "
                "study_key %r, which matches no known %s study in this "
                "review -- honoring it anyway",
                review.pmcid, entry.pmid, entry.study_id, entry.kind, key, entry.kind,
            )
        if entry.kind == "included":
            included_pmids_set.add(entry.pmid)
            ledger_included_covered_keys.add(key)
        else:
            excluded_pmids_set.add(entry.pmid)
            ledger_excluded_by_key.setdefault(key, set()).add(entry.pmid)
        candidates.setdefault(entry.pmid, []).append(key)
        # A human confirmation is authoritative over any package_* provenance
        # already recorded for this pmid (unexpected in practice -- ledger
        # entries come from the worklist's "no verified PMID at all"
        # population -- but if it happens, the human verdict wins).
        pmid_provenance[entry.pmid] = (
            "ledger_same_report"
            if entry.relation == "same_report"
            else "ledger_same_study_other_report"
        )
    without = sorted(sid for sid in without if study_key(sid) not in ledger_included_covered_keys)
    # Attach ledger-confirmed excluded PMIDs to the matching reason rows (no new
    # rows: an unmatched entry has no reason text to record).
    if ledger_excluded_by_key:
        excluded_reasons = [
            r.model_copy(update={
                "pmids": sorted(set(r.pmids) | ledger_excluded_by_key[study_key(r.study_id)])
            })
            if study_key(r.study_id) in ledger_excluded_by_key
            else r
            for r in excluded_reasons
        ]

    pmid_to_study_id = _reduce_pmid_to_study_id(candidates)

    included_pmids = sorted(included_pmids_set)
    excluded_pmids = sorted(excluded_pmids_set)

    needs_review = bool(review.included_studies) and not included_pmids
    if excluded_pmids and _reason_coverage(excluded_pmids, excluded_reasons) < 0.5:
        needs_review = True
    if any(method in _HEURISTIC_RESOLUTION_METHODS for method in pmid_provenance.values()):
        needs_review = True

    return Task2Gold(
        pmcid=review.pmcid,
        tier=review.tier,
        cochrane_id=review.cochrane_id,
        included_pmids=included_pmids,
        excluded_pmids=excluded_pmids,
        included_without_pmid=without,
        excluded_reasons=excluded_reasons,
        pmid_provenance=pmid_provenance,
        pmid_to_study_id=pmid_to_study_id,
        all_verified_pmids=sorted(pmid_to_study_id),
        needs_review=needs_review,
    )
