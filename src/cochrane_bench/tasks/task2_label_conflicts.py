"""Resolve a Task 2 gold PMID that lands in BOTH ``included_pmids`` and
``excluded_pmids`` for the same review -- see ``schemas.Task2LabelConflict``'s
module-level comment and ``corpus/policy.py``'s 2026-09-22 owner decision for
the full rationale.

Offline and deterministic only -- no network, no re-parse. Called from
``tasks/build_gold.py``'s Phase D, once per review, right after
``build_task2_gold`` builds that review's ``Task2Gold`` and before it is
written to disk.
"""

from __future__ import annotations

from typing import Mapping

from cochrane_bench.schemas import Task2Gold, Task2LabelConflict


def resolve_task2_label_conflicts(
    gold: Task2Gold, misattributions: Mapping[str, tuple[str, str]]
) -> Task2Gold:
    """Return a new ``Task2Gold`` with every included/excluded PMID conflict
    resolved to one label, recorded in ``label_conflicts``. ``gold`` itself
    is never mutated.

    ``misattributions`` is this review's own slice of
    ``corpus.policy.TASK2_PMID_MISATTRIBUTIONS`` (``pmid -> (resolved_label,
    note)``) -- the caller looks it up by pmcid before calling this function.

    For every PMID in ``set(gold.included_pmids) & set(gold.excluded_pmids)``,
    processed in ascending pmid order (for a deterministic
    ``label_conflicts`` order):

    * ``included_study_ids``/``excluded_study_ids`` are derived, not copied
      verbatim from one source: ``excluded_study_ids`` is every
      ``ExcludedStudyReason.study_id`` whose ``pmids`` names this PMID;
      ``included_study_ids`` is ``gold.pmid_to_study_id[pmid]`` (already
      ``text_utils.study_key``-normalized -- see that field's own docstring)
      with every entry matching an ``excluded_study_ids`` entry
      case-insensitively removed. The two lists are therefore not on the
      same normalization scale (raw study labels vs. study keys) -- that
      mismatch is accepted rather than re-normalized, because
      ``pmid_to_study_id`` is the one place ``Task2Gold`` already records
      "which study identities this pmid belongs to" and this function must
      not compute a second, independent opinion of that fact.
    * ``excluded_reason`` is every distinct, non-empty
      ``ExcludedStudyReason.reason`` naming this PMID, joined with ``" / "``
      in first-seen order (no re-sorting -- matches
      ``tasks/screening.py``'s existing "more than one distinct reason"
      handling in spirit, but here every reason is kept, not dropped).
    * A PMID present in ``misattributions`` resolves per that entry
      (``kind="misattributed_pmid"``, ``note`` copied from the entry); every
      other PMID defaults to ``resolved_label="included"``,
      ``kind="duplicate_reference"``, ``note=""`` (the owner's default
      reading -- see ``corpus/policy.py``'s docstring).
    * ``resolved_label == "included"``: the PMID is dropped from
      ``excluded_pmids`` and from every ``ExcludedStudyReason.pmids`` list
      that named it, but stays in ``included_pmids``. The
      ``ExcludedStudyReason`` ROW itself is never deleted, even if its
      ``pmids`` becomes empty -- the reason text is still real Task 2(b)
      gold about that excluded-side study.
    * ``resolved_label == "excluded"``: the PMID is dropped from
      ``included_pmids`` only; ``excluded_pmids``/``excluded_reasons`` are
      untouched.
    * ``pmid_to_study_id`` is never modified either way -- it stays the
      record of every study identity this pmid was ever attached to, before
      resolution.

    Raises ``ValueError`` (naming ``gold.pmcid`` and every offending pmid) if
    ``misattributions`` names a pmid that is not actually in
    ``set(gold.included_pmids) & set(gold.excluded_pmids)`` -- a stale
    ``corpus.policy.TASK2_PMID_MISATTRIBUTIONS`` entry (e.g. after a parser
    or evidence-merge change removes the conflict it was written against)
    must stop the build rather than silently becoming a no-op. This check
    runs even when the review has NO conflict at all today, so a
    fully-stale entry (one whose review no longer conflicts on ANY pmid) is
    still caught rather than only checked when ``both`` happens to be
    non-empty for some other, unrelated pmid.
    """
    both = sorted(set(gold.included_pmids) & set(gold.excluded_pmids))

    stale = sorted(set(misattributions) - set(both))
    if stale:
        raise ValueError(
            f"{gold.pmcid}: corpus.policy.TASK2_PMID_MISATTRIBUTIONS lists "
            f"pmid(s) {stale!r} that are not currently in BOTH "
            f"included_pmids and excluded_pmids for this review, so the "
            f"correction no longer describes a real label conflict. "
            f"Re-check the review's raw JATS XML/data package and either "
            f"remove the stale entry or fix whatever changed."
        )

    if not both:
        return gold

    resolved = gold.model_copy(deep=True)
    conflicts: list[Task2LabelConflict] = []

    for pmid in both:
        excluded_study_ids = sorted(
            {r.study_id for r in gold.excluded_reasons if pmid in r.pmids}
        )
        excluded_keys_lower = {study_id.lower() for study_id in excluded_study_ids}
        included_study_ids = sorted(
            {
                key
                for key in gold.pmid_to_study_id.get(pmid, [])
                if key.lower() not in excluded_keys_lower
            }
        )

        reasons_seen: list[str] = []
        for r in gold.excluded_reasons:
            if pmid in r.pmids and r.reason and r.reason not in reasons_seen:
                reasons_seen.append(r.reason)

        if pmid in misattributions:
            resolved_label, note = misattributions[pmid]
            kind = "misattributed_pmid"
        else:
            resolved_label, note, kind = "included", "", "duplicate_reference"

        if resolved_label == "included":
            resolved.excluded_pmids = [p for p in resolved.excluded_pmids if p != pmid]
            for r in resolved.excluded_reasons:
                if pmid in r.pmids:
                    r.pmids = [p for p in r.pmids if p != pmid]
        else:
            resolved.included_pmids = [p for p in resolved.included_pmids if p != pmid]

        conflicts.append(
            Task2LabelConflict(
                pmid=pmid,
                resolved_label=resolved_label,  # type: ignore[arg-type]
                kind=kind,  # type: ignore[arg-type]
                included_study_ids=included_study_ids,
                excluded_study_ids=excluded_study_ids,
                excluded_reason=" / ".join(reasons_seen),
                note=note,
            )
        )

    resolved.label_conflicts = conflicts
    return resolved
