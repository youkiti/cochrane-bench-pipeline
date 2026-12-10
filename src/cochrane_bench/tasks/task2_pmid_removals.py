"""Apply owner-confirmed PMID removals to Task 2 gold in Phase D only.

Offline and reversible: parsed reviews and resolution evidence are untouched.
"""

from __future__ import annotations

from cochrane_bench.schemas import ReviewDocument, Task2Gold
from cochrane_bench.text_utils import study_key


def remove_task2_gold_pmids(
    gold: Task2Gold, review: ReviewDocument, removals: dict[str, str]
) -> Task2Gold:
    """Return gold without the listed PMIDs, preserving study reason rows.

    Empty removals return ``gold`` unchanged; otherwise the input is never
    mutated. Stale entries raise before any removal. Included studies losing
    their last mapped PMID retain their display names in ``included_without_pmid``.
    """
    if not removals:
        return gold

    removed = set(removals)
    stale = sorted(removed - set(gold.included_pmids) - set(gold.excluded_pmids))
    if stale:
        raise ValueError(
            f"{gold.pmcid}: corpus.policy.TASK2_GOLD_PMID_REMOVALS lists "
            f"pmid(s) {stale!r} that are in neither included_pmids nor "
            f"excluded_pmids for this review. Re-check the review's raw "
            f"JATS XML/data package and remove the stale entry or fix whatever changed."
        )

    updated = gold.model_copy(deep=True)
    affected_keys = {
        key for pmid in removed for key in gold.pmid_to_study_id.get(pmid, [])
    }
    updated.included_pmids = [p for p in gold.included_pmids if p not in removed]
    updated.excluded_pmids = [p for p in gold.excluded_pmids if p not in removed]
    for reason in updated.excluded_reasons:
        reason.pmids = [p for p in reason.pmids if p not in removed]
    updated.pmid_to_study_id = {
        p: keys for p, keys in updated.pmid_to_study_id.items() if p not in removed
    }
    updated.pmid_provenance = {
        p: note for p, note in gold.pmid_provenance.items() if p not in removed
    }
    updated.all_verified_pmids = [p for p in gold.all_verified_pmids if p not in removed]
    updated.label_conflicts = [c for c in updated.label_conflicts if c.pmid not in removed]

    remaining_keys = {key for keys in updated.pmid_to_study_id.values() for key in keys}
    for study in review.included_studies:
        key = study_key(study.study_id)
        if (
            key in affected_keys
            and key not in remaining_keys
            and study.study_id not in updated.included_without_pmid
        ):
            updated.included_without_pmid.append(study.study_id)
    return updated
