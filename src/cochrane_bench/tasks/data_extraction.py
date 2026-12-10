"""Task 3 gold: data extraction (included studies + extraction sheet + values).

Pure transformation of a :class:`ReviewDocument`. The extraction schema is the
union of field names seen across the Characteristics-of-included-studies rows
(usually methods/participants/interventions/outcomes/notes).
"""

from __future__ import annotations

from cochrane_bench.schemas import ReviewDocument, Task3Gold

# Preferred display order for the standard Cochrane fields.
_PREFERRED_ORDER = ["methods", "participants", "interventions", "outcomes", "notes"]


def _extraction_schema(review: ReviewDocument) -> list[str]:
    seen: list[str] = []
    for row in review.characteristics_included:
        for key in row.raw_fields:
            if key not in seen:
                seen.append(key)
    # Order the known fields first (in canonical order), then any extras.
    ordered = [f for f in _PREFERRED_ORDER if f in seen]
    ordered += [f for f in seen if f not in _PREFERRED_ORDER]
    return ordered


def _ref_id_to_study_id(review: ReviewDocument) -> dict[str, str]:
    """Join table from a Characteristics-of-included-studies row's own
    ``ref_id`` (the ref-list rid ``data_io/cochrane_xml.py`` resolved it
    against) to the ref-list's canonical study label
    (``StudyReference.study_id``) -- see ``Task3Gold.ref_id_to_study_id``'s
    docstring for why this is a separate lookup rather than a rename of
    ``rows`` itself. Keyed by each row's own (per-row) ref_id, so multiple
    rows resolving to the same ref-list study never collide/overwrite each
    other here -- only a genuine duplicate ref_id on two different rows would
    collide, and that can only happen if they resolve to the very same
    ref-list study anyway, so no information is lost either way."""
    ref_id_to_label = {
        s.ref_id: s.study_id for s in review.included_studies if s.ref_id
    }
    if not ref_id_to_label:
        return {}
    return {
        row.ref_id: ref_id_to_label[row.ref_id]
        for row in review.characteristics_included
        if row.ref_id and row.ref_id in ref_id_to_label
    }


def build_task3_gold(review: ReviewDocument) -> Task3Gold:
    if review.included_studies:
        study_ids = sorted({s.study_id for s in review.included_studies})
    else:
        # No primary-study ref-list in the JATS body (e.g. 2024+ reviews that
        # externalize it to Supplementary Material -- see
        # docs/report20260708.md §8.3): fall back to the Characteristics rows
        # themselves so included_study_ids stays consistent with `rows`.
        study_ids = sorted({r.study_id for r in review.characteristics_included})
    schema = _extraction_schema(review)
    needs_review = bool(review.included_studies) and not review.characteristics_included
    return Task3Gold(
        pmcid=review.pmcid,
        tier=review.tier,
        cochrane_id=review.cochrane_id,
        included_study_ids=study_ids,
        extraction_schema=schema,
        rows=review.characteristics_included,
        needs_review=needs_review,
        ref_id_to_study_id=_ref_id_to_study_id(review),
    )
