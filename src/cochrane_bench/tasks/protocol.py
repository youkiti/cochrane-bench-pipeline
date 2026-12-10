"""Task 1 gold: protocol extraction (objectives + eligibility criteria + search strategies).

Pure transformation of a :class:`ReviewDocument`; no network access. Protocol
records are eligible for Task 1 because PICO and the search strategy are fixed
at the protocol stage.
"""

from __future__ import annotations

from cochrane_bench.schemas import ReviewDocument, Task1Gold
from cochrane_bench.tasks.task1_corrections import corrected_eligibility, corrected_search_strategies
from cochrane_bench.tasks.task1_normalize import normalize_search_strategies


def build_task1_gold(review: ReviewDocument) -> Task1Gold:
    # Phase D: corrections must match original parsed names/text before
    # normalization; metadata-only strategies must not prevent needs_review.
    search_strategies = normalize_search_strategies(corrected_search_strategies(review))
    eligibility = corrected_eligibility(review)
    needs_review = (
        eligibility.is_empty() or not search_strategies or not review.objectives
    )
    return Task1Gold(
        pmcid=review.pmcid,
        tier=review.tier,
        cochrane_id=review.cochrane_id,
        objectives=review.objectives,
        eligibility=eligibility,
        search_strategies=search_strategies,
        needs_review=needs_review,
    )
