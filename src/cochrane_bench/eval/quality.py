"""Parse-quality reporting (milestone M9).

Summarises ``parse_warnings`` and field-coverage across a tier's parsed
reviews so a human validator knows where to look first. Output lands under
``reports/{tier}/parse_quality.json``.
"""

from __future__ import annotations

from collections import Counter

from cochrane_bench.corpus.build_corpus import load_parsed_reviews
from cochrane_bench.corpus.policy import split_by_policy
from cochrane_bench.paths import resolve_tiers, tier_paths
from cochrane_bench.schemas import ReviewDocument

# Warning-bucket prefixes (the ``w.split(":", 1)[0]`` key below) that are
# *informative provenance notes*, not actionable parse bugs: the review is
# already correctly handled, the note just tells a validator why. Everything
# else (e.g. "studies", "characteristics", "search", "eligibility",
# "reconcile") is actionable -- a gap the parser should ideally close.
# "excluded" covers owner-excluded reviews (docs/DECISIONS_NEEDED20260709.md
# decision 1); those (and "non-review" editorials/letters -- both are
# tier-independent corpus/policy.py exclusions as of 2026-09-02) are already
# filtered out of the corpus counts before bucketing, so this entry only
# matters if such a note ever reaches the buckets.
INFORMATIVE_WARNING_PREFIXES = {
    "studies-derived",
    "empty-review",
    "non-review",
    "excluded",
    # Provenance note on a review _salvage_legacy_flat_ref_pmids already
    # correctly handled (recovered PMIDs from an uncategorized flat
    # ref-list) -- same category as "studies-derived", not an actionable
    # parser gap.
    "legacy-flat-ref-salvage",
    # Provenance note recording that a review's Characteristics-of-excluded-
    # studies rows came from Cochrane's *wide* single-table shape (one review
    # = one "Study | Reason for exclusion" table) rather than the vertical
    # one-table-wrap-per-study shape. Both shapes are parsed and merged in
    # _characteristics_rows; the note only tells a validator which branch
    # supplied the rows -- the rows themselves are present and correct.
    #
    # Not actionable, and expensive to misclassify: the wide shape is the
    # majority form (289 of the 531-review corpus), and audit_worklist puts
    # every review carrying ANY parse_warnings entry into the human-validation
    # priority set. Treating this as actionable padded that worklist from 86
    # genuinely-flagged reviews to 341.
    "characteristics_excluded",
    # Provenance note: the XML genuinely carries no search-strategy appendix,
    # sec, or captioned table at all -- as opposed to "search:", which means a
    # candidate structure was found but couldn't be parsed into strategies.
    # Not actionable: there is nothing in the file for the parser to recover.
    "search-unpublished",
}


def _coverage(reviews: list[ReviewDocument], policy_excluded_count: int) -> dict:
    total = len(reviews)
    if not total:
        return {"total": 0, "policy_excluded": policy_excluded_count}
    return {
        "total": total,
        "with_eligibility": sum(1 for r in reviews if not r.eligibility.is_empty()),
        "with_search_strategies": sum(1 for r in reviews if r.search_strategies),
        "with_included_studies": sum(1 for r in reviews if r.included_studies),
        "with_included_pmids": sum(
            1 for r in reviews if any(s.pmids for s in r.included_studies)
        ),
        "with_characteristics": sum(
            1 for r in reviews if r.characteristics_included
        ),
        "protocols": sum(1 for r in reviews if r.article_type == "protocol"),
        "overviews": sum(1 for r in reviews if r.article_type == "overview"),
        "with_included_reviews": sum(1 for r in reviews if r.included_reviews),
        "with_warnings": sum(1 for r in reviews if r.parse_warnings),
        # Reviews dropped by corpus/policy.py (e.g. cc-by-nc protocols, owner
        # decision 2026-08-13) -- not counted anywhere else above. Surfaced
        # here (not just in the top-level `policy_excluded` list below)
        # because the `report` CLI command renders only `coverage` as a
        # table; without this the count is invisible at the terminal even
        # though the excluded pmcids are still in the JSON output.
        "policy_excluded": policy_excluded_count,
    }


def quality_report(tier: str) -> dict:
    all_reviews = load_parsed_reviews(tier)
    # Owner-excluded reviews (article_type == "excluded",
    # docs/DECISIONS_NEEDED20260709.md decision 1) are not part of the benchmark
    # corpus: keep them out of every coverage/warning count, but list them
    # separately so the exclusion stays visible and auditable.
    excluded = [
        {"pmcid": r.pmcid, "reason": _excluded_reason(r)}
        for r in all_reviews
        if r.article_type == "excluded"
    ]
    reviews = [r for r in all_reviews if r.article_type != "excluded"]
    # Tier-scoped + tier-independent corpus policy (corpus/policy.py) -- e.g.
    # cc-by-nc protocols, overviews in both tiers, and (as of 2026-09-02)
    # non-review editorials/letters in every tier. Mirror the `excluded`
    # handling exactly: drop from every coverage/warning count, but list
    # separately so the exclusion stays visible and auditable. `excluded`
    # reviews were already removed above (with their own reason string), so
    # this call only ever routes "non-review" plus the tier-scoped types into
    # `policy_dropped`.
    reviews, policy_dropped = split_by_policy(reviews, tier)
    policy_excluded = sorted(
        (
            {"pmcid": r.pmcid, "article_type": r.article_type}
            for r in policy_dropped
        ),
        key=lambda d: d["pmcid"],
    )
    warning_counter: Counter[str] = Counter()
    per_review = []
    for r in reviews:
        for w in r.parse_warnings:
            # Bucket by the warning prefix ("eligibility: ...", etc).
            warning_counter[w.split(":", 1)[0]] += 1
        if r.parse_warnings:
            per_review.append({"pmcid": r.pmcid, "warnings": r.parse_warnings})
    all_buckets = dict(warning_counter.most_common())
    # Split the same bucket counts into actionable (parser gaps to close) vs.
    # informative (provenance notes on already-correctly-handled reviews) so a
    # validator can see at a glance what still needs work.
    actionable_buckets = {
        k: v for k, v in all_buckets.items() if k not in INFORMATIVE_WARNING_PREFIXES
    }
    informative_buckets = {
        k: v for k, v in all_buckets.items() if k in INFORMATIVE_WARNING_PREFIXES
    }
    return {
        "tier": tier,
        "coverage": _coverage(reviews, len(policy_excluded)),
        "warning_buckets": all_buckets,
        "actionable_warning_buckets": actionable_buckets,
        "informative_warning_buckets": informative_buckets,
        "excluded": excluded,
        "policy_excluded": policy_excluded,
        "reviews_with_warnings": per_review,
    }


def _excluded_reason(review: ReviewDocument) -> str:
    """The ``excluded:`` note carried by an owner-excluded review, if any."""
    for w in review.parse_warnings:
        if w.startswith("excluded:"):
            return w.split(":", 1)[1].strip()
    return ""


def write_quality_reports(tier: str = "all") -> dict[str, dict]:
    out = {}
    for t in resolve_tiers(tier):
        report = quality_report(t)
        path = tier_paths(t)["reports"] / "parse_quality.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        import json

        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        out[t] = report
    return out
