"""Tests for `corpus/policy.py` -- the tier-scoped corpus-membership policy
(owner decision 2026-08-13: cc-by-nc protocols are excluded from the
benchmark corpus; owner decision 2026-09-02: overview articles are excluded
from the corpus in BOTH tiers; owner decision 2026-09-15: cc-by's own single
protocol is excluded too, so cc-by now matches cc-by-nc's protocol policy
exactly; owner decision 2026-09-16: three confirmed "empty review" PMCIDs
are excluded from the corpus in BOTH tiers via an explicit allowlist, and
`assert_empty_review_invariants` is a separate build-time guard, checked in
both directions, against any OTHER empty review reaching gold unreviewed AND
against a registered EMPTY_REVIEWS entry silently staying excluded after it
stops being empty -- called only from `tasks/build_gold.py`'s Phase D, never
from `split_by_policy` itself). Pure logic, offline.

`corpus/policy.py` did not exist before this change, so every test in this
file fails outright against pre-change code (import error) -- the "would
fail against the pre-change code" bar is trivially met. The substantive
claims worth stating explicitly are the per-tier drop/keep behaviour and the
import-time consistency guard exercised below.
"""

from __future__ import annotations

import importlib
import re

import pytest

import cochrane_bench.corpus.policy as policy_module
import cochrane_bench.paths as paths_module
from cochrane_bench.corpus.policy import (
    EMPTY_CHARACTERISTICS_REVIEWS,
    EMPTY_REVIEWS,
    EXCLUDED_ARTICLE_TYPES_BY_TIER,
    JATS_REFERENCE_EVIDENCE_REVIEWS,
    SUPERSEDED_REVIEW_VERSIONS,
    assert_empty_characteristics_invariants,
    assert_empty_review_invariants,
    assert_superseded_version_invariants,
    cochrane_article_version,
    excluded_article_types,
    split_by_policy,
)
from cochrane_bench.paths import VALID_TIERS
from cochrane_bench.schemas import CharacteristicsRow, ReviewDocument, StudyReference


def test_excluded_article_types_per_tier():
    # Owner decision 2026-09-02: non-review/excluded article_types are not
    # corpus members in ANY tier, unioned into the tier-scoped set here.
    # Owner decision 2026-09-15: cc-by's protocol is excluded too, so cc-by
    # and cc-by-nc now carry the identical set.
    assert excluded_article_types("cc-by") == frozenset(
        {"protocol", "overview", "non-review", "excluded"}
    )
    assert excluded_article_types("cc-by-nc") == frozenset(
        {"protocol", "overview", "non-review", "excluded"}
    )


def test_excluded_article_types_unknown_tier_raises():
    with pytest.raises(ValueError, match="unknown tier"):
        excluded_article_types("cc-by-sa")


def _review(
    pmcid: str,
    tier: str,
    article_type: str,
    included_studies: list[StudyReference] | None = None,
    included_reviews: list[StudyReference] | None = None,
    doi: str | None = None,
) -> ReviewDocument:
    # Default to one non-empty included study so existing callers that don't
    # care about the empty-review guard (below) don't accidentally trip it --
    # a review with `article_type == "systematic-review"` and no
    # `included_studies` would otherwise be misread as an unregistered empty
    # review. Pass `included_studies=[]` explicitly to exercise the guard.
    if included_studies is None:
        included_studies = [StudyReference(study_id="Placeholder 2020")]
    return ReviewDocument(
        pmcid=pmcid,
        tier=tier,
        article_type=article_type,
        included_studies=included_studies,
        included_reviews=included_reviews or [],
        doi=doi,
    )


def test_split_by_policy_drops_protocol_in_both_tiers():
    """Owner decision 2026-09-15: cc-by's own protocol is excluded from the
    corpus too, so both tiers now drop `protocol` identically (previously
    only cc-by-nc did -- see the 2026-08-13 decision)."""
    by_reviews = [
        _review("PMC1", "cc-by", "protocol"),
        _review("PMC2", "cc-by", "systematic-review"),
    ]
    kept, dropped = split_by_policy(by_reviews, "cc-by")
    assert [r.pmcid for r in kept] == ["PMC2"]
    assert [r.pmcid for r in dropped] == ["PMC1"]

    nc_reviews = [
        _review("PMC3", "cc-by-nc", "protocol"),
        _review("PMC4", "cc-by-nc", "systematic-review"),
        _review("PMC5", "cc-by-nc", "protocol"),
    ]
    kept, dropped = split_by_policy(nc_reviews, "cc-by-nc")
    assert [r.pmcid for r in kept] == ["PMC4"]
    assert [r.pmcid for r in dropped] == ["PMC3", "PMC5"]  # order preserved among dropped too


def test_split_by_policy_drops_overview_in_both_tiers():
    """Owner decision 2026-09-02: an overview's included unit is other
    Cochrane reviews, not primary studies, so it is dropped from the corpus
    entirely in every tier (unlike `protocol`, which cc-by still keeps)."""
    for tier in VALID_TIERS:
        reviews = [
            _review("PMC10", tier, "overview"),
            _review("PMC11", tier, "systematic-review"),
        ]
        kept, dropped = split_by_policy(reviews, tier)
        assert [r.pmcid for r in kept] == ["PMC11"]
        assert [r.pmcid for r in dropped] == ["PMC10"]


def test_split_by_policy_drops_non_review_and_excluded_in_both_tiers():
    """Owner decision 2026-09-02: non-review/excluded article_types are not
    corpus members in any tier -- surfaced by PMC11580791, a `non-review`
    CDSR editorial, appearing in the cc-by gold-validation worklist."""
    for tier in VALID_TIERS:
        reviews = [
            _review("PMC20", tier, "non-review"),
            _review("PMC21", tier, "excluded"),
            _review("PMC22", tier, "systematic-review"),
        ]
        kept, dropped = split_by_policy(reviews, tier)
        assert [r.pmcid for r in kept] == ["PMC22"]
        assert [r.pmcid for r in dropped] == ["PMC20", "PMC21"]


def test_split_by_policy_unknown_tier_raises():
    with pytest.raises(ValueError, match="unknown tier"):
        split_by_policy([], "cc-by-sa")


def test_policy_dict_has_an_entry_for_every_valid_tier():
    """Static form of the import-time guard's invariant: every concrete tier
    must have an explicit policy entry (frozenset() to exclude nothing, never
    a missing key)."""
    assert set(VALID_TIERS) <= set(EXCLUDED_ARTICLE_TYPES_BY_TIER)


def test_jats_reference_evidence_reviews_is_the_confirmed_allowlist():
    """Owner decision 2026-09-02: which reviews may use JATS-reference-
    derived Task 2 evidence is a hand-maintained allowlist of PMCIDs a human
    has confirmed by reading the XML, not a threshold -- see
    `corpus/policy.py`'s module docstring."""
    assert JATS_REFERENCE_EVIDENCE_REVIEWS == frozenset({"PMC12640735", "PMC12640750"})
    for pmcid in JATS_REFERENCE_EVIDENCE_REVIEWS:
        assert re.match(r"^PMC\d+$", pmcid)


def test_empty_reviews_is_the_confirmed_allowlist():
    """Owner decision 2026-09-16: the three "empty review" (0 included
    studies) PMCIDs excluded from the corpus in both tiers are a
    hand-maintained allowlist, confirmed by reading each review's own text --
    not a threshold and not the `empty-review:` parse warning. See
    `corpus/policy.py`'s module docstring for the per-PMCID confirmation
    notes."""
    assert EMPTY_REVIEWS == frozenset({"PMC9997546", "PMC10012405", "PMC10368521"})
    for pmcid in EMPTY_REVIEWS:
        assert re.match(r"^PMC\d+$", pmcid)


def test_split_by_policy_drops_registered_empty_reviews_in_both_tiers():
    """A registered EMPTY_REVIEWS entry is dropped like protocol/overview,
    in whichever tier it appears, while an ordinary review with included
    studies is kept."""
    by_reviews = [
        _review("PMC9997546", "cc-by", "unknown", included_studies=[]),
        _review("PMC100", "cc-by", "systematic-review"),
    ]
    kept, dropped = split_by_policy(by_reviews, "cc-by")
    assert [r.pmcid for r in kept] == ["PMC100"]
    assert [r.pmcid for r in dropped] == ["PMC9997546"]

    nc_reviews = [
        _review("PMC10012405", "cc-by-nc", "unknown", included_studies=[]),
        _review("PMC10368521", "cc-by-nc", "unknown", included_studies=[]),
        _review("PMC101", "cc-by-nc", "systematic-review"),
    ]
    kept, dropped = split_by_policy(nc_reviews, "cc-by-nc")
    assert [r.pmcid for r in kept] == ["PMC101"]
    assert [r.pmcid for r in dropped] == ["PMC10012405", "PMC10368521"]


def test_split_by_policy_never_raises_on_unregistered_empty_review():
    """`split_by_policy` is a pure partition and must never raise on an
    unregistered empty review -- it is a read-only-consumer-facing function
    (`eval/quality.py`, `eval/audit_worklist.py`, the review app) whose job
    is to show the owner a data-quality problem, not crash on one. The
    build-time invariant lives in `assert_no_unregistered_empty_reviews`
    instead (exercised directly below), called only from
    `tasks/build_gold.py`'s Phase D."""
    reviews = [
        _review("PMC99999999", "cc-by", "systematic-review", included_studies=[]),
        _review("PMC100", "cc-by", "systematic-review"),
    ]
    kept, dropped = split_by_policy(reviews, "cc-by")
    assert [r.pmcid for r in kept] == ["PMC99999999", "PMC100"]
    assert dropped == []


def test_assert_empty_review_invariants_raises_on_unregistered_empty_review():
    """Invariant 1 (unregistered empty review): a review in `kept` with zero
    included_studies and zero included_reviews that is NOT in EMPTY_REVIEWS
    must stop the caller loudly rather than flow into gold as a silent,
    unreviewed Task-1-only row. Called directly here on a `kept`-shaped list
    with an empty `dropped` half, the same way `tasks/build_gold.py`'s Phase
    D calls it right after `split_by_policy`."""
    kept = [
        _review("PMC99999999", "cc-by", "systematic-review", included_studies=[]),
        _review("PMC100", "cc-by", "systematic-review"),
    ]
    with pytest.raises(ValueError, match="PMC99999999"):
        assert_empty_review_invariants(kept, [], "cc-by")


def test_assert_empty_review_invariants_lists_every_unregistered_empty_review():
    """Multiple unregistered empty reviews in one call are all named in the
    single raised error, not just the first."""
    kept = [
        _review("PMC88888888", "cc-by", "systematic-review", included_studies=[]),
        _review("PMC77777777", "cc-by", "systematic-review", included_studies=[]),
    ]
    with pytest.raises(ValueError) as exc_info:
        assert_empty_review_invariants(kept, [], "cc-by")
    assert "PMC77777777" in str(exc_info.value)
    assert "PMC88888888" in str(exc_info.value)


def test_assert_empty_review_invariants_does_not_misfire_after_article_type_filter():
    """A protocol (0 included studies by design) and an overview (0
    included_studies but non-empty included_reviews by design) are dropped
    by `split_by_policy`'s article_type check BEFORE the guard ever sees
    them, in every tier -- so calling the guard on `split_by_policy`'s
    `(kept, dropped)` pair (the real call sequence `build_gold_for_tier`
    uses) must not raise, even though neither the protocol nor the overview
    is registered in EMPTY_REVIEWS (invariant 2 only fires for a *registered*
    pmcid, so it does not fire on them either)."""
    for tier in VALID_TIERS:
        reviews = [
            _review("PMC200", tier, "protocol", included_studies=[]),
            _review(
                "PMC201",
                tier,
                "overview",
                included_studies=[],
                included_reviews=[StudyReference(study_id="Some Review 2020")],
            ),
            _review("PMC202", tier, "non-review", included_studies=[]),
            _review("PMC203", tier, "excluded", included_studies=[]),
            _review("PMC204", tier, "systematic-review"),
        ]
        kept, dropped = split_by_policy(reviews, tier)
        assert [r.pmcid for r in kept] == ["PMC204"]
        assert [r.pmcid for r in dropped] == ["PMC200", "PMC201", "PMC202", "PMC203"]
        assert_empty_review_invariants(kept, dropped, tier)  # must not raise


def test_assert_empty_review_invariants_does_not_misfire_on_registered_empty_reviews():
    """A registered EMPTY_REVIEWS entry with 0 included studies must not
    trip either invariant -- it is dropped by `split_by_policy`'s
    EMPTY_REVIEWS check before the guard ever runs, and it is still actually
    empty, so invariant 2 does not fire on it either."""
    for pmcid in sorted(EMPTY_REVIEWS):
        reviews = [
            _review(pmcid, "cc-by", "unknown", included_studies=[]),
            _review("PMC300", "cc-by", "systematic-review"),
        ]
        kept, dropped = split_by_policy(reviews, "cc-by")
        assert [r.pmcid for r in kept] == ["PMC300"]
        assert [r.pmcid for r in dropped] == [pmcid]
        assert_empty_review_invariants(kept, dropped, "cc-by")  # must not raise


def test_assert_empty_review_invariants_allows_ordinary_review_with_included_studies():
    """The common case: a review with non-empty included_studies never trips
    either invariant at all."""
    kept = [_review("PMC400", "cc-by", "systematic-review")]
    assert_empty_review_invariants(kept, [], "cc-by")  # must not raise


def test_assert_empty_review_invariants_raises_on_stale_registration():
    """Invariant 2 (stale registration): a review whose pmcid IS in
    EMPTY_REVIEWS but that now has non-empty included_studies must stop the
    caller loudly, instead of `split_by_policy` continuing to silently drop
    it from the corpus after it has stopped being empty. This is the
    scenario that motivates invariant 2: PMC10012405 (mpox) is empty today
    for its RCT review body, but a future parser change that starts
    capturing its non-randomized-studies review material must not let this
    review keep being silently excluded."""
    pmcid = sorted(EMPTY_REVIEWS)[0]
    dropped = [
        _review(
            pmcid,
            "cc-by",
            "unknown",
            included_studies=[StudyReference(study_id="Newly Found 2026")],
        ),
    ]
    with pytest.raises(ValueError, match=re.escape(pmcid)):
        assert_empty_review_invariants([], dropped, "cc-by")


def test_assert_empty_review_invariants_raises_on_stale_registration_via_included_reviews():
    """Invariant 2 also fires when the newly non-empty field is
    `included_reviews` rather than `included_studies`."""
    pmcid = sorted(EMPTY_REVIEWS)[1]
    dropped = [
        _review(
            pmcid,
            "cc-by",
            "unknown",
            included_studies=[],
            included_reviews=[StudyReference(study_id="Newly Found Review 2026")],
        ),
    ]
    with pytest.raises(ValueError, match=re.escape(pmcid)):
        assert_empty_review_invariants([], dropped, "cc-by")


def test_assert_empty_review_invariants_stale_registration_message_has_counts():
    """The stale-registration error names the pmcid and how many
    included_studies/included_reviews it actually has, so the owner does not
    have to go dig up the counts themselves."""
    pmcid = sorted(EMPTY_REVIEWS)[0]
    dropped = [
        _review(
            pmcid,
            "cc-by",
            "unknown",
            included_studies=[
                StudyReference(study_id="Newly Found 2026"),
                StudyReference(study_id="Also Found 2026"),
            ],
        ),
    ]
    with pytest.raises(ValueError, match=r"2 included_studies"):
        assert_empty_review_invariants([], dropped, "cc-by")


def test_assert_empty_review_invariants_reports_both_violations_at_once():
    """When both invariants are violated in the same call, the single raised
    error names every offending pmcid for both, not just one or the other."""
    unregistered_pmcid = "PMC99999999"
    stale_pmcid = sorted(EMPTY_REVIEWS)[0]
    kept = [_review(unregistered_pmcid, "cc-by", "systematic-review", included_studies=[])]
    dropped = [
        _review(
            stale_pmcid,
            "cc-by",
            "unknown",
            included_studies=[StudyReference(study_id="Newly Found 2026")],
        ),
    ]
    with pytest.raises(ValueError) as exc_info:
        assert_empty_review_invariants(kept, dropped, "cc-by")
    assert unregistered_pmcid in str(exc_info.value)
    assert stale_pmcid in str(exc_info.value)


def test_consistency_guard_fires_when_a_tier_lacks_a_policy_entry(monkeypatch):
    """Simulates the scenario the guard exists to prevent: a new tier is
    added to `paths.VALID_TIERS` but `corpus/policy.py` is not updated to
    give it a policy entry. Re-running the module's top-level code (what
    happens at import time) must raise loudly rather than let
    `excluded_article_types`/`split_by_policy` silently default to
    "exclude nothing" for the forgotten tier.
    """
    monkeypatch.setattr(paths_module, "VALID_TIERS", (*paths_module.VALID_TIERS, "cc-by-new"))
    try:
        with pytest.raises(RuntimeError, match="cc-by-new"):
            importlib.reload(policy_module)
    finally:
        # Restore VALID_TIERS immediately (rather than waiting for
        # monkeypatch's automatic teardown) and re-import so every test that
        # runs later in this process sees a correctly-loaded policy module --
        # a failed reload must not leave global module state broken for
        # unrelated tests.
        monkeypatch.undo()
        importlib.reload(policy_module)


def test_empty_characteristics_reviews_is_the_confirmed_allowlist():
    assert EMPTY_CHARACTERISTICS_REVIEWS == frozenset(
        {"PMC7192094", "PMC10355136", "PMC9726273"}
    )


@pytest.mark.parametrize("tier", VALID_TIERS)
@pytest.mark.parametrize("value", ["", " \t\n"])
def test_empty_characteristics_invariants_reject_unregistered_blank_rows(tier, value):
    row = CharacteristicsRow(
        study_id="Study", raw_fields={"notes": value}, methods=value,
        participants=value, interventions=value, outcomes=value, notes=value,
    )
    review = ReviewDocument(tier=tier, pmcid="PMC_BLANK", characteristics_included=[row])
    with pytest.raises(ValueError, match="PMC_BLANK"):
        assert_empty_characteristics_invariants([review], tier)
    for pmcid in EMPTY_CHARACTERISTICS_REVIEWS:
        review.pmcid = pmcid
        assert_empty_characteristics_invariants([review], tier)


@pytest.mark.parametrize("field", ["raw_fields", "methods", "participants", "interventions", "outcomes", "notes"])
@pytest.mark.parametrize("registered", [False, True])
def test_empty_characteristics_invariants_detect_any_nonblank_value(field, registered):
    pmcid = "PMC7192094" if registered else "PMC_NONBLANK"
    value = {"custom": " content "} if field == "raw_fields" else " content "
    review = ReviewDocument(
        pmcid=pmcid, tier="cc-by",
        characteristics_included=[
            CharacteristicsRow(study_id="Blank"),
            CharacteristicsRow(study_id="Content", **{field: value}),
        ],
    )
    if registered:
        with pytest.raises(ValueError, match=pmcid):
            assert_empty_characteristics_invariants([review], "cc-by")
    else:
        assert_empty_characteristics_invariants([review], "cc-by")


def test_empty_characteristics_invariants_zero_rows():
    review = ReviewDocument(tier="cc-by", pmcid="PMC_NO_ROWS")
    assert_empty_characteristics_invariants([review], "cc-by")
    review.pmcid = "PMC9726273"
    with pytest.raises(ValueError, match="PMC9726273"):
        assert_empty_characteristics_invariants([review], "cc-by")


def test_cochrane_article_version_parses_pub_n_and_defaults_to_version_1():
    assert cochrane_article_version("10.1002/14651858.CD015016.pub3") == ("CD015016", 3)
    assert cochrane_article_version("10.1002/14651858.CD015016") == ("CD015016", 1)


def test_cochrane_article_version_handles_mr_prefix():
    assert cochrane_article_version("10.1002/14651858.MR000008.pub4") == ("MR000008", 4)
    assert cochrane_article_version("10.1002/14651858.MR000008") == ("MR000008", 1)


def test_cochrane_article_version_returns_none_for_invalid_or_missing_doi():
    assert cochrane_article_version(None) is None
    assert cochrane_article_version("") is None
    assert cochrane_article_version("not a doi") is None
    assert cochrane_article_version("10.1002/14651858.") is None
    assert cochrane_article_version("10.1234/some.other.doi") is None


def test_superseded_review_versions_is_the_confirmed_allowlist():
    """Owner decision 2026-09-22: only the newest version of each Cochrane
    review article is a corpus member; older versions are dropped via a
    hand-maintained PMCID list, not a threshold. 4 `cc-by` + 28 `cc-by-nc`
    superseded PMCIDs (some article ids have more than one older version)."""
    assert len(SUPERSEDED_REVIEW_VERSIONS) == 32
    for pmcid in SUPERSEDED_REVIEW_VERSIONS:
        assert re.match(r"^PMC\d+$", pmcid)


def test_superseded_review_versions_entries_match_expected_shape_and_do_not_self_reference():
    """Every value is `<ID>[.pubN], superseded by <ID>.pubM (<PMC...>)`, both
    IDs are the same article, and the superseding pmcid named in parentheses
    is never the entry's own (superseded) pmcid -- guards against a
    copy-paste mistake when the list was hand-written."""
    entry_re = re.compile(
        r"^([A-Z]{2}\d+)(?:\.pub\d+)?, superseded by \1\.pub\d+ \((PMC\d+)\)$"
    )
    for pmcid, note in SUPERSEDED_REVIEW_VERSIONS.items():
        match = entry_re.match(note)
        assert match, f"{pmcid}: {note!r} does not match the expected shape"
        superseding_pmcid = match.group(2)
        assert superseding_pmcid != pmcid, f"{pmcid} names itself as its own superseding version"


def test_split_by_policy_drops_superseded_review_versions():
    reviews = [
        _review("PMC10169257", "cc-by", "systematic-review", doi="10.1002/14651858.CD006103.pub8"),
        _review("PMC10303407", "cc-by", "systematic-review", doi="10.1002/14651858.CD006103.pub9"),
        _review("PMC500", "cc-by", "systematic-review"),
    ]
    kept, dropped = split_by_policy(reviews, "cc-by")
    assert [r.pmcid for r in kept] == ["PMC10303407", "PMC500"]
    assert [r.pmcid for r in dropped] == ["PMC10169257"]


def test_assert_superseded_version_invariants_raises_on_duplicate_article_id_in_kept():
    """Invariant 1: two `kept` reviews whose DOI parses to the same article
    id -- an older version not (yet) registered in
    SUPERSEDED_REVIEW_VERSIONS -- stops the build, naming both pmcids."""
    kept = [
        _review("PMC1000", "cc-by", "systematic-review", doi="10.1002/14651858.CD099999.pub1"),
        _review("PMC1001", "cc-by", "systematic-review", doi="10.1002/14651858.CD099999.pub2"),
    ]
    with pytest.raises(ValueError, match="CD099999") as exc_info:
        assert_superseded_version_invariants(kept, [])
    assert "PMC1000" in str(exc_info.value)
    assert "PMC1001" in str(exc_info.value)


def test_assert_superseded_version_invariants_raises_on_stale_registration():
    """Invariant 2: a `dropped` review registered in
    SUPERSEDED_REVIEW_VERSIONS but with no newer same-article-id version
    among `kept` (here, `kept` is empty) stops the build."""
    pmcid = sorted(SUPERSEDED_REVIEW_VERSIONS)[0]
    dropped = [_review(pmcid, "cc-by", "systematic-review", doi="10.1002/14651858.CD006103.pub8")]
    with pytest.raises(ValueError, match=re.escape(pmcid)):
        assert_superseded_version_invariants([], dropped)


def test_assert_superseded_version_invariants_allows_correct_superseded_pair():
    """Normal case: the older version is dropped and registered, the newer
    version is kept and shares its article id at a higher version number --
    neither invariant fires."""
    kept = [
        _review("PMC10303407", "cc-by", "systematic-review", doi="10.1002/14651858.CD006103.pub9"),
    ]
    dropped = [
        _review("PMC10169257", "cc-by", "systematic-review", doi="10.1002/14651858.CD006103.pub8"),
    ]
    assert_superseded_version_invariants(kept, dropped)  # must not raise


def test_assert_superseded_version_invariants_ignores_registered_pmcid_absent_from_tier_input():
    """A SUPERSEDED_REVIEW_VERSIONS entry that doesn't appear in either
    `kept` or `dropped` at all (not part of this tier's corpus) is silently
    skipped by both invariants -- mirrors how assert_empty_review_invariants
    ignores an EMPTY_REVIEWS entry from another tier."""
    kept = [_review("PMC2000", "cc-by", "systematic-review")]
    assert_superseded_version_invariants(kept, [])  # must not raise despite
    # SUPERSEDED_REVIEW_VERSIONS being non-empty and unrelated to PMC2000


def test_empty_characteristics_invariants_report_every_violation_together():
    reviews = [
        ReviewDocument(tier="cc-by-nc", pmcid=pmcid, characteristics_included=[CharacteristicsRow(study_id="Blank")])
        for pmcid in ("PMC_BLANK_A", "PMC_BLANK_B")
    ] + [ReviewDocument(tier="cc-by-nc", pmcid=pmcid) for pmcid in sorted(EMPTY_CHARACTERISTICS_REVIEWS)]
    with pytest.raises(ValueError) as exc:
        assert_empty_characteristics_invariants(reviews, "cc-by-nc")
    for review in reviews:
        assert review.pmcid in str(exc.value)
    assert "fix the parse" in str(exc.value)
    assert "remove its pmcid" in str(exc.value)
