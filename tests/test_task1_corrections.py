"""Tests for `tasks/task1_corrections.py` -- the owner-maintained, per-review
Task 1 gold correction mechanism (owner decision 2026-09-14). Pure logic,
offline; no parser or network involved."""

from __future__ import annotations

import hashlib
import re

import pytest

from cochrane_bench.paths import VALID_TIERS, tier_paths
from cochrane_bench.schemas import ReviewDocument, SearchStrategy
from cochrane_bench.tasks.protocol import build_task1_gold
from cochrane_bench.tasks.task1_corrections import (
    get_task1_corrections,
    EligibilityOverride,
    EligibilitySegment,
    Task1Correction,
    corrected_eligibility,
    corrected_search_strategies,
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def real_corrections():
    from cochrane_bench.corrections_data import corrections_root, LICENSE_DIRS
    missing = [corrections_root() / directory / "task1_corrections.json" for directory in LICENSE_DIRS
               if not (corrections_root() / directory / "task1_corrections.json").is_file()]
    if missing:
        pytest.skip("Review correction data is distributed separately: " + ", ".join(map(str, missing)))
    return get_task1_corrections()


def _review(**kwargs) -> ReviewDocument:
    defaults = dict(pmcid="PMC1000000", tier="cc-by", article_type="systematic-review")
    defaults.update(kwargs)
    return ReviewDocument(**defaults)


def test_add_correction_is_applied_and_needs_review_recomputed(monkeypatch):
    """A review with no parsed search_strategies (needs_review True) gets a
    strategy added by the correction, and build_task1_gold's needs_review
    flips to False purely because the correction supplied a non-empty
    eligibility/objectives/search set.

    This calls build_task1_gold itself (not just corrected_search_strategies)
    and monkeypatches the get_task1_corrections function that
    corrected_search_strategies reads by default -- proving build_task1_gold
    actually wires the correction through, not just that the correction
    function works in isolation."""
    review = _review(
        pmcid="PMC1000001",
        objectives="Assess X",
        search_methods_text="We searched MEDLINE using the terms foo AND bar.",
        search_strategies=[],
    )
    review.eligibility.inclusion_criteria_text = "Randomized trials of X."

    correction = Task1Correction(
        pmcid="PMC1000001",
        tier="cc-by",
        confirmation_note="test: confirmed by reading the review's prose search description.",
        add_strategies=(SearchStrategy(database="MEDLINE", lines=["foo AND bar"]),),
    )
    monkeypatch.setattr(
        'cochrane_bench.tasks.task1_corrections.get_task1_corrections',
        lambda: {("cc-by", "PMC1000001"): correction},
    )

    gold = build_task1_gold(review)

    assert [s.database for s in gold.search_strategies] == ["MEDLINE"]
    assert gold.search_strategies[0].lines == ["foo AND bar"]
    assert gold.needs_review is False


def test_added_strategy_is_a_copy_not_the_constant_object():
    """corrected_search_strategies must not alias the correction's own
    SearchStrategy instances into the returned list: SearchStrategy is a
    mutable pydantic model (`lines` is a list), so returning the constant's
    own objects would let a downstream mutation of the returned gold corrupt
    the correction mapping for every later build in the same process."""
    review = _review(
        pmcid="PMC1000008",
        search_methods_text="We searched MEDLINE using the terms foo AND bar.",
        search_strategies=[],
    )
    original_strategy = SearchStrategy(database="MEDLINE", lines=["foo AND bar"])
    correction = Task1Correction(
        pmcid="PMC1000008",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(original_strategy,),
    )
    corrections = {("cc-by", "PMC1000008"): correction}

    strategies = corrected_search_strategies(review, corrections)
    returned_strategy = strategies[0]

    assert returned_strategy is not original_strategy
    assert returned_strategy == original_strategy

    returned_strategy.lines.append("mutated")
    assert original_strategy.lines == ["foo AND bar"]
    assert correction.add_strategies[0].lines == ["foo AND bar"]


def test_added_line_absent_from_search_methods_text_raises():
    review = _review(
        pmcid="PMC1000002",
        search_methods_text="We searched MEDLINE using the terms foo AND bar.",
        search_strategies=[],
    )
    correction = Task1Correction(
        pmcid="PMC1000002",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(SearchStrategy(database="MEDLINE", lines=["completely unrelated line"]),),
    )
    corrections = {("cc-by", "PMC1000002"): correction}

    with pytest.raises(ValueError, match="PMC1000002"):
        corrected_search_strategies(review, corrections)


def test_added_line_with_dash_and_whitespace_variant_is_accepted():
    """The review's own text uses a plain ASCII hyphen and single spaces;
    the correction's line uses a U+2010 hyphen and irregular whitespace --
    both must normalize to the same string via
    text_utils.normalize_whitespace(normalize_dashes(...))."""
    review = _review(
        pmcid="PMC1000003",
        search_methods_text="We searched for heat-not-burn   products in MEDLINE.",
        search_strategies=[],
    )
    correction = Task1Correction(
        pmcid="PMC1000003",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(
            SearchStrategy(database="MEDLINE", lines=["heat‐not‐burn products"]),
        ),
    )
    corrections = {("cc-by", "PMC1000003"): correction}

    strategies = corrected_search_strategies(review, corrections)
    assert strategies[0].lines == ["heat‐not‐burn products"]


def test_added_line_absent_from_methods_text_but_present_in_strategy_raw_text_is_accepted():
    """A correction may restate a line that never made it into
    `search_methods_text` at all, as long as it occurs in the `raw_text` of
    one of the review's own ORIGINAL parsed `search_strategies` -- the
    PMC10687884 shape, where the review's real query lines live only inside
    an Appendix strategy's raw_text."""
    review = _review(
        pmcid="PMC1000009",
        search_methods_text="See Appendix 1 for the full search strategy.",
        search_strategies=[
            SearchStrategy(
                database="Untouched database",
                lines=[],
                raw_text="1 foo.pt.\n2 bar.ab.\n3 1 and 2",
            ),
        ],
    )
    correction = Task1Correction(
        pmcid="PMC1000009",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(SearchStrategy(database="MEDLINE", lines=["1 foo.pt.", "3 1 and 2"]),),
    )
    corrections = {("cc-by", "PMC1000009"): correction}

    strategies = corrected_search_strategies(review, corrections)

    assert [s.database for s in strategies] == ["Untouched database", "MEDLINE"]
    assert strategies[1].lines == ["1 foo.pt.", "3 1 and 2"]


def test_added_line_from_the_very_strategy_being_removed_is_accepted():
    """The PMC10687884 shape exactly: the correction removes a strategy AND
    restates lines from that same (now-removed) strategy's raw_text. The
    check must run against the review's ORIGINAL parsed search_strategies
    (before removal), not the post-removal list."""
    review = _review(
        pmcid="PMC1000010",
        search_methods_text="See Appendix 1 for the full search strategy.",
        search_strategies=[
            SearchStrategy(
                database="Appendix 1 (all versions mixed)",
                lines=["stale mixed lines"],
                raw_text="1 foo.pt.\n2 bar.ab.\n3 1 and 2",
            ),
        ],
    )
    correction = Task1Correction(
        pmcid="PMC1000010",
        tier="cc-by",
        confirmation_note="test",
        remove_databases=("Appendix 1 (all versions mixed)",),
        add_strategies=(
            SearchStrategy(database="Ovid MEDLINE", lines=["1 foo.pt.", "3 1 and 2"]),
        ),
    )
    corrections = {("cc-by", "PMC1000010"): correction}

    strategies = corrected_search_strategies(review, corrections)

    assert [s.database for s in strategies] == ["Ovid MEDLINE"]
    assert strategies[0].lines == ["1 foo.pt.", "3 1 and 2"]
    # the review's own original list is untouched by the removal
    assert [s.database for s in review.search_strategies] == ["Appendix 1 (all versions mixed)"]


def test_added_line_in_neither_methods_text_nor_any_strategy_raw_text_raises():
    review = _review(
        pmcid="PMC1000011",
        search_methods_text="We searched MEDLINE using the terms foo AND bar.",
        search_strategies=[
            SearchStrategy(database="MEDLINE (PubMed)", lines=["#1 foo"], raw_text="#1 foo"),
        ],
    )
    correction = Task1Correction(
        pmcid="PMC1000011",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(SearchStrategy(database="MEDLINE", lines=["completely unrelated line"]),),
    )
    corrections = {("cc-by", "PMC1000011"): correction}

    with pytest.raises(ValueError, match="PMC1000011"):
        corrected_search_strategies(review, corrections)


def test_added_line_spanning_two_strategies_raw_text_is_rejected():
    """Each original strategy's raw_text is checked on its own, never
    concatenated -- a line that only appears when two strategies' raw_texts
    are joined together must still be rejected."""
    review = _review(
        pmcid="PMC1000012",
        search_methods_text="See the appendix.",
        search_strategies=[
            SearchStrategy(database="Strategy A", lines=[], raw_text="1 foo.pt."),
            SearchStrategy(database="Strategy B", lines=[], raw_text="2 bar.ab."),
        ],
    )
    correction = Task1Correction(
        pmcid="PMC1000012",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(SearchStrategy(database="MEDLINE", lines=["1 foo.pt. 2 bar.ab."]),),
    )
    corrections = {("cc-by", "PMC1000012"): correction}

    with pytest.raises(ValueError, match="PMC1000012"):
        corrected_search_strategies(review, corrections)


def test_added_line_dash_and_whitespace_variant_accepted_against_strategy_raw_text():
    """Normalization (dash + whitespace) applies to the raw_text match path
    too, not just the search_methods_text one."""
    review = _review(
        pmcid="PMC1000013",
        search_methods_text="See the appendix.",
        search_strategies=[
            SearchStrategy(
                database="Appendix strategy",
                lines=[],
                raw_text="8 or/1-7 heat-not-burn   products",
            ),
        ],
    )
    correction = Task1Correction(
        pmcid="PMC1000013",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(
            SearchStrategy(database="MEDLINE", lines=["8 or/1‐7 heat‐not‐burn products"]),
        ),
    )
    corrections = {("cc-by", "PMC1000013"): correction}

    strategies = corrected_search_strategies(review, corrections)
    assert strategies[-1].lines == ["8 or/1‐7 heat‐not‐burn products"]


def test_remove_database_with_zero_matches_raises():
    review = _review(
        pmcid="PMC1000004",
        search_strategies=[SearchStrategy(database="MEDLINE (PubMed)", lines=["#1 foo"])],
    )
    correction = Task1Correction(
        pmcid="PMC1000004",
        tier="cc-by",
        confirmation_note="test",
        remove_databases=("Does Not Exist",),
    )
    corrections = {("cc-by", "PMC1000004"): correction}

    with pytest.raises(ValueError, match="PMC1000004"):
        corrected_search_strategies(review, corrections)


def test_remove_database_with_two_matches_raises():
    review = _review(
        pmcid="PMC1000005",
        search_strategies=[
            SearchStrategy(database="MEDLINE (PubMed)", lines=["#1 foo"]),
            SearchStrategy(database="MEDLINE (PubMed)", lines=["#1 bar"]),
        ],
    )
    correction = Task1Correction(
        pmcid="PMC1000005",
        tier="cc-by",
        confirmation_note="test",
        remove_databases=("MEDLINE (PubMed)",),
    )
    corrections = {("cc-by", "PMC1000005"): correction}

    with pytest.raises(ValueError, match="PMC1000005"):
        corrected_search_strategies(review, corrections)


def test_removal_then_addition_preserves_untouched_strategies_order():
    review = _review(
        pmcid="PMC1000006",
        search_methods_text="We also used a supplementary CENTRAL strategy of foo AND baz.",
        search_strategies=[
            SearchStrategy(database="MEDLINE (PubMed)", lines=["#1 foo"]),
            SearchStrategy(database="pseudo-strategy test set", lines=["1234567[PMID]"]),
            SearchStrategy(database="Embase", lines=["#1 bar"]),
        ],
    )
    correction = Task1Correction(
        pmcid="PMC1000006",
        tier="cc-by",
        confirmation_note="test",
        remove_databases=("pseudo-strategy test set",),
        add_strategies=(SearchStrategy(database="CENTRAL", lines=["foo AND baz"]),),
    )
    corrections = {("cc-by", "PMC1000006"): correction}

    strategies = corrected_search_strategies(review, corrections)
    # untouched strategies keep their relative order; removed one is gone;
    # added one is appended at the end.
    assert [s.database for s in strategies] == ["MEDLINE (PubMed)", "Embase", "CENTRAL"]


def test_correction_for_other_tier_is_not_applied():
    review = _review(
        pmcid="PMC1000007",
        tier="cc-by",
        search_strategies=[SearchStrategy(database="MEDLINE (PubMed)", lines=["#1 foo"])],
    )
    correction = Task1Correction(
        pmcid="PMC1000007",
        tier="cc-by-nc",  # same pmcid, different tier
        confirmation_note="test",
        remove_databases=("MEDLINE (PubMed)",),
    )
    corrections = {("cc-by-nc", "PMC1000007"): correction}

    strategies = corrected_search_strategies(review, corrections)
    assert strategies == review.search_strategies
    assert [s.database for s in strategies] == ["MEDLINE (PubMed)"]


def test_uncorrected_review_serializes_byte_identically(review_xml):
    """Hard constraint: a review with no correction for its own tier must
    produce a Task1Gold whose model_dump(mode="json") is identical to what
    the old code (Task1Gold built directly from the review's own fields, no
    correction machinery at all) would have produced -- otherwise every
    already-recorded Task 1 gold-review verdict for an uncorrected review
    would go stale."""
    from cochrane_bench.data_io.cochrane_xml import parse_review_xml
    from cochrane_bench.schemas import Task1Gold

    review = parse_review_xml(review_xml, "PMC12994130")
    review.tier = "cc-by"
    review.license = "CC BY"
    review.cochrane_id = "CD015882"
    review.objectives = "Assess treatment benefits"
    # Sanity: this pmcid must not collide with a real correction entry.
    assert ("cc-by", review.pmcid) not in real_corrections()

    new_gold = build_task1_gold(review)

    old_needs_review = (
        review.eligibility.is_empty() or not review.search_strategies or not review.objectives
    )
    old_gold = Task1Gold(
        pmcid=review.pmcid,
        tier=review.tier,
        cochrane_id=review.cochrane_id,
        objectives=review.objectives,
        eligibility=review.eligibility,
        search_strategies=review.search_strategies,
        needs_review=old_needs_review,
    )

    assert new_gold.model_dump(mode="json") == old_gold.model_dump(mode="json")


def test_real_task1_corrections_constant_is_well_formed():
    assert real_corrections()  # at least the three initial entries exist
    seen_keys = set()
    for (tier, pmcid), correction in real_corrections().items():
        assert tier in VALID_TIERS
        assert tier == correction.tier
        assert pmcid == correction.pmcid
        assert re.match(r"^PMC\d+$", pmcid)
        assert correction.confirmation_note.strip()
        assert (correction.remove_databases or correction.remove_database_counts
                or correction.remove_all_strategies or correction.add_strategies
                or correction.eligibility_overrides)
        for database in correction.remove_databases:
            assert database.strip()
        for strategy in correction.add_strategies:
            assert strategy.database.strip()
            assert strategy.lines
            for line in strategy.lines:
                assert line.strip()
        key = (tier, pmcid)
        assert key not in seen_keys
        seen_keys.add(key)


def test_task1_correction_rejects_unknown_tier():
    with pytest.raises(ValueError, match="unknown tier"):
        Task1Correction(pmcid="PMC1", tier="cc-by-sa", confirmation_note="test")


def test_task1_correction_rejects_empty_confirmation_note():
    with pytest.raises(ValueError):
        Task1Correction(pmcid="PMC1", tier="cc-by", confirmation_note="   ")


# ---------------------------------------------------------------------------
# Owner decision, 2026-09-15: a third verification source -- the review's own
# raw JATS XML on disk -- checked only after search_methods_text and every
# original strategy's raw_text both miss. Synthetic, offline (a tmp
# COCHRANE_BENCH_DATA_ROOT, same fixture pattern as tests/test_quality.py /
# tests/test_audit_worklist.py), no real corpus data.
# ---------------------------------------------------------------------------
@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


def _write_raw_xml(tier: str, pmcid: str, xml_text: str) -> None:
    raw_dir = tier_paths(tier)["raw"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"{pmcid}.xml").write_text(xml_text, encoding="utf-8")


def test_added_line_found_only_in_raw_xml_is_accepted(data_root):
    """A line absent from search_methods_text and every original strategy's
    raw_text, but present in the review's own raw XML, is accepted -- the
    PMC9885521/PMC10175042 shape, where the correct text was never captured
    into any parsed field at all."""
    review = _review(
        pmcid="PMC1000014",
        search_methods_text="See the appendix for full details.",
        search_strategies=[],
    )
    _write_raw_xml(
        "cc-by",
        "PMC1000014",
        "<article><body><p>1 foo.pt.</p><p>2 bar.ab.</p></body></article>",
    )
    correction = Task1Correction(
        pmcid="PMC1000014",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(SearchStrategy(database="MEDLINE", lines=["1 foo.pt."]),),
    )
    corrections = {("cc-by", "PMC1000014"): correction}

    strategies = corrected_search_strategies(review, corrections)
    assert strategies[0].lines == ["1 foo.pt."]


def test_added_line_spanning_adjacent_elements_not_glued_is_accepted(data_root):
    """The raw-XML text extraction joins text nodes with whitespace, so a
    line that spans what were two adjacent XML elements (e.g. `</p><p>`)
    still matches, because the words at that boundary are never glued
    together into one token."""
    review = _review(
        pmcid="PMC1000020",
        search_methods_text="See the appendix.",
        search_strategies=[],
    )
    _write_raw_xml(
        "cc-by",
        "PMC1000020",
        "<article><body><p>randomized controlled</p><p>trial.pt.</p></body></article>",
    )
    correction = Task1Correction(
        pmcid="PMC1000020",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(
            SearchStrategy(database="MEDLINE", lines=["randomized controlled trial.pt."]),
        ),
    )
    corrections = {("cc-by", "PMC1000020"): correction}

    strategies = corrected_search_strategies(review, corrections)
    assert strategies[0].lines == ["randomized controlled trial.pt."]


def test_added_line_in_none_of_four_sources_raises(data_root):
    review = _review(
        pmcid="PMC1000015",
        search_methods_text="We searched MEDLINE.",
        search_strategies=[],
    )
    _write_raw_xml(
        "cc-by", "PMC1000015", "<article><body><p>unrelated text</p></body></article>"
    )
    _write_supplementary_html(
        "cc-by", "PMC1000015", "<html><body><p>also unrelated</p></body></html>"
    )
    correction = Task1Correction(
        pmcid="PMC1000015",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(SearchStrategy(database="MEDLINE", lines=["completely unrelated line"]),),
    )
    corrections = {("cc-by", "PMC1000015"): correction}

    with pytest.raises(ValueError, match="PMC1000015:.*supplementary search-strategy HTML"):
        corrected_search_strategies(review, corrections)


def test_raw_xml_missing_when_needed_raises(data_root):
    """No raw XML file exists for this pmcid at all (the tier's raw
    directory is never created) -- since the added line misses the first
    two sources, the function must raise ValueError naming the pmcid rather
    than treat the missing file as "no match"."""
    review = _review(
        pmcid="PMC1000016",
        search_methods_text="We searched MEDLINE.",
        search_strategies=[],
    )
    correction = Task1Correction(
        pmcid="PMC1000016",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(SearchStrategy(database="MEDLINE", lines=["line only in xml"]),),
    )
    corrections = {("cc-by", "PMC1000016"): correction}

    with pytest.raises(ValueError, match="PMC1000016"):
        corrected_search_strategies(review, corrections)


def test_review_fully_verified_by_parsed_sources_never_touches_raw_xml(data_root):
    """No raw XML file exists for this pmcid (not even the tier's raw
    directory) -- the correction must still succeed, because every added
    line is verified by search_methods_text alone and the XML source is
    loaded lazily, only when a line actually misses the first two sources."""
    review = _review(
        pmcid="PMC1000017",
        search_methods_text="We searched MEDLINE using the terms foo AND bar.",
        search_strategies=[],
    )
    correction = Task1Correction(
        pmcid="PMC1000017",
        tier="cc-by",
        confirmation_note="test",
        add_strategies=(SearchStrategy(database="MEDLINE", lines=["foo AND bar"]),),
    )
    corrections = {("cc-by", "PMC1000017"): correction}

    strategies = corrected_search_strategies(review, corrections)
    assert strategies[0].lines == ["foo AND bar"]


# ---------------------------------------------------------------------------
# Owner decision, 2026-09-15: `remove_all_strategies` (paired with
# `expected_original_strategy_count`) -- a blunt alternative to
# `remove_databases` for a review whose entire parsed `search_strategies`
# list is fragment junk with repeated `database` strings (PMC9885521).
# ---------------------------------------------------------------------------
def test_remove_all_strategies_with_matching_count_removes_everything():
    review = _review(
        pmcid="PMC1000018",
        search_methods_text="We searched MEDLINE using the terms foo AND bar.",
        search_strategies=[
            SearchStrategy(database="human/", lines=["a"]),
            SearchStrategy(database="human/", lines=["b"]),  # repeated database name
            SearchStrategy(database="frag2", lines=["c"]),
        ],
    )
    correction = Task1Correction(
        pmcid="PMC1000018",
        tier="cc-by",
        confirmation_note="test",
        remove_all_strategies=True,
        expected_original_strategy_count=3,
        add_strategies=(SearchStrategy(database="MEDLINE", lines=["foo AND bar"]),),
    )
    corrections = {("cc-by", "PMC1000018"): correction}

    strategies = corrected_search_strategies(review, corrections)
    assert [s.database for s in strategies] == ["MEDLINE"]
    # the review's own original list is untouched
    assert len(review.search_strategies) == 3


def test_remove_all_strategies_count_mismatch_raises():
    review = _review(
        pmcid="PMC1000019",
        search_strategies=[
            SearchStrategy(database="human/", lines=["a"]),
            SearchStrategy(database="human/", lines=["b"]),
        ],
    )
    correction = Task1Correction(
        pmcid="PMC1000019",
        tier="cc-by",
        confirmation_note="test",
        remove_all_strategies=True,
        expected_original_strategy_count=3,  # wrong -- the review actually has 2
    )
    corrections = {("cc-by", "PMC1000019"): correction}

    with pytest.raises(ValueError, match="PMC1000019"):
        corrected_search_strategies(review, corrections)


def test_remove_all_strategies_and_remove_databases_mutually_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        Task1Correction(
            pmcid="PMC1",
            tier="cc-by",
            confirmation_note="test",
            remove_all_strategies=True,
            expected_original_strategy_count=1,
            remove_databases=("MEDLINE (PubMed)",),
        )


def test_remove_all_strategies_requires_expected_count():
    with pytest.raises(ValueError, match="expected_original_strategy_count"):
        Task1Correction(
            pmcid="PMC1",
            tier="cc-by",
            confirmation_note="test",
            remove_all_strategies=True,
        )


def test_expected_original_strategy_count_without_remove_all_strategies_raises():
    with pytest.raises(ValueError, match="remove_all_strategies"):
        Task1Correction(
            pmcid="PMC1",
            tier="cc-by",
            confirmation_note="test",
            expected_original_strategy_count=5,
        )


# Supplementary HTML is checked only after the three earlier sources miss.
def _write_supplementary_html(tier, pmcid, text, name="test-searchStrategy.html"):
    directory = tier_paths(tier)["pmc_supplementary"] / pmcid
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def _html_correction(review, lines):
    return {(review.tier, review.pmcid): Task1Correction(
        pmcid=review.pmcid,
        tier=review.tier,
        confirmation_note="test",
        add_strategies=(SearchStrategy(database="MEDLINE", lines=lines),),
    )}


def test_added_lines_found_only_in_html_are_accepted_once_per_call(data_root, monkeypatch):
    from pathlib import Path

    review = _review()
    _write_raw_xml(review.tier, review.pmcid, "<article><p>unrelated</p></article>")
    path = _write_supplementary_html(
        review.tier, review.pmcid,
        '<html><body><p>foo</p><p>AND bar &amp; baz</p>'
        '<p>heat-not-burn products</p></body></html>',
    )
    corrections = _html_correction(review, ["foo AND bar & baz", "heat‐not‐burn products"])
    read_text = Path.read_text
    reads = []

    def tracked_read(self, *args, **kwargs):
        if self == path:
            reads.append(self)
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", tracked_read)
    for expected_reads in (1, 2):
        result = corrected_search_strategies(review, corrections)
        assert result[0].lines == ["foo AND bar & baz", "heat‐not‐burn products"]
        assert len(reads) == expected_reads


@pytest.mark.parametrize("source", ["methods", "raw_text", "xml", "uncorrected"])
def test_html_not_loaded_when_earlier_sources_suffice(data_root, monkeypatch, source):
    import cochrane_bench.tasks.task1_corrections as module

    review = _review()
    corrections = _html_correction(review, ["foo AND bar"])
    if source == "methods":
        review.search_methods_text = "foo AND bar"
    elif source == "raw_text":
        review.search_strategies = [SearchStrategy(database="original", raw_text="foo AND bar")]
    elif source == "xml":
        _write_raw_xml(review.tier, review.pmcid, "<article><p>foo AND bar</p></article>")
    else:
        corrections = {}

    def unexpected_load(review):
        pytest.fail("supplementary HTML must not be loaded")

    monkeypatch.setattr(module, "_load_supplementary_html_normalized_text", unexpected_load)
    corrected_search_strategies(review, corrections)


@pytest.mark.parametrize("file_count", [0, 2])
def test_html_missing_or_ambiguous_raises(data_root, file_count):
    review = _review()
    _write_raw_xml(review.tier, review.pmcid, "<article><p>unrelated</p></article>")
    for i in range(file_count):
        _write_supplementary_html(
            review.tier, review.pmcid, "<html><body>foo</body></html>",
            name=f"{i}-searchStrategy.html",
        )
    with pytest.raises(ValueError, match=rf"{review.pmcid}:.*found {file_count}"):
        corrected_search_strategies(review, _html_correction(review, ["foo"]))


@pytest.mark.parametrize("hidden", [
    "<head><title>secret query</title></head><body>unrelated</body>",
    "<body><script>secret query</script>unrelated</body>",
    "<body><style>secret query</style>unrelated</body>",
    "<body><!-- secret query -->unrelated</body>",
    '<body><p title="secret query">unrelated</p></body>',
])
def test_html_verifies_body_text_only(data_root, hidden):
    review = _review()
    _write_raw_xml(review.tier, review.pmcid, "<article><p>unrelated</p></article>")
    _write_supplementary_html(review.tier, review.pmcid, "<html>" + hidden + "</html>")
    with pytest.raises(ValueError, match=rf"{review.pmcid}:.*line not found"):
        corrected_search_strategies(review, _html_correction(review, ["secret query"]))


@pytest.mark.parametrize("pmcid, count, expected", [
    ("PMC11134311", None, [("Proquest", 1)]),
    ("PMC12549188", 4, [("MEDLINE", 7), ("Embase", 7), ("PsycINFO", 7), ("CENTRAL", 7)]),
    ("PMC12365945", 17, [
        ("CENTRAL (Cochrane Central Register of Studies CRS-Web)", 18),
        ("MEDLINE (Ovid)", 29), ("Embase (Ovid)", 25), ("CINAHL (EBSCOhost)", 23),
        ("WHO ICTRP", 2), ("ClinicalTrials.gov", 2),
    ]),
    ("PMC12661640", None, [("MEDLINE", 1), ("EMBASE", 1)]),
    ("PMC12269361", 11, [
        ("Cochrane Central Register of Controlled Trials (CENTRAL) in the Cochrane Library", 35),
        ("MEDLINE Ovid", 24), ("Embase Ovid", 35), ("Web of Science:", 9),
        ("Scopus (from 1788)", 3),
        ("US National Institutes of Health Ongoing Trials Register ClinicalTrials.gov", 2),
        ("World Health Organization (WHO) International Clinical Trials Registry Platform (ICTRP)", 5),
    ]),
    ("PMC12315082", 15, [
        # sha256 of the first CENTRAL database name (review text, not quoted here).
        ("de13b0b6c227f66cbd74f1477f57dd03b06a6d3eba32fc522755a59b7bbc13b4", 9),
        ("2 Medline (Ovid MEDLINE® Epub Ahead of Print, Ovid MEDLINE® Daily and Ovid MEDLINE®)", 37),
        ("3 Embase", 34), ("New York Academy of Medicine, Grey Literature Report", 2),
        ("OpenGrey", 6), ("Clinical trials.gov", 1), ("WHO ICTRP", 1),
    ]),
    ("PMC12135146", None, [("LILACS", 1), ("Scopus", 1), ("Google Scholar", 1)]),
    ("PMC9427025", None, [("Cochrane Schizophrenia Group's Study‐based Register of Trials", 1)]),
    ("PMC9685497", None, [("Cochrane Schizophrenia Group's Study‐Based Register of Trials", 1)]),
])
def test_cc_by_nc_correction_application(pmcid, count, expected):
    """Exercise the constants with synthetic original shapes, without corpus files.

    Source transcription is checked separately against the real reviews; this
    checks removal, guarded replacement, retention and normalized output shape.
    """
    correction = real_corrections()[("cc-by-nc", pmcid)]
    assert correction.expected_original_strategy_count == count
    if count is not None:
        originals = [SearchStrategy(database="repeated fragment", lines=["junk"])
                     for _ in range(count)]
    else:
        originals = [SearchStrategy(database=name, lines=["junk"])
                     for name in correction.remove_databases]
        originals.append(SearchStrategy(database="untouched", lines=["keep this query"]))
    review = _review(
        pmcid=pmcid, tier="cc-by-nc", objectives="Assess treatment",
        search_strategies=originals,
        search_methods_text="\n".join(
            line for strategy in correction.add_strategies for line in strategy.lines
        ),
    )
    before = review.model_dump(mode="json")
    gold = build_task1_gold(review)
    retained = [("untouched", 1)] if count is None else []
    assert [(
        _sha256(s.database) if pmcid == "PMC12315082" and i == 0 else s.database,
        len(s.lines),
    ) for i, s in enumerate(gold.search_strategies)] == retained + expected
    assert review.model_dump(mode="json") == before


def test_latest_complete_runs_and_source_hit_counts_are_retained():
    correction = real_corrections()[("cc-by-nc", "PMC12365945")]
    assert [_sha256(s.lines[-1]) if i == 3 else s.lines[-1]
            for i, s in enumerate(correction.add_strategies[:4])] == [
        "#18 #9 and #17 (2257)",
        "29 limit 28 to ed=20221207-20240510 (82)",
        "25 23 or 24 (128)",
        # sha256 of the fourth source's final line (review text, not quoted here).
        "4003ad01c081b8d6cdded129b772fabcd1b219a96bec554c4c535b87b42b811c",
    ]
    central = real_corrections()[("cc-by-nc", "PMC12315082")].add_strategies[0]
    assert central.lines[0].endswith(":ti,ab 287")
    # sha256 of the CENTRAL strategy's last line (review text, not quoted here).
    assert _sha256(central.lines[-1]) == "2ac5e601cc8ed5b428bcf7608bd048a4e1089c1f9694ea8101d4e245f79035be"
    assert ("cc-by-nc", "PMC5449575") not in real_corrections()


@pytest.mark.parametrize("actual_count", [1, 2, 3])
def test_remove_database_counts_requires_exact_original_count(actual_count):
    review = _review(search_strategies=[
        SearchStrategy(database="repeated", lines=[str(i)]) for i in range(actual_count)
    ] + [SearchStrategy(database="single", lines=["drop"]),
         SearchStrategy(database="retained", lines=["keep"])])
    correction = Task1Correction(
        pmcid=review.pmcid, tier=review.tier, confirmation_note="test",
        remove_databases=("single",), remove_database_counts=(("repeated", 2),),
    )
    corrections = {(review.tier, review.pmcid): correction}
    before = review.model_dump_json()
    if actual_count == 2:
        result = corrected_search_strategies(review, corrections)
        assert [s.database for s in result] == ["retained"]
    else:
        with pytest.raises(ValueError, match=(
            rf"{review.pmcid}:.*expected 2 search strategies with database "
            rf"'repeated' to remove, found {actual_count}"
        )):
            corrected_search_strategies(review, corrections)
    assert review.model_dump_json() == before


@pytest.mark.parametrize("kwargs, message", [
    ({"remove_all_strategies": True, "expected_original_strategy_count": 2,
      "remove_database_counts": (("db", 2),)},
     "remove_all_strategies and remove_database_counts are mutually exclusive"),
    ({"remove_databases": ("db",), "remove_database_counts": (("db", 2),)},
     "database 'db' appears in both remove_databases and remove_database_counts"),
    ({"remove_database_counts": (("db", 1), ("db", 2))},
     "duplicate database 'db' in remove_database_counts"),
    ({"remove_database_counts": (("db", 0),)}, "'db' count must be >= 1"),
    ({"remove_database_counts": (("db", -1),)}, "'db' count must be >= 1"),
])
def test_counted_removal_construction_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Task1Correction(pmcid="PMC1", tier="cc-by", confirmation_note="test", **kwargs)


def _eligibility_correction(review, segments, field="types_of_interventions"):
    return {(review.tier, review.pmcid): Task1Correction(
        pmcid=review.pmcid, tier=review.tier, confirmation_note="test",
        eligibility_overrides=(EligibilityOverride(field=field, segments=segments),),
    )}


def test_eligibility_override_replaces_only_selected_field_and_loads_xml_once(data_root, monkeypatch):
    import cochrane_bench.tasks.task1_corrections as module

    review = _review()
    review.eligibility.types_of_studies = "Randomized trials"
    review.eligibility.types_of_interventions = "old text"
    review.eligibility.other_criteria = "Other: unchanged"
    before = review.eligibility.model_dump_json()
    _write_raw_xml(review.tier, review.pmcid,
                   "<article><p>Intro</p><title>Experimental</title>"
                   "<p>Source treatment</p><title>Comparator</title><p>Usual care</p></article>")
    corrections = _eligibility_correction(review, (
        EligibilitySegment(text="Intro"),
        EligibilitySegment(heading="Experimental", text="Source treatment"),
        EligibilitySegment(heading="Comparator", text="Usual care"),
    ))
    load = module._load_raw_xml_normalized_text
    calls = []

    def tracked_load(review):
        calls.append(review.pmcid)
        return load(review)

    monkeypatch.setattr(module, "_load_raw_xml_normalized_text", tracked_load)
    result = corrected_eligibility(review, corrections)
    assert calls == [review.pmcid]
    assert result is not review.eligibility
    assert result.types_of_interventions == (
        "Intro\nExperimental: Source treatment\nComparator: Usual care"
    )
    for field in type(result).model_fields:
        if field != "types_of_interventions":
            assert getattr(result, field) == getattr(review.eligibility, field)
    assert review.eligibility.model_dump_json() == before


@pytest.mark.parametrize("heading, text, missing", [
    ("Missing heading", "Source prose", "Missing heading"),
    ("Source heading", "Missing prose", "Missing prose"),
])
def test_eligibility_verbatim_miss_names_field_and_string(data_root, heading, text, missing):
    review = _review(search_methods_text="Missing heading Missing prose")
    _write_raw_xml(review.tier, review.pmcid,
                   "<article><title>Source heading</title><p>Source prose</p></article>")
    corrections = _eligibility_correction(review, (EligibilitySegment(heading=heading, text=text),))
    with pytest.raises(ValueError, match=(
        rf"{review.pmcid}:.*'types_of_interventions'.*text not found.*{missing}"
    )):
        corrected_eligibility(review, corrections)


def test_duplicate_eligibility_field_rejected():
    override = EligibilityOverride(
        field="types_of_studies", segments=(EligibilitySegment(text="Trials"),),
    )
    with pytest.raises(ValueError, match="duplicate eligibility override field 'types_of_studies'"):
        Task1Correction(pmcid="PMC1", tier="cc-by", confirmation_note="test",
                        eligibility_overrides=(override, override))


def test_empty_eligibility_segment_and_override_rejected():
    with pytest.raises(ValueError, match="eligibility segment text must be non-empty"):
        EligibilitySegment(text=" \t ")
    with pytest.raises(ValueError, match="eligibility override segments must be non-empty"):
        EligibilityOverride(field="types_of_studies", segments=())


@pytest.mark.parametrize("kind", ["absent", "no_overrides", "other_tier"])
def test_no_eligibility_override_preserves_identity_and_serialization(monkeypatch, kind):
    import cochrane_bench.tasks.task1_corrections as module

    review = _review()
    before = review.eligibility.model_dump_json()
    corrections = {}
    if kind == "no_overrides":
        corrections[(review.tier, review.pmcid)] = Task1Correction(
            pmcid=review.pmcid, tier=review.tier, confirmation_note="test",
        )
    elif kind == "other_tier":
        other = review.model_copy(update={"tier": "cc-by-nc"})
        corrections = _eligibility_correction(other, (EligibilitySegment(text="Trials"),))

    def unexpected_load(review):
        pytest.fail("eligibility without an override must not load raw XML")

    monkeypatch.setattr(module, "_load_raw_xml_normalized_text", unexpected_load)
    assert corrected_eligibility(review, corrections) is review.eligibility
    assert review.eligibility.model_dump_json() == before


def test_build_task1_gold_uses_corrected_eligibility_for_needs_review(data_root, monkeypatch):
    review = _review(objectives="Assess X", search_strategies=[
        SearchStrategy(database="MEDLINE", lines=["query"]),
    ])
    assert build_task1_gold(review).needs_review is True
    _write_raw_xml(review.tier, review.pmcid, "<article><p>Randomized trials</p></article>")
    corrections = _eligibility_correction(
        review, (EligibilitySegment(text="Randomized trials"),), field="types_of_studies",
    )
    monkeypatch.setattr('cochrane_bench.tasks.task1_corrections.get_task1_corrections', lambda: corrections)
    gold = build_task1_gold(review)
    assert gold.eligibility.types_of_studies == "Randomized trials"
    assert gold.needs_review is False
    assert review.eligibility.is_empty()


@pytest.mark.parametrize("pmcid, added_counts", [
    ("PMC11998976", []),
    ("PMC12001871", [93, 119, 49, 78, 49, 3, 2]),
    ("PMC5034505", [12, 6]),
    ("PMC5449574", [6, 1, 1, 1]),
    ("PMC5450880", [11, 9, 9, 9, 10, 14, 14, 14, 8, 17, 17, 17, 8]),
    ("PMC5846185", [134, 140, 4, 4, 4, 4, 4, 3, 1, 1, 1, 1, 1]),
    ("PMC6302900", []),
    ("PMC6485465", [4, 6, 4]),
    ("PMC6513489", [8]),
    ("PMC6516806", [3]),
    ("PMC6564085", [47, 43, 43, 1, 1, 1, 1, 4, 4]),
])
def test_cc_by_nc_source_reconstruction_removals_and_retention(pmcid, added_counts):
    correction = real_corrections()[("cc-by-nc", pmcid)]
    if correction.remove_all_strategies:
        originals = [SearchStrategy(database="fragment", lines=["junk"])
                     for _ in range(correction.expected_original_strategy_count)]
        retained = []
    else:
        originals = [SearchStrategy(database=name, lines=["junk"])
                     for name in correction.remove_databases]
        originals.extend(SearchStrategy(database=name, lines=["junk"])
                         for name, count in correction.remove_database_counts
                         for _ in range(count))
        retained = [SearchStrategy(database="untouched", lines=["keep query"])]
        originals.extend(retained)
    review = _review(
        pmcid=pmcid, tier="cc-by-nc", search_strategies=originals,
        search_methods_text="\n".join(
            line for strategy in correction.add_strategies for line in strategy.lines
        ),
    )
    before = review.model_dump_json()
    result = corrected_search_strategies(review)
    assert result[:len(retained)] == retained
    assert [len(s.lines) for s in result[len(retained):]] == added_counts
    assert review.model_dump_json() == before


def test_reconstructed_numbered_searches_keep_source_order_and_final_sets():
    correction = real_corrections()[("cc-by-nc", "PMC12001871")]
    for strategy, count in zip(correction.add_strategies[:5], [93, 119, 49, 78, 49]):
        assert [int(re.match(r"#?(\d+)", line)[1]) for line in strategy.lines] == list(range(1, count + 1))
    correction = real_corrections()[("cc-by-nc", "PMC6564085")]
    for strategy, count in zip(correction.add_strategies[:3], [47, 43, 43]):
        assert [int(line.split()[0]) for line in strategy.lines] == list(range(1, count + 1))
    assert correction.add_strategies[0].lines[-1] == "47 46 not 45 4547"
    assert correction.add_strategies[1].lines[-1] == "43 limit 42 to (article or conference abstract or conference paper or report) 4517"
    assert correction.add_strategies[2].lines[-1] == "43 13 and 30 and 42 1263"
    medline = real_corrections()[("cc-by-nc", "PMC6513489")].add_strategies[0]
    assert [line.split()[0] for line in medline.lines] == ["#17", "#16", "#6", "#5", "#4", "#3", "#2", "#1"]


def test_outcome_corrections_restore_criteria_headings_without_study_results():
    expected = {
        "PMC12001871": ["Critical outcome", "Important outcomes", "Timing of outcome measures"],
        "PMC6564085": ["Direct and indirect measures of SSB intake", "Consumption of beverages other than SSB"],
    }
    # sha256 of each of four outcome headings (review text, not quoted here).
    hashed_expected = {
        "PMC5846185": [
            "f1c579ea816f79d3cb3e9e15323aa7de6c4ea67c40198482a371e4cec8bb5141",
            "0a1e8df58d999d5a71fe60d37fbc5d0fa377ad29fa6c8039ee659cbab41d24b2",
            "c370293754ecfffcefca099ac9f95eb47d3bd34fa7ac27c7e82dc1a5fe5786e4",
            "27cfe97a6e8d96e19460d62c3c40aaae76a788cb881166d750fcd10e647e33a7",
        ],
    }
    for pmcid in [*expected, *hashed_expected]:
        override, = real_corrections()[("cc-by-nc", pmcid)].eligibility_overrides
        assert override.field == "types_of_outcomes"
        if pmcid in hashed_expected:
            assert set(hashed_expected[pmcid]) <= {_sha256(s.heading) for s in override.segments}
        else:
            assert set(expected[pmcid]) <= {s.heading for s in override.segments}
        assert override.segments[0].heading == ""
    segments = real_corrections()[("cc-by-nc", "PMC6564085")].eligibility_overrides[0].segments
    assert "Primary outcomes" in [s.text for s in segments]
    assert "Secondary outcomes" in [s.text for s in segments]
    assert all("Reported effects" not in s.text and "Additional table 1" not in s.text for s in segments)


def test_obesity_current_searches_replace_all_rolling_fragments():
    correction = real_corrections()[("cc-by-nc", "PMC12151630")]
    assert correction.remove_all_strategies
    assert correction.expected_original_strategy_count == 41
    strategies = correction.add_strategies
    assert [s.database for s in strategies] == [
        "Cochrane Library (CENTRAL)",
        "Ovid multi-file search: MEDLINE, Embase, PsycINFO",
        "Australian Education Index (AEI) (ProQuest)",
        "British Education Index (BEI) (EBSCOhost)",
        "Education Resources Information Center (ERIC) (EBSCOHost)",
    ]
    assert strategies[0].lines[-1] == "#19 (#12 and #18)"
    assert strategies[1].lines[-1] == "35 remove duplicates from 34"
    assert all(
        not line.startswith(("[", "Search Name:", "Date of search:"))
        for strategy in strategies for line in strategy.lines
    )


def test_food_security_keeps_latest_search_per_database_and_existing_registries():
    correction = real_corrections()[("cc-by-nc", "PMC8890130")]
    expected_names = [
        "Ovid MEDLINE(R) ALL", "Cochrane Library", "Web of Science",
        "Global Health (EBSCO)", "Sociological Abstracts (ProQuest)",
        "Embase", "GreenFILE", "AfricaBib", "AGRIS", "Agricola",
        "Africa‐Wide Information (Ebsco)",
        "Trials Register of Promoting Health Interventions (TRoPHI)",
        "WHO Global Index Medicus",
        "International Bibliography of the Social Sciences (IBSS) (ProQuest)",
    ]
    assert [s.database for s in correction.add_strategies] == expected_names
    originals = [SearchStrategy(database=name, lines=["old query"])
                 for name in correction.remove_databases]
    originals.extend(SearchStrategy(database=name, lines=["old query"])
                     for name, count in correction.remove_database_counts
                     for _ in range(count))
    registries = [
        SearchStrategy(database="International Clinical Trials Registry Platform",
                       lines=["existing current registry query"]),
        SearchStrategy(database="ClinicalTrials.gov 17 September 2016",
                       lines=["existing original registry query"]),
    ]
    review = _review(
        pmcid=correction.pmcid, tier=correction.tier,
        search_strategies=originals + registries,
        search_methods_text="\n".join(
            line for s in correction.add_strategies for line in s.lines
        ),
    )
    result = corrected_search_strategies(review)
    assert result[:2] == registries
    assert [s.database for s in result[2:]] == expected_names
    assert all(
        not line.startswith(("Search modes", "Search Results:", "Appendix "))
        for strategy in result[2:] for line in strategy.lines
    )
    assert correction.add_strategies[4].lines[-1] == "S27 21 AND 26"
    assert correction.add_strategies[6].lines[0] == 'S1 DE "FOOD consumption"'


def test_covid_register_restores_query_before_source_filters():
    correction = real_corrections()[("cc-by-nc", "PMC9215332")]
    assert correction.remove_databases == ("Study characteristics:",)
    strategy, = correction.add_strategies
    assert strategy.database == "Cochrane COVID‐19 Study Register (CCSR)"
    assert [_sha256(strategy.lines[0]), *strategy.lines[1:]] == [
        # sha256 of the register query line (review text, not quoted here).
        "d9f26ef52f6fac67a2509e81c940b0d95075bc23c61a9948256a3ce079f58541",
        '1) "Intervention assignment": “Randomised” OR',
        '2) "Study design": "Parallel/Crossover" AND "Unclear" OR',
        '3) "Study type": "Adaptive/Platform"',
    ]
    override, = correction.eligibility_overrides
    assert override.field == "types_of_outcomes"
    assert override.segments[-1].heading == "Secondary outcomes"


@pytest.mark.parametrize("field", [
    "index_tests", "target_conditions", "reference_standards",
    "phenomena_of_interest", "settings",
])
def test_design_criteria_override_fields(field):
    from cochrane_bench.tasks.task1_corrections import EligibilityOverride, EligibilitySegment

    override = EligibilityOverride(field=field, segments=(EligibilitySegment(text="Source prose"),))
    assert override.field == field


@pytest.fixture(autouse=True)
def empty_corrections_without_data(monkeypatch):
    from cochrane_bench.corrections_data import corrections_root, LICENSE_DIRS
    if not any((corrections_root() / directory / "task1_corrections.json").exists() for directory in LICENSE_DIRS):
        monkeypatch.setattr("cochrane_bench.tasks.task1_corrections.get_task1_corrections", lambda: {})
