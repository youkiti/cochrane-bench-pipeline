import itertools
import os
import subprocess
import sys

import pytest

from cochrane_bench.eval import metrics
from cochrane_bench.schemas import (
    CharacteristicsRow,
    EligibilityCriteria,
    ScreeningDataset,
    ScreeningRecord,
    SearchStrategy,
    Task1Gold,
    Task2Gold,
    Task3Gold,
)


class _FakeEncoder:
    """Deterministic stand-in for a SentenceTransformer: maps text to a tiny
    count vector, so embedding_similarity is testable with no heavy dependency."""

    def encode(self, texts):
        return [[t.count("a"), t.count("b"), t.count("c")] for t in texts]


def test_embedding_similarity_with_injected_encoder():
    # identical text -> cosine 1.0
    assert metrics.embedding_similarity("abc", "abc", encoder=_FakeEncoder()) == 1.0
    # orthogonal count vectors -> 0.0
    assert metrics.embedding_similarity("aaa", "bbb", encoder=_FakeEncoder()) == 0.0
    # partial overlap -> strictly between 0 and 1
    mid = metrics.embedding_similarity("aabc", "abcc", encoder=_FakeEncoder())
    assert 0.0 < mid < 1.0
    # empty-set convention matches the other metrics
    assert metrics.embedding_similarity("", "", encoder=_FakeEncoder()) == 1.0
    assert metrics.embedding_similarity("abc", "", encoder=_FakeEncoder()) == 0.0


def test_embedding_similarity_missing_dep_raises_clearly():
    """Without an encoder and without the optional extra installed, the error
    names the extra rather than a bare ImportError from deep in the stack."""
    import pytest

    try:
        import sentence_transformers  # noqa: F401
        pytest.skip("sentence-transformers is installed; default-encoder path works")
    except ImportError:
        pass
    with pytest.raises(ImportError, match="embed"):
        metrics.embedding_similarity("a", "b")  # encoder=None -> default -> missing dep


def test_prf():
    r = metrics.prf({"a", "b"}, {"b", "c"})
    assert r["precision"] == 0.5
    assert r["recall"] == 0.5
    assert round(r["f1"], 3) == 0.5

    perfect = metrics.prf({"a"}, {"a"})
    assert perfect == {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    # Both-empty is perfect agreement (a correct "nothing to find" answer),
    # consistent with rouge_l("","")==1.0 -- not a 0.0 penalty.
    empty = metrics.prf(set(), set())
    assert empty == {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    # Only one side empty is still a miss.
    assert metrics.prf(set(), {"a"})["f1"] == 0.0
    assert metrics.prf({"a"}, set())["f1"] == 0.0


def test_rouge_l():
    assert metrics.rouge_l("the cat sat", "the cat sat") == 1.0
    assert metrics.rouge_l("", "") == 1.0
    assert metrics.rouge_l("abc", "xyz") == 0.0
    partial = metrics.rouge_l("the cat sat on mat", "the cat sat")
    assert 0.0 < partial < 1.0


def test_score_task2_perfect():
    gold = Task2Gold(
        pmcid="P", tier="cc-by", included_pmids=["1", "2"], excluded_pmids=["3"]
    )
    res = metrics.score_task2(gold, gold)
    assert res["included"]["f1"] == 1.0
    assert res["excluded"]["f1"] == 1.0


def test_score_task2_partial():
    pred = Task2Gold(pmcid="P", tier="cc-by", included_pmids=["1", "9"])
    gold = Task2Gold(pmcid="P", tier="cc-by", included_pmids=["1", "2"])
    res = metrics.score_task2(pred, gold)
    assert res["included"]["precision"] == 0.5
    assert res["included"]["recall"] == 0.5


# ---------------------------------------------------------------------------
# score_task2: issue #17 study-level estimand (owner decision, issue comment
# 5446536989). Primary "included"/"excluded" are now study-ID-reduced via
# gold.pmid_to_study_id; "included_pmids"/"excluded_pmids" are the old flat
# PMID-set score, kept as a secondary report-level diagnostic.
# ---------------------------------------------------------------------------
def test_score_task2_backward_compat_empty_pmid_to_study_id_matches_flat_score():
    """The required backward-compat property: a gold row written before
    `pmid_to_study_id` existed has it empty, so EVERY pmid (gold's and
    pred's alike) falls through to its own sentinel identity -- the
    reduction degenerates to per-PMID identity and the primary score is
    numerically identical to the old flat-PMID-set score."""
    pred = Task2Gold(pmcid="P", tier="cc-by", included_pmids=["1", "9"], excluded_pmids=["3"])
    gold = Task2Gold(pmcid="P", tier="cc-by", included_pmids=["1", "2"], excluded_pmids=["3"])
    assert gold.pmid_to_study_id == {}  # the pre-existing-gold case

    res = metrics.score_task2(pred, gold)
    flat_included = metrics.prf(set(pred.included_pmids), set(gold.included_pmids))
    flat_excluded = metrics.prf(set(pred.excluded_pmids), set(gold.excluded_pmids))
    assert res["included"] == flat_included
    assert res["excluded"] == flat_excluded
    # The secondary diagnostic is the SAME flat score in this degenerate case.
    assert res["included_pmids"] == flat_included
    assert res["excluded_pmids"] == flat_excluded


def test_score_task2_predicting_one_of_two_gold_report_pmids_is_full_study_credit():
    """The point of the study-level reduction: a study with TWO
    human/PubMed-verified report pmids in gold is fully credited by
    predicting just ONE of them -- unlike the flat PMID-set score, which
    would only give half credit for the miss."""
    gold = Task2Gold(
        pmcid="P",
        tier="cc-by",
        included_pmids=["1", "2"],
        pmid_to_study_id={"1": ["smith 2019"], "2": ["smith 2019"]},
    )
    pred = Task2Gold(pmcid="P", tier="cc-by", included_pmids=["1"])
    res = metrics.score_task2(pred, gold)
    assert res["included"]["recall"] == 1.0
    assert res["included"]["precision"] == 1.0
    # The secondary flat-PMID diagnostic still shows the coverage gap.
    assert res["included_pmids"]["recall"] == 0.5


def test_score_task2_two_predicted_pmids_mapping_to_same_gold_study_collapse_to_one_tp():
    """Two predictions that map to the SAME gold study collapse to a single
    true positive -- multiplying guesses for one study cannot counterfeit
    recall or precision."""
    gold = Task2Gold(
        pmcid="P",
        tier="cc-by",
        included_pmids=["1", "2"],
        pmid_to_study_id={"1": ["smith 2019"], "2": ["smith 2019"]},
    )
    pred = Task2Gold(pmcid="P", tier="cc-by", included_pmids=["1", "2"])
    res = metrics.score_task2(pred, gold)
    assert res["included"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_score_task2_two_unmatched_predicted_pmids_are_two_separate_false_positives():
    """A pmid absent from gold's pmid_to_study_id reduces to a PRIVATE
    sentinel identity unique to itself -- two different unmatched
    predictions must count as two false positives, never collapse into one
    (which would silently inflate precision)."""
    gold = Task2Gold(
        pmcid="P",
        tier="cc-by",
        included_pmids=["1"],
        pmid_to_study_id={"1": ["smith 2019"]},
    )
    pred = Task2Gold(pmcid="P", tier="cc-by", included_pmids=["1", "8", "9"])
    res = metrics.score_task2(pred, gold)
    # pred reduces to {"smith 2019", "pmid:8", "pmid:9"} -- 3 distinct
    # elements, not 2 -- against gold's {"smith 2019"}. tp=1, so precision is
    # 1/3, not 1/2 (which is what a shared "unknown" bucket would produce).
    assert res["included"]["precision"] == pytest.approx(1 / 3)
    assert res["included"]["recall"] == 1.0


def test_score_task2_pmid_naming_two_studies_expands_to_both():
    """A pmid that names MORE than one study expands to one element per
    study, never to a single winner. 453 pmids across 120 reviews of the
    built corpus have this shape (up to 7 studies each), so collapsing them
    would drop 580 studies out of the reference standard: here gold would
    shrink from two studies to one, and a prediction missing the second
    study would score a perfect recall it has not earned."""
    gold = Task2Gold(
        pmcid="P",
        tier="cc-by",
        included_pmids=["1", "2"],
        pmid_to_study_id={"1": ["alpha 2019", "zeta 2020"], "2": ["beta 2021"]},
    )
    # Gold names THREE studies via two pmids.
    assert metrics._reduce_pmids_to_study_ids(gold.included_pmids, gold.pmid_to_study_id) == {
        ("study", "alpha 2019"),
        ("study", "zeta 2020"),
        ("study", "beta 2021"),
    }
    # Predicting the shared pmid alone credits both studies it names, and no
    # more: 2 of gold's 3 studies.
    pred = Task2Gold(pmcid="P", tier="cc-by", included_pmids=["1"])
    res = metrics.score_task2(pred, gold)
    assert res["included"]["precision"] == 1.0
    assert res["included"]["recall"] == pytest.approx(2 / 3)


def test_score_task2_secondary_diagnostic_is_unreduced_flat_pmid_score():
    pred = Task2Gold(pmcid="P", tier="cc-by", included_pmids=["1", "9"], excluded_pmids=["3"])
    gold = Task2Gold(
        pmcid="P",
        tier="cc-by",
        included_pmids=["1", "2"],
        excluded_pmids=["3"],
        pmid_to_study_id={"1": ["a"], "2": ["b"], "3": ["c"]},
    )
    res = metrics.score_task2(pred, gold)
    assert res["included_pmids"] == metrics.prf({"1", "9"}, {"1", "2"})
    assert res["excluded_pmids"] == metrics.prf({"3"}, {"3"})


def test_score_task1():
    elig = EligibilityCriteria(types_of_studies="RCTs only", types_of_participants="adults")
    strat = [SearchStrategy(database="MEDLINE", lines=["#1 a", "#2 b"])]
    gold = Task1Gold(pmcid="P", tier="cc-by", eligibility=elig, search_strategies=strat)
    res = metrics.score_task1(gold, gold)
    assert res["eligibility_mean"] > 0.9
    assert res["search_lines"]["f1"] == 1.0
    assert res["search_lines_verbatim"]["f1"] == 1.0


@pytest.mark.parametrize("objectives, expected", [("Assess treatment benefits", 1.0), ("", 0.0)])
def test_score_task1_objectives(objectives, expected):
    gold = Task1Gold(
        pmcid="P", tier="cc-by", objectives="Assess treatment benefits",
        eligibility=EligibilityCriteria(types_of_studies="RCTs only"), search_strategies=[],
    )
    pred = gold.model_copy(update={"objectives": objectives})
    result = metrics.score_task1(pred, gold)
    assert result["objectives_rouge_l"] == expected
    assert result["eligibility_mean"] == metrics.score_task1(gold, gold)["eligibility_mean"]


# ---------------------------------------------------------------------------
# _normalize_search_line (score_task1's search_lines normalization,
# 2026-09-09 owner decision) -- pinned exactly to the two corpus-derived
# examples the fix was built to satisfy.
# ---------------------------------------------------------------------------
def test_normalize_search_line_strips_leading_number_and_trailing_hit_count():
    """PMC9997546: gold's own line-number ("1 ") and Ovid/CENTRAL hit-count
    column ("809") are scorer noise -- once stripped, gold and a
    differently-annotated but textually-identical prediction normalize to
    the same string."""
    gold_line = "1 MESH DESCRIPTOR Dizziness EXPLODE ALL AND CENTRAL:TARGET 809"
    pred_line = "#1 MESH DESCRIPTOR Dizziness EXPLODE ALL AND CENTRAL:TARGET"
    assert (
        metrics._normalize_search_line(gold_line)
        == metrics._normalize_search_line(pred_line)
        == "mesh descriptor dizziness explode all and central:target"
    )


@pytest.mark.parametrize("count", ["7897", "7,897"])
def test_normalize_search_line_strips_parenthesized_hit_count(count):
    assert (
        metrics._normalize_search_line(f"#1 Cell Phones/ ({count})")
        == metrics._normalize_search_line("1 Cell Phones/")
        == "cell phones/"
    )


@pytest.mark.parametrize("operator", ["AND", "OR", "NOT"])
def test_normalize_search_line_keeps_parenthesized_boolean_operand(operator):
    assert metrics._normalize_search_line(f"6 {operator} (7)") == f"6 {operator.lower()} (7)"


@pytest.mark.parametrize("line", ["this term only620#", "COVID19", "term(7897)"])
def test_normalize_search_line_keeps_attached_digits(line):
    assert metrics._normalize_search_line(line) == line.lower()


def test_normalize_search_line_keeps_hash_prefixed_combination_operand():
    """A combination line's own trailing "#N" operand (no separate hit
    count) must never be mistaken for a hit-count number and stripped -- and
    a bare combination line with no own line-index at all ("#5 AND #6")
    must not have its first "#N" eaten by the leading-number strip either.
    Gold's own index ("13 ") and trailing hit count ("42") ARE stripped, and
    the two must land on the identical normalized string."""
    gold_line = "13 #5 AND #6 42"
    pred_line = "#5 AND #6"
    assert (
        metrics._normalize_search_line(gold_line)
        == metrics._normalize_search_line(pred_line)
        == "#5 and #6"
    )


def test_normalize_search_line_still_strips_own_index_ahead_of_a_formula():
    """The real corpus shape (e.g. PMC11165671's Supplementary Material
    export): a combination line's OWN index ("#4") prefixed onto its
    formula ("#1 AND #2 AND #3") -- unlike the bare-formula case above, this
    DOES carry a separate index (the first "#N" is directly followed by
    another "#N", not by AND/OR/NOT), so it must still be stripped."""
    assert metrics._normalize_search_line("#4 #1 AND #2 AND #3") == "#1 and #2 and #3"


def test_normalize_search_line_ovid_bare_number_combination_matches_unannotated():
    """PMC10011873: Ovid's combination-line notation references sets by BARE
    number, no "#" sigil -- the same own-index / trailing-hit-count shape as
    the CENTRAL "#N" cases above, just without the sigil. Gold's own index
    ("8 ") and trailing hit count ("847") are stripped; the operator-adjacency
    guard must keep the formula's own last operand ("7") from being misread
    as a hit count and shaved off (the corpus-measured 161-line regression
    this fix exists for)."""
    assert (
        metrics._normalize_search_line("8 6 and 7 847")
        == metrics._normalize_search_line("6 and 7")
        == "6 and 7"
    )


def test_normalize_search_line_ovid_bare_number_combination_or_chain():
    assert (
        metrics._normalize_search_line("6 1 or 2 or 3 or 4 or 5 59217")
        == metrics._normalize_search_line("1 or 2 or 3 or 4 or 5")
        == "1 or 2 or 3 or 4 or 5"
    )


def test_normalize_search_line_ovid_bare_number_combination_not():
    assert (
        metrics._normalize_search_line("28 26 not 27 4469024")
        == metrics._normalize_search_line("26 not 27")
        == "26 not 27"
    )


def test_normalize_search_line_collapses_whitespace_and_lowercases():
    assert metrics._normalize_search_line("  #2   diabet*  ") == "diabet*"


def test_score_task1_search_lines_normalized_scores_annotation_variant_as_correct():
    """End-to-end score_task1: a prediction that recovers the query text
    exactly but annotates it differently from gold (no leading index, no
    trailing hit count) scores search_lines F1 1.0 under the normalized
    comparison, while search_lines_verbatim (the original plain-string
    comparison) still scores it 0.0 -- the exact PMC9997546 regression this
    fix exists for."""
    gold = Task1Gold(
        pmcid="P",
        tier="cc-by",
        eligibility=EligibilityCriteria(),
        search_strategies=[
            SearchStrategy(
                database="CENTRAL",
                lines=["1 MESH DESCRIPTOR Dizziness EXPLODE ALL AND CENTRAL:TARGET 809"],
            )
        ],
    )
    pred = Task1Gold(
        pmcid="P",
        tier="cc-by",
        eligibility=EligibilityCriteria(),
        search_strategies=[
            SearchStrategy(
                database="CENTRAL",
                lines=["#1 MESH DESCRIPTOR Dizziness EXPLODE ALL AND CENTRAL:TARGET"],
            )
        ],
    )
    res = metrics.score_task1(pred, gold)
    assert res["search_lines"]["f1"] == 1.0
    assert res["search_lines_verbatim"]["f1"] == 0.0


def test_score_task3():
    rows = [CharacteristicsRow(study_id="A 2020", methods="RCT design", outcomes="pain")]
    gold = Task3Gold(
        pmcid="P",
        tier="cc-by",
        included_study_ids=["A 2020"],
        extraction_schema=["methods", "outcomes"],
        rows=rows,
    )
    res = metrics.score_task3(gold, gold)
    assert res["study_identification"]["f1"] == 1.0
    assert res["extraction_rouge_l_mean"] == 1.0


def test_score_task3_no_extractable_cells_is_perfect():
    """A review with no extractable gold cells (protocol/overview/empty rows)
    imposes no extraction demand: it scores 1.0, not 0.0, so it never drags the
    corpus-level mean (see REMAINING_WORK.md §5)."""
    gold = Task3Gold(pmcid="P", tier="cc-by")  # no rows, no schema
    res = metrics.score_task3(gold, gold)
    assert res["extraction_rouge_l_mean"] == 1.0


# ---------------------------------------------------------------------------
# score_task3: fuzzy study-id matching across the two Cochrane naming schemes
# (ref-list vs Characteristics-table labels), issue: study-identity linkage
# ---------------------------------------------------------------------------
def test_score_task3_cell_match_registry_suffix_via_keys_reconcile():
    """A pred/gold pair that differs only by a trailing trial-registry id --
    the same "word-boundary prefix" shape keys_reconcile()'s own docstring
    documents -- must still match for extraction-cell scoring, not just for
    the study-id set."""
    gold_rows = [
        CharacteristicsRow(study_id="2v Bhatla 2010-IND 104479HPV-031", methods="RCT design")
    ]
    pred_rows = [CharacteristicsRow(study_id="2v Bhatla 2010-IND", methods="RCT design")]
    gold = Task3Gold(
        pmcid="P",
        tier="cc-by",
        included_study_ids=["2v Bhatla 2010-IND 104479HPV-031"],
        rows=gold_rows,
    )
    pred = Task3Gold(pmcid="P", tier="cc-by", included_study_ids=["2v Bhatla 2010-IND"], rows=pred_rows)
    res = metrics.score_task3(pred, gold)
    assert res["extraction_rouge_l_mean"] == 1.0
    assert res["study_identification"]["f1"] == 1.0


def test_score_task3_cell_match_via_ref_list_identity():
    """A gold row labeled under the Characteristics-table naming scheme
    ("RV1 Anh 2011-PHL") must still match a pred row that instead used the
    ref-list naming scheme ("Anh 2011") for the SAME study -- resolved via
    Task3Gold.ref_id_to_study_id, not by any text similarity between the two
    labels themselves (they share no common substring at all here)."""
    gold_rows = [CharacteristicsRow(study_id="RV1 Anh 2011-PHL", ref_id="s1", methods="RCT design")]
    gold = Task3Gold(
        pmcid="P",
        tier="cc-by",
        included_study_ids=["Anh 2011"],
        rows=gold_rows,
        ref_id_to_study_id={"s1": "Anh 2011"},
    )
    pred_rows = [CharacteristicsRow(study_id="Anh 2011", methods="RCT design")]
    pred = Task3Gold(pmcid="P", tier="cc-by", included_study_ids=["Anh 2011"], rows=pred_rows)
    res = metrics.score_task3(pred, gold)
    assert res["extraction_rouge_l_mean"] == 1.0


def test_score_task3_smith_2019_vs_2019a_do_not_match():
    """keys_reconcile() deliberately does NOT reconcile "smith 2019" with
    "smith 2019a" (distinct sibling studies) -- the scorer must preserve that
    refusal rather than loosen it away, for both extraction-cell matching and
    study_identification."""
    gold_rows = [CharacteristicsRow(study_id="Smith 2019", methods="RCT design")]
    pred_rows = [CharacteristicsRow(study_id="Smith 2019a", methods="Totally unrelated content")]
    gold = Task3Gold(pmcid="P", tier="cc-by", included_study_ids=["Smith 2019"], rows=gold_rows)
    pred = Task3Gold(pmcid="P", tier="cc-by", included_study_ids=["Smith 2019a"], rows=pred_rows)
    res = metrics.score_task3(pred, gold)
    assert res["extraction_rouge_l_mean"] == 0.0
    assert res["study_identification"]["f1"] == 0.0


def test_score_task3_study_identification_no_double_counting():
    """A single gold study-id must be matchable against AT MOST ONE pred id,
    even when several pred ids independently satisfy keys_reconcile() against
    it (both "Smith 2019 NCT01" and "Smith 2019 NCT02" are a word-boundary
    prefix match for "Smith 2019") -- a naive fuzzy-membership count (rather
    than the greedy 1:1 matcher) would double-count this gold id and report
    an impossible precision/recall pair."""
    pred = Task3Gold(
        pmcid="P", tier="cc-by", included_study_ids=["Smith 2019 NCT01", "Smith 2019 NCT02"]
    )
    gold = Task3Gold(pmcid="P", tier="cc-by", included_study_ids=["Smith 2019"])
    res = metrics.score_task3(pred, gold)
    assert res["study_identification"]["precision"] == 0.5
    assert res["study_identification"]["recall"] == 1.0
    assert round(res["study_identification"]["f1"], 3) == round(2 * 0.5 * 1.0 / 1.5, 3)


def test_score_task3_row_matching_is_one_to_one_not_many_to_one():
    """Regression (coordinator review of the ref-id-linkage PR): a prediction
    that emits only ONE row for a multi-site trial gold represents with THREE
    per-site Characteristics rows -- exactly the "RV5 Armah 2010-GHA"/"-KEN"/
    "-MLI" shape Task3Gold.ref_id_to_study_id exists for, all three resolving
    to the same ref-list study "Armah 2010" -- must be credited for AT MOST
    ONE of those three gold rows, not all three. Before this fix,
    _match_pred_row was called independently per gold row without consuming
    the matched pred row from a shared pool, so a single pred row scored
    against every gold row that named the same study, rewarding
    under-generation."""
    gold_rows = [
        CharacteristicsRow(study_id="RV5 Armah 2010-GHA", ref_id="s1", methods="RCT design"),
        CharacteristicsRow(study_id="RV5 Armah 2010-KEN", ref_id="s2", methods="RCT design"),
        CharacteristicsRow(study_id="RV5 Armah 2010-MLI", ref_id="s3", methods="RCT design"),
    ]
    gold = Task3Gold(
        pmcid="P",
        tier="cc-by",
        included_study_ids=["Armah 2010"],
        rows=gold_rows,
        ref_id_to_study_id={"s1": "Armah 2010", "s2": "Armah 2010", "s3": "Armah 2010"},
    )
    pred_rows = [CharacteristicsRow(study_id="Armah 2010", methods="RCT design")]
    pred = Task3Gold(pmcid="P", tier="cc-by", included_study_ids=["Armah 2010"], rows=pred_rows)

    matches = metrics._match_gold_rows_to_pred_rows(gold, pred)
    matched_pred_rows = list(matches.values())
    assert len(matched_pred_rows) == 1
    assert matched_pred_rows[0] is pred_rows[0]

    res = metrics.score_task3(pred, gold)
    # 3 scorable cells (methods only, identical text on every gold row and on
    # pred's single row): exactly 1 perfect match (1.0) + 2 unmatched misses
    # (0.0) -- NOT 3 perfect matches (which the pre-fix bug produced, 1.0).
    assert res["extraction_rouge_l_mean"] == pytest.approx(1 / 3)


def test_score_task3_row_matching_strict_stage_wins_across_all_gold_rows():
    """A gold row earlier in gold.rows must NOT be able to steal a pred row on
    a loose (keys_reconcile) stage before a later gold row gets the chance to
    claim that SAME pred row on a strict (exact study_id) stage -- i.e.
    matching must proceed stage-by-stage over the WHOLE gold-row list, not
    per-gold-row through all four stages before moving to the next gold row.

    gold[0] ("Foo 2020 NCT01") only reconciles with pred's one row ("Foo
    2020") via keys_reconcile (stage 4); gold[1] ("Foo 2020") matches it
    exactly (stage 1). The exact match must win the shared pred row -- if
    stage-1 is run for ALL gold rows before stage 4 is attempted for any,
    gold[1] claims it first and gold[0] is left unmatched."""
    gold_rows = [
        CharacteristicsRow(study_id="Foo 2020 NCT01", methods="Different content entirely"),
        CharacteristicsRow(study_id="Foo 2020", methods="Predicted content"),
    ]
    gold = Task3Gold(
        pmcid="P", tier="cc-by", included_study_ids=["Foo 2020"], rows=gold_rows
    )
    pred_rows = [CharacteristicsRow(study_id="Foo 2020", methods="Predicted content")]
    pred = Task3Gold(pmcid="P", tier="cc-by", included_study_ids=["Foo 2020"], rows=pred_rows)

    matches = metrics._match_gold_rows_to_pred_rows(gold, pred)
    assert id(gold_rows[1]) in matches  # the exact match wins the pred row
    assert id(gold_rows[0]) not in matches  # the loose match gets nothing

    res = metrics.score_task3(pred, gold)
    # gold[1] matched exactly -> rouge_l("Predicted content","Predicted content")=1.0
    # gold[0] unmatched -> rouge_l("", "Different content entirely") = 0.0
    # If gold[0] wrongly won the pred row instead (stage-per-row bug), the
    # mean would be a mix of a partial cross-match and a 0.0 miss for gold[1]
    # instead of exactly this 0.5.
    assert res["extraction_rouge_l_mean"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# score_task3: matcher determinism (P2 defects found in the greedy matcher --
# see _tiered_match's docstring for the maximum-cardinality replacement)
# ---------------------------------------------------------------------------
def test_score_task3_study_identification_is_maximum_cardinality_not_first_fit():
    """gold=["foo","foo bar"] vs pred=["foo baz","foo bar qux"]: both pred ids
    are a word-boundary-prefix keys_reconcile() match for "foo", but only ONE
    assignment reaches the maximum cardinality of 2 -- "foo"->"foo baz" AND
    "foo bar"->"foo bar qux" (their shared prefix "foo bar " forces "foo bar
    qux" to "foo bar", freeing "foo baz" for "foo"). A first-fit greedy
    matcher that hands "foo" its first-seen candidate can strand "foo bar"
    with no match at all, since "foo bar" only reconciles with "foo bar
    qux" -- landing on f1=0.5 instead of the correct 1.0. Checked for BOTH
    input orderings of each list: the correct answer must not depend on
    which order the caller happened to build them in."""
    for gold_ids in (["foo", "foo bar"], ["foo bar", "foo"]):
        for pred_ids in (["foo baz", "foo bar qux"], ["foo bar qux", "foo baz"]):
            f1 = metrics._study_identification_f1(pred_ids, gold_ids)["f1"]
            assert f1 == 1.0, f"gold={gold_ids} pred={pred_ids} -> f1={f1}"


def test_score_task3_study_identification_is_hash_seed_independent():
    """The same defect as above, but checked across several PYTHONHASHSEED
    values in fresh subprocesses: before the fix, _study_identification_f1
    fed raw `set(pred_ids)`/`set(gold_ids)` (hash-order-dependent iteration)
    into a first-fit greedy matcher, so the tie-break -- and therefore the
    score -- varied across otherwise-identical process runs. The matcher now
    sorts both sides before matching, so the result must be identical no
    matter what PYTHONHASHSEED the interpreter started with."""
    script = (
        "from cochrane_bench.eval.metrics import _study_identification_f1\n"
        "print(_study_identification_f1(['foo baz', 'foo bar qux'], ['foo', 'foo bar'])['f1'])\n"
    )
    results = set()
    for seed in ("0", "1", "2", "3"):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        )
        results.add(proc.stdout.strip())
    assert results == {"1.0"}, f"scores varied across PYTHONHASHSEED runs: {results}"


def test_score_task3_row_matching_is_pred_order_independent():
    """The row-matching analogue of the two tests above: gold rows
    study_id="foo"/methods="A" and study_id="foo bar"/methods="B" against
    pred rows [("foo baz","A"), ("foo bar qux","B")] must score a perfect
    1.0 extraction mean regardless of what order pred.rows arrives in -- Task
    3 rows are semantically a set, not a sequence, so permuting them must
    never change the score. Before the fix, _match_gold_rows_to_pred_rows
    consumed the first candidate via `next(...)` over pred_pool in LIST
    order, so this exact shape scored 1.0 on one order and 0.0 reversed."""
    gold_rows = [
        CharacteristicsRow(study_id="foo", methods="A"),
        CharacteristicsRow(study_id="foo bar", methods="B"),
    ]
    gold = Task3Gold(pmcid="P", tier="cc-by", rows=gold_rows)
    base_pred_rows = [
        CharacteristicsRow(study_id="foo baz", methods="A"),
        CharacteristicsRow(study_id="foo bar qux", methods="B"),
    ]
    for perm in itertools.permutations(base_pred_rows):
        pred = Task3Gold(pmcid="P", tier="cc-by", rows=list(perm))
        res = metrics.score_task3(pred, gold)
        assert res["extraction_rouge_l_mean"] == 1.0, f"order {[p.study_id for p in perm]} -> {res}"


def test_score_task3_resolved_ref_list_identity_gets_fuzzy_treatment():
    """Distinct from test_score_task3_cell_match_via_ref_list_identity above:
    there, the gold row's resolved ref-list identity matched the pred row's
    study_id EXACTLY ("Anh 2011" == "Anh 2011"). Here it only RECONCILES by
    word-boundary prefix ("Anh 2011" is a prefix of "Anh 2011 NCT01") -- the
    combination that, before this fix, had no matching stage at all: the old
    code's ref-list-identity stage was exact-only, and the keys_reconcile
    stage only ever compared the row's OWN label (study_key("RV1 Anh
    2011-PHL")), never its resolved identity. Both cells carry byte-identical
    methods text, so a correct matcher must score this 1.0."""
    gold_row = CharacteristicsRow(
        study_id="RV1 Anh 2011-PHL", ref_id="r1", methods="RCT in Philippines"
    )
    gold = Task3Gold(
        pmcid="P",
        tier="cc-by",
        rows=[gold_row],
        ref_id_to_study_id={"r1": "Anh 2011 NCT01"},
    )
    pred_row = CharacteristicsRow(study_id="Anh 2011", methods="RCT in Philippines")
    pred = Task3Gold(pmcid="P", tier="cc-by", rows=[pred_row])
    res = metrics.score_task3(pred, gold)
    assert res["extraction_rouge_l_mean"] == 1.0


def test_score_task3_row_matching_does_not_consume_python_stack():
    """Pins the fix for _max_cardinality_tiered_match's augmenting-path
    search: the previous Python-RECURSIVE Kuhn's-algorithm step recursed
    once per vertex along the alternating path, so a large or densely-
    connected input could exceed the interpreter's default recursion limit
    (``sys.getrecursionlimit() == 1000``). Measured directly against that
    recursive implementation in this worktree on a complete bipartite graph
    (every gold row's study_id exact-matching every pred row's study_id, so
    every one of the N*N possible edges is admitted at cost 0 -- the worst
    case for augmenting-path search depth): N=900 still completed (~3.1s),
    but N=1200 raised RecursionError. The real corpus's largest review is
    PMC10687884 with 758 Characteristics rows -- already within 25% of that
    recursive ceiling -- and the pred side is model-generated, so its row
    count is not bounded by the corpus at all.

    A test built directly on that N=1200 case only proves survival under
    *this* interpreter's default recursion limit -- a build or runner with a
    different default moves the threshold and the test stops pinning what it
    claims to pin -- and it is too slow (~16.5s) to carry in the default
    suite. So instead of growing the input past whatever limit happens to be
    ambient, this test pins the underlying property directly: the
    augmenting-path search must not consume Python stack proportional to
    input size. It lowers ``sys.setrecursionlimit()`` to just above the
    stack depth already in use -- nowhere near enough for a per-vertex-
    recursive search at N=300 (which would need ~300 frames) but ample for
    the handful of ordinary nested calls the iterative version makes -- and
    checks the matcher still returns a full bijective matching. Lowering the
    limit rather than growing the input keeps the assertion independent of
    the ambient recursion limit and keeps the test fast enough for the
    default suite.

    300 gold rows and 300 pred rows all share ``study_id="a"`` (forcing the
    complete-bipartite worst case: all 90,000 possible edges admitted at
    cost 0) but carry distinct ``methods`` text so the rows are not
    otherwise interchangeable for the canonical sort that precedes
    matching."""
    n = 300
    gold_rows = [CharacteristicsRow(study_id="a", methods=f"methods text {i}") for i in range(n)]
    pred_rows = [CharacteristicsRow(study_id="a", methods=f"methods text {i}") for i in range(n)]
    gold = Task3Gold(pmcid="P", tier="cc-by", rows=gold_rows)
    pred = Task3Gold(pmcid="P", tier="cc-by", rows=pred_rows)

    # Measure the stack depth already in use so the lowered limit sits just
    # above it -- a hardcoded constant could land below the runner's current
    # depth and fail the very next call with an unrelated RecursionError.
    depth = 0
    frame = sys._getframe()
    while frame is not None:
        depth += 1
        frame = frame.f_back

    original_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(depth + 60)
        row_matches = metrics._match_gold_rows_to_pred_rows(gold, pred)
    finally:
        sys.setrecursionlimit(original_limit)

    assert len(row_matches) == n, f"expected a full {n}-row matching, got {len(row_matches)}"
    matched_pred_rows = list(row_matches.values())
    assert len({id(r) for r in matched_pred_rows}) == n, "matching must be one-to-one (a bijection)"


def test_aggregate():
    scores = [
        {"included": {"f1": 1.0}},
        {"included": {"f1": 0.0}},
    ]
    agg = metrics.aggregate(scores, ["included.f1"])
    assert agg["included.f1"] == 0.5


# ---------------------------------------------------------------------------
# _classification_metrics
# ---------------------------------------------------------------------------
def test_classification_metrics_perfect():
    gold = {"1": "included", "2": "excluded"}
    res = metrics._classification_metrics(dict(gold), gold)
    assert res["accuracy"] == 1.0
    assert res["included"]["f1"] == 1.0
    assert res["excluded"]["f1"] == 1.0


def test_classification_metrics_missing_pred_key_penalized():
    """A key missing from pred_by_key (abstention) is incorrect for accuracy,
    and drags down recall for whichever class it belonged to in gold."""
    gold = {"1": "included", "2": "excluded"}
    pred = {"1": "included"}  # "2" abstained
    res = metrics._classification_metrics(pred, gold)
    assert res["accuracy"] == 0.5
    assert res["excluded"]["recall"] == 0.0
    assert res["included"]["recall"] == 1.0


def test_classification_metrics_invalid_label_raises():
    with pytest.raises(ValueError):
        metrics._classification_metrics(
            {"1": "maybe"}, {"1": "included"}
        )
    with pytest.raises(ValueError):
        metrics._classification_metrics(
            {"1": "included"}, {"1": "unsure"}
        )


def test_classification_metrics_empty_gold_is_vacuous():
    res = metrics._classification_metrics({}, {})
    assert res["accuracy"] == 1.0


# ---------------------------------------------------------------------------
# score_task2_fulltext
# ---------------------------------------------------------------------------
def test_score_task2_fulltext_perfect_self_score():
    gold = ScreeningDataset(
        pmcid="P",
        tier="cc-by",
        records=[
            ScreeningRecord(pmid="1", label="included"),
            ScreeningRecord(pmid="2", label="excluded", exclusion_reason="wrong population"),
        ],
    )
    res = metrics.score_task2_fulltext(gold, gold)
    assert res["classification"]["accuracy"] == 1.0
    assert res["exclusion_reason_scores"] == [1.0]


def test_score_task2_fulltext_misclassified_excluded_gates_reason_score():
    """A pred that mislabels a gold-excluded-with-reason candidate as
    "included" gets 0.0 for that candidate's reason score, even if its
    (irrelevant, since label=="included") exclusion_reason text would
    otherwise look like a near-perfect ROUGE-L match against gold."""
    gold = ScreeningDataset(
        pmcid="P",
        tier="cc-by",
        records=[
            ScreeningRecord(pmid="1", label="excluded", exclusion_reason="wrong population"),
        ],
    )
    pred = ScreeningDataset(
        pmcid="P",
        tier="cc-by",
        records=[
            ScreeningRecord(pmid="1", label="included", exclusion_reason="wrong population"),
        ],
    )
    res = metrics.score_task2_fulltext(pred, gold)
    assert res["exclusion_reason_scores"] == [0.0]


def test_score_task2_fulltext_blank_pred_reason_scores_zero():
    gold = ScreeningDataset(
        pmcid="P",
        tier="cc-by",
        records=[
            ScreeningRecord(pmid="1", label="excluded", exclusion_reason="wrong population"),
        ],
    )
    pred = ScreeningDataset(
        pmcid="P",
        tier="cc-by",
        records=[
            ScreeningRecord(pmid="1", label="excluded", exclusion_reason=""),
        ],
    )
    res = metrics.score_task2_fulltext(pred, gold)
    assert res["exclusion_reason_scores"] == [0.0]


def test_score_task2_fulltext_no_scorable_reason_candidates():
    gold = ScreeningDataset(
        pmcid="P",
        tier="cc-by",
        records=[
            ScreeningRecord(pmid="1", label="included"),
            ScreeningRecord(pmid="2", label="excluded", exclusion_reason=""),
        ],
    )
    res = metrics.score_task2_fulltext(gold, gold)
    assert res["exclusion_reason_scores"] == []


# ---------------------------------------------------------------------------
# aggregate_reason_scores
# ---------------------------------------------------------------------------
def test_aggregate_reason_scores_excludes_reviews_with_no_scorable_candidates():
    scores = [
        {"exclusion_reason_scores": [1.0, 0.0]},  # mean 0.5, n=2
        {"exclusion_reason_scores": []},  # no scorable candidates: not counted
        {"exclusion_reason_scores": [1.0]},  # mean 1.0, n=1
    ]
    agg = metrics.aggregate_reason_scores(scores)
    assert agg["exclusion_reason_n_reviews"] == 2
    # macro mean = mean(0.5, 1.0) = 0.75
    assert agg["exclusion_reason_macro_mean"] == 0.75


def test_aggregate_reason_scores_macro_differs_from_micro_with_uneven_counts():
    scores = [
        {"exclusion_reason_scores": [1.0, 1.0, 1.0, 0.0]},  # mean 0.75, n=4
        {"exclusion_reason_scores": [0.0]},  # mean 0.0, n=1
    ]
    agg = metrics.aggregate_reason_scores(scores)
    # macro: mean(0.75, 0.0) = 0.375
    assert agg["exclusion_reason_macro_mean"] == 0.375
    # micro: mean(1,1,1,0,0) = 0.6
    assert agg["exclusion_reason_micro_mean"] == 0.6
    assert agg["exclusion_reason_macro_mean"] != agg["exclusion_reason_micro_mean"]
    assert agg["exclusion_reason_n_candidates"] == 5
    assert agg["exclusion_reason_n_reviews"] == 2


def test_aggregate_reason_scores_all_empty():
    agg = metrics.aggregate_reason_scores(
        [{"exclusion_reason_scores": []}, {"exclusion_reason_scores": []}]
    )
    assert agg["exclusion_reason_macro_mean"] is None
    assert agg["exclusion_reason_micro_mean"] is None
    assert agg["exclusion_reason_n_reviews"] == 0
    assert agg["exclusion_reason_n_candidates"] == 0


def test_task1_design_criteria_are_separate_and_gold_conditioned():
    fields = ("index_tests", "target_conditions", "reference_standards",
              "phenomena_of_interest", "settings")
    gold = Task1Gold(pmcid="PMC1", tier="cc-by", search_strategies=[],
                     eligibility=EligibilityCriteria(types_of_studies="RCTs"))
    pred = gold.model_copy(deep=True)
    before = metrics.score_task1(pred, gold)
    assert before["design_criteria_rouge_l"] == {}
    assert before["design_criteria_mean"] is None
    for field in fields:
        setattr(gold.eligibility, field, "Gold prose")
        setattr(pred.eligibility, field, "Gold prose")
    pred.eligibility.settings = ""
    gold.eligibility.other_criteria = "Unscored prose"
    after = metrics.score_task1(pred, gold)
    assert after["design_criteria_rouge_l"] == {
        field: (0.0 if field == "settings" else 1.0) for field in fields
    }
    assert after["design_criteria_mean"] == pytest.approx(0.8)
    for key in before.keys() - {"design_criteria_rouge_l", "design_criteria_mean"}:
        assert after[key] == before[key]
    gold.eligibility.settings = ""
    pred.eligibility.settings = "Prediction only"
    assert "settings" not in metrics.score_task1(pred, gold)["design_criteria_rouge_l"]
    assert metrics.aggregate([before, after], ["design_criteria_mean"]) == {
        "design_criteria_mean": pytest.approx(0.8)
    }
