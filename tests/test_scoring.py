import json

import pytest

from cochrane_bench.corpus.manifest import write_jsonl
from cochrane_bench.eval.scoring import score_file, score_tier
from cochrane_bench.schemas import (
    EligibilityCriteria,
    ScreeningDataset,
    ScreeningRecord,
    Task1Gold,
    Task2Gold,
    Task3Gold,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES


def test_score_file_task2(tmp_path):
    """A gold review with no matching prediction at all (PMC2) is still
    scored -- as a synthesized empty prediction -- rather than silently
    dropped from the aggregate. This is the closed-population fix: abstaining
    on a hard review must be penalized, not ignored."""
    gold = [
        Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1", "2"], excluded_pmids=["3"]),
        Task2Gold(pmcid="PMC2", tier="cc-by", included_pmids=["4"]),
    ]
    pred = [
        Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1", "2"], excluded_pmids=["3"]),
        # PMC2 missing from predictions
    ]
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    write_jsonl(gold_path, gold)
    write_jsonl(pred_path, pred)

    result = score_file("task2", pred_path, gold_path)
    assert result["n_gold"] == 2
    assert result["n_pred"] == 1
    assert result["n_matched"] == 1
    assert result["n_evaluated"] == 2
    assert result["missing_predictions"] == ["PMC2"]
    assert result["unexpected_predictions"] == []
    # PMC1 scores 1.0 exact match; PMC2 gets a synthesized empty prediction
    # against gold included_pmids=["4"] -> prf(set(), {"4"}) == 0.0. Macro
    # mean of 1.0 and 0.0 is 0.5.
    assert result["aggregate"]["included.f1"] == 0.5
    # PMC1 scores 1.0; PMC2's gold has no excluded_pmids at all, so its
    # synthesized empty prediction hits prf(set(), set())'s vacuous
    # both-empty-is-1.0 case. Macro mean of 1.0 and 1.0 is 1.0.
    assert result["aggregate"]["excluded.f1"] == 1.0

    assert len(result["per_review"]) == 2
    by_pmcid = {r["pmcid"]: r for r in result["per_review"]}
    assert by_pmcid["PMC1"]["synthesized"] is False
    assert by_pmcid["PMC2"]["synthesized"] is True


def test_score_tier_all_tasks(tmp_path):
    """score_tier rolls up all three tasks and writes reports/{tier}/scores.json.
    Scoring gold against itself must yield perfect agreement; a task with no
    prediction file is recorded as skipped, not failed."""
    gold_dir = tmp_path / "gold"
    pred_dir = tmp_path / "pred"
    gold_dir.mkdir()
    pred_dir.mkdir()

    t1 = [
        Task1Gold(
            pmcid="PMC1",
            tier="cc-by",
            eligibility=EligibilityCriteria(),
            search_strategies=[],
        )
    ]
    t2 = [Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1"], excluded_pmids=["3"])]
    # task3 gold written but NO task3 prediction -> should be skipped.
    t3 = [Task3Gold(pmcid="PMC1", tier="cc-by")]
    write_jsonl(gold_dir / GOLD_FILES["task1"], t1)
    write_jsonl(gold_dir / GOLD_FILES["task2"], t2)
    write_jsonl(gold_dir / GOLD_FILES["task3"], t3)
    write_jsonl(pred_dir / GOLD_FILES["task1"], t1)  # gold-as-pred
    write_jsonl(pred_dir / GOLD_FILES["task2"], t2)
    # task2_fulltext has neither gold nor pred in this fixture (it reuses
    # task2's enrichment file, which this test doesn't produce) -> also
    # skipped, same as task3.

    out_path = tmp_path / "scores.json"
    report = score_tier("cc-by", pred_dir, gold_dir=gold_dir, out_path=out_path)

    assert set(report["tasks"]) == {"task1", "task2"}
    assert report["skipped_tasks"] == ["task3", "task2_fulltext"]
    assert report["tasks"]["task2"]["aggregate"]["included.f1"] == 1.0
    assert report["tasks"]["task1"]["aggregate"]["objectives_rouge_l"] == 1.0
    # per_review is dropped from the tier roll-up to keep it compact.
    assert "per_review" not in report["tasks"]["task2"]
    # written to disk and round-trips.
    assert out_path.exists()
    assert json.loads(out_path.read_text(encoding="utf-8"))["tier"] == "cc-by"


def test_score_file_task1_missing_prediction_objectives(tmp_path):
    gold = Task1Gold(
        pmcid="PMC1", tier="cc-by", objectives="Assess treatment benefits",
        eligibility=EligibilityCriteria(), search_strategies=[],
    )
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    write_jsonl(gold_path, [gold])
    write_jsonl(pred_path, [])
    result = score_file("task1", pred_path, gold_path)
    assert result["aggregate"]["objectives_rouge_l"] == 0.0


def test_score_file_duplicate_pmcid_in_gold_raises(tmp_path):
    gold = [
        Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1"]),
        Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["2"]),
    ]
    pred = [Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1"])]
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    write_jsonl(gold_path, gold)
    write_jsonl(pred_path, pred)

    with pytest.raises(ValueError):
        score_file("task2", pred_path, gold_path)


def test_score_file_duplicate_pmcid_in_pred_raises(tmp_path):
    gold = [Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1"])]
    pred = [
        Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1"]),
        Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["2"]),
    ]
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    write_jsonl(gold_path, gold)
    write_jsonl(pred_path, pred)

    with pytest.raises(ValueError):
        score_file("task2", pred_path, gold_path)


def test_score_file_nonexistent_gold_path_raises(tmp_path):
    pred = [Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1"])]
    pred_path = tmp_path / "pred.jsonl"
    write_jsonl(pred_path, pred)

    with pytest.raises(FileNotFoundError):
        score_file("task2", pred_path, tmp_path / "does_not_exist.jsonl")


def test_score_file_nonexistent_pred_path_raises(tmp_path):
    gold = [Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1"])]
    gold_path = tmp_path / "gold.jsonl"
    write_jsonl(gold_path, gold)

    with pytest.raises(FileNotFoundError):
        score_file("task2", tmp_path / "does_not_exist.jsonl", gold_path)


def test_score_file_unexpected_prediction_is_diagnostic_only(tmp_path):
    """A pred file with a pmcid absent from gold must not raise (no KeyError);
    it is surfaced in unexpected_predictions but never scored/penalized."""
    gold = [Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1"])]
    pred = [
        Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["1"]),
        Task2Gold(pmcid="PMC_EXTRA", tier="cc-by", included_pmids=["9"]),
    ]
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    write_jsonl(gold_path, gold)
    write_jsonl(pred_path, pred)

    result = score_file("task2", pred_path, gold_path)
    assert result["unexpected_predictions"] == ["PMC_EXTRA"]
    assert result["n_evaluated"] == 1
    assert result["aggregate"]["included.f1"] == 1.0


def test_score_file_task2_fulltext_end_to_end(tmp_path):
    gold = [
        ScreeningDataset(
            pmcid="PMC1",
            tier="cc-by",
            records=[
                ScreeningRecord(pmid="1", label="included"),
                ScreeningRecord(
                    pmid="2", label="excluded", exclusion_reason="wrong population"
                ),
                ScreeningRecord(pmid="3", label="excluded", exclusion_reason=""),
            ],
        )
    ]
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    write_jsonl(gold_path, gold)
    write_jsonl(pred_path, gold)  # gold-as-pred: self-score

    result = score_file("task2_fulltext", pred_path, gold_path)
    assert result["aggregate"]["classification.accuracy"] == 1.0
    assert result["aggregate"]["exclusion_reason_macro_mean"] == 1.0


@pytest.mark.parametrize("mapping,expected", [
    ({"1": ["study"], "2": ["study"]}, (1, 1)),
    ({"1": ["study", "other"], "2": ["study"]}, (2, 2)),
    ({"1": [], "2": ["study"]}, (2, 1)),
    ({"2": ["1"]}, (2, 1)),
])
def test_task2_study_level_records(tmp_path, mapping, expected):
    from cochrane_bench.eval.metrics import score_task2_study_level

    gold = ScreeningDataset(pmcid="PMC1", tier="cc-by", records=[
        ScreeningRecord(pmid="1", label="included"),
        ScreeningRecord(pmid="2", label="included"),
        ScreeningRecord(pmid="3", label="excluded"),
    ])
    pred = gold.model_copy(update={"records": [gold.records[0],
        ScreeningRecord(pmid="3", label="included")]})
    mapping = {**mapping, "3": ["excluded-only"]}
    assert score_task2_study_level(pred, gold, mapping) == {
        "n_included_studies": expected[0], "n_found": expected[1],
        "included_study_recall": expected[1] / expected[0],
    }


def test_score_file_study_level_preserves_scores(tmp_path, caplog):
    gold = [ScreeningDataset(pmcid="PMC1", tier="cc-by", records=[
        ScreeningRecord(pmid="1", label="included"),
        ScreeningRecord(pmid="2", label="included"),
        ScreeningRecord(pmid="3", label="included"),
        ScreeningRecord(pmid="4", label="excluded", exclusion_reason="wrong population"),
    ]), ScreeningDataset(pmcid="PMC2", tier="cc-by", records=[
        ScreeningRecord(pmid="5", label="included"),
    ]), ScreeningDataset(pmcid="PMC3", tier="cc-by", records=[
        ScreeningRecord(pmid="6", label="excluded"),
    ])]
    pred = [gold[0].model_copy(update={"records": [gold[0].records[0], gold[0].records[3]]}), gold[2]]
    gold_path, pred_path = tmp_path / "gold.jsonl", tmp_path / "pred.jsonl"
    write_jsonl(gold_path, gold)
    write_jsonl(pred_path, pred)
    before = score_file("task2_fulltext", pred_path, gold_path)
    keys = {"study_level.included_study_recall", "study_level_included_recall_micro",
            "study_level_n_included_studies", "study_level_n_found"}
    assert all(before["aggregate"][key] is None for key in keys)
    assert "missing sibling gold file" in caplog.text
    caplog.clear()
    write_jsonl(tmp_path / GOLD_FILES["task2"], [
        Task2Gold(pmcid="PMC1", tier="cc-by", pmid_to_study_id={"1": ["A"], "2": ["A"], "3": ["B"]}),
        Task2Gold(pmcid="PMC3", tier="cc-by"),
    ])
    after = score_file("task2_fulltext", pred_path, gold_path)
    for key, value in before.items():
        if key not in ("aggregate", "per_review"):
            assert after[key] == value
    assert {k: v for k, v in before["aggregate"].items() if k not in keys} == {
        k: v for k, v in after["aggregate"].items() if k not in keys}
    for old, new in zip(before["per_review"], after["per_review"]):
        assert old == {**new, "scores": {k: v for k, v in new["scores"].items() if k != "study_level"}}
    assert after["aggregate"]["study_level.included_study_recall"] == 0.25
    assert after["aggregate"]["study_level_included_recall_micro"] == 1 / 3
    assert after["aggregate"]["study_level_n_included_studies"] == 3
    assert after["aggregate"]["study_level_n_found"] == 1
    assert after["per_review"][1]["synthesized"]
    assert after["per_review"][1]["scores"]["study_level"]["n_found"] == 0
    assert after["per_review"][2]["scores"]["study_level"]["included_study_recall"] is None
    assert "mapping missing for PMC2" in caplog.text


def test_score_file_study_level_empty_universe(tmp_path):
    gold_path, pred_path = tmp_path / "gold.jsonl", tmp_path / "pred.jsonl"
    rows = [ScreeningDataset(pmcid="PMC1", tier="cc-by")]
    write_jsonl(gold_path, rows)
    write_jsonl(pred_path, rows)
    write_jsonl(tmp_path / GOLD_FILES["task2"], [Task2Gold(pmcid="PMC1", tier="cc-by")])
    result = score_file("task2_fulltext", pred_path, gold_path)
    assert result["aggregate"]["study_level_included_recall_micro"] is None
    assert result["aggregate"]["study_level_n_included_studies"] == 0
    assert result["aggregate"]["study_level_n_found"] == 0
    assert result["per_review"][0]["scores"]["study_level"]["included_study_recall"] is None


def test_task1_aggregate_excludes_reviews_without_design_criteria(tmp_path):
    rows = [
        Task1Gold(pmcid="PMC1", tier="cc-by", search_strategies=[],
                  eligibility=EligibilityCriteria(index_tests="Antigen test")),
        Task1Gold(pmcid="PMC2", tier="cc-by", search_strategies=[], eligibility=EligibilityCriteria()),
    ]
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, rows)
    result = score_file("task1", path, path)
    assert result["aggregate"]["design_criteria_mean"] == 1.0
