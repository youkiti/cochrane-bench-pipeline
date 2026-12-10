"""Unit tests for eval/screening_qc.py's build_screening_qc (pure) and
run_screening_qc (I/O wrapper)."""

from __future__ import annotations

import json

from cochrane_bench.baseline.review_batch import Task2ReviewDecision
from cochrane_bench.corpus.manifest import write_jsonl
from cochrane_bench.eval.screening_qc import build_screening_qc, run_screening_qc
from cochrane_bench.paths import baseline_dir, predictions_path, tier_paths
from cochrane_bench.schemas import ScreeningDataset, ScreeningRecord
from cochrane_bench.tasks.build_gold import GOLD_FILES

TIER = "cc-by"

# Distinctive tokens that must never leak into build_screening_qc's summary
# dict (title/abstract/model-reason text belongs only in the worklist, which
# is written to data/, never reports/ -- see the module docstring).
_TITLE_MARKER = "TITLE-LEAK-MARKER-xyz"
_REASON_A_MARKER = "REASON-A-LEAK-MARKER-xyz"
_REASON_B_MARKER = "REASON-B-LEAK-MARKER-xyz"


def _record(pmid, label, title="t", abstract="a", exclusion_reason=""):
    return ScreeningRecord(
        pmid=pmid, title=title, abstract=abstract, label=label, exclusion_reason=exclusion_reason
    )


def _dataset(pmcid, records, cochrane_id="CD000001"):
    return ScreeningDataset(pmcid=pmcid, tier=TIER, cochrane_id=cochrane_id, records=records)


# ---------------------------------------------------------------------------
# Cohen's kappa -- hand-calculable cases
# ---------------------------------------------------------------------------
def test_cohen_kappa_is_one_for_perfect_balanced_agreement():
    # 10 records: both systems agree on all 10 (5 included, 5 excluded) --
    # po = 1.0; marginal split 5/5 for both raters gives pe = 0.5;
    # kappa = (1 - 0.5) / (1 - 0.5) = 1.0.
    records = [_record(str(i), "included" if i < 5 else "excluded") for i in range(10)]
    gold = [_dataset("PMC1", records)]
    a_records = [_record(str(i), "included" if i < 5 else "excluded") for i in range(10)]
    b_records = [_record(str(i), "included" if i < 5 else "excluded") for i in range(10)]
    pred_a = [_dataset("PMC1", a_records)]
    pred_b = [_dataset("PMC1", b_records)]

    summary, worklist = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    assert summary["model_agreement"] == 1.0
    assert summary["cohen_kappa"] == 1.0
    assert worklist == []


def test_cohen_kappa_is_none_when_expected_agreement_is_one():
    # Both systems label EVERY record "included" -- po = 1.0 but pe = 1.0
    # (both raters used only one label), so kappa's denominator is zero and
    # the statistic is undefined, not 1.0.
    records = [_record(str(i), "included") for i in range(6)]
    gold = [_dataset("PMC1", records)]
    a_records = [_record(str(i), "included") for i in range(6)]
    b_records = [_record(str(i), "included") for i in range(6)]
    pred_a = [_dataset("PMC1", a_records)]
    pred_b = [_dataset("PMC1", b_records)]

    summary, _ = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    assert summary["model_agreement"] == 1.0
    assert summary["cohen_kappa"] is None


def test_cohen_kappa_is_none_with_no_jointly_judged_records():
    gold = [_dataset("PMC1", [_record("1", "included")])]
    pred_a = [_dataset("PMC1", [])]
    pred_b = [_dataset("PMC1", [])]
    summary, _ = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    assert summary["model_agreement"] is None
    assert summary["cohen_kappa"] is None


# ---------------------------------------------------------------------------
# Worklist membership
# ---------------------------------------------------------------------------
def test_worklist_only_contains_records_where_both_models_agree_and_disagree_with_gold():
    records = [
        _record("r1", "included"),  # gold included
        _record("r2", "included"),  # gold included
        _record("r3", "included"),  # gold included
        _record("r4", "excluded"),  # gold excluded
    ]
    gold = [_dataset("PMC1", records)]
    a_records = [
        _record("r1", "excluded"),  # both agree (excluded), disagree with gold -> WORKLIST
        _record("r2", "included"),  # both agree with gold -> not worklist
        _record("r3", "excluded"),  # a != b -> not worklist (disagreement between models)
        _record("r4", "included"),  # a != b -> not worklist
    ]
    b_records = [
        _record("r1", "excluded"),
        _record("r2", "included"),
        _record("r3", "included"),
        _record("r4", "excluded"),
    ]
    pred_a = [_dataset("PMC1", a_records)]
    pred_b = [_dataset("PMC1", b_records)]

    summary, worklist = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    assert [row.pmid for row in worklist] == ["r1"]
    assert summary["both_disagree_with_gold"] == 1
    assert summary["both_disagree_with_gold_by_gold_label"] == {"included": 1}


def test_worklist_row_carries_both_models_reasons_and_gold_reason():
    records = [_record("r1", "excluded", exclusion_reason="cochrane's own reason")]
    gold = [_dataset("PMC1", records)]
    pred_a = [_dataset("PMC1", [_record("r1", "included", exclusion_reason="")])]
    pred_b = [_dataset("PMC1", [_record("r1", "included", exclusion_reason="")])]

    _, worklist = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    assert len(worklist) == 1
    row = worklist[0]
    assert row.gold_label == "excluded"
    assert row.model_label == "included"
    assert row.gold_exclusion_reason == "cochrane's own reason"
    # Both models said "included" -> their own exclusion_reason is "" by
    # construction (only meaningful for an excluded label).
    assert row.reason_a == ""
    assert row.reason_b == ""


# ---------------------------------------------------------------------------
# Missing judgments (unjudged) excluded from accuracy denominators
# ---------------------------------------------------------------------------
def test_missing_predictions_counted_unjudged_and_excluded_from_accuracy():
    records = [_record("r1", "included"), _record("r2", "excluded"), _record("r3", "included")]
    gold = [_dataset("PMC1", records)]
    # System A judged only r1/r2; system B judged only r3.
    pred_a = [_dataset("PMC1", [_record("r1", "included"), _record("r2", "excluded")])]
    pred_b = [_dataset("PMC1", [_record("r3", "included")])]

    summary, worklist = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    assert summary["judged_a"] == 2
    assert summary["unjudged_a"] == 1
    assert summary["judged_b"] == 1
    assert summary["unjudged_b"] == 2
    assert summary["accuracy_a"] == 1.0  # both of A's judged records were correct
    assert summary["accuracy_b"] == 1.0
    # No record was judged by BOTH systems -> nothing jointly judged.
    assert summary["model_agreement"] is None
    assert worklist == []


def test_entire_missing_prediction_row_counts_all_its_records_unjudged():
    records = [_record("r1", "included"), _record("r2", "excluded")]
    gold = [_dataset("PMC1", records)]
    pred_a = []  # system A never produced a row for this review at all
    pred_b = [_dataset("PMC1", records)]

    summary, _ = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    assert summary["unjudged_a"] == 2
    assert summary["judged_a"] == 0
    assert summary["accuracy_a"] is None


# ---------------------------------------------------------------------------
# No title/abstract/model-reason leakage into the summary dict
# ---------------------------------------------------------------------------
def test_summary_never_contains_title_or_model_reason_text():
    records = [_record("r1", "excluded", title=_TITLE_MARKER, exclusion_reason="gold's own text")]
    gold = [_dataset("PMC1", records)]
    pred_a = [
        _dataset(
            "PMC1",
            [_record("r1", "included", title=_TITLE_MARKER, exclusion_reason=_REASON_A_MARKER)],
        )
    ]
    pred_b = [
        _dataset(
            "PMC1",
            [_record("r1", "included", title=_TITLE_MARKER, exclusion_reason=_REASON_B_MARKER)],
        )
    ]

    summary, worklist = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    dumped = json.dumps(summary)
    assert _TITLE_MARKER not in dumped
    assert _REASON_A_MARKER not in dumped
    assert _REASON_B_MARKER not in dumped
    # The worklist (not the summary) is where those fields are allowed.
    assert worklist and worklist[0].title == _TITLE_MARKER


def test_both_disagree_by_exclusion_reason_keys_on_golds_own_reason_text():
    records = [
        _record("r1", "excluded", exclusion_reason="Not an RCT"),
        _record("r2", "excluded", exclusion_reason="Not an RCT"),
        _record("r3", "excluded", exclusion_reason="Wrong population"),
    ]
    gold = [_dataset("PMC1", records)]
    pred_a = [_dataset("PMC1", [_record(r.pmid, "included") for r in records])]
    pred_b = [_dataset("PMC1", [_record(r.pmid, "included") for r in records])]

    summary, _ = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    assert summary["both_disagree_by_exclusion_reason"] == {
        "Not an RCT": {"both_disagree": 2, "n_gold_excluded": 2},
        "Wrong population": {"both_disagree": 1, "n_gold_excluded": 1},
    }


def test_both_disagree_by_exclusion_reason_denominator_counts_records_outside_worklist():
    # "Not an RCT" is carried by 3 gold-excluded records tier-wide (across
    # two reviews), but only 1 of them ends up in the worklist (both models
    # agreeing with each other and disagreeing with gold) -- n_gold_excluded
    # must still be 3, not 1 (the worklist-only count), and must include
    # records the worklist condition never touches (e.g. one system correct,
    # or a record neither system even judged).
    r1 = _record("r1", "excluded", exclusion_reason="Not an RCT")  # -> worklist
    r2 = _record("r2", "excluded", exclusion_reason="Not an RCT")  # a correct -> not worklist
    r3 = _record("r3", "excluded", exclusion_reason="Not an RCT")  # unjudged by both
    gold = [_dataset("PMC1", [r1, r2]), _dataset("PMC2", [r3])]

    pred_a = [
        _dataset("PMC1", [_record("r1", "included"), _record("r2", "excluded")]),
        _dataset("PMC2", []),
    ]
    pred_b = [
        _dataset("PMC1", [_record("r1", "included"), _record("r2", "excluded")]),
        _dataset("PMC2", []),
    ]

    summary, worklist = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    assert [row.pmid for row in worklist] == ["r1"]
    assert summary["both_disagree_by_exclusion_reason"] == {
        "Not an RCT": {"both_disagree": 1, "n_gold_excluded": 3},
    }


# ---------------------------------------------------------------------------
# ambiguous_label_pmids passthrough
# ---------------------------------------------------------------------------
def test_gold_ambiguous_label_pmids_summarized():
    gold = [
        ScreeningDataset(
            pmcid="PMC1",
            tier=TIER,
            records=[_record("r1", "included")],
            ambiguous_label_pmids=["999", "998"],
        ),
        ScreeningDataset(pmcid="PMC2", tier=TIER, records=[_record("r2", "included")]),
    ]
    pred_a = [_dataset("PMC1", [_record("r1", "included")]), _dataset("PMC2", [_record("r2", "included")])]
    pred_b = [_dataset("PMC1", [_record("r1", "included")]), _dataset("PMC2", [_record("r2", "included")])]

    summary, _ = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    assert summary["gold_ambiguous_label_pmids"] == {"total": 2, "pmcids": ["PMC1"]}


# ---------------------------------------------------------------------------
# reasons_a / reasons_b -- worklist reason_a/reason_b for an INCLUDED
# decision (the case exclusion_reason alone cannot carry)
# ---------------------------------------------------------------------------
def test_worklist_reason_for_included_decision_comes_from_reasons_map_not_summary():
    # The most important QC case: gold says excluded, both models say
    # included -- exclusion_reason is "" for an included ScreeningRecord by
    # design, so without reasons_a/reasons_b this row's reason_a/reason_b
    # would be empty even though the model explained itself.
    records = [_record("r1", "excluded", exclusion_reason="gold's own reason")]
    gold = [_dataset("PMC1", records)]
    pred_a = [_dataset("PMC1", [_record("r1", "included", exclusion_reason="")])]
    pred_b = [_dataset("PMC1", [_record("r1", "included", exclusion_reason="")])]
    reasons_a = {("PMC1", "r1"): "MARKER_A_INC"}
    reasons_b = {("PMC1", "r1"): "MARKER_B_INC"}

    summary, worklist = build_screening_qc(
        gold, pred_a, pred_b, "A", "B", reasons_a=reasons_a, reasons_b=reasons_b
    )
    assert len(worklist) == 1
    assert worklist[0].reason_a == "MARKER_A_INC"
    assert worklist[0].reason_b == "MARKER_B_INC"
    dumped = json.dumps(summary)
    assert "MARKER_A_INC" not in dumped
    assert "MARKER_B_INC" not in dumped


def test_worklist_reason_falls_back_to_exclusion_reason_when_reasons_map_is_none():
    # gold=included, both models wrongly say excluded -- a worklist row
    # whose model label IS "excluded", so exclusion_reason alone is a valid
    # (if incomplete) source when no reasons_a/reasons_b sidecar is given.
    records = [_record("r1", "included")]
    gold = [_dataset("PMC1", records)]
    pred_a = [_dataset("PMC1", [_record("r1", "excluded", exclusion_reason="a's own text")])]
    pred_b = [_dataset("PMC1", [_record("r1", "excluded", exclusion_reason="b's own text")])]

    _, worklist = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    assert len(worklist) == 1
    assert worklist[0].reason_a == "a's own text"
    assert worklist[0].reason_b == "b's own text"


# ---------------------------------------------------------------------------
# per_review accuracy: divides by the JUDGED subset, not all gold records
# ---------------------------------------------------------------------------
def test_per_review_accuracy_uses_judged_subset_not_all_gold_records():
    records = [
        _record("r1", "included"),
        _record("r2", "excluded"),
        _record("r3", "included"),
        _record("r4", "excluded"),
    ]
    gold = [_dataset("PMC1", records)]
    # System A only judged r1/r2 (both correct); r3/r4 are unjudged by A.
    pred_a = [_dataset("PMC1", [_record("r1", "included"), _record("r2", "excluded")])]
    # System B judged all four, one wrong (r4).
    pred_b = [
        _dataset(
            "PMC1",
            [
                _record("r1", "included"),
                _record("r2", "excluded"),
                _record("r3", "included"),
                _record("r4", "included"),  # wrong: gold says excluded
            ],
        )
    ]

    summary, _ = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    per_review = summary["per_review"]["PMC1"]
    assert per_review["n_records"] == 4
    # A judged 2 of 4, both correct -> 1.0, NOT 2/4 = 0.5.
    assert per_review["accuracy_a"] == 1.0
    # B judged all 4, 3 correct -> 0.75.
    assert per_review["accuracy_b"] == 0.75


def test_per_review_accuracy_is_none_when_system_judged_zero_records_in_review():
    records = [_record("r1", "included")]
    gold = [_dataset("PMC1", records)]
    pred_a = [_dataset("PMC1", [])]
    pred_b = [_dataset("PMC1", [_record("r1", "included")])]

    summary, _ = build_screening_qc(gold, pred_a, pred_b, "A", "B")
    per_review = summary["per_review"]["PMC1"]
    assert per_review["accuracy_a"] is None
    assert per_review["accuracy_b"] == 1.0


# ---------------------------------------------------------------------------
# run_screening_qc I/O placement
# ---------------------------------------------------------------------------
def test_run_screening_qc_writes_summary_to_reports_and_worklist_to_data(tmp_path):
    paths = tier_paths(TIER, tmp_path)
    records = [
        _record("r1", "excluded", title=_TITLE_MARKER, exclusion_reason="gold reason"),
        _record("r2", "included"),
    ]
    gold = [_dataset("PMC1", records)]
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], gold)

    pred_a = [
        _dataset(
            "PMC1",
            [
                _record("r1", "included", title=_TITLE_MARKER, exclusion_reason=""),
                _record("r2", "included"),
            ],
        )
    ]
    pred_b = [
        _dataset(
            "PMC1",
            [
                _record("r1", "included", title=_TITLE_MARKER, exclusion_reason=""),
                _record("r2", "included"),
            ],
        )
    ]
    write_jsonl(predictions_path(TIER, "system-a", "task2_review", tmp_path), pred_a)
    write_jsonl(predictions_path(TIER, "system-b", "task2_review", tmp_path), pred_b)

    summary = run_screening_qc(TIER, "system-a", "system-b", root=tmp_path)

    summary_path = tmp_path / "reports" / TIER / "screening_qc_system-a_vs_system-b.json"
    assert summary_path.exists()
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk == summary
    assert _TITLE_MARKER not in summary_path.read_text(encoding="utf-8")

    worklist_path = (
        tmp_path / "data" / "baseline" / TIER / "qc" / "screening_qc_system-a_vs_system-b_worklist.jsonl"
    )
    assert worklist_path.exists()
    worklist_text = worklist_path.read_text(encoding="utf-8")
    assert _TITLE_MARKER in worklist_text  # allowed here, unlike the summary


def test_run_screening_qc_loads_decisions_sidecar_for_included_reason(tmp_path):
    """End-to-end: run_screening_qc reads each system's own
    data/baseline/{tier}/{system}/task2_review/decisions.jsonl (written by
    baseline/review_batch.py's ingest_task2_review_responses) and threads it
    through so a gold=excluded/both-included worklist row still carries the
    model's reason."""
    paths = tier_paths(TIER, tmp_path)
    gold = [_dataset("PMC1", [_record("r1", "excluded", exclusion_reason="gold reason")])]
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], gold)

    pred_a = [_dataset("PMC1", [_record("r1", "included", exclusion_reason="")])]
    pred_b = [_dataset("PMC1", [_record("r1", "included", exclusion_reason="")])]
    write_jsonl(predictions_path(TIER, "system-a", "task2_review", tmp_path), pred_a)
    write_jsonl(predictions_path(TIER, "system-b", "task2_review", tmp_path), pred_b)

    a_decisions = [Task2ReviewDecision(pmcid="PMC1", pmid="r1", label="included", reason=_REASON_A_MARKER)]
    b_decisions = [Task2ReviewDecision(pmcid="PMC1", pmid="r1", label="included", reason=_REASON_B_MARKER)]
    write_jsonl(
        baseline_dir(TIER, "system-a", "task2_review", tmp_path) / "decisions.jsonl", a_decisions
    )
    write_jsonl(
        baseline_dir(TIER, "system-b", "task2_review", tmp_path) / "decisions.jsonl", b_decisions
    )

    summary = run_screening_qc(TIER, "system-a", "system-b", root=tmp_path)
    assert _REASON_A_MARKER not in json.dumps(summary)
    assert _REASON_B_MARKER not in json.dumps(summary)

    worklist_path = (
        tmp_path / "data" / "baseline" / TIER / "qc" / "screening_qc_system-a_vs_system-b_worklist.jsonl"
    )
    worklist_text = worklist_path.read_text(encoding="utf-8")
    assert _REASON_A_MARKER in worklist_text
    assert _REASON_B_MARKER in worklist_text


def test_run_screening_qc_warns_and_falls_back_when_sidecar_missing(tmp_path, caplog):
    import logging

    paths = tier_paths(TIER, tmp_path)
    gold = [_dataset("PMC1", [_record("r1", "included")])]
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], gold)
    pred_a = [_dataset("PMC1", [_record("r1", "excluded", exclusion_reason="a text")])]
    pred_b = [_dataset("PMC1", [_record("r1", "excluded", exclusion_reason="b text")])]
    write_jsonl(predictions_path(TIER, "system-a", "task2_review", tmp_path), pred_a)
    write_jsonl(predictions_path(TIER, "system-b", "task2_review", tmp_path), pred_b)
    # No decisions.jsonl written for either system.

    with caplog.at_level(logging.WARNING):
        run_screening_qc(TIER, "system-a", "system-b", root=tmp_path)
    assert any("decisions.jsonl" in r.message for r in caplog.records)

    worklist_path = (
        tmp_path / "data" / "baseline" / TIER / "qc" / "screening_qc_system-a_vs_system-b_worklist.jsonl"
    )
    worklist_text = worklist_path.read_text(encoding="utf-8")
    assert "a text" in worklist_text
    assert "b text" in worklist_text
