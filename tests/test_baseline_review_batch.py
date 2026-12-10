"""Unit + orchestration tests for the Task 2 "review batch" baseline
harness (baseline/inputs.py's Task2ReviewInput/build_task2_review_input/
plan_review_chunks, baseline/prompts.py's build_task2_review_prompt, and
baseline/review_batch.py's emit_task2_review_prompts/
ingest_task2_review_responses/parse_task2_review_response).

Fully offline throughout: no LLM/network call anywhere -- same convention
as test_baseline_pipeline.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from cochrane_bench.baseline.inputs import (
    DEFAULT_MAX_CHARS_TASK2_REVIEW,
    Task2ReviewInput,
    Task2ReviewRecord,
    build_task2_review_input,
    plan_review_chunks,
)
from cochrane_bench.baseline.prompts import build_task2_review_prompt
from cochrane_bench.baseline.review_batch import (
    Task2ReviewDecision,
    emit_task2_review_prompts,
    ingest_task2_review_responses,
    parse_task2_review_response,
)
from cochrane_bench.baseline.ingest import Abstention
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.eval.scoring import score_file
from cochrane_bench.paths import baseline_dir, predictions_path, tier_paths
from cochrane_bench.schemas import EligibilityCriteria, ScreeningDataset, ScreeningRecord
from cochrane_bench.tasks.build_gold import GOLD_FILES

TIER = "cc-by"

_ELIGIBILITY = EligibilityCriteria(
    types_of_studies="Randomised controlled trials (RCTs) only.",
    types_of_participants="Adults with postpartum depression.",
)
_OBJECTIVES = "To assess the effects of brexanolone for treating postpartum depression."

# A GOLD-DISTINCTIVE marker that must never leak into an input JSON or a
# prompt string -- see the leakage tests below.
_GOLD_MARKER = "GOLD-LEAK-MARKER-reason-not-an-RCT"


def _make_dataset(n=10, pmcid="PMC12994130", included_frac=0.5):
    """n records, the first `included_frac` labelled included, the rest
    excluded -- mirrors build_screening_dataset's own included-before-
    excluded ordering, which is exactly the ordering the shuffle exists to
    hide (see the presentation-order test below)."""
    n_included = int(n * included_frac)
    records = []
    for i in range(n):
        label = "included" if i < n_included else "excluded"
        records.append(
            ScreeningRecord(
                pmid=str(1000 + i),
                title=f"Title {i}",
                abstract=f"Abstract text for record {i}.",
                label=label,
                exclusion_reason=_GOLD_MARKER if label == "excluded" else "",
            )
        )
    return ScreeningDataset(pmcid=pmcid, tier=TIER, cochrane_id="CD000001", records=records)


def _write_raw_xml(root, review_xml, pmcid="PMC12994130"):
    paths = tier_paths(TIER, root)
    paths["raw"].mkdir(parents=True, exist_ok=True)
    (paths["raw"] / f"{pmcid}.xml").write_text(review_xml, encoding="utf-8")


# ---------------------------------------------------------------------------
# build_task2_review_input / plan_review_chunks
# ---------------------------------------------------------------------------
def test_presentation_order_is_deterministic_across_calls():
    dataset = _make_dataset(20)
    first = build_task2_review_input(_OBJECTIVES, _ELIGIBILITY, dataset)
    second = build_task2_review_input(_OBJECTIVES, _ELIGIBILITY, dataset)
    assert [r.pmid for r in first.records] == [r.pmid for r in second.records]


def test_presentation_order_is_deterministic_across_processes_with_different_hashseed():
    """Guards against a builtin hash()-based shuffle: PYTHONHASHSEED salts
    hash() per process, so if the seed were ever derived from hash(pmcid)
    instead of hashlib.sha256, this test would see two different orders."""
    dataset = _make_dataset(20)
    script = (
        "import json\n"
        "from cochrane_bench.baseline.inputs import build_task2_review_input\n"
        "from cochrane_bench.schemas import EligibilityCriteria, ScreeningDataset, ScreeningRecord\n"
        f"dataset = ScreeningDataset.model_validate_json({dataset.model_dump_json()!r})\n"
        "eligibility = EligibilityCriteria(types_of_studies='RCTs only.')\n"
        "task_input = build_task2_review_input('obj', eligibility, dataset)\n"
        "print(json.dumps([r.pmid for r in task_input.records]))\n"
    )
    env1 = {**os.environ, "PYTHONHASHSEED": "1", "PYTHONPATH": "src", "PYTHONUTF8": "1"}
    env2 = {**os.environ, "PYTHONHASHSEED": "2", "PYTHONPATH": "src", "PYTHONUTF8": "1"}
    out1 = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env1, check=True
    ).stdout.strip()
    out2 = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env2, check=True
    ).stdout.strip()
    assert json.loads(out1) == json.loads(out2)


def test_presentation_order_differs_from_raw_included_then_excluded_order():
    dataset = _make_dataset(20)
    raw_order = [r.pmid for r in dataset.records]
    task_input = build_task2_review_input(_OBJECTIVES, _ELIGIBILITY, dataset)
    shuffled_order = [r.pmid for r in task_input.records]
    assert shuffled_order != raw_order
    # included records must not all still be in the first half.
    included_pmids = {r.pmid for r in dataset.records if r.label == "included"}
    first_half = set(shuffled_order[: len(shuffled_order) // 2])
    assert first_half != included_pmids


def test_build_task2_review_input_never_carries_gold_label_or_reason():
    dataset = _make_dataset(10)
    task_input = build_task2_review_input(_OBJECTIVES, _ELIGIBILITY, dataset)
    dumped = task_input.model_dump_json()
    assert _GOLD_MARKER not in dumped
    assert "excluded" not in dumped  # no label field exists on Task2ReviewRecord at all
    for record in task_input.records:
        assert not hasattr(record, "label")
        assert not hasattr(record, "exclusion_reason")


def test_prompt_never_carries_gold_label_or_reason():
    dataset = _make_dataset(6)
    task_input = build_task2_review_input(_OBJECTIVES, _ELIGIBILITY, dataset)
    for i in range(len(task_input.chunks)):
        prompt = build_task2_review_prompt(task_input, i, len(task_input.chunks))
        assert _GOLD_MARKER not in prompt


def test_prompt_asks_model_to_decide_every_candidate_never_undecided():
    dataset = _make_dataset(3)
    task_input = build_task2_review_input(_OBJECTIVES, _ELIGIBILITY, dataset)
    prompt = build_task2_review_prompt(task_input, 0, 1)
    assert "decisions" in prompt
    assert "1000" in prompt or "1001" in prompt or "1002" in prompt
    assert "never leave one undecided" in prompt.lower() or "must decide every candidate" in prompt.lower()


def test_prompt_no_abstract_marker_for_empty_abstract():
    dataset = ScreeningDataset(
        pmcid="PMC1",
        tier=TIER,
        records=[ScreeningRecord(pmid="1", title="T", abstract="", label="included")],
    )
    task_input = build_task2_review_input(_OBJECTIVES, _ELIGIBILITY, dataset)
    prompt = build_task2_review_prompt(task_input, 0, 1)
    assert "no abstract available in PubMed" in prompt


def test_plan_review_chunks_every_pmid_exactly_once():
    records = [Task2ReviewRecord(pmid=str(i), title="x" * 100, abstract="y" * 100) for i in range(50)]
    chunks = plan_review_chunks(records, max_chars=1000)
    all_pmids = [pmid for chunk in chunks for pmid in chunk]
    assert sorted(all_pmids) == sorted(str(i) for i in range(50))
    assert len(all_pmids) == len(set(all_pmids))
    assert all(chunk for chunk in chunks)  # never an empty chunk


def test_plan_review_chunks_splits_when_budget_exceeded():
    records = [Task2ReviewRecord(pmid=str(i), title="x" * 60, abstract="y" * 60) for i in range(10)]
    # Each record is 120 chars; budget of 500 fits at most 4 per chunk.
    chunks = plan_review_chunks(records, max_chars=500)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 4


def test_plan_review_chunks_oversized_single_record_gets_own_chunk():
    records = [
        Task2ReviewRecord(pmid="huge", title="x" * 2000, abstract="y" * 2000),
        Task2ReviewRecord(pmid="small", title="a", abstract="b"),
    ]
    chunks = plan_review_chunks(records, max_chars=100)
    assert ["huge"] in chunks
    assert ["small"] in chunks
    assert len(chunks) == 2


def test_plan_review_chunks_never_produces_empty_chunk_with_zero_records():
    assert plan_review_chunks([], max_chars=1000) == []


# ---------------------------------------------------------------------------
# emit_task2_review_prompts
# ---------------------------------------------------------------------------
def test_emit_writes_input_and_prompt_and_is_resume_safe(tmp_path, review_xml):
    paths = tier_paths(TIER, tmp_path)
    dataset = _make_dataset(5)
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)

    counts = emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)
    assert counts["population"] == 1
    assert counts["inputs_written"] == 1
    assert counts["inputs_reused"] == 0
    assert counts["prompts_emitted"] >= 1
    assert counts["missing_source"] == 0
    assert counts["records_total"] == 5

    out_dir = baseline_dir(TIER, "stub-system", "task2_review", tmp_path)
    input_path = out_dir / "inputs" / "PMC12994130.json"
    assert input_path.exists()
    task_input = Task2ReviewInput.model_validate_json(input_path.read_text(encoding="utf-8"))
    assert {r.pmid for r in task_input.records} == {r.pmid for r in dataset.records}

    # Second run: input reused, prompts already exist -> nothing new.
    counts2 = emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)
    assert counts2["inputs_written"] == 0
    assert counts2["inputs_reused"] == 1
    assert counts2["prompts_emitted"] == 0
    assert counts2["prompts_skipped_existing"] == counts["prompts_emitted"]

    # Frozen input file is untouched byte-for-byte.
    assert input_path.read_text(encoding="utf-8") == task_input.model_dump_json(indent=2)


def test_emit_missing_raw_xml_is_counted_missing_source(tmp_path, caplog):
    import logging

    paths = tier_paths(TIER, tmp_path)
    dataset = _make_dataset(3)
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    with caplog.at_level(logging.WARNING):
        counts = emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)
    assert counts["missing_source"] == 1
    assert counts["inputs_written"] == 0
    assert any("PMC12994130" in r.message for r in caplog.records)


def test_emit_raises_when_frozen_input_pmid_set_no_longer_matches_dataset(tmp_path, review_xml):
    paths = tier_paths(TIER, tmp_path)
    dataset = _make_dataset(5)
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)
    emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)

    # Corpus/gold drifted: the review's screening dataset changed since the
    # input was frozen.
    drifted = _make_dataset(6)
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [drifted])

    with pytest.raises(ValueError, match="PMC12994130"):
        emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)


def test_emit_limit_caps_new_reviews_not_already_done_reviews(tmp_path, review_xml):
    paths = tier_paths(TIER, tmp_path)
    d1 = _make_dataset(3, pmcid="PMC1")
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [d1])
    _write_raw_xml(tmp_path, review_xml, pmcid="PMC1")
    emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)

    d2 = _make_dataset(3, pmcid="PMC2")
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [d1, d2])
    _write_raw_xml(tmp_path, review_xml, pmcid="PMC2")
    # PMC1 is already fully done; limit=1 should still process PMC2 (the
    # only pending review), not skip it because PMC1 "used up" the budget.
    counts = emit_task2_review_prompts(TIER, "stub-system", root=tmp_path, limit=1)
    assert counts["inputs_written"] == 1
    out_dir = baseline_dir(TIER, "stub-system", "task2_review", tmp_path)
    assert (out_dir / "inputs" / "PMC2.json").exists()


# ---------------------------------------------------------------------------
# parse_task2_review_response
# ---------------------------------------------------------------------------
def test_parse_response_success():
    raw = json.dumps(
        {
            "decisions": [
                {"pmid": "1", "label": "included", "reason": "matches criteria"},
                {"pmid": "2", "label": "excluded", "reason": "not an RCT"},
            ]
        }
    )
    decisions, reason = parse_task2_review_response(raw, ["1", "2"])
    assert reason is None
    assert decisions == [("1", "included", "matches criteria"), ("2", "excluded", "not an RCT")]


def test_parse_response_accepts_code_fence():
    raw = "```json\n" + json.dumps(
        {"decisions": [{"pmid": "1", "label": "included", "reason": "ok"}]}
    ) + "\n```"
    decisions, reason = parse_task2_review_response(raw, ["1"])
    assert reason is None
    assert decisions[0][0] == "1"


def test_parse_response_invalid_json():
    decisions, reason = parse_task2_review_response("not json at all", ["1"])
    assert decisions is None
    assert "invalid_json" in reason


def test_parse_response_invalid_label():
    raw = json.dumps({"decisions": [{"pmid": "1", "label": "maybe", "reason": "x"}]})
    decisions, reason = parse_task2_review_response(raw, ["1"])
    assert decisions is None
    assert "invalid" in reason.lower()


def test_parse_response_missing_pmid():
    raw = json.dumps({"decisions": [{"pmid": "1", "label": "included", "reason": "x"}]})
    decisions, reason = parse_task2_review_response(raw, ["1", "2"])
    assert decisions is None
    assert "missing 1 pmid" in reason


def test_parse_response_extra_pmid():
    raw = json.dumps(
        {
            "decisions": [
                {"pmid": "1", "label": "included", "reason": "x"},
                {"pmid": "999", "label": "included", "reason": "x"},
            ]
        }
    )
    decisions, reason = parse_task2_review_response(raw, ["1"])
    assert decisions is None
    assert "extra 1 pmid" in reason


def test_parse_response_duplicate_pmid():
    raw = json.dumps(
        {
            "decisions": [
                {"pmid": "1", "label": "included", "reason": "x"},
                {"pmid": "1", "label": "excluded", "reason": "y"},
            ]
        }
    )
    decisions, reason = parse_task2_review_response(raw, ["1"])
    assert decisions is None
    assert "duplicate" in reason.lower()


# ---------------------------------------------------------------------------
# ingest_task2_review_responses
# ---------------------------------------------------------------------------
def _write_response(out_dir, key, decisions):
    responses_dir = out_dir / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    (responses_dir / f"{key}.json").write_text(
        json.dumps({"decisions": decisions}), encoding="utf-8"
    )


def test_ingest_partial_review_writes_no_prediction_row(tmp_path, review_xml):
    paths = tier_paths(TIER, tmp_path)
    dataset = _make_dataset(10)
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)
    emit_counts = emit_task2_review_prompts(
        TIER, "stub-system", root=tmp_path, max_chars=200
    )
    out_dir = baseline_dir(TIER, "stub-system", "task2_review", tmp_path)
    task_input = Task2ReviewInput.model_validate_json(
        (out_dir / "inputs" / "PMC12994130.json").read_text(encoding="utf-8")
    )
    assert len(task_input.chunks) > 1  # tiny max_chars forces multiple chunks

    # Only answer the first chunk (its key follows the same naming the
    # module itself uses -- __c01 when there is more than one chunk).
    chunk_count = len(task_input.chunks)
    key0 = "PMC12994130__c01" if chunk_count > 1 else "PMC12994130"
    _write_response(
        out_dir,
        key0,
        [{"pmid": pmid, "label": "included", "reason": "r"} for pmid in task_input.chunks[0]],
    )

    counts = ingest_task2_review_responses(TIER, "stub-system", root=tmp_path)
    assert counts["partial"] == 1
    assert counts["written"] == 0
    pred_path = predictions_path(TIER, "stub-system", "task2_review", tmp_path)
    assert read_jsonl(pred_path, ScreeningDataset) == []

    # A review with no prediction row must have no decisions.jsonl rows
    # either -- the sidecar is built by walking the FINAL predictions state,
    # never the raw population.
    decisions = read_jsonl(out_dir / "decisions.jsonl", Task2ReviewDecision)
    assert decisions == []


def test_ingest_full_review_writes_one_row_with_exclusion_reason_only_on_excluded(
    tmp_path, review_xml
):
    paths = tier_paths(TIER, tmp_path)
    dataset = _make_dataset(4)  # 2 included, 2 excluded
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)
    emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)

    out_dir = baseline_dir(TIER, "stub-system", "task2_review", tmp_path)
    task_input = Task2ReviewInput.model_validate_json(
        (out_dir / "inputs" / "PMC12994130.json").read_text(encoding="utf-8")
    )
    assert len(task_input.chunks) == 1
    decisions = [
        {"pmid": pmid, "label": "included" if i % 2 == 0 else "excluded", "reason": f"reason-{i}"}
        for i, pmid in enumerate(task_input.chunks[0])
    ]
    _write_response(out_dir, "PMC12994130", decisions)

    counts = ingest_task2_review_responses(TIER, "stub-system", root=tmp_path)
    assert counts["written"] == 1
    assert counts["abstentions"] == 0

    pred_path = predictions_path(TIER, "stub-system", "task2_review", tmp_path)
    rows = read_jsonl(pred_path, ScreeningDataset)
    assert len(rows) == 1
    row = rows[0]
    assert {r.pmid for r in row.records} == {r.pmid for r in dataset.records}
    for record in row.records:
        if record.label == "included":
            assert record.exclusion_reason == ""
        else:
            assert record.exclusion_reason != ""

    # decisions.jsonl keeps the model's reason for EVERY label, including
    # included -- the case ScreeningRecord.exclusion_reason drops by design.
    sidecar = {d.pmid: d for d in read_jsonl(out_dir / "decisions.jsonl", Task2ReviewDecision)}
    assert {pmid for pmid in sidecar} == {r.pmid for r in dataset.records}
    for i, pmid in enumerate(task_input.chunks[0]):
        assert sidecar[pmid].reason == f"reason-{i}"
        assert sidecar[pmid].label == ("included" if i % 2 == 0 else "excluded")
        assert sidecar[pmid].pmcid == "PMC12994130"

    # Re-running with no change -> skipped, file untouched.
    before = pred_path.read_bytes()
    sidecar_before = (out_dir / "decisions.jsonl").read_bytes()
    counts2 = ingest_task2_review_responses(TIER, "stub-system", root=tmp_path)
    assert counts2["written"] == 0
    assert counts2["skipped_existing"] == 1
    assert pred_path.read_bytes() == before
    # Sidecar also untouched when nothing changed and it already exists.
    assert (out_dir / "decisions.jsonl").read_bytes() == sidecar_before


def test_ingest_decisions_sidecar_regenerated_when_deleted_but_predictions_unchanged(
    tmp_path, review_xml
):
    paths = tier_paths(TIER, tmp_path)
    dataset = _make_dataset(4)
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)
    emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)

    out_dir = baseline_dir(TIER, "stub-system", "task2_review", tmp_path)
    task_input = Task2ReviewInput.model_validate_json(
        (out_dir / "inputs" / "PMC12994130.json").read_text(encoding="utf-8")
    )
    decisions = [
        {"pmid": pmid, "label": "included" if i % 2 == 0 else "excluded", "reason": f"r{i}"}
        for i, pmid in enumerate(task_input.chunks[0])
    ]
    _write_response(out_dir, "PMC12994130", decisions)
    ingest_task2_review_responses(TIER, "stub-system", root=tmp_path)

    pred_path = predictions_path(TIER, "stub-system", "task2_review", tmp_path)
    pred_before = pred_path.read_bytes()
    sidecar_path = out_dir / "decisions.jsonl"
    assert sidecar_path.exists()
    original_sidecar = read_jsonl(sidecar_path, Task2ReviewDecision)
    assert len(original_sidecar) == 4

    # Simulate the sidecar being deleted (e.g. by hand) while the
    # predictions file and all response files are left untouched.
    sidecar_path.unlink()
    assert not sidecar_path.exists()

    counts = ingest_task2_review_responses(TIER, "stub-system", root=tmp_path)
    # Predictions themselves are unchanged (still nothing new to answer).
    assert counts["written"] == 0
    assert counts["skipped_existing"] == 1
    assert pred_path.read_bytes() == pred_before
    # But the sidecar is regenerated from scratch.
    assert sidecar_path.exists()
    regenerated = read_jsonl(sidecar_path, Task2ReviewDecision)
    assert {(d.pmid, d.label, d.reason) for d in regenerated} == {
        (d.pmid, d.label, d.reason) for d in original_sidecar
    }


def test_ingest_sidecar_updates_independently_when_only_included_reason_changes(
    tmp_path, review_xml
):
    """Regression test for commander fix round 2: a response that changes
    ONLY an included decision's reason text leaves `new_row` byte-identical
    to the existing prediction (an included ScreeningRecord's
    exclusion_reason is always "" -- the reason text never reaches the
    predictions file at all), so the predictions file must stay untouched
    while the sidecar still picks up the new reason."""
    paths = tier_paths(TIER, tmp_path)
    dataset = _make_dataset(4)  # 2 included, 2 excluded
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)
    emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)

    out_dir = baseline_dir(TIER, "stub-system", "task2_review", tmp_path)
    task_input = Task2ReviewInput.model_validate_json(
        (out_dir / "inputs" / "PMC12994130.json").read_text(encoding="utf-8")
    )
    assert len(task_input.chunks) == 1

    def _decisions(included_reason):
        return [
            {
                "pmid": pmid,
                "label": "included" if i % 2 == 0 else "excluded",
                "reason": included_reason if i % 2 == 0 else f"excluded-reason-{i}",
            }
            for i, pmid in enumerate(task_input.chunks[0])
        ]

    _write_response(out_dir, "PMC12994130", _decisions("original included reason"))
    counts1 = ingest_task2_review_responses(TIER, "stub-system", root=tmp_path)
    assert counts1["written"] == 1
    assert counts1["decisions_written"] == 1

    pred_path = predictions_path(TIER, "stub-system", "task2_review", tmp_path)
    pred_before = pred_path.read_bytes()
    sidecar_path = out_dir / "decisions.jsonl"

    # Rewrite the response: only the included decision's reason text
    # changes, every label stays the same.
    _write_response(out_dir, "PMC12994130", _decisions("UPDATED included reason"))
    counts2 = ingest_task2_review_responses(TIER, "stub-system", root=tmp_path)

    # Predictions file: byte-for-byte unchanged (included reason never
    # reaches ScreeningRecord.exclusion_reason).
    assert counts2["written"] == 0
    assert counts2["skipped_existing"] == 1
    assert pred_path.read_bytes() == pred_before

    # Sidecar: changed, and counted as changed independently of "written".
    assert counts2["decisions_written"] == 1
    sidecar = {d.pmid: d for d in read_jsonl(sidecar_path, Task2ReviewDecision)}
    included_reasons = {
        d.reason for pmid, d in sidecar.items() if d.label == "included"
    }
    assert included_reasons == {"UPDATED included reason"}


def test_ingest_raises_when_frozen_input_pmid_set_no_longer_matches_dataset(
    tmp_path, review_xml
):
    """Same corpus/gold-drift guard as emit's own frozen-population check,
    now enforced by ingest too, before it accepts any response against a
    stale frozen input."""
    paths = tier_paths(TIER, tmp_path)
    dataset = _make_dataset(5)
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)
    emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)

    # Corpus/gold drifted since the input was frozen -- a different pmid
    # set for the same pmcid.
    drifted = _make_dataset(6)
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [drifted])

    with pytest.raises(ValueError, match="PMC12994130"):
        ingest_task2_review_responses(TIER, "stub-system", root=tmp_path)


def test_ingest_bad_response_records_abstention(tmp_path, review_xml):
    paths = tier_paths(TIER, tmp_path)
    dataset = _make_dataset(2)
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)
    emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)

    out_dir = baseline_dir(TIER, "stub-system", "task2_review", tmp_path)
    responses_dir = out_dir / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    (responses_dir / "PMC12994130.json").write_text("not json", encoding="utf-8")

    counts = ingest_task2_review_responses(TIER, "stub-system", root=tmp_path)
    assert counts["abstentions"] == 1
    assert counts["written"] == 0
    abstentions = read_jsonl(out_dir / "abstentions.jsonl", Abstention)
    assert len(abstentions) == 1
    assert abstentions[0].task == "task2_review"
    assert abstentions[0].pmcid == "PMC12994130"


def test_ingest_accepts_txt_response_and_prefers_json_when_both_exist(tmp_path, review_xml, caplog):
    import logging

    paths = tier_paths(TIER, tmp_path)
    dataset = _make_dataset(2)
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)
    emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)

    out_dir = baseline_dir(TIER, "stub-system", "task2_review", tmp_path)
    task_input = Task2ReviewInput.model_validate_json(
        (out_dir / "inputs" / "PMC12994130.json").read_text(encoding="utf-8")
    )
    responses_dir = out_dir / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    good = json.dumps(
        {
            "decisions": [
                {"pmid": pmid, "label": "included", "reason": "r"}
                for pmid in task_input.chunks[0]
            ]
        }
    )
    bad_txt = "this txt version is deliberately bad json"
    (responses_dir / "PMC12994130.txt").write_text(bad_txt, encoding="utf-8")
    (responses_dir / "PMC12994130.json").write_text(good, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        counts = ingest_task2_review_responses(TIER, "stub-system", root=tmp_path)
    assert counts["written"] == 1
    assert counts["abstentions"] == 0  # .json used, .txt ignored (not parsed at all)
    assert any(".json" in r.message and ".txt" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Scoreable by the existing, unmodified eval/scoring.py
# ---------------------------------------------------------------------------
def test_review_batch_predictions_score_with_existing_score_file(tmp_path, review_xml):
    paths = tier_paths(TIER, tmp_path)
    dataset = _make_dataset(4)
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)
    emit_task2_review_prompts(TIER, "stub-system", root=tmp_path)

    out_dir = baseline_dir(TIER, "stub-system", "task2_review", tmp_path)
    task_input = Task2ReviewInput.model_validate_json(
        (out_dir / "inputs" / "PMC12994130.json").read_text(encoding="utf-8")
    )
    # Answer perfectly (matching gold's own labels) to get a clean score.
    gold_by_pmid = {r.pmid: r.label for r in dataset.records}
    decisions = [
        {"pmid": pmid, "label": gold_by_pmid[pmid], "reason": "r"}
        for pmid in task_input.chunks[0]
    ]
    _write_response(out_dir, "PMC12994130", decisions)
    ingest_task2_review_responses(TIER, "stub-system", root=tmp_path)

    pred_path = predictions_path(TIER, "stub-system", "task2_review", tmp_path)
    gold_path = paths["gold"] / GOLD_FILES["task2_fulltext"]
    result = score_file("task2_fulltext", pred_path, gold_path)
    assert result["n_gold"] == 1
    assert result["aggregate"]["classification.accuracy"] == 1.0
