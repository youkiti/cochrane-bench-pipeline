"""Orchestration + end-to-end tests for the baseline harness:
emit_baseline_prompts / ingest_baseline_responses, the two CLI commands built
on them, and the full "prompt generation -> parse -> JSONL write ->
score_file" pipeline using the EXISTING, unmodified eval/scoring.py.

Fully offline throughout: no LLM/network call anywhere. The "LLM call" step
is simulated by writing a stub response .json file directly, exactly the
shape an out-of-process caller (e.g. a Claude Code subagent) would leave
behind for `ingest-baseline-responses` to pick up.
"""

from __future__ import annotations

import json
import logging

import pytest

from cochrane_bench.baseline.emit import (
    Task2SampleManifest,
    emit_baseline_prompts,
    freeze_or_load_task2_sample,
)
from cochrane_bench.baseline.ingest import Abstention, ingest_baseline_responses
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.eval.scoring import score_file
from cochrane_bench.paths import baseline_dir, predictions_path, tier_paths
from cochrane_bench.schemas import (
    EligibilityCriteria,
    ScreeningDataset,
    ScreeningRecord,
    SearchStrategy,
    Task1Gold,
    Task3Gold,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES

TIER = "cc-by"


def _write_task1_gold(root, pmcid="PMC12994130"):
    paths = tier_paths(TIER, root)
    gold = Task1Gold(
        pmcid=pmcid,
        tier=TIER,
        eligibility=EligibilityCriteria(
            types_of_studies="Randomised controlled trials (RCTs) only.",
        ),
        search_strategies=[
            SearchStrategy(
                database="MEDLINE", lines=["#1 (Brexanolone or Zulresso or SAGE-547).mp."]
            )
        ],
    )
    write_jsonl(paths["gold"] / GOLD_FILES["task1"], [gold])
    return gold


def _write_raw_xml(root, review_xml, pmcid="PMC12994130"):
    paths = tier_paths(TIER, root)
    paths["raw"].mkdir(parents=True, exist_ok=True)
    (paths["raw"] / f"{pmcid}.xml").write_text(review_xml, encoding="utf-8")


# ---------------------------------------------------------------------------
# emit_baseline_prompts
# ---------------------------------------------------------------------------
def test_emit_task1_writes_one_prompt_per_review_and_is_resume_safe(tmp_path, review_xml):
    _write_task1_gold(tmp_path)
    _write_raw_xml(tmp_path, review_xml)

    counts = emit_baseline_prompts(TIER, "stub-system", "task1", root=tmp_path)
    assert counts == {"population": 1, "emitted": 1, "skipped_existing": 0, "missing_source": 0}

    prompt_path = (
        baseline_dir(TIER, "stub-system", "task1", tmp_path) / "prompts" / "PMC12994130.txt"
    )
    assert prompt_path.exists()
    assert "Randomised controlled trials" in prompt_path.read_text(encoding="utf-8")

    # Second run: the prompt already exists -> skipped, never overwritten.
    counts2 = emit_baseline_prompts(TIER, "stub-system", "task1", root=tmp_path)
    assert counts2 == {"population": 1, "emitted": 0, "skipped_existing": 1, "missing_source": 0}


def test_emit_task1_missing_raw_xml_is_logged_and_counted_not_silent(tmp_path, caplog):
    _write_task1_gold(tmp_path)
    # Deliberately no raw XML written.
    with caplog.at_level(logging.WARNING):
        counts = emit_baseline_prompts(TIER, "stub-system", "task1", root=tmp_path)
    assert counts["missing_source"] == 1
    assert counts["emitted"] == 0
    assert any("PMC12994130" in r.message for r in caplog.records)


def test_emit_task2_freezes_sample_manifest_deterministically(tmp_path, review_xml):
    paths = tier_paths(TIER, tmp_path)
    dataset = ScreeningDataset(
        pmcid="PMC12994130",
        tier=TIER,
        records=[
            ScreeningRecord(pmid=str(i), title=f"t{i}", abstract=f"a{i}", label="included")
            for i in range(5)
        ],
    )
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)

    counts = emit_baseline_prompts(
        TIER, "stub-system", "task2", sample_records=2, seed=7, root=tmp_path
    )
    assert counts["population"] == 1
    assert counts["emitted"] == 2

    manifest_path = baseline_dir(TIER, "stub-system", "task2", tmp_path) / "sample_manifest.json"
    assert manifest_path.exists()
    manifest = Task2SampleManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    assert manifest.seed == 7
    assert manifest.sample_records == 2
    assert len(manifest.reviews["PMC12994130"]) == 2

    # Re-running must NOT redraw the sample.
    counts2 = emit_baseline_prompts(
        TIER, "stub-system", "task2", sample_records=2, seed=7, root=tmp_path
    )
    assert counts2["emitted"] == 0
    assert counts2["skipped_existing"] == 2
    manifest_again = Task2SampleManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    assert manifest_again.reviews == manifest.reviews


def test_emit_task1_max_chars_overrides_default_and_triggers_truncation(tmp_path, review_xml):
    _write_task1_gold(tmp_path)
    _write_raw_xml(tmp_path, review_xml)

    counts = emit_baseline_prompts(TIER, "stub-system", "task1", root=tmp_path, max_chars=50)
    assert counts["emitted"] == 1
    prompt_path = (
        baseline_dir(TIER, "stub-system", "task1", tmp_path) / "prompts" / "PMC12994130.txt"
    )
    text = prompt_path.read_text(encoding="utf-8")
    assert "NOTE: the text below was truncated" in text


def test_emit_task1_without_max_chars_uses_builder_default_no_truncation(tmp_path, review_xml):
    _write_task1_gold(tmp_path)
    _write_raw_xml(tmp_path, review_xml)

    counts = emit_baseline_prompts(TIER, "stub-system", "task1", root=tmp_path)
    assert counts["emitted"] == 1
    prompt_path = (
        baseline_dir(TIER, "stub-system", "task1", tmp_path) / "prompts" / "PMC12994130.txt"
    )
    text = prompt_path.read_text(encoding="utf-8")
    assert "NOTE: the text below was truncated" not in text


# 2024+-template Supplementary Material search-strategy export -- same
# minimal fixture shape as test_baseline_inputs.py's own, kept local rather
# than imported so this file's emit-wiring tests don't depend on that
# module's internals staying stable.
_SUPPLEMENTARY_SEARCH_HTML = """
<html><body>
  <h1>Search strategies</h1>
  <p><b>MEDLINE (Ovid)</b></p>
  <p>1. SUPPLEMENTARY-SEARCH-MARKER-XYZ.mp.</p>
</body></html>
"""


def test_emit_task1_includes_supplementary_search_text_when_present(tmp_path, review_xml):
    """emit_baseline_prompts wires task1's own per-review
    pmc_supplementary/{pmcid} directory through to build_task1_input (see
    inputs.py's Supplementary Material fix) -- the prompt file actually
    written to disk carries that text, not just the in-memory Task1Input."""
    _write_task1_gold(tmp_path)
    _write_raw_xml(tmp_path, review_xml)
    paths = tier_paths(TIER, tmp_path)
    supp_dir = paths["pmc_supplementary"] / "PMC12994130"
    supp_dir.mkdir(parents=True)
    (supp_dir / "CD000001-SUP-01-searchStrategy.html").write_text(
        _SUPPLEMENTARY_SEARCH_HTML, encoding="utf-8"
    )

    counts = emit_baseline_prompts(TIER, "stub-system", "task1", root=tmp_path)
    assert counts["emitted"] == 1
    prompt_path = (
        baseline_dir(TIER, "stub-system", "task1", tmp_path) / "prompts" / "PMC12994130.txt"
    )
    assert "SUPPLEMENTARY-SEARCH-MARKER-XYZ" in prompt_path.read_text(encoding="utf-8")


def test_emit_task3_never_includes_supplementary_material(tmp_path, review_xml):
    """Task 3 must never see this text at all -- the same Supplementary
    Material export also carries Characteristics-of-studies tables, Task
    3's own gold (see build_task3_input's docstring)."""
    paths = tier_paths(TIER, tmp_path)
    gold = Task3Gold(pmcid="PMC12994130", tier=TIER, included_study_ids=["Kanes S 2020"])
    write_jsonl(paths["gold"] / GOLD_FILES["task3"], [gold])
    _write_raw_xml(tmp_path, review_xml)
    supp_dir = paths["pmc_supplementary"] / "PMC12994130"
    supp_dir.mkdir(parents=True)
    (supp_dir / "CD000001-SUP-01-searchStrategy.html").write_text(
        _SUPPLEMENTARY_SEARCH_HTML, encoding="utf-8"
    )

    counts = emit_baseline_prompts(TIER, "stub-system", "task3", root=tmp_path)
    assert counts["emitted"] == 1
    prompt_path = (
        baseline_dir(TIER, "stub-system", "task3", tmp_path) / "prompts" / "PMC12994130.txt"
    )
    assert "SUPPLEMENTARY-SEARCH-MARKER-XYZ" not in prompt_path.read_text(encoding="utf-8")


def test_emit_task2_max_chars_does_not_affect_eligibility_cap(tmp_path, review_xml):
    """--max-chars only reaches task1/task3's builders (see emit_baseline_prompts'
    docstring) -- task2's eligibility-text cap must stay untouched even when a
    caller passes a tiny max_chars."""
    paths = tier_paths(TIER, tmp_path)
    dataset = ScreeningDataset(
        pmcid="PMC12994130",
        tier=TIER,
        records=[ScreeningRecord(pmid="1", title="t", abstract="a", label="included")],
    )
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)

    counts = emit_baseline_prompts(
        TIER, "stub-system", "task2", sample_records=1, seed=1, root=tmp_path, max_chars=5
    )
    assert counts["emitted"] == 1
    prompt_path = (
        baseline_dir(TIER, "stub-system", "task2", tmp_path) / "prompts" / "PMC12994130__1.txt"
    )
    text = prompt_path.read_text(encoding="utf-8")
    assert "NOTE: the text below was truncated" not in text
    assert "BEGIN ELIGIBILITY CRITERIA" in text


def test_freeze_or_load_task2_sample_rejects_parameter_mismatch(tmp_path):
    manifest_path = tmp_path / "sample_manifest.json"
    dataset = ScreeningDataset(
        pmcid="PMC1",
        tier=TIER,
        records=[ScreeningRecord(pmid=str(i), label="included") for i in range(10)],
    )
    freeze_or_load_task2_sample(manifest_path, [dataset], seed=1, sample_records=3, tier=TIER)
    with pytest.raises(ValueError, match="sample_records"):
        freeze_or_load_task2_sample(
            manifest_path, [dataset], seed=1, sample_records=5, tier=TIER
        )


# ---------------------------------------------------------------------------
# ingest_baseline_responses
# ---------------------------------------------------------------------------
def test_ingest_task1_writes_prediction_and_is_resume_safe(tmp_path):
    _write_task1_gold(tmp_path)
    out_dir = baseline_dir(TIER, "stub-system", "task1", tmp_path)
    responses_dir = out_dir / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    (responses_dir / "PMC12994130.json").write_text(
        json.dumps({"eligibility": {"types_of_studies": "RCTs"}, "search_strategies": []}),
        encoding="utf-8",
    )

    counts = ingest_baseline_responses(TIER, "stub-system", "task1", root=tmp_path)
    assert counts["written"] == 1
    assert counts["abstained"] == 0
    assert counts["missing_response"] == 0

    pred_path = predictions_path(TIER, "stub-system", "task1", tmp_path)
    rows = read_jsonl(pred_path, Task1Gold)
    assert len(rows) == 1
    assert rows[0].pmcid == "PMC12994130"
    assert rows[0].eligibility.types_of_studies == "RCTs"

    # Resume: pmcid already has a row -> skipped, no duplicate written.
    counts2 = ingest_baseline_responses(TIER, "stub-system", "task1", root=tmp_path)
    assert counts2["written"] == 0
    assert counts2["skipped_existing"] == 1
    assert len(read_jsonl(pred_path, Task1Gold)) == 1


@pytest.mark.parametrize("task, model", [("task1", Task1Gold), ("task3", Task3Gold)])
def test_ingest_replaces_rewritten_response_without_duplicate_rows(tmp_path, task, model):
    gold_path = tier_paths(TIER, tmp_path)["gold"] / GOLD_FILES[task]
    fields = {"eligibility": EligibilityCriteria(), "search_strategies": []} if task == "task1" else {}
    golds = [model(pmcid=pmcid, tier=TIER, **fields) for pmcid in ("PMC1", "PMC2")]
    write_jsonl(gold_path, golds)
    responses_dir = baseline_dir(TIER, "stub-system", task, tmp_path) / "responses"
    responses_dir.mkdir(parents=True)
    initial = {
        "search_strategies": [{"database": "MEDLINE", "lines": ["initial"]}],
        "included_study_ids": ["Initial 2020"],
    }
    for gold in golds:
        (responses_dir / f"{gold.pmcid}.json").write_text(
            json.dumps(initial), encoding="utf-8"
        )
    assert ingest_baseline_responses(TIER, "stub-system", task, root=tmp_path)["written"] == 2
    pred_path = predictions_path(TIER, "stub-system", task, tmp_path)
    original_rows = read_jsonl(pred_path, model)

    updated = {
        "search_strategies": [{"database": "MEDLINE", "lines": ["complete", "extra"]}],
        "included_study_ids": ["Complete 2021", "Extra 2022"],
    }
    (responses_dir / "PMC1.json").write_text(json.dumps(updated), encoding="utf-8")
    counts = ingest_baseline_responses(TIER, "stub-system", task, root=tmp_path)
    assert counts["written"] == 1
    assert counts["skipped_existing"] == 1
    rows = read_jsonl(pred_path, model)
    assert len(rows) == 2
    assert [row.pmcid for row in rows] == ["PMC1", "PMC2"]
    assert rows[1] == original_rows[1]
    if task == "task1":
        assert rows[0].search_strategies[0].lines == ["complete", "extra"]
    else:
        assert rows[0].included_study_ids == ["Complete 2021", "Extra 2022"]
    assert score_file(task, pred_path, gold_path)["n_pred"] == 2

    before_bytes = pred_path.read_bytes()
    before_mtime = pred_path.stat().st_mtime_ns
    counts = ingest_baseline_responses(TIER, "stub-system", task, root=tmp_path)
    assert counts["written"] == 0
    assert counts["skipped_existing"] == 2
    assert pred_path.read_bytes() == before_bytes
    assert pred_path.stat().st_mtime_ns == before_mtime


def test_ingest_task1_no_response_yet_is_missing_not_abstained(tmp_path):
    _write_task1_gold(tmp_path)
    # No response file written at all.
    counts = ingest_baseline_responses(TIER, "stub-system", "task1", root=tmp_path)
    assert counts["missing_response"] == 1
    assert counts["abstained"] == 0
    assert counts["written"] == 0
    pred_path = predictions_path(TIER, "stub-system", "task1", tmp_path)
    assert read_jsonl(pred_path, Task1Gold) == []


def test_ingest_task1_bad_response_abstains_and_logs_reason_never_raises(tmp_path):
    _write_task1_gold(tmp_path)
    out_dir = baseline_dir(TIER, "stub-system", "task1", tmp_path)
    responses_dir = out_dir / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    (responses_dir / "PMC12994130.json").write_text("this is not json", encoding="utf-8")

    counts = ingest_baseline_responses(TIER, "stub-system", "task1", root=tmp_path)
    assert counts["abstained"] == 1
    assert counts["written"] == 0

    pred_path = predictions_path(TIER, "stub-system", "task1", tmp_path)
    assert read_jsonl(pred_path, Task1Gold) == []  # no row written for an abstained review

    abstentions = read_jsonl(out_dir / "abstentions.jsonl", Abstention)
    assert len(abstentions) == 1
    assert abstentions[0].pmcid == "PMC12994130"
    assert "invalid_json" in abstentions[0].reason


def test_ingest_task2_merges_late_arriving_responses_into_existing_row(tmp_path):
    """Regression test: a review's sampled records can arrive in more than
    one batch (e.g. an out-of-process LLM run that only finished half the
    sample before ``ingest-baseline-responses`` was first invoked). The
    pmcid already having a prediction row must not permanently freeze that
    row at whatever subset was available on the first ingest -- CLAUDE.md's
    batch-jobs rule that resume cost stays limited to unprocessed work, and
    this was silently violated before: a second ingest saw the pmcid in the
    predictions file and skipped it whole, so the later-arriving responses
    were never picked up at all."""
    system = "stub-system"
    task = "task2"
    n = 20
    paths = tier_paths(TIER, tmp_path)
    dataset = ScreeningDataset(
        pmcid="PMC12994130",
        tier=TIER,
        records=[
            ScreeningRecord(pmid=str(i), title=f"t{i}", abstract=f"a{i}", label="included")
            for i in range(n)
        ],
    )
    # A second, untouched review to prove the full-file rewrite that fixes
    # the first review's row does not disturb an unrelated one.
    other_dataset = ScreeningDataset(
        pmcid="PMC_OTHER",
        tier=TIER,
        records=[ScreeningRecord(pmid="999", title="t", abstract="a", label="excluded")],
    )
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset, other_dataset])

    out_dir = baseline_dir(TIER, system, task, tmp_path)
    responses_dir = out_dir / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    pred_path = predictions_path(TIER, system, task, tmp_path)

    # Freeze the sample manifest over the whole population (20 records) so
    # every pmid below is one this run is actually looking for.
    freeze_or_load_task2_sample(
        out_dir / "sample_manifest.json", [dataset, other_dataset], seed=1,
        sample_records=n, tier=TIER,
    )

    # The other review's response is available from the very first ingest.
    (responses_dir / "PMC_OTHER__999.json").write_text(
        json.dumps({"label": "excluded"}), encoding="utf-8"
    )

    # Pass 1: only the first half of PMC12994130's sample has a response.
    for i in range(10):
        (responses_dir / f"PMC12994130__{i}.json").write_text(
            json.dumps({"label": "included"}), encoding="utf-8"
        )
    counts1 = ingest_baseline_responses(TIER, system, task, root=tmp_path)
    assert counts1["written"] == 2  # PMC12994130 (partial) + PMC_OTHER

    rows1 = {row.pmcid: row for row in read_jsonl(pred_path, ScreeningDataset)}
    assert len(rows1) == 2
    assert len(rows1["PMC12994130"].records) == 10

    # Pass 2: the remaining half's responses land after the first ingest.
    for i in range(10, n):
        (responses_dir / f"PMC12994130__{i}.json").write_text(
            json.dumps({"label": "included"}), encoding="utf-8"
        )
    counts2 = ingest_baseline_responses(TIER, system, task, root=tmp_path)
    assert counts2["written"] == 1  # only PMC12994130 gained new records
    assert counts2["skipped_existing"] == 1  # PMC_OTHER had nothing new

    rows2 = read_jsonl(pred_path, ScreeningDataset)
    by_pmcid = {row.pmcid: row for row in rows2}
    assert len(rows2) == 2  # still exactly one row per pmcid, never duplicated
    assert len(by_pmcid["PMC12994130"].records) == n
    assert {r.pmid for r in by_pmcid["PMC12994130"].records} == {str(i) for i in range(n)}
    assert len(by_pmcid["PMC_OTHER"].records) == 1  # untouched by the rewrite

    # score_file enforces one row per pmcid -- proves the merged file is
    # still well-formed, not just that read_jsonl happens to tolerate it.
    result = score_file(
        "task2_fulltext", pred_path, paths["gold"] / GOLD_FILES["task2_fulltext"]
    )
    assert result["n_pred"] == 2
    assert result["aggregate"]["classification.accuracy"] == 1.0

    # Pass 3: nothing new anywhere -> both rows skipped, file left as-is.
    counts3 = ingest_baseline_responses(TIER, system, task, root=tmp_path)
    assert counts3["written"] == 0
    assert counts3["skipped_existing"] == 2
    rows3 = read_jsonl(pred_path, ScreeningDataset)
    assert len(rows3) == 2
    assert {row.pmcid for row in rows3} == {"PMC12994130", "PMC_OTHER"}


# ---------------------------------------------------------------------------
# Full end-to-end: emit -> (simulated LLM) -> ingest -> score_file, using
# the EXISTING, unmodified eval/scoring.py.
# ---------------------------------------------------------------------------
def test_e2e_task1_prompt_to_score(tmp_path, review_xml):
    system = "stub-system"
    task = "task1"
    paths = tier_paths(TIER, tmp_path)
    _write_task1_gold(tmp_path)
    _write_raw_xml(tmp_path, review_xml)

    emit_counts = emit_baseline_prompts(TIER, system, task, root=tmp_path)
    assert emit_counts["emitted"] == 1

    responses_dir = baseline_dir(TIER, system, task, tmp_path) / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    (responses_dir / "PMC12994130.json").write_text(
        json.dumps(
            {
                "eligibility": {
                    "types_of_studies": "Randomised controlled trials (RCTs) only."
                },
                "search_strategies": [
                    {
                        "database": "MEDLINE",
                        "lines": ["#1 (Brexanolone or Zulresso or SAGE-547).mp."],
                        "raw_text": "",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    ingest_counts = ingest_baseline_responses(TIER, system, task, root=tmp_path)
    assert ingest_counts["written"] == 1
    assert ingest_counts["abstained"] == 0

    pred_path = predictions_path(TIER, system, task, tmp_path)
    result = score_file("task1", pred_path, paths["gold"] / GOLD_FILES["task1"])
    assert result["n_gold"] == 1
    assert result["n_matched"] == 1
    assert result["aggregate"]["eligibility_mean"] == 1.0
    assert result["aggregate"]["search_lines.f1"] == 1.0


def test_e2e_task2_prompt_to_score(tmp_path, review_xml):
    system = "stub-system"
    task = "task2"
    paths = tier_paths(TIER, tmp_path)
    dataset = ScreeningDataset(
        pmcid="PMC12994130",
        tier=TIER,
        records=[
            ScreeningRecord(
                pmid="34190962",
                title="Effect of zuranolone",
                abstract="RCT of zuranolone for postpartum depression.",
                label="included",
            ),
            ScreeningRecord(
                pmid="30819558",
                title="Observational cohort",
                abstract="An observational (non-randomised) cohort.",
                label="excluded",
                exclusion_reason="Not an RCT.",
            ),
        ],
    )
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], [dataset])
    _write_raw_xml(tmp_path, review_xml)

    emit_counts = emit_baseline_prompts(
        TIER, system, task, sample_records=2, seed=3, root=tmp_path
    )
    assert emit_counts["emitted"] == 2

    responses_dir = baseline_dir(TIER, system, task, tmp_path) / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    (responses_dir / "PMC12994130__34190962.json").write_text(
        json.dumps({"label": "included"}), encoding="utf-8"
    )
    (responses_dir / "PMC12994130__30819558.json").write_text(
        json.dumps({"label": "excluded"}), encoding="utf-8"
    )

    ingest_counts = ingest_baseline_responses(TIER, system, task, root=tmp_path)
    assert ingest_counts["written"] == 1
    assert ingest_counts["abstained"] == 0

    pred_path = predictions_path(TIER, system, task, tmp_path)
    result = score_file(
        "task2_fulltext", pred_path, paths["gold"] / GOLD_FILES["task2_fulltext"]
    )
    assert result["n_gold"] == 1
    assert result["aggregate"]["classification.accuracy"] == 1.0


# ---------------------------------------------------------------------------
# CLI (typer.testing.CliRunner) -- same pattern as
# tests/test_process_study_worklist.py's own CLI regression test.
# ---------------------------------------------------------------------------
def test_cli_emit_then_ingest_task1_round_trip(tmp_path, monkeypatch, review_xml):
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app

    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    _write_task1_gold(tmp_path)
    _write_raw_xml(tmp_path, review_xml)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "emit-baseline-prompts",
            "--tier",
            TIER,
            "--system",
            "cli-stub",
            "--task",
            "task1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "emitted" in result.output

    responses_dir = baseline_dir(TIER, "cli-stub", "task1", tmp_path) / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    (responses_dir / "PMC12994130.json").write_text(
        json.dumps({"eligibility": {}, "search_strategies": []}), encoding="utf-8"
    )

    result2 = runner.invoke(
        app,
        [
            "ingest-baseline-responses",
            "--tier",
            TIER,
            "--system",
            "cli-stub",
            "--task",
            "task1",
        ],
    )
    assert result2.exit_code == 0, result2.output
    assert "written" in result2.output

    pred_path = predictions_path(TIER, "cli-stub", "task1", tmp_path)
    assert len(read_jsonl(pred_path, Task1Gold)) == 1


def test_cli_ingest_with_zero_items_still_logs_a_line(tmp_path, monkeypatch):
    """CLAUDE.md: a 0-item run must never be silent."""
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app

    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    _write_task1_gold(tmp_path, pmcid="PMC_NO_RESPONSE")

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "ingest-baseline-responses",
            "--tier",
            TIER,
            "--system",
            "cli-stub",
            "--task",
            "task1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "'written': 0" in result.output or '"written": 0' in result.output or "written" in result.output


def test_cli_emit_baseline_prompts_max_chars_is_threaded_through(tmp_path, monkeypatch, review_xml):
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app

    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    _write_task1_gold(tmp_path)
    _write_raw_xml(tmp_path, review_xml)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "emit-baseline-prompts",
            "--tier",
            TIER,
            "--system",
            "cli-stub",
            "--task",
            "task1",
            "--max-chars",
            "50",
        ],
    )
    assert result.exit_code == 0, result.output

    prompt_path = (
        baseline_dir(TIER, "cli-stub", "task1", tmp_path) / "prompts" / "PMC12994130.txt"
    )
    text = prompt_path.read_text(encoding="utf-8")
    assert "NOTE: the text below was truncated" in text


def test_cli_rejects_unknown_task(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app

    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "emit-baseline-prompts",
            "--tier",
            TIER,
            "--system",
            "cli-stub",
            "--task",
            "task9",
        ],
    )
    assert result.exit_code == 1
