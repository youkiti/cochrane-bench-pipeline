"""Synthetic, offline machine-review gates and persistence tests."""

import json
import os
import re

import pytest
from typer.testing import CliRunner

from cochrane_bench.cli.main import app
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.eval import machine_review as machine
from cochrane_bench.eval.audit_worklist import gold_hashes
from cochrane_bench.eval.gold_review import load_verdict, save_verdict, verdict_path
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    CharacteristicsRow, EligibilityCriteria, ExcludedStudyReason, GoldReviewVerdict,
    ReviewDocument, SearchStrategy, StudyReference, Task1Gold, Task2Gold, Task3Gold, TaskVerdict,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES

TIER = "cc-by"


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def population(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    paths = tier_paths(TIER)
    rows = {
        "task1": Task1Gold(pmcid="PMC1", tier=TIER, objectives="Evaluate treatment",
                           eligibility=EligibilityCriteria(types_of_studies="Trials",
                               types_of_participants="Adults", types_of_interventions="Treatment",
                               types_of_outcomes="Mortality"),
                           search_strategies=[SearchStrategy(database="MEDLINE", lines=["1 trial*"])]),
        "task2": Task2Gold(pmcid="PMC1", tier=TIER, included_pmids=["1"],
                           pmid_to_study_id={"1": ["smith 2020"]},
                           excluded_reasons=[ExcludedStudyReason(study_id="Jones 2021", reason="Wrong design")]),
        "task3": Task3Gold(pmcid="PMC1", tier=TIER, included_study_ids=["Smith 2020"],
                           rows=[CharacteristicsRow(study_id="Smith 2020", methods="Trial")]),
    }
    for task, row in rows.items():
        write_jsonl(paths["gold"] / GOLD_FILES[task], [row])
    parsed = ReviewDocument(pmcid="PMC1", tier=TIER,
                            included_studies=[StudyReference(study_id="Smith 2020")],
                            excluded_studies=[StudyReference(study_id="Jones 2021")])
    put(paths["parsed"] / "PMC1.json", parsed.model_dump_json())
    put(paths["raw"] / "PMC1.xml", "<article><body><sec><title>Objectives</title>"
        "<p>Evaluate treatment</p><p>Source evidence — adult trials.</p></sec></body></article>")
    return tmp_path, rows


def change(population, task, **updates):
    root, rows = population
    rows[task] = rows[task].model_copy(update=updates)
    write_jsonl(tier_paths(TIER, root)["gold"] / GOLD_FILES[task], [rows[task]])


def old_verdict(task="task2", gold_hash="old", status="needs_fix", reviewer="片岡", **kwargs):
    return TaskVerdict(task=task, gold_hash=gold_hash, status=status, reviewer=reviewer,
                       reviewed_at="old-task-time", note="旧 note\nsecond line", **kwargs)


def save(*verdicts):
    save_verdict(GoldReviewVerdict(pmcid="PMC1", tier=TIER, reviewer="file-human",
                                  overall_note="file note", verdicts=list(verdicts)), reviewed_at="old-file-time")


def answer(**updates):
    data = dict(pmcid="PMC1", verdict="ok", issues=[], note="Compared all fields")
    data.update(updates)
    return data


def issue(quote="Source evidence - ADULT trials."):
    return dict(field="objectives", problem="Missing text", evidence_quote=quote)


def reader(label, data=None):
    machine.emit_task1_review_prompts(TIER, label)
    put(machine._reader_dir(TIER, label) / "responses" / "PMC1.json", json.dumps(data or answer()))
    return machine.ingest_task1_review_responses(TIER, label)


def test_clean_and_label_conflict(population):
    assert machine.task1_lint_failures(TIER) == {"PMC1": []}
    assert machine.task23_check_failures(TIER) == {("PMC1", "task2"): [], ("PMC1", "task3"): []}
    change(population, "task2", pmid_to_study_id={"1": ["smith 2020", "extra conflicting label"]})
    assert machine.task23_check_failures(TIER)["PMC1", "task2"] == []


@pytest.mark.parametrize("task,updates,rule", [
    ("task2", {"needs_review": True}, "t2_needs_review"),
    ("task2", {"included_pmids": [], "included_without_pmid": []}, "t2_no_included"),
    ("task2", {"pmid_to_study_id": {}}, "t2_parsed_included_missing"),
    ("task2", {"excluded_reasons": []}, "t2_parsed_excluded_missing"),
    ("task3", {"needs_review": True}, "t3_needs_review"),
    ("task3", {"rows": []}, "t3_empty"),
    ("task3", {"included_study_ids": ["Smith 2020", "Smith 2020"]}, "t3_rows_ids_mismatch"),
    ("task3", {"included_study_ids": ["Other 2020"]}, "t3_parsed_mismatch"),
    ("task3", {"rows": [CharacteristicsRow(study_id="Smith 2020", ref_id="ref", raw_fields={"Design": "  "})]}, "t3_blank_row"),
])
def test_consistency_rule(population, task, updates, rule):
    assert rule not in machine.task23_check_failures(TIER)["PMC1", task]
    change(population, task, **updates)
    assert rule in machine.task23_check_failures(TIER)["PMC1", task]


def test_priority_for_both_tasks(population):
    path = tier_paths(TIER)["parsed"] / "PMC1.json"
    parsed = ReviewDocument.model_validate_json(path.read_text(encoding="utf-8"))
    parsed.parse_warnings = ["search-gap: missing"]
    put(path, parsed.model_dump_json())
    failures = machine.task23_check_failures(TIER)
    assert all("priority_warnings" in failures["PMC1", t] for t in ("task2", "task3"))


def test_normalization_and_raw_values(population):
    change(population, "task2", included_pmids=[], included_without_pmid=["  SMITH 2020 "])
    change(population, "task3", rows=[CharacteristicsRow(study_id="Smith 2020", raw_fields={"Design": "Trial"})])
    assert all(not failures for failures in machine.task23_check_failures(TIER).values())
    change(population, "task3", rows=[CharacteristicsRow(study_id="SMITH 2020", methods="Trial")])
    assert machine.task23_check_failures(TIER)["PMC1", "task3"] == ["t3_rows_ids_mismatch"]


@pytest.mark.parametrize("updates,rule", [
    ({"needs_review": True}, "t1_needs_review"),
    ({"objectives": " \n"}, "t1_no_objectives"),
    ({"search_strategies": []}, "t1_no_strategies"),
    ({"search_strategies": [SearchStrategy(database="", lines=["1 trial*"])]}, "t1_unnamed_database"),
    ({"search_strategies": [SearchStrategy(database="MEDLINE", lines=["Search date: June 2020"])]}, "t1_metadata_line"),
    ({"search_strategies": [SearchStrategy(database="MEDLINE", lines=["  "])]}, "t1_empty_strategy"),
    ({"search_strategies": [SearchStrategy(database="MEDLINE", lines=["1 trial*"])] * 2}, "t1_duplicate_strategy"),
    ({"eligibility": EligibilityCriteria()}, "t1_missing_eligibility"),
])
def test_lint_rule(population, updates, rule):
    assert machine.task1_lint_failures(TIER)["PMC1"] == []
    change(population, "task1", **updates)
    assert rule in machine.task1_lint_failures(TIER)["PMC1"]


@pytest.mark.parametrize("database", [" ", " UnKnOwN ", "Date: 26 May 2016"])
@pytest.mark.parametrize("known_database", [None, "Embase", "MEDLINE", "PubMed",
                                          "Appendix 2. MEDLINE (Ovid) search strategy"])
def test_unnamed_variants(population, database, known_database):
    strategies = [SearchStrategy(database=database, lines=["1 trial*"])]
    if known_database is not None:
        strategies.append(SearchStrategy(database=known_database, lines=["1 trial*"]))
    change(population, "task1", search_strategies=strategies)
    assert ("t1_unnamed_database" in machine.task1_lint_failures(TIER)["PMC1"]) == (
        known_database in (None, "Embase"))


@pytest.mark.parametrize("database,in_scope", [("Embase", False), ("ClinicalTrials.gov", False),
    ("medline", True), ("pUbMeD", True), ("Appendix 2. MEDLINE (Ovid) search strategy", True)])
@pytest.mark.parametrize("lines,copies,rule", [
    (["Search date: June 2020"], 1, "t1_metadata_line"),
    ([], 1, "t1_empty_strategy"),
    (["  "], 1, "t1_empty_strategy"),
    (["1 trial*"], 2, "t1_duplicate_strategy"),
])
def test_strategy_lint_scope(population, database, in_scope, lines, copies, rule):
    strategies = [SearchStrategy(database=database, lines=lines)] * copies
    change(population, "task1", search_strategies=strategies)
    assert machine.task1_lint_failures(TIER)["PMC1"] == ([rule] if in_scope else [])


@pytest.mark.parametrize("line", ["Interface - EBSCO", "Indexes=SCI-EXPANDED", "Search Strategy:"])
def test_metadata_predicates(population, line):
    change(population, "task1", search_strategies=[SearchStrategy(database="MEDLINE", lines=[line])])
    assert "t1_metadata_line" in machine.task1_lint_failures(TIER)["PMC1"]


@pytest.mark.parametrize("field", ["types_of_studies", "types_of_participants", "types_of_interventions", "types_of_outcomes"])
def test_eligibility_fields(population, field):
    eligibility = population[1]["task1"].eligibility.model_copy(update={field: " "})
    change(population, "task1", eligibility=eligibility)
    assert "t1_missing_eligibility" in machine.task1_lint_failures(TIER)["PMC1"]
    eligibility.other_criteria = "Index tests: Diagnostic test; Target conditions: Disease"
    change(population, "task1", eligibility=eligibility)
    assert ("t1_missing_eligibility" in machine.task1_lint_failures(TIER)["PMC1"]) == (
        field in ("types_of_studies", "types_of_participants"))


@pytest.mark.parametrize("other_criteria", [" ", "Phenomena of interest: Treatment experiences"])
def test_other_criteria_substitutes_for_interventions_and_outcomes(population, other_criteria):
    eligibility = population[1]["task1"].eligibility.model_copy(update={
        "types_of_interventions": " ", "types_of_outcomes": " ", "other_criteria": other_criteria})
    change(population, "task1", eligibility=eligibility)
    assert ("t1_missing_eligibility" in machine.task1_lint_failures(TIER)["PMC1"]) == (
        not other_criteria.strip())


@pytest.mark.parametrize("reviewer", ["human", "machine:consistency-v1"])
@pytest.mark.parametrize("status", ["ok", "needs_fix", "unsure"])
def test_fresh_never_touched(population, reviewer, status):
    hashes = gold_hashes(TIER)["PMC1"]
    save(*(old_verdict(t, hashes[t], status, reviewer) for t in machine.TASKS))
    path = verdict_path(TIER, "PMC1")
    before = path.read_bytes(), path.stat().st_mtime_ns
    result = machine.apply_machine_verdicts(TIER)
    assert result.counts["skipped_fresh"] == dict.fromkeys(machine.TASKS, 1)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def task_bytes(path, task):
    content = path.read_bytes()
    return re.search(rb'    \{\s*"task": "' + task.encode() + rb'".*?\n    \}', content, re.S).group()


def test_stale_replacement_preserves_other_tasks_and_file(population):
    hashes = gold_hashes(TIER)["PMC1"]
    save(old_verdict("task1", hashes["task1"]),
         old_verdict(carried_forward_from_gold_hash="even-older", carried_forward_at="past"),
         old_verdict("task3", hashes["task3"]))
    path = verdict_path(TIER, "PMC1")
    before = {t: task_bytes(path, t) for t in ("task1", "task3")}
    result = machine.apply_machine_verdicts(TIER)
    verdict = load_verdict(TIER, "PMC1")
    assert (verdict.reviewer, verdict.reviewed_at, verdict.overall_note) == ("file-human", "old-file-time", "file note")
    task = next(v for v in verdict.verdicts if v.task == "task2")
    assert task.status == "ok"
    assert task.reviewer == "machine:consistency-v1"
    assert task.gold_hash == hashes["task2"]
    assert "replaces stale verdict: needs_fix by 片岡: 旧 note\nsecond line" in task.note
    assert task.carried_forward_from_gold_hash == task.carried_forward_at == ""
    assert result.counts["replaced_stale"]["needs_fix"] == 1
    for name, raw in before.items():
        assert task_bytes(path, name) == raw


def test_dry_run_and_new_file(population):
    result = machine.plan_machine_verdicts(TIER)
    assert not verdict_path(TIER, "PMC1").exists()
    queue = read_jsonl(machine.machine_review_dir(TIER) / "human_queue.jsonl", machine.HumanQueueRow)
    assert len(queue) == 1 and queue[0].task == "task1"
    assert result.counts["machine_ok"] == {"task1": 0, "task2": 1, "task3": 1}
    machine.apply_machine_verdicts(TIER)
    verdict = load_verdict(TIER, "PMC1")
    assert verdict.reviewer == "machine"
    assert all(v.reviewed_at == verdict.reviewed_at for v in verdict.verdicts)


@pytest.mark.parametrize("mode", ["ok", "needs_fix", "stale", "missing", "lint"])
def test_task1_two_reader_gates(population, mode):
    machine.freeze_task1_review(TIER)
    reader("a")
    if mode != "missing":
        reader("b", answer(verdict="needs_fix", issues=[issue()]) if mode == "needs_fix" else answer())
    if mode == "stale":
        change(population, "task1", objectives="Changed objectives")
    if mode == "lint":
        change(population, "task1", objectives="")
    result = machine.apply_machine_verdicts(TIER, "a", "b")
    assert result.counts["machine_ok"]["task1"] == (mode == "ok")
    if mode == "ok":
        assert load_verdict(TIER, "PMC1").verdicts[0].reviewer == "machine:lint+2reader-v1(a,b)"
    else:
        row = next(r for r in result.human_queue if r.task == "task1")
        expected = {"needs_fix": "reader_needs_fix:b", "missing": "reader_missing:b",
                    "stale": "stale_frozen_hash", "lint": "t1_no_objectives"}[mode]
        assert expected in row.reasons
        if mode == "needs_fix":
            details = next(r for r in row.reasons if isinstance(r, dict) and r["reader"] == "b")
            assert details["issues"][0]["quote_verified"]


def test_identical_readers_rejected(population):
    with pytest.raises(ValueError, match="different readers"):
        machine.plan_machine_verdicts(TIER, "a", "a")


@pytest.mark.parametrize("raw", ["{bad", json.dumps(answer(pmcid="PMC2")),
                                  json.dumps(answer(issues=[issue()])),
                                  json.dumps(answer(verdict="needs_fix")),
                                  json.dumps(answer(extra="forbidden")), json.dumps(answer(pmcid=1))])
def test_ingest_abstains(population, raw):
    machine.freeze_task1_review(TIER)
    reader("a")
    directory = machine._reader_dir(TIER, "a")
    put(directory / "responses" / "PMC1.json", raw)
    counts = machine.ingest_task1_review_responses(TIER, "a")
    assert counts["abstained"] == 1 and counts["judged"] == 0
    assert read_jsonl(directory / "judgments.jsonl", machine.Judgment) == []
    assert len(read_jsonl(directory / "abstentions.jsonl", machine.Abstention)) == 1


@pytest.mark.parametrize("quote,verified", [("Source evidence - ADULT trials.", True),
                                           ("Evaluate treatment", True), ("MEDLINE", True),
                                           ("absent quote", False), (" ", False)])
def test_quote_verification(population, quote, verified):
    machine.freeze_task1_review(TIER)
    reader("a", answer(verdict="needs_fix", issues=[issue(quote)]))
    judgment = read_jsonl(machine._reader_dir(TIER, "a") / "judgments.jsonl", machine.Judgment)[0]
    assert judgment.issues[0].quote_verified is verified


def test_freeze_population_and_override(population):
    save(old_verdict("task1", gold_hashes(TIER)["PMC1"]["task1"]))
    assert machine.freeze_task1_review(TIER)["rows"] == 0
    path = machine.machine_review_dir(TIER) / "task1" / "frozen.jsonl"
    with pytest.raises(FileExistsError):
        machine.freeze_task1_review(TIER)
    path.unlink()
    change(population, "task1", objectives="")
    assert machine.freeze_task1_review(TIER)["rows"] == 0
    path.unlink()
    assert machine.freeze_task1_review(TIER, ["PMC1", "PMC999"])["rows"] == 1
    frozen = machine._frozen(TIER)[0]
    assert frozen.gold == population[1]["task1"].model_dump(mode="json")
    assert not frozen.truncated and "Source evidence" in frozen.source_text


def test_freeze_stale_and_full_source(population):
    save(old_verdict("task1"))
    raw = tier_paths(TIER)["raw"] / "PMC1.xml"
    put(raw, "<article><body><p>" + "Full text " * 20000 + "TAIL</p></body></article>")
    assert machine.freeze_task1_review(TIER)["rows"] == 1
    row = machine._frozen(TIER)[0]
    assert not row.truncated and "TAIL" in row.source_text


def test_emitted_prompt_states_gold_scope(population):
    machine.freeze_task1_review(TIER)
    assert machine.emit_task1_review_prompts(TIER, "a")["written"] == 1
    prompt = (machine._reader_dir(TIER, "a") / "prompts" / "PMC1.txt").read_text(encoding="utf-8")
    assert "MEDLINE" in prompt
    assert "Strategies for every other database are out of scope" in prompt
    assert "are present, how they are named, or what they contain" in prompt
    assert "A trailing hit count" in prompt
    assert "eligibility.other_criteria" in prompt
    assert "single run-on line" in prompt


def test_emit_resume_and_conflict(population):
    machine.freeze_task1_review(TIER)
    assert machine.emit_task1_review_prompts(TIER, "a")["written"] == 1
    assert machine.emit_task1_review_prompts(TIER, "a")["unchanged"] == 1
    directory = machine._reader_dir(TIER, "a")
    prompt = directory / "prompts" / "PMC1.txt"
    prompt.unlink()
    assert machine.emit_task1_review_prompts(TIER, "a")["written"] == 1
    put(prompt, "conflict")
    assert machine.emit_task1_review_prompts(TIER, "a")["conflicting"] == 1
    with pytest.raises(ValueError, match="prompt differs"):
        machine.ingest_task1_review_responses(TIER, "a")
    plan = read_jsonl(directory / "chunks.jsonl", machine.PromptChunk)
    plan[0].gold_hash = "changed"
    write_jsonl(directory / "chunks.jsonl", plan)
    assert machine.emit_task1_review_prompts(TIER, "a")["conflicting"] == 1


@pytest.mark.parametrize("label", ["..", ".", "reader.", "../escape", "a/b"])
def test_reader_path_validation(population, label):
    with pytest.raises(ValueError):
        machine.emit_task1_review_prompts(TIER, label)


@pytest.mark.parametrize("updates", [{"pmcid": "PMC2"}, {"tier": "cc-by-nc"}])
def test_identity_mismatch_never_writes(population, updates):
    save(old_verdict())
    path = verdict_path(TIER, "PMC1")
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(updates)
    put(path, json.dumps(data))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="identity mismatch"):
        machine.apply_machine_verdicts(TIER)
    assert path.read_bytes() == before
    assert not verdict_path("cc-by-nc", "PMC1").exists()
    assert not verdict_path(TIER, "PMC2").exists()


def test_root_override_restored(population, tmp_path, monkeypatch):
    root = population[0]
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path / "elsewhere"))
    result = machine.apply_machine_verdicts(TIER, root=root)
    assert result.counts["machine_ok"]["task2"] == 1
    assert os.environ["COCHRANE_BENCH_DATA_ROOT"] == str(tmp_path / "elsewhere")
    assert (tier_paths(TIER, root)["gold_review"] / "PMC1.json").exists()
    assert not tier_paths(TIER)["gold_review"].exists()


def test_queue_carries_previous_verdict(population):
    save(old_verdict("task1"))
    row = machine.plan_machine_verdicts(TIER).human_queue[0]
    assert (row.existing_status, row.existing_reviewer, row.existing_note) == ("needs_fix", "片岡", "旧 note\nsecond line")


def test_cli_pipeline(population):
    runner = CliRunner()
    for args in (["freeze-task1-review", "--tier", TIER],
                 ["emit-task1-review-prompts", "--tier", TIER, "--reader", "a"],
                 ["ingest-task1-review-responses", "--tier", TIER, "--reader", "a"],
                 ["apply-machine-verdicts", "--tier", TIER]):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
    assert not verdict_path(TIER, "PMC1").exists()
    result = runner.invoke(app, ["apply-machine-verdicts", "--tier", TIER, "--apply"])
    assert result.exit_code == 0, result.output
    assert verdict_path(TIER, "PMC1").exists()


@pytest.mark.parametrize("command,extras", [("freeze-task1-review", []),
    ("emit-task1-review-prompts", ["--reader", "a"]),
    ("ingest-task1-review-responses", ["--reader", "a"]), ("apply-machine-verdicts", [])])
def test_cli_single_tier(population, command, extras):
    result = CliRunner().invoke(app, [command, "--tier", "all", *extras])
    assert result.exit_code == 1 and "must be cc-by or cc-by-nc" in result.output


@pytest.mark.parametrize("field", [
    "index_tests", "target_conditions", "reference_standards",
    "phenomena_of_interest", "settings",
])
@pytest.mark.parametrize("text", [" ", "Criteria prose"])
def test_design_criteria_substitute_for_interventions_and_outcomes(population, field, text):
    eligibility = population[1]["task1"].eligibility.model_copy(update={
        "types_of_interventions": "", "types_of_outcomes": "", field: text,
    })
    change(population, "task1", eligibility=eligibility)
    assert ("t1_missing_eligibility" in machine.task1_lint_failures(TIER)["PMC1"]) == (
        not text.strip())
