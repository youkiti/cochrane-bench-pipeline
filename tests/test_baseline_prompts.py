"""Unit tests for baseline/prompts.py's pure prompt-string builders."""

from __future__ import annotations

from cochrane_bench.baseline.inputs import Task1Input, Task2Input, Task3Input
from cochrane_bench.baseline.prompts import (
    build_task1_prompt,
    build_task2_prompt,
    build_task3_prompt,
)


def test_build_task1_prompt_embeds_text_schema_and_no_other_files_instruction():
    task_input = Task1Input(
        pmcid="PMC1",
        tier="cc-by",
        text="Types of studies: RCTs only.",
        truncated=False,
        source_char_count=27,
    )
    prompt = build_task1_prompt(task_input)
    assert "Types of studies: RCTs only." in prompt
    assert "do not use any" in prompt.lower() or "do not use any tool" in prompt.lower()
    assert "eligibility" in prompt
    assert '"objectives"' in prompt
    assert "search_strategies" in prompt
    assert "NOTE: the text below was truncated" not in prompt


def test_build_task1_prompt_shows_truncation_note_when_truncated():
    task_input = Task1Input(
        pmcid="PMC1", tier="cc-by", text="partial text", truncated=True, source_char_count=999
    )
    prompt = build_task1_prompt(task_input)
    assert "truncated" in prompt.lower()


def test_build_task2_prompt_embeds_eligibility_and_candidate_record():
    task_input = Task2Input(
        pmcid="PMC1",
        tier="cc-by",
        pmid="12345678",
        eligibility_text="Types of participants: adults with PPD.",
        title="A brexanolone trial",
        abstract="We randomised 200 participants to brexanolone or placebo.",
        truncated=False,
    )
    prompt = build_task2_prompt(task_input)
    assert "Types of participants: adults with PPD." in prompt
    assert "A brexanolone trial" in prompt
    assert "We randomised 200 participants" in prompt
    assert "12345678" in prompt
    assert '"label"' in prompt


def test_build_task3_prompt_asks_for_included_study_ids():
    task_input = Task3Input(
        pmcid="PMC1",
        tier="cc-by",
        text="Deligiannidis 2021 {published data only}",
        truncated=False,
        source_char_count=40,
    )
    prompt = build_task3_prompt(task_input)
    assert "included_study_ids" in prompt
    assert "Deligiannidis 2021" in prompt
    assert "do not" in prompt.lower()


def test_all_three_prompts_instruct_strict_json_only_response():
    t1 = build_task1_prompt(
        Task1Input(pmcid="P", tier="cc-by", text="x", truncated=False, source_char_count=1)
    )
    t2 = build_task2_prompt(
        Task2Input(
            pmcid="P",
            tier="cc-by",
            pmid="1",
            eligibility_text="x",
            title="x",
            abstract="x",
            truncated=False,
        )
    )
    t3 = build_task3_prompt(
        Task3Input(pmcid="P", tier="cc-by", text="x", truncated=False, source_char_count=1)
    )
    for prompt in (t1, t2, t3):
        assert "JSON" in prompt
        assert "code fence" in prompt.lower() or "fences" in prompt.lower()


def test_task1_prompt_design_criteria_schema():
    import json

    prompt = build_task1_prompt(Task1Input(
        pmcid="PMC1", tier="cc-by", text="Review", truncated=False, source_char_count=6,
    ))
    schema, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("{"):])
    keys = list(schema["eligibility"])
    assert keys[keys.index("inclusion_criteria_text") + 1:] == [
        "index_tests", "target_conditions", "reference_standards",
        "phenomena_of_interest", "settings",
    ]
    assert "only when the criteria have" in prompt
    assert 'otherwise use ""' in prompt
