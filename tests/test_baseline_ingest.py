"""Unit tests for baseline/ingest.py's pure response-parsing functions and
the call_llm injection point. Fully offline -- no LLM/network call anywhere
in this file."""

from __future__ import annotations

import json

import pytest

from cochrane_bench.baseline.ingest import (
    call_llm,
    parse_task1_response,
    parse_task2_response,
    parse_task3_response,
)
from cochrane_bench.schemas import Task1Gold, Task3Gold


# ---------------------------------------------------------------------------
# parse_task1_response
# ---------------------------------------------------------------------------
def test_parse_task1_response_valid_json():
    raw = json.dumps(
        {
            "objectives": "Assess treatment benefits",
            "eligibility": {
                "types_of_studies": "RCTs only",
                "types_of_participants": "Adults with PPD",
            },
            "search_strategies": [
                {"database": "MEDLINE", "lines": ["#1 brexanolone"], "raw_text": ""}
            ],
        }
    )
    pred, reason = parse_task1_response(raw, "PMC1", "cc-by")
    assert reason is None
    assert isinstance(pred, Task1Gold)
    assert pred.pmcid == "PMC1"
    assert pred.tier == "cc-by"
    assert pred.objectives == "Assess treatment benefits"
    assert pred.eligibility.types_of_studies == "RCTs only"
    assert pred.search_strategies[0].database == "MEDLINE"
    assert pred.search_strategies[0].lines == ["#1 brexanolone"]


def test_parse_task1_response_strips_markdown_json_fence():
    raw = "```json\n" + json.dumps({"eligibility": {}, "search_strategies": []}) + "\n```"
    pred, reason = parse_task1_response(raw, "PMC1", "cc-by")
    assert reason is None
    assert pred is not None


def test_parse_task1_response_invalid_json_abstains_with_reason():
    pred, reason = parse_task1_response("not json at all {{{", "PMC1", "cc-by")
    assert pred is None
    assert reason is not None
    assert "invalid_json" in reason


def test_parse_task1_response_non_object_json_abstains():
    pred, reason = parse_task1_response("[1, 2, 3]", "PMC1", "cc-by")
    assert pred is None
    assert "not a JSON object" in reason


def test_parse_task1_response_bad_schema_abstains():
    raw = json.dumps({"eligibility": "not a dict", "search_strategies": []})
    pred, reason = parse_task1_response(raw, "PMC1", "cc-by")
    assert pred is None
    assert "schema_validation_failed" in reason


@pytest.mark.parametrize("data", [{}, {"objectives": None}])
def test_parse_task1_response_empty_objectives(data):
    pred, reason = parse_task1_response(json.dumps(data), "PMC1", "cc-by")
    assert reason is None
    assert pred.objectives == ""


@pytest.mark.parametrize("objectives", [42, [], {}, False])
def test_parse_task1_response_non_string_objectives_abstains(objectives):
    raw = json.dumps({"objectives": objectives})
    pred, reason = parse_task1_response(raw, "PMC1", "cc-by")
    assert pred is None
    assert reason.startswith("schema_validation_failed:")


# ---------------------------------------------------------------------------
# parse_task2_response
# ---------------------------------------------------------------------------
def test_parse_task2_response_valid_included():
    raw = json.dumps({"label": "included"})
    pred, reason = parse_task2_response(raw, "12345678", "Title X", "Abstract Y")
    assert reason is None
    assert pred.pmid == "12345678"
    assert pred.title == "Title X"
    assert pred.abstract == "Abstract Y"
    assert pred.label == "included"
    assert pred.exclusion_reason == ""  # baseline never fills this in (see module docstring)


def test_parse_task2_response_valid_excluded():
    raw = json.dumps({"label": "excluded"})
    pred, reason = parse_task2_response(raw, "1", "t", "a")
    assert reason is None
    assert pred.label == "excluded"


def test_parse_task2_response_invalid_label_abstains():
    raw = json.dumps({"label": "maybe"})
    pred, reason = parse_task2_response(raw, "1", "t", "a")
    assert pred is None
    assert "invalid_label" in reason


def test_parse_task2_response_invalid_json_abstains():
    pred, reason = parse_task2_response("{not json", "1", "t", "a")
    assert pred is None
    assert "invalid_json" in reason


# ---------------------------------------------------------------------------
# parse_task3_response
# ---------------------------------------------------------------------------
def test_parse_task3_response_valid():
    raw = json.dumps({"included_study_ids": ["Smith 2020", "Jones 2019"]})
    pred, reason = parse_task3_response(raw, "PMC1", "cc-by")
    assert reason is None
    assert isinstance(pred, Task3Gold)
    assert pred.included_study_ids == ["Smith 2020", "Jones 2019"]
    assert pred.extraction_schema == []
    assert pred.rows == []


def test_parse_task3_response_missing_key_abstains():
    raw = json.dumps({"something_else": []})
    pred, reason = parse_task3_response(raw, "PMC1", "cc-by")
    assert pred is None
    assert "invalid included_study_ids" in reason


def test_parse_task3_response_non_string_list_abstains():
    raw = json.dumps({"included_study_ids": ["Smith 2020", 123]})
    pred, reason = parse_task3_response(raw, "PMC1", "cc-by")
    assert pred is None
    assert "invalid included_study_ids" in reason


# ---------------------------------------------------------------------------
# call_llm injection point (acceptance criterion 7)
# ---------------------------------------------------------------------------
def test_call_llm_delegates_to_injected_call_fn():
    seen_prompts = []

    def fake_call_fn(prompt: str) -> str:
        seen_prompts.append(prompt)
        return '{"label": "included"}'

    result = call_llm("some prompt text", fake_call_fn)
    assert result == '{"label": "included"}'
    assert seen_prompts == ["some prompt text"]


def test_task1_keeps_design_criteria():
    eligibility = {field: f"Prose for {field}" for field in (
        "index_tests", "target_conditions", "reference_standards",
        "phenomena_of_interest", "settings",
    )}
    pred, reason = parse_task1_response(json.dumps({"eligibility": eligibility}), "PMC1", "cc-by")
    assert reason is None
    for field, value in eligibility.items():
        assert getattr(pred.eligibility, field) == value
