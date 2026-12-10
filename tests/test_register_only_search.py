"""Synthetic tier fixtures for the register-only search side-file pipeline."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts/register_only_search"


def _load(name, filename):
    sys.path.insert(0, str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


candidates = _load("register_candidates", "candidates.py")
finalize = _load("register_finalize", "finalize.py")
QUOTE = "We searched the Cochrane COVID-19 Study Register."


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture(params=["cc-by", "cc-by-nc"])
def tier_data(tmp_path, monkeypatch, request):
    tier = request.param
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(finalize, 'overrides', lambda tier: {})
    rows = [
        {"pmcid": "PMC3", "search_strategies": [{"database": "PubMed"}]},
        {"pmcid": "PMC2", "search_strategies": [{"database": "Ovid medLINE"}]},
        {"pmcid": "PMC1", "search_strategies": []},
        {"pmcid": "PMC4", "search_strategies": [{"database": "Embase"}]},
    ]
    _write(tmp_path / f"data/processed/{tier}/gold/task1_protocol.jsonl",
           "\n".join(json.dumps(row) for row in rows))
    for row in rows:
        _write(tmp_path / f"data/raw/{tier}/pmc_xml/{row['pmcid']}.xml",
               f"<article><body><sec><title>Search methods</title><p>{QUOTE}</p></sec></body></article>")
    _write(tmp_path / f"data/raw/{tier}/pmc_supplementary/PMC1/review-searchStrategy.html",
           "<html><body><p>Supplementary search evidence.</p></body></html>")
    return tmp_path, tier


def _answer(root, tier, label, value=True, **changes):
    answer = dict(pmcid="PMC1", register_only=value, registers=["Cochrane COVID-19 Study Register"],
                  other_sources=["reference lists"], quote=QUOTE, note="Study register only.")
    answer.update(changes)
    path = root / f"work/{tier}/{label}/PMC1.json"
    _write(path, json.dumps(answer))
    return path


def _finalize(root, tier):
    finalize.main(["--tier", tier, "--reader-a", "a", "--reader-b", "b",
                   "--work-dir", str(root / "work"), "--out-dir", str(root / "reports")])
    return [json.loads(line) for line in
            (root / f"reports/{tier}/register_only_search.jsonl").read_text(encoding="utf-8").splitlines()]


def test_candidates_and_prompt(tier_data):
    root, tier = tier_data
    args = ["--tier", tier, "--work-dir", str(root / "work")]
    candidates.main(args)
    rows = [json.loads(line) for line in
            (root / f"work/{tier}/candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows == [{"pmcid": "PMC1", "gold_strategy_names": []},
                    {"pmcid": "PMC4", "gold_strategy_names": ["Embase"]}]
    path = root / f"work/{tier}/prompts/PMC1.txt"
    prompt = path.read_text(encoding="utf-8")
    assert candidates.c.DEFINITION in prompt
    assert QUOTE in prompt
    assert "Supplementary search evidence." in prompt
    assert candidates.c.source_text(tier, "PMC1") in prompt
    candidates.main(args)
    assert path.read_text(encoding="utf-8") == prompt
    path.write_text("different", encoding="utf-8")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        candidates.main(args)
    assert path.read_text(encoding="utf-8") == "different"


@pytest.mark.parametrize("value", [True, False])
def test_agreement_and_non_candidates(tier_data, value):
    root, tier = tier_data
    _answer(root, tier, "a", value)
    _answer(root, tier, "b", value, registers=["Different wording"])
    rows = _finalize(root, tier)
    assert [r["pmcid"] for r in rows] == ["PMC1", "PMC2", "PMC3", "PMC4"]
    assert rows[0]["status"] == "agreed"
    assert rows[0]["register_only"] is value
    assert rows[0]["readers"] == {"a": value, "b": value}
    assert rows[0]["quote"] == QUOTE
    assert rows[0]["registers"] == ["Cochrane COVID-19 Study Register"]
    assert rows[0]["other_sources"] == ["reference lists"]
    for row in rows[1:3]:
        assert row["status"] == "not_candidate"
        assert row["register_only"] is False
        assert row["basis"] == "gold has a MEDLINE/PubMed strategy"
    assert rows[3]["status"] == "needs_owner"


@pytest.mark.parametrize("problem", ["disagreement", "quote", "malformed", "missing", "type", "pmcid", "fields", "duplicate"])
def test_unresolved_readers(tier_data, problem):
    root, tier = tier_data
    _answer(root, tier, "a")
    path = _answer(root, tier, "b")
    if problem == "disagreement":
        _answer(root, tier, "b", False)
    elif problem == "quote":
        _answer(root, tier, "b", quote="Not in this review.")
    elif problem == "malformed":
        path.write_text("```json\n{}\n```", encoding="utf-8")
    elif problem == "missing":
        path.unlink()
    elif problem == "type":
        _answer(root, tier, "b", 1)
    elif problem == "pmcid":
        _answer(root, tier, "b", pmcid="PMC2")
    elif problem == "fields":
        _answer(root, tier, "b", extra="unexpected")
    else:
        path.write_text(path.read_text(encoding="utf-8").replace('"register_only": true',
                        '"register_only": false, "register_only": true'), encoding="utf-8")
    row = _finalize(root, tier)[0]
    assert row["status"] == "needs_owner"
    assert row["register_only"] is None
    assert row["readers"] == {"a": True, "b": False if problem == "disagreement" else None}


def test_normalized_quote(tier_data):
    root, tier = tier_data
    _answer(root, tier, "a", quote=QUOTE.replace("-", "–").replace(" ", "\n"))
    _answer(root, tier, "b")
    assert _finalize(root, tier)[0]["status"] == "agreed"


@pytest.mark.parametrize("with_quote", [False, True])
def test_override_applied_last(tier_data, monkeypatch, with_quote):
    root, tier = tier_data
    override = {"register_only": False, "adjudication": "Owner checked the printed strategy."}
    if with_quote:
        override["quote"] = QUOTE
    monkeypatch.setattr(finalize, 'overrides', lambda tier: {"PMC1": override, "PMC2": override})
    _answer(root, tier, "a")
    _answer(root, tier, "b")
    rows = _finalize(root, tier)
    for row in rows[:2]:
        assert row["status"] == "adjudicated"
        assert row["register_only"] is False
        assert row["basis"] == override["adjudication"]


def test_bad_override_quote_preserves_output(tier_data, monkeypatch):
    root, tier = tier_data
    path = root / f"reports/{tier}/register_only_search.jsonl"
    _write(path, "existing\n")
    monkeypatch.setattr(finalize, 'overrides', lambda tier: {
        "PMC1": {"register_only": True, "adjudication": "Owner decision", "quote": "invented"}})
    with pytest.raises(SystemExit, match="PMC1: override quote does not verify") as exc:
        _finalize(root, tier)
    assert exc.value.code
    assert path.read_text(encoding="utf-8") == "existing\n"
