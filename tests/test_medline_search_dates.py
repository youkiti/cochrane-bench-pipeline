"""Unit tests for scripts/medline_search_dates/ -- the packaged MEDLINE/PubMed
last-search-date audit pipeline (see that directory's README.md).

``scripts/`` is not a Python package, so its modules are loaded here via
``importlib`` directly from their file paths, with the scripts directory
itself pushed onto ``sys.path`` first (mirroring how the scripts import each
other -- e.g. ``finalize.py`` does ``import common as c``). All fixtures are
synthetic; nothing here touches ``data/``.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts" / "medline_search_dates"


def _load(name: str, filename: str):
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load("common", "common.py")
regex_compare = _load("regex_compare", "regex_compare.py")
finalize = _load("finalize", "finalize.py")
triage = _load("triage", "triage.py")
sweep = _load("sweep", "sweep.py")


@pytest.fixture(autouse=True)
def synthetic_overrides(monkeypatch):
    monkeypatch.setattr(finalize, "overrides", lambda tier: {})


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# common.parse_dates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("21 November 2022", [("2022-11-21", 3)]),
        ("March 02, 2023", [("2023-03-02", 3)]),
        ("December Week 5 2021", [("2021-12", 2)]),
        ("20220405", [("2022-04-05", 3)]),
    ],
)
def test_parse_dates(text, expected):
    assert common.parse_dates(text) == expected


# ---------------------------------------------------------------------------
# common.norm
# ---------------------------------------------------------------------------


def test_norm_dashes_quotes_and_bracket_padding():
    text = "en–dash “quotes” ( Appendix 2 )"
    assert common.norm(text) == 'en-dash "quotes" (Appendix 2)'


# ---------------------------------------------------------------------------
# regex_compare.latest / same_date
# ---------------------------------------------------------------------------


def test_latest_prefers_day_precision_in_same_month():
    cands = [
        {"date": "2022-02", "precision": 2},
        {"date": "2022-02-10", "precision": 3},
    ]
    best = regex_compare.latest(cands)
    assert best["date"] == "2022-02-10"


def test_latest_none_for_empty_candidates():
    assert regex_compare.latest([]) is None


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ("2022-02-10", "2022-02-10", "exact"),
        ("2022-02-10", "2022-02", "prefix"),
        ("2022-02", "2022-02-10", "prefix"),
        ("2022-02-10", "2022-03-01", "differ"),
        (None, "2022-02-10", "missing"),
        ("2022-02-10", None, "missing"),
        (None, None, "missing"),
    ],
)
def test_same_date(a, b, expected):
    assert regex_compare.same_date(a, b) == expected


# ---------------------------------------------------------------------------
# finalize.apply_row
# ---------------------------------------------------------------------------


def test_apply_row_override_date_pulls_quote_from_all_medline_dates():
    sonnet_row = {
        "pmcid": "PMCA",
        "status": "found",
        "medline_last_search_date": "2022-01-01",
        "quote": "an old January quote",
        "all_medline_dates": [
            {"date": "2022-01-01", "quote": "an old January quote"},
            {"date": "2022-06-15", "quote": "the real June search quote"},
        ],
    }
    override = {"medline_last_search_date": "2022-06-15"}
    srcs = {"pmc_xml/PMCA.xml": ["prefix text the real June search quote suffix text"]}

    result = finalize.apply_row(sonnet_row, override, srcs)

    assert result["medline_last_search_date"] == "2022-06-15"
    assert result["quote"] == "the real June search quote"
    assert result["quote_verified"] is True


def test_apply_row_incorporated_defaults_to_last_search_when_no_override():
    sonnet_row = {
        "pmcid": "PMCB",
        "status": "found",
        "medline_last_search_date": "2023-05-05",
        "quote": "the May search quote",
    }
    srcs = {"pmc_xml/PMCB.xml": ["prefix the May search quote suffix"]}

    result = finalize.apply_row(sonnet_row, {}, srcs)

    assert result["medline_last_incorporated_search_date"] == "2023-05-05"
    assert result["incorporated_quote"] == "the May search quote"
    assert result["incorporated_quote_verified"] is True
    assert result["adjudication"] == "sonnet accepted"
    assert result["needs_review"] is False


def test_apply_row_quote_verified_false_when_quote_absent_from_source():
    sonnet_row = {
        "pmcid": "PMCC",
        "status": "found",
        "medline_last_search_date": "2024-01-01",
        "quote": "a quote that appears nowhere in the source",
    }
    srcs = {"pmc_xml/PMCC.xml": ["completely unrelated review text"]}

    result = finalize.apply_row(sonnet_row, {}, srcs)

    assert result["quote_verified"] is False


def test_apply_row_incorporated_override_without_quote_pulls_from_all_medline_dates():
    """An override that sets ``medline_last_incorporated_search_date`` but not
    ``incorporated_quote`` (the shape several OVERRIDES entries use, e.g.
    cc-by PMC7098082, cc-by-nc PMC5621373) must have ``apply_row`` look the quote up in the
    sonnet row's own ``all_medline_dates`` for that date, then verify it
    against the review's own source text."""
    sonnet_row = {
        "pmcid": "PMCD",
        "status": "found",
        "medline_last_search_date": "2022-06-15",
        "quote": "the June search quote",
        "all_medline_dates": [
            {"date": "2022-06-15", "quote": "the June search quote"},
            {"date": "2021-01-09", "quote": "the earlier January search quote"},
        ],
    }
    override = {"medline_last_incorporated_search_date": "2021-01-09"}
    srcs = {"pmc_xml/PMCD.xml": ["prefix text the earlier January search quote suffix text"]}

    result = finalize.apply_row(sonnet_row, override, srcs)

    assert result["medline_last_incorporated_search_date"] == "2021-01-09"
    assert result["incorporated_quote"] == "the earlier January search quote"
    assert result["incorporated_quote_verified"] is True


def test_apply_row_incorporated_override_no_matching_all_medline_dates_entry():
    """When no ``all_medline_dates`` entry matches the overridden incorporated
    date (e.g. it wasn't one of Sonnet's own candidate dates), ``apply_row``
    must leave ``incorporated_quote`` as ``None`` rather than fabricate one,
    and ``incorporated_quote_verified`` must be ``False`` -- confirmed against
    the actual behavior of ``finalize.verified``, which treats a ``None``/
    empty quote as unverified rather than raising or returning ``None``."""
    sonnet_row = {
        "pmcid": "PMCE",
        "status": "found",
        "medline_last_search_date": "2022-06-15",
        "quote": "the June search quote",
        "all_medline_dates": [
            {"date": "2022-06-15", "quote": "the June search quote"},
        ],
    }
    override = {"medline_last_incorporated_search_date": "2021-01-09"}
    srcs = {"pmc_xml/PMCE.xml": ["prefix text the June search quote suffix text"]}

    result = finalize.apply_row(sonnet_row, override, srcs)

    assert result["medline_last_incorporated_search_date"] == "2021-01-09"
    assert result["incorporated_quote"] is None
    assert result["incorporated_quote_verified"] is False


# ---------------------------------------------------------------------------
# common.require_pmc_inputs / require_nonempty_file, and the CLI scripts that
# call them -- a missing or empty upstream input must fail loudly (SystemExit,
# non-zero) BEFORE any output file is opened, never write an empty/truncated
# result (codex review of PR #59, P2: a mistyped/missing --sonnet-dir tier
# used to make finalize.main() silently truncate the committed
# medline_last_search_date.jsonl report to empty while printing
# "UNVERIFIED: none").
# ---------------------------------------------------------------------------


def test_require_pmc_inputs_missing_dir_raises(tmp_path):
    with pytest.raises(SystemExit):
        common.require_pmc_inputs(tmp_path / "sonnet", ["cc-by"])


def test_require_pmc_inputs_empty_dir_raises(tmp_path):
    (tmp_path / "sonnet" / "cc-by").mkdir(parents=True)
    with pytest.raises(SystemExit):
        common.require_pmc_inputs(tmp_path / "sonnet", ["cc-by"])


def test_require_pmc_inputs_ok_when_pmc_json_present(tmp_path):
    d = tmp_path / "sonnet" / "cc-by"
    d.mkdir(parents=True)
    (d / "PMC1234567.json").write_text("{}", encoding="utf-8")
    common.require_pmc_inputs(tmp_path / "sonnet", ["cc-by"])  # must not raise


def test_finalize_main_missing_sonnet_dir_leaves_existing_output_unchanged(tmp_path):
    sonnet_dir = tmp_path / "sonnet"  # cc-by subdir never created
    out_dir = tmp_path / "reports"
    existing = out_dir / "cc-by" / "medline_last_search_date.jsonl"
    _write(existing, "PRE-EXISTING CONTENT\n")

    with pytest.raises(SystemExit) as exc_info:
        finalize.main(["--tier", "cc-by", "--sonnet-dir", str(sonnet_dir), "--out-dir", str(out_dir)])
    assert exc_info.value.code

    assert existing.read_text(encoding="utf-8") == "PRE-EXISTING CONTENT\n"


def test_finalize_main_empty_sonnet_dir_leaves_existing_output_unchanged(tmp_path):
    sonnet_dir = tmp_path / "sonnet"
    (sonnet_dir / "cc-by").mkdir(parents=True)  # exists but has no PMC*.json
    out_dir = tmp_path / "reports"
    existing = out_dir / "cc-by" / "medline_last_search_date.jsonl"
    _write(existing, "PRE-EXISTING CONTENT\n")

    with pytest.raises(SystemExit) as exc_info:
        finalize.main(["--tier", "cc-by", "--sonnet-dir", str(sonnet_dir), "--out-dir", str(out_dir)])
    assert exc_info.value.code

    assert existing.read_text(encoding="utf-8") == "PRE-EXISTING CONTENT\n"


def test_finalize_main_tier_all_one_tier_missing_leaves_both_outputs_unchanged(tmp_path):
    sonnet_dir = tmp_path / "sonnet"
    # cc-by-nc dir exists but is empty; cc-by dir is absent entirely.
    (sonnet_dir / "cc-by-nc").mkdir(parents=True)
    out_dir = tmp_path / "reports"
    existing_by = out_dir / "cc-by" / "medline_last_search_date.jsonl"
    existing_nc = out_dir / "cc-by-nc" / "medline_last_search_date.jsonl"
    _write(existing_by, "BY CONTENT\n")
    _write(existing_nc, "NC CONTENT\n")

    with pytest.raises(SystemExit) as exc_info:
        finalize.main(["--tier", "all", "--sonnet-dir", str(sonnet_dir), "--out-dir", str(out_dir)])
    assert exc_info.value.code

    assert existing_by.read_text(encoding="utf-8") == "BY CONTENT\n"
    assert existing_nc.read_text(encoding="utf-8") == "NC CONTENT\n"


def test_regex_compare_main_missing_sonnet_dir_writes_nothing(tmp_path):
    sonnet_dir = tmp_path / "sonnet"  # cc-by subdir never created
    work_dir = tmp_path / "work"
    existing = work_dir / "compare_cc-by.jsonl"
    _write(existing, "PRE-EXISTING CONTENT\n")

    with pytest.raises(SystemExit) as exc_info:
        regex_compare.main(["--tier", "cc-by", "--sonnet-dir", str(sonnet_dir), "--work-dir", str(work_dir)])
    assert exc_info.value.code

    assert existing.read_text(encoding="utf-8") == "PRE-EXISTING CONTENT\n"
    assert not (work_dir / "regex").exists()


def test_regex_compare_main_explicit_pmcids_bypasses_sonnet_dir_check(tmp_path, monkeypatch):
    """Explicit PMCIDs on the command line don't come from --sonnet-dir, so a
    missing/empty --sonnet-dir must not block them (only the "derive the
    review list from --sonnet-dir" path needs the guard)."""
    sonnet_dir = tmp_path / "sonnet"  # never created
    work_dir = tmp_path / "work"
    raw_dir = tmp_path / "data" / "raw" / "cc-by" / "pmc_xml"
    raw_dir.mkdir(parents=True)
    (raw_dir / "PMC1234567.xml").write_text("<p>no medline mention here</p>", encoding="utf-8")
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))

    regex_compare.main([
        "--tier", "cc-by", "PMC1234567",
        "--sonnet-dir", str(sonnet_dir), "--work-dir", str(work_dir),
    ])

    assert (work_dir / "compare_cc-by.jsonl").is_file()


def test_triage_main_missing_compare_file_writes_nothing(tmp_path):
    work_dir = tmp_path / "work"
    existing = work_dir / "triage_cc-by.txt"
    _write(existing, "PRE-EXISTING CONTENT\n")

    with pytest.raises(SystemExit) as exc_info:
        triage.main(["--tier", "cc-by", "--sonnet-dir", str(tmp_path / "sonnet"), "--work-dir", str(work_dir)])
    assert exc_info.value.code

    assert existing.read_text(encoding="utf-8") == "PRE-EXISTING CONTENT\n"


def test_triage_main_empty_compare_file_writes_nothing(tmp_path):
    work_dir = tmp_path / "work"
    existing = work_dir / "triage_cc-by.txt"
    _write(existing, "PRE-EXISTING CONTENT\n")
    _write(work_dir / "compare_cc-by.jsonl", "")  # exists but empty

    with pytest.raises(SystemExit) as exc_info:
        triage.main(["--tier", "cc-by", "--sonnet-dir", str(tmp_path / "sonnet"), "--work-dir", str(work_dir)])
    assert exc_info.value.code

    assert existing.read_text(encoding="utf-8") == "PRE-EXISTING CONTENT\n"


def test_sweep_main_missing_sonnet_dir_leaves_existing_output_unchanged(tmp_path):
    sonnet_dir = tmp_path / "sonnet"  # cc-by/cc-by-nc subdirs never created
    work_dir = tmp_path / "work"
    existing = work_dir / "sweep.txt"
    _write(existing, "PRE-EXISTING CONTENT\n")

    with pytest.raises(SystemExit) as exc_info:
        sweep.main(["--tier", "all", "--sonnet-dir", str(sonnet_dir), "--work-dir", str(work_dir)])
    assert exc_info.value.code

    assert existing.read_text(encoding="utf-8") == "PRE-EXISTING CONTENT\n"
