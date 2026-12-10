"""Offline tests for the numeric baseline harness and the reference check."""

from __future__ import annotations

import hashlib
import json
import sys
from argparse import Namespace
from decimal import Decimal
from pathlib import Path

import pytest
from lxml import etree

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts/numeric_baseline"
sys.path.insert(0, str(SCRIPTS_DIR))
import numeric_baseline as nb  # noqa: E402
import reference_check as rc  # noqa: E402


@pytest.fixture(autouse=True)
def synthetic_timing_rules(monkeypatch):
    monkeypatch.setattr(nb, "review_timing_rules", lambda tier: {})

REPORT_FILE = "report_PMC10.txt"
SENTENCE = "At six months 21 of 100 events were seen in the treatment group."
TABLE_ROW = "Events | 21/100 | 15/100"
INVENTED = "Totally invented passage that no report prints"
XML = (
    "<article><body><sec><title>Results</title>"
    f"<p>{SENTENCE}</p>"
    "<table-wrap><label>Table 1</label><caption><p>Events</p></caption><table><tbody>"
    "<tr><td>Outcome</td><td>Treatment</td><td>Control</td></tr>"
    "<tr><td>Events</td><td>21/100</td><td>15/100</td></tr>"
    "</tbody></table></table-wrap></sec></body></article>"
)


def rows_of(xml: str) -> list[list[str]]:
    return nb.expand_rows(etree.fromstring(xml))


# ---------------------------------------------------------------- table expansion


def test_expand_rows_rowspan_and_colspan_header():
    rows = rows_of(
        "<table-wrap><table><thead>"
        '<tr><th rowspan="2">Out</th><th colspan="2">Arm</th></tr>'
        "<tr><th>A</th><th>B</th></tr></thead></table></table-wrap>")
    assert rows == [["Out", "Arm", "Arm"], ["Out", "A", "B"]]


def test_expand_rows_rowspan_covers_only_the_next_row_whatever_its_length():
    rows = rows_of(
        "<table-wrap><table><tbody>"
        '<tr><td>a</td><td>b</td><td>c</td><td rowspan="2">X</td></tr>'
        "<tr><td>p</td><td>q</td></tr>"
        "<tr><td>1</td><td>2</td><td>3</td><td>4</td></tr>"
        "</tbody></table></table-wrap>")
    assert rows[1] == ["p", "q"]
    assert rows[2] == ["1", "2", "3", "4"]


def test_expand_rows_spans_do_not_leak_into_a_second_table_or_section():
    rows = rows_of(
        "<table-wrap>"
        '<table><tbody><tr><td rowspan="3">Z</td><td>a</td></tr></tbody></table>'
        "<table><tbody><tr><td>b</td><td>c</td></tr></tbody></table></table-wrap>")
    assert rows == [["Z", "a"], ["b", "c"]]
    rows = rows_of(
        "<table-wrap><table>"
        '<thead><tr><th rowspan="3">H</th><th>x</th></tr></thead>'
        "<tbody><tr><td>b</td><td>c</td></tr></tbody></table></table-wrap>")
    assert rows == [["H", "x"], ["b", "c"]]


def test_expand_rows_does_not_emit_a_nested_tables_rows():
    rows = rows_of(
        "<table-wrap><table><tbody><tr><td>outer<table><tbody><tr><td>inner</td></tr>"
        "</tbody></table></td><td>x</td></tr></tbody></table></table-wrap>")
    assert len(rows) == 1
    assert rows[0][1] == "x"


# ---------------------------------------------------------------- number parsing


def test_to_decimal_accepts_plain_numbers_and_rejects_the_rest():
    assert nb.to_decimal("12·5") == Decimal("12.5")
    assert nb.to_decimal("1,234") == Decimal("1234")
    assert nb.to_decimal("\u22123.5") == Decimal("-3.5")
    assert nb.to_decimal("292.0") == Decimal("292.0")
    for bad in ("1_000", "1e3", "Infinity", "NaN", "12%", "<0.001", "21 (30%)", "", None, True):
        assert nb.to_decimal(bad) is None


def test_text_numbers_thousands_and_middle_dot():
    assert nb.text_numbers("12·5") == {Decimal("12.5")}
    assert nb.text_numbers("1,234") == {Decimal("1234")}
    assert nb.text_numbers("12,345.6") == {Decimal("12345.6")}
    assert nb.text_numbers("1998,2001") == {Decimal("1998"), Decimal("2001")}
    both = nb.text_numbers("(n=150,150)")
    assert Decimal("150") in both


def test_rounds_to_and_count_fields_never_round():
    assert nb.rounds_to(Decimal("6.43"), Decimal("6.4"))
    assert not nb.rounds_to(Decimal("6.46"), Decimal("6.4"))
    assert nb.matches("experimental_mean", Decimal("6.43"), Decimal("6.4"))
    assert not nb.matches("experimental_cases", Decimal("21.2"), Decimal("21.0"))
    assert nb.matches("experimental_cases", Decimal("21"), Decimal("21.0"))


# ---------------------------------------------------------------- fixtures


def make_item(row_id, name, fields, footnotes=None):
    item = {"row_id": row_id, "study": "Example 2020", "data_type": "dichotomous",
            "analysis_name": name, "experimental_group_label": "Treatment",
            "control_group_label": "Control", "fields": fields}
    if footnotes is not None:
        item["footnotes"] = footnotes
    return item


def make_data(tmp_path: Path) -> Path:
    xml_path = tmp_path / "data" / "raw" / "cc-by" / "PMC10.xml"
    xml_path.parent.mkdir(parents=True)
    xml_path.write_text(XML, encoding="utf-8")
    task = {
        "pmcid": "PMC100", "study_id": "Example 2020",
        "documents": [{"pmid": "1", "pmcid": "PMC10",
                       "xml_path": "data/raw/cc-by/PMC10.xml"}],
        "items": [
            make_item("r1", "Events in treatment", ["experimental_cases", "experimental_n"],
                      footnotes="<p>Six-month   data</p>"),
            make_item("r2", "Events in control", ["control_cases", "control_n"]),
        ],
        "gold": {"r1": {"experimental_cases": "21", "experimental_n": "100"},
                 "r2": {"control_cases": "15", "control_n": "100"}},
    }
    task_path = tmp_path / "data" / "processed" / "cc-by" / "numeric_tasks" / "PMC100" / "s.json"
    task_path.parent.mkdir(parents=True)
    task_path.write_text(json.dumps(task), encoding="utf-8")
    gold_path = tmp_path / "data" / "processed" / "cc-by" / "gold" / "task3_numeric.jsonl"
    gold_path.parent.mkdir(parents=True)
    rows = [{"row_id": r, "values": task["gold"][r], "provenance": "unknown"}
            for r in ("r1", "r2")]
    gold_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return tmp_path


def baseline_args(root: Path, **extra) -> Namespace:
    return Namespace(data_root=str(root), tier="cc-by", system="sys", **extra)


def baseline_dir(root: Path) -> Path:
    return root / "data" / "baseline" / "cc-by" / "sys" / "numeric"


def task_id_of(root: Path) -> str:
    return nb.read_jsonl(baseline_dir(root) / "manifest.jsonl")[0]["task_id"]


def write_response(root: Path, answers) -> Path:
    path = baseline_dir(root) / "responses" / f"{task_id_of(root)}.json"
    path.write_text(json.dumps({"answers": answers}), encoding="utf-8")
    return path


def answer(item, **values):
    return {"item": item, "values": values}


def score(root: Path, tmp_path: Path, reference: Path | None = None) -> dict:
    report = tmp_path / "score.json"
    args = baseline_args(root, report=str(report),
                         reference=str(reference) if reference else None)
    assert nb.cmd_score(args) == 0
    return json.loads(report.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- emit, collect, answers


def test_emit_writes_review_note_and_no_gold(tmp_path):
    root = make_data(tmp_path)
    assert nb.cmd_emit(baseline_args(root)) == 0
    in_dir = baseline_dir(root) / "inputs" / task_id_of(root)
    task = json.loads((in_dir / "task.json").read_text(encoding="utf-8"))
    assert task["items"][0]["review_note"] == "Six-month data"
    assert "review_note" not in task["items"][1]
    assert "gold" not in json.dumps(task) and '"21"' not in json.dumps(task)
    assert "review_note" in (in_dir / "prompt.txt").read_text(encoding="utf-8")
    assert (in_dir / REPORT_FILE).is_file()


@pytest.fixture
def timing_context(tmp_path, monkeypatch):
    root = make_data(tmp_path)
    sentence = "We used the longest follow\u2010up."
    monkeypatch.setattr(nb, 'review_timing_rules', lambda tier: {"PMC100": (sentence,)})
    xml_path = root / "data" / "raw" / "cc-by" / "pmc_xml" / "PMC100.xml"
    xml_path.parent.mkdir(parents=True)
    xml_path.write_text(
        "<article><p>We used the <italic>longest</italic>\n follow\u2010up.</p></article>",
        encoding="utf-8")
    outcomes = "Events at six months.\u2028Adverse events at longest follow\u2010up."
    protocol = root / "data" / "processed" / "cc-by" / "gold" / "task1_protocol.jsonl"
    protocol.write_text(json.dumps({"pmcid": "PMC100", "eligibility": {
        "types_of_outcomes": outcomes}}, ensure_ascii=False) + "\n", encoding="utf-8")
    return root, {"timing_rules": [sentence], "outcome_definitions": outcomes}


@pytest.mark.parametrize("command", ["emit", "freeze"])
def test_review_context_written_with_both_keys(timing_context, command, capsys):
    root, context = timing_context
    if command == "emit":
        assert nb.cmd_emit(baseline_args(root)) == 0
        in_dir = baseline_dir(root) / "inputs" / task_id_of(root)
        filename = "task.json"
    else:
        assert rc.cmd_freeze(check_args(root, force=False)) == 0
        work = rc.work_dir(root, "cc-by")
        in_dir = work / "inputs" / rc.read_frozen(work)[0]["task_id"]
        filename = "check.json"
    shown = json.loads((in_dir / filename).read_text(encoding="utf-8"))
    assert list(shown) == ["study", "reports", "figures", "review_context", "items"]
    assert shown["review_context"] == context
    prompt = (in_dir / "prompt.txt").read_text(encoding="utf-8")
    assert all(key in prompt for key in ("review_context", "timing_rules", "outcome_definitions"))
    assert f"{command} cc-by: reviews without timing_rules=0 []" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["emit", "freeze"])
@pytest.mark.parametrize("outcomes", ["Events at six months.", "", None])
def test_review_context_without_timing_rule(tmp_path, monkeypatch, capsys, command, outcomes):
    root = make_data(tmp_path)
    monkeypatch.setattr(nb, 'review_timing_rules', lambda tier: {})
    if outcomes is not None:
        protocol = root / "data" / "processed" / "cc-by" / "gold" / "task1_protocol.jsonl"
        protocol.write_text(json.dumps({"pmcid": "PMC100", "eligibility": {
            "types_of_outcomes": outcomes}}) + "\n", encoding="utf-8")
    if command == "emit":
        nb.cmd_emit(baseline_args(root))
        path = baseline_dir(root) / "inputs" / task_id_of(root) / "task.json"
    else:
        rc.cmd_freeze(check_args(root, force=False))
        work = rc.work_dir(root, "cc-by")
        path = work / "inputs" / rc.read_frozen(work)[0]["task_id"] / "check.json"
    shown = json.loads(path.read_text(encoding="utf-8"))
    if outcomes:
        assert shown["review_context"] == {"outcome_definitions": outcomes}
    else:
        assert "review_context" not in shown
    assert (f"{command} cc-by: reviews without timing_rules=1 ['PMC100']"
            in capsys.readouterr().out)


@pytest.mark.parametrize("missing_xml", [False, True])
def test_review_context_rejects_unverified_rule(tmp_path, monkeypatch, missing_xml):
    root = make_data(tmp_path)
    monkeypatch.setattr(nb, 'review_timing_rules', lambda tier: {"PMC100": ("Use the last visit.",)})
    if not missing_xml:
        xml_path = root / "data" / "raw" / "cc-by" / "pmc_xml" / "PMC100.xml"
        xml_path.parent.mkdir(parents=True)
        xml_path.write_text("<article><p>Different Methods.</p></article>", encoding="utf-8")
    with pytest.raises(ValueError, match="PMC100.*Use the last visit"):
        nb.review_context(root, "cc-by", "PMC100", {})


def test_review_context_reads_sources_once(timing_context, monkeypatch):
    root, context = timing_context
    read_jsonl = nb.read_jsonl
    parse = nb.etree.parse
    reads, parses = [], []

    def counted_read(path):
        reads.append(path)
        return read_jsonl(path)

    def counted_parse(path, parser):
        parses.append(path)
        return parse(path, parser)

    monkeypatch.setattr(nb, "read_jsonl", counted_read)
    monkeypatch.setattr(nb.etree, "parse", counted_parse)
    cache = {}
    assert nb.review_context(root, "cc-by", "PMC100", cache) == context
    assert nb.review_context(root, "cc-by", "PMC100", cache) == context
    assert nb.review_context(root, "cc-by", "PMC200", cache) == {}
    assert len(reads) == len(parses) == 1


def test_clean_note_strips_tags_entities_and_whitespace():
    assert nb.clean_note("<p>a &amp;  b</p>\n<i>c</i> p < 0.05") == "a & b c p < 0.05"


def test_collect_refuses_to_overwrite_unless_replace_and_rejects_duplicates(tmp_path):
    root = make_data(tmp_path)
    nb.cmd_emit(baseline_args(root))
    task_id = task_id_of(root)
    output = tmp_path / "workflow.json"
    result = {"task_id": task_id, "answers": [answer(1, experimental_cases="21")]}
    output.write_text(json.dumps({"results": [result]}), encoding="utf-8")
    args = baseline_args(root, workflow_output=str(output), replace=False)
    nb.cmd_collect(args)
    response = baseline_dir(root) / "responses" / f"{task_id}.json"
    assert response.is_file()
    with pytest.raises(SystemExit):
        nb.cmd_collect(args)
    stale = baseline_dir(root) / "responses" / "stale.json"
    stale.write_text("{}", encoding="utf-8")
    nb.cmd_collect(baseline_args(root, workflow_output=str(output), replace=True))
    assert response.is_file() and not stale.exists()
    output.write_text(json.dumps({"results": [result, result]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        nb.cmd_collect(baseline_args(root, workflow_output=str(output), replace=True))


@pytest.mark.parametrize("answers, expected", [
    ([{"item": 1, "values": {"a": "1"}}, {"item": "2", "values": {}}], {1, 2}),
    ([{"item": 1.0, "values": {}}], None),
    ([{"item": 0, "values": {}}], None),
    ([{"item": 3, "values": {}}], None),
    ([{"item": True, "values": {}}], None),
    ([{"item": 1, "values": {}}, {"item": 1, "values": {}}], None),
    ([{"item": "1.5", "values": {}}], None),
])
def test_read_answers_item_numbers(tmp_path, answers, expected):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"answers": answers}), encoding="utf-8")
    parsed = nb.read_answers(path, 2)
    assert (set(parsed) if parsed is not None else None) == expected


# ---------------------------------------------------------------- score


def test_score_counts_a_non_numeric_value_as_answered_and_wrong(tmp_path):
    root = make_data(tmp_path)
    nb.cmd_emit(baseline_args(root))
    write_response(root, [answer(1, experimental_cases="21 (30%)", experimental_n="100"),
                          answer(2, control_cases=None, control_n="")])
    report = score(root, tmp_path)
    assert report["n_unparseable_values"] == 1
    micro = report["micro"]
    assert micro["n_fields"] == 4 and micro["n_answered"] == 2 and micro["n_exact"] == 1
    coverage_path = tmp_path / "coverage.json"
    nb.cmd_coverage(baseline_args(root, report=str(coverage_path)))
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    assert coverage["fields"]["wrong"]["printed"] + coverage["fields"]["wrong"]["not_printed"] == 1
    assert coverage["gold_sha256"] == report["gold_sha256"]


def test_coverage_reads_texts_from_data_root_and_uses_the_rounding_rule(tmp_path):
    root = make_data(tmp_path)
    nb.cmd_emit(baseline_args(root))
    manifest_path = baseline_dir(root) / "manifest.jsonl"
    row = nb.read_jsonl(manifest_path)[0]
    row["dir"] = "C:/does/not/exist"
    manifest_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_response(root, [answer(1, experimental_cases="21", experimental_n="100")])
    path = tmp_path / "coverage.json"
    assert nb.cmd_coverage(baseline_args(root, report=str(path))) == 0
    coverage = json.loads(path.read_text(encoding="utf-8"))
    assert coverage["fields"]["correct"]["printed"] == 2
    assert coverage["fields"]["unanswered"]["printed"] == 2


def test_score_detects_a_task_whose_rows_changed_since_emit(tmp_path):
    root = make_data(tmp_path)
    nb.cmd_emit(baseline_args(root))
    task_path = next((root / "data" / "processed" / "cc-by" / "numeric_tasks").glob("*/*.json"))
    task = json.loads(task_path.read_text(encoding="utf-8"))
    task["items"][0]["row_id"] = "r9"
    task["gold"]["r9"] = task["gold"].pop("r1")
    task_path.write_text(json.dumps(task), encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since emit"):
        score(root, tmp_path)


FIXTURE_GOLD = {1: ("r1", {"experimental_cases": "21", "experimental_n": "100"}),
                2: ("r2", {"control_cases": "15", "control_n": "100"})}


def write_final(path: Path, task_id: str, rows, row_id=None, gold=None) -> Path:
    full = [{"task_id": task_id, "item": item, "field": field, "status": status,
             "label": label, "document_value": value,
             "row_id": row_id or FIXTURE_GOLD[item][0],
             "gold": gold or FIXTURE_GOLD[item][1][field]}
            for item, field, status, label, value in rows]
    path.write_text("".join(json.dumps(r) + "\n" for r in full), encoding="utf-8")
    return path


def test_score_reference_adjusts_for_each_label(tmp_path):
    root = make_data(tmp_path)
    nb.cmd_emit(baseline_args(root))
    task_id = task_id_of(root)
    write_response(root, [answer(1, experimental_cases="21", experimental_n="100"),
                          answer(2, control_cases="7", control_n=None)])
    plain = score(root, tmp_path)
    final = write_final(tmp_path / "final.jsonl", task_id, [
        (1, "experimental_cases", "agreed", "reported", "21"),
        (1, "experimental_n", "agreed", "different_value", "90"),
        (2, "control_cases", "agreed", "not_in_documents", None),
        (2, "control_n", "adjudicated", "not_in_documents", None),
    ])
    block = score(root, tmp_path, final)["reference_adjusted"]
    assert block["n_fields"] == 4 and block["n_correct"] == 2
    assert block["field_accuracy"] == 0.5
    assert block["by_label"]["reported"] == {"n_fields": 1, "n_correct": 1}
    assert block["by_label"]["different_value"]["n_correct"] == 0
    assert block["by_label"]["different_value"]["n_prediction_equals_gold"] == 1
    assert block["by_label"]["not_in_documents"] == {"n_fields": 2, "n_correct": 1}
    assert block["not_in_documents_split"] == {"unanswered_correct": 1, "answered_wrong": 1}
    assert block["rows"]["n_rows"] == 2 and block["rows"]["n_rows_correct"] == 0
    assert block["n_fields_without_label"] == 0
    assert len(block["reference_sha256"]) == 64
    assert score(root, tmp_path)["micro"] == plain["micro"]

    variant = write_final(tmp_path / "final2.jsonl", task_id, [
        (1, "experimental_cases", "agreed", "reported", "21"),
        (1, "experimental_n", "agreed", "reported", "100"),
        (2, "control_cases", "agreed", "derivable", "15"),
        (2, "control_n", "split", None, None),
    ])
    block = score(root, tmp_path, variant)["reference_adjusted"]
    assert block["n_fields"] == 3 and block["n_correct"] == 2
    assert block["n_fields_without_label"] == 1
    assert block["reported_and_derivable_split"] == {"correct": 2, "wrong_value": 1,
                                                     "unanswered": 0}
    assert block["rows"] == {"n_rows": 1, "n_rows_correct": 1, "row_accuracy": 1.0,
                             "n_rows_excluded_unlabelled_field": 1}
    assert block["study_macro_field_accuracy"] == pytest.approx(2 / 3)


# ---------------------------------------------------------------- reference check


def check_args(root: Path, **extra) -> Namespace:
    return Namespace(data_root=str(root), tier="cc-by", **extra)


def reader_field(label, value=None, quote=None, report_file=REPORT_FILE):
    return {"label": label, "document_value": value,
            "report_file": None if label == "not_in_documents" else report_file,
            "quote": quote}


def reader_response(item1: dict, item2: dict) -> dict:
    return {"answers": [{"item": 1, "reason": "first", "fields": item1},
                        {"item": 2, "reason": "second", "fields": item2}]}


def write_reader(root: Path, reader: str, response: dict, fence=False) -> None:
    work = rc.work_dir(root, "cc-by")
    task_id = rc.read_frozen(work)[0]["task_id"]
    path = work / "responses" / reader / f"{task_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(response)
    if fence:
        text = "```json\n" + text + "\n```"
    path.write_text(text, encoding="utf-8")


def frozen_fixture(tmp_path: Path) -> Path:
    root = make_data(tmp_path)
    assert rc.cmd_freeze(check_args(root, force=False)) == 0
    write_reader(root, "a", reader_response(
        {"experimental_cases": reader_field("reported", "21", TABLE_ROW),
         "experimental_n": reader_field("reported", "100", INVENTED)},
        {"control_cases": reader_field("reported", "100", TABLE_ROW),
         "control_n": reader_field("not_in_documents")}), fence=True)
    write_reader(root, "b", reader_response(
        {"experimental_cases": reader_field("reported", "21", SENTENCE.upper()),
         "experimental_n": reader_field("derivable", "100", TABLE_ROW)},
        {"control_cases": reader_field("derivable", "15", TABLE_ROW),
         "control_n": reader_field("reported", "100", TABLE_ROW)}))
    assert rc.cmd_ingest(check_args(root, reader="a")) == 0
    assert rc.cmd_ingest(check_args(root, reader="b")) == 0
    return root


def summarize(root: Path, tmp_path: Path, sample_by="label", sample_per_label=15, **extra):
    report = tmp_path / "counts.json"
    args = check_args(root, reader_a="a", reader_b="b", report=str(report),
                      sample_by=sample_by, sample_per_label=sample_per_label,
                      adjudications=None, **extra)
    assert rc.cmd_summarize(args) == 0
    return json.loads(report.read_text(encoding="utf-8")), report


def read_work(root: Path, name: str) -> list[dict]:
    return nb.read_jsonl(rc.work_dir(root, "cc-by") / name)


def rewrite_twin_items(root: Path, gold_two: str) -> None:
    base = root / "data" / "processed" / "cc-by"
    task_path = next((base / "numeric_tasks").glob("*/*.json"))
    task = json.loads(task_path.read_text(encoding="utf-8"))
    task["items"] = [make_item("r1", "Events", ["experimental_cases"]),
                     make_item("r2", "Events", ["experimental_cases"])]
    task["gold"] = {"r1": {"experimental_cases": "21"}, "r2": {"experimental_cases": gold_two}}
    task_path.write_text(json.dumps(task), encoding="utf-8")
    rows = [{"row_id": r, "values": task["gold"][r], "provenance": "unknown"}
            for r in ("r1", "r2")]
    gold_path = base / "gold" / "task3_numeric.jsonl"
    gold_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_identical_looking_items_with_identical_gold_are_scored(tmp_path):
    root = make_data(tmp_path)
    rewrite_twin_items(root, "21")
    nb.cmd_emit(baseline_args(root))
    write_response(root, [answer(1, experimental_cases="21"), answer(2, experimental_cases="21")])
    report = score(root, tmp_path)
    assert report["n_items_ambiguous_not_scored"] == 0
    assert report["micro"]["n_fields"] == 2 and report["micro"]["n_exact"] == 2


def test_identical_looking_items_with_different_gold_stay_excluded(tmp_path):
    root = make_data(tmp_path)
    rewrite_twin_items(root, "15")
    nb.cmd_emit(baseline_args(root))
    write_response(root, [answer(1, experimental_cases="21"), answer(2, experimental_cases="15")])
    report = score(root, tmp_path)
    assert report["n_items_ambiguous_not_scored"] == 2
    assert report["micro"]["n_fields"] == 0


def test_reference_from_another_task_version_is_rejected(tmp_path):
    root = make_data(tmp_path)
    nb.cmd_emit(baseline_args(root))
    task_id = task_id_of(root)
    write_response(root, [answer(1, experimental_cases="21", experimental_n="100"),
                          answer(2, control_cases="15", control_n="100")])
    rows = [(1, "experimental_cases", "agreed", "reported", "21")]
    good = write_final(tmp_path / "good.jsonl", task_id, rows)
    assert score(root, tmp_path, good)["reference_adjusted"]["n_fields"] == 1
    other_row = write_final(tmp_path / "row.jsonl", task_id, rows, row_id="r9")
    with pytest.raises(SystemExit, match="different version of this task"):
        score(root, tmp_path, other_row)
    other_gold = write_final(tmp_path / "gold.jsonl", task_id, rows, gold="22")
    with pytest.raises(SystemExit, match="item=1 field=experimental_cases"):
        score(root, tmp_path, other_gold)


def test_force_refuses_when_dependent_artifacts_exist(tmp_path):
    root = make_data(tmp_path)
    rc.cmd_freeze(check_args(root, force=False))
    assert rc.cmd_freeze(check_args(root, force=True)) == 0
    work = rc.work_dir(root, "cc-by")
    (work / "responses").mkdir()
    with pytest.raises(SystemExit, match="move the whole work directory"):
        rc.cmd_freeze(check_args(root, force=True))


def test_summarize_rejects_judgments_from_another_freeze(tmp_path):
    root = frozen_fixture(tmp_path)
    path = rc.work_dir(root, "cc-by") / "judgments" / "a.jsonl"
    rows = nb.read_jsonl(path)
    assert all(len(r["frozen_sha256"]) == 64 for r in rows)
    for r in rows:
        r["frozen_sha256"] = "0" * 64
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="current frozen.jsonl"):
        summarize(root, tmp_path)
    for r in rows:
        r.pop("frozen_sha256")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="current frozen.jsonl"):
        summarize(root, tmp_path)


def test_freeze_writes_check_files_and_refuses_to_repeat(tmp_path):
    root = make_data(tmp_path)
    assert rc.cmd_freeze(check_args(root, force=False)) == 0
    work = rc.work_dir(root, "cc-by")
    frozen = rc.read_frozen(work)
    assert len(frozen) == 1 and frozen[0]["row_ids"] == ["r1", "r2"]
    assert frozen[0]["items"][0]["values"] == {"experimental_cases": "21",
                                               "experimental_n": "100"}
    in_dir = work / "inputs" / frozen[0]["task_id"]
    check = json.loads((in_dir / "check.json").read_text(encoding="utf-8"))
    assert check["items"][0]["review_note"] == "Six-month data"
    assert check["items"][0]["gold"]["experimental_cases"] == "21"
    assert "ONE contiguous passage" in (in_dir / "prompt.txt").read_text(encoding="utf-8")
    assert (in_dir / REPORT_FILE).read_text(encoding="utf-8").count(TABLE_ROW) == 1
    with pytest.raises(SystemExit):
        rc.cmd_freeze(check_args(root, force=False))
    assert rc.cmd_freeze(check_args(root, force=True)) == 0


def test_ingest_verifies_quotes_and_values(tmp_path):
    root = frozen_fixture(tmp_path)
    judged = {(j["item"], j["field"]): j for j in read_work(root, "judgments/a.jsonl")}
    assert judged[(1, "experimental_cases")]["problem"] is None
    assert judged[(1, "experimental_cases")]["quote_ok"] is True
    assert judged[(1, "experimental_n")]["problem"] == "quote_not_found"
    assert judged[(1, "experimental_n")]["quote_ok"] is False
    assert judged[(2, "control_cases")]["problem"] == "value_differs_from_gold"
    assert judged[(2, "control_n")]["problem"] is None
    # Upper-cased quote: whitespace, dash and case folding make it match.
    by_b = {(j["item"], j["field"]): j for j in read_work(root, "judgments/b.jsonl")}
    assert by_b[(1, "experimental_cases")]["problem"] is None
    reask = read_work(root, "reask/a.jsonl")
    assert {(r["item"], r["field"], r["problem"]) for r in reask} == {
        (1, "experimental_n", "quote_not_found"),
        (2, "control_cases", "value_differs_from_gold")}


def test_ingest_flags_bad_label_file_and_missing_parts(tmp_path):
    root = make_data(tmp_path)
    rc.cmd_freeze(check_args(root, force=False))
    write_reader(root, "c", {"answers": [{"item": 1, "reason": "x", "fields": {
        "experimental_cases": reader_field("maybe"),
        "experimental_n": reader_field("reported", "100", TABLE_ROW, "report_PMC99.txt")}}]})
    assert rc.cmd_ingest(check_args(root, reader="c")) == 0
    judged = {(j["item"], j["field"]): j["problem"] for j in read_work(root, "judgments/c.jsonl")}
    assert judged == {(1, "experimental_cases"): "bad_label", (1, "experimental_n"): "bad_file",
                      (2, "control_cases"): "missing_item", (2, "control_n"): "missing_item"}


def test_ingest_exit_code_and_changed_report_text(tmp_path):
    root = make_data(tmp_path)
    rc.cmd_freeze(check_args(root, force=False))
    assert rc.cmd_ingest(check_args(root, reader="nobody")) == 1
    with pytest.raises(SystemExit):
        rc.cmd_ingest(check_args(root, reader="../bad"))
    work = rc.work_dir(root, "cc-by")
    task_id = rc.read_frozen(work)[0]["task_id"]
    (work / "inputs" / task_id / REPORT_FILE).write_text("changed", encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since freeze"):
        rc.cmd_ingest(check_args(root, reader="nobody"))


def test_summarize_statuses_adjudication_and_counts_only_report(tmp_path):
    root = frozen_fixture(tmp_path)
    report, report_path = summarize(root, tmp_path)
    final = {(r["item"], r["field"]): r for r in read_work(root, "final.jsonl")}
    assert final[(1, "experimental_cases")]["status"] == "agreed"
    assert final[(1, "experimental_cases")]["label"] == "reported"
    assert final[(1, "experimental_n")]["status"] == "single_valid"
    assert final[(1, "experimental_n")]["label"] == "derivable"
    assert final[(2, "control_cases")]["status"] == "single_valid"
    assert final[(2, "control_cases")]["label"] == "derivable"
    assert final[(2, "control_n")]["status"] == "single_valid"
    assert final[(2, "control_n")]["label"] == "reported"
    assert report["by_status"] == {"agreed": 1, "split": 0, "incomplete": 0,
                                   "single_valid": 3, "adjudicated": 0}
    assert report["single_valid_by_other_label"] == {"invalid": 2, "not_in_documents": 1}
    assert report["n_fields_both_valid"] == 2
    assert report["label_confusion_a_by_b"]["not_in_documents"]["reported"] == 1
    assert report["raw_agreement"] == 0.5
    assert report["cohen_kappa"] == 0.0
    assert report["review_units_by_why"] == {}
    text = report_path.read_text(encoding="utf-8")
    assert INVENTED not in text and "At six months" not in text and TABLE_ROW not in text
    assert read_work(root, "owner_review.jsonl") == []

    task_id = final[(2, "control_n")]["task_id"]
    adjudications = rc.work_dir(root, "cc-by") / "adjudications.jsonl"
    adjudications.write_text(json.dumps({
        "task_id": task_id, "item": 2, "field": "control_n", "label": "not_in_documents",
        "document_value": None, "adjudicated_by": "owner", "note": "protocol"}) + "\n",
        encoding="utf-8")
    report, _ = summarize(root, tmp_path)
    final = {(r["item"], r["field"]): r for r in read_work(root, "final.jsonl")}
    assert final[(2, "control_n")]["status"] == "adjudicated"
    assert final[(2, "control_n")]["label"] == "not_in_documents"
    assert report["by_status"]["adjudicated"] == 1 and report["by_status"]["split"] == 0
    assert report["by_status"]["single_valid"] == 2
    assert report["single_valid_by_other_label"] == {"invalid": 2}
    adjudications.write_text(json.dumps({
        "task_id": task_id, "item": 2, "field": "nope", "label": "reported",
        "document_value": "1", "adjudicated_by": "owner", "note": ""}) + "\n",
        encoding="utf-8")
    with pytest.raises(SystemExit):
        summarize(root, tmp_path)
    adjudications.write_text(json.dumps({
        "task_id": task_id, "item": 2, "field": "control_n", "label": "bogus",
        "document_value": None, "adjudicated_by": "owner", "note": ""}) + "\n",
        encoding="utf-8")
    with pytest.raises(SystemExit):
        summarize(root, tmp_path)


def test_summarize_samples_fully_agreed_items_by_most_severe_label(tmp_path):
    root = make_data(tmp_path)
    rc.cmd_freeze(check_args(root, force=False))
    same = reader_response(
        {"experimental_cases": reader_field("reported", "21", TABLE_ROW),
         "experimental_n": reader_field("not_in_documents")},
        {"control_cases": reader_field("reported", "15", TABLE_ROW),
         "control_n": reader_field("derivable", "100", TABLE_ROW)})
    write_reader(root, "a", same)
    write_reader(root, "b", same)
    rc.cmd_ingest(check_args(root, reader="a"))
    rc.cmd_ingest(check_args(root, reader="b"))
    report, _ = summarize(root, tmp_path)
    assert report["by_status"]["agreed"] == 4
    assert report["raw_agreement"] == 1.0
    assert report["review_units_by_why"] == {"sample:derivable": 1, "sample:not_in_documents": 1}
    assert report["by_final_label"]["reported"] == 2

    units = read_work(root, "owner_review.jsonl")
    assert all(j["source"] == "text" for unit in units for field in unit["fields"]
               for j in (field["reader_a"], field["reader_b"]))
    assert report["n_fields_figure_sourced"] == 0



@pytest.mark.parametrize("sample_by", ["label", "label_and_data_type"])
@pytest.mark.parametrize("limit", [0, 1, 2, 15])
def test_summarize_sample_pools_order_and_limits(tmp_path, sample_by, limit):
    root = make_data(tmp_path)
    task_path = next((root / "data/processed/cc-by/numeric_tasks").glob("*/*.json"))
    task = json.loads(task_path.read_text(encoding="utf-8"))
    task["items"] = []
    task["gold"] = {}
    answers = []
    pools = {}
    for label in reversed(rc.LABELS):
        for data_type in ("giv", "dta"):
            for _ in range(3):
                number = len(answers) + 1
                row_id = f"r{number}"
                item = make_item(row_id, f"Analysis {number}", ["experimental_cases"])
                item["data_type"] = data_type
                task["items"].append(item)
                task["gold"][row_id] = {"experimental_cases": "21"}
                value = "15" if label == "different_value" else "21"
                field = (reader_field(label) if label == "not_in_documents"
                         else reader_field(label, value, TABLE_ROW))
                answers.append({"item": number, "fields": {"experimental_cases": field}})
                pool = (label, data_type) if sample_by == "label_and_data_type" else (label,)
                pools.setdefault(pool, []).append(number)
    task_path.write_text(json.dumps(task), encoding="utf-8")
    assert rc.cmd_freeze(check_args(root, force=False)) == 0
    for reader in ("a", "b"):
        write_reader(root, reader, {"answers": answers})
        assert rc.cmd_ingest(check_args(root, reader=reader)) == 0

    report, report_path = summarize(root, tmp_path, sample_by=sample_by, sample_per_label=limit)
    task_id = rc.read_frozen(rc.work_dir(root, "cc-by"))[0]["task_id"]
    expected = []
    for label in rc.LABELS:
        for pool in sorted(k for k in pools if k[0] == label):
            numbers = sorted(pools[pool], key=lambda n: hashlib.sha256(
                f"{task_id}:{n}".encode("utf-8")).hexdigest())[:limit]
            expected.extend((n, ":".join(("sample", *pool))) for n in numbers)
    units = read_work(root, "owner_review.jsonl")
    assert [(u["item"], u["why"]) for u in units] == expected
    assert report["n_review_units"] == len(expected)
    assert report["review_units_by_why"] == {
        why: sum(w == why for _, w in expected) for _, why in expected}
    owner_path = rc.work_dir(root, "cc-by") / "owner_review.jsonl"
    before = owner_path.read_bytes(), report_path.read_bytes()
    summarize(root, tmp_path, sample_by=sample_by, sample_per_label=limit)
    assert (owner_path.read_bytes(), report_path.read_bytes()) == before


def test_ingest_requires_the_value_in_its_quote_and_a_real_difference(tmp_path):
    root = make_data(tmp_path)
    rc.cmd_freeze(check_args(root, force=False))
    write_reader(root, "d", reader_response(
        {"experimental_cases": reader_field("reported", "21", "Results"),
         "experimental_n": reader_field("different_value", "100", TABLE_ROW)},
        {"control_cases": reader_field("different_value", "14", TABLE_ROW),
         "control_n": reader_field("derivable", "100", "Results")}))
    rc.cmd_ingest(check_args(root, reader="d"))
    judged = {(j["item"], j["field"]): j["problem"] for j in read_work(root, "judgments/d.jsonl")}
    assert judged[(1, "experimental_cases")] is None
    judgment = {j["field"]: j for j in read_work(root, "judgments/d.jsonl")}["experimental_cases"]
    assert judgment["label"] == "derivable" and judgment["label_as_given"] == "reported"
    assert judged[(1, "experimental_n")] == "value_equals_gold"
    assert judged[(2, "control_cases")] == "value_not_in_quote"
    assert judged[(2, "control_n")] is None


def judge_words(label: str, value: str, quote: str, gold: str) -> dict:
    text = rc.normalized(quote)
    entry = {"label": label, "document_value": value, "report_file": REPORT_FILE,
             "quote": quote}
    answer = {"item": 1, "reason": "r", "fields": {"experimental_cases": entry}}
    return rc.judge_field("experimental_cases", gold, answer, {REPORT_FILE},
                          {REPORT_FILE: text})


def test_numbers_named_by_words_count_as_printed_in_the_quote():
    row = judge_words("reported", "0", "No serious adverse events were reported.", "0")
    assert row["problem"] is None and row["label"] == "reported"
    row = judge_words("reported", "1", "There was one serious adverse event", "1")
    assert row["problem"] is None and row["label"] == "reported"
    assert rc.quote_numbers("none") == {Decimal(0)}
    assert rc.quote_numbers("someone said none") == {Decimal(0)}
    assert rc.quote_numbers("someone") == set()


def test_reported_value_absent_from_its_quote_becomes_derivable():
    row = judge_words("reported", "7", "Serious adverse events were rare.", "7")
    assert row["problem"] is None
    assert row["label"] == "derivable" and row["label_as_given"] == "reported"
    row = judge_words("reported", "7", "Serious adverse events were rare.", "8")
    assert row["problem"] == "value_differs_from_gold"
    row = judge_words("different_value", "7", "Serious adverse events were rare.", "8")
    assert row["problem"] == "value_not_in_quote"
    assert row["label_as_given"] == "different_value"


def test_different_value_equal_to_gold_is_invalid(tmp_path):
    root = make_data(tmp_path)
    rc.cmd_freeze(check_args(root, force=False))
    write_reader(root, "d", reader_response(
        {"experimental_cases": reader_field("different_value", "21", TABLE_ROW),
         "experimental_n": reader_field("different_value", "15", TABLE_ROW)},
        {"control_cases": reader_field("not_in_documents"),
         "control_n": reader_field("not_in_documents")}))
    rc.cmd_ingest(check_args(root, reader="d"))
    judged = {(j["item"], j["field"]): j["problem"] for j in read_work(root, "judgments/d.jsonl")}
    assert judged[(1, "experimental_cases")] == "value_equals_gold"
    assert judged[(1, "experimental_n")] is None


def test_reported_versus_derivable_is_agreed_as_derivable(tmp_path):
    root = make_data(tmp_path)
    rc.cmd_freeze(check_args(root, force=False))
    gone = {"experimental_n": reader_field("not_in_documents"),
            "control_cases": reader_field("not_in_documents"),
            "control_n": reader_field("not_in_documents")}
    write_reader(root, "a", reader_response(
        {"experimental_cases": reader_field("reported", "21", TABLE_ROW), **gone}, {}))
    write_reader(root, "b", reader_response(
        {"experimental_cases": reader_field("derivable", "21", TABLE_ROW), **gone}, {}))
    rc.cmd_ingest(check_args(root, reader="a"))
    rc.cmd_ingest(check_args(root, reader="b"))
    report, _ = summarize(root, tmp_path)
    final = {(r["item"], r["field"]): r for r in read_work(root, "final.jsonl")}
    row = final[(1, "experimental_cases")]
    assert row["status"] == "agreed" and row["label"] == "derivable"
    assert row["document_value"] == "21"
    assert report["n_agreed_reported_vs_derivable"] == 1
    assert report["by_status"]["split"] == 0
    assert report["label_confusion_a_by_b"]["reported"]["derivable"] == 1
    assert not any(u["why"] == "split" for u in read_work(root, "owner_review.jsonl"))


def test_final_file_feeds_score_reference(tmp_path):
    root = frozen_fixture(tmp_path)
    summarize(root, tmp_path)
    nb.cmd_emit(baseline_args(root))
    write_response(root, [answer(1, experimental_cases="21", experimental_n="100"),
                          answer(2, control_cases="15", control_n="100")])
    final = rc.work_dir(root, "cc-by") / "final.jsonl"
    block = score(root, tmp_path, final)["reference_adjusted"]
    assert block["n_fields"] == 4 and block["n_correct"] == 4
    assert block["n_fields_without_label"] == 0


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("left,right,status,label", [
    (reader_field("reported", "21", TABLE_ROW), reader_field("not_in_documents"),
     "single_valid", "reported"),
    (reader_field("derivable", "21", TABLE_ROW),
     reader_field("different_value", "15", TABLE_ROW), "single_valid", "derivable"),
    (reader_field("reported", "21", TABLE_ROW), None, "single_valid", "reported"),
    (reader_field("not_in_documents"), None, "incomplete", None),
    (reader_field("different_value", "15", TABLE_ROW), None, "incomplete", None),
    (None, None, "incomplete", None),
    (reader_field("not_in_documents"), reader_field("different_value", "15", TABLE_ROW),
     "split", None),
    (reader_field("different_value", "15", TABLE_ROW),
     reader_field("different_value", "100", TABLE_ROW), "split", None),
])
def test_summarize_single_valid_and_unsettled_fields(tmp_path, swap, left, right, status, label):
    root = make_data(tmp_path)
    rc.cmd_freeze(check_args(root, force=False))
    sides = (right, left) if swap else (left, right)
    for reader, field in zip(("a", "b"), sides):
        fields = {"experimental_cases": field} if field is not None else {}
        write_reader(root, reader, reader_response(fields, {}))
        assert rc.cmd_ingest(check_args(root, reader=reader)) == 0
    report, _ = summarize(root, tmp_path)
    row = read_work(root, "final.jsonl")[0]
    assert (row["status"], row["label"]) == (status, label)
    assert row["document_value"] == ("21" if label else None)
    both_valid = left is not None and right is not None
    assert report["n_fields_both_valid"] == int(both_valid)
    if both_valid:
        assert report["label_confusion_a_by_b"][sides[0]["label"]][sides[1]["label"]] == 1
        same_label = left["label"] == right["label"]
        assert report["raw_agreement"] == (1.0 if same_label else 0.0)
        assert report["cohen_kappa"] == (None if same_label else 0.0)
    expected = {}
    if status == "single_valid":
        expected[right["label"] if right else "invalid"] = 1
    assert report["single_valid_by_other_label"] == expected


def test_single_valid_counts_and_mixed_agreed_item_excluded_from_owner_sample(tmp_path):
    root = make_data(tmp_path)
    rc.cmd_freeze(check_args(root, force=False))
    write_reader(root, "a", reader_response(
        {"experimental_cases": reader_field("reported", "21", TABLE_ROW),
         "experimental_n": reader_field("reported", "100", TABLE_ROW)},
        {"control_cases": reader_field("reported", "15", "Results"),
         "control_n": reader_field("reported", "100", TABLE_ROW)}))
    write_reader(root, "b", reader_response(
        {"experimental_cases": reader_field("reported", "21", TABLE_ROW),
         "experimental_n": reader_field("not_in_documents")},
        {"control_cases": reader_field("different_value", "21", TABLE_ROW)}))
    for reader in ("a", "b"):
        assert rc.cmd_ingest(check_args(root, reader=reader)) == 0
    report, _ = summarize(root, tmp_path)
    assert [r["status"] for r in read_work(root, "final.jsonl")] == [
        "agreed", "single_valid", "single_valid", "single_valid"]
    assert report["single_valid_by_other_label"] == {
        "different_value": 1, "invalid": 1, "not_in_documents": 1}
    assert list(report["single_valid_by_other_label"]) == [
        "different_value", "invalid", "not_in_documents"]
    assert report["n_fields_both_valid"] == 3
    assert report["label_confusion_a_by_b"]["reported"]["different_value"] == 1
    assert report["raw_agreement"] == pytest.approx(1 / 3)
    assert report["cohen_kappa"] == 0.0
    assert report["n_review_units"] == 0
    assert read_work(root, "owner_review.jsonl") == []


def test_score_reference_counts_single_valid_row(tmp_path):
    root = make_data(tmp_path)
    nb.cmd_emit(baseline_args(root))
    write_response(root, [answer(1, experimental_cases="21")])
    final = write_final(tmp_path / "final.jsonl", task_id_of(root), [
        (1, "experimental_cases", "single_valid", "reported", "21"),
    ])
    block = score(root, tmp_path, final)["reference_adjusted"]
    assert block["n_fields"] == 1 and block["n_correct"] == 1
    assert block["by_label"]["reported"] == {"n_fields": 1, "n_correct": 1}


FIGURE_XML = (
    '<article xmlns:xlink="http://www.w3.org/1999/xlink"><body><!-- comment -->'
    '<fig><caption><p>Flow</p></caption><graphic xlink:href="flow"/>'
    '<graphic xlink:href="missing.jpg"/></fig>'
    '<table-wrap><caption><p>Image table</p></caption><graphic xlink:href="table.png"/>'
    '</table-wrap><p><graphic xlink:href="other.jpg"/></p></body></article>'
)


def figure_metadata():
    checksum = hashlib.md5(b"image bytes").hexdigest()
    return nb.NumericReport(
        pmid="1", pmcid="PMC10", is_pmc_openaccess=True,
        xml_url="s3://pmc-oa-opendata/PMC10.2/PMC10.2.xml",
        media_urls=[f"s3://pmc-oa-opendata/PMC10.2/{name}?md5={checksum}"
                    for name in ("flow.jpg", "table.png", "other.jpg")],
    )


def write_figure_links(root, reports):
    path = nb.tier_paths("cc-by", root=root)["numeric_report_links"]
    path.write_text(json.dumps({
        "pmcid": "PMC100", "tier": "cc-by", "license": "CC BY",
        "study_id": "Example 2020", "reports": [r.model_dump() for r in reports],
    }) + "\n", encoding="utf-8")


def add_figures(root):
    report = figure_metadata()
    xml = nb.report_file_path(nb.tier_paths("cc-by", root=root)["included_fulltext"], report, "xml")
    xml.parent.mkdir(parents=True)
    xml.write_text(FIGURE_XML, encoding="utf-8")
    task_path = root / "data/processed/cc-by/numeric_tasks/PMC100/s.json"
    task = json.loads(task_path.read_text(encoding="utf-8"))
    task["documents"][0]["xml_path"] = xml.relative_to(root).as_posix()
    task_path.write_text(json.dumps(task), encoding="utf-8")
    write_figure_links(root, [report])
    for name in ("flow.jpg", "table.png", "other.jpg"):
        (xml.parent / name).write_bytes(b"image bytes")
    return xml


def test_render_jats_attaches_only_local_figure_and_image_table(tmp_path):
    root = make_data(tmp_path)
    xml = add_figures(root)
    text, tables, images, missing = nb.render_jats(xml, report=figure_metadata(), with_images=True)
    plain_text, plain_tables = nb.render_jats(xml)
    assert "[IMAGE:" not in plain_text and plain_tables == tables
    assert nb.render_jats(xml, with_images=True) == (plain_text, tables, {}, 3)
    assert tables == 0 and missing == 1
    assert list(images) == ["fig_PMC10_flow.jpg", "fig_PMC10_table.png"]
    assert "[FIGURE] Flow [IMAGE: fig_PMC10_flow.jpg]" in text
    assert "(published as an image; cells not available) [IMAGE: fig_PMC10_table.png]" in text
    assert "missing.jpg" not in text and "other.jpg" not in text


@pytest.mark.parametrize("command", ["emit", "freeze"])
def test_images_copied_and_hashed(tmp_path, command, capsys, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path / "unrelated"))
    root = make_data(tmp_path)
    add_figures(root)
    if command == "emit":
        nb.cmd_emit(baseline_args(root))
        work = baseline_dir(root)
        row = nb.read_jsonl(work / "manifest.jsonl")[0]
        entries = row["figures"]
        shown_name = "task.json"
        assert "sha256" in row["documents"][0]
    else:
        rc.cmd_freeze(check_args(root, force=False))
        work = rc.work_dir(root, "cc-by")
        row = rc.read_frozen(work)[0]
        entries = [f for f in row["files"] if f["kind"] == "image"]
        assert row["files"][0]["kind"] == "text"
        shown_name = "check.json"
    in_dir = work / "inputs" / row["task_id"]
    shown = json.loads((in_dir / shown_name).read_text(encoding="utf-8"))
    assert shown["figures"] == [f["file"] for f in entries]
    assert len(entries) == 2
    for entry in entries:
        assert (in_dir / entry["file"]).read_bytes() == b"image bytes"
        assert entry["sha256"] == hashlib.sha256(b"image bytes").hexdigest()
    output = capsys.readouterr().out
    assert "images_attached=2 images_missing=1" in output
    if command == "freeze":
        assert rc.cmd_ingest(check_args(root, reader="nobody")) == 1
        (in_dir / entries[0]["file"]).write_bytes(b"changed")
        with pytest.raises(SystemExit, match="changed since freeze"):
            rc.cmd_ingest(check_args(root, reader="nobody"))


@pytest.mark.parametrize("command", ["emit", "freeze"])
@pytest.mark.parametrize("case,expected", [
    ("stale_md5", ["fig_PMC10_table.png"]),
    ("unlisted", ["fig_PMC10_table.png"]),
    ("extensionless", ["fig_PMC10_flow.png", "fig_PMC10_table.png"]),
    ("wrong_version", []),
    ("wrong_pmcid", []),
    ("no_report", []),
    ("invalid_media", ["fig_PMC10_table.png"]),
    ("missing_file", ["fig_PMC10_table.png"]),
])
def test_images_require_matching_report_media(tmp_path, command, case, expected, capsys):
    root = make_data(tmp_path)
    xml = add_figures(root)
    report = figure_metadata()
    if case == "stale_md5":
        (xml.parent / "flow.jpg").write_bytes(b"stale image from the previous version")
    elif case == "unlisted":
        report.media_urls = report.media_urls[1:]
    elif case == "extensionless":
        (xml.parent / "flow.png").write_bytes(b"image bytes")
        report.media_urls[0] = report.media_urls[0].replace("flow.jpg", "flow.png")
    elif case == "wrong_version":
        report.xml_url = report.xml_url.replace("PMC10.2", "PMC10.1")
    elif case == "wrong_pmcid":
        report.pmcid = "PMC11"
        report.xml_url = report.xml_url.replace("PMC10", "PMC11")
    elif case == "invalid_media":
        report.media_urls[0] = report.media_urls[0].replace("pmc-oa-opendata", "other-bucket")
    elif case == "missing_file":
        (xml.parent / "flow.jpg").unlink()
    write_figure_links(root, [] if case == "no_report" else [report])
    if command == "emit":
        nb.cmd_emit(baseline_args(root))
        work = baseline_dir(root)
        row = nb.read_jsonl(work / "manifest.jsonl")[0]
        entries = row["figures"]
    else:
        rc.cmd_freeze(check_args(root, force=False))
        work = rc.work_dir(root, "cc-by")
        row = rc.read_frozen(work)[0]
        entries = [f for f in row["files"] if f["kind"] == "image"]
    assert [entry["file"] for entry in entries] == expected
    in_dir = work / "inputs" / row["task_id"]
    text = (in_dir / REPORT_FILE).read_text(encoding="utf-8")
    assert text.count("[IMAGE:") == len(expected)
    assert sorted(p.name for p in in_dir.glob("fig_*")) == sorted(expected)
    assert f"images_attached={len(expected)} images_missing={3 - len(expected)}" in capsys.readouterr().out


@pytest.mark.parametrize("label,quote,expected,problem", [
    ("reported", "Analysed (n=21)", "reported", None),
    ("reported", "Included 10 + 11", "derivable", None),
    ("different_value", "Included 22", "different_value", None),
    ("different_value", "Included 10 + 12", "different_value", "value_not_in_quote"),
    ("reported", "Included 22", "reported", "value_differs_from_gold"),
])
def test_judge_figure_quote_keeps_numeric_checks(label, quote, expected, problem):
    image = "fig_PMC10_flow.jpg"
    value = "22" if label == "different_value" or quote == "Included 22" else "21"
    entry = reader_field(label, value, quote, image)
    result = rc.judge_field("experimental_cases", "21",
                            {"fields": {"experimental_cases": entry}}, {image}, {})
    assert result["source"] == "figure" and result["quote_ok"] is None
    assert result["label"] == expected and result["problem"] == problem
    assert rc.judgment_view(result)["source"] == "figure"


@pytest.mark.parametrize("quote", ["", "  ", None])
def test_judge_figure_requires_a_quote(quote):
    image = "fig_PMC10_flow.jpg"
    entry = reader_field("reported", "21", quote, image)
    result = rc.judge_field("experimental_cases", "21",
                            {"fields": {"experimental_cases": entry}}, {image}, {})
    assert result["source"] == "figure"
    assert result["problem"] == "quote_not_found"


@pytest.mark.parametrize("second", [None, "not_in_documents", "same"])
def test_summarize_requires_two_readers_for_figure(tmp_path, second):
    root = make_data(tmp_path)
    add_figures(root)
    rc.cmd_freeze(check_args(root, force=False))
    field = reader_field("reported", "21", "Analysed 21", "fig_PMC10_flow.jpg")
    write_reader(root, "a", reader_response({"experimental_cases": field}, {}))
    if second is not None:
        other = field if second == "same" else reader_field("not_in_documents")
        write_reader(root, "b", reader_response({"experimental_cases": other}, {}))
    rc.cmd_ingest(check_args(root, reader="a"))
    rc.cmd_ingest(check_args(root, reader="b"))
    report, _ = summarize(root, tmp_path)
    row = read_work(root, "final.jsonl")[0]
    assert row["status"] == ("agreed" if second == "same" else "split" if second else "incomplete")
    assert report["n_fields_figure_sourced"] == 1
    if second != "same":
        assert row["label"] is None


def test_old_frozen_rows_without_kind_remain_text(tmp_path):
    root = frozen_fixture(tmp_path)
    work = rc.work_dir(root, "cc-by")
    rows = rc.read_frozen(work)
    for row in rows:
        for entry in row["files"]:
            entry.pop("kind")
    rc.write_jsonl(work / "frozen.jsonl", rows)
    assert rc.cmd_ingest(check_args(root, reader="a")) == 0
    assert read_work(root, "judgments/a.jsonl")[0]["source"] == "text"
