"""Offline fixtures for RoB parsing, gold, report reuse, tasks and scoring."""

import csv
import io
import json
import zipfile

import pytest
from typer.testing import CliRunner

from cochrane_bench.cli.main import app
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.data_io.revman_risk_of_bias import normalize_judgement, parse_revman_risk_of_bias
from cochrane_bench.eval.rob_metrics import score_rob
from cochrane_bench.schemas import NumericReportCacheRow, RobGoldRow, Task2Gold, Task3Gold
from cochrane_bench.tasks.build_gold import GOLD_FILES
from cochrane_bench.tasks.numeric_gold import build_numeric_gold_for_tier
from cochrane_bench.tasks.numeric_report_links import link_numeric_reports
from cochrane_bench.tasks.numeric_fulltexts import fetch_numeric_fulltexts
from cochrane_bench.tasks.rob_gold import build_rob_gold_for_tier, read_rob_gold, read_rob_links, rebuild_rob_report_links
from cochrane_bench.tasks.rob_tasks import build_rob_tasks
from tests.test_numeric_gold import package as numeric_package, seed
from tests.test_numeric_reports import Response, Session, report, settings

ROB1 = "Random sequence generation (selection bias)"
ROB2 = "Bias arising from the randomization process"


def package(domains=(ROB1,), rows=None, context=(), data_rows=None, base=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        if base:
            with zipfile.ZipFile(io.BytesIO(base)) as original:
                for name in original.namelist():
                    zf.writestr(name, original.read(name))
        columns = ["Study", *context]
        for domain in domains:
            columns.extend([f"Domain (judgement): {domain}", f"Domain (support): {domain}"])
        files = [("risk-of-bias", columns, rows if rows is not None else [
            {"Study": "Example 2020", f"Domain (judgement): {domains[0]}": "Low risk"}])]
        if data_rows is not None:
            columns = list(dict.fromkeys(k for row in data_rows for k in row))
            files.append(("data-rows", columns, data_rows))
        for name, columns, values in files:
            stream = io.StringIO()
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(values)
            zf.writestr(f"CD999999-study-data/CD999999-{name}.csv", stream.getvalue().encode("utf-8-sig"))
    return buf.getvalue()


def gold(**changes):
    values = dict(study="Study", domain=ROB1, level="study", tool="rob1", source_file="risk_of_bias_csv",
                  judgement="Low risk", judgement_norm="low", support="support text", pmcid="PMC100",
                  tier="cc-by", license="CC BY", row_id="r1", study_id="Study", study_join="pmid", pmids=["1"])
    values.update(changes)
    return RobGoldRow(**values)


@pytest.mark.parametrize("domain,tool", [(ROB1, "rob1"), (ROB2, "rob2"),
    ("Was a consecutive or random sample of patients enrolled?", "quadas2"),
    ("Study participation", "quips"), ("Prognostic Factor Measurement", "quips"),
    ("Intervention is independent of other changes?", "epoc_its"),
    ("Shape of intervention effect is prespecified", "epoc_its"), ("Mystery domain", "unknown")])
def test_tools(domain, tool):
    rows, warnings = parse_revman_risk_of_bias(package((domain,)))
    assert rows[0].tool == tool
    assert warnings == []


def test_rob1_custom_colons_and_verbatim_text():
    domain = "Blinding of outcome assessment (detection bias): All outcomes"
    rows, warnings = parse_revman_risk_of_bias(package((ROB1, "Funding source", domain), [
        {"Study": "Example", f"Domain (judgement): {d}": " Low risk ",
         f"Domain (support): {d}": " A &amp; B "} for d in (ROB1, "Funding source", domain)]))
    assert not warnings
    assert {r.tool for r in rows} == {"rob1"}
    assert rows[-1].domain == domain
    assert rows[-1].support == "A & B"
    assert rows[-1].support_html == " A &amp; B "
    assert rows[-1].judgement == "Low risk"


def test_html_support_plain_text_and_scoring():
    support_html = "<p>a &amp; b&nbsp;c</p><br>d"
    rows, warnings = parse_revman_risk_of_bias(package(rows=[
        {"Study": "A", f"Domain (judgement): {ROB1}": "Low risk",
         f"Domain (support): {ROB1}": support_html},
        {"Study": "B", f"Domain (support): {ROB1}": "<p>&nbsp;</p>"},
        {"Study": "C", f"Domain (judgement): {ROB1}": "High risk",
         f"Domain (support): {ROB1}": "<p>&nbsp;</p>"},
    ]))
    assert not warnings and len(rows) == 2
    assert rows[0].support == "a & b c d"
    assert rows[0].support_html == support_html
    assert rows[1].support == ""
    scores = score_rob([gold(**row.model_dump(), row_id=str(i)) for i, row in enumerate(rows)],
                       {"0": {"support": "a & b c d"}})["all"]
    assert scores["support_rouge_l_mean"] == 1
    assert scores["n_support_items"] == 1


def test_html_domain_and_judgement_guard():
    domain = f"<p>{ROB1}</p>"
    rows, warnings = parse_revman_risk_of_bias(package((domain,), [
        {"Study": "A", f"Domain (judgement): {domain}": "<b>Low&nbsp;risk</b>"}]))
    assert not warnings
    assert rows[0].domain == ROB1 and rows[0].tool == "rob1"
    assert rows[0].judgement == "Low risk" and rows[0].judgement_norm == "low"


def test_blank_csv_rows_fallback_and_markup_subgroup_collapse():
    raw = {"Study": "A", "Subgroup": "One", f"{ROB2} (judgement)": "Low risk",
           f"{ROB2} (support)": "<p>a &amp; b&nbsp;c</p><br>d"}
    rows, warnings = parse_revman_risk_of_bias(package(rows=[{}, {"Study": "  "}], data_rows=[
        {}, raw, {**raw, "Subgroup": "Two", f"{ROB2} (support)": "a & b c d"}, {}]))
    assert not warnings and len(rows) == 1
    assert rows[0].source_file == "data_rows_csv" and rows[0].subgroup == ""
    assert rows[0].support == "a & b c d"
    assert rows[0].support_html == raw[f"{ROB2} (support)"]
    assert parse_revman_risk_of_bias(package(rows=[{}], data_rows=[{"Study": " "}])) == ([], [])
    rows, warnings = parse_revman_risk_of_bias(package(rows=[{}, {
        "Study": "B", f"Domain (judgement): {ROB1}": "High risk"}, {}], data_rows=[raw]))
    assert not warnings and len(rows) == 1 and rows[0].source_file == "risk_of_bias_csv"


def test_outcome_source_precedence():
    rows, _ = parse_revman_risk_of_bias(package((ROB2,), [{"Study": "A", "Outcome": " Mortality ",
        "Data type": "Contrast level", "Effect measure": "RR", f"Domain (judgement): {ROB2}": "Some concerns"}],
        context=("Outcome", "Data type", "Effect measure"), data_rows=[{"Study": "Ignored", f"{ROB2} (judgement)": "High risk"}]))
    assert len(rows) == 1 and rows[0].source_file == "risk_of_bias_csv"
    assert rows[0].outcome == " Mortality " and rows[0].level == "result"
    assert rows[0].data_type_raw == "Contrast level" and rows[0].effect_measure == "RR"


def test_fallback_duplicates_and_conflicts():
    raw = {"Study": "A", "Analysis group": "1", "Analysis number": "2", "Analysis name": "Death",
           "Subgroup": "One", f"{ROB2} (judgement)": "Low risk", f"{ROB2} (support)": "Reason"}
    rows, warnings = parse_revman_risk_of_bias(package(rows=[], data_rows=[raw, dict(raw, Subgroup="Two")]))
    assert len(rows) == 1 and rows[0].subgroup == "" and not warnings
    assert rows[0].source_file == "data_rows_csv" and rows[0].level == "result"
    assert rows[0].analysis_name == "Death"
    rows, warnings = parse_revman_risk_of_bias(package(rows=[], data_rows=[raw, raw,
        {**raw, "Subgroup": "Two", f"{ROB2} (judgement)": "High risk"}]))
    assert len(rows) == 2 and [r.subgroup for r in rows] == ["One", "Two"]
    assert len(warnings) == 1 and "2 distinct" in warnings[0]


def test_quadas_no_support_blank_domain():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x-risk-of-bias.csv", "Study,Domain (judgement): Was a consecutive or random sample of patients enrolled?,Domain (judgement):  \nA,Yes,Not applicable\n")
    rows, warnings = parse_revman_risk_of_bias(buf.getvalue())
    assert rows[0].tool == rows[1].tool == "quadas2"
    assert rows[1].domain == "" and rows[1].support == "" and warnings == ["blank domain header"]


def test_empty_blanks_unknown_and_invalid():
    assert parse_revman_risk_of_bias(package(rows=[])) == ([], [])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x-risk-of-bias.csv", "")
    assert parse_revman_risk_of_bias(buf.getvalue()) == ([], [])
    rows, warnings = parse_revman_risk_of_bias(package(rows=[{"Study": "A"},
        {"Study": "B", f"Domain (support): {ROB1}": "Reason"},
        {"Study": "C", f"Domain (judgement): {ROB1}": "Novel"}]))
    assert len(rows) == 2 and rows[0].judgement_norm == ""
    assert rows[1].judgement_norm == "other" and "Novel" in warnings[0]
    with pytest.raises(ValueError, match="malformed"):
        parse_revman_risk_of_bias(b"bad")
    with pytest.raises(ValueError, match="missing"):
        parse_revman_risk_of_bias(numeric_package())


@pytest.mark.parametrize("label,norm", [("Low risk", "low"), ("Low concern", "low_concern"),
    ("High risk", "high"), ("High concern", "high_concern"), ("Unclear risk", "unclear"),
    ("Unclear", "unclear"), ("Unclear concern", "unclear_concern"), ("Yes", "yes"),
    ("No", "no"), ("Not applicable", "not_applicable"), ("Some concerns", "some_concerns"), ("", "")])
def test_normalization(label, norm):
    assert normalize_judgement(label) == norm


def test_build_join_determinism_numeric_preservation_and_unreadable(monkeypatch, tmp_path):
    task2 = Task2Gold(pmcid="PMC100", tier="cc-by", included_pmids=["1"],
                     pmid_to_study_id={"1": ["example 2020"]}, included_without_pmid=["No PMID 2021"])
    paths = seed(monkeypatch, tmp_path, gold=task2)
    write_jsonl(paths["gold"] / GOLD_FILES["task3"], [Task3Gold(
        pmcid="PMC100", tier="cc-by", included_study_ids=["Example 2020"])])
    dest = next(paths["pmc_supplementary"].rglob("*.zip"))
    dest.write_bytes(package(rows=[{"Study": study, f"Domain (judgement): {ROB1}": "Low risk"}
                                  for study in ("Example 2020", "No PMID 2021", "Missing")], base=numeric_package()))
    build_numeric_gold_for_tier("cc-by")
    numeric_paths = [paths["gold"] / GOLD_FILES["task3_numeric"], paths["numeric_report_links"],
                     paths["reports"] / "numeric_gold_summary.json"]
    before = [p.read_bytes() for p in numeric_paths]
    summary = build_rob_gold_for_tier("cc-by")
    rows = read_rob_gold("cc-by")
    assert [r.study_join for r in rows] == ["pmid", "without_pmid", "unmatched"]
    assert rows[0].study_id == "Example 2020" and rows[0].pmids == ["1"]
    assert summary.assessments_total == 3 and summary.review_study_pairs == 3
    rob_paths = [paths["gold"] / GOLD_FILES["task3_rob"], paths["rob_report_links"], paths["reports"] / "rob_gold_summary.json"]
    rob_before = [p.read_bytes() for p in rob_paths]
    build_rob_gold_for_tier("cc-by")
    assert rob_before == [p.read_bytes() for p in rob_paths]
    build_numeric_gold_for_tier("cc-by")
    assert before == [p.read_bytes() for p in numeric_paths]
    dest.write_bytes(b"bad")
    summary = build_rob_gold_for_tier("cc-by")
    assert summary.reviews_with_unreadable_package == ["PMC100"] and not read_rob_gold("cc-by")


def test_links_union_projection_fetch_dedup_and_tasks(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path)
    rows = [gold(), gold(row_id="r2", study_id="Second", pmids=["2"]),
            gold(row_id="r3", study_id="Non OA", pmids=["3"])]
    write_jsonl(paths["gold"] / GOLD_FILES["task3_rob"], rows)
    build_numeric_gold_for_tier("cc-by")
    sess = Session([Response(payload={"linksets": [{"ids": [p]} for p in ("1", "2", "3")]})])
    assert link_numeric_reports("cc-by", settings(), sess).expected == 3
    assert [r.pmid for r in read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow)] == ["1", "2", "3"]
    write_jsonl(paths["numeric_report_link_cache"], [NumericReportCacheRow(
        pmid=p, reports=[report(pmid=p, pmcid=f"PMC{p}0", oa=p != "3")]) for p in ("1", "2", "3")])
    rebuild_rob_report_links("cc-by")
    assert len(read_rob_links("cc-by")) == 3
    from cochrane_bench.tasks.numeric_gold import rebuild_numeric_report_links
    rebuild_numeric_report_links("cc-by")
    assert fetch_numeric_fulltexts("cc-by", settings(), Session([
        Response(content=b"content") for _ in range(4)])).expected == 4
    stale = paths["rob_tasks"] / "PMC100" / "obsolete.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}", encoding="utf-8")
    counts = build_rob_tasks("cc-by")
    assert counts.written == 2 and counts.skipped_without_oa == 1 and not stale.exists()
    task_paths = list(paths["rob_tasks"].rglob("*.json"))
    task = json.loads(task_paths[0].read_text(encoding="utf-8"))
    assert "judgement" not in task["items"][0] and "support" not in task["items"][0]
    assert task["items"][0]["has_support"] is True
    assert task["documents"][0]["xml_path"] is not None
    assert list(task["gold"].values())[0]["support"] == "support text"
    write_jsonl(paths["rob_report_links"], [])
    with pytest.raises(ValueError, match="refused to delete"):
        build_rob_tasks("cc-by")
    assert all(p.exists() for p in task_paths)


def test_missing_rob_gold_numeric_only(monkeypatch, tmp_path):
    seed(monkeypatch, tmp_path)
    build_numeric_gold_for_tier("cc-by")
    assert link_numeric_reports("cc-by", settings(), Session([
        Response(payload={"linksets": [{"ids": ["1"]}]})])).expected == 1


def test_tasks_missing_or_invalid_download_and_mixed_tools(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path)
    write_jsonl(paths["gold"] / GOLD_FILES["task3_rob"], [gold()])
    r = report()
    r.pdf_url = "s3://other-bucket/PMC10.1/PMC10.1.pdf"
    write_jsonl(paths["numeric_report_link_cache"], [NumericReportCacheRow(pmid="1", reports=[r])])
    rebuild_rob_report_links("cc-by")
    counts = build_rob_tasks("cc-by")
    assert counts.written == counts.documents_with_invalid_url == 1
    path = next(paths["rob_tasks"].rglob("*.json"))
    document = json.loads(path.read_text(encoding="utf-8"))["documents"][0]
    assert document["xml_path"] is None and document["pdf_path"] is None
    write_jsonl(paths["gold"] / GOLD_FILES["task3_rob"], [gold(), gold(row_id="mixed", tool="rob2")])
    with pytest.raises(AssertionError):
        build_rob_tasks("cc-by")


def test_scoring():
    rows = [gold(row_id=str(i), judgement_norm=label, judgement="Low risk" if label == "low" else "High risk")
            for i, label in enumerate(["low", "low", "high", "high"])]
    predictions = {str(i): {"judgement": label, "support": "support text"} for i, label in enumerate(
        ["Low risk", "High risk", "High risk", "High risk"])}
    result = score_rob(rows, predictions)
    assert result["rob1"]["cohen_kappa"] == pytest.approx(0.5)
    assert result["all"]["judgement_accuracy"] == 0.75
    assert result["all"]["support_rouge_l_mean"] == 1
    rows.extend([gold(row_id="missing", tool="rob2", support=""),
                 gold(row_id="blank", judgement="", judgement_norm="", support="reason")])
    result = score_rob(rows, predictions)
    assert list(result) == ["all", "rob1", "rob2"]
    assert result["rob2"]["judgement_accuracy"] == 0 and result["rob2"]["n_answered"] == 0
    assert result["rob2"]["n_support_items"] == 0
    assert result["rob1"]["n_items"] == 4 and result["rob1"]["n_support_items"] == 5
    assert result["rob1"]["support_rouge_l_mean"] == 0.8


@pytest.mark.parametrize("judgement,prediction,correct", [
    ("Moderate risk", "nonsense", False),
    ("Moderate risk", " moderate RISK ", True),
    ("Low risk", "low risk", True),
])
def test_scoring_judgement_keys(judgement, prediction, correct):
    rows = [gold(row_id="target", judgement=judgement, judgement_norm=normalize_judgement(judgement)),
            gold(row_id="high", pmcid="PMC200", judgement="High risk", judgement_norm="high")]
    predictions = {"target": {"judgement": prediction}, "high": {"judgement": "High risk"}}
    for scores in score_rob(rows, predictions).values():
        expected_accuracy = 1.0 if correct else 0.5
        assert scores["judgement_accuracy"] == expected_accuracy
        assert scores["judgement_accuracy_answered"] == expected_accuracy
        assert scores["judgement_accuracy_review_macro"] == expected_accuracy
        assert scores["cohen_kappa"] == pytest.approx(1.0 if correct else 1 / 3)


def test_review_macro_and_empty_scores():
    rows = [gold(row_id=str(i)) for i in range(3)] + [gold(row_id="other", pmcid="PMC200")]
    predictions = {str(i): {"judgement": "Low risk"} for i in range(3)}
    scores = score_rob(rows, predictions)["rob1"]
    assert scores["judgement_accuracy"] == 0.75
    assert scores["judgement_accuracy_review_macro"] == 0.5
    assert scores["cohen_kappa"] is None
    empty = score_rob([], {})["all"]
    assert empty["judgement_accuracy"] is None and empty["support_rouge_l_mean"] is None


@pytest.mark.parametrize("command", ["build-rob-gold", "build-rob-tasks"])
def test_offline_cli(monkeypatch, tmp_path, command):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("PUBMED_EMAIL", "")
    result = CliRunner().invoke(app, [command, "--tier", "all"])
    assert result.exit_code == 0, result.output
    assert "cc-by-nc" in result.output
