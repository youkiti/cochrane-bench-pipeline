"""Synthetic RevMan packages only; never load corpus CSVs or call services."""

import csv
import io
import json
import zipfile

import pytest

from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.data_io.revman_analysis_data import conversion_footnote, parse_revman_analysis_data
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import CorpusManifestEntry, NumericGoldRow, NumericReportLink, Task2Gold, Task3Gold
from cochrane_bench.tasks.build_gold import GOLD_FILES
from cochrane_bench.tasks.numeric_gold import build_numeric_gold_for_tier, write_numeric_summary

INTERVENTION_COLUMNS = (
    "Analysis group,Analysis number,Analysis name,Subgroup,Subgroup number,Applicability,"
    "Study,Study year,GIV Mean,GIV SE,Experimental mean,Experimental SD,Experimental cases,"
    "Experimental N,Control mean,Control SD,Control cases,Control N,O-E,Variance,Weight,"
    "Mean,CI start,CI end,Footnotes"
).split(",")
SETTINGS_COLUMNS = (
    "Analysis group,Analysis number,Analysis name,Analysis group name,Data source,"
    "Data source eligibility,Data type,Log-scale data,Outcome,Intervention grouping,"
    "Experimental intervention,Control intervention,Subgroup by,Filter criteria,"
    "Experimental group label,Control group label,Statistical method,Effect measure,"
    "Unit of effect measure,Analysis model,Heterogeneity estimator,Tau² CI,Subgroup estimates,"
    "Overall estimates,Test for subgroup differences,Prediction interval,Swap event and non-event,"
    "CI method,CI/PI level,Experimental cases,Experimental N,Control cases,Control N,Mean,"
    "CI start,CI end,PI start,PI end,Heterogeneity Tau²,Tau² CI start,Tau² CI end,"
    "Heterogeneity Chi²,Heterogeneity df,Heterogeneity P,Heterogeneity I²,Effect Z,Effect T,"
    "Effect P,Subgroup Chi²,Subgroup df,Subgroup P,Subgroup I²,ID"
).split(",")
DTA_COLUMNS = (
    "Analysis number,Analysis name,Test number,Test name,Subgroup by,Subgroup item,Subgroup,"
    "Study,TP,FP,FN,TN,Sensitivity,Sens CI start,Sens CI end,Specificity,Spec CI start,Spec CI end"
).split(",")
RESULT_COLUMNS = (
    "Study,Outcome,Data type,Effect measure,Arm,Reference arm,Sample size,Cases,Mean,SD,SE,"
    "Variance,CI level,CI start,CI end,Exp mean,Exp CI start,Exp CI end,t-test,z-test,P value,"
    "Covariance method,Covariance,Other arm 1,Other arm 2,Correlation arm 1,Correlation arm 2,"
    "Correlation,Other mean,Other SE,Other variance,Other CI level,Other CI start,Other CI end,"
    "Other exp mean,Other exp CI start,Other exp CI end,Other t-test,Other z-test,Other P value,Footnotes"
).split(",")


def package(rows=None, settings=None, results=None, dta=False):
    if rows is None:
        rows = [raw_row()]
    if settings is None:
        settings = [setting()]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        files = [("analysis-data", "data-rows", DTA_COLUMNS if dta else INTERVENTION_COLUMNS, rows),
                 ("study-data", "study-results", RESULT_COLUMNS, results or [])]
        if not dta:
            files.append(("analysis-data", "overall-estimates-and-settings", SETTINGS_COLUMNS, settings))
        else:
            zf.writestr("CD999999-analysis-data/CD999999-parameters.csv", "Parameter,Value\n")
        for folder, name, columns, data in files:
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(data)
            zf.writestr(f"CD999999-{folder}/CD999999-{name}.csv", stream.getvalue().encode("utf-8-sig"))
    return buf.getvalue()


def raw_row(**changes):
    row = dict.fromkeys(INTERVENTION_COLUMNS, "")
    row.update({c: "0.0" for c in (
        "GIV Mean", "GIV SE", "Experimental mean", "Experimental SD", "Control mean",
        "Control SD", "O-E", "Variance",
    )})
    row.update({"Analysis group": "1", "Analysis number": "1", "Analysis name": "Outcome A",
                "Study": "Example 2020", "Study year": "2020", "Experimental cases": "0",
                "Experimental N": "20", "Control cases": "0", "Control N": "30.0",
                "Weight": "12.3", "Mean": "3.4", "CI start": "1.2", "CI end": "5.6"})
    row.update(changes)
    return row


def setting(kind="Dichotomous", **changes):
    row = {"Analysis group": "1", "Analysis number": "1", "Analysis name": "Outcome A",
           "Data type": kind, "Analysis group name": "Group A", "Outcome": "Outcome B",
           "Data source": "Custom input", "Effect measure": "Risk Ratio", "Log-scale data": "Yes",
           "Experimental intervention": "Intervention", "Control intervention": "Comparator",
           "Experimental group label": "Treatment", "Control group label": "Control"}
    row.update(changes)
    return row


def seed(monkeypatch, tmp_path, tier="cc-by", pmcid="PMC100", rows=None, gold=None):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    paths = tier_paths(tier)
    gold = gold or Task2Gold(pmcid=pmcid, tier=tier, included_pmids=["1"],
                            pmid_to_study_id={"1": ["example 2020"]})
    write_jsonl(paths["gold"] / GOLD_FILES["task2"], [gold])
    write_jsonl(paths["manifest"], [CorpusManifestEntry(
        pmcid=pmcid, tier=tier, license="CC BY" if tier == "cc-by" else "CC BY-NC")])
    dest = paths["pmc_supplementary"] / pmcid / "CD999999-SUP-01-dataPackage.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(package(rows=rows))
    return paths


def test_field_sets_and_filler_trap():
    rows, warnings = parse_revman_analysis_data(package())
    assert warnings == []
    row = rows[0]
    assert row.values == {"experimental_cases": "0", "experimental_n": "20",
                          "control_cases": "0", "control_n": "30.0"}
    assert row.provenance == "unknown"
    assert row.analysis_group_name == "Group A"
    assert row.experimental_group_label == "Treatment"
    assert row.log_scale == "Yes"
    assert row.outcome == "Outcome B"
    assert row.study_year == "2020"
    rows, _ = parse_revman_analysis_data(package(
        rows=[raw_row(**{"Experimental mean": "10.000", "Experimental SD": "2.50"})],
        settings=[setting("cOnTiNuOuS")],
    ))
    assert rows[0].values == {"experimental_mean": "10.000", "experimental_sd": "2.50",
                             "experimental_n": "20", "control_mean": "0.0",
                             "control_sd": "0.0", "control_n": "30.0"}
    assert set(rows[0].values).isdisjoint({"weight", "mean", "ci_start", "ci_end"})


def test_dta_shape():
    rows, warnings = parse_revman_analysis_data(package(dta=True, rows=[{
        "Analysis number": "2", "Analysis name": "Diagnosis", "Test number": "3",
        "Test name": "Test A", "Subgroup by": "Setting", "Subgroup item": "Clinic",
        "Subgroup": "Urban", "Study": "Example 2020", "TP": "4", "FP": "2",
        "FN": "3", "TN": "9", "Sensitivity": "0.5", "Specificity": "0.8",
    }]))
    assert not warnings
    assert rows[0].values == {"tp": "4", "fp": "2", "fn": "3", "tn": "9"}
    assert rows[0].test_number == "3"
    assert rows[0].subgroup_by == "Setting"
    assert rows[0].subgroup_item == "Clinic"
    assert rows[0].data_type == "dta"


def test_intervention_context_sources():
    rows, warnings = parse_revman_analysis_data(package(
        rows=[raw_row(**{"Analysis name": "Row name", "Subgroup": "Row subgroup", "Subgroup number": "2"})],
        settings=[setting(**{"Subgroup by": "Setting subgroup"})],
    ))
    assert not warnings
    context = rows[0].model_dump(exclude={"study", "study_year", "footnotes", "values",
                                        "provenance", "provenance_signals"})
    assert context == {
        "analysis_group": "1", "analysis_number": "1", "analysis_name": "Outcome A",
        "analysis_group_name": "Group A", "outcome": "Outcome B", "data_type": "dichotomous",
        "data_type_raw": "Dichotomous", "effect_measure": "Risk Ratio", "log_scale": "Yes",
        "data_source": "Custom input", "experimental_intervention": "Intervention",
        "control_intervention": "Comparator", "experimental_group_label": "Treatment",
        "control_group_label": "Control", "subgroup": "Row subgroup", "subgroup_number": "2",
        "test_number": "", "test_name": "", "subgroup_by": "Setting subgroup", "subgroup_item": "",
    }


def test_dta_shared_study_is_not_a_provenance_signal():
    rows, warnings = parse_revman_analysis_data(package(dta=True, rows=[{
        "Analysis number": "1", "Analysis name": "Diagnosis", "Test number": "1",
        "Study": study, "TP": "4", "FP": "2", "FN": "3", "TN": "9",
    } for study in ("X 2021 [A]", "X 2021 [B]")]))
    assert not warnings
    assert len(rows) == 2
    assert all(row.provenance == "unknown" and row.provenance_signals == [] for row in rows)


@pytest.mark.parametrize("kind, expected", [("Generic inverse variance", "giv"), ("GIV", "giv"),
                                            ("Contrast level", "giv"), (" contrast LEVEL ", "giv"),
                                            ("Log rank O-E", "o_e")])
def test_giv_oe(kind, expected):
    rows, warnings = parse_revman_analysis_data(package(settings=[setting(kind)], rows=[raw_row(**{
        "Experimental N": "0.0", "Control N": "45.5", "GIV Mean": "1.20", "GIV SE": "0.30",
        "O-E": "-4.0", "Variance": "3.0",
    })]))
    row = rows[0]
    assert warnings == []
    assert row.data_type == expected
    assert "giv_or_oe_data_type" in row.provenance_signals
    if expected == "giv":
        assert row.values == {"giv_mean": "1.20", "giv_se": "0.30", "control_n": "45.5"}
        assert "non_integer_count" in row.provenance_signals
    else:
        assert row.values == {"o_e": "-4.0", "variance": "3.0"}


def test_unknown_missing_settings_and_header_only():
    rows, warnings = parse_revman_analysis_data(package(settings=[setting("Unsupported")]))
    assert rows == [] and "unknown data type" in warnings[0]
    rows, warnings = parse_revman_analysis_data(package(settings=[]))
    assert rows == [] and "missing" in warnings[0]
    assert parse_revman_analysis_data(package(rows=[], settings=[])) == ([], [])
    assert parse_revman_analysis_data(package(rows=[], dta=True)) == ([], [])


@pytest.mark.parametrize("note", [
    "Calculated from tables", "computed", "derived", "imputed", "converted", "approximated",
    "design effect", "intra-cluster", "intracluster", "ICC", "effective sample size",
    "standard error", "confidence interval", "median", "interquartile", "IQR",
    "read from graph", "extracted from the figure", "digitised", "digitized",
    "combined arms", "pooled groups", "merged groups", "split control", "divided sample",
    "halved group", "unpublished data", "personal communication", "provided by the study authors",
])
def test_conversion_terms(note):
    assert conversion_footnote(f"<p>{note}</p>")


@pytest.mark.parametrize("note", [
    "36 mg/mL arm; control group split to avoid double-counting",
    "8 mg/mL; control group split to avoid double counting",
    "NSP EC arm; control arm split to avoid double-counting. Study product use and numbers at &nbsp;by follow up correspondence.",
    "Corvatide counts halved to avoid double counting.",
    "LEN group halved to avoid double counting",
    "Two NRT only arms combined for comparator",
    "EC arm combines data from preferred flavour and tobacco flavour arms",
    "Intervention arm contains data from EC + placebo patch and EC + no patch study arms",
    "Menthol and tobacco flavour arms were combined",
    "Data provided by author. Values collapse NRT active and placebo conditions (authors report no interaction found).",
    "All arms received text messaging. Media literacy e-learning v control &amp; incentives v control combines multiple study arms",
    "SD estimated from p &lt; 0.05",
    "SD estimated from correlations.",
    "Missing standard deviation was estimated using glimmer variability across five synthetic cohorts",
    "N at follow-up not provided, so N at baseline used",
    "n followed up not reported; n randomized used as denominators",
    "Data provided by author.",
    "FBNP EC arm; control group split to avoid double-counting. Study product use and numbers at follow up by correspondence.",
    "Sample size adjusted to account for clustering",
])
def test_conversion_footnote_real_wordings(note):
    assert conversion_footnote(note)


@pytest.mark.parametrize("note", [
    "Data not adjusted for cluster-like design. A synthetic sensitivity check retained the glimmer-score result.",
    "Data not adjusted for cluster-like trial design. Alternative weighting retained the lantern-score conclusion.",
    "Gravimetrically estimated glimmer loss was assessed using lantern volume and bead weight",
    "Estimated blood loss",
    "Systolic blood pressure above 20% of baseline.",
    "This contrast omits readings from the corvatide multidose arm",
    "Data are 2.4% nicotine compared to no-nicotine; 1.8% nicotine arm reported elsewhere",
    "Both arms received matched text message support",
    "Corvatide group includes IVI, IM and oral lumetrin.",
    "Change from baseline.",
    "Measured 3 months postpartum by telephonic interview.",
])
def test_conversion_footnote_outcome_descriptions_do_not_match(note):
    assert not conversion_footnote(note)


@pytest.mark.parametrize("note", ["Systolic blood pressure above 20% of baseline.", "Estimated blood loss"])
def test_nonconversion_outcome_description(note):
    rows, _ = parse_revman_analysis_data(package(rows=[raw_row(Footnotes=note)]))
    assert rows[0].provenance == "unknown"
    assert rows[0].provenance_signals == []


@pytest.mark.parametrize("column,value,signal", [
    ("Experimental N", "45.5", "non_integer_count"),
    ("Control cases", "1.1", "non_integer_count"),
    ("Footnotes", "<b>SD</b> calculated from SE", "conversion_footnote"),
])
def test_row_provenance(column, value, signal):
    rows, _ = parse_revman_analysis_data(package(rows=[raw_row(**{column: value})]))
    assert rows[0].provenance_signals == [signal]
    assert rows[0].provenance == "derived_suspected"


DICHOTOMOUS_ROW = {"Experimental cases": "2", "Experimental N": "20", "Control cases": "1", "Control N": "30"}
CONTINUOUS_ROW = {"Experimental mean": "78", "Experimental SD": "11.3", "Experimental N": "20",
                  "Control mean": "70", "Control SD": "9.1", "Control N": "30"}


def arm(**changes):
    row = {"Study": "Example 2020", "Outcome": "Another name", "Data type": "Arm level"}
    row.update(changes)
    return row


def study_results_signals(kind, data, results):
    rows, warnings = parse_revman_analysis_data(package(
        settings=[setting(kind)], rows=[raw_row(**data)], results=results))
    assert warnings == []
    return [s for s in rows[0].provenance_signals if s.startswith("study_results_")], rows[0]


@pytest.mark.parametrize("results, expected", [
    ([], []),
    ([arm(Study="Other 2021", Cases="9", **{"Sample size": "99"})], []),
    ([arm(Mean="5", SD="1", **{"Sample size": "20"})], []),
    ([arm(Cases="2", **{"Sample size": "20"}), arm(Cases="1", **{"Sample size": "30"})], []),
    ([arm(Cases="2", **{"Sample size": "20"}), arm(Cases="4", **{"Sample size": "30"})],
     ["study_results_value_mismatch"]),
    ([arm(Cases="2", **{"Sample size": "20"})], ["study_results_value_mismatch"]),
    ([arm(Cases="2.0", **{"Sample size": "20.00"}), arm(Cases="1", **{"Sample size": "30"})], []),
    ([arm(Cases="9", **{"Sample size": "99", "Data type": "Contrast level"})], []),
    ([arm(Cases="2", **{"Sample size": "20", "Footnotes": "Sample size adjusted to account for clustering"}),
      arm(Cases="1", **{"Sample size": "30"})], ["study_results_conversion_footnote"]),
    ([arm(Cases="2", **{"Sample size": "20", "Footnotes": "Change from baseline."}),
      arm(Cases="1", **{"Sample size": "30"})], []),
])
def test_study_results_dichotomous(results, expected):
    signals, row = study_results_signals("Dichotomous", DICHOTOMOUS_ROW, results)
    assert signals == expected
    assert row.provenance == ("derived_suspected" if expected else "unknown")


def test_study_results_blank_data_row_side_is_not_compared():
    results = [arm(Cases="2", **{"Sample size": "20"}), arm(Cases="1", **{"Sample size": "30"})]
    blank = {"Experimental cases": "", "Experimental N": "", "Control cases": "", "Control N": ""}
    assert study_results_signals("Dichotomous", blank, results)[0] == []
    half = {"Experimental cases": "2", "Experimental N": "20", "Control cases": "", "Control N": ""}
    assert study_results_signals("Dichotomous", half, results)[0] == []
    off = {"Experimental cases": "5", "Experimental N": "20", "Control cases": "", "Control N": ""}
    assert study_results_signals("Dichotomous", off, results)[0] == ["study_results_value_mismatch"]


def test_study_results_real_zero_and_blank_cases():
    zero = {"Experimental cases": "0", "Experimental N": "20", "Control cases": "0", "Control N": "30"}
    both = [arm(Cases="0", **{"Sample size": "20"}), arm(Cases="0", **{"Sample size": "30"})]
    assert study_results_signals("Dichotomous", zero, both)[0] == []
    # a blank Cases cell is absent, never a zero: the other kind's value makes the study comparable
    blank = [arm(Cases="", **{"Sample size": "20"}), arm(Cases="0", **{"Sample size": "30"})]
    assert study_results_signals("Dichotomous", zero, blank)[0] == ["study_results_value_mismatch"]
    only_blank = [arm(Cases="", **{"Sample size": "20"}), arm(Cases="", **{"Sample size": "30"})]
    assert study_results_signals("Dichotomous", zero, only_blank)[0] == []


def test_study_results_continuous_unrounded_sd_with_ci():
    results = [arm(Mean="78.0", SD="11.255522962876789", **{"Sample size": "20", "CI start": "128.9"}),
               arm(Mean="70", SD="9.1", **{"Sample size": "30"})]
    signals, row = study_results_signals("Continuous", CONTINUOUS_ROW, results)
    assert signals == ["study_results_sd_from_se_or_ci", "study_results_value_mismatch"]
    assert row.provenance == "derived_suspected"


@pytest.mark.parametrize("column", ["SE", "CI start"])
def test_study_results_sd_signal_columns(column):
    results = [arm(Mean="78", SD="11.3", **{"Sample size": "20", column: "0.5"}),
               arm(Mean="70", SD="9.1", **{"Sample size": "30"})]
    assert study_results_signals("Continuous", CONTINUOUS_ROW, results)[0] == ["study_results_sd_from_se_or_ci"]


@pytest.mark.parametrize("column", ["P value", "t-test"])
def test_study_results_sd_signal_ignores_test_columns(column):
    results = [arm(Mean="78", SD="11.3", **{"Sample size": "20", column: "0.5"}),
               arm(Mean="70", SD="9.1", **{"Sample size": "30"})]
    assert study_results_signals("Continuous", CONTINUOUS_ROW, results)[0] == []


def test_study_results_continuous_footnote_on_mean_n_match():
    results = [arm(Mean="78", SD="12", **{"Sample size": "20", "Footnotes": "SD estimated from correlations."}),
               arm(Mean="70", SD="9.1", **{"Sample size": "30"})]
    assert study_results_signals("Continuous", CONTINUOUS_ROW, results)[0] == [
        "study_results_conversion_footnote", "study_results_value_mismatch"]


@pytest.mark.parametrize("kind, data", [("Generic inverse variance", {"GIV Mean": "1.2", "GIV SE": "0.3"}),
                                        ("Log rank O-E", {"O-E": "-4.0", "Variance": "3.0"})])
def test_study_results_not_applied_to_other_kinds(kind, data):
    results = [arm(Cases="9", Mean="9", **{"Sample size": "99", "SE": "1"})]
    assert study_results_signals(kind, data, results)[0] == []


def test_study_results_not_applied_to_dta():
    rows, _ = parse_revman_analysis_data(package(dta=True, rows=[{
        "Analysis number": "1", "Analysis name": "Diagnosis", "Test number": "1",
        "Study": "Example 2020", "TP": "4", "FP": "2", "FN": "3", "TN": "9"}],
        results=[arm(Cases="9", **{"Sample size": "99"})]))
    assert rows[0].provenance_signals == []


def test_shared_study_within_analysis_subgroup_only():
    rows, _ = parse_revman_analysis_data(package(rows=[raw_row(), raw_row(Study="EXAMPLE 2020"),
                                                              raw_row(Subgroup="Other")]))
    assert rows[0].provenance_signals == rows[1].provenance_signals == ["shared_study_in_analysis"]
    assert rows[2].provenance == "unknown"
    assert all(r.provenance != "as_reported" for r in rows)


def test_joins_determinism_and_summary(monkeypatch, tmp_path):
    gold = Task2Gold(pmcid="PMC100", tier="cc-by", included_pmids=["3", "1", "2"],
                    pmid_to_study_id={"3": ["example 2020"], "1": ["example 2020"],
                                      "2": ["ambiguous 2021"], "9": ["excluded"]},
                    included_without_pmid=["No PMID 2022", "AMBIGUOUS 2021"])
    paths = seed(monkeypatch, tmp_path, gold=gold, rows=[raw_row(), raw_row(Study="No PMID 2022"),
                 raw_row(Study="Unknown"), raw_row(Study="Ambiguous 2021"), raw_row(Study="Excluded")])
    write_jsonl(paths["gold"] / GOLD_FILES["task3"], [Task3Gold(
        pmcid="PMC100", tier="cc-by", included_study_ids=["EXAMPLE 2020", "Ambiguous 2021"])])
    result = build_numeric_gold_for_tier("cc-by")
    output = paths["gold"] / GOLD_FILES["task3_numeric"]
    first = output.read_bytes()
    assert build_numeric_gold_for_tier("cc-by") == result
    assert output.read_bytes() == first
    rows = read_jsonl(output, NumericGoldRow)
    assert [r.study_join for r in rows] == ["pmid", "without_pmid", "unmatched", "unmatched", "unmatched"]
    assert rows[0].pmids == ["1", "3"]
    assert rows[0].study_id == "EXAMPLE 2020"
    assert rows[1].study_id == "No PMID 2022"
    assert rows[3].study_id == "Ambiguous 2021" and rows[3].pmids == []
    assert len({r.row_id for r in rows}) == 5
    assert result.rows_total == result.review_study_pairs == 5
    assert result.pairs_with_pmid == 1
    assert result.pmids_total == result.pmids_unresolved == 2
    assert result.pmids_with_pmc_report == result.pmids_with_oa_report == 0
    assert result.pmc_reports_distinct == result.oa_reports_distinct == 0
    assert result.data_packages_found == result.reviews_with_task2_and_package == 1
    assert json.loads((paths["reports"] / "numeric_gold_summary.json").read_text()) == result.model_dump()


def test_tier_separation(monkeypatch, tmp_path):
    reviews = {"cc-by": "PMC100", "cc-by-nc": "PMC200"}
    paths_by_tier = {tier: seed(monkeypatch, tmp_path, tier=tier, pmcid=pmcid)
                     for tier, pmcid in reviews.items()}
    for tier in reviews:
        build_numeric_gold_for_tier(tier)
    for tier, pmcid in reviews.items():
        paths = paths_by_tier[tier]
        rows = read_jsonl(paths["gold"] / GOLD_FILES["task3_numeric"], NumericGoldRow)
        assert {r.pmcid for r in rows} == {pmcid}
        assert not {r.pmcid for r in rows} & (set(reviews.values()) - {pmcid})
        assert {r.tier for r in rows} == {tier}
        assert {r.license for r in rows} == {"CC BY" if tier == "cc-by" else "CC BY-NC"}


@pytest.mark.parametrize("mismatch", ["gold", "manifest", "missing_manifest"])
def test_fail_closed_tier_guard(monkeypatch, tmp_path, mismatch):
    paths = seed(monkeypatch, tmp_path)
    if mismatch == "gold":
        write_jsonl(paths["gold"] / GOLD_FILES["task2"], [Task2Gold(pmcid="PMC100", tier="cc-by-nc")])
    else:
        write_jsonl(paths["manifest"], [] if mismatch == "missing_manifest" else [
            CorpusManifestEntry(pmcid="PMC100", tier="cc-by-nc", license="CC BY-NC")])
    with pytest.raises(ValueError, match="PMC100"):
        build_numeric_gold_for_tier("cc-by")
    assert not (paths["gold"] / GOLD_FILES["task3_numeric"]).exists()


def test_header_only_and_duplicate_keys_build(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path, rows=[])
    assert build_numeric_gold_for_tier("cc-by").rows_total == 0
    assert (paths["gold"] / GOLD_FILES["task3_numeric"]).read_bytes() == b""
    seed(monkeypatch, tmp_path, rows=[raw_row(), raw_row()])
    build_numeric_gold_for_tier("cc-by")
    rows = read_jsonl(paths["gold"] / GOLD_FILES["task3_numeric"], NumericGoldRow)
    assert rows[0].row_id != rows[1].row_id


@pytest.mark.parametrize("task3_labels", [None, [], ["Other 2020"], ["Other review"]])
def test_join_csv_display_fallback(monkeypatch, tmp_path, task3_labels):
    paths = seed(monkeypatch, tmp_path, rows=[raw_row(), raw_row(Study="EXAMPLE 2020")])
    if task3_labels is not None:
        write_jsonl(paths["gold"] / GOLD_FILES["task3"], [Task3Gold(
            pmcid="PMC200" if task3_labels == ["Other review"] else "PMC100",
            tier="cc-by", included_study_ids=task3_labels)])
    build_numeric_gold_for_tier("cc-by")
    rows = read_jsonl(paths["gold"] / GOLD_FILES["task3_numeric"], NumericGoldRow)
    assert [r.study_id for r in rows] == ["Example 2020", "Example 2020"]
    assert all(r.study_join == "pmid" and r.pmids == ["1"] for r in rows)


def test_task3_tier_guard(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path)
    write_jsonl(paths["gold"] / GOLD_FILES["task3"], [Task3Gold(pmcid="PMC100", tier="cc-by-nc")])
    with pytest.raises(ValueError, match="Task 3 tier mismatch"):
        build_numeric_gold_for_tier("cc-by")


def test_unreadable_package_continues_and_summary_rechecks(monkeypatch, tmp_path, caplog):
    paths = seed(monkeypatch, tmp_path)
    write_jsonl(paths["gold"] / GOLD_FILES["task2"], [
        Task2Gold(pmcid=p, tier="cc-by", included_without_pmid=["Example 2020"])
        for p in ("PMC100", "PMC200")])
    write_jsonl(paths["manifest"], [CorpusManifestEntry(pmcid=p, tier="cc-by", license="CC BY")
                                   for p in ("PMC100", "PMC200")])
    corrupt = paths["pmc_supplementary"] / "PMC200" / "CD999999-SUP-01-dataPackage.zip"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"not a zip")
    summary = build_numeric_gold_for_tier("cc-by")
    assert summary.rows_total == 1
    assert summary.reviews_with_unreadable_package == ["PMC200"]
    assert [r.pmcid for r in read_jsonl(paths["gold"] / GOLD_FILES["task3_numeric"], NumericGoldRow)] == ["PMC100"]
    assert len([r for r in caplog.records if "PMC200" in r.message]) == 1
    caplog.clear()
    assert write_numeric_summary("cc-by").reviews_with_unreadable_package == ["PMC200"]
    assert not caplog.records


def test_ragged_csv_rows():
    buf = io.BytesIO()
    data = package(rows=[raw_row(), raw_row(**{"Analysis group": "2", "Analysis number": "2"})])
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(buf, "w") as target:
        for name in source.namelist():
            content = source.read(name)
            if name.endswith("-study-results.csv"):
                content = b"Study,Outcome,SD,SE,Footnotes\nExample 2020,Outcome B\n"
            elif name.endswith("-overall-estimates-and-settings.csv"):
                content = (b"Analysis group,Analysis number,Data type,Outcome,Analysis name\n"
                           b"1,1,Continuous,Outcome B\n2,2\n")
            target.writestr(name, content)
    rows, warnings = parse_revman_analysis_data(buf.getvalue())
    assert len(warnings) == 1 and "unknown data type" in warnings[0]
    assert len(rows) == 1 and rows[0].analysis_name == ""


def test_gold_rebuild_reprojects_cached_links(monkeypatch, tmp_path):
    from cochrane_bench.config.settings import Settings
    from cochrane_bench.tasks.numeric_report_links import link_numeric_reports

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"linksets": [{"ids": ["1"]}]}

    class Session:
        def get(self, *args, **kwargs):
            return Response()

    monkeypatch.setattr("cochrane_bench.tasks.numeric_report_links.time.sleep", lambda _: None)
    paths = seed(monkeypatch, tmp_path)
    build_numeric_gold_for_tier("cc-by")
    link_numeric_reports("cc-by", Settings(pubmed_email="test@example.invalid", _env_file=None), Session())
    write_jsonl(paths["gold"] / GOLD_FILES["task2"], [Task2Gold(
        pmcid="PMC100", tier="cc-by", included_without_pmid=["Example 2020"])])
    summary = build_numeric_gold_for_tier("cc-by")
    links = read_jsonl(paths["numeric_report_links"], NumericReportLink)
    assert len(links) == 1 and links[0].pmids == [] and links[0].reports == []
    assert summary.pmids_total == summary.pmids_unresolved == summary.pairs_with_pmid == 0
