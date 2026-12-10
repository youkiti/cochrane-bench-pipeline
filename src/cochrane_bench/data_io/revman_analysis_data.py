"""Pure offline extraction of author-entered numbers from RevMan CSV packages.

Automatic provenance is unknown or derived_suspected, never as_reported: that
label requires checking the included report's full text.
"""

from __future__ import annotations

import csv
import html
import io
import re
import zipfile
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation

from cochrane_bench.schemas import NumericAnalysisRow
from cochrane_bench.text_utils import normalize_whitespace, study_key

VALUE_COLUMNS = {
    "dichotomous": ("Experimental cases", "Experimental N", "Control cases", "Control N"),
    "continuous": (
        "Experimental mean", "Experimental SD", "Experimental N",
        "Control mean", "Control SD", "Control N",
    ),
    "giv": ("GIV Mean", "GIV SE"),
    "o_e": ("O-E", "Variance"),
    "dta": ("TP", "FP", "FN", "TN"),
}
COUNT_FIELDS = {
    "experimental_cases", "experimental_n", "control_cases", "control_n",
    "tp", "fp", "fn", "tn",
}
INTERVENTION_CONTEXT_COLUMNS = {
    "analysis_group": ("overall_settings", "Analysis group"),
    "analysis_number": ("overall_settings", "Analysis number"),
    "analysis_name": ("overall_settings", "Analysis name"),
    "analysis_group_name": ("overall_settings", "Analysis group name"),
    "outcome": ("overall_settings", "Outcome"),
    "effect_measure": ("overall_settings", "Effect measure"),
    "log_scale": ("overall_settings", "Log-scale data"),
    "data_source": ("overall_settings", "Data source"),
    "experimental_intervention": ("overall_settings", "Experimental intervention"),
    "control_intervention": ("overall_settings", "Control intervention"),
    "experimental_group_label": ("overall_settings", "Experimental group label"),
    "control_group_label": ("overall_settings", "Control group label"),
    "subgroup_by": ("overall_settings", "Subgroup by"),
    "subgroup": ("data_row", "Subgroup"),
    "subgroup_number": ("data_row", "Subgroup number"),
}
DTA_CONTEXT_COLUMNS = {
    "analysis_number": ("data_row", "Analysis number"),
    "analysis_name": ("data_row", "Analysis name"),
    "test_number": ("data_row", "Test number"),
    "test_name": ("data_row", "Test name"),
    "subgroup_by": ("data_row", "Subgroup by"),
    "subgroup_item": ("data_row", "Subgroup item"),
    "subgroup": ("data_row", "Subgroup"),
}
_CONVERSION = re.compile(
    r"\b(?:calculated|computed|derived|imputed|converted|approximated|"
    r"design\s+effect|intra[-\s]?cluster|ICC|effective\s+sample\s+size|"
    r"standard\s+error|confidence\s+interval|median|interquartile|IQR|"
    r"(?:read|extracted)\s+from\s+(?:a\s+|the\s+)?(?:graph|figure)|"
    r"digitised|digitized|(?:combined|pooled|merged)\s+(?:arms?|groups?)|"
    r"(?:split|divided|halved)\s+(?:the\s+)?(?:control|sample|groups?|arms?)|"
    r"unpublished\s+data|personal\s+communication|"
    r"provided\s+by\s+the\s+(?:study\s+)?authors?)\b",
    re.IGNORECASE,
)

# Real footnote wordings that put the verb after the noun; each pattern is one
# kind of conversion and stays narrow, because bare "combined", "estimated",
# "cluster" or "author" also occur in ordinary outcome descriptions.
_CONVERSION_KINDS = (
    # a group split or halved so that it is not counted twice
    re.compile(r"\b(?:split|halved|divided)\s+to\s+avoid\s+double[-\s]?counting", re.IGNORECASE),
    # arms combined into one comparison
    re.compile(r"\b(?:arms?|groups?|conditions)\s+(?:were\s+|was\s+)?combined\b", re.IGNORECASE),
    re.compile(r"\bcombines?\s+(?:data\s+from|multiple)\b", re.IGNORECASE),
    re.compile(r"\bcontains\s+data\s+from\b.*\barms?\b", re.IGNORECASE),
    re.compile(r"\bvalues\s+collapse\b", re.IGNORECASE),
    # SD estimated rather than reported
    re.compile(r"\b(?:SD|standard\s+deviations?)\b[^.;]*\bestimated\b", re.IGNORECASE),
    # denominator substituted, or numbers supplied by the authors
    re.compile(r"\bat\s+baseline\s+used\b", re.IGNORECASE),
    re.compile(r"\bused\s+as\s+(?:the\s+)?denominators?\b", re.IGNORECASE),
    re.compile(r"\bdata\s+provided\s+by\s+(?:the\s+)?(?:study\s+)?authors?\b", re.IGNORECASE),
    re.compile(r"\badjusted\s+to\s+account\s+for\s+clustering\b", re.IGNORECASE),
)


def plain_text(text: str) -> str:
    """Replace HTML tags with spaces, decode entities and collapse whitespace."""
    return normalize_whitespace(html.unescape(re.sub(r"<[^>]*>", " ", text)))


def conversion_footnote(text: str) -> bool:
    text = plain_text(text)
    return bool(_CONVERSION.search(text)) or any(kind.search(text) for kind in _CONVERSION_KINDS)


def numeric_value(text: str) -> Decimal | None:
    try:
        value = Decimal(text.strip())
        return value if value.is_finite() else None
    except InvalidOperation:
        return None


def _field(column: str) -> str:
    return column.lower().replace(" ", "_").replace("-", "_")


def _study_results_signals(kind: str, values: dict[str, str], results: list[dict[str, str]]) -> set[str]:
    """Compare a data row with the arm-level rows of the study-results file.

    Measured on real packages: study-results has one row per arm; the Data type
    column is "Arm level" (or "Contrast level" for some rows); an absent cell
    is blank, and 0 is a real value (unlike data-rows, where RevMan zero-fills
    cells that do not apply); SD can be an unrounded conversion result next to
    a filled CI start. The Outcome names differ from the analysis names, so
    rows are matched by their numbers, not by outcome.
    """
    arms = [r for r in results if r.get("Data type", "").strip().casefold() == "arm level"]
    sides = ("experimental", "control")
    side_values = {s: {f: numeric_value(values.get(f"{s}_{f}", "")) for f in ("cases", "mean", "sd", "n")} for s in sides}

    def equals(arm: dict[str, str], column: str, expected: Decimal | None) -> bool:
        actual = numeric_value(arm.get(column, ""))
        return actual is not None and expected is not None and actual == expected

    def n_match(arm: dict[str, str], side: str) -> bool:
        return equals(arm, "Sample size", side_values[side]["n"])

    if kind == "dichotomous":
        lead = "Cases"
        mean_n_matches = {s: [] for s in sides}
        reproduced = {s: [a for a in arms if equals(a, "Cases", side_values[s]["cases"]) and n_match(a, s)] for s in sides}
    else:
        lead = "Mean"
        mean_n_matches = {s: [a for a in arms if equals(a, "Mean", side_values[s]["mean"]) and n_match(a, s)] for s in sides}
        reproduced = {s: [a for a in mean_n_matches[s] if equals(a, "SD", side_values[s]["sd"])] for s in sides}
    required = ("cases", "n") if kind == "dichotomous" else ("mean", "sd", "n")
    # A side with a blank or non-numeric required value has nothing to compare.
    comparable = [s for s in sides if all(side_values[s][f] is not None for f in required)]
    signals = set()
    if (any(numeric_value(a.get(lead, "")) is not None for a in arms)
            and any(not reproduced[s] for s in comparable)):
        signals.add("study_results_value_mismatch")
    if kind == "continuous" and any(
            a.get("SE", "").strip() or a.get("CI start", "").strip()
            for s in sides for a in mean_n_matches[s]):
        signals.add("study_results_sd_from_se_or_ci")
    footnote_arms = [a for s in sides for a in (reproduced[s] if kind == "dichotomous" else mean_n_matches[s])]
    if any(conversion_footnote(a.get("Footnotes", "")) for a in footnote_arms):
        signals.add("study_results_conversion_footnote")
    return signals


def _data_type(raw: str) -> str | None:
    # Dichotomous, Continuous, DTA and "Contrast level" (generic inverse
    # variance) were seen on real packages; the O-E mapping is still unverified.
    value = raw.strip().casefold()
    if value in {"dichotomous", "continuous"}:
        return value
    if value == "contrast level":
        return "giv"
    if "o-e" in value:
        return "o_e"
    if "inverse variance" in value or value == "giv":
        return "giv"
    return None


def _read_csv(zf: zipfile.ZipFile, suffix: str) -> tuple[list[str], list[dict[str, str]]]:
    members = sorted(name for name in zf.namelist() if name.lower().endswith(suffix))
    if len(members) > 1:
        raise ValueError(f"multiple CSV members ending in {suffix}")
    if not members:
        return [], []
    reader = csv.DictReader(io.StringIO(zf.read(members[0]).decode("utf-8-sig")))
    return list(reader.fieldnames or []), [{k: (v or "") for k, v in row.items() if k is not None} for row in reader]


def analysis_key(row: NumericAnalysisRow) -> tuple[str, ...]:
    if row.data_type == "dta":
        return (row.analysis_number, row.test_number, row.subgroup)
    return (row.analysis_group, row.analysis_number, row.subgroup, row.subgroup_number)


def parse_revman_analysis_data(data: bytes) -> tuple[list[NumericAnalysisRow], list[str]]:
    """Return CSV-order numeric rows and warnings, without any network or disk IO."""
    warnings: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        columns, raw_rows = _read_csv(zf, "-data-rows.csv")
        _, settings = _read_csv(zf, "-overall-estimates-and-settings.csv")
        _, results = _read_csv(zf, "-study-results.csv")
    if not columns:
        return [], ["missing data-rows.csv"]
    if not raw_rows:
        return [], []
    dta = "TP" in columns
    settings_by_key = {}
    ambiguous = set()
    for setting in settings:
        key = (setting.get("Analysis group", ""), setting.get("Analysis number", ""))
        if key in settings_by_key:
            ambiguous.add(key)
        settings_by_key[key] = setting
    results_by_study = defaultdict(list)
    for result in results:
        results_by_study[study_key(result.get("Study", ""))].append(result)

    rows = []
    for raw in raw_rows:
        key = (raw.get("Analysis group", ""), raw.get("Analysis number", ""))
        setting = settings_by_key.get(key)
        if not dta and (setting is None or key in ambiguous):
            warning = f"missing or ambiguous analysis settings: {key}"
            if warning not in warnings:
                warnings.append(warning)
            continue
        setting = setting or {}
        kind = "dta" if dta else _data_type(setting.get("Data type", ""))
        if kind is None:
            warning = f"unknown data type {setting.get('Data type', '')!r}: {key}"
            if warning not in warnings:
                warnings.append(warning)
            continue
        context_columns = DTA_CONTEXT_COLUMNS if dta else INTERVENTION_CONTEXT_COLUMNS
        sources = {"overall_settings": setting, "data_row": raw}
        context = {name: sources[source].get(column, "") or ""
                   for name, (source, column) in context_columns.items()}
        context.update(data_type=kind, data_type_raw="DTA" if dta else setting["Data type"])
        values = {_field(c): raw.get(c, "") or "" for c in VALUE_COLUMNS[kind]}
        if kind == "giv":
            for column in ("Experimental N", "Control N"):
                value = numeric_value(raw.get(column, "") or "")
                if value is not None and value != 0:
                    values[_field(column)] = raw[column]
        row = NumericAnalysisRow(
            **context, study=raw.get("Study", "") or "",
            study_year=raw.get("Study year", "") or "",
            footnotes=raw.get("Footnotes", "") or "", values=values,
        )
        signals = set()
        if kind in {"giv", "o_e"}:
            signals.add("giv_or_oe_data_type")
        for field, text in values.items():
            value = numeric_value(text)
            if field in COUNT_FIELDS and value is not None and value != value.to_integral_value():
                signals.add("non_integer_count")
        if conversion_footnote(row.footnotes):
            signals.add("conversion_footnote")
        if kind in {"dichotomous", "continuous"}:
            signals |= _study_results_signals(kind, values, results_by_study[study_key(row.study)])
        row.provenance_signals = sorted(signals)
        rows.append(row)

    shared = Counter((analysis_key(row), study_key(row.study)) for row in rows if row.data_type != "dta")
    for row in rows:
        if row.data_type != "dta" and shared[(analysis_key(row), study_key(row.study))] > 1:
            row.provenance_signals.append("shared_study_in_analysis")
            row.provenance_signals.sort()
        if row.provenance_signals:
            row.provenance = "derived_suspected"
    return rows, warnings
