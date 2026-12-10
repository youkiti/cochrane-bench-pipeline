"""Pure offline parsing of the two RevMan risk-of-bias CSV layouts."""

from __future__ import annotations

import html
import io
import re
import zipfile
from collections import defaultdict

from cochrane_bench.data_io.revman_analysis_data import _read_csv, plain_text
from cochrane_bench.schemas import RobAssessmentRow

JUDGEMENTS = {
    "": "", "Low risk": "low", "High risk": "high", "Unclear risk": "unclear",
    "Unclear": "unclear", "Some concerns": "some_concerns", "Yes": "yes", "No": "no",
    "Not applicable": "not_applicable", "Low concern": "low_concern",
    "High concern": "high_concern", "Unclear concern": "unclear_concern",
}

# Ordered, explicit header signatures; custom domains alone never identify a tool.
TOOL_RULES = (
    ("rob2", ("Bias arising from the randomization process",), ()),
    ("quadas2", ("Was a consecutive or random sample of patients enrolled?",
                 "Could the selection of patients have introduced bias?"),
     ("Are there concerns that ", "If a threshold was used, was it pre-specified?")),
    ("quips", ("Study participation", "Prognostic Factor Measurement"), ()),
    ("epoc_its", ("Intervention is independent of other changes?",
                  "Shape of intervention effect is prespecified"), ()),
    ("rob1", ("Random sequence generation (selection bias)",
              "Allocation concealment (selection bias)"),
     ("Blinding of participants and personnel (performance bias)",
      "Blinding of outcome assessment (detection bias)")),
)


def normalize_judgement(value: str) -> str:
    """Normalize a stripped judgement while retaining unknown labels as other."""
    return JUDGEMENTS.get(value.strip(), "other")


def detect_tool(domains: list[str]) -> str:
    for tool, exact, prefixes in TOOL_RULES:
        if any(d in exact or any(d.startswith(p) for p in prefixes) for d in domains):
            return tool
    return "unknown"


def parse_revman_risk_of_bias(zip_bytes: bytes) -> tuple[list[RobAssessmentRow], list[str]]:
    """Return assessments in source order and deterministic diagnostic warnings."""
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            if not any(n.lower().endswith("-risk-of-bias.csv") for n in zf.namelist()):
                raise ValueError("missing risk-of-bias.csv")
            columns, raw_rows = _read_csv(zf, "-risk-of-bias.csv")
            raw_rows = [row for row in raw_rows if any(value.strip() for value in row.values())]
            fallback = not raw_rows
            if fallback:
                columns, raw_rows = _read_csv(zf, "-data-rows.csv")
                raw_rows = [row for row in raw_rows if any(value.strip() for value in row.values())]
    except zipfile.BadZipFile as exc:
        raise ValueError("malformed data package zip") from exc
    pairs = []
    for column in columns:
        if not fallback and column.startswith("Domain (judgement): "):
            domain = column[len("Domain (judgement): "):]
            pairs.append((column, "Domain (support): " + domain, domain))
        elif fallback and column.endswith(" (judgement)"):
            domain = column[:-len(" (judgement)")]
            pairs.append((column, domain + " (support)", domain))
    pairs = [(judgement, support, plain_text(domain)
              if re.search(r"<[^>]*>", domain) or html.unescape(domain) != domain else domain)
             for judgement, support, domain in pairs]
    warnings = ["blank domain header"] if any(not domain.strip() for _, _, domain in pairs) else []
    tool = detect_tool([domain for _, _, domain in pairs])
    rows = []
    for raw in raw_rows:
        for judgement_column, support_column, domain in pairs:
            if not domain.strip():
                domain = ""
            judgement = raw.get(judgement_column, "").strip()
            if re.search(r"<[^>]*>", judgement) or html.unescape(judgement) != judgement:
                judgement = plain_text(judgement)
            support_html = raw.get(support_column, "")
            support = plain_text(support_html)
            if not judgement and not support:
                continue
            norm = normalize_judgement(judgement)
            warning = f"unknown judgement {judgement!r}"
            if norm == "other" and warning not in warnings:
                warnings.append(warning)
            rows.append(RobAssessmentRow(
                study=raw.get("Study", ""), tool=tool, domain=domain,
                judgement=judgement, judgement_norm=norm, support=support, support_html=support_html,
                source_file="data_rows_csv" if fallback else "risk_of_bias_csv",
                level="result" if fallback or "Outcome" in columns else "study",
                **{field: raw.get(column, "") for field, column in (
                    ("outcome", "Outcome"), ("data_type_raw", "Data type"),
                    ("effect_measure", "Effect measure"), ("analysis_group", "Analysis group"),
                    ("analysis_number", "Analysis number"), ("analysis_name", "Analysis name"),
                    ("subgroup", "Subgroup"),
                )},
            ))
    if fallback:
        grouped = defaultdict(dict)
        for row in rows:
            key = (row.study, row.analysis_group, row.analysis_number, row.domain)
            grouped[key].setdefault((row.judgement, row.support), row)
        rows = []
        for key, variants in grouped.items():
            if len(variants) > 1:
                warnings.append(f"conflicting subgroup assessments: {key!r}: {len(variants)} distinct values")
            for row in variants.values():
                if len(variants) == 1:
                    row.subgroup = ""
                rows.append(row)
    return rows, warnings
