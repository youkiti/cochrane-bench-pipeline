"""Normalize Task 1 gold strategies in both tiers (owner decision 2026-09-17).

Remove search-log metadata and abbreviation legends, Web of Science index/
timespan/refinement and edition headings, and database coverage/date/issue
qualifiers. Keep query text, including trailing hit counts, verbatim.
Guards leave parser mis-assignments of non-names to the database field
verbatim for the correction list.
This runs in Phase D after the loaded Task 1 corrections so corrections still match the
original parsed database names and verify added lines against original text.
The parser is unchanged; corrected strategies receive the same normalization.
"""

from __future__ import annotations

import re

from cochrane_bench.schemas import SearchStrategy
from cochrane_bench.text_utils import is_search_noise_line


_DASH = r"[-‐‑–—]"
_DASH_TRANSLATION = str.maketrans("‐‑–—", "----")
_NUMBERED = re.compile(r"^(?:#\d+\b|\d+(?:[.)]|\s|$)|[SL]\d+(?:\s|$))", re.I)
_METADATA = re.compile(
    r"^via\b.*https?://\S+$"
    r"|^date\s+(range(\s+searched)?|searched|of\s+search|last\s+searched|"
    r"search(es)?\s+conducted|run)\s*:"
    r"|^date of search\b|^records?\s+retrieved\s*:"
    r"|^indexes\s*[=:]|^timespan\s*[=:]|^refined by\s*:"
    r"|^(\d{4},\s*)?issue\s+\d+(\s+of\s+\d+)?(,?\s*[a-z]+)?"
    r"(,?\s*\d{4})?\.?$|^search:?$",
    re.I,
)
_INDEX_CODE = r"(?:SCI-EXPANDED|SSCI|A&HCI|CPCI-S|CPCI-SSH|BKCI-S|BKCI-SSH|ESCI|CCR-EXPANDED|IC)"
_INDEX_LIST = re.compile(rf"{_INDEX_CODE}(?:\s*,\s*{_INDEX_CODE})*", re.I)
_KEY = re.compile(r"key:?", re.I)
_LEGEND = re.compile(r'^\S{1,12}\s*=\s*\S|^[^("\[]{1,20}?\s=\s\S')
_YEAR = r"\b(?:18|19|20)\d{2}\b"
_ANGLE_CONTENT = re.compile(rf"{_YEAR}|\b(?:present|onwards|inception|issue|week|current)\b", re.I)
_PAREN_CONTENT = re.compile(
    rf"{_YEAR}|\b(?:to present|onwards|inception|current issue|searched|updated daily)\b|\bissue \d",
    re.I,
)
_MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"

# Standalone Ovid coverage dates, not date limits expressed as queries.
# Examples: PMC10192509's <1946 to 3 May 2022>, PMC6494527's
# <25 November 2009>, and PMC11520514's 1946 to present.
_COVERAGE_YEAR = r"(?:18|19|20)\d{2}"
_COVERAGE_DATE = (
    rf"(?:\d{{1,2}}\s+{_MONTH}\s+{_COVERAGE_YEAR}|"
    rf"{_MONTH}\s+\d{{1,2}},?\s+{_COVERAGE_YEAR}|"
    rf"{_COVERAGE_YEAR}\s+{_MONTH}\s+\d{{1,2}}|"
    rf"{_COVERAGE_YEAR}\s+(?:{_MONTH}\s+)?Week\s+\d{{1,2}}|"
    rf"{_MONTH}\s+Week\s+\d{{1,2}}\s+{_COVERAGE_YEAR})"
)
_COVERAGE_RANGE = rf"{_COVERAGE_YEAR}\s+to\s+(?:{_COVERAGE_DATE}|present)"
_STANDALONE_COVERAGE = re.compile(
    rf"(?:<(?:{_COVERAGE_DATE}|{_COVERAGE_RANGE})>|{_COVERAGE_RANGE})", re.I,
)

# An Ovid-style execution header ("Database: Ovid MEDLINE(R) ALL <1946 to 2
# March 2023>", "Database - Embase <1974 to 2023 week 08>") that a database
# export leaves sitting among its own numbered query lines -- Ovid emits it
# when the search is actually run, it is never part of the query itself, and
# it does not start with a line number so it is never protected by
# _NUMBERED below.
_DB_RUN_HEADER = re.compile(r"^database\b\s*[:\-]\s*\S", re.I)

# A standalone hit-count-log line -- a per-date run log entry ("27 April
# 2016: 2884 records", "9 October 2019: 93"), a "Total: 4235 records"
# summary line, or a bare result count ("23 records", "13 Studies found",
# "14 records for 14 trials found") -- rather than a numbered query line.
# Checked BEFORE _NUMBERED in both callers below (not folded into
# _METADATA, which only runs after _NUMBERED has already let a line
# through): a date-prefixed log entry like "27 April 2016: ..." starts with
# digits followed by whitespace, which _NUMBERED itself treats as a
# numbered query line, so without this earlier check such a line would be
# protected from ever being dropped. A real query line's own trailing hit
# count (e.g. "17 1 and 2 and 16 (5161)") never matches this -- the content
# after the leading digits is query text, not "records"/"studies found"/a
# second number, so it is left untouched.
_COUNT_LOG_DATE = rf"(?:\d{{1,2}}\s+{_MONTH}\s+\d{{4}}|{_MONTH}\s+\d{{1,2}},?\s+\d{{4}})"
_HIT_COUNT_LOG = re.compile(
    rf"^(?:{_COUNT_LOG_DATE}\s*:\s*\d[\d,]*\s*(?:records?)?"
    rf"|total\s*:\s*\d[\d,]*\s*records?"
    rf"|\d[\d,]*\s*(?:records?(?:\s+for\s+\d[\d,]*\s+trials?\s+found)?|studies?\s+found))"
    r"\.?$",
    re.I,
)
# Search execution dates and unsuccessful or skipped search logs.
_SEARCH_DATE_LOG = re.compile(
    rf"(?:searched\s+{_COUNT_LOG_DATE}(?:\s+.*)?"
    rf"|search attempted\s+{_COUNT_LOG_DATE}.*"
    rf"|not searched in\s+{_YEAR}.*)",
    re.I,
)
_DATE_TOKEN = rf"(?:\d+(?:st|nd|rd|th)?|{_MONTH}|Week\s+\d+|of\s+\d+|present|current|date)\b"
# A separator belongs to the span only when another date token follows it.
_DATE_SPAN = rf"(?:[\s,\/‐‑–—-]*{_DATE_TOKEN})*"
_INDEX_HEADING = re.compile(
    r"(?i:Science Citation Index Expanded|Social Sciences Citation Index|"
    r"Arts & Humanities Citation Index|Conference Proceedings Citation Index\s*-\s*"
    r"(?:Science|Social Science & Humanities)|Book Citation Index\s*-\s*"
    r"(?:Science|Social Sciences & Humanities)|Emerging Sources Citation Index)"
    r"\s+\([A-Z][A-Z&-]*\)"
    r"(?=[\s\S]*(?:\b\d{4}\b|(?i:\bpresent\b)))"
    rf"(?i:[\s,()/-]+(?:{_DATE_TOKEN}|from\b|to\b))+"
    r"[\s)]*"
)


def is_strategy_metadata_line(line: str) -> bool:
    """Identify context-free metadata, protecting numbered query lines.

    The hit-count-log check (:data:`_HIT_COUNT_LOG`) runs before the
    numbered-query-line guard, not after it: a per-date log entry like "27
    April 2016: 2884 records" starts with digits followed by whitespace,
    which the guard alone would treat as a numbered query line. Standalone
    coverage ranges are likewise checked before that guard."""
    text = line.strip().translate(_DASH_TRANSLATION)
    if _HIT_COUNT_LOG.match(text) or _STANDALONE_COVERAGE.fullmatch(text):
        return True
    if _NUMBERED.match(text):
        return False
    return bool(
        _METADATA.match(text)
        or " ".join(text.split()) in {"ID Search", "ID Search Hits"}
        or _INDEX_LIST.fullmatch(text)
        or _INDEX_HEADING.fullmatch(text)
        or is_search_noise_line(text)
        or _DB_RUN_HEADER.match(text)
        or _SEARCH_DATE_LOG.fullmatch(text)
    )


def normalize_database_name(name: str) -> str:
    """Remove coverage qualifiers without changing retained database spelling."""
    without_enumerator = re.sub(r"^(Appendix\s+\d+|\d+(\.\d+)*)\.\s", "", name)
    if "[" in name or "=" in name or name.endswith(".") or ". " in without_enumerator:
        return name
    if re.match(r"from\s+\d", name, re.I):
        return name
    result = re.sub(
        r"<[^<>]*(?:>|$)",
        lambda m: "" if _ANGLE_CONTENT.search(m[0]) else m[0],
        name,
    )
    result = re.sub(
        r"\([^()]*\)",
        lambda m: "" if _PAREN_CONTENT.search(m[0]) else m[0],
        result,
    )
    for pattern in (
        rf"(?:(?<!\S)(?:18|19|20)\d{{2}}\s*(?:to\b|{_DASH})"
        rf"|\binception\s+to\b|\bfrom inception\b(?:\s+onwards\b)?"
        rf"|(?<!\S)(?:18|19|20)\d{{2}}\s*{_DASH}?\s*present\b){_DATE_SPAN}",
        rf"\bissue\s+\d+\b{_DATE_SPAN}",
        rf"(?:{_DASH}|,|\s)\s*searched\b\s*:?\s*(?:on\b\s*)?(?=\d|{_MONTH}\b).*$",
        rf"\s+\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\s+\d{{4}}$"
        rf"|\s+{_MONTH}\s+\d{{4}}$|\s+\d{{1,2}}/\d{{1,2}}/\d{{2,4}}$",
        r",\s*updated daily$|\s+with daily update$",
    ):
        result = re.sub(pattern, "", result, flags=re.I)
    result = re.sub(rf"\s+{_MONTH}$", "", result.rstrip(), flags=re.I)
    if result == name.rstrip():
        return name
    result = re.sub(r"\s+([,;:])", r"\1", result)
    result = re.sub(r",(?:\s*,)+\s*", ", ", result)
    result = re.sub(r"^\s*,\s*", "", result)
    result = " ".join(result.split()).rstrip(" ,;:-–‐")
    words = re.findall(r"\b[A-Za-z]+\b", result.lower())
    if (
        len(re.findall(r"[A-Za-z]", result)) < 3
        or result.split()[-1].isdigit()
        or (words and words[-1] in {
            "to", "from", "and", "or", "between", "on", "in", "for", "up",
            "used", "the", "of", "last", "via", "at", "by",
        })
        or result.lower() in {
            "date", "date range", "date of search", "date limit", "source", "strategy",
            "search", "search strategy", "search strategies", "limits", "records",
            "searched",
        }
    ):
        return name
    return result


def normalize_search_strategies(strategies: list[SearchStrategy]) -> list[SearchStrategy]:
    """Return independent normalized strategies, dropping metadata-only entries."""
    normalized = []
    for strategy in strategies:
        lines = []
        in_legend = False
        for line in strategy.lines:
            text = line.strip().translate(_DASH_TRANSLATION)
            if _HIT_COUNT_LOG.match(text) or _STANDALONE_COVERAGE.fullmatch(text):
                continue
            if _NUMBERED.match(text):
                lines.append(line)
                continue
            if _KEY.fullmatch(text):
                in_legend = True
                continue
            if in_legend and _LEGEND.match(text):
                continue
            if not is_strategy_metadata_line(line):
                lines.append(line)
        if lines:
            normalized.append(SearchStrategy(
                database=normalize_database_name(strategy.database),
                lines=lines,
                raw_text="\n".join(lines),
            ))
    return normalized
