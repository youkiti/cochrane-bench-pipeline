"""Parse Cochrane "Supplementary Material" HTML exports.

2024+ Cochrane reviews (the "living systematic review" template) externalize
the Characteristics-of-included/excluded-studies tables and the line-numbered
search-strategy appendix out of the JATS XML body entirely -- the main text
just says "see Supplementary material N" (see docs/report20260708.md §8.3).
These files are distributed as individual objects in the PMC OA S3 bucket
(fetched by ``pmc_cloud_client.fetch_supplementary_files``), named e.g.
``CD010216-SUP-02-characteristicsOfIncludedStudies.html``.

Structurally they mirror the JATS shapes ``cochrane_xml.py`` already parses:
Characteristics is still one ``<table>`` (with a ``<caption>`` study id) per
study with Methods/Participants/Interventions/Outcomes/Notes rows; the search
appendix is still a heading followed by numbered lines. So the extraction
logic parallels ``_row_from_table_wrap`` / ``_strategies_from_container``,
just walking an ``lxml.html`` tree instead of ``xml.etree.ElementTree``.

Non-goals / known limitations (accepted -- this is draft/best-effort, like the
rest of the parser; see CLAUDE.md): a heading with no numbered content
immediately below it (e.g. a living-review "Ongoing search strategies" group
label) is silently dropped rather than emitted empty. A heading followed by a
numbers-only list that *isn't* a database query (observed once: a "PubMed IDs
of N relevant articles used to develop the search strategy" seed list) is
still captured as a ``SearchStrategy`` -- its ``database`` name is verbatim
from the heading, so it stays legible to a human reviewer even though it is
not really a query line.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from lxml import html as lxml_html

from cochrane_bench.data_io.cochrane_xml import (
    _GENERIC_SEARCH_LABEL_RE,
    _GENERIC_TABLE_DB_HEADERS,
    _TableCell,
    _cell_is_fully_bold,
    _expand_table_spans,
    _is_source_only_table_rows,
    _looks_like_query_line,
    _table_cell_name_text,
    _strategies_from_table_rows,
    derive_included_from_characteristics,
)
from cochrane_bench.schemas import CharacteristicsRow, ReviewDocument, SearchStrategy
from cochrane_bench.text_utils import (
    is_hit_count_lines,
    is_search_line,
    is_search_noise_line,
    is_ebsco_run_metadata,
    is_run_metadata_heading,
    is_wos_settings_line,
    normalize_title,
    normalize_whitespace,
    strip_study_id_suffix,
    wos_settings_is_metadata,
)

_CHAR_FIELD_MAP = {
    "methods": "methods",
    "participants": "participants",
    "interventions": "interventions",
    "outcomes": "outcomes",
    "notes": "notes",
}


def _elem_text(elem) -> str:
    return normalize_whitespace(" ".join(elem.itertext()))


def _elem_text_with_breaks(elem) -> str:
    """Serialise an element's text, turning ``<br>`` into newlines -- the HTML
    twin of ``cochrane_xml._text_with_breaks``. Used to split a single ``<p>``
    that packs an entire database's strategy into ``<br>``-separated lines
    (the 2024+ Supplementary Material export shape) into individual lines,
    the same way that parser splits a U+2028-joined blob ``<p>``."""
    parts: list[str] = []

    def walk(e) -> None:
        if e.text:
            parts.append(e.text)
        for child in e:
            if not isinstance(child.tag, str):
                # A comment/processing-instruction node: lxml gives these a
                # callable `.tag` (e.g. lxml.etree.Comment) rather than a
                # string. itertext() (the _elem_text path) skips their text
                # too -- don't recurse into or append it here, but the
                # tail is real surrounding document text and still counts.
                pass
            elif child.tag == "br":
                parts.append("\n")
            else:
                walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(elem)
    return "".join(parts)


def _cell_lines_html(cell) -> list[str]:
    """Split one ``<td>``/``<th>`` cell into normalized, non-empty lines --
    the HTML twin of ``cochrane_xml._cell_search_lines``, using ``<br>``
    (via :func:`_elem_text_with_breaks`) as the line-break convention
    instead of JATS's U+2028."""
    raw = _elem_text_with_breaks(cell)
    lines = [normalize_whitespace(part) for part in raw.split("\n")]
    return [ln for ln in lines if ln]


# ---------------------------------------------------------------------------
# Characteristics-of-{included,excluded}-studies HTML
# ---------------------------------------------------------------------------
def _row_from_captioned_table(table) -> Optional[CharacteristicsRow]:
    """``<table><caption>Study id</caption><tr>field | value</tr>...</table>``
    -- one table per study. The HTML twin of ``_row_from_table_wrap`` in
    ``cochrane_xml.py``. Used by the "Characteristics of included studies"
    export (observed layout)."""
    caption = table.find("caption")
    if caption is None:
        return None
    study_id = strip_study_id_suffix(_elem_text(caption))
    if not study_id:
        return None

    fields: dict[str, str] = {}
    for tr in table.iter("tr"):
        cells = tr.findall("td")
        if len(cells) < 2:
            continue  # section-label rows (e.g. "Study characteristics") span 1 cell
        key = normalize_title(_elem_text(cells[0]))
        value = _elem_text(cells[-1])
        if key:
            fields[key] = value
    if not fields:
        return None

    row = CharacteristicsRow(study_id=study_id, raw_fields=fields)
    for key, value in fields.items():
        attr = _CHAR_FIELD_MAP.get(key)
        if attr:
            setattr(row, attr, value)
    return row


def _rows_from_flat_table(table) -> list[CharacteristicsRow]:
    """A single shared ``<table>`` with one row per study: ``<th>Study</th>
    <th>Reason for exclusion</th>`` header then one ``<tr>`` per study. Used
    by the "Characteristics of excluded studies" export (observed layout) --
    excluded studies get one summary reason, not a full field set."""
    trs = list(table.iter("tr"))
    if len(trs) < 2:
        return []
    header_cells = trs[0].findall("th")
    if len(header_cells) < 2:
        return []
    header_keys = [normalize_title(_elem_text(c)) for c in header_cells]
    if header_keys[0] != "study":
        return []
    field_key = header_keys[1] or "notes"

    out: list[CharacteristicsRow] = []
    for tr in trs[1:]:
        cells = tr.findall("td")
        if len(cells) < 2:
            continue
        study_id = strip_study_id_suffix(_elem_text(cells[0]))
        if not study_id:
            continue
        value = _elem_text(cells[1])
        row = CharacteristicsRow(study_id=study_id, raw_fields={field_key: value})
        attr = _CHAR_FIELD_MAP.get(field_key)
        if attr:
            setattr(row, attr, value)
        out.append(row)
    return out


def parse_characteristics_html(html_text: str) -> list[CharacteristicsRow]:
    """Parse a Characteristics-of-{included,excluded}-studies Supplementary
    Material export. Handles both observed layouts: per-study captioned
    tables (included) and a single flat Study/Reason summary table (excluded)."""
    root = lxml_html.fromstring(html_text)
    rows: list[CharacteristicsRow] = []
    seen: set[str] = set()
    for table in root.iter("table"):
        captioned = _row_from_captioned_table(table)
        candidates = [captioned] if captioned is not None else _rows_from_flat_table(table)
        for row in candidates:
            if row is None or row.study_id in seen:
                continue
            seen.add(row.study_id)
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Search-strategies HTML
# ---------------------------------------------------------------------------
def _find_search_anchor(body):
    """The <h1>/<h2> introducing the search strategy content itself, so the
    Cochrane-Library chrome above it (logo, byline, disclaimer) is skipped."""
    for heading in body.iter("h1", "h2"):
        if "search strateg" in _elem_text(heading).lower():
            return heading
    return None


# The 2024+ export prefixes a database heading segment with a literal
# "Database:" (or "Database(s):", an Ovid-export variant, e.g. one heading
# naming several databases at once) label -- e.g. "Database: Ovid
# FAKEBASE(R) ALL <1946 to October 23, 2024>". HTML-parser-only: the JATS
# side has no such prefix convention.
_DATABASE_PREFIX_RE = re.compile(r"^database(?:\(s\))?\s*:\s*", re.IGNORECASE)


def _strip_database_prefix(text: str) -> str:
    return _DATABASE_PREFIX_RE.sub("", text).strip()


def _strategies_from_html_table(table) -> list[SearchStrategy]:
    """P2a: extract search strategies from a Supplementary-Material HTML
    ``<table>`` (an Ovid-export "# | Searches | Results | Annotations"
    shape, observed inside the 2024+ searchStrategy.html export).

    lxml-specific front end: builds each cell's ``_TableCell`` (single-line
    ``text`` via :func:`_elem_text`, split ``lines`` via
    :func:`_cell_lines_html`) and delegates every decision -- header/body
    split, gutter detection and join, hit-count/annotation column skipping
    -- to ``cochrane_xml``'s pure-text core, :func:`_strategies_from_table_rows`.
    This is the SAME core the JATS ET-based front
    (``cochrane_xml._strategies_from_table``) calls, so that logic exists
    exactly once, not as a copy-pasted lxml twin."""
    return _strategies_from_table_rows(_html_table_rows(table))


def _html_table_rows(table) -> list[list[_TableCell]]:
    rows = [
        [
            (
                _TableCell(text=_elem_text(cell), lines=_cell_lines_html(cell),
                           name_text=_table_cell_name_text(cell, separator=" "),
                           is_bold=_cell_is_fully_bold(cell, bold_tag="b")),
                cell.get("rowspan"), cell.get("colspan"),
            )
            for cell in tr
            if cell.tag in ("td", "th")
        ]
        for tr in table.iter("tr")
    ]
    return _expand_table_spans(rows)


def parse_search_strategy_html(html_text: str) -> list[SearchStrategy]:
    """Databases-as-headings layout: a heading (``<h1>``/``<h2>``/bold ``<p>``)
    names a database, followed by numbered lines (``<p>`` text or ``<ol><li>``,
    whose implicit position becomes the line number) until the next heading."""
    root = lxml_html.fromstring(html_text)
    body = root.find("body")
    if body is None:
        body = root

    anchor = _find_search_anchor(body)
    started = anchor is None  # no anchor found: fall back to scanning everything

    results: list[SearchStrategy] = []
    current_db: Optional[str] = None
    current_lines: list[str] = []
    # See cochrane_xml._strategies_from_container's flat walk for what this
    # tracks (whether the heading currently open plausibly names Web of
    # Science) and why it must persist across a heading reassignment whose
    # text itself looks like a query line rather than being reset by it.
    in_wos_block = False

    def flush() -> None:
        if (current_lines and any(is_search_line(ln) for ln in current_lines)
                and not is_hit_count_lines(current_lines)):
            results.append(
                SearchStrategy(
                    database=current_db or "unknown",
                    lines=list(current_lines),
                    raw_text="\n".join(current_lines),
                )
            )

    # P2a: a <table> that is a genuine grid (one column per database) is
    # handled wholesale (see _strategies_from_html_table) rather than walked
    # cell-<p>-by-cell-<p> by the loop below -- once such a table has been
    # processed, every element inside it is added here so the main loop
    # skips it. Without this, each query cell's <p> would become its own
    # heading and each count cell's <p> its own line (1,412 single-count
    # junk strategies across 49 reviews before this fix).
    #
    # Descendants are skipped for source-only logs or when the table yielded a
    # strategy. The 2024+ export also uses <table> as a pure LAYOUT wrapper
    # (verified real shape, PMC12036001): a single <tr><td> containing a
    # bold heading <p> followed by dozens of ordinary numbered <p> lines --
    # a 1x1 grid. _table_header_and_body reads that lone cell as an
    # unmatched "header" row, body_rows ends up empty, and
    # _strategies_from_html_table correctly returns []. Skipping its
    # descendants anyway (the pre-P2d behavior) swallowed the whole
    # strategy: a 38-line review dropped to zero. Treating an empty result
    # as "transparent layout" instead lets the ordinary heading/line walk
    # process the table's <p>s exactly as it did before P2a ever existed. A
    # genuine grid table whose columns are all junk falls through the same
    # way -- whatever the walk then mis-produces is still caught by the
    # heading/line flush filters (any(is_search_line) + is_hit_count_lines), so
    # the worst case is the pre-P2a status quo, never new junk.
    skip: set = set()

    for elem in body.iter():
        if elem in skip:
            continue
        if not started:
            if elem is anchor:
                started = True
            continue
        tag = elem.tag
        if tag == "table":
            rows = _html_table_rows(elem)
            if _is_source_only_table_rows(rows):
                skip.update(elem.iter())
                continue
            table_strategies = _strategies_from_table_rows(rows)
            if table_strategies:
                flush()
                current_lines = []
                for strat in table_strategies:
                    # Database naming: the observed shape has a
                    # "Database(s):" heading BEFORE the table -- when the
                    # table itself yielded no real database name (generic
                    # header word, see _GENERIC_TABLE_DB_HEADERS, or
                    # "unknown" for a headerless table), fall back to that
                    # preceding heading; else leave it as is (a real
                    # per-column db name from the table's own header must
                    # never be overwritten).
                    if (
                        strat.database.strip().lower() in _GENERIC_TABLE_DB_HEADERS
                        and current_db
                    ):
                        strat.database = current_db
                results.extend(table_strategies)
                skip.update(elem.iter())
            continue
        if tag in ("h1", "h2", "h3"):
            heading = _elem_text(elem)
            if is_run_metadata_heading(heading):
                # Search-run metadata (a bare date/date range/timestamp, a
                # CENTRAL issue label) rendered as a heading tag -- not a
                # database name; keep accumulating under whatever real
                # heading preceded it rather than starting a new,
                # wrongly-named strategy. A WoS run-settings line is not
                # rejected here (context-free spot -- see
                # is_run_metadata_heading's docstring): it is read as an
                # ordinary heading below, like any other non-query text.
                continue
            flush()
            current_lines = []
            if heading.lower().removesuffix(":").strip() == "references":
                break
            current_db = heading
            # An <h1>-<h3> tag is a genuine structural heading (never a
            # mis-classified content paragraph), so this always updates,
            # unlike the <p>-walk's heading assignment below.
            in_wos_block = "web of science" in heading.lower()
        elif tag == "li":
            parent = elem.getparent()
            if parent is not None and parent.tag == "ol":
                position = list(parent).index(elem) + 1
                text = _elem_text(elem)
                if text:
                    current_lines.append(f"{position}. {text}")
        elif tag == "p":
            # The 2024+ export can pack an entire database's strategy into
            # ONE <p>, lines separated by <br> rather than one <p> per line
            # -- split it into segments the same way a blob JATS <p> is
            # split (cochrane_xml._strategies_from_container), then run each
            # segment through the same heading/line state machine. A plain
            # <p> with no <br> yields exactly one segment and behaves as
            # before.
            raw = _elem_text_with_breaks(elem)
            segments = [normalize_whitespace(part) for part in raw.split("\n")]
            for text in segments:
                if _GENERIC_SEARCH_LABEL_RE.fullmatch(text):
                    flush()
                    current_lines = []
                    continue
                if (not text or is_search_noise_line(text) or is_ebsco_run_metadata(text)
                        or is_run_metadata_heading(text)):
                    # Empty segment, a visual dash/underscore ruler / "Search
                    # Date: ..." run note, or search-run metadata (a WoS
                    # "Refined by" line, a bare date/date range/timestamp, a
                    # CENTRAL issue label) -- neither a heading nor a search
                    # line; keep accumulating under whatever real heading
                    # preceded it.
                    continue
                if is_wos_settings_line(text) and wos_settings_is_metadata(current_lines, in_wos_block):
                    # A WoS run-settings line ("Indexes="/"Databases=") that
                    # continues the WoS strategy already open (or
                    # immediately follows its heading, before any query
                    # line) -- metadata, not a heading. See
                    # wos_settings_is_metadata's docstring: the identical
                    # text is NOT unconditional metadata, unlike the checks
                    # above -- when it instead follows unrelated content it
                    # falls through to the heading branch below.
                    continue
                if is_search_line(text):
                    current_lines.append(text)
                else:
                    if ((len(text) > 60 and text.endswith("."))
                            or text.lower() in {"top of form", "bottom of form"}
                            or re.fullmatch(r"[\[(][\d,]+[\])]", text)):
                        continue
                    # in_wos_block is updated only from a heading that does
                    # NOT itself look like a query line -- see
                    # cochrane_xml._strategies_from_container's flat walk
                    # for why a mis-classified content paragraph (no line
                    # number) must not overwrite it.
                    if not _looks_like_query_line(text):
                        in_wos_block = "web of science" in text.lower()
                    flush()
                    current_lines = []
                    current_db = _strip_database_prefix(text)
    flush()

    return results


# ---------------------------------------------------------------------------
# Orchestration: fill gaps in an already-parsed ReviewDocument
# ---------------------------------------------------------------------------
# Filename suffixes are stable across the observed 2024+ package layout
# (numeric SUP-NN prefix varies by review; the descriptive suffix does not).
_SEARCH_SUFFIX = "-searchStrategy.html"
_INCLUDED_SUFFIX = "-characteristicsOfIncludedStudies.html"
_EXCLUDED_SUFFIX = "-characteristicsOfExcludedStudies.html"


def _find_supplementary_file(supplementary_dir: Path, suffix: str) -> Optional[Path]:
    matches = sorted(supplementary_dir.glob(f"*{suffix}"))
    return matches[0] if matches else None


def augment_with_supplementary(
    review: ReviewDocument, supplementary_dir: Path
) -> ReviewDocument:
    """Fill ``search_strategies`` / ``characteristics_included`` / ``_excluded``
    from a local Supplementary Material directory (populated by
    ``pmc_cloud_client.fetch_supplementary_files``) when the JATS XML parse
    left them empty. Only fills gaps -- never overwrites data the XML parse
    already found. Resolved warnings are dropped; new data does not itself
    introduce new warnings (best-effort, like the rest of the parser)."""
    if not supplementary_dir.is_dir():
        return review

    if not review.search_strategies:
        path = _find_supplementary_file(supplementary_dir, _SEARCH_SUFFIX)
        if path is not None:
            strategies = parse_search_strategy_html(
                path.read_text(encoding="utf-8", errors="replace")
            )
            if strategies:
                review.search_strategies = strategies
                # F5: drop BOTH the actionable `search:` warning (a titled
                # appendix existed in the XML but didn't parse) and the
                # informative `search-unpublished:` one (the 2024+ template
                # externalizes the whole appendix to Supplementary Material,
                # so the JATS XML has no search structure at all) -- either
                # one is now stale once the HTML export filled the gap.
                review.parse_warnings = [
                    w
                    for w in review.parse_warnings
                    if not (
                        w.startswith("search:") or w.startswith("search-unpublished:")
                    )
                ]

    if not review.characteristics_included:
        path = _find_supplementary_file(supplementary_dir, _INCLUDED_SUFFIX)
        if path is not None:
            rows = parse_characteristics_html(
                path.read_text(encoding="utf-8", errors="replace")
            )
            if rows:
                review.characteristics_included = rows
                review.parse_warnings = [
                    w
                    for w in review.parse_warnings
                    if not w.startswith("characteristics: no included-study tables")
                ]

    if not review.characteristics_excluded:
        path = _find_supplementary_file(supplementary_dir, _EXCLUDED_SUFFIX)
        if path is not None:
            review.characteristics_excluded = parse_characteristics_html(
                path.read_text(encoding="utf-8", errors="replace")
            )

    # If the just-added Characteristics tables are the review's only record of
    # its included studies (no categorized ref-list), surface them as included
    # studies too -- same recovery the JATS parse applies (see cochrane_xml).
    derive_included_from_characteristics(review)
    return review
