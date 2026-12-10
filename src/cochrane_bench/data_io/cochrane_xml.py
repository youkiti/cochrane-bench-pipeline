"""Parse Cochrane JATS XML into a :class:`ReviewDocument`.

This is the heart of the benchmark: gold labels for every task are derived from
the structured elements parsed here, not from prose. Parsing is deliberately
*non-fatal* -- any element we cannot find is recorded in ``parse_warnings`` and
the review is still emitted, so one malformed review never stops the corpus.

The concrete XML shapes handled here are documented in
``docs/implementation-guide.md`` (section 5.3).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import NamedTuple, Optional

from cochrane_bench.data_io.pmc_client import (
    extract_text,
    find_body,
    iter_local,
    local_name,
)
from cochrane_bench.schemas import (
    CharacteristicsRow,
    EligibilityCriteria,
    ReviewDocument,
    SearchStrategy,
    StudyReference,
)
from cochrane_bench.text_utils import (
    extract_year,
    is_hit_count_lines,
    is_search_line,
    is_search_noise_line,
    is_ebsco_run_metadata,
    is_run_metadata_heading,
    is_wos_settings_line,
    keys_reconcile_loose,
    normalize_title,
    normalize_whitespace,
    strip_study_id_suffix,
    study_key,
    wos_settings_is_metadata,
)

# --- known Characteristics-table field names (normalized -> attribute) ---
_CHAR_FIELD_MAP = {
    "methods": "methods",
    "participants": "participants",
    "interventions": "interventions",
    "outcomes": "outcomes",
    "notes": "notes",
}

# --- PECOTS bold-label paragraphs (normalized label -> EligibilityCriteria attr) ---
# Some prognostic-factor protocols carry their eligibility as flat
# ``<p><bold>Population:</bold> ...</p>`` paragraphs directly under the
# "Criteria for considering studies" container, with no PICO <sec> for the
# interventions/exposure slot. Labels are matched case-insensitively with the
# trailing colon stripped; only slots we have a home for are mapped (Timing /
# Setting are intentionally dropped -- there is no field for them).
_PECOTS_LABELS = {
    "population": "types_of_participants",
    "participants": "types_of_participants",
    "intervention": "types_of_interventions",
    "interventions": "types_of_interventions",
    "exposure": "types_of_interventions",
    "prognostic factor": "types_of_interventions",
    "prognostic factors": "types_of_interventions",
    "index prognostic factor": "types_of_interventions",
    "index prognostic factors": "types_of_interventions",
    "comparator": "types_of_interventions",
    "comparison": "types_of_interventions",
    "outcome": "types_of_outcomes",
    "outcomes": "types_of_outcomes",
}

# --- criteria sub-section headings that must NEVER land in other_criteria ---
# In two cc-by-nc reviews (PMC10065807, PMC12489980) the source XML's nesting
# is broken and a Methods sub-section ends up as a direct child of the
# "Criteria for considering studies" container, alongside the real PICO
# sub-sections. These are ordinary Methods headings, not unrouted eligibility
# criteria, so a child sec whose normalized title STARTS WITH one of these
# strings is skipped rather than captured into `other_criteria`.
_OTHER_CRITERIA_SKIP_HEADINGS = (
    "search methods",
    "data collection",
    "selection of studies",
    "data extraction",
    "assessment of risk",
    "measures of treatment effect",
    "dealing with missing",
    "assessment of heterogeneity",
    "assessment of reporting",
    "data synthesis",
    "subgroup analysis",
    "sensitivity analysis",
    "summary of findings",
)

# ---------------------------------------------------------------------------
# Section helpers
# ---------------------------------------------------------------------------
def _sec_title(sec: ET.Element) -> str:
    """Direct <title>/<label> text of a <sec>/<app> (not descendants')."""
    for child in sec:
        if local_name(child) in ("title", "label"):
            return extract_text(child)
    return ""


def _sec_title_norm(sec: ET.Element) -> str:
    return normalize_title(_sec_title(sec))


def _child_secs(elem: ET.Element) -> list[ET.Element]:
    return [c for c in elem if local_name(c) == "sec"]


def _sibling_secs(scope: ET.Element, elem: ET.Element) -> list[ET.Element]:
    """The other <sec> children of ``elem``'s parent, within ``scope``.

    ``xml.etree.ElementTree`` elements have no parent pointer, so a parent map
    is built on demand, scoped to ``scope`` (the same scope ``elem`` was found
    in) rather than the whole tree. Returns ``[]`` if ``elem``'s parent cannot
    be found in that scope.
    """
    parent_map = {child: parent for parent in scope.iter() for child in parent}
    parent = parent_map.get(elem)
    if parent is None:
        return []
    return [c for c in _child_secs(parent) if c is not elem]


def _find_secs_matching(body: ET.Element, *patterns: str) -> list[ET.Element]:
    """All <sec> whose normalized title contains any of the substrings."""
    out = []
    for sec in iter_local(body, "sec"):
        title = _sec_title_norm(sec)
        if title and any(p in title for p in patterns):
            out.append(sec)
    return out


def _sec_prose(sec: ET.Element) -> str:
    """Concatenate the direct <p> prose of a sec (noise stripped)."""
    parts = [
        extract_text(child, strip_noise=True)
        for child in sec
        if local_name(child) == "p"
    ]
    return normalize_whitespace(" ".join(p for p in parts if p))


def _iter_top_level_p(elem: ET.Element) -> list[ET.Element]:
    """<p> elements at their shallowest depth under elem (for nested
    sub-sections). Does not descend into an already-yielded <p>: Cochrane JATS
    nests list-items' own <p> inside a containing <p><list>...</list></p>, so a
    flat iter_local(sec, "p") would double-count that text (once via the outer
    <p>'s itertext, once via the inner <p> itself)."""
    out: list[ET.Element] = []
    for child in elem:
        if local_name(child) == "p":
            out.append(child)
        else:
            out.extend(_iter_top_level_p(child))
    return out


def _sec_prose_deep(sec: ET.Element) -> str:
    """All descendant <p> prose of a sec (for nested outcome sub-sections)."""
    parts = [extract_text(p, strip_noise=True) for p in _iter_top_level_p(sec)]
    return normalize_whitespace(" ".join(p for p in parts if p))


# ---------------------------------------------------------------------------
# Task 1: eligibility (PICO)
# ---------------------------------------------------------------------------
def _apply_eligibility_sub(crit: EligibilityCriteria, sub: ET.Element) -> None:
    """Route one criteria sub-section into the matching EligibilityCriteria
    field by its (normalized) title. Shared by the container walk and the
    direct-in-body fallback."""
    title = _sec_title_norm(sub)
    text = _sec_prose_deep(sub)
    if "types of stud" in title:
        crit.types_of_studies = text
    elif "participant" in title or "population" in title:
        # "Targeted population" is the participants-equivalent heading in
        # Cochrane prognostic-factor reviews (PECOT rather than PICO).
        crit.types_of_participants = text
    elif (
        "intervention" in title
        or "prognostic factor" in title
        or "prognostic model" in title
        or "predictive" in title
    ):
        # The interventions-equivalent slot in prognostic reviews carries
        # several heading variants: "Type(s) of prognostic factor(s)",
        # "Types of prognostic models", "Types of prognostic/predictive
        # factors". None of these collide with the criteria sub-section
        # titles for the other slots ("Targeted population",
        # "Types of outcomes to be predicted" -- "predicted" != "predictive").
        crit.types_of_interventions = text
    elif "outcome" in title:
        # merge if multiple outcome sub-sections appear
        crit.types_of_outcomes = normalize_whitespace(
            f"{crit.types_of_outcomes} {text}".strip()
        )
    elif "exclusion" in title:
        crit.exclusion_notes = text
    elif "inclusion" in title:
        # e.g. "Criteria for inclusion" -- not PICO-structured; keep as prose.
        crit.inclusion_criteria_text = normalize_whitespace(
            f"{crit.inclusion_criteria_text} {text}".strip()
        )
    elif "index test" in title:
        if text:
            crit.index_tests = "\n".join(
                line for line in (crit.index_tests, text) if line
            )
    elif "target condition" in title:
        if text:
            crit.target_conditions = "\n".join(
                line for line in (crit.target_conditions, text) if line
            )
    elif "reference standard" in title:
        if text:
            crit.reference_standards = "\n".join(
                line for line in (crit.reference_standards, text) if line
            )
    elif "phenomen" in title or "topic of interest" in title or "topics of interest" in title:
        if text:
            crit.phenomena_of_interest = "\n".join(
                line for line in (crit.phenomena_of_interest, text) if line
            )
    elif title.startswith("setting") or title.startswith("types of setting"):
        if text:
            crit.settings = "\n".join(
                line for line in (crit.settings, text) if line
            )
    elif text and not title.startswith(_OTHER_CRITERIA_SKIP_HEADINGS):
        # None of the slots above matched this sub-section's heading (e.g.
        # "Types of data", "Comorbidities"). Keep the reviewer's own heading
        # (not the normalized/lower-cased `title`) so a human or model reading
        # `other_criteria` sees the section as the review wrote it.
        # `_OTHER_CRITERIA_SKIP_HEADINGS` excludes Methods sub-sections that
        # end up here only because of broken XML nesting in two reviews (see
        # that constant's docstring) -- they are not eligibility criteria.
        heading = _sec_title(sub) or title
        crit.other_criteria = "\n".join(
            line for line in (crit.other_criteria, f"{heading}: {text}") if line
        )


def _apply_pecots_bold_paragraphs(
    crit: EligibilityCriteria, container: ET.Element
) -> None:
    """Fill empty PICO fields from flat ``<p><bold>Label:</bold> text</p>``
    paragraphs directly under a criteria container.

    Prognostic-factor protocols sometimes write eligibility as PECOTS
    bold-labelled paragraphs rather than PICO sub-sections. A paragraph is only
    consumed when its *first* child element is a ``<bold>`` whose text is a
    known PECOTS label -- this deliberately ignores ordinary emphasised text so
    normal reviews (whose criteria live in ``<sec>`` sub-sections) are never
    touched. Existing (sub-section-derived) fields are never overwritten; this
    only supplements slots left empty, e.g. an interventions/exposure slot that
    has no ``<sec>`` of its own.
    """
    for p in container:
        if local_name(p) != "p":
            continue
        first = next((c for c in p), None)
        if first is None or local_name(first) != "bold":
            continue
        label = normalize_title(extract_text(first)).rstrip(":").strip()
        attr = _PECOTS_LABELS.get(label)
        if not attr or getattr(crit, attr):
            continue
        text = normalize_whitespace(extract_text(p, strip_noise=True))
        # Strip the leading "Label:" the <bold> repeats in the paragraph text.
        raw_label = extract_text(first).strip()
        if text.lower().startswith(raw_label.lower()):
            text = text[len(raw_label):].lstrip(" :").strip()
        if text:
            setattr(crit, attr, text)


def _is_scored_eligibility_empty(crit: EligibilityCriteria) -> bool:
    """True when every legacy PICO/inclusion field is empty -- the
    design-specific fields and ``other_criteria`` deliberately excluded.

    Gates ``_parse_eligibility``'s two fallbacks below. Both existed before
    those fields did and must keep firing on exactly the condition they fired
    on before: whether the review's criteria container failed to populate any
    of the PICO/inclusion fields -- not on whether a design-specific field or
    ``other_criteria`` happened to absorb some sub-section text. Using
    ``EligibilityCriteria.is_empty()`` (which also checks those fields) here
    would suppress both fallbacks for a review whose container's children are
    ALL non-PICO headings (real case: PMC13307068, a cc-by-nc protocol whose
    container holds only "The PerSPE(C)TiF framework"/"Topic of interest") --
    capturing those would then silently zero out ``inclusion_criteria_text``,
    a field Task 1 scores, which is exactly the regression this helper
    prevents.
    """
    return not any(
        (
            crit.types_of_studies,
            crit.types_of_participants,
            crit.types_of_interventions,
            crit.types_of_outcomes,
            crit.inclusion_criteria_text,
        )
    )


def _parse_eligibility(
    body: ET.Element, warnings: list[str]
) -> EligibilityCriteria:
    crit = EligibilityCriteria()
    containers = _find_secs_matching(
        body,
        "criteria for considering studies",
        "criteria for considering",  # overviews: "...considering reviews for inclusion"
        "inclusion criteria",  # some protocols/reviews title it this way
        "selection criteria",
    )
    if containers:
        container = containers[0]
        for sub in _child_secs(container):
            _apply_eligibility_sub(crit, sub)
        # Supplement any slot left empty by the sub-sections from flat
        # ``<p><bold>Label:</bold> ...</p>`` PECOTS paragraphs (prognostic-factor
        # protocols whose interventions/exposure slot has no <sec> of its own).
        _apply_pecots_bold_paragraphs(crit, container)
        # A container with no PICO/inclusion sub-sections carries its criteria as
        # flat prose (overviews' "...considering reviews for inclusion", or a
        # single free-form block). Capture that prose so the review isn't
        # recorded as having no eligibility at all. Gated on the legacy PICO/inclusion
        # fields only (see _is_scored_eligibility_empty), even when design-specific
        # or unmapped sub-sections have already populated other fields.
        if _is_scored_eligibility_empty(crit):
            prose = _sec_prose_deep(container)
            if prose:
                crit.inclusion_criteria_text = prose
                # The whole-container prose just captured above already
                # includes every design-specific or unmapped sub-section; drop the
                # per-sub-section duplicate _apply_eligibility_sub may have
                # left in those fields rather than holding duplicate text
                # across fields (2026-09-22 fix, real case: PMC13307068).
                crit.index_tests = ""
                crit.target_conditions = ""
                crit.reference_standards = ""
                crit.phenomena_of_interest = ""
                crit.settings = ""
                crit.other_criteria = ""

        # Newer (2024+) Cochrane template: "Outcome measures" (with "Critical
        # outcomes" / "Important outcomes" / "Timing of outcome measurement"
        # child secs) is a SIBLING of the criteria container under Methods,
        # not one of its child secs -- the container walk above never sees it.
        # Only runs when the container walk left outcomes empty, so a review
        # whose outcomes already came from inside the container (or was just
        # captured as flat prose above) is byte-identical to before.
        if not crit.types_of_outcomes:
            for sibling in _sibling_secs(body, container):
                title = _sec_title_norm(sibling)
                if title.startswith("outcome measures") or title.startswith(
                    "types of outcome"
                ):
                    crit.types_of_outcomes = _sec_prose_deep(sibling)
                    break

    # Fallback: the PICO sub-sections sometimes sit directly in <body> under a
    # differently-named (or absent) container -- parse the self-identifying ones
    # wherever they are. Only runs when the container path yielded nothing, so
    # normal reviews (whose PICO lives under the standard container) never reach
    # it and cannot regress. Gated on the legacy PICO/inclusion fields only, same reason as
    # the container fallback above.
    if _is_scored_eligibility_empty(crit):
        for sub in _find_secs_matching(
            body,
            "types of studies",
            "types of participants",
            "types of interventions",
            "types of outcomes",
        ):
            _apply_eligibility_sub(crit, sub)

    if crit.is_empty():
        warnings.append("eligibility: criteria section not found or all fields empty")
    return crit


# ---------------------------------------------------------------------------
# Task 1: search strategies (appendices) + search-methods prose
# ---------------------------------------------------------------------------
# Database name tokens accepted in a bare "Appendix N. <database>"-style
# title (e.g. "Appendix 1. CENTRAL", "Appendix 2. MEDLINE via OvidSP") that
# carries no "search strateg(y/ies)" wording at all. Matched with \b word
# boundaries -- NOT a substring check -- so "amed" never fires inside
# "named" (real false positive: "Appendix 2. Physical rehabilitation
# approaches: historical overview and named approaches").
_APPENDIX_DB_TOKENS = (
    "central",
    "medline",
    "embase",
    "cinahl",
    "psycinfo",
    "lilacs",
    "ictrp",
    "clinicaltrials",
    "pubmed",
    "scopus",
    "amed",
    "web of science",
    "global health",
    "specialised register",
    "specialized register",
)
_APPENDIX_DB_TOKEN_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in _APPENDIX_DB_TOKENS) + r")\b"
)


def _find_search_appendices(scope: ET.Element) -> list[ET.Element]:
    """Sec/app elements that hold line-numbered search strategies.

    ``scope`` should span both ``<body>`` and ``<back>``: in real Cochrane JATS
    the search strategies sit in an ``<app>`` under ``<back>``.
    """
    out: list[ET.Element] = []
    for tag in ("app", "sec"):
        for elem in iter_local(scope, tag):
            title = _sec_title_norm(elem)
            if not title:
                continue
            if (
                re.search(r"\bsearch strateg", title)
                or ("appendix" in title and re.search(r"\bsearch", title))
                or (title.startswith("appendix") and _APPENDIX_DB_TOKEN_RE.search(title))
            ):
                out.append(elem)
    return out


# Unicode line/paragraph separators used *inside* a table cell to delimit the
# numbered search lines (Cochrane's CRS export emits U+2028). ``\n``/``\r`` and
# <break/> (normalised to ``\n`` by ``_text_with_breaks``) are covered too.
_CELL_LINE_RE = re.compile(r"[  \r\n]+")


def _text_with_breaks(elem: ET.Element) -> str:
    """Serialise an element's text, turning <break/> into newlines and
    preserving in-text line separators (U+2028) that ``extract_text`` would
    otherwise collapse. Used only for splitting table-cell search strategies."""
    out: list[str] = []

    def walk(e: ET.Element) -> None:
        if e.text:
            out.append(e.text)
        for child in e:
            if local_name(child) == "break":
                out.append("\n")
            else:
                walk(child)
            if child.tail:
                out.append(child.tail)

    walk(elem)
    return "".join(out)


def _cell_search_lines(cell: ET.Element) -> list[str]:
    """Split one table cell into normalized, non-empty search lines."""
    raw = _text_with_breaks(cell)
    lines = [normalize_whitespace(part) for part in _CELL_LINE_RE.split(raw)]
    return [ln for ln in lines if ln]


class _TableCell(NamedTuple):
    """One table cell's extracted content -- the shape both the JATS
    (ElementTree) and Supplementary-Material HTML (lxml) table extractors
    produce, so the header/gutter/hit-count/annotation decision logic in
    :func:`_strategies_from_table_rows` and its helpers is pure text and
    exists exactly once, shared by both sources rather than copy-pasted."""

    text: str  # single-line collapsed text -- header/gutter/join decisions
    lines: list[str]  # the cell's own split multi-line breakdown -- standard per-column pass
    name_text: Optional[str] = None  # None uses text; query lines retain superscripts
    is_bold: bool = False  # cell content entirely bold-styled -- see _is_repeated_header_row


def _table_cell_name_text(cell, separator: str = "") -> str:
    """Extract a name without superscript footnote markers, retaining tails."""
    parts: list[str] = []

    def walk(elem):
        if elem.text:
            parts.append(elem.text)
        for child in elem:
            if isinstance(child.tag, str) and not (
                local_name(child) == "sup"
                and re.fullmatch(r"(?:[\d*†‡§¶#]+|[a-z]|\d+(?:,\d+)+)", "".join(child.itertext()).strip())
            ):
                walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(cell)
    return normalize_whitespace(separator.join(parts))


def _cell_is_fully_bold(cell, bold_tag: str = "bold") -> bool:
    """True if every non-whitespace piece of ``cell``'s own text sits
    inside a bold element (direct or nested; ``bold_tag`` names it --
    JATS uses ``<bold>``, the Supplementary-Material HTML export uses
    ``<b>``) -- the typographic convention real Cochrane search-strategy
    tables use to mark a heading cell (a database name) rather than a data
    cell (query text, or a plain value paired with a database name in a
    "database | value" table). Confirmed against real XML, PMC9948543:
    every heading-row cell in its repeated CENTRAL/ENT Register/MEDLINE ..
    Embase/Web of Science/Trial Registries matrix is wrapped in
    ``<bold>``, while the small "database | date-restriction applied"
    table right after it -- whose rows would otherwise ALSO look
    header-shaped by text alone, since neither column is numbered -- has
    NO ``<bold>`` on its second (value) column. A blank cell (no text at
    all) counts as bold: it carries no evidence either way and must never
    by itself block a row that is otherwise bold. Works on both an
    ElementTree element and an lxml element -- both expose ``.text``,
    ``.tail`` and child iteration the same way, and :func:`local_name`
    already normalizes an ElementTree tag's namespace prefix away, so this
    one implementation serves both front ends (:func:`_strategies_from_table`
    and ``cochrane_supplementary_html._html_table_rows``).

    A comment or processing-instruction child is skipped by tag name --
    its ``.tag`` is a callable, not a string, in both ElementTree and
    lxml, so calling :func:`local_name` on it raises. The same
    ``isinstance(child.tag, str)`` guard ``_table_cell_name_text`` (above)
    and ``cochrane_supplementary_html._elem_text_with_breaks`` already use
    before touching a child's tag applies here too: such a child is never
    recursed into, but its ``.tail`` is real surrounding cell text and
    still counts -- ``<td><!-- note -->MEDLINE</td>`` still correctly
    reads "MEDLINE" as unbold, plain cell text.
    """
    def has_unbold_text(elem, in_bold: bool) -> bool:
        bold_here = in_bold or local_name(elem) == bold_tag
        if elem.text and elem.text.strip() and not bold_here:
            return True
        for child in elem:
            if isinstance(child.tag, str) and has_unbold_text(child, bold_here):
                return True
            if child.tail and child.tail.strip() and not bold_here:
                return True
        return False

    return not has_unbold_text(cell, False)


def _expand_table_spans(
    rows: list[list[tuple[_TableCell, Optional[str], Optional[str]]]],
) -> list[list[_TableCell]]:
    """Expand spans into a rectangular grid, preserving originating cell identity."""
    def span(value: Optional[str]) -> int:
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return 1

    grid: list[list[_TableCell]] = []
    pending: dict[int, tuple[_TableCell, int]] = {}
    for row in rows:
        cells = {j: cell for j, (cell, remaining) in pending.items()}
        pending = {
            j: (cell, remaining - 1)
            for j, (cell, remaining) in pending.items()
            if remaining > 1
        }
        j = 0
        for cell, rowspan, colspan in row:
            width, height = span(colspan), span(rowspan)
            while any(k in cells for k in range(j, j + width)):
                j += 1
            for offset in range(width):
                placed = cell if offset == 0 else _TableCell(text="", lines=[])
                cells[j + offset] = placed
                if height > 1:
                    pending[j + offset] = (placed, height - 1)
            j += width
        if not cells:
            continue
        grid.append([
            cells.get(j, _TableCell(text="", lines=[]))
            for j in range(max(cells, default=-1) + 1)
        ])
    width = max((len(row) for row in grid), default=0)
    return [row + [_TableCell(text="", lines=[]) for _ in range(width - len(row))]
            for row in grid]


def _ordered_list_lines(list_elem: ET.Element) -> list[str]:
    """One 1-based-numbered line per <list-item> of a JATS ordered list.

    The numbering is implicit (rendered by the reader, not present in the
    text), so this reconstructs it -- the same convention
    ``cochrane_supplementary_html.py``'s ``<ol>``/``<li>`` pass uses for the
    Supplementary-Material HTML export of the same search strategies.
    """
    lines = []
    for i, item in enumerate(
        (c for c in list_elem if local_name(c) == "list-item"), start=1
    ):
        text = extract_text(item)
        if text:
            lines.append(f"{i}. {text}")
    return lines


# A bare line-number cell, with an optional leading "#" and/or a single
# letter prefix (CINAHL/EBSCO "S1"/"S2"/"S3", legacy Ovid "L1"). Used by the
# F2 headerless-table check (_table_header_and_body), to detect a "gutter"
# line-number column (_has_gutter_column below), and to join that gutter
# back onto each data column's cell text (_join_gutter_columns).
_BARE_LINE_NUMBER_RE = re.compile(r"^#?[A-Za-z]?\d+$")

# A header cell naming an annotations/notes/comments column -- prose like
# "finds 33 of 73 marker studies", not a query. Gutter-joined it reads "1
# finds 33 of 73..." and passes is_search_line/_looks_like_query_line just
# like a real query line, so it is excluded by column POSITION (identified
# by its own header text, via :func:`_annotation_skip_columns`) rather than
# by content. Verified real shape: an Ovid export's "# | Searches | Results
# | Annotations" table (both the JATS appendix table and the
# Supplementary-Material HTML export of the same table share this).
_ANNOTATION_HEADER_RE = re.compile(
    r"^(?:annotations?|notes?|comments?|limiters\s*/\s*expanders|search options|"
    r"search modes?|last run via|actions|results|hits|records)$", re.IGNORECASE
)


def _table_header_and_body(
    rows: list[list[_TableCell]],
) -> tuple[list[str], list[list[_TableCell]]]:
    """Split ``rows`` into ``(db_names, body_rows)``.

    A header row is the first row whose cells are all short and non-numbered
    -- UNLESS that first row's own first cell is a bare line number (F2): a
    table whose FIRST row is already numbered body content (e.g. ``"1 | exp
    Community Health Workers/"``) would otherwise pass the "all cells short
    and non-search-line" heuristic too (neither a bare "1" nor a
    non-numbered query cell matches :func:`is_search_line` on its own), get
    misread as a header, and silently drop line 1. Checking column 0 of row
    0 first is a cheap, reliable guard: a genuine header's first cell is
    never a bare number.
    """
    if not rows:
        return [], []
    first_cell_text = rows[0][0].text.strip()
    if _BARE_LINE_NUMBER_RE.match(first_cell_text):
        return [], rows
    header_texts = [c.text for c in rows[0]]
    header_is_dbs = header_texts and all(
        not is_search_line(t) for t in header_texts if t
    )
    if header_is_dbs:
        return [c.name_text if c.name_text is not None else c.text for c in rows[0]], rows[1:]
    return [], rows


def _is_repeated_header_row(row: list[_TableCell]) -> bool:
    """True if a row deep inside a table's BODY (any row after row 0, which
    :func:`_table_header_and_body` already strips off on its own) itself
    looks like a repeated database-name heading row -- the shape a matrix
    appendix uses when it lays several databases out side by side and
    restates a fresh heading row every time the set of databases changes
    (heading row, query row, heading row, query row, ...) rather than
    naming every database once in row 0 alone.

    Same header shape row 0's own check uses (every non-empty cell's single-
    line ``text`` fails :func:`is_search_line`, and the first cell is not a
    bare line number, :data:`_BARE_LINE_NUMBER_RE`) -- plus two extra
    requirements row 0's check does not need, because row 0 is trusted as a
    header simply by being row 0, a prior no later row can claim on its own:
    (1) none of the row's cells may carry a search line among their
    own split ``lines`` either -- without this, a body row that merely
    JOINS to header-looking single-line text (while one of its own
    constituent lines, before joining, is a real query line) could be
    misread as a second heading row and silently swallow a query; (2)
    every non-empty cell must be fully bold-styled
    (:func:`_cell_is_fully_bold`) -- without this, an ordinary short prose
    row with no digit prefix (a registry note, an explanatory sentence, the
    "value" column of an unrelated "database | value" table sitting right
    after the real matrix) reads exactly like a heading by text shape alone
    and was misread as one, silently losing or misattributing the real
    data rows around it (real corpus case, PMC10467022's own
    "ClinicalTrials.gov, NIH" single-column strategy: every one of its 9
    lines is either numbered or plain prose, so nothing there is ever
    bold, and the bold requirement alone is what keeps this whole table
    routed through the ordinary per-column pass instead of band reading).
    """
    if not row:
        return False
    first_cell_text = row[0].text.strip()
    if _BARE_LINE_NUMBER_RE.match(first_cell_text):
        return False
    header_texts = [c.text for c in row]
    if not (header_texts and all(not is_search_line(t) for t in header_texts if t)):
        return False
    if any(is_search_line(ln) for cell in row for ln in cell.lines):
        return False
    return all(cell.is_bold for cell in row if cell.text.strip())


# Column-label vocabulary: words that name the KIND of value a column
# holds, not a database -- observed in the real corpus repeating as a
# second (or later) heading row that is otherwise structurally
# indistinguishable from a genuine repeated database-name row
# (:func:`_is_repeated_header_row`: short, non-search-line, bold text).
# Matched against a cell's whole text, lowercased. Each entry lists the
# review it was found in and what the column actually holds.
_COLUMN_LABEL_WORDS = frozenset({
    "operator",       # PMC11975193's "WHO Global Health Library" table:
                       # "Operator | Search terms | Field" repeats once per
                       # rerun; the "Operator" column itself holds Boolean
                       # connectors ("AND"), never a database name.
    "field",           # same table's "Field" column holds the search
                       # field targeted ("Title, abstract, subject"),
                       # never a database name.
    "mode",            # PMC8890130's "Mode" column holds the match mode
                       # ("exact phrase"), never a database name.
    "date",            # PMC12315082's "Date" column holds run dates
                       # ("01/01/2010- 15/12/2023"), never a database name.
    "date of search",  # PMC12315082's "Search details" table names a
                       # "Date of search" row the same way.
    "no.",             # PMC11975193's WHO ICTRP results-log table:
                       # "No. | Title: | Intervention:" -- a row-number
                       # label, never a database name.
    "title:",          # same table -- pairs a structured-search field
                       # name with its own query text, never a database.
    "intervention:",   # same table, same shape.
})


def _is_database_name_cell(cell: _TableCell) -> bool:
    """True if ``cell``'s own text plausibly NAMES A DATABASE, rather than
    a generic column label, an annotation/notes heading, a run-metadata
    value, a column-label word observed in the real corpus
    (:data:`_COLUMN_LABEL_WORDS`), or query content itself. Reuses the
    same predicates already used elsewhere for exactly this decision,
    rather than inventing new ones:

    - :data:`_GENERIC_TABLE_DB_HEADERS` (``"search terms"``/``"searches"``/
      ``"#"``/``"query"``/``"number"``/...) -- the same set
      :func:`_apply_container_title_to_generic_db` already treats as
      carrying no real database name.
    - :data:`_ANNOTATION_HEADER_RE` (``"results"``/``"hits"``/``"records"``/
      ``"notes"``/...) -- the same annotation-column heading regex the
      ordinary column pass and :func:`_band_strategies_from_table_rows`
      already use to skip a column.
    - :func:`~cochrane_bench.text_utils.is_run_metadata_heading` -- a bare
      date, issue label, or run-count summary is never a database name.
    - :func:`_looks_like_query_line` -- text carrying Boolean/wildcard/
      field-tag/MeSH query syntax is query CONTENT, never a heading.
    - :data:`_COLUMN_LABEL_WORDS`.

    A blank cell is NOT a database name -- unlike :func:`_cell_is_fully_bold`,
    which treats a blank cell as vacuously true (a blank tells you nothing
    about styling), a blank column position gives no positive evidence
    that the row names a database, so it must never count toward
    :func:`_is_database_name_row`'s qualifying total.
    """
    text = cell.text.strip()
    if not text:
        return False
    lowered = text.lower()
    if lowered in _GENERIC_TABLE_DB_HEADERS or lowered in _COLUMN_LABEL_WORDS:
        return False
    if _ANNOTATION_HEADER_RE.match(text):
        return False
    if is_run_metadata_heading(text):
        return False
    if _looks_like_query_line(text):
        return False
    return True


def _is_database_name_row(
    cells: list[_TableCell], body_rows: list[list[_TableCell]],
) -> bool:
    """True if ``cells`` (one row: either row 0's ``db_names`` wrapped into
    throwaway cells, or a real :func:`_is_repeated_header_row` candidate
    drawn from ``body_rows``) can be trusted to name at least one
    database -- the convergent-evidence gate
    :func:`_strategies_from_table_rows` requires of BOTH row 0 and every
    repeated-header candidate before treating a table as a database-name
    matrix at all (:func:`_band_strategies_from_table_rows`). Deliberately
    the SAME function for both -- not two similar checks that could drift.

    Two independent paths to True:

    1. At least 2 cells are individually a plausible database name
       (:func:`_is_database_name_cell`). A single named cell is not
       enough on its own via this path: real corpus rows that are column
       labels, not database names, can still leave exactly one cell this
       function's individual checks do not recognize -- e.g. PMC12216807's
       "Concept 1: diabetes" / "Concept 2: ..." / "Combination: ..."
       sub-headings inside a single MEDLINE strategy sit alone in a
       colspan-collapsed row (the other columns become blank
       placeholders, :func:`_expand_table_spans`), and nothing in the
       vocabulary above recognizes "Concept 1: diabetes" as non-database
       text on its own. Requiring 2 qualifying cells here keeps a row
       like this from being misread as naming 2+ databases on the
       strength of one uncertain cell -- a genuine side-by-side matrix
       (PMC9948543's ``CENTRAL (CRS)`` / ``Cochrane ENT Register (CRS)``
       / ``MEDLINE (Ovid)``) always has several cells that agree.
    2. Exactly ONE cell is non-empty, that cell is itself a database name
       (:func:`_is_database_name_cell`), AND its own COLUMN is not the
       table's line-number gutter -- checked against every OTHER body
       row's cell in that same column, EXCLUDING any row that is itself
       header-shaped (:func:`_is_repeated_header_row`, so the sample is
       pure data, never another header's own label) and the row being
       tested. Real corpus case, PMC5846184: this is a genuine matrix
       stacked VERTICALLY rather than laid out side by side -- every
       heading row is ``['', 'Medline (OvidSP)']``-shaped (one blank
       gutter-placeholder cell, one real name), one database per
       heading/query-block pair, and the name always sits in the QUERY
       column, never the ``"#1"``/``"#2"`` gutter column that sits beside
       it, so path 2 accepts it. PMC12216807's "Concept 1: diabetes" is
       the mirror-image failure case for path 2 as well as path 1:
       colspan places its only non-blank cell in column 0, which is the
       EXACT column every real data row's bare ``"1"``/``"2"``/``"3"``/
       ... line number occupies, so :func:`_is_gutter_only_lines` rejects
       it and it stays unrecognized as a database name.
    """
    qualifying = sum(1 for cell in cells if _is_database_name_cell(cell))
    if qualifying >= 2:
        return True
    non_empty = [(j, cell) for j, cell in enumerate(cells) if cell.text.strip()]
    if len(non_empty) != 1:
        return False
    j, cell = non_empty[0]
    if not _is_database_name_cell(cell):
        return False
    column_texts = [
        row[j].text.strip()
        for row in body_rows
        if row is not cells
        and j < len(row)
        and row[j].text.strip()
        and not _is_repeated_header_row(row)
    ]
    if not column_texts:
        return False
    return not _is_gutter_only_lines(column_texts)


def _is_gutter_only_lines(lines: list[str]) -> bool:
    """True if ``lines`` (>=1 non-empty) are >=80% bare line-number tokens
    (:data:`_BARE_LINE_NUMBER_RE`, e.g. ``"#1"``/``"12"``/``"S3"``) rather
    than query content -- the same shape and threshold
    :func:`_has_gutter_column` uses to detect a whole-table numbering
    gutter, reused here per COLUMN within one band. A table that pairs a
    bare-number column with a separate query-text column (rather than
    embedding the number inline in the query line itself, the shape
    :func:`_has_gutter_column`/:func:`_join_gutter_columns` exist for) can
    still repeat its heading row and reach band reading -- real corpus
    case, PMC5846184's CENTRAL/Medline/Embase/... appendix. Without this
    check, that bare-number column passes :func:`is_search_line` on its
    own (``"#1"``/``"12"`` both match) and band reading would emit it as
    its OWN bogus strategy per band, one consisting only of ``"#1"``,
    ``"#2"``, ``"#3"``, ... tokens -- exactly the kind of gutter-as-a-
    strategy junk :func:`_join_gutter_columns` already exists to avoid for
    the whole-table path.
    """
    non_empty = [ln for ln in lines if ln]
    if not non_empty:
        return False
    numbered = [ln for ln in non_empty if _BARE_LINE_NUMBER_RE.match(ln)]
    return len(numbered) / len(non_empty) >= 0.8


def _band_strategies_from_table_rows(
    db_names: list[str], body_rows: list[list[_TableCell]],
) -> list[SearchStrategy]:
    """Read a "heading row naming several databases side by side, then one
    query row per database, then another heading row naming the next set of
    databases, ..." matrix table one BAND at a time, rather than reading it
    column-wise across the whole table the way
    :func:`_strategies_from_table_rows`'s standard per-column pass does.
    That standard pass only ever strips row 0 as the header
    (:func:`_table_header_and_body`), so any LATER heading row is read as
    ordinary body content and joined, column by column, into whatever
    strategy that column index already holds -- silently concatenating two
    unrelated databases' lines into one strategy (the later heading row's
    own cell text becomes a stray line inside the earlier database's
    strategy, and the query lines that follow it become part of that same
    strategy too, rather than starting a new one). Called only once the
    caller (:func:`_strategies_from_table_rows`) has confirmed at least one
    row among ``body_rows`` is itself header-shaped
    (:func:`_is_repeated_header_row`); the first band starts from the
    ``db_names`` row 0 already gave the caller.

    A column of a band is kept even when none of its lines is a numbered
    query line, PROVIDED at least one line still carries a query-syntax
    signal (:func:`_looks_like_query_line`) -- unlike the ordinary column
    pass, a band's own heading row is direct, structural evidence that the
    column names a database, so a column of plain (unnumbered) text under
    a real heading -- e.g. a trial-registry band column listing registry
    names and search conditions rather than a numbered Ovid-style string
    -- is still emitted as its own strategy rather than discarded for
    lacking a query line. The query-syntax floor keeps this relaxation
    from also keeping a genuinely content-free column that merely sits
    inside an otherwise-legitimate band (real corpus risk: a run-date or
    connector-word column the caller's :func:`_is_database_name_row` gate
    does not itself see, because that gate only inspects the HEADING row,
    never the body). A column with at least one :func:`is_search_line`
    line is unaffected either way and is always kept, as before. This
    relaxation is scoped to band reading only; the ordinary per-column
    pass in :func:`_strategies_from_table_rows` is unchanged. Hit-count-only
    (:func:`is_hit_count_lines`), gutter/line-number-only
    (:func:`_is_gutter_only_lines`) and annotation columns are still
    dropped, exactly as the ordinary column pass and
    :func:`_join_gutter_columns` drop them, and a rowspan/colspan-
    duplicated cell (the same cell object repeated down a column by
    :func:`_expand_table_spans`) is still only read once per column, the
    same identity check the ordinary column pass uses.
    """
    bands: list[tuple[list[str], list[list[_TableCell]]]] = [(db_names, [])]
    for row in body_rows:
        if _is_repeated_header_row(row):
            names = [c.name_text if c.name_text is not None else c.text for c in row]
            bands.append((names, []))
            continue
        bands[-1][1].append(row)

    results: list[SearchStrategy] = []
    for names, rows in bands:
        if not rows:
            continue
        skip_cols = _annotation_skip_columns(names)
        ncols = max(len(r) for r in rows)
        for j in range(ncols):
            if j in skip_cols or _is_ebsco_metadata_column(rows, j):
                continue
            lines: list[str] = []
            for i, r in enumerate(rows):
                if j >= len(r):
                    continue
                if i > 0 and r[j] is rows[i - 1][j]:
                    continue
                lines.extend(r[j].lines)
            if not lines or is_hit_count_lines(lines) or _is_gutter_only_lines(lines):
                continue
            if not any(is_search_line(ln) for ln in lines) and not any(
                _looks_like_query_line(ln) for ln in lines
            ):
                continue
            db = names[j] if j < len(names) and names[j] else "unknown"
            results.append(
                SearchStrategy(database=db, lines=lines, raw_text="\n".join(lines))
            )
    return results


def _has_gutter_column(
    body_rows: list[list[_TableCell]], db_names: Optional[list[str]] = None,
) -> bool:
    """True if column 0 of ``body_rows`` is a line-number gutter -- >=80% of
    its cells (and at least 2) are bare line numbers (:data:`_BARE_LINE_NUMBER_RE`).
    Same threshold :func:`_join_gutter_columns` used to gate its old
    fallback-only form; kept <1.0 because a gutter can carry the occasional
    combination row (e.g. "1 or 2") that is not itself a bare number.
    An explicit #/no/no./line/set header permits one numbered body row."""
    if not body_rows:
        return False
    num_cells = [r[0].text.strip() for r in body_rows]
    numbered = [c for c in num_cells if _BARE_LINE_NUMBER_RE.match(c)]
    minimum = 1 if db_names and db_names[0].strip().lower() in {
        "#", "no", "no.", "line", "set",
    } else 2
    return len(numbered) >= minimum and len(numbered) / len(num_cells) >= 0.8


def _is_hit_count_column(body_rows: list[list[_TableCell]], j: int) -> bool:
    """True if column ``j``'s cell text is a "Search set | Search | Hits"
    (or "# | Searches | Results") table's per-line result-count column,
    via :func:`~cochrane_bench.text_utils.is_hit_count_lines` -- the single
    source of truth for the pure-numeric pattern, shared with the standard
    per-column pass in :func:`_strategies_from_table_rows` and the
    Supplementary-Material HTML parser. Without this, such a column's
    joined lines (e.g. "#1 8" / "1 1,464") pass :func:`is_search_line` on
    their own and get accepted alongside the real query column as a bogus
    strategy."""
    cell_texts = [r[j].text.strip() for r in body_rows if j < len(r)]
    return is_hit_count_lines(cell_texts)


def _is_ebsco_metadata_column(body_rows: list[list[_TableCell]], j: int) -> bool:
    """Identify run-settings columns even when the export has no header."""
    cells = [r[j].text.strip() for r in body_rows if j < len(r) and r[j].text.strip()]
    return bool(cells) and sum(is_ebsco_run_metadata(cell) for cell in cells) / len(cells) >= 0.8


def _annotation_skip_columns(db_names: list[str]) -> set[int]:
    """P2b: column indices whose HEADER cell names an annotations/notes/
    comments column (:data:`_ANNOTATION_HEADER_RE`) -- excluded from
    strategy emission in both :func:`_join_gutter_columns` and
    :func:`_strategies_from_table_rows`'s standard per-column pass. A no-op
    (empty set) when there is no header row at all."""
    return {
        j
        for j, name in enumerate(db_names)
        if name and _ANNOTATION_HEADER_RE.match(name.strip())
    }


def _join_gutter_columns(
    rows: list[list[_TableCell]],
    db_names: list[str],
    body_rows: list[list[_TableCell]],
) -> list[SearchStrategy]:
    """Build one SearchStrategy per non-gutter, non-hit-count,
    non-annotation column for a "line-number gutter + database columns"
    table, e.g.::

        #  | Searches                  Search set | CENTRAL | FAKEBASE
        1  | exp Fake Neoplasms/       1           | fake    | fake
        2  | fake cancer$.tw.         1 or 2       | sham    | sham$

    The gutter column's cells (column 0) carry no query text of their own --
    joining its line number onto each remaining column's cell text (``"{num}
    {cell}"``) reconstructs the numbered line each column is missing. The
    gutter column itself (index 0) is never emitted as a strategy: without
    this, a combination cell like "1 or 2" passes :func:`is_search_line` on
    its own and the gutter would otherwise be accepted as a bogus strategy
    (real corpus: junk strategies with database "Search set" / "#" / "1").
    A "Hits"/"Results" per-line-count column (:func:`_is_hit_count_column`)
    is skipped for the same reason: its joined "{num} {count}" lines also
    pass :func:`is_search_line` on their own (real corpus: 41 reviews). An
    "Annotations"/"Notes"/"Comments" column (:func:`_annotation_skip_columns`)
    is skipped too -- its prose joins into a line that also passes
    :func:`is_search_line`/:func:`_looks_like_query_line`.

    The gutter's line-number prefix isn't always a bare digit run: CINAHL/
    EBSCO exports label lines "S1"/"S2"/"S3" and legacy Ovid exports use
    "L1" (both accepted by :data:`_BARE_LINE_NUMBER_RE`). A joined line like
    ``"L1 exp Prenatal Care/"`` then starts with a letter, not a digit,
    so it FAILS :func:`is_search_line` -- the acceptance gate below also
    accepts :func:`_looks_like_query_line` (verified real shape,
    PMC6564082): the gutter detection itself is already the numbering
    evidence for this column (the same argument :func:`_ordered_list_lines`
    relies on for JATS ordered lists), and `_looks_like_query_line` still
    keeps a genuine prose/notes column out.
    """
    skip_cols = _annotation_skip_columns(db_names)
    ncols = max(len(r) for r in rows)
    results: list[SearchStrategy] = []
    for j in range(1, ncols):
        if j in skip_cols or _is_ebsco_metadata_column(body_rows, j):
            continue
        if _is_hit_count_column(body_rows, j):
            continue
        lines: list[str] = []
        for i, r in enumerate(body_rows):
            if j >= len(r) or (i > 0 and r[j] is body_rows[i - 1][j]):
                continue
            num = r[0].text.strip()
            if not _BARE_LINE_NUMBER_RE.match(num):
                continue
            cell_text = r[j].text.strip()
            if not cell_text or cell_text in {"-", "‐", "‑", "–", "—"}:
                continue
            lines.append(f"{num} {cell_text}")
        if not any(is_search_line(ln) or _looks_like_query_line(ln) for ln in lines):
            continue
        db = db_names[j] if j < len(db_names) and db_names[j] else "unknown"
        results.append(
            SearchStrategy(database=db, lines=lines, raw_text="\n".join(lines))
        )
    return results


def _source_and_query_columns(db_names: list[str]) -> tuple[Optional[int], Optional[int]]:
    headers = [normalize_whitespace(name).removesuffix(":").strip() for name in db_names]
    query_col = next((j for j, name in enumerate(headers) if re.match(
        r"^(?:search strateg(?:y|ies)\b.*|strateg(?:y|ies)|search (?:terms?|syntax|string)s?)$",
        name, re.IGNORECASE,
    )), None)
    source_col = next((j for j, name in enumerate(headers) if re.match(
        r"^(?:sources?|sources? searched|databases?|databases? searched|"
        r"name of (?:the )?database|resources?|registers?|registry|trials? registers?)$",
        name, re.IGNORECASE,
    )), None)
    return source_col, query_col


def _is_source_only_table_rows(rows: list[list[_TableCell]]) -> bool:
    """True for a source-log header with no query column or query-bearing cells."""
    rows = [row for row in rows if row]
    if not rows:
        return False
    db_names, body_rows = _table_header_and_body(rows)
    source_col, query_col = _source_and_query_columns(db_names)
    if source_col is None or query_col is not None:
        return False
    return not any(
        (_looks_like_query_line(line) or is_search_line(line))
        and not is_hit_count_lines([line])
        and not re.fullmatch(r"\s*\d{1,4}([/.-])\d{1,2}\1\d{1,4}\s*", line)
        and not re.fullmatch(r"\s*\d{4}\s+onwards\s*", line, re.IGNORECASE)
        and not re.fullmatch(
            r"\s*\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
            r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
            r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\s*", line, re.IGNORECASE,
        )
        for row in body_rows for j, cell in enumerate(row) if j != source_col
        for line in cell.lines
    )


def _strategies_from_table_rows(rows: list[list[_TableCell]]) -> list[SearchStrategy]:
    """Pure-text core shared by the JATS ET-based front
    (:func:`_strategies_from_table`) and the Supplementary-Material HTML
    lxml-based front (``cochrane_supplementary_html._strategies_from_html_table``).

    Header/body split (with the F2 headerless guard), gutter detection,
    gutter join, and hit-count/annotation column skipping exist exactly
    once here; the two fronts differ only in how a ``<td>``/``<th>`` cell
    element is turned into a :class:`_TableCell` (single-line ``text`` plus
    split ``lines``), never in the decision logic itself.
    """
    rows = [r for r in rows if r]
    if not rows:
        return []

    db_names, body_rows = _table_header_and_body(rows)
    if not body_rows:
        return []

    source_col, query_col = _source_and_query_columns(db_names)
    if _is_source_only_table_rows(rows):
        return []

    if _has_gutter_column(body_rows, db_names):
        return _join_gutter_columns(rows, db_names, body_rows)

    if query_col is not None and source_col is not None:
        results: list[SearchStrategy] = []
        previous_source = None
        previous_name = None
        current = None
        for i, row in enumerate(body_rows):
            source = row[source_col]
            name = normalize_whitespace(source.lines[0] if source.lines else source.text)
            name = re.sub(r"^\d{1,2}[.)]\s+", "", name)
            if source is not previous_source and name != previous_name:
                current = None
            previous_source = source
            previous_name = name
            lines = row[query_col].lines
            if not lines or is_hit_count_lines(lines):
                continue
            if current is None:
                current = SearchStrategy(
                    database=name or "unknown",
                    lines=list(lines), raw_text="\n".join(lines),
                )
                results.append(current)
            else:
                if i > 0 and row[query_col] is body_rows[i - 1][query_col]:
                    continue
                current.lines.extend(lines)
                current.raw_text = "\n".join(current.lines)
        return results

    # A matrix table repeats its database-name heading row partway through
    # the body -- only a table that already had a row-0 header naming at
    # least two databases side by side (db_names, len >= 2: a "band" is
    # definitionally multi-column, and this also keeps a single-column
    # table -- e.g. one whose header names ONE database and whose body is
    # a mix of numbered lines and short unnumbered notes -- off this path
    # entirely, however header-shaped some of its own rows look), was not
    # read as a source+query row-per-database table above, and has no
    # gutter column can have a SECOND heading row read this way. A
    # candidate second heading row is only structural evidence
    # (:func:`_is_repeated_header_row`: short, non-search-line, bold) --
    # it is NOT enough on its own, because a repeating COLUMN-LABEL row
    # ("Operator | Search terms | Field", "No. | Title: | Intervention:")
    # or an in-query sub-heading ("Concept 1: diabetes") is exactly as
    # structurally header-shaped and would otherwise be misread as naming
    # more databases -- see :func:`_is_database_name_row`'s docstring for
    # both real corpus cases. So row 0 AND every structural candidate must
    # ALSO independently pass :func:`_is_database_name_row` before band
    # reading is used at all; every other shape (including a table where
    # only SOME candidates fail that check) falls through to the plain
    # per-column pass below unchanged, which is the existing path this new
    # one does not touch. See :func:`_band_strategies_from_table_rows`.
    band_header_candidates = [row for row in body_rows if _is_repeated_header_row(row)]
    if (
        len(db_names) >= 2
        and band_header_candidates
        and _is_database_name_row(
            [_TableCell(text=name, lines=[]) for name in db_names], body_rows
        )
        and all(_is_database_name_row(row, body_rows) for row in band_header_candidates)
    ):
        return _band_strategies_from_table_rows(db_names, body_rows)

    skip_cols = _annotation_skip_columns(db_names)
    ncols = max(len(r) for r in rows)
    columns: list[list[str]] = [[] for _ in range(ncols)]
    for i, r in enumerate(body_rows):
        for j, cell in enumerate(r):
            if i > 0 and cell is body_rows[i - 1][j]:
                continue
            columns[j].extend(cell.lines)

    results: list[SearchStrategy] = []
    for j, lines in enumerate(columns):
        if j in skip_cols or _is_ebsco_metadata_column(body_rows, j):
            continue
        if is_hit_count_lines(lines):
            continue
        if not any(is_search_line(ln) for ln in lines):
            continue
        db = db_names[j] if j < len(db_names) and db_names[j] else "unknown"
        results.append(
            SearchStrategy(database=db, lines=lines, raw_text="\n".join(lines))
        )
    return results


def _strategies_from_table(table_wrap: ET.Element) -> list[SearchStrategy]:
    """Extract strategies from a table with database columns or source rows.

    Cochrane search appendices are frequently a single table: a header row of
    database names, then body cell(s) holding that column's numbered search
    lines separated by U+2028. Returns one SearchStrategy per column that
    carries at least one numbered line.

    ET-specific front end: builds each cell's :class:`_TableCell` (single-
    line ``text`` via :func:`extract_text`, split ``lines`` via
    :func:`_cell_search_lines`) and delegates every decision -- header/body
    split, gutter detection and join, hit-count/annotation column skipping
    -- to the pure-text core, :func:`_strategies_from_table_rows`.
    """
    rows = [
        [
            (
                _TableCell(text=extract_text(cell), lines=_cell_search_lines(cell),
                           name_text=_table_cell_name_text(cell),
                           is_bold=_cell_is_fully_bold(cell)),
                cell.get("rowspan"), cell.get("colspan"),
            )
            for cell in tr
            if local_name(cell) in ("td", "th")
        ]
        for tr in iter_local(table_wrap, "tr")
    ]
    return _strategies_from_table_rows(_expand_table_spans(rows))


def _table_paragraphs(container: ET.Element) -> set[ET.Element]:
    """P3: every <p> element that sits inside any table-wrap/table of
    ``container`` -- its content already went through the table pass in
    :func:`_strategies_from_container`, so the child-sec and flat passes
    must exclude these (identity-based set) rather than re-extracting the
    same table-cell text as bogus flat lines/headings."""
    table_ps: set[ET.Element] = set()
    for table_wrap in iter_local(container, "table-wrap"):
        table_ps.update(iter_local(table_wrap, "p"))
    for table in iter_local(container, "table"):
        table_ps.update(iter_local(table, "p"))
    return table_ps


_GENERIC_SEARCH_LABEL_RE = re.compile(
    r"^(?:(search\s+)?(strateg(y|ies)|terms?|query|queries|string)\s*:?|"
    r"search\s*\d*\s*(\([^)]*\))?\s*:?)$", re.IGNORECASE
)


def _is_table_heading_candidate(text: str) -> bool:
    """Reject generic labels, dates, prose, run metadata, and layout
    artifacts above a table."""
    if (_GENERIC_SEARCH_LABEL_RE.fullmatch(text)
            or re.fullmatch(r"strateg(y|ies)\s*:?", text, re.IGNORECASE)
            or text.lower() in {"top of form", "bottom of form"}
            or sum(c.isalpha() for c in text) < 3
            or (len(text) > 60 and (text.endswith(".") or ". " in text))
            or is_run_metadata_heading(text)):
        return False
    date_remainder = re.sub(
        r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?)\b|\b\d+(?:st|nd|rd|th)?\b",
        "", text, flags=re.IGNORECASE,
    )
    return any(c.isalnum() for c in date_remainder)


def _strategies_from_container(container: ET.Element) -> list[SearchStrategy]:
    """Extract one SearchStrategy per database from an appendix container.

    Handles three layouts seen in real Cochrane JATS, MERGED rather than
    mutually exclusive (P3, verified real shape PMC11005084: one appendix
    holding flat content for 4 databases AND one embedded table for a 5th):
    * a table whose columns are databases (lines split on U+2028)
    * nested <sec> per database (title = database, <p> split on in-paragraph
      line separators as in the flat walk)
    * flat: <p><bold>DB</bold></p> heading followed by numbered <p> lines

    A container that mixes a parseable table with flat/child-sec content
    previously kept only the table (the table pass returned early) -- that
    was a silent, pre-existing loss, not intentional behavior worth
    preserving. Merging is the fix; the double-processing guards below
    (:func:`_table_paragraphs`, and the flat walk's own p-with-table skip)
    exist solely to keep the same table-cell text from surfacing twice, not
    to gate the merge.
    """
    results: list[SearchStrategy] = []

    # Table layout: when a table is present the <p>/<sec> walks below would
    # otherwise see only a single collapsed blob for the wrapping <p>, so
    # the table must be handled explicitly.
    table_results: list[SearchStrategy] = []
    parents = {child: parent for parent in container.iter() for child in parent}

    def add_table(table: ET.Element) -> None:
        strategies = _strategies_from_table(table)
        ancestor = parents.get(table)
        while ancestor is not None and ancestor is not container:
            if local_name(ancestor) == "sec":
                break
            ancestor = parents.get(ancestor)
        if ancestor is not None and ancestor is not container:
            title = _sec_title(ancestor) or _sec_title(container)
        else:
            title = _sec_title(container)
            wrapper = table
            while wrapper in parents and parents[wrapper] is not container and local_name(
                parents[wrapper]
            ) in ("p", "table-wrap"):
                wrapper = parents[wrapper]
            parent = parents.get(wrapper)
            if parent is not None:
                preceding = list(parent)[:list(parent).index(wrapper)]
                for heading in reversed(preceding):
                    if local_name(heading) != "p":
                        break
                    if any(local_name(e) in ("table-wrap", "table") for e in heading.iter()):
                        break
                    text = extract_text(heading)
                    # A run note or bare label can intervene between the
                    # heading and table. Never walk back across query content
                    # or another table to borrow a different database's name.
                    if is_search_noise_line(text) or is_run_metadata_heading(text):
                        continue
                    if (text and not is_search_line(text)
                            and _is_table_heading_candidate(text)):
                        title = text
                    break
        for strategy in strategies:
            if title and strategy.database.strip().lower() in _GENERIC_TABLE_DB_HEADERS:
                strategy.database = title
        table_results.extend(strategies)

    for table_wrap in iter_local(container, "table-wrap"):
        add_table(table_wrap)
    # A bare <table> with no <table-wrap> ancestor handled by _strategies_from_table.
    if any(local_name(e) == "table" for e in container.iter()) and not any(
        local_name(e) == "table-wrap" for e in container.iter()
    ):
        for table in iter_local(container, "table"):
            add_table(table)

    table_ps = _table_paragraphs(container)

    child_secs = _child_secs(container)
    if child_secs:
        for sec in child_secs:
            title = _sec_title(sec)
            db = title if title and not is_run_metadata_heading(title) else "unknown"
            lines = [
                line
                for p in [p for p in iter_local(sec, "p") if p not in table_ps
                 and not any(local_name(e) in ("table-wrap", "table") for e in p.iter())]
                for line in _cell_search_lines(p)
            ]
            if lines:
                results.append(
                    SearchStrategy(database=db, lines=lines, raw_text="\n".join(lines))
                )
        if results:
            return table_results + results

    # Flat layout: walk direct <p> children, splitting on heading paragraphs.
    current_db: Optional[str] = None
    current_lines: list[str] = []
    # True once the heading currently open plausibly names Web of Science --
    # see wos_settings_is_metadata's docstring rule (a). Deliberately NOT
    # recomputed from current_db on the fly: it must PERSIST across a
    # heading reassignment whose text itself looks like a query line (a
    # mis-classified content paragraph, not a genuine heading) rather than
    # being reset by it -- see the "else" branch below.
    in_wos_block = False

    def flush() -> None:
        if current_lines:
            results.append(
                SearchStrategy(
                    # No heading paragraph ever appeared before this content
                    # (e.g. a single-database appendix whose title already
                    # names the database, with no repeated in-body heading):
                    # fall back to the container's own title before "unknown".
                    database=current_db or _sec_title(container) or "unknown",
                    lines=list(current_lines),
                    raw_text="\n".join(current_lines),
                )
            )

    for child in container:
        name = local_name(child)
        if name in ("title", "label"):
            continue
        # An ordered <list> -- either the child itself, or nested one level
        # inside a <p> (the observed shape is <p><list list-type="order">...
        # </list></p>) -- is itself the numbering; emit one position-prefixed
        # line per <list-item> under the current heading rather than treating
        # the <p> as a single text blob. A non-order list (bullet, or no
        # list-type at all) falls through to the ordinary <p> handling below
        # unchanged -- its text is never split into strategy lines.
        list_elem: Optional[ET.Element] = child if name == "list" else next(
            (c for c in child if local_name(c) == "list"), None
        )
        if list_elem is not None and (list_elem.get("list-type") or "") == "order":
            current_lines.extend(_ordered_list_lines(list_elem))
            continue
        if name != "p":
            continue
        # P3: a direct <p> child that wraps a table-wrap/table already went
        # through the table pass above -- skip it here, or its collapsed
        # blob text (the whole table flattened to one string by
        # _cell_search_lines) would become a bogus heading that steals
        # current_db from whatever flat content follows it (real shape:
        # the CINAHL table sits inside one <p> among several flat-heading
        # <p>s in the same appendix).
        if any(local_name(e) in ("table-wrap", "table") for e in child.iter()):
            continue
        # Some appendices hold a whole multi-line strategy in ONE <p>, lines
        # separated by U+2028 (and/or <break/>) rather than one <p> per line
        # -- split it the same way a table cell's U+2028-joined lines already
        # are (_cell_search_lines), then run each segment through the same
        # heading/line state machine. A plain single-segment <p> (no U+2028/
        # <break/>) yields exactly one segment and behaves as before.
        for segment in _cell_search_lines(child):
            if (is_search_noise_line(segment) or is_ebsco_run_metadata(segment)
                    or is_run_metadata_heading(segment)):
                # A visual dash/underscore ruler, a "Search Date: ..." run
                # note, or search-run metadata (a WoS "Refined by" line, a
                # bare date/date range/timestamp, a CENTRAL issue label) --
                # neither a heading nor a search line; without this, the
                # metadata would be captured as the database heading instead
                # of the real text that precedes it, or would split one
                # strategy into several fragments named after run settings
                # rather than a database.
                continue
            if is_wos_settings_line(segment) and wos_settings_is_metadata(current_lines, in_wos_block):
                # A WoS run-settings line ("Indexes="/"Databases=") that
                # continues the WoS strategy already open (or immediately
                # follows its heading, before any query line) -- metadata,
                # not a heading. See wos_settings_is_metadata's docstring:
                # unlike the checks above, the identical text is NOT
                # unconditional metadata -- when it instead follows unrelated
                # content it falls through to the heading branch below.
                continue
            if is_search_line(segment):
                current_lines.append(segment)
            else:
                # A non-numbered segment is treated as a database heading.
                # in_wos_block is updated only from a heading that does NOT
                # itself look like a query line -- a mis-classified content
                # paragraph (no line number, so it fails is_search_line
                # above) must not overwrite the WoS-block state a genuine
                # heading set moments earlier (real corpus case, PMC9309033:
                # see wos_settings_is_metadata's docstring).
                if not _looks_like_query_line(segment):
                    in_wos_block = "web of science" in segment.lower()
                flush()
                current_lines = []
                current_db = segment
    flush()
    return table_results + results


# Generic column-header words that are not themselves a database name --
# used by the caption-matched body-table pass below to know when a
# _strategies_from_table-assigned "database" is really just a header cell
# ("Search terms", "Searches", ...) that should be replaced by the table's
# own caption instead.
_GENERIC_TABLE_DB_HEADERS = {
    "unknown",
    "search terms",
    "searches",
    "search",
    "search(es)",
    "#",
    "search query",
    "query",
    "number",
    "# searches",
    "most recent queries",
}


def _apply_container_title_to_generic_db(
    results: list[SearchStrategy], container: ET.Element
) -> None:
    """F4: a table-derived strategy whose database is "unknown" (headerless
    table, see :func:`_table_header_and_body`) or a generic column-header
    word (:data:`_GENERIC_TABLE_DB_HEADERS`, e.g. "Searches") carries no real
    database name of its own -- replace it with the enclosing appendix/sec's
    own title, mirroring what the caption-matched body-table pass in
    :func:`_parse_search_strategies` already does with its table's caption.
    No-op when the container itself has no title either (the strategy keeps
    whatever generic name it already had rather than being blanked out)."""
    title = _sec_title(container)
    if not title:
        return
    for strat in results:
        if strat.database.strip().lower() in _GENERIC_TABLE_DB_HEADERS:
            strat.database = title


def _table_wrap_caption_text(table_wrap: ET.Element) -> str:
    """Concatenated raw text of a table-wrap's <label> + <caption> (its own
    direct children only), for matching/display."""
    parts = [
        extract_text(child)
        for child in table_wrap
        if local_name(child) in ("label", "caption")
    ]
    return normalize_whitespace(" ".join(p for p in parts if p))


def _find_caption_search_tables(scope: ET.Element) -> list[ET.Element]:
    """Body ``table-wrap``s whose CAPTION (not any enclosing <sec>/<app>
    title) says it holds the search strategy -- e.g. "Search strategy used
    on 25 August 2017", "Detailed search strategies", "Cochrane librarian
    search strategy for MEDLINE". Part B4: some reviews put the strategy
    here rather than in a titled appendix/sec."""
    return [
        table_wrap
        for table_wrap in iter_local(scope, "table-wrap")
        if "search strateg" in normalize_title(_table_wrap_caption_text(table_wrap))
    ]


# Part D1 heading heuristic: the token list a segment must contain (as a
# word-boundary match, case-insensitive -- unlike _APPENDIX_DB_TOKEN_RE this
# runs against raw, un-normalized segment text such as "ClinicalTrials.gov")
# to be treated as a database/registry heading rather than a query line, when
# there is no numbering at all to key off of. Extends _APPENDIX_DB_TOKENS
# (left unchanged -- it is also used by _find_search_appendices) with a few
# more registry/vendor words that only matter for this narrower heuristic.
_UNNUMBERED_HEADING_EXTRA_TOKENS = (
    "register",
    "registry",
    "who",
    "ovid",
    "ebsco",
    "proquest",
    "cab abstracts",
    "wiley",
)
_UNNUMBERED_HEADING_TOKEN_RE = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(t)
        for t in _APPENDIX_DB_TOKENS + _UNNUMBERED_HEADING_EXTRA_TOKENS
    )
    + r")\b",
    re.IGNORECASE,
)

# Max length for a segment to even be considered a heading candidate -- a
# genuine database/registry heading is a short label ("ICTRP",
# "ClinicalTrials.gov"), never a full sentence that merely happens to mention
# a registry name in passing.
_UNNUMBERED_HEADING_MAX_LEN = 80


def _is_unnumbered_heading(segment: str) -> bool:
    """R2b: only ever consulted AFTER :func:`_looks_like_query_line` has
    already ruled a segment out as query content (see
    :func:`_unnumbered_strategies_from_container`'s segment loop) -- a
    query-looking segment is always a LINE, even when it also contains a
    database token this regex matches and is short enough to qualify here.
    Real case: ``"Scopus TITLE-ABS-KEY ((cancer OR tumor*) AND random*)"``
    contains "Scopus" (a heading token) but its uppercase "OR"/"AND" and
    wildcard mark it unmistakably as content, not a heading -- while a
    genuine heading like ``"MEDLINE, PsycINFO & Global Health (Ovid)"`` or
    ``"Cochrane COVID-19 Study Register (CCSR)"`` carries none of
    :func:`_looks_like_query_line`'s signals (no uppercase boolean operator,
    no wildcard, no genuine field tag, no MeSH reference, no trailing "/")
    and so still reaches this function unopposed.
    """
    return (
        len(segment) <= _UNNUMBERED_HEADING_MAX_LEN
        and bool(_UNNUMBERED_HEADING_TOKEN_RE.search(segment))
    )


# Boolean/proximity operators are matched case-SENSITIVELY: query languages
# uppercase AND/OR/NOT/NEAR/ADJ, ordinary English prose does not (the
# discriminator that lets _looks_like_query_line reject a prose appendix
# whose sentences happen to contain the lowercase words "and"/"or").
_QUERY_OPERATOR_RE = re.compile(r"\b(?:AND|OR|NOT|NEAR|ADJ)\b")
# A ".xx."-style field tag (".tw.", ".mp.", ".ti,ab") -- a dot, one or more
# short comma-separated alpha tags, optionally closed by a trailing dot. The
# tag atom is 2-6 letters, not 1-6: every real Ovid field tag is >=2 letters
# (".tw." ".mp." ".ti,ab" ".kf." ".hw." ".pt." ".ot."), and 1 letter would
# also match the "e.g."/"i.e." abbreviations prose uses (".g." / ".e."),
# letting an ordinary prose sentence containing "e.g." pass this gate.
_QUERY_FIELD_TAG_RE = re.compile(r"\.([a-zA-Z]{2,6}(?:,[a-zA-Z]{2,6})*)\.?")
_QUERY_MESH_RE = re.compile(r"\bmesh\b", re.IGNORECASE)

# R2b companion fix: common internet TLDs coincidentally match the field-tag
# shape too (a dot + 2-6 letters) -- a bare registry/URL-like heading
# segment such as "ClinicalTrials.gov" would otherwise false-positive as
# carrying a ".gov" field tag. This only matters once _looks_like_query_line
# is checked against short heading-CANDIDATE segments too (D1's
# _unnumbered_strategies_from_container, reordered so a query-looking
# segment always wins over the heading heuristic) -- previously a heading
# segment never reached this function at all. :func:`_has_query_field_tag`
# only counts a field-tag match where at least one comma-separated atom is
# NOT a TLD, so ".tw." / ".ti,ab" still match but a bare ".gov"/".com"/...
# does not.
_COMMON_TLDS = frozenset({"gov", "com", "org", "net", "edu", "int", "mil", "co", "uk", "eu"})


def _has_query_field_tag(text: str) -> bool:
    for m in _QUERY_FIELD_TAG_RE.finditer(text):
        atoms = m.group(1).lower().split(",")
        if any(atom not in _COMMON_TLDS for atom in atoms):
            return True
    return False


def _looks_like_query_line(text: str) -> bool:
    """True if ``text`` carries a query-syntax signal rather than reading as
    ordinary prose.

    Discriminators, any one of which is sufficient: a case-sensitive
    boolean/proximity operator (AND/OR/NOT/NEAR/ADJ -- query languages
    uppercase these, prose does not); a wildcard/truncation character (``*``,
    ``$``, ``#``); a ``.xx.``-style field tag (``.tw.``, ``.mp.``,
    ``.ti,ab`` -- excluding a coincidental match on a common internet TLD,
    see :func:`_has_query_field_tag`); a MeSH reference; or a trailing ``/``
    (a bare subject heading with no explode marker, e.g.
    ``"fake-antagonists/"``).

    This is the D1 last-resort-pass quality gate: a flushed strategy is kept
    only if at least one of its lines passes this check, so a genuinely
    unparseable free-text appendix (one plain prose sentence, no query syntax
    at all -- see ``test_unparseable_search_appendix_keeps_actionable_search_warning``)
    is correctly rejected rather than captured as a bogus single-line
    strategy. Also used (R2b) to decide, ahead of the heading heuristic,
    whether a short segment that happens to also contain a database token is
    really a heading or really a query line.
    """
    if _QUERY_OPERATOR_RE.search(text):
        return True
    if any(ch in text for ch in ("*", "$", "#")):
        return True
    if _has_query_field_tag(text):
        return True
    if _QUERY_MESH_RE.search(text):
        return True
    return text.rstrip().endswith("/")


def _unnumbered_strategies_from_container(container: ET.Element) -> list[SearchStrategy]:
    """D1 last resort: some genuine search appendices carry NO numbered lines
    at all -- a trial-registry appendix listing one bare query term per <p>
    under a heading like "ICTRP"/"ClinicalTrials.gov", or a single-string
    per-database search (e.g. ``Scopus TITLE-ABS-KEY (("fake" OR sham*) AND
    (random*))``). Only ever called when the numbered passes above found
    nothing, so a normally-numbered appendix is never touched by this.

    Mirrors ``_strategies_from_container``'s flat ``<p>``-walk -- same segment
    production (``_cell_search_lines`` for U+2028/<break/>-joined blobs,
    ``_ordered_list_lines`` for JATS ordered lists) -- but a segment's role is
    decided by the heading heuristic (:func:`_is_unnumbered_heading`) rather
    than :func:`~cochrane_bench.text_utils.is_search_line`, since there is no
    line number to key off of here. A flushed strategy survives only if at
    least one of its lines looks like a genuine query
    (:func:`_looks_like_query_line`).
    """
    results: list[SearchStrategy] = []
    current_db: Optional[str] = None
    current_lines: list[str] = []
    # See _strategies_from_container's flat walk for what this tracks and
    # why. Every heading assignment in THIS loop is reached only via the
    # `_is_unnumbered_heading` branch below, which is only ever checked
    # after `_looks_like_query_line` has already returned False for the
    # same segment -- so, unlike the flat walk, every heading set here is
    # already guaranteed "trustworthy" and can update in_wos_block
    # unconditionally.
    in_wos_block = False

    def flush() -> None:
        if current_lines and any(_looks_like_query_line(ln) for ln in current_lines):
            results.append(
                SearchStrategy(
                    database=current_db or _sec_title(container) or "unknown",
                    lines=list(current_lines),
                    raw_text="\n".join(current_lines),
                )
            )

    for child in container:
        name = local_name(child)
        if name in ("title", "label"):
            continue
        list_elem: Optional[ET.Element] = child if name == "list" else next(
            (c for c in child if local_name(c) == "list"), None
        )
        if list_elem is not None and (list_elem.get("list-type") or "") == "order":
            current_lines.extend(_ordered_list_lines(list_elem))
            continue
        if name != "p":
            continue
        # P3: same guard as _strategies_from_container's flat walk -- a
        # direct <p> child wrapping a table-wrap/table would otherwise
        # collapse to a bogus heading/line via _cell_search_lines.
        if any(local_name(e) in ("table-wrap", "table") for e in child.iter()):
            continue
        for segment in _cell_search_lines(child):
            if is_search_noise_line(segment) or is_run_metadata_heading(segment):
                continue
            if is_wos_settings_line(segment) and wos_settings_is_metadata(current_lines, in_wos_block):
                # See _strategies_from_container's flat walk for why this is
                # NOT folded into the unconditional check above.
                continue
            # R2b: query content wins over the heading heuristic -- checked
            # FIRST, not after, so a single-line "<database> <query>" shape
            # (e.g. "Scopus TITLE-ABS-KEY ((cancer OR tumor*) AND random*)")
            # is never misread as a bare database heading just because it
            # also contains a token _is_unnumbered_heading matches. See
            # _is_unnumbered_heading's docstring for why a genuine heading
            # is unaffected by this ordering.
            if _looks_like_query_line(segment):
                current_lines.append(segment)
            elif _is_unnumbered_heading(segment):
                flush()
                current_lines = []
                current_db = segment
                in_wos_block = "web of science" in segment.lower()
            else:
                current_lines.append(segment)
    flush()
    return results


def _has_unmatched_query_evidence(
    scope: ET.Element, containers: list[ET.Element]
) -> bool:
    """R2a: ``containers`` being empty only means the TITLE-matching
    heuristic in :func:`_find_search_appendices` failed to recognise a
    container -- e.g. an app titled "Appendix 1. BIOSIS" ("biosis" is not
    in :data:`_APPENDIX_DB_TOKENS`). That is NOT evidence the search
    strategy is absent from the XML; a title-wording gap should never be
    allowed to look identical to a genuinely unpublished search strategy,
    or new database names / title phrasings will keep silently vanishing
    from the actionable quality-report bucket forever.

    Scans every ``<app>``/``<sec>`` NOT already in ``containers`` for
    query-like numbered lines: a ``<p>`` whose text passes BOTH
    :func:`is_search_line` AND :func:`_looks_like_query_line`. The
    conjunction is the precision guard -- a risk-of-bias appendix's
    numbered list ("1. Random sequence generation (selection bias)")
    passes ``is_search_line`` alone but carries no query syntax, and must
    NOT keep the review actionable. If any single unmatched element
    carries >=2 such lines, that element is itself strong evidence of a
    missed search container.
    """
    excluded = set(containers)
    for tag in ("app", "sec"):
        for elem in iter_local(scope, tag):
            if elem in excluded:
                continue
            count = 0
            for p in iter_local(elem, "p"):
                text = extract_text(p)
                if is_search_line(text) and _looks_like_query_line(text):
                    count += 1
                    if count >= 2:
                        return True
    return False


def _parse_search_strategies(
    scope: ET.Element, warnings: list[str]
) -> list[SearchStrategy]:
    strategies: list[SearchStrategy] = []
    containers = _find_search_appendices(scope)
    for container in containers:
        strategies.extend(_strategies_from_container(container))

    # Part B4: only consulted when the appendix-container pass above found
    # nothing -- a review already served by its appendices must never get
    # strategies duplicated from a coincidentally-captioned table elsewhere
    # in the document.
    caption_tables: list[ET.Element] = []
    if not strategies:
        caption_tables = _find_caption_search_tables(scope)
        for table_wrap in caption_tables:
            caption_text = _table_wrap_caption_text(table_wrap)
            for strat in _strategies_from_table(table_wrap):
                if caption_text and strat.database.strip().lower() in _GENERIC_TABLE_DB_HEADERS:
                    strat.database = caption_text
                strategies.append(strat)

    # Part D1: last resort for a genuine search appendix with NO numbered
    # lines at all -- only consulted when a titled appendix/sec container DOES
    # exist (``containers`` non-empty) but produced nothing numbered, so a
    # review with no search structure whatsoever still falls through to the
    # informative `search-unpublished:` warning below rather than this pass
    # inventing structure from nothing.
    if not strategies and containers:
        for container in containers:
            strategies.extend(_unnumbered_strategies_from_container(container))

    # P2c: a final, source-agnostic safety net -- a strategy whose non-empty
    # lines are (>=80%) pure-numeric hit counts is not a query, however it
    # got here (a flat-appendix strategy that collapsed to one count line,
    # e.g. PMC11064768's "Appendix 5 ... Epistemonikos"; a table's lone
    # surviving count column, e.g. PMC11998976). Filtering here, once, after
    # every pass above has run, catches every path that can produce one
    # rather than duplicating the check per pass. Must run BEFORE the
    # empty-check below: a review left with only junk after this filter
    # needs to fall into the `search:`/`search-unpublished:` warning bucket,
    # not silently report a false "found strategies" result.
    strategies = [s for s in strategies if not is_hit_count_lines(s.lines)]

    if not strategies:
        if not containers and not caption_tables:
            # No RECOGNIZED candidate structure -- neither a titled
            # appendix/sec nor a captioned table matched. That is not the
            # same claim as "no search structure exists in the XML": the
            # title-matching heuristic in _find_search_appendices can miss a
            # genuine appendix (an unrecognized database name or title
            # wording, e.g. "Appendix 1. BIOSIS"). R2a: before settling for
            # the informative search-unpublished: message, scan every
            # unrecognized app/sec for query-like numbered lines -- their
            # presence is itself evidence of a missed container, not of an
            # absent strategy, and must stay in the actionable `search:`
            # bucket so new DB names / title wordings keep surfacing in the
            # quality report instead of silently vanishing.
            if _has_unmatched_query_evidence(scope, containers):
                warnings.append(
                    "search: query-like numbered lines found outside any "
                    "recognized search container"
                )
            else:
                # Genuinely no candidate structure and no unrecognized
                # query-like content either -- the strategy is not in this
                # XML. Informative (eval/quality.py's
                # INFORMATIVE_WARNING_PREFIXES), distinct from the case
                # below where something was found but could not be parsed.
                warnings.append(
                    "search-unpublished: no search-strategy appendix or table in the XML"
                )
        else:
            warnings.append("search: no line-numbered search strategies found")
    return strategies


def _parse_search_methods_text(body: ET.Element) -> str:
    secs = _find_secs_matching(
        body,
        "search methods for identification",
        "search methods",
        "electronic searches",
    )
    if not secs:
        return ""
    # Prefer the top-level "Search methods..." section; take its deep prose.
    return _sec_prose_deep(secs[0])


def _parse_objectives(body: ET.Element) -> str:
    secs = _find_secs_matching(body, "objectives")
    if not secs:
        return ""
    return _sec_prose_deep(secs[0])


# ---------------------------------------------------------------------------
# Task 2/3: included / excluded / awaiting study references
# ---------------------------------------------------------------------------
_CATEGORY_PATTERNS = {
    "included": ("studies included in this review", "included studies"),
    "excluded": ("studies excluded from this review", "excluded studies"),
    "awaiting": (
        "studies awaiting",
        "awaiting assessment",
        "awaiting classification",
        "ongoing studies",
    ),
}

# Overview-of-reviews articles (article_type == "overview") categorize their
# reference lists by *Cochrane review*, not by primary study, e.g.
# "References to included reviews" rather than "...studies included in this
# review". Substrings here never collide with _CATEGORY_PATTERNS above
# ("included reviews" is not a substring of "included studies" or vice versa).
_REVIEW_CATEGORY_PATTERNS = {
    "included_reviews": ("references to included reviews", "included reviews"),
    "excluded_reviews": ("references to excluded reviews", "excluded reviews"),
}


def _pub_ids(study_ref_list: ET.Element, id_type: str) -> list[str]:
    out: list[str] = []
    for pid in iter_local(study_ref_list, "pub-id"):
        if (pid.get("pub-id-type") or "").lower() == id_type:
            val = extract_text(pid)
            if val and val not in out:
                out.append(val)
    return out


def _study_from_ref_list(study_ref_list: ET.Element) -> StudyReference:
    raw_title = _sec_title(study_ref_list)
    study_id = strip_study_id_suffix(raw_title) or raw_title or "unknown"
    citation = ""
    for mc in iter_local(study_ref_list, "mixed-citation"):
        citation = extract_text(mc)
        break
    if not citation:
        for ec in iter_local(study_ref_list, "element-citation"):
            citation = extract_text(ec)
            break
    return StudyReference(
        study_id=study_id,
        ref_id=study_ref_list.get("id") or "",
        pmids=_pub_ids(study_ref_list, "pmid"),
        dois=_pub_ids(study_ref_list, "doi"),
        raw_citation=citation,
    )


def _study_from_bare_ref(ref: ET.Element) -> StudyReference:
    """Build a StudyReference from a bare ``<ref>`` that sits *directly* under
    a categorized ref-list, i.e. one ``<ref>`` per study with no per-study
    nested ``<ref-list>``/``<title>`` naming it (e.g. PMC6555588/CD009593,
    PMC4916932/CD011420 -- ``_WIDE_TABLE_XREF_TYPES`` handles the
    Characteristics-table side of this same shape, see
    ``test_characteristics_excluded_wide_table_bibr_xref``).

    There is no study label on the ``<ref>`` itself, so it's reconstructed as
    "Surname Year" from the citation's first author + publication year --
    this is the same convention Cochrane uses for the anchor text a
    Characteristics-table xref carries for the same ``rid`` (verified against
    the real corpus: e.g. "Achkar 2011"), so it lines up with
    ``characteristics_excluded``/``characteristics_included`` study_ids in the
    common case. It can collide when the same first author has more than one
    citation in the same year (Cochrane then disambiguates with an "a"/"b"
    suffix that only appears in the Characteristics caption, not on the
    ``<ref>``) -- a cosmetic label imperfection, not a PMID loss."""
    citation = ""
    cite_elem = next(iter_local(ref, "mixed-citation"), None)
    if cite_elem is None:
        cite_elem = next(iter_local(ref, "element-citation"), None)
    if cite_elem is not None:
        citation = extract_text(cite_elem)
    surname = ""
    year = ""
    if cite_elem is not None:
        name = next(iter_local(cite_elem, "name"), None)
        if name is not None:
            surname_elem = next(
                (c for c in name if local_name(c) == "surname"), None
            )
            surname = extract_text(surname_elem) if surname_elem is not None else ""
        year_elem = next(iter_local(cite_elem, "year"), None)
        year = extract_text(year_elem) if year_elem is not None else ""
    study_id = normalize_whitespace(f"{surname} {year}") or "unknown"
    return StudyReference(
        study_id=study_id,
        ref_id=ref.get("id") or "",
        pmids=_pub_ids(ref, "pmid"),
        dois=_pub_ids(ref, "doi"),
        raw_citation=citation,
    )


def _categorize_ref_list(
    title_norm: str, patterns: dict[str, tuple[str, ...]]
) -> Optional[str]:
    for category, pats in patterns.items():
        if any(p in title_norm for p in pats):
            return category
    return None


def _ref_lists_by_category(
    scope: ET.Element, patterns: dict[str, tuple[str, ...]]
) -> dict[str, list[StudyReference]]:
    """Bucket every categorized ``ref-list`` in ``scope`` by title match.

    ``scope`` must include ``<back>`` -- the categorized ref-lists (studies or
    reviews) live there in real Cochrane JATS, not under ``<body>``.
    """
    buckets: dict[str, list[StudyReference]] = {cat: [] for cat in patterns}
    for ref_list in iter_local(scope, "ref-list"):
        category = _categorize_ref_list(_sec_title_norm(ref_list), patterns)
        if category is None:
            continue
        # Studies/reviews are usually the *direct* nested ref-lists (one per
        # entry, each with its own <title> naming the study).
        entry_lists = [c for c in ref_list if local_name(c) == "ref-list"]
        if entry_lists:
            for sl in entry_lists:
                buckets[category].append(_study_from_ref_list(sl))
            continue
        # Fallback shape (6 reviews at NC scale, e.g. PMC6555588/CD009593):
        # the categorized ref-list has no nested per-study <ref-list> at all,
        # just bare <ref> children directly -- without this branch every PMID
        # in the category is silently dropped (entry_lists is empty, so the
        # primary loop above finds nothing to bucket).
        bare_refs = [c for c in ref_list if local_name(c) == "ref"]
        for r in bare_refs:
            buckets[category].append(_study_from_bare_ref(r))
    return buckets


def _parse_study_references(
    scope: ET.Element,
) -> tuple[list[StudyReference], list[StudyReference], list[StudyReference]]:
    buckets = _ref_lists_by_category(scope, _CATEGORY_PATTERNS)
    return buckets["included"], buckets["excluded"], buckets["awaiting"]


def _parse_review_references(
    scope: ET.Element,
) -> tuple[list[StudyReference], list[StudyReference]]:
    """Overview-of-reviews articles: ``References to included/excluded
    reviews``. The "included" unit here is a Cochrane review, not a primary
    study -- kept separate from ``_parse_study_references`` output."""
    buckets = _ref_lists_by_category(scope, _REVIEW_CATEGORY_PATTERNS)
    return buckets["included_reviews"], buckets["excluded_reviews"]


# ---------------------------------------------------------------------------
# Task 3: characteristics-of-studies tables
# ---------------------------------------------------------------------------
def _row_cells(tr: ET.Element) -> list[str]:
    return [
        extract_text(cell)
        for cell in tr
        if local_name(cell) in ("td", "th")
    ]


def _caption_study_id_and_ref_id(table_wrap: ET.Element) -> tuple[str, str]:
    """Study label AND the ref-list ``rid`` a table-wrap's own ``<caption>``
    names, if any -- the PRIMARY path (a) for joining a Characteristics-of-
    included-studies row back to its ``StudyReference`` (see
    ``_resolve_missing_included_ref_ids`` for the fallback path (b) used only
    when this returns no rid at all). Verified against the real corpus
    (issue: study-identity linkage): of 12,560 included Characteristics rows,
    86.8% carry a caption ``<xref>`` here, and every one of those rids
    resolves to a real included ``StudyReference`` -- so, unlike path (b),
    this path needs no ambiguity check of its own; the caller is free to
    trust whatever rid comes back.

    Mirrors ``_parse_excluded_wide_table``'s own xref extraction in spirit
    (same "prefer the xref, fall back to plain text" shape) but reads a
    *vertical* per-study ``<table-wrap><caption>``, not a wide table's row
    cell, so it lives here rather than being shared with that function."""
    for cap in iter_local(table_wrap, "caption"):
        # Prefer an <xref> inside the caption title.
        for xref in iter_local(cap, "xref"):
            txt = extract_text(xref)
            if txt:
                return strip_study_id_suffix(txt), (xref.get("rid") or "")
        txt = extract_text(cap)
        if txt:
            return strip_study_id_suffix(txt), ""
    # Fallback: a <label> on the table-wrap (never carries an xref/rid).
    for lab in table_wrap:
        if local_name(lab) == "label":
            return strip_study_id_suffix(extract_text(lab)), ""
    return "", ""


def _has_characteristics_field(fields: dict[str, str], kind: str) -> bool:
    """Does this table's first-column labels look like a per-study
    Characteristics table (as opposed to some other descriptive table that
    happens to sit under the same section)?

    A genuine *included*-studies table carries at least one standard field
    (Methods/Participants/Interventions/Outcomes/Notes); a genuine *excluded*-
    studies table carries a "Reason for exclusion" field. Wide summary tables
    that list studies as columns (e.g. "Details of study participants ...") have
    neither -- their row labels are study names -- so they are rejected. Verified
    on the cc-by corpus: 267/267 real included rows carry a standard field; the
    one non-study table that previously leaked through does not (see
    docs/REMAINING_WORK.md §4)."""
    if kind == "included":
        return any(k in _CHAR_FIELD_MAP for k in fields)
    return any("exclusion" in k for k in fields)


def _row_from_table_wrap(
    table_wrap: ET.Element, kind: str
) -> Optional[CharacteristicsRow]:
    study_id, caption_ref_id = _caption_study_id_and_ref_id(table_wrap)
    fields: dict[str, str] = {}
    for tr in iter_local(table_wrap, "tr"):
        cells = _row_cells(tr)
        if len(cells) < 2:
            continue
        key = normalize_title(cells[0])
        value = cells[1]
        if not key:
            continue
        fields[key] = value

    if not study_id and not fields:
        return None
    # Reject tables that aren't per-study Characteristics tables (a descriptive
    # summary table nested in the same section would otherwise be captured as a
    # bogus study row and break study-id reconciliation).
    if not _has_characteristics_field(fields, kind):
        return None
    if not study_id:
        study_id = "unknown"

    # ref_id is populated for INCLUDED rows only (path (a); see
    # _resolve_missing_included_ref_ids for the fallback path (b)) -- the
    # excluded side keeps its pre-existing behaviour unchanged (ref_id stays
    # "" for a vertical/captioned excluded table-wrap; only
    # _parse_excluded_wide_table's uncaptioned wide-table shape ever sets it).
    row = CharacteristicsRow(
        study_id=study_id,
        ref_id=caption_ref_id if kind == "included" else "",
        raw_fields=fields,
    )
    for key, value in fields.items():
        attr = _CHAR_FIELD_MAP.get(key)
        if attr:
            setattr(row, attr, value)
    return row


_WIDE_TABLE_XREF_TYPES = ("ref-list", "bibr")


def _parse_excluded_wide_table(scope: ET.Element) -> list[CharacteristicsRow]:
    """Fallback for the "wide" excluded-studies table shape.

    ~280 of 531 parsed reviews (2016-2025 era) carry the Characteristics-of-
    excluded-studies section as ONE wide table (Study | Reason for exclusion,
    one row per study, no per-study ``<caption>``) rather than one
    ``<table-wrap>`` per study captioned with the study id (the shape
    ``_row_from_table_wrap`` handles). In this shape the "Study" cell is
    usually an ``<xref>`` pointing at the study's citation ``id`` in ``<back>``
    -- that ``rid`` becomes ``CharacteristicsRow.ref_id`` so a later chunk can
    join it back to the matching ``StudyReference.ref_id``. The xref's
    ``ref-type`` varies across the corpus: ``"ref-list"`` when it points at a
    nested ``<ref-list>`` (e.g. PMC10011873/CD015333), ``"bibr"`` when it points
    at a bare ``<ref>`` in ``<back>`` (e.g. PMC4916932/CD011420) -- both are
    accepted here. Some reviews carry no xref at all, just plain study-name
    text in cell 0 (e.g. PMC4981642) -- those rows are still captured with
    ``ref_id=""`` since the reason text is real data worth keeping even when it
    can't be joined to a PMID.

    Table rows are found via ``<tr>`` regardless of ``<thead>``/``<tbody>``
    nesting (``iter_local`` already walks all descendants). The header row is
    identified by tag, not by xref-presence: a row is a header iff any of its
    cells is a ``<th>`` (this holds even when there is no ``<thead>`` wrapper
    at all, e.g. PMC4981642, whose header row's cells are still ``<th>``
    inside a bare ``<tbody>``) -- this must not rely on "no xref" as a header
    signal, since legitimate no-xref data rows (case above) would then be
    mistaken for the header.

    A ``<table-wrap>`` carrying its own ``<caption>`` is the *vertical*
    per-study shape ``_row_from_table_wrap`` already handles (the caption names
    the single study the table-wrap describes) -- e.g. a single ``<tr><td>Reason
    for exclusion</td><td>...</td></tr>`` row with no xref at all, which would
    otherwise be misread here as a no-xref *data row* whose "study" is the
    literal field name "Reason for exclusion". Skipping captioned table-wraps
    keeps this function scoped to the wide, uncaptioned, one-table-many-studies
    shape it is meant for, so callers can safely run it unconditionally and
    merge rather than gating on "vertical found nothing".
    """
    rows: list[CharacteristicsRow] = []
    for sec in _find_secs_matching(scope, "characteristics of excluded studies"):
        for table_wrap in iter_local(sec, "table-wrap"):
            if any(True for _ in iter_local(table_wrap, "caption")):
                continue
            for tr in iter_local(table_wrap, "tr"):
                cells = [c for c in tr if local_name(c) in ("td", "th")]
                if len(cells) != 2:
                    continue
                if any(local_name(c) == "th" for c in cells):
                    # Header row (whether or not it sits in a <thead>).
                    continue
                cell0, cell1 = cells
                xref = next(
                    (
                        x
                        for x in iter_local(cell0, "xref")
                        if (x.get("ref-type") or "") in _WIDE_TABLE_XREF_TYPES
                    ),
                    None,
                )
                if xref is not None:
                    xref_text = extract_text(xref)
                    cell0_text = extract_text(cell0)
                    study_id = strip_study_id_suffix(xref_text or cell0_text)
                    ref_id = xref.get("rid") or ""
                else:
                    study_id = strip_study_id_suffix(extract_text(cell0))
                    ref_id = ""
                if not study_id:
                    continue
                rows.append(
                    CharacteristicsRow(
                        study_id=study_id,
                        ref_id=ref_id,
                        raw_fields={"reason for exclusion": extract_text(cell1)},
                    )
                )
    return rows


def _bibr_xref_text_index(scope: ET.Element) -> dict[str, set[str]]:
    """Document-wide index, ``study_key(xref text) -> {rid, ...}``, built from
    every ``<xref ref-type="bibr">`` anywhere in ``scope`` (prose citations in
    the review body included, not just table captions).

    Feeds ONLY the fallback path (b) in ``_resolve_missing_included_ref_ids``:
    when a Characteristics-of-included-studies row's own ``<caption>`` carries
    no xref at all (so path (a), ``_caption_study_id_and_ref_id``, resolved no
    rid), the review's prose sometimes cites the same study by the identical
    label elsewhere -- e.g. ``"...consistent with (<xref rid="...">RV1 Anh
    2011‐PHL</xref>)..."`` -- and that citation's rid is the study's real
    ref-list id. A label can map to more than one distinct rid here (a generic
    or reused label, or simply because most of the document's ``bibr`` xrefs
    have nothing to do with the Characteristics section at all); the caller,
    not this function, decides whether that ambiguity is safe to resolve."""
    index: dict[str, set[str]] = {}
    for xref in iter_local(scope, "xref"):
        if (xref.get("ref-type") or "") != "bibr":
            continue
        rid = xref.get("rid") or ""
        if not rid:
            continue
        key = study_key(extract_text(xref))
        if not key:
            continue
        index.setdefault(key, set()).add(rid)
    return index


def _resolve_missing_included_ref_ids(
    scope: ET.Element,
    rows: list[CharacteristicsRow],
    included_refs: list[StudyReference],
) -> None:
    """Fallback path (b) for joining a Characteristics-of-included-studies row
    to its ``StudyReference`` when path (a) (the row's own caption ``<xref>``,
    see ``_caption_study_id_and_ref_id``) found none -- 25 rows at cc-by-nc
    scale (PMC4916932, PMC6513199, PMC6555588), against 10,908 already
    resolved by path (a) alone.

    Looks the row's ``study_key(study_id)`` up in ``_bibr_xref_text_index``
    (a document-wide map of prose ``bibr`` citations to their rid), then
    keeps only the candidate rids that are real included-study ref-ids
    (``StudyReference.ref_id``, from the SAME review's ref-list). Adopted
    ONLY when that intersection has exactly one member -- i.e. the label
    resolves, on this review's own ref-list, to exactly one study. Zero
    matches (nothing citable found) or more than one (an ambiguous/reused
    label) are both left unresolved rather than guessed; measured against the
    real corpus this fallback never actually hits the ambiguous case, but the
    guard exists because nothing here rules it out for an unseen review.

    Mutates ``rows`` in place (sets ``ref_id`` on the rows that resolve);
    rows that already carry a path-(a) ``ref_id`` are left untouched."""
    missing = [r for r in rows if not r.ref_id]
    if not missing:
        return
    valid_ref_ids = {s.ref_id for s in included_refs if s.ref_id}
    if not valid_ref_ids:
        return
    index = _bibr_xref_text_index(scope)
    for row in missing:
        key = study_key(row.study_id)
        if not key:
            continue
        candidates = index.get(key, set()) & valid_ref_ids
        if len(candidates) == 1:
            row.ref_id = next(iter(candidates))


def _parse_characteristics(
    scope: ET.Element,
    kind: str,
    warnings: list[str],
    included_refs: Optional[list[StudyReference]] = None,
) -> list[CharacteristicsRow]:
    """kind: 'included' | 'excluded'. ``scope`` must include ``<back>`` -- the
    Characteristics-of-studies sections live there in real Cochrane JATS.
    ``included_refs`` (the review's own ``References to studies included in
    this review`` list) is used only when ``kind == "included"``, to drive the
    fallback ref_id join in ``_resolve_missing_included_ref_ids`` -- callers
    scoring/parsing the excluded side may omit it."""
    pattern = (
        "characteristics of included studies"
        if kind == "included"
        else "characteristics of excluded studies"
    )
    secs = _find_secs_matching(scope, pattern)
    rows: list[CharacteristicsRow] = []
    seen: set[str] = set()
    for sec in secs:
        for table_wrap in iter_local(sec, "table-wrap"):
            row = _row_from_table_wrap(table_wrap, kind)
            if row is None:
                continue
            if row.study_id in seen:
                continue
            seen.add(row.study_id)
            rows.append(row)
    if kind == "excluded":
        # Always compute the wide single-table shape too (see
        # _parse_excluded_wide_table) and merge it in rather than gating it on
        # "vertical found zero rows": a single accidentally-matched vertical
        # table should not be able to suppress every valid wide row in the
        # section. Vertical wins on a study_id collision (the two shapes are
        # mutually exclusive per-review in the current corpus, so this is just
        # a safe tie-break, not an expected occurrence).
        wide_rows = _parse_excluded_wide_table(scope)
        merged = [r for r in wide_rows if r.study_id not in seen]
        if merged:
            rows = rows + merged
            warnings.append(
                "characteristics_excluded: parsed via wide single-table "
                f"fallback ({len(merged)} rows)"
            )
    elif included_refs:
        _resolve_missing_included_ref_ids(scope, rows, included_refs)
    return rows


def _reconcile_study_ids(
    included: list[StudyReference],
    characteristics: list[CharacteristicsRow],
    warnings: list[str],
) -> None:
    """Cross-check the ``References to included studies`` list against the
    ``Characteristics of included studies`` tables (guide §7.3).

    Both sections should describe the *same* set of studies; a study present in
    one but not the other usually signals a parse miss (a caption whose study-id
    didn't match its ref-list entry, a merged/spanning table cell, etc.) rather
    than a real asymmetry. Mismatches are recorded in ``parse_warnings`` so a
    validator can spot-check, but never treated as fatal. Matching tolerates the
    registry-id suffix convention, plus four further real-corpus cosmetic
    mismatch patterns, via
    :func:`~cochrane_bench.text_utils.keys_reconcile_loose`:

    * a trailing single-letter year suffix (``"drain 2014"`` vs
      ``"drain 2014a"`` -- one reference covering several per-site
      Characteristics tables)
    * diacritics (``"peñata 2016"`` vs ``"penata 2016"``)
    * a leading surname particle dropped on one side (``"van rie 2013"`` vs
      ``"rie 2013"``)
    * an inserted middle initial (``"kim ch 2015"`` vs ``"kim 2015"``)

    This looseness exists only to keep the actionable ``reconcile:`` bucket to
    genuine mismatches (year typos, sponsor-form rewrites, prefixed captions
    -- these stay warned, and rightly so, since only a human validator can
    resolve them). Task 2 gold matching deliberately stays on the strict
    :func:`~cochrane_bench.text_utils.keys_reconcile` -- this loosened
    comparison is for warning triage only and must never leak into gold.
    Only runs when *both* sections were populated -- the wholly-empty cases
    are already covered by the dedicated "no included studies"/"no ... tables
    parsed" warnings.
    """
    if not included or not characteristics:
        return
    ref_keys = {study_key(s.study_id) for s in included if s.study_id}
    char_keys = {study_key(r.study_id) for r in characteristics if r.study_id}
    ref_keys.discard("")
    char_keys.discard("")
    only_ref = {
        rk
        for rk in ref_keys
        if not any(keys_reconcile_loose(rk, ck) for ck in char_keys)
    }
    only_char = {
        ck
        for ck in char_keys
        if not any(keys_reconcile_loose(ck, rk) for rk in ref_keys)
    }
    if only_ref:
        warnings.append(
            "reconcile: "
            f"{len(only_ref)} included study(ies) have no Characteristics table"
        )
    if only_char:
        warnings.append(
            "reconcile: "
            f"{len(only_char)} Characteristics table(s) have no included-study ref"
        )


def derive_included_from_characteristics(review: ReviewDocument) -> ReviewDocument:
    """Treat Characteristics-of-included-studies rows as the included studies
    when no categorized included-studies ref-list was parsed.

    A subset of Cochrane reviews (an older/alternate JATS template, and the
    2024+ reviews whose tables are externalized to Supplementary Material) carry
    a single flat ``<ref-list>`` with no "References to studies included in this
    review" categorization -- so ``_parse_study_references`` finds nothing --
    even though their ``Characteristics of included studies`` tables *are* the
    included studies. Discovered at NC scale: 35/463 reviews, exactly the gap
    between ``with_characteristics`` and ``with_included_studies`` (see
    docs/REMAINING_WORK.md §2/§4).

    When that shape is detected, derive study-id-only ``StudyReference``s from
    the Characteristics rows so ``included_studies``, article-type detection, and
    coverage reflect reality. No PMIDs/DOIs are attached -- the flat ref-list
    does not key citations to studies, so Task 2 stays honestly empty for these.
    A ``studies-derived:`` provenance warning replaces the now-false
    ``studies: no included studies`` warning so validators can spot-check.
    Idempotent (returns early once ``included_studies`` is populated); mutates
    and returns ``review``."""
    if review.article_type in ("protocol", "overview", "non-review"):
        return review
    if review.included_studies or not review.characteristics_included:
        return review
    review.included_studies = [
        StudyReference(study_id=row.study_id)
        for row in review.characteristics_included
        if row.study_id
    ]
    if not review.included_studies:
        return review
    # The included studies are now known: a review misfiled as "unknown" (its
    # article-type detection ran with has_included=False) is a systematic review.
    if review.article_type == "unknown":
        review.article_type = "systematic-review"
    review.parse_warnings = [
        w for w in review.parse_warnings if not w.startswith("studies: no included studies")
    ]
    review.parse_warnings.append(
        f"studies-derived: {len(review.included_studies)} included studies taken "
        "from Characteristics tables (flat/absent ref-list)"
    )
    return review


def _salvage_legacy_flat_ref_pmids(doc: ReviewDocument, scope: ET.Element) -> ReviewDocument:
    """Narrow, purely-offline salvage for the one known review shape with NO
    categorized ref-list at all (PMC4981642): a single flat
    ``<ref-list><title>References</title>`` holding every citation the
    review makes, uncategorized. ``derive_included_from_characteristics``
    (called just before this) already recovered the included study_ids from
    the Characteristics tables, but with no PMIDs attached -- the flat
    ref-list has no per-study grouping to key citations to studies. This
    reconstructs each flat ``<ref>``'s "Surname Year" study label via
    ``_study_from_bare_ref`` (the exact same convention already used for the
    categorized bare-``<ref>`` shape elsewhere in this file) and attaches a
    PMID only on a global, exact, one-to-one match -- never guessed.

    Deliberately NOT "any uncategorized flat ref-list": that would also
    catch "Additional references"/background/methodology lists elsewhere in
    the corpus (see ``_EXCLUDED_PMCIDS``/PMC10495240 below for exactly the
    false-positive class this guards against). ALL of the following must
    hold, or this is a no-op:

    1. ``doc.included_studies`` is non-empty and purely
       characteristics-derived: a ``"studies-derived:"`` provenance warning
       fired (the exact marker ``derive_included_from_characteristics``
       appends) and every entry's ``pmids`` is still empty.
    2. ``doc.excluded_studies == []`` -- no categorized ref-list of ANY kind
       exists. A review with a real excluded-side ref-list but a missing
       included one is a different, already-handled shape, not this one.
    3. Exactly one ``<ref-list>`` in ``scope`` whose title normalizes to
       EXACTLY ``"references"`` (``_sec_title_norm`` already
       lowercases/dash-folds/trims) -- not a substring/contains check, so
       "additional references" / "references to included studies" never
       match.

    Recovery itself is global one-to-one: every direct ``<ref>`` child of
    that one ref-list is reconstructed and grouped by
    ``text_utils.study_key()``; only a group of size exactly 1 with at least
    one embedded PMID is attached to the matching (still-empty-pmids)
    included study. A key with zero matches, more than one candidate (e.g.
    two different citations both reconstructing to the same "Surname Year"),
    or a unique match with no PMID at all is left untouched.
    """
    if not doc.included_studies:
        return doc
    if doc.excluded_studies:
        return doc
    if not any(w.startswith("studies-derived:") for w in doc.parse_warnings):
        return doc
    if any(s.pmids for s in doc.included_studies):
        return doc

    matching_ref_lists = [
        rl for rl in iter_local(scope, "ref-list") if _sec_title_norm(rl) == "references"
    ]
    if len(matching_ref_lists) != 1:
        return doc

    bare_refs = [c for c in matching_ref_lists[0] if local_name(c) == "ref"]
    if not bare_refs:
        return doc

    groups: dict[str, list[StudyReference]] = {}
    for ref in bare_refs:
        flat_study = _study_from_bare_ref(ref)
        groups.setdefault(study_key(flat_study.study_id), []).append(flat_study)

    recovered = 0
    for cs in doc.included_studies:
        if cs.pmids:
            continue
        candidates = groups.get(study_key(cs.study_id), [])
        if len(candidates) != 1:
            continue  # zero or ambiguous (>1) matches -- never guess
        match = candidates[0]
        if not match.pmids:
            continue
        cs.pmids = list(match.pmids)
        if match.dois:
            cs.dois = list(match.dois)
        recovered += 1

    if recovered:
        doc.parse_warnings.append(
            f"legacy-flat-ref-salvage: {recovered} included studies recovered PMIDs "
            "from an uncategorized flat ref-list"
        )
    return doc


# The one known component-network-meta-analysis review (PMC10495240 / CD015226)
# carries NO categorized included-studies list in its JATS at all -- the only
# ref-list present is "Additional references" (48 background/methodology entries:
# software, guidelines, the Cochrane Handbook, and other Cochrane reviews this
# NMA synthesizes -- see ``test_additional_references_ignored``, which guards
# against ever recovering those as studies). Its abstract reports 332 included
# RCTs that are simply not enumerated in the ref-list (unrecoverable from this
# XML). Per docs/DECISIONS_NEEDED20260709.md decision 1 (option D) the owner
# chose to EXCLUDE it from the corpus rather than fabricate or hand-key studies.
#
# Reviews deliberately excluded from the benchmark corpus by owner decision
# (docs/DECISIONS_NEEDED20260709.md decision 1 -> option D). They stay in the
# manifest and parsed store for provenance/reproducibility, but are marked
# ``article_type == "excluded"`` so build_gold drops them from every task and the
# parse-quality report leaves them out of the corpus counts. Keyed PMCID -> why.
_EXCLUDED_PMCIDS = {
    "PMC10495240": (
        "component network meta-analysis; the ~332 included RCTs are not "
        "enumerated in the JATS (its only ref-list is a mixed 'Additional "
        "references' list of software/handbook/guideline/related-review "
        "citations), so no reliable included-studies gold can be derived"
    ),
}


def _apply_corpus_exclusion(review: ReviewDocument) -> ReviewDocument:
    """Mark an owner-excluded review (:data:`_EXCLUDED_PMCIDS`) as
    ``article_type == "excluded"`` with a single informative ``excluded:`` note,
    dropping the generic actionable studies/characteristics warnings.

    PMCID-keyed and absolute: an explicit owner exclusion does not depend on the
    parse result. A no-op for every other review (checked first, cheaply)."""
    reason = _EXCLUDED_PMCIDS.get(review.pmcid)
    if reason is None:
        return review
    review.article_type = "excluded"
    review.parse_warnings = [
        w
        for w in review.parse_warnings
        if not (
            w.startswith("studies: no included studies parsed")
            or w.startswith("characteristics: no included-study tables parsed")
        )
    ]
    review.parse_warnings.append(f"excluded: {reason}")
    return review


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
def _find_article(root: ET.Element) -> Optional[ET.Element]:
    if local_name(root) == "article":
        return root
    for e in root.iter():
        if local_name(e) == "article":
            return e
    return None


def _article_id(root: ET.Element, id_type: str) -> Optional[str]:
    for aid in iter_local(root, "article-id"):
        if (aid.get("pub-id-type") or "").lower() == id_type:
            val = extract_text(aid)
            if val:
                return val
    return None


def _article_title(root: ET.Element) -> str:
    for t in iter_local(root, "article-title"):
        return extract_text(t)
    return ""


def _pub_year(root: ET.Element) -> Optional[int]:
    for pd in iter_local(root, "pub-date"):
        for child in pd:
            if local_name(child) == "year":
                y = extract_text(child)
                if y.isdigit():
                    return int(y)
    return None


def _abstract_text(root: ET.Element) -> str:
    """Concatenated prose of every <abstract> in the article front-matter."""
    parts = [extract_text(ab, strip_noise=True) for ab in iter_local(root, "abstract")]
    return normalize_whitespace(" ".join(p for p in parts if p))


# Cochrane opens every *protocol* abstract with this exact boilerplate
# ("This is a protocol for a Cochrane Review ...") in place of a real abstract.
# It is the only reliable protocol signal: the JATS ``article-type`` attribute
# is ``systematic-review`` even for protocols, the subject tags are generic, and
# a protocol's title need not contain the word "protocol". Verified against the
# cc-by corpus: matches exactly the 1 genuine protocol, 0 of 67 completed
# reviews (see docs/REMAINING_WORK.md §1.5).
_PROTOCOL_ABSTRACT_RE = re.compile(
    r"this is a protocol for a cochrane review", re.IGNORECASE
)

# A completed Cochrane review that found nothing eligible states so explicitly in
# its abstract ("...no studies that met our inclusion criteria", "no trials
# meeting...", "no evidence from randomised controlled trials..."). Zero included
# studies is then the *correct* result, not a parse failure. This regex is only
# consulted for reviews that are ALSO structurally empty (no included studies AND
# no Characteristics tables), so a phrase like "no studies in pregnant women were
# identified" in a review that *does* have studies can never trip it -- the
# structural guard in ``parse_review_xml`` gates it. Verified on the cc-by +
# cc-by-nc corpora: fires on exactly the 3 genuinely-empty reviews in the
# residual "no studies" bucket, on none of the reviews that have studies (see
# docs/REMAINING_WORK.md §2/§3).
_EMPTY_REVIEW_RE = re.compile(
    r"\bno\s+(?:eligible\s+|relevant\s+|completed\s+|randomi[sz]ed\s+|included\s+)*"
    r"(?:studies|trials|rcts|randomi[sz]ed controlled trials|"
    r"evidence(?:\s+from\s+randomi[sz]ed[^.]{0,40}trials)?)"
    r"[^.]{0,80}?"
    r"(?:met|meeting|that met|fulfil\w*|satisfy\w*|inclusion criteria|eligib\w+|"
    r"were identified|were found|identified|included in (?:this|the) review)",
    re.IGNORECASE,
)


# JATS ``article-type`` values that are unambiguously NOT systematic reviews.
# Unlike the protocol case (Cochrane tags protocols ``systematic-review``, so
# the attribute is useless there), these values are authoritative: the CDSR
# enumeration sweeps up the occasional editorial/commentary that should be
# excluded from the corpus. ``research-article`` is deliberately NOT here -- it
# is used for both overviews-of-reviews and some genuine reviews, so it carries
# no clean signal. Verified: exactly 1 ``editorial`` in each tier, both real
# non-reviews (see docs/REMAINING_WORK.md §3).
_NON_REVIEW_JATS_TYPES = {"editorial", "letter", "correction", "reply", "retraction"}


def _detect_article_type(
    root: ET.Element,
    title: str,
    abstract: str,
    has_included: bool,
    has_included_reviews: bool,
) -> str:
    # The JATS article-type attribute authoritatively marks non-review articles.
    if (root.get("article-type") or "").lower() in _NON_REVIEW_JATS_TYPES:
        return "non-review"
    subjects = " ".join(
        normalize_title(extract_text(s)) for s in iter_local(root, "subject")
    )
    title_norm = normalize_title(title)
    haystack = f"{subjects} {title_norm}"
    # Abstract boilerplate is the authoritative protocol signal; check it first
    # so an unexecuted protocol (no included studies by design) is never
    # misclassified as an empty completed review.
    if _PROTOCOL_ABSTRACT_RE.search(abstract or ""):
        return "protocol"
    if "protocol" in haystack and "review" not in title_norm:
        return "protocol"
    if not has_included and has_included_reviews:
        return "overview"
    if has_included or "review" in haystack or "intervention" in subjects:
        return "systematic-review"
    return "unknown"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def parse_review_xml(xml_text: str, pmcid: str) -> ReviewDocument:
    """Parse Cochrane JATS XML into a ReviewDocument.

    Never raises on malformed content: structural problems are recorded in
    ``parse_warnings`` and a (possibly sparse) document is returned. ``tier``
    and ``license`` are left at defaults here and set by the orchestrator.
    """
    warnings: list[str] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        return ReviewDocument(
            pmcid=pmcid,
            tier="cc-by",  # placeholder; orchestrator overwrites
            parse_warnings=[f"fatal: XML parse error: {exc}"],
        )

    article = _find_article(root) or root
    body = find_body(article)

    title = _article_title(article)
    pmid = _article_id(article, "pmid")
    doi = _article_id(article, "doi")
    pmcid_meta = _article_id(article, "pmcid") or pmcid
    if pmcid_meta and not str(pmcid_meta).upper().startswith("PMC"):
        pmcid_meta = f"PMC{pmcid_meta}"
    pub_year = _pub_year(article)

    if body is None:
        warnings.append("fatal: no <body> element found")
        return ReviewDocument(
            pmcid=pmcid_meta or pmcid,
            tier="cc-by",
            pmid=pmid,
            doi=doi,
            title=title,
            pub_year=pub_year,
            parse_warnings=warnings,
        )

    # Study references, Characteristics tables, and search-strategy appendices
    # live under <back> in real Cochrane JATS, so scope those to the whole
    # article. Eligibility / objectives / search-methods prose are in <body>.
    included, excluded, awaiting = _parse_study_references(article)
    included_reviews, excluded_reviews = _parse_review_references(article)
    eligibility = _parse_eligibility(body, warnings)
    search_strategies = _parse_search_strategies(article, warnings)
    characteristics_included = _parse_characteristics(
        article, "included", warnings, included_refs=included
    )
    characteristics_excluded = _parse_characteristics(article, "excluded", warnings)

    abstract = _abstract_text(article)
    article_type = _detect_article_type(
        article, title, abstract, bool(included), bool(included_reviews)
    )

    # An overview-of-reviews article legitimately has no primary-study
    # ref-list/characteristics tables (it includes *reviews*, not studies), and
    # an unexecuted *protocol* legitimately has no included studies at all --
    # only warn when that data is missing from a review that should have it.
    if article_type == "non-review":
        # An editorial/commentary the CDSR sweep caught: not a systematic
        # review, so absent criteria/search-strategy/studies/characteristics
        # are all expected -- drop whatever review-shaped warnings
        # eligibility/search-strategy parsing already collected above (they
        # ran before article_type was known) and leave only the one distinct
        # flag below.
        warnings[:] = [
            w
            for w in warnings
            if not (
                w.startswith("eligibility:")
                or w.startswith("search:")
                or w.startswith("search-unpublished:")
            )
        ]
        warnings.append(
            f"non-review: JATS article-type={article.get('article-type') or '?'} "
            "-- not a systematic review; consider excluding from the corpus"
        )
    else:
        empty_review_flagged = False
        if not included and not included_reviews and article_type != "protocol":
            # A structurally-empty review whose abstract explicitly reports that
            # no studies met the inclusion criteria is a *legitimate* empty
            # review, not a parse failure -- flag it distinctly so it doesn't sit
            # in the actionable "studies:" bucket. (Only reached when 0 included
            # studies, so the abstract phrase can't misfire on a review that has
            # studies.)
            if not characteristics_included and _EMPTY_REVIEW_RE.search(abstract):
                warnings.append(
                    "empty-review: abstract reports no studies met the inclusion "
                    "criteria (0 included studies is expected)"
                )
                empty_review_flagged = True
            else:
                warnings.append("studies: no included studies parsed")
        if (
            not characteristics_included
            and article_type not in ("overview", "protocol")
            and not empty_review_flagged
        ):
            # A legitimate empty review (flagged above) has no included
            # studies by definition, so it also has no Characteristics-of-
            # included tables -- that absence is already covered by
            # `empty-review:` and is not a second, separate gap to flag.
            warnings.append("characteristics: no included-study tables parsed")
    _reconcile_study_ids(included, characteristics_included, warnings)

    doc = ReviewDocument(
        pmcid=pmcid_meta or pmcid,
        tier="cc-by",  # placeholder; set by orchestrator from the manifest
        cochrane_id=None,
        pmid=pmid,
        doi=doi,
        title=title,
        article_type=article_type,
        pub_year=pub_year or extract_year(title),
        objectives=_parse_objectives(body),
        eligibility=eligibility,
        search_methods_text=_parse_search_methods_text(body),
        search_strategies=search_strategies,
        included_studies=included,
        excluded_studies=excluded,
        awaiting_studies=awaiting,
        characteristics_included=characteristics_included,
        characteristics_excluded=characteristics_excluded,
        included_reviews=included_reviews,
        excluded_reviews=excluded_reviews,
        parse_warnings=warnings,
    )
    # Reviews with a flat/uncategorized ref-list carry their included studies
    # only in the Characteristics tables -- recover them so coverage/article-type
    # are correct (no-op when a categorized included ref-list was found).
    doc = derive_included_from_characteristics(doc)
    # Narrow salvage for the one known review shape with no categorized
    # ref-list at all (a single flat "References" list) -- see
    # _salvage_legacy_flat_ref_pmids docstring for the exact gating. A no-op
    # for every other review.
    doc = _salvage_legacy_flat_ref_pmids(doc, article)
    # PMCID-limited relabel for the one NMA review whose included studies are
    # genuinely unrecoverable from this XML (no-op for every other review).
    return _apply_corpus_exclusion(doc)
