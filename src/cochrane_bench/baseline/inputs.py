"""Build each task's model-facing input text from a review's raw JATS XML.

Uses ``xml.etree.ElementTree`` directly, following ``data_io/cochrane_xml.py``'s
own conventions (``local_name``/``iter_local``/``extract_text``/``find_body``
from ``data_io/pmc_client.py``) -- this module does not re-implement or
duplicate that parser; it only strips/selects from the SAME element tree
before extracting plain text, so the parser's own JATS-shape knowledge is
never forked.

Per-task input design (owner decision, not to be changed without a new
decision -- see the repo's CLAUDE.md for the background):

* **Task 1** (protocol extraction) gets the review's ``<front>`` abstract(s)
  (see :func:`_abstract_text`) plus its full ``<body>`` + ``<back>`` text --
  the rest of ``<front>`` (author list/affiliations/journal-meta) stays
  excluded as non-substantive -- with ONLY its bibliography (``<ref-list>``)
  stripped via :func:`strip_ref_list`. The abstract is included because a
  Cochrane structured abstract carries its own "Objectives"/"Selection criteria"/"Search
  methods" sections -- a condensed restatement of exactly what Task 1 is
  scored on, and something a real extraction system would also be shown --
  so omitting it was withholding relevant input, not protecting the answer.
  The bibliography, in contrast, is irrelevant to objectives/eligibility/search-strategy
  extraction (all live outside any ``<ref-list>``) and can be huge -- see the
  corpus measurement below -- so stripping it controls prompt size without
  touching Task 1's own answer domain at all, which is the point of "don't
  delete the answer" for this task. When the review's own Supplementary
  Material directory holds a search-strategy HTML export, that export's
  plain text is appended too (see :func:`_read_supplementary_search_text`) --
  owner decision 2026-09-09: the 2024+ "living systematic review" template
  externalizes the whole search-strategy appendix out of the JATS XML body,
  so for those reviews the XML alone never shows the model the text its own
  gold search lines were extracted from. Measured directly (sample each cc-by
  Task 1 gold review's own >25-char search-strategy lines, first 20, and
  check whether ANY of them appears as a substring of ``build_task1_input``'s
  output text): 17/62 cc-by reviews had ZERO gold search lines recoverable
  from the model input pre-fix; post-fix (this appended text plus the raised
  ``max_chars`` below) that drops to 10/62 -- 7 recovered, 5 of them via the
  appended Supplementary Material text (the other 2 via the raised
  truncation cutoff alone; see below). The remaining 10 have no fetched
  Supplementary Material on disk at all yet (``pmc_supplementary/{pmcid}``
  exists but is empty) -- a corpus-fetch gap, not something this function can
  recover from. :func:`build_task3_input` deliberately does NOT get this
  treatment -- see its own docstring.
* **Task 2** (full-text screening) does not touch the XML at all in this
  module -- see :func:`build_task2_input`, which takes an already-parsed
  ``EligibilityCriteria`` (built once per review by the caller via
  ``data_io.cochrane_xml.parse_review_xml`` and reused across every sampled
  record) plus ONE PubMed title/abstract candidate.
* **Task 3** (data extraction, ``included_study_ids`` only in this PR) gets
  the review's ``<front>`` abstract(s) plus its full text with its
  Characteristics-of-studies tables removed via
  :func:`strip_characteristics_tables` -- those tables ARE Task 3's own gold
  extraction sheet, the direct "write down the extracted data, then grade the
  transcription" risk the owner decision calls out -- but its ``<ref-list>``
  bibliography is kept, since the model must identify which citations are the
  included studies from it. The abstract is included for the same reason as
  Task 1's (see above); it does not name the included studies, so it carries
  no Task 3 answer to withhold.

Corpus size measurement (cc-by, all 68 raw XML files, re-measured 2026-09-09
after the Supplementary Material fix above): full article text (front+body+
back, refs and Characteristics tables all included, via ``extract_text`` on
the whole ``<article>``) median 255KB / max 2.39MB; with the bibliography
stripped, the front abstract(s) included, and each review's own
Supplementary Material search-strategy text appended when one exists (Task
1's shape -- :func:`build_task1_input`; 5/68 files on disk carried a
fetched search-strategy export at measurement time) median 206KB / max
2.22MB; with Characteristics tables stripped and the front abstract(s)
included (Task 3's shape -- :func:`build_task3_input`, unaffected by the
Supplementary Material fix -- see that function's own docstring for why)
median 200KB / max 1.27MB. At the current 800,000-character cutoff, 3/68
(4%) Task 1 inputs and 1/68 (1%) Task 3 inputs are truncated -- down from
16/68 (24%) and 10/68 (15%) at the previous 400,000-character cutoff.
Measured by parsing each file with ``ET.fromstring(f.read_text(...))``,
calling ``build_task1_input``/``build_task3_input`` with a very large
``max_chars`` override (so nothing is actually cut) and ``supplementary_dir``
set to that review's own ``pmc_supplementary/{pmcid}`` directory, and reading
``source_char_count`` (the PRE-truncation length) off the result; the
truncation counts above are then a separate pass counting
``source_char_count > cutoff``. All figures are decimal (KB = 1,000 chars,
MB = 1,000,000 chars), the same convention in both halves of every pair --
an earlier revision of this docstring mixed a decimal median with a binary
(MiB) max. None of these fit comfortably in an unbounded prompt for the
largest reviews, hence :func:`_truncate_head` -- see that function's
docstring for the truncation policy.
"""

from __future__ import annotations

import copy
import hashlib
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

from lxml import html as lxml_html
from pydantic import BaseModel

from cochrane_bench.data_io.cochrane_supplementary_html import (
    _SEARCH_SUFFIX,
    _elem_text,
    _find_supplementary_file,
)
from cochrane_bench.data_io.pmc_client import extract_text, find_body, iter_local, local_name
from cochrane_bench.schemas import EligibilityCriteria, ScreeningDataset, ScreeningRecord, Tier
from cochrane_bench.text_utils import normalize_title

# ---------------------------------------------------------------------------
# Task input models -- what prompts.py turns into an actual prompt string.
# ---------------------------------------------------------------------------
class Task1Input(BaseModel):
    """Task 1 prompt input. ``truncated``/``source_char_count`` let
    ``prompts.py`` warn the model (and a human auditing a low score later)
    that content past the cut point was never shown -- see
    :func:`_truncate_head`. ``used_supplementary`` is True when this
    review's Supplementary Material search-strategy HTML export (see
    :func:`_read_supplementary_search_text`) was appended to ``text`` --
    lets a later audit tell "no supplementary file for this review" apart
    from "had one but it was truncated away"."""

    pmcid: str
    tier: Tier
    text: str
    truncated: bool
    source_char_count: int
    used_supplementary: bool = False


class Task2Input(BaseModel):
    """Task 2 prompt input: one PubMed title/abstract candidate + the
    review's own eligibility criteria, formatted as prose. Carries NO gold
    label -- :func:`build_task2_input` deliberately reads only
    ``record.pmid``/``record.title``/``record.abstract``; a caller must never
    pass ``record.label``/``record.exclusion_reason`` through to this model
    or the prompt it feeds."""

    pmcid: str
    tier: Tier
    pmid: str
    eligibility_text: str
    title: str
    abstract: str
    truncated: bool


class Task3Input(BaseModel):
    """Task 3 prompt input (Characteristics tables stripped, ref-list kept
    -- see module docstring)."""

    pmcid: str
    tier: Tier
    text: str
    truncated: bool
    source_char_count: int


# ---------------------------------------------------------------------------
# Pure XML-tree transforms (required to be independently testable -- see
# the PR brief: these two functions each get their own unit test).
# ---------------------------------------------------------------------------
def _remove_by_local_name(elem: ET.Element, name: str) -> None:
    """In-place: remove every child (at any depth) whose local tag equals
    ``name``. Removing a match wholesale also drops everything nested inside
    it without revisiting an already-detached element -- Cochrane JATS nests
    per-study ``<ref-list>``s inside a categorized ``<ref-list>`` inside a
    top-level "References" ``<ref-list>``, all three levels the same tag, and
    removing the outermost instance already removes the other two."""
    for child in list(elem):
        if local_name(child) == name:
            elem.remove(child)
        else:
            _remove_by_local_name(child, name)


def strip_ref_list(root: ET.Element) -> ET.Element:
    """Return a DEEP COPY of ``root`` with every ``<ref-list>`` element
    removed (see :func:`_remove_by_local_name` for why removing the
    outermost instance is enough). Pure -- never mutates the caller's tree.
    """
    new_root = copy.deepcopy(root)
    _remove_by_local_name(new_root, "ref-list")
    return new_root


# Common Cochrane "Characteristics of ... studies" section titles. Matched
# via text_utils.normalize_title's substring convention -- the SAME
# lowercase/dash-fold/whitespace-collapse matching data_io/cochrane_xml.py's
# own `_find_secs_matching` uses for the identical titles, so this catches
# exactly the sections that parser itself recognizes as Characteristics
# tables (plus "ongoing", which that parser does not turn into gold rows but
# which is the same answer-sheet shape and equally worth hiding).
_CHARACTERISTICS_TITLE_SUBSTRINGS = (
    "characteristics of included studies",
    "characteristics of excluded studies",
    "characteristics of ongoing studies",
)


def _direct_title_text(sec: ET.Element) -> str:
    """A ``<sec>``'s own direct ``<title>``/``<label>`` text (not a nested
    sub-section's) -- mirrors ``data_io/cochrane_xml.py``'s private
    ``_sec_title``, reimplemented locally since that helper isn't exported."""
    for child in sec:
        if local_name(child) in ("title", "label"):
            return extract_text(child)
    return ""


def _remove_secs_matching(elem: ET.Element, substrings: tuple[str, ...]) -> None:
    for child in list(elem):
        if local_name(child) == "sec" and any(
            s in normalize_title(_direct_title_text(child)) for s in substrings
        ):
            elem.remove(child)
        else:
            _remove_secs_matching(child, substrings)


def strip_characteristics_tables(root: ET.Element) -> ET.Element:
    """Return a DEEP COPY of ``root`` with every ``<sec>`` titled
    "Characteristics of included/excluded/ongoing studies" removed entirely
    (heading + table + any surrounding prose in that section -- the whole
    ``<sec>``, regardless of which internal table shape parsed it: vertical
    per-study ``<table-wrap>``s or a single wide table). Pure -- never
    mutates the caller's tree.
    """
    new_root = copy.deepcopy(root)
    _remove_secs_matching(new_root, _CHARACTERISTICS_TITLE_SUBSTRINGS)
    return new_root


# ---------------------------------------------------------------------------
# Truncation policy
# ---------------------------------------------------------------------------
# Head-priority: keep the first `max_chars` characters, drop the tail. An
# earlier revision of this comment justified that choice as "Cochrane
# reviews are front-loaded with exactly the content Task 1/3 need" -- that
# is NOT what the corpus measurement below shows: "Criteria for considering
# studies" (eligibility) is early prose, but a review's actual line-by-line
# search strategy is its own Appendix/"Search methods" subsection placed
# LATE in the document (after Results/Discussion, often the very last
# content before References) -- exactly the region a head-priority cutoff
# drops first. Pre-fix (400,000 chars, no Supplementary Material text), this
# was a real and measured risk, not a theoretical one: 16/68 cc-by Task 1
# inputs were truncated, and the search strategy was among the discarded
# tail for most of them. The fix applied 2026-09-09 (owner decision) is
# TWO-FOLD, not a truncation-policy rewrite: (1) the cutoff was raised to
# 800,000 -- see the corpus measurement below for how rarely it now fires --
# and (2) build_task1_input started appending Supplementary Material search-
# strategy text (see :func:`_read_supplementary_search_text`) AFTER the
# XML-derived text, which is truncated away first at any cutoff that still
# bites, before content earlier in the XML body is touched at all. A head+
# tail split was considered and rejected: it would add real complexity for a
# truncation rate that is now rare (see below) rather than the common case
# this policy needs to optimize for. A caller that needs a different cutoff
# overrides it per run with `emit-baseline-prompts --max-chars` rather than
# changing the default.
DEFAULT_MAX_CHARS_TASK1 = 800_000
DEFAULT_MAX_CHARS_TASK3 = 800_000
# Task 2's eligibility-criteria prose is normally a few KB at most (six short
# EligibilityCriteria fields); this cap only exists so the truncation policy
# -- and its "never silently drop content" flag -- is applied uniformly
# across every task builder, not because it is expected to fire often.
DEFAULT_MAX_CHARS_TASK2_ELIGIBILITY = 20_000


def _truncate_head(text: str, max_chars: int) -> tuple[str, bool]:
    """Head-priority truncation (see policy note above). Returns
    ``(text, truncated)`` -- NEVER silently drops content without flagging
    it: ``truncated`` is True iff ``text`` was actually shortened."""
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars], True


# ---------------------------------------------------------------------------
# XML tree navigation helpers (local reimplementations of cochrane_xml.py's
# private equivalents, which aren't exported -- see each docstring).
# ---------------------------------------------------------------------------
def _find_article(root: ET.Element) -> Optional[ET.Element]:
    """Locate the ``<article>`` element regardless of ``<pmc-articleset>``
    wrapping -- same namespace-insensitive-descendant-search approach as
    ``data_io/pmc_client.find_body``."""
    for e in root.iter():
        if local_name(e) == "article":
            return e
    return None


def _find_back(article: ET.Element) -> Optional[ET.Element]:
    """Locate the ``<back>`` element (mirrors ``data_io/pmc_client.find_body``)."""
    for e in article.iter():
        if local_name(e) == "back":
            return e
    return None


def _find_front(article: ET.Element) -> Optional[ET.Element]:
    """Locate the ``<front>`` element (mirrors ``data_io/pmc_client.find_body``)."""
    for e in article.iter():
        if local_name(e) == "front":
            return e
    return None


def _abstract_text(article: ET.Element) -> str:
    """Every ``<abstract>`` element under ``<front>`` (a Cochrane review
    normally carries both the structured scientific abstract -- itself
    sectioned into "Background"/"Objectives"/"Selection criteria"/"Search
    methods"/etc -- and a plain-language summary), concatenated in document
    order. See the module docstring for why these are included."""
    front = _find_front(article)
    if front is None:
        return ""
    parts = [extract_text(a) for a in iter_local(front, "abstract")]
    return "\n\n".join(p for p in parts if p)


def _article_text(article: ET.Element) -> str:
    """``<front>``'s abstract(s) + ``<body>`` text + ``<back>`` text,
    concatenated. Includes the abstract(s) under ``<front>`` (see
    :func:`_abstract_text` and the module docstring) but still excludes the
    rest of ``<front>`` -- title/author list/affiliations/journal metadata --
    which carries no task content. Any part may be legitimately missing or
    empty (e.g. a protocol's ``<back>`` can be absent) -- treated as "" rather
    than an error."""
    abstract = _abstract_text(article)
    body = find_body(article)
    back = _find_back(article)
    parts = [p for p in (abstract, extract_text(body), extract_text(back)) if p]
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Supplementary Material (2024+ template): plain-text search-strategy pull.
# ---------------------------------------------------------------------------
_SUPPLEMENTARY_SEARCH_HEADING = (
    "\n\n----- BEGIN SUPPLEMENTARY MATERIAL: SEARCH STRATEGY -----\n\n"
)
_SUPPLEMENTARY_SEARCH_FOOTER = "\n\n----- END SUPPLEMENTARY MATERIAL: SEARCH STRATEGY -----"


def _read_supplementary_search_text(supplementary_dir: Optional[Path]) -> Optional[str]:
    """Plain text of a review's Supplementary Material search-strategy HTML
    export, when one exists -- or ``None`` (no directory, no file, or an
    empty extraction). Reuses ``data_io/cochrane_supplementary_html.py``'s
    OWN file-identification logic (``_find_supplementary_file``/
    ``_SEARCH_SUFFIX``) rather than re-implementing which file within
    ``supplementary_dir`` is the search-strategy export -- that judgment
    call (glob pattern, "first match wins") already lives there and has its
    own tests; this function must not fork it. Text extraction likewise
    reuses that module's ``_elem_text`` (whitespace-collapsing ``itertext``
    join) -- the SAME style ``baseline/inputs.py`` already uses for JATS
    body text (see :func:`extract_text`), so a supplementary-sourced line
    and an XML-sourced line look the same to the model.

    Deliberately does NOT call ``parse_search_strategy_html`` -- that
    returns already-structured ``SearchStrategy`` objects, which is gold's
    own shape for this exact content (``augment_with_supplementary`` builds
    ``search_strategies`` from the identical file). Handing the model the
    structured answer would make Task 1 a copy task instead of an
    extraction task; the raw HTML text, same as what a human reviewer would
    see, is what belongs in the prompt."""
    if supplementary_dir is None or not supplementary_dir.is_dir():
        return None
    path = _find_supplementary_file(supplementary_dir, _SEARCH_SUFFIX)
    if path is None:
        return None
    html_text = path.read_text(encoding="utf-8", errors="replace")
    root = lxml_html.fromstring(html_text)
    body = root.find("body")
    text = _elem_text(body if body is not None else root)
    return text or None


# ---------------------------------------------------------------------------
# Per-task input builders
# ---------------------------------------------------------------------------
def build_task1_input(
    root: ET.Element,
    pmcid: str,
    tier: Tier,
    max_chars: int = DEFAULT_MAX_CHARS_TASK1,
    supplementary_dir: Optional[Path] = None,
) -> Task1Input:
    """Pure. ``root`` is an already-parsed ``ET.fromstring(xml_text)`` root
    element (a caller-level ``ET.ParseError`` on malformed XML is the
    caller's problem to log/skip, not this function's -- see the orchestrator
    in ``baseline/emit.py``).

    ``supplementary_dir``, when given, is the review's OWN Supplementary
    Material directory (``data/raw/{tier}/pmc_supplementary/{pmcid}`` --
    the same per-review directory ``corpus/build_corpus.py`` already passes
    to ``augment_with_supplementary``, not the tier-wide
    ``pmc_supplementary`` root). When that directory holds a search-strategy
    HTML export, its plain text (see :func:`_read_supplementary_search_text`)
    is appended to the XML-derived text under a heading that marks where it
    came from -- owner decision 2026-09-09: the 2024+ "living systematic
    review" template externalizes the whole search-strategy appendix out of
    the JATS XML body, so for those reviews a Task 1 input built from XML
    alone never shows the model the text its own gold search lines were
    extracted from (see the module docstring's corpus measurement for the
    verified before/after counts). A review with no supplementary file (or
    none passed at all) behaves exactly as before -- this is additive, never
    a required input."""
    article = _find_article(root) or root
    stripped = strip_ref_list(article)
    text = _article_text(stripped)
    supplementary_text = _read_supplementary_search_text(supplementary_dir)
    used_supplementary = supplementary_text is not None
    if used_supplementary:
        text = (
            f"{text}{_SUPPLEMENTARY_SEARCH_HEADING}"
            f"{supplementary_text}{_SUPPLEMENTARY_SEARCH_FOOTER}"
        )
    truncated_text, truncated = _truncate_head(text, max_chars)
    return Task1Input(
        pmcid=pmcid,
        tier=tier,
        text=truncated_text,
        truncated=truncated,
        source_char_count=len(text),
        used_supplementary=used_supplementary,
    )


def build_task3_input(
    root: ET.Element,
    pmcid: str,
    tier: Tier,
    max_chars: int = DEFAULT_MAX_CHARS_TASK3,
) -> Task3Input:
    """Pure. Same ``root`` contract as :func:`build_task1_input`.

    Deliberately takes NO ``supplementary_dir`` parameter, unlike
    :func:`build_task1_input` -- the same 2024+ Supplementary Material
    export that fills Task 1's search-strategy gap also carries the
    Characteristics-of-included/excluded-studies tables, and those tables
    ARE Task 3's own gold extraction sheet (see
    :func:`strip_characteristics_tables`, which removes exactly this
    content from the XML side for the same reason). Appending that HTML's
    text here would hand back, in plain-text form, the very answer this
    function's XML-side stripping exists to withhold."""
    article = _find_article(root) or root
    stripped = strip_characteristics_tables(article)
    text = _article_text(stripped)
    truncated_text, truncated = _truncate_head(text, max_chars)
    return Task3Input(
        pmcid=pmcid,
        tier=tier,
        text=truncated_text,
        truncated=truncated,
        source_char_count=len(text),
    )


# Order/labels used to format a review's EligibilityCriteria into prose for
# Task 2's prompt (see build_task2_input). "exclusion_notes" is listed last
# on purpose -- it reads as a caveat on the preceding PICO criteria, not a
# leading fact.
_ELIGIBILITY_FIELD_LABELS: list[tuple[str, str]] = [
    ("types_of_studies", "Types of studies"),
    ("types_of_participants", "Types of participants"),
    ("types_of_interventions", "Types of interventions"),
    ("types_of_outcomes", "Types of outcomes"),
    ("inclusion_criteria_text", "Inclusion criteria"),
    ("index_tests", "Index tests"),
    ("target_conditions", "Target conditions"),
    ("reference_standards", "Reference standards"),
    ("phenomena_of_interest", "Phenomena of interest"),
    ("settings", "Settings"),
    ("other_criteria", "Other criteria"),
    ("exclusion_notes", "Exclusion notes"),
]


def _format_eligibility(eligibility: EligibilityCriteria) -> str:
    lines = []
    for attr, label in _ELIGIBILITY_FIELD_LABELS:
        value = getattr(eligibility, attr)
        if value:
            lines.append(f"{label}: {value}")
    return "\n".join(lines)


def build_task2_input(
    eligibility: EligibilityCriteria,
    record: ScreeningRecord,
    pmcid: str,
    tier: Tier,
    max_chars: int = DEFAULT_MAX_CHARS_TASK2_ELIGIBILITY,
) -> Task2Input:
    """Pure. ``eligibility`` is the review's own criteria, parsed ONCE per
    review by the caller (e.g. via
    ``data_io.cochrane_xml.parse_review_xml(...).eligibility``) and reused
    across every sampled record for that review, not re-parsed per record.
    ``record`` is ONE title/abstract candidate from
    ``data/processed/{tier}/gold/task2_screening.jsonl`` -- this function
    reads ONLY ``record.pmid``/``record.title``/``record.abstract``;
    ``record.label``/``record.exclusion_reason`` are the gold answer and
    must never reach here (see :class:`Task2Input`'s docstring)."""
    text, truncated = _truncate_head(_format_eligibility(eligibility), max_chars)
    return Task2Input(
        pmcid=pmcid,
        tier=tier,
        pmid=record.pmid,
        eligibility_text=text,
        title=record.title,
        abstract=record.abstract,
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# Task 2 "review batch" variant (owner decision 2026-09-21): one input JSON
# per REVIEW instead of one prompt per sampled record, judging the review's
# WHOLE screening population (every included/excluded PMID
# ``task2_screening.jsonl`` carries for it) in as few model calls as
# possible rather than a 20-record-per-review sample. This is additive --
# :class:`Task2Input`/:func:`build_task2_input` above are unchanged and still
# back the existing per-record ``task2`` baseline.
# ---------------------------------------------------------------------------
class Task2ReviewRecord(BaseModel):
    """One screening candidate as shown to the model: title/abstract only.
    Deliberately carries NO gold field -- unlike :class:`ScreeningRecord`,
    which this is built from, there is no ``label``/``exclusion_reason``
    here at all, so a caller cannot accidentally leak the answer into a
    prompt or a frozen input JSON just by serializing this model."""

    pmid: str
    title: str = ""
    abstract: str = ""


class Task2ReviewInput(BaseModel):
    """Task 2 review-batch prompt input: a whole review's screening
    population, chunked to fit a per-call character budget, plus the
    review's own objectives/eligibility criteria. Frozen to
    ``data/baseline/{tier}/{system}/task2_review/inputs/{pmcid}.json`` on
    first build (see ``baseline/review_batch.py``'s ``emit_task2_review_prompts``)
    so the candidate presentation order and chunk boundaries never drift
    across a resumed/re-run emit."""

    pmcid: str
    tier: Tier
    cochrane_id: Optional[str] = None
    objectives: str = ""
    eligibility_text: str = ""
    # Whether eligibility_text was truncated by DEFAULT_MAX_CHARS_TASK2_ELIGIBILITY
    # -- NOT related to chunking (see max_chars below).
    truncated: bool = False
    # The character budget chunk planning was run with (see
    # plan_review_chunks) -- carried on the model so a later reader can tell
    # what budget produced ``chunks`` without re-deriving it.
    max_chars: int
    # One entry per chunk; each entry is that chunk's pmids, in the order
    # they are shown in the prompt. Every pmid in ``records`` appears in
    # exactly one chunk, exactly once.
    chunks: list[list[str]]
    # The review's screening candidates in FROZEN PRESENTATION ORDER (see
    # the shuffle in build_task2_review_input) -- what ``chunks`` indexes
    # into by pmid.
    records: list[Task2ReviewRecord]


def plan_review_chunks(
    records: list[Task2ReviewRecord], max_chars: int
) -> list[list[str]]:
    """Pure, deterministic bin-packing over ``records`` IN THE GIVEN ORDER
    (this function never reorders -- see :func:`build_task2_review_input`
    for where the presentation order itself is decided). A record's size is
    ``len(title) + len(abstract)``; records are packed greedily, closing the
    current chunk and starting a new one whenever the next record would push
    it over ``max_chars``. A single record whose own size already exceeds
    ``max_chars`` is never split or dropped -- it becomes its own
    single-record chunk (the greedy rule only closes a chunk on the
    NEXT record, so the oversized record is always added to an empty
    chunk first). Never produces an empty chunk. Every pmid in ``records``
    appears in exactly one output chunk, exactly once."""
    chunks: list[list[str]] = []
    current: list[str] = []
    current_size = 0
    for record in records:
        size = len(record.title) + len(record.abstract)
        if current and current_size + size > max_chars:
            chunks.append(current)
            current = []
            current_size = 0
        current.append(record.pmid)
        current_size += size
    if current:
        chunks.append(current)
    return chunks


# Default per-chunk character budget for build_task2_review_input's chunk
# planning. Not related to DEFAULT_MAX_CHARS_TASK2_ELIGIBILITY, which caps
# only the eligibility-criteria prose within a single input.
DEFAULT_MAX_CHARS_TASK2_REVIEW = 160_000


def build_task2_review_input(
    objectives: str,
    eligibility: EligibilityCriteria,
    dataset: ScreeningDataset,
    max_chars: int = DEFAULT_MAX_CHARS_TASK2_REVIEW,
) -> Task2ReviewInput:
    """Pure. ``objectives``/``eligibility`` are the review's own
    protocol fields (parsed once per review by the caller, e.g. via
    ``data_io.cochrane_xml.parse_review_xml(...).objectives``/``.eligibility``).
    ``dataset`` is the review's full ``ScreeningDataset`` from
    ``data/processed/{tier}/gold/task2_screening.jsonl`` -- every record in
    it is included (this is NOT a sample); only ``record.pmid``/``.title``/
    ``.abstract`` are read from each -- ``record.label``/``.exclusion_reason``
    are the gold answer and must never reach this function's output (see
    :class:`Task2ReviewRecord`'s docstring).

    Presentation order is DETERMINISTICALLY SHUFFLED, not left as
    ``dataset.records``' own order: ``build_screening_dataset`` lists every
    included record before any excluded one, so the raw order is itself a
    leak of the label sequence. The shuffle seed is derived from ``pmcid``
    via ``hashlib.sha256`` (never Python's builtin ``hash()``, which is
    salted per-process by ``PYTHONHASHSEED`` and would make the "frozen"
    order silently change across processes/runs) so the same review always
    shuffles to the same order, in any process, forever."""
    eligibility_text, truncated = _truncate_head(
        _format_eligibility(eligibility), DEFAULT_MAX_CHARS_TASK2_ELIGIBILITY
    )
    seed = int(hashlib.sha256(dataset.pmcid.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)
    records = [
        Task2ReviewRecord(pmid=r.pmid, title=r.title, abstract=r.abstract)
        for r in dataset.records
    ]
    rng.shuffle(records)
    chunks = plan_review_chunks(records, max_chars)
    return Task2ReviewInput(
        pmcid=dataset.pmcid,
        tier=dataset.tier,
        cochrane_id=dataset.cochrane_id,
        objectives=objectives,
        eligibility_text=eligibility_text,
        truncated=truncated,
        max_chars=max_chars,
        chunks=chunks,
        records=records,
    )
