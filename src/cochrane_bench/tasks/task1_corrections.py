"""Owner-maintained, per-review corrections to Task 1 gold.

Owner decision, 2026-09-14: some reviews' search strategies are wrong not
because the JATS/HTML parser (``data_io/cochrane_xml.py``,
``data_io/cochrane_supplementary_html.py``) mis-parsed structured markup, but
because the review itself doesn't carry the search as structured markup at
all -- the search is written as prose (``PMC8733777``), or the parser
correctly recovered a block that isn't actually a search strategy (the
"known-relevant articles" test set in ``PMC11165671``/``PMC11342417``, kept
as its own pseudo-database entry by the Supplementary HTML parser; each was
flagged as Task 1 ``needs_fix`` in the gold-review app
(``data/processed/{tier}/gold_review/{pmcid}.json``, gitignored)).
Fixing either case in the parser would mean writing prose-extraction or
test-set-detection heuristics that would run over the full corpus and risk
exactly the kind of silent, wide-blast-radius churn issue #11 warns about
(see this repo's ``CLAUDE.md``, "Parser edits: verification rules learned the
hard way"). A hand-maintained, per-review correction list -- applied only in
Phase D (``tasks/build_gold.py``), never touching the parser or triggering a
reparse -- is the same shape as ``corpus/policy.py``'s
``JATS_REFERENCE_EVIDENCE_REVIEWS``: every entry is added only after a human
has read the review's own text, and it stays a list because a threshold or
heuristic here would grow the corrected population silently.

Owner decision, 2026-09-15 (JST, cc-by gold visual review): seven more
`cc-by` reviews' search strategies were flagged the same way -- not a parser
bug, but review-specific noise a parser-wide fix would risk (see the "Parser
edits" rule cited above). The shape recurs across most of them: a parsed
strategy's `lines` mix search-run dates, hit/record counts, database
coverage-range headers, or bare parenthetical URLs into what should be a
pure query list (``PMC10011873``, ``PMC10234253``, ``PMC5865125``,
``PMC9508786``), or the parser mis-assigned a `database` string from a
neighbouring heading or table column (``PMC10175042``, ``PMC11523229``).
Each correction drops only the metadata lines (or renames to the review's
own real database name) and keeps every query line verbatim -- see the
licence-separated JSON data for the per-review detail. The seventh,
``PMC9885521``, is a different shape entirely: its 242 parsed
`search_strategies` are ALL line-wrap fragments of an old, superseded
appendix, and its actual current-version search text lives only in its raw
XML's Appendix 1-4 (never captured into any parsed
:class:`~cochrane_bench.schemas.ReviewDocument` field) -- see that entry's
own `confirmation_note` and the ``remove_all_strategies``/third-verification-
source mechanisms below, both added specifically to make this review
expressible.

Owner decision, 2026-09-15 (same review pass, addressing PMC9885521): two
more mechanisms, both used below and both still governed by "a correction
can only restate what the review's own text already says":

* **A third verification source: the review's own raw JATS XML.** An added
  line that matches neither `search_methods_text` nor any original
  strategy's `raw_text` is checked against the normalized full text
  of ``tier_paths(review.tier)["raw"] / f"{review.pmcid}.xml"`` (see
  :func:`_load_raw_xml_normalized_text`) -- loaded lazily, and at most once
  per :func:`corrected_search_strategies` call, so a review with no
  correction (or whose lines are all verified by the first two sources)
  never touches the file, and a missing/unreadable/malformed file raises
  ``ValueError`` rather than silently failing the match. This exists
  because two of the seven reviews' correct search text is recoverable only
  from the XML, not from anything the parser captured:
  ``PMC9885521``'s current 2022-update searches (Appendix 1-4: CENTRAL,
  PubMed, Embase (Elsevier), CINAHL (EBSCO)) exist only as raw XML
  paragraphs the parser never turned into `search_strategies` or
  `search_methods_text` at all; ``PMC10175042``'s Scopus query exists only
  as the mis-parsed `database` string of the very strategy this correction
  removes, which is the `database` field, not `raw_text` -- so neither of
  the first two sources can ever verify it, only the XML itself can.
* **`remove_all_strategies` (paired with `expected_original_strategy_count`)
  for a review whose entire parsed `search_strategies` list is fragment
  junk with no usable per-database names.** ``PMC9885521``'s 242 fragments
  repeat the same `database` string across several entries (wrapped-line
  artifacts like ``"human/"``), so `remove_databases`'s "match exactly one"
  rule can never identify all of them; `remove_all_strategies` drops every
  original strategy unconditionally instead, guarded by a required count
  that must equal the review's actual original strategy count or the
  correction raises rather than silently wiping out a shape nobody reviewed.

Owner decision, 2026-09-17 (cc-by-nc gold review): the supplementary
``*-searchStrategy.html`` is a fourth, last-checked verification source.
Its visible body text is loaded lazily, at most once per correction call,
with text nodes separated by whitespace and entities decoded by lxml.
Missing, unreadable, or ambiguous supplementary files raise ``ValueError``.

Owner decision, 2026-09-28: the list also corrects eligibility text. A
correction can only restate what the review's own text says: every override
heading and prose segment is checked against the review's raw JATS XML.

Invariants this module enforces, not merely documents:

* every added line must occur verbatim (up to dash/whitespace
  normalization) in the review's own ``search_methods_text``, in the
  ``raw_text`` of ONE of the review's ORIGINAL parsed ``search_strategies``
  (as parsed, before any named or unconditional removal in
  the same correction is applied), in the review's own raw JATS XML, OR
  (checked last, loaded lazily) in its supplementary search-strategy HTML
  on disk -- a correction can only
  restate what the review's own text already says, never introduce new
  text. The second source exists because a correction may need to restate
  lines that live only inside the very strategy it removes (``PMC10687884``:
  its Appendix 1 mixes four review-version subsections into one strategy
  list, and the 13 lines worth keeping appear only in that removed
  strategy's ``raw_text``, never in ``search_methods_text``); the third
  exists for lines that live only in the raw XML and never reached ANY
  parsed field at all (``PMC9885521``, ``PMC10175042`` -- see above);
* every database targeted for removal must match, by exact string equality,
  EXACTLY ONE of the review's parsed ``search_strategies`` -- zero or more
  than one match means the correction no longer describes the review's
  actual parsed shape and must be re-checked by a human, not silently
  applied or silently skipped. (``remove_all_strategies`` is the deliberate
  exception -- see above -- but carries its own count guard in its place.)
  ``remove_database_counts`` instead requires exactly the stated positive
  count for each name and removes all matches. Both named-removal mechanisms
  match original strings, with ``remove_databases`` applied first; their
  names cannot overlap, and counted names cannot repeat.
* a correction using ``remove_all_strategies`` must state, and get right,
  how many original strategies the review actually parsed to
  (``expected_original_strategy_count``) -- a mismatch means the parser
  output has changed since a human reviewed this correction and it must be
  re-checked, not silently applied to a different shape.

* every non-empty eligibility heading and every prose segment must occur
  verbatim (dash/whitespace-normalized) in the review's own raw XML, loaded
  lazily at most once per :func:`corrected_eligibility` call. Each field can
  be overridden only once, replacing its whole value.

These are checked inside the correction functions,
and raise ``ValueError`` (naming the pmcid and the offending line/database/
count) rather than degrade quietly -- the same "never silently skip" rule
``corpus/policy.py``'s docstring and this repo's parser-edit rules both
apply elsewhere.

No field is added to :class:`~cochrane_bench.schemas.Task1Gold` or
:class:`~cochrane_bench.schemas.SearchStrategy` for this: provenance lives
here, in the JSON data's ``confirmation_note``, and in the
``build-gold`` log line (``tasks/build_gold.py``) -- not in the gold row
itself. This is deliberate: adding a field would change the serialized
``Task1Gold.model_dump(mode="json")`` (and therefore the hash
``review_app/app.py``'s ``_gold_hashes_from_models`` computes) for EVERY
Task 1 row, not just the corrected ones, which would invalidate every
already-recorded Task 1 gold-review verdict on the day the owner finished
re-judging all of them. Only the corrected reviews' hashes may change.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal, Mapping

from lxml import etree, html
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from cochrane_bench.corrections_data import corrections_root, load_list
from cochrane_bench.paths import VALID_TIERS, tier_paths
from cochrane_bench.schemas import EligibilityCriteria, ReviewDocument, SearchStrategy
from cochrane_bench.text_utils import normalize_dashes, normalize_whitespace


class EligibilitySegment(BaseModel):
    """One verbatim heading/prose segment from the review's eligibility text."""

    model_config = ConfigDict(frozen=True)

    heading: str = ""
    text: str

    @field_validator("text")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("eligibility segment text must be non-empty")
        return value


class EligibilityOverride(BaseModel):
    """Replace a whole eligibility field with ordered source segments."""

    model_config = ConfigDict(frozen=True)

    field: Literal[
        "types_of_studies", "types_of_participants", "types_of_interventions",
        "types_of_outcomes", "exclusion_notes", "inclusion_criteria_text",
        "index_tests", "target_conditions", "reference_standards",
        "phenomena_of_interest", "settings", "other_criteria",
    ]
    segments: tuple[EligibilitySegment, ...]

    @field_validator("segments")
    @classmethod
    def _validate_segments(cls, value: tuple[EligibilitySegment, ...]) -> tuple[EligibilitySegment, ...]:
        if not value:
            raise ValueError("eligibility override segments must be non-empty")
        return value


class Task1Correction(BaseModel):
    """One owner-confirmed correction to a single review's Task 1 search
    strategies and eligibility, applied in Phase D only (see the module docstring)."""

    model_config = ConfigDict(frozen=True)

    pmcid: str
    tier: str
    # Non-empty prose recording who confirmed this and when, and what was
    # read to confirm it -- mirrors corpus/policy.py's per-PMCID confirmation
    # notes for JATS_REFERENCE_EVIDENCE_REVIEWS.
    confirmation_note: str
    # Exact `SearchStrategy.database` strings to drop from the review's
    # parsed search_strategies before any addition below is applied. Every
    # entry must match EXACTLY ONE original strategy by string equality --
    # unusable for a review whose parser output repeats the same fragment
    # `database` string (e.g. wrapped-line fragments like "human/") across
    # several strategies, since no single string can then identify "exactly
    # one" of them. Mutually exclusive with `remove_all_strategies`.
    remove_databases: tuple[str, ...] = ()
    # Exact original database names paired with positive expected counts.
    # Each must match EXACTLY that many original strategies; remove all
    # matches after remove_databases. Names cannot repeat or overlap with
    # remove_databases. Mutually exclusive with remove_all_strategies.
    remove_database_counts: tuple[tuple[str, int], ...] = ()
    # Owner decision, 2026-09-15: blunt alternative to `remove_databases` for
    # a review whose ENTIRE parsed `search_strategies` list is fragment junk
    # with no usable per-database names to match on (PMC9885521: 242
    # line-wrap fragments, several sharing the same `database` string).
    # Drops every original strategy unconditionally rather than matching by
    # name. Paired with `expected_original_strategy_count`, a required guard
    # against silently wiping out a different (larger or smaller) parsed
    # shape than the one a human actually reviewed -- if a reparse ever
    # changes this review's strategy count, `corrected_search_strategies`
    # raises instead of dropping the wrong set. Mutually exclusive with
    # `remove_databases` and `remove_database_counts`.
    remove_all_strategies: bool = False
    expected_original_strategy_count: int | None = None
    # Strategies to append after removal. Every line in every entry here
    # must occur verbatim (dash/whitespace-normalized) in the review's own
    # `search_methods_text`, in the `raw_text` of one of the review's
    # ORIGINAL parsed `search_strategies` (before removal), or (owner
    # decision, 2026-09-15) in the review's own raw JATS XML, or its
    # supplementary search-strategy HTML (2026-09-17) -- checked in
    # `corrected_search_strategies`.
    add_strategies: tuple[SearchStrategy, ...] = ()
    # Replace whole fields with newline-separated heading/prose segments,
    # verified against the review's own raw XML by corrected_eligibility.
    eligibility_overrides: tuple[EligibilityOverride, ...] = ()

    @model_validator(mode="after")
    def _validate_counted_removals_and_overrides(self) -> "Task1Correction":
        if self.remove_all_strategies and self.remove_database_counts:
            raise ValueError("remove_all_strategies and remove_database_counts are mutually exclusive")
        names: set[str] = set()
        for database, count in self.remove_database_counts:
            if count < 1:
                raise ValueError(f"remove_database_counts: {database!r} count must be >= 1")
            if database in self.remove_databases:
                raise ValueError(f"database {database!r} appears in both remove_databases and remove_database_counts")
            if database in names:
                raise ValueError(f"duplicate database {database!r} in remove_database_counts")
            names.add(database)
        fields: set[str] = set()
        for override in self.eligibility_overrides:
            if override.field in fields:
                raise ValueError(f"duplicate eligibility override field {override.field!r}")
            fields.add(override.field)
        return self

    @field_validator("tier")
    @classmethod
    def _validate_tier(cls, value: str) -> str:
        if value not in VALID_TIERS:
            raise ValueError(f"unknown tier {value!r}; expected one of {VALID_TIERS}")
        return value

    @field_validator("confirmation_note")
    @classmethod
    def _validate_confirmation_note(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("confirmation_note must be non-empty")
        return value

    @model_validator(mode="after")
    def _validate_remove_all_strategies(self) -> "Task1Correction":
        if self.remove_all_strategies:
            if self.remove_databases:
                raise ValueError(
                    "remove_all_strategies and remove_databases are mutually "
                    "exclusive -- a correction removes either by exact "
                    "database-name match or unconditionally, never both"
                )
            if self.expected_original_strategy_count is None:
                raise ValueError(
                    "remove_all_strategies requires expected_original_strategy_count "
                    "(a guard against silently dropping a different parsed shape "
                    "than the one a human reviewed)"
                )
        elif self.expected_original_strategy_count is not None:
            raise ValueError(
                "expected_original_strategy_count is only meaningful together "
                "with remove_all_strategies=True"
            )
        return self


def _normalize_for_matching(text: str) -> str:
    return normalize_whitespace(normalize_dashes(text))


def _load_raw_xml_normalized_text(review: ReviewDocument) -> str:
    """Read and parse ``review``'s own raw JATS XML
    (``tier_paths(review.tier)["raw"] / f"{review.pmcid}.xml"``) and return
    its full text, normalized for matching -- the third verification source
    for added search lines and the sole source for eligibility overrides.

    Called lazily, and at most once per :func:`corrected_search_strategies`
    call, only when a line is not found in `search_methods_text` or any
    original strategy's `raw_text` -- a review with no correction, or whose
    correction's every added line is verified by one of the first two
    sources, never touches this file. :func:`corrected_eligibility` also
    calls this lazily, once per call, only when there are overrides.

    Text nodes are joined with a single space (``" ".join(root.itertext())``)
    so adjacent elements can never glue two words together (e.g.
    ``</p><p>`` would otherwise concatenate the last word of one paragraph
    directly onto the first word of the next); ``ElementTree`` decodes XML
    entities while parsing, so no separate unescaping step is needed. The
    result is then run through the same :func:`_normalize_for_matching` as
    the other two sources, for an identical comparison.

    Raises ``ValueError`` (naming ``review.pmcid``) if the file is missing,
    unreadable, or not well-formed XML -- never silently treated as "no
    match", matching this module's "never silently skip" rule.
    """
    xml_path = tier_paths(review.tier)["raw"] / f"{review.pmcid}.xml"
    try:
        xml_text = xml_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(
            f"{review.pmcid}: Task 1 correction needs the review's raw XML "
            f"({xml_path}) to verify an added line not found in "
            f"search_methods_text or any original search strategy's "
            f"raw_text, but it could not be read: {exc}"
        ) from exc
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(
            f"{review.pmcid}: Task 1 correction needs the review's raw XML "
            f"({xml_path}) to verify an added line, but it could not be "
            f"parsed as XML: {exc}"
        ) from exc
    return _normalize_for_matching(" ".join(root.itertext()))


def _load_supplementary_html_normalized_text(review: ReviewDocument) -> str:
    """Load the fourth verification source only when earlier sources miss.

    Exactly one search-strategy HTML file must exist. Only body text is
    checked, excluding scripts and styles; lxml decodes entities and text
    nodes are joined with spaces to prevent adjacent elements gluing words.
    The caller caches the normalized text for this correction call.
    """
    directory = tier_paths(review.tier)["pmc_supplementary"] / review.pmcid
    paths = sorted(directory.glob("*-searchStrategy.html"))
    if len(paths) != 1:
        raise ValueError(
            f"{review.pmcid}: Task 1 correction needs exactly one supplementary "
            f"search-strategy HTML file ({directory}/*-searchStrategy.html) "
            f"to verify an added line, found {len(paths)}"
        )
    path = paths[0]
    try:
        html_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(
            f"{review.pmcid}: Task 1 correction needs supplementary HTML "
            f"({path}), but it could not be read: {exc}"
        ) from exc
    try:
        root = html.document_fromstring(html_text)
    except (etree.ParserError, etree.XMLSyntaxError) as exc:
        raise ValueError(
            f"{review.pmcid}: Task 1 correction needs supplementary HTML "
            f"({path}), but it could not be parsed as HTML: {exc}"
        ) from exc
    body = root.find("body")
    if body is None:
        raise ValueError(f"{review.pmcid}: supplementary HTML ({path}) has no body")
    for element in body.xpath(".//script | .//style"):
        element.drop_tree()
    return _normalize_for_matching(" ".join(body.itertext()))


# PMC11523229: owner confirmed on 2026-09-15 that the source table contains nine
# database queries (132 lines); row-aware parsing now reproduces that corrected gold.
#
# Hand-maintained, owner-confirmed corrections. Keyed by (tier, pmcid) so a
# pmcid that happens to exist in both tiers (it doesn't, today, but nothing
# here assumes uniqueness of pmcid alone) cannot silently collide.
#
# PMC8733777 (CD013790, `cc-by`, heated tobacco products): the parser found
# no structured search_strategies (parse warning `search-unpublished:`)
# because the search is written as prose in the review's Search methods
# section rather than as a line-numbered appendix. Owner (片岡) flagged this
# review's Task 1 row needs_fix on 2026-09-14 in the gold-review app, quoting
# the Search methods section; the three lines below are the verbatim query
# strings from that section (the third is the title-field exclusion (NOT)
# the review applied, not a positive search term).
#
# PMC11165671 (CD015890, `cc-by`) and PMC11342417 (CD016013, `cc-by-nc`):
# both parsed with a spurious second "strategy" whose database string is a
# heading from the Supplementary HTML -- a 1-line OR-list of 43 `[PMID]`s
# that is the information specialist's known-relevant test set used to check
# search sensitivity, not a search strategy at all. Both recorded as Task 1
# needs_fix in gold review on 2026-09-02; PMC11165671 was briefly
# overwritten to ok during a 2026-09-14 re-judgment and set back to
# needs_fix the same day. Both reviews' real strategy (`MEDLINE (PubMed)`,
# 4 lines) is untouched.

def load_task1_corrections(root=None) -> dict[tuple[str, str], Task1Correction]:
    """Validate the correction models in licence-directory order."""
    corrections = {}
    for entry in load_list("task1_corrections", root=root):
        key = (entry["tier"], entry["pmcid"])
        value = Task1Correction.model_validate(entry["value"])
        if value.pmcid != entry["pmcid"] or value.tier != entry["tier"]:
            raise ValueError(
                f"Correction key {key!r} disagrees with payload "
                f"pmcid={value.pmcid!r}, tier={value.tier!r}"
            )
        corrections[key] = value
    return corrections


_task1_corrections_cache: dict[Path, dict[tuple[str, str], Task1Correction]] = {}


def clear_task1_corrections_cache() -> None:
    """Discard all cached Task 1 correction mappings."""
    _task1_corrections_cache.clear()


def get_task1_corrections() -> dict[tuple[str, str], Task1Correction]:
    """Return correction models cached by the resolved correction data root."""
    root = corrections_root().resolve()
    if root not in _task1_corrections_cache:
        _task1_corrections_cache[root] = load_task1_corrections(root=root)
    return _task1_corrections_cache[root]


def corrected_search_strategies(
    review: ReviewDocument,
    corrections: Mapping[tuple[str, str], Task1Correction] | None = None,
) -> list[SearchStrategy]:
    """Return ``review.search_strategies`` with the owner's correction (if
    any, for ``review``'s own ``(tier, pmcid)``) applied.

    Returns the review's own (unchanged) list when there is no correction
    for this review's tier -- including when a correction exists for the
    SAME pmcid under the OTHER tier. ``corrections`` defaults to the mapping
    returned by :func:`get_task1_corrections`; tests may pass their own
    mapping instead of monkeypatching the loader.

    Raises ``ValueError`` (naming ``review.pmcid``) if an added line cannot
    be found in ``review.search_methods_text``, in the ``raw_text`` of any
    ONE of ``review``'s ORIGINAL parsed ``search_strategies`` (before this
    correction's own ``remove_databases``/``remove_all_strategies`` is
    applied -- so a correction may restate lines from a strategy it is
    itself removing), in the review's own raw JATS XML, or finally in its
    supplementary search-strategy HTML on disk. Both files are loaded
    lazily, at most once per call, only when earlier sources miss.
    Also raises if a
    ``remove_databases`` entry does not match exactly one of
    ``review.search_strategies``, if ``remove_database_counts`` does not match
    its stated original count, or if ``remove_all_strategies`` is set and
    ``expected_original_strategy_count`` does not equal
    ``len(review.search_strategies)`` -- see the module docstring for why
    these fail loudly instead of degrading.
    """
    if corrections is None:
        corrections = get_task1_corrections()
    correction = corrections.get((review.tier, review.pmcid))
    if correction is None:
        return review.search_strategies

    if correction.remove_all_strategies:
        if len(review.search_strategies) != correction.expected_original_strategy_count:
            raise ValueError(
                f"{review.pmcid}: Task 1 correction with remove_all_strategies "
                f"expected {correction.expected_original_strategy_count} original "
                f"search strategies, found {len(review.search_strategies)} -- the "
                f"parsed shape has changed since this correction was written and "
                f"must be re-checked by a human, not silently applied"
            )
        strategies: list[SearchStrategy] = []
    else:
        strategies = list(review.search_strategies)
        for database in correction.remove_databases:
            matches = [s for s in review.search_strategies if s.database == database]
            if len(matches) != 1:
                raise ValueError(
                    f"{review.pmcid}: Task 1 correction expected exactly one search "
                    f"strategy with database {database!r} to remove, found "
                    f"{len(matches)}"
                )
            strategies.remove(matches[0])
        for database, count in correction.remove_database_counts:
            matches = [s for s in review.search_strategies if s.database == database]
            if len(matches) != count:
                raise ValueError(
                    f"{review.pmcid}: Task 1 correction expected {count} search "
                    f"strategies with database {database!r} to remove, found {len(matches)}"
                )
            strategies = [s for s in strategies if s.database != database]

    if correction.add_strategies:
        normalized_text = _normalize_for_matching(review.search_methods_text)
        # Checked against the review's ORIGINAL parsed search_strategies --
        # `review.search_strategies`, not the post-removal `strategies` list
        # above -- so a correction may restate lines from a strategy it is
        # itself removing (PMC10687884's added lines live only in the
        # raw_text of the "Third review update (current version)" strategy
        # that `remove_databases` drops). Each strategy's raw_text is
        # normalized and checked on its own, never concatenated, so a line
        # can never be accepted by straddling two strategies' raw_text.
        normalized_raw_texts = [
            _normalize_for_matching(strategy.raw_text) for strategy in review.search_strategies
        ]
        # Third source (owner decision, 2026-09-15): the review's own raw
        # JATS XML on disk. Loaded lazily -- only the first time a line
        # misses both sources above -- and cached here so a correction with
        # many added lines still reads the file at most once. A review with
        # no correction never reaches this function body at all (the early
        # `return review.search_strategies` above), and a correction whose
        # every added line is verified by search_methods_text/raw_text never
        # triggers this load either.
        normalized_xml_text: str | None = None
        normalized_html_text: str | None = None
        for strategy in correction.add_strategies:
            for line in strategy.lines:
                normalized_line = _normalize_for_matching(line)
                if normalized_line in normalized_text:
                    continue
                if any(normalized_line in raw_text for raw_text in normalized_raw_texts):
                    continue
                if normalized_xml_text is None:
                    normalized_xml_text = _load_raw_xml_normalized_text(review)
                if normalized_line in normalized_xml_text:
                    continue
                if normalized_html_text is None:
                    normalized_html_text = _load_supplementary_html_normalized_text(review)
                if normalized_line in normalized_html_text:
                    continue
                raise ValueError(
                    f"{review.pmcid}: Task 1 correction line not found in "
                    f"search_methods_text, any original search strategy's "
                    f"raw_text, the review's own raw XML, or supplementary "
                    f"search-strategy HTML: {line!r}"
                )
        # Deep-copy: `correction.add_strategies` holds the cached mapping's
        # own SearchStrategy instances (mutable -- `lines` is a list), so
        # extending with them directly would let a downstream mutation of
        # the returned gold corrupt the cached corrections for every later build
        # in the same process.
        strategies.extend(strategy.model_copy(deep=True) for strategy in correction.add_strategies)

    return strategies


def corrected_eligibility(
    review: ReviewDocument,
    corrections: Mapping[tuple[str, str], Task1Correction] | None = None,
) -> EligibilityCriteria:
    """Apply tier-scoped whole-field overrides, verified against the raw XML.

    Defaults to get_task1_corrections(). Without overrides, return the original
    eligibility object so its serialization remains untouched. The XML is
    loaded only when needed, at most once per call; a verbatim miss raises
    ValueError naming the review, field and offending string.
    """
    if corrections is None:
        corrections = get_task1_corrections()
    correction = corrections.get((review.tier, review.pmcid))
    if correction is None or not correction.eligibility_overrides:
        return review.eligibility

    normalized_xml_text = _load_raw_xml_normalized_text(review)
    updates = {}
    for override in correction.eligibility_overrides:
        for segment in override.segments:
            for value in (segment.heading, segment.text):
                if value and _normalize_for_matching(value) not in normalized_xml_text:
                    raise ValueError(
                        f"{review.pmcid}: Task 1 eligibility override {override.field!r} "
                        f"text not found in the review's own raw XML: {value!r}"
                    )
        updates[override.field] = "\n".join(
            f"{segment.heading}: {segment.text}" if segment.heading else segment.text
            for segment in override.segments
        )
    return review.eligibility.model_copy(update=updates)
