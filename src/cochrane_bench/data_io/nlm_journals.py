"""NLM journal catalogue fetch + offline title/abbreviation index (issue #21).

Why this exists: NCBI's Citation Matcher (ECitMatch) rejects a large slice of
Cochrane references with ``NOT_FOUND;INVALID_JOURNAL`` not because
``reference.source`` is misspelled (see ``tasks/resolve_task2_pmids.py``'s
``_JOURNAL_ALIASES`` for the small typo-correction slice that already
handles that), but because ECitMatch only recognises a journal by its
NLM-catalogued title or NLM abbreviation (``MedAbbr``) -- a correctly spelled
FULL title it doesn't have on file (e.g. "International Journal of
Tuberculosis and Lung Disease") is rejected regardless of spelling. Live
confirmation, 2026-08-14 (same citation, journal string swapped):

    "International Journal of Tuberculosis and Lung Disease" -> INVALID_JOURNAL
    "Int J Tuberc Lung Dis"                                  -> PMID 20132623

This module fetches NLM's own journal list (``J_Entrez.txt``) and builds an
offline title/abbreviation -> ``MedAbbr`` index so
``tasks/resolve_task2_pmids.py._attempt_citation_matcher`` can retry an
``INVALID_JOURNAL`` rejection with the abbreviation ECitMatch actually wants.

Catalogue source and format (confirmed live, 2026-08-14):
``https://ftp.ncbi.nlm.nih.gov/pubmed/J_Entrez.txt`` -- a ~10MB plain-text
file of records separated by a line of dashes, each record a small set of
``Field: value`` lines:

    --------------------------------------------------------
    JrId: 20773
    JournalTitle: The international journal of tuberculosis and lung disease : the official journal of the International Union against Tuberculosis and Lung Disease
    MedAbbr: Int J Tuberc Lung Dis
    ISSN (Print): 1027-3719
    ISSN (Online): 1815-7920
    IsoAbbr: Int J Tuberc Lung Dis
    NlmId: 9706389
    --------------------------------------------------------

Note NLM's ``JournalTitle`` routinely carries a leading "The " and a
colon-delimited subtitle (e.g. "... : the official journal of ...") that the
Cochrane reference's ``source`` never carries -- see
:func:`normalize_journal_name`, which strips both (among other things) so the
two sides compare equal.

House style match: an injectable ``requests.Session`` (see
``pubmed_client.py``/``pmc_client.py``), a re-fetch guard on the cached
catalogue file (see ``pmc_cloud_client.fetch_data_package``), and a parser
that degrades silently (returns ``None``, never raises) when the catalogue
isn't cached yet -- this whole feature is a fallback, and a caller with no
catalogue on disk must see EXACTLY today's (pre-issue-#21) behaviour.
"""

from __future__ import annotations

import logging
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Iterable, Optional

import requests

from cochrane_bench.schemas import JournalCatalogueEntry

logger = logging.getLogger(__name__)

NLM_CATALOGUE_URL = "https://ftp.ncbi.nlm.nih.gov/pubmed/J_Entrez.txt"

_USER_AGENT = "cochrane-bench/0.1 (https://github.com/youkiti/cochrane-bench)"

# A "lookup index" is a plain dict, not a wrapped model -- same convention as
# tasks/resolve_task2_pmids.py's `record_cache: dict[str, ArticleRecord]`
# (an in-memory derived structure, never itself persisted/serialized).
# Maps normalize_journal_name(...) -> MedAbbr. A key with a colliding
# (ambiguous) mapping is simply absent -- see build_journal_index.
JournalIndex = dict[str, str]


# ---------------------------------------------------------------------------
# Fetch (network) -- re-fetch guard, injectable session.
# ---------------------------------------------------------------------------
def fetch_nlm_journal_catalogue(
    dest_path: Path,
    session: Optional[requests.Session] = None,
    api_delay: float = 0.0,
    timeout: int = 180,
    force: bool = False,
) -> Path:
    """Download NLM's journal catalogue to ``dest_path``, returning it.

    Re-fetch guard: with ``force=False`` (the default) an already-cached
    file at ``dest_path`` is left alone and no network call is made at all
    -- the catalogue is tier-independent and changes slowly, so there is no
    "resume" concept to get right here, only "already have it or don't".
    ``force=True`` always re-downloads.

    Written via a temp-file-then-``os.replace`` so a truncated/interrupted
    download can never be mistaken for a complete cached copy on a later
    run (same pattern as ``pmc_cloud_client.fetch_data_package``)."""
    if dest_path.exists() and not force:
        return dest_path

    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", _USER_AGENT)
    if api_delay:
        time.sleep(api_delay)
    resp = sess.get(NLM_CATALOGUE_URL, timeout=timeout)
    resp.raise_for_status()

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(dest_path.name + ".part")
    tmp_path.write_text(resp.text, encoding="utf-8")
    os.replace(tmp_path, dest_path)  # atomic within dest_path.parent
    return dest_path


# ---------------------------------------------------------------------------
# Parsing (pure, offline).
# ---------------------------------------------------------------------------
_RECORD_SEP_RE = re.compile(r"(?m)^-{5,}\s*$")
_FIELD_RE = re.compile(r"^([^:]+):\s?(.*)$")

_FIELD_TO_ATTR = {
    "JrId": "jr_id",
    "JournalTitle": "journal_title",
    "MedAbbr": "med_abbr",
    "ISSN (Print)": "issn_print",
    "ISSN (Online)": "issn_online",
    "IsoAbbr": "iso_abbr",
    "NlmId": "nlm_id",
}


def parse_catalogue_text(text: str) -> list[JournalCatalogueEntry]:
    """Parse the raw ``J_Entrez.txt`` contents into
    :class:`JournalCatalogueEntry` rows.

    A record with neither ``JournalTitle`` nor ``MedAbbr`` (should not occur
    in the real file, but the parser must never guess) is dropped -- nothing
    to index it under and nothing to return as an abbreviation."""
    entries: list[JournalCatalogueEntry] = []
    for block in _RECORD_SEP_RE.split(text):
        block = block.strip()
        if not block:
            continue
        fields: dict[str, str] = {}
        for line in block.splitlines():
            line = line.strip()
            if not line:
                continue
            m = _FIELD_RE.match(line)
            if not m:
                continue  # not a recognised "Field: value" line -- skip, don't guess
            fields[m.group(1).strip()] = m.group(2).strip()
        if not fields.get("JournalTitle") and not fields.get("MedAbbr"):
            continue
        kwargs = {attr: fields.get(field, "") for field, attr in _FIELD_TO_ATTR.items()}
        entries.append(JournalCatalogueEntry(**kwargs))
    return entries


# ---------------------------------------------------------------------------
# Normalization -- applied identically to a catalogue field and to a
# Cochrane reference.source before comparing, so the two sides fold to the
# same key. See the module docstring for the real NLM subtitle/leading-"The"
# case this exists for.
# ---------------------------------------------------------------------------
_LEADING_THE_RE = re.compile(r"^the\s+", re.IGNORECASE)
# NLM's subtitle separator is literally " : " (space-colon-space) -- e.g.
# "... lung disease : the official journal of ...". Matched case-insensitively
# on nothing in particular (there is no case sensitivity in a colon), just
# for symmetry with the rest of this function.
_NLM_SUBTITLE_RE = re.compile(r"\s+:\s+.*$")
# NLM also routinely separates PARALLEL-language titles with " = ", e.g. the
# real Can J Anaesth catalogue record: "Canadian journal of anaesthesia =
# Journal canadien d'anesthesie". Without stripping this, the whole
# multi-language blob normalizes as one string and a reference naming only
# one language's title (e.g. "Canadian Journal of Anaesthesia") never
# compares equal to it -- see the "Journal Canadien d'Anesthesie [Canadian
# Journal of Anaesthesia]" case in nlm_abbreviation's bracket-variant retry.
_NLM_PARALLEL_TITLE_RE = re.compile(r"\s+=\s+.*$")
_NON_WORD_WS_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")


def normalize_journal_name(name: str) -> str:
    """Normalize a journal title/abbreviation for matching a Cochrane
    ``reference.source`` against an NLM catalogue entry.

    Applied identically to BOTH sides of any comparison this module makes
    (see :func:`build_journal_index`/:func:`nlm_abbreviation`): case-fold;
    ``&`` -> ``and``; drop a leading ``The ``; drop an NLM subtitle after
    ``" : "``; drop an NLM parallel-language title after ``" = "``;
    NFKD-fold diacritics away (same spirit as ``text_utils.citation_match_key``,
    kept independent of that function since it backs a different,
    already-cached key elsewhere); collapse punctuation to whitespace and
    whitespace runs to a single space.

    Real corpus case this exists for: NLM stores "The international journal
    of tuberculosis and lung disease : the official journal of the
    International Union against Tuberculosis and Lung Disease" while
    Cochrane's ``reference.source`` carries only "International Journal of
    Tuberculosis and Lung Disease" -- without stripping the leading "The "
    and the colon-delimited subtitle, these would never compare equal.

    The order of the ``" : "`` and ``" = "`` strips does not matter: both are
    "drop from the first match to end of string" rules, so applying either
    first still leaves the other's delimiter (if it occurs earlier) exposed
    for the second rule to catch -- the net effect is always a cut at
    whichever delimiter occurs first in the original string."""
    if not name:
        return ""
    text = name.strip()
    text = _NLM_SUBTITLE_RE.sub("", text)
    text = _NLM_PARALLEL_TITLE_RE.sub("", text)
    text = text.replace("&", " and ")
    text = _LEADING_THE_RE.sub("", text)
    text = text.lower()
    decomposed = unicodedata.normalize("NFKD", text)
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    stripped = _NON_WORD_WS_RE.sub(" ", without_marks)
    return _WS_RE.sub(" ", stripped).strip()


# ---------------------------------------------------------------------------
# Index building + lookup.
# ---------------------------------------------------------------------------
def build_journal_index(entries: Iterable[JournalCatalogueEntry]) -> tuple[JournalIndex, int]:
    """Build a ``normalize_journal_name(...) -> MedAbbr`` lookup index from
    parsed catalogue entries. Returns ``(index, ambiguous_key_count)``.

    Indexes ``JournalTitle``, ``MedAbbr`` AND ``IsoAbbr`` (so a
    ``reference.source`` that is already an abbreviation still resolves --
    it just maps to itself). Only entries carrying a non-empty ``MedAbbr``
    are indexed at all -- nothing else is useful to retry ECitMatch with.

    Maps ONLY when the match is unique: if two or more catalogue rows
    normalise to the same key, that key is dropped from the index entirely
    (looked up later, it returns ``None`` the same way a completely unknown
    journal does) -- never picked arbitrarily. This matters more here than
    almost anywhere else in the pipeline: ECitMatch trusts the journal it is
    given and a match built on it feeds ``verify_candidate`` rule (3)
    (``bibliographic_match=True``), so a wrong journal produces a
    *confidently wrong* PMID, not just a missed one."""
    candidates: dict[str, set[str]] = {}
    for entry in entries:
        abbr = entry.med_abbr.strip()
        if not abbr:
            continue
        for raw_name in (entry.journal_title, entry.med_abbr, entry.iso_abbr):
            key = normalize_journal_name(raw_name)
            if not key:
                continue
            candidates.setdefault(key, set()).add(abbr)

    index: JournalIndex = {}
    ambiguous_key_count = 0
    for key, abbrs in candidates.items():
        if len(abbrs) == 1:
            index[key] = next(iter(abbrs))
        else:
            ambiguous_key_count += 1
    return index, ambiguous_key_count


def load_journal_index(catalogue_path: Path) -> Optional[JournalIndex]:
    """Offline: read + parse an already-fetched catalogue file into a lookup
    index. Returns ``None`` (never raises) when the file is absent or
    unreadable, so a caller with no catalogue cached yet degrades silently
    to pre-issue-#21 behaviour -- see :func:`fetch_nlm_journal_catalogue`
    and the ``fetch-nlm-journals`` CLI command, which populate it."""
    try:
        text = catalogue_path.read_text(encoding="utf-8")
    except OSError:
        return None
    index, ambiguous_key_count = build_journal_index(parse_catalogue_text(text))
    if ambiguous_key_count:
        logger.info(
            "nlm_journals: %d ambiguous normalized key(s) dropped from the index "
            "(multiple catalogue entries collided; mapping any of them would risk "
            "a confidently-wrong ECitMatch retry)",
            ambiguous_key_count,
        )
    return index


# ---------------------------------------------------------------------------
# Variant retry (issue #21 round 2) -- a raw `reference.source` that misses
# the index outright is retried against a small ordered set of rewrites
# before giving up. Each variant is derived from the RAW source independently
# (never chained onto a previous variant) and run through the exact same
# `index.get(normalize_journal_name(variant))` lookup as the raw source, so
# every variant gets the same "ambiguous key -> None, never a guess"
# guarantee for free -- see build_journal_index.
# ---------------------------------------------------------------------------
_TRAILING_PERIOD_RE = re.compile(r"\.\s*$")
# A bracketed suffix at the very end of the string, e.g. "Trials [electronic
# Resource]" or "Journal Canadien d'Anesthesie [Canadian Journal of
# Anaesthesia]". Anchored to the end (`\s*$` after the closing bracket) so it
# only fires on a genuine trailing annotation, not a stray "[" mid-title.
_BRACKET_SUFFIX_RE = re.compile(r"^(.*\S)\s*\[(.+)\]\s*$")
# A subtitle separated by a SPACED dash rather than a colon, e.g. NLM's own
# "Journal of Trauma" carries no subtitle at all, while the Cochrane
# reference.source seen live is "Journal of Trauma - Injury, Infection and
# Critical Care". Matched on a dash with whitespace on BOTH sides (ASCII
# hyphen, en dash, em dash) so a word-internal hyphen with no surrounding
# space -- e.g. "Evidence-Based Complementary and Alternative Medicine" --
# is never split; only a genuine " - "/" -- "/" -- " style separator is.
_HYPHEN_SUBTITLE_RE = re.compile(r"\s+[-–—]\s+")


def _source_variants(source: str) -> list[str]:
    """Build the ordered list of rewrites :func:`nlm_abbreviation` tries for
    ``source``, starting with ``source`` itself unchanged.

    Order (raw source first, so nothing that maps today changes):

    1. Raw ``source`` (existing behaviour, unchanged).
    2. Trailing period stripped (``"Foo."`` -> ``"Foo"``).
    3. A bracketed suffix ``"Text [Inside]"`` at the end of the string --
       pre-bracket text first, then the bracket contents.
    4. A colon split on the FIRST ``:`` only -- left side first, then the
       right side.
    5. A spaced-dash split on the FIRST such dash only (see
       ``_HYPHEN_SUBTITLE_RE``) -- LEFT side only, unlike the colon rule:
       the text after a dash-separated subtitle is generally not itself a
       plausible journal name the way the text after a colon-separated
       subtitle can be (e.g. "JOGC" in rule 4's colon case), so there is no
       matching benefit to trying it, only extra false-match surface.

    Each rewrite is computed from the raw ``source``, not from a previous
    rewrite -- these are independent guesses at "what NLM actually calls
    this journal", not a pipeline.

    Safety note on rules 4-5 (colon/dash split): these are the LOOSEST of
    the rules, because a short fragment like "Clinical Report" could
    uniquely (and wrongly) match some unrelated journal in the catalogue.
    This is acceptable ONLY because a wrong journal name here cannot easily
    become a wrong PMID: downstream, ECitMatch still has to match year +
    volume + first page + author surname, and any candidate it returns
    still has to pass ``verify_candidate``'s exact-year + exact-author +
    near-title gate (see ``tasks/resolve_task2_pmids.py``). This
    journal-variant mapping must NOT be reused in any context where the
    journal name alone is trusted."""
    variants = [source]

    trailing_period_stripped = _TRAILING_PERIOD_RE.sub("", source).strip()
    if trailing_period_stripped and trailing_period_stripped != source:
        variants.append(trailing_period_stripped)

    bracket_match = _BRACKET_SUFFIX_RE.match(source)
    if bracket_match:
        pre_bracket = bracket_match.group(1).strip()
        bracket_contents = bracket_match.group(2).strip()
        if pre_bracket:
            variants.append(pre_bracket)
        if bracket_contents:
            variants.append(bracket_contents)

    if ":" in source:
        left, _sep, right = source.partition(":")
        left = left.strip()
        right = right.strip()
        if left:
            variants.append(left)
        if right:
            variants.append(right)

    hyphen_parts = _HYPHEN_SUBTITLE_RE.split(source, maxsplit=1)
    if len(hyphen_parts) > 1:
        pre_hyphen = hyphen_parts[0].strip()
        if pre_hyphen:
            variants.append(pre_hyphen)

    return variants


def has_spaced_dash_subtitle(source: str) -> bool:
    """True when ``source`` contains the spaced-dash subtitle separator
    :func:`_source_variants` rule 5 splits on. Public (unlike
    ``_HYPHEN_SUBTITLE_RE`` itself) so a caller outside this module can
    decide "would fix B's new variant rule possibly change anything for
    this source" without reaching into a private regex -- used by
    ``tasks/resolve_task2_pmids.py``'s ``_citation_matcher_cache_key`` to
    narrowly invalidate only the (small) set of cached rows this rule can
    actually affect, rather than every ``citation_matcher`` row corpus-wide."""
    return bool(source) and bool(_HYPHEN_SUBTITLE_RE.search(source))


def nlm_abbreviation(source: str, index: Optional[JournalIndex]) -> Optional[str]:
    """Look up ``source``'s NLM ``MedAbbr`` in ``index``, or ``None`` when
    ``index`` is ``None`` (no catalogue cached -- see :func:`load_journal_index`),
    ``source`` is empty, or no catalogue entry (nor any of ``source``'s
    variants -- see :func:`_source_variants`) normalises to the same key
    (including a key dropped for being ambiguous -- see
    :func:`build_journal_index`)."""
    if not index or not source:
        return None
    for variant in _source_variants(source):
        key = normalize_journal_name(variant)
        if not key:
            continue
        hit = index.get(key)
        if hit:
            return hit
    return None
