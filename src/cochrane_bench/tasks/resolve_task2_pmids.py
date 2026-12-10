"""Task 2 PMID resolution (issue #3, PR 2/3): verify each
``PackageReferenceEvidence`` recovered by PR1's data-package pipeline
against real NCBI records, producing one ``ReferenceResolution`` row per
reference.

Network-dependent (NCBI ESearch/EFetch/ECitMatch), so this module mirrors
``tasks/screening.py``'s house style: an injectable ``requests.Session`` for
testability, incremental persistence (one ``append_jsonl`` per reference --
a crash mid-run loses at most the row in flight), and a resume-by-cache
(rather than resume-by-file-presence) model.

Resolution order per reference, stopping at the first *verified* result:
``embedded_pubmed_raw`` -> DOI search -> NCBI Citation Matcher (ECitMatch)
-> bibliographic search (journal+volume+first-page only; see
``_attempt_bibliographic_search``) -> title+year search -> relaxed
AND-of-title-words search (see ``_attempt_title_words``) -> journal+page
search (volume-free, for a corrupted-volume reference; see
``_attempt_journal_page_search``) -> author+journal search (last resort,
issue #17 step 7; see ``_attempt_author_journal_search``). See
``data_io/pubmed_client.py`` for the ECitMatch request/response contract
this module relies on (confirmed live against the real endpoint on
2026-07-23 -- see that module's docstring and this PR's report for the
confidence level and exact fixtures).

A reference that exhausts every eligible method without a verified result
is classified by ``classify_unresolved`` into WHY it stayed unresolved
(``registry_record`` / ``non_journal_version`` / ``preprint_version`` /
``insufficient_metadata`` / ``no_match_found``) -- a pure, offline function
of the reference alone, never of a search result (CLAUDE.md: a transient
empty search must never be recorded as a permanent "not in PubMed").

Caching design (why a single ``cache_key`` per row is enough): each method
has its own cache-key *namespace* (``"v1:{method}:..."`` -- the method name
is embedded in the key, so different methods can never collide), and this
module treats the loaded/growing cache as a per-*method* index, not a
per-*reference* one: a cache hit at any pipeline step, for any reference,
supplies just that one method's own outcome (extracted from whichever
stored row happens to carry it, filtered by ``Task2PmidCandidate.method``
-- never a whole prior reference's *other* fallen-through methods, which
would contaminate an unrelated reference's audit trail). This is what
makes "two references, same DOI, one network call" correct: the DOI
cache-key is a pure function of the normalized DOI alone. ``title_words``
is the one exception to the ``v1:`` prefix -- its cache key is bumped to
``v3:title_words:...`` (see ``_title_words_cache_key``) because issue #17
chunk B restaged it into several fallback queries, then issue #17 step 7
added a second, author-constrained query variant per stage, so its cached
answer is now a function of the whole strategy, not one word list.

Known limitation (documented, not fixed here -- see PR2 report): only a
reference's *terminal* method (the one that decided its final status) is
guaranteed to persist to disk under its own cache key, because
``ReferenceResolution`` stores exactly one ``cache_key`` per row. An
*intermediate* rejected method (tried, fell through, not the terminal one)
is only cached in-memory for the current run; a future process run may
redundantly re-attempt it. This costs a few extra, harmless network calls
on re-runs.

What a cache hit actually trusts from the stored row (search-cached /
verification-always-recomputed split -- a real bug this split fixes, see
the PR3 report's "TRAAP-2" case): only the candidate PMIDs a method's
search turned up are read from a cached row -- that is a pure function of
the cache key, so it is safe to reuse for any reference that happens to
produce the same key. Each candidate's ``verified`` flag is NEVER trusted
from the cached row, because ``verify_candidate``'s decision depends
primarily on the CURRENT reference's own title/author/year, which a cache
key does not capture (``citation_matcher``'s key, for instance, is
``source|year|volume|first_page|surname`` -- deliberately title-free, so
two references with the same fingerprint and different titles must not
get each other's verdict). So on every cache hit, ``_resolve_reference``
re-runs the cached PMIDs back through ``_verify_pmids`` against the
reference actually being resolved -- consulting the EFetch record cache
only, never ESearch/ECitMatch -- to get a verdict specific to that
reference. This is what keeps two different references sharing one cache
key both correct, at the cost of nothing beyond an occasional
record-cache-only EFetch top-up (never a full re-search).

EFetch record cache (``paths.py``'s ``efetch_record_cache``, one
``ArticleRecord`` per PMID, ``data/interim/{tier}/efetch_record_cache.jsonl``):
separate from the ``ReferenceResolution`` cache above, and separately
threaded through every attempt fn as an explicit parameter rather than a
module-level global (keeps tests isolated). ``resolve_tier_pmids`` prewarms
it up front from every candidate PMID already seen in
``pmid_resolution_cache.jsonl`` (see ``_prewarm_record_cache``), so that
re-verifying every reference after a ``verify_candidate`` matching-logic
change -- exactly what this PR's citation-normalization fix requires --
costs zero network calls once the cache is warm, instead of re-running
EFetch for all ~4,400 references from scratch.

``reverify_tier_pmids``/``reverify-task2-pmids`` (offline reverification):
a separate, cheaper way to apply exactly that kind of matching-logic change
to the ~3,200 rows already sitting in ``pmid_resolution_cache.jsonl`` --
re-decides every non-``resolved`` row from the candidate PMIDs and
``ArticleRecord``s already on disk, with NO ESearch/ECitMatch call at all
(only an optional, bounded EFetch top-up -- see its own docstring below for
why this is a better fit than ``resolve-task2-pmids --refresh-unresolved``,
which re-queries NCBI from scratch for every stale row).
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Iterable, Optional

import requests

from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl_atomic
from cochrane_bench.data_io.cochrane_data_package import normalize_doi
from cochrane_bench.data_io.nlm_journals import (
    JournalIndex,
    has_spaced_dash_subtitle,
    load_journal_index,
    nlm_abbreviation,
)
from cochrane_bench.data_io.pubmed_client import (
    CITATION_MATCHER_MIN_DELAY,
    EFETCH_BATCH_SIZE,
    citation_matcher_lookup,
    efetch_by_pmids,
    esearch,
    esearch_bounded,
    search_by_doi,
)
from cochrane_bench.paths import nlm_journal_catalogue_path, resolve_tiers, tier_paths
from cochrane_bench.schemas import (
    ArticleRecord,
    CitationMatcherQuery,
    CitationMatcherResult,
    PackageReferenceEvidence,
    PackageStudyEvidence,
    ReferenceResolution,
    Task2Evidence,
    Task2PmidCandidate,
)
from cochrane_bench.text_utils import (
    author_names_equal,
    citation_match_key,
    citation_squash_key,
    first_page,
    journals_match,
    normalize_title,
    numeric_runs_equal,
    split_author_name,
    titles_near_match,
)

logger = logging.getLogger(__name__)

_METHOD_ORDER = (
    "embedded",
    "doi",
    "citation_matcher",
    "bibliographic_search",
    "title_year",
    "title_words",
    # journal_page_search (issue #17, owner's audit, comment 5445770162,
    # cause 3 of 3): a genuine INSERTION here, not an append -- placed
    # immediately BEFORE author_journal_search per this tuple's own ordering
    # principle (see _attempt_bibliographic_search's docstring: a more
    # targeted method belongs ahead of a looser one). journal_page_search is
    # strictly narrower than author_journal_search -- four coordinates
    # (journal, first page, author, optional year) vs three (journal,
    # author, optional year) -- so author_journal_search stays the LAST,
    # loosest resort and journal_page_search goes just ahead of it, not
    # after it. One-time cost of inserting ahead of an existing method
    # (CLAUDE.md "Inserting a method into _METHOD_ORDER"): every reference
    # author_journal_search had already resolved on a prior run now hits
    # journal_page_search's brand-new cache namespace FIRST on the next run
    # -- one extra live ESearch per such reference (the owner measured this
    # at 4 references), and if journal_page_search's own query also
    # resolves it, that row's `method` changes from `author_journal_search`
    # to `journal_page_search` (in principle `resolved_pmid` could change
    # too, if the two disagree).
    "journal_page_search",
    # author_journal_search MUST stay last (issue #17 step 7): inserting a
    # method before an existing one re-attempts every reference that
    # existing method already resolved, under a brand-new cache namespace
    # (see the module-level note this repeats -- CLAUDE.md "Inserting a
    # method into _METHOD_ORDER"). Appending it here means only references
    # every earlier method left unresolved ever reach it. journal_page_search
    # above is the exception that proves this rule -- see its own comment
    # for why an insertion ahead of author_journal_search specifically is
    # the intended, one-time trade, not a violation of it.
    "author_journal_search",
)
_JOURNAL_ARTICLE_TYPES = {"JOURNAL_ARTICLE", "JOUR"}
_NUMERIC_RE = re.compile(r"^\d+$")
# _attempt_bibliographic_search's ESearch hit cap (see that function's
# docstring): a loose journal[TA] match combined with a volume+first-page
# pair could in principle still match broadly (a journal recognized under
# several TA aliases, or a volume/page pair that collides across a large
# multi-part-issue journal), so results above this cap are treated the same
# way _attempt_title_words treats an over-cap stage -- recorded as rejected
# on COUNT alone, never EFetched.
_BIBLIOGRAPHIC_SEARCH_MAX_HITS = 50
# _attempt_title_year's year-less branch (issue #17 chunk B): dropping the
# `[pdat]` clause removes the only non-title constraint that query ever had,
# so an exact-phrase title search alone can still match broadly for a
# generic-enough title -- capped and handled exactly like
# _BIBLIOGRAPHIC_SEARCH_MAX_HITS / _TITLE_WORDS_MAX_HITS above: an over-cap
# `count` is recorded as a single rejected candidate naming the real total,
# never EFetched. The year-bearing branch is unaffected -- its `[pdat]`
# clause already does that narrowing job, so it keeps using plain,
# uncapped `esearch`.
_TITLE_YEAR_NO_YEAR_MAX_HITS = 50
# _attempt_author_journal_search's ESearch hit cap (issue #17 step 7): same
# reasoning as _BIBLIOGRAPHIC_SEARCH_MAX_HITS -- an author surname AND a
# journal[ta] could still match broadly for a common surname in a
# high-volume journal, so an over-cap count is rejected on COUNT alone,
# never EFetched.
_AUTHOR_JOURNAL_SEARCH_MAX_HITS = 50
# _attempt_journal_page_search's ESearch hit cap (issue #17, owner's audit,
# comment 5445770162): same reasoning as _BIBLIOGRAPHIC_SEARCH_MAX_HITS --
# dropping the volume term (the whole point of this method) trades away one
# of the four coordinates that would otherwise narrow the query, so a common
# surname + first page in a high-volume journal could still match broadly.
# Over-cap is handled identically to every other stage in this module: a
# single rejected candidate naming the real count, zero EFetch calls.
_JOURNAL_PAGE_SEARCH_MAX_HITS = 50
# verify_candidate rule (3) (bibliographic-corroborated prefix match): the
# shorter of the two citation_match_key()s must be at least this long before
# a prefix relationship is trusted -- guards against a short, generic title
# ("Letter") trivially prefix-matching an unrelated longer one.
_BIBLIOGRAPHIC_PREFIX_MIN_LEN = 30

# verify_candidate path (d) (no personal author on either side): a bare
# "no author" placeholder recorded AS the reference's first author string
# itself, matched case-insensitively -- distinct from ref_author_raw being
# empty (missing entirely), but treated the same way by that path because
# neither case leaves an author to corroborate against. Real corpus case:
# an unsigned BMJ 1967 item, reference first author "Anonymous".
_NO_AUTHOR_SENTINELS = frozenset({"anonymous", "anon"})


# ---------------------------------------------------------------------------
# Eligibility / small field helpers
# ---------------------------------------------------------------------------
def _is_journal_article(reference_type: str) -> bool:
    """Both PR1 source vocabularies for "this reference is a journal
    article": JSON-sourced package references carry RevMan's own
    ``"JOURNAL_ARTICLE"``; RIS-sourced references (the excluded side, and
    the included-side RIS fallback) carry the RIS ``TY`` tag value
    ``"JOUR"``. Both are eligible for citation-matcher/title-year; anything
    else (including empty string) is not -- but stays eligible for DOI
    resolution, which doesn't depend on venue type."""
    return (reference_type or "").strip().upper() in _JOURNAL_ARTICLE_TYPES


def _first_page(pages: str) -> str:
    """ECitMatch wants a single first-page number; PackageReferenceEvidence
    stores a joined "start-end" range (see
    cochrane_data_package._join_pages). Take the part before the first
    hyphen."""
    if not pages:
        return ""
    return pages.split("-", 1)[0].strip()


def _first_author_surname(authors: list[str]) -> str:
    """First author's surname, tolerant of the two upstream shapes this
    corpus mixes: ``ArticleRecord.authors`` / JSON-sourced
    ``PackageReferenceEvidence.authors`` are ``"Surname Initials"``
    (space-separated, e.g. ``"Smith JA"`` / ``"Adriaens K"``); RIS-sourced
    ``PackageReferenceEvidence.authors`` are ``"Surname,Initials"`` (comma,
    no space, e.g. ``"Adkison,S.E."``).

    Thin wrapper around ``text_utils.split_author_name`` -- kept as its own
    function because other call sites (``_citation_matcher_cache_key``,
    ``_attempt_citation_matcher``'s ``CitationMatcherQuery.author_surname``)
    need a bare, lowercased surname string, not the ``(surname, initials)``
    pair ``verify_candidate``'s author gate needs. Previously implemented as
    "cut at whichever of ','/' ' comes first", which truncated a MULTI-WORD
    surname in the space shape (``"Abd El-Kafy EM"`` -> ``"abd"``, unable to
    ever match a reference's ``"El-Kafy E"``) -- ``split_author_name`` splits
    at the LAST token instead, recovering the full surname.

    Cache-key side effect: this function's return value feeds
    ``_citation_matcher_cache_key`` and the outgoing
    ``CitationMatcherQuery.author_surname``. Fixing the multi-word-surname
    truncation therefore changes the ``v1:citation_matcher:`` cache key for
    exactly the references it affects (e.g. ``"Abd El-Kafy EM"``: ``abd`` ->
    ``abd el-kafy``), so those references lose their existing cache hit and
    get re-queried against ECitMatch on the next network run -- submitting a
    different (more correct) surname this time. That re-query is the
    intended, one-time consequence of this fix, not a regression."""
    if not authors:
        return ""
    surname, _ = split_author_name(authors[0])
    return surname.lower()


# ---------------------------------------------------------------------------
# Unresolved-reason classification (P2a; relabeled per issue #17 item 6). A
# pure, offline function of the reference alone -- never of a search result.
# CLAUDE.md: a transient empty search recorded as "this reference is not in
# PubMed" becomes a permanent wrong answer the moment it's cached, so the
# three structural labels below (``registry_record`` / ``non_journal_version``
# / ``preprint_version``) may ONLY be derived from structural facts about the
# reference itself (it's a trial-registry record / a non-journal
# reference_type / a preprint) -- never from the fact that ESearch/ECitMatch
# came back empty. Each label is a claim about THIS CITED VERSION only, never
# about the study: a conference-abstract reference tagged
# ``non_journal_version`` may still have a separate PubMed-indexed journal
# publication elsewhere (issue #17: Pope 2024 -> PMID 38531658). Everything
# that isn't one of those structural cases, and isn't simply missing the
# metadata needed to query at all, is "no_match_found": an honest "we
# searched and didn't find it" that explicitly does NOT claim PubMed doesn't
# have it.
# ---------------------------------------------------------------------------
_NON_JOURNAL_REFERENCE_TYPES = {
    "CONFERENCE_PROC",
    "CPAPER",
    "UNPB",
    "UNPUBLISHED",
    "PCOMM",
    "BOOK",
    "BOOK_SECTION",
}

# Trial-registry hosts, matched case-insensitively as a substring of
# `reference.source`. "who.int/trialsearch" is a subset of "trialsearch" and
# so is redundant in practice; kept explicit anyway to match the documented
# list exactly.
_REGISTRY_SOURCE_HOSTS = (
    "clinicaltrials.gov",
    "trialsearch",
    "who.int/trialsearch",
    "isrctn",
    "chictr",
    "umin.ac.jp",
    "irct.ir",
    "ctri.nic",
    "drks",
    "anzctr",
    "euctr",
    "clinicaltrialsregister",
)

# Trial-registry accession prefixes, matched case-insensitively against the
# START of `study_id`. Each entry pairs a literal prefix with whether a
# trailing digit is required right after it (the brief's "NCT<digit>" etc.
# notation) -- e.g. "NCT" alone (no digit) is NOT a registry accession, but
# "CTRI/", "ChiCTR", "JPRN", "EUCTR", "PACTR", "SLCTR", "TCTR" require no
# digit at all.
_REGISTRY_ACCESSION_RE = re.compile(
    r"^(NCT\d|IRCT\d|CTRI/|ChiCTR|ISRCTN\d|UMIN\d|JPRN|DRKS\d|ACTRN\d|EUCTR|NTR\d|PACTR|SLCTR|TCTR|KCT\d)",
    re.IGNORECASE,
)


def _is_trial_registry(reference: PackageReferenceEvidence, study_id: str) -> bool:
    source = (reference.source or "").lower()
    if any(host in source for host in _REGISTRY_SOURCE_HOSTS):
        return True
    return bool(_REGISTRY_ACCESSION_RE.match((study_id or "").strip()))


def _is_preprint(reference: PackageReferenceEvidence) -> bool:
    """Verified by full census (all 128 preprint references in the corpus
    queried against PubMed, 0 found) -- see P2a brief."""
    if reference.doi and normalize_doi(reference.doi).startswith("10.1101"):
        return True
    source = (reference.source or "").lower()
    return "medrxiv" in source or "biorxiv" in source


def classify_unresolved(reference: PackageReferenceEvidence, study_id: str) -> str:
    """Classify WHY ``reference`` ended up unresolved, from the reference's
    own fields alone (no network access, no dependence on what any search
    attempt returned).

    Checked in order:

    1. ``insufficient_metadata`` -- no title, OR (no ``pub_year`` AND no
       ``authors``): there was never enough to query at all. Checked first
       so it takes precedence over the structural version-label rules below
       (a registry-accession ``study_id`` with no title is still "we had
       nothing to query", not a confirmed version determination).
    2. ``registry_record`` / ``non_journal_version`` / ``preprint_version``
       -- a trial-registry record, a non-journal ``reference_type``
       (conference proceedings, unpublished, personal communication,
       book/book-section), or a preprint (medRxiv/bioRxiv DOI or source),
       respectively. These are structural facts about THIS CITED VERSION of
       the reference, never inferred from a search result -- and never a
       claim that the underlying study has no PubMed-indexed version at all
       (its journal publication, if any, may still be found under a
       separate reference/PMID).
    3. ``no_match_found`` -- everything else, including a plain journal
       article whose ``reference_type`` happens to be recorded as something
       generic like ``GEN``/``OTHER`` in the source data (real corpus rows
       carry venues like "Journal of the American Geriatrics Society" under
       exactly those types -- see the regression-guard test for this).
    """
    if not reference.title or (not reference.pub_year and not reference.authors):
        return "insufficient_metadata"
    if _is_trial_registry(reference, study_id):
        return "registry_record"
    if (reference.reference_type or "").strip().upper() in _NON_JOURNAL_REFERENCE_TYPES:
        return "non_journal_version"
    if _is_preprint(reference):
        return "preprint_version"
    return "no_match_found"


def verify_candidate(
    candidate: ArticleRecord,
    reference: PackageReferenceEvidence,
    *,
    bibliographic_match: bool = False,
) -> bool:
    """Accept ``candidate`` (a fetched PubMed record) as a true match for
    ``reference`` only on a strict signal -- this repo has no
    fuzzy-matching library, so a wrong PMID silently entering gold data is
    worse than leaving a reference unresolved:

      (1) DOI match (both normalized via
          ``cochrane_data_package.normalize_doi``), OR
      (2) Strict match: exact ``pub_year`` match, first-author name match
          (``text_utils.author_names_equal`` -- see below), AND title match,
          where "title match" is EITHER citation-normalized title
          (``text_utils.citation_match_key`` -- NOT ``normalize_title``; see
          that function's docstring for why a plain ``normalize_title``
          comparison structurally fails on PubMed's trailing period /
          translated-title ``[...]`` wrapper) EXACTLY equal, OR
          ``text_utils.titles_near_match`` -- a bounded fuzzy-title
          allowance (``difflib.SequenceMatcher`` ratio >= 0.95 on the two
          ``citation_match_key``s, or whitespace-squashed equality, with a
          30-character floor on the shorter key) for text damage an exact
          comparison can't absorb: British/American spelling, trademark
          signs, Greek letters spelled out as ASCII, source typos, ligature
          damage, lost/inserted spaces, a dropped/inserted article. Measured
          on the real corpus: manually reviewing all 99 distinct pairs a
          0.95 threshold newly accepts (at exact year + exact author) found
          zero false positives; the nearest REJECTED pair at that ratio is
          PMID 34018294 at 0.94 ("self-managed" vs "medical" abortion) --
          checked directly against NCBI EFetch, this is in fact the SAME
          paper (same journal/volume/page range/year/first author; the
          Cochrane package just carries a variant title wording), so it is
          a KNOWN FALSE NEGATIVE the 0.95 floor costs, not evidence for the
          threshold. See ``text_utils.py``'s comment above
          ``_TITLE_NEAR_MATCH_RATIO_THRESHOLD`` for the full bibliographic
          evidence and the follow-up (parsing volume/first-page into
          ``ArticleRecord`` would let this pair be accepted on
          bibliographic identity without touching the title threshold). OR

      (3) Bibliographically-corroborated match -- ONLY when
          ``bibliographic_match=True`` (set by ``_attempt_citation_matcher``,
          whose candidate already independently matched journal + year +
          volume + first page + author surname via NCBI's ECitMatch, so a
          title-level prefix relationship is corroborating evidence rather
          than the sole signal): first-author name match, publication
          year within 1, AND one title key is a word-boundary prefix of (or
          equal to) the other with the shorter key at least
          ``_BIBLIOGRAPHIC_PREFIX_MIN_LEN`` characters long -- e.g. PubMed
          appending a collective-author study-group name onto the Cochrane
          reference's plain title.

    Rule (3) never fires for a candidate that did not come from ECitMatch
    (``bibliographic_match`` defaults to ``False``). Anything else --
    including a near-but-not-exact title with no bibliographic or journal
    corroboration, or a mismatched year/author -- is rejected.

    The author gate is a HARD requirement on the fuzzy-title branch above,
    never bypassed -- the single most important precision fact behind that
    threshold: the reference "Misoprostol for the prevention of postpartum
    hemorrhage" (Bugalho A, 2001) has BOTH a TRUE match, PMID 11336714
    "Misoprostol for prevention of postpartum hemorrhage." (ratio 0.9623,
    author ``Bugalho A`` matches), AND a FALSE match, PMID 11793636
    "Misoprostol in the prevention of postpartum hemorrhage." (ratio 0.9541,
    author ``Mategrano VA`` does NOT match) -- 0.008 apart in ratio, with
    ONLY the author gate separating them. ``author_names_equal`` additionally
    tolerates a dropped surname particle (``"El-Kafy"`` vs ``"Abd
    El-Kafy"``) and, on the exact-or-squash-equal title path only (see
    "Given-name/surname swap" below), a given-name/surname swap between
    sources (``"Quentin,O."`` vs ``"Ollier Q"``) -- both as NAME-EQUALITY
    rules, never as a gate bypass, so the Bugalho/Mategrano pair (not a
    swap, not a fragment) still correctly fails it.

    Collective-author waiver: when the candidate has NO personal author
    (``candidate.authors`` empty -- e.g. a PubMed record whose only
    ``<Author>`` is a ``<CollectiveName>`` study group, see
    ``schemas.ArticleRecord.collective_authors``) but DOES carry a
    collective author, the personal-author requirement is waived -- but
    ONLY together with an exact year AND an exact-or-squash-equal title;
    this waiver never extends to the ratio>=0.95 branch, which has no
    author corroboration left to fall back on once the surname gate is gone.
    NOTE: every row already written to the on-disk
    ``efetch_record_cache.jsonl`` was parsed by the PARSER THAT PREDATES
    ``collective_authors`` and therefore carries ``collective_authors: []``
    unconditionally -- including rows that actually have a PubMed
    ``<CollectiveName>``. Parsing the element correctly from here on does
    not retroactively repair those already-cached rows, so an offline
    ``reverify-task2-pmids --offline`` run (which only re-runs
    ``verify_candidate`` over cached candidates, see that command's
    docstring) cannot recover collective-author matches this waiver would
    otherwise catch -- that needs a targeted re-fetch of the affected PMIDs,
    not just a re-verify.

    Given-name/surname swap: the author gate (:func:`text_utils
    .author_names_equal`) accepts a swap (``allow_swap=True``) ONLY on the
    exact-or-squash-equal title path below, never on the ratio>=0.95 path --
    "loosen one gate at a time": stacking a loosened author check with a
    loosened title check lets two independently weak signals combine into a
    false accept (issue #17, chunk A round 2). The surname-fragment (dropped
    particle) and whitespace-squash reconciliations stay available on BOTH
    title paths -- they are deterministic name normalization, not a
    relaxation, so they carry no such risk.

    Journal-corroborated year relaxation (issue #17's definition-of-done
    audit): ``candidate`` and ``reference`` both carry an independent
    bibliographic field none of the rules above ever look at --
    ``candidate.journal`` / ``reference.source`` (compared via
    :func:`text_utils.journals_match`,
    which tolerates PubMed's decorated journal titles against the Cochrane
    package's plain ones -- see that function's docstring). A 261-reference
    audit of the ``no_match_found`` bucket found real true matches that
    rule (2) rejects purely because ``pub_year`` differs by 1-2 (online-
    first vs print) or is missing from the reference entirely, even though
    title, author, AND journal all agree. Journal corroboration is what
    makes relaxing the year tolerance safe here: it is used ONLY to unlock
    the four additional paths below, and never weakens rules (1)-(3) above.
    All four additionally require the author gate in its STRICT form
    (``author_names_equal(..., allow_swap=False)``) -- never the
    swap-tolerant form rule (2)'s exact-title branch uses -- because
    stacking a loosened author check onto an already-loosened year check is
    exactly the two-independently-weak-signals risk the given-name/surname
    swap restriction above exists to avoid ("loosen one gate at a time").

      (a) Year drift, exact title: title EXACT-or-squash + strict author +
          journal match + ``abs(candidate.pub_year - reference.pub_year) <=
          2`` -- accept. Real case: an "Am J Clin Pathol" reference dated
          2021 whose PubMed record is dated 2022 (online-first vs print).
      (b) Year drift, near title: :func:`text_utils.titles_near_match` +
          strict author + journal match + year drift <= 1 -- accept.
          Deliberately TIGHTER than (a), not merged with it: a near title is
          already one relaxation (a bounded fuzzy-text allowance), so
          stacking a second independent relaxation (year) on top gets LESS
          room, not the same amount. Real cases: a "Clin Microbiol Infect"
          reference dated 2019 whose PubMed record is dated 2020, and a "J
          Matern Fetal Neonatal Med" reference dated 2017 whose PubMed
          record is dated 2019.
      (c) Reference year absent: ``reference.pub_year is None`` -- rather
          than the unconditional reject every other path applies when
          EITHER side's year is missing, see the year check below -- AND
          ``candidate.pub_year is not None``, title EXACT-or-squash OR
          NEAR, strict author, AND journal match -- accept. A missing
          CANDIDATE year still rejects unconditionally regardless of this
          path: a candidate with no year of its own gives nothing to
          corroborate against. Real case: an "ANZJOG" reference with no
          recorded year at all -- Mirghafourvand, PMID 25688820. This is
          the ONLY acceptance path a year-less reference has: it requires
          ``journals_match(reference.source, candidate.journal)``, which is
          exactly why ``_title_year_cache_key`` requires a non-blank
          ``reference.source`` before making a year-less reference eligible
          to search at all (issue #17 chunk B, search side) -- a year-less
          reference with no journal string could never be accepted by
          anything below, so searching for it would spend a network call
          that can never pay off. Before that search-side change, this path
          was reachable only INCIDENTALLY -- if some OTHER method's search
          (``bibliographic_search``, ``title_words``) happened to also
          surface the right candidate for a year-less reference; it now has
          ``_attempt_title_year``'s dedicated year-less query feeding it
          directly.
      (d) No personal author on either side: ``candidate.authors`` is empty
          AND the reference's first author is either missing entirely or is
          itself a no-author placeholder (case-insensitive
          ``"anonymous"``/``"anon"``, see ``_NO_AUTHOR_SENTINELS``) --
          title EXACT-or-squash, EXACT year (no drift allowed), AND journal
          match required: three corroborating signals standing in for the
          author gate that cannot be evaluated at all here. Deliberately
          NOT extended to a NEAR title or a drifted year -- with the author
          signal genuinely absent (not merely mismatched) on both sides,
          the other two signals get no additional slack. Real case: an
          unsigned BMJ 1967 item (reference first author recorded literally
          as "Anonymous"). Distinct from the pre-existing collective-author
          waiver above: that waiver requires the CANDIDATE to carry a
          ``<CollectiveName>``; this path fires when no personal author
          string exists on either side at all, collective or not.

      (e) Bibliographic identity (issue #17's definition-of-done audit):
          journal match (:func:`text_utils.journals_match`) AND
          ``reference.volume``/``candidate.volume`` both non-empty and
          equal once stripped and lowercased (an exact comparison -- e.g.
          ``"20 Suppl 1"`` is deliberately NOT reconciled against ``"20"``,
          unlike ``journals_match``'s own tolerant containment check) AND
          :func:`text_utils.first_page` of ``reference.pages`` and
          ``candidate.first_page`` both non-empty and equal, AND the STRICT
          author gate (``author_names_equal(..., allow_swap=False)``,
          recomputed here for the same "loosen one gate at a time" reason
          paths (a)-(c) recompute it). This is the STRONGEST signal
          available anywhere in this function -- journal + volume + first
          page pin an article uniquely (a page can only start one article),
          which is exactly what NCBI's own ECitMatch keys on (see
          ``data_io/pubmed_client.py``'s ``citation_matcher_lookup``). Until
          issue #17 chunk A added ``_attempt_bibliographic_search``, this
          path only ever fired incidentally -- a candidate some OTHER
          method's search happened to surface that also turned out to share
          journal/volume/first-page with the reference. It now also has a
          dedicated search feeding it directly (a plain ESearch on those
          same three bibliographic coordinates, no title/year/author in the
          query -- see that function's docstring), for references whose
          title is corrupted/translated/reordered or whose journal name
          ECitMatch's matcher does not recognize. It is the ONLY path with
          no title condition at all: with three
          independent bibliographic coordinates already pinning the
          article, and the author gate as a fourth, comparing titles adds
          nothing further to check -- unlike every other path, where title
          is one of at most two signals available. No year requirement
          either, for the same reason: four independent coordinates already
          make the match safe without needing a fifth. Every one of the
          four components must be genuinely PRESENT on both sides -- an
          empty ``candidate.volume``/``candidate.first_page`` (or an empty
          ``reference.volume``/``reference.pages``) is "we don't know", not
          "assume it matches", exactly like ``journals_match``'s own
          empty-field handling.

          Does nothing until ``candidate.volume``/``candidate.first_page``
          are actually populated: every row already sitting in
          ``efetch_record_cache.jsonl`` before the `refresh-record-cache`
          CLI command re-fetches it was parsed by a parser that predates
          these two ``ArticleRecord`` fields and so carries both as ``""``
          unconditionally -- see that field's CACHE-STALENESS comment in
          ``schemas.py``, the same trap already documented for
          ``collective_authors``.

          Real case this exists for: the Cochrane reference "Nortén H |
          BJOG | vol 129 | pages 151-9 | 2022" and PMID 34018294 ("Nortén H
          | BJOG: an international journal of obstetrics and gynaecology |
          vol 129 | pages 151-159 | 2022") are the same paper, but the
          title ratio (0.940) sits just under the 0.95 floor -- see
          ``test_verify_candidate_year_author_exact_ratio_just_under_
          threshold_is_a_known_false_negative`` and ``text_utils.py``'s
          comment above ``_TITLE_NEAR_MATCH_RATIO_THRESHOLD``. With
          volume/first-page now available, this pair resolves mechanically
          via this path instead of needing the title threshold moved at
          all.

      (f) Candidate year absent (as opposed to path (c)'s reference year
          absent): the fetched PubMed record itself has no ``pub_year`` at
          all. Bibliographic identity (journal + volume + first page, the
          same three coordinates path (e) uses) PLUS the STRICT author gate
          PLUS an EXACT-or-squash title -- five independent corroborating
          signals -- stand in for the year comparison this branch can never
          perform, since neither side has usable date information left once
          the candidate's own year is missing. Deliberately NOT extended to
          a NEAR title or to any volume/first-page reconciliation (e.g.
          ``"20 Suppl 1"`` vs ``"20"``): with the year signal gone entirely
          (not merely drifted, as in (a)-(c)), no other signal gets
          additional slack either -- "loosen one gate at a time" again.
          Real case: a cached PubMed record whose journal, volume, first
          page, first author, and title all agree exactly with the Cochrane
          reference, but whose parsed ``pub_year`` is ``None`` -- the PubMed
          record simply carries no year in a form the parser could recover.

      (g) First author swapped between sources: the reference's recorded
          first author is not the candidate's first author (and not a
          swap-reconciled match either, or rule (2)'s exact-title branch
          above would already have accepted it) -- but the "missing" author
          IS present elsewhere in the OTHER side's full author list. Real
          case: a Cochrane reference records first author "Aydemir,O.", but
          its true match, PMID 30775890, lists PubMed first author
          "Terzi HA" with "Aydemir O" as the SECOND author; journal, year,
          volume, and title all agree -- only which author each source
          chose to record first differs. Requires title EXACT-or-squash (no
          near-title relaxation -- see the Bugalho/Mategrano pair above for
          why a fuzzy title must never stack with a loosened author check),
          journal match, and an EXACT year (no drift -- this does NOT also
          get the journal-corroborated drift allowance (a)/(b) have, because
          that would stack two independently loosened gates). Every name
          comparison stays STRICT (``allow_swap=False``); only the
          author's POSITION within the list is relaxed, never the name-
          equality rule itself, so this path cannot be satisfied by a
          given-name/surname swap that rule (2) would have already
          accepted on the exact-title path.

      Corpus measurement (paths (f) and (g) together): after implementation,
      the OLD (pre-(f)/(g)) and NEW code were both run against the SAME
      frozen snapshot of ``efetch_record_cache.jsonl`` /
      ``pmid_resolution_cache.jsonl`` (a snapshot was required because a
      background ``resolve-task2-pmids`` run was concurrently mutating the
      live cache -- comparing against a moving target would not have been a
      valid before/after diff) -- 5,707 cached (reference, candidate) pairs
      compared, OLD accepted 3,508, NEW accepted 3,511. The 3 newly
      accepted: PMC12305759/Aydemir 2019/excluded/0 -> PMID 30775890 (path
      g), PMC12599494/Klonizakis 2022/included/4 -> PMID 34128486 (path f),
      PMC12661640/Shrestha 2020/included/0 -> PMID 33605236 (path f). Zero
      regressions -- no pair that OLD accepted became rejected under NEW.
    """
    if candidate.doi and reference.doi:
        if normalize_doi(candidate.doi) == normalize_doi(reference.doi):
            return True

    # A missing CANDIDATE year used to be an unconditional reject -- nothing
    # to corroborate against, on any path. Path (f) below is now the ONE
    # exception (see its comment for the real-corpus case this exists for);
    # every path below this point still needs `candidate.pub_year` to do
    # arithmetic/equality against `reference.pub_year` without raising, so
    # `candidate_year_missing` gates a dedicated early return -- once we
    # decide path (f) does or doesn't fire, we return immediately and never
    # let a `None` candidate year reach (a)-(e), rule (2), or rule (3) below.
    # A missing REFERENCE year, by contrast, must be allowed to reach path
    # (c) below (journal-corroborated, no year to compare at all); every
    # OTHER path still requires an exact ``candidate.pub_year ==
    # reference.pub_year`` match, which is trivially False (not an error)
    # when ``reference.pub_year`` is ``None``, so relaxing that check to
    # candidate-only is safe.
    candidate_year_missing = candidate.pub_year is None

    if not candidate.title or not reference.title:
        return False
    cand_key = citation_match_key(candidate.title)
    ref_key = citation_match_key(reference.title)
    # numeric_runs_equal() guards this exact/squash comparison too, not only
    # titles_near_match's fuzzy paths: citation_match_key() strips the "."
    # out of "1.0", so a title differing from another ONLY by a "1.0"/"10"
    # style dose can come out with cand_key == ref_key EXACTLY -- never
    # reaching titles_near_match at all, so its own internal numeric guard
    # can't catch it (issue #17, chunk A round 2, finding 1 -- see
    # numeric_runs_equal's docstring).
    title_exact_or_squash = (
        cand_key == ref_key or (citation_squash_key(candidate.title) == citation_squash_key(reference.title))
    ) and numeric_runs_equal(candidate.title, reference.title)

    cand_author_raw = candidate.authors[0].strip() if candidate.authors and candidate.authors[0].strip() else ""
    ref_author_raw = reference.authors[0].strip() if reference.authors and reference.authors[0].strip() else ""

    if candidate_year_missing:
        # Path (f) -- candidate year absent: the fetched PubMed record
        # itself carries no publication year at all (distinct from path (c),
        # where it is the REFERENCE side that has no year). Real case: a
        # cached PubMed record with journal/volume/first-page/author/title
        # all in agreement with the Cochrane reference, but no parsed
        # `pub_year` on the PubMed side. With no year on either side left to
        # compare, this path substitutes the same bibliographic-identity
        # bundle path (e) uses (journal + volume + first page) PLUS the
        # STRICT author gate PLUS an EXACT-or-squash title -- five
        # independent corroborating signals standing in for the year check
        # this branch can never perform. Deliberately NOT extended to a NEAR
        # title (`titles_near_match`) or to volume/page reconciliation
        # (``"20 Suppl 1"`` vs ``"20"``): with the year signal gone
        # entirely (not merely drifted, as in (a)-(c)), no other signal gets
        # additional slack either -- the same "loosen one gate at a time"
        # reasoning as path (d). Corpus measurement (see the docstring above
        # for the full before/after methodology): this path is responsible
        # for 2 of the 3 references newly accepted after implementation
        # (PMC12599494/Klonizakis 2022/included/4 -> PMID 34128486,
        # PMC12661640/Shrestha 2020/included/0 -> PMID 33605236), with zero
        # regressions.
        if (
            title_exact_or_squash
            and author_names_equal(ref_author_raw, cand_author_raw, allow_swap=False)
            and journals_match(reference.source, candidate.journal)
        ):
            ref_volume = reference.volume.strip().lower()
            cand_volume = candidate.volume.strip().lower()
            ref_first_page = first_page(reference.pages)
            cand_first_page = first_page(candidate.first_page)
            if (
                ref_volume
                and cand_volume
                and ref_volume == cand_volume
                and ref_first_page
                and cand_first_page
                and ref_first_page == cand_first_page
            ):
                return True
        return False

    if not cand_author_raw or not ref_author_raw:
        if (
            not cand_author_raw
            and candidate.collective_authors
            and candidate.pub_year == reference.pub_year
            and title_exact_or_squash
        ):
            return True
        # Path (d) -- no personal author on either side: candidate has no
        # author string at all (collective or not -- unlike the waiver
        # above, this does NOT require a <CollectiveName>) AND the
        # reference's first author is either missing (`ref_author_raw`
        # empty) or is itself a no-author placeholder. Three remaining
        # signals (title EXACT, EXACT year, journal) stand in for the
        # author gate this branch can never evaluate.
        if (
            not cand_author_raw
            and (not ref_author_raw or ref_author_raw.strip().lower() in _NO_AUTHOR_SENTINELS)
            and candidate.pub_year == reference.pub_year
            and title_exact_or_squash
            and journals_match(reference.source, candidate.journal)
        ):
            return True
        return False

    if not author_names_equal(ref_author_raw, cand_author_raw, allow_swap=title_exact_or_squash):
        # Path (g) -- first author swapped between sources: the reference's
        # recorded first author is not the candidate's first author (nor a
        # swap-reconciled match, or the exact-title check above would
        # already have accepted it), but the "missing" author IS present
        # further down the OTHER side's full author list. Real case: a
        # Cochrane reference lists first author "Aydemir,O.", but its PMID
        # 30775890 candidate's PubMed record lists first author "Terzi HA"
        # with "Aydemir O" as the SECOND author -- journal, year, volume,
        # and title all agree; only Cochrane's choice of which author to
        # record first differs from PubMed's. Requires title EXACT-or-
        # squash (no near-title relaxation -- see the Bugalho/Mategrano
        # pair in the docstring above for why fuzzy title + a loosened
        # author check must never stack), journal match, and an EXACT year
        # (no drift -- unlike (a)/(b), this does not get the journal-
        # corroborated drift allowance on top of an already-loosened author
        # position check). The author check itself stays STRICT
        # (``allow_swap=False``) on every name compared -- only the
        # POSITION within the author list is relaxed, never the name-
        # equality rule itself. Corpus measurement (see the docstring above
        # for the full before/after methodology): this path is responsible
        # for 1 of the 3 references newly accepted after implementation
        # (PMC12305759/Aydemir 2019/excluded/0 -> PMID 30775890 -- the real
        # case above), with zero regressions.
        if (
            title_exact_or_squash
            and candidate.pub_year == reference.pub_year
            and journals_match(reference.source, candidate.journal)
            and (
                any(
                    author_names_equal(ref_author_raw, cand_author, allow_swap=False)
                    for cand_author in candidate.authors
                )
                or any(
                    author_names_equal(cand_author_raw, ref_author, allow_swap=False)
                    for ref_author in reference.authors
                )
            )
        ):
            return True
        return False

    if candidate.pub_year == reference.pub_year and (
        title_exact_or_squash or titles_near_match(candidate.title, reference.title)
    ):
        return True

    # Paths (a)-(c) -- journal-corroborated year relaxation (issue #17's
    # definition-of-done audit). All three require the STRICT (non-swap)
    # author gate, recomputed here rather than trusted from the check
    # above: when `title_exact_or_squash` is True, the check above passes
    # `allow_swap=True`, so it can accept a pair reconciled ONLY via the
    # given-name/surname swap rule -- "loosen one gate at a time" (see the
    # docstring) means that swap-only match must not also unlock a relaxed
    # year here.
    if journals_match(reference.source, candidate.journal) and author_names_equal(
        ref_author_raw, cand_author_raw, allow_swap=False
    ):
        if reference.pub_year is None:
            # Path (c): reference year absent, candidate year present
            # (guaranteed by the `candidate.pub_year is None` reject above).
            if title_exact_or_squash or titles_near_match(candidate.title, reference.title):
                return True
        else:
            year_diff = abs(candidate.pub_year - reference.pub_year)
            if title_exact_or_squash and year_diff <= 2:
                return True  # path (a)
            if year_diff <= 1 and titles_near_match(candidate.title, reference.title):
                return True  # path (b)

    # Path (e) -- bibliographic identity (issue #17's definition-of-done
    # audit): journal + volume + first page pin an article uniquely,
    # independently of title or year -- see the docstring above for the
    # full rationale. Strict author gate recomputed here for the same
    # reason paths (a)-(c) do.
    if journals_match(reference.source, candidate.journal) and author_names_equal(
        ref_author_raw, cand_author_raw, allow_swap=False
    ):
        ref_volume = reference.volume.strip().lower()
        cand_volume = candidate.volume.strip().lower()
        ref_first_page = first_page(reference.pages)
        cand_first_page = first_page(candidate.first_page)
        if (
            ref_volume
            and cand_volume
            and ref_volume == cand_volume
            and ref_first_page
            and cand_first_page
            and ref_first_page == cand_first_page
        ):
            return True

    if not bibliographic_match:
        return False
    # `reference.pub_year` can now be None at this point (the year check
    # near the top only rejects a missing CANDIDATE year, to let path (c)
    # above reach a missing REFERENCE year) -- rule (3) below has never
    # tolerated a missing reference year and still doesn't; reject
    # explicitly rather than letting the subtraction raise.
    if reference.pub_year is None or abs(candidate.pub_year - reference.pub_year) > 1:
        return False

    shorter, longer = (cand_key, ref_key) if len(cand_key) <= len(ref_key) else (ref_key, cand_key)
    if len(shorter) < _BIBLIOGRAPHIC_PREFIX_MIN_LEN:
        return False
    return longer == shorter or longer.startswith(shorter + " ")


# ---------------------------------------------------------------------------
# Cache keys -- versioned ("v1:{method}:...") so a future change to how a
# key is computed can never be silently satisfied by a stale row computed
# under different rules. Each returns None when the reference is not
# eligible for that method at all (nothing to cache/attempt).
# ---------------------------------------------------------------------------
def _cache_key(method: str, value: str, *, version: str = "v1") -> str:
    return f"{version}:{method}:{value}"


def _embedded_cache_key(reference: PackageReferenceEvidence) -> Optional[str]:
    if not reference.embedded_pubmed_raw:
        return None
    return _cache_key("embedded", reference.embedded_pubmed_raw)


def _doi_cache_key(reference: PackageReferenceEvidence) -> Optional[str]:
    if not reference.doi:
        return None
    return _cache_key("doi", normalize_doi(reference.doi))


# ---------------------------------------------------------------------------
# Row-identity compaction (2026-08-27 incident): `pmid_resolution_cache.jsonl`
# has an implicit invariant -- one row per *reference*. Normal-mode
# `resolve_tier_pmids` violates it by design (it `append_jsonl`s a row every
# run, even on a pure cache hit -- see that function's incremental-
# persistence docstring), so a second run over the same evidence doubles the
# file. This is what actually happened: one normal-mode run doubled cc-by
# 671->1342 rows and cc-by-nc 4438->8876, and every count downstream (this
# module's own `pmid-resolution-report`) doubled with it.
# ---------------------------------------------------------------------------
def compact_resolution_rows(rows: list[ReferenceResolution]) -> list[ReferenceResolution]:
    """Collapse ``rows`` to exactly one row per reference identity, keeping
    the LAST row seen for each identity while preserving the FIRST-SEEN
    order of identities.

    The identity key is the 4-tuple ``(pmcid, study_id, kind,
    reference_index)`` -- ``ReferenceResolution``'s own docstring names this
    as what makes a row's identity unambiguous -- and deliberately NOT
    ``cache_key``: different references legitimately share one ``cache_key``
    by design (each method's key is a pure function of the citation facts,
    not of which reference carries them -- the module header docstring calls
    "two references, same DOI, one network call" correct for exactly this
    reason), so deduping on ``cache_key`` would wrongly merge distinct
    references instead of collapsing repeated writes of the SAME reference.

    Last-wins matches how every existing consumer of a duplicated file
    already resolves the conflict without knowing it's a conflict:
    ``tasks/search_screen.py``'s ``res_index`` is a dict comprehension keyed
    by ``(study_id, kind, reference_index)`` over one review's rows (its
    ``pmcid`` filter supplies the fourth coordinate; last entry wins), and
    this module's own ``_build_cache_index`` documents "later rows win on
    a... collision (file order == chronological order across runs)".
    Compacting to last-wins keeps this function's output consistent with
    what those readers already silently do, rather than introducing a
    second, different resolution rule.

    Pure and offline -- no I/O, no network. Safe to call on an
    already-compact list (the output is then identical to the input)."""
    by_identity: dict[tuple[str, str, str, int], ReferenceResolution] = {}
    for row in rows:
        by_identity[(row.pmcid, row.study_id, row.kind, row.reference_index)] = row
    return list(by_identity.values())


# ---------------------------------------------------------------------------
# Journal-name aliasing for ECitMatch (issue #17 chunk B, item 4). 224+
# ECitMatch attempts fail with NOT_FOUND;INVALID_JOURNAL because
# `reference.source` itself is corrupted (a typo, or a lost space) rather
# than because the cited journal is genuinely unindexed -- ECitMatch's
# journal matching has no way to know "Internatonal" means "International".
#
# Audited against the real corpus: read every INVALID_JOURNAL-rejected
# citation_matcher candidate in `data/interim/{cc-by,cc-by-nc}/
# pmid_resolution_cache.jsonl` (361 rows total), joined back to its
# reference via the matching `task2_evidence/*.json` file to recover the
# actual `reference.source` string. Of the 213 distinct source strings
# behind those 361 rows, the entries below are the ones an unambiguous,
# hand-verified correction exists for -- covering ONLY 7 of the 361 rows.
#
# THE REMAINING BULK IS NOT MORE TYPOS WAITING TO BE FOUND. It is a
# different problem: the large blocks left uncorrected -- e.g.
# "International Journal of Tuberculosis and Lung Disease" at 37 rows -- are
# correctly spelled, uncorrupted journal names. ECitMatch rejecting a
# correctly-spelled FULL journal title is not a corruption problem at all;
# ECitMatch wants an NLM-recognized journal title or its NLM abbreviation
# (for that example, "Int J Tuberc Lung Dis"), and a spelled-out full title
# it doesn't recognize in that form comes back NOT_FOUND;INVALID_JOURNAL
# regardless of how correctly it is spelled. THAT needs an NLM journal-title
# catalogue (title <-> NLM abbreviation lookup) -- issue #21 adds one
# (data_io/nlm_journals.py) as a SEPARATE fallback inside
# _attempt_citation_matcher, retried only on a definitive
# NOT_FOUND;INVALID_JOURNAL from the query built here -- do not hand-list
# more "corrections" for well-known journal names that were never actually
# corrupted; that fix belongs in the catalogue lookup, not in this alias
# dict.
#
# Deliberately NOT fuzzy/approximate matching: every key below is a literal
# string read out of a real rejected row, matched case-insensitively against
# `reference.source.strip().lower()` (never a substring/edit-distance
# heuristic that could misfire on an unrelated title).
# ---------------------------------------------------------------------------
_JOURNAL_ALIASES: dict[str, str] = {
    # "Internatonal" -> "International" (typo), seen both bare and combined
    # with a second typo ("Fo" -> "of") on the same corrupted source string.
    "internatonal journal of gynecology and obstetrics": "International Journal of Gynecology and Obstetrics",
    "internatonal journal fo gynecology and obstetrics": "International Journal of Gynecology and Obstetrics",
    # "Ostetrics" -> "Obstetrics" (dropped letter).
    "british journal of ostetrics and gynaecology": "British Journal of Obstetrics and Gynaecology",
    # Both real journal titles are plural ("Diseases"); the corrupted source
    # drops the trailing "s".
    "lancet infectious disease": "Lancet Infectious Diseases",
    "clinical infectious disease": "Clinical Infectious Diseases",
}

# The one mechanical repair covered by the audit above: a lost space right
# after the function word "of", which merges it into the following
# capitalized word -- real corpus case, `reference.source` "Transactions of
# the Royal Society OfTropical Medicine & Hygiene" (should read "...
# Society of Tropical Medicine..."). Deliberately scoped to this single,
# short, case-insensitive-on-"of"-only prefix rather than "any
# lowercase->uppercase boundary inside a word" -- a blanket rule would
# mis-fire on ordinary capitalized mid-word names that legitimately carry no
# space (McDonald, MacDonald, DeVries, or a stylized brand like "HealthMED",
# all of which appear in this corpus's `reference.source` values and must
# NOT be rewritten).
#
# NOTE: the case-insensitivity is applied to the "of" LITERAL ONLY (the
# `[Oo][Ff]` character classes), never via re.IGNORECASE on the whole
# pattern -- re.IGNORECASE would also fold `[A-Z]` into matching lowercase
# letters, defeating the "next letter must actually be capitalized" check
# this rule depends on. Caught during the corpus audit: "Archivos Chilenos
# de Oftalmología" (Spanish "ophthalmology", real journal name, no
# corruption at all) has "Of" immediately followed by lowercase "talmología"
# -- an IGNORECASE `[A-Z]` wrongly treated that as a match and produced "Of
# talmología", a nonsense split of a legitimate word.
_JOURNAL_MECHANICAL_REPAIR_RE = re.compile(r"\b([Oo][Ff])([A-Z][a-z]+)")

_JOURNAL_ALIAS_MAP_VERSION = "aliasv1"


def _correct_journal_name(source: str) -> tuple[str, bool]:
    """Best-effort, audited correction of a corrupted ``reference.source``
    journal string, for both the outgoing ECitMatch query and
    ``_citation_matcher_cache_key``. Returns ``(corrected, was_corrected)``;
    when nothing needed fixing, ``corrected`` is ``source`` completely
    unchanged (not even stripped) so a caller that needs the reference's
    exact original casing/whitespace still gets it verbatim, and so
    ``_citation_matcher_cache_key`` can reproduce today's cache key
    byte-for-byte for every reference this change does not touch.

    Checked in order: the hand-written ``_JOURNAL_ALIASES`` dict (matched
    case-insensitively against the stripped source), then the single
    mechanical lost-space repair. See the module docstring above both for
    why each is safe on its own and why they are not merged into one bigger
    fuzzy-matching rule -- and, importantly, for why most INVALID_JOURNAL
    rejections (e.g. "International Journal of Tuberculosis and Lung
    Disease", 37 of the audited 361 rows) are NOT corruption and do not
    belong in ``_JOURNAL_ALIASES`` at all: they are correctly spelled
    titles ECitMatch wants in NLM-abbreviation form, which needs a
    catalogue this function deliberately does not have."""
    alias = _JOURNAL_ALIASES.get(source.strip().lower())
    if alias is not None:
        return alias, True
    repaired = _JOURNAL_MECHANICAL_REPAIR_RE.sub(lambda m: f"{m.group(1)} {m.group(2)}", source)
    if repaired != source:
        return repaired, True
    return source, False


def _citation_matcher_cache_key(reference: PackageReferenceEvidence) -> Optional[str]:
    if not _is_journal_article(reference.reference_type):
        return None
    journal, corrected = _correct_journal_name(reference.source)
    # Uncorrected path reproduces today's value EXACTLY (no version tag) so
    # an untouched reference's cache key stays byte-identical to before this
    # change. Corrected path is prefixed with a version tag so a future edit
    # to the alias map / repair rule can invalidate exactly the affected
    # keys without touching the (much larger) set of untouched ones.
    journal_part = (
        f"{_JOURNAL_ALIAS_MAP_VERSION}:{journal.strip().lower()}" if corrected else reference.source.strip().lower()
    )
    # issue #17 step 7: the SAME narrow-invalidation pattern as `corrected`
    # above, applied to fix B's new spaced-dash subtitle variant in
    # nlm_journals._source_variants. A source like "Journal of Trauma -
    # Injury, Infection and Critical Care" now retries an INVALID_JOURNAL
    # rejection with an abbreviation ("J Trauma") the pre-fix-B variant list
    # could never find, so a row cached before this fix is not an honest
    # negative any more (CLAUDE.md: don't persist an incomplete failure as a
    # negative result). Scoped to ONLY the references a spaced dash can
    # possibly affect (measured against the real corpus: 8 references
    # corpus-wide carry one in `source` at all) -- re-querying ECitMatch for
    # every citation_matcher row (thousands) to invalidate those 8 would be
    # wildly disproportionate. Independent of (layered onto, not merged
    # with) the `corrected`/alias-map tag above -- has_spaced_dash_subtitle
    # is a property of the RAW source, unrelated to whether
    # _correct_journal_name also happened to touch it.
    dash_marker = "hyphensubv1:" if has_spaced_dash_subtitle(reference.source) else ""
    value = "|".join(
        [
            f"{dash_marker}{journal_part}",
            str(reference.pub_year or ""),
            reference.volume.strip(),
            _first_page(reference.pages),
            _first_author_surname(reference.authors),
        ]
    )
    return _cache_key("citation_matcher", value)


# ---------------------------------------------------------------------------
# Bibliographic search (issue #17 chunk A): verify_candidate path (e)
# (journal + volume + first page + strict author gate, no title/year
# condition) previously had no SEARCH counterpart -- every attempt fn above
# depends on either the reference's own title (title_year/title_words) or
# ECitMatch's journal-name recognition (citation_matcher), so a reference
# whose title is corrupted/translated/reordered, or whose journal string
# ECitMatch rejects as NOT_FOUND/INVALID_JOURNAL, could never surface a
# candidate at all even when path (e)'s three bibliographic coordinates
# would have accepted it. This is that missing search: a plain ESearch on
# journal[TA] + volume[VI] + first_page[PG], nothing else.
# ---------------------------------------------------------------------------
# v1->v2 (issue #17 step 7): before this, a zero-hit raw-journal search was
# the FINAL answer -- cached and never revisited. Now a zero-hit search is
# retried once with the NLM abbreviation (see _attempt_bibliographic_
# search), so a "no PubMed hits" row written under v1 is not an honest
# negative any more -- it is a negative from a strategy that never tried the
# abbreviation retry at all (CLAUDE.md: don't persist a transient/incomplete
# failure as a negative result). The version bump forces every such
# pre-existing row to be re-attempted once under the new strategy; it does
# NOT change the key's VALUE shape (still journal|volume|first_page), so a
# dash-free source's key differs from its v1 predecessor ONLY in this
# prefix.
#
# v2->v3 (issue #17, owner's audit, comment 5445770162): same argument again,
# one strategy step further. A still-zero-hit search (raw source AND its NLM
# abbreviation, both tried) is now retried a THIRD way, with a
# renamed-journal variant (see _renamed_journal_query_variants) -- a "no
# PubMed hits" row written under v2 never tried this variant either, so it
# is likewise not an honest negative any more. Same non-consequence as
# before: the key's VALUE shape is unchanged (still
# journal|volume|first_page), only this version prefix differs, and the
# resulting cache miss is what forces a plain resume run (no
# --refresh-unresolved needed) to re-attempt every eligible reference once
# under the new three-fallback strategy.
_BIBLIOGRAPHIC_SEARCH_CACHE_VERSION = "v3"


def _bibliographic_search_cache_key(reference: PackageReferenceEvidence) -> Optional[str]:
    """Eligible on ``reference.source``/``reference.volume``/first-page alone
    (all three non-empty after stripping) -- deliberately NOT gated on
    ``_is_journal_article``, unlike ``citation_matcher``. A reference
    carrying a volume and a page range is journal-shaped regardless of what
    its ``reference_type`` happens to say: issue #17 item 5 already
    established that real corpus rows typed ``GEN``/``OTHER`` carry ordinary
    indexed journals (see ``_title_year_cache_key``'s docstring and
    ``classify_unresolved``'s ``no_match_found`` case), and this method's
    whole point is to reach references an ill-fitting ``reference_type`` or
    a search-unfriendly title would otherwise strand.

    Journal name goes through the same ``_correct_journal_name`` repair the
    outgoing query uses (see ``_attempt_bibliographic_search``), lowercased
    and stripped, under its own ``_JOURNAL_ALIAS_MAP_VERSION`` tag so a
    future edit to the alias map invalidates exactly these keys -- mirroring
    ``_citation_matcher_cache_key``, but unconditionally (this key has no
    "uncorrected path reproduces an old byte-identical value" constraint to
    preserve, since it is a brand-new namespace no existing cache row can
    collide with).

    Versioned ``v3:bibliographic_search:`` (``v1`` -> ``v2`` in issue #17
    step 7, ``v2`` -> ``v3`` in the owner's audit, comment 5445770162) -- see
    ``_BIBLIOGRAPHIC_SEARCH_CACHE_VERSION`` above for why."""
    source = reference.source.strip()
    volume = reference.volume.strip()
    # text_utils.first_page, NOT the neighbouring module-local _first_page:
    # this method's only verifier is verify_candidate path (e), which
    # compares text_utils.first_page(reference.pages) against
    # candidate.first_page (itself populated by the SAME function at parse
    # time) -- parity with that comparison is the whole point. _first_page
    # (this module's ECitMatch helper) only splits on an ASCII hyphen and
    # never folds dash-like characters, so a real en-dash page range
    # ("151–9") would pass through it unsplit and produce a cache key
    # that can never line up with what path (e) actually compares.
    ref_first_page = first_page(reference.pages)
    if not source or not volume or not ref_first_page:
        return None
    journal, _corrected = _correct_journal_name(reference.source)
    value = "|".join(
        [
            f"{_JOURNAL_ALIAS_MAP_VERSION}:{journal.strip().lower()}",
            volume,
            ref_first_page,
        ]
    )
    return _cache_key("bibliographic_search", value, version=_BIBLIOGRAPHIC_SEARCH_CACHE_VERSION)


_TITLE_YEAR_NO_YEAR_VERSION = "noyearv1"


def _title_year_cache_key(reference: PackageReferenceEvidence) -> Optional[str]:
    """Eligible on title + ``authors`` alone, plus EITHER ``pub_year`` OR a
    non-blank ``reference.source`` (issue #17 chunk B, search side: unlocking
    ``verify_candidate`` path (c)). Deliberately NOT gated on
    ``_is_journal_article`` (issue #17 chunk B, item 5, unchanged by this
    edit). ``title_words`` (below) is *already* ungated on reference type,
    so this does not newly make GEN/OTHER/CORRESPONDENCE-typed references
    searchable -- it inserts a more precise exact-phrase attempt ahead of
    the loose ``title_words`` fallback for the same references, at the cost
    of roughly 130 extra ESearch calls across the corpus. ``authors`` is
    required (unlike ``citation_matcher``, which stays gated on
    ``_is_journal_article`` -- ECitMatch is genuinely venue-based) because
    ``verify_candidate``'s author gate rejects almost every candidate
    against an authorless reference, so searching without one only spends a
    call for nothing -- this applies uniformly, including to
    journal-article-typed references that happen to have no authors
    recorded, not just to the newly-eligible types.

    Why ``pub_year`` is now OPTIONAL, conditioned on ``source``: when
    ``reference.pub_year`` is absent, ``verify_candidate``'s ONLY acceptance
    path for that reference is path (c) (reference year absent, candidate
    year present, title exact-or-near, STRICT author gate, AND
    ``journals_match(reference.source, candidate.journal)``). A year-less
    reference with no journal string therefore cannot be accepted by
    anything verify_candidate offers -- searching for it would spend a
    network call that can never pay off, exactly the same reasoning the
    pre-existing ``authors`` requirement above already rests on. Real case
    this unlocks: Mirghafourvand, ANZJOG, no recorded year -- PMID 25688820.

    Two BYTE-DISTINCT key shapes, deliberately never merged into one:

    * Year-bearing: ``v1:title_year:{normalize_title(title)}|{year}`` --
      UNCHANGED, byte-identical to every key this function has ever
      produced (thousands of ``pmid_resolution_cache.jsonl`` rows depend on
      this exact string; see the pinned-literal regression test). Kept on
      the plain ``v1:`` namespace ``_cache_key``'s default version applies.
    * Year-less: its own ``noyearv1`` version tag (``_cache_key``'s
      ``version=`` parameter), following the precedent of ``title_words``'s
      ``v2:`` bump above -- the year-less query is a DIFFERENT SHAPE (see
      ``_attempt_title_year``: no ``[pdat]`` clause at all), so a future
      edit to it must be able to invalidate exactly those rows without
      touching the year-bearing ones. The journal is folded into the
      year-less key's value (not just title): it is part of that row's
      eligibility test above, so two year-less references differing only in
      journal are not the same query and must not collide on cache key.
    """
    if not reference.title or not reference.authors:
        return None
    if reference.pub_year:
        return _cache_key("title_year", f"{normalize_title(reference.title)}|{reference.pub_year}")
    source = reference.source.strip()
    if not source:
        return None
    value = f"{normalize_title(reference.title)}|{source.lower()}"
    return _cache_key("title_year", value, version=_TITLE_YEAR_NO_YEAR_VERSION)


# title_words (P1, restaged in issue #17 chunk B item 3b): the last-resort,
# loosest method -- a relaxed AND-of-title-words ESearch, deliberately NOT
# gated on _is_journal_article. Unlike citation_matcher/title_year, this
# method doesn't depend on venue type, and reaching the real corpus rows
# typed GEN/OTHER that carry an ordinary journal source (see
# classify_unresolved's no_match_found docstring) is exactly the point -- so
# eligibility here is title + pub_year + authors only.
_TITLE_WORDS_MIN_LEN = 4  # drop words of 3 characters or fewer
_TITLE_WORDS_MAX_TERMS = 12  # cap on stage 1's full-word-list AND query
_TITLE_WORDS_STAGE_COUNT = 2  # number of round-robin FALLBACK stages (2..N),
# tried only when stage 1 (the full word list) returns nothing -- per-stage
# ESearch calls per reference was bounded at 1 + this = 3 (issue #17 chunk B
# round 2 finding 1) before issue #17 step 7 added a second (author-
# constrained) query variant per stage: the bound is now 2 * (1 + this) = 6
# when a first-author surname is available, still 3 when it is not -- see
# _attempt_title_words.
_TITLE_WORDS_STAGE_TERM_CAP = 8  # aim for ~5-8 ANDed terms per fallback stage
_TITLE_WORDS_MAX_HITS = 50  # more than this -> too generic, don't EFetch-verify
# No separate "verify at most N hits" cap: EFetch batches 200 PMIDs per
# request, so verifying every one of up to _TITLE_WORDS_MAX_HITS hits costs
# the same single EFetch call as verifying fewer -- a correct PMID sitting
# past an arbitrary verify-cap must never go silently unchecked.
_TITLE_WORDS_STRATEGY_VERSION = "v3"  # v2->v3: issue #17 step 7, see _title_words_cache_key


def _title_words_stages(title: str) -> list[list[str]]:
    """Build the staged query list for ``_attempt_title_words``'s fallback
    search. Words are ``citation_match_key``-normalized (same normalization
    ``verify_candidate``'s strict title-key comparison uses) with words of
    ``_TITLE_WORDS_MIN_LEN`` characters or fewer dropped first (too generic
    to usefully narrow an ESearch -- "of", "the", "and", ...), and then
    DE-DUPLICATED (first occurrence wins) -- a title that repeats a word
    (e.g. "trauma" appearing twice) must not let that one word occupy two
    round-robin positions, which is what made the pairwise-disjoint property
    below false by construction for repeated-word titles. The eligible word
    list that everything else in this function operates on is therefore
    already distinct words, in first-occurrence order.

    STAGE 1 IS THE FULL ELIGIBLE WORD LIST (capped at
    ``_TITLE_WORDS_MAX_TERMS``), not a subset -- this is today's plain
    AND-everything query, and it must run first because it is also the most
    selective (fewest hits to page through/verify) and the cheapest ESearch
    this method can issue. An earlier version of this function replaced
    stage 1 with a round-robin subset, which for ~33% of the real corpus's
    ``no_match_found`` references left stage 1 with 3 or fewer ANDed terms
    -- too generic, almost guaranteed to blow the 50-hit cap and be
    discarded -- a measured recall regression relative to the single
    12-word AND this method used to issue. Restaging must never make the
    FIRST query issued for a reference weaker than what it got before
    restaging existed.

    Stages 2..N are round-robin COMPLEMENTARY subsets of the SAME eligible
    word list, tried only when stage 1 finds nothing (or too much to
    verify): the old method ANDed a single word list together, so one
    damaged word ANYWHERE in it (an OCR mis-scan or a typo already present
    in the Cochrane source text, e.g. "conservtaive", "eIect",
    "versusprescriptive") zeroed out every hit -- and stage 1, being the
    full list, has that exact same failure mode and is *expected* to fail
    in that scenario. That expected failure is what triggers stages 2..N. A
    naive fix there -- rank words by some notion of specificity/rarity and
    drop the least useful ones for each successive, looser stage -- still
    fails the same way: a damaged token is *itself* maximally rare (it
    matches nothing else in PubMed), so a rarity ranking keeps it in every
    stage, and the very reference this method exists to rescue can never be
    rescued.

    The fix, AMONG STAGES 2..N ONLY, is assigning each eligible word to
    exactly one fallback stage, round-robin by its position in the title
    (word i -> fallback stage ``i % _TITLE_WORDS_STAGE_COUNT``), so those
    stages' word sets are pairwise DISJOINT -- no fallback stage's set
    nests inside another's. A single damaged word can therefore poison at
    most ONE fallback stage; the other fallback stage(s) never contain it
    at all and can still independently search and verify. Stage 1 being a
    superset of the fallback stages does not weaken this property: stage 1
    is not one of the "stages that must exclude the damaged word", it is
    the query expected to fail so the disjoint fallback stages get a
    chance. See
    ``test_title_words_stages_complementary_subsets_exclude_damaged_words``
    (built from a real two-damaged-word corpus case, PMID 2322329, where
    the two damaged words land in the same fallback stage while the OTHER
    fallback stage is clean of both) for the property this docstring
    describes.

    Deterministic and offline: round-robin depends only on each word's
    position in ``title`` itself -- no network call to measure term
    frequency, no dependence on PubMed's result ordering. Each fallback
    stage is capped at ``_TITLE_WORDS_STAGE_TERM_CAP`` words (its own
    round-robin order preserved, i.e. the earliest-occurring words in that
    stage) so a long title still bounds query length per stage; a title
    with fewer eligible words than ``_TITLE_WORDS_STAGE_COUNT`` simply
    yields fewer, shorter fallback stages, and an empty fallback stage is
    dropped entirely rather than issued as a bare ``... AND {year}[pdat]``
    query with no title term at all. A fallback stage that ends up
    textually identical to stage 1 (only possible when the title has so
    few eligible words that one round-robin bucket already captures all of
    them, e.g. a single-word title) is also dropped -- it would just be
    stage 1's already-failed query issued again.

    Total stages returned is therefore at most ``1 + _TITLE_WORDS_STAGE_COUNT``
    -- see ``_attempt_title_words`` for why that also bounds ESearch calls
    per reference."""
    raw_words = [w for w in citation_match_key(title).split() if len(w) >= _TITLE_WORDS_MIN_LEN]
    # De-duplicate (first occurrence wins) BEFORE round-robin bucketing. Round
    # robin assigns by word POSITION, not word VALUE: a word repeated at two
    # positions of different parity (e.g. a title that says "trauma" twice)
    # would otherwise land in both fallback buckets, so a single damaged
    # occurrence of that word could poison both fallback stages at once --
    # exactly the failure this method exists to avoid (see the pairwise-
    # disjoint property described below). De-duplicating first makes the
    # buckets disjoint by construction: every eligible word now has exactly
    # one position, so it can only ever land in one bucket. It is also
    # independently correct for the query itself -- ANDing the same
    # ``word[Title]`` term twice in an ESearch adds nothing, so a duplicate
    # was only ever wasting one of the capped term slots.
    words = list(dict.fromkeys(raw_words))
    if not words:
        return []
    stages: list[list[str]] = [words[:_TITLE_WORDS_MAX_TERMS]]
    buckets: list[list[str]] = [[] for _ in range(_TITLE_WORDS_STAGE_COUNT)]
    for i, word in enumerate(words):
        buckets[i % _TITLE_WORDS_STAGE_COUNT].append(word)
    for bucket in buckets:
        capped = bucket[:_TITLE_WORDS_STAGE_TERM_CAP]
        if capped and capped not in stages:
            stages.append(capped)
    return stages


def _title_words_cache_key(reference: PackageReferenceEvidence) -> Optional[str]:
    """Versioned ``v3:title_words:`` (bumped from ``v2``, issue #17 step 7)
    rather than reusing ``_cache_key``'s default version: once this method
    runs several fallback stages, its candidate set is a function of the
    WHOLE strategy (word-selection rule, stage list, hit cap) not just one
    word list, so an old row computed under a DIFFERENT strategy must never
    be treated as satisfying the new one -- including the degenerate case
    where a short title's stage-1 word set happens to be textually
    identical to what an older algorithm would have produced for it (see
    ``test_title_words_cache_key_v3_differs_from_v2_and_v1``).

    v2->v3 (issue #17 step 7): ``_attempt_title_words`` now ALSO tries, for
    each stage, an author-surname-constrained variant of the query
    (``... AND {surname}[au]``) alongside the pre-existing year-constrained
    one (``... AND {year}[pdat]``) -- see that function. A v2 row reflects a
    strategy that never issued the author-constrained query at all, so it
    cannot be reused. The first-author surname is folded into the cache
    value itself (not just the version tag) because the candidate set is
    now also a function of it: two references sharing an identical
    title-stage/year but different authors must not collide on cache key."""
    # `pub_year` stays REQUIRED here, deliberately not relaxed the way
    # `_title_year_cache_key` was (issue #17 chunk B, search side): the two
    # methods sit at opposite ends of the selectivity spectrum.
    # `title_year`'s exact-phrase search is narrow enough on its own to
    # survive losing its year clause (an exact title phrase is already a
    # strong constraint); `title_words` is already a DELIBERATELY relaxed
    # AND-of-words search (see the module comment above
    # `_title_words_stages`) whose year clause is its main remaining
    # selectivity -- removing it too would risk far broader, harder-to-bound
    # queries. That is a different risk profile that should be measured
    # against real corpus data before being adopted, not bundled into this
    # change alongside `title_year`'s.
    if not reference.title or not reference.pub_year or not reference.authors:
        return None
    stages = _title_words_stages(reference.title)
    if not stages:
        return None
    stages_repr = "/".join(" ".join(stage) for stage in stages)
    author_surname = _first_author_surname(reference.authors)
    return _cache_key(
        "title_words",
        f"{stages_repr}|{reference.pub_year}|{author_surname}",
        version=_TITLE_WORDS_STRATEGY_VERSION,
    )


def _journal_page_search_cache_key(reference: PackageReferenceEvidence) -> Optional[str]:
    """New method (issue #17, owner's audit, comment 5445770162, cause 3 of
    3): a VOLUME-CORRUPTED reference can defeat every method above it,
    including ``bibliographic_search`` -- that method's own query still
    ANDs in ``reference.volume``, so a corrupted volume makes its search
    just as wrong as ECitMatch's would be. Real corpus case, live-verified
    (Pilarowski 2021, PMID 33394052): the reference's recorded volume is
    ``23``; the article is actually in volume ``223`` --

        "J Infect Dis"[ta] AND 23[vi]  AND 1139[pg]  -> n=0
        "J Infect Dis"[ta] AND 223[vi] AND 1139[pg]  -> n=1  = 33394052

    The remedy is a VOLUME-FREE query -- journal + first page + author (+
    year when available), see ``_attempt_journal_page_search`` -- so a
    corrupted volume simply never enters the search at all. Query shape
    mirrors ``_author_journal_search_cache_key`` immediately below (same
    ``_JOURNAL_ALIAS_MAP_VERSION``-tagged corrected-journal-name convention,
    same author-surname coordinate, same optional-year coordinate), with the
    reference's first page appended as a fourth coordinate -- this method is
    strictly narrower than ``author_journal_search`` (four coordinates vs
    three), which is also why it is placed immediately BEFORE that method in
    ``_METHOD_ORDER`` (see that tuple's comment): a more targeted method
    belongs ahead of a looser one (the same ordering principle
    ``_attempt_bibliographic_search``'s own docstring states).

    Eligible on ``reference.source``, ``text_utils.first_page(reference.pages)``
    AND a first-author surname ALL being present. ``pub_year`` is NOT
    required -- same reasoning ``_author_journal_search_cache_key``'s
    docstring gives for its own year: the OTHER volume-corruption case in
    the owner's audit (Vespa) has no recorded year either, and journal +
    first page + author is already a meaningfully narrow query without one.

    ``text_utils.first_page``, NOT the neighbouring module-local
    ``_first_page`` (CLAUDE.md "two page-number helpers" -- this method's
    only verifier, like ``bibliographic_search``'s, ultimately compares
    against ``candidate.first_page``, itself populated by the SAME
    function at parse time; the ECitMatch-oriented ``_first_page`` only
    splits on an ASCII hyphen and would strand an en-dash range unsplit).

    Own cache namespace, plain ``v1:journal_page_search:...`` (this is the
    FIRST version -- brand new, nothing to invalidate)."""
    source = reference.source.strip()
    ref_first_page = first_page(reference.pages)
    author_surname = _first_author_surname(reference.authors)
    if not source or not ref_first_page or not author_surname:
        return None
    journal, _corrected = _correct_journal_name(reference.source)
    value = "|".join(
        [
            f"{_JOURNAL_ALIAS_MAP_VERSION}:{journal.strip().lower()}",
            author_surname,
            str(reference.pub_year or ""),
            ref_first_page,
        ]
    )
    return _cache_key("journal_page_search", value)


def _author_journal_search_cache_key(reference: PackageReferenceEvidence) -> Optional[str]:
    """New method (issue #17 step 7): ``verify_candidate``'s title-based
    paths (title_year/title_words) can still miss when a reference's title
    itself is undamaged but its ``reference.source``/``reference_type``
    made every OTHER method's search miss (citation_matcher needs ECitMatch
    to recognise the journal; bibliographic_search needs a volume+page).
    Query is ``{surname}[au] AND "{journal}"[ta]`` (plus ``{year}[pdat]``
    when the reference carries a year) -- see ``_attempt_author_journal_
    search``. Own cache namespace (``v1:author_journal_search:...``, this
    is the FIRST version -- no prior rows exist to invalidate).

    Eligible on ``reference.source`` AND a first-author surname BOTH being
    present (unlike ``_title_words_cache_key``'s year, which is one of two
    alternatives) -- selectivity here rests entirely on those two
    coordinates (no title term at all, unlike every other method), so
    losing either one would let this method's query degrade to something
    with no real narrowing power at all. A ``pub_year`` is NOT required
    (real corpus case: Mirghafourvand, ANZJOG, no recorded year -- PMID
    25688820), unlike ``_title_words_cache_key``'s requirement, because the
    surname+journal pair alone is already a meaningfully narrow query on
    its own the way a bare title-word list is not."""
    source = reference.source.strip()
    author_surname = _first_author_surname(reference.authors)
    if not source or not author_surname:
        return None
    journal, _corrected = _correct_journal_name(reference.source)
    value = "|".join(
        [
            f"{_JOURNAL_ALIAS_MAP_VERSION}:{journal.strip().lower()}",
            author_surname,
            str(reference.pub_year or ""),
        ]
    )
    return _cache_key("author_journal_search", value)


_METHOD_CACHE_KEY_FNS = {
    "embedded": _embedded_cache_key,
    "doi": _doi_cache_key,
    "citation_matcher": _citation_matcher_cache_key,
    "bibliographic_search": _bibliographic_search_cache_key,
    "title_year": _title_year_cache_key,
    "title_words": _title_words_cache_key,
    "journal_page_search": _journal_page_search_cache_key,
    "author_journal_search": _author_journal_search_cache_key,
}


# ---------------------------------------------------------------------------
# Per-method network attempts. Each returns
# (candidates, resolved_pmid, ambiguous) -- resolved_pmid is set only when
# exactly one distinct verified PMID resulted; ambiguous is True when more
# than one distinct verified PMID resulted (never picked arbitrarily). All
# four share the same signature so they can be dispatched uniformly.
# ---------------------------------------------------------------------------
def _outcome_from_candidates(
    candidates: list[Task2PmidCandidate],
) -> tuple[Optional[str], bool]:
    verified = [c.candidate_pmid for c in candidates if c.verified]
    distinct = list(dict.fromkeys(verified))
    if len(distinct) == 1:
        return distinct[0], False
    if len(distinct) > 1:
        return None, True
    return None, False


def _fetch_missing_records(
    pmids: list[str],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Optional[Path],
    email: str,
    api_key: Optional[str],
    efetch_delay: float,
    session: Optional[requests.Session],
) -> None:
    """EFetch whatever ``pmids`` are not already in ``record_cache`` and add
    each fetched record to both the in-memory dict and (when a path is
    given) ``record_cache_path`` -- one ``append_jsonl`` per record, so a
    crash mid-fetch loses at most the record in flight. Never writes a
    negative/"not found" entry: a PMID EFetch legitimately returns nothing
    for is simply left absent and re-attempted on the next call (CLAUDE.md --
    a transient miss persisted as "not found" would become a permanent wrong
    answer)."""
    missing = [p for p in dict.fromkeys(pmids) if p and p not in record_cache]
    if not missing:
        return
    fetched = efetch_by_pmids(missing, email=email, api_key=api_key, api_delay=efetch_delay, session=session)
    for record in fetched:
        record_cache[record.pmid] = record
        if record_cache_path is not None:
            append_jsonl(record_cache_path, record)


def _verify_pmids(
    pmids: list[str],
    reference: PackageReferenceEvidence,
    method: str,
    email: str,
    api_key: Optional[str],
    efetch_delay: float,
    session: Optional[requests.Session],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Optional[Path],
    *,
    bibliographic_match: bool = False,
) -> tuple[list[Task2PmidCandidate], Optional[str], bool]:
    """Verify each candidate PMID against ``reference``, consulting
    ``record_cache`` first and EFetching (then caching) only whatever is
    still missing -- see ``resolve_tier_pmids``'s prewarm step, which is what
    makes this usually a pure cache hit with zero network calls."""
    if not pmids:
        return (
            [
                Task2PmidCandidate(
                    method=method, candidate_pmid="", verified=False, reject_reason="no PubMed hits"
                )
            ],
            None,
            False,
        )
    _fetch_missing_records(pmids, record_cache, record_cache_path, email, api_key, efetch_delay, session)
    candidates: list[Task2PmidCandidate] = []
    for pmid in pmids:
        record = record_cache.get(pmid)
        if record is None:
            candidates.append(
                Task2PmidCandidate(
                    method=method,
                    candidate_pmid=pmid,
                    verified=False,
                    reject_reason="PMID not found via EFetch",
                )
            )
            continue
        ok = verify_candidate(record, reference, bibliographic_match=bibliographic_match)
        candidates.append(
            Task2PmidCandidate(
                method=method,
                candidate_pmid=pmid,
                verified=ok,
                reject_reason="" if ok else "EFetch record did not match reference (DOI/year/author/title)",
            )
        )
    resolved_pmid, ambiguous = _outcome_from_candidates(candidates)
    return candidates, resolved_pmid, ambiguous


def _attempt_embedded(
    reference: PackageReferenceEvidence,
    email: str,
    api_key: Optional[str],
    search_delay: float,  # unused -- embedded never calls an ESearch-family endpoint
    efetch_delay: float,
    session: Optional[requests.Session],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Optional[Path],
) -> tuple[list[Task2PmidCandidate], Optional[str], bool]:
    raw = reference.embedded_pubmed_raw or ""
    if not _NUMERIC_RE.match(raw):
        # A non-numeric embedded_pubmed_raw (e.g. a DOI-shaped string that
        # got mistagged "PUBMED" in the package -- a real corpus case, see
        # PR1's test_embedded_pubmed_raw_stored_verbatim_even_when_doi_shaped)
        # is recorded as rejected and NEVER EFetch-verified as a PMID.
        return (
            [
                Task2PmidCandidate(
                    method="embedded",
                    candidate_pmid=raw,
                    verified=False,
                    reject_reason="embedded_pubmed_raw is not purely numeric",
                )
            ],
            None,
            False,
        )
    return _verify_pmids(
        [raw], reference, "embedded", email, api_key, efetch_delay, session, record_cache, record_cache_path
    )


def _attempt_doi(
    reference: PackageReferenceEvidence,
    email: str,
    api_key: Optional[str],
    search_delay: float,
    efetch_delay: float,
    session: Optional[requests.Session],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Optional[Path],
) -> tuple[list[Task2PmidCandidate], Optional[str], bool]:
    assert reference.doi is not None  # caller only invokes when _doi_cache_key() is not None
    pmids = search_by_doi(reference.doi, email=email, api_key=api_key, api_delay=search_delay, session=session)
    return _verify_pmids(
        pmids, reference, "doi", email, api_key, efetch_delay, session, record_cache, record_cache_path
    )


# ---------------------------------------------------------------------------
# ECitMatch response classification (defect A fix -- see PR3 report /
# CLAUDE.md's "don't persist a transient failure as a negative result"
# rule). `_parse_ecitmatch_response` (pubmed_client.py) folds BOTH a genuine
# adjudicated "NOT_FOUND;<REASON>" response AND an unparseable server-side
# error like "Can't run EXECUTE. Wrong input line" into the same
# `status="not_found"` -- neither is a bare PMID nor an "AMBIGUOUS..." line,
# so the parser (deliberately conservative: never guess a match) can't tell
# them apart on its own. This module has to, because only one of the two is
# an answer.
# ---------------------------------------------------------------------------
_ECITMATCH_NOT_FOUND_RE = re.compile(r"^NOT_FOUND\b", re.IGNORECASE)
_ECITMATCH_MAX_ATTEMPTS = 3  # 1 initial call + up to 2 retries for an indeterminate response
_ECITMATCH_RETRY_BACKOFF = 1.0  # seconds between retries -- short and bounded


class ECitMatchIndeterminateError(RuntimeError):
    """Raised by ``_citation_matcher_lookup_one`` when ECitMatch's response
    for a query cannot be classified as either a match or a definitive
    negative (``NOT_FOUND``/``AMBIGUOUS``) even after retrying -- e.g. a
    server-side error ("Can't run EXECUTE. Wrong input line") or no response
    line at all for the query's ``your_key``. Deliberately left uncaught
    anywhere in this module: per CLAUDE.md, an indeterminate outcome must
    abort the run rather than being silently recorded as a rejected
    candidate, which a future run would then treat as an already-tried,
    genuinely-negative result and skip."""


def _is_definitive_ecitmatch_negative(result: Optional[CitationMatcherResult]) -> bool:
    """True when ``result`` is ECitMatch genuinely adjudicating a negative --
    ``NOT_FOUND`` (with or without a reason code, e.g.
    ``NOT_FOUND;INVALID_JOURNAL``) or ``AMBIGUOUS`` -- a real answer that
    belongs in a rejected candidate row and must never be retried. False for
    anything else, including a missing response line (``result is None``)
    and a ``not_found``-status response whose raw text is NOT actually a
    ``NOT_FOUND...`` line (the server-side-error case above) -- both of
    those are indeterminate, not a real answer. See
    ``_citation_matcher_lookup_one`` for how the False case is handled."""
    if result is None:
        return False
    if result.status == "ambiguous":
        return True
    if result.status == "not_found":
        return bool(_ECITMATCH_NOT_FOUND_RE.match(result.raw_result))
    return False


# ---------------------------------------------------------------------------
# NLM-catalogue ECitMatch retry (issue #21). 267 of the corpus's still-
# unresolved citation_matcher rejections carry NOT_FOUND;INVALID_JOURNAL --
# NOT a typo problem (see _JOURNAL_ALIASES above, which only covers 7/361
# audited rows): `reference.source` is a correctly spelled FULL journal
# title that ECitMatch's journal matching does not recognise, while NLM's
# own abbreviation for the identical journal does. Confirmed live,
# 2026-08-14 (same citation, journal string swapped):
#
#   "International Journal of Tuberculosis and Lung Disease" -> INVALID_JOURNAL
#   "Int J Tuberc Lung Dis"                                  -> PMID 20132623
#
# _is_invalid_journal_negative gates the retry to EXACTLY this reason code --
# a bare NOT_FOUND (no reason) or a NOT_FOUND for any other reason (wrong
# volume/page/author -- a genuinely different citation, not an unrecognised
# journal name) must never trigger a second query.
# ---------------------------------------------------------------------------
def _is_invalid_journal_negative(result: Optional[CitationMatcherResult]) -> bool:
    """True when ``result`` is a definitive ECitMatch ``NOT_FOUND`` whose
    reason code(s) include ``INVALID_JOURNAL`` -- the one negative shape
    worth retrying with an NLM abbreviation. Only ever called on a result
    that already passed :func:`_is_definitive_ecitmatch_negative` (i.e.
    ``_citation_matcher_lookup_one`` already ruled out the indeterminate
    server-error case), so ``result.raw_result`` is trusted to be a real
    ``NOT_FOUND[;REASON...]``/``AMBIGUOUS...`` line here."""
    if result is None or result.status != "not_found":
        return False
    if not _ECITMATCH_NOT_FOUND_RE.match(result.raw_result):
        return False
    reason_codes = [code.strip().upper() for code in result.raw_result.split(";")[1:]]
    return "INVALID_JOURNAL" in reason_codes


def _citation_matcher_lookup_one(
    query: CitationMatcherQuery,
    email: str,
    api_key: Optional[str],
    search_delay: float,
    session: Optional[requests.Session],
) -> Optional[CitationMatcherResult]:
    """Call ECitMatch for a single query, retrying a small bounded number of
    times when the response is neither a match nor a definitive negative
    (``_is_definitive_ecitmatch_negative``). This retry is at the PARSE
    level, not the HTTP level -- CLAUDE.md: a malformed-but-200 body (e.g.
    "Can't run EXECUTE. Wrong input line") is not an HTTP error, so an
    HTTP-status-based retry (``pubmed_client._get_with_retry``) never sees
    it. Returns the result unchanged (found, or a definitive negative) as
    soon as one is seen; raises ``ECitMatchIndeterminateError`` if every
    attempt is still indeterminate."""
    result: Optional[CitationMatcherResult] = None
    for attempt in range(_ECITMATCH_MAX_ATTEMPTS):
        results = citation_matcher_lookup(
            [query], email=email, api_key=api_key, api_delay=search_delay, session=session
        )
        result = results.get(query.your_key)
        found = result is not None and result.status == "found" and result.pmid
        if found or _is_definitive_ecitmatch_negative(result):
            return result
        if attempt < _ECITMATCH_MAX_ATTEMPTS - 1:
            time.sleep(_ECITMATCH_RETRY_BACKOFF)
    reason = f"ECitMatch: {result.raw_result}" if result is not None else "ECitMatch: no response for query"
    raise ECitMatchIndeterminateError(
        f"ECitMatch returned an indeterminate result after {_ECITMATCH_MAX_ATTEMPTS} attempts ({reason})"
    )


def _attempt_citation_matcher(
    reference: PackageReferenceEvidence,
    email: str,
    api_key: Optional[str],
    search_delay: float,
    efetch_delay: float,
    session: Optional[requests.Session],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Optional[Path],
    nlm_index: Optional[JournalIndex] = None,
) -> tuple[list[Task2PmidCandidate], Optional[str], bool]:
    """``nlm_index`` (issue #21, default ``None``) is deliberately the only
    new parameter here, not threaded into ``_citation_matcher_cache_key`` --
    see the module-level note above ``_JOURNAL_ALIASES``/that function: the
    cache key must stay a pure function of ``reference.source`` (plus the
    existing typo-alias correction) so a reference whose journal already
    works today keeps a byte-identical cache key and pays for zero extra
    queries. The retry below is issued fresh on every LIVE call (never
    reconstructed from a cache hit -- see ``_resolve_reference``, which only
    ever calls this function on a cache miss or an explicit
    ``--refresh-unresolved`` bypass)."""
    # Corrected journal name (issue #17 chunk B, item 4) -- see
    # _correct_journal_name/_JOURNAL_ALIASES above. Uses whatever casing the
    # correction produces (an alias-dict value or the mechanically-repaired
    # source); an uncorrected reference gets its `reference.source` back
    # completely unchanged, same as before this change.
    journal, _corrected = _correct_journal_name(reference.source)
    query = CitationMatcherQuery(
        your_key="q",
        journal=journal,
        year=reference.pub_year,
        volume=reference.volume,
        first_page=_first_page(reference.pages),
        author_surname=_first_author_surname(reference.authors),
    )
    result = _citation_matcher_lookup_one(query, email, api_key, search_delay, session)

    # Issue #21: retry with the NLM abbreviation IFF the first attempt came
    # back a definitive NOT_FOUND;INVALID_JOURNAL -- never for a bare
    # NOT_FOUND or any other reason code (those are honestly "not this
    # citation", not "journal name not recognised"). nlm_index is None
    # whenever no catalogue has been fetched yet (fetch-nlm-journals never
    # ran) -- that case is left COMPLETELY untouched (no retry_note either),
    # so a reference resolved with no catalogue on disk gets a byte-identical
    # rejected candidate to pre-issue-#21 behaviour, not merely "no extra
    # network call". Recorded in retry_note (below) once a catalogue IS
    # present, so a still-failing row's reject_reason tells "journal unknown
    # to us, could not retry" (a catalogue coverage gap worth measuring
    # later) apart from "retried with the abbreviation and it was still not
    # found" (an honest negative).
    retry_note = ""
    if nlm_index is not None and _is_invalid_journal_negative(result):
        abbreviation = nlm_abbreviation(journal, nlm_index)
        if not abbreviation:
            retry_note = " [nlm_journals: no NLM abbreviation known for this journal -- coverage gap]"
        elif abbreviation.strip().lower() == journal.strip().lower():
            # Already what we sent (e.g. the typo-alias correction happened
            # to land on the abbreviation itself) -- a retry would just
            # reproduce the same INVALID_JOURNAL, so skip it.
            retry_note = " [nlm_journals: abbreviation matches the journal already sent -- not retried]"
        else:
            retry_query = CitationMatcherQuery(
                your_key="q",
                journal=abbreviation,
                year=reference.pub_year,
                volume=reference.volume,
                first_page=_first_page(reference.pages),
                author_surname=_first_author_surname(reference.authors),
            )
            result = _citation_matcher_lookup_one(retry_query, email, api_key, search_delay, session)
            retry_note = f" [nlm_journals: retried with NLM abbreviation {abbreviation!r}]"

    if result is None or result.status != "found" or not result.pmid:
        # A definitive negative (NOT_FOUND/AMBIGUOUS) -- an indeterminate
        # response never reaches here, since _citation_matcher_lookup_one
        # raises instead of returning one.
        reason = f"ECitMatch: {result.raw_result}" if result is not None else "ECitMatch: no response for query"
        return (
            [
                Task2PmidCandidate(
                    method="citation_matcher",
                    candidate_pmid="",
                    verified=False,
                    reject_reason=reason + retry_note,
                )
            ],
            None,
            False,
        )
    # bibliographic_match=True: this candidate already independently matched
    # journal + year + volume + first page + author surname via ECitMatch --
    # see verify_candidate rule (3). Never set for any other attempt fn.
    return _verify_pmids(
        [result.pmid],
        reference,
        "citation_matcher",
        email,
        api_key,
        efetch_delay,
        session,
        record_cache,
        record_cache_path,
        bibliographic_match=True,
    )


# ---------------------------------------------------------------------------
# Renamed-journal query variant (issue #17, owner's audit, comment
# 5445770162, cause 2 of 3): a SECOND kind of journal-name mismatch, distinct
# from both `_JOURNAL_ALIASES`'s typo/corruption repair and
# `nlm_journals.nlm_abbreviation`'s "same journal, ECitMatch just wants the
# NLM form" retry. Here the reference cites the journal's CURRENT name, but
# the specific article being cited predates a journal rename and is indexed
# under the FORMER name -- a real, different NLM catalogue entry, not merely
# a different spelling of the same one.
#
# Real corpus case, live-verified (Ehrlich 2002, PMID 12435927): reference
# source "Journal of Trauma and Acute Care Surgery" (the journal's current
# name), but the 2002 article is indexed under "The Journal of trauma" (its
# former name) -- confirmed live against NCBI:
#
#     "J Trauma Acute Care Surg"[ta] AND 53[vi] AND 811[pg]  -> n=0
#     "J Trauma"[ta]                 AND 53[vi] AND 811[pg]  -> n=1  = 12435927
#
# `J_Entrez.txt` carries no rename history at all (fixed record format:
# JrId / JournalTitle / MedAbbr / ISSN / IsoAbbr / NlmId -- see
# `nlm_journals.py`'s module docstring) -- NLM indexes the renamed journal's
# FORMER name as its own separate catalogue entry, with its own MedAbbr, and
# nothing in the catalogue links the two. So the former name has to be
# DERIVED from the current one, then validated against the catalogue before
# ever being used as a query -- inventing an unvalidated journal name here
# would risk querying a journal that does not exist at all.
_JOURNAL_RENAME_AND_RE = re.compile(r"\band\b", re.IGNORECASE)


def _renamed_journal_query_variants(
    source: str,
    nlm_index: Optional[JournalIndex],
    already_tried: Iterable[str],
) -> list[str]:
    """Derive candidate FORMER-name query strings for a renamed journal (see
    the module comment above), for a caller's zero-hit fallback chain.

    Heuristic (deliberately narrow -- see the residual-risk note below):
    most journal renames of this shape are an ``" and "`` insertion into an
    existing name (``"Journal of Trauma"`` -> ``"Journal of Trauma and Acute
    Care Surgery"``), so split ``source`` on the FIRST word-boundary
    ``"and"`` (case-insensitive) and take the LEFT side as a guess at the
    journal's older, shorter name.

    Takes ``source`` RAW, not ``_correct_journal_name(source)``'s repaired
    form -- unlike both call sites' own primary query, which do run it
    through that repair first. Deliberate, not an oversight: a source whose
    typo/lost-space corruption happens to sit in the prefix, before the
    ``" and "`` split point, would survive uncorrected here and simply fail
    the catalogue-membership gate below, costing an under-recovery (no
    variant offered, silently falling through to the next method) rather
    than a wrong one -- that gate, not this choice, is what actually
    protects against a bad match.

    Two safety gates, in order:

    1. A 2-WHITESPACE-TOKEN FLOOR on the prefix -- the same floor
       :func:`text_utils.journals_match` itself uses, and load-bearing for
       the identical reason: it rejects ``"Blood and Lymphatic Cancer"`` ->
       ``"Blood"``, a real, different journal, not a renamed one. A 1-token
       prefix is never trusted as a guess.
    2. CATALOGUE MEMBERSHIP -- the prefix is looked up with
       :func:`nlm_journals.nlm_abbreviation`, and a variant is yielded ONLY
       when the catalogue actually knows that title (``"Journal of
       Trauma"`` -> NLM's ``"The Journal of trauma"`` -> ``"J Trauma"``, the
       live-verified query above). A prefix the catalogue has never heard of
       produces no variant at all -- this function never invents a journal
       name, it only recognizes one already in NLM's own list. Requires
       ``nlm_index`` to be loaded at all (``None`` -- no catalogue fetched
       yet -- yields nothing, same convention as every other NLM-backed
       retry in this module).

    De-duplicates the result case-insensitively against ``already_tried``
    (whatever query journal-name strings the caller has already attempted
    this reference against -- typically the raw source and its own
    NLM-abbreviation retry), so a caller's fallback chain never re-issues an
    identical query it has already spent.

    Residual risk, stated honestly rather than pretended away: a 2-token
    prefix COULD in principle itself be a real, different journal (e.g.
    ``"Diabetes Care and Practice"`` -> ``"Diabetes Care"``) rather than a
    renamed predecessor of the one being searched. This is NOT a plausible
    false-accept path, though -- whatever candidate this variant's query
    turns up still has to clear ``verify_candidate``'s full gate (year +
    strict author + title, or path (e)'s journal + volume + first-page +
    strict author), so a wrong-journal query surfacing a wrong-journal
    candidate is a FOUR-independent-coordinate coincidence, not a one-guess
    mistake. A loosened *search* must never become a loosened *match*
    (CLAUDE.md) -- this function only ever widens what gets SEARCHED for,
    never what gets ACCEPTED."""
    if nlm_index is None:
        return []
    match = _JOURNAL_RENAME_AND_RE.search(source)
    if not match:
        return []
    prefix = source[: match.start()].strip()
    if len(prefix.split()) < 2:
        return []
    abbreviation = nlm_abbreviation(prefix, nlm_index)
    if not abbreviation:
        return []
    tried_lower = {name.strip().lower() for name in already_tried}
    if abbreviation.strip().lower() in tried_lower:
        return []
    return [abbreviation]


def _attempt_bibliographic_search(
    reference: PackageReferenceEvidence,
    email: str,
    api_key: Optional[str],
    search_delay: float,
    efetch_delay: float,
    session: Optional[requests.Session],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Optional[Path],
    nlm_index: Optional[JournalIndex] = None,
) -> tuple[list[Task2PmidCandidate], Optional[str], bool]:
    """``nlm_index`` (issue #17 step 7, default ``None``, same convention as
    ``_attempt_citation_matcher``'s own parameter): when the raw-source
    ``[TA]`` query below finds LITERALLY ZERO hits, retry once with
    ``reference.source``'s NLM abbreviation (if one is known) before giving
    up. This is a fallback, never a replacement -- a full journal name
    usually DOES resolve via ``[TA]`` (confirmed live: "Journal of Clinical
    Microbiology", "JMIR Rehabilitation and Assistive Technologies" both
    succeed unabbreviated), but a real corpus case does not: "Journal of
    Trauma - Injury, Infection and Critical Care"[ta] returns 0 hits while
    "J Trauma"[ta] (same volume/page) finds the correct PMID 7500389. Only
    fires on a 0-hit raw search, never on an over-cap one -- a query that
    already matched too broadly to verify would only get broader with a
    looser abbreviation. ``nlm_index`` being ``None`` (no catalogue fetched
    yet) reproduces pre-issue-#17-step-7 behaviour exactly, same as
    ``_attempt_citation_matcher``.

    The search counterpart ``verify_candidate`` path (e) (bibliographic
    identity -- journal + volume + first page + strict author gate, no
    title/year condition) never had. Every OTHER attempt fn depends on
    either the reference's own title (title_year/title_words) or ECitMatch's
    journal-name recognition (citation_matcher), so a reference whose title
    is corrupted/translated/reordered, or whose ``reference.source`` string
    ECitMatch rejects as NOT_FOUND/INVALID_JOURNAL, could reach path (e)
    only by accident -- if some OTHER method's search happened to also turn
    up the right candidate. This method searches directly for path (e)'s own
    three coordinates instead.

    Placed immediately BEFORE ``title_year`` in ``_METHOD_ORDER`` (after
    ``citation_matcher``): it is strictly more targeted than either
    title-based fallback below it (three exact bibliographic coordinates vs.
    an exact-phrase or relaxed-AND title search that can still be defeated
    by the same title damage this method exists to route around), so it
    belongs ahead of them; it comes after ``citation_matcher`` because
    ECitMatch is the more authoritative bibliographic matcher when it CAN
    parse the journal name (it also checks author, which this method's query
    deliberately does not), so this is only reached once that has already
    had its shot.

    Placement consequence on a RESUME run (``_resolve_reference`` has no
    per-reference "already resolved, skip" short-circuit -- it walks
    ``_METHOD_ORDER`` and consults the cache PER METHOD): a reference
    already resolved by ``title_year``/``title_words`` on a prior run now
    hits this method FIRST the next time it is processed. This method's
    cache namespace is brand new, so every such row is a cache miss here --
    one extra live ESearch (and, on a hit, EFetches) per previously
    title-resolved reference on the next run -- and if this method's
    ESearch turns up a candidate path (e) accepts, the row's ``method``
    becomes ``bibliographic_search``, replacing whichever title-based method
    resolved it before (in principle ``resolved_pmid`` could change too, if
    the two disagree). Rows resolved by ``embedded``/``doi``/
    ``citation_matcher`` are NOT affected -- those sit earlier in
    ``_METHOD_ORDER`` and are still reached, and still short-circuit the
    walk, before this method is ever consulted. This asymmetry is
    deliberate, not a bug: path (e) (journal + volume + first page + strict
    author, no title/year condition) is the STRONGEST acceptance signal
    anywhere in ``verify_candidate`` -- see that function's docstring -- so
    letting it re-adjudicate a reference a weaker title-based method already
    resolved, at the one-time cost of a re-query, is the intended trade,
    not an accident of insertion order.

    Query is deliberately journal + volume + first page ONLY -- no title, no
    year, no author:

        f'"{journal}"[TA] AND {volume}[VI] AND {first_page}[PG]'

    where ``journal`` is ``_correct_journal_name(reference.source)`` (the
    same alias/typo repair ``citation_matcher`` uses -- it exists for
    exactly the corrupted-journal-name case this method targets too). No
    title/year/author term is added on purpose: a damaged title is the whole
    reason this method exists, a year restriction would reject the very
    online-first/print drift path (e) itself never needed to check, and
    ESearch has no per-reference author field to search on anyway (unlike
    ECitMatch, which resolves author against its own bibliographic index).

    ``esearch_bounded`` with ``max_ids=_BIBLIOGRAPHIC_SEARCH_MAX_HITS``,
    handled exactly like ``_attempt_title_words``'s own over-cap stage: a
    `count` above the cap is recorded as a single rejected candidate naming
    the real total and NOTHING is EFetched. The cap exists because a loose
    journal match (``[TA]`` matches on any of a journal's recognized title
    abbreviations, not one exact string) combined with a common volume+page
    pair could still, in principle, match more broadly than the three
    coordinates look like they should pin down -- cheaper to bound the
    EFetch-verification cost than to trust that combination is always
    narrow.

    Verified via ``_verify_pmids(..., bibliographic_match=False)``: path (e)
    is this method's intended receiver and needs no flag to reach it (path
    (e) has no title/year condition to relax in the first place). Setting
    ``bibliographic_match=True`` would ALSO unlock rule (3)'s prefix-title +
    year-drift-by-1 relaxation -- but unlike ECitMatch, this query never
    corroborates on author, so extending it rule (3)'s corroboration is out
    of scope here; only path (e)'s own strict author gate stands between a
    candidate and acceptance.

    THIRD fallback (issue #17, owner's audit, comment 5445770162, cause 2 of
    3), after the raw-source query and the NLM-abbreviation retry above: on
    a still-zero-hit result, try the renamed-journal variant(s)
    :func:`_renamed_journal_query_variants` derives from ``reference.source``
    -- see that function's docstring for the full rationale (a journal
    rename, not a typo or an ECitMatch-form quirk) and its residual-risk
    note. Same trigger rule as the abbreviation retry: fires ONLY on a
    literal zero-hit result (never on an over-cap one), and stops at the
    first variant whose query returns a non-zero count -- there is normally
    at most one variant to try at all (see that function), but the loop
    structure does not assume that. Real case this recovers (live-verified):
    Ehrlich 2002, PMID 12435927 -- ``"J Trauma Acute Care Surg"[ta] AND
    53[vi] AND 811[pg]`` (the raw/abbreviation queries above) finds nothing,
    ``"J Trauma"[ta] AND 53[vi] AND 811[pg]`` (the derived former-name
    variant) finds it.

    ``_BIBLIOGRAPHIC_SEARCH_CACHE_VERSION`` bumped ``v2`` -> ``v3`` for this
    change (see that constant's own comment): a zero-hit row cached under
    ``v2`` never tried this third fallback, so it is not an honest negative
    any more. Cost on the owner's next resume run: every reference not
    already resolved by ``embedded``/``doi``/``citation_matcher`` (those sit
    earlier in ``_METHOD_ORDER`` and still short-circuit the walk before
    reaching this method) gets re-attempted here -- one extra live ESearch
    per such reference, same as the v1->v2 bump before it. A plain resume
    run does this automatically; it does NOT require
    ``--refresh-unresolved``, because a version bump changes the CACHE KEY
    itself (see ``_bibliographic_search_cache_key``), which is a guaranteed
    cache miss regardless of ``--refresh-unresolved``."""
    journal, _corrected = _correct_journal_name(reference.source)
    volume = reference.volume.strip()
    # text_utils.first_page, not the neighbouring _first_page -- see the
    # comment in _bibliographic_search_cache_key for why: this method's
    # only verifier (verify_candidate path (e)) compares
    # text_utils.first_page(reference.pages) against candidate.first_page,
    # and the ECitMatch-oriented _first_page's ASCII-hyphen-only split
    # would strand an en-dash page range ("151–9") unsplit, producing a
    # query that can never match what path (e) would have accepted.
    ref_first_page = first_page(reference.pages)
    term = f'"{journal}"[TA] AND {volume}[VI] AND {ref_first_page}[PG]'
    count, pmids = esearch_bounded(
        term,
        email=email,
        api_key=api_key,
        api_delay=search_delay,
        session=session,
        max_ids=_BIBLIOGRAPHIC_SEARCH_MAX_HITS,
    )
    # Issue #17 step 7: retry ONCE with the NLM abbreviation when the raw
    # journal name found literally nothing -- see the docstring above. Never
    # fires on count > 0 (including an over-cap count, handled below
    # unchanged) -- only a genuine zero-hit search is retried.
    tried_journal_names = {journal}
    if count == 0 and nlm_index is not None:
        abbreviation = nlm_abbreviation(journal, nlm_index)
        if abbreviation and abbreviation.strip().lower() != journal.strip().lower():
            tried_journal_names.add(abbreviation)
            retry_term = f'"{abbreviation}"[TA] AND {volume}[VI] AND {ref_first_page}[PG]'
            count, pmids = esearch_bounded(
                retry_term,
                email=email,
                api_key=api_key,
                api_delay=search_delay,
                session=session,
                max_ids=_BIBLIOGRAPHIC_SEARCH_MAX_HITS,
            )
    # Third fallback (issue #17, owner's audit, comment 5445770162): a
    # renamed-journal variant -- see _renamed_journal_query_variants and the
    # docstring above. Same "only on a literal zero-hit" trigger; stops at
    # the first variant whose query returns a non-zero count.
    if count == 0 and nlm_index is not None:
        for variant in _renamed_journal_query_variants(reference.source, nlm_index, tried_journal_names):
            tried_journal_names.add(variant)
            variant_term = f'"{variant}"[TA] AND {volume}[VI] AND {ref_first_page}[PG]'
            count, pmids = esearch_bounded(
                variant_term,
                email=email,
                api_key=api_key,
                api_delay=search_delay,
                session=session,
                max_ids=_BIBLIOGRAPHIC_SEARCH_MAX_HITS,
            )
            if count != 0:
                break
    if count > _BIBLIOGRAPHIC_SEARCH_MAX_HITS:
        return (
            [
                Task2PmidCandidate(
                    method="bibliographic_search",
                    candidate_pmid="",
                    verified=False,
                    reject_reason=f"too many hits ({count}) to verify -- bibliographic query too broad",
                )
            ],
            None,
            False,
        )
    return _verify_pmids(
        pmids,
        reference,
        "bibliographic_search",
        email,
        api_key,
        efetch_delay,
        session,
        record_cache,
        record_cache_path,
        bibliographic_match=False,
    )


def _attempt_title_year(
    reference: PackageReferenceEvidence,
    email: str,
    api_key: Optional[str],
    search_delay: float,
    efetch_delay: float,
    session: Optional[requests.Session],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Optional[Path],
) -> tuple[list[Task2PmidCandidate], Optional[str], bool]:
    """Exact-phrase title search. Two query shapes, dispatched on whether
    ``reference.pub_year`` is present -- see ``_title_year_cache_key`` for
    the matching eligibility split.

    Year-bearing (``reference.pub_year`` truthy): the term is produced
    EXACTLY as it always has been --

        f'"{reference.title}"[Title] AND {reference.pub_year}[pdat]'

    -- byte-identical, pinned by a regression test, via plain ``esearch``
    with no hit cap (unchanged behaviour; this branch is not touched by
    issue #17 chunk B's year-less extension at all). This is what keeps
    every currently-cached ``v1:title_year:...`` row valid: reshaping this
    query would silently invalidate them.

    Year-less (``reference.pub_year`` falsy, ``reference.source`` non-blank
    -- see ``_title_year_cache_key`` for why a blank source makes the
    reference ineligible before this function is ever called): drops the
    ``[pdat]`` clause ENTIRELY rather than interpolating the string
    ``"None"`` into the query or guessing a year that isn't there --

        f'"{reference.title}"[Title]'

    No ``[TA]`` journal clause is added here either, even though
    ``verify_candidate`` path (c) (the acceptance path this query exists to
    feed) requires ``journals_match(reference.source, candidate.journal)``.
    PubMed's ``[TA]`` resolves through its own journal-title translation
    table, whose tolerance differs from ``text_utils.journals_match``
    (which additionally accepts an ordered-subsequence containment and a
    colon-subtitle form -- see that function's docstring). A journal string
    ``journals_match`` would happily accept at VERIFICATION time can fail
    ``[TA]`` at SEARCH time, silently dropping a candidate path (c) would
    otherwise have accepted -- the journal requirement's job here is
    eligibility (this function isn't even called without a source string)
    plus verification (path (c) enforces it downstream), never query
    narrowing.

    Because the year clause was the only non-title constraint the
    year-bearing query had, the year-less branch has no comparable
    narrowing left at all -- an exact-phrase title search alone can, for a
    generic-enough title, match broadly. It therefore uses
    ``esearch_bounded`` with ``_TITLE_YEAR_NO_YEAR_MAX_HITS`` and handles an
    over-cap ``count`` exactly the way ``_attempt_title_words`` and
    ``_attempt_bibliographic_search`` already do: a single rejected
    ``Task2PmidCandidate`` (``candidate_pmid=""``, ``verified=False``,
    ``reject_reason`` naming the real count) and zero EFetch calls. The
    year-bearing branch keeps using plain, uncapped ``esearch`` -- it
    already had a year clause doing that narrowing job, so it needs no cap
    of its own and none is added here.

    This is the ONLY search that feeds ``verify_candidate`` path (c)
    (reference year absent, candidate year present, title exact-or-near,
    strict author gate, journal match) -- before this, path (c) was
    reachable only incidentally, if some OTHER method's search happened to
    also surface the right candidate for a year-less reference."""
    if reference.pub_year:
        term = f'"{reference.title}"[Title] AND {reference.pub_year}[pdat]'
        pmids = esearch(term, email=email, api_key=api_key, api_delay=search_delay, session=session)
        return _verify_pmids(
            pmids, reference, "title_year", email, api_key, efetch_delay, session, record_cache, record_cache_path
        )
    term = f'"{reference.title}"[Title]'
    count, pmids = esearch_bounded(
        term,
        email=email,
        api_key=api_key,
        api_delay=search_delay,
        session=session,
        max_ids=_TITLE_YEAR_NO_YEAR_MAX_HITS,
    )
    if count > _TITLE_YEAR_NO_YEAR_MAX_HITS:
        return (
            [
                Task2PmidCandidate(
                    method="title_year",
                    candidate_pmid="",
                    verified=False,
                    reject_reason=f"too many hits ({count}) to verify -- year-less title query too broad",
                )
            ],
            None,
            False,
        )
    return _verify_pmids(
        pmids, reference, "title_year", email, api_key, efetch_delay, session, record_cache, record_cache_path
    )


def _attempt_title_words(
    reference: PackageReferenceEvidence,
    email: str,
    api_key: Optional[str],
    search_delay: float,
    efetch_delay: float,
    session: Optional[requests.Session],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Optional[Path],
) -> tuple[list[Task2PmidCandidate], Optional[str], bool]:
    """Relaxed AND-of-title-words search -- the last-resort fallback after
    title_year's exact-phrase search finds nothing. Tries up to
    ``1 + _TITLE_WORDS_STAGE_COUNT`` stages -- stage 1 the full eligible
    word list, stages 2..N round-robin COMPLEMENTARY fallback subsets (see
    ``_title_words_stages`` -- the property that a single damaged title word
    can only ever poison one FALLBACK stage lives there), stopping at the
    FIRST query whose hits verify a resolved or ambiguous outcome; a query
    that finds nothing, or too many hits to safely verify, simply falls
    through to the next one. Each ``esearch_bounded`` so a query whose
    broadened term set matches thousands of records is rejected on COUNT
    alone, before paging through or EFetch-verifying a single one of them --
    and its rejection reason reports that real total count, not a truncated
    page of it.

    Issue #17 step 7: EACH stage now tries up to TWO query variants, in
    order -- the pre-existing year-constrained one
    (``... AND {year}[pdat]``), then (only when a first-author surname is
    available, and only if the year-constrained variant did not resolve or
    go ambiguous) an author-constrained one that swaps the ``[pdat]`` clause
    for ``... AND {surname}[au]``. The year variant is kept, not replaced: a
    reference.pub_year that matches the candidate's real publication year
    exactly is a strong constraint the author variant doesn't have. But a
    reference's recorded year can be off by one from PubMed's own (an
    online-first vs. print drift the SAME title-word query cannot route
    around by construction, since the year clause is ANDed onto every
    stage), which structurally excludes the correct candidate from EVERY
    stage's year-constrained query -- real corpus case confirmed live
    (issue #17 audit): Gallos 2024 (NEJM, actually PMID 37158447) --
    ``... AND 2024[pdat]`` finds only an unrelated 2024 paper (38844798),
    while ``... AND Gallos[au]`` finds both, including the correct one.
    Worst case is therefore up to ``2 * (1 + _TITLE_WORDS_STAGE_COUNT)``
    (currently 6) ESearch calls when a surname is available, or still at
    most ``1 + _TITLE_WORDS_STAGE_COUNT`` (3) when it is not.

    Deliberately verified with bibliographic_match=False (see
    verify_candidate) on every query, year- or author-constrained alike:
    this method has no independent bibliographic corroboration the way
    ECitMatch does, so only the strict exact-year + exact-author +
    exact-title-key rule may accept -- a loosened *search* must never
    become a loosened *match*. (The author-constrained query's own
    selectivity comes entirely from the surname it searches on plus the
    title words -- verify_candidate's author gate re-checks that same
    surname independently at match time regardless of which query variant
    found the candidate.)"""
    # stages is guaranteed non-empty here: the dispatcher only reaches this
    # attempt fn when _title_words_cache_key(reference) is not None, and that
    # function already returns None for an empty _title_words_stages(...) --
    # an empty `stages` can't actually happen, but that's an implicit
    # coupling across two functions, not something enforced here.
    all_candidates: list[Task2PmidCandidate] = []
    author_surname = _first_author_surname(reference.authors)
    for words in _title_words_stages(reference.title):
        word_terms = " AND ".join(f"{w}[Title]" for w in words)
        query_variants = [("year", f"{word_terms} AND {reference.pub_year}[pdat]")]
        if author_surname:
            query_variants.append(("author", f"{word_terms} AND {author_surname}[au]"))
        for variant_label, term in query_variants:
            count, pmids = esearch_bounded(
                term,
                email=email,
                api_key=api_key,
                api_delay=search_delay,
                session=session,
                max_ids=_TITLE_WORDS_MAX_HITS,
            )
            if count > _TITLE_WORDS_MAX_HITS:
                # Guard against a generic query matching too broadly to
                # safely EFetch-verify every hit -- treat as no result for
                # this query variant (falls through to the next one) rather
                # than a network-expensive fishing expedition. `count` is
                # the real total ESearch found, not len(pmids) --
                # esearch_bounded never paged for it, so pmids is always
                # empty here.
                all_candidates.append(
                    Task2PmidCandidate(
                        method="title_words",
                        candidate_pmid="",
                        verified=False,
                        reject_reason=(
                            f"too many hits ({count}) to verify -- title too generic "
                            f"({variant_label}-constrained)"
                        ),
                    )
                )
                continue
            candidates, resolved_pmid, ambiguous = _verify_pmids(
                pmids,
                reference,
                "title_words",
                email,
                api_key,
                efetch_delay,
                session,
                record_cache,
                record_cache_path,
                bibliographic_match=False,
            )
            all_candidates.extend(candidates)
            if ambiguous or resolved_pmid is not None:
                return all_candidates, resolved_pmid, ambiguous
    return all_candidates, None, False


def _attempt_journal_page_search(
    reference: PackageReferenceEvidence,
    email: str,
    api_key: Optional[str],
    search_delay: float,
    efetch_delay: float,
    session: Optional[requests.Session],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Optional[Path],
    nlm_index: Optional[JournalIndex] = None,
) -> tuple[list[Task2PmidCandidate], Optional[str], bool]:
    """New method (issue #17, owner's audit, comment 5445770162, cause 3 of
    3): the volume-corruption route. Placed immediately BEFORE
    ``author_journal_search`` in ``_METHOD_ORDER`` -- see that tuple's
    comment for the placement rationale and the one-time re-attempt cost.

    Query is deliberately VOLUME-FREE -- that omission is the entire point
    of this method, not an oversight:

        f'"{journal}"[TA] AND {first_page}[PG] AND {surname}[au]'

    plus ``AND {year}[pdat]`` when ``reference.pub_year`` is present. Every
    OTHER method that reaches a journal at all either ALSO uses the
    reference's own (potentially corrupted) volume in its query
    (``bibliographic_search``) or depends on ECitMatch's own volume matching
    (``citation_matcher``), so a reference whose ``reference.volume`` is
    simply wrong -- a transcription/OCR slip, not a formatting quirk -- can
    defeat every one of them even when its journal, page, author and title
    are all perfectly intact. Real corpus case, live-verified (Pilarowski
    2021, PMID 33394052): the reference's recorded volume is ``23``; the
    article is actually in volume ``223`` --

        "J Infect Dis"[ta] AND 23[vi]  AND 1139[pg]  -> n=0
        "J Infect Dis"[ta] AND 223[vi] AND 1139[pg]  -> n=1  = 33394052

    Note what this method does NOT do: it never learns or corrects the
    reference's volume, and it never checks the candidate's volume either
    (unlike ``verify_candidate`` path (e), which is now permanently blind to
    this reference -- ``23 != 223`` -- and always will be, since nothing
    here repairs the stored value). It simply stops asking about volume at
    all, so a wrong value can no longer cost it a match; a correct
    identification still has to come from elsewhere -- title/author/year
    (rule (2)) or the journal-corroborated relaxations (paths (a)-(c)), the
    same acceptance paths a title-preserving, volume-corrupted reference
    would need regardless of which method's search found it. Do NOT read
    this as license to loosen ``verify_candidate`` for volume-corrupted
    references specifically -- the fix belongs entirely on the SEARCH side
    (CLAUDE.md: "a loosened search must never become a loosened match"); see
    the regression test asserting Pilarowski is accepted via the ordinary
    title+author+year rule, not by relaxing path (e)'s volume check.

    Journal name goes through the same ``_correct_journal_name`` repair
    every other method uses. ``journal``, ``first_page``
    (:func:`text_utils.first_page`, not the neighbouring module-local
    ``_first_page`` -- see ``_journal_page_search_cache_key``'s docstring
    for why) and ``surname`` (:func:`_first_author_surname`) are exactly the
    three fields that cache key's eligibility already requires non-empty,
    so this function never has to re-check them.

    Same zero-hit fallback chain as ``_attempt_bibliographic_search``, in
    the same order: (1) raw ``reference.source``-derived journal name, (2)
    on a literal zero-hit, the NLM abbreviation (``nlm_abbreviation``) if
    one is known, (3) on a still-zero-hit, a renamed-journal variant (see
    ``_renamed_journal_query_variants``) if the catalogue confirms one.
    Same ``_JOURNAL_PAGE_SEARCH_MAX_HITS`` cap on every attempt, handled
    exactly like every other over-cap stage in this module: a single
    rejected candidate naming the real count, zero EFetch calls.

    Verified with ``_verify_pmids(..., bibliographic_match=False)``: this
    query has no independent ECitMatch-style corroboration of its own, so
    rule (3) (the ECitMatch-only prefix-title relaxation) is unavailable to
    it, exactly as for ``bibliographic_search``/``author_journal_search``.

    IMPORTANT -- what is and is not foreclosed here: every OTHER acceptance
    path in ``verify_candidate``, INCLUDING path (e) (bibliographic
    identity), remains fully available to whatever candidate this method's
    query happens to surface -- ``verify_candidate`` is called on the
    candidate/reference pair alone and never knows or cares which method
    produced the candidate (``bibliographic_match`` aside, and this method
    always passes ``False`` for it). Eligibility here (``reference.source``
    + first page + author surname) says NOTHING about whether
    ``reference.volume`` is itself correct, or even present in this
    method's own volume-free query -- so a reference with a perfectly
    INTACT volume can also reach this method and be accepted via path (e),
    same as for any other method's candidates. Concrete route: a reference
    whose ``bibliographic_search`` query (no author term) came back OVER
    ``_BIBLIOGRAPHIC_SEARCH_MAX_HITS`` and was rejected on count alone,
    whose title then defeats ``title_year``/``title_words`` -- this
    method's added author-surname term is strictly narrower and can land
    under its own cap, surfacing the same candidate path (e) would have
    accepted all along. See
    ``test_attempt_journal_page_search_intact_volume_accepted_via_path_e``.

    What genuinely IS foreclosed: for the VOLUME-CORRUPTED reference this
    method exists for (Pilarowski above), path (e) specifically cannot
    accept -- THAT reference's own stored volume is wrong and nothing in
    this pipeline repairs it, so ``ref_volume == cand_volume`` fails for it
    by construction. That is a fact about a volume-corrupted reference, not
    a fact about this method's candidates in general -- do not read the
    Pilarowski case as evidence that path (e) is structurally unreachable
    from this method; it only means path (e) has nothing to offer THAT ONE
    reference, exactly as it would for any other method that happened to
    surface a candidate for it. A loosened *search* must never become a
    loosened *match*."""
    journal, _corrected = _correct_journal_name(reference.source)
    author_surname = _first_author_surname(reference.authors)
    ref_first_page = first_page(reference.pages)

    def _search(journal_name: str) -> tuple[int, list[str]]:
        term = f'"{journal_name}"[TA] AND {ref_first_page}[PG] AND {author_surname}[au]'
        if reference.pub_year:
            term += f" AND {reference.pub_year}[pdat]"
        return esearch_bounded(
            term,
            email=email,
            api_key=api_key,
            api_delay=search_delay,
            session=session,
            max_ids=_JOURNAL_PAGE_SEARCH_MAX_HITS,
        )

    tried_journal_names = {journal}
    count, pmids = _search(journal)
    if count == 0 and nlm_index is not None:
        abbreviation = nlm_abbreviation(journal, nlm_index)
        if abbreviation and abbreviation.strip().lower() != journal.strip().lower():
            tried_journal_names.add(abbreviation)
            count, pmids = _search(abbreviation)
    if count == 0 and nlm_index is not None:
        for variant in _renamed_journal_query_variants(reference.source, nlm_index, tried_journal_names):
            tried_journal_names.add(variant)
            count, pmids = _search(variant)
            if count != 0:
                break

    if count > _JOURNAL_PAGE_SEARCH_MAX_HITS:
        return (
            [
                Task2PmidCandidate(
                    method="journal_page_search",
                    candidate_pmid="",
                    verified=False,
                    reject_reason=f"too many hits ({count}) to verify -- journal+page query too broad",
                )
            ],
            None,
            False,
        )
    return _verify_pmids(
        pmids,
        reference,
        "journal_page_search",
        email,
        api_key,
        efetch_delay,
        session,
        record_cache,
        record_cache_path,
        bibliographic_match=False,
    )


def _attempt_author_journal_search(
    reference: PackageReferenceEvidence,
    email: str,
    api_key: Optional[str],
    search_delay: float,
    efetch_delay: float,
    session: Optional[requests.Session],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Optional[Path],
    nlm_index: Optional[JournalIndex] = None,
) -> tuple[list[Task2PmidCandidate], Optional[str], bool]:
    """Last-resort method (issue #17 step 7, always LAST in ``_METHOD_ORDER``
    -- see that constant): ``{surname}[au] AND "{journal}"[ta]``, plus
    ``AND {year}[pdat]`` when ``reference.pub_year`` is present. No title
    term at all -- this is the one method that reaches a reference whose
    title search (title_year/title_words) already failed for some other
    reason (a damaged/reordered/translated title) while its author and
    journal are both intact.

    Runs with the year clause when available (narrower), WITHOUT one when
    it is not -- real corpus case confirmed live: Mirghafourvand, Aust N Z
    J Obstet Gynaecol, no recorded ``pub_year`` --
    ``Mirghafourvand[au] AND "Aust N Z J Obstet Gynaecol"[ta]`` alone finds
    the single correct hit, PMID 25688820. Eligibility (see
    ``_author_journal_search_cache_key``) requires BOTH ``reference.source``
    and a first-author surname regardless of year, since with no title term
    those two are this method's only selectivity.

    Same zero-hit NLM-abbreviation fallback as ``_attempt_bibliographic_
    search`` (see that function's docstring): the raw ``reference.source``
    is tried first, and ONLY on a literal zero-hit result is it retried
    once with ``nlm_abbreviation``'s abbreviation, never replacing the raw
    search. Same ``_AUTHOR_JOURNAL_SEARCH_MAX_HITS`` cap on both the raw and
    the retried query, handled exactly like every other over-cap stage in
    this module: a single rejected candidate naming the real count, zero
    EFetch calls.

    Verified with bibliographic_match=False: this query has no independent
    corroboration ECitMatch-style, so only verify_candidate's strict
    exact-year (when present) + exact-author + exact-title-key rule may
    accept -- a loosened *search* must never become a loosened *match*."""
    journal, _corrected = _correct_journal_name(reference.source)
    author_surname = _first_author_surname(reference.authors)

    def _search(journal_name: str) -> tuple[int, list[str]]:
        term = f'{author_surname}[au] AND "{journal_name}"[ta]'
        if reference.pub_year:
            term += f" AND {reference.pub_year}[pdat]"
        return esearch_bounded(
            term,
            email=email,
            api_key=api_key,
            api_delay=search_delay,
            session=session,
            max_ids=_AUTHOR_JOURNAL_SEARCH_MAX_HITS,
        )

    count, pmids = _search(journal)
    if count == 0 and nlm_index is not None:
        abbreviation = nlm_abbreviation(journal, nlm_index)
        if abbreviation and abbreviation.strip().lower() != journal.strip().lower():
            count, pmids = _search(abbreviation)

    if count > _AUTHOR_JOURNAL_SEARCH_MAX_HITS:
        return (
            [
                Task2PmidCandidate(
                    method="author_journal_search",
                    candidate_pmid="",
                    verified=False,
                    reject_reason=f"too many hits ({count}) to verify -- author+journal query too broad",
                )
            ],
            None,
            False,
        )
    return _verify_pmids(
        pmids,
        reference,
        "author_journal_search",
        email,
        api_key,
        efetch_delay,
        session,
        record_cache,
        record_cache_path,
        bibliographic_match=False,
    )


_ATTEMPT_FNS = {
    "embedded": _attempt_embedded,
    "doi": _attempt_doi,
    "citation_matcher": _attempt_citation_matcher,
    "bibliographic_search": _attempt_bibliographic_search,
    "title_year": _attempt_title_year,
    "title_words": _attempt_title_words,
    "journal_page_search": _attempt_journal_page_search,
    "author_journal_search": _attempt_author_journal_search,
}


# ---------------------------------------------------------------------------
# Per-reference resolution
# ---------------------------------------------------------------------------
def _resolve_reference(
    pmcid: str,
    tier: str,
    study: PackageStudyEvidence,
    reference: PackageReferenceEvidence,
    reference_index: int,
    cache_index: dict[str, ReferenceResolution],
    stale_unresolved_keys: set[str],
    refresh_unresolved: bool,
    email: str,
    api_key: Optional[str],
    citation_delay: float,
    efetch_delay: float,
    session: Optional[requests.Session],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Optional[Path],
    nlm_index: Optional[JournalIndex] = None,
) -> tuple[ReferenceResolution, bool]:
    """Resolve one reference through the embedded -> doi -> citation_matcher
    -> title_year pipeline, stopping at the first verified result. Returns
    ``(row, touched_network)``.

    ``nlm_index`` (issue #21, default ``None``) is only ever consulted by a
    LIVE ``citation_matcher``, ``bibliographic_search`` or
    ``author_journal_search`` attempt below (the latter two added by issue
    #17 step 7) -- see ``_attempt_citation_matcher``,
    ``_attempt_bibliographic_search``, ``_attempt_author_journal_search``. A
    cache hit never reaches it: a cached row's candidate already reflects
    whatever the NLM retry did (or didn't do) on the run that produced it,
    and ``_verify_pmids`` below only re-verifies those already-cached PMIDs
    (record-cache only, no ECitMatch call)."""
    touched_network = False
    all_candidates: list[Task2PmidCandidate] = []
    # Fallback identity for a reference with zero eligible methods at all
    # (no embedded id, no DOI, no journal-article reference_type) -- never
    # shared with another reference by construction, so caching it is safe
    # but never actually saves a network call either.
    last_cache_key = _cache_key("unresolvable", f"{pmcid}|{study.study_id}|{reference_index}")

    def _make_row(cache_key: str, status: str, resolved_pmid: Optional[str], method: str) -> ReferenceResolution:
        return ReferenceResolution(
            pmcid=pmcid,
            tier=tier,  # type: ignore[arg-type]
            study_id=study.study_id,
            kind=study.kind,
            reference_index=reference_index,
            crs_id=reference.crs_id or study.crs_id,
            cache_key=cache_key,
            status=status,  # type: ignore[arg-type]
            resolved_pmid=resolved_pmid,
            method=method,
            candidates=list(all_candidates),
            # Offline structural classification -- see classify_unresolved's
            # docstring. Only ever computed for the row this function actually
            # returns as "unresolved" (the fallback at the bottom of the
            # method loop below); every other status leaves it "".
            unresolved_reason=(
                classify_unresolved(reference, study.study_id) if status == "unresolved" else ""
            ),
        )

    for method in _METHOD_ORDER:
        cache_key = _METHOD_CACHE_KEY_FNS[method](reference)
        if cache_key is None:
            continue  # not eligible for this method
        last_cache_key = cache_key

        cached = cache_index.get(cache_key)
        bypass_stale = refresh_unresolved and cache_key in stale_unresolved_keys
        if cached is not None and not bypass_stale:
            # Filter to just THIS method's own candidates -- cached may be a
            # row built for a different reference that also tried other,
            # unrelated methods; those must never bleed into this
            # reference's own candidate list. See module docstring.
            method_candidates = [c for c in cached.candidates if c.method == method]
            # What IS trusted from a cache hit vs what is NOT (see module
            # docstring): the candidate PMIDs are a pure function of the
            # cache key and safe to reuse, but each candidate's `verified`
            # flag is NOT -- it was decided against whichever OTHER
            # reference happened to produce this cache_key first, and
            # verify_candidate depends primarily on THIS reference's own
            # title/author/year. So re-run the cached PMIDs back through
            # _verify_pmids (record-cache only -- no ESearch/ECitMatch)
            # against the reference actually being resolved, rather than
            # trusting `cached`'s verified flags.
            cached_pmids = [
                c.candidate_pmid
                for c in method_candidates
                if c.candidate_pmid and _NUMERIC_RE.match(c.candidate_pmid)
            ]
            # A method that never found (or was never eligible to search
            # for) a numeric PMID -- the "no PubMed hits" / "too many hits"
            # / "not purely numeric" placeholders -- has nothing to
            # re-verify; cached_pmids is simply empty, and _verify_pmids([])
            # already handles that gracefully (the "no PubMed hits"
            # fall-through), so no special-casing is needed here.
            missing_records = [p for p in dict.fromkeys(cached_pmids) if p not in record_cache]
            if missing_records:
                touched_network = True
            candidates, resolved_pmid, ambiguous = _verify_pmids(
                cached_pmids,
                reference,
                method,
                email,
                api_key,
                efetch_delay,
                session,
                record_cache,
                record_cache_path,
                # Derived from the method being processed, matching what a
                # live _attempt_citation_matcher call would pass -- never
                # trust the STALE row's own bibliographic_match choice.
                bibliographic_match=(method == "citation_matcher"),
            )
            all_candidates.extend(candidates)
            if ambiguous:
                row = _make_row(cache_key, "ambiguous", None, method)
                cache_index[cache_key] = row
                return row, touched_network
            if resolved_pmid is not None:
                row = _make_row(cache_key, "resolved", resolved_pmid, method)
                cache_index[cache_key] = row
                return row, touched_network
            continue  # this method was tried before (cached) and rejected -- fall through

        touched_network = True
        # nlm_index only means anything to _attempt_citation_matcher (issue
        # #21), _attempt_bibliographic_search and _attempt_author_journal_
        # search (both issue #17 step 7), and _attempt_journal_page_search
        # (issue #17, owner's audit, comment 5445770162) -- the other
        # attempt fns don't accept the kwarg at all, so it is passed
        # conditionally rather than unconditionally threading a new
        # parameter through every attempt fn's signature.
        extra_kwargs = (
            {"nlm_index": nlm_index}
            if method
            in ("citation_matcher", "bibliographic_search", "journal_page_search", "author_journal_search")
            else {}
        )
        candidates, resolved_pmid, ambiguous = _ATTEMPT_FNS[method](
            reference,
            email,
            api_key,
            citation_delay,
            efetch_delay,
            session,
            record_cache,
            record_cache_path,
            **extra_kwargs,
        )
        all_candidates.extend(candidates)
        # Cache THIS method's own outcome only (not the whole accumulated
        # all_candidates) -- keeps the cache entry safe to reuse for any
        # future reference sharing this exact cache_key, regardless of what
        # earlier/later methods that other reference does or doesn't try.
        method_row = ReferenceResolution(
            pmcid=pmcid,
            tier=tier,  # type: ignore[arg-type]
            study_id=study.study_id,
            kind=study.kind,
            reference_index=reference_index,
            crs_id=reference.crs_id or study.crs_id,
            cache_key=cache_key,
            status="ambiguous" if ambiguous else ("resolved" if resolved_pmid else "unresolved"),
            resolved_pmid=resolved_pmid,
            method=method,
            candidates=list(candidates),
        )
        cache_index[cache_key] = method_row

        if ambiguous:
            row = _make_row(cache_key, "ambiguous", None, method)
            return row, touched_network
        if resolved_pmid is not None:
            row = _make_row(cache_key, "resolved", resolved_pmid, method)
            return row, touched_network
        # Not verified -- fall through to the next eligible method.

    row = _make_row(last_cache_key, "unresolved", None, "")
    return row, touched_network


# ---------------------------------------------------------------------------
# Cache loading
# ---------------------------------------------------------------------------
def _build_cache_index(
    rows: list[ReferenceResolution],
) -> tuple[dict[str, ReferenceResolution], set[str]]:
    """Build ``(cache_index, stale_unresolved_keys)`` from already-loaded
    ``pmid_resolution_cache.jsonl`` rows. Split from the file read itself
    (see ``resolve_tier_pmids``, which reads the cache file once and reuses
    the same rows to prewarm the EFetch record cache below) -- later rows
    win on a cache_key collision (file order == chronological order across
    runs), for both structures."""
    cache_index: dict[str, ReferenceResolution] = {}
    stale_unresolved_keys: set[str] = set()
    for row in rows:
        cache_index[row.cache_key] = row
        if row.status == "unresolved":
            stale_unresolved_keys.add(row.cache_key)
        else:
            stale_unresolved_keys.discard(row.cache_key)
    return cache_index, stale_unresolved_keys


def _collect_candidate_pmids(rows: list[ReferenceResolution]) -> list[str]:
    """Every distinct, EFetch-fetchable PMID (non-empty, purely numeric --
    e.g. never a mistagged DOI recorded under ``method="embedded"``) ever
    recorded as a ``Task2PmidCandidate`` across ``rows``, in first-seen
    order. Feeds the EFetch record-cache prewarm below."""
    seen: dict[str, None] = {}
    for row in rows:
        for candidate in row.candidates:
            pmid = candidate.candidate_pmid
            if pmid and _NUMERIC_RE.match(pmid):
                seen.setdefault(pmid, None)
    return list(seen)


def _prewarm_record_cache(
    resolution_rows: list[ReferenceResolution],
    record_cache: dict[str, ArticleRecord],
    record_cache_path: Path,
    email: str,
    api_key: Optional[str],
    efetch_delay: float,
    session: Optional[requests.Session],
) -> int:
    """EFetch every distinct candidate PMID from ``resolution_rows`` not
    already in ``record_cache``, in batches of ``EFETCH_BATCH_SIZE``,
    persisting ``record_cache_path`` after each batch (CLAUDE.md:
    incremental persistence for long network loops -- never accumulate only
    in memory and write once at the end).

    This is what makes re-verifying the whole tier after a matching-logic
    change (e.g. this PR's ``verify_candidate`` normalization fix) cost zero
    network calls on a warm cache: every PMID this run's ``_verify_pmids``
    could possibly need was already fetched by a *previous* run and is sitting
    on disk. Never persists a negative/"not found" entry -- a PMID EFetch
    returns nothing for is simply retried on the next run rather than cached
    as a permanent miss. Returns the number of records actually fetched (for
    progress logging in units of *records*, not lines/PMIDs attempted)."""
    missing = [pmid for pmid in _collect_candidate_pmids(resolution_rows) if pmid not in record_cache]
    if not missing:
        return 0

    fetched_total = 0
    for start in range(0, len(missing), EFETCH_BATCH_SIZE):
        chunk = missing[start : start + EFETCH_BATCH_SIZE]
        records = efetch_by_pmids(chunk, email=email, api_key=api_key, api_delay=efetch_delay, session=session)
        for record in records:
            record_cache[record.pmid] = record
            append_jsonl(record_cache_path, record)
        fetched_total += len(records)
        logger.info(
            "efetch_record_cache prewarm: %d records fetched so far (%d/%d candidate PMIDs attempted)",
            fetched_total,
            min(start + len(chunk), len(missing)),
            len(missing),
        )
    return fetched_total


def _iter_references(evidence_list: list[Task2Evidence]):
    for evidence in evidence_list:
        for study in evidence.studies:
            for reference_index, reference in enumerate(study.references):
                yield evidence, study, reference_index, reference


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def resolve_tier_pmids(
    settings: Settings,
    tier: str,
    session: Optional[requests.Session] = None,
    limit: Optional[int] = None,
    refresh_unresolved: bool = False,
) -> dict[str, int]:
    """Resolve every reference in one tier's ``task2_evidence/*.json`` files.

    Normal mode: incrementally ``append_jsonl``s one row per reference as it
    is encountered (a crash mid-run loses at most the row in flight); once
    ``limit`` new (non-cache-hit) resolutions have been attempted, the run
    stops -- remaining references are simply left for a future run. This
    append happens even on a pure cache hit, so a second run over the same
    evidence would double the file if nothing undid it -- which is exactly
    what happened on 2026-08-27 (cc-by 671->1342 rows). Normal mode now
    self-heals this at end-of-run: after the loop, the file is re-read,
    passed through ``compact_resolution_rows`` (one row per reference,
    last-wins), and rewritten only if that shrank it -- see the code just
    after the loop below for why a crash before that point is still safe.

    ``--refresh-unresolved`` mode processes every reference regardless of
    ``limit`` (stopping early here would force ``write_jsonl_atomic`` to
    replace the cache file with a truncated, data-losing subset); ``limit``
    instead caps how many stale-``unresolved`` cache entries get bypassed
    and re-queried -- once that budget is spent, remaining stale entries are
    honored normally (no bypass) for the rest of the run. The full,
    internally-consistent set of rows is written once at the end via
    ``write_jsonl_atomic`` (an append-only file can't represent "replace
    this stale row with a fresh one" without a full rewrite) -- already
    one-row-per-reference by construction, so it needs no separate
    compaction pass.

    ``limit`` bounds *resolution attempts* only (the loop below). It does
    NOT bound the EFetch record-cache prewarm, which always runs first and
    unconditionally fetches every distinct candidate PMID from
    ``pmid_resolution_cache.jsonl`` not yet in ``efetch_record_cache.jsonl``
    -- see ``_prewarm_record_cache``. That is deliberate (a partial prewarm
    would just mean re-fetching the same PMIDs again next run) and is itself
    bounded by the resolution cache's own size (batches of
    ``EFETCH_BATCH_SIZE``, e.g. ~1,200 distinct PMIDs / 7 EFetch calls for a
    full cc-by-nc run), never by ``--limit``.

    ``nlm_index`` (issue #21, extended to two more methods by issue #17 step
    7, then a third -- ``journal_page_search`` -- by the owner's later
    audit, comment 5445770162): loaded ONCE per tier run, offline, from
    whatever ``fetch-nlm-journals`` has cached at
    ``paths.nlm_journal_catalogue_path()`` -- ``None`` (no catalogue fetched
    yet) makes every ``_attempt_citation_matcher``/``_attempt_bibliographic_
    search``/``_attempt_journal_page_search``/``_attempt_author_journal_
    search`` call behave exactly as it did before nlm_journals existed at
    all. Tier-independent, but re-loaded per
    tier call here rather than hoisted to a module-level singleton (a few
    hundred milliseconds to parse, paid at most twice for ``--tier all``) --
    keeps this function's only global state the same as everything else in
    this module: none.
    """
    paths = tier_paths(tier)
    evidence_dir = paths["task2_evidence"]
    cache_path = paths["pmid_resolution_cache"]
    record_cache_path = paths["efetch_record_cache"]
    nlm_index = load_journal_index(nlm_journal_catalogue_path())

    # One shared session for the whole tier run (mirrors
    # fetch_data_packages_cmd) -- resolving a tier can make many separate
    # ESearch/EFetch/ECitMatch calls (one per reference), so creating a new
    # requests.Session() per call here would lose connection reuse.
    session = session or requests.Session()

    evidence_paths = sorted(evidence_dir.glob("*.json")) if evidence_dir.exists() else []
    evidence_list = [
        Task2Evidence.model_validate_json(p.read_text(encoding="utf-8")) for p in evidence_paths
    ]

    resolution_rows = read_jsonl(cache_path, ReferenceResolution)
    cache_index, stale_unresolved_keys = _build_cache_index(resolution_rows)
    record_cache: dict[str, ArticleRecord] = {r.pmid: r for r in read_jsonl(record_cache_path, ArticleRecord)}

    citation_delay = max(settings.api_delay, CITATION_MATCHER_MIN_DELAY)
    efetch_delay = settings.effective_api_delay

    prewarmed = _prewarm_record_cache(
        resolution_rows,
        record_cache,
        record_cache_path,
        settings.pubmed_email,
        settings.pubmed_api_key,
        efetch_delay,
        session,
    )

    stats: dict[str, int] = {
        "references": 0,
        "cache_hits": 0,
        "new_resolutions": 0,
        # One resolved_<method> key per _METHOD_ORDER entry, seeded to 0 up
        # front (2026-08-27 review fix, issue #17 P2): the aggregation loop
        # below only does `stats.get(key, 0) + 1`, so a method that never
        # resolves anything this run would otherwise never get a key at all
        # -- indistinguishable from "forgot to report it" once it reaches the
        # CLI table. Seeding from _METHOD_ORDER (rather than listing the keys
        # by hand, as this dict used to) means a future method appended there
        # is automatically a 0-filled column here too, closing the gap that
        # let `author_journal_search` go missing from this dict AND the CLI
        # table it feeds.
        **{f"resolved_{method}": 0 for method in _METHOD_ORDER},
        "unresolved": 0,
        "ambiguous": 0,
        "record_cache_prewarmed": prewarmed,
    }

    new_count = 0
    refresh_rows: list[ReferenceResolution] = []

    for evidence, study, reference_index, reference in _iter_references(evidence_list):
        if not refresh_unresolved and limit is not None and new_count >= limit:
            break  # normal mode: stop attempting anything further this run

        effective_refresh = refresh_unresolved and (limit is None or new_count < limit)
        row, touched_network = _resolve_reference(
            evidence.pmcid,
            evidence.tier,
            study,
            reference,
            reference_index,
            cache_index,
            stale_unresolved_keys,
            effective_refresh,
            settings.pubmed_email,
            settings.pubmed_api_key,
            citation_delay,
            efetch_delay,
            session,
            record_cache,
            record_cache_path,
            nlm_index,
        )

        stats["references"] += 1
        if touched_network:
            new_count += 1
            stats["new_resolutions"] += 1
        else:
            stats["cache_hits"] += 1
        if row.status == "resolved":
            stats[f"resolved_{row.method}"] = stats.get(f"resolved_{row.method}", 0) + 1
        elif row.status == "ambiguous":
            stats["ambiguous"] += 1
        else:
            stats["unresolved"] += 1

        if refresh_unresolved:
            refresh_rows.append(row)
        else:
            append_jsonl(cache_path, row)

    if refresh_unresolved:
        write_jsonl_atomic(cache_path, refresh_rows)
    else:
        # Self-healing end-of-run compaction (2026-08-27 incident): the loop
        # above `append_jsonl`s a row per reference EVERY run, including pure
        # cache hits, so a second normal-mode run over the same evidence
        # doubles the file unless something re-collapses it. This is that
        # something. Re-read from disk (not built from `refresh_rows`, which
        # stays empty in normal mode, or from a running list assembled in the
        # loop above, which would need to also account for whatever was
        # already on disk before this run started) so the compaction covers
        # every row on disk -- including ones written by prior runs and never
        # touched by this one (e.g. a `--limit` early stop, see this
        # function's docstring). Crash-safety is unaffected either way: a
        # crash before this point just leaves duplicates for the next
        # completed run (or any reader below) to collapse; the per-reference
        # `append_jsonl` above is unchanged.
        on_disk_rows = read_jsonl(cache_path, ReferenceResolution)
        compacted_rows = compact_resolution_rows(on_disk_rows)
        if len(compacted_rows) < len(on_disk_rows):
            write_jsonl_atomic(cache_path, compacted_rows)
            logger.info(
                "pmid_resolution_cache compacted: %d -> %d rows (%d duplicate(s) dropped)",
                len(on_disk_rows),
                len(compacted_rows),
                len(on_disk_rows) - len(compacted_rows),
            )

    return stats


def resolve_task2_pmids(
    settings: Settings,
    tier: str = "all",
    session: Optional[requests.Session] = None,
    limit: Optional[int] = None,
    refresh_unresolved: bool = False,
) -> dict[str, dict[str, int]]:
    return {
        t: resolve_tier_pmids(settings, t, session=session, limit=limit, refresh_unresolved=refresh_unresolved)
        for t in resolve_tiers(tier)
    }


# ---------------------------------------------------------------------------
# Offline reverification (`reverify-task2-pmids`): re-decide every row in a
# tier's pmid_resolution_cache.jsonl against the CURRENT verify_candidate
# rules, using ONLY what is already on disk -- the candidate PMIDs each row
# already recorded, and their ArticleRecords in efetch_record_cache.jsonl
# (see _prewarm_record_cache). No ESearch/ECitMatch call is needed: every
# candidate PMID a re-verify could possibly need was already discovered by a
# PRIOR resolve-task2-pmids run and is sitting in the resolution cache.
#
# Why this exists (rather than `resolve-task2-pmids --refresh-unresolved`):
# --refresh-unresolved re-asks NCBI's ECitMatch/ESearch for every stale
# `unresolved` row -- ~25-30 minutes at ECitMatch's 3 req/s cap for the real
# corpus's ~3,200 unresolved rows -- purely to re-apply a matching-logic
# change that doesn't depend on the search results at all, only on how a
# candidate PMID we ALREADY HAVE compares against its reference. Re-asking
# NCBI can also return a WORSE answer than the one already on disk (a
# transient ECitMatch miss, a since-corrected PubMed record), which risks
# losing information this offline path never needs to touch.
# ---------------------------------------------------------------------------
def _build_reference_lookup(
    evidence_list: list[Task2Evidence],
) -> dict[tuple[str, str, int], PackageReferenceEvidence]:
    """``(pmcid, study_id, reference_index)`` -> ``PackageReferenceEvidence``,
    across every evidence file in the tier -- the same addressing key a
    ``ReferenceResolution`` row is written under (``kind`` is deliberately
    not part of it, matching how the reverify step looks a row's reference
    back up). A pmcid/study_id/reference_index collision between an included
    and an excluded study group is not expected in practice; if it ever
    happens, the later-seen evidence file's reference wins -- the same
    "last one wins" convention ``_build_cache_index`` uses above."""
    lookup: dict[tuple[str, str, int], PackageReferenceEvidence] = {}
    for evidence, study, reference_index, reference in _iter_references(evidence_list):
        lookup[(evidence.pmcid, study.study_id, reference_index)] = reference
    return lookup


def _method_for_verified_pmid(candidates: list[Task2PmidCandidate], pmid: str) -> str:
    """The method of the first candidate (in stored order -- i.e. the order
    methods were originally attempted, see ``_METHOD_ORDER``) that is both
    verified and carries ``pmid``. Mirrors how live resolution picks a
    terminal method: the first method to independently verify wins."""
    for candidate in candidates:
        if candidate.verified and candidate.candidate_pmid == pmid:
            return candidate.method
    return ""


def _reverify_row_candidates(
    row: ReferenceResolution,
    reference: PackageReferenceEvidence,
    record_cache: dict[str, ArticleRecord],
) -> int:
    """Re-run ``verify_candidate`` over every one of ``row``'s stored
    candidates that has a non-empty, purely-numeric ``candidate_pmid`` AND a
    cached ``ArticleRecord``, updating ``verified``/``reject_reason`` in
    place. ``bibliographic_match`` is derived from the CANDIDATE's own
    ``method`` (never the row's stale terminal ``method``) -- the same gate
    ``_attempt_citation_matcher`` applies live, so a candidate that was
    actually produced by ECitMatch gets rule (3)'s corroboration regardless
    of which method the row's terminal outcome happened to record.

    A candidate whose PMID has no record in ``record_cache`` is left
    completely untouched (not reverified, not counted as changed) -- it
    simply keeps whatever ``verified``/``reject_reason`` it already carried.
    Returns the number of candidates skipped for that reason."""
    skipped_missing_record = 0
    for candidate in row.candidates:
        pmid = candidate.candidate_pmid
        if not pmid or not _NUMERIC_RE.match(pmid):
            continue  # nothing to re-verify: no candidate PMID at all, or a
            # mistagged non-numeric embedded id that was never EFetch-able
        record = record_cache.get(pmid)
        if record is None:
            skipped_missing_record += 1
            continue
        verified = verify_candidate(
            record, reference, bibliographic_match=(candidate.method == "citation_matcher")
        )
        candidate.verified = verified
        candidate.reject_reason = (
            "" if verified else "EFetch record did not match reference (DOI/year/author/title)"
        )
    return skipped_missing_record


def reverify_tier_pmids(
    settings: Settings,
    tier: str,
    session: Optional[requests.Session] = None,
    offline: bool = False,
) -> dict[str, int]:
    """Re-decide every row in one tier's ``pmid_resolution_cache.jsonl``
    against the current ``verify_candidate`` rules, without asking NCBI
    anything new.

    Step 1 (network, bounded, skippable via ``offline=True``): top up
    ``efetch_record_cache.jsonl`` via ``_prewarm_record_cache`` for any
    candidate PMID recorded on a cache row that isn't fetched yet. On the
    real corpus this is a handful of EFetch batches (~1,300 distinct PMIDs /
    7 calls), already incrementally persisted per-batch by
    ``_prewarm_record_cache`` itself -- a crash here loses at most the
    in-flight batch, the same guarantee ``resolve_tier_pmids`` gets.
    ``offline=True`` skips this step entirely, so the whole command can run
    with zero network calls, re-verifying against only what is already
    cached.

    Step 2 (pure computation, zero network calls, regardless of
    ``offline``): for every row that is not already ``status="resolved"``
    -- a resolved row is returned completely untouched, never re-touched at
    all. Skipping it is deliberately the SAFE direction (this command can
    only ever add resolutions, never withdraw one), but note that it is no
    longer justified by the rules being a strict superset of the older ones:
    issue #17's numeric guard means the current rules REJECT a pair the old
    ones accepted whenever the two titles' raw numeral sequences differ but
    their punctuation-stripped keys collide (``"1.0 mg"``/``"10 mg"`` --
    ``citation_match_key`` drops the period, so those keys are exactly
    equal). Re-verifying a resolved row is therefore no longer provably a
    no-op; it is skipped because a stale accept is preferable to this
    command silently un-resolving rows. Measured on the real corpus at the
    time of that change: 0 of the 3,216 resolved rows would flip. For every
    other row, look up the
    ``PackageReferenceEvidence`` it was resolved against by
    ``(pmcid, study_id, reference_index)`` (``_build_reference_lookup``). A
    row with no matching reference (the evidence file was
    regenerated/reindexed since the row was written) is left completely
    untouched too, just counted. Otherwise, re-verify each of its
    candidates in place (``_reverify_row_candidates``), recompute the row's
    outcome with ``_outcome_from_candidates``'s existing semantics --
    exactly one distinct newly-verified PMID -> resolved; more than one ->
    ambiguous, ``resolved_pmid`` stays ``None``; none -> stays unresolved --
    and, for a row that ends up unresolved, backfill ``unresolved_reason``
    via ``classify_unresolved``. This is what closes the "unclassified" gap
    for every pre-existing unresolved row, without a network refresh.

    Persistence: unlike ``--refresh-unresolved``, Step 2 above is pure
    computation with NO network call in it at all, so there is no long
    window in which a crash loses work -- writing the full, rewritten row
    set once via ``write_jsonl_atomic`` at the end is safe here in a way it
    would not be for a network-bound loop (contrast
    ``resolve_tier_pmids``'s own use of the same function only for
    ``--refresh-unresolved``, where the risk is accepted because the
    alternative -- an append-only file -- can't represent "replace this
    stale row" at all).

    Compaction (2026-08-27 incident): the cache file is compacted via
    ``compact_resolution_rows`` immediately after it's read, before any of
    the counting above -- so ``rows_read``/``rows_reverified`` here count
    *references*, not raw file lines, even against an input file a prior
    duplicate-appending run left doubled. ``stats["duplicate_rows_dropped"]``
    records how many raw lines that compaction removed. Because the final
    ``write_jsonl_atomic`` call below always writes the (now-compacted)
    ``new_rows``, this function is also a healing path for a duplicated
    file, independent of whatever else it changes.
    """
    paths = tier_paths(tier)
    evidence_dir = paths["task2_evidence"]
    cache_path = paths["pmid_resolution_cache"]
    record_cache_path = paths["efetch_record_cache"]

    evidence_paths = sorted(evidence_dir.glob("*.json")) if evidence_dir.exists() else []
    evidence_list = [
        Task2Evidence.model_validate_json(p.read_text(encoding="utf-8")) for p in evidence_paths
    ]
    reference_lookup = _build_reference_lookup(evidence_list)

    # Compact on read (2026-08-27 incident): a file left duplicated by a
    # normal-mode `resolve-task2-pmids` run predating end-of-run compaction
    # (or any other future writer that doesn't maintain the one-row-per-
    # reference invariant) would otherwise make `rows_read`/`rows_reverified`
    # count raw file lines instead of references, and double-process every
    # duplicated row. Compacting here also makes this command a healing path:
    # the atomic rewrite at the end of this function persists the compacted
    # set regardless of whether anything else changed.
    raw_rows = read_jsonl(cache_path, ReferenceResolution)
    resolution_rows = compact_resolution_rows(raw_rows)
    record_cache: dict[str, ArticleRecord] = {r.pmid: r for r in read_jsonl(record_cache_path, ArticleRecord)}

    stats: dict[str, int] = {
        "rows_read": 0,
        "rows_reverified": 0,
        "newly_resolved": 0,
        # One newly_resolved_<method> key per _METHOD_ORDER entry, seeded to
        # 0 up front -- same derivation as resolve_tier_pmids' `resolved_*`
        # seeding above (2026-08-27 review fix, issue #17 P2), applied here
        # too so `_METHOD_ORDER` stays the one place a new method has to be
        # added. Currently latent rather than actively wrong: nothing outside
        # this module reads a `newly_resolved_<method>` key today (the
        # `reverify-task2-pmids` CLI table prints only the aggregate
        # `newly_resolved` total, never a per-method breakdown), so a missing
        # key here has not silently dropped anything from any output yet --
        # but a hand-written list would repeat the exact bug the day
        # something (a future CLI column, a report) starts reading these
        # per-method keys, so it is fixed the same way now rather than left
        # for that day.
        **{f"newly_resolved_{method}": 0 for method in _METHOD_ORDER},
        "newly_ambiguous": 0,
        "still_unresolved": 0,
        "still_unresolved_registry_record": 0,
        "still_unresolved_non_journal_version": 0,
        "still_unresolved_preprint_version": 0,
        "still_unresolved_insufficient_metadata": 0,
        "still_unresolved_no_match_found": 0,
        "candidates_skipped_missing_record": 0,
        "rows_skipped_no_reference": 0,
        "record_cache_prewarmed": 0,
        "duplicate_rows_dropped": len(raw_rows) - len(resolution_rows),
    }

    if not offline:
        session = session or requests.Session()
        efetch_delay = settings.effective_api_delay
        stats["record_cache_prewarmed"] = _prewarm_record_cache(
            resolution_rows,
            record_cache,
            record_cache_path,
            settings.pubmed_email,
            settings.pubmed_api_key,
            efetch_delay,
            session,
        )

    new_rows: list[ReferenceResolution] = []
    for row in resolution_rows:
        stats["rows_read"] += 1

        if row.status == "resolved":
            new_rows.append(row)
            continue

        reference = reference_lookup.get((row.pmcid, row.study_id, row.reference_index))
        if reference is None:
            stats["rows_skipped_no_reference"] += 1
            new_rows.append(row)
            continue

        stats["rows_reverified"] += 1
        stats["candidates_skipped_missing_record"] += _reverify_row_candidates(row, reference, record_cache)

        resolved_pmid, ambiguous = _outcome_from_candidates(row.candidates)
        if ambiguous:
            row.status = "ambiguous"
            row.resolved_pmid = None
            row.method = ""
            row.unresolved_reason = ""
            stats["newly_ambiguous"] += 1
        elif resolved_pmid is not None:
            method = _method_for_verified_pmid(row.candidates, resolved_pmid)
            row.status = "resolved"
            row.resolved_pmid = resolved_pmid
            row.method = method
            row.unresolved_reason = ""
            stats["newly_resolved"] += 1
            stats[f"newly_resolved_{method}"] = stats.get(f"newly_resolved_{method}", 0) + 1
        else:
            row.status = "unresolved"
            row.resolved_pmid = None
            row.method = ""
            row.unresolved_reason = classify_unresolved(reference, row.study_id)
            stats["still_unresolved"] += 1
            stats[f"still_unresolved_{row.unresolved_reason}"] = (
                stats.get(f"still_unresolved_{row.unresolved_reason}", 0) + 1
            )

        new_rows.append(row)

    write_jsonl_atomic(cache_path, new_rows)
    return stats


def reverify_task2_pmids(
    settings: Settings,
    tier: str = "all",
    session: Optional[requests.Session] = None,
    offline: bool = False,
) -> dict[str, dict[str, int]]:
    return {
        t: reverify_tier_pmids(settings, t, session=session, offline=offline) for t in resolve_tiers(tier)
    }


# ---------------------------------------------------------------------------
# `refresh-record-cache`: re-fetch EVERY PMID already present in a tier's
# efetch_record_cache.jsonl -- not just the ones missing from it, unlike
# _prewarm_record_cache above. This is the general fix for the
# cache-staleness trap documented on ArticleRecord's `collective_authors`
# and (this PR) `volume`/`first_page` fields in schemas.py: those fields
# default to "" / [] so a pre-existing cache row still PARSES, but a field
# added to the PARSER after a row was first written is never backfilled
# into that row just by re-running verify_candidate offline
# (reverify-task2-pmids only ever re-decides from what is ALREADY cached --
# it never re-fetches). Run this command again any time a FUTURE
# ArticleRecord field needs backfilling into rows already sitting on disk;
# it is not a one-off tied to this PR's two new fields.
# ---------------------------------------------------------------------------
def _record_cache_refresh_sidecar_path(record_cache_path: Path) -> Path:
    """Sidecar path for an in-progress refresh, e.g.
    ``efetch_record_cache.refresh.jsonl`` next to
    ``efetch_record_cache.jsonl`` -- kept as its own function so the naming
    convention is defined in exactly one place."""
    return record_cache_path.with_name(f"{record_cache_path.stem}.refresh{record_cache_path.suffix}")


class RecordCacheRefreshError(RuntimeError):
    """Raised by :func:`refresh_tier_record_cache` for either of two batch
    failures: (1) a batch EFetch that fails even after
    ``data_io.pubmed_client._get_with_retry``'s own transport-level retries
    are exhausted, or (2) a batch that gets a normal HTTP 200 but comes back
    with ZERO records for a non-empty request -- the "200 with an unusable
    body" class of failure (see :func:`refresh_tier_record_cache`'s
    docstring). Both are treated identically: deliberately abort the WHOLE
    run rather than continuing past the failed batch or writing anything
    for it -- per CLAUDE.md, losing a good cached record to a network blip
    is worse than a slower resume, and per CLAUDE.md rule 5, a transient
    failure must never be persisted as though it were a negative/complete
    result. Every batch completed before this one is already durably
    persisted to the sidecar file, so re-running the command (after
    fixing/waiting out whatever failed) resumes from exactly this point --
    and the real cache file is never touched until every PMID has been
    accounted for (see the atomic finish below), so it is never at risk from
    this failure either."""


def refresh_tier_record_cache(
    settings: Settings,
    tier: str,
    session: Optional[requests.Session] = None,
) -> dict[str, int]:
    """Re-fetch every distinct PMID already present in one tier's
    ``efetch_record_cache.jsonl`` so a field added to ``ArticleRecord``
    after a row was first written actually reaches it -- see the module
    docstring above.

    Batches at ``EFETCH_BATCH_SIZE`` (200) -- ~4,324 unique PMIDs across
    both tiers today, ~22 EFetch calls total.

    Resumable: every completed PMID (freshly re-fetched OR carried forward,
    see below) is persisted to a sidecar file
    (``_record_cache_refresh_sidecar_path``) as its batch completes -- never
    accumulated only in memory and written once at the end (CLAUDE.md). A
    re-run reads that sidecar first and skips whatever PMIDs are already in
    it, so an interruption costs at most the in-flight batch, never the
    whole run's progress.

    A batch that fails even after ``efetch_by_pmids``'s own transport-level
    retry (``pubmed_client._get_with_retry``) raises
    :class:`RecordCacheRefreshError` and aborts the ENTIRE run immediately:
    nothing for that batch is written to the sidecar (a partial/negative
    record is never persisted), and the real ``efetch_record_cache.jsonl``
    is never touched until the very end -- so a network blip costs at most a
    slower resume, never a lost cached record.

    Two different shapes of "fewer records than requested" are handled
    DIFFERENTLY, deliberately:

    - A PARTIAL shortfall (some, but not all, of a non-empty chunk's PMIDs
      missing from the response -- e.g. one withdrawn PMID among 200) is a
      genuine, expected outcome: the OLD row already on disk for each
      missing pmid is carried forward into the sidecar unchanged rather
      than being dropped, so a record is never lost to a fetch that came
      back incomplete.
    - A batch that gets a normal HTTP 200 but returns ZERO records for a
      non-empty chunk is NOT treated as "every one of these PMIDs happened
      to be withdrawn" -- that is the same "HTTP 200 with an unusable body"
      class of failure CLAUDE.md warns about, e.g. a parse failure that
      silently yields zero records for the whole batch (see
      ``pubmed_client.parse_pubmed_xml``'s ``ET.ParseError`` handling).
      Carrying every PMID in such a batch forward would mark them all
      "done" in the sidecar -- a transient failure would then be
      indistinguishable from a real answer, so a resumed run would never
      retry them and the command would still report success. This case
      instead raises :class:`RecordCacheRefreshError` and aborts, exactly
      like a transport-level failure.

    Once every PMID from the original cache is accounted for (fetched fresh
    or carried forward), the sidecar's contents replace the real cache file
    -- deduplicated to one row per PMID, later rows winning on a collision
    (the same "last one wins" convention ``_build_cache_index`` uses) --
    atomically via ``write_jsonl_atomic``, and the sidecar is then deleted.
    This atomic-replace-at-the-end is safe specifically because every byte
    already written to the sidecar has already survived its own batch
    completing without error; there is no window where the real cache file
    could be left half-updated.

    Returns per-tier stats: ``rows_read`` (JSONL lines in the cache before
    this run), ``unique_pmids`` (distinct PMIDs among them -- what this run
    actually re-fetches), ``records_refetched`` (freshly returned by a live
    EFetch call), and ``records_carried_forward`` (missing from a batch's
    response, reused from the old row instead)."""
    paths = tier_paths(tier)
    record_cache_path = paths["efetch_record_cache"]
    sidecar_path = _record_cache_refresh_sidecar_path(record_cache_path)

    existing_rows = read_jsonl(record_cache_path, ArticleRecord)
    existing_by_pmid: dict[str, ArticleRecord] = {}
    for row in existing_rows:
        existing_by_pmid[row.pmid] = row
    unique_pmids = list(existing_by_pmid)

    done: dict[str, ArticleRecord] = {}
    for row in read_jsonl(sidecar_path, ArticleRecord):
        done[row.pmid] = row

    stats: dict[str, int] = {
        "rows_read": len(existing_rows),
        "unique_pmids": len(unique_pmids),
        "records_refetched": 0,
        "records_carried_forward": 0,
    }

    remaining = [pmid for pmid in unique_pmids if pmid not in done]
    if remaining:
        sess = session or requests.Session()
        efetch_delay = settings.effective_api_delay
        for start in range(0, len(remaining), EFETCH_BATCH_SIZE):
            chunk = remaining[start : start + EFETCH_BATCH_SIZE]
            try:
                fetched = efetch_by_pmids(
                    chunk,
                    email=settings.pubmed_email,
                    api_key=settings.pubmed_api_key,
                    api_delay=efetch_delay,
                    session=sess,
                )
            except Exception as exc:
                raise RecordCacheRefreshError(
                    f"refresh-record-cache ({tier}): batch EFetch failed for {len(chunk)} "
                    f"PMIDs (first={chunk[0]!r}) after transport-level retries; sidecar left "
                    f"intact at {sidecar_path} for resume: {exc}"
                ) from exc
            if not fetched:
                # HTTP succeeded but a non-empty chunk came back with ZERO
                # records -- the "200 with an unusable body" failure class
                # (see the docstring above), not a genuine "every PMID in
                # this batch happened to be withdrawn" shortfall. Treat
                # exactly like a transport failure: abort rather than carry
                # every PMID forward, which would durably mark a transient
                # miss as "done" and defeat resumability (CLAUDE.md rule 5).
                raise RecordCacheRefreshError(
                    f"refresh-record-cache ({tier}): batch EFetch for {len(chunk)} PMIDs "
                    f"(first={chunk[0]!r}) returned HTTP 200 but ZERO records -- treating as "
                    f"an unusable response body, not a genuine shortfall; sidecar left intact "
                    f"at {sidecar_path} for resume"
                )
            fetched_by_pmid = {record.pmid: record for record in fetched}
            for pmid in chunk:
                record = fetched_by_pmid.get(pmid)
                if record is None:
                    # Missing from this batch's (non-empty) response -- a
                    # genuine partial shortfall (withdrawn PMID, etc.), not
                    # the all-zero case above -- carry the OLD row forward
                    # rather than dropping it.
                    record = existing_by_pmid[pmid]
                    stats["records_carried_forward"] += 1
                else:
                    stats["records_refetched"] += 1
                done[pmid] = record
                append_jsonl(sidecar_path, record)
            logger.info(
                "refresh-record-cache (%s): %d/%d PMIDs accounted for",
                tier,
                min(start + len(chunk), len(remaining)),
                len(remaining),
            )

    # Atomic finish: every PMID is now accounted for in `done` (freshly
    # fetched, carried forward, or already present from a prior run's
    # sidecar) -- replace the real cache in one atomic write, then drop the
    # sidecar.
    write_jsonl_atomic(record_cache_path, [done[pmid] for pmid in unique_pmids])
    if sidecar_path.exists():
        sidecar_path.unlink()

    return stats


def refresh_record_cache(
    settings: Settings,
    tier: str = "all",
    session: Optional[requests.Session] = None,
) -> dict[str, dict[str, int]]:
    return {t: refresh_tier_record_cache(settings, t, session=session) for t in resolve_tiers(tier)}
