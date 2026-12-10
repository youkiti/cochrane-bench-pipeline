"""NCBI E-utilities client for PubMed.

Adapted from the upstream ``normative-discourse`` project and trimmed to what
Cochrane-bench needs. Task 2 uses ``efetch_by_pmids`` to resolve the
included/excluded study PMIDs into bibliographic metadata.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from typing import Optional

import requests

from cochrane_bench.schemas import ArticleRecord, CitationMatcherQuery, CitationMatcherResult
from cochrane_bench.text_utils import first_page as normalize_first_page
from cochrane_bench.text_utils import normalize_whitespace

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
ECITMATCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/ecitmatch.cgi"
EFETCH_BATCH_SIZE = 200

# NCBI's Citation Matcher (the service ECitMatch is a programmatic front-end
# for) is documented at <=3 requests/second with no concurrency -- stricter
# than this repo's general Settings.effective_api_delay, which drops to
# 0.1s (10/sec) once an API key is configured. Callers hitting
# citation-matcher/ESearch-family lookups for Task 2 resolution (DOI search,
# ECitMatch, title+year search) must floor their delay at this value
# regardless of whether an API key is set -- see tasks/resolve_task2_pmids.py.
CITATION_MATCHER_MIN_DELAY = 1.0 / 3.0

_USER_AGENT = "cochrane-bench/0.1 (https://github.com/youkiti/cochrane-bench)"

# Transient-failure retry. Every E-utilities call in this module goes through
# _get_with_retry rather than sess.get directly: a single hiccup from NCBI must
# not kill a caller that is walking thousands of references (see
# tasks/resolve_task2_pmids.py, which makes one to four calls per reference for
# a whole tier in one process).
#
# Deliberately a plain request-level loop, NOT urllib3's Retry mounted on an
# HTTPAdapter. Two reasons: (a) the failure actually observed in a live NC-tier
# run was `ChunkedEncodingError: Response ended prematurely`, raised while
# requests reads the body *after* urllib3's urlopen has already returned
# successfully -- outside anything a mounted Retry can see; and (b) this module
# takes an injectable `session` that the offline tests fill with hand-written
# fakes having no .mount(), so adapter-level configuration would not survive
# the house testing style.
RETRY_MAX_ATTEMPTS = 5
RETRY_BACKOFF_BASE = 1.0
# 429 = rate limited, 5xx = NCBI-side transient.
#
# 400 is here despite normally meaning "your request is malformed", because
# E-utilities demonstrably returns it *transiently* under load: a live NC-tier
# run died on `400 Bad Request` for a plain single-PMID EFetch
# (`id=23823946`), and the identical request replayed three times immediately
# afterwards returned 200 every time. Retrying a genuinely malformed request
# costs at most four extra calls before the same error surfaces anyway, so the
# asymmetry favours retrying.
RETRY_STATUS_CODES = frozenset({400, 429, 500, 502, 503, 504})


def _get_with_retry(
    sess,
    url: str,
    *,
    params: dict,
    timeout: int = 60,
    max_attempts: int = RETRY_MAX_ATTEMPTS,
    backoff_base: float = RETRY_BACKOFF_BASE,
):
    """``sess.get`` with exponential backoff on transient network/HTTP errors.

    Retries on any ``requests.RequestException`` (connection reset, read
    timeout, premature/chunked-encoding EOF) and on the retryable status codes
    above. A non-``RequestException`` -- e.g. a test fake's ``AssertionError``
    -- is never caught, so "this path must not hit the network" tests keep
    failing loudly instead of being retried into a timeout.

    ``status_code`` is read defensively because injected fake responses in the
    offline suite carry only ``.text``/``.json()``/``.raise_for_status()``.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            resp = sess.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_exc = exc
        else:
            if getattr(resp, "status_code", None) not in RETRY_STATUS_CODES:
                return resp
            last_exc = None
        if attempt < max_attempts - 1:
            time.sleep(backoff_base * (2**attempt))
    if last_exc is not None:
        raise last_exc
    return resp


class EutilsPayloadError(RuntimeError):
    """E-utilities answered HTTP 200 with a body we cannot use.

    Distinct from ``requests.HTTPError`` (a transport/status failure) because
    the request *succeeded* -- NCBI just returned an error document, e.g.
    ``{"esearchresult": {"ERROR": "API rate limit exceeded"}}`` in place of the
    usual count/webenv fields. Observed live during a full-tier Task 2
    resolution run, where it surfaced as a bare ``KeyError: 'count'``.
    """


def _esearch_history_handle(
    sess,
    base: dict,
    *,
    db: str,
    term: str,
    max_attempts: int = RETRY_MAX_ATTEMPTS,
    backoff_base: float = RETRY_BACKOFF_BASE,
) -> tuple[int, str, str]:
    """Run the count/history-handle ESearch and return ``(count, webenv,
    query_key)``, retrying an unusable 200 body before giving up.

    Split out of :func:`esearch` so the retry covers the *parse*, not just the
    HTTP call: NCBI's error document arrives with a 200 status, so
    :func:`_get_with_retry` sees a perfectly good response and returns it.
    """
    last_body = ""
    for attempt in range(max_attempts):
        resp = _get_with_retry(
            sess,
            ESEARCH_URL,
            params={
                **base,
                "db": db,
                "term": term,
                "retmax": 0,
                "retmode": "json",
                "usehistory": "y",
            },
        )
        resp.raise_for_status()
        result = resp.json().get("esearchresult", {})
        if "count" in result and "webenv" in result and "querykey" in result:
            return int(result["count"]), result["webenv"], result["querykey"]
        last_body = str(result)[:300]
        if attempt < max_attempts - 1:
            time.sleep(backoff_base * (2**attempt))
    raise EutilsPayloadError(
        f"ESearch returned no usable count/webenv after {max_attempts} attempts "
        f"(term={term!r}); last body: {last_body}"
    )


def build_journal_query(journal: str, date_start: str, date_end: str) -> str:
    """Build a journal+date ESearch term. Retained from upstream; optional for
    Cochrane (the corpus is CDSR-fixed) but handy for ad-hoc PubMed queries."""
    return f'"{journal}"[Journal] AND {date_start}:{date_end}[pdat]'


def _eutils_params(email: str, api_key: Optional[str]) -> dict:
    params = {"tool": "cochrane-bench", "email": email}
    if api_key:
        params["api_key"] = api_key
    return params


def esearch(
    term: str,
    email: str,
    db: str = "pubmed",
    api_key: Optional[str] = None,
    api_delay: float = 0.34,
    retmax: int = 200,
    session: Optional[requests.Session] = None,
) -> list[str]:
    """Run an ESearch and return all matching UIDs, paging via the history
    server.

    Raises :class:`EutilsPayloadError` if E-utilities keeps answering HTTP 200
    with a body that carries no usable ``count``/``webenv`` -- see
    :func:`_esearch_history_handle`. It deliberately does NOT degrade to
    "return no hits": a caller that persists results (Task 2 PMID resolution)
    would cache that as a durable "unresolved" and skip the reference on every
    later run, turning one transient NCBI blip into a permanent wrong answer.

    A thin wrapper around :func:`esearch_bounded` with ``max_ids=None`` (no
    bound) -- the paging loop itself lives there so this function's own
    behaviour/signature stay exactly what existing callers already depend
    on, without duplicating that loop."""
    _count, ids = esearch_bounded(
        term, email, db=db, api_key=api_key, api_delay=api_delay, retmax=retmax, session=session, max_ids=None
    )
    return ids


def esearch_bounded(
    term: str,
    email: str,
    db: str = "pubmed",
    api_key: Optional[str] = None,
    api_delay: float = 0.34,
    retmax: int = 200,
    session: Optional[requests.Session] = None,
    max_ids: Optional[int] = None,
) -> tuple[int, list[str]]:
    """Like :func:`esearch`, but returns ``(total_count, ids)`` and decides
    from the COUNT *before* paging: when ``max_ids`` is given and the true
    hit count exceeds it, returns ``(count, [])`` without making a single
    page request.

    This matters for a caller that only wants to know "is this query narrow
    enough to be worth verifying" (e.g. ``tasks/resolve_task2_pmids.py``'s
    ``_attempt_title_words``): the old pattern of calling plain
    :func:`esearch` and checking ``len(ids) > cutoff`` *after* the fact still
    pages through and downloads every one of the (possibly thousands of)
    matching UIDs first, purely to discard them. Deciding from ``count``
    (returned by the same history-handle lookup that starts either function)
    skips that page-then-discard work entirely.

    ``max_ids=None`` means no bound -- pages through everything, identical to
    :func:`esearch`'s own behaviour (which is in fact implemented as a call
    to this function with ``max_ids=None``).

    Raises :class:`EutilsPayloadError` under the same condition
    :func:`esearch` does -- see :func:`_esearch_history_handle` -- since both
    functions share that same count/history-handle lookup; the ``max_ids``
    bound is applied only AFTER a usable count is obtained, never as a
    substitute for it. A transient NCBI blip must never look like "zero
    hits", whether or not the caller ends up bounding the result.
    """
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", _USER_AGENT)
    base = _eutils_params(email, api_key)
    count, webenv, query_key = _esearch_history_handle(sess, base, db=db, term=term)

    if max_ids is not None and count > max_ids:
        return count, []

    ids: list[str] = []
    for retstart in range(0, count, retmax):
        time.sleep(api_delay)
        page = _get_with_retry(
            sess,
            ESEARCH_URL,
            params={
                **base,
                "db": db,
                "retmode": "json",
                "WebEnv": webenv,
                "query_key": query_key,
                "retstart": retstart,
                "retmax": retmax,
            },
        )
        page.raise_for_status()
        ids.extend(page.json()["esearchresult"]["idlist"])
    return count, ids


def search_by_doi(
    doi: str,
    email: str,
    api_key: Optional[str] = None,
    api_delay: float = 0.34,
    session: Optional[requests.Session] = None,
) -> list[str]:
    """ESearch for a DOI via PubMed's Article Identifier field (``[AID]`` --
    DOIs are indexed there). Thin wrapper: reuses :func:`esearch`'s
    paging/history-server logic as-is rather than reimplementing it."""
    return esearch(
        f'"{doi}"[AID]', email=email, db="pubmed", api_key=api_key, api_delay=api_delay, session=session
    )


def _text(elem: Optional[ET.Element]) -> str:
    if elem is None:
        return ""
    return normalize_whitespace("".join(elem.itertext()))


def parse_pubmed_xml(xml_text: str) -> list[ArticleRecord]:
    """Parse an EFetch PubMed XML batch into ArticleRecords."""
    records: list[ArticleRecord] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return records

    for art in root.findall(".//PubmedArticle"):
        medline = art.find(".//MedlineCitation")
        if medline is None:
            continue
        pmid = _text(medline.find("PMID"))
        if not pmid:
            continue
        article = medline.find("Article")
        title = _text(article.find("ArticleTitle")) if article is not None else ""

        abstract_parts = []
        if article is not None:
            for ab in article.findall(".//Abstract/AbstractText"):
                label = ab.get("Label")
                seg = _text(ab)
                abstract_parts.append(f"{label}: {seg}" if label else seg)
        abstract = normalize_whitespace(" ".join(abstract_parts))

        journal = ""
        pub_year: Optional[int] = None
        volume = ""
        article_first_page = ""
        if article is not None:
            journal = _text(article.find(".//Journal/Title"))
            year_txt = _text(article.find(".//Journal/JournalIssue/PubDate/Year"))
            if year_txt.isdigit():
                pub_year = int(year_txt)
            volume = _text(article.find(".//Journal/JournalIssue/Volume"))
            # Prefer the structured <StartPage> when present (a single page
            # number, no range to split); fall back to <MedlinePgn> (which
            # may be a "start-end" range, e.g. "151-159") otherwise. Either
            # way, run the result through the SAME normalize_first_page()
            # (text_utils.first_page) that verify_candidate applies to the
            # Cochrane reference's own pages -- see that function's
            # docstring for why identical normalization on both sides is the
            # whole point.
            start_page_elem = article.find(".//Pagination/StartPage")
            pages_raw = (
                _text(start_page_elem)
                if start_page_elem is not None
                else _text(article.find(".//Pagination/MedlinePgn"))
            )
            if not pages_raw:
                # No <StartPage>/<MedlinePgn> at all -- some journals (e.g.
                # ASM titles) don't paginate in print and PubMed carries no
                # <Pagination> element whatsoever, only an <ELocationID
                # EIdType="pii"> e-locator (e.g. "e00614-19" for PMID
                # 31270183). Fall back to that AND ONLY that -- never
                # EIdType="doi": a DOI run through normalize_first_page would
                # masquerade as a page number and could false-match
                # verify_candidate's bibliographic-identity path (e) against
                # an unrelated reference. Records that already have a
                # MedlinePgn/StartPage never reach this branch, so their
                # behaviour is unchanged.
                for eloc in article.findall(".//ELocationID"):
                    if (eloc.get("EIdType") or "").lower() == "pii":
                        pages_raw = _text(eloc)
                        break
            article_first_page = normalize_first_page(pages_raw)

        authors = []
        collective_authors = []
        if article is not None:
            for author in article.findall(".//AuthorList/Author"):
                last = _text(author.find("LastName"))
                initials = _text(author.find("Initials"))
                name = normalize_whitespace(f"{last} {initials}")
                if name:
                    authors.append(name)
                    continue
                # A PubMed <Author> element is either a personal name
                # (LastName/Initials, handled above) or a study-group
                # <CollectiveName> -- never both. Only checked when the
                # personal-name fields were empty, so a normal author is
                # never double-counted here.
                collective = _text(author.find("CollectiveName"))
                if collective:
                    collective_authors.append(collective)

        doi = None
        for aid in art.findall(".//ArticleIdList/ArticleId"):
            if (aid.get("IdType") or "").lower() == "doi":
                doi = _text(aid)
                break

        records.append(
            ArticleRecord(
                pmid=pmid,
                title=title,
                abstract=abstract,
                journal=journal,
                pub_year=pub_year,
                authors=authors,
                doi=doi,
                collective_authors=collective_authors,
                volume=volume,
                first_page=article_first_page,
            )
        )
    return records


def efetch_by_pmids(
    pmids: list[str],
    email: str,
    api_key: Optional[str] = None,
    api_delay: float = 0.34,
    batch_size: int = EFETCH_BATCH_SIZE,
    session: Optional[requests.Session] = None,
) -> list[ArticleRecord]:
    """Fetch PubMed metadata for a list of PMIDs, batching EFetch requests."""
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", _USER_AGENT)
    base = _eutils_params(email, api_key)

    out: list[ArticleRecord] = []
    unique = [p for p in dict.fromkeys(pmids) if p]
    for start in range(0, len(unique), batch_size):
        chunk = unique[start : start + batch_size]
        time.sleep(api_delay)
        resp = _get_with_retry(
            sess,
            EFETCH_URL,
            params={
                **base,
                "db": "pubmed",
                "id": ",".join(chunk),
                "rettype": "xml",
                "retmode": "xml",
            },
            timeout=120,
        )
        resp.raise_for_status()
        out.extend(parse_pubmed_xml(resp.text))
    return out


# ---------------------------------------------------------------------------
# ECitMatch (NCBI's Citation Matcher, programmatic front-end)
#
# Contract confirmed LIVE against
# https://eutils.ncbi.nlm.nih.gov/entrez/eutils/ecitmatch.cgi on 2026-07-23
# (three requests: a matched citation, a not-found citation batched into the
# SAME request via NCBI's documented multi-citation bdata format, and a
# separate ambiguous one) -- not just from documentation, which describes the
# request format precisely but says little about the response shape. See the
# PR2 report for the exact fixtures/transcript. Two things the docs alone
# would not have told us:
#
#   1. Despite requesting retmode=xml (as NCBI's own examples do), the live
#      response is PLAIN TEXT, pipe-delimited -- not XML. This module parses
#      it as such; the `retmode=xml` param is still sent because NCBI's
#      examples send it, but nothing here assumes XML.
#   2. A response line's echoed input fields (journal/year/volume/page/
#      author) are not always faithful copies of what was submitted -- e.g.
#      a deliberately-wrong author field submitted alongside a correct
#      journal/year/volume/page still matched, with the author field coming
#      back blank rather than echoing the (wrong) submitted value. Do not
#      parse/trust the echoed fields for anything; only `your_key` (to
#      correlate a response line back to its request row) and the trailing
#      result field are used here.
#
# Confirmed request/response format:
#   Request:  bdata=<journal>|<year>|<volume>|<first_page>|<author_surname>|<your_key>|
#             (multiple citations joined by a literal "\r", i.e. NCBI's
#             documented "%0D" once URL-encoded; requests/urlencode handles
#             that automatically, same as every other call in this module)
#   Response: one line per input citation, in input order:
#             <echoed fields...>|<your_key>|<result>
#             where <result> is one of:
#               - a bare digit string -- the matched PMID
#               - "NOT_FOUND;<REASON>[;<REASON>...]" -- no match
#               - "AMBIGUOUS (N citations)" -- too many candidate matches
#
# CONFIDENCE: high for the request format (matches NCBI's own documented
# examples) and for the found/not_found/ambiguous response shapes (each
# reproduced live). Lower for exhaustive coverage of every possible
# NOT_FOUND reason code or of any other result-field shape NCBI might
# return under conditions this session didn't exercise (e.g. malformed
# input, rate-limit responses) -- `_parse_ecitmatch_response` treats
# anything that is neither a bare PMID nor "AMBIGUOUS..." as "not_found"
# rather than raising, so an unanticipated result string is never
# mistaken for a match, but the run should still log/alert on the raw text
# for anything this session didn't specifically confirm.
# ---------------------------------------------------------------------------
_ECITMATCH_AMBIGUOUS_RE = re.compile(r"^AMBIGUOUS\b", re.IGNORECASE)


def _ecitmatch_field(value: object) -> str:
    """Coerce/clean one bdata field. NCBI's docs say literal spaces in the
    raw bdata string must become '+' -- but that is exactly what
    `requests`'s standard application/x-www-form-urlencoded encoding of a
    real space character already produces (`urllib.parse.urlencode`
    defaults to ``quote_via=quote_plus``, which turns a raw space into
    '+'). Pre-replacing spaces with a literal '+' ourselves would instead
    get percent-escaped to '%2B' by that same encoder and arrive at NCBI as
    a literal plus sign. So: pass the value through mostly as-is and let
    `requests` do the encoding -- exactly like every other call in this
    module (e.g. `esearch`'s `term`, which routinely contains spaces)."""
    if value is None:
        return ""
    return str(value).strip()


def _build_ecitmatch_bdata(queries: list[CitationMatcherQuery]) -> str:
    """Build the ``bdata`` request parameter for one or more citations.

    Isolated from both response parsing and the network call itself so
    that if a live run later reveals the real format differs slightly from
    what was confirmed here, fixing it is a one-function change."""
    rows = []
    for q in queries:
        fields = [
            _ecitmatch_field(q.journal),
            _ecitmatch_field(q.year) if q.year else "",
            _ecitmatch_field(q.volume),
            _ecitmatch_field(q.first_page),
            _ecitmatch_field(q.author_surname),
            _ecitmatch_field(q.your_key),
        ]
        rows.append("|".join(fields) + "|")
    return "\r".join(rows)


def _parse_ecitmatch_response(text: str) -> dict[str, CitationMatcherResult]:
    """Parse an ECitMatch response body into ``{your_key: CitationMatcherResult}``.

    Isolated from request-building and the network call itself -- see
    `_build_ecitmatch_bdata` and the module docstring above for the
    confirmed line format. A ``your_key`` with no corresponding response
    line simply will not be present in the returned dict; callers should
    treat a missing key the same as ``not_found`` rather than assuming a
    request failure (a genuine HTTP failure instead raises via
    ``raise_for_status()`` in `citation_matcher_lookup`)."""
    results: dict[str, CitationMatcherResult] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split("|")
        if len(fields) < 7:
            continue  # not a citation-matcher row in the confirmed shape -- skip, don't guess
        your_key = fields[5].strip()
        # Rejoin from index 6 on with "|" in case the trailing result text
        # itself ever contained a literal pipe (not observed, but cheap to
        # guard against silently truncating it).
        result_text = "|".join(fields[6:]).strip()
        if result_text.isdigit():
            results[your_key] = CitationMatcherResult(
                your_key=your_key, status="found", pmid=result_text, raw_result=result_text
            )
        elif _ECITMATCH_AMBIGUOUS_RE.match(result_text):
            results[your_key] = CitationMatcherResult(
                your_key=your_key, status="ambiguous", raw_result=result_text
            )
        else:
            # Confirmed live shape is "NOT_FOUND;<REASON>[;...]"; anything
            # else unrecognized is conservatively treated the same way
            # (never guessed as a match) -- see module docstring CONFIDENCE note.
            results[your_key] = CitationMatcherResult(
                your_key=your_key, status="not_found", raw_result=result_text
            )
    return results


def citation_matcher_lookup(
    queries: list[CitationMatcherQuery],
    email: str,
    api_key: Optional[str] = None,
    api_delay: float = CITATION_MATCHER_MIN_DELAY,
    session: Optional[requests.Session] = None,
) -> dict[str, CitationMatcherResult]:
    """Call NCBI's ECitMatch endpoint for one or more citations in a single
    request (NCBI's documented multi-citation batching -- confirmed live,
    see `_build_ecitmatch_bdata`). Returns a dict keyed by each query's
    `your_key`.

    Sleeps `api_delay` before making its one request, same convention as
    `esearch`/`efetch_by_pmids`; callers looping this function for many
    citations (this PR calls it once per reference -- see
    `tasks/resolve_task2_pmids.py` for why true cross-reference batching is
    left as a follow-up) must pass `api_delay=CITATION_MATCHER_MIN_DELAY`
    (or higher) to stay under NCBI's documented <=3 req/s Citation Matcher
    limit, which is stricter than `Settings.effective_api_delay` once an API
    key is configured."""
    if not queries:
        return {}
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", _USER_AGENT)
    base = _eutils_params(email, api_key)
    time.sleep(api_delay)
    resp = _get_with_retry(
        sess,
        ECITMATCH_URL,
        params={
            **base,
            "db": "pubmed",
            "retmode": "xml",  # NCBI's documented param; live response is plain text anyway -- see module docstring
            "bdata": _build_ecitmatch_bdata(queries),
        },
    )
    resp.raise_for_status()
    return _parse_ecitmatch_response(resp.text)
