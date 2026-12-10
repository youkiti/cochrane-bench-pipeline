"""Tests for the NCBI E-utilities client additions (PR2 of issue #3):
``search_by_doi`` and the ECitMatch (Citation Matcher) plumbing.

Same fake-``requests.Session`` convention as ``tests/test_pmc_cloud_client.py``
(no mocking library). The ECitMatch response fixtures below are LITERAL text
captured from live requests against
``https://eutils.ncbi.nlm.nih.gov/entrez/eutils/ecitmatch.cgi`` on
2026-07-23 (one request combining a matched + a not-found citation via
NCBI's documented multi-citation ``bdata`` batching, and a second request
for an ambiguous citation) -- see ``data_io/pubmed_client.py``'s ECitMatch
section docstring and this PR's report for the full confirmation notes.
Despite requesting ``retmode=xml``, the live endpoint returns plain
pipe-delimited text, not XML -- these fixtures intentionally reproduce that.
"""

from __future__ import annotations

from cochrane_bench.data_io.pubmed_client import (
    ECITMATCH_URL,
    ESEARCH_URL,
    _build_ecitmatch_bdata,
    _parse_ecitmatch_response,
    citation_matcher_lookup,
    esearch_bounded,
    parse_pubmed_xml,
    search_by_doi,
)
from cochrane_bench.schemas import ArticleRecord, CitationMatcherQuery

# ---------------------------------------------------------------------------
# Fake requests.Session plumbing (mirrors tests/test_pmc_cloud_client.py)
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, text: str = ""):
        self.text = text

    def raise_for_status(self) -> None:
        return None


class FakeEutilsSession:
    """Routes ``.get(url, params=..., timeout=...)`` to canned responses by
    URL. ``esearch_json`` is returned verbatim for any ESEARCH_URL call;
    ``ecitmatch_text`` is returned verbatim for any ECITMATCH_URL call."""

    def __init__(self, esearch_pages: list[dict] | None = None, ecitmatch_text: str = ""):
        self.headers: dict = {}
        self.esearch_pages = esearch_pages or []
        self.ecitmatch_text = ecitmatch_text
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, timeout=None):
        params = params or {}
        self.calls.append((url, params))
        if url == ESEARCH_URL:
            page = self.esearch_pages.pop(0)
            return _JsonResponse(page)
        if url == ECITMATCH_URL:
            return FakeResponse(text=self.ecitmatch_text)
        raise AssertionError(f"unexpected URL {url}")


class _JsonResponse:
    def __init__(self, data: dict):
        self._data = data

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._data


class BoomSession:
    """A session whose ``.get`` always raises -- proves a code path never
    touches the network."""

    def __init__(self):
        self.headers: dict = {}

    def get(self, *args, **kwargs):
        raise AssertionError("network should not be hit here")


# ---------------------------------------------------------------------------
# search_by_doi
# ---------------------------------------------------------------------------


def test_search_by_doi_reuses_esearch_with_aid_field():
    session = FakeEutilsSession(
        esearch_pages=[
            {"esearchresult": {"count": "1", "webenv": "WE1", "querykey": "1"}},
            {"esearchresult": {"idlist": ["12345"]}},
        ]
    )
    ids = search_by_doi("10.1016/j.example.2020.01.001", email="a@b.com", session=session, api_delay=0)
    assert ids == ["12345"]
    # First call is the count/webenv lookup -- assert the term was built via
    # PubMed's Article Identifier field, quoted, exactly as esearch() expects.
    first_call_params = session.calls[0][1]
    assert first_call_params["term"] == '"10.1016/j.example.2020.01.001"[AID]'
    assert first_call_params["db"] == "pubmed"


def test_search_by_doi_no_hits_returns_empty_list():
    session = FakeEutilsSession(
        esearch_pages=[{"esearchresult": {"count": "0", "webenv": "WE1", "querykey": "1"}}]
    )
    ids = search_by_doi("10.1000/nonexistent", email="a@b.com", session=session, api_delay=0)
    assert ids == []


# ---------------------------------------------------------------------------
# esearch_bounded -- decides from the COUNT before paging (issue #17 chunk B,
# item 3a). FakeEutilsSession.esearch_pages.pop(0) raises IndexError (test
# failure) if a page is requested that was never scripted -- that is how
# "makes zero page requests" is proven precisely, not just "no exception".
# ---------------------------------------------------------------------------


def test_esearch_bounded_returns_true_count_without_paging_when_over_limit():
    # Only ONE scripted response (the count/webenv lookup) -- if the bounded
    # search paged anyway, the second .pop(0) would raise IndexError.
    session = FakeEutilsSession(
        esearch_pages=[{"esearchresult": {"count": "5000", "webenv": "WE1", "querykey": "1"}}]
    )
    count, ids = esearch_bounded("cancer[Title]", email="a@b.com", session=session, api_delay=0, max_ids=50)
    assert count == 5000
    assert ids == []
    assert len(session.calls) == 1


def test_esearch_bounded_pages_normally_when_within_limit():
    session = FakeEutilsSession(
        esearch_pages=[
            {"esearchresult": {"count": "2", "webenv": "WE1", "querykey": "1"}},
            {"esearchresult": {"idlist": ["1", "2"]}},
        ]
    )
    count, ids = esearch_bounded("cancer[Title]", email="a@b.com", session=session, api_delay=0, max_ids=50)
    assert count == 2
    assert ids == ["1", "2"]


def test_esearch_bounded_unbounded_when_max_ids_none():
    session = FakeEutilsSession(
        esearch_pages=[
            {"esearchresult": {"count": "1", "webenv": "WE1", "querykey": "1"}},
            {"esearchresult": {"idlist": ["9"]}},
        ]
    )
    count, ids = esearch_bounded("cancer[Title]", email="a@b.com", session=session, api_delay=0, max_ids=None)
    assert count == 1
    assert ids == ["9"]


# ---------------------------------------------------------------------------
# _build_ecitmatch_bdata -- request-building isolated from the network call
# ---------------------------------------------------------------------------


def test_build_ecitmatch_bdata_single_citation():
    bdata = _build_ecitmatch_bdata(
        [
            CitationMatcherQuery(
                your_key="Art1",
                journal="proc natl acad sci u s a",
                year=1991,
                volume="88",
                first_page="3248",
                author_surname="mann bj",
            )
        ]
    )
    assert bdata == "proc natl acad sci u s a|1991|88|3248|mann bj|Art1|"


def test_build_ecitmatch_bdata_multiple_citations_joined_by_carriage_return():
    bdata = _build_ecitmatch_bdata(
        [
            CitationMatcherQuery(
                your_key="Art1",
                journal="proc natl acad sci u s a",
                year=1991,
                volume="88",
                first_page="3248",
                author_surname="mann bj",
            ),
            CitationMatcherQuery(
                your_key="Art2",
                journal="science",
                year=1987,
                volume="235",
                first_page="182",
                author_surname="palmenberg ac",
            ),
        ]
    )
    assert bdata == (
        "proc natl acad sci u s a|1991|88|3248|mann bj|Art1|"
        "\r"
        "science|1987|235|182|palmenberg ac|Art2|"
    )


def test_build_ecitmatch_bdata_missing_fields_leave_empty_slots():
    bdata = _build_ecitmatch_bdata([CitationMatcherQuery(your_key="Q1", journal="lancet", year=2020)])
    assert bdata == "lancet|2020||||Q1|"


# ---------------------------------------------------------------------------
# _parse_ecitmatch_response -- response parsing isolated from the network
# call, tested against literal live-captured fixtures.
# ---------------------------------------------------------------------------

# Captured live 2026-07-23: one request batching a matched + a not-found
# citation via NCBI's multi-citation bdata format.
_LIVE_MATCH_AND_NOT_FOUND_RESPONSE = (
    "proc natl acad sci u s a|1991|88|3248|mann bj|Art1|2014248\n"
    "nonexistentjournalxyz|1991|88|99999||Art2|NOT_FOUND;INVALID_JOURNAL\n"
)

# Captured live 2026-07-23: a citation that matched despite a submitted
# author field not matching the real author (the response echoes the author
# field back blank, not the submitted value) -- proof that this module must
# never trust echoed fields, only your_key + the trailing result.
_LIVE_MATCH_WITH_BLANK_ECHOED_AUTHOR = "science|1987|235|182||ArtAmbig|3026048"

# Captured live 2026-07-23: an intentionally underspecified citation
# (journal + year only) that NCBI's matcher reports as ambiguous.
_LIVE_AMBIGUOUS_RESPONSE = "lancet|2020||||ArtAmbig2|AMBIGUOUS (1599 citations)"


def test_parse_ecitmatch_response_matched_pmid():
    results = _parse_ecitmatch_response(_LIVE_MATCH_AND_NOT_FOUND_RESPONSE)
    assert results["Art1"].status == "found"
    assert results["Art1"].pmid == "2014248"
    assert results["Art1"].raw_result == "2014248"


def test_parse_ecitmatch_response_not_found():
    results = _parse_ecitmatch_response(_LIVE_MATCH_AND_NOT_FOUND_RESPONSE)
    assert results["Art2"].status == "not_found"
    assert results["Art2"].pmid is None
    assert results["Art2"].raw_result == "NOT_FOUND;INVALID_JOURNAL"


def test_parse_ecitmatch_response_matched_despite_blank_echoed_author():
    results = _parse_ecitmatch_response(_LIVE_MATCH_WITH_BLANK_ECHOED_AUTHOR)
    assert results["ArtAmbig"].status == "found"
    assert results["ArtAmbig"].pmid == "3026048"


def test_parse_ecitmatch_response_ambiguous():
    results = _parse_ecitmatch_response(_LIVE_AMBIGUOUS_RESPONSE)
    assert results["ArtAmbig2"].status == "ambiguous"
    assert results["ArtAmbig2"].pmid is None
    assert results["ArtAmbig2"].raw_result == "AMBIGUOUS (1599 citations)"


def test_parse_ecitmatch_response_blank_lines_and_short_rows_skipped():
    text = "\n\nnot|enough|fields\nscience|1987|235|182|palmenberg ac|Art2|3026048\n"
    results = _parse_ecitmatch_response(text)
    assert list(results.keys()) == ["Art2"]


# ---------------------------------------------------------------------------
# citation_matcher_lookup -- end-to-end wiring (fake session)
# ---------------------------------------------------------------------------


def test_citation_matcher_lookup_single_query_found():
    session = FakeEutilsSession(ecitmatch_text=_LIVE_MATCH_AND_NOT_FOUND_RESPONSE)
    results = citation_matcher_lookup(
        [
            CitationMatcherQuery(
                your_key="Art1",
                journal="proc natl acad sci u s a",
                year=1991,
                volume="88",
                first_page="3248",
                author_surname="mann bj",
            )
        ],
        email="a@b.com",
        api_delay=0,
        session=session,
    )
    assert results["Art1"].status == "found"
    assert results["Art1"].pmid == "2014248"
    url, params = session.calls[0]
    assert url == ECITMATCH_URL
    assert params["db"] == "pubmed"
    assert "bdata" in params


def test_citation_matcher_lookup_empty_queries_never_touches_network():
    results = citation_matcher_lookup([], email="a@b.com", session=BoomSession())
    assert results == {}


# ---------------------------------------------------------------------------
# parse_pubmed_xml -- <CollectiveName> parsing (issue #17, chunk A / A3).
# Before this, an <Author> element carrying only a <CollectiveName> (a study
# group, no personal name) was silently dropped -- the PubmedArticle parsed
# to authors == [], and tasks/resolve_task2_pmids.verify_candidate's
# (formerly unconditional) personal-author gate meant such a record could
# NEVER be accepted, however exact everything else was.
# ---------------------------------------------------------------------------


def test_parse_pubmed_xml_collective_name_only_author():
    xml = (
        "<PubmedArticleSet><PubmedArticle><MedlineCitation>"
        "<PMID>123</PMID>"
        "<Article><ArticleTitle>A Group Study.</ArticleTitle>"
        "<Journal><Title>J</Title><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue></Journal>"
        "<AuthorList><Author><CollectiveName>International Headache Society</CollectiveName></Author></AuthorList>"
        "</Article></MedlineCitation>"
        "<PubmedData><ArticleIdList></ArticleIdList></PubmedData>"
        "</PubmedArticle></PubmedArticleSet>"
    )
    records = parse_pubmed_xml(xml)
    assert len(records) == 1
    assert records[0].authors == []
    assert records[0].collective_authors == ["International Headache Society"]


def test_parse_pubmed_xml_personal_authors_unaffected_by_collective_name_parsing():
    xml = (
        "<PubmedArticleSet><PubmedArticle><MedlineCitation>"
        "<PMID>456</PMID>"
        "<Article><ArticleTitle>A Trial.</ArticleTitle>"
        "<Journal><Title>J</Title><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue></Journal>"
        "<AuthorList><Author><LastName>Smith</LastName><Initials>JA</Initials></Author></AuthorList>"
        "</Article></MedlineCitation>"
        "<PubmedData><ArticleIdList></ArticleIdList></PubmedData>"
        "</PubmedArticle></PubmedArticleSet>"
    )
    records = parse_pubmed_xml(xml)
    assert len(records) == 1
    assert records[0].authors == ["Smith JA"]
    assert records[0].collective_authors == []


# ---------------------------------------------------------------------------
# ArticleRecord.collective_authors -- schema back-compat (issue #17, chunk
# A / A3). Defaults to [] so every pre-existing row in
# efetch_record_cache.jsonl (thousands of them, predating this field) still
# parses unchanged.
# ---------------------------------------------------------------------------


def test_article_record_old_shape_json_without_collective_authors_parses():
    import json

    old_row = {
        "pmid": "789",
        "title": "An Old Row",
        "abstract": "",
        "journal": "J",
        "pub_year": 2020,
        "authors": ["Smith JA"],
        "doi": None,
        # no "collective_authors" key at all -- this is exactly the shape of
        # every pre-existing row in the real efetch_record_cache.jsonl files.
    }
    record = ArticleRecord.model_validate_json(json.dumps(old_row))
    assert record.collective_authors == []


# ---------------------------------------------------------------------------
# parse_pubmed_xml -- volume/first_page parsing (issue #17's
# definition-of-done audit, part 1). Feeds verify_candidate's new
# bibliographic-identity path (e): journal +
# volume + first page pin an article uniquely. StartPage is preferred over
# MedlinePgn when both are present; either way the raw text is run through
# text_utils.first_page() so both sides of a later comparison are normalized
# identically -- see that function's docstring.
# ---------------------------------------------------------------------------


def _volume_pages_xml(pmid: str, volume_xml: str, pagination_xml: str) -> str:
    return (
        "<PubmedArticleSet><PubmedArticle><MedlineCitation>"
        f"<PMID>{pmid}</PMID>"
        "<Article><ArticleTitle>A Trial.</ArticleTitle>"
        "<Journal><Title>J</Title>"
        f"<JournalIssue>{volume_xml}<PubDate><Year>2020</Year></PubDate></JournalIssue></Journal>"
        f"{pagination_xml}"
        "<AuthorList><Author><LastName>Smith</LastName><Initials>JA</Initials></Author></AuthorList>"
        "</Article></MedlineCitation>"
        "<PubmedData><ArticleIdList></ArticleIdList></PubmedData>"
        "</PubmedArticle></PubmedArticleSet>"
    )


def test_parse_pubmed_xml_medline_pgn_range_normalized_to_first_page():
    xml = _volume_pages_xml(
        "111",
        "<Volume>129</Volume>",
        "<Pagination><MedlinePgn>151-159</MedlinePgn></Pagination>",
    )
    records = parse_pubmed_xml(xml)
    assert len(records) == 1
    assert records[0].volume == "129"
    assert records[0].first_page == "151"


def test_parse_pubmed_xml_prefers_explicit_start_page_over_medline_pgn():
    xml = _volume_pages_xml(
        "222",
        "<Volume>10</Volume>",
        "<Pagination><StartPage>e40</StartPage><MedlinePgn>e40-e45</MedlinePgn></Pagination>",
    )
    records = parse_pubmed_xml(xml)
    assert len(records) == 1
    assert records[0].first_page == "e40"


def test_parse_pubmed_xml_no_volume_or_pagination_leaves_both_empty():
    xml = _volume_pages_xml("333", "", "")
    records = parse_pubmed_xml(xml)
    assert len(records) == 1
    assert records[0].volume == ""
    assert records[0].first_page == ""


def test_parse_pubmed_xml_falls_back_to_pii_elocation_id_when_no_medline_pgn():
    # Real shape for PMID 31270183 (ASM journal, no print pagination): no
    # <Pagination> element at all, just pii + doi ELocationIDs.
    xml = _volume_pages_xml(
        "31270183",
        "<Volume>39</Volume>",
        '<ELocationID EIdType="pii">e00614-19</ELocationID>'
        '<ELocationID EIdType="doi">10.1128/JCM.00614-19</ELocationID>',
    )
    records = parse_pubmed_xml(xml)
    assert len(records) == 1
    assert records[0].first_page == "e00614"


def test_parse_pubmed_xml_never_uses_doi_elocation_id_as_page():
    # Regression: only a "pii" ELocationID may stand in for a missing page.
    # A DOI-only ELocationID must leave first_page empty rather than being
    # misread as a page number.
    xml = _volume_pages_xml(
        "444",
        "<Volume>39</Volume>",
        '<ELocationID EIdType="doi">10.1128/JCM.00614-19</ELocationID>',
    )
    records = parse_pubmed_xml(xml)
    assert len(records) == 1
    assert records[0].first_page == ""


def test_parse_pubmed_xml_medline_pgn_present_ignores_elocation_id():
    # When MedlinePgn is present, an accompanying pii ELocationID must not be
    # consulted at all -- existing behaviour for records with real print
    # pagination is unchanged.
    xml = _volume_pages_xml(
        "555",
        "<Volume>10</Volume>",
        "<Pagination><MedlinePgn>151-159</MedlinePgn></Pagination>"
        '<ELocationID EIdType="pii">e99999-19</ELocationID>',
    )
    records = parse_pubmed_xml(xml)
    assert len(records) == 1
    assert records[0].first_page == "151"


# ---------------------------------------------------------------------------
# ArticleRecord.volume/first_page -- schema back-compat (issue #17's
# definition-of-done audit), same CACHE-STALENESS trap as collective_authors
# above.
# ---------------------------------------------------------------------------


def test_article_record_old_shape_json_without_volume_or_first_page_parses():
    import json

    old_row = {
        "pmid": "789",
        "title": "An Old Row",
        "abstract": "",
        "journal": "J",
        "pub_year": 2020,
        "authors": ["Smith JA"],
        "doi": None,
        # no "volume"/"first_page" keys at all -- this is exactly the shape
        # of every pre-existing row in the real efetch_record_cache.jsonl
        # files, until `refresh-record-cache` re-fetches them.
    }
    record = ArticleRecord.model_validate_json(json.dumps(old_row))
    assert record.volume == ""
    assert record.first_page == ""
