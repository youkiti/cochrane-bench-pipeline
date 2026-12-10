import pytest

from cochrane_bench.schemas import SearchStrategy
from cochrane_bench.tasks.task1_normalize import (
    is_strategy_metadata_line,
    normalize_database_name,
    normalize_search_strategies,
)


@pytest.mark.parametrize("line", [
    "<1946 to 3 May 2022>", "<25 November 2009>", "1946 to present",
    "1980 to 17 March 2019", "1974 to 2022 October 14",
    "<1974 to 2022 Week 17>", "<1806 to November Week 4 2009>",
    "<1946 to April 25, 2022>",
    "Searches", "# Searches", "Strategy:", "Most recent queries",
    "ID Search", "ID Search Hits", "  ID\t Search   Hits  ",
])
def test_standalone_coverage_and_labels_removed(line):
    assert is_strategy_metadata_line(line)
    query = "1 asthma/ (123)"
    original = SearchStrategy(database="MEDLINE", lines=[line, query], raw_text=f"{line}\n{query}")
    result = normalize_search_strategies([original])
    assert result[0].lines == [query]
    assert result[0].raw_text == query
    assert original.lines == [line, query]
    assert normalize_search_strategies([SearchStrategy(database="MEDLINE", lines=[line])]) == []


@pytest.mark.parametrize("line", [
    "1 Searches.tw.", "#1 strategy[tiab]", "1 limit 4 to yr=1946-2022",
    "1946 to present.tw.", "<1946 to present> OR asthma",
    "1 (1946 to 3 May 2022).tw.", "1 asthma/ (123)",
    "MEDLINE <1946 to 3 May 2022>", "MEDLINE Most recent queries",
    "ID Search Hits #1 VELMAR DISORDERS explode all trees",
    "ID Search #1 asthma", "ID Search Hits extra", "ID Searches",
])
def test_coverage_and_label_rules_preserve_query_text(line):
    assert not is_strategy_metadata_line(line)
    result = normalize_search_strategies([SearchStrategy(database="MEDLINE", lines=[line])])
    assert result[0].lines == [line]
    assert result[0].raw_text == line


@pytest.mark.parametrize(("name", "expected"), [
    ("MEDLINE ALL (Ovid) 1946 to March 17, 2019", "MEDLINE ALL (Ovid)"),
    ("Ovid MEDLINE(R) ALL <1946 to August 13, 2021>", "Ovid MEDLINE(R) ALL"),
    ("Database: Embase <1974 to 2022 November 27>", "Database: Embase"),
    ("Embase 1947‐Present, updated daily", "Embase"),
    ("Embase.com Inception to 12 August 2024", "Embase.com"),
    ("Global Health (Ovid) 1973 to 2024 Week 32", "Global Health (Ovid)"),
    ("Cochrane Central Register of Controlled Trials (CENTRAL) (The Cochrane Library, Issue 3 of 12, 2022) (Searched 11 March 2022)", "Cochrane Central Register of Controlled Trials (CENTRAL)"),
    ("Cochrane Central Register of Controlled Trials Issue 8 of 12, August 2019", "Cochrane Central Register of Controlled Trials"),
    ("Cochrane Central Register of Controlled Trials (Ovid EBM Reviews) March 2019", "Cochrane Central Register of Controlled Trials (Ovid EBM Reviews)"),
    ("Excerpta Medica database (Embase) via OvidSP (1947 to present)", "Excerpta Medica database (Embase) via OvidSP"),
    ("Web of Science (SCI‐EXPANDED, SSCI, A&HCI, CPCI‐S, CPCI‐SSH, ESCI, CCR‐EXPANDED, IC) via Clarivate Analytics (1900 to present)", "Web of Science (SCI‐EXPANDED, SSCI, A&HCI, CPCI‐S, CPCI‐SSH, ESCI, CCR‐EXPANDED, IC) via Clarivate Analytics"),
    ("POPLINE – Searched 6 July 2017", "POPLINE"),
    ("Web of Science 17 September 2016", "Web of Science"),
    ("LILACS (7 February 2013)", "LILACS"),
    ("USAID (www.usaid.gov/) (searched 17/03/2019)", "USAID (www.usaid.gov/)"),
    ("CENTRAL", "CENTRAL"),
    ("Cochrane Central Register of Controlled Trials (CENTRAL)", "Cochrane Central Register of Controlled Trials (CENTRAL)"),
    ("Issue 1 of 12, January 2023", "Issue 1 of 12, January 2023"),
    ("1 April 2020", "1 April 2020"),
    ("MEDLINE <current> <inception", "MEDLINE"),
    ("MEDLINE <Ovid> (Ovid)", "MEDLINE <Ovid> (Ovid)"),
    ("MEDLINE from inception onwards", "MEDLINE"),
    ("MEDLINE 1946 present", "MEDLINE"),
    ("MEDLINE 1st April 2020", "MEDLINE"),
    ("MEDLINE 1/4/20", "MEDLINE"),
    ("MEDLINE, updated daily", "MEDLINE"),
    ("MEDLINE with daily update", "MEDLINE"),
    ("MEDLINE (Issue 12)", "MEDLINE"),
    ("  MEDLINE   (Ovid) ,;:-–‐", "  MEDLINE   (Ovid) ,;:-–‐"),
    ("AB (2020)", "AB (2020)"),
    ("Embase January 2020 ‐Present, updated daily", "Embase"),
    ("Ovid databases (2011 to 7 March 2019): PsycINFO, Embase", "Ovid databases: PsycINFO, Embase"),
    ("2 Medline (Ovid MEDLINE® Epub Ahead of Print) 1946 to 17th March 2019", "2 Medline (Ovid MEDLINE® Epub Ahead of Print)"),
    ("CINAHL, EBSCO (Cumulative Index to Nursing and Allied Health Literature); 1980 to present (searched 24 September 2021)", "CINAHL, EBSCO (Cumulative Index to Nursing and Allied Health Literature)"),
    ("Appendix 2. Search strategies for initial search (2019)", "Appendix 2. Search strategies for initial search"),
    ("1.2. MEDLINE (2020)", "1.2. MEDLINE"),
    ("MEDLINE searched: on July 2020", "MEDLINE"),
    ("MEDLINE,searched 2020", "MEDLINE"),
    ("MEDLINE (2020) ; CENTRAL", "MEDLINE; CENTRAL"),
    ("Embase 1974 to 2019 March 17, Ovid (searched 21 March 2019)", "Embase, Ovid"),
    ("APA PsycInfo 1806 to March Week 2 2019, Ovid (searched 21 March 2019)", "APA PsycInfo, Ovid"),
    ("CINAHL 1981 to present, EBSCOhost (searched 17 March 2019)", "CINAHL, EBSCOhost"),
    ("EconLit 1886 to present, EBSCOhost (searched 21 March 2019)", "EconLit, EBSCOhost"),
    ("Global Health 1973 to 2018 Week 43, Ovid (searched 21 March 2019)", "Global Health, Ovid"),
    ("MEDLINE Epub Ahead of Print, In‐Process & Other Non‐Indexed Citations, MEDLINE Daily and MEDLINE 1946 to present, Ovid (searched 17 March 2019)", "MEDLINE Epub Ahead of Print, In‐Process & Other Non‐Indexed Citations, MEDLINE Daily and MEDLINE, Ovid"),
    ("CENTRAL Issue 3 2018, the Cochrane Library (searched 17 March 2019)", "CENTRAL, the Cochrane Library"),
    ("Cochrane Central Register of Controlled Trials Issue 9 of 12, September 2021, part of Cochrane Library, Wiley (searched 24 September 2021)", "Cochrane Central Register of Controlled Trials, part of Cochrane Library, Wiley"),
    ("Ovid Embase 1947 to March 17, 2019, updated daily", "Ovid Embase"),
    ("MEDLINE, 1946 to present, Ovid", "MEDLINE, Ovid"),
    ("1946 to present, MEDLINE", "MEDLINE"),
    ("MEDLINE inception to current, Ovid", "MEDLINE, Ovid"),
    ("MEDLINE from inception, Ovid", "MEDLINE, Ovid"),
    ("MEDLINE 1946 present, Ovid", "MEDLINE, Ovid"),
    ("MEDLINE 1946 to 12th/January/2024, Ovid", "MEDLINE, Ovid"),
    ("MEDLINE 1946 to date, Ovid", "MEDLINE, Ovid"),
])
def test_database_names(name, expected):
    assert normalize_database_name(name) == expected


@pytest.mark.parametrize("name", [
    "Strategy:", "Advanced search:", "Date searched", "Date last searched",
    "Source searched", "Appendix 2. Query plan covering selected databases",
    "7 March 2018 to 21 August 2019", "From 30 October 2020",
    "Searched: 1946 to 18 August 2021", "Searched: Issue 8 of 12, 2021",
    "From 07 March 2018 to 09 August 2019: review‐specific classifier",
    "Search classification model, active from 17 March 2019",
    "These query blocks describe our synthetic refresh conducted on 7 and 8 March 2019",
    "Date of registration is between 01/01/2021 and 03/03/2023",
    "First posted from 10/14/2021 to 03/03/2023",
    "Records07/13/2023–02/29/2024", "Date of search: 23 November 2020",
    "Date range: from inception to 3rd March 2019", "Limits: 2019-",
    "Search strategy (last search date 17 March 2019)",
    "Appendix 1. Query strategies for refreshed search in March 2019",
    "4 Grey Literature up to 17th March 2019",
    "Indexes=SCI‐EXPANDED, SSCI, A&HCI Timespan=2013‐2016",
    "Grey Literature Report = 97 hits (17.03.2019)",
    "The subject search strategies have been linked to an adapted version of the Cochrane Highly Sensitive Search Strategy for identifying controlled trials in Embase: (2018 revision); Ovid format (lines 47‐64).",
    "Combined with invented corvatide concepts queried in batches:",
    "(2019 nCoV[tiab] OR coronavirus) NOT (2020)",
    "Appendix 2. Prose. MEDLINE (2020)",
    "MEDLINE (2020).", "MEDLINE. Coverage (2020)",
    "  MEDLINE   (Ovid)  ", "MEDLINEsearched 2020",
])
def test_database_non_names_and_no_op_preserved(name):
    assert normalize_database_name(name) == name


@pytest.mark.parametrize("dash", "-‐‑–—")
def test_database_coverage_dash_variants(dash):
    assert normalize_database_name(f"MEDLINE 1946{dash}Present") == "MEDLINE"


@pytest.mark.parametrize("line", [
    "via Ovid http://ovidsp.ovid.com/", "via https://clinicaltrials.gov/",
    "Date range: 2020", "Date range searched: 2020", "Date searched: 2020",
    "Date of search: 2020", "DATE OF SEARCH up to 12 August 2021",
    "Date last searched: 2020", "Date search conducted: 2020",
    "Date searches conducted: 2020", "Date run: 2020",
    "Record retrieved: 2", "Records retrieved: 2",
    "Indexes=SCI-EXPANDED", "Indexes: SSCI", "Timespan=All years",
    "Timespan: 2020", "Refined by: English",
    "2023, Issue 5", "Issue 1 of 12, January 2023", "Issue 3, 2018",
    "CPCI‐S, SCI‐EXPANDED", "SSCI, A&HCI, CPCI-SSH, BKCI-S, BKCI-SSH, ESCI, CCR-EXPANDED, IC",
    "SCI‑EXPANDED", "-----", "_____", "Search Strategy:",
    "Search Strategies", "Search date: 2020", "Search", "Search:",
    'Searched 5 July 2019 (1494 records)',
    'Searched 8 March 2021 (439 records)',
    'Searched 10 January 2022 (123 records)',
    'Searched 10 January 2022 (12 new records)',
    'Searched 3 July 2019 (3087)',
    'Searched 11 March 2021 (125 records added between 5 July 2019 to 11 March 2021)',
    'Searched 10 January 2022 (No records added between 11 March 2021 to 10 January 2022)',
    'Searched 5 July 2019 (1494 records after 3 studies about canola oil, or rapeseed were removed)',
    'Searched 11 March 2021 (125 records. First posted from 1 June 2019 to 30 November 2020)',
    'Searched 10 January 2022 (12 records. First posted from 1 November 2020 to 31 December 2021)',
    'Searched 10 January 2022 (12 records. Date of registration between 5 July 2019 to 10 January 2022)',
    'Searched 10 January 2022 (no new records)',
    'Search attempted 11 March 2021 but website did not respond',
    'Not searched in 2021 as no further records had been added',
    'Searched 5 July 2019',
    'Searched July 5, 2019 (1494 records)',
    'Search attempted March 11 2021',
    'Not searched in 2021',
])
def test_metadata_and_numbered_queries(line):
    assert is_strategy_metadata_line(f"  {line.swapcase()}  ")
    for prefix in ("#3 ", "1. ", "S1 ", "L1 ", "24 "):
        numbered = prefix + line
        assert not is_strategy_metadata_line(numbered)
        result = normalize_search_strategies([SearchStrategy(database="MEDLINE", lines=[numbered])])
        assert result[0].lines == [numbered]


@pytest.mark.parametrize("line", [
    "query via https://example.org", "via https://example.org extra",
    "query Indexes=SCI-EXPANDED", "SCI-EXPANDED, unknown", "Issue 3 query terms",
    "Search strategy for MEDLINE", "Search terms", "Key:", "pt = publication type",
    'Searched in Title (Any words) for: glimmer shimmer lantern',
    'Searched for single terms and phrases:',
    'The CCMDCTR‐Studies register was searched using the following controlled vocabulary terms:',
    '12 searched 5 July 2019',
    '#3 (searched or search*)',
    'Searched MEDLINE and Embase',
])
def test_non_metadata(line):
    assert not is_strategy_metadata_line(line)


def test_search_date_logs_removed_from_strategy():
    queries = ['#1 [mh ^"sex offenses"]', '#2 [mh Incest]']
    original = SearchStrategy(database="CENTRAL", lines=[
        "Searched 5 July 2019 (1494 records)",
        "Searched 8 March 2021 (439 records)",
        *queries,
    ])
    result = normalize_search_strategies([original])
    assert len(result) == 1
    assert result[0].lines == queries
    assert result[0].raw_text == "\n".join(queries)


@pytest.mark.parametrize("line", [
    "Science Citation Index Expanded (SCI-EXPANDED) (from 1900)",
    "Social Sciences Citation Index (SSCI) (from 1900)",
    "Conference Proceedings Citation Index-Science (CPCI-S) (from 1990)",
    "Science Citation Index Expanded (SCI‐EXPANDED), 1945 to present",
    "Conference Proceedings Citation Index ‐ Science (CPCI‐S), 1990 to 17 March 2019",
    "Science Citation Index Expanded (SCI‐EXPANDED) ‐‐1970‐present",
    "Social Sciences Citation Index (SSCI) ‐‐1970‐present",
    "Conference Proceedings Citation Index‐ Science (CPCI‐S) ‐‐1990‐present",
    "Arts & Humanities Citation Index (A&HCI), 1975 to present",
    "Conference Proceedings Citation Index - Social Science & Humanities (CPCI-SSH), 1990 to present",
    "Book Citation Index - Science (BKCI-S), 2005 to present",
    "Book Citation Index - Social Sciences & Humanities (BKCI-SSH), 2005 to present",
    "Emerging Sources Citation Index (ESCI), 2015 to present",
])
def test_index_headings_with_coverage(line):
    assert is_strategy_metadata_line(line)
    assert normalize_search_strategies([SearchStrategy(database="Web of Science", lines=[line])]) == []
    for prefix in ("#3 ", "1. ", "S1 ", "L1 ", "24 "):
        numbered = prefix + line
        assert not is_strategy_metadata_line(numbered)
        assert normalize_search_strategies([
            SearchStrategy(database="Web of Science", lines=[numbered]),
        ])[0].lines == [numbered]


@pytest.mark.parametrize("line", [
    "Science Citation Index & Social Science Citation Index (Web of Science Core Collection)",
    "Science Citation Index and the Social Sciences Citation Index, Web of Science, Lantern Agency = 41 hits (2019)",
    "Science Citation Index Expanded (SCI-EXPANDED)",
    "Science Citation Index Expanded (SCI-EXPANDED), 1945 to present query terms",
    "Science Citation Index Expanded (sci-expanded), 1945 to present",
])
def test_index_heading_non_metadata(line):
    assert not is_strategy_metadata_line(line)
    assert normalize_search_strategies([
        SearchStrategy(database="Web of Science", lines=[line]),
    ])[0].lines == [line]


@pytest.mark.parametrize("line", [
    "mh ^ = unexploded indexing term (MeSH)",
    "/ or.sh. = descriptor (Medical Subject Heading: MeSH)",
    "/ or sh = descriptor (Thesaurus of Psychological Index Terms)",
    "? or # = optional wild card symbol ‐ matches either zero or one glyphs",
    "$ or * = truncation",
])
def test_multi_token_legend(line):
    assert normalize_search_strategies([SearchStrategy(database="MEDLINE", lines=["Key:", line])]) == []
    assert normalize_search_strategies([SearchStrategy(database="MEDLINE", lines=[line])])[0].lines == [line]
    for prefix in ("#3 ", "1. ", "S1 ", "L1 ", "24 "):
        numbered = prefix + line
        assert normalize_search_strategies([
            SearchStrategy(database="MEDLINE", lines=["Key:", numbered]),
        ])[0].lines == [numbered]


@pytest.mark.parametrize("line", [
    '(mh ^) = query', '"mh ^" = query', '[mh ^] = query',
    "a very long multi token term = query", "mh ^= query", "mh ^ =query",
])
def test_multi_token_non_legend(line):
    assert normalize_search_strategies([
        SearchStrategy(database="MEDLINE", lines=["Key:", line]),
    ])[0].lines == [line]


@pytest.mark.parametrize("key", ["Key", "Key:", "KEY:"])
def test_legend_context_and_input_copies(key):
    legend = ["pt = publication type", "adj3 = query tokens separated by at most three positions (any order)", "TI = terms in title field"]
    queries = ["24 or/16,21,23 (592)", "  cancer (20)  ", "#1 Indexes=SCI-EXPANDED", "S1 = retained"]
    original = SearchStrategy(database="MEDLINE (Ovid) 1946 to present", lines=[legend[0], key, *legend, *queries, "TI = terms in title field"], raw_text="original text")
    before = original.model_dump()
    result = normalize_search_strategies([original])
    assert result[0].database == "MEDLINE (Ovid)"
    assert result[0].lines == [legend[0], *queries]
    assert result[0].raw_text == "\n".join([legend[0], *queries])
    assert original.model_dump() == before
    assert result[0] is not original
    result[0].lines.append("changed")
    assert original.model_dump() == before
    assert normalize_search_strategies([SearchStrategy(database="MEDLINE", lines=legend)])[0].lines == legend


def test_metadata_only_and_empty_strategies_dropped():
    assert normalize_search_strategies([
        SearchStrategy(database="MEDLINE", lines=["Search:", "Key:", "pt = publication type"]),
        SearchStrategy(database="CENTRAL", lines=[]),
    ]) == []


@pytest.mark.parametrize("line", [
    "Database: Ovid MEDLINE(R) ALL <1946 to 2 March 2023>",
    "Database: Embase <1974 to 2023 week 08>",
    "Database - Embase <1974 to 2023 week 08>",
    "DATABASE: Ovid MEDLINE(R) ALL <1946 to 2 March 2023>",
])
def test_ovid_run_header_line_dropped(line):
    assert is_strategy_metadata_line(line)
    assert normalize_search_strategies([
        SearchStrategy(database="MEDLINE", lines=[line, "1 asthma"]),
    ])[0].lines == ["1 asthma"]


@pytest.mark.parametrize("line", [
    "27 April 2016: 2884 records", "6 December 2016: 336 records",
    "12 January 2018: 374 records", "12 September 2019: 641 records",
    "9 October 2019: 1 record", "9 October 2019: 93",
    "Total: 4235 records", "23 records", "13 Studies found",
    "14 records for 14 trials found",
])
def test_hit_count_log_line_dropped(line):
    assert is_strategy_metadata_line(line)
    assert normalize_search_strategies([
        SearchStrategy(database="MEDLINE", lines=[line, "1 exp Taxes/"]),
    ])[0].lines == ["1 exp Taxes/"]


@pytest.mark.parametrize("line", [
    "17 1 and 2 and 16 (5161)",
    "19 limit 18 to ed=20210831‐20230302 (501)",
    "1 exp Taxes/",
    "24 or/16,21,23 (592)",
])
def test_numbered_query_line_with_trailing_hit_count_kept(line):
    """A real numbered query line's own trailing hit count (in parentheses)
    must survive normalization even though it ends in digits -- only a
    STANDALONE hit-count-log line (no query content at all) is dropped."""
    assert not is_strategy_metadata_line(line)
    assert normalize_search_strategies([
        SearchStrategy(database="MEDLINE", lines=[line]),
    ])[0].lines == [line]
