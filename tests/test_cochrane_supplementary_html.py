from pathlib import Path

import pytest
from lxml import html as lxml_html

from cochrane_bench.data_io.cochrane_supplementary_html import _strategies_from_html_table

from cochrane_bench.data_io.cochrane_supplementary_html import (
    augment_with_supplementary,
    parse_characteristics_html,
    parse_search_strategy_html,
)
from cochrane_bench.schemas import ReviewDocument


@pytest.mark.parametrize("label", [
    "Number of results: 131", "Searched: 1946 to 25 June 2021",
    "Original search executed: 1st April 2019, records retrieved = 64037",
    "Updated search executed: 23rd August 2020, records retrieved = 15296",
    "Updated search executed (in EBSCOhost): 23rd August 2020, records retrieved = 9378",
    "Date limit 2015 to date", "Methodological filters: none",
    "Limits: no limits were used", "# Searches", "Searches", "Most recent queries",
])
def test_search_labels_preserve_html_database_heading(label):
    strategies = parse_search_strategy_html(
        f"<html><body><h3>MEDLINE</h3><p>{label}</p><p>1 asthma/</p>"
        "<h3>PubMed</h3><p>#1 asthma[MeSH]</p></body></html>"
    )
    assert [(s.database, s.lines) for s in strategies] == [
        ("MEDLINE", ["1 asthma/"]), ("PubMed", ["#1 asthma[MeSH]"]),
    ]

# Trimmed, structurally-faithful excerpt of the real 2024+ Cochrane
# "Characteristics of included studies" Supplementary Material export
# (see e.g. PMC12599494 CD010216-SUP-02-characteristicsOfIncludedStudies.html).
_CHAR_HTML = """
<html><body>
  <h1>Characteristics of included studies</h1>
  <div id="id1">
    <table>
      <caption>Foo 2020</caption>
      <tr><td colspan="3"><b><i>Study characteristics</i></b></td></tr>
      <tr><td><p>Methods</p></td><td colspan="2"><p>RCT</p><p>Single-centre</p></td></tr>
      <tr><td><p>Participants</p></td><td colspan="2"><p>50 adults</p></td></tr>
      <tr><td><p>Interventions</p></td><td colspan="2"><p>Drug X vs placebo</p></td></tr>
      <tr><td><p>Outcomes</p></td><td colspan="2"><p>Pain score</p></td></tr>
      <tr><td><p>Funding</p></td><td colspan="2"><p>Government grant</p></td></tr>
    </table>
  </div>
  <div id="id2">
    <table>
      <caption>Bar 2021 {published data only}</caption>
      <tr><td><p>Methods</p></td><td colspan="2"><p>Cohort</p></td></tr>
      <tr><td><p>Notes</p></td><td colspan="2"><p>Withdrawn</p></td></tr>
    </table>
  </div>
</body></html>
"""

# Trimmed excerpt of the "Characteristics of excluded studies" export: a
# single flat two-column table (Study | Reason for exclusion), not a
# per-study captioned table like the included-studies export above.
_CHAR_EXCLUDED_HTML = """
<html><body>
  <h1>Characteristics of excluded studies</h1>
  <table>
    <tr><th>Study</th><th>Reason for exclusion</th></tr>
    <tr><td><p>Baz 2018</p></td><td><p>Wrong intervention</p></td></tr>
    <tr><td><p>Qux 2020 {published data only}</p></td><td><p>Ineligible population</p></td></tr>
  </table>
</body></html>
"""

# Trimmed excerpt of the search-strategy export: <h1> anchor, a bold-<p>
# heading with plain numbered lines, then an <h2> heading with an <ol> whose
# <li> carry no literal digit (position is implicit), then trailing prose that
# must not leak into the previous strategy.
_SEARCH_HTML = """
<html><body>
  <p><span class="byline">Author A, Author B</span></p>
  <h1>Search strategies</h1>
  <p><b>MEDLINE (Ovid)</b></p>
  <p>1. exp Pain/</p>
  <p>2. analges$.mp.</p>
  <p>3. 1 or 2</p>
  <h2>CENTRAL (pre-2020)</h2>
  <ol>
    <li>pain.mp.</li>
    <li>analgesic*.ti,ab.</li>
    <li>1 OR 2</li>
  </ol>
  <p>Identical terms used for other databases.</p>
</body></html>
"""

# Issue #11 part C: the 2024+ export shape where an entire database's
# strategy sits in ONE <p>, lines separated by <br> rather than one <p> per
# line. A standalone ruler <p> sits between the two databases -- with the C2
# noise rule it is skipped, so the next "Database:" heading is what flushes
# the first strategy.
_BR_SEPARATED_SEARCH_HTML = """
<html><body>
<h1>Search strategies</h1>
<p>Database: Ovid FAKEBASE(R) ALL &lt;1946 to October 23, 2024&gt; <br>Search Date: 24 October 2024 <br>-------------------------------------------------------------------------------- <br>1 fakeproteins/ (3669) <br>2 fake*.ti,ab,ot,kf. (5497) <br>3 1 or 2</p>
<p>--------------------------------------------------------------------------------</p>
<p>Database: Fake Specialised Register via Register of Studies <br>Search Date: 24 October 2024<br>--------------------------------------------------------------------------------<br>#1 MESH DESCRIPTOR Fakeness EXPLODE ALL AND INSEGMENT<br>#2 fakeness AND INSEGMENT<br>#3 (#1 OR #2)</p>
</body></html>
"""


def test_parse_characteristics_html():
    rows = {r.study_id: r for r in parse_characteristics_html(_CHAR_HTML)}
    assert set(rows) == {"Foo 2020", "Bar 2021"}  # provenance suffix stripped
    foo = rows["Foo 2020"]
    assert foo.methods == "RCT Single-centre"
    assert foo.participants == "50 adults"
    assert foo.interventions == "Drug X vs placebo"
    assert foo.outcomes == "Pain score"
    assert foo.raw_fields["funding"] == "Government grant"  # non-standard field preserved
    assert "study characteristics" not in foo.raw_fields  # section-label row dropped
    assert rows["Bar 2021"].notes == "Withdrawn"


def test_parse_characteristics_html_flat_excluded_table():
    rows = {r.study_id: r for r in parse_characteristics_html(_CHAR_EXCLUDED_HTML)}
    assert set(rows) == {"Baz 2018", "Qux 2020"}  # provenance suffix stripped
    assert rows["Baz 2018"].raw_fields["reason for exclusion"] == "Wrong intervention"
    assert rows["Qux 2020"].raw_fields["reason for exclusion"] == "Ineligible population"


def test_parse_search_strategy_html():
    strategies = {s.database: s for s in parse_search_strategy_html(_SEARCH_HTML)}
    assert "MEDLINE (Ovid)" in strategies
    assert strategies["MEDLINE (Ovid)"].lines == [
        "1. exp Pain/",
        "2. analges$.mp.",
        "3. 1 or 2",
    ]
    central = strategies["CENTRAL (pre-2020)"]
    # <li> lines carry no literal digit in the source -- position is synthesized.
    assert central.lines == ["1. pain.mp.", "2. analgesic*.ti,ab.", "3. 1 OR 2"]
    # Trailing prose after the <ol> forms its own (empty) heading and is dropped.
    assert "Identical terms used for other databases." not in strategies


def test_parse_search_strategy_html_br_separated_paragraph():
    """C1-C3: the 2024+ export packs an entire database's strategy into ONE
    <p>, lines separated by <br> -- must be split into individual segments
    and fed through the same heading/line state machine, with the ruler and
    "Search Date:" segments skipped (C2) and the "Database:" prefix stripped
    from the recorded heading (C3)."""
    strategies = {
        s.database: s for s in parse_search_strategy_html(_BR_SEPARATED_SEARCH_HTML)
    }
    assert len(strategies) == 2
    assert set(strategies) == {
        "Ovid FAKEBASE(R) ALL <1946 to October 23, 2024>",
        "Fake Specialised Register via Register of Studies",
    }

    ovid = strategies["Ovid FAKEBASE(R) ALL <1946 to October 23, 2024>"]
    assert ovid.lines == [
        "1 fakeproteins/ (3669)",
        "2 fake*.ti,ab,ot,kf. (5497)",
        "3 1 or 2",
    ]
    register = strategies["Fake Specialised Register via Register of Studies"]
    assert register.lines == [
        "#1 MESH DESCRIPTOR Fakeness EXPLODE ALL AND INSEGMENT",
        "#2 fakeness AND INSEGMENT",
        "#3 (#1 OR #2)",
    ]

    # The ruler and "Search Date:" segments must appear in neither the lines
    # nor the database names of either strategy.
    all_lines = " ".join(ln for s in strategies.values() for ln in s.lines)
    assert "--------" not in all_lines
    assert "Search Date" not in all_lines
    for db in strategies:
        assert "--------" not in db
        assert "Search Date" not in db
        assert not db.lower().startswith("database:")


def test_parse_search_strategy_html_br_separated_paragraph_skips_comment_node():
    """Hardening: an HTML comment node inside a <br>-separated <p> must not
    leak its text into a heading/line, and must not crash the walk (lxml
    gives a comment a callable `.tag`, not a string -- the naive `child.tag
    == "br"` check would fall through to the recursive branch and pick up
    the comment's own text, which itertext()/_elem_text already skips)."""
    html = (
        "<html><body>"
        "<h1>Search strategies</h1>"
        "<p>Database: Ovid FAKEBASE<!-- internal export note --><br>"
        "1 fake terms</p>"
        "</body></html>"
    )
    strategies = {s.database: s for s in parse_search_strategy_html(html)}
    assert set(strategies) == {"Ovid FAKEBASE"}
    assert strategies["Ovid FAKEBASE"].lines == ["1 fake terms"]


def test_parse_search_strategy_html_date_last_searched_variant():
    """F3: the 2024+ export's run note reads "Date last searched: ..."
    rather than "Search Date: ..." -- real-corpus regression: before this
    fix, every strategy in such a review came out with database literally
    "Date last searched: 13 August 2024" (the note became the recorded
    heading instead of the real preceding database name)."""
    html = (
        "<html><body>"
        "<h1>Search strategies</h1>"
        "<p>Database: Ovid FAKEBASE(R) ALL &lt;1946 to October 23, 2024&gt; <br>"
        "Date last searched: 13 August 2024 <br>"
        "-------------------------------------------------------------------------------- <br>"
        "1 fakeproteins/ (3669) <br>2 fake*.ti,ab,ot,kf. (5497) <br>3 1 or 2</p>"
        "</body></html>"
    )
    strategies = {s.database: s for s in parse_search_strategy_html(html)}
    assert set(strategies) == {"Ovid FAKEBASE(R) ALL <1946 to October 23, 2024>"}
    strat = strategies["Ovid FAKEBASE(R) ALL <1946 to October 23, 2024>"]
    assert strat.lines == [
        "1 fakeproteins/ (3669)",
        "2 fake*.ti,ab,ot,kf. (5497)",
        "3 1 or 2",
    ]


def test_parse_search_strategy_html_per_p_layout_unchanged():
    """Regression: the existing per-<p>-per-line layout (no <br> at all) must
    still parse exactly as before -- a <p> with no <br> yields one segment
    and behaves identically to the pre-C1 single-blob path."""
    strategies = {s.database: s for s in parse_search_strategy_html(_SEARCH_HTML)}
    assert strategies["MEDLINE (Ovid)"].lines == [
        "1. exp Pain/",
        "2. analges$.mp.",
        "3. 1 or 2",
    ]
    assert strategies["CENTRAL (pre-2020)"].lines == [
        "1. pain.mp.",
        "2. analgesic*.ti,ab.",
        "3. 1 OR 2",
    ]
    assert "Identical terms used for other databases." not in strategies


def test_parse_search_strategy_html_transposed_query_then_count_dropped():
    """P1c: verified real shape, PMC11773635 (2024+ era) -- the export
    transposes "query text then count" so each query line becomes its own
    heading and each result count becomes that heading's one line (e.g.
    db="(hand search* or handsearch*).tw." lines=["11572"]). A bare count
    like "11572" satisfies is_search_line via ordinary regex backtracking,
    so before this fix such a strategy survived the final filter -- but it
    is really the count column/row of a results listing, not a query, and
    its real query text (sitting in the heading) is not recoverable here.
    No strategy should be emitted at all."""
    html = (
        "<html><body>"
        "<h1>Search strategies</h1>"
        "<p><b>(hand search* or handsearch*).tw.</b></p>"
        "<p>11572</p>"
        "<p>42</p>"
        "</body></html>"
    )
    strategies = parse_search_strategy_html(html)
    assert strategies == []


def test_parse_search_strategy_html_ovid_export_table():
    """P2a/P2b: the observed 2024+ Ovid-export shape -- a "Database(s): X"
    <p> heading followed by a <table> ("# | Searches | Results |
    Annotations"). Before this fix parse_search_strategy_html had NO
    <table> handling at all, so the table was walked cell-<p>-by-cell-<p>
    by the main loop: each query cell became its own heading and each count
    cell its own line (1,412 single-count junk strategies across 49
    reviews). Must yield exactly ONE strategy: db from the "Database(s):"
    heading (prefix stripped, P2a), joined numbered query lines, and none
    of the Results/Annotations cell text anywhere as a heading or line."""
    html = (
        "<html><body>"
        "<h1>Search strategies</h1>"
        "<p>Database(s): Ovid MEDLINE(R) All</p>"
        "<table>"
        "<tr><td>#</td><td>Searches</td><td>Results</td><td>Annotations</td></tr>"
        "<tr><td>1</td><td>exp Foo Bar/</td><td>870</td>"
        "<td>finds 33 of 73 marker studies</td></tr>"
        "<tr><td>2</td><td>foo*.tw.</td><td>1,788</td>"
        "<td>broad recall check</td></tr>"
        "</table>"
        "</body></html>"
    )
    strategies = parse_search_strategy_html(html)
    assert len(strategies) == 1
    strat = strategies[0]
    assert strat.database == "Ovid MEDLINE(R) All"
    assert strat.lines == ["1 exp Foo Bar/", "2 foo*.tw."]
    all_lines_and_db = " ".join(strat.lines) + " " + strat.database
    assert "870" not in all_lines_and_db
    assert "1,788" not in all_lines_and_db
    assert "finds 33 of 73 marker studies" not in all_lines_and_db
    assert "broad recall check" not in all_lines_and_db


def test_parse_search_strategy_html_layout_table_is_transparent():
    """P2d regression (real corpus diff, PMC12036001): the 2024+ export also
    uses <table> as a pure LAYOUT wrapper -- a single <tr><td> containing a
    bold heading <p> followed by many ordinary numbered <p> lines, a 1x1
    grid rather than a genuine database-columns table.
    _strategies_from_html_table correctly returns [] for this shape (its
    lone cell reads as an unmatched header row, leaving body_rows empty) --
    before P2d, the table's descendants were skipped regardless, so this
    review's entire 38-line strategy was silently dropped to zero. Must
    fall through to the ordinary heading/line walk instead: ONE strategy,
    db = the bold heading text, every line present."""
    html = (
        "<html><body>"
        "<h1>Search strategies</h1>"
        "<table><tr><td>"
        "<p><b>CENTRAL via the Cochrane Register of Studies Online (CRSO) "
        "(web platform) from inception onwards:</b></p>"
        "<p>#1 MeSH descriptor: [Fake Disease] explode all trees</p>"
        "<p>#2 fake* or sham*</p>"
        "<p>#3 #1 or #2</p>"
        "</td></tr></table>"
        "</body></html>"
    )
    strategies = parse_search_strategy_html(html)
    assert len(strategies) == 1
    strat = strategies[0]
    assert strat.database == (
        "CENTRAL via the Cochrane Register of Studies Online (CRSO) "
        "(web platform) from inception onwards:"
    )
    assert strat.lines == [
        "#1 MeSH descriptor: [Fake Disease] explode all trees",
        "#2 fake* or sham*",
        "#3 #1 or #2",
    ]


def test_augment_with_supplementary_fills_gaps_only(tmp_path: Path):
    supp_dir = tmp_path / "PMC9000002"
    supp_dir.mkdir()
    (supp_dir / "CD000001-SUP-01-searchStrategy.html").write_text(
        _SEARCH_HTML, encoding="utf-8"
    )
    (supp_dir / "CD000001-SUP-02-characteristicsOfIncludedStudies.html").write_text(
        _CHAR_HTML, encoding="utf-8"
    )

    review = ReviewDocument(
        pmcid="PMC9000002",
        tier="cc-by",
        parse_warnings=[
            "search: no line-numbered search strategies found",
            "characteristics: no included-study tables parsed",
        ],
    )
    augmented = augment_with_supplementary(review, supp_dir)

    assert augmented.search_strategies
    assert {r.study_id for r in augmented.characteristics_included} == {
        "Foo 2020",
        "Bar 2021",
    }
    assert not any(w.startswith("search:") for w in augmented.parse_warnings)
    assert not any(w.startswith("characteristics:") for w in augmented.parse_warnings)


def test_augment_with_supplementary_drops_search_unpublished_warning(tmp_path: Path):
    """F5: the 2024+ template externalizes the whole search appendix to
    Supplementary Material, so its JATS XML has no search structure at all
    and the parse (correctly) emits `search-unpublished:` rather than
    `search:`. Once the HTML export fills search_strategies, that warning is
    just as stale as `search:` would be and must be dropped too (real
    corpus: 189 reviews affected before this fix)."""
    supp_dir = tmp_path / "PMC9000005"
    supp_dir.mkdir()
    (supp_dir / "CD000001-SUP-01-searchStrategy.html").write_text(
        _SEARCH_HTML, encoding="utf-8"
    )

    review = ReviewDocument(
        pmcid="PMC9000005",
        tier="cc-by",
        parse_warnings=[
            "search-unpublished: no search-strategy appendix or table in the XML"
        ],
    )
    augmented = augment_with_supplementary(review, supp_dir)

    assert augmented.search_strategies
    assert not any(w.startswith("search:") for w in augmented.parse_warnings)
    assert not any(w.startswith("search-unpublished:") for w in augmented.parse_warnings)


def test_augment_with_supplementary_missing_dir_is_noop(tmp_path: Path):
    review = ReviewDocument(
        pmcid="PMC9000003",
        tier="cc-by",
        parse_warnings=["search: no line-numbered search strategies found"],
    )
    augmented = augment_with_supplementary(review, tmp_path / "does-not-exist")
    assert augmented.search_strategies == []
    assert augmented.parse_warnings == [
        "search: no line-numbered search strategies found"
    ]


def test_augment_with_supplementary_does_not_overwrite_existing_data(tmp_path: Path):
    supp_dir = tmp_path / "PMC9000004"
    supp_dir.mkdir()
    (supp_dir / "CD000001-SUP-02-characteristicsOfIncludedStudies.html").write_text(
        _CHAR_HTML, encoding="utf-8"
    )

    from cochrane_bench.schemas import CharacteristicsRow

    existing_row = CharacteristicsRow(study_id="Already Parsed 2019")
    review = ReviewDocument(
        pmcid="PMC9000004",
        tier="cc-by",
        characteristics_included=[existing_row],
    )
    augmented = augment_with_supplementary(review, supp_dir)
    assert [r.study_id for r in augmented.characteristics_included] == [
        "Already Parsed 2019"
    ]


# Small tables exercise the shared decisions through this markup front.
_TABLE_STRUCTURE_CASES = [
    ("unrecognised_query_header", '<tr><th>Database</th><th>Query</th></tr>'
     '<tr><td>MEDLINE</td><td>1 asthma</td></tr>', [("Query", ["1 asthma"])]),
    ("shared_query_rowspan", '<tr><th>Source</th><th>Search strategy</th><th>Date</th></tr>'
     '<tr><td rowspan="2">MEDLINE</td><td rowspan="2">1 asthma</td><td>May</td></tr>'
     '<tr><td>June</td></tr>', [("MEDLINE", ["1 asthma"])]),
    ("equal_query_text", '<tr><th>Source</th><th>Search strategy</th><th>Date</th></tr>'
     '<tr><td rowspan="2">MEDLINE</td><td>1 asthma</td><td>May</td></tr>'
     '<tr><td>1 asthma</td><td>June</td></tr>', [("MEDLINE", ["1 asthma", "1 asthma"])]),
    ("source_log", '<tr><th>Source</th><th>Version/Platform/url</th>'
     '<th>Date of Search</th><th>Records retrieved</th></tr>'
     '<tr><td><p>MEDLINE</p></td><td>Ovid</td><td><p>24/05/2024</p></td>'
     '<td><p>1,808</p></td></tr>', []),
    ("source_date_range", '<tr><th>Database</th><th>Anticipated dates for the search</th></tr>'
     '<tr><td>MEDLINE (Ovid)</td><td>1950 onwards</td></tr>', []),
    ("date_column", '<tr><th>Source</th><th>Date of search</th><th>Search strategy</th></tr>'
     '<tr><td>MEDLINE</td><td>12 May 2025</td><td>1 asthma</td></tr>'
     '<tr><td>CENTRAL</td><td>13 May 2025</td><td>1 wheeze</td></tr>',
     [("MEDLINE", ["1 asthma"]), ("CENTRAL", ["1 wheeze"])]),
    ("total_colspan", '<tr><th>Source</th><th>Search strategy</th><th>Hits retrieved</th></tr>'
     '<tr><td>MEDLINE</td><td>1 asthma</td><td>20</td></tr>'
     '<tr><td colspan="2">TOTAL</td><td>20</td></tr>', [("MEDLINE", ["1 asthma"])]),
    ("source_rowspan", '<tr><th>Source searched</th><th>Search strategy</th><th>Search date</th></tr>'
     '<tr><td rowspan="3">Register</td><td>asthma</td><td rowspan="3">2025</td></tr>'
     '<tr><td>wheeze</td></tr><tr><td>cough</td></tr>', [("Register", ["asthma", "wheeze", "cough"])]),
    ("equal_sources", '<tr><th>Database</th><th>Search terms:</th></tr>'
     '<tr><td>MEDLINE</td><td>asthma</td></tr><tr><td>MEDLINE</td><td>wheeze</td></tr>',
     [("MEDLINE", ["asthma", "wheeze"])]),
    ("unnumbered", '<tr><th> Name of the database </th><th> Search strategy / term </th></tr>'
     '<tr><td> Trial   registry </td><td>asthma OR wheeze</td></tr>'
     '<tr><td></td><td>cough</td></tr><tr><td>Empty</td><td></td></tr>'
     '<tr><td>Counts</td><td>123</td></tr>',
     [("Trial registry", ["asthma OR wheeze"]), ("unknown", ["cough"])]),
    ("source_only", '<tr><th>Source</th><th>Date of Search</th><th>Records retrieved</th></tr>'
     '<tr><td>MEDLINE</td><td>12 May 2025</td><td>20</td></tr>',
     []),
    ("dash_placeholders", '<tr><th>Search set</th><th>MEDLINE</th></tr>'
     '<tr><td>1</td><td>asthma</td></tr>' + ''.join(
         f'<tr><td>{i}</td><td>{dash}</td></tr>' for i, dash in enumerate(['-', '‐', '‑', '–', '—'], 2)),
     [("MEDLINE", ["1 asthma"])]),
    ("footnote_name", '<tr><th>CIDG SR<sup>1*†‡§¶#</sup> tail<sup>x</sup></th></tr>'
     '<tr><td>1 asthma<sup>2</sup></td></tr>', [("CIDG SR tail", ["1 asthma2"])]),
    ("one_row_gutter", '<tr><th>#</th><th>Searches</th><th>Results</th></tr>'
     '<tr><td>1</td><td>asthma</td><td>20</td></tr>', [("Searches", ["1 asthma"])]),
    ("one_row_without_gutter_header", '<tr><th>Search set</th><th>Searches</th><th>Results</th></tr>'
     '<tr><td>1</td><td>asthma</td><td>20</td></tr>', []),
    ("column_databases", '<tr><th>MEDLINE</th><th>CENTRAL</th></tr>'
     '<tr><td>1 asthma</td><td>1 wheeze</td></tr>'
     '<tr><td>2 cough</td><td>2 sneeze</td></tr>',
     [("MEDLINE", ["1 asthma", "2 cough"]), ("CENTRAL", ["1 wheeze", "2 sneeze"])]),
    ("gutter_colspan", '<tr><th>#</th><th>MEDLINE</th><th>CENTRAL</th><th>Results</th></tr>'
     '<tr><td>1</td><td colspan="2">asthma</td><td>20</td></tr>'
     '<tr><td>2</td><td>wheeze</td><td>cough</td><td>30</td></tr>',
     [("MEDLINE", ["1 asthma", "2 wheeze"]), ("CENTRAL", ["2 cough"])]),
    ("column_rowspan", '<tr><th>MEDLINE</th><th>CENTRAL</th></tr>'
     '<tr><td rowspan="2">1 asthma</td><td>1 cough</td></tr>'
     '<tr><td>2 wheeze</td></tr>',
     [("MEDLINE", ["1 asthma"]), ("CENTRAL", ["1 cough", "2 wheeze"])]),
    ("invalid_spans", '<tr><th>Source</th><th>Strategies</th></tr>'
     '<tr><td rowspan="bad" colspan="0">MEDLINE</td><td rowspan="-2" colspan="1.5">asthma</td></tr>',
     [("MEDLINE", ["asthma"])]),
    ("gutter_rowspan", '<tr><th>#</th><th>MEDLINE</th></tr>'
     '<tr><td>1</td><td rowspan="2">asthma</td></tr><tr><td>2</td></tr>',
     [("MEDLINE", ["1 asthma"])]),
    ("source_first_line", '<tr><th>Source</th><th>Search terms</th></tr>'
     '<tr><td>1. MEDLINE<br/>Date of search: May</td><td>asthma</td></tr>'
     '<tr><td>2) MEDLINE<br/>Another date</td><td>wheeze</td></tr>'
     '<tr><td>CENTRAL</td><td>cough</td></tr><tr><td>MEDLINE</td><td>fever</td></tr>',
     [("MEDLINE", ["asthma", "wheeze"]), ("CENTRAL", ["cough"]), ("MEDLINE", ["fever"])]),
    ("footnote_list", '<tr><th>MEDLINE<sup>1,2</sup> tail<sup>AB</sup></th></tr>'
     '<tr><td>1 asthma</td></tr>', [("MEDLINE tail AB", ["1 asthma"])]),
    ("numbered_sources_only", '<tr><th>Source</th><th>Version</th></tr>'
     '<tr><td>1</td><td>Online</td></tr><tr><td>2</td><td>Print</td></tr>', []),
    # Same matrix-with-repeated-heading-row shape as test_cochrane_xml.py's
    # "band_matrix" case, through the HTML front end -- the two fronts
    # share the same pure-text core (_strategies_from_table_rows), so this
    # exercises it via lxml cell construction instead of ElementTree.
    ("band_matrix",
     '<tr><td>CENTRAL</td><td>ENT Register</td><td>MEDLINE</td></tr>'
     '<tr><td>1 central</td><td>1 ent</td><td>1 medline</td></tr>'
     '<tr><td><b>Embase</b></td><td><b>Web of Science</b></td><td><b>Trial Registries</b></td></tr>'
     '<tr><td>1 embase</td><td>1 wos</td><td>Meniere*</td></tr>',
     [("CENTRAL", ["1 central"]), ("ENT Register", ["1 ent"]), ("MEDLINE", ["1 medline"]),
      ("Embase", ["1 embase"]), ("Web of Science", ["1 wos"]),
      ("Trial Registries", ["Meniere*"])]),
    ("band_matrix_column_without_query_syntax_dropped",
     '<tr><td>CENTRAL</td><td>ENT Register</td><td>MEDLINE</td></tr>'
     '<tr><td>1 central</td><td>1 ent</td><td>1 medline</td></tr>'
     '<tr><td><b>Embase</b></td><td><b>Web of Science</b></td><td><b>Trial Registries</b></td></tr>'
     '<tr><td>1 embase</td><td>1 wos</td><td>see the clinical trial register</td></tr>',
     [("CENTRAL", ["1 central"]), ("ENT Register", ["1 ent"]), ("MEDLINE", ["1 medline"]),
      ("Embase", ["1 embase"]), ("Web of Science", ["1 wos"])]),
    ("band_matrix_rowspan",
     '<tr><td>MEDLINE</td><td>CENTRAL</td></tr>'
     '<tr><td rowspan="2">1 asthma</td><td>1 cough</td></tr>'
     '<tr><td>2 wheeze</td></tr>'
     '<tr><td><b>Embase</b></td><td><b>Web of Science</b></td></tr>'
     '<tr><td>1 embase</td><td rowspan="2">1 wos</td></tr>'
     '<tr><td>2 embase</td></tr>',
     [("MEDLINE", ["1 asthma"]), ("CENTRAL", ["1 cough", "2 wheeze"]),
      ("Embase", ["1 embase", "2 embase"]), ("Web of Science", ["1 wos"])]),
    ("column_databases_unnumbered_column_dropped",
     '<tr><th>MEDLINE</th><th>Trial Registries</th></tr>'
     '<tr><td>1 asthma</td><td>ClinicalTrials.gov search</td></tr>'
     '<tr><td>2 wheeze</td><td>WHO ICTRP</td></tr>',
     [("MEDLINE", ["1 asthma", "2 wheeze"])]),
    # Real-corpus regression (PMC10467022), through the HTML front end --
    # see test_cochrane_xml.py's identical case for the full explanation.
    ("single_column_prose_rows_not_repeated_headers",
     '<tr><td>ClinicalTrials.gov, NIH</td></tr>'
     '<tr><td>Advanced search</td></tr>'
     '<tr><td>1.</td></tr>'
     '<tr><td>community health worker (in Intervention)</td></tr>'
     '<tr><td>AND</td></tr>'
     '<tr><td>wasting (in Other terms)</td></tr>'
     '<tr><td>2.</td></tr>'
     '<tr><td>traditional birth attendant (in Intervention)</td></tr>',
     [("ClinicalTrials.gov, NIH", [
         "Advanced search", "1.", "community health worker (in Intervention)",
         "AND", "wasting (in Other terms)", "2.",
         "traditional birth attendant (in Intervention)",
     ])]),
    ("matrix_like_row_without_bold_is_not_a_header",
     '<tr><td><b>MEDLINE</b></td><td><b>CENTRAL</b></td></tr>'
     '<tr><td>1 asthma</td><td>1 wheeze</td></tr>'
     '<tr><td>Embase</td><td>Web of Science</td></tr>'
     '<tr><td>2 cough</td><td>2 sneeze</td></tr>',
     [("MEDLINE", ["1 asthma", "Embase", "2 cough"]),
      ("CENTRAL", ["1 wheeze", "Web of Science", "2 sneeze"])]),
    # See test_cochrane_xml.py's identical cases for the full explanation.
    ("band_matrix_gutter_column",
     '<tr><td></td><td>CENTRAL</td><td></td><td>Embase</td></tr>'
     '<tr><td>#1</td><td>1 asthma</td><td>#1</td><td>1 embase</td></tr>'
     '<tr><td></td><td><b>MEDLINE</b></td><td></td><td><b>Web of Science</b></td></tr>'
     '<tr><td>1</td><td>1 medline</td><td>1</td><td>1 wos</td></tr>',
     [("CENTRAL", ["1 asthma"]), ("Embase", ["1 embase"]),
      ("MEDLINE", ["1 medline"]), ("Web of Science", ["1 wos"])]),
    ("single_name_per_row_header_bands_when_its_column_is_not_the_gutter",
     '<tr><td></td><td>CENTRAL</td></tr>'
     '<tr><td>#1</td><td>MeSH descriptor: [X]</td></tr>'
     '<tr><td>#2</td><td>#1 and #2</td></tr>'
     '<tr><td></td><td><b>Embase</b></td></tr>'
     '<tr><td>1</td><td>exp X/</td></tr>',
     [("CENTRAL", ["MeSH descriptor: [X]", "#1 and #2"]), ("Embase", ["exp X/"])]),
    ("single_name_heading_in_gutter_column_does_not_band_read",
     '<tr><td>#</td><td>Query</td><td>Results</td></tr>'
     '<tr><td colspan="3"><b>Concept 1: diabetes</b></td></tr>'
     '<tr><td>1</td><td>exp Diabetes Mellitus/</td><td>542298</td></tr>'
     '<tr><td>2</td><td>diabet*.tw.</td><td>844774</td></tr>'
     '<tr><td colspan="3"><b>Concept 2: other terms</b></td></tr>'
     '<tr><td>3</td><td>Cause of Death/</td><td>55988</td></tr>'
     '<tr><td>4</td><td>(heat adj3 death*).tw.</td><td>843</td></tr>',
     []),
    # PMC11975193's "WHO Global Health Library" sub-table: a repeating
    # "Operator | Search terms | Field" column-label header, structurally
    # identical in shape to a genuine matrix header (bold, non-search-line
    # text) but neither "Operator" nor "Field" is a database name
    # (_COLUMN_LABEL_WORDS) -- _is_database_name_row must reject the row
    # (0 qualifying cells: "Search terms" is also excluded, via
    # _GENERIC_TABLE_DB_HEADERS) and the whole table falls through to the
    # plain per-column pass, which itself drops every column here since
    # none has an is_search_line line.
    ("column_label_header_row_does_not_band_read",
     '<tr><td><b>Operator</b></td><td><b>Search terms</b></td><td><b>Field</b></td></tr>'
     '<tr><td></td><td>(cell phones OR smartphone)</td><td>Title, abstract, subject</td></tr>'
     '<tr><td>AND</td><td>(register OR registry)</td><td>Title, abstract, subject</td></tr>'
     '<tr><td><b>Operator</b></td><td><b>Search terms</b></td><td><b>Field</b></td></tr>'
     '<tr><td></td><td>(cell phones OR smartphone)</td><td>Title, abstract, subject</td></tr>',
     []),
    # Real crash: an HTML comment sitting before a bold heading cell used
    # to make _cell_is_fully_bold's recursion call local_name() on the
    # comment node itself -- lxml gives a comment a callable .tag, not a
    # string, so that raised AttributeError and took
    # down the whole review's Task 1 extraction. Same shape as
    # "band_matrix" above, with a comment inserted right before the first
    # cell of the repeated heading row; the table must still band-read
    # exactly as it would without the comment.
    ("band_matrix_header_cell_with_comment_does_not_crash",
     '<tr><td>CENTRAL</td><td>ENT Register</td><td>MEDLINE</td></tr>'
     '<tr><td>1 central</td><td>1 ent</td><td>1 medline</td></tr>'
     '<tr><td><!-- note --><b>Embase</b></td><td><b>Web of Science</b></td><td><b>Trial Registries</b></td></tr>'
     '<tr><td>1 embase</td><td>1 wos</td><td>Meniere*</td></tr>',
     [("CENTRAL", ["1 central"]), ("ENT Register", ["1 ent"]), ("MEDLINE", ["1 medline"]),
      ("Embase", ["1 embase"]), ("Web of Science", ["1 wos"]),
      ("Trial Registries", ["Meniere*"])]),
]


@pytest.mark.parametrize("case,rows,expected", _TABLE_STRUCTURE_CASES, ids=[c[0] for c in _TABLE_STRUCTURE_CASES])
def test_table_structure(case, rows, expected):
    strategies = _strategies_from_html_table(lxml_html.fromstring("<table>" + rows + "</table>"))
    assert [(s.database, s.lines) for s in strategies] == expected
    assert all(s.raw_text == "\n".join(s.lines) for s in strategies)


@pytest.mark.parametrize("html,expected", [
    ("<td><!-- note --><b>MEDLINE</b></td>", True),
    ("<td><!-- note -->MEDLINE</td>", False),
    ("<td><b>MEDLINE</b><!-- note --></td>", True),
    ("<td><b>MEDLINE<!-- inline --></b></td>", True),
])
def test_cell_is_fully_bold_skips_comment_nodes(html, expected):
    """Regression test for a real crash: a comment child's ``.tag`` is a
    callable in lxml, not a string, so :func:`_cell_is_fully_bold`'s
    recursion must never call :func:`local_name` on it directly -- it
    must be excluded
    from the tag-based walk the same way
    ``_elem_text_with_breaks``/``_table_cell_name_text`` already exclude a
    comment/processing-instruction child, while the comment's own
    ``.tail`` (real surrounding cell text) still counts toward whether the
    cell is fully bold."""
    from cochrane_bench.data_io.cochrane_xml import _cell_is_fully_bold

    cell = lxml_html.fromstring(html)
    assert _cell_is_fully_bold(cell, bold_tag="b") is expected


def test_html_keeps_unnumbered_table_strategy():
    strategies = parse_search_strategy_html(
        '<html><body><table><tr><th>Source</th><th>Search terms</th></tr>'
        '<tr><td>Registry</td><td>asthma</td></tr></table></body></html>'
    )
    assert [(s.database, s.lines) for s in strategies] == [("Registry", ["asthma"])]


@pytest.mark.parametrize("label", [
    "Strategy:", "STRATEGIES", "Term", "Terms:", "Query", "Queries", "String",
    "Search strategy:", "Search terms", "Search", "Search 1", "Search 2 (top-up search)",
])
@pytest.mark.parametrize("separator", ["<br/>", "</p><p><b>"])
def test_html_generic_label_flushes_under_same_database(label, separator):
    end = '</b>' if '<b>' in separator else ''
    strategies = parse_search_strategy_html(
        '<html><body><h3>MEDLINE (Ovid)</h3><p>1 asthma' + separator + label + end
        + '<br/>2 wheeze</p></body></html>'
    )
    assert [(s.database, s.lines) for s in strategies] == [
        ("MEDLINE (Ovid)", ["1 asthma"]), ("MEDLINE (Ovid)", ["2 wheeze"])
    ]


def test_html_ebsco_lines_and_date_notes():
    strategies = parse_search_strategy_html(
        '<html><body><p>Database: CINAHL<br/>Date search conducted: May 2025<br/>'
        'Date of search: May 2025<br/>Strategy:<br/>S1 TI tuberculosis<br/>'
        'S2 (MH "Accidental Falls") (26,774)</p></body></html>'
    )
    assert [(s.database, len(s.lines)) for s in strategies] == [("CINAHL", 2)]


@pytest.mark.parametrize("tag", ["h1", "h2", "h3"])
@pytest.mark.parametrize("heading", ["References", " REFERENCES: "])
def test_html_stops_at_references(tag, heading):
    strategies = parse_search_strategy_html(
        '<html><body><h3>MEDLINE</h3><p>1 asthma</p>'
        f'<{tag}>{heading}</{tag}><p>1. Author citation</p>'
        '<h3>Later</h3><p>1 later text</p></body></html>'
    )
    assert [(s.database, s.lines) for s in strategies] == [("MEDLINE", ["1 asthma"])]




@pytest.mark.parametrize("noise", [
    "The following search was performed using the specified search interface.",
    "Top of Form", "Bottom of Form", "[750]", "(1,042)",
])
def test_html_walk_ignores_prose_and_form_artifacts(noise):
    strategies = parse_search_strategy_html(
        '<html><body><p>MEDLINE<br/>1 asthma<br/>' + noise
        + '<br/>2 cough<br/>Embase<br/>1 wheeze</p></body></html>'
    )
    assert [(s.database, s.lines) for s in strategies] == [
        ("MEDLINE", ["1 asthma", "2 cough"]), ("Embase", ["1 wheeze"])
    ]


def test_html_source_log_descendants_are_skipped():
    strategies = parse_search_strategy_html(
        '<html><body><p>MEDLINE<br/>1 asthma</p>'
        '<table><tr><th>Source</th><th>Results</th></tr>'
        '<tr><td><p>Register</p><p>1 irrelevant entry</p></td><td><p>750</p></td></tr></table>'
        '<p>2 cough</p></body></html>'
    )
    assert [(s.database, s.lines) for s in strategies] == [("MEDLINE", ["1 asthma", "2 cough"])]


@pytest.mark.parametrize("separator", ["<br/>", "</p><p>"])
def test_html_ebsco_run_metadata_ignored(separator):
    segments = ["Database: CINAHL", "S1 TI asthma", "Interface - EBSCOhost Lantern Catalogue",
                "Search Screen – Expert Search", "Database ‐ CINAHL Lantern Edition 982",
                "Search modes ‐ Boolean/Phrase", "Limiters - Published Date: 2016",
                "Expanders - Related words", "S2 S1 OR cough", "Database: MEDLINE", "1 wheeze"]
    strategies = parse_search_strategy_html('<html><body><p>' + separator.join(segments) + '</p></body></html>')
    assert [(s.database, s.lines) for s in strategies] == [
        ("CINAHL", ["S1 TI asthma", "S2 S1 OR cough"]), ("MEDLINE", ["1 wheeze"])
    ]


def test_html_headerless_ebsco_options_column_skipped():
    strategies = parse_search_strategy_html(
        '<html><body><p>CINAHL</p><table>'
        '<tr><td>S1</td><td>(MH "Coronavirus+")</td><td>Search modes ‐ Boolean/Phrase</td><td>(1,042)</td></tr>'
        '<tr><td>S2</td><td>TI asthma</td><td>Search modes ‐ Boolean/Phrase</td><td>[750]</td></tr>'
        '</table></body></html>'
    )
    assert [(s.database, s.lines) for s in strategies] == [("CINAHL", ['S1 (MH "Coronavirus+")', "S2 TI asthma"])]



@pytest.mark.parametrize("case,rows,expected", _TABLE_STRUCTURE_CASES[:4], ids=[c[0] for c in _TABLE_STRUCTURE_CASES[:4]])
def test_html_source_table_walk(case, rows, expected):
    if case == "unrecognised_query_header":
        expected = [("MEDLINE", ["1 asthma"])]
    strategies = parse_search_strategy_html(
        "<html><body><h3>MEDLINE</h3><table>" + rows + "</table></body></html>"
    )
    assert [(s.database, s.lines) for s in strategies] == expected


def test_html_wos_run_settings_merge_br_separated():
    """Real corpus shape (PMC8890130-style 2024+ export): a WoS run-settings
    line ("Indexes=...Timespan=...") alternates with numbered query lines
    inside one <br>-separated <p> blob -- it must not split the strategy or
    become its recorded database name."""
    html = (
        "<html><body>"
        "<h1>Search strategies</h1>"
        "<p>Web of Science 19 October 2017<br>"
        "# 1 TOPIC: (fake)<br>"
        "Indexes=SCI‐EXPANDED, SSCI, CPCI‐S Timespan=1980‐2016<br>"
        "# 2 TOPIC: (sham)<br>"
        "Databases=SCI‐EXPANDED Timespan=1980‐2020<br>"
        "# 3 #1 OR #2</p>"
        "</body></html>"
    )
    strategies = {s.database: s for s in parse_search_strategy_html(html)}
    assert set(strategies) == {"Web of Science 19 October 2017"}
    assert strategies["Web of Science 19 October 2017"].lines == [
        "# 1 TOPIC: (fake)", "# 2 TOPIC: (sham)", "# 3 #1 OR #2",
    ]


def test_html_wos_settings_line_right_after_heading_tag_is_skipped():
    """Real corpus shape (PMC12853414): a WoS run-settings line is the VERY
    FIRST <p> under a genuine WoS <h3> heading, before any query line --
    it must be skipped as metadata, not treated as a new heading (which
    would steal the following numbered lines away from the real "6
    Lantern Citation Index..." heading and rename the strategy after the
    settings text instead)."""
    html = (
        "<html><body>"
        "<h1>Search strategies</h1>"
        "<h3>6 Lantern Citation Index and Glimmer Lantern Citation Index (Web of Science)</h3>"
        "<p>Indexes=SCI‐EXPANDED, SSCI Timespan=2016‐Current</p>"
        "<p>#27 #5 AND #24 AND #25</p>"
        "<p>#26 #5 AND #24 AND #25</p>"
        "</body></html>"
    )
    strategies = {s.database: s for s in parse_search_strategy_html(html)}
    assert set(strategies) == {
        "6 Lantern Citation Index and Glimmer Lantern Citation Index (Web of Science)"
    }
    assert strategies[
        "6 Lantern Citation Index and Glimmer Lantern Citation Index (Web of Science)"
    ].lines == ["#27 #5 AND #24 AND #25", "#26 #5 AND #24 AND #25"]


def test_html_wos_settings_line_after_unrelated_heading_becomes_new_heading():
    """Negative companion to the above: when the WoS settings line instead
    follows unrelated (non-WoS) content with no genuine WoS heading in
    between, it must become its own new heading rather than being absorbed
    -- mirrors cochrane_xml's
    test_wos_settings_line_after_unrelated_strategy_becomes_new_heading."""
    html = (
        "<html><body>"
        "<h1>Search strategies</h1>"
        "<h3>Embase 1947‐Present, updated daily</h3>"
        "<p>18 (fake or sham).mp.</p>"
        "<p>19 9 and 18</p>"
        "<p>Indexes=SCI‐EXPANDED, SSCI, CPCI‐S, CPCI‐SSH (Web of Science)</p>"
        "<p># 1 TOPIC: (fake)</p>"
        "</body></html>"
    )
    strategies = {s.database: s for s in parse_search_strategy_html(html)}
    assert set(strategies) == {
        "Embase 1947‐Present, updated daily",
        "Indexes=SCI‐EXPANDED, SSCI, CPCI‐S, CPCI‐SSH (Web of Science)",
    }
    assert strategies["Embase 1947‐Present, updated daily"].lines == [
        "18 (fake or sham).mp.", "19 9 and 18",
    ]
    assert strategies["Indexes=SCI‐EXPANDED, SSCI, CPCI‐S, CPCI‐SSH (Web of Science)"].lines == [
        "# 1 TOPIC: (fake)",
    ]


def test_html_bare_date_heading_tag_does_not_steal_heading():
    """A CENTRAL issue label rendered as its own <h2> tag (rather than a
    <p>) must not replace the real preceding database heading."""
    html = (
        "<html><body>"
        "<h1>Search strategies</h1>"
        "<h2>Cochrane Central Register of Controlled Trials</h2>"
        "<h2>Issue 3 of 12, March 2024</h2>"
        "<p>#1 asthma</p>"
        "<p>#2 wheeze</p>"
        "</body></html>"
    )
    strategies = {s.database: s for s in parse_search_strategy_html(html)}
    assert set(strategies) == {"Cochrane Central Register of Controlled Trials"}
    assert strategies["Cochrane Central Register of Controlled Trials"].lines == [
        "#1 asthma", "#2 wheeze",
    ]
