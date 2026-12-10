"""Pure rendering checks for ordinary and incomplete JATS."""

from cochrane_bench.data_io.jats_fulltext import jats_to_screening_text


def test_structured_jats():
    xml = """<article><front><article-meta><title-group><article-title>A <i>trial</i></article-title>
    </title-group><abstract><sec><title>Purpose</title><p>Abstract<break/>text.</p></sec></abstract>
    </article-meta></front><body><sec><title>Methods</title><p>First.</p><sec><title>Participants</title>
    <p>Adults.</p><sec><title>Details</title><p>More.</p></sec></sec>
    <table-wrap><label>Table 1</label><caption><p>Results</p></caption><table><tr><th>Arm</th><th>N</th></tr>
    <tr><td>A</td><td>10</td></tr></table></table-wrap>
    <fig><label>Figure 1</label><caption><p>Flow chart</p></caption><graphic>DROP GRAPHIC</graphic></fig>
    <list><list-item><p>One</p></list-item><list-item><p>Two</p></list-item></list></sec></body>
    <back><sec><title>Notes</title><ref-list><ref>SECRET REFERENCES</ref></ref-list><p>Retained.</p></sec>
    <app-group><app><title>Appendix</title><p>Extra.</p></app></app-group><fn-group><fn><p>Footnote</p></fn>
    </fn-group></back></article>"""
    text = jats_to_screening_text(xml)
    for expected in ("# A trial", "## Purpose", "Abstract text.", "# Methods", "## Participants",
                     "### Details", "Arm | N", "A | 10", "Figure 1", "Flow chart", "- One\n- Two",
                     "Appendix", "Extra.", "Footnote", "Retained."):
        assert expected in text
    assert "SECRET" not in text
    assert "DROP GRAPHIC" not in text
    assert text.index("First.") < text.index("Adults.") < text.index("Table 1")
    assert "\n\n\n" not in text


def test_missing_body_and_namespaces():
    text = jats_to_screening_text(
        '<article xmlns="urn:jats"><front><abstract><p>Abstract only.</p></abstract></front>'
        '<back><app><p>Appendix remains.</p><ref-list><ref>Hidden</ref></ref-list></app></back></article>'
    )
    assert text == "Abstract only.\n\nAppendix remains."


def test_unstructured_abstract():
    assert jats_to_screening_text(
        "<article><front><abstract>Plain abstract.</abstract></front></article>"
    ) == "Plain abstract."


def test_abstract_with_inline_mixed_content():
    text = jats_to_screening_text(
        "<article><front><abstract>We enrolled <italic>children</italic> aged 5-10 years in a randomized trial."
        "</abstract></front></article>"
    )
    assert text == "We enrolled children aged 5-10 years in a randomized trial."


def test_section_with_mixed_content_before_paragraph():
    text = jats_to_screening_text(
        "<article><body><sec>Lead text <bold>bold</bold> tail text"
        "<p>Paragraph text.</p>After paragraph.</sec></body></article>"
    )
    assert text == "Lead text\n\nbold\n\ntail text\n\nParagraph text.\n\nAfter paragraph."


def test_generic_container_with_mixed_content_before_paragraph():
    text = jats_to_screening_text(
        "<article><body><boxed-text>Box lead <italic>emphasis</italic> box tail"
        "<p>Box paragraph.</p>Box end.</boxed-text></body></article>"
    )
    assert text == "Box lead\n\nemphasis\n\nbox tail\n\nBox paragraph.\n\nBox end."


def test_table_footnotes_follow_rows():
    text = jats_to_screening_text(
        "<article><body><table-wrap><table><tr><td>Participants</td><td>10</td></tr></table>"
        "<table-wrap-foot><fn><p>*Participants could select more than one option.</p></fn>"
        "</table-wrap-foot></table-wrap></body></article>"
    )
    assert text == "Participants | 10\n\n*Participants could select more than one option."


def test_generic_leaf_text_kept():
    text = jats_to_screening_text(
        "<article><body><def-list><def-item><term>Response</term><def><p>Improvement.</p>"
        "</def></def-item></def-list><disp-formula>E = mc²</disp-formula>"
        "<statement>Statement text.</statement><preformat>Preformatted text.</preformat></body></article>"
    )
    assert text == "Response\n\nImprovement.\n\nE = mc²\n\nStatement text.\n\nPreformatted text."


def test_sub_article_content_excluded_without_main_back():
    text = jats_to_screening_text(
        "<article><body><p>Main article body.</p></body><sub-article>"
        "<front><article-title>Peer review title</article-title><abstract>Peer review abstract</abstract>"
        "</front><body><p>Peer review body.</p></body><back><p>Peer review back.</p></back>"
        "</sub-article></article>"
    )
    assert text == "Main article body."
