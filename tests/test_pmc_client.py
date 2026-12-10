import xml.etree.ElementTree as ET

import pytest

from cochrane_bench.data_io.pmc_client import extract_text
from cochrane_bench.text_utils import normalize_whitespace


@pytest.mark.parametrize(
    "xml, expected",
    [
        ("<p>first<break/>second</p>", "first second"),
        (
            "<p>A<bold>first<italic><break/>second</italic><break/>third</bold>Z</p>",
            "Afirst second thirdZ",
        ),
        ('<p xmlns:j="urn:jats">first<j:break/>second</p>', "first second"),
        ("<p>first<break/><break/><break/>second</p>", "first second"),
    ],
)
def test_extract_text_break_spacing(xml, expected):
    elem = ET.fromstring(xml)
    original = ET.tostring(elem)
    assert extract_text(elem) == expected
    assert ET.tostring(elem) == original


def test_extract_text_only_breaks_add_spacing():
    elem = ET.fromstring("<p>  A<bold>B</bold><italic>C</italic><p>D</p>\n E  </p>")
    assert extract_text(elem) == normalize_whitespace("".join(elem.itertext())) == "ABCD E"
    elem.insert(1, ET.Element("break"))
    assert extract_text(elem) == "AB CD E"
