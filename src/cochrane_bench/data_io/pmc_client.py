"""PMC full-text (JATS) fetch + shared XML helpers.

Adapted from upstream ``pmc_client.py`` but with the browser/Selenium HTML
fallback removed: Cochrane reviews are always available as PMC OA JATS XML via
EFetch, so a plain HTTP fetch is enough.

The text-extraction helpers here (``extract_text``, ``remove_noise_elements``,
title matching) are also imported by ``cochrane_xml.py``.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from typing import Iterable, Optional

import requests

from cochrane_bench.text_utils import normalize_whitespace

EFETCH_PMC_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

_USER_AGENT = "cochrane-bench/0.1 (https://github.com/youkiti/cochrane-bench)"

# Tags whose text is noise when extracting section prose. Not stripped when the
# caller is specifically walking tables (Characteristics parsing).
_NOISE_TAGS = {"fig", "graphic", "inline-graphic", "table-wrap", "disp-formula"}


def _numeric_pmcid(pmcid: str) -> str:
    """"PMC12994130" -> "12994130" (EFetch wants the bare number)."""
    return re.sub(r"(?i)^pmc", "", pmcid.strip())


def fetch_pmc_xml(
    pmcid: str,
    email: str,
    api_key: Optional[str] = None,
    api_delay: float = 0.34,
    timeout: int = 60,
    session: Optional[requests.Session] = None,
) -> str:
    """Fetch one review's JATS XML from PMC via EFetch (db=pmc)."""
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", _USER_AGENT)
    params = {
        "tool": "cochrane-bench",
        "email": email,
        "db": "pmc",
        "id": _numeric_pmcid(pmcid),
        "rettype": "xml",
        "retmode": "xml",
    }
    if api_key:
        params["api_key"] = api_key
    time.sleep(api_delay)
    resp = sess.get(EFETCH_PMC_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.text


# ---------------------------------------------------------------------------
# Shared JATS helpers
# ---------------------------------------------------------------------------
def remove_noise_elements(elem: ET.Element) -> None:
    """In-place removal of figure/table/formula subtrees for prose extraction."""
    for parent in elem.iter():
        for child in list(parent):
            tag = child.tag.split("}")[-1]
            if tag in _NOISE_TAGS:
                parent.remove(child)


def extract_text(elem: Optional[ET.Element], strip_noise: bool = False) -> str:
    """Extract normalized text from an element.

    Each ``<break/>`` (matched by local name, regardless of namespace) emits
    a space before its tail text. Other tags add no separators; existing text
    and whitespace are preserved until the final whitespace normalization.
    When ``strip_noise`` is set, figure/table subtrees are dropped first (used
    for prose sections, not for table parsing).
    """
    if elem is None:
        return ""
    if strip_noise:
        # Work on a copy so the caller's tree is untouched.
        import copy

        elem = copy.deepcopy(elem)
        remove_noise_elements(elem)
    def text_parts(node: ET.Element) -> Iterable[str]:
        if not isinstance(node.tag, str):
            yield from node.itertext()
            return
        if local_name(node) == "break":
            yield " "
        if node.text:
            yield node.text
        for child in node:
            yield from text_parts(child)
            if child.tail:
                yield child.tail

    return normalize_whitespace("".join(text_parts(elem)))


def local_name(elem: ET.Element) -> str:
    """Namespace-insensitive tag name."""
    return elem.tag.split("}")[-1]


def iter_local(elem: ET.Element, name: str) -> Iterable[ET.Element]:
    """Iterate descendants whose local tag name matches (namespace-insensitive)."""
    for e in elem.iter():
        if local_name(e) == name:
            yield e


def find_body(root: ET.Element) -> Optional[ET.Element]:
    """Locate the <body> element regardless of namespace/wrapping."""
    for e in root.iter():
        if local_name(e) == "body":
            return e
    return None
