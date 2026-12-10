"""PMC OA Web Service client: enumerate CDSR candidates and route by license.

Phase A of the pipeline. Two stages:

1. ESearch (db=pmc) for CDSR x date-range x open-access candidate UIDs.
2. oa.fcgi per PMCID to read the authoritative ``license`` string and route
   each review into the ``cc-by`` or ``cc-by-nc`` tier.

The oa.fcgi ``license`` attribute is the *single source of truth* for tier
routing; ESearch filters only narrow the candidate set.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Optional

import requests

from cochrane_bench.schemas import OaRecord
from cochrane_bench.text_utils import extract_cochrane_id

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
OA_SERVICE_URL = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"

_USER_AGENT = "cochrane-bench/0.1 (https://github.com/youkiti/cochrane-bench)"


def classify_license_tier(license_str: str) -> Optional[str]:
    """Normalize an oa.fcgi license string to a tier.

    The only place license->tier logic lives.

    - ``"CC BY"`` (exact)         -> ``"cc-by"``
    - ``"CC BY-NC" / -SA / -ND``  -> ``"cc-by-nc"``
    - anything else               -> ``None`` (not adopted)

    >>> classify_license_tier("CC BY")
    'cc-by'
    >>> classify_license_tier("CC BY-NC-SA")
    'cc-by-nc'
    >>> classify_license_tier("CC0") is None
    True
    """
    if not license_str:
        return None
    s = " ".join(license_str.strip().upper().split())
    if s == "CC BY":
        return "cc-by"
    if s.startswith("CC BY-NC"):
        return "cc-by-nc"
    return None


def is_nd_license(license_str: str) -> bool:
    """Return whether the raw licence string contains an exact ND token."""
    if not license_str:
        return False
    parts = license_str.strip().upper().split("-")
    return "ND" in parts


def _build_candidate_term(
    date_start: str,
    date_end: str,
    journal: str,
    ccby_only: bool,
) -> str:
    filt = "cc by license" if ccby_only else "open access"
    return (
        f'"{journal}"[Journal] AND "{filt}"[filter] '
        f"AND {date_start}:{date_end}[pdat]"
    )


def _eutils_params(email: str, api_key: Optional[str]) -> dict:
    params = {"tool": "cochrane-bench", "email": email}
    if api_key:
        params["api_key"] = api_key
    return params


def search_cdsr_candidate_uids(
    date_start: str,
    date_end: str,
    email: str,
    api_key: Optional[str] = None,
    ccby_only: bool = False,
    api_delay: float = 0.34,
    journal: str = "Cochrane Database Syst Rev",
    retmax: int = 200,
    session: Optional[requests.Session] = None,
) -> list[str]:
    """Return the candidate PMC UIDs (numeric idlist) for CDSR x date-range.

    Uses the ESearch history server and pages through all results in ``retmax``
    chunks. ``ccby_only=True`` swaps the candidate filter to the BY-only
    shortcut, but final tier routing must still go through oa.fcgi.
    """
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", _USER_AGENT)
    term = _build_candidate_term(date_start, date_end, journal, ccby_only)

    base = _eutils_params(email, api_key)
    params = {
        **base,
        "db": "pmc",
        "term": term,
        "retmax": 0,
        "retmode": "json",
        "usehistory": "y",
    }
    resp = sess.get(ESEARCH_URL, params=params, timeout=60)
    resp.raise_for_status()
    result = resp.json()["esearchresult"]
    count = int(result["count"])
    webenv = result["webenv"]
    query_key = result["querykey"]

    uids: list[str] = []
    for retstart in range(0, count, retmax):
        time.sleep(api_delay)
        page_params = {
            **base,
            "db": "pmc",
            "retmode": "json",
            "WebEnv": webenv,
            "query_key": query_key,
            "retstart": retstart,
            "retmax": retmax,
        }
        page = sess.get(ESEARCH_URL, params=page_params, timeout=60)
        page.raise_for_status()
        uids.extend(page.json()["esearchresult"]["idlist"])
    return uids


def parse_oa_response(xml_text: str, pmcid: str) -> Optional[OaRecord]:
    """Parse an oa.fcgi XML response into an OaRecord (or None if unusable).

    Returns None for: OA errors (not open access), retracted articles, and any
    license that ``classify_license_tier`` does not recognise.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None

    if root.find(".//error") is not None:
        return None

    record = root.find(".//record")
    if record is None:
        return None

    license_str = (record.get("license") or "").strip()
    tier = classify_license_tier(license_str)
    if tier is None:
        return None

    retracted = (record.get("retracted") or "no").strip().lower() == "yes"
    if retracted:
        return None

    citation = (record.get("citation") or "").strip()
    tgz_url = None
    for link in record.findall("link"):
        if (link.get("format") or "").lower() == "tgz":
            tgz_url = link.get("href")
            break

    return OaRecord(
        pmcid=record.get("id") or pmcid,
        license=license_str,
        tier=tier,  # type: ignore[arg-type]
        citation=citation,
        cochrane_id=extract_cochrane_id(citation),
        tgz_url=tgz_url,
        retracted=retracted,
    )


def confirm_oa_record(
    pmcid: str,
    email: str,
    api_key: Optional[str] = None,
    api_delay: float = 0.34,
    session: Optional[requests.Session] = None,
    timeout: int = 60,
) -> Optional[OaRecord]:
    """Query oa.fcgi for one PMCID and return an OaRecord if adoptable.

    Returns None when the article is not open-access, is retracted, or carries
    a license we don't route (i.e. neither CC BY nor CC BY-NC*).
    """
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", _USER_AGENT)
    params = {**_eutils_params(email, api_key), "id": pmcid}
    time.sleep(api_delay)
    resp = sess.get(OA_SERVICE_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return parse_oa_response(resp.text, pmcid)


def uid_to_pmcid(uid: str) -> str:
    """Turn an ESearch UID ("12994130") into a PMCID ("PMC12994130")."""
    uid = uid.strip()
    return uid if uid.upper().startswith("PMC") else f"PMC{uid}"
