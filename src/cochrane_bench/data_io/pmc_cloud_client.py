"""PMC Cloud Service (AWS S3) client for per-article OA files.

NCBI retired the legacy FTP ``oa_package`` tgz distribution in 2026: the files
were moved under ``/deprecated/`` on 2026-04-13 and are removed entirely in
2026-08 (NLM Technical Bulletin Jan-Feb 2026; see docs/report20260708.md §9.1).
The ``oa.fcgi`` service still emits the dead FTP ``tgz_url``, so anything that
followed that link -- our OA-package Supplementary Material fetch -- had to be
migrated.

The replacement is the anonymous, versioned S3 bucket ``pmc-oa-opendata``.
Each article *version* is its own key prefix (``PMC12994130.1/``) holding the
JATS XML, media, and -- for 2024+ Cochrane reviews -- the "Supplementary
Material" HTML files (Characteristics-of-studies tables, search-strategy
appendix) as individual objects. There is no tar bundle to fetch or extract.

Because the bucket is public (``--no-sign-request`` in AWS CLI terms), we hit
its REST ``ListObjectsV2`` + object-GET endpoints directly with ``requests``:
no ``ftplib``/``tar`` and no ``boto3``/credentials.
"""

from __future__ import annotations

import logging
import os
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# Public bucket, us-east-1, anonymous access (https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/).
S3_BASE_URL = "https://pmc-oa-opendata.s3.amazonaws.com"
_S3_NS = "http://s3.amazonaws.com/doc/2006-03-01/"

_USER_AGENT = "cochrane-bench/0.1 (https://github.com/youkiti/cochrane-bench)"

# Cochrane Supplementary Material objects are named e.g.
# ``CD016058-SUP-02-characteristicsOfIncludedStudies.html``. Only the HTML
# exports feed cochrane_supplementary_html; skip the sibling data-package zips,
# figures, PDF, and the JATS XML/txt/json we already fetch via EFetch.
_SUPPLEMENTARY_SUFFIX = ".html"
_SUPPLEMENTARY_MARKER = "-sup-"

# RevMan-generated "data package" zip, e.g.
# ``CD010216-SUP-07-dataPackage.zip``. Externalizes the included/excluded
# study reference lists (with PMID/DOI-bearing citation metadata) for
# 2024-2026-era reviews whose JATS XML carries no categorized ref-list at
# all -- see cochrane_data_package.py for the offline parse+join stage that
# consumes it. Filtered by suffix only (case-insensitive); the CD-id prefix
# and "-SUP-NN-" numbering both vary per review.
_DATA_PACKAGE_SUFFIX = "-datapackage.zip"

# Terminal "checked, no data package exists" marker written into a review's
# pmc_supplementary/{pmcid}/ dir. Needed because presence-of-file resume
# cannot represent "we looked and there isn't one" -- without this, a review
# with no package would re-hit S3 on every single fetch-data-packages run.
NO_DATA_PACKAGE_SENTINEL = ".no_data_package"


def _q(field: str) -> str:
    """Namespace-qualify an S3 ListBucketResult element name."""
    return f"{{{_S3_NS}}}{field}"


def _s3_list(
    prefix: str,
    session: requests.Session,
    delimiter: Optional[str] = None,
    api_delay: float = 0.0,
    timeout: int = 60,
) -> tuple[list[str], list[str]]:
    """Anonymous S3 ``ListObjectsV2`` for ``prefix``, following continuation
    tokens. Returns ``(keys, common_prefixes)``."""
    keys: list[str] = []
    prefixes: list[str] = []
    token: Optional[str] = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if delimiter:
            params["delimiter"] = delimiter
        if token:
            params["continuation-token"] = token
        if api_delay:
            time.sleep(api_delay)
        resp = session.get(f"{S3_BASE_URL}/", params=params, timeout=timeout)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        for contents in root.findall(_q("Contents")):
            key = contents.findtext(_q("Key"))
            if key:
                keys.append(key)
        for common in root.findall(_q("CommonPrefixes")):
            pfx = common.findtext(_q("Prefix"))
            if pfx:
                prefixes.append(pfx)
        truncated = (root.findtext(_q("IsTruncated")) or "").lower() == "true"
        token = root.findtext(_q("NextContinuationToken"))
        if not truncated or not token:
            break
    return keys, prefixes


def _version_of(prefix: str) -> int:
    """``"PMC12994130.3/"`` -> ``3``; unparseable -> ``-1`` (sorts last)."""
    stem = prefix.rstrip("/").rsplit(".", 1)
    if len(stem) != 2 or not stem[1].isdigit():
        return -1
    return int(stem[1])


def resolve_latest_prefix(
    pmcid: str,
    session: requests.Session,
    api_delay: float = 0.0,
) -> Optional[str]:
    """Return the highest-version S3 key prefix for ``pmcid`` (e.g.
    ``"PMC12994130.1/"``), or ``None`` if the article is not in the bucket."""
    _, prefixes = _s3_list(
        f"{pmcid}.", session, delimiter="/", api_delay=api_delay
    )
    if not prefixes:
        return None
    return max(prefixes, key=_version_of)


def list_supplementary_keys(
    prefix: str,
    session: requests.Session,
    api_delay: float = 0.0,
) -> list[str]:
    """List the ``*-SUP-*.html`` object keys under an article version prefix."""
    keys, _ = _s3_list(prefix, session, api_delay=api_delay)
    return [
        k
        for k in keys
        if k.lower().endswith(_SUPPLEMENTARY_SUFFIX)
        and _SUPPLEMENTARY_MARKER in k.lower()
    ]


def list_data_package_keys(
    prefix: str,
    session: requests.Session,
    api_delay: float = 0.0,
) -> list[str]:
    """List the ``*-dataPackage.zip`` object key(s) under an article version
    prefix (there is at most one per review). Sibling of
    :func:`list_supplementary_keys`; deliberately independent of it and of
    ``_SUPPLEMENTARY_SUFFIX``/``_SUPPLEMENTARY_MARKER`` -- those must keep
    filtering data-package zips OUT of the Supplementary Material HTML list."""
    keys, _ = _s3_list(prefix, session, api_delay=api_delay)
    return [k for k in keys if k.lower().endswith(_DATA_PACKAGE_SUFFIX)]


def find_cached_data_package_zip(dest_dir: Path) -> Optional[Path]:
    """Return an already-downloaded ``*-dataPackage.zip`` in ``dest_dir``, if
    any (case-insensitive suffix match, mirroring :func:`list_data_package_keys`).
    Used both by :func:`fetch_data_package`'s resume check and by callers that
    need to know the pre-fetch cache state (e.g. the CLI summary table)."""
    if not dest_dir.is_dir():
        return None
    for path in sorted(dest_dir.iterdir()):
        if path.is_file() and path.name.lower().endswith(_DATA_PACKAGE_SUFFIX):
            return path
    return None


def fetch_data_package(
    pmcid: str,
    dest_dir: Path,
    session: Optional[requests.Session] = None,
    api_delay: float = 0.0,
    resume: bool = True,
    timeout: int = 120,
) -> Optional[Path]:
    """Download an article's RevMan data-package zip from S3 into ``dest_dir``.

    Returns the local zip path, or ``None`` if the review genuinely has no
    data package. Deliberately its own standalone call path -- NOT threaded
    through :func:`fetch_supplementary_files` / ``build_corpus._ensure_parsed``
    / ``reparse_one``, all of which short-circuit as soon as a review's
    ``parsed/{pmcid}.json`` already exists, so a flag added there would
    silently never fire for an already-parsed review.

    Resume semantics deliberately distinguish two different terminal states,
    both zero-network on a re-run:
      * a cached zip already in ``dest_dir`` -- "we have it".
      * a :data:`NO_DATA_PACKAGE_SENTINEL` file already in ``dest_dir`` --
        "we checked and there isn't one". Without this, a review with no
        package would re-query S3 on every single run forever.

    A freshly downloaded file is validated with :func:`zipfile.is_zipfile`
    before being atomically moved into place, so a truncated/corrupt download
    can never later be mistaken for complete by the resume check above.
    """
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", _USER_AGENT)

    sentinel_path = dest_dir / NO_DATA_PACKAGE_SENTINEL
    if resume:
        cached = find_cached_data_package_zip(dest_dir)
        if cached is not None:
            return cached
        if sentinel_path.exists():
            return None

    prefix = resolve_latest_prefix(pmcid, sess, api_delay=api_delay)
    keys = list_data_package_keys(prefix, sess, api_delay=api_delay) if prefix else []
    if not keys:
        logger.info("no data package for %s", pmcid)
        dest_dir.mkdir(parents=True, exist_ok=True)
        sentinel_path.write_text("", encoding="utf-8")
        return None

    key = keys[0]
    dest_dir.mkdir(parents=True, exist_ok=True)
    final_path = dest_dir / Path(key).name
    tmp_path = dest_dir / (Path(key).name + ".part")
    if api_delay:
        time.sleep(api_delay)
    resp = sess.get(f"{S3_BASE_URL}/{key}", timeout=timeout)
    resp.raise_for_status()
    tmp_path.write_bytes(resp.content)
    if not zipfile.is_zipfile(tmp_path):
        tmp_path.unlink(missing_ok=True)  # never leave a corrupt file resume could mistake for complete
        raise ValueError(f"downloaded data package for {pmcid} ({key}) is not a valid zip")
    os.replace(tmp_path, final_path)  # atomic within dest_dir
    return final_path


def fetch_supplementary_files(
    pmcid: str,
    dest_dir: Path,
    session: Optional[requests.Session] = None,
    api_delay: float = 0.0,
    resume: bool = True,
    timeout: int = 120,
) -> list[Path]:
    """Download an article's Supplementary Material HTML files from S3 into
    ``dest_dir`` (one directory per PMCID). Returns the local paths written.

    Re-fetch guard: with ``resume=True`` a non-empty ``dest_dir`` is treated as
    already fetched and returned as-is without hitting the network. Individual
    files are flushed as they arrive, so an interrupted run resumes cleanly.
    Returns ``[]`` when the article has no such files (e.g. an older review
    whose tables live in the JATS body, or one absent from the OA bucket)."""
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", _USER_AGENT)

    if resume and dest_dir.is_dir():
        existing = sorted(dest_dir.glob("*.html"))
        if existing:
            return existing

    prefix = resolve_latest_prefix(pmcid, sess, api_delay=api_delay)
    if prefix is None:
        logger.info("no S3 OA prefix for %s", pmcid)
        return []

    keys = list_supplementary_keys(prefix, sess, api_delay=api_delay)
    if not keys:
        logger.info("no supplementary HTML under %s", prefix)
        return []

    dest_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for key in keys:
        out_path = dest_dir / Path(key).name
        if resume and out_path.exists():
            written.append(out_path)
            continue
        if api_delay:
            time.sleep(api_delay)
        resp = sess.get(f"{S3_BASE_URL}/{key}", timeout=timeout)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)  # incremental flush
        written.append(out_path)
    return written
