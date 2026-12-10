"""Resumable PMID -> PMC OA report lookup and offline study-link projection."""

from __future__ import annotations

import logging
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import parse_qs, urlsplit

import requests

from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl_atomic
from cochrane_bench.data_io.pmc_cloud_client import S3_BASE_URL, resolve_latest_prefix
from cochrane_bench.data_io.pubmed_client import _get_with_retry
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import NumericReport, NumericReportCacheRow, NumericStageCounts
from cochrane_bench.tasks.numeric_gold import read_numeric_gold, rebuild_numeric_report_links

logger = logging.getLogger(__name__)
ELINK_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
RETRY_MAX_ATTEMPTS = 5
RETRY_BACKOFF_BASE = 1.0
PAYLOAD_MAX_ATTEMPTS = 3
ELINK_MAX_CONSECUTIVE_TRANSPORT_FAILURES = 3  # then ELink requests stop for the rest of the run
ELINK_BATCH_SIZE = 50  # 200 PMIDs per request failed with ChunkedEncodingError on the live service


def safe_error(exc: Exception) -> str:
    """Request exception messages can contain credentials in their URLs."""
    if isinstance(exc, requests.RequestException):
        status = getattr(exc.response, "status_code", None)
        return type(exc).__name__ + (f" (HTTP {status})" if status is not None else "")
    return str(exc)


class ELinkPayloadError(ValueError):
    """An unusable response may be a transient server error."""


class ELinkLinksetError(ValueError):
    """A malformed individual linkset requires isolating its PMID."""


def parse_elink(payload: dict, pmids: list[str]) -> dict[str, list[str]]:
    """Require explicit, singly identified linksets; missing responses are retryable."""
    if not isinstance(payload, dict) or payload.get("error") or not isinstance(payload.get("linksets"), list):
        raise ELinkPayloadError("invalid ELink response")
    mapping = {}
    requested = set(pmids)
    for linkset in payload["linksets"]:
        if not isinstance(linkset, dict):
            raise ELinkLinksetError("invalid ELink linkset")
        if not isinstance(linkset.get("ids", []), list):
            raise ELinkLinksetError("invalid ELink IDs")
        ids = [str(value) for value in linkset.get("ids", [])]
        if linkset.get("error") or len(ids) != 1 or ids[0] not in requested or ids[0] in mapping:
            raise ELinkLinksetError("ambiguous or invalid ELink linkset")
        linked = set()
        dbs = linkset.get("linksetdbs", [])
        if not isinstance(dbs, list) or not all(isinstance(db, dict) for db in dbs):
            raise ELinkLinksetError("invalid ELink linksetdbs")
        for db in dbs:
            if db.get("linkname") == "pubmed_pmc":
                if not isinstance(db.get("links", []), list):
                    raise ELinkLinksetError("invalid ELink links")
                for value in db.get("links", []):
                    value = str(value)
                    if not value.isdigit():
                        raise ELinkLinksetError("invalid PMC ID in ELink response")
                    linked.add(f"PMC{value}")
        mapping[ids[0]] = sorted(linked)
    return mapping


def url_md5(url: str) -> str:
    return parse_qs(urlsplit(url).query).get("md5", [""])[0].lower()


def valid_media_url(url: str, pmcid: str) -> bool:
    if not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    return bool(
        parsed.scheme == "s3" and parsed.netloc == "pmc-oa-opendata"
        and re.fullmatch(rf"/{re.escape(pmcid)}\.\d+/[^/\\?%]+", parsed.path)
        and ".." not in parsed.path and not parsed.fragment
        and re.fullmatch(r"md5=[a-fA-F0-9]{32}", parsed.query)
    )


def fetch_report_metadata(pmid: str, pmcid: str, session, api_delay: float = 0.0) -> NumericReport:
    prefix = resolve_latest_prefix(pmcid, session, api_delay=api_delay)
    if prefix is None:
        return NumericReport(pmid=pmid, pmcid=pmcid)
    if not re.fullmatch(rf"{re.escape(pmcid)}\.\d+/", prefix):
        raise ValueError(f"invalid S3 prefix for {pmcid}")
    if api_delay:
        time.sleep(api_delay)
    response = session.get(f"{S3_BASE_URL}/{prefix}{prefix.rstrip('/')}.json", timeout=60)
    response.raise_for_status()
    payload = response.json()
    if (not isinstance(payload, dict) or payload.get("pmcid") != pmcid
            or not isinstance(payload.get("is_pmc_openaccess"), bool)):
        raise ValueError(f"invalid S3 metadata for {pmcid}")
    xml_url, pdf_url = payload.get("xml_url") or "", payload.get("pdf_url") or ""
    return NumericReport(
        pmid=pmid, pmcid=pmcid, is_pmc_openaccess=payload["is_pmc_openaccess"],
        license=payload.get("license_code") or "", xml_url=xml_url, pdf_url=pdf_url,
        xml_md5=url_md5(xml_url), pdf_md5=url_md5(pdf_url),
        media_urls=[url for url in payload.get("media_urls", []) if valid_media_url(url, pmcid)]
        if isinstance(payload.get("media_urls"), list) else [],
    )


def lookup_pmc_reports(
    pmids: list[str], cache_path: Path, settings: Settings, session=None, refresh: bool = False,
) -> NumericStageCounts:
    """Resolve reports with per-PMID persistence so interrupted runs resume."""
    cache = {r.pmid: r for r in read_jsonl(cache_path, NumericReportCacheRow)}
    pending = [p for p in pmids if p not in cache]
    refreshing = sorted(p for p, row in cache.items() if refresh and row.reports)
    targets = set(pmids) | set(refreshing)
    counts = NumericStageCounts(expected=len(targets), cached=len(targets) - len(pending) - len(refreshing))
    sess = session if session is not None else requests.Session()
    already_logged = set()  # PMIDs whose failure a batch- or PMID-level warning already reported

    class ThrottledSession:
        def get(self, url, **kwargs):
            time.sleep(settings.effective_api_delay)
            response = sess.get(url, **kwargs)
            status = getattr(response, "status_code", None)
            # The shared helper's status list covers only selected server errors.
            if status is not None and 500 <= status < 600:
                raise requests.HTTPError(response=response)
            return response

    stop = {"active": False, "error": "", "consecutive": 0}

    def request(batch):
        """One ELink request: (kind, value) with kind ok, linkset, payload, transport or stopped."""
        if stop["active"]:
            return "stopped", None
        params = [("dbfrom", "pubmed"), ("db", "pmc"), ("linkname", "pubmed_pmc"),
                  ("retmode", "json"), ("email", settings.pubmed_email)]
        if settings.pubmed_api_key:
            params.append(("api_key", settings.pubmed_api_key))
        params.extend(("id", pmid) for pmid in batch)
        try:
            for attempt in range(PAYLOAD_MAX_ATTEMPTS):
                response = _get_with_retry(
                    ThrottledSession(), ELINK_URL, params=params,
                    max_attempts=RETRY_MAX_ATTEMPTS, backoff_base=RETRY_BACKOFF_BASE,
                )
                response.raise_for_status()
                try:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        # An error page served with HTTP 200 is as transient as an error document.
                        raise ELinkPayloadError("ELink response is not JSON") from exc
                    mapping = parse_elink(payload, batch)
                    stop["consecutive"] = 0
                    return "ok", mapping
                except ELinkPayloadError:
                    if attempt == PAYLOAD_MAX_ATTEMPTS - 1:
                        raise
                    time.sleep(RETRY_BACKOFF_BASE * 2**attempt)
        except ELinkLinksetError as exc:
            stop["consecutive"] = 0
            return "linkset", exc
        except requests.RequestException as exc:
            # Transport/HTTP failure after the helper's retries.
            stop["consecutive"] += 1
            if stop["consecutive"] >= ELINK_MAX_CONSECUTIVE_TRANSPORT_FAILURES:
                stop["active"] = True
                stop["error"] = safe_error(exc)
            return "transport", exc
        except (ValueError, TypeError, KeyError) as exc:
            stop["consecutive"] = 0  # the service answered, with an unusable body
            return "payload", exc
        return "payload", ValueError("no ELink attempt made")

    def settle(batch, outcome):
        kind, value = outcome
        if kind == "ok":
            return value
        if kind == "stopped":
            return {}
        if kind == "linkset" and len(batch) > 1:
            middle = len(batch) // 2
            return {**resolve_batch(batch[:middle]), **resolve_batch(batch[middle:])}
        if kind == "transport" and len(batch) > 1 and not stop["active"]:
            # A request that is too large can break the connection while a smaller one
            # works. Both halves are requested before either is split further, so a
            # half that succeeds resets the failure counter; only requests that keep
            # failing with no success in between stop the run.
            middle = len(batch) // 2
            left, right = batch[:middle], batch[middle:]
            left_outcome = request(left)
            right_outcome = request(right)
            return {**settle(left, left_outcome), **settle(right, right_outcome)}
        if stop["active"] and kind == "transport":
            return {}
        if len(batch) > 1:
            logger.warning("ELink batch failed (%d PMIDs): %s", len(batch), safe_error(value))
        else:
            logger.warning("ELink failed for PMID %s: %s", batch[0], safe_error(value))
        already_logged.update(batch)
        return {}

    def resolve_batch(batch):
        return settle(batch, request(batch))

    def save_metadata(pmid, pmcids):
        try:
            reports = [fetch_report_metadata(pmid, pmcid, sess, settings.effective_api_delay) for pmcid in pmcids]
        except (requests.RequestException, ValueError, TypeError, KeyError, ET.ParseError) as exc:
            logger.warning("report metadata failed for PMID %s: %s", pmid, safe_error(exc))
            counts.failed += 1
            return
        row = NumericReportCacheRow(pmid=pmid, reports=reports, multiple_pmcids=len(reports) > 1)
        append_jsonl(cache_path, row)
        cache[pmid] = row
        counts.fetched += 1

    skipped = 0
    try:
        for start in range(0, len(pending), ELINK_BATCH_SIZE):
            batch = pending[start:start + ELINK_BATCH_SIZE]
            mapping = resolve_batch(batch)
            for pmid in batch:
                if pmid not in mapping:
                    if stop["active"] and pmid not in already_logged:
                        skipped += 1
                    elif pmid not in already_logged:
                        logger.warning("ELink omitted PMID %s; leaving uncached", pmid)
                    counts.failed += 1
                    continue
                save_metadata(pmid, mapping[pmid])
        if stop["active"]:
            logger.warning("ELink requests stopped after %d consecutive transport failures (%s); "
                           "%d PMIDs left unresolved", ELINK_MAX_CONSECUTIVE_TRANSPORT_FAILURES,
                           stop["error"], skipped)
        for pmid in refreshing:
            save_metadata(pmid, [report.pmcid for report in cache[pmid].reports])
    finally:
        if session is None:
            sess.close()
    write_jsonl_atomic(cache_path, [cache[p] for p in sorted(cache)])
    return counts


def link_numeric_reports(tier: str, settings: Settings, session=None, refresh: bool = False) -> NumericStageCounts:
    from cochrane_bench.tasks.rob_gold import read_rob_gold, rebuild_rob_report_links

    pmids = sorted({pmid for row in [*read_numeric_gold(tier), *read_rob_gold(tier)] for pmid in row.pmids})
    counts = lookup_pmc_reports(pmids, tier_paths(tier)["numeric_report_link_cache"], settings, session, refresh)
    rebuild_numeric_report_links(tier)
    rebuild_rob_report_links(tier)
    return counts
