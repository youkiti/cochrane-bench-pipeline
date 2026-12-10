"""Download included OA reports locally, with MD5-verified atomic resume."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from lxml import etree

from cochrane_bench.config.settings import Settings
from cochrane_bench.data_io.pmc_cloud_client import S3_BASE_URL
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import NumericFigureCounts, NumericReport, NumericStageCounts
from cochrane_bench.tasks.numeric_gold import read_numeric_links
from cochrane_bench.tasks.numeric_report_links import safe_error, url_md5, valid_media_url

logger = logging.getLogger(__name__)
RETRY_MAX_ATTEMPTS = 3
RETRY_BACKOFF_BASE = 1.0


class MD5Mismatch(ValueError):
    """A truncated download may succeed on retry."""


def report_file_path(tier: str | Path, report: NumericReport, kind: str) -> Path | None:
    url = getattr(report, f"{kind}_url")
    if not url:
        return None
    parsed = urlsplit(url)
    if (parsed.scheme != "s3" or parsed.netloc != "pmc-oa-opendata"
            or not re.fullmatch(r"PMC\d+", report.pmcid)
            or not re.fullmatch(rf"/{report.pmcid}\.\d+/{report.pmcid}\.\d+\.{kind}", parsed.path)):
        raise ValueError(f"invalid {kind} URL for {report.pmcid}")
    destination = tier_paths(tier)["included_fulltext"] if isinstance(tier, str) else tier
    return destination / report.pmcid / Path(parsed.path).name


def file_matches(path: Path, md5: str) -> bool:
    if not re.fullmatch(r"[a-fA-F0-9]{32}", md5) or not path.is_file():
        return False
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "md5").hexdigest() == md5.lower()


def fetch_numeric_fulltexts(tier: str, settings: Settings, session=None) -> NumericStageCounts:
    """Counts refer to XML/PDF files with advertised URLs, deduplicated across studies."""
    from cochrane_bench.tasks.rob_gold import read_rob_links

    targets = []
    seen = set()
    for link in [*read_numeric_links(tier), *read_rob_links(tier)]:
        for report in link.reports:
            if not report.is_pmc_openaccess:
                continue
            for kind in ("xml", "pdf"):
                url = getattr(report, f"{kind}_url")
                key = (report.pmcid, kind, url)
                if url and key not in seen:
                    seen.add(key)
                    targets.append((report, kind))
    return fetch_report_fulltexts(targets, tier_paths(tier)["included_fulltext"], settings, session)


def fetch_report_fulltexts(
    targets: list[tuple[NumericReport, str]], destination: Path, settings: Settings, session=None,
    refresh_command: str = "link-numeric-reports",
) -> NumericStageCounts:
    """Download advertised files with checksum validation and atomic resume."""
    counts = NumericStageCounts(expected=len(targets))
    sess = session if session is not None else requests.Session()
    sess.headers.setdefault("User-Agent", "cochrane-bench/0.1 (https://github.com/youkiti/cochrane-bench)")
    try:
        for index, (report, kind) in enumerate(targets, 1):
            url = getattr(report, f"{kind}_url")
            tmp = None
            outcome = "cached"
            try:
                path = report_file_path(destination, report, kind)
                md5 = url_md5(url)
                if not re.fullmatch(r"[a-fA-F0-9]{32}", md5):
                    raise ValueError(f"missing or invalid MD5 for {report.pmcid} {kind}")
                if file_matches(path, md5):
                    counts.cached += 1
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix + ".part")
                _download(sess, url, path, tmp, md5, settings)
                counts.fetched += 1
                outcome = "fetched"
            except (requests.RequestException, ValueError, OSError) as exc:
                outcome = f"failed: {safe_error(exc)}"
                logger.warning("full-text fetch %s %s %s", report.pmcid, kind, outcome)
                if getattr(getattr(exc, "response", None), "status_code", None) in {403, 404}:
                    logger.warning("%s %s: cached URL may point at a superseded PMC version; "
                                   "%s --refresh re-reads the metadata", report.pmcid, kind, refresh_command)
                counts.failed += 1
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
                logger.info("%d/%d %s %s %s", index, counts.expected, report.pmcid, kind, outcome)
    finally:
        if session is None:
            sess.close()
    return counts


def _download(sess, url, path, tmp, md5, settings):
    for attempt in range(RETRY_MAX_ATTEMPTS):
        try:
            time.sleep(settings.effective_api_delay)
            response = sess.get(f"{S3_BASE_URL}{urlsplit(url).path}", timeout=120)
            status = getattr(response, "status_code", None)
            if status is not None and status >= 400:
                raise requests.HTTPError(response=response)
            response.raise_for_status()
            tmp.write_bytes(response.content)
            if not file_matches(tmp, md5):
                raise MD5Mismatch(f"MD5 mismatch for {path.name}")
            os.replace(tmp, path)
            break
        except (requests.RequestException, MD5Mismatch) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            retryable = status is None or status == 429 or 500 <= status < 600
            if not retryable or attempt == RETRY_MAX_ATTEMPTS - 1:
                raise
            time.sleep(RETRY_BACKOFF_BASE * 2**attempt)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


def graphic_hrefs(element):
    """Distinct figure/table graphic hrefs in document order."""
    return list(dict.fromkeys(
        el.get(XLINK_HREF) for el in element.iter()
        if isinstance(el.tag, str) and etree.QName(el).localname == "graphic" and el.get(XLINK_HREF)
        and any(isinstance(a.tag, str) and etree.QName(a).localname in {"fig", "table-wrap"}
                for a in el.iterancestors())
    ))


def match_image(href, names):
    """Match a plain filename, preferring common formats for extensionless hrefs."""
    if href in names:
        return href
    if Path(href).suffix or Path(href).name != href:
        return None
    candidates = [name for name in names if Path(name).stem == href]
    if len(candidates) == 1:
        return candidates[0]
    for extension in (".jpg", ".png", ".gif"):
        preferred = [name for name in candidates if Path(name).suffix.lower() == extension]
        if preferred:
            return preferred[0] if len(preferred) == 1 else None
    return None


def fetch_report_figures(tier: str, settings: Settings, session=None) -> NumericFigureCounts:
    """Fetch numeric-report images only when their local XML passes its checksum."""
    counts = NumericFigureCounts()
    sess = session if session is not None else requests.Session()
    sess.headers.setdefault("User-Agent", "cochrane-bench/0.1 (https://github.com/youkiti/cochrane-bench)")
    seen_reports = set()
    seen_files = set()
    try:
        for link in read_numeric_links(tier):
            for report in link.reports:
                if not report.is_pmc_openaccess or report.pmcid in seen_reports:
                    continue
                seen_reports.add(report.pmcid)
                path = report_file_path(tier, report, "xml")
                if path is None or not file_matches(path, url_md5(report.xml_url)):
                    continue
                parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True,
                                         recover=True, huge_tree=True)
                root = etree.parse(str(path), parser).getroot()
                media = {Path(urlsplit(url).path).name: url for url in report.media_urls
                         if valid_media_url(url, report.pmcid)}
                for href in graphic_hrefs(root):
                    name = match_image(href, media)
                    if name is None:
                        counts.unmatched += 1
                        continue
                    if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
                        counts.unsupported += 1
                        continue
                    target = path.parent / name
                    if target in seen_files:
                        continue
                    seen_files.add(target)
                    counts.expected += 1
                    tmp = target.with_suffix(target.suffix + ".part")
                    try:
                        md5 = url_md5(media[name])
                        if file_matches(target, md5):
                            counts.cached += 1
                            continue
                        _download(sess, media[name], target, tmp, md5, settings)
                        counts.fetched += 1
                    except (requests.RequestException, ValueError, OSError) as exc:
                        counts.failed += 1
                        logger.warning("figure fetch %s: %s", name, safe_error(exc))
                    finally:
                        tmp.unlink(missing_ok=True)
    finally:
        if session is None:
            sess.close()
    return counts
