"""Phase B+C: fetch each review's XML and parse it into a ReviewDocument.

Iterates a tier's manifest, downloads missing XML (with a re-fetch guard),
parses it, and writes the parsed JSON. Both flags on the manifest entry
(``xml_downloaded`` / ``parsed``) are persisted so ``--resume`` skips finished
work. Everything is keyed off :func:`tier_paths`, so a BY run can never write
into the NC tree.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import requests

from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.manifest import read_manifest, write_jsonl
from cochrane_bench.data_io.cochrane_supplementary_html import augment_with_supplementary
from cochrane_bench.data_io.cochrane_xml import parse_review_xml
from cochrane_bench.data_io.pmc_client import fetch_pmc_xml
from cochrane_bench.data_io.pmc_cloud_client import fetch_supplementary_files
from cochrane_bench.paths import resolve_tiers, tier_paths
from cochrane_bench.schemas import CorpusManifestEntry, ReviewDocument

logger = logging.getLogger(__name__)


def build_tier(
    settings: Settings,
    tier: str,
    resume: bool = True,
    session: Optional[requests.Session] = None,
    fetch_fn: Callable[..., str] = fetch_pmc_xml,
    fetch_supplementary: bool = False,
) -> dict[str, int]:
    """Fetch+parse one tier. Returns {'fetched', 'parsed', 'failed'} counts.

    ``fetch_supplementary`` opts into downloading each review's OA-package
    "Supplementary Material" HTML from the PMC S3 bucket (see
    :mod:`cochrane_bench.data_io.pmc_cloud_client`) before parsing, so the
    2024+ living-review Characteristics/search-strategy tables can be
    recovered. Default off keeps the parse step offline and deterministic."""
    paths = tier_paths(tier)
    entries = read_manifest(paths["manifest"])
    paths["raw"].mkdir(parents=True, exist_ok=True)
    paths["parsed"].mkdir(parents=True, exist_ok=True)
    sess = session or requests.Session()
    delay = settings.effective_api_delay

    stats = {"fetched": 0, "parsed": 0, "failed": 0}

    for entry in entries:
        assert entry.tier == tier, (  # tier cross-contamination guard
            f"manifest {paths['manifest']} holds {entry.tier} entry {entry.pmcid}"
        )
        try:
            xml_text = _ensure_xml(entry, paths["raw"], settings, resume, sess, fetch_fn, stats)
            if xml_text is None:
                continue
            _ensure_parsed(
                entry,
                xml_text,
                paths["parsed"],
                paths["pmc_supplementary"],
                resume,
                stats,
                fetch_supplementary=fetch_supplementary,
                session=sess,
                api_delay=delay,
            )
        except Exception as exc:  # never let one review kill the run
            stats["failed"] += 1
            logger.warning("failed on %s: %s", entry.pmcid, exc)

    # Persist updated flags (single rewrite at the end is fine; XML/JSON files
    # were already flushed incrementally above).
    write_jsonl(paths["manifest"], entries)
    return stats


def _ensure_xml(
    entry: CorpusManifestEntry,
    raw_dir: Path,
    settings: Settings,
    resume: bool,
    session: requests.Session,
    fetch_fn: Callable[..., str],
    stats: dict[str, int],
) -> Optional[str]:
    xml_path = raw_dir / f"{entry.pmcid}.xml"
    if resume and xml_path.exists():
        entry.xml_downloaded = True
        return xml_path.read_text(encoding="utf-8")
    xml_text = fetch_fn(
        entry.pmcid,
        email=settings.pubmed_email,
        api_key=settings.pubmed_api_key,
        api_delay=settings.effective_api_delay,
        session=session,
    )
    xml_path.write_text(xml_text, encoding="utf-8")  # incremental flush
    entry.xml_downloaded = True
    stats["fetched"] += 1
    return xml_text


def _ensure_parsed(
    entry: CorpusManifestEntry,
    xml_text: str,
    parsed_dir: Path,
    supplementary_root: Path,
    resume: bool,
    stats: dict[str, int],
    fetch_supplementary: bool = False,
    session: Optional[requests.Session] = None,
    api_delay: float = 0.0,
) -> None:
    parsed_path = parsed_dir / f"{entry.pmcid}.json"
    if resume and parsed_path.exists():
        entry.parsed = True
        return
    review = parse_review_xml(xml_text, entry.pmcid)
    # Propagate tier/license/cochrane_id from the manifest -- the parser leaves
    # tier at a placeholder on purpose.
    review.tier = entry.tier
    review.license = entry.license
    if entry.cochrane_id:
        review.cochrane_id = entry.cochrane_id
    supplementary_dir = supplementary_root / entry.pmcid
    # Optionally pull the review's OA-package Supplementary Material HTML from
    # the PMC S3 bucket (the FTP oa_package tgz was retired in 2026; see
    # pmc_cloud_client). Only reached when explicitly requested -- default runs
    # stay offline. The download itself carries a re-fetch guard.
    if fetch_supplementary:
        try:
            fetch_supplementary_files(
                entry.pmcid,
                supplementary_dir,
                session=session,
                api_delay=api_delay,
                resume=resume,
            )
        except Exception as exc:  # a missing/unreachable supplementary is non-fatal
            logger.warning("supplementary fetch failed for %s: %s", entry.pmcid, exc)
    # Fill search-strategy/characteristics gaps from the (now possibly just
    # downloaded) Supplementary Material dir, if present. Only fills gaps the
    # JATS parse left empty (see docs/report20260708.md §8.3, §9).
    review = augment_with_supplementary(review, supplementary_dir)
    parsed_path.write_text(review.model_dump_json(indent=2), encoding="utf-8")
    entry.parsed = True
    entry.article_type = review.article_type
    if review.pub_year:
        entry.pub_year = review.pub_year
    stats["parsed"] += 1


def reparse_one(
    tier: str,
    pmcid: str,
    fetch_supplementary: bool = False,
    session: Optional[requests.Session] = None,
    api_delay: float = 0.0,
) -> ReviewDocument:
    """Re-parse a single already-fetched review from its cached raw XML.

    Bypasses the ``--resume`` guard so a parser fix can be re-verified on one
    review (e.g. after debugging a mis-parsed eligibility section) without
    re-running the whole tier. Requires ``fetch`` to have already downloaded
    the XML. Overwrites the interim parsed JSON in place; follow up with
    ``build-gold --tier <tier>`` to refresh gold from the update (cheap,
    offline, re-reads every parsed review in the tier).
    """
    paths = tier_paths(tier)
    xml_path = paths["raw"] / f"{pmcid}.xml"
    if not xml_path.exists():
        raise FileNotFoundError(
            f"no cached XML at {xml_path} -- run `cochrane-bench fetch --tier {tier}` first"
        )
    entries = read_manifest(paths["manifest"])
    entry = next((e for e in entries if e.pmcid == pmcid), None)
    if entry is None:
        raise ValueError(f"{pmcid} not found in {paths['manifest']}")
    assert entry.tier == tier, f"manifest entry {pmcid} is tier {entry.tier}, not {tier}"

    xml_text = xml_path.read_text(encoding="utf-8")
    review = parse_review_xml(xml_text, pmcid)
    review.tier = entry.tier
    review.license = entry.license
    if entry.cochrane_id:
        review.cochrane_id = entry.cochrane_id
    supplementary_dir = paths["pmc_supplementary"] / pmcid
    if fetch_supplementary:
        fetch_supplementary_files(
            pmcid,
            supplementary_dir,
            session=session or requests.Session(),
            api_delay=api_delay,
            resume=True,
        )
    review = augment_with_supplementary(review, supplementary_dir)

    parsed_path = paths["parsed"] / f"{pmcid}.json"
    parsed_path.write_text(review.model_dump_json(indent=2), encoding="utf-8")
    entry.parsed = True
    entry.article_type = review.article_type
    if review.pub_year:
        entry.pub_year = review.pub_year
    write_jsonl(paths["manifest"], entries)
    return review


def reparse_all(tier: str, fetch_supplementary: bool = False) -> dict:
    """Re-parse every manifest entry for one or both tiers from cached raw XML.

    Wraps :func:`reparse_one` in a plain per-entry loop (no new concurrency;
    ``fetch_supplementary`` defaults False so this stays offline by default) so
    a parser fix can be re-verified/regenerated across the whole corpus without
    re-running the whole ``fetch`` phase. A manifest entry with no cached XML
    (or otherwise missing from its own manifest) is logged and counted as an
    error rather than aborting the run -- follow up with `build-gold` to
    refresh gold from the update."""
    out: dict[str, dict[str, int]] = {}
    for t in resolve_tiers(tier):
        entries = read_manifest(tier_paths(t)["manifest"])
        reparsed = 0
        errors = 0
        for entry in entries:
            try:
                reparse_one(t, entry.pmcid, fetch_supplementary=fetch_supplementary)
                reparsed += 1
            except (FileNotFoundError, ValueError) as exc:
                errors += 1
                logger.warning("reparse failed for %s (%s): %s", entry.pmcid, t, exc)
        out[t] = {"reparsed": reparsed, "errors": errors}
    return out


def build_corpus(
    settings: Settings,
    tier: str = "all",
    resume: bool = True,
    session: Optional[requests.Session] = None,
    fetch_fn: Callable[..., str] = fetch_pmc_xml,
    fetch_supplementary: bool = False,
) -> dict[str, dict[str, int]]:
    """Run Phase B+C for one or both tiers."""
    out: dict[str, dict[str, int]] = {}
    for t in resolve_tiers(tier):
        logger.info("building tier %s", t)
        out[t] = build_tier(
            settings,
            t,
            resume=resume,
            session=session,
            fetch_fn=fetch_fn,
            fetch_supplementary=fetch_supplementary,
        )
    return out


def load_parsed_reviews(tier: str) -> list[ReviewDocument]:
    """Read all parsed ReviewDocuments for a tier (Phase D input)."""
    parsed_dir = tier_paths(tier)["parsed"]
    if not parsed_dir.exists():
        return []
    reviews = []
    for path in sorted(parsed_dir.glob("*.json")):
        reviews.append(ReviewDocument.model_validate_json(path.read_text(encoding="utf-8")))
    return reviews
