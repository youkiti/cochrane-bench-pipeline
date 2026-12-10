"""Phase A: enumerate CDSR candidates and route them into tier manifests.

ESearch -> per-PMCID oa.fcgi confirmation -> append to the tier manifest whose
tier matches ``OaRecord.tier``. A record is never written to both manifests.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import requests

from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.manifest import append_jsonl, manifest_pmcids
from cochrane_bench.data_io.pmc_oa_client import (
    confirm_oa_record,
    search_cdsr_candidate_uids,
    uid_to_pmcid,
)
from cochrane_bench.paths import resolve_tiers, tier_paths
from cochrane_bench.schemas import CorpusManifestEntry, OaRecord

logger = logging.getLogger(__name__)


def _entry_from_oa(record: OaRecord, pmc_uid: str) -> CorpusManifestEntry:
    return CorpusManifestEntry(
        pmcid=record.pmcid,
        tier=record.tier,
        license=record.license,
        pmc_uid=pmc_uid,
        cochrane_id=record.cochrane_id,
        citation=record.citation,
    )


def enumerate_corpus(
    settings: Settings,
    tier: str = "all",
    resume: bool = True,
    session: Optional[requests.Session] = None,
    # injectable for testing without hitting the network
    search_fn: Callable[..., list[str]] = search_cdsr_candidate_uids,
    confirm_fn: Callable[..., Optional[OaRecord]] = confirm_oa_record,
) -> dict[str, int]:
    """Enumerate candidates and write tier manifests. Returns per-tier counts.

    ``tier`` selects which tiers we *keep* (records whose confirmed tier is not
    wanted are skipped). When only ``cc-by`` is wanted we can take the BY-only
    ESearch shortcut.
    """
    wanted = set(resolve_tiers(tier))
    sess = session or requests.Session()
    delay = settings.effective_api_delay

    already: dict[str, set[str]] = {}
    for t in wanted:
        already[t] = manifest_pmcids(tier_paths(t)["manifest"]) if resume else set()
    seen = set().union(*already.values()) if already else set()

    uids = search_fn(
        date_start=settings.date_start,
        date_end=settings.date_end,
        email=settings.pubmed_email,
        api_key=settings.pubmed_api_key,
        ccby_only=(wanted == {"cc-by"}),
        api_delay=delay,
        journal=settings.journal,
        session=sess,
    )
    logger.info("ESearch returned %d candidate UIDs", len(uids))

    counts = {t: 0 for t in wanted}
    for uid in uids:
        pmcid = uid_to_pmcid(uid)
        if pmcid in seen:
            continue
        record = confirm_fn(
            pmcid,
            email=settings.pubmed_email,
            api_key=settings.pubmed_api_key,
            api_delay=delay,
            session=sess,
        )
        if record is None or record.tier not in wanted:
            continue
        entry = _entry_from_oa(record, uid)
        append_jsonl(tier_paths(record.tier)["manifest"], entry)  # incremental flush
        seen.add(pmcid)
        counts[record.tier] += 1
        logger.info("kept %s -> %s (%s)", pmcid, record.tier, record.license)

    return counts
