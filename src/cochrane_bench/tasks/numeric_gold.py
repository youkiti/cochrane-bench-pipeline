"""Build deterministic numeric extraction gold and counts from cached inputs."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from cochrane_bench.corpus.manifest import read_jsonl, read_manifest, write_jsonl_atomic
from cochrane_bench.data_io.pmc_cloud_client import find_cached_data_package_zip
from cochrane_bench.data_io.revman_analysis_data import analysis_key, parse_revman_analysis_data
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    NumericAnalysisRow, NumericGoldRow, NumericGoldSummary, NumericReportCacheRow, NumericReportLink, Task2Gold, Task3Gold,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES
from cochrane_bench.text_utils import study_key

logger = logging.getLogger(__name__)


def study_join_index(gold: Task2Gold) -> dict[str, set[str]]:
    """Index included PMIDs independently of display labels."""
    by_key = defaultdict(set)
    for study in gold.included_without_pmid:
        by_key[study_key(study)]
    included = set(gold.included_pmids)
    for pmid, studies in gold.pmid_to_study_id.items():
        if pmid in included:
            for study in studies:
                by_key[study_key(study)].add(pmid)
    return dict(by_key)


def read_package(package: Path) -> tuple[list[NumericAnalysisRow], list[str], Exception | None]:
    """Return parsed rows and warnings, or the package error."""
    try:
        rows, warnings = parse_revman_analysis_data(package.read_bytes())
        return rows, warnings, None
    except (zipfile.BadZipFile, UnicodeDecodeError, csv.Error, ValueError, OSError) as exc:
        return [], [], exc


def numeric_studies(rows: list[NumericGoldRow]) -> dict[tuple[str, str], list[NumericGoldRow]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row.pmcid, row.study_id)].append(row)
    return dict(sorted(grouped.items()))


def read_numeric_gold(tier: str) -> list[NumericGoldRow]:
    rows = read_jsonl(tier_paths(tier)["gold"] / GOLD_FILES["task3_numeric"], NumericGoldRow)
    for row in rows:
        if row.tier != tier:
            raise ValueError(f"{row.pmcid}: numeric gold tier mismatch")
    return rows


def read_numeric_links(tier: str, *, root: Path | None = None) -> list[NumericReportLink]:
    rows = read_jsonl(tier_paths(tier, root=root)["numeric_report_links"], NumericReportLink)
    for row in rows:
        if row.tier != tier:
            raise ValueError(f"{row.pmcid}: numeric report links tier mismatch")
    return rows


def build_numeric_gold_for_tier(tier: str) -> NumericGoldSummary:
    """Build draft gold; automatic labels never assert as_reported.

    as_reported is reserved for full-text verification by a human. No corpus
    policy is reapplied: Task 2 already defines the eligible review population.
    """
    paths = tier_paths(tier)
    task2 = sorted(read_jsonl(paths["gold"] / GOLD_FILES["task2"], Task2Gold), key=lambda g: g.pmcid)
    task3 = read_jsonl(paths["gold"] / GOLD_FILES["task3"], Task3Gold)
    display_by_review = defaultdict(lambda: defaultdict(set))
    for gold in task3:
        if gold.tier != tier:
            raise ValueError(f"{gold.pmcid}: Task 3 tier mismatch")
        for study in gold.included_study_ids:
            display_by_review[gold.pmcid][study_key(study)].add(study)
    manifest = {entry.pmcid: entry for entry in read_manifest(paths["manifest"])}
    for gold in task2:
        entry = manifest.get(gold.pmcid)
        if gold.tier != tier or entry is None or entry.tier != tier:
            raise ValueError(f"{gold.pmcid}: Task 2 / manifest tier mismatch or missing manifest entry")
    output = []
    for gold in task2:
        package = find_cached_data_package_zip(paths["pmc_supplementary"] / gold.pmcid)
        if package is None:
            continue
        rows, warnings, error = read_package(package)
        if error is not None:
            logger.warning("%s: unreadable data package: %s", gold.pmcid, error)
            continue
        for warning in warnings:
            logger.warning("%s: %s", gold.pmcid, warning)
        index = study_join_index(gold)
        displays = display_by_review[gold.pmcid]
        for study in gold.included_without_pmid:
            displays[study_key(study)].add(study)
        csv_labels = {}
        occurrences = Counter()
        for row in rows:
            join_key = study_key(row.study)
            csv_labels.setdefault(join_key, row.study)
            study_id, pmids, join = row.study, [], "unmatched"
            if join_key in index and len(displays[join_key]) <= 1:
                study_id = next(iter(displays[join_key]), csv_labels[join_key])
                pmids = sorted(index[join_key])
                join = "pmid" if pmids else "without_pmid"
            key = (gold.pmcid, *analysis_key(row), row.study)
            occurrences[key] += 1
            # An occurrence suffix preserves even repeated identical CSV keys.
            digest = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode("utf-8")).hexdigest()
            output.append(NumericGoldRow(
                **row.model_dump(), pmcid=gold.pmcid, tier=tier,
                license=manifest[gold.pmcid].license,
                row_id=f"{gold.pmcid}:{digest}:{occurrences[key]}",
                study_id=study_id, pmids=pmids, study_join=join,
            ))
    write_jsonl_atomic(paths["gold"] / GOLD_FILES["task3_numeric"], output)
    rebuild_numeric_report_links(tier, update_summary=False)
    return write_numeric_summary(tier)


def rebuild_numeric_report_links(tier: str, *, update_summary: bool = True) -> list[NumericReportLink]:
    """Rebuild the deterministic study table entirely offline from cached lookups."""
    paths = tier_paths(tier)
    cache = {r.pmid: r for r in read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow)}
    links = []
    for (pmcid, study_id), rows in numeric_studies(read_numeric_gold(tier)).items():
        pmids = sorted({pmid for row in rows for pmid in row.pmids})
        links.append(NumericReportLink(
            pmcid=pmcid, study_id=study_id, tier=tier, license=rows[0].license, pmids=pmids,
            unresolved_pmids=[pmid for pmid in pmids if pmid not in cache],
            multiple_pmcids_pmids=[p for p in pmids if p in cache and cache[p].multiple_pmcids],
            reports=sorted(
                (report for p in pmids if p in cache for report in cache[p].reports),
                key=lambda r: (r.pmid, r.pmcid),
            ),
        ))
    write_jsonl_atomic(paths["numeric_report_links"], links)
    if update_summary:
        write_numeric_summary(tier)
    return links


def write_numeric_summary(tier: str) -> NumericGoldSummary:
    paths = tier_paths(tier)
    rows = read_numeric_gold(tier)
    studies = numeric_studies(rows)
    link_rows = read_numeric_links(tier)
    links = {(row.pmcid, row.study_id): row for row in link_rows}
    pmids = {pmid for row in rows for pmid in row.pmids}
    cached_pmids = {row.pmid for row in read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow)}
    reports = [report for link in link_rows for report in link.reports]
    oa_reports = [report for report in reports if report.is_pmc_openaccess]
    pmc_pairs = {key for key in studies if key in links and links[key].reports}
    oa_pairs = {key for key in pmc_pairs if any(r.is_pmc_openaccess for r in links[key].reports)}
    oa_per_review = Counter(key[0] for key in oa_pairs)
    package_reviews = set()
    if paths["pmc_supplementary"].is_dir():
        package_reviews = {
            p.name for p in paths["pmc_supplementary"].iterdir()
            if find_cached_data_package_zip(p) is not None
        }
    task2_reviews = {g.pmcid for g in read_jsonl(paths["gold"] / GOLD_FILES["task2"], Task2Gold)}
    unreadable = [pmcid for pmcid in sorted(task2_reviews & package_reviews)
                  if read_package(find_cached_data_package_zip(paths["pmc_supplementary"] / pmcid))[2] is not None]
    summary = NumericGoldSummary(
        reviews_with_unreadable_package=unreadable,
        data_packages_found=len(package_reviews),
        reviews_with_task2_and_package=len(task2_reviews & package_reviews),
        reviews_with_analysis_rows=len({r.pmcid for r in rows}),
        review_study_pairs=len(studies),
        pairs_with_pmid=sum(any(r.pmids for r in group) for group in studies.values()),
        pairs_with_pmc_report=len(pmc_pairs), pairs_with_oa_report=len(oa_pairs),
        pmids_total=len(pmids), pmids_unresolved=len(pmids - cached_pmids),
        pmids_with_pmc_report=len(pmids & {report.pmid for report in reports}),
        pmids_with_oa_report=len(pmids & {report.pmid for report in oa_reports}),
        pmc_reports_distinct=len({report.pmcid for report in reports}),
        oa_reports_distinct=len({report.pmcid for report in oa_reports}),
        rows_total=len(rows),
        rows_of_oa_linked_studies=sum((r.pmcid, r.study_id) in oa_pairs for r in rows),
        rows_by_data_type=dict(sorted(Counter(r.data_type for r in rows).items())),
        rows_by_provenance=dict(sorted(Counter(r.provenance for r in rows).items())),
        rows_by_signal=dict(sorted(Counter(s for r in rows for s in r.provenance_signals).items())),
        reviews_with_at_least_3_oa_studies=sum(n >= 3 for n in oa_per_review.values()),
        reviews_with_at_least_5_oa_studies=sum(n >= 5 for n in oa_per_review.values()),
        reviews_with_at_least_10_oa_studies=sum(n >= 10 for n in oa_per_review.values()),
    )
    path = paths["reports"] / "numeric_gold_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return summary
