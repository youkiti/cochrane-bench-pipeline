"""OA-only screening population, built offline from a durable report cache."""

from __future__ import annotations

import json

from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl_atomic
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    NumericReportCacheRow, NumericStageCounts, ScreeningDataset, ScreeningFulltextManifestRow,
)
from cochrane_bench.tasks.numeric_fulltexts import fetch_report_fulltexts, file_matches, report_file_path
from cochrane_bench.tasks.numeric_report_links import lookup_pmc_reports

SCREENING_OA_GOLD_FILE = "task2_screening_oa.jsonl"
SCREENING_MANIFEST_FILE = "screening_fulltext_manifest.jsonl"
# Owner decision (2026-11-04): handfuls of records swing a review-macro score to 0 or 1.
MIN_RECORDS_PER_REVIEW = 10


def link_screening_fulltexts(
    tier: str, settings: Settings, session=None, refresh: bool = False,
) -> NumericStageCounts:
    paths = tier_paths(tier)
    source = paths["gold"] / "task2_screening.jsonl"
    if not source.is_file():
        raise FileNotFoundError(source)
    rows = read_jsonl(source, ScreeningDataset)
    pmids = sorted({record.pmid for row in rows for record in row.records})
    return lookup_pmc_reports(pmids, paths["screening_fulltext_link_cache"], settings, session, refresh)


def fetch_screening_fulltexts(tier: str, settings: Settings, session=None) -> NumericStageCounts:
    paths = tier_paths(tier)
    cache_path = paths["screening_fulltext_link_cache"]
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    targets = []
    seen = set()
    for row in read_jsonl(paths["screening_fulltext_link_cache"], NumericReportCacheRow):
        for report in row.reports:
            key = (report.pmcid, report.xml_url)
            if report.is_pmc_openaccess and report.xml_url and key not in seen:
                seen.add(key)
                targets.append((report, "xml"))
    return fetch_report_fulltexts(
        targets, paths["screening_fulltext"], settings, session, "link-screening-fulltexts",
    )


def build_screening_fulltext_gold(
    tier: str, min_records_per_review: int = MIN_RECORDS_PER_REVIEW,
) -> dict:
    paths = tier_paths(tier)
    source = paths["gold"] / "task2_screening.jsonl"
    if not source.is_file():
        raise FileNotFoundError(source)
    rows = read_jsonl(source, ScreeningDataset)
    cache = {r.pmid: r for r in read_jsonl(paths["screening_fulltext_link_cache"], NumericReportCacheRow)}
    summary = {
        "records_total": 0, "records_kept": 0,
        "min_records_per_review": min_records_per_review,
        "records_with_oa_xml": 0,
        "total_by_label": {"included": 0, "excluded": 0},
        "kept_by_label": {"included": 0, "excluded": 0},
        "with_oa_xml_by_label": {"included": 0, "excluded": 0},
        "reviews_total": len(rows), "reviews_written": 0, "zero_kept_reviews": [],
        "below_min_records_reviews": {},
        "per_review_kept": {}, "not_in_pmc_pmids": 0, "no_usable_oa_xml_pmids": 0,
        "missing_or_mismatched_xml_pmids": 0, "multiple_oa_report_pmids": 0, "absent_link_cache_pmids": 0,
    }
    selected = {}
    for pmid in sorted({r.pmid for row in rows for r in row.records}):
        if pmid not in cache:
            summary["absent_link_cache_pmids"] += 1
            continue
        reports = cache[pmid].reports
        if not reports:
            summary["not_in_pmc_pmids"] += 1
            continue
        usable = [r for r in reports if r.is_pmc_openaccess and r.xml_url]
        if not usable:
            summary["no_usable_oa_xml_pmids"] += 1
            continue
        if len(usable) > 1:
            summary["multiple_oa_report_pmids"] += 1
        report = min(usable, key=lambda r: int(r.pmcid.removeprefix("PMC")))
        path = report_file_path(paths["screening_fulltext"], report, "xml")
        if not file_matches(path, report.xml_md5):
            summary["missing_or_mismatched_xml_pmids"] += 1
            continue
        selected[pmid] = report
    output = []
    manifest = []
    for row in sorted(rows, key=lambda r: r.pmcid):
        records = [r for r in row.records if r.pmid in selected]
        kept = {r.pmid for r in records}
        summary["per_review_kept"][row.pmcid] = len(records)
        for record in row.records:
            summary["records_total"] += 1
            summary["total_by_label"][record.label] += 1
        for record in records:
            summary["records_with_oa_xml"] += 1
            summary["with_oa_xml_by_label"][record.label] += 1
        if not records:
            summary["zero_kept_reviews"].append(row.pmcid)
            continue
        if len(records) < min_records_per_review:
            summary["below_min_records_reviews"][row.pmcid] = len(records)
            continue
        updates = {"records": records}
        for name in ScreeningDataset.model_fields:
            if name.endswith("_pmids"):
                updates[name] = [p for p in getattr(row, name) if p in kept]
        output.append(row.model_copy(update=updates))
        for record in records:
            report = selected[record.pmid]
            summary["records_kept"] += 1
            summary["kept_by_label"][record.label] += 1
            manifest.append(ScreeningFulltextManifestRow(
                pmcid=row.pmcid, pmid=record.pmid, report_pmcid=report.pmcid,
                xml_url=report.xml_url, xml_md5=report.xml_md5, license=report.license, label=record.label,
            ))
    summary["reviews_written"] = len(output)
    write_jsonl_atomic(paths["gold"] / SCREENING_OA_GOLD_FILE, output)
    write_jsonl_atomic(paths["gold"].parent / SCREENING_MANIFEST_FILE, manifest)
    paths["reports"].mkdir(parents=True, exist_ok=True)
    (paths["reports"] / "screening_fulltext_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    return summary
