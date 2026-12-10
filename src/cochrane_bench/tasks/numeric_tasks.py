"""Offline per-study inputs for downstream numeric extraction tools."""

from __future__ import annotations

import hashlib
import logging
import os
import re

from cochrane_bench.paths import data_root, tier_paths
from cochrane_bench.schemas import NumericAnalysisContext, NumericTask, NumericTaskCounts, NumericTaskDocument, NumericTaskItem
from cochrane_bench.tasks.numeric_fulltexts import file_matches, report_file_path
from cochrane_bench.tasks.numeric_gold import numeric_studies, read_numeric_gold, read_numeric_links
from cochrane_bench.tasks.numeric_report_links import url_md5

logger = logging.getLogger(__name__)


def safe_study_filename(study_id: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", study_id).strip("_")[:80] or "study"
    digest = hashlib.sha256(study_id.encode("utf-8")).hexdigest()
    return f"{stem}-{digest}.json"


def build_numeric_tasks(tier: str) -> NumericTaskCounts:
    paths = tier_paths(tier)
    links = {(row.pmcid, row.study_id): row for row in read_numeric_links(tier)}
    counts = NumericTaskCounts()
    expected_paths = set()
    for key, rows in numeric_studies(read_numeric_gold(tier)).items():
        link = links.get(key)
        reports = [r for r in link.reports if r.is_pmc_openaccess] if link else []
        if not reports:
            counts.skipped_without_oa += 1
            continue
        documents = []
        for report in reports:
            local = {}
            for kind in ("xml", "pdf"):
                try:
                    path = report_file_path(tier, report, kind)
                except ValueError as exc:
                    logger.warning("%s %s: %s", report.pmcid, kind, exc)
                    counts.documents_with_invalid_url += 1
                    path = None
                local[f"{kind}_path"] = (
                    path.relative_to(data_root()).as_posix()
                    if path is not None and file_matches(path, url_md5(getattr(report, f"{kind}_url")))
                    else None
                )
            documents.append(NumericTaskDocument(
                pmid=report.pmid, pmcid=report.pmcid, licence=report.license, **local,
            ))
        pmcid, study_id = key
        if not re.fullmatch(r"PMC\d+", pmcid):
            raise ValueError(f"invalid review PMCID {pmcid!r}")
        task = NumericTask(
            pmcid=pmcid, tier=tier, license=rows[0].license, study_id=study_id,
            documents=documents,
            items=[NumericTaskItem(
                **{name: getattr(row, name) for name in NumericAnalysisContext.model_fields},
                row_id=row.row_id, study=row.study, footnotes=row.footnotes,
                fields=list(row.values),
            ) for row in rows],
            gold={row.row_id: row.values for row in rows},
        )
        path = paths["numeric_tasks"] / pmcid / safe_study_filename(study_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(task.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        expected_paths.add(path)
        counts.written += 1
    # Rebuilding must not leave obsolete studies available to downstream tools.
    existing = list(paths["numeric_tasks"].glob("*/*.json"))
    if not counts.written:
        if existing:
            raise ValueError(f"refused to delete {len(existing)} task files because no task was written")
        logger.warning("No numeric task was written")
    for path in existing:
        if path not in expected_paths:
            path.unlink()
    return counts
