"""Offline per-study inputs for downstream risk-of-bias extraction tools."""

from __future__ import annotations

import logging
import os
import re

from cochrane_bench.paths import data_root, tier_paths
from cochrane_bench.schemas import RobContext, RobTask, NumericTaskCounts, NumericTaskDocument, RobTaskItem
from cochrane_bench.tasks.numeric_fulltexts import file_matches, report_file_path
from cochrane_bench.tasks.rob_gold import rob_studies, read_rob_gold, read_rob_links
from cochrane_bench.tasks.numeric_report_links import url_md5
from cochrane_bench.tasks.numeric_tasks import safe_study_filename

logger = logging.getLogger(__name__)


def build_rob_tasks(tier: str) -> NumericTaskCounts:
    paths = tier_paths(tier)
    links = {(row.pmcid, row.study_id): row for row in read_rob_links(tier)}
    counts = NumericTaskCounts()
    expected_paths = set()
    for key, rows in rob_studies(read_rob_gold(tier)).items():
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
        assert len({row.tool for row in rows}) == 1
        task = RobTask(
            pmcid=pmcid, tier=tier, license=rows[0].license, study_id=study_id,
            tool=rows[0].tool, documents=documents,
            items=[RobTaskItem(
                **{name: getattr(row, name) for name in RobContext.model_fields},
                row_id=row.row_id, study=row.study, has_support=bool(row.support.strip()),
            ) for row in rows],
            gold={row.row_id: {name: getattr(row, name) for name in ("judgement", "judgement_norm", "support")} for row in rows},
        )
        path = paths["rob_tasks"] / pmcid / safe_study_filename(study_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(task.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        expected_paths.add(path)
        counts.written += 1
    # Rebuilding must not leave obsolete studies available to downstream tools.
    existing = list(paths["rob_tasks"].glob("*/*.json"))
    if not counts.written:
        if existing:
            raise ValueError(f"refused to delete {len(existing)} task files because no task was written")
        logger.warning("No RoB task was written")
    for path in existing:
        if path not in expected_paths:
            path.unlink()
    return counts
