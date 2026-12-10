"""Frozen full-text screening inputs and resumable per-record prompts."""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel

from cochrane_bench.baseline.inputs import build_task2_review_input
from cochrane_bench.baseline.ingest import Abstention
from cochrane_bench.baseline.prompts import build_task2_fulltext_prompt
from cochrane_bench.baseline.review_batch import (
    Task2ReviewDecision, _excerpt, _resolve_response_path, _validate_frozen_population,
    parse_task2_review_response,
)
from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl_atomic
from cochrane_bench.data_io.cochrane_xml import parse_review_xml
from cochrane_bench.data_io.jats_fulltext import jats_to_screening_text
from cochrane_bench.paths import baseline_dir, data_root, predictions_path, tier_paths
from cochrane_bench.schemas import NumericReport, ScreeningDataset, ScreeningRecord, ScreeningFulltextManifestRow, Tier
from cochrane_bench.tasks.numeric_fulltexts import report_file_path
from cochrane_bench.tasks.screening_fulltext import SCREENING_OA_GOLD_FILE, SCREENING_MANIFEST_FILE

logger = logging.getLogger(__name__)
DEFAULT_MAX_CHARS_FULLTEXT = 120_000


class Task2FulltextRecord(BaseModel):
    """Only model-facing metadata; no screening answers are admitted."""

    pmid: str
    title: str
    report_pmcid: str
    xml_path: str
    truncated: bool


class Task2FulltextInput(BaseModel):
    pmcid: str
    tier: Tier
    objectives: str
    eligibility_text: str
    truncated: bool
    records: list[Task2FulltextRecord]


def emit_task2_fulltext_prompts(tier, system, limit=None, root: Path | None = None) -> dict:
    paths = tier_paths(tier, root)
    base = baseline_dir(tier, system, "task2_fulltext_oa", root)
    root = Path(root) if root is not None else data_root()
    datasets = read_jsonl(paths["gold"] / SCREENING_OA_GOLD_FILE, ScreeningDataset)
    manifest = {(r.pmcid, r.pmid): r for r in read_jsonl(
        paths["gold"].parent / SCREENING_MANIFEST_FILE, ScreeningFulltextManifestRow,
    )}
    counts = dict(population=len(datasets), inputs_written=0, inputs_reused=0, prompts_emitted=0,
                  prompts_skipped_existing=0, missing_source=0, records_total=0)
    todo = []
    for dataset in sorted(datasets, key=lambda d: d.pmcid):
        input_path = base / "inputs" / f"{dataset.pmcid}.json"
        task_input = None
        if input_path.exists():
            task_input = Task2FulltextInput.model_validate_json(input_path.read_text(encoding="utf-8"))
            _validate_frozen_population(dataset.pmcid, input_path, task_input, dataset)
            counts["inputs_reused"] += 1
            counts["records_total"] += len(task_input.records)
            missing = [r for r in task_input.records
                       if not (base / "prompts" / f"{dataset.pmcid}__{r.pmid}.txt").exists()]
            counts["prompts_skipped_existing"] += len(task_input.records) - len(missing)
            if not missing:
                continue
        todo.append((dataset, task_input))
    if limit is not None:
        todo = todo[:limit]
    for dataset, task_input in todo:
        input_path = base / "inputs" / f"{dataset.pmcid}.json"
        if task_input is None:
            source = paths["raw"] / f"{dataset.pmcid}.xml"
            if not source.exists():
                counts["missing_source"] += 1
                logger.warning("task2_fulltext_oa: no raw XML for %s", dataset.pmcid)
                continue
            review = parse_review_xml(source.read_text(encoding="utf-8"), dataset.pmcid)
            if any(w.startswith("fatal:") for w in review.parse_warnings):
                counts["missing_source"] += 1
                logger.warning("task2_fulltext_oa: unparseable XML for %s", dataset.pmcid)
                continue
            review_input = build_task2_review_input(review.objectives, review.eligibility, dataset)
            records = []
            for record in review_input.records:
                try:
                    evidence = manifest[(dataset.pmcid, record.pmid)]
                except KeyError as exc:
                    raise ValueError(
                        f"Missing full-text manifest entry for pmcid={dataset.pmcid}, pmid={record.pmid}; "
                        "re-run build-screening-fulltext-gold to synchronize the OA gold and manifest."
                    ) from exc
                report = NumericReport(pmid=record.pmid, pmcid=evidence.report_pmcid, xml_url=evidence.xml_url)
                path = report_file_path(paths["screening_fulltext"], report, "xml")
                text = jats_to_screening_text(path.read_text(encoding="utf-8"))
                records.append(Task2FulltextRecord(
                    pmid=record.pmid, title=record.title, report_pmcid=evidence.report_pmcid,
                    xml_path=path.relative_to(root).as_posix(), truncated=len(text) > DEFAULT_MAX_CHARS_FULLTEXT,
                ))
            task_input = Task2FulltextInput(
                pmcid=dataset.pmcid, tier=tier, objectives=review_input.objectives,
                eligibility_text=review_input.eligibility_text, truncated=review_input.truncated, records=records,
            )
            input_path.parent.mkdir(parents=True, exist_ok=True)
            input_path.write_text(task_input.model_dump_json(indent=2), encoding="utf-8")
            counts["inputs_written"] += 1
            counts["records_total"] += len(records)
        for record in task_input.records:
            prompt_path = base / "prompts" / f"{dataset.pmcid}__{record.pmid}.txt"
            if prompt_path.exists():
                continue
            text = jats_to_screening_text((root / record.xml_path).read_text(encoding="utf-8"))
            prompt = build_task2_fulltext_prompt(task_input, record, text[:DEFAULT_MAX_CHARS_FULLTEXT])
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")
            counts["prompts_emitted"] += 1
    return counts


def ingest_task2_fulltext_responses(
    tier: Tier,
    system: str,
    root: Path | None = None,
) -> dict[str, int]:
    """Write complete reviews, preserving every decision reason independently."""
    paths = tier_paths(tier, root)
    out_dir = baseline_dir(tier, system, "task2_fulltext_oa", root)
    inputs_dir = out_dir / "inputs"
    responses_dir = out_dir / "responses"
    abstentions_path = out_dir / "abstentions.jsonl"
    pred_path = predictions_path(tier, system, "task2_fulltext_oa", root)
    decisions_path = out_dir / "decisions.jsonl"

    counts = {
        "population": 0,
        "written": 0,
        "skipped_existing": 0,
        "partial": 0,
        "missing_response": 0,
        "abstentions": 0,
        "decisions_written": 0,
    }

    datasets = read_jsonl(paths["gold"] / SCREENING_OA_GOLD_FILE, ScreeningDataset)
    counts["population"] = len(datasets)
    existing_by_pmcid: dict[str, ScreeningDataset] = {
        row.pmcid: row for row in read_jsonl(pred_path, ScreeningDataset)
    }
    final_by_pmcid: dict[str, ScreeningDataset] = dict(existing_by_pmcid)
    any_changed = False
    any_decisions_changed = False

    existing_decisions_by_pmcid: dict[str, list[Task2ReviewDecision]] = {}
    for row in read_jsonl(decisions_path, Task2ReviewDecision):
        existing_decisions_by_pmcid.setdefault(row.pmcid, []).append(row)
    fresh_decisions_by_pmcid: dict[str, list[Task2ReviewDecision]] = {}

    for dataset in sorted(datasets, key=lambda d: d.pmcid):
        pmcid = dataset.pmcid
        input_path = inputs_dir / f"{pmcid}.json"
        if not input_path.exists():
            counts["missing_response"] += 1
            logger.warning(
                "task2_fulltext_oa: no frozen input for %s (%s) -- run "
                "emit-task2-fulltext-prompts first",
                pmcid,
                tier,
            )
            continue
        task_input = Task2FulltextInput.model_validate_json(
            input_path.read_text(encoding="utf-8")
        )
        _validate_frozen_population(pmcid, input_path, task_input, dataset)

        decisions_by_pmid: dict[str, tuple[str, str]] = {}
        records_with_response = 0
        for record in task_input.records:
            pmids = [record.pmid]
            key = f"{pmcid}__{record.pmid}"
            response_path = _resolve_response_path(responses_dir, key)
            if response_path is None:
                continue
            records_with_response += 1
            raw = response_path.read_text(encoding="utf-8")
            decisions, reason = parse_task2_review_response(raw, pmids)
            if decisions is None:
                counts["abstentions"] += 1
                append_jsonl(
                    abstentions_path,
                    Abstention(
                        pmcid=pmcid,
                        tier=tier,
                        task="task2_fulltext_oa",
                        key=key,
                        reason=reason or "unknown",
                        raw_response_excerpt=_excerpt(raw),
                    ),
                )
                continue
            for pmid, label, model_reason in decisions:
                decisions_by_pmid[pmid] = (label, model_reason)

        if records_with_response == 0:
            counts["missing_response"] += 1
            continue
        if len(decisions_by_pmid) != len(task_input.records):
            counts["partial"] += 1
            continue

        records = []
        for record in dataset.records:
            label, model_reason = decisions_by_pmid[record.pmid]
            records.append(
                ScreeningRecord(
                    pmid=record.pmid,
                    title=record.title,
                    abstract=record.abstract,
                    label=label,
                    exclusion_reason=model_reason if label == "excluded" else "",
                )
            )
        new_row = ScreeningDataset(
            pmcid=pmcid, tier=tier, cochrane_id=dataset.cochrane_id, records=records
        )
        fresh_rows = [
            Task2ReviewDecision(
                pmcid=pmcid,
                pmid=record.pmid,
                label=decisions_by_pmid[record.pmid][0],
                reason=decisions_by_pmid[record.pmid][1],
            )
            for record in dataset.records
        ]
        fresh_decisions_by_pmcid[pmcid] = fresh_rows
        if fresh_rows != existing_decisions_by_pmcid.get(pmcid, []):
            counts["decisions_written"] += 1
            any_decisions_changed = True

        if new_row == existing_by_pmcid.get(pmcid):
            counts["skipped_existing"] += 1
            continue
        final_by_pmcid[pmcid] = new_row
        counts["written"] += 1
        any_changed = True

    if any_changed:
        write_jsonl_atomic(
            pred_path,
            (
                final_by_pmcid[dataset.pmcid]
                for dataset in sorted(datasets, key=lambda d: d.pmcid)
                if dataset.pmcid in final_by_pmcid
            ),
        )

    if any_decisions_changed or not decisions_path.exists():
        final_decisions: list[Task2ReviewDecision] = []
        for dataset in sorted(datasets, key=lambda d: d.pmcid):
            pmcid = dataset.pmcid
            if pmcid not in final_by_pmcid:
                continue
            rows = fresh_decisions_by_pmcid.get(pmcid)
            if rows is None:
                rows = existing_decisions_by_pmcid.get(pmcid, [])
            final_decisions.extend(rows)
        write_jsonl_atomic(decisions_path, final_decisions)

    logger.info("ingest-task2-fulltext-responses %s/%s: %s", tier, system, counts)
    return counts
