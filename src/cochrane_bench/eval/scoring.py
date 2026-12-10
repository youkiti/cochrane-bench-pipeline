"""File-level scoring: load pred/gold JSONL, match by pmcid, aggregate.

Thin wrapper around ``eval.metrics`` used by the ``score`` / ``score-all`` CLI
commands.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Optional, Type

from pydantic import BaseModel

from cochrane_bench.corpus.manifest import read_jsonl
from cochrane_bench.eval import metrics
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    EligibilityCriteria,
    ScreeningDataset,
    Task1Gold,
    Task2Gold,
    Task3Gold,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES

logger = logging.getLogger(__name__)

_TASK_MODELS: dict[str, Type[BaseModel]] = {
    "task1": Task1Gold,
    "task2": Task2Gold,
    "task3": Task3Gold,
    "task2_fulltext": ScreeningDataset,
}
_TASK_SCORERS = {
    "task1": metrics.score_task1,
    "task2": metrics.score_task2,
    "task3": metrics.score_task3,
    "task2_fulltext": metrics.score_task2_fulltext,
}
_AGG_KEYS = {
    # "search_lines.f1" is the normalized (owner decision 2026-09-09) PRIMARY
    # score -- see metrics.score_task1's docstring; "search_lines_verbatim.f1"
    # is the original plain-string comparison, kept as a secondary, stricter
    # diagnostic (does the prediction reproduce gold's own line-numbering/
    # hit-count annotation too, not just the query text).
    "task1": ["objectives_rouge_l", "eligibility_mean", "design_criteria_mean", "search_lines.f1", "search_lines_verbatim.f1"],
    # "included.f1"/"excluded.f1" are the issue #17 study-ID-reduced PRIMARY
    # score (metrics.score_task2); "included_pmids.f1"/"excluded_pmids.f1"
    # are the flat-PMID-set SECONDARY, report-level diagnostic the owner's
    # plan asks be reported alongside it (issue comment 5446536989).
    "task2": ["included.f1", "excluded.f1", "included_pmids.f1", "excluded_pmids.f1"],
    "task3": ["study_identification.f1", "extraction_rouge_l_mean"],
    "task2_fulltext": [
        "classification.accuracy",
        "classification.included.f1",
        "classification.excluded.f1",
    ],
}

# Per-task factories for synthesizing an "abstained" empty prediction when a
# gold review has no matching prediction row -- used so a completely-missed
# review still contributes a (maximally penalized) score to the aggregate
# instead of silently dropping out of it. Kept as factories rather than
# loosening the gold models' required fields: score_file reads both
# predictions and gold through the same Pydantic model, so loosening required
# fields would also let a malformed *gold* row silently validate as an empty
# one, weakening the one piece of validation that catches a broken
# gold-building pipeline.
_EMPTY_PREDICTION_FACTORIES: dict[str, Callable[[str, str], BaseModel]] = {
    "task1": lambda pmcid, tier: Task1Gold(
        pmcid=pmcid, tier=tier, eligibility=EligibilityCriteria(), search_strategies=[]
    ),
    "task2": lambda pmcid, tier: Task2Gold(pmcid=pmcid, tier=tier),
    "task3": lambda pmcid, tier: Task3Gold(pmcid=pmcid, tier=tier),
    "task2_fulltext": lambda pmcid, tier: ScreeningDataset(pmcid=pmcid, tier=tier),
}

# Tasks whose aggregate needs more than the generic dotted-path mean (see
# metrics.aggregate) -- e.g. task2_fulltext's exclusion-reason scores need a
# macro AND micro mean computed from the raw per-review lists, which a simple
# dotted-path average can't express.
_EXTRA_AGGREGATORS: dict[str, Callable] = {
    "task2_fulltext": metrics.aggregate_reason_scores,
}


def _check_no_duplicate_pmcids(rows: list, kind: str, path: Path) -> None:
    seen: dict[str, int] = {}
    for r in rows:
        seen[r.pmcid] = seen.get(r.pmcid, 0) + 1
    dupes = sorted(pmcid for pmcid, count in seen.items() if count > 1)
    if dupes:
        raise ValueError(
            f"duplicate pmcid(s) {dupes!r} in {kind} file {path}"
        )


def score_file(task: str, pred_path: Path, gold_path: Path) -> dict:
    if task not in _TASK_MODELS:
        raise ValueError(f"unknown task {task!r}; expected one of {list(_TASK_MODELS)}")
    model_cls = _TASK_MODELS[task]
    scorer = _TASK_SCORERS[task]
    empty_factory = _EMPTY_PREDICTION_FACTORIES[task]

    if not gold_path.exists():
        raise FileNotFoundError(f"gold file not found: {gold_path}")
    if not pred_path.exists():
        raise FileNotFoundError(f"prediction file not found: {pred_path}")

    gold_rows = read_jsonl(gold_path, model_cls)
    pred_rows = read_jsonl(pred_path, model_cls)
    _check_no_duplicate_pmcids(gold_rows, "gold", gold_path)
    _check_no_duplicate_pmcids(pred_rows, "prediction", pred_path)

    golds = {g.pmcid: g for g in gold_rows}
    preds = {p.pmcid: p for p in pred_rows}

    matched = sorted(set(preds) & set(golds))
    evaluated = sorted(golds)  # closed population: EVERY gold review is scored

    study_mappings = None
    if task == "task2_fulltext":
        mapping_path = gold_path.parent / GOLD_FILES["task2"]
        if mapping_path.exists():
            study_mappings = {r.pmcid: r.pmid_to_study_id for r in read_jsonl(mapping_path, Task2Gold)}
        else:
            logger.warning("study-level recall unavailable: missing sibling gold file %s", mapping_path)

    per_review = []
    scores = []
    for pmcid in evaluated:
        gold_row = golds[pmcid]
        synthesized = pmcid not in preds
        pred_row = preds[pmcid] if not synthesized else empty_factory(pmcid, gold_row.tier)
        s = scorer(pred_row, gold_row)
        if study_mappings is not None:
            if pmcid not in study_mappings:
                logger.warning("study-level mapping missing for %s in %s; using PMID singletons", pmcid, mapping_path)
            s["study_level"] = metrics.score_task2_study_level(
                pred_row, gold_row, study_mappings.get(pmcid, {})
            )
        scores.append(s)
        per_review.append({"pmcid": pmcid, "scores": s, "synthesized": synthesized})

    aggregate = metrics.aggregate(scores, _AGG_KEYS[task])
    if task in _EXTRA_AGGREGATORS:
        aggregate.update(_EXTRA_AGGREGATORS[task](scores))

    if task == "task2_fulltext":
        macro_key = "study_level.included_study_recall"
        aggregate.update(metrics.aggregate(scores, [macro_key]))
        if study_mappings is None:
            aggregate.update({key: None for key in (
                macro_key, "study_level_included_recall_micro",
                "study_level_n_included_studies", "study_level_n_found",
            )})
        else:
            n_studies = sum(s["study_level"]["n_included_studies"] for s in scores)
            n_found = sum(s["study_level"]["n_found"] for s in scores)
            aggregate.update({
                "study_level_included_recall_micro": n_found / n_studies if n_studies else None,
                "study_level_n_included_studies": n_studies,
                "study_level_n_found": n_found,
            })

    return {
        "task": task,
        "n_gold": len(golds),
        "n_pred": len(preds),
        "n_matched": len(matched),
        "n_evaluated": len(evaluated),
        "missing_predictions": sorted(set(golds) - set(preds)),
        "unexpected_predictions": sorted(set(preds) - set(golds)),
        "aggregate": aggregate,
        "per_review": per_review,
    }


def score_tier(
    tier: str,
    pred_dir: Path,
    gold_dir: Optional[Path] = None,
    out_path: Optional[Path] = None,
) -> dict:
    """Score all three tasks for a tier and write ``reports/{tier}/scores.json``.

    ``pred_dir`` holds the prediction JSONLs, named exactly like the gold files
    (``task1_protocol.jsonl`` etc. -- see :data:`GOLD_FILES`). Gold defaults to
    ``data/processed/{tier}/gold`` and the report to
    ``reports/{tier}/scores.json``. A task whose prediction file is absent is
    recorded as ``skipped`` rather than failing the whole run, so a partial
    prediction set still produces a report."""
    paths = tier_paths(tier)
    gold_dir = gold_dir or paths["gold"]
    out_path = out_path or (paths["reports"] / "scores.json")

    tasks: dict[str, dict] = {}
    skipped: list[str] = []
    for task in _TASK_MODELS:
        filename = GOLD_FILES[task]
        pred_path = pred_dir / filename
        gold_path = gold_dir / filename
        if not pred_path.exists() or not gold_path.exists():
            skipped.append(task)
            continue
        result = score_file(task, pred_path, gold_path)
        # Drop the verbose per-review block from the tier roll-up; the
        # single-task ``score`` command still exposes it when needed.
        result.pop("per_review", None)
        tasks[task] = result

    report = {
        "tier": tier,
        "pred_dir": str(pred_dir),
        "gold_dir": str(gold_dir),
        "tasks": tasks,
        "skipped_tasks": skipped,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
