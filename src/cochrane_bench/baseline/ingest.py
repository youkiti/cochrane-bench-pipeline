"""Parse a baseline system's raw text response into the SAME Pydantic models
``eval/scoring.py``'s ``score_file`` reads as gold (``Task1Gold``/
``ScreeningRecord``/``Task3Gold``) -- a prediction JSONL this module writes
needs no adapter on the scoring side.

A response that fails to parse is NEVER raised as an exception: it is
recorded as an :class:`Abstention` (reason kept, no prediction row written
for that key) and the caller moves on. This is deliberate, not merely lenient
-- an unwritten-prediction key already scores as a maximally-penalized empty
prediction via ``score_file``'s own synthesized-empty-prediction fallback
(``eval/scoring.py``'s ``_EMPTY_PREDICTION_FACTORIES``), so this module does
not need to (and must not) duplicate that fallback itself; it only needs to
make sure the failure is never silent (CLAUDE.md: no silent failures).

:func:`ingest_baseline_responses` is the orchestrator the
``ingest-baseline-responses`` CLI command calls; the ``parse_task*_response``
functions above it are pure and independently testable.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Callable, Literal, Optional

from pydantic import BaseModel, ValidationError

from cochrane_bench.baseline.emit import Task2SampleManifest
from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl_atomic
from cochrane_bench.paths import baseline_dir, predictions_path, tier_paths
from cochrane_bench.schemas import (
    EligibilityCriteria,
    ScreeningDataset,
    ScreeningRecord,
    SearchStrategy,
    Task1Gold,
    Task3Gold,
    Tier,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


class Abstention(BaseModel):
    """One recorded parse failure. Task 1/3: one row per pmcid whose
    response could not be turned into a prediction. Task 2: one row per
    ``(pmcid, pmid)`` record. Saved to
    ``data/baseline/{tier}/{system}/{task}/abstentions.jsonl`` (append-only
    -- CLAUDE.md: never record a transient/negative outcome by silently
    dropping it)."""

    pmcid: str
    tier: Tier
    # "task2_review" (added 2026-09-21) is the whole-review-batch Task 2
    # variant's own abstention bucket -- see baseline/review_batch.py, which
    # writes these but never imports/changes anything else in this module
    # besides Abstention/_strip_fence (both reused, not forked).
    task: Literal["task1", "task2", "task3", "task2_review", "task2_fulltext_oa"]
    key: str
    reason: str
    raw_response_excerpt: str = ""


def _strip_fence(raw: str) -> str:
    """Strip a ```json ... ``` / ``` ... ``` wrapper if the WHOLE response is
    fenced (a common habit despite the prompt's explicit "no fences"
    instruction); otherwise return the input with only surrounding
    whitespace stripped. Never removes a fence that appears mid-string."""
    text = raw.strip()
    m = _FENCE_RE.match(text)
    return m.group(1).strip() if m else text


def _excerpt(raw: str, n: int = 500) -> str:
    return raw[:n]


def parse_task1_response(
    raw: str, pmcid: str, tier: Tier
) -> tuple[Optional[Task1Gold], Optional[str]]:
    """Returns ``(prediction, abstain_reason)`` -- exactly one is ``None``."""
    text = _strip_fence(raw)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json: {exc}"
    if not isinstance(data, dict):
        return None, f"response is not a JSON object (got {type(data).__name__})"
    objectives = data.get("objectives")
    if objectives is None:
        objectives = ""
    if not isinstance(objectives, str):
        return None, f"schema_validation_failed: objectives must be a string (got {type(objectives).__name__})"
    try:
        eligibility = EligibilityCriteria.model_validate(data.get("eligibility") or {})
        strategies = [
            SearchStrategy.model_validate(s) for s in (data.get("search_strategies") or [])
        ]
    except ValidationError as exc:
        return None, f"schema_validation_failed: {exc}"
    return (
        Task1Gold(
            pmcid=pmcid, tier=tier, objectives=objectives,
            eligibility=eligibility, search_strategies=strategies,
        ),
        None,
    )


def parse_task2_response(
    raw: str, pmid: str, title: str, abstract: str
) -> tuple[Optional[ScreeningRecord], Optional[str]]:
    """Returns ``(prediction, abstain_reason)``. ``title``/``abstract`` are
    the INPUT'S values (carried through unchanged) -- the model is asked for
    ``label`` only (see ``prompts.build_task2_prompt``)."""
    text = _strip_fence(raw)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json: {exc}"
    if not isinstance(data, dict):
        return None, f"response is not a JSON object (got {type(data).__name__})"
    label = data.get("label")
    if label not in ("included", "excluded"):
        return None, f"invalid_label: {label!r}"
    return ScreeningRecord(pmid=pmid, title=title, abstract=abstract, label=label), None


def parse_task3_response(
    raw: str, pmcid: str, tier: Tier
) -> tuple[Optional[Task3Gold], Optional[str]]:
    """Returns ``(prediction, abstain_reason)``. ``extraction_schema``/
    ``rows`` are never populated -- see the module docstring in
    ``baseline/inputs.py`` and the owner decision it points to."""
    text = _strip_fence(raw)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json: {exc}"
    if not isinstance(data, dict):
        return None, f"response is not a JSON object (got {type(data).__name__})"
    ids = data.get("included_study_ids")
    if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
        return None, f"invalid included_study_ids: {ids!r}"
    return Task3Gold(pmcid=pmcid, tier=tier, included_study_ids=ids), None


def call_llm(prompt: str, call_fn: Callable[[str], str]) -> str:
    """Injection point for a future live LLM call -- ``call_fn`` takes the
    fully-built prompt string and returns the model's raw text response,
    mirroring ``tasks/screening.py``'s ``fetch_fn`` injection convention.
    NOT wired into ``emit_baseline_prompts``/``ingest_baseline_responses``
    (or the CLI commands built on them) in this PR: those are deliberately
    prompt-emit / response-ingest, decoupled from any live call -- the
    actual LLM call happens out-of-process today (see
    ``baseline/__init__.py``'s module docstring). No LLM SDK dependency (not
    even an optional import) is added here; a future PR supplies
    ``call_fn`` and calls ``parse_task{1,2,3}_response`` on the result."""
    return call_fn(prompt)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def ingest_baseline_responses(
    tier: Tier,
    system: str,
    task: str,
    root: Path | None = None,
) -> dict[str, int]:
    """Read ``data/baseline/{tier}/{system}/{task}/responses/*.json`` (built
    out-of-process from the prompts ``emit_baseline_prompts`` wrote) and
    write ``data/predictions/{tier}/{system}/{task}.jsonl``.

    Resume/idempotency (task1/task3): re-parse and compare content so a
    shared prediction-file mtime cannot hide another response's update.
    Unchanged predictions count as ``skipped_existing`` without a write;
    each changed prediction replaces its pmcid's row via ``write_jsonl_atomic``
    immediately, preserving progress after each item. A missing
    response file is counted as ``missing_response`` (no attempt visible
    yet -- not a failure); a response file that exists but fails to parse is
    an :class:`Abstention` (a REAL, recorded failure) -- the two are
    deliberately different buckets, never conflated.

    Resume/idempotency (task2): the unit of work is one ``(pmcid, pmid)``
    record, not the whole review -- a review's :class:`ScreeningDataset` row
    can be "partially answered" when only some of its sampled pmids have a
    response file on disk yet. A pmid whose response was already parsed
    into the review's existing prediction row is never re-parsed, but a
    sampled pmid that gained a response file since the last run IS picked
    up and merged into that same row, so a review is never permanently
    stuck partial just because it was ingested once already. Because this
    means a review's row can be rewritten (not only appended), the
    predictions file for task2 is (re)written whole via
    :func:`~cochrane_bench.corpus.manifest.write_jsonl_atomic` whenever any
    row actually changes -- never via a second ``append_jsonl`` for the same
    pmcid, which would violate ``score_file``'s one-row-per-pmcid
    invariant. A review with no new response since last run costs nothing:
    it is counted ``skipped_existing`` and the file is left untouched.
    """
    if task not in ("task1", "task2", "task3"):
        raise ValueError(f"unknown task {task!r}; expected task1, task2, or task3")

    paths = tier_paths(tier, root)
    out_dir = baseline_dir(tier, system, task, root)
    responses_dir = out_dir / "responses"
    abstentions_path = out_dir / "abstentions.jsonl"
    pred_path = predictions_path(tier, system, task, root)

    counts = {
        "population": 0,
        "written": 0,
        "skipped_existing": 0,
        "missing_response": 0,
        "abstained": 0,
    }

    if task == "task1":
        golds = read_jsonl(paths["gold"] / GOLD_FILES["task1"], Task1Gold)
        counts["population"] = len(golds)
        existing = {row.pmcid: row for row in read_jsonl(pred_path, Task1Gold)}
        for gold in sorted(golds, key=lambda g: g.pmcid):
            response_path = responses_dir / f"{gold.pmcid}.json"
            if not response_path.exists():
                counts["skipped_existing" if gold.pmcid in existing else "missing_response"] += 1
                continue
            raw = response_path.read_text(encoding="utf-8")
            pred, reason = parse_task1_response(raw, gold.pmcid, tier)
            if pred is None:
                counts["abstained"] += 1
                append_jsonl(
                    abstentions_path,
                    Abstention(
                        pmcid=gold.pmcid,
                        tier=tier,
                        task="task1",
                        key=gold.pmcid,
                        reason=reason or "unknown",
                        raw_response_excerpt=_excerpt(raw),
                    ),
                )
                continue
            if pred == existing.get(gold.pmcid):
                counts["skipped_existing"] += 1
                continue
            existing[gold.pmcid] = pred
            write_jsonl_atomic(pred_path, existing.values())
            counts["written"] += 1

    elif task == "task3":
        golds = read_jsonl(paths["gold"] / GOLD_FILES["task3"], Task3Gold)
        counts["population"] = len(golds)
        existing = {row.pmcid: row for row in read_jsonl(pred_path, Task3Gold)}
        for gold in sorted(golds, key=lambda g: g.pmcid):
            response_path = responses_dir / f"{gold.pmcid}.json"
            if not response_path.exists():
                counts["skipped_existing" if gold.pmcid in existing else "missing_response"] += 1
                continue
            raw = response_path.read_text(encoding="utf-8")
            pred, reason = parse_task3_response(raw, gold.pmcid, tier)
            if pred is None:
                counts["abstained"] += 1
                append_jsonl(
                    abstentions_path,
                    Abstention(
                        pmcid=gold.pmcid,
                        tier=tier,
                        task="task3",
                        key=gold.pmcid,
                        reason=reason or "unknown",
                        raw_response_excerpt=_excerpt(raw),
                    ),
                )
                continue
            if pred == existing.get(gold.pmcid):
                counts["skipped_existing"] += 1
                continue
            existing[gold.pmcid] = pred
            write_jsonl_atomic(pred_path, existing.values())
            counts["written"] += 1

    else:  # task2
        datasets = read_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], ScreeningDataset)
        counts["population"] = len(datasets)
        # Keyed by pmcid (not a bare set) -- unlike task1/task3, an existing
        # row here can be *merged into*, not just skipped: see the
        # docstring's task2 paragraph.
        existing_by_pmcid: dict[str, ScreeningDataset] = {
            row.pmcid: row for row in read_jsonl(pred_path, ScreeningDataset)
        }
        manifest_path = out_dir / "sample_manifest.json"
        manifest: Optional[Task2SampleManifest] = None
        if manifest_path.exists():
            manifest = Task2SampleManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        else:
            logger.warning(
                "task2: no frozen sample manifest at %s -- run "
                "emit-baseline-prompts first; nothing to ingest",
                manifest_path,
            )

        # Full re-materialization of the predictions file: start from every
        # row already on disk, then overwrite only the pmcids that actually
        # gain new records this run. Never append -- task1/task3's
        # append_jsonl would create a second line for a pmcid that already
        # has one, which score_file's one-row-per-pmcid check rejects.
        final_by_pmcid: dict[str, ScreeningDataset] = dict(existing_by_pmcid)
        any_row_changed = False
        for dataset in sorted(datasets, key=lambda d: d.pmcid):
            pmcid = dataset.pmcid
            existing_row = existing_by_pmcid.get(pmcid)
            # Records already parsed into the existing row are done -- a
            # sampled pmid still missing from this dict (whether its
            # response file was never written, or was written but failed to
            # parse) is the only thing this run attempts.
            merged_records: dict[str, ScreeningRecord] = (
                {r.pmid: r for r in existing_row.records} if existing_row is not None else {}
            )
            already_done = set(merged_records)
            sampled_pmids = manifest.reviews.get(pmcid, []) if manifest else []
            records_by_pmid = {r.pmid: r for r in dataset.records}
            row_changed = False
            for pmid in sampled_pmids:
                if pmid in already_done:
                    continue
                response_path = responses_dir / f"{pmcid}__{pmid}.json"
                if not response_path.exists():
                    continue
                record = records_by_pmid.get(pmid)
                if record is None:
                    # Population drifted since the sample was frozen (e.g. a
                    # rebuilt task2_screening.jsonl no longer has this pmid)
                    # -- the frozen sample stays authoritative; this record
                    # simply has nothing to score against any more.
                    continue
                raw = response_path.read_text(encoding="utf-8")
                pred_record, reason = parse_task2_response(
                    raw, pmid, record.title, record.abstract
                )
                if pred_record is None:
                    counts["abstained"] += 1
                    append_jsonl(
                        abstentions_path,
                        Abstention(
                            pmcid=pmcid,
                            tier=tier,
                            task="task2",
                            key=f"{pmcid}__{pmid}",
                            reason=reason or "unknown",
                            raw_response_excerpt=_excerpt(raw),
                        ),
                    )
                    continue
                merged_records[pmid] = pred_record
                row_changed = True

            if row_changed:
                final_by_pmcid[pmcid] = ScreeningDataset(
                    pmcid=pmcid, tier=tier, records=list(merged_records.values())
                )
                counts["written"] += 1
                any_row_changed = True
            elif existing_row is not None:
                counts["skipped_existing"] += 1
            else:
                counts["missing_response"] += 1

        if any_row_changed:
            write_jsonl_atomic(
                pred_path,
                (
                    final_by_pmcid[dataset.pmcid]
                    for dataset in sorted(datasets, key=lambda d: d.pmcid)
                    if dataset.pmcid in final_by_pmcid
                ),
            )

    logger.info("ingest-baseline-responses %s/%s/%s: %s", tier, system, task, counts)
    return counts
