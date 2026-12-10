"""Task 2 "review batch" baseline harness: emit/ingest for
:class:`~cochrane_bench.baseline.inputs.Task2ReviewInput`, the whole-review
variant of Task 2's screening baseline.

Differs from ``baseline/emit.py``/``baseline/ingest.py``'s existing task2
handling in three ways:

* **One review, one input, one-or-more model calls** -- the whole review's
  screening population (every record ``task2_screening.jsonl`` carries for
  it) is judged, packed into as few character-budgeted chunks as possible,
  instead of one prompt per SAMPLED record.
* **Every record, not a sample** -- there is no ``Task2SampleManifest``/
  ``--sample-records`` here; the population is the review's own
  :class:`~cochrane_bench.schemas.ScreeningDataset` in full.
* **Presentation order is frozen, not left as gold's own order** -- see
  :func:`~cochrane_bench.baseline.inputs.build_task2_review_input`'s
  docstring for why the raw ``ScreeningDataset.records`` order itself leaks
  the label sequence (included records are listed before excluded ones).

Artifact layout, all under ``data/baseline/{tier}/{system}/task2_review/``
(via :func:`~cochrane_bench.paths.baseline_dir` with ``task="task2_review"``):

* ``inputs/{pmcid}.json`` -- one frozen :class:`Task2ReviewInput` per review
  (presentation order + chunk plan), written once and never rewritten by a
  later emit run (see :func:`emit_task2_review_prompts`).
* ``prompts/{pmcid}.txt`` (single-chunk review) or
  ``prompts/{pmcid}__cNN.txt`` (multi-chunk review, 2-digit zero-padded) --
  the literal prompt text for each chunk.
* ``responses/{pmcid}.json``/``.txt`` (or the ``__cNN`` variants) -- the
  out-of-process model's raw response for that chunk. Both extensions are
  accepted on ingest (see :func:`_resolve_response_path`) since the
  executor filling these in may write either.
* ``abstentions.jsonl`` -- one row per chunk whose response failed to parse
  (see :func:`parse_task2_review_response`), same shape as
  ``baseline/ingest.py``'s :class:`~cochrane_bench.baseline.ingest.Abstention`
  (reused, not forked -- its ``task`` Literal was extended with
  ``"task2_review"`` for this).
* ``decisions.jsonl`` -- one :class:`Task2ReviewDecision` row per
  ``(pmcid, pmid)`` for every review that has a prediction row, carrying the
  model's own ``label``/``reason`` for BOTH labels (owner decision
  2026-09-21: unlike the prediction file's ``ScreeningRecord``, which keeps
  ``exclusion_reason`` only for ``label == "excluded"`` by design -- see
  :func:`ingest_task2_review_responses`'s docstring -- this sidecar exists
  precisely so a QC tool (``eval/screening_qc.py``) can still see the
  model's own reasoning for an INCLUDED decision, e.g. when gold says
  excluded but the model included it).

Predictions land at
``data/predictions/{tier}/{system}/task2_review.jsonl`` (via
:func:`~cochrane_bench.paths.predictions_path`), in the SAME
:class:`~cochrane_bench.schemas.ScreeningDataset` shape gold's own
``task2_screening.jsonl`` uses, so
``eval.scoring.score_file("task2_fulltext", pred, gold)`` scores it with no
adapter -- exactly like the existing per-record task2 baseline.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from cochrane_bench.baseline.inputs import (
    DEFAULT_MAX_CHARS_TASK2_REVIEW,
    Task2ReviewInput,
    build_task2_review_input,
)
from cochrane_bench.baseline.ingest import Abstention, _strip_fence
from cochrane_bench.baseline.prompts import build_task2_review_prompt
from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl_atomic
from cochrane_bench.data_io.cochrane_xml import parse_review_xml
from cochrane_bench.paths import baseline_dir, predictions_path, tier_paths
from cochrane_bench.schemas import ScreeningDataset, ScreeningRecord, Tier
from cochrane_bench.tasks.build_gold import GOLD_FILES

logger = logging.getLogger(__name__)


def _chunk_key(pmcid: str, chunk_index: int, chunk_count: int) -> str:
    """The filename stem (no extension) for one chunk -- shared by prompt
    files, response files and abstention keys so all three line up by
    string equality. A single-chunk review keeps the plain ``{pmcid}`` key
    (no ``__c01`` suffix) so the common case matches task1/task3's
    one-file-per-pmcid naming."""
    if chunk_count <= 1:
        return pmcid
    return f"{pmcid}__c{chunk_index + 1:02d}"


def _excerpt(raw: str, n: int = 500) -> str:
    return raw[:n]


def _resolve_response_path(responses_dir: Path, key: str) -> Optional[Path]:
    """A response file may be written as either ``{key}.json`` or
    ``{key}.txt`` -- the out-of-process executor filling these in may use
    either extension. ``.json`` wins when both exist (a warning is logged
    for the ignored file rather than silently picking one) since it is the
    extension ``emit_task2_review_prompts``' own sibling artifacts
    (``inputs/*.json``) use."""
    json_path = responses_dir / f"{key}.json"
    txt_path = responses_dir / f"{key}.txt"
    json_exists = json_path.exists()
    txt_exists = txt_path.exists()
    if json_exists and txt_exists:
        logger.warning(
            "task2_review: both %s and %s exist for %s -- using .json, ignoring .txt",
            json_path,
            txt_path,
            key,
        )
    if json_exists:
        return json_path
    if txt_exists:
        return txt_path
    return None


def _validate_frozen_population(
    pmcid: str, input_path: Path, task_input: Task2ReviewInput, dataset: ScreeningDataset
) -> None:
    """Cross-check a frozen :class:`Task2ReviewInput`'s pmid set against the
    CURRENT :class:`~cochrane_bench.schemas.ScreeningDataset` for the same
    review. Shared by :func:`emit_task2_review_prompts` (before reusing a
    frozen input to emit more prompts) and
    :func:`ingest_task2_review_responses` (before accepting any response
    against it) -- both sides of the emit/ingest boundary must refuse the
    SAME drift the SAME way, or an ingest could silently score responses
    against pmids the corpus/gold no longer has (or miss ones it gained)
    even though emit itself would have refused to touch that review."""
    frozen_pmids = {r.pmid for r in task_input.records}
    current_pmids = {r.pmid for r in dataset.records}
    if frozen_pmids != current_pmids:
        raise ValueError(
            f"{pmcid}: frozen task2_review input at {input_path} covers "
            f"{len(frozen_pmids)} pmid(s) but the current screening "
            f"dataset for this review has {len(current_pmids)} -- delete "
            "the frozen input to rebuild it under this --system, or "
            "emit under a fresh --system name"
        )


class Task2ReviewDecision(BaseModel):
    """One row of the ``decisions.jsonl`` sidecar: the model's own
    ``label``/``reason`` for one ``(pmcid, pmid)``, kept for BOTH labels --
    unlike the prediction file's ``ScreeningRecord.exclusion_reason``, which
    is deliberately empty for ``label == "included"`` (see
    :func:`ingest_task2_review_responses`'s docstring for why that owner
    decision stands unchanged). This sidecar exists so a QC tool
    (``eval/screening_qc.py``) can still see the model's own reasoning when
    it included a candidate gold excluded -- exactly the case an empty
    ``exclusion_reason`` would otherwise hide."""

    pmcid: str
    pmid: str
    label: str
    reason: str = ""


# ---------------------------------------------------------------------------
# Response parsing (pure, independently testable)
# ---------------------------------------------------------------------------
def parse_task2_review_response(
    raw: str, expected_pmids: list[str]
) -> tuple[Optional[list[tuple[str, str, str]]], Optional[str]]:
    """Returns ``(decisions, abstain_reason)`` -- exactly one is ``None``.
    ``decisions`` is ``[(pmid, label, reason), ...]`` in the SAME order as
    ``expected_pmids`` (not the model's own JSON order -- see below).

    A response is accepted only as a WHOLE: it must be a JSON object with a
    ``decisions`` list, each entry a dict with a string ``pmid``, a
    ``label`` in ``{"included", "excluded"}``, and an optional string
    ``reason`` (defaults to ``""``); ``pmid`` values must be unique; and the
    set of ``pmid`` values must equal ``expected_pmids`` EXACTLY (as sets --
    a missing or an extra pmid is a failure, with counts, never a silent
    partial accept). This function never accepts a partial decision set."""
    text = _strip_fence(raw)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json: {exc}"
    if not isinstance(data, dict):
        return None, f"response is not a JSON object (got {type(data).__name__})"
    decisions = data.get("decisions")
    if not isinstance(decisions, list):
        return None, f"decisions must be a list (got {type(decisions).__name__})"

    by_pmid: dict[str, tuple[str, str]] = {}
    for i, item in enumerate(decisions):
        if not isinstance(item, dict):
            return None, f"decisions[{i}] is not a JSON object"
        pmid = item.get("pmid")
        label = item.get("label")
        reason = item.get("reason", "")
        if reason is None:
            reason = ""
        if not isinstance(pmid, str):
            return None, f"decisions[{i}].pmid must be a string (got {type(pmid).__name__})"
        if label not in ("included", "excluded"):
            return None, f"decisions[{i}].label invalid: {label!r}"
        if not isinstance(reason, str):
            return None, f"decisions[{i}].reason must be a string (got {type(reason).__name__})"
        if pmid in by_pmid:
            return None, f"duplicate pmid in decisions: {pmid!r}"
        by_pmid[pmid] = (label, reason)

    expected_set = set(expected_pmids)
    got_set = set(by_pmid)
    if got_set != expected_set:
        missing = sorted(expected_set - got_set)
        extra = sorted(got_set - expected_set)
        parts = []
        if missing:
            parts.append(f"missing {len(missing)} pmid(s): {missing}")
        if extra:
            parts.append(f"extra {len(extra)} pmid(s): {extra}")
        return None, "pmid_set_mismatch: " + "; ".join(parts)

    return [(pmid, by_pmid[pmid][0], by_pmid[pmid][1]) for pmid in expected_pmids], None


# ---------------------------------------------------------------------------
# emit
# ---------------------------------------------------------------------------
def emit_task2_review_prompts(
    tier: Tier,
    system: str,
    limit: Optional[int] = None,
    max_chars: int = DEFAULT_MAX_CHARS_TASK2_REVIEW,
    root: Path | None = None,
) -> dict[str, int]:
    """Write one frozen :class:`Task2ReviewInput` and one-or-more prompt
    files per review. Population is EVERY review in
    ``task2_screening.jsonl`` (no sampling -- see the module docstring).

    ``limit`` caps the number of NEW reviews attempted this call (a review
    whose input AND every chunk's prompt already exist does not consume the
    budget), mirroring ``baseline/emit.py``'s ``emit_baseline_prompts``.

    A review whose ``inputs/{pmcid}.json`` already exists is NEVER
    rebuilt -- its presentation order/chunk plan is frozen on first use. If
    that frozen file's pmid set no longer matches the current
    ``ScreeningDataset`` for this pmcid (e.g. the corpus/gold was rebuilt
    since), this raises ``ValueError`` naming the pmcid rather than silently
    re-shuffling under a system name that already has partial responses on
    disk for the old order.

    A missing/unparseable raw XML file is counted ``missing_source`` and
    logged, never silently skipped -- same treatment
    ``data_io.cochrane_xml.parse_review_xml`` already gives a fatal parse
    error (it returns a ``ReviewDocument`` with a ``"fatal:"``-prefixed
    parse warning rather than raising, which this function detects)."""
    paths = tier_paths(tier, root)
    out_dir = baseline_dir(tier, system, "task2_review", root)
    inputs_dir = out_dir / "inputs"
    prompts_dir = out_dir / "prompts"

    counts = {
        "population": 0,
        "inputs_written": 0,
        "inputs_reused": 0,
        "prompts_emitted": 0,
        "prompts_skipped_existing": 0,
        "missing_source": 0,
        "chunks_total": 0,
        "records_total": 0,
    }

    datasets = read_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], ScreeningDataset)
    counts["population"] = len(datasets)

    # First pass: for every review whose input is already frozen, verify it
    # and count already-satisfied prompts -- this happens regardless of
    # `limit` (a review that is fully done never consumes budget, but a
    # frozen input's pmid set is always cross-checked against the current
    # dataset). Reviews with no frozen input yet are queued as `todo`
    # (their consistency check happens once the input is built).
    todo: list[tuple[ScreeningDataset, Optional[Task2ReviewInput], Optional[list[int]]]] = []
    for dataset in sorted(datasets, key=lambda d: d.pmcid):
        pmcid = dataset.pmcid
        input_path = inputs_dir / f"{pmcid}.json"
        if not input_path.exists():
            todo.append((dataset, None, None))
            continue
        task_input = Task2ReviewInput.model_validate_json(
            input_path.read_text(encoding="utf-8")
        )
        _validate_frozen_population(pmcid, input_path, task_input, dataset)
        counts["inputs_reused"] += 1
        counts["chunks_total"] += len(task_input.chunks)
        counts["records_total"] += len(task_input.records)
        chunk_count = len(task_input.chunks)
        missing_chunks = [
            i
            for i in range(chunk_count)
            if not (prompts_dir / f"{_chunk_key(pmcid, i, chunk_count)}.txt").exists()
        ]
        counts["prompts_skipped_existing"] += chunk_count - len(missing_chunks)
        if missing_chunks:
            todo.append((dataset, task_input, missing_chunks))

    if limit is not None:
        todo = todo[:limit]

    for dataset, task_input, missing_chunks in todo:
        pmcid = dataset.pmcid
        if task_input is None:
            xml_path = paths["raw"] / f"{pmcid}.xml"
            if not xml_path.exists():
                counts["missing_source"] += 1
                logger.warning("task2_review: no raw XML for %s (%s)", pmcid, tier)
                continue
            xml_text = xml_path.read_text(encoding="utf-8")
            review = parse_review_xml(xml_text, pmcid)
            if any(w.startswith("fatal:") for w in review.parse_warnings):
                counts["missing_source"] += 1
                logger.warning(
                    "task2_review: unparseable raw XML for %s (%s): %s",
                    pmcid,
                    tier,
                    review.parse_warnings,
                )
                continue
            task_input = build_task2_review_input(
                review.objectives, review.eligibility, dataset, max_chars=max_chars
            )
            input_path = inputs_dir / f"{pmcid}.json"
            input_path.parent.mkdir(parents=True, exist_ok=True)
            input_path.write_text(task_input.model_dump_json(indent=2), encoding="utf-8")
            counts["inputs_written"] += 1
            counts["chunks_total"] += len(task_input.chunks)
            counts["records_total"] += len(task_input.records)
            missing_chunks = list(range(len(task_input.chunks)))

        chunk_count = len(task_input.chunks)
        for i in missing_chunks:
            prompt_path = prompts_dir / f"{_chunk_key(pmcid, i, chunk_count)}.txt"
            if prompt_path.exists():
                # Can only happen if a previous iteration of this same call
                # already wrote it (never for a re-run -- see the first pass
                # above), but stays a no-overwrite check regardless.
                counts["prompts_skipped_existing"] += 1
                continue
            prompt = build_task2_review_prompt(task_input, i, chunk_count)
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")
            counts["prompts_emitted"] += 1

    logger.info("emit-task2-review-prompts %s/%s: %s", tier, system, counts)
    return counts


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------
def ingest_task2_review_responses(
    tier: Tier,
    system: str,
    root: Path | None = None,
) -> dict[str, int]:
    """Read every chunk's response file for each review and write
    ``data/predictions/{tier}/{system}/task2_review.jsonl``.

    A review's prediction row is written ONLY when EVERY chunk's response
    exists and parses successfully -- there is no partial-row merge here
    (unlike ``baseline/ingest.py``'s existing task2 handling, which merges
    late-arriving per-record responses into an existing row): this
    variant's unit of work is chunks of ONE review, and a half-answered
    review has no well-formed prediction to score yet. Such a review is
    counted ``partial`` and left untouched -- re-running this function once
    the remaining chunks' responses land picks it up automatically (no
    special resume flag needed, since nothing was written for it yet).

    Resume/idempotency: a review whose freshly-assembled row is byte-equal
    to what is already in the predictions file is counted
    ``skipped_existing`` and the file is left untouched; a changed or new
    row triggers a single whole-file rewrite via
    :func:`~cochrane_bench.corpus.manifest.write_jsonl_atomic` (same
    one-row-per-pmcid invariant ``score_file`` requires).

    A chunk's ``exclusion_reason`` is populated from the model's own
    ``reason`` ONLY when that chunk's decision was ``"excluded"`` (owner
    decision 2026-09-21: ``score_task2_fulltext`` ROUGE-scores exclusion
    reasons against gold only for excluded records, and an "included"
    record's reason would score against nothing meaningful). This
    prediction-file semantic is kept EXACTLY as-is -- the model's reason for
    an included decision is not lost, it is written instead to the
    ``decisions.jsonl`` sidecar (see :class:`Task2ReviewDecision` and the
    module docstring) alongside every other decision, for both labels.

    The sidecar's own change tracking is INDEPENDENT of the predictions
    file's (``counts["decisions_written"]`` counts reviews whose sidecar
    rows changed, separately from ``counts["written"]``/
    ``"skipped_existing"``, which are about the predictions file only) --
    this matters concretely, not just as bookkeeping: a re-ingested response
    that only changes an INCLUDED decision's ``reason`` produces a `new_row`
    byte-identical to the existing prediction (an included record's
    ``exclusion_reason`` is always ``""``, so that text never reaches
    ``ScreeningRecord`` at all -- see above), which would leave
    ``any_changed`` False and the sidecar silently stuck on the old reason
    if the sidecar rewrite were gated on ``any_changed`` alone. So each
    review's freshly-assembled decision rows are compared against that
    review's own existing sidecar rows (not against ``any_changed``), and
    the sidecar is rewritten (whole, via ``write_jsonl_atomic``, in the same
    review/record order as the predictions file) whenever ANY review's rows
    differ, or the sidecar file is missing entirely (e.g. it was deleted) --
    so it never silently goes stale relative to what ``final_by_pmcid``
    actually holds, regardless of whether the predictions file itself
    changed this run. A review with no prediction row has no decision rows,
    by construction (the sidecar is built by walking ``final_by_pmcid``,
    never the raw population). A review whose row survives unchanged from a
    PRIOR run, for which this run could not recompute decisions (its
    response files are no longer on disk), falls back to that review's own
    existing sidecar rows rather than dropping them -- an edge case that
    should not arise in practice, since response files are never deleted by
    this harness."""
    paths = tier_paths(tier, root)
    out_dir = baseline_dir(tier, system, "task2_review", root)
    inputs_dir = out_dir / "inputs"
    responses_dir = out_dir / "responses"
    abstentions_path = out_dir / "abstentions.jsonl"
    pred_path = predictions_path(tier, system, "task2_review", root)
    decisions_path = out_dir / "decisions.jsonl"

    counts = {
        "population": 0,
        "written": 0,
        "skipped_existing": 0,
        "partial": 0,
        "missing_response": 0,
        "abstentions": 0,
        # Reviews whose decisions.jsonl rows changed this run -- tracked
        # independently of "written"/"skipped_existing" (which are about
        # the predictions file only). See the docstring above for why.
        "decisions_written": 0,
    }

    datasets = read_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], ScreeningDataset)
    counts["population"] = len(datasets)
    existing_by_pmcid: dict[str, ScreeningDataset] = {
        row.pmcid: row for row in read_jsonl(pred_path, ScreeningDataset)
    }
    final_by_pmcid: dict[str, ScreeningDataset] = dict(existing_by_pmcid)
    any_changed = False
    any_decisions_changed = False

    # Existing sidecar rows, grouped by pmcid (preserving on-disk order) --
    # only used as a fallback for a pmcid this run could not recompute (see
    # the docstring above).
    existing_decisions_by_pmcid: dict[str, list[Task2ReviewDecision]] = {}
    for row in read_jsonl(decisions_path, Task2ReviewDecision):
        existing_decisions_by_pmcid.setdefault(row.pmcid, []).append(row)
    # Freshly (re)computed this run, for every review whose response set is
    # complete AND parses -- i.e. every review that reaches the
    # written/skipped_existing branch below, whether or not its row
    # actually changed.
    fresh_decisions_by_pmcid: dict[str, list[Task2ReviewDecision]] = {}

    for dataset in sorted(datasets, key=lambda d: d.pmcid):
        pmcid = dataset.pmcid
        input_path = inputs_dir / f"{pmcid}.json"
        if not input_path.exists():
            counts["missing_response"] += 1
            logger.warning(
                "task2_review: no frozen input for %s (%s) -- run "
                "emit-task2-review-prompts first",
                pmcid,
                tier,
            )
            continue
        task_input = Task2ReviewInput.model_validate_json(
            input_path.read_text(encoding="utf-8")
        )
        _validate_frozen_population(pmcid, input_path, task_input, dataset)
        chunk_count = len(task_input.chunks)

        decisions_by_pmid: dict[str, tuple[str, str]] = {}
        chunks_with_response = 0
        for i, pmids in enumerate(task_input.chunks):
            key = _chunk_key(pmcid, i, chunk_count)
            response_path = _resolve_response_path(responses_dir, key)
            if response_path is None:
                continue
            chunks_with_response += 1
            raw = response_path.read_text(encoding="utf-8")
            decisions, reason = parse_task2_review_response(raw, pmids)
            if decisions is None:
                counts["abstentions"] += 1
                append_jsonl(
                    abstentions_path,
                    Abstention(
                        pmcid=pmcid,
                        tier=tier,
                        task="task2_review",
                        key=key,
                        reason=reason or "unknown",
                        raw_response_excerpt=_excerpt(raw),
                    ),
                )
                continue
            for pmid, label, model_reason in decisions:
                decisions_by_pmid[pmid] = (label, model_reason)

        if chunks_with_response == 0:
            counts["missing_response"] += 1
            continue
        if len(decisions_by_pmid) != len(task_input.records):
            counts["partial"] += 1
            continue

        records = []
        for record in task_input.records:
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
        # Every label's reason, not just excluded's -- see Task2ReviewDecision.
        fresh_rows = [
            Task2ReviewDecision(
                pmcid=pmcid,
                pmid=record.pmid,
                label=decisions_by_pmid[record.pmid][0],
                reason=decisions_by_pmid[record.pmid][1],
            )
            for record in task_input.records
        ]
        fresh_decisions_by_pmcid[pmcid] = fresh_rows
        # Compared against THIS review's own existing sidecar rows, never
        # against `any_changed` -- a response that only changes an included
        # decision's reason leaves `new_row` (and so `any_changed`)
        # untouched, but must still update the sidecar (see the docstring).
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

    logger.info("ingest-task2-review-responses %s/%s: %s", tier, system, counts)
    return counts
