"""Orchestrates ``emit-baseline-prompts``: reads a tier's gold population +
raw XML, builds each task's input via ``baseline/inputs.py``, and writes one
prompt ``.txt`` file per unit of work to
``data/baseline/{tier}/{system}/{task}/prompts/{key}.txt``.

This module makes no network/LLM call -- it is pure file I/O over
already-fetched raw XML and already-built gold -- but still follows
CLAUDE.md's batch-network-jobs resume/persistence rules, because the
downstream step (an out-of-process LLM call per prompt file) is exactly the
kind of long-running, crash-prone loop those rules exist for, and this stage
sets up the resumability the next one relies on:

* A key whose prompt file already exists is skipped, never overwritten
  (resume-safe: a partial run picks up at the first unprocessed unit of
  work).
* Task 2's per-review record sample is drawn once and FROZEN to
  ``sample_manifest.json`` on first use (see :class:`Task2SampleManifest`) so
  a resumed or re-run ``emit-baseline-prompts`` always targets the exact same
  records -- otherwise a later run with the corpus's own
  ``task2_screening.jsonl`` unchanged but a different RNG draw would silently
  redefine "the sample" out from under an in-flight/partial ingest.
* A missing/unparseable raw XML file is logged and counted
  (``missing_source``), never silently skipped.
"""

from __future__ import annotations

import logging
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from cochrane_bench.baseline.inputs import (
    build_task1_input,
    build_task2_input,
    build_task3_input,
)
from cochrane_bench.baseline.prompts import (
    build_task1_prompt,
    build_task2_prompt,
    build_task3_prompt,
)
from cochrane_bench.corpus.manifest import read_jsonl
from cochrane_bench.data_io.cochrane_xml import parse_review_xml
from cochrane_bench.paths import baseline_dir, tier_paths
from cochrane_bench.schemas import ScreeningDataset, Task1Gold, Task3Gold, Tier
from cochrane_bench.tasks.build_gold import GOLD_FILES

logger = logging.getLogger(__name__)


class Task2SampleManifest(BaseModel):
    """Frozen at the first ``emit-baseline-prompts`` run for
    ``(tier, system, task2)`` so an interrupted/resumed run always targets
    the SAME sampled records (CLAUDE.md: "標本抽出を伴う処理は、初回にサン
    プルを凍結して永続化する") -- same pattern as
    ``scripts/audit_task2_recall.py``'s own ``SampleManifest``. Saved to
    ``data/baseline/{tier}/{system}/task2/sample_manifest.json``.

    ``reviews`` maps pmcid -> the sampled pmid list (sorted; sample order
    itself carries no meaning since screening is per-record independent
    classification). The population sampled FROM is each review's own
    ``ScreeningDataset.records`` (``task2_screening.jsonl``), restricted to
    pmcids that also carry Task 2 gold (``task2_search_screen.jsonl`` --
    see :func:`freeze_or_load_task2_sample`)."""

    seed: int
    sample_records: int
    tier: Tier
    reviews: dict[str, list[str]] = Field(default_factory=dict)


def freeze_or_load_task2_sample(
    manifest_path: Path,
    datasets: list[ScreeningDataset],
    seed: int,
    sample_records: int,
    tier: Tier,
) -> Task2SampleManifest:
    """Load ``manifest_path`` if it already exists (raising if this call's
    ``seed``/``sample_records`` disagree with what was frozen -- a silent
    mismatch would mean two different "samples" both claim the same file);
    otherwise draw and persist a fresh one.

    Sampling is PER REVIEW (up to ``sample_records`` pmids drawn from that
    review's own ``ScreeningDataset.records``, or all of them if the review
    has fewer) -- ``--sample-records`` names records-per-review, not a
    corpus-wide total. Reviews are iterated in sorted-pmcid order so the same
    ``seed`` reproduces the same draw regardless of ``datasets``' incoming
    order (e.g. read_jsonl's file order)."""
    if manifest_path.exists():
        manifest = Task2SampleManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        if (manifest.seed, manifest.sample_records) != (seed, sample_records):
            raise ValueError(
                f"{manifest_path} was frozen with seed={manifest.seed} "
                f"sample_records={manifest.sample_records}, but this run "
                f"asked for seed={seed} sample_records={sample_records} -- "
                "rerun with the manifest's own parameters, or emit under a "
                "fresh --system name to draw a new sample"
            )
        return manifest

    rng = random.Random(seed)
    reviews: dict[str, list[str]] = {}
    for dataset in sorted(datasets, key=lambda d: d.pmcid):
        pmids = [r.pmid for r in dataset.records]
        n = min(sample_records, len(pmids))
        reviews[dataset.pmcid] = sorted(rng.sample(pmids, n)) if n else []
    manifest = Task2SampleManifest(
        seed=seed, sample_records=sample_records, tier=tier, reviews=reviews
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def _read_xml_root(raw_path: Path) -> Optional[ET.Element]:
    if not raw_path.exists():
        return None
    try:
        return ET.fromstring(raw_path.read_text(encoding="utf-8"))
    except ET.ParseError:
        return None


def emit_baseline_prompts(
    tier: Tier,
    system: str,
    task: str,
    limit: Optional[int] = None,
    sample_records: int = 20,
    seed: int = 42,
    root: Path | None = None,
    max_chars: Optional[int] = None,
) -> dict[str, int]:
    """Write prompt files for one ``(tier, system, task)``.

    ``limit`` caps the number of NEW units of work attempted this call
    (reviews for task1/task3; reviews with at least one still-pending sampled
    record for task2) -- a review already fully emitted does not consume the
    budget, so repeated small ``--limit`` calls make steady forward progress
    instead of re-scanning completed work. Returns per-run counts;
    :func:`logger.info` (and the CLI command built on this function) always
    logs them, even when everything was 0 (CLAUDE.md: no silent
    zero-item runs).

    ``max_chars`` overrides ``baseline/inputs.py``'s
    ``DEFAULT_MAX_CHARS_TASK1``/``DEFAULT_MAX_CHARS_TASK3`` for task1/task3
    only (``None`` keeps each builder's own default) -- it never reaches
    task2's eligibility-text cap, which stays at
    ``DEFAULT_MAX_CHARS_TASK2_ELIGIBILITY`` regardless of this argument.
    """
    if task not in ("task1", "task2", "task3"):
        raise ValueError(f"unknown task {task!r}; expected task1, task2, or task3")

    paths = tier_paths(tier, root)
    out_dir = baseline_dir(tier, system, task, root)
    prompts_dir = out_dir / "prompts"

    counts = {"population": 0, "emitted": 0, "skipped_existing": 0, "missing_source": 0}

    if task in ("task1", "task3"):
        gold_model = Task1Gold if task == "task1" else Task3Gold
        golds = read_jsonl(paths["gold"] / GOLD_FILES[task], gold_model)
        counts["population"] = len(golds)

        todo = []
        for gold in sorted(golds, key=lambda g: g.pmcid):
            if (prompts_dir / f"{gold.pmcid}.txt").exists():
                counts["skipped_existing"] += 1
            else:
                todo.append(gold)
        if limit is not None:
            todo = todo[:limit]

        build_input = build_task1_input if task == "task1" else build_task3_input
        build_prompt = build_task1_prompt if task == "task1" else build_task3_prompt
        for gold in todo:
            root_elem = _read_xml_root(paths["raw"] / f"{gold.pmcid}.xml")
            if root_elem is None:
                counts["missing_source"] += 1
                logger.warning(
                    "%s: no/unparseable raw XML for %s (%s)", task, gold.pmcid, tier
                )
                continue
            build_kwargs: dict = {}
            if max_chars is not None:
                build_kwargs["max_chars"] = max_chars
            if task == "task1":
                # Task 3 deliberately never gets this -- see
                # baseline/inputs.py's build_task3_input docstring (its own
                # Supplementary Material export carries the Characteristics
                # tables that ARE Task 3's gold).
                build_kwargs["supplementary_dir"] = paths["pmc_supplementary"] / gold.pmcid
            task_input = build_input(root_elem, gold.pmcid, tier, **build_kwargs)
            prompt_path = prompts_dir / f"{gold.pmcid}.txt"
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(build_prompt(task_input), encoding="utf-8")
            counts["emitted"] += 1

    else:  # task2
        datasets = read_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], ScreeningDataset)
        counts["population"] = len(datasets)
        manifest = freeze_or_load_task2_sample(
            out_dir / "sample_manifest.json", datasets, seed, sample_records, tier
        )
        datasets_by_pmcid = {d.pmcid: d for d in datasets}

        pending_reviews = []
        for pmcid in sorted(manifest.reviews):
            sampled_pmids = manifest.reviews[pmcid]
            still_pending = [
                pmid
                for pmid in sampled_pmids
                if not (prompts_dir / f"{pmcid}__{pmid}.txt").exists()
            ]
            counts["skipped_existing"] += len(sampled_pmids) - len(still_pending)
            if still_pending:
                pending_reviews.append(pmcid)
        if limit is not None:
            pending_reviews = pending_reviews[:limit]

        for pmcid in pending_reviews:
            dataset = datasets_by_pmcid.get(pmcid)
            xml_path = paths["raw"] / f"{pmcid}.xml"
            if dataset is None or not xml_path.exists():
                counts["missing_source"] += 1
                logger.warning("task2: no raw XML for %s (%s)", pmcid, tier)
                continue
            review = parse_review_xml(xml_path.read_text(encoding="utf-8"), pmcid)
            records_by_pmid = {r.pmid: r for r in dataset.records}
            for pmid in manifest.reviews[pmcid]:
                prompt_path = prompts_dir / f"{pmcid}__{pmid}.txt"
                if prompt_path.exists():
                    continue
                record = records_by_pmid.get(pmid)
                if record is None:
                    counts["missing_source"] += 1
                    logger.warning(
                        "task2: sampled pmid %s no longer in %s's screening "
                        "records (%s)",
                        pmid,
                        pmcid,
                        tier,
                    )
                    continue
                task_input = build_task2_input(review.eligibility, record, pmcid, tier)
                prompt_path.parent.mkdir(parents=True, exist_ok=True)
                prompt_path.write_text(build_task2_prompt(task_input), encoding="utf-8")
                counts["emitted"] += 1

    logger.info("emit-baseline-prompts %s/%s/%s: %s", tier, system, task, counts)
    return counts
