"""Tier-aware path resolution.

The single choke point for turning a ``tier`` name into input/output
directories. Routing every read/write through :func:`tier_paths` is how the
``cc-by`` / ``cc-by-nc`` separation is enforced -- no code path should build a
data path by string-concatenation elsewhere.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from cochrane_bench.config.settings import PROJECT_ROOT

VALID_TIERS = ("cc-by", "cc-by-nc")

# Environment override for the data root. Lets you point the tool (or a test)
# at a scratch directory without touching the repo tree.
DATA_ROOT_ENV = "COCHRANE_BENCH_DATA_ROOT"

# Baseline-harness task keys: deliberately NOT the same set as
# eval.scoring._TASK_MODELS ("task2_fulltext" is the scorer key for task2's
# ScreeningDataset shape) -- data/predictions and data/baseline are laid out
# by the MODEL-FACING tasks only; a caller scores task2's (or task2_review's)
# predictions by passing task="task2_fulltext" *to score_file*, not by
# naming a task2_fulltext directory here. "task2_review" (added 2026-09-21)
# is the whole-review-batch Task 2 variant -- see baseline/review_batch.py --
# kept distinct from "task2" (the per-record-sample variant) so the two
# never share a predictions/baseline directory.
_BASELINE_TASKS = ("task1", "task2", "task3", "task2_review", "task2_fulltext_oa")
_SAFE_PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _validate_path_segment(value: str, what: str) -> None:
    """Reject anything that isn't a plain single path component -- guards
    against a `--system`/`--task` value that (accidentally or not) contains
    '/', '\\', or '..' and escapes data/predictions or data/baseline."""
    if not value or not _SAFE_PATH_SEGMENT_RE.match(value):
        raise ValueError(
            f"invalid {what} {value!r}: must contain only letters, digits, "
            "'_', '-', '.' (no path separators)"
        )


def data_root() -> Path:
    override = os.environ.get(DATA_ROOT_ENV)
    return Path(override) if override else PROJECT_ROOT


def tier_paths(tier: str, root: Path | None = None) -> dict[str, Path]:
    """Return the canonical directories/files for a tier.

    Raises ValueError for an unknown tier so a typo can never silently write
    into the wrong (or a brand-new) location.
    """
    if tier not in VALID_TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {VALID_TIERS}")
    root = Path(root) if root is not None else data_root()
    return {
        "manifest": root / "data" / "processed" / tier / "corpus_manifest.jsonl",
        "raw": root / "data" / "raw" / tier / "pmc_xml",
        # Extracted PMC OA-package "Supplementary Material" HTML (2024+ reviews
        # externalize Characteristics-of-studies tables / search strategies
        # there -- see cochrane_supplementary_html.py). One subdir per PMCID.
        "pmc_supplementary": root / "data" / "raw" / tier / "pmc_supplementary",
        # Numeric extraction: resumable report lookup, built links/tasks, local texts.
        "numeric_report_link_cache": root / "data" / "interim" / tier / "numeric_report_link_cache.jsonl",
        "numeric_report_links": root / "data" / "processed" / tier / "numeric_report_links.jsonl",
        "rob_report_links": root / "data" / "processed" / tier / "rob_report_links.jsonl",
        "rob_tasks": root / "data" / "processed" / tier / "rob_tasks",
        "included_fulltext": root / "data" / "raw" / tier / "included_fulltext",
        "screening_fulltext_link_cache": root / "data" / "interim" / tier / "screening_fulltext_link_cache.jsonl",
        "screening_fulltext": root / "data" / "raw" / tier / "screening_fulltext",
        "numeric_tasks": root / "data" / "processed" / tier / "numeric_tasks",
        "parsed": root / "data" / "interim" / tier / "parsed",
        # Task 2 evidence parsed+joined from a review's RevMan data-package
        # zip (see data_io/cochrane_data_package.py). Independent of "parsed"
        # -- built by build-task2-evidence, never by fetch/reparse-all.
        "task2_evidence": root / "data" / "interim" / tier / "task2_evidence",
        # PubMed-verified resolution of each Task2Evidence reference -- both
        # the durable audit trail and the cross-run/cross-reference dedup
        # cache for tasks/resolve_task2_pmids.py (see ReferenceResolution).
        "pmid_resolution_cache": root / "data" / "interim" / tier / "pmid_resolution_cache.jsonl",
        # ArticleRecord cache keyed by PMID, persisted across runs so
        # re-verifying resolve_task2_pmids.py's ReferenceResolution rows
        # after a matching-logic change (e.g. a normalize_title-vs-
        # citation_match_key fix) costs zero EFetch calls -- see
        # resolve_task2_pmids._prewarm_record_cache. Entries are never
        # invalidated or refreshed -- deliberate, not an oversight: this is a
        # reproducibility benchmark, so a PMID's record should stay pinned to
        # whatever PubMed returned when it was first fetched rather than
        # silently drifting if PubMed later corrects it. To force a re-fetch
        # (e.g. after suspecting a stale/wrong upstream record), delete this
        # file (or the specific tier's copy) and re-run.
        "efetch_record_cache": root / "data" / "interim" / tier / "efetch_record_cache.jsonl",
        # Issue #17 study-level chunk B: year-free title+author PubMed
        # candidate DISCOVERY for still-unresolved worklist references (see
        # schemas.Task2DiscoveryRow / tasks/discover_study_candidates.py).
        # Under interim/ (not processed/), same reasoning as
        # pmid_resolution_cache/efetch_record_cache -- a durable, rebuildable
        # network cache, not a place a human writes to directly.
        "study_worklist_discovery": root
        / "data"
        / "interim"
        / tier
        / "study_worklist_discovery.jsonl",
        "gold": root / "data" / "processed" / tier / "gold",
        # Task B: one human GoldReviewVerdict JSON file per reviewed PMCID.
        "gold_review": root / "data" / "processed" / tier / "gold_review",
        # Issue #17 step 0: the frozen "no verified PubMed PMID" study
        # worklist (see schemas.Task2StudyWorklistEntry). Under processed/
        # (not interim/) -- same reasoning as gold_review -- because this
        # file accumulates human adjudication over time rather than being a
        # disposable rebuild of upstream data.
        "task2_study_worklist": root / "data" / "processed" / tier / "task2_study_worklist.jsonl",
        # Sidecar for rows a --refreeze drops that already carry human (or
        # automated) adjudication -- freeze_study_worklist appends to this
        # rather than overwriting, so adjudication survives even when a study
        # leaves the frozen population. Never read by the builder itself.
        "task2_study_worklist_dropped": root
        / "data"
        / "processed"
        / tier
        / "task2_study_worklist_dropped.jsonl",
        # Issue #17's curated adjudication ledger (see
        # schemas.Task2AdjudicationLedgerEntry): one row per human-confirmed
        # pmid<->study pairing, merged into gold by
        # tasks/build_gold.build_gold_for_tier. Under processed/ (not
        # interim/), same reasoning as task2_study_worklist -- this file
        # holds human judgment that exists nowhere else.
        "task2_adjudication_ledger": root
        / "data"
        / "processed"
        / tier
        / "task2_adjudication_ledger.jsonl",
        # The mirror-image file: one human verdict that a candidate PMID
        # queued against a study is NOT that study (see
        # schemas.Task2CandidateRejection). Under processed/, same reasoning
        # as task2_adjudication_ledger above -- this file holds human
        # judgment that exists nowhere else. Read directly by the
        # adjudication view builder (review_app/adjudication.py) to drop
        # rejected candidates from what still needs attention; never merged
        # into gold -- a rejection is a verdict about one candidate, not a
        # claim the study has no PubMed record at all.
        "task2_candidate_rejection": root
        / "data"
        / "processed"
        / tier
        / "task2_candidate_rejection.jsonl",
        # Study-level terminal determination (see schemas.Task2StudyClosure):
        # a human verdict that CLOSES a whole study out of issue #17's human
        # queue -- no_verified_pmid/ambiguous/insufficient_metadata -- once
        # every known candidate for it has been rejected or judged
        # unusable. Under processed/, same reasoning as
        # task2_candidate_rejection immediately above: this file holds human
        # judgment that exists nowhere else. PMID-free (see that model's
        # docstring) and deliberately NOT folded into
        # task2_study_worklist.jsonl's own `state` column -- read live by
        # review_app/adjudication.py and tasks/task2_study_status.py (the
        # single place that projects a study's EFFECTIVE status from
        # worklist + ledger + rejection + closure), the same "the closed
        # fact lives in its own file, not the worklist row" design
        # task2_candidate_rejection already uses.
        "task2_study_closure": root
        / "data"
        / "processed"
        / tier
        / "task2_study_closure.jsonl",
        # Issue #17 study-level chunk A: the human-adjudication queue -- one
        # (study, reference, candidate PMID) edge per row (see
        # schemas.Task2AdjudicationQueueRow). Fully regenerated by every
        # process-study-worklist run (tasks/process_study_worklist.py);
        # never a place a human writes to -- that's task2_adjudication_ledger
        # above.
        "task2_adjudication_queue": root
        / "data"
        / "processed"
        / tier
        / "task2_adjudication_queue.jsonl",
        "reports": root / "reports" / tier,
    }


def nlm_journal_catalogue_path(root: Path | None = None) -> Path:
    """NLM's journal title/abbreviation catalogue (``J_Entrez.txt``), cached
    locally by ``fetch-nlm-journals``. Tier-independent (the same catalogue
    backs the ECitMatch INVALID_JOURNAL fallback for both ``cc-by`` and
    ``cc-by-nc`` -- see ``tasks/resolve_task2_pmids.py``, issue #21) --
    deliberately NOT routed through :func:`tier_paths`, which is reserved
    for per-tier corpus/gold data."""
    root = Path(root) if root is not None else data_root()
    return root / "data" / "raw" / "nlm_journals" / "J_Entrez.txt"


def release_root(root: Path | None = None) -> Path:
    """Default output directory for ``export-release`` bundles
    (``<data_root>/release``). Deliberately NOT routed through
    :func:`tier_paths` -- a release bundle is a build ARTIFACT derived from a
    tier's already-built gold, not a tier's own corpus/gold data, and it is
    shared across tiers (``export_release`` writes one ``<tier>/``
    subdirectory per invocation under this single root) the same way
    ``reports/`` sits outside ``tier_paths``' per-tier dict keys but still
    gets a ``{tier}`` subdirectory per call. Same style as
    ``nlm_journal_catalogue_path``: root defaults to :func:`data_root`, can
    be overridden by a caller (e.g. a test) that passes its own ``root``."""
    root = Path(root) if root is not None else data_root()
    return root / "release"


def predictions_path(tier: str, system: str, task: str, root: Path | None = None) -> Path:
    """``data/predictions/{tier}/{system}/{task}.jsonl`` -- where the
    baseline harness (``baseline/ingest.py``) writes a system's predictions,
    in the SAME Pydantic shape as the matching gold file so
    ``eval.scoring.score_file`` can read it with no adapter. ``task`` is one
    of ``"task1"``/``"task2"``/``"task3"`` (the model-facing task, not a
    scorer key -- see :data:`_BASELINE_TASKS`'s comment). Deliberately NOT
    routed through :func:`tier_paths` -- predictions are a build ARTIFACT
    of a *system*, not part of the corpus/gold pipeline's own per-tier
    directories that function enumerates."""
    if tier not in VALID_TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {VALID_TIERS}")
    if task not in _BASELINE_TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {_BASELINE_TASKS}")
    _validate_path_segment(system, "system")
    root = Path(root) if root is not None else data_root()
    return root / "data" / "predictions" / tier / system / f"{task}.jsonl"


def baseline_dir(tier: str, system: str, task: str, root: Path | None = None) -> Path:
    """``data/baseline/{tier}/{system}/{task}/`` -- the baseline harness's
    own working directory for one (tier, system, task): ``prompts/*.txt``
    (``emit-baseline-prompts``), ``responses/*.json`` (filled in
    out-of-process, e.g. by a Claude Code subagent), ``sample_manifest.json``
    (task2's frozen record sample) and ``abstentions.jsonl``
    (``ingest-baseline-responses``) all live under this. Same reasoning as
    :func:`predictions_path` for staying outside :func:`tier_paths`."""
    if tier not in VALID_TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {VALID_TIERS}")
    if task not in _BASELINE_TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {_BASELINE_TASKS}")
    _validate_path_segment(system, "system")
    root = Path(root) if root is not None else data_root()
    return root / "data" / "baseline" / tier / system / task


def resolve_tiers(tier: str) -> list[str]:
    """Expand the ``--tier`` CLI value into concrete tiers."""
    if tier == "all":
        return list(VALID_TIERS)
    if tier not in VALID_TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected 'all' or one of {VALID_TIERS}")
    return [tier]
