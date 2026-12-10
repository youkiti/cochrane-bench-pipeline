"""Offline consistency gates and two-reader Task 1 gold review.

Only passing gates can produce an ok verdict. All other current, unreviewed
or stale tasks go to an atomically regenerated human queue.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cochrane_bench.baseline.ingest import _strip_fence
from cochrane_bench.baseline.inputs import build_task1_input
from cochrane_bench.baseline.review_batch import _resolve_response_path
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl_atomic
from cochrane_bench.eval.audit_worklist import _GOLD_MODELS, build_worklist, gold_hashes, is_priority_entry
from cochrane_bench.eval.gold_review import classify_verdict_tasks, load_verdict, save_verdict
from cochrane_bench.paths import DATA_ROOT_ENV, _validate_path_segment, tier_paths
from cochrane_bench.schemas import GoldReviewVerdict, ReviewDocument, TaskVerdict, Tier
from cochrane_bench.tasks.build_gold import GOLD_FILES
from cochrane_bench.tasks.task1_normalize import is_strategy_metadata_line
from cochrane_bench.text_utils import (
    is_ebsco_run_metadata, is_run_metadata_heading, is_search_noise_line,
    normalize_dashes, normalize_whitespace, study_key,
)

TASKS = ("task1", "task2", "task3")


@contextmanager
def _data_root(root: Path | None):
    """Scope legacy root-less helpers to this offline run; restore even on error.

    Like other environment-configured CLI operations, not thread-safe.
    """
    previous = os.environ.get(DATA_ROOT_ENV)
    if root is not None:
        os.environ[DATA_ROOT_ENV] = str(root)
    try:
        yield
    finally:
        if root is not None:
            if previous is None:
                os.environ.pop(DATA_ROOT_ENV, None)
            else:
                os.environ[DATA_ROOT_ENV] = previous


def machine_review_dir(tier: Tier, root: Path | None = None) -> Path:
    return tier_paths(tier, root)["gold"].parent / "machine_review"


def _reader_dir(tier: Tier, reader: str, root: Path | None = None) -> Path:
    _validate_path_segment(reader, "reader")
    if reader in (".", "..") or reader.endswith("."):
        raise ValueError(f"invalid reader path segment: {reader!r}")
    return machine_review_dir(tier, root) / "task1" / reader


def _gold(tier, task, root=None):
    return read_jsonl(tier_paths(tier, root)["gold"] / GOLD_FILES[task], _GOLD_MODELS[task])


def _nonblank(value) -> bool:
    if isinstance(value, dict):
        return any(_nonblank(v) for v in value.values())
    return bool(value.strip())


def task23_check_failures(tier: Tier, root: Path | None = None) -> dict[tuple[str, str], list[str]]:
    """Read-only consistency checks, including the shared worklist priority gate."""
    with _data_root(root):
        entries, _ = build_worklist(tier, sample_green=sys.maxsize, seed=0)
    priority = {e.pmcid for e in entries if is_priority_entry(e)}
    result = {}
    for task in ("task2", "task3"):
        for gold in _gold(tier, task, root):
            _validate_path_segment(gold.pmcid, "pmcid")
            path = tier_paths(tier, root)["parsed"] / f"{gold.pmcid}.json"
            parsed = ReviewDocument.model_validate_json(path.read_text(encoding="utf-8"))
            included = {study_key(s.study_id) for s in parsed.included_studies}
            rules = {"priority_warnings": gold.pmcid in priority}
            if task == "task2":
                covered = {k for p in gold.included_pmids for k in gold.pmid_to_study_id.get(p, [])}
                covered |= {study_key(s) for s in gold.included_without_pmid}
                rules.update(
                    t2_needs_review=gold.needs_review,
                    t2_no_included=not (gold.included_pmids or gold.included_without_pmid),
                    t2_parsed_included_missing=bool(included - covered),
                    t2_parsed_excluded_missing=bool(
                        {study_key(s.study_id) for s in parsed.excluded_studies}
                        - {study_key(r.study_id) for r in gold.excluded_reasons}),
                )
            else:
                rules.update(
                    t3_needs_review=gold.needs_review,
                    t3_empty=not gold.rows,
                    t3_rows_ids_mismatch=Counter(r.study_id for r in gold.rows) != Counter(gold.included_study_ids),
                    t3_parsed_mismatch={study_key(s) for s in gold.included_study_ids} != included,
                    t3_blank_row=any(not any(_nonblank(v) for k, v in r.model_dump().items()
                                             if k not in ("study_id", "ref_id")) for r in gold.rows),
                )
            result[gold.pmcid, task] = [name for name, failed in rules.items() if failed]
    return result


def _is_medline_strategy(strategy) -> bool:
    return bool(re.search(r"medline|pubmed", strategy.database, re.IGNORECASE))


def task1_lint_failures(tier: Tier, root: Path | None = None) -> dict[str, list[str]]:
    """Read-only lint of every Task 1 gold row."""
    result = {}
    for gold in _gold(tier, "task1", root):
        strategies = gold.search_strategies
        medline_strategies = [s for s in strategies if _is_medline_strategy(s)]
        keys = [(s.database, tuple(s.lines)) for s in medline_strategies]
        eligibility = gold.eligibility
        design_criteria = any(getattr(eligibility, field).strip() for field in (
            "index_tests", "target_conditions", "reference_standards",
            "phenomena_of_interest", "settings", "other_criteria",
        ))
        rules = {
            "t1_needs_review": gold.needs_review,
            "t1_no_objectives": not gold.objectives.strip(),
            "t1_no_strategies": not strategies,
            "t1_unnamed_database": not medline_strategies and any(not s.database.strip() or s.database.strip().casefold() == "unknown"
                                       or is_run_metadata_heading(s.database) for s in strategies),
            "t1_metadata_line": any(is_strategy_metadata_line(line) or is_search_noise_line(line)
                                    or is_ebsco_run_metadata(line) for s in medline_strategies for line in s.lines),
            "t1_empty_strategy": any(not any(line.strip() for line in s.lines) for s in medline_strategies),
            "t1_duplicate_strategy": len(keys) != len(set(keys)),
            "t1_missing_eligibility": any(not getattr(eligibility, f).strip() for f in (
                "types_of_studies", "types_of_participants"))
                or not (eligibility.types_of_interventions.strip() or design_criteria)
                or not (eligibility.types_of_outcomes.strip() or design_criteria),
        }
        result[gold.pmcid] = [name for name, failed in rules.items() if failed]
    return result


class FrozenTask1(BaseModel):
    pmcid: str
    gold_hash: str
    gold: dict
    source_text: str
    truncated: bool


class PromptChunk(BaseModel):
    key: str
    pmcid: str
    gold_hash: str
    content: str


class Issue(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    field: Literal["search_strategies", "objectives", "eligibility"]
    problem: str
    evidence_quote: str


class VerifiedIssue(Issue):
    quote_verified: bool


class ReaderAnswer(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    pmcid: str
    verdict: Literal["ok", "needs_fix"]
    issues: list[Issue]
    note: str

    @model_validator(mode="after")
    def consistent_issues(self):
        if (self.verdict == "ok") != (not self.issues):
            raise ValueError("ok requires empty issues; needs_fix requires non-empty issues")
        return self


class Judgment(ReaderAnswer):
    issues: list[VerifiedIssue]
    reader: str
    gold_hash: str


class Abstention(BaseModel):
    pmcid: str
    reader: str
    key: str
    reason: str
    raw_response_excerpt: str


def _load_verdict(tier, pmcid):
    _validate_path_segment(pmcid, "pmcid")
    verdict = load_verdict(tier, pmcid)
    if verdict is not None and (verdict.pmcid != pmcid or verdict.tier != tier):
        raise ValueError(f"verdict identity mismatch: {tier}/{pmcid}")
    return verdict


def freeze_task1_review(tier: Tier, pmcids=None, root: Path | None = None) -> dict:
    """Exclusive-create the review population and its complete source evidence."""
    destination = machine_review_dir(tier, root) / "task1" / "frozen.jsonl"
    if destination.exists():
        raise FileExistsError(f"frozen population already exists: {destination}")
    selected = set(pmcids) if pmcids is not None else None
    lint = task1_lint_failures(tier, root)
    rows = []
    with _data_root(root):
        hashes = gold_hashes(tier)
        for gold in _gold(tier, "task1"):
            if selected is not None:
                if gold.pmcid not in selected:
                    continue
            else:
                if lint[gold.pmcid]:
                    continue
                verdict = _load_verdict(tier, gold.pmcid)
                if verdict and any(v.task == "task1" for v in verdict.verdicts) and "task1" not in classify_verdict_tasks(verdict, hashes[gold.pmcid]):
                    continue
            _validate_path_segment(gold.pmcid, "pmcid")
            paths = tier_paths(tier)
            supplementary = paths["pmc_supplementary"] / gold.pmcid
            source = build_task1_input(
                ET.parse(paths["raw"] / f"{gold.pmcid}.xml").getroot(), gold.pmcid, tier,
                max_chars=sys.maxsize, supplementary_dir=supplementary if supplementary.exists() else None,
            )
            rows.append(FrozenTask1(pmcid=gold.pmcid, gold_hash=hashes[gold.pmcid]["task1"],
                                   gold=gold.model_dump(mode="json"), source_text=source.text,
                                   truncated=source.truncated))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(row.model_dump_json() + "\n")
            stream.flush()
    return {"rows": len(rows)}


PROMPT_TASK = """Compare the gold record (JSON) against the review source text.
The gold must (1) contain every MEDLINE or PubMed search strategy the review
reports for the CURRENT version of its search (for example Ovid MEDLINE,
MEDLINE via EBSCO or PubMed, PubMed), as a strategy whose name identifies
MEDLINE/PubMed (the review's own heading is acceptable if it identifies
MEDLINE/PubMed), with the query lines as written and nothing else: no standalone
dates or counts, run logs, table headers, footnotes, prose, lines from another
database, or lines from a superseded earlier search. If the review reports no
MEDLINE/PubMed strategy text, a missing MEDLINE/PubMed strategy is not a defect.
Strategies for every other database are out of scope: do not judge whether they
are present, how they are named, or what they contain.
(2) carry objectives and eligibility-criteria text taken from the review's own
Objectives and Criteria for considering studies sections, with nothing missing
that the section states and nothing from other sections.
Apply these gold-scope conventions:
The benchmark is built around MEDLINE/PubMed.
A trailing hit count on a query line, e.g. "17 1 and 2 and 16 (5161)", is kept by
convention and is NOT a defect. A line containing only a count, date or run log,
with no query, IS a defect.
Diagnostic-accuracy Index tests / Target conditions / Reference standards belong
in eligibility.index_tests / eligibility.target_conditions / eligibility.reference_standards.
Qualitative Phenomena/Topic of interest and Settings belong in
eligibility.phenomena_of_interest and eligibility.settings, respectively.
Any other unrouted criteria sub-section belongs in eligibility.other_criteria as
"<heading>: <text>"; judge each in its own field.
A strategy stored as a single run-on line is NOT a defect when the review itself
prints it as one run-on line.
Answer ok only if both hold, otherwise needs_fix.
Answer only from this prompt text. Do not open or read any other file.
Return a single JSON object with exactly these fields:
{"pmcid": str, "verdict": "ok"|"needs_fix", "issues": [{"field": "search_strategies"|"objectives"|"eligibility", "problem": str, "evidence_quote": str}], "note": str}
issues must be empty for ok and non-empty for needs_fix. Each evidence_quote must
be copied verbatim from the source text or gold JSON. No code fences.
"""


def _gold_json(row: FrozenTask1) -> str:
    return json.dumps(row.gold, ensure_ascii=False, indent=2)


def _frozen(tier, root=None):
    path = machine_review_dir(tier, root) / "task1" / "frozen.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing frozen.jsonl: {path}")
    return read_jsonl(path, FrozenTask1)


def _plan_prompts(rows):
    plan = []
    for row in rows:
        _validate_path_segment(row.pmcid, "pmcid")
        plan.append(PromptChunk(key=row.pmcid, pmcid=row.pmcid, gold_hash=row.gold_hash,
                                content=PROMPT_TASK + f"\nReview: {row.pmcid}\nGold JSON:\n{_gold_json(row)}"
                                f"\nSource text:\n{row.source_text}\n"))
    return plan


def emit_task1_review_prompts(tier: Tier, reader: str, root: Path | None = None) -> dict:
    directory = _reader_dir(tier, reader, root)
    plan = _plan_prompts(_frozen(tier, root))
    manifest = directory / "chunks.jsonl"
    counts = {"written": 0, "unchanged": 0, "conflicting": 0}
    existing = read_jsonl(manifest, PromptChunk)
    if manifest.exists() and existing != plan:
        counts["conflicting"] = max(len(existing), len(plan))
        return counts
    if not manifest.exists():
        write_jsonl_atomic(manifest, plan)
    prompts = directory / "prompts"
    prompts.mkdir(parents=True, exist_ok=True)
    for chunk in plan:
        path = prompts / f"{chunk.key}.txt"
        if path.exists():
            counts["unchanged" if path.read_text(encoding="utf-8") == chunk.content else "conflicting"] += 1
        else:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(chunk.content)
            counts["written"] += 1
    return counts


def verify_quote(row: FrozenTask1, issue: Issue) -> bool:
    """Match non-empty quotes with the triage dash/whitespace/case normalization."""
    def normalize(text):
        return normalize_whitespace(normalize_dashes(text)).casefold()
    quote = normalize(issue.evidence_quote)
    return bool(quote) and any(quote in normalize(source) for source in (row.source_text, _gold_json(row)))


def ingest_task1_review_responses(tier: Tier, reader: str, root: Path | None = None) -> dict:
    directory = _reader_dir(tier, reader, root)
    rows = _frozen(tier, root)
    by_id = {r.pmcid: r for r in rows}
    manifest = directory / "chunks.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"missing prompt chunk plan: {manifest}")
    plan = read_jsonl(manifest, PromptChunk)
    if plan != _plan_prompts(rows):
        raise ValueError("prompt plan differs from frozen population")
    for prompt in (directory / "prompts").glob("*.txt"):
        if prompt.stem not in {c.key for c in plan}:
            raise ValueError(f"prompt not in frozen chunk plan: {prompt}")
    counts = {"missing": 0, "abstained": 0, "judged": 0}
    judgments, abstentions = [], []
    for chunk in plan:
        prompt = directory / "prompts" / f"{chunk.key}.txt"
        if not prompt.exists() or prompt.read_text(encoding="utf-8") != chunk.content:
            raise ValueError(f"prompt differs from frozen chunk plan: {prompt}")
        response = _resolve_response_path(directory / "responses", chunk.key)
        if response is None:
            counts["missing"] += 1
            continue
        raw = response.read_text(encoding="utf-8")
        try:
            answer = ReaderAnswer.model_validate(json.loads(_strip_fence(raw)))
            if answer.pmcid != chunk.pmcid:
                raise ValueError("response pmcid differs from prompt")
        except ValueError as exc:
            abstentions.append(Abstention(pmcid=chunk.pmcid, reader=reader, key=chunk.key,
                                         reason=str(exc), raw_response_excerpt=raw[:500]))
            counts["abstained"] += 1
            continue
        issues = [VerifiedIssue(**i.model_dump(), quote_verified=verify_quote(by_id[chunk.pmcid], i))
                  for i in answer.issues]
        judgments.append(Judgment(**answer.model_dump(exclude={"issues"}), issues=issues,
                                  reader=reader, gold_hash=chunk.gold_hash))
    counts["judged"] = len(judgments)
    write_jsonl_atomic(directory / "judgments.jsonl", judgments)
    write_jsonl_atomic(directory / "abstentions.jsonl", abstentions)
    return counts


class HumanQueueRow(BaseModel):
    pmcid: str
    task: str
    reasons: list[str | dict]
    existing_status: str | None = None
    existing_reviewer: str | None = None
    existing_note: str | None = None


class MachineCandidate(BaseModel):
    pmcid: str
    verdict: TaskVerdict
    previous: TaskVerdict | None = None


class MachinePlan(BaseModel):
    counts: dict[str, dict[str, int]]
    candidates: list[MachineCandidate] = Field(default_factory=list)
    human_queue: list[HumanQueueRow] = Field(default_factory=list)


def plan_machine_verdicts(tier: Tier, reader_a: str | None = None, reader_b: str | None = None,
                          root: Path | None = None) -> MachinePlan:
    """Plan verdicts and write only the human-queue report, including on dry runs."""
    if reader_a is not None and reader_a == reader_b:
        raise ValueError("reader_a and reader_b must be different readers")
    readers = {}
    for label in (reader_a, reader_b):
        if label is not None:
            readers[label] = {j.pmcid: j for j in read_jsonl(
                _reader_dir(tier, label, root) / "judgments.jsonl", Judgment)}
    checks = task23_check_failures(tier, root)
    lint = task1_lint_failures(tier, root)
    timestamp = dt.datetime.now(dt.timezone.utc).isoformat()
    counts = {name: dict.fromkeys(TASKS, 0) for name in ("machine_ok", "human_queue", "skipped_fresh")}
    counts["replaced_stale"] = dict.fromkeys(("ok", "needs_fix", "unsure"), 0)
    plan = MachinePlan(counts=counts)
    with _data_root(root):
        hashes = gold_hashes(tier)
        for pmcid, current in sorted(hashes.items()):
            existing = _load_verdict(tier, pmcid)
            old = {v.task: v for v in existing.verdicts} if existing else {}
            stale = classify_verdict_tasks(existing, current) if existing else {}
            for task, gold_hash in current.items():
                previous = old.get(task)
                if previous and task not in stale:
                    plan.counts["skipped_fresh"][task] += 1
                    continue
                reasons = list(lint[pmcid] if task == "task1" else checks[pmcid, task])
                reader_details = []
                if task == "task1":
                    for slot, label in (("reader_a", reader_a), ("reader_b", reader_b)):
                        judgment = readers.get(label, {}).get(pmcid)
                        if judgment is None or judgment.reader != label:
                            reasons.append(f"reader_missing:{label if label is not None else slot}")
                            continue
                        reader_details.append({"reader": label, "verdict": judgment.verdict,
                                               "issues": [i.model_dump() for i in judgment.issues]})
                        if judgment.verdict != "ok":
                            reasons.append(f"reader_needs_fix:{label}")
                        if judgment.gold_hash != gold_hash:
                            reasons.append("stale_frozen_hash")
                if reasons:
                    plan.human_queue.append(HumanQueueRow(
                        pmcid=pmcid, task=task, reasons=reasons + reader_details,
                        existing_status=previous.status if previous else None,
                        existing_reviewer=previous.reviewer if previous else None,
                        existing_note=previous.note if previous else None,
                    ))
                    plan.counts["human_queue"][task] += 1
                    continue
                reviewer = (f"machine:lint+2reader-v1({reader_a},{reader_b})" if task == "task1"
                            else "machine:consistency-v1")
                note = "All lint and two-reader gates passed." if task == "task1" else "All consistency gates passed."
                if previous:
                    note += f"\nreplaces stale verdict: {previous.status} by {previous.reviewer}: {previous.note}"
                    plan.counts["replaced_stale"][previous.status] += 1
                plan.candidates.append(MachineCandidate(pmcid=pmcid, previous=previous, verdict=TaskVerdict(
                    task=task, status="ok", reviewer=reviewer, reviewed_at=timestamp, gold_hash=gold_hash, note=note)))
                plan.counts["machine_ok"][task] += 1
    write_jsonl_atomic(machine_review_dir(tier, root) / "human_queue.jsonl", plan.human_queue)
    return plan


def apply_machine_verdicts(tier: Tier, reader_a: str | None = None, reader_b: str | None = None,
                           root: Path | None = None) -> MachinePlan:
    """Replan, then persist passing tasks while preserving existing file metadata."""
    plan = plan_machine_verdicts(tier, reader_a, reader_b, root)
    with _data_root(root):
        hashes = gold_hashes(tier)
        for pmcid in sorted({c.pmcid for c in plan.candidates}):
            existing = _load_verdict(tier, pmcid)
            candidates = [c for c in plan.candidates if c.pmcid == pmcid]
            old = {v.task: v for v in existing.verdicts} if existing else {}
            for candidate in candidates:
                if old.get(candidate.verdict.task) != candidate.previous or hashes.get(pmcid, {}).get(candidate.verdict.task) != candidate.verdict.gold_hash:
                    raise ValueError(f"{pmcid}: gold or verdict changed since planning; rerun")
            updates = {c.verdict.task: c.verdict for c in candidates}
            verdicts = [updates.pop(v.task, v) for v in existing.verdicts] if existing else []
            verdicts.extend(updates.values())
            updated = (existing.model_copy(update={"verdicts": verdicts}) if existing else GoldReviewVerdict(
                pmcid=pmcid, tier=tier, reviewer="machine", reviewed_at=candidates[0].verdict.reviewed_at,
                verdicts=verdicts))
            save_verdict(updated, reviewed_at=updated.reviewed_at)
    return plan
