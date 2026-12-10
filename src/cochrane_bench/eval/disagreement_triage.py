"""Offline readers for screening-QC disagreements.

The five categories distinguish a wrong gold study link (G1), a secondary
report of an included study (G2), insufficient title/abstract information (I),
a gap in the criteria shown to the models (C), and a model error (M).
Freeze the population once so readers and later summaries use the same
records and evidence even if gold, predictions or source inputs change.
The owner's 2026-09-27 rule fixes gold-excluded, model-included records to I
when the sole exclusion ground is that the review's outcomes were not measured
or reported, overriding readers and adjudications at summary time.

Priority A reproduces the owner's hand-built 2026-09-22 priority list:
gold included, abstract present, single-report study (implemented as at most
one linked PMID, including unknown report counts). Stratum A has a weak
resolution method (title_words or bibliographic_search); otherwise B has a
review-level included disagreement rate of at least 25%, and C is the rest.

The copyright split keeps third-party PubMed prose out of tracked reports.
PubMed titles/abstracts and all free-text reasons, quotes and notes stay under
``data/`` only. The tracked ``reports/{tier}/`` artifact contains counts and
agreement statistics only; it is constructed independently of source prose.
"""

from __future__ import annotations

import json
import logging
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cochrane_bench.baseline.ingest import _strip_fence
from cochrane_bench.baseline.inputs import Task2ReviewInput
from cochrane_bench.baseline.review_batch import _chunk_key, _resolve_response_path
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl_atomic
from cochrane_bench.corrections_data import load_list
from cochrane_bench.data_io.pmc_client import extract_text, iter_local
from cochrane_bench.eval.screening_qc import QcWorklistRow, _load_reasons, build_screening_qc
from cochrane_bench.paths import (
    _validate_path_segment, baseline_dir, data_root, predictions_path, tier_paths,
)
from cochrane_bench.schemas import ReferenceResolution, ReviewDocument, ScreeningDataset, Task2Evidence, Task2Gold, Tier
from cochrane_bench.tasks.build_gold import GOLD_FILES
from cochrane_bench.tasks.resolve_task2_pmids import compact_resolution_rows
from cochrane_bench.text_utils import normalize_dashes, normalize_whitespace, study_key

logger = logging.getLogger(__name__)
Category = Literal["G1", "G2", "I", "C", "M"]
Status = Literal["adjudicated", "agreed", "readers_disagree", "quote_unverified", "not_judged", "outcome_rule"]
CATEGORIES = ("G1", "G2", "I", "C", "M")
REGISTRATION_RE = re.compile(
    r"retrospective(ly)?\s+regist|unregistered|not\s+(prospectively\s+)?registered", re.I
)
WEAK_METHODS = {"title_words", "bibliographic_search"}
_OUTCOME_Q = r"(?:relevant|eligible|specified|pre-?specified|review|desired|primary|clinical|health)"
_OUTCOME = r"outcomes?(?:\s+measures?|\s+data)?"
_OUTCOME_TAIL = r"(?:\s+(?:of\s+interest|relevant\s+to\s+(?:this|the)\s+review|for\s+(?:this|the)\s+review))?"
_OUTCOME_VERB = r"(?:\s+(?:were\s+|was\s+)?(?:reported|measured|assessed|recorded|measured/recorded|included))?"
_OUTCOME_PATTERNS = [
    rf"no\s+(?:{_OUTCOME_Q}\s+)?{_OUTCOME}{_OUTCOME_TAIL}{_OUTCOME_VERB}",
    rf"no\s+(?:report|data)\s+on\s+(?:the\s+)?{_OUTCOME}{_OUTCOME_TAIL}",
    rf"(?:the\s+|review\s+)?{_OUTCOME}\s+of\s+interest\s+(?:was\s+|were\s+)?not\s+(?:measured|reported|assessed|addressed)",
    rf"review\s+{_OUTCOME}\s+(?:was\s+|were\s+)?not\s+reported",
    rf"(?:(?:this|the)\s+study\s+)?did\s+not\s+(?:report|measure)\s+(?:any\s+)?(?:(?:of\s+)?(?:our|the)\s+)?(?:{_OUTCOME_Q}\s+)?(?:trial\s+)?{_OUTCOME}{_OUTCOME_TAIL}",
    rf"ineligible\s+outcomes?\s*\((?:no\s+outcome\s+of\s+interest\s+was\s+measured|did\s+not\s+report\s+any\s+relevant\s+outcomes?)\)",
]


# The owner's closed 2026-09-27 list of outcome-only explanations is loaded
# from correction data; any other parenthetical stays with the readers.
def load_outcome_only_parentheticals(tier, *, root=None) -> tuple[str, ...]:
    texts = {}
    for entry in load_list("outcome_only_parentheticals", root=root, tier=tier):
        value = entry["value"]
        if not isinstance(value, list) or any(
            not isinstance(text, str) or not text.strip() for text in value
        ):
            raise ValueError("outcome_only_parentheticals: value must be a list of non-empty strings")
        for text in value:
            texts.setdefault(text, None)
    return tuple(texts)


@lru_cache
def outcome_not_measured_pattern(parentheticals: tuple[str, ...]) -> re.Pattern:
    # Reasons are dash/whitespace-normalized before matching; normalize the
    # listed phrases the same way so a verbatim copy still matches.
    alternatives = "|".join(
        re.escape(normalize_whitespace(normalize_dashes(text)).strip()) for text in parentheticals
    )
    parenthetical = rf"(?:\s*\(\s*(?:{alternatives})\s*\))?" if parentheticals else ""
    return re.compile(rf"^(?:{'|'.join(_OUTCOME_PATTERNS)}){parenthetical}\.?\s*$", re.I)


class TriageRow(QcWorklistRow):
    abstract: str = ""
    study_ids: list[str] = Field(default_factory=list)
    study_report_count: int = 0
    study_references: list[str] = Field(default_factory=list)
    pmid_provenance: str = ""
    resolution_methods: list[str] = Field(default_factory=list)
    eligibility_text: str = ""
    objectives: str = ""
    criteria_truncated: bool = False
    priority_a_stratum: Literal["A", "B", "C"] | None = None
    machine_flags: list[str] = Field(default_factory=list)
    candidate_categories: list[Category] = Field(default_factory=list)


def outcome_not_measured_rule(row: TriageRow, parentheticals: tuple[str, ...]) -> bool:
    """Apply the owner's 2026-09-27 outcome-only exclusion rule fixing rows to I.

    Combined reasons, including any parenthetical outside the closed
    list, are deliberately left to the readers.
    """
    if row.gold_label != "excluded" or row.model_label != "included":
        return False
    reason = re.sub(r"<[^>]+>", "", row.gold_exclusion_reason)
    reason = normalize_whitespace(normalize_dashes(reason)).strip()
    return outcome_not_measured_pattern(parentheticals).fullmatch(reason) is not None


class ReaderAnswer(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    pmid: str
    category: Category
    confidence: Literal["high", "low"]
    evidence_source: Literal["title", "abstract", "criteria", "study_reference", "gold_reason"]
    evidence_quote: str
    note: str

    @field_validator("pmid", mode="before")
    @classmethod
    def normalize_pmid(cls, value: object) -> object:
        return str(value) if type(value) is int else value


class Judgment(ReaderAnswer):
    pmcid: str
    reader: str
    quote_verified: bool


class TriageAbstention(BaseModel):
    pmcid: str
    reader: str
    key: str
    reason: str
    raw_response_excerpt: str


class PromptChunk(BaseModel):
    key: str
    pmcid: str
    pmids: list[str]
    content: str


class Adjudication(BaseModel):
    pmcid: str
    pmid: str
    category: Category
    note: str
    adjudicated_by: str


class FinalRow(BaseModel):
    pmcid: str
    pmid: str
    reader_a_category: Category | None
    reader_b_category: Category | None
    status: Status
    final_category: Category | None
    priority_a_stratum: Literal["A", "B", "C"] | None
    machine_flags: list[str]


def triage_dir(tier: Tier, root: Path | None = None) -> Path:
    tier_paths(tier, root)  # Validate even for callers outside the CLI.
    return (Path(root) if root is not None else data_root()) / "data" / "baseline" / tier / "qc" / "triage"


def _reader_dir(tier: Tier, reader: str, root: Path | None) -> Path:
    _validate_path_segment(reader, "reader")
    # The shared helper permits dot-only names and Windows trailing dots.
    if reader in (".", "..") or reader.endswith("."):
        raise ValueError(f"invalid reader path segment: {reader!r}")
    return triage_dir(tier, root) / reader


def _study_references(
    review: ReviewDocument | None, xml_refs: dict[str, ET.Element],
    evidence: Task2Evidence | None, study_ids: list[str], pmid: str,
) -> list[str]:
    references = []
    if review:
        for study in review.included_studies + review.excluded_studies:
            if study_key(study.study_id) not in study_ids:
                continue
            ref = xml_refs.get(study.ref_id) if study.ref_id else None
            if ref is None:
                references.append(study.raw_citation)
                continue
            citations = list(iter_local(ref, "mixed-citation")) or list(iter_local(ref, "element-citation"))
            for citation in citations:
                text = extract_text(citation)
                if not text:
                    continue
                marked = any(pub_id.get("pub-id-type", "").casefold() == "pmid"
                             and extract_text(pub_id) == pmid
                             for pub_id in iter_local(citation, "pub-id"))
                references.append(("[this record] " if marked else "") + text)
    if evidence and evidence.source == "data_package":
        for study in evidence.studies:
            if study_key(study.study_id) in study_ids:
                for reference in study.references:
                    if reference.raw_citation:
                        marked = reference.embedded_pubmed_raw == pmid
                        references.append(("[this record] " if marked else "") + reference.raw_citation)
    return list(dict.fromkeys(text for text in references if text))


def freeze_disagreement_triage(
    tier: Tier, system_a: str, system_b: str, root: Path | None = None,
) -> dict:
    """Read gold, baselines and source evidence; write frozen rows, refusing overwrite."""
    destination = triage_dir(tier, root) / "frozen.jsonl"
    if destination.exists():
        raise FileExistsError(f"frozen.jsonl already exists: {destination}; refusing to overwrite")
    paths = tier_paths(tier, root)
    gold = read_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], ScreeningDataset)
    _, worklist = build_screening_qc(
        gold,
        read_jsonl(predictions_path(tier, system_a, "task2_review", root), ScreeningDataset),
        read_jsonl(predictions_path(tier, system_b, "task2_review", root), ScreeningDataset),
        system_a, system_b, _load_reasons(tier, system_a, root), _load_reasons(tier, system_b, root),
    )
    search = {d.pmcid: d for d in read_jsonl(paths["gold"] / GOLD_FILES["task2"], Task2Gold)}
    records = {(d.pmcid, r.pmid): r for d in gold for r in d.records}
    denominators = {d.pmcid: sum(r.label == "included" for r in d.records) for d in gold}
    numerators = Counter(r.pmcid for r in worklist if r.gold_label == "included")
    methods: dict[tuple[str, str], set[str]] = defaultdict(set)
    for resolution in compact_resolution_rows(read_jsonl(paths["pmid_resolution_cache"], ReferenceResolution)):
        if resolution.resolved_pmid:
            methods[resolution.pmcid, resolution.resolved_pmid].add(resolution.method)
    per_study: dict[str, dict[str, set[str]]] = {}
    reviews = {}
    inputs = {}
    xml_refs = {}
    evidence = {}
    for pmcid in dict.fromkeys(r.pmcid for r in worklist):
        _validate_path_segment(pmcid, "pmcid")
        mapping: dict[str, set[str]] = defaultdict(set)
        if pmcid in search:
            for pmid, study_ids in search[pmcid].pmid_to_study_id.items():
                for study_id in study_ids:
                    mapping[study_id].add(pmid)
        per_study[pmcid] = mapping
        parsed = paths["parsed"] / f"{pmcid}.json"
        if parsed.exists():
            reviews[pmcid] = ReviewDocument.model_validate_json(parsed.read_text(encoding="utf-8"))
        else:
            logger.warning("triage: missing parsed review %s", parsed)
        raw = paths["raw"] / f"{pmcid}.xml"
        xml_refs[pmcid] = {}
        try:
            tree = ET.parse(raw)
        except (FileNotFoundError, ET.ParseError) as exc:
            logger.warning("triage: missing or unparseable raw XML %s; using raw_citation: %s", raw, exc)
        else:
            for element in tree.iter():
                if element.get("id"):
                    xml_refs[pmcid].setdefault(element.get("id"), element)
        evidence_path = paths["task2_evidence"] / f"{pmcid}.json"
        if evidence_path.exists():
            evidence[pmcid] = Task2Evidence.model_validate_json(evidence_path.read_text(encoding="utf-8"))
        frozen_input = baseline_dir(tier, system_a, "task2_review", root) / "inputs" / f"{pmcid}.json"
        if frozen_input.exists():
            inputs[pmcid] = Task2ReviewInput.model_validate_json(frozen_input.read_text(encoding="utf-8"))
        else:
            logger.warning("triage: missing frozen Task2ReviewInput %s", frozen_input)
    rows = []
    for qc in worklist:
        task2 = search.get(qc.pmcid)
        study_ids = task2.pmid_to_study_id.get(qc.pmid, []) if task2 else []
        report_count = max((len(per_study[qc.pmcid][s]) for s in study_ids), default=0)
        review = reviews.get(qc.pmcid)
        task_input = inputs.get(qc.pmcid)
        row = TriageRow(
            **qc.model_dump(), abstract=records[qc.pmcid, qc.pmid].abstract,
            study_ids=study_ids, study_report_count=report_count,
            study_references=_study_references(review, xml_refs[qc.pmcid], evidence.get(qc.pmcid),
                                               study_ids, qc.pmid),
            pmid_provenance=task2.pmid_provenance.get(qc.pmid, "") if task2 else "",
            resolution_methods=sorted(methods[qc.pmcid, qc.pmid]),
            eligibility_text=task_input.eligibility_text if task_input else "",
            objectives=task_input.objectives if task_input else "",
            criteria_truncated=task_input.truncated if task_input else False,
        )
        weak = bool(WEAK_METHODS.intersection(row.resolution_methods))
        if row.gold_label == "included" and not row.abstract_missing and report_count <= 1:
            rate = numerators[row.pmcid] / denominators[row.pmcid]
            row.priority_a_stratum = "A" if weak else "B" if rate >= 0.25 else "C"
        rules = {
            "no_abstract": row.abstract_missing,
            "registration_reason": row.gold_label == "excluded" and bool(REGISTRATION_RE.search(row.gold_exclusion_reason)),
            "multi_report_study": row.gold_label == "included" and report_count > 1,
            "machine_resolved_pmid": bool(row.pmid_provenance),
            "weak_resolution_method": weak,
            "criteria_truncated": row.criteria_truncated,
        }
        row.machine_flags = sorted(flag for flag, enabled in rules.items() if enabled)
        hints = {"no_abstract": "I", "registration_reason": "I", "multi_report_study": "G2",
                 "weak_resolution_method": "G1", "criteria_truncated": "C"}
        row.candidate_categories = sorted({hints[f] for f in row.machine_flags if f in hints})
        rows.append(row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects the frozen population, including concurrent freezes.
    with destination.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(row.model_dump_json() + "\n")
    counts = {"rows": len(rows), "flags": dict(Counter(f for r in rows for f in r.machine_flags)),
              "strata": dict(Counter(r.priority_a_stratum for r in rows if r.priority_a_stratum))}
    logger.info("triage freeze%s: %s", " (zero rows)" if not rows else "", counts)
    return counts


PROMPT_TASK = """Triage records where both baseline systems agree but gold disagrees. Assign exactly one category per record:

Gold is the review authors' final decision for this record, made after reading the full text. The two baseline models saw only the record's title and abstract plus the objectives and eligibility text shown below; they did not see the full text, the gold label, or the study references. Study references list every citation the review (and, when available, its RevMan data package) attributes to the study this PMID is linked to; the line marked [this record] is the citation that carries this record's PMID when the source marks one. Use them to judge whether the record is a report of that study (G1) and whether it is its main or a secondary report (G2).

G1 — gold link error: this PubMed record is not a report of the study gold links it to (wrong PMID resolution or parse error), so the gold label is attached to the wrong paper.
G2 — secondary report: the record IS a report of the gold-included study, but is itself a secondary publication (protocol, secondary/post-hoc analysis, baseline paper, long-term follow-up, conference abstract) that on its own would not meet the criteria. Only meaningful when gold_label == "included".
I — not decidable from title/abstract: the correct decision depends on information that is not in the title/abstract (e.g. trial-registration status, outcomes reported only in the full text), or the abstract is missing.
C — criteria gap: the eligibility text that was shown to the models omits or misstates something the gold decision relies on.
M — model error: title/abstract plus the criteria text are sufficient, and the two models' shared decision is wrong.

Answer only from the text in this prompt. Do not open, read, or search any other file, including gold or prediction files.
Return a JSON array, one object per pmid, with exactly these fields:
{"pmid": str, "category": "G1"|"G2"|"I"|"C"|"M", "confidence": "high"|"low", "evidence_source": "title"|"abstract"|"criteria"|"study_reference"|"gold_reason", "evidence_quote": str, "note": str}
evidence_quote must be copied verbatim from the named source below. criteria means objectives plus eligibility text; study_reference means the study references; gold_reason means the gold exclusion reason. No code fences.
"""


def _row_prompt(row: TriageRow) -> str:
    return (
        f"\n--- Record PMID: {row.pmid} ---\nGold label: {row.gold_label}\n"
        f"Gold exclusion reason (gold_reason):\n{row.gold_exclusion_reason}\n"
        f"Models' shared label: {row.model_label}\nModel A reason:\n{row.reason_a}\n"
        f"Model B reason:\n{row.reason_b}\n"
        f"candidate_categories (machine hint that may be wrong): {json.dumps(row.candidate_categories)}\n"
        "Study references (study_reference):\n" + "\n".join(row.study_references) +
        f"\nTitle (title):\n{row.title}\nAbstract (abstract):\n{row.abstract}\n"
    )


def _plan_prompts(rows: list[TriageRow], max_chars: int) -> list[PromptChunk]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    reviews: dict[str, list[TriageRow]] = defaultdict(list)
    for row in rows:
        reviews[row.pmcid].append(row)
    plan = []
    for pmcid, group in reviews.items():
        _validate_path_segment(pmcid, "pmcid")
        header = PROMPT_TASK + f"\nReview: {pmcid}\nObjectives:\n{group[0].objectives}\nEligibility text:\n{group[0].eligibility_text}\n"
        chunks: list[list[TriageRow]] = []
        current: list[TriageRow] = []
        size = len(header)
        for row in group:
            row_size = len(_row_prompt(row))
            if current and size + row_size > max_chars:
                chunks.append(current)
                current, size = [], len(header)
            current.append(row)
            size += row_size
        if current:
            chunks.append(current)
        for i, chunk in enumerate(chunks):
            plan.append(PromptChunk(key=_chunk_key(pmcid, i, len(chunks)), pmcid=pmcid,
                                    pmids=[r.pmid for r in chunk],
                                    content=header + "".join(_row_prompt(r) for r in chunk)))
    return plan


def _frozen(tier: Tier, root: Path | None) -> list[TriageRow]:
    path = triage_dir(tier, root) / "frozen.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing frozen.jsonl: {path}")
    return read_jsonl(path, TriageRow)


def emit_triage_prompts(tier: Tier, reader: str, max_chars: int = 60000, root: Path | None = None) -> dict:
    """Read frozen rows and write a chunk plan/prompts, refusing to overwrite conflicts."""
    directory = _reader_dir(tier, reader, root)
    plan = _plan_prompts(_frozen(tier, root), max_chars)
    manifest = directory / "chunks.jsonl"
    counts = {"written": 0, "unchanged": 0, "conflicting": 0}
    existing = read_jsonl(manifest, PromptChunk)
    if manifest.exists() and existing != plan:
        counts["conflicting"] = max(len(existing), len(plan))
        logger.warning("triage emit: chunk plan differs; use a fresh reader label: %s", counts)
        return counts
    # Persist the exact plan before emitting so an interrupted emit can resume.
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
    logger.info("triage emit %s: %s", reader, counts)
    return counts


def verify_quote(row: TriageRow, answer: ReaderAnswer) -> bool:
    """Read a row and answer without writes; reject empty or unmatched source quotes."""
    sources = {"title": row.title, "abstract": row.abstract,
               "criteria": row.objectives + "\n" + row.eligibility_text,
               "study_reference": "\n".join(row.study_references), "gold_reason": row.gold_exclusion_reason}
    def normalize(text: str) -> str:
        return normalize_whitespace(normalize_dashes(text)).casefold()
    quote = normalize(answer.evidence_quote)
    return bool(quote) and quote in normalize(sources[answer.evidence_source])


def ingest_triage_responses(tier: Tier, reader: str, root: Path | None = None) -> dict:
    """Read frozen rows, plan and responses; rebuild judgments/abstentions, refusing prompt drift."""
    directory = _reader_dir(tier, reader, root)
    rows = {(r.pmcid, r.pmid): r for r in _frozen(tier, root)}
    manifest = directory / "chunks.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"missing prompt chunk plan: {manifest}")
    plan = read_jsonl(manifest, PromptChunk)
    planned_keys = {c.key for c in plan}
    counts = dict.fromkeys(("missing", "abstained", "unexpected_pmid", "judged"), 0)
    judgments = {}
    abstentions = []
    for prompt in sorted((directory / "prompts").glob("*.txt")):
        if prompt.stem not in planned_keys:
            raise ValueError(f"prompt not in frozen chunk plan: {prompt}")
    for chunk in plan:
        prompt = directory / "prompts" / f"{chunk.key}.txt"
        if not prompt.exists() or prompt.read_text(encoding="utf-8") != chunk.content:
            raise ValueError(f"prompt differs from frozen chunk plan: {prompt}")
        response = _resolve_response_path(directory / "responses", chunk.key)
        if response is None:
            counts["missing"] += len(chunk.pmids)
            continue
        raw = response.read_text(encoding="utf-8")
        try:
            data = json.loads(_strip_fence(raw))
            if not isinstance(data, list):
                raise ValueError("response must be a JSON array")
            answers = [ReaderAnswer.model_validate(item) for item in data]
            if len({a.pmid for a in answers}) != len(answers):
                raise ValueError("duplicate pmid in response")
        except ValueError as exc:
            abstentions.append(TriageAbstention(
                pmcid=chunk.pmcid, reader=reader, key=chunk.key, reason=str(exc), raw_response_excerpt=raw[:500],
            ))
            counts["abstained"] += len(chunk.pmids)
            continue
        expected = set(chunk.pmids)
        seen = set()
        for answer in answers:
            if answer.pmid not in expected:
                counts["unexpected_pmid"] += 1
                continue
            key = (chunk.pmcid, answer.pmid)
            judgments[key] = Judgment(**answer.model_dump(), pmcid=chunk.pmcid, reader=reader,
                                      quote_verified=verify_quote(rows[key], answer))
            seen.add(answer.pmid)
        counts["missing"] += len(expected - seen)
    counts["judged"] = len(judgments)
    write_jsonl_atomic(directory / "judgments.jsonl", (judgments[k] for k in sorted(judgments)))
    write_jsonl_atomic(directory / "abstentions.jsonl", abstentions)
    logger.info("triage ingest %s: %s", reader, counts)
    return counts


def assign_status(a: Judgment | None, b: Judgment | None, adjudication: Adjudication | None) -> tuple[Status, Category | None]:
    """Read judgments/adjudication without writes; refuse agreement without verified quotes."""
    if adjudication is not None:
        return "adjudicated", adjudication.category
    if a is None or b is None:
        return "not_judged", None
    if a.category != b.category:
        return "readers_disagree", None
    if not a.quote_verified or not b.quote_verified:
        return "quote_unverified", None
    return "agreed", a.category


def _agreement(pairs: list[tuple[str, str]]) -> tuple[float | None, float | None]:
    n = len(pairs)
    if not n:
        return None, None
    observed = sum(a == b for a, b in pairs) / n
    a_counts, b_counts = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(a_counts[c] * b_counts[c] for c in CATEGORIES) / (n * n)
    return observed, (observed - expected) / (1 - expected) if expected != 1 else None


def summarize_disagreement_triage(
    tier: Tier, reader_a: str, reader_b: str, sample_per_category: int = 15,
    seed: int = 0, root: Path | None = None,
    full_categories: tuple[str, ...] = ("G1", "G2", "C"),
    sample_categories: tuple[str, ...] = ("I", "M"),
) -> dict:
    """Read frozen rows/readers/adjudications; write final rows, owner review and counts.

    Refuse missing reader files, invalid or out-of-population adjudications,
    and negative sample sizes.
    """
    for name, categories in (("full_categories", full_categories), ("sample_categories", sample_categories)):
        if any(category not in CATEGORIES for category in categories):
            raise ValueError(f"{name} must contain only {CATEGORIES}")
        if len(set(categories)) != len(categories):
            raise ValueError(f"{name} must not contain duplicates")
    if set(full_categories) & set(sample_categories):
        raise ValueError("full_categories and sample_categories must be disjoint")
    if reader_a == reader_b:
        raise ValueError("reader_a and reader_b must be different readers")
    if sample_per_category < 0:
        raise ValueError("sample_per_category must be non-negative")
    for reader in (reader_a, reader_b):
        path = _reader_dir(tier, reader, root) / "judgments.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"missing judgments.jsonl: {path}")
    a = {(r.pmcid, r.pmid): r for r in read_jsonl(_reader_dir(tier, reader_a, root) / "judgments.jsonl", Judgment)}
    b = {(r.pmcid, r.pmid): r for r in read_jsonl(_reader_dir(tier, reader_b, root) / "judgments.jsonl", Judgment)}
    rows = _frozen(tier, root)
    frozen_keys = {(r.pmcid, r.pmid) for r in rows}
    directory = triage_dir(tier, root)
    adjudications = {}
    path = directory / "adjudications.jsonl"
    if path.exists():
        for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
            if not line.strip():
                continue
            try:
                item = Adjudication.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"{path}: line {number}: {exc}") from exc
            if (item.pmcid, item.pmid) not in frozen_keys:
                raise ValueError(f"{path}: line {number}: ({item.pmcid}, {item.pmid}) not in frozen.jsonl")
            adjudications[item.pmcid, item.pmid] = item
    parentheticals = load_outcome_only_parentheticals(tier)
    final = []
    for row in rows:
        key = (row.pmcid, row.pmid)
        ja, jb = a.get(key), b.get(key)
        if outcome_not_measured_rule(row, parentheticals):
            status, category = "outcome_rule", "I"
        else:
            status, category = assign_status(ja, jb, adjudications.get(key))
        final.append(FinalRow(pmcid=row.pmcid, pmid=row.pmid,
                              reader_a_category=ja.category if ja else None,
                              reader_b_category=jb.category if jb else None,
                              status=status, final_category=category,
                              priority_a_stratum=row.priority_a_stratum, machine_flags=row.machine_flags))
    write_jsonl_atomic(directory / "final.jsonl", final)
    by_key = {(r.pmcid, r.pmid): r for r in rows}
    outcome_rule_rows = sum(r.status == "outcome_rule" for r in final)
    ordered = sorted((r for r in final if r.status != "outcome_rule"), key=lambda r: (r.pmcid, r.pmid))
    sections = [(f"{' / '.join(full_categories)} — owner review",
                 [r for r in ordered if r.final_category in full_categories])]
    for status in ("readers_disagree", "quote_unverified", "not_judged"):
        sections.append((status, [r for r in ordered if r.status == status]))
    rng = random.Random(seed)
    for category in sample_categories:
        pool = [r for r in ordered if r.final_category == category]
        sections.append((f"{category} — sample", rng.sample(pool, min(sample_per_category, len(pool)))))
    lines = ["# Disagreement triage owner review\n",
             f"Rows fixed to I by outcome rule: {outcome_rule_rows}\n"]
    for heading, selected in sections:
        lines.append(f"\n## {heading}\n")
        for item in selected:
            key = (item.pmcid, item.pmid)
            row = by_key[key]
            lines.extend([
                f"\n### {row.pmcid} / {row.cochrane_id or ''} / [{row.pmid}](https://pubmed.ncbi.nlm.nih.gov/{row.pmid}/)\n",
                f"Title: {row.title}\n", f"Gold: {row.gold_label} — {row.gold_exclusion_reason}\n",
                f"Status: {item.status}; final: {item.final_category or 'null'}\n",
                f"Machine flags: {', '.join(row.machine_flags)}; priority stratum: {row.priority_a_stratum or 'null'}\n",
            ])
            for name, judgments in ((reader_a, a), (reader_b, b)):
                judgment = judgments.get(key)
                lines.append(f"\n{name}: {judgment.category}; quote: {judgment.evidence_quote}; note: {judgment.note}\n"
                             if judgment else f"\n{name}: not judged\n")
            if key in adjudications:
                adj = adjudications[key]
                lines.append(f"\nAdjudication: {adj.category}; {adj.adjudicated_by}; {adj.note}\n")
    (directory / "owner_review.md").write_text("\n".join(lines), encoding="utf-8")
    # Only enumerated labels and numeric aggregates enter the tracked report.
    status_counts = Counter(r.status for r in final)
    category_counts = Counter(r.final_category or "null" for r in final)
    gold_counts: dict[str, Counter] = defaultdict(Counter)
    strata_counts: dict[str, Counter] = defaultdict(Counter)
    flag_counts: dict[str, Counter] = defaultdict(Counter)
    for item, row in zip(final, rows):
        category = item.final_category or "null"
        gold_counts[category][row.gold_label] += 1
        strata_counts[category][row.priority_a_stratum or "null"] += 1
        for flag in row.machine_flags:
            flag_counts[flag][category] += 1
    pairs = [(a[k].category, b[k].category) for k in by_key if k in a and k in b]
    agreement, kappa = _agreement(pairs)
    verified_rates = {}
    for label, judgments in (("reader_a", a), ("reader_b", b)):
        relevant = [judgments[k] for k in by_key if k in judgments]
        verified_rates[label] = sum(j.quote_verified for j in relevant) / len(relevant) if relevant else None
    summary = {"n_rows": len(rows), "outcome_rule_rows": outcome_rule_rows,
               "by_status": dict(status_counts), "by_final_category": dict(category_counts),
               "final_category_by_gold_label": dict(gold_counts), "final_category_by_priority_a_stratum": dict(strata_counts),
               "reader_agreement_rate": agreement, "cohen_kappa": kappa,
               "quote_verified_rate": verified_rates, "machine_flag_by_final_category": dict(flag_counts)}
    reports = tier_paths(tier, root)["reports"]
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"disagreement_triage_{reader_a}_vs_{reader_b}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    logger.info("triage summary: rows=%s status=%s", len(rows), status_counts)
    return summary
