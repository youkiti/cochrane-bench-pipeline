"""Pure prompt-string builders: turn one of ``inputs.py``'s Task{1,2,3}Input
models into the literal text handed to a model.

Every prompt embeds an explicit anti-contamination instruction
(:data:`_NO_OTHER_FILES`). This matters concretely here, not just in the
abstract "写経の採点" sense: this harness's prompts are designed to be run by
a Claude Code subagent (see ``baseline/__init__.py``), which has real
Read/Grep tool access to this repository -- without the instruction, a
subagent could simply open the review's own already-built gold JSONL
(``data/processed/{tier}/gold/...``) sitting right next to the raw XML and
copy the answer instead of extracting it from the text it was given.

Output format is always a single strict JSON object matching the schema
shown in the prompt body -- ``ingest.py``'s ``parse_task{1,2,3}_response``
functions are the other half of this contract.
"""

from __future__ import annotations

from cochrane_bench.baseline.inputs import Task1Input, Task2Input, Task2ReviewInput, Task3Input

_NO_OTHER_FILES = (
    "Answer using ONLY the text between the markers below. Do not use any "
    "tool to read, search, or browse any other file, directory, database, "
    "or external source -- including this review's own gold/label files, "
    "any other review in this repository, or the internet. If the text "
    "below does not contain enough information to fill in a field, leave "
    "that field empty rather than guessing from outside knowledge."
)

_JSON_ONLY = (
    "Respond with a single JSON object and nothing else: no markdown code "
    "fences, no explanation before or after it."
)


def _truncation_note(truncated: bool) -> str:
    if not truncated:
        return ""
    return (
        "\nNOTE: the text below was truncated because the source document "
        "exceeded this task's length limit; content past the cut point is "
        "not shown.\n"
    )


def build_task1_prompt(task_input: Task1Input) -> str:
    """Task 1: recover objectives + eligibility criteria + search strategies from the
    review's text (its bibliography removed -- see
    ``inputs.strip_ref_list``)."""
    schema = (
        "{\n"
        '  "objectives": "...",\n'
        '  "eligibility": {\n'
        '    "types_of_studies": "...",\n'
        '    "types_of_participants": "...",\n'
        '    "types_of_interventions": "...",\n'
        '    "types_of_outcomes": "...",\n'
        '    "exclusion_notes": "...",\n'
        '    "inclusion_criteria_text": "...",\n'
        '    "index_tests": "...",\n'
        '    "target_conditions": "...",\n'
        '    "reference_standards": "...",\n'
        '    "phenomena_of_interest": "...",\n'
        '    "settings": "..."\n'
        "  },\n"
        '  "search_strategies": [\n'
        '    {"database": "MEDLINE", "lines": ["#1 ...", "#2 ..."], "raw_text": "..."}\n'
        "  ]\n"
        "}"
    )
    return (
        "You are extracting the PROTOCOL of a Cochrane systematic review: "
        "its objectives, its inclusion/exclusion (eligibility) criteria, and its literature "
        "search strategy (the search strings actually run, one entry per "
        "database -- e.g. MEDLINE, CENTRAL, Embase).\n\n"
        f"{_NO_OTHER_FILES}\n\n"
        f"{_JSON_ONLY} Match exactly this schema (use \"\" for a string "
        "field you cannot determine from the text, and [] for "
        "search_strategies if no search strategy appears in the text):\n\n"
        f"{schema}\n"
        "Fill index_tests, target_conditions, reference_standards, "
        "phenomena_of_interest and settings only when the criteria have the "
        "corresponding sub-section (diagnostic-accuracy Index tests / Target "
        "conditions / Reference standards; qualitative Phenomena/Topic of "
        'interest; Setting(s)); otherwise use "".\n'
        f"{_truncation_note(task_input.truncated)}\n"
        "----- BEGIN REVIEW TEXT -----\n"
        f"{task_input.text}\n"
        "----- END REVIEW TEXT -----\n"
    )


def build_task2_prompt(task_input: Task2Input) -> str:
    """Task 2: screen ONE PubMed title/abstract candidate against the
    review's own eligibility criteria -- include or exclude at full-text
    screening."""
    schema = '{"label": "included"}   (or {"label": "excluded"})'
    return (
        "You are a systematic-review screener. Decide whether the PubMed "
        "record below (title + abstract) should be INCLUDED in, or "
        "EXCLUDED from, this Cochrane review, based on the review's own "
        "eligibility criteria given below.\n\n"
        f"{_NO_OTHER_FILES}\n\n"
        f"{_JSON_ONLY} Match exactly this schema:\n\n"
        f"{schema}\n"
        f"{_truncation_note(task_input.truncated)}\n"
        "----- BEGIN ELIGIBILITY CRITERIA -----\n"
        f"{task_input.eligibility_text}\n"
        "----- END ELIGIBILITY CRITERIA -----\n\n"
        f"----- BEGIN CANDIDATE RECORD (PMID {task_input.pmid}) -----\n"
        f"Title: {task_input.title}\n"
        f"Abstract: {task_input.abstract}\n"
        "----- END CANDIDATE RECORD -----\n"
    )


def build_task3_prompt(task_input: Task3Input) -> str:
    """Task 3 (this harness's scope: study identification only, not full
    extraction): from the review's text with its Characteristics-of-studies
    tables removed (see ``inputs.strip_characteristics_tables``) plus its
    reference list, name which citations are the studies actually INCLUDED
    in the review."""
    schema = '{"included_study_ids": ["Smith 2020", "Jones 2019"]}'
    return (
        "You are identifying which references in a Cochrane systematic "
        "review's reference list are the STUDIES INCLUDED in the review "
        "(as opposed to excluded studies, ongoing studies, or background/"
        "other citations). Use each study's own citation label as it "
        "appears in the text (e.g. \"Smith 2020\"), not a bare PMID or "
        "DOI.\n\n"
        f"{_NO_OTHER_FILES}\n\n"
        f"{_JSON_ONLY} Match exactly this schema:\n\n"
        f"{schema}\n"
        f"{_truncation_note(task_input.truncated)}\n"
        "----- BEGIN REVIEW TEXT AND REFERENCE LIST -----\n"
        f"{task_input.text}\n"
        "----- END REVIEW TEXT AND REFERENCE LIST -----\n"
    )


def build_task2_review_prompt(
    task_input: Task2ReviewInput, chunk_index: int, chunk_count: int
) -> str:
    """Task 2 review-batch variant: judge every candidate in ONE chunk of a
    review's screening population (``task_input.chunks[chunk_index]``) in a
    single call, using only each candidate's title/abstract -- see
    ``baseline/inputs.py``'s module comment for why this differs from
    ``build_task2_prompt``'s one-candidate-per-call design. ``chunk_index``
    is 0-based; ``chunk_count`` is the review's total chunk count (from
    ``len(task_input.chunks)``), passed separately rather than read off
    ``task_input`` so a caller re-prompting a single chunk in isolation
    (e.g. a retry) does not need to reconstruct the whole input."""
    schema = (
        '{"decisions": [{"pmid": "12345678", "label": "included", '
        '"reason": "one short line"}]}'
    )
    pmids = task_input.chunks[chunk_index]
    records_by_pmid = {r.pmid: r for r in task_input.records}
    candidate_blocks = []
    for i, pmid in enumerate(pmids, start=1):
        record = records_by_pmid[pmid]
        abstract = record.abstract or "(no abstract available in PubMed)"
        candidate_blocks.append(
            f"[{i}] PMID {pmid}\nTitle: {record.title}\nAbstract: {abstract}"
        )
    candidates_text = "\n\n".join(candidate_blocks)

    chunk_note = ""
    if chunk_count > 1:
        chunk_note = (
            f"\nThis is chunk {chunk_index + 1} of {chunk_count} for this "
            "review's candidates. Decide ONLY the candidates listed below in "
            "this chunk; the other chunks are judged separately and you must "
            "not reference or decide any candidate not listed below.\n"
        )

    return (
        "You are reproducing the FULL-TEXT SCREENING stage of a Cochrane "
        "systematic review. The review's own authors read the full text of "
        "each candidate study below and decided whether to include it in "
        "the review or exclude it. Using ONLY each candidate's title and "
        "abstract (you do not have the full text -- a real title/abstract-"
        "only system faces exactly this limitation) and the review's own "
        "objectives and eligibility criteria below, decide INCLUDE or "
        "EXCLUDE for every candidate. You must decide every candidate -- "
        "never leave one undecided, even when the abstract is missing or "
        "the information given is not enough to be certain; make your best "
        "judgment call instead.\n\n"
        f"{_NO_OTHER_FILES}\n\n"
        f"Review objectives: {task_input.objectives}\n\n"
        f"{_truncation_note(task_input.truncated)}"
        "----- BEGIN ELIGIBILITY CRITERIA -----\n"
        f"{task_input.eligibility_text}\n"
        "----- END ELIGIBILITY CRITERIA -----\n"
        f"{chunk_note}\n"
        f"{_JSON_ONLY} Return exactly one decision for EVERY PMID listed "
        "below, each exactly once, in the order given. \"reason\" is "
        "required and must be a single line (at most 200 characters) "
        "explaining the decision. Match exactly this schema:\n\n"
        f"{schema}\n\n"
        "----- BEGIN CANDIDATES -----\n"
        f"{candidates_text}\n"
        "----- END CANDIDATES -----\n"
    )


def build_task2_fulltext_prompt(task_input, record, fulltext: str) -> str:
    """One candidate per call keeps the full-text budget independent of review size."""
    note = "Candidate full text was truncated; only its head is shown.\n\n" if record.truncated else ""
    schema = (
        '{"decisions": [{"pmid": "' + record.pmid
        + '", "label": "included", "reason": "one short line"}]}'
    )
    return (
        "You are reproducing the FULL-TEXT SCREENING stage of a Cochrane systematic review. "
        "You have the candidate's FULL TEXT (title/abstract plus full text from PMC open access). "
        "Using only this text and the review's objectives and eligibility criteria, decide INCLUDE "
        "or EXCLUDE. Make your best judgment even when information is insufficient.\n\n"
        f"{_NO_OTHER_FILES}\n\nReview objectives: {task_input.objectives}\n\n"
        f"{_truncation_note(task_input.truncated)}"
        "----- BEGIN ELIGIBILITY CRITERIA -----\n"
        f"{task_input.eligibility_text}\n----- END ELIGIBILITY CRITERIA -----\n\n"
        f"{_JSON_ONLY} Return exactly one decision for this PMID. The required reason must be "
        f"a single line of at most 200 characters. Match exactly this schema:\n\n{schema}\n\n"
        f"{note}----- BEGIN CANDIDATE -----\nPMID {record.pmid}\nTitle: {record.title}\n"
        f"{fulltext}\n----- END CANDIDATE -----\n"
    )
