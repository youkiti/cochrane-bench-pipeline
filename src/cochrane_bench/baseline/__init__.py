"""Baseline evaluation harness.

Gives the benchmark a difficulty baseline (a score a real LLM system gets)
without this repo making any LLM call itself: this package only builds
prompts from each task's gold population (``inputs.py`` + ``prompts.py``)
and turns a raw text response back into a prediction (``ingest.py``) in the
SAME Pydantic shapes ``eval/scoring.py`` already reads as gold, so no scoring
code changes. The actual LLM call happens out-of-process -- e.g. a Claude
Code subagent driven by the ``emit-baseline-prompts`` /
``ingest-baseline-responses`` CLI commands (see ``cli/main.py``) -- which is
also why every prompt this package builds carries an explicit "answer only
from this text, do not read any other file" instruction (see
``prompts.py``): the executor has real filesystem tool access, so without
that instruction it could simply read the review's own gold JSONL sitting
next to the raw XML instead of extracting the answer.

Per-task input design (owner decision -- see the repo's CLAUDE.md and
``inputs.py``'s own module docstring for the full rationale): Task 1 gets
the review's full text with only its bibliography stripped (nothing in
Task 1's own answer domain is touched); Task 2 is full-text SCREENING of one
already-fetched PubMed title/abstract, not PMID-set reconstruction (a
text-only model cannot search PubMed); Task 3 asks only which references are
the included studies (``included_study_ids``) with the Characteristics-of-
studies tables -- Task 3's actual gold extraction sheet -- stripped out, so
``extraction_schema``/``rows`` stay empty in every baseline prediction.
"""

from __future__ import annotations
