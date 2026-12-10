"""Task 2 evidence/resolution audit report (issue #3 PR3).

Crosses PR1's ``Task2Evidence`` (data-package parse+join) with PR2's
``ReferenceResolution`` cache (verified PubMed resolution) and the review's
actual built ``Task2Gold`` row, per pmcid, for every review PR1 built
evidence for -- so a human validator can see, at a glance, how much of the
2024-2026-era "no ref-list at all" gap each review actually closed and by
which resolution method. Modeled on ``eval/quality.py``'s house style (tier
loop, JSON written under ``tier_paths(t)["reports"]``, returns a plain
dict). Output lands under ``reports/{tier}/pmid_resolution.json``.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from cochrane_bench.corpus.manifest import read_jsonl
from cochrane_bench.paths import resolve_tiers, tier_paths
from cochrane_bench.schemas import ReferenceResolution, Task2Evidence, Task2Gold
from cochrane_bench.tasks.build_gold import GOLD_FILES
from cochrane_bench.tasks.resolve_task2_pmids import compact_resolution_rows


def _load_evidence_by_pmcid(tier: str) -> dict[str, Task2Evidence]:
    evidence_dir = tier_paths(tier)["task2_evidence"]
    if not evidence_dir.exists():
        return {}
    out: dict[str, Task2Evidence] = {}
    for path in sorted(evidence_dir.glob("*.json")):
        evidence = Task2Evidence.model_validate_json(path.read_text(encoding="utf-8"))
        out[evidence.pmcid] = evidence
    return out


def _load_resolutions_by_pmcid(tier: str) -> dict[str, list[ReferenceResolution]]:
    # Compact before grouping: an uncompacted cache file (e.g. left behind by
    # a normal-mode `resolve-task2-pmids` run predating end-of-run
    # compaction) would otherwise double every count in this report -- this
    # actually happened on 2026-08-27.
    rows = compact_resolution_rows(read_jsonl(tier_paths(tier)["pmid_resolution_cache"], ReferenceResolution))
    grouped: dict[str, list[ReferenceResolution]] = defaultdict(list)
    for row in rows:
        grouped[row.pmcid].append(row)
    return dict(grouped)


def _load_needs_review_by_pmcid(tier: str) -> dict[str, bool]:
    """The review's actual built Task2Gold.needs_review -- read from
    ``data/processed/{tier}/gold/task2_search_screen.jsonl`` (run
    `build-gold` first; empty dict, not an error, if it hasn't been run)."""
    rows = read_jsonl(tier_paths(tier)["gold"] / GOLD_FILES["task2"], Task2Gold)
    return {row.pmcid: row.needs_review for row in rows}


def _pmcid_report(
    evidence: Task2Evidence,
    resolutions: list[ReferenceResolution],
    needs_review: bool | None,
) -> dict:
    accepted_by_method: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    # Per-row `unresolved_reason` (classify_unresolved -- P2a), counted only
    # for status == "unresolved" rows. A cached row written before this field
    # existed carries "" (schema default); bucketed here as "unclassified"
    # rather than silently merged into one of the three real reasons, so the
    # breakdown stays honest about which rows have actually been classified.
    unresolved_by_reason: Counter[str] = Counter()
    for row in resolutions:
        status_counts[row.status] += 1
        if row.status == "resolved":
            accepted_by_method[row.method] += 1
        elif row.status == "unresolved":
            unresolved_by_reason[row.unresolved_reason or "unclassified"] += 1
    return {
        "pmcid": evidence.pmcid,
        "package_studies_joined": len(evidence.studies),
        "reference_candidates_seen": sum(len(s.references) for s in evidence.studies),
        "accepted_pmids_by_method": dict(accepted_by_method),
        "unresolved": status_counts.get("unresolved", 0),
        "unresolved_by_reason": dict(unresolved_by_reason),
        "ambiguous": status_counts.get("ambiguous", 0),
        "unmatched_studies": (
            len(evidence.unmatched_package_study_names)
            + len(evidence.unmatched_characteristics_study_ids)
        ),
        # None (not False) when `build-gold` hasn't been run for this review
        # yet -- distinct from a real, already-computed "not flagged".
        "needs_review": needs_review,
    }


def pmid_resolution_report(tier: str) -> dict:
    evidence_by_pmcid = _load_evidence_by_pmcid(tier)
    resolutions_by_pmcid = _load_resolutions_by_pmcid(tier)
    needs_review_by_pmcid = _load_needs_review_by_pmcid(tier)

    per_pmcid = [
        _pmcid_report(
            evidence,
            resolutions_by_pmcid.get(pmcid, []),
            needs_review_by_pmcid.get(pmcid),
        )
        for pmcid, evidence in evidence_by_pmcid.items()
    ]
    per_pmcid.sort(key=lambda r: r["pmcid"])

    accepted_totals: Counter[str] = Counter()
    unresolved_reason_totals: Counter[str] = Counter()
    for row in per_pmcid:
        accepted_totals.update(row["accepted_pmids_by_method"])
        unresolved_reason_totals.update(row["unresolved_by_reason"])

    totals = {
        "reviews_with_evidence": len(per_pmcid),
        "package_studies_joined": sum(r["package_studies_joined"] for r in per_pmcid),
        "reference_candidates_seen": sum(r["reference_candidates_seen"] for r in per_pmcid),
        "accepted_pmids_by_method": dict(accepted_totals),
        "unresolved": sum(r["unresolved"] for r in per_pmcid),
        "unresolved_by_reason": dict(unresolved_reason_totals),
        "ambiguous": sum(r["ambiguous"] for r in per_pmcid),
        "unmatched_studies": sum(r["unmatched_studies"] for r in per_pmcid),
        "needs_review": sum(1 for r in per_pmcid if r["needs_review"]),
    }

    return {
        "tier": tier,
        "totals": totals,
        "reviews": per_pmcid,
    }


def write_pmid_resolution_reports(tier: str = "all") -> dict[str, dict]:
    out = {}
    for t in resolve_tiers(tier):
        report = pmid_resolution_report(t)
        path = tier_paths(t)["reports"] / "pmid_resolution.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        out[t] = report
    return out
