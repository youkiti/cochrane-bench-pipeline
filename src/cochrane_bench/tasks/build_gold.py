"""Phase D orchestrator: turn parsed reviews into per-task gold JSONL.

Reads ``data/interim/{tier}/parsed/*.json`` and writes
``data/processed/{tier}/gold/task{1,2,3}_*.jsonl``. Pure transformation --
no network.

Routing by ``article_type``:
* Tier-scoped corpus policy (``corpus/policy.py``): some ``article_type``s
  are corpus members in one tier but not another, or not corpus members in
  any tier. ``non-review`` (editorial/letter/etc. the CDSR sweep caught) and
  ``excluded`` (owner-excluded reviews, e.g. the component-NMA whose studies
  are not enumerable -- docs/DECISIONS_NEEDED20260709.md decision 1) are
  excluded from *all* tasks in *both* tiers (owner decision, 2026-09-02 --
  centralized into ``corpus/policy.py`` after PMC11580791, a `non-review`
  editorial, turned up in the `cc-by` gold-validation worklist because that
  worklist only consulted this module's policy, not this file's old inline
  filter). ``protocol`` is excluded from BOTH tiers (owner decision,
  2026-08-13 for `cc-by-nc` -- protocols are 41% of the NC tier and only
  ever produced Task 1 gold; extended to `cc-by` on 2026-09-15 after the
  tier's one protocol, PMC12994130, was flagged `needs_fix` on all three
  Task 1/2/3 gold rows in the gold-review app -- see `corpus/policy.py`'s
  module docstring for both dated entries). ``overview`` is excluded from
  BOTH tiers (owner decision, 2026-09-02 -- an overview's included unit is
  other Cochrane reviews, not primary studies, so it can never carry Task
  2/3 gold and its Task 1 criteria describe a different task entirely:
  `cc-by` 3 reviews, `cc-by-nc` 6 reviews). Applied before Task 1 is built,
  so a policy-excluded review gets no gold in any task.
* ``protocol`` and ``overview`` -> (where still a corpus member) Task 1 only.
  A protocol has eligibility + search but no executed studies yet; an
  overview's included unit is other Cochrane *reviews*, not primary studies.
  Both lack Task 2/3 material. In practice, now that the policy above
  excludes both ``protocol`` and ``overview`` from both tiers, this filter
  never fires on a real corpus member any more -- it is kept as-is (not
  removed) as the safety net if the policy is ever relaxed for either
  article_type/tier combination.
* everything else -> all three tasks, except owner-confirmed empty
  Characteristics reviews, which get Task 1/2 gold only.

Every review's ``Task2Gold`` also passes through
``tasks/task2_label_conflicts.resolve_task2_label_conflicts`` before being
written, right after ``build_task2_gold`` -- see that function's own
docstring and ``corpus/policy.py``'s 2026-09-22 owner decision for what it
resolves (a PMID landing in both ``included_pmids`` and ``excluded_pmids``)
and why.
"""

from __future__ import annotations

import logging
from collections import defaultdict

from cochrane_bench.corpus.build_corpus import load_parsed_reviews
from cochrane_bench.corpus.manifest import read_jsonl, read_manifest, write_jsonl
from cochrane_bench.corpus.policy import (
    EMPTY_CHARACTERISTICS_REVIEWS,
    TASK2_GOLD_PMID_REMOVALS,
    TASK2_PMID_MISATTRIBUTIONS,
    assert_empty_characteristics_invariants,
    assert_empty_review_invariants,
    assert_superseded_version_invariants,
    split_by_policy,
)
from cochrane_bench.paths import resolve_tiers, tier_paths
from cochrane_bench.schemas import ReferenceResolution, Task2AdjudicationLedgerEntry, Task2Evidence
from cochrane_bench.tasks.data_extraction import build_task3_gold
from cochrane_bench.tasks.protocol import build_task1_gold
from cochrane_bench.tasks.search_screen import build_task2_gold
from cochrane_bench.tasks.task1_corrections import get_task1_corrections
from cochrane_bench.corrections_data import (
    assert_license_dirs_present, assert_license_dirs_match_manifest, load_list,
)
from cochrane_bench.tasks.task2_adjudication_ledger import dedupe_ledger_entries, group_by_pmcid
from cochrane_bench.tasks.task2_label_conflicts import resolve_task2_label_conflicts
from cochrane_bench.tasks.task2_pmid_removals import remove_task2_gold_pmids

logger = logging.getLogger(__name__)

GOLD_FILES = {
    "task1": "task1_protocol.jsonl",
    "task2": "task2_search_screen.jsonl",
    "task3": "task3_data_extraction.jsonl",
    "task3_numeric": "task3_numeric.jsonl",
    "task3_rob": "task3_rob.jsonl",
    # Evaluation-only: re-scores the SAME file `enrich-screening` already
    # produces (task2's ScreeningDataset enrichment output) a different way --
    # there is no separate task2_fulltext builder in build_gold_for_tier.
    "task2_fulltext": "task2_screening.jsonl",
}


def _load_task2_evidence_by_pmcid(tier: str) -> dict[str, Task2Evidence]:
    """Load every ``data/interim/{tier}/task2_evidence/*.json`` once per
    tier (not once per review -- N-file-reads-per-review would be wasteful).
    Empty dict when the directory doesn't exist yet (PR1's
    `build-task2-evidence` hasn't been run for this tier)."""
    evidence_dir = tier_paths(tier)["task2_evidence"]
    if not evidence_dir.exists():
        return {}
    out: dict[str, Task2Evidence] = {}
    for path in sorted(evidence_dir.glob("*.json")):
        evidence = Task2Evidence.model_validate_json(path.read_text(encoding="utf-8"))
        out[evidence.pmcid] = evidence
    return out


def _load_resolutions_by_pmcid(tier: str) -> dict[str, list[ReferenceResolution]]:
    """Load ``data/interim/{tier}/pmid_resolution_cache.jsonl`` once per tier
    and group by pmcid. Empty dict when the file doesn't exist yet (PR2's
    `resolve-task2-pmids` hasn't been run for this tier)."""
    rows = read_jsonl(tier_paths(tier)["pmid_resolution_cache"], ReferenceResolution)
    grouped: dict[str, list[ReferenceResolution]] = defaultdict(list)
    for row in rows:
        grouped[row.pmcid].append(row)
    return dict(grouped)


def _load_task2_ledger_by_pmcid(tier: str) -> dict[str, list[Task2AdjudicationLedgerEntry]]:
    """Load the tier's curated adjudication ledger
    (``data/processed/{tier}/task2_adjudication_ledger.jsonl``) once per
    tier and group by pmcid -- same shape as ``_load_task2_evidence_by_pmcid``
    above. Empty dict when the file doesn't exist yet (no ledger has ever
    been written for this tier) -- an empty/absent ledger must leave gold
    byte-identical to before this existed (see
    ``test_task2_gold_empty_ledger_is_byte_identical``).

    Deliberately resolves the path through THIS module's own ``tier_paths``
    (not by calling ``task2_adjudication_ledger.load_ledger_entries``, which
    resolves its own path independently) -- keeps every per-tier loader in
    this file going through the same, single, test-mockable ``tier_paths``
    call that ``_load_task2_evidence_by_pmcid``/``_load_resolutions_by_pmcid``
    already use, rather than introducing a second path-resolution route a
    test mocking ``tier_paths`` here wouldn't intercept."""
    path = tier_paths(tier)["task2_adjudication_ledger"]
    entries = dedupe_ledger_entries(read_jsonl(path, Task2AdjudicationLedgerEntry))
    return group_by_pmcid(entries)


def build_gold_for_tier(tier: str) -> dict[str, int]:
    assert_license_dirs_present("task1_corrections", tier)
    manifest_licenses = {entry.pmcid: entry.license for entry in read_manifest(tier_paths(tier)["manifest"])}
    assert_license_dirs_match_manifest(load_list("task1_corrections"), manifest_licenses)
    reviews = load_parsed_reviews(tier)
    gold_dir = tier_paths(tier)["gold"]
    evidence_by_pmcid = _load_task2_evidence_by_pmcid(tier)
    resolutions_by_pmcid = _load_resolutions_by_pmcid(tier)
    ledger_by_pmcid = _load_task2_ledger_by_pmcid(tier)

    # Tier-scoped + tier-independent corpus policy (corpus/policy.py) --
    # non-review/excluded article_types in every tier, protocols in both
    # tiers (owner decision, 2026-08-13 for cc-by-nc; extended to cc-by on
    # 2026-09-15), and overviews in both tiers (owner decision, 2026-09-02).
    # `dropped` is kept only to surface its count below; it never flows into
    # task1/2/3.
    reviews, dropped = split_by_policy(reviews, tier)

    # Build-time guard (corpus/policy.py's EMPTY_REVIEWS allowlist, owner
    # decision 2026-09-16): checks BOTH directions between EMPTY_REVIEWS and
    # the reviews' own included_studies/included_reviews. Among the reviews
    # split_by_policy just kept, any review with zero included_studies AND
    # zero included_reviews that isn't a confirmed EMPTY_REVIEWS entry stops
    # this tier's gold build outright; among the reviews split_by_policy just
    # dropped, any EMPTY_REVIEWS entry that now has non-empty
    # included_studies or included_reviews (i.e. is no longer actually
    # empty) stops the build too, rather than silently continuing to drop it
    # from the corpus. Deliberately called only here, in Phase D --
    # eval/quality.py, eval/audit_worklist.py, and the review app all call
    # split_by_policy too but never this guard, so an unregistered empty
    # review keeps surfacing in the worklist via its own empty-review: parse
    # warning instead of taking those tools down.
    assert_empty_review_invariants(reviews, dropped, tier)

    # Build-time guard (corpus/policy.py's SUPERSEDED_REVIEW_VERSIONS
    # allowlist, owner decision 2026-09-22): only the newest version of each
    # Cochrane review article is a corpus member. Checks both directions
    # between SUPERSEDED_REVIEW_VERSIONS and the reviews' own DOI-derived
    # article id/version -- a duplicate article id among the reviews
    # split_by_policy just kept (an older version not yet registered) or a
    # registered pmcid with no newer version among kept (a stale
    # registration) both stop this tier's gold build. Same Phase-D-only
    # enforcement as assert_empty_review_invariants above.
    assert_superseded_version_invariants(reviews, dropped)

    # Owner-maintained Task 1 gold corrections (tasks/task1_corrections.py),
    # applied inside build_task1_gold itself -- logged here so a run makes
    # the count visible, and so a correction whose pmcid isn't in this
    # tier's kept corpus (e.g. after a corpus-policy change) surfaces as a
    # warning instead of silently doing nothing.
    kept_pmcids = {r.pmcid for r in reviews}
    tier_correction_pmcids = {pmcid for (t, pmcid) in get_task1_corrections() if t == tier}
    applied_correction_pmcids = tier_correction_pmcids & kept_pmcids
    logger.info(
        "tier %s: %d Task 1 gold correction(s) applied", tier, len(applied_correction_pmcids)
    )
    for pmcid in sorted(tier_correction_pmcids - kept_pmcids):
        logger.warning(
            "tier %s: Task 1 gold correction for %s is stale -- review not in "
            "this tier's kept corpus",
            tier,
            pmcid,
        )

    for pmcid in sorted(set(TASK2_GOLD_PMID_REMOVALS) - kept_pmcids):
        logger.warning(
            "tier %s: Task 2 gold PMID removal for %s -- review not in "
            "this tier's kept corpus; check the other tier before treating it as stale",
            tier,
            pmcid,
        )

    task1 = [build_task1_gold(r) for r in reviews]
    # Task 2/3 need included *primary studies* -> skip protocols and overviews
    # (an overview's included unit is other reviews, not studies). Since the
    # policy above now drops every protocol and every overview, in both
    # tiers, before this line, this filter never fires on a real corpus
    # member any more -- it stays in place as the safety net if the policy
    # is ever relaxed for either article_type/tier combination.
    review_docs = [r for r in reviews if r.article_type not in ("protocol", "overview")]
    task2 = [
        remove_task2_gold_pmids(
            resolve_task2_label_conflicts(
                build_task2_gold(
                    r,
                    evidence_by_pmcid.get(r.pmcid),
                    resolutions_by_pmcid.get(r.pmcid, []),
                    ledger_by_pmcid.get(r.pmcid, []),
                ),
                TASK2_PMID_MISATTRIBUTIONS.get(r.pmcid, {}),
            ),
            r,
            TASK2_GOLD_PMID_REMOVALS.get(r.pmcid, {}),
        )
        for r in review_docs
    ]
    for r in review_docs:
        for pmid in TASK2_GOLD_PMID_REMOVALS.get(r.pmcid, {}):
            logger.info("tier %s: Task 2 gold PMID removal applied: %s pmid=%s", tier, r.pmcid, pmid)
    # Phase D only: stop unregistered blank tables and stale registrations
    # before writing any gold; exclusions apply to Task 3 only.
    assert_empty_characteristics_invariants(review_docs, tier)
    task3 = [
        build_task3_gold(r)
        for r in review_docs
        if r.pmcid not in EMPTY_CHARACTERISTICS_REVIEWS
    ]
    logger.info(
        "tier %s: task3_excluded_empty_characteristics=%d",
        tier,
        len(review_docs) - len(task3),
    )

    write_jsonl(gold_dir / GOLD_FILES["task1"], task1)
    write_jsonl(gold_dir / GOLD_FILES["task2"], task2)
    write_jsonl(gold_dir / GOLD_FILES["task3"], task3)

    counts = {
        "task1": len(task1),
        "task2": len(task2),
        "task3": len(task3),
        "policy_excluded": len(dropped),
    }
    logger.info("tier %s gold: %s", tier, counts)
    return counts


def build_gold(tier: str = "all") -> dict[str, dict[str, int]]:
    return {t: build_gold_for_tier(t) for t in resolve_tiers(tier)}
