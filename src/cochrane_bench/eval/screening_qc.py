"""Cross-tabulate two systems' ``task2_review`` predictions (see
``baseline/review_batch.py``) against gold, for human QC of the Task 2
full-text-screening baseline.

Output split, and why it is NOT interchangeable (a copyright requirement,
not a style choice): ``reports/{tier}/screening_qc_*.json`` is git-tracked
(``reports/cc-by/*.json`` specifically -- see this repo's CLAUDE.md) while
``data/`` is entirely gitignored. PubMed titles and abstracts are the
publisher's copyrighted text, not Cochrane's, regardless of the review's own
licence -- ``tasks/screening.py``'s module docstring and CLAUDE.md's
"task2_screening.jsonl is never exported, in either tier" decision are both
about exactly this text. So any output that could carry an abstract-derived
string (a candidate's title, a model's free-text screening rationale) MUST
land under ``data/`` only, never under the tracked ``reports/`` tree. This
is enforced by construction here, not by a filter: :func:`build_screening_qc`'s
``summary`` dict is built from counts/labels/gold's-own-reason-text only
(gold's ``exclusion_reason`` is Cochrane's own wording, not PubMed's, so it
is fine as a summary key) and never touches a candidate's title, abstract,
or either model's ``reason`` string; only :class:`QcWorklistRow` (written to
``data/baseline/{tier}/qc/*.jsonl``) carries those fields.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from cochrane_bench.baseline.review_batch import Task2ReviewDecision
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.paths import baseline_dir, data_root, predictions_path, tier_paths
from cochrane_bench.schemas import ScreeningDataset, Tier
from cochrane_bench.tasks.build_gold import GOLD_FILES

logger = logging.getLogger(__name__)


class QcWorklistRow(BaseModel):
    """One human-review-worthy record: both systems agreed with EACH OTHER
    but disagreed with gold. Carries the candidate's own title/abstract-
    derived text (see the module docstring for why this model, unlike
    :func:`build_screening_qc`'s summary dict, is written only under
    ``data/``, never ``reports/``)."""

    pmcid: str
    cochrane_id: Optional[str] = None
    pmid: str
    gold_label: str
    model_label: str
    gold_exclusion_reason: str = ""
    reason_a: str = ""
    reason_b: str = ""
    title: str = ""
    abstract_missing: bool = False


def _safe_div(num: int, den: int) -> Optional[float]:
    return num / den if den else None


def _update_confusion(counts: dict[str, int], gold_label: str, pred_label: str) -> None:
    """Accumulate a 2x2 confusion table with "included" as the positive
    class -- ``counts`` keys are ``tp``/``fp``/``fn``/``tn``."""
    if gold_label == "included" and pred_label == "included":
        counts["tp"] += 1
    elif gold_label == "excluded" and pred_label == "included":
        counts["fp"] += 1
    elif gold_label == "included" and pred_label == "excluded":
        counts["fn"] += 1
    else:
        counts["tn"] += 1


def _confusion_metrics(counts: dict[str, int]) -> dict[str, Optional[float]]:
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    return {
        "included_recall": _safe_div(tp, tp + fn),
        "included_precision": _safe_div(tp, tp + fp),
        "excluded_recall": _safe_div(tn, tn + fp),
        "excluded_precision": _safe_div(tn, tn + fn),
    }


def _cell_key(gold_label: str, a_label: str, b_label: str) -> str:
    """One of the 8 cells of the (gold x system_a x system_b) 2x2x2 table.
    When the two systems AGREE with each other, the key collapses their
    shared label into a "both_<label>" suffix (e.g.
    ``gold_included_both_included``); when they disagree, both labels are
    named explicitly (e.g. ``gold_included_a_included_b_excluded``). Every
    (gold, a, b) combination maps to exactly one of these 8 distinct
    strings -- there is no collision between the "both" and "a/b" forms."""
    if a_label == b_label:
        return f"gold_{gold_label}_both_{a_label}"
    return f"gold_{gold_label}_a_{a_label}_b_{b_label}"


def _cohen_kappa(ab_counts: dict[tuple[str, str], int], n: int) -> Optional[float]:
    """Cohen's kappa for two raters over a binary label, from the raw
    (system_a label, system_b label) contingency counts over the ``n``
    jointly-judged records. ``None`` when there is nothing to compare
    (``n == 0``) or when the expected chance agreement is 1 (``pe == 1`` --
    both raters used only one label between them, so kappa's denominator
    ``1 - pe`` is zero and the statistic is undefined, not 1.0)."""
    if n == 0:
        return None
    po = (ab_counts.get(("included", "included"), 0) + ab_counts.get(("excluded", "excluded"), 0)) / n
    a_included = ab_counts.get(("included", "included"), 0) + ab_counts.get(("included", "excluded"), 0)
    b_included = ab_counts.get(("included", "included"), 0) + ab_counts.get(("excluded", "included"), 0)
    pe = (a_included / n) * (b_included / n) + ((n - a_included) / n) * ((n - b_included) / n)
    if pe == 1:
        return None
    return (po - pe) / (1 - pe)


def build_screening_qc(
    gold: list[ScreeningDataset],
    pred_a: list[ScreeningDataset],
    pred_b: list[ScreeningDataset],
    system_a: str,
    system_b: str,
    reasons_a: Optional[dict[tuple[str, str], str]] = None,
    reasons_b: Optional[dict[tuple[str, str], str]] = None,
) -> tuple[dict, list[QcWorklistRow]]:
    """Pure. Matching unit is ``(pmcid, pmid)``. A gold record with no
    corresponding prediction row/record in a system is counted
    ``unjudged_<a|b>`` for that system and excluded from that system's own
    accuracy/recall/precision denominators (a missing judgment is never
    folded into "wrong") -- see CLAUDE.md's "結果は「成功／正当な空結果／
    失敗／結果不明」で区別する" rule, applied here to per-system coverage.
    ``per_review``'s own ``accuracy_<a|b>`` follows the same rule: it divides
    by that REVIEW's judged count for that system, not the review's total
    record count, and is ``None`` when the system judged 0 records in that
    review.

    ``reasons_a``/``reasons_b``, when given, are ``{(pmcid, pmid): reason}``
    maps covering BOTH labels (see
    ``baseline/review_batch.py``'s ``decisions.jsonl`` sidecar/
    ``Task2ReviewDecision`` -- the prediction file's own
    ``ScreeningRecord.exclusion_reason`` is empty for an "included" label by
    design, so it alone cannot supply a worklist row's ``reason_a``/
    ``reason_b`` for the gold-excluded/both-included case). When a mapping
    is ``None`` (the caller has no sidecar for that system), the worklist
    falls back to the prediction's own ``exclusion_reason`` -- unchanged
    from this function's original behaviour, and still only populated for
    an "excluded" model label."""
    a_by_pmcid = {d.pmcid: d for d in pred_a}
    b_by_pmcid = {d.pmcid: d for d in pred_b}

    n_records = 0
    judged_a = judged_b = 0
    unjudged_a = unjudged_b = 0
    correct_a = correct_b = 0
    conf_a: dict[str, int] = defaultdict(int)
    conf_b: dict[str, int] = defaultdict(int)

    both_judged_total = 0
    both_judged_agree = 0
    ab_counts: dict[tuple[str, str], int] = defaultdict(int)
    cells: dict[str, int] = {
        _cell_key(g, a, b): 0
        for g in ("included", "excluded")
        for a in ("included", "excluded")
        for b in ("included", "excluded")
    }

    both_disagree_with_gold = 0
    both_disagree_by_gold_label: dict[str, int] = defaultdict(int)
    both_disagree_by_exclusion_reason: dict[str, int] = defaultdict(int)
    both_disagree_without_abstract = 0
    # Tier-wide denominator for the reason breakdown below: how many
    # gold-EXCLUDED records (worklist or not) carry each exact reason
    # string -- see the module's reason-breakdown docstring on
    # both_disagree_by_exclusion_reason for why a raw count alone is
    # uninterpretable.
    gold_reason_totals: dict[str, int] = defaultdict(int)

    per_review: dict[str, dict] = {}
    worklist: list[QcWorklistRow] = []

    for gdataset in sorted(gold, key=lambda d: d.pmcid):
        pmcid = gdataset.pmcid
        a_records = {r.pmid: r for r in a_by_pmcid[pmcid].records} if pmcid in a_by_pmcid else {}
        b_records = {r.pmid: r for r in b_by_pmcid[pmcid].records} if pmcid in b_by_pmcid else {}

        review_n = 0
        review_judged_a = review_judged_b = 0
        review_correct_a = review_correct_b = 0
        review_both_judged = review_both_agree = review_both_disagree = 0

        for grecord in gdataset.records:
            n_records += 1
            review_n += 1
            gold_label = grecord.label
            if gold_label == "excluded":
                reason_key = grecord.exclusion_reason or "(no reason recorded)"
                gold_reason_totals[reason_key] += 1
            a_rec = a_records.get(grecord.pmid)
            b_rec = b_records.get(grecord.pmid)

            if a_rec is None:
                unjudged_a += 1
            else:
                judged_a += 1
                review_judged_a += 1
                _update_confusion(conf_a, gold_label, a_rec.label)
                if a_rec.label == gold_label:
                    correct_a += 1
                    review_correct_a += 1

            if b_rec is None:
                unjudged_b += 1
            else:
                judged_b += 1
                review_judged_b += 1
                _update_confusion(conf_b, gold_label, b_rec.label)
                if b_rec.label == gold_label:
                    correct_b += 1
                    review_correct_b += 1

            if a_rec is not None and b_rec is not None:
                both_judged_total += 1
                review_both_judged += 1
                ab_counts[(a_rec.label, b_rec.label)] += 1
                cells[_cell_key(gold_label, a_rec.label, b_rec.label)] += 1
                if a_rec.label == b_rec.label:
                    both_judged_agree += 1
                    review_both_agree += 1
                    if a_rec.label != gold_label:
                        both_disagree_with_gold += 1
                        review_both_disagree += 1
                        both_disagree_by_gold_label[gold_label] += 1
                        if gold_label == "excluded":
                            # `reason_key` was already computed above (every
                            # gold-excluded record's contribution to
                            # gold_reason_totals) -- reused here rather than
                            # recomputed.
                            both_disagree_by_exclusion_reason[reason_key] += 1
                        if not grecord.abstract:
                            both_disagree_without_abstract += 1
                        if reasons_a is not None:
                            reason_a = reasons_a.get((pmcid, grecord.pmid), "")
                        else:
                            reason_a = a_rec.exclusion_reason if a_rec.label == "excluded" else ""
                        if reasons_b is not None:
                            reason_b = reasons_b.get((pmcid, grecord.pmid), "")
                        else:
                            reason_b = b_rec.exclusion_reason if b_rec.label == "excluded" else ""
                        worklist.append(
                            QcWorklistRow(
                                pmcid=pmcid,
                                cochrane_id=gdataset.cochrane_id,
                                pmid=grecord.pmid,
                                gold_label=gold_label,
                                model_label=a_rec.label,
                                gold_exclusion_reason=grecord.exclusion_reason,
                                reason_a=reason_a,
                                reason_b=reason_b,
                                title=grecord.title,
                                abstract_missing=not bool(grecord.abstract),
                            )
                        )

        per_review[pmcid] = {
            "n_records": review_n,
            "accuracy_a": _safe_div(review_correct_a, review_judged_a),
            "accuracy_b": _safe_div(review_correct_b, review_judged_b),
            "model_agreement": _safe_div(review_both_agree, review_both_judged),
            "both_disagree": review_both_disagree,
        }

    ambiguous_total = sum(len(d.ambiguous_label_pmids) for d in gold)
    ambiguous_pmcids = sorted(d.pmcid for d in gold if d.ambiguous_label_pmids)

    reason_breakdown = {
        key: {"both_disagree": k, "n_gold_excluded": gold_reason_totals[key]}
        for key, k in sorted(both_disagree_by_exclusion_reason.items(), key=lambda kv: (-kv[1], kv[0]))
    }

    summary: dict = {
        "n_reviews": len(gold),
        "n_records": n_records,
        "system_a": system_a,
        "system_b": system_b,
        "judged_a": judged_a,
        "judged_b": judged_b,
        "unjudged_a": unjudged_a,
        "unjudged_b": unjudged_b,
        "accuracy_a": _safe_div(correct_a, judged_a),
        "accuracy_b": _safe_div(correct_b, judged_b),
        "model_agreement": _safe_div(both_judged_agree, both_judged_total),
        "cohen_kappa": _cohen_kappa(ab_counts, both_judged_total),
        "both_disagree_with_gold": both_disagree_with_gold,
        "both_disagree_with_gold_by_gold_label": dict(both_disagree_by_gold_label),
        # Each value is {"both_disagree": k, "n_gold_excluded": n} -- k
        # alone is uninterpretable without n (measured on real cc-by gold:
        # 2,603 excluded records carry 1,030 distinct reason strings, so a
        # raw count per string says nothing about rate). Only reasons with
        # k > 0 are listed; sorted by k desc, then reason text asc.
        "both_disagree_by_exclusion_reason": reason_breakdown,
        "both_disagree_without_abstract": both_disagree_without_abstract,
        "gold_ambiguous_label_pmids": {"total": ambiguous_total, "pmcids": ambiguous_pmcids},
        "per_review": per_review,
    }
    for suffix, conf in (("a", conf_a), ("b", conf_b)):
        for metric, value in _confusion_metrics(conf).items():
            summary[f"{metric}_{suffix}"] = value
    summary.update(cells)

    return summary, worklist


def _load_reasons(tier: Tier, system: str, root: Path | None) -> Optional[dict[tuple[str, str], str]]:
    """Load a system's ``decisions.jsonl`` sidecar (see
    ``baseline/review_batch.py``'s ``Task2ReviewDecision``) into a
    ``{(pmcid, pmid): reason}`` map covering BOTH labels. ``None`` -- not an
    empty dict -- when the sidecar file itself doesn't exist yet (an older
    ``ingest-task2-review-responses`` run, before this sidecar existed, or a
    system that hasn't been ingested at all), so :func:`build_screening_qc`
    can tell "no sidecar, fall back to the prediction's own
    exclusion_reason" apart from "sidecar exists but happens to have no
    rows for this pmid"."""
    path = baseline_dir(tier, system, "task2_review", root) / "decisions.jsonl"
    if not path.exists():
        logger.warning(
            "screening-qc: no decisions.jsonl for %s/%s/task2_review -- "
            "worklist reason_a/reason_b for this system will fall back to "
            "the prediction file's own exclusion_reason (empty for "
            "included labels)",
            tier,
            system,
        )
        return None
    return {(row.pmcid, row.pmid): row.reason for row in read_jsonl(path, Task2ReviewDecision)}


def run_screening_qc(
    tier: Tier,
    system_a: str,
    system_b: str,
    root: Path | None = None,
    out_dir: Path | None = None,
) -> dict:
    """I/O wrapper: load gold + both systems' ``task2_review`` predictions
    (and, when present, their ``decisions.jsonl`` sidecars -- see
    :func:`_load_reasons`), build the QC summary/worklist, and write them to
    their required split locations (see the module docstring for why the
    split is not optional). ``out_dir`` overrides only the summary's
    ``reports/{tier}/`` destination (useful for a test's ``tmp_path``); the
    worklist always goes under ``<root>/data/baseline/{tier}/qc/``,
    mirroring ``baseline_dir``'s own
    ``data/baseline/{tier}/{system}/{task}/`` layout even though "qc" is not
    a system name."""
    paths = tier_paths(tier, root)
    gold = read_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], ScreeningDataset)
    pred_a = read_jsonl(predictions_path(tier, system_a, "task2_review", root), ScreeningDataset)
    pred_b = read_jsonl(predictions_path(tier, system_b, "task2_review", root), ScreeningDataset)
    reasons_a = _load_reasons(tier, system_a, root)
    reasons_b = _load_reasons(tier, system_b, root)

    summary, worklist = build_screening_qc(
        gold, pred_a, pred_b, system_a, system_b, reasons_a=reasons_a, reasons_b=reasons_b
    )

    reports_dir = out_dir if out_dir is not None else paths["reports"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / f"screening_qc_{system_a}_vs_{system_b}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    qc_dir = (Path(root) if root is not None else data_root()) / "data" / "baseline" / tier / "qc"
    worklist_path = qc_dir / f"screening_qc_{system_a}_vs_{system_b}_worklist.jsonl"
    write_jsonl(worklist_path, worklist)

    logger.info(
        "screening-qc %s: %s vs %s -> n_reviews=%s n_records=%s worklist=%s",
        tier,
        system_a,
        system_b,
        summary["n_reviews"],
        summary["n_records"],
        len(worklist),
    )
    return summary
