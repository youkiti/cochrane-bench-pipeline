"""Scoring for the external Chen et al. 2025 full-text-screening candidate
pool (see ``data_io/chen_screening.py`` and its ``build_fulltext_pool``).

Independent of ``eval/scoring.py``'s ``score_file``/``score_tier`` -- Chen
carries no ``pmcid``/``tier`` concept (it isn't routed through ``tier_paths``),
so this module deliberately is not wired into those.
"""

from __future__ import annotations

from pathlib import Path

from cochrane_bench.corpus.manifest import iter_jsonl_fields
from cochrane_bench.eval.metrics import _classification_metrics

# Gold rows come from build_fulltext_pool's allowlist-filtered output, so a
# gold label should only ever be one of these two.
_GOLD_LABEL_MAP = {
    "included": "included",
    "excluded_fulltext": "excluded",
}

# A model prediction could contain any string; only these two map cleanly.
_PRED_LABEL_MAP = {
    "included": "included",
    "excluded_fulltext": "excluded",
}


def _load_labels(path: Path, kind: str) -> dict[str, str]:
    """Stream ``candidate_id``/``label`` pairs from a JSONL file, raising
    immediately on a duplicate ``candidate_id`` (a submission/gold file with
    duplicate ids would otherwise silently overwrite in dict construction)."""
    out: dict[str, str] = {}
    for row in iter_jsonl_fields(path, ["candidate_id", "label"]):
        cid = row["candidate_id"]
        if cid in out:
            raise ValueError(f"duplicate candidate_id {cid!r} in {kind} file {path}")
        out[cid] = row["label"]
    return out


def score_chen_fulltext_split(pred_path: Path, gold_path: Path) -> dict:
    """Score a prediction JSONL (``candidate_id``/``label`` rows) against a
    Chen full-text-screening pool gold file (``{split}_fulltext.jsonl``)."""
    gold_raw = _load_labels(gold_path, "gold")
    pred_raw = _load_labels(pred_path, "prediction")

    gold_by_key: dict[str, str] = {}
    for cid, label in gold_raw.items():
        if label not in _GOLD_LABEL_MAP:
            raise ValueError(
                f"invalid gold label {label!r} for candidate_id {cid!r} in "
                f"{gold_path} (expected 'included' or 'excluded_fulltext' -- "
                "build_fulltext_pool's allowlist should never let anything "
                "else through; this means the gold-building pipeline is broken)"
            )
        gold_by_key[cid] = _GOLD_LABEL_MAP[label]

    pred_by_key: dict[str, str] = {}
    invalid_pred_labels = 0
    for cid, label in pred_raw.items():
        mapped = _PRED_LABEL_MAP.get(label)
        if mapped is None:
            # Any other value -- genuinely invalid, or valid-but-out-of-place
            # (e.g. "excluded_title_abstract", "excluded") -- is treated as an
            # abstention: drop it so _classification_metrics sees the
            # candidate as simply absent (already penalized as incorrect).
            invalid_pred_labels += 1
            continue
        pred_by_key[cid] = mapped

    classification = _classification_metrics(pred_by_key, gold_by_key)

    return {
        "n_gold": len(gold_raw),
        "n_pred": len(pred_raw),
        "invalid_pred_labels": invalid_pred_labels,
        "classification": classification,
    }
