"""Pure per-tool judgement and support-text scoring for RoB extraction."""

from collections import Counter

from cochrane_bench.data_io.revman_risk_of_bias import normalize_judgement
from cochrane_bench.eval.metrics import rouge_l
from cochrane_bench.schemas import RobGoldRow


def _judgement_key(value: str) -> str:
    """Match known labels without case; preserve the text of unknown labels."""
    label = normalize_judgement(value.strip().capitalize())
    return "other:" + value.strip().casefold() if label == "other" else label


def score_rob(gold_rows: list[RobGoldRow], predictions: dict[str, dict]) -> dict:
    """Blank gold labels are excluded; missing predictions score zero."""
    result = {}
    for tool in sorted({r.tool for r in gold_rows} | {"all"}):
        rows = [r for r in gold_rows if tool == "all" or r.tool == tool]
        labelled = [r for r in rows if r.judgement.strip()]
        answered = [r for r in labelled if predictions.get(r.row_id, {}).get("judgement", "").strip()]
        labels = [(_judgement_key(r.judgement), _judgement_key(predictions[r.row_id]["judgement"])) for r in answered]
        correct = sum(g == p for g, p in labels)
        n = len(labels)
        kappa = None
        if n:
            gold_counts = Counter(g for g, _ in labels)
            pred_counts = Counter(p for _, p in labels)
            expected = sum(gold_counts[c] * pred_counts[c] for c in gold_counts.keys() | pred_counts.keys()) / n**2
            if expected < 1:
                kappa = (correct / n - expected) / (1 - expected)
        support = [r for r in rows if r.support.strip()]
        review_accuracies = []
        for pmcid in sorted({r.pmcid for r in labelled}):
            review = [r for r in labelled if r.pmcid == pmcid]
            review_accuracies.append(sum(
                bool(predictions.get(r.row_id, {}).get("judgement", "").strip())
                and _judgement_key(predictions[r.row_id]["judgement"]) == _judgement_key(r.judgement)
                for r in review
            ) / len(review))
        result[tool] = dict(sorted({
            "n_items": len(labelled), "n_answered": n,
            "judgement_accuracy": correct / len(labelled) if labelled else None,
            "judgement_accuracy_answered": correct / n if n else None,
            "cohen_kappa": kappa,
            "n_support_items": len(support),
            "support_rouge_l_mean": sum(rouge_l(predictions.get(r.row_id, {}).get("support", ""), r.support)
                                        for r in support) / len(support) if support else None,
            "judgement_accuracy_review_macro": sum(review_accuracies) / len(review_accuracies) if review_accuracies else None,
        }.items()))
    return result
