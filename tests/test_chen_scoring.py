import pytest

from cochrane_bench.corpus.manifest import write_jsonl
from cochrane_bench.eval.chen_scoring import score_chen_fulltext_split
from cochrane_bench.schemas import ExternalScreeningRecord


def _rec(candidate_id, label, split="val"):
    return ExternalScreeningRecord(
        candidate_id=candidate_id,
        split=split,
        cochrane_id="CD000001",
        title="T",
        abstract="A",
        label=label,
    )


def test_score_chen_fulltext_split_perfect_self_score(tmp_path):
    gold = [
        _rec("c1", "included"),
        _rec("c2", "excluded_fulltext"),
        _rec("c3", "excluded_fulltext"),
    ]
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    write_jsonl(gold_path, gold)
    write_jsonl(pred_path, gold)  # gold-as-pred: self-score

    result = score_chen_fulltext_split(pred_path, gold_path)
    assert result["n_gold"] == 3
    assert result["n_pred"] == 3
    assert result["invalid_pred_labels"] == 0
    assert result["classification"]["accuracy"] == 1.0


def test_score_chen_fulltext_split_gold_invalid_label_raises(tmp_path):
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    # Gold row with an out-of-place label ("excluded_title_abstract" should
    # never survive build_fulltext_pool's allowlist) -- write raw JSON to
    # simulate a broken gold-building pipeline without fighting Pydantic's
    # own Literal validation on construction.
    gold_path.write_text(
        '{"candidate_id": "c1", "label": "excluded_title_abstract"}\n', encoding="utf-8"
    )
    write_jsonl(pred_path, [_rec("c1", "included")])

    with pytest.raises(ValueError):
        score_chen_fulltext_split(pred_path, gold_path)


def test_score_chen_fulltext_split_pred_invalid_label_is_abstention(tmp_path):
    gold = [_rec("c1", "included"), _rec("c2", "excluded_fulltext")]
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    write_jsonl(gold_path, gold)

    # c1's prediction has a bogus/out-of-place label -- must not raise; must
    # be excluded from scoring and counted, and c1's absence from pred_by_key
    # penalizes accuracy (per _classification_metrics's existing
    # abstention-penalizes-accuracy behavior).
    pred_path.write_text(
        '{"candidate_id": "c1", "label": "excluded_title_abstract"}\n'
        '{"candidate_id": "c2", "label": "excluded_fulltext"}\n',
        encoding="utf-8",
    )

    result = score_chen_fulltext_split(pred_path, gold_path)
    assert result["invalid_pred_labels"] == 1
    # c1 penalized (absent from pred), c2 correct -> accuracy 0.5
    assert result["classification"]["accuracy"] == 0.5


def test_score_chen_fulltext_split_duplicate_candidate_id_in_gold_raises(tmp_path):
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    gold_path.write_text(
        '{"candidate_id": "c1", "label": "included"}\n'
        '{"candidate_id": "c1", "label": "excluded_fulltext"}\n',
        encoding="utf-8",
    )
    write_jsonl(pred_path, [_rec("c1", "included")])

    with pytest.raises(ValueError):
        score_chen_fulltext_split(pred_path, gold_path)


def test_score_chen_fulltext_split_duplicate_candidate_id_in_pred_raises(tmp_path):
    gold_path = tmp_path / "gold.jsonl"
    pred_path = tmp_path / "pred.jsonl"
    write_jsonl(gold_path, [_rec("c1", "included")])
    pred_path.write_text(
        '{"candidate_id": "c1", "label": "included"}\n'
        '{"candidate_id": "c1", "label": "excluded_fulltext"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        score_chen_fulltext_split(pred_path, gold_path)
