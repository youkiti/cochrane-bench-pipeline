"""Paired tables distinguish missing responses from incorrect decisions."""

from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.eval.screening_fulltext_compare import compare_screening_fulltext
from cochrane_bench.schemas import ScreeningDataset, ScreeningRecord, Task2Gold


def dataset(labels, pmcid="PMC100"):
    return ScreeningDataset(pmcid=pmcid, tier="cc-by", records=[
        ScreeningRecord(pmid=str(i), label=label) for i, label in labels.items()
    ])


def test_paired_records_studies_scores_and_restriction(tmp_path):
    gold = dataset({1: "included", 2: "included", 3: "excluded", 4: "excluded", 5: "included", 6: "included"})
    a = dataset({1: "included", 2: "excluded", 3: "included", 4: "excluded", 6: "excluded", 99: "included"})
    f = dataset({1: "excluded", 2: "included", 3: "excluded", 5: "included", 6: "excluded"})
    gp, ap, fp = (tmp_path / name for name in ("task2_screening_oa.jsonl", "a.jsonl", "f.jsonl"))
    write_jsonl(gp, [gold])
    write_jsonl(ap, [a, dataset({99: "included"}, "PMC200")])
    write_jsonl(fp, [f])
    write_jsonl(tmp_path / "task2_search_screen.jsonl", [Task2Gold(
        pmcid="PMC100", tier="cc-by", pmid_to_study_id={"1": ["same"], "2": ["same"]},
    )])
    out = tmp_path / "comparison.json"
    result = compare_screening_fulltext(ap, fp, gp, out)
    table = result["paired_records"]["overall"]
    assert table == dict(both_correct=0, abstract_only_correct=1, fulltext_only_correct=2,
                         both_wrong=1, missing_abstract=1, missing_fulltext=1)
    assert result["paired_records"]["excluded"]["missing_fulltext"] == 1
    study = result["paired_included_studies"]
    assert study == dict(both_correct=1, abstract_only_correct=0, fulltext_only_correct=0,
                         both_wrong=1, missing_abstract=1, missing_fulltext=0)
    for score in result["scores"].values():
        assert "per_review" not in score
        assert score["aggregate"]["study_level_n_included_studies"] == 3
    restricted = read_jsonl(tmp_path / "comparison.abstract_restricted.jsonl", ScreeningDataset)
    assert len(restricted) == 1
    assert "99" not in {r.pmid for r in restricted[0].records}
    assert out.exists()


def test_missing_whole_reviews_and_singletons(tmp_path):
    gp, ap, fp = (tmp_path / name for name in ("gold.jsonl", "a.jsonl", "f.jsonl"))
    write_jsonl(gp, [dataset({1: "included", 2: "excluded"})])
    write_jsonl(ap, [])
    write_jsonl(fp, [])
    write_jsonl(tmp_path / "task2_search_screen.jsonl", [])
    result = compare_screening_fulltext(ap, fp, gp, tmp_path / "out.json")
    table = result["paired_records"]["overall"]
    assert table["missing_abstract"] == table["missing_fulltext"] == 2
    assert table["both_wrong"] == 0
    assert result["paired_included_studies"]["missing_abstract"] == 1
