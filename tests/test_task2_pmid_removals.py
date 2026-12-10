"""Offline tests for owner-confirmed Task 2 gold PMID removals."""

from __future__ import annotations

import logging
import re

import pytest

from cochrane_bench.corpus.manifest import read_jsonl
from cochrane_bench.corpus.policy import TASK2_GOLD_PMID_REMOVALS
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    ExcludedStudyReason,
    ReviewDocument,
    StudyReference,
    Task2Gold,
    Task2LabelConflict,
)
from cochrane_bench.tasks.build_gold import build_gold_for_tier
from cochrane_bench.tasks.task2_pmid_removals import remove_task2_gold_pmids


@pytest.fixture
def review():
    return ReviewDocument(
        pmcid="PMC12640735",
        tier="cc-by",
        included_studies=[
            StudyReference(study_id="Hikari 2022-JPN"),
            StudyReference(study_id="Megumi 2023"),
        ],
    )


@pytest.fixture
def gold(review):
    return Task2Gold(
        pmcid=review.pmcid,
        tier=review.tier,
        included_pmids=["35599387", "36647323"],
        excluded_pmids=["22"],
        included_without_pmid=["Brennan 2006"],
        excluded_reasons=[
            ExcludedStudyReason(study_id="Excluded 2020", pmids=["22"], reason="Thesis"),
            ExcludedStudyReason(study_id="Duplicate 2022", pmids=["36647323", "22"], reason="Duplicate"),
        ],
        pmid_to_study_id={
            "22": ["excluded 2020"],
            "35599387": ["hikari 2022-jpn"],
            "36647323": ["hikari 2022-jpn"],
        },
        pmid_provenance={"22": "package_doi", "36647323": "jats_doi"},
        all_verified_pmids=["22", "35599387", "36647323"],
        label_conflicts=[
            Task2LabelConflict(pmid=p, resolved_label="included", kind="duplicate_reference")
            for p in ["35599387", "36647323"]
        ],
        needs_review=True,
    )


def test_empty_mapping_is_identical(gold, review):
    before = gold.model_dump(mode="json")
    updated = remove_task2_gold_pmids(gold, review, {})
    assert updated is gold
    assert updated.model_dump(mode="json") == before


def test_included_study_keeps_another_pmid(gold, review):
    before = gold.model_dump(mode="json")
    updated = remove_task2_gold_pmids(gold, review, {"36647323": "Whole supplement"})
    assert updated.included_pmids == ["35599387"]
    assert updated.excluded_pmids == ["22"]
    assert [r.pmids for r in updated.excluded_reasons] == [["22"], ["22"]]
    assert updated.pmid_to_study_id == {
        "22": ["excluded 2020"], "35599387": ["hikari 2022-jpn"],
    }
    assert updated.pmid_provenance == {"22": "package_doi"}
    assert updated.all_verified_pmids == ["22", "35599387"]
    assert updated.label_conflicts == [gold.label_conflicts[0]]
    assert updated.included_without_pmid == ["Brennan 2006"]
    assert updated.needs_review is True
    assert gold.model_dump(mode="json") == before


@pytest.mark.parametrize("already_without", [False, True])
def test_shared_pmid_only_appends_study_losing_last_pmid(gold, review, already_without):
    gold.pmid_to_study_id["36647323"].append("megumi 2023")
    if already_without:
        gold.included_without_pmid.append("Megumi 2023")
    updated = remove_task2_gold_pmids(gold, review, {"36647323": "Whole supplement"})
    assert updated.included_without_pmid == ["Brennan 2006", "Megumi 2023"]


def test_excluded_removal_keeps_reason_rows(gold, review):
    updated = remove_task2_gold_pmids(gold, review, {"22": "Thesis PMID is a journal article"})
    assert updated.excluded_pmids == []
    assert updated.included_pmids == gold.included_pmids
    assert len(updated.excluded_reasons) == 2
    assert updated.excluded_reasons[0].model_dump() == {
        **gold.excluded_reasons[0].model_dump(), "pmids": [],
    }
    assert updated.excluded_reasons[1].pmids == ["36647323"]
    assert "22" not in updated.pmid_to_study_id
    assert "22" not in updated.pmid_provenance
    assert "22" not in updated.all_verified_pmids
    assert updated.included_without_pmid == gold.included_without_pmid


def test_multiple_removals_use_final_study_coverage(gold, review):
    gold.needs_review = False
    updated = remove_task2_gold_pmids(
        gold, review, {"35599387": "Owner note", "36647323": "Owner note"}
    )
    assert updated.included_pmids == []
    assert updated.included_without_pmid == ["Brennan 2006", "Hikari 2022-JPN"]
    assert updated.label_conflicts == []
    assert updated.needs_review is False


def test_stale_pmid_raises_even_when_present_in_other_fields(gold, review):
    gold.included_pmids.remove("36647323")
    before = gold.model_dump(mode="json")
    with pytest.raises(ValueError) as exc_info:
        remove_task2_gold_pmids(gold, review, {"22": "Valid", "36647323": "Stale"})
    assert review.pmcid in str(exc_info.value)
    assert "36647323" in str(exc_info.value)
    assert gold.model_dump(mode="json") == before


def test_owner_list_has_exactly_six_removals():
    assert {
        (pmcid, pmid)
        for pmcid, removals in TASK2_GOLD_PMID_REMOVALS.items()
        for pmid in removals
    } == {
        ("PMC10175042", "36702122"),
        ("PMC12599494", "26929207"),
        ("PMC12599494", "31565800"),
        ("PMC12640735", "36647323"),
        ("PMC12645533", "38116264"),
        ("PMC5449577", "18380534"),
    }
    for pmcid, removals in TASK2_GOLD_PMID_REMOVALS.items():
        assert re.fullmatch(r"PMC\d+", pmcid)
        for pmid, note in removals.items():
            assert pmid.isdigit()
            assert note.strip()
            assert "\n" not in note


def test_build_gold_writes_removals_after_label_conflicts(tmp_path, monkeypatch, caplog, empty_task1_corrections):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    review = ReviewDocument(
        pmcid="PMC5449577",
        tier="cc-by",
        article_type="systematic-review",
        included_studies=[
            StudyReference(study_id="Krupicka 2010", pmids=["18380534", "11"]),
        ],
        excluded_studies=[StudyReference(study_id="Duplicate 2010", pmids=["18380534"])],
    )
    paths = tier_paths("cc-by")
    paths["parsed"].mkdir(parents=True)
    (paths["parsed"] / f"{review.pmcid}.json").write_text(
        review.model_dump_json(), encoding="utf-8"
    )
    with caplog.at_level(logging.INFO):
        counts = build_gold_for_tier("cc-by")
    assert counts["task2"] == 1
    [written] = read_jsonl(paths["gold"] / "task2_search_screen.jsonl", Task2Gold)
    assert written.included_pmids == ["11"]
    assert written.excluded_pmids == []
    assert written.pmid_to_study_id == {"11": ["krupicka 2010"]}
    assert written.all_verified_pmids == ["11"]
    assert written.label_conflicts == []
    assert "18380534" not in written.model_dump_json()
    assert "tier cc-by: Task 2 gold PMID removal applied: PMC5449577 pmid=18380534" in caplog.text
    assert "PMC12599494 -- review not in this tier's kept corpus" in caplog.text
