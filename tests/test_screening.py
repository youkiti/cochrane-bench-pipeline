from cochrane_bench.schemas import ArticleRecord, ExcludedStudyReason, Task2Gold, Task2LabelConflict
from cochrane_bench.tasks import screening as sc
from cochrane_bench.tasks.build_gold import GOLD_FILES


def test_build_screening_dataset_labels_and_unresolved():
    gold = Task2Gold(
        pmcid="PMC1",
        tier="cc-by",
        cochrane_id="CD001",
        included_pmids=["11", "22"],
        excluded_pmids=["33"],
    )
    records = {
        "11": ArticleRecord(pmid="11", title="Incl one", abstract="a1"),
        "33": ArticleRecord(pmid="33", title="Excl", abstract="a3"),
        # PMID 22 has no fetched record -> unresolved
    }
    ds = sc.build_screening_dataset(gold, records)
    assert ds.pmcid == "PMC1" and ds.cochrane_id == "CD001"
    by_pmid = {r.pmid: r for r in ds.records}
    assert by_pmid["11"].label == "included" and by_pmid["11"].title == "Incl one"
    assert by_pmid["33"].label == "excluded"
    assert "22" not in by_pmid
    assert ds.unresolved_pmids == ["22"]


def test_enrich_tier_dedups_pmids_and_writes(tmp_path, monkeypatch):
    """The orchestrator fetches each unique PMID once (across reviews) and
    writes the screening JSONL; fetch is injected so the test stays offline."""
    golds = [
        Task2Gold(pmcid="PMC1", tier="cc-by", included_pmids=["11"], excluded_pmids=["99"]),
        Task2Gold(pmcid="PMC2", tier="cc-by", included_pmids=["11", "22"]),  # 11 shared
    ]
    from cochrane_bench.corpus.manifest import write_jsonl

    gold_dir = tmp_path
    write_jsonl(gold_dir / GOLD_FILES["task2"], golds)
    monkeypatch.setattr(sc, "tier_paths", lambda tier: {"gold": gold_dir})

    fetched_ids = {}

    def fake_fetch(pmids, **kw):
        fetched_ids["pmids"] = list(pmids)
        return [ArticleRecord(pmid=p, title=f"T{p}", abstract=f"A{p}") for p in pmids]

    from cochrane_bench.config.settings import Settings

    counts = sc.enrich_tier_screening(Settings(), "cc-by", fetch_fn=fake_fetch)
    # 11, 99, 22 -> three unique PMIDs, 11 fetched once despite two reviews.
    assert sorted(fetched_ids["pmids"]) == ["11", "22", "99"]
    assert counts["reviews"] == 2
    # PMC1: 11(incl)+99(excl), PMC2: 11(incl)+22(incl) = 4 records; PMID 11
    # appears in both reviews but is fetched only once.
    assert counts["records"] == 4
    assert counts["unresolved"] == 0
    assert (gold_dir / sc.SCREENING_FILE).exists()


def test_build_screening_dataset_attaches_single_clean_reason():
    gold = Task2Gold(
        pmcid="PMC1",
        tier="cc-by",
        excluded_pmids=["33"],
        excluded_reasons=[
            ExcludedStudyReason(
                ref_id="s1", study_id="Smith 2019", pmids=["33"], reason="Wrong population."
            )
        ],
    )
    records = {"33": ArticleRecord(pmid="33", title="Excl", abstract="a3")}
    ds = sc.build_screening_dataset(gold, records)
    by_pmid = {r.pmid: r for r in ds.records}
    assert by_pmid["33"].exclusion_reason == "Wrong population."
    assert ds.ambiguous_reason_pmids == []


def test_build_screening_dataset_flags_ambiguous_reason():
    gold = Task2Gold(
        pmcid="PMC1",
        tier="cc-by",
        excluded_pmids=["33"],
        excluded_reasons=[
            ExcludedStudyReason(
                ref_id="s1", study_id="Smith 2019", pmids=["33"], reason="Wrong population."
            ),
            ExcludedStudyReason(
                ref_id="s2", study_id="Smith 2019 dup", pmids=["33"], reason="Wrong comparator."
            ),
        ],
    )
    records = {"33": ArticleRecord(pmid="33", title="Excl", abstract="a3")}
    ds = sc.build_screening_dataset(gold, records)
    by_pmid = {r.pmid: r for r in ds.records}
    assert by_pmid["33"].exclusion_reason == ""
    assert ds.ambiguous_reason_pmids == ["33"]


def test_build_screening_dataset_skips_pmid_in_both_labels():
    gold = Task2Gold(
        pmcid="PMC1",
        tier="cc-by",
        included_pmids=["11", "77"],
        excluded_pmids=["77", "33"],
    )
    records = {
        "11": ArticleRecord(pmid="11", title="Incl", abstract="a1"),
        "77": ArticleRecord(pmid="77", title="Both", abstract="a7"),
        "33": ArticleRecord(pmid="33", title="Excl", abstract="a3"),
    }
    ds = sc.build_screening_dataset(gold, records)
    pmids_seen = [r.pmid for r in ds.records]
    assert "77" not in pmids_seen
    assert sorted(pmids_seen) == ["11", "33"]
    assert ds.ambiguous_label_pmids == ["77"]


def test_build_screening_dataset_no_reason_data_not_ambiguous():
    gold = Task2Gold(pmcid="PMC1", tier="cc-by", excluded_pmids=["33"])
    records = {"33": ArticleRecord(pmid="33", title="Excl", abstract="a3")}
    ds = sc.build_screening_dataset(gold, records)
    by_pmid = {r.pmid: r for r in ds.records}
    assert by_pmid["33"].exclusion_reason == ""
    assert ds.ambiguous_reason_pmids == []


def test_build_screening_dataset_emits_resolved_label_conflict():
    """A PMID that `resolve_task2_label_conflicts` already resolved (owner
    decision 2026-09-22) gets ONE ScreeningRecord under its resolved_label,
    annotated with label_conflict_kind/conflicting_study_ids -- it is never
    skipped or listed in ambiguous_label_pmids."""
    gold = Task2Gold(
        pmcid="PMC1",
        tier="cc-by",
        included_pmids=["11"],
        excluded_pmids=["33"],
        label_conflicts=[
            Task2LabelConflict(
                pmid="11",
                resolved_label="included",
                kind="duplicate_reference",
                included_study_ids=["studya"],
                excluded_study_ids=["studyb"],
                excluded_reason="Duplicate",
            ),
        ],
    )
    records = {
        "11": ArticleRecord(pmid="11", title="Incl", abstract="a1"),
        "33": ArticleRecord(pmid="33", title="Excl", abstract="a3"),
    }
    ds = sc.build_screening_dataset(gold, records)
    by_pmid = {r.pmid: r for r in ds.records}
    assert by_pmid["11"].label == "included"
    assert by_pmid["11"].label_conflict_kind == "duplicate_reference"
    assert by_pmid["11"].conflicting_study_ids == ["studyb"]
    assert by_pmid["33"].label_conflict_kind == ""
    assert by_pmid["33"].conflicting_study_ids == []
    assert ds.ambiguous_label_pmids == []


def test_build_screening_dataset_still_skips_unresolved_conflict():
    """A PMID in both label lists with NO corresponding label_conflicts
    entry (gold that resolve_task2_label_conflicts never saw) still falls
    back to the pre-2026-09-22 behaviour: skipped, listed in
    ambiguous_label_pmids."""
    gold = Task2Gold(
        pmcid="PMC1",
        tier="cc-by",
        included_pmids=["11", "77"],
        excluded_pmids=["77", "33"],
    )
    records = {
        "11": ArticleRecord(pmid="11", title="Incl", abstract="a1"),
        "77": ArticleRecord(pmid="77", title="Both", abstract="a7"),
        "33": ArticleRecord(pmid="33", title="Excl", abstract="a3"),
    }
    ds = sc.build_screening_dataset(gold, records)
    pmids_seen = [r.pmid for r in ds.records]
    assert "77" not in pmids_seen
    assert sorted(pmids_seen) == ["11", "33"]
    assert ds.ambiguous_label_pmids == ["77"]
