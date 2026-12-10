"""Offline report lookup, XML fetching, population building and CLI failures."""

import json

from typer.testing import CliRunner

from cochrane_bench.cli.main import app
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    NumericReportCacheRow, ScreeningDataset, ScreeningRecord, ScreeningFulltextManifestRow,
)
from cochrane_bench.tasks import screening_fulltext as ft
from cochrane_bench.tasks.numeric_fulltexts import report_file_path
from tests.test_numeric_reports import Response, Session, listing, metadata, report, settings


def seed(monkeypatch, tmp_path, n=6):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    paths = tier_paths("cc-by")
    row = ScreeningDataset(pmcid="PMC100", tier="cc-by", records=[
        ScreeningRecord(pmid=str(i), label="included" if i % 2 else "excluded") for i in range(1, n + 1)
    ], unresolved_pmids=["1", "9"], ambiguous_label_pmids=["2", "9"], ambiguous_reason_pmids=["1", "9"])
    write_jsonl(paths["gold"] / "task2_screening.jsonl", [row])
    return paths, row


def test_link_and_xml_only_fetch_resume(monkeypatch, tmp_path):
    paths, _ = seed(monkeypatch, tmp_path, 2)
    monkeypatch.setattr("cochrane_bench.tasks.numeric_report_links.time.sleep", lambda _: None)
    sess = Session([Response(payload={"linksets": [
        {"ids": ["1"], "linksetdbs": [{"linkname": "pubmed_pmc", "links": ["10"]}]}, {"ids": ["2"]},
    ]}), listing("PMC10"), metadata()])
    assert ft.link_screening_fulltexts("cc-by", settings(), sess).fetched == 2
    assert ft.link_screening_fulltexts("cc-by", settings(), Session([])).cached == 2
    cache = read_jsonl(paths["screening_fulltext_link_cache"], NumericReportCacheRow)
    cache.append(cache[0])
    write_jsonl(paths["screening_fulltext_link_cache"], cache)
    download = Session([Response(content=b"content")])
    assert ft.fetch_screening_fulltexts("cc-by", settings(), download).fetched == 1
    assert len(download.calls) == 1 and ".xml" in download.calls[0][0]
    assert ft.fetch_screening_fulltexts("cc-by", settings(), Session([])).cached == 1
    path = report_file_path(paths["screening_fulltext"], report(), "xml")
    assert path.read_bytes() == b"content"
    assert not paths["included_fulltext"].exists()


def test_build_categories_filtering_and_determinism(monkeypatch, tmp_path):
    paths, source = seed(monkeypatch, tmp_path)
    low = report("1", "PMC9")
    high = report("1", "PMC10")
    rows = [NumericReportCacheRow(pmid="1", reports=[high, low]),
            NumericReportCacheRow(pmid="2", reports=[]),
            NumericReportCacheRow(pmid="3", reports=[report("3", oa=False)]),
            NumericReportCacheRow(pmid="4", reports=[report("4", "PMC40")]),
            NumericReportCacheRow(pmid="5", reports=[report("5", "PMC50")])]
    write_jsonl(paths["screening_fulltext_link_cache"], rows)
    for r, content in ((low, b"content"), (report("5", "PMC50"), b"bad")):
        path = report_file_path(paths["screening_fulltext"], r, "xml")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    empty = source.model_copy(update={"pmcid": "PMC200", "records": [source.records[1]]})
    write_jsonl(paths["gold"] / "task2_screening.jsonl", [empty, source])
    result = ft.build_screening_fulltext_gold("cc-by", min_records_per_review=1)
    assert result["records_total"] == 7 and result["records_kept"] == 1
    assert result["multiple_oa_report_pmids"] == 1
    assert result["not_in_pmc_pmids"] == result["no_usable_oa_xml_pmids"] == result["absent_link_cache_pmids"] == 1
    assert result["missing_or_mismatched_xml_pmids"] == 2
    assert result["zero_kept_reviews"] == ["PMC200"]
    gold = read_jsonl(paths["gold"] / ft.SCREENING_OA_GOLD_FILE, ScreeningDataset)
    assert [r.pmid for r in gold[0].records] == ["1"]
    assert gold[0].unresolved_pmids == gold[0].ambiguous_reason_pmids == ["1"]
    assert gold[0].ambiguous_label_pmids == []
    manifest = paths["gold"].parent / ft.SCREENING_MANIFEST_FILE
    assert read_jsonl(manifest, ScreeningFulltextManifestRow)[0].report_pmcid == "PMC9"
    before = manifest.read_bytes()
    assert ft.build_screening_fulltext_gold("cc-by", min_records_per_review=1) == result
    assert manifest.read_bytes() == before


def test_cli_surfaces_build_and_network_failures(monkeypatch, tmp_path):
    seed(monkeypatch, tmp_path, 1)
    monkeypatch.setattr("cochrane_bench.cli.main._require_settings", lambda **_: settings())
    assert CliRunner().invoke(app, ["build-screening-fulltext-gold", "--tier", "cc-by", "--min-records", "1"]).exit_code == 1
    from cochrane_bench.schemas import NumericStageCounts

    for command, name in (("link-screening-fulltexts", "link_screening_fulltexts"),
                          ("fetch-screening-fulltexts", "fetch_screening_fulltexts")):
        monkeypatch.setattr(ft, name, lambda *a, **k: NumericStageCounts(expected=1, failed=1))
        assert CliRunner().invoke(app, [command, "--tier", "cc-by"]).exit_code == 1


def test_cli_build_success_and_scoreable_gold(monkeypatch, tmp_path):
    from cochrane_bench.eval.scoring import score_file
    from cochrane_bench.schemas import Task2Gold

    paths, source = seed(monkeypatch, tmp_path, 1)
    r = report()
    write_jsonl(paths["screening_fulltext_link_cache"], [NumericReportCacheRow(pmid="1", reports=[r])])
    path = report_file_path(paths["screening_fulltext"], r, "xml")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"content")
    write_jsonl(paths["gold"] / "task2_search_screen.jsonl", [Task2Gold(
        pmcid=source.pmcid, tier="cc-by", pmid_to_study_id={"1": ["trial"]},
    )])
    monkeypatch.setattr("cochrane_bench.cli.main._require_settings", lambda **_: settings())
    result = CliRunner().invoke(app, ["build-screening-fulltext-gold", "--tier", "cc-by", "--min-records", "1"])
    assert result.exit_code == 0, result.output
    gold = paths["gold"] / ft.SCREENING_OA_GOLD_FILE
    assert score_file("task2_fulltext", gold, gold)["aggregate"]["study_level_n_found"] == 1


def test_failed_lookup_remains_uncached(monkeypatch, tmp_path):
    paths, _ = seed(monkeypatch, tmp_path, 1)
    from tests.test_numeric_reports import RequestFailsFor

    monkeypatch.setattr("cochrane_bench.tasks.numeric_report_links.time.sleep", lambda _: None)
    result = ft.link_screening_fulltexts("cc-by", settings(), RequestFailsFor({"1"}))
    assert result.failed == 1
    assert read_jsonl(paths["screening_fulltext_link_cache"], NumericReportCacheRow) == []
    assert ft.build_screening_fulltext_gold("cc-by", min_records_per_review=1)["absent_link_cache_pmids"] == 1


def test_build_min_records_per_review(monkeypatch, tmp_path):
    paths, source = seed(monkeypatch, tmp_path)
    kept = source.model_copy(update={"records": source.records[:3]})
    dropped = source.model_copy(update={"pmcid": "PMC200", "records": source.records[3:5]})
    zero = source.model_copy(update={"pmcid": "PMC300", "records": source.records[5:]})
    write_jsonl(paths["gold"] / "task2_screening.jsonl", [zero, dropped, kept])
    cache = []
    for record in source.records[:5]:
        r = report(record.pmid, f"PMC{record.pmid}")
        cache.append(NumericReportCacheRow(pmid=record.pmid, reports=[r]))
        path = report_file_path(paths["screening_fulltext"], r, "xml")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"content")
    cache.append(NumericReportCacheRow(pmid="6", reports=[]))
    write_jsonl(paths["screening_fulltext_link_cache"], cache)

    result = ft.build_screening_fulltext_gold("cc-by", min_records_per_review=3)

    gold = read_jsonl(paths["gold"] / ft.SCREENING_OA_GOLD_FILE, ScreeningDataset)
    manifest = read_jsonl(paths["gold"].parent / ft.SCREENING_MANIFEST_FILE, ScreeningFulltextManifestRow)
    assert [row.pmcid for row in gold] == ["PMC100"]
    assert [record.pmid for record in gold[0].records] == ["1", "2", "3"]
    assert [(row.pmcid, row.pmid) for row in manifest] == [("PMC100", "1"), ("PMC100", "2"), ("PMC100", "3")]
    assert result["min_records_per_review"] == 3
    assert result["below_min_records_reviews"] == {"PMC200": 2}
    assert result["zero_kept_reviews"] == ["PMC300"]
    assert result["per_review_kept"] == {"PMC100": 3, "PMC200": 2, "PMC300": 0}
    assert result["reviews_written"] == len(gold) == 1
    assert result["records_kept"] == sum(len(row.records) for row in gold) == 3
    assert result["kept_by_label"] == {
        label: sum(record.label == label for row in gold for record in row.records)
        for label in ("included", "excluded")
    }
    assert result["records_with_oa_xml"] == 5
    assert result["with_oa_xml_by_label"] == {"included": 3, "excluded": 2}
    assert result["records_total"] == 6
    assert result["not_in_pmc_pmids"] == 1


def test_cli_build_default_min_records_is_ten(monkeypatch, tmp_path):
    paths, source = seed(monkeypatch, tmp_path, 9)
    cache = []
    for record in source.records:
        r = report(record.pmid, f"PMC{record.pmid}")
        cache.append(NumericReportCacheRow(pmid=record.pmid, reports=[r]))
        path = report_file_path(paths["screening_fulltext"], r, "xml")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"content")
    write_jsonl(paths["screening_fulltext_link_cache"], cache)
    monkeypatch.setattr("cochrane_bench.cli.main._require_settings", lambda **_: settings())

    result = CliRunner().invoke(app, ["build-screening-fulltext-gold", "--tier", "cc-by"])

    assert result.exit_code == 0, result.output
    summary = json.loads((paths["reports"] / "screening_fulltext_summary.json").read_text(encoding="utf-8"))
    assert summary["min_records_per_review"] == 10
    assert summary["below_min_records_reviews"] == {"PMC100": 9}
    assert summary["records_with_oa_xml"] == 9
    assert summary["records_kept"] == summary["reviews_written"] == 0
    assert summary["kept_by_label"] == {"included": 0, "excluded": 0}
    assert read_jsonl(paths["gold"] / ft.SCREENING_OA_GOLD_FILE, ScreeningDataset) == []
    assert read_jsonl(paths["gold"].parent / ft.SCREENING_MANIFEST_FILE, ScreeningFulltextManifestRow) == []
