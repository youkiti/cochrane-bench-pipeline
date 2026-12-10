"""Offline lifecycle checks for frozen full-text inputs and per-record responses."""

import hashlib
import json

import pytest

from cochrane_bench.baseline import fulltext_batch as batch
from cochrane_bench.baseline.review_batch import Task2ReviewDecision
from cochrane_bench.baseline.ingest import Abstention
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.paths import baseline_dir, predictions_path, tier_paths
from cochrane_bench.schemas import ScreeningDataset, ScreeningFulltextManifestRow, ScreeningRecord
from cochrane_bench.tasks.screening_fulltext import SCREENING_OA_GOLD_FILE, SCREENING_MANIFEST_FILE


def seed(tmp_path, n=4):
    paths = tier_paths("cc-by", tmp_path)
    row = ScreeningDataset(pmcid="PMC100", tier="cc-by", records=[
        ScreeningRecord(pmid=str(i), title=f"Candidate {i}", abstract=f"Abstract {i}",
                        label="included" if i % 2 else "excluded", exclusion_reason="GOLD_SECRET_REASON")
        for i in range(1, n + 1)
    ])
    write_jsonl(paths["gold"] / SCREENING_OA_GOLD_FILE, [row])
    paths["raw"].mkdir(parents=True)
    (paths["raw"] / "PMC100.xml").write_text(
        '<article><body><sec><title>Objectives</title><p>Find helpful treatments.</p></sec>'
        '<sec><title>Criteria for considering studies for this review</title><sec><title>Types of studies</title>'
        '<p>Randomized trials.</p></sec></sec></body></article>', encoding="utf-8",
    )
    manifests = []
    for record in row.records:
        pmcid = f"PMC{record.pmid}"
        xml = '<article><body><sec><title>Results</title><p>Candidate evidence.</p></sec></body></article>'
        path = paths["screening_fulltext"] / pmcid / f"{pmcid}.1.xml"
        path.parent.mkdir(parents=True)
        path.write_text(xml, encoding="utf-8")
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        manifests.append(ScreeningFulltextManifestRow(
            pmcid=row.pmcid, pmid=record.pmid, report_pmcid=pmcid, xml_md5=md5, license="CC BY",
            xml_url=f"s3://pmc-oa-opendata/{pmcid}.1/{pmcid}.1.xml?md5={md5}", label=record.label,
        ))
    write_jsonl(paths["gold"].parent / SCREENING_MANIFEST_FILE, manifests)
    return paths, row, baseline_dir("cc-by", "fake", "task2_fulltext_oa", tmp_path)


def respond(base, pmid, label="included", reason="Reason"):
    path = base / "responses" / f"PMC100__{pmid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"decisions": [{"pmid": pmid, "label": label, "reason": reason}]}),
                    encoding="utf-8")
    return path


def test_frozen_safe_resumable_and_limit(tmp_path, monkeypatch):
    paths, row, base = seed(tmp_path)
    monkeypatch.setattr(batch, "DEFAULT_MAX_CHARS_FULLTEXT", 15)
    assert batch.emit_task2_fulltext_prompts("cc-by", "fake", limit=0, root=tmp_path)["inputs_written"] == 0
    first = batch.emit_task2_fulltext_prompts("cc-by", "fake", root=tmp_path)
    assert first["prompts_emitted"] == 4
    input_path = base / "inputs" / "PMC100.json"
    serialized = input_path.read_text(encoding="utf-8")
    frozen = batch.Task2FulltextInput.model_validate_json(serialized)
    assert all(r.truncated for r in frozen.records)
    assert [r.pmid for r in frozen.records] != [r.pmid for r in row.records]
    assert "label" not in serialized and "exclusion_reason" not in serialized
    assert "GOLD_SECRET_REASON" not in serialized
    for prompt in (base / "prompts").iterdir():
        text = prompt.read_text(encoding="utf-8")
        assert "GOLD_SECRET_REASON" not in text and "exclusion_reason" not in text
        assert "Candidate full text was truncated" in text
        assert "Find helpful treatments." in text
    stamps = {p: p.stat().st_mtime_ns for p in base.rglob("*") if p.is_file()}
    assert batch.emit_task2_fulltext_prompts("cc-by", "fake", root=tmp_path)["prompts_emitted"] == 0
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in stamps.items())
    prompt = base / "prompts" / "PMC100__1.txt"
    prompt.unlink()
    assert batch.emit_task2_fulltext_prompts("cc-by", "fake", root=tmp_path)["prompts_emitted"] == 1
    assert input_path.read_text(encoding="utf-8") == serialized


def test_ingest_complete_only_abstentions_reasons_and_idempotency(tmp_path):
    _, row, base = seed(tmp_path, 2)
    batch.emit_task2_fulltext_prompts("cc-by", "fake", root=tmp_path)
    respond(base, "1")
    assert batch.ingest_task2_fulltext_responses("cc-by", "fake", root=tmp_path)["partial"] == 1
    pred = predictions_path("cc-by", "fake", "task2_fulltext_oa", tmp_path)
    assert not pred.exists()
    response = respond(base, "2", "excluded", "Not eligible")
    response.write_text("bad JSON", encoding="utf-8")
    assert batch.ingest_task2_fulltext_responses("cc-by", "fake", root=tmp_path)["abstentions"] == 1
    assert read_jsonl(base / "abstentions.jsonl", Abstention)[0].task == "task2_fulltext_oa"
    respond(base, "2", "excluded", "Not eligible")
    assert batch.ingest_task2_fulltext_responses("cc-by", "fake", root=tmp_path)["written"] == 1
    result = read_jsonl(pred, ScreeningDataset)[0]
    assert [r.pmid for r in result.records] == [r.pmid for r in row.records]
    assert result.records[0].abstract == row.records[0].abstract
    assert result.records[0].exclusion_reason == ""
    assert result.records[1].exclusion_reason == "Not eligible"
    stamps = (pred.stat().st_mtime_ns, (base / "decisions.jsonl").stat().st_mtime_ns)
    assert batch.ingest_task2_fulltext_responses("cc-by", "fake", root=tmp_path)["skipped_existing"] == 1
    assert stamps == (pred.stat().st_mtime_ns, (base / "decisions.jsonl").stat().st_mtime_ns)
    respond(base, "1", reason="New included reason")
    counts = batch.ingest_task2_fulltext_responses("cc-by", "fake", root=tmp_path)
    assert counts["written"] == 0 and counts["decisions_written"] == 1
    assert pred.stat().st_mtime_ns == stamps[0]
    assert read_jsonl(base / "decisions.jsonl", Task2ReviewDecision)[0].reason == "New included reason"


def test_drift_rejected_on_emit_and_ingest(tmp_path):
    paths, row, _ = seed(tmp_path)
    batch.emit_task2_fulltext_prompts("cc-by", "fake", root=tmp_path)
    write_jsonl(paths["gold"] / SCREENING_OA_GOLD_FILE, [row.model_copy(update={"records": row.records[:1]})])
    for function in (batch.emit_task2_fulltext_prompts, batch.ingest_task2_fulltext_responses):
        with pytest.raises(ValueError, match="PMC100"):
            function("cc-by", "fake", root=tmp_path)


def test_missing_review_source(tmp_path):
    paths, _, _ = seed(tmp_path)
    (paths["raw"] / "PMC100.xml").unlink()
    assert batch.emit_task2_fulltext_prompts("cc-by", "fake", root=tmp_path)["missing_source"] == 1
    (paths["raw"] / "PMC100.xml").write_text("broken XML", encoding="utf-8")
    assert batch.emit_task2_fulltext_prompts("cc-by", "fake", root=tmp_path)["missing_source"] == 1


def test_missing_manifest_entry_names_record_and_rebuild_command(tmp_path):
    paths, _, base = seed(tmp_path, 1)
    write_jsonl(paths["gold"].parent / SCREENING_MANIFEST_FILE, [])
    with pytest.raises(ValueError, match="pmcid=PMC100, pmid=1; re-run build-screening-fulltext-gold"):
        batch.emit_task2_fulltext_prompts("cc-by", "fake", root=tmp_path)
    assert not (base / "inputs" / "PMC100.json").exists()
