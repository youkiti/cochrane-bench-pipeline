"""Offline release provenance fixtures and integrity/separation checks."""

import hashlib
import json
from pathlib import Path

import pytest

from cochrane_bench.paths import tier_paths
from cochrane_bench.hashing import record_sha256
from cochrane_bench.release import export as export_mod
from cochrane_bench.release import provenance
from cochrane_bench.tasks.build_gold import GOLD_FILES


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))


def _load_rows(path):
    return [json.loads(line) for line in path.read_bytes().split(b"\n") if line.strip()]


def seed_provenance(root, tier, pmcids):
    """Shared minimal inputs, including append-only history and excluded text."""
    paths = tier_paths(tier, root)
    task1_path = paths["gold"] / GOLD_FILES["task1"]
    hashes = {row["pmcid"]: record_sha256(row) for row in _load_rows(task1_path)} if task1_path.exists() else {}
    paths["raw"].mkdir(parents=True, exist_ok=True)
    paths["gold_review"].mkdir(parents=True, exist_ok=True)
    result_sets = paths["parsed"].parent / "pubmed_search_recall" / "result_sets"
    final = []
    adjudications = []
    judgments = []
    for index, pmcid in enumerate(pmcids):
        (paths["raw"] / f"{pmcid}.xml").write_bytes(b"<article/>")
        supplementary = paths["pmc_supplementary"] / pmcid
        (supplementary / "nested").mkdir(parents=True, exist_ok=True)
        (supplementary / "nested" / "search.html").write_bytes(b"supplementary")
        (supplementary / ".no_data_package").write_bytes(b"hidden")
        verdict = dict(task="task1", status="ok", reviewer="machine:agreement" if index == 0 else "private owner",
                       reviewed_at="2026-09-28", gold_hash=hashes.get(pmcid, "stale"), note="PRIVATE")
        (paths["gold_review"] / f"{pmcid}.json").write_bytes(json.dumps({"verdicts": [verdict]}).encode())
        judgments.append(dict(pmcid=pmcid, gold_hash=verdict["gold_hash"], verdict="ok", issues=["PRIVATE"], note="PRIVATE"))
        final.append(dict(row_id=f"{pmcid}:digest:1", task_id=f"{pmcid}_task", item=1,
                          field="experimental_mean", label_a="reported", label_b="reported", status="adjudicated",
                          label="reported", gold="2.5", document_value="2.5", note="PRIVATE"))
        adjudications.append(dict(task_id=f"{pmcid}_task", item=1, field="experimental_mean", label="reported",
                                  adjudicated_by="owner instruction 2026-11-09: PRIVATE", decided_at="2026-11-09",
                                  note="PRIVATE", why="PRIVATE", document_value="2.5"))
    for translator in ("rules", "model-opus"):
        ledger = []
        for pmcid in pmcids:
            data = b"123\r\n456\r\n"
            target = result_sets / translator / f"{pmcid}__0__all.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            row = dict(pmcid=pmcid, strategy_index=0, segment="all", translation_sha="query",
                       cutoff_date="2026-09-01", method="esearch", status="ok", count=2,
                       run_at="2026-09-28", file_sha256=hashlib.sha256(data).hexdigest(), steps=["PRIVATE"])
            ledger += [{**row, "status": "error", "file_sha256": "obsolete"}, row]
        _write_rows(result_sets / f"{translator}.jsonl", ledger)
    _write_rows(paths["reports"] / "medline_last_search_date.jsonl", [
        dict(pmcid=pmcid, status="ok", medline_last_search_date="2026-09-01", date_kind="exact",
             source_file=f"pmc_xml/{pmcid}.xml", needs_review=False, quote="PRIVATE", notes="PRIVATE") for pmcid in pmcids
    ])
    _write_rows(paths["reports"] / "register_only_search.jsonl", [
        dict(pmcid=pmcid, status="ok", register_only=False, quote="PRIVATE") for pmcid in pmcids
    ])
    _write_rows(paths["gold"].parent / "machine_review" / "task1" / "opus" / "judgments.jsonl", judgments)
    numeric = paths["parsed"].parent / "numeric_reference_check"
    _write_rows(numeric / "final.jsonl", final)
    _write_rows(numeric / "adjudications.jsonl", adjudications)
    for license_class in ("cc-by", "cc-by-nc", "cc-by-nc-nd"):
        directory = root / "corrections" / license_class
        directory.mkdir(parents=True, exist_ok=True)
        for filename in provenance.CORRECTION_FILES:
            (directory / filename).write_bytes(json.dumps(dict(license_dir=license_class, entries=[])).encode())
    return root / "corrections"


@pytest.fixture
def source(tmp_path, monkeypatch):
    from tests.test_release_export import _seed_tier

    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    monkeypatch.setattr(provenance, "corrections_root", lambda: tmp_path / "corrections")
    return tmp_path


def _export(root, nd_only=False, out="out"):
    return Path(export_mod.export_release(
        "cc-by-nc", root / out, root=root, nd_only=nd_only, corrections_root=root / "corrections",
    )["bundle_dir"])


def _walk_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


@pytest.mark.parametrize("nd_only", [False, True])
def test_bundle_provenance_and_unchanged_gold(source, monkeypatch, nd_only):
    bundle = _export(source, nd_only)
    selected = "PMC1000002" if nd_only else "PMC1000001"
    excluded = "PMC1000001" if nd_only else "PMC1000002"
    license_class = "cc-by-nc-nd" if nd_only else "cc-by-nc"
    checksums = json.loads((bundle / "CHECKSUMS.json").read_bytes())
    assert checksums["_canary"] == provenance.CANARY
    assert (bundle / "README.md").read_text().count(provenance.CANARY) == 1
    assert {path.name for path in (bundle / "corrections").iterdir()} == {license_class}
    for filename in provenance.CORRECTION_FILES:
        assert (bundle / "corrections" / license_class / filename).read_bytes() == (
            source / "corrections" / license_class / filename).read_bytes()
    for path in (bundle / "provenance").rglob("*"):
        if not path.is_file():
            continue
        assert path.relative_to(bundle).as_posix() in checksums["files"]
        assert provenance.CANARY.encode() not in path.read_bytes()
        assert excluded.encode() not in path.read_bytes()
        if path.suffix == ".jsonl":
            assert not ({"quote", "note", "issues", "gold", "document_value", "steps"} & set(_walk_keys(_load_rows(path))))
    inputs = _load_rows(bundle / "provenance/input_manifest.jsonl")
    assert len(inputs) == 2
    assert {row["pmcid"] for row in inputs} == {selected}
    assert all(row["fetched_at"].endswith("+00:00") and row["fetched_at_source"] == "file_mtime" for row in inputs)
    for row in inputs:
        path = tier_paths("cc-by-nc", source)["raw"].parent / row["file"]
        assert row["size"] == path.stat().st_size
        assert row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert row["md5"] == hashlib.md5(path.read_bytes()).hexdigest()
    result_sets = _load_rows(bundle / "provenance/pubmed_result_sets.jsonl")
    assert len(result_sets) == 2
    assert all(row["status"] == "ok" and row["query_sha256"] == "query" for row in result_sets)
    assert all((bundle / row["file"]).read_bytes() == b"123\r\n456\r\n" for row in result_sets)
    verdict = _load_rows(bundle / "provenance/task1_machine_review.jsonl")[0]
    assert verdict["verdict_reviewer"] == ("owner" if nd_only else "machine:agreement")
    assert verdict["verdict_is_current"] is True
    assert verdict["readers"] == [dict(run="task1", reader="opus", reader_model=provenance.READER_MODELS["opus"], verdict="ok")]
    assert _load_rows(bundle / "provenance/numeric_adjudications.jsonl")[0]["adjudicated_by"] == "owner_instruction"
    assert _load_rows(bundle / "provenance/medline_last_search_date.jsonl")[0]["medline_last_incorporated_search_date"] is None
    verified = export_mod.verify_release(bundle, "cc-by-nc", root=source)
    assert all(value == [] for value in verified["tasks"]["provenance"].values())
    assert all(row["status"] == "matched" for row in verified["files"].values())

    monkeypatch.setattr(export_mod, "prepare_provenance", lambda *args: {})
    baseline = _export(source, nd_only, "baseline")
    baseline_checksums = json.loads((baseline / "CHECKSUMS.json").read_bytes())
    for key in ("records", "withheld_nd", "withheld_nd_rows"):
        assert checksums[key] == baseline_checksums[key]
    for relative in checksums["files"]:
        if relative.startswith(("gold/", "search_screen_benchmark/")) or relative in (
            "corpus_manifest.jsonl", "pmid_resolution.jsonl", "EXCLUDED_ND.jsonl", "REVIEW_HASHES.jsonl",
        ):
            assert (bundle / relative).read_bytes() == (baseline / relative).read_bytes()


@pytest.mark.parametrize("corruption", ["sha", "digits", "missing"])
def test_invalid_result_set_raises_before_output(source, corruption):
    directory = tier_paths("cc-by-nc", source)["parsed"].parent / "pubmed_search_recall/result_sets"
    path = directory / "rules/PMC1000001__0__all.txt"
    if corruption == "missing":
        path.unlink()
    else:
        path.write_bytes(b"12\nnot-a-pmid\n")
        if corruption == "digits":
            ledger = _load_rows(directory / "rules.jsonl")
            ledger[1]["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            _write_rows(directory / "rules.jsonl", ledger)
    with pytest.raises(ValueError, match="PMC1000001"):
        _export(source)
    assert not (source / "out").exists()


@pytest.mark.parametrize("value,expected", [
    ("owner instruction detail", "owner_instruction"), ("機械的に採用（詳細）", "owner_instruction"),
    ("owner (card)", "owner"), ("本人（詳細）", "owner"),
    ("fable-medium (pass 3)", "model:claude-fable-5-2 (medium effort)"),
])
def test_adjudicator_categories(source, value, expected):
    path = tier_paths("cc-by-nc", source)["parsed"].parent / "numeric_reference_check/adjudications.jsonl"
    rows = _load_rows(path)
    rows[0]["adjudicated_by"] = value
    _write_rows(path, rows)
    assert _load_rows(_export(source) / "provenance/numeric_adjudications.jsonl")[0]["adjudicated_by"] == expected


def test_unknown_adjudicator_raises(source):
    path = tier_paths("cc-by-nc", source)["parsed"].parent / "numeric_reference_check/adjudications.jsonl"
    rows = _load_rows(path)
    rows[0]["adjudicated_by"] = "unrecognized"
    _write_rows(path, rows)
    with pytest.raises(ValueError, match="unknown adjudicated_by"):
        _export(source)
    assert not (source / "out").exists()


@pytest.mark.parametrize("mismatch", ["class", "entry"])
def test_corrections_license_mismatch(source, mismatch):
    path = source / "corrections/cc-by-nc/task1_corrections.json"
    data = dict(license_dir="cc-by" if mismatch == "class" else "cc-by-nc",
                entries=[] if mismatch == "class" else [{"pmcid": "PMC1000002", "tier": "cc-by-nc"}])
    path.write_bytes(json.dumps(data).encode())
    with pytest.raises(ValueError, match="license"):
        _export(source)
    assert not (source / "out").exists()


@pytest.mark.parametrize("missing", [
    "xml", "ledger", "result_sets", "medline", "register", "gold_review", "final", "adjudications", "corrections",
])
def test_required_input_missing_before_output(source, missing):
    paths = tier_paths("cc-by-nc", source)
    numeric = paths["parsed"].parent / "numeric_reference_check"
    targets = {
        "xml": paths["raw"] / "PMC1000001.xml",
        "ledger": paths["parsed"].parent / "pubmed_search_recall/result_sets/rules.jsonl",
        "result_sets": paths["parsed"].parent / "pubmed_search_recall/result_sets",
        "medline": paths["reports"] / "medline_last_search_date.jsonl",
        "register": paths["reports"] / "register_only_search.jsonl",
        "gold_review": paths["gold_review"], "final": numeric / "final.jsonl",
        "adjudications": numeric / "adjudications.jsonl",
        "corrections": source / "corrections/cc-by-nc/register_only_overrides.json",
    }
    path = targets[missing]
    path.rename(path.with_name(path.name + ".absent"))
    with pytest.raises(FileNotFoundError) as error:
        _export(source)
    assert "cc-by-nc" in str(error.value) and str(path) in str(error.value)
    assert not (source / "out").exists()


@pytest.mark.parametrize("nd_only", [False, True])
@pytest.mark.parametrize("location", ["pmcid", "row_id", "txt", "corrections"])
def test_verify_detects_cross_license_provenance(source, monkeypatch, nd_only, location):
    from typer.testing import CliRunner
    from cochrane_bench.cli.main import app, console

    bundle = _export(source, nd_only)
    injected = "PMC1000001" if nd_only else "PMC1000002"
    if location == "corrections":
        (bundle / "corrections" / ("cc-by-nc" if nd_only else "cc-by-nc-nd")).mkdir()
    elif location == "txt":
        relative = f"provenance/pubmed_result_sets/{injected}__0__all__rules.txt"
        (bundle / relative).write_bytes(b"123\n")
        _update_file_hash(bundle, relative)
    else:
        relative = "provenance/register_only_search.jsonl" if location == "pmcid" else "provenance/numeric_reference_check.jsonl"
        path = bundle / relative
        rows = _load_rows(path)
        rows.append({location: injected if location == "pmcid" else f"{injected}:digest:1"})
        _write_rows(path, rows)
        checksums = json.loads((bundle / "CHECKSUMS.json").read_bytes())
        checksums["files"][relative] = export_mod.file_sha256(path)
        (bundle / "CHECKSUMS.json").write_bytes(json.dumps(checksums).encode())
    result = export_mod.verify_release(bundle, "cc-by-nc", root=source)
    part = result["tasks"]["provenance"]
    if location == "corrections":
        assert part["mismatched"]
    else:
        assert part["non_nd" if nd_only else "nd_present"] == [injected]
    assert all(row["status"] == "matched" for row in result["files"].values())
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(source))
    monkeypatch.setattr(console, "width", 240)
    cli = CliRunner().invoke(app, ["verify-release", "--tier", "cc-by-nc", "--bundle", str(bundle)])
    assert cli.exit_code == 1, cli.output
    assert "provenance" in cli.output
    if location != "corrections":
        assert injected in cli.output


def test_non_ok_last_run_has_no_file_and_filters_other_reviews(source):
    paths = tier_paths("cc-by-nc", source)
    directory = paths["parsed"].parent / "pubmed_search_recall/result_sets"
    ledger = _load_rows(directory / "rules.jsonl")
    ledger += [{**ledger[1], "status": "error", "file_sha256": None}]
    ledger += [{**ledger[1], "pmcid": "PMC9999999", "file_sha256": "unavailable"}]
    _write_rows(directory / "rules.jsonl", ledger)
    report = paths["reports"] / "register_only_search.jsonl"
    _write_rows(report, _load_rows(report) + [dict(pmcid="PMC9999999", quote="PRIVATE")])
    bundle = _export(source)
    rows = _load_rows(bundle / "provenance/pubmed_result_sets.jsonl")
    row = next(row for row in rows if row["translator"] == "rules")
    assert row["status"] == "error" and row["file"] is None
    assert len(rows) == 2
    assert not (bundle / "provenance/pubmed_result_sets/PMC1000001__0__all__rules.txt").exists()
    assert len(_load_rows(bundle / "provenance/register_only_search.jsonl")) == 1


@pytest.mark.parametrize("missing_verdict", ["file", "task"])
def test_optional_inputs_and_missing_verdict(source, missing_verdict):
    paths = tier_paths("cc-by-nc", source)
    path = paths["gold_review"] / "PMC1000001.json"
    if missing_verdict == "file":
        path.unlink()
    else:
        path.write_bytes(b'{"verdicts": []}')
    directory = paths["pmc_supplementary"] / "PMC1000001"
    directory.rename(directory.with_name("absent"))
    machine = paths["gold"].parent / "machine_review"
    machine.rename(machine.with_name("absent_machine_review"))
    bundle = _export(source)
    assert len(_load_rows(bundle / "provenance/input_manifest.jsonl")) == 1
    verdict = _load_rows(bundle / "provenance/task1_machine_review.jsonl")[0]
    assert verdict == dict(pmcid="PMC1000001", verdict_status=None, verdict_reviewer=None,
                           verdict_reviewed_at=None, verdict_gold_hash=None, verdict_is_current=None,
                           verdict_carried_forward_from_gold_hash=None, verdict_carried_forward_at=None, readers=[])


def test_machine_reader_hash_filter_and_closed_table(source):
    paths = tier_paths("cc-by-nc", source)
    machine = paths["gold"].parent / "machine_review"
    source_path = machine / "task1/opus/judgments.jsonl"
    judgments = _load_rows(source_path)
    _write_rows(machine / "task1_run2/astra-high/judgments.jsonl", judgments)
    _write_rows(machine / "task2/unknown/judgments.jsonl", judgments)
    _write_rows(machine / "task1/unknown/judgments.jsonl", [{**judgments[0], "gold_hash": "other"}])
    verdict = _load_rows(_export(source) / "provenance/task1_machine_review.jsonl")[0]
    assert [(row["run"], row["reader"]) for row in verdict["readers"]] == [
        ("task1", "opus"), ("task1_run2", "astra-high"),
    ]
    _write_rows(machine / "task1/unknown/judgments.jsonl", judgments)
    with pytest.raises(ValueError, match="unknown machine reader"):
        _export(source, out="invalid")
    assert not (source / "invalid").exists()


@pytest.mark.parametrize("problem", ["duplicate_final", "unmapped_adjudication", "duplicate_adjudication"])
def test_numeric_join_requires_unique_mapped_keys(source, problem):
    directory = tier_paths("cc-by-nc", source)["parsed"].parent / "numeric_reference_check"
    path = directory / ("final.jsonl" if problem == "duplicate_final" else "adjudications.jsonl")
    rows = _load_rows(path)
    if problem == "unmapped_adjudication":
        rows[0]["item"] = 999
    else:
        rows.append(rows[0])
    _write_rows(path, rows)
    with pytest.raises(ValueError, match="duplicate|unmapped"):
        _export(source)
    assert not (source / "out").exists()


def test_reexport_removes_stale_provenance_and_failed_inputs_preserve_bundle(source):
    bundle = _export(source)
    stale = bundle / "provenance/pubmed_result_sets/PMC9999999__0__all__rules.txt"
    stale.write_bytes(b"123\n")
    (bundle / "corrections/cc-by-nc-nd").mkdir()
    _export(source)
    assert not stale.exists()
    assert not (bundle / "corrections/cc-by-nc-nd").exists()
    before = {path.relative_to(bundle): path.read_bytes() for path in bundle.rglob("*") if path.is_file()}
    path = source / "corrections/cc-by-nc/register_only_overrides.json"
    path.write_bytes(b"{")
    with pytest.raises(ValueError):
        _export(source)
    assert before == {path.relative_to(bundle): path.read_bytes() for path in bundle.rglob("*") if path.is_file()}


def test_file_integrity_covers_all_added_files(source):
    bundle = _export(source)
    paths = [path for directory in ("corrections", "provenance")
             for path in (bundle / directory).rglob("*") if path.is_file()]
    for path in paths:
        path.write_bytes(path.read_bytes() + b"\n")
    result = export_mod.verify_release(bundle, "cc-by-nc", root=source)
    assert all(result["files"][path.relative_to(bundle).as_posix()]["status"] == "mismatched" for path in paths)


@pytest.mark.parametrize("separator", ["\u2028", "\u2029"])
def test_provenance_jsonl_uses_lf_boundaries(source, separator):
    paths = tier_paths("cc-by-nc", source)
    report = paths["reports"] / "medline_last_search_date.jsonl"
    rows = _load_rows(report)
    rows[0]["status"] = f"ok{separator}checked"
    _write_rows(report, rows)
    bundle = _export(source)
    output = bundle / "provenance/medline_last_search_date.jsonl"
    assert _load_rows(output)[0]["status"] == f"ok{separator}checked"
    assert all(value == [] for value in export_mod.verify_release(bundle, "cc-by-nc", root=source)["tasks"]["provenance"].values())


@pytest.mark.parametrize("problem", ["unknown", "wrong_tier", "missing_tier", "wrong_license"])
def test_corrections_entries_require_tier_manifest_and_license(source, problem):
    pmcid = "PMC9999999" if problem == "unknown" else (
        "PMC1000002" if problem == "wrong_license" else "PMC1000001"
    )
    entry = dict(pmcid=pmcid, tier="cc-by" if problem == "wrong_tier" else "cc-by-nc")
    if problem == "missing_tier":
        del entry["tier"]
    path = source / "corrections/cc-by-nc/task1_corrections.json"
    path.write_bytes(json.dumps(dict(license_dir="cc-by-nc", entries=[entry])).encode())
    with pytest.raises(ValueError) as error:
        _export(source)
    assert str(path) in str(error.value) and pmcid in str(error.value)
    assert not (source / "out").exists()


def test_corrections_can_reference_manifest_review_without_gold(source):
    paths = tier_paths("cc-by-nc", source)
    rows = _load_rows(paths["manifest"])
    rows.append({**rows[0], "pmcid": "PMC9999999"})
    _write_rows(paths["manifest"], rows)
    path = source / "corrections/cc-by-nc/task1_corrections.json"
    kept = dict(pmcid="PMC1000001", tier="cc-by-nc", value="synthetic correction")
    data = dict(license_dir="cc-by-nc", entries=[
        kept, dict(pmcid="PMC9999999", tier="cc-by-nc"),
    ], description="synthetic metadata")
    path.write_bytes(json.dumps(data).encode())
    bundle = _export(source)
    output = bundle / "corrections/cc-by-nc/task1_corrections.json"
    assert json.loads(output.read_bytes())["entries"] == [kept]
    assert output.read_bytes() == (json.dumps({**data, "entries": [kept]}, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    unchanged = "corrections/cc-by-nc/register_only_overrides.json"
    assert (bundle / unchanged).read_bytes() == (source / unchanged).read_bytes()


@pytest.mark.parametrize("nd_only", [False, True])
@pytest.mark.parametrize("membership", ["unknown", "same_license", "local_nd", "recorded_nd"])
def test_verify_uses_bundle_exported_set_and_recorded_nd(source, nd_only, membership):
    bundle = _export(source, nd_only)
    injected = "PMC9999999"
    manifest_path = tier_paths("cc-by-nc", source)["manifest"]
    manifest = _load_rows(manifest_path)
    if membership in ("same_license", "local_nd"):
        manifest.append({**manifest[0], "pmcid": injected,
                         "license": "CC BY-NC-ND" if membership == "local_nd" else "CC BY-NC"})
    if membership == "recorded_nd":
        checksums_path = bundle / "CHECKSUMS.json"
        checksums = json.loads(checksums_path.read_bytes())
        checksums["withheld_nd"].append(injected)
        checksums_path.write_bytes(json.dumps(checksums).encode())
    _write_rows(manifest_path, manifest)
    path = bundle / "provenance/register_only_search.jsonl"
    _write_rows(path, _load_rows(path) + [dict(pmcid=injected)])
    bundle_manifest = bundle / "corpus_manifest.jsonl"
    rows = _load_rows(bundle_manifest)
    rows[0]["citation"] = "citation\u2028with separator"
    _write_rows(bundle_manifest, rows)
    result = export_mod.verify_release(bundle, "cc-by-nc", root=source)["tasks"]["provenance"]
    assert result["extra"] == [injected]
    if nd_only:
        assert result["non_nd"] == ([] if membership == "local_nd" else [injected])
    else:
        assert result["nd_present"] == ([injected] if membership in ("local_nd", "recorded_nd") else [])


@pytest.mark.parametrize("nd_only", [False, True])
@pytest.mark.parametrize("missing", ["directory", *provenance.CORRECTION_FILES])
def test_verify_requires_complete_expected_corrections_directory(source, nd_only, missing):
    bundle = _export(source, nd_only)
    license_class = "cc-by-nc-nd" if nd_only else "cc-by-nc"
    directory = bundle / "corrections" / license_class
    path = directory if missing == "directory" else directory / missing
    path.rename(path.with_name(path.name + ".absent"))
    result = export_mod.verify_release(bundle, "cc-by-nc", root=source)["tasks"]["provenance"]
    assert result["missing"] == [f"corrections/{license_class}"]


def test_verify_cc_by_rejects_cc_by_nc_corrections(tmp_path):
    from tests.test_release_export import _seed_tier

    _seed_tier(tmp_path, "cc-by", "PMC1000001", "PMC1000002", "CC BY")
    bundle = Path(export_mod.export_release(
        "cc-by", tmp_path / "out", root=tmp_path, corrections_root=tmp_path / "corrections",
    )["bundle_dir"])
    (bundle / "corrections/cc-by-nc").mkdir()
    result = export_mod.verify_release(bundle, "cc-by", root=tmp_path)["tasks"]["provenance"]
    assert result["mismatched"] == ["corrections/cc-by-nc"]
    assert result["missing"] == []


@pytest.mark.parametrize("values", [None, ("", ""), ("previous-hash", "2026-09-28")])
def test_machine_review_carry_forward_fields(source, values):
    path = tier_paths("cc-by-nc", source)["gold_review"] / "PMC1000001.json"
    data = json.loads(path.read_bytes())
    if values is not None:
        data["verdicts"][0].update(carried_forward_from_gold_hash=values[0], carried_forward_at=values[1])
    path.write_bytes(json.dumps(data).encode())
    verdict = _load_rows(_export(source) / "provenance/task1_machine_review.jsonl")[0]
    assert verdict["verdict_carried_forward_from_gold_hash"] == (values[0] or None if values else None)
    assert verdict["verdict_carried_forward_at"] == (values[1] or None if values else None)


@pytest.mark.parametrize("field,value", [("status", "agreed"), ("label", "not_reported")])
def test_adjudication_requires_consistent_final_summary(source, field, value):
    path = tier_paths("cc-by-nc", source)["parsed"].parent / "numeric_reference_check/final.jsonl"
    rows = _load_rows(path)
    rows[0][field] = value
    _write_rows(path, rows)
    with pytest.raises(ValueError, match="reference check summary must be rebuilt") as error:
        _export(source)
    assert repr((rows[0]["task_id"], rows[0]["item"], rows[0]["field"])) in str(error.value)
    assert not (source / "out").exists()


@pytest.mark.parametrize("value", [
    "jats_xml", "../pmc_xml/PMC1000001.xml", "/pmc_xml/PMC1000001.xml",
    "C:/pmc_xml/PMC1000001.xml", "pmc_xml\\PMC1000001.xml", "pmc_xml/PMC1000002.xml",
    "pmc_supplementary/PMC1000001/../secret", "pmc_supplementary/PMC1000002/search.html",
    "pmc_supplementary/PMC1000001/C:secret", "pmc_supplementary/PMC1000001//search.html", 123,
])
def test_medline_source_file_rejects_unsafe_paths(source, value):
    path = tier_paths("cc-by-nc", source)["reports"] / "medline_last_search_date.jsonl"
    rows = _load_rows(path)
    rows[0]["source_file"] = value
    _write_rows(path, rows)
    with pytest.raises(ValueError, match="MEDLINE source_file.*PMC1000001"):
        _export(source)
    assert not (source / "out").exists()


@pytest.mark.parametrize("value", [None, "pmc_xml/PMC1000001.xml", "pmc_supplementary/PMC1000001/nested/search.html"])
def test_medline_source_file_preserves_safe_paths(source, value):
    path = tier_paths("cc-by-nc", source)["reports"] / "medline_last_search_date.jsonl"
    rows = _load_rows(path)
    rows[0]["source_file"] = value
    _write_rows(path, rows)
    assert _load_rows(_export(source) / "provenance/medline_last_search_date.jsonl")[0]["source_file"] == value


@pytest.mark.parametrize("nd_only", [False, True])
@pytest.mark.parametrize("name", ["provenance", "corrections"])
def test_reexport_invalid_destination_preserves_previous_gold(source, nd_only, name):
    bundle = _export(source, nd_only)
    before = {path.name: path.read_bytes() for path in (bundle / "gold").iterdir()}
    path = bundle / name
    path.rename(path.with_name(name + ".previous"))
    path.write_bytes(b"keep me")
    gold_path = tier_paths("cc-by-nc", source)["gold"] / GOLD_FILES["task1"]
    rows = _load_rows(gold_path)
    for row in rows:
        row["objectives"] = "Updated objective"
    _write_rows(gold_path, rows)
    with pytest.raises(ValueError, match=f"{name} output must be a real directory"):
        _export(source, nd_only)
    assert {path.name: path.read_bytes() for path in (bundle / "gold").iterdir()} == before
    assert (bundle / name).read_bytes() == b"keep me"

def _null_pmcid_entry(source, license_class):
    path = source / "corrections" / license_class / "unindexed_sources.json"
    path.write_bytes(json.dumps(dict(license_dir=license_class, entries=[
        dict(pmcid=None, tier="cc-by-nc", value=["Example Unindexed Journal"]),
    ])).encode())
    return path


def test_null_pmcid_entry_ships_only_in_nd_bundle(source):
    path = _null_pmcid_entry(source, "cc-by-nc-nd")
    bundle = _export(source, nd_only=True)
    assert (bundle / "corrections/cc-by-nc-nd/unindexed_sources.json").read_bytes() == path.read_bytes()
    public = _export(source, out="public")
    assert not (public / "corrections/cc-by-nc-nd").exists()
    assert b"Example Unindexed Journal" not in b"".join(
        p.read_bytes() for p in public.rglob("*") if p.is_file())


def test_null_pmcid_entry_refused_in_public_bundle(source):
    _null_pmcid_entry(source, "cc-by-nc")
    with pytest.raises(ValueError, match="without pmcid"):
        _export(source)


def _update_file_hash(bundle, relative):
    path = bundle / "CHECKSUMS.json"
    checksums = json.loads(path.read_bytes())
    checksums["files"][relative] = export_mod.file_sha256(bundle / relative)
    path.write_bytes(json.dumps(checksums).encode())


@pytest.mark.parametrize("field,value", [("pmcid", "PMC1000002"), ("tier", "cc-by")])
@pytest.mark.parametrize("pmcid", ["PMC1000001", "PMC9999999", None])
def test_export_rejects_correction_payload_disagreement(source, field, value, pmcid):
    paths = tier_paths("cc-by-nc", source)
    _write_rows(paths["manifest"], _load_rows(paths["manifest"]) + [
        {**_load_rows(paths["manifest"])[0], "pmcid": "PMC9999999"},
    ])
    license_class = "cc-by-nc-nd" if pmcid is None else "cc-by-nc"
    path = source / "corrections" / license_class / "task1_corrections.json"
    path.write_bytes(json.dumps(dict(license_dir=license_class, entries=[
        dict(pmcid=pmcid, tier="cc-by-nc", value={field: value}),
    ])).encode())
    with pytest.raises(ValueError, match="payload mismatch") as error:
        _export(source, nd_only=pmcid is None)
    assert str(path) in str(error.value)
    assert not (source / "out").exists()


@pytest.mark.parametrize("nd_only", [False, True])
@pytest.mark.parametrize("problem", ["null", "nd", "withheld", "extra", "pmcid", "tier", "json", "entries"])
def test_verify_checks_correction_entries_after_rehash(source, nd_only, problem):
    bundle = _export(source, nd_only)
    license_class = "cc-by-nc-nd" if nd_only else "cc-by-nc"
    relative = f"corrections/{license_class}/task1_corrections.json"
    pmcid = "PMC1000002" if nd_only else "PMC1000001"
    if problem == "null":
        pmcid = None
    elif problem == "nd":
        pmcid = "PMC1000001" if nd_only else "PMC1000002"
    elif problem in ("extra", "withheld"):
        pmcid = "PMC9999999"
    entry = dict(pmcid=pmcid, tier="cc-by-nc", value={})
    if problem in ("pmcid", "tier"):
        entry["value"][problem] = "PMC9999999" if problem == "pmcid" else "cc-by"
    data = dict(license_dir=license_class, entries=[entry])
    (bundle / relative).write_bytes(b"{" if problem == "json" else json.dumps(
        {} if problem == "entries" else data).encode())
    _update_file_hash(bundle, relative)
    if problem == "withheld":
        path = bundle / "CHECKSUMS.json"
        checksums = json.loads(path.read_bytes())
        checksums["withheld_nd"].append(pmcid)
        path.write_bytes(json.dumps(checksums).encode())
    result = export_mod.verify_release(bundle, "cc-by-nc", root=source)
    part = result["tasks"]["provenance"]
    assert all(row["status"] == "matched" for row in result["files"].values())
    assert part["mismatched"] == ([relative] if problem in ("json", "entries") else
                                  [pmcid] if problem in ("pmcid", "tier") else [])
    assert part["nd_present"] == ([pmcid] if not nd_only and problem in ("null", "nd", "withheld") else [])
    assert part["non_nd"] == ([pmcid] if nd_only and problem in ("nd", "extra", "withheld") else [])
    assert part["extra"] == ([pmcid] if problem in ("nd", "extra", "withheld") else [])


@pytest.mark.parametrize("nd_only", [False, True])
def test_verify_requires_file_listing_and_rejects_unlisted_files(source, nd_only):
    bundle = _export(source, nd_only)
    license_class = "cc-by-nc-nd" if nd_only else "cc-by-nc"
    present = f"corrections/{license_class}/task1_corrections.json"
    absent = "provenance/register_only_search.jsonl"
    (bundle / absent).rename(bundle / "provenance/register_only_search.absent")
    stray = "provenance/unlisted.txt"
    (bundle / stray).write_bytes(b"synthetic")
    path = bundle / "CHECKSUMS.json"
    checksums = json.loads(path.read_bytes())
    del checksums["files"][present]
    del checksums["files"][absent]
    path.write_bytes(json.dumps(checksums).encode())
    files = export_mod.verify_release(bundle, "cc-by-nc", root=source)["files"]
    assert files[present] == files[absent] == {"status": "not_listed"}
    assert files[stray] == {"status": "unlisted"}
    assert "CHECKSUMS.json" not in files


@pytest.mark.parametrize("nd_only", [False, True])
def test_verify_checks_both_provenance_identifiers(source, nd_only):
    bundle = _export(source, nd_only)
    injected = "PMC1000001" if nd_only else "PMC1000002"
    relative = "provenance/register_only_search.jsonl"
    rows = _load_rows(bundle / relative)
    rows[0]["row_id"] = f"{injected}:digest:1"
    _write_rows(bundle / relative, rows)
    _update_file_hash(bundle, relative)
    result = export_mod.verify_release(bundle, "cc-by-nc", root=source)
    assert result["tasks"]["provenance"]["non_nd" if nd_only else "nd_present"] == [injected]
    assert all(row["status"] == "matched" for row in result["files"].values())


@pytest.mark.parametrize("nd_only", [False, True])
@pytest.mark.parametrize("task,problem", [
    (task, problem)
    for task in [spec[0] for spec in export_mod.TASK_SPECS + export_mod.ROW_TASK_SPECS] + ["search_screen_benchmark"]
    for problem in ("nd", "withheld", "hash", "extra", "labels")
    if problem != "labels" or task == "search_screen_benchmark"
])
def test_verify_checks_exported_records_after_rehash(source, monkeypatch, nd_only, task, problem):
    from typer.testing import CliRunner
    from cochrane_bench.cli.main import app

    bundle = _export(source, nd_only)
    paths = tier_paths("cc-by-nc", source)
    benchmark = task == "search_screen_benchmark"
    relative = f"{task}/reviews.jsonl" if benchmark else f"gold/{GOLD_FILES[task]}"
    original = paths["gold"].parent / relative if benchmark else paths["gold"] / GOLD_FILES[task]
    rows = _load_rows(bundle / relative)
    if problem == "nd":
        pmcid = "PMC1000001" if nd_only else "PMC1000002"
        row = next(row for row in _load_rows(original) if row["pmcid"] == pmcid)
        rows.append(row)
    else:
        row = rows[0]
        if problem in ("extra", "withheld"):
            row["pmcid"] = "PMC9999999"
            if "row_id" in row:
                row["row_id"] = "PMC9999999:digest:1"
        elif problem == "hash":
            if benchmark:
                row["reference"] = {"gold": ["changed"]}
            else:
                row["cochrane_id" if task in ("task1", "task2", "task3") else "study_id"] = "changed"
    key = row.get("row_id", row["pmcid"])
    _write_rows(bundle / relative, rows)
    _update_file_hash(bundle, relative)
    if benchmark:
        labels_relative = f"{task}/labels/{row['pmcid']}.jsonl"
        labels = paths["gold"].parent / task / "labels" / ("PMC1000002.jsonl" if nd_only else "PMC1000001.jsonl")
        (bundle / labels_relative).write_bytes(labels.read_bytes() + (b"\n" if problem == "labels" else b""))
        _update_file_hash(bundle, labels_relative)
    if problem == "withheld":
        path = bundle / "CHECKSUMS.json"
        checksums = json.loads(path.read_bytes())
        checksums["withheld_nd"].append(row["pmcid"])
        path.write_bytes(json.dumps(checksums).encode())
    result = export_mod.verify_release(bundle, "cc-by-nc", root=source)
    part = result["tasks"][task]
    if problem in ("extra", "withheld") or (problem == "nd" and nd_only):
        assert key in part["extra"]
    elif problem in ("hash", "labels"):
        assert key in part["mismatched"]
    if not nd_only and problem in ("nd", "withheld"):
        assert key in part["nd_present"]
    if nd_only and problem == "nd":
        assert row["pmcid"] in part["non_nd"]
    assert all(row["status"] == "matched" for row in result["files"].values())
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(source))
    cli = CliRunner().invoke(app, ["verify-release", "--tier", "cc-by-nc", "--bundle", str(bundle)])
    assert cli.exit_code == 1, cli.output


@pytest.mark.parametrize("nd_only", [False, True])
@pytest.mark.parametrize("problem", ["benchmark", "duplicate", "resolution"])
def test_export_preflight_preserves_every_existing_file(source, nd_only, problem):
    bundle = _export(source, nd_only)
    paths = tier_paths("cc-by-nc", source)
    if problem == "benchmark":
        path = bundle / "search_screen_benchmark"
        path.rename(path.with_name("benchmark.previous"))
        path.write_bytes(b"keep me")
    elif problem == "duplicate":
        path = paths["gold"] / GOLD_FILES["task3_rob"]
        rows = _load_rows(path)
        _write_rows(path, rows + [rows[0]])
    else:
        paths["pmid_resolution_cache"].write_bytes(b"{\n")
    before = {path.relative_to(bundle): path.read_bytes() for path in bundle.rglob("*") if path.is_file()}
    path = paths["gold"] / GOLD_FILES["task1"]
    rows = _load_rows(path)
    for row in rows:
        row["objectives"] = "Updated objective"
    _write_rows(path, rows)
    with pytest.raises(ValueError):
        _export(source, nd_only)
    assert before == {path.relative_to(bundle): path.read_bytes() for path in bundle.rglob("*") if path.is_file()}
