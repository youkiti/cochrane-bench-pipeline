"""Tests for `release/export.py` -- the Zenodo-ready release bundle
exporter/verifier (issue #14). Fully offline, `tmp_path` fixtures only;
`release/` did not exist before this change, so every test here fails
outright (import error) against pre-change code.

Covers, per the acceptance criteria:
1. contamination guard -- task2_screening.jsonl never reaches a bundle
2. ND withholding -- withheld from gold/*.jsonl, present in EXCLUDED_ND.jsonl
   and CHECKSUMS.json
3. tier separation -- exporting cc-by never reads/emits a cc-by-nc PMCID
4. round trip -- export then verify on the same local gold -> all matched
5. mismatch detection -- mutate one local gold record -> exactly that pmcid
   reported mismatched
6. canonical hash stability -- key-order-independent
7. manifest/resolution-cache restriction to PMCIDs present in gold
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.paths import release_root, tier_paths
from cochrane_bench.release.export import (
    canonical_record_json,
    export_release,
    record_sha256,
    verify_release,
)
from cochrane_bench.schemas import (
    CorpusManifestEntry,
    EligibilityCriteria,
    NumericGoldRow,
    ReferenceResolution,
    RobGoldRow,
    ScreeningDataset,
    ScreeningRecord,
    Task1Gold,
    Task2Gold,
    Task3Gold,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES
from tests.test_release_provenance import seed_provenance


@pytest.fixture(autouse=True)
def _fixture_corrections_root(tmp_path, monkeypatch):
    from cochrane_bench.release import provenance

    monkeypatch.setattr(provenance, "corrections_root", lambda: tmp_path / "corrections")


def _manifest_entry(pmcid: str, tier: str, license_str: str, cochrane_id: str) -> CorpusManifestEntry:
    return CorpusManifestEntry(
        pmcid=pmcid,
        tier=tier,
        license=license_str,
        cochrane_id=cochrane_id,
        citation=f"Cochrane Database Syst Rev; {cochrane_id}",
        article_type="systematic-review",
        xml_downloaded=True,
        parsed=True,
    )


def _seed_additional_parts(root, tier, pmcids):
    paths = tier_paths(tier, root)
    seed_provenance(root, tier, pmcids)
    common = [
        dict(
            pmcid=pmcid, tier=tier, license="CC BY", row_id=f"{pmcid}:digest:{n}",
            study_id=f"Study {n}", study_join="unmatched",
        )
        for pmcid in pmcids for n in (1, 2)
    ]
    write_jsonl(paths["gold"] / GOLD_FILES["task3_numeric"], [
        NumericGoldRow(**fields, data_type="continuous", values={"experimental_mean": "2.5"})
        for fields in common
    ])
    write_jsonl(paths["gold"] / GOLD_FILES["task3_rob"], [
        RobGoldRow(**fields, level="study", domain="Randomization", study=fields["study_id"],
                   tool="rob1", source_file="risk_of_bias_csv", judgement="Low",
                   judgement_norm="low", support="Randomized")
        for fields in common
    ])
    benchmark = paths["gold"].parent / "search_screen_benchmark"
    (benchmark / "labels").mkdir(parents=True)
    (benchmark / "ris").mkdir()
    reviews = []
    for pmcid in pmcids:
        reviews.append(json.dumps(dict(pmcid=pmcid, units=[{"query": "trial[ti]"}],
                                       reference={"gold": []}), indent=None) + "\n")
        (benchmark / "labels" / f"{pmcid}.jsonl").write_text(
            "".join(json.dumps({"pmid": str(n), "label": label}) + "\n"
                    for n, label in enumerate(("included", "fulltext_excluded", "abstract_excluded"), 1)),
            encoding="utf-8",
        )
        (benchmark / "ris" / f"{pmcid}.ris").write_text("PRIVATE ABSTRACT", encoding="utf-8")
    (benchmark / "reviews.jsonl").write_text("".join(reviews), encoding="utf-8")
    (benchmark / "summary.json").write_text("{}", encoding="utf-8")


def _seed_tier(
    root: Path,
    tier: str,
    pmcid_normal: str,
    pmcid_nd: str,
    normal_license: str,
) -> None:
    """Build a minimal 2-review corpus for `tier`: one plain review and one
    ND-licensed review, both with gold rows in all three tasks, plus a
    pmid_resolution_cache row per review and a task2_screening.jsonl row
    (the contamination-guard target -- must exist in the source gold dir but
    never reach any bundle)."""
    paths = tier_paths(tier, root)
    _seed_additional_parts(root, tier, (pmcid_normal, pmcid_nd))

    manifest = [
        _manifest_entry(pmcid_normal, tier, normal_license, "CD000001"),
        _manifest_entry(pmcid_nd, tier, "CC BY-NC-ND", "CD000002"),
    ]
    write_jsonl(paths["manifest"], manifest)

    task1 = [
        Task1Gold(
            pmcid=pmcid_normal, tier=tier, cochrane_id="CD000001",
            eligibility=EligibilityCriteria(types_of_studies="RCTs"),
            search_strategies=[],
        ),
        Task1Gold(
            pmcid=pmcid_nd, tier=tier, cochrane_id="CD000002",
            eligibility=EligibilityCriteria(types_of_studies="RCTs"),
            search_strategies=[],
        ),
    ]
    task2 = [
        Task2Gold(pmcid=pmcid_normal, tier=tier, cochrane_id="CD000001", included_pmids=["11111111"]),
        Task2Gold(pmcid=pmcid_nd, tier=tier, cochrane_id="CD000002", included_pmids=["22222222"]),
    ]
    task3 = [
        Task3Gold(pmcid=pmcid_normal, tier=tier, cochrane_id="CD000001", included_study_ids=["Smith 2020"]),
        Task3Gold(pmcid=pmcid_nd, tier=tier, cochrane_id="CD000002", included_study_ids=["Jones 2021"]),
    ]
    write_jsonl(paths["gold"] / GOLD_FILES["task1"], task1)
    write_jsonl(paths["gold"] / GOLD_FILES["task2"], task2)
    write_jsonl(paths["gold"] / GOLD_FILES["task3"], task3)

    # The contamination-guard target: exists in the source gold dir like any
    # other gold file, but must NEVER be copied into a bundle (rule 1).
    screening = [
        ScreeningDataset(
            pmcid=pmcid_normal,
            tier=tier,
            cochrane_id="CD000001",
            records=[ScreeningRecord(pmid="11111111", title="t", abstract="a", label="included")],
        )
    ]
    write_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], screening)

    resolutions = [
        ReferenceResolution(
            pmcid=pmcid_normal, tier=tier, study_id="Smith 2020", kind="included",
            reference_index=0, cache_key="v1:doi:x", status="resolved",
            resolved_pmid="11111111", method="doi",
        ),
        ReferenceResolution(
            pmcid=pmcid_nd, tier=tier, study_id="Jones 2021", kind="included",
            reference_index=0, cache_key="v1:doi:y", status="resolved",
            resolved_pmid="22222222", method="doi",
        ),
    ]
    write_jsonl(paths["pmid_resolution_cache"], resolutions)
    seed_provenance(root, tier, (pmcid_normal, pmcid_nd))


def test_screening_file_never_exported(tmp_path):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", normal_license="CC BY-NC")
    out_dir = tmp_path / "out"
    export_release("cc-by-nc", out_dir, root=tmp_path)

    bundle_gold = out_dir / "cc-by-nc" / "gold"
    assert not (bundle_gold / GOLD_FILES["task2_fulltext"]).exists()
    assert set(p.name for p in bundle_gold.iterdir()) == {
        GOLD_FILES["task1"],
        GOLD_FILES["task2"],
        GOLD_FILES["task3"],
        GOLD_FILES["task3_numeric"],
        GOLD_FILES["task3_rob"],
    }
    # Belt-and-braces: CHECKSUMS.json's own "files" manifest (the sha256
    # index of what the bundle actually contains) never names the screening
    # file either -- README.md is exempt from this check on purpose, since
    # it deliberately DOCUMENTS the filename as part of explaining what is
    # withheld and why (see _write_readme).
    checksums = json.loads((out_dir / "cc-by-nc" / "CHECKSUMS.json").read_text(encoding="utf-8"))
    assert GOLD_FILES["task2_fulltext"] not in checksums["files"]


def test_nd_review_withheld_from_gold_present_in_excluded_and_checksums(tmp_path):
    _seed_tier(tmp_path, "cc-by-nc", "PMC2000001", "PMC2000002", normal_license="CC BY-NC")
    out_dir = tmp_path / "out"
    result = export_release("cc-by-nc", out_dir, root=tmp_path)
    bundle_dir = out_dir / "cc-by-nc"

    for filename in (GOLD_FILES["task1"], GOLD_FILES["task2"], GOLD_FILES["task3"]):
        text = (bundle_dir / "gold" / filename).read_text(encoding="utf-8")
        assert "PMC2000002" not in text
        assert "PMC2000001" in text  # sanity: the non-ND review IS exported

    excluded_rows = [
        json.loads(line)
        for line in (bundle_dir / "EXCLUDED_ND.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["pmcid"] for r in excluded_rows] == ["PMC2000002"]
    assert excluded_rows[0]["cochrane_id"] == "CD000002"
    assert excluded_rows[0]["license"] == "CC BY-NC-ND"
    assert set(excluded_rows[0]["gold_sha256"]) == {"task1", "task2", "task3"}

    checksums = json.loads((bundle_dir / "CHECKSUMS.json").read_text(encoding="utf-8"))
    assert checksums["withheld_nd"] == ["PMC2000002"]
    for task_key in ("task1", "task2", "task3"):
        assert "PMC2000002" in checksums["records"][task_key]
        assert "PMC2000001" in checksums["records"][task_key]

    assert result["withheld_nd"] == ["PMC2000002"]
    assert result["counts"] == {
        "task1": 1, "task2": 1, "task3": 1, "task3_numeric": 2,
        "task3_rob": 2, "search_screen_benchmark": 1,
    }


def test_reexport_removes_stale_benchmark_labels(tmp_path):
    _seed_tier(tmp_path, "cc-by-nc", "PMC2000001", "PMC2000002", normal_license="CC BY-NC")
    out_dir = tmp_path / "out"
    export_release("cc-by-nc", out_dir, root=tmp_path)
    bundle_dir = out_dir / "cc-by-nc"
    benchmark_out = bundle_dir / "search_screen_benchmark"
    labels_path = benchmark_out / "labels" / "PMC2000001.jsonl"
    assert labels_path.is_file()
    unrelated_path = bundle_dir / "keep.txt"
    unrelated_path.write_text("keep", encoding="utf-8")

    paths = tier_paths("cc-by-nc", tmp_path)
    manifest = read_jsonl(paths["manifest"], CorpusManifestEntry)
    for entry in manifest:
        if entry.pmcid == "PMC2000001":
            entry.license = "CC BY-NC-ND"
    write_jsonl(paths["manifest"], manifest)

    export_release("cc-by-nc", out_dir, root=tmp_path)

    assert not labels_path.exists()
    assert unrelated_path.read_text(encoding="utf-8") == "keep"
    checksums = json.loads((bundle_dir / "CHECKSUMS.json").read_text(encoding="utf-8"))
    benchmark_files = {
        path.relative_to(bundle_dir).as_posix()
        for path in benchmark_out.rglob("*") if path.is_file()
    }
    assert benchmark_files
    assert benchmark_files <= checksums["files"].keys()


@pytest.mark.parametrize("output_kind", ["file", "symlink", "dangling_symlink"])
def test_export_rejects_benchmark_output_file_or_symlink(tmp_path, output_kind):
    _seed_tier(tmp_path, "cc-by-nc", "PMC2000001", "PMC2000002", normal_license="CC BY-NC")
    out_dir = tmp_path / "out"
    benchmark_out = out_dir / "cc-by-nc" / "search_screen_benchmark"
    benchmark_out.parent.mkdir(parents=True)
    if output_kind == "file":
        benchmark_out.write_text("keep", encoding="utf-8")
    else:
        target = tmp_path / "target"
        if output_kind == "symlink":
            target.mkdir()
            (target / "keep.txt").write_text("keep", encoding="utf-8")
        try:
            benchmark_out.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlinks unavailable: {exc}")

    with pytest.raises(ValueError, match="benchmark output must be a real directory"):
        export_release("cc-by-nc", out_dir, root=tmp_path)

    if output_kind == "file":
        assert benchmark_out.read_text(encoding="utf-8") == "keep"
    else:
        assert benchmark_out.is_symlink()
        if output_kind == "symlink":
            assert (target / "keep.txt").read_text(encoding="utf-8") == "keep"
        else:
            assert not target.exists()


def test_cc_by_tier_has_no_nd_but_filter_still_runs(tmp_path):
    """cc-by has no ND reviews in practice, but rule 3 says the filter must
    still run rather than being special-cased off; with no ND input the
    observable result is simply an empty EXCLUDED_ND.jsonl/withheld_nd."""
    paths = tier_paths("cc-by", tmp_path)
    manifest = [_manifest_entry("PMC3000001", "cc-by", "CC BY", "CD100001")]
    write_jsonl(paths["manifest"], manifest)
    write_jsonl(
        paths["gold"] / GOLD_FILES["task1"],
        [Task1Gold(pmcid="PMC3000001", tier="cc-by", eligibility=EligibilityCriteria(), search_strategies=[])],
    )
    write_jsonl(paths["gold"] / GOLD_FILES["task2"], [Task2Gold(pmcid="PMC3000001", tier="cc-by")])
    write_jsonl(paths["gold"] / GOLD_FILES["task3"], [Task3Gold(pmcid="PMC3000001", tier="cc-by")])

    _seed_additional_parts(tmp_path, "cc-by", ("PMC3000001",))
    out_dir = tmp_path / "out"
    result = export_release("cc-by", out_dir, root=tmp_path)
    assert result["withheld_nd"] == []
    excluded_text = (out_dir / "cc-by" / "EXCLUDED_ND.jsonl").read_text(encoding="utf-8")
    assert excluded_text == ""


def test_tier_separation_cc_by_never_reads_or_emits_nc_pmcid(tmp_path):
    _seed_tier(tmp_path, "cc-by", "PMC4000001", "PMC4000002", normal_license="CC BY")
    _seed_tier(tmp_path, "cc-by-nc", "PMC5000001", "PMC5000002", normal_license="CC BY-NC")

    out_dir = tmp_path / "out"
    export_release("cc-by", out_dir, root=tmp_path)
    bundle_dir = out_dir / "cc-by"

    nc_pmcids = {"PMC5000001", "PMC5000002"}
    for path in bundle_dir.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            for nc_pmcid in nc_pmcids:
                assert nc_pmcid not in text, f"{nc_pmcid} leaked into {path}"

    # And the cc-by bundle only ever mentions its own tier's reviews.
    manifest_pmcids = {
        json.loads(line)["pmcid"]
        for line in (bundle_dir / "corpus_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert manifest_pmcids == {"PMC4000001"}  # PMC4000002 is ND, withheld


def test_round_trip_export_then_verify_all_matched(tmp_path):
    _seed_tier(tmp_path, "cc-by-nc", "PMC6000001", "PMC6000002", normal_license="CC BY-NC")
    out_dir = tmp_path / "out"
    export_release("cc-by-nc", out_dir, root=tmp_path)
    bundle_dir = out_dir / "cc-by-nc"

    result = verify_release(bundle_dir, "cc-by-nc", root=tmp_path)
    for task_key, res in result["tasks"].items():
        if task_key == "provenance":
            assert all(value == [] for value in res.values())
            continue
        assert res["mismatched"] == [], task_key
        assert res["missing"] == [], task_key
        assert res["extra"] == [], task_key
        # Both the exported review AND the withheld-ND review verify as
        # matched -- the local gold rebuild has the ND row too (ND filtering
        # only happens at export time, not at build-gold time).
        expected = (
            {f"{pmcid}:digest:{n}" for pmcid in ("PMC6000001", "PMC6000002") for n in (1, 2)}
            if task_key in ("task3_numeric", "task3_rob") else {"PMC6000001", "PMC6000002"}
        )
        assert set(res["matched"]) == expected, task_key
    for rel_path, file_res in result["files"].items():
        assert file_res["status"] == "matched", rel_path


def test_mismatch_detection_after_local_gold_mutated(tmp_path):
    _seed_tier(tmp_path, "cc-by-nc", "PMC7000001", "PMC7000002", normal_license="CC BY-NC")
    out_dir = tmp_path / "out"
    export_release("cc-by-nc", out_dir, root=tmp_path)
    bundle_dir = out_dir / "cc-by-nc"

    # Mutate exactly one local gold record (task2, the exported review) AFTER
    # export -- the bundle itself is untouched.
    paths = tier_paths("cc-by-nc", tmp_path)
    task2_rows = read_jsonl(paths["gold"] / GOLD_FILES["task2"], Task2Gold)
    for row in task2_rows:
        if row.pmcid == "PMC7000001":
            row.included_pmids = ["99999999"]
    write_jsonl(paths["gold"] / GOLD_FILES["task2"], task2_rows)

    result = verify_release(bundle_dir, "cc-by-nc", root=tmp_path)
    assert result["tasks"]["task2"]["mismatched"] == ["PMC7000001"]
    assert result["tasks"]["task2"]["matched"] == ["PMC7000002"]
    assert result["tasks"]["task1"]["mismatched"] == []
    assert result["tasks"]["task3"]["mismatched"] == []


def test_canonical_record_json_is_key_order_independent():
    a = {"b": 1, "a": 2, "c": {"y": 1, "x": 2}}
    b = {"a": 2, "c": {"x": 2, "y": 1}, "b": 1}
    assert canonical_record_json(a) == canonical_record_json(b)
    assert record_sha256(a) == record_sha256(b)
    # And a genuinely different record hashes differently (sanity check that
    # the function isn't accidentally constant).
    assert record_sha256(a) != record_sha256({"a": 2, "b": 1, "c": {"x": 2, "y": 2}})


def test_manifest_and_resolution_restricted_to_pmcids_with_gold(tmp_path):
    _seed_tier(tmp_path, "cc-by-nc", "PMC8000001", "PMC8000002", normal_license="CC BY-NC")
    paths = tier_paths("cc-by-nc", tmp_path)

    # A third manifest review + resolution row with NO gold in any task.
    manifest = read_jsonl(paths["manifest"], CorpusManifestEntry)
    manifest.append(_manifest_entry("PMC8000099", "cc-by-nc", "CC BY-NC", "CD099999"))
    write_jsonl(paths["manifest"], manifest)

    resolutions = read_jsonl(paths["pmid_resolution_cache"], ReferenceResolution)
    resolutions.append(
        ReferenceResolution(
            pmcid="PMC8000099", tier="cc-by-nc", study_id="X 2020", kind="included",
            reference_index=0, cache_key="v1:doi:z", status="unresolved",
        )
    )
    write_jsonl(paths["pmid_resolution_cache"], resolutions)

    out_dir = tmp_path / "out"
    export_release("cc-by-nc", out_dir, root=tmp_path)
    bundle_dir = out_dir / "cc-by-nc"

    manifest_text = (bundle_dir / "corpus_manifest.jsonl").read_text(encoding="utf-8")
    assert "PMC8000099" not in manifest_text
    resolution_text = (bundle_dir / "pmid_resolution.jsonl").read_text(encoding="utf-8")
    assert "PMC8000099" not in resolution_text
    # And the reviews that DO have gold are still present in both.
    assert "PMC8000001" in manifest_text
    assert "PMC8000001" in resolution_text


def test_release_root_default_is_under_data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    assert release_root() == tmp_path / "release"
    assert release_root(tmp_path / "other") == tmp_path / "other" / "release"


# --- Review-fix regression tests -------------------------------------------
#
# The 9 tests above all pass against the pre-fix code too. Everything below
# targets one of the numbered "Must-fix" items and would fail (or silently
# do the wrong thing) without its corresponding fix.


def test_export_release_raises_when_gold_never_built(tmp_path):
    """Item 1: running export-release before build-gold must not produce a
    complete, well-formed, EMPTY bundle -- it must raise, naming the tier and
    the missing path, and must not write anything at all."""
    paths = tier_paths("cc-by-nc", tmp_path)
    manifest = [_manifest_entry("PMC9000001", "cc-by-nc", "CC BY-NC", "CD900001")]
    write_jsonl(paths["manifest"], manifest)
    # No gold files written at all -- this is the "before build-gold" state.

    out_dir = tmp_path / "out"
    try:
        export_release("cc-by-nc", out_dir, root=tmp_path)
        assert False, "expected export_release to raise"
    except (FileNotFoundError, ValueError) as exc:
        message = str(exc)
        assert "cc-by-nc" in message
        assert GOLD_FILES["task1"] in message

    # Nothing was written -- no partial/empty bundle left behind.
    assert not (out_dir / "cc-by-nc").exists()


def test_export_release_raises_when_a_gold_file_is_present_but_empty(tmp_path):
    """Item 1, the "empty" half: a zero-row gold file (e.g. build-gold ran
    but produced nothing for one task) must be treated the same as a missing
    file, not silently exported as a legitimate zero-row bundle."""
    paths = tier_paths("cc-by-nc", tmp_path)
    manifest = [_manifest_entry("PMC9100001", "cc-by-nc", "CC BY-NC", "CD910001")]
    write_jsonl(paths["manifest"], manifest)
    write_jsonl(
        paths["gold"] / GOLD_FILES["task1"],
        [Task1Gold(pmcid="PMC9100001", tier="cc-by-nc", eligibility=EligibilityCriteria(), search_strategies=[])],
    )
    write_jsonl(paths["gold"] / GOLD_FILES["task2"], [Task2Gold(pmcid="PMC9100001", tier="cc-by-nc")])
    # task3 gold file exists but is empty -- e.g. touch(), or a prior
    # write_jsonl([]) call.
    (paths["gold"] / GOLD_FILES["task3"]).parent.mkdir(parents=True, exist_ok=True)
    (paths["gold"] / GOLD_FILES["task3"]).write_text("", encoding="utf-8")

    out_dir = tmp_path / "out"
    try:
        export_release("cc-by-nc", out_dir, root=tmp_path)
        assert False, "expected export_release to raise"
    except (FileNotFoundError, ValueError) as exc:
        message = str(exc)
        assert "cc-by-nc" in message
        assert GOLD_FILES["task3"] in message
    assert not (out_dir / "cc-by-nc").exists()


def test_export_release_raises_when_corpus_manifest_missing(tmp_path):
    """Item 1: a missing corpus manifest (enumerate never ran) must also
    raise rather than silently exporting gold with no attribution/manifest
    data alongside it."""
    paths = tier_paths("cc-by-nc", tmp_path)
    # Gold exists but the manifest was never written.
    write_jsonl(
        paths["gold"] / GOLD_FILES["task1"],
        [Task1Gold(pmcid="PMC9200001", tier="cc-by-nc", eligibility=EligibilityCriteria(), search_strategies=[])],
    )
    write_jsonl(paths["gold"] / GOLD_FILES["task2"], [Task2Gold(pmcid="PMC9200001", tier="cc-by-nc")])
    write_jsonl(paths["gold"] / GOLD_FILES["task3"], [Task3Gold(pmcid="PMC9200001", tier="cc-by-nc")])

    out_dir = tmp_path / "out"
    try:
        export_release("cc-by-nc", out_dir, root=tmp_path)
        assert False, "expected export_release to raise"
    except (FileNotFoundError, ValueError) as exc:
        assert "cc-by-nc" in str(exc)
    assert not (out_dir / "cc-by-nc").exists()


def test_verify_release_fails_when_local_gold_never_built(tmp_path):
    """Item 2: a consumer who runs verify-release with NO local gold built
    must get a failing result (every non-ND pmcid `missing`), never a green
    "OK". Only a withheld-ND pmcid may legitimately be missing."""
    _seed_tier(tmp_path, "cc-by-nc", "PMC9300001", "PMC9300002", normal_license="CC BY-NC")
    out_dir = tmp_path / "out"
    export_release("cc-by-nc", out_dir, root=tmp_path)
    bundle_dir = out_dir / "cc-by-nc"

    # Simulate "no local gold built": point verify_release at an empty root
    # (a fresh tmp dir with no data/processed/cc-by-nc/gold at all).
    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    result = verify_release(bundle_dir, "cc-by-nc", root=empty_root)

    for task_key, res in result["tasks"].items():
        if task_key == "provenance":
            assert all(value == [] for value in res.values())
            continue
        assert res["matched"] == [], task_key
        assert res["mismatched"] == [], task_key
        assert res["extra"] == [], task_key
        # The non-ND review has no legitimate excuse to be missing locally.
        suffixes = (":digest:1", ":digest:2") if task_key in ("task3_numeric", "task3_rob") else ("",)
        assert res["missing"] == ["PMC9300001" + suffix for suffix in suffixes], task_key
        # The ND review's absence is expected/informational, not a failure.
        assert res["missing_withheld_nd"] == ["PMC9300002" + suffix for suffix in suffixes], task_key

    # The CLI's ok/fail decision must be driven by "missing" being non-empty
    # for the non-ND review -- reproduce that decision here directly against
    # the structured result so this test fails if the split/semantics ever
    # regress, independent of the CLI's own rendering.
    any_real_missing = any(res["missing"] for res in result["tasks"].values())
    assert any_real_missing is True


def test_bundle_files_derived_from_actual_writes(tmp_path, monkeypatch):
    from cochrane_bench.release import export as export_mod

    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    fake_specs = export_mod.TASK_SPECS + (("task4", "task4_fake.jsonl", Task1Gold),)
    monkeypatch.setattr(export_mod, "TASK_SPECS", fake_specs)
    monkeypatch.setattr(export_mod, "_AGG_KEYS", {**export_mod._AGG_KEYS, "task4": []})
    paths = tier_paths("cc-by-nc", tmp_path)
    (paths["gold"] / "task4_fake.jsonl").write_bytes(
        (paths["gold"] / GOLD_FILES["task1"]).read_bytes()
    )
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    files = json.loads((bundle / "CHECKSUMS.json").read_text())["files"]
    assert "gold/task4_fake.jsonl" in files
    assert set(files) == {
        path.relative_to(bundle).as_posix() for path in bundle.rglob("*")
        if path.is_file() and path.name != "CHECKSUMS.json"
    }


def test_verify_release_cli_tier_check_uses_paths_valid_tiers(tmp_path, monkeypatch):
    """Item 4: verify-release's --tier validation must be driven by
    paths.VALID_TIERS, not a second hard-coded ("cc-by", "cc-by-nc") tuple.
    Proven by widening VALID_TIERS itself and checking the CLI's own
    "must be cc-by or cc-by-nc" rejection message no longer fires for a tier
    that VALID_TIERS now (temporarily) accepts -- a hard-coded tuple would
    still reject it."""
    import cochrane_bench.paths as paths_mod
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app

    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(paths_mod, "VALID_TIERS", ("cc-by", "cc-by-nc", "zz-fake-tier"))

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["verify-release", "--tier", "zz-fake-tier", "--bundle", str(tmp_path / "no-such-bundle")],
    )
    # The CLI's own hard-coded rejection message must not fire -- "zz-fake-tier"
    # is accepted by the (now correctly derived) --tier check, so the command
    # fails further downstream instead (no such bundle dir/CHECKSUMS.json).
    assert "must be cc-by or cc-by-nc" not in result.output
    assert result.exit_code != 0


def test_export_release_raises_when_gold_pmcid_missing_from_manifest(tmp_path):
    """A gold row whose pmcid has no corpus-manifest entry must raise, name
    that pmcid, and leave nothing written to out_dir -- silently dropping it
    from `exported_manifest` would ship gold/*.jsonl for that review with no
    ATTRIBUTION.md row (a licence violation) and with unknown ND status (the
    ND filter reads the same manifest)."""
    paths = tier_paths("cc-by-nc", tmp_path)
    # Manifest only knows about a DIFFERENT pmcid -- "PMC9500001" (which has
    # gold below) has no manifest entry at all. This also covers the
    # "manifest present but empty" edge case: an empty manifest reaches the
    # same check by the same path.
    manifest = [_manifest_entry("PMC9500099", "cc-by-nc", "CC BY-NC", "CD950099")]
    write_jsonl(paths["manifest"], manifest)
    write_jsonl(
        paths["gold"] / GOLD_FILES["task1"],
        [Task1Gold(pmcid="PMC9500001", tier="cc-by-nc", eligibility=EligibilityCriteria(types_of_studies="RCTs"), search_strategies=[])],
    )
    write_jsonl(paths["gold"] / GOLD_FILES["task2"], [Task2Gold(pmcid="PMC9500001", tier="cc-by-nc")])
    write_jsonl(paths["gold"] / GOLD_FILES["task3"], [Task3Gold(pmcid="PMC9500001", tier="cc-by-nc")])

    _seed_additional_parts(tmp_path, "cc-by-nc", ("PMC9500001",))
    out_dir = tmp_path / "out"
    try:
        export_release("cc-by-nc", out_dir, root=tmp_path)
        assert False, "expected export_release to raise"
    except ValueError as exc:
        assert "PMC9500001" in str(exc)

    # Nothing was written -- no partial bundle left behind.
    assert not (out_dir / "cc-by-nc").exists()


def test_export_release_raises_on_duplicate_pmcid_in_gold(tmp_path):
    """Item 7: a duplicate pmcid within one gold file must raise rather than
    silently collapsing into a single CHECKSUMS.json record hash."""
    paths = tier_paths("cc-by-nc", tmp_path)
    manifest = [_manifest_entry("PMC9400001", "cc-by-nc", "CC BY-NC", "CD940001")]
    write_jsonl(paths["manifest"], manifest)
    write_jsonl(
        paths["gold"] / GOLD_FILES["task1"],
        [
            Task1Gold(pmcid="PMC9400001", tier="cc-by-nc", eligibility=EligibilityCriteria(types_of_studies="RCTs"), search_strategies=[]),
            Task1Gold(pmcid="PMC9400001", tier="cc-by-nc", eligibility=EligibilityCriteria(types_of_studies="other"), search_strategies=[]),
        ],
    )
    write_jsonl(paths["gold"] / GOLD_FILES["task2"], [Task2Gold(pmcid="PMC9400001", tier="cc-by-nc")])
    write_jsonl(paths["gold"] / GOLD_FILES["task3"], [Task3Gold(pmcid="PMC9400001", tier="cc-by-nc")])

    _seed_additional_parts(tmp_path, "cc-by-nc", ("PMC9400001",))
    out_dir = tmp_path / "out"
    try:
        export_release("cc-by-nc", out_dir, root=tmp_path)
        assert False, "expected export_release to raise on a duplicate pmcid"
    except ValueError as exc:
        assert "PMC9400001" in str(exc)


def test_pmid_resolution_bundle_file_contains_each_row_once_despite_a_duplicated_source_cache(tmp_path):
    """2026-08-27 incident: a normal-mode `resolve-task2-pmids` run that
    predates end-of-run compaction leaves pmid_resolution_cache.jsonl with
    every row duplicated. A bundle exported from that file must still ship
    exactly one row per reference."""
    _seed_tier(tmp_path, "cc-by-nc", "PMC9600001", "PMC9600002", normal_license="CC BY-NC")
    paths = tier_paths("cc-by-nc", tmp_path)

    # Simulate the incident: duplicate every row already on disk, same
    # identity, so the source cache file is exactly twice as long.
    resolutions = read_jsonl(paths["pmid_resolution_cache"], ReferenceResolution)
    write_jsonl(paths["pmid_resolution_cache"], resolutions + resolutions)

    out_dir = tmp_path / "out"
    export_release("cc-by-nc", out_dir, root=tmp_path)
    bundle_dir = out_dir / "cc-by-nc"

    exported = read_jsonl(bundle_dir / "pmid_resolution.jsonl", ReferenceResolution)
    identities = [(r.pmcid, r.study_id, r.kind, r.reference_index) for r in exported]
    assert len(identities) == len(set(identities))
    # And nothing was silently dropped either -- the normal review still has
    # its one row (the ND review's row is excluded from the bundle's gold,
    # but pmid_resolution.jsonl is restricted only to PMCIDs present in
    # EXPORTED gold, same as test_manifest_and_resolution_restricted_to_pmcids_with_gold).
    assert ("PMC9600001", "Smith 2020", "included", 0) in identities


def test_oa_screening_file_never_exported(tmp_path):
    _seed_tier(tmp_path, "cc-by", "PMC1000001", "PMC1000002", normal_license="CC BY")
    paths = tier_paths("cc-by", tmp_path)
    rows = read_jsonl(paths["gold"] / GOLD_FILES["task2_fulltext"], ScreeningDataset)
    write_jsonl(paths["gold"] / "task2_screening_oa.jsonl", rows)
    out_dir = tmp_path / "out"
    export_release("cc-by", out_dir, root=tmp_path)
    bundle = out_dir / "cc-by"
    assert not list(bundle.rglob("task2_screening_oa.jsonl"))
    checksums = json.loads((bundle / "CHECKSUMS.json").read_text(encoding="utf-8"))
    assert not any("task2_screening_oa" in name for name in checksums["files"])


@pytest.mark.parametrize("task,model", [
    ("task3_numeric", NumericGoldRow), ("task3_rob", RobGoldRow),
])
def test_row_gold_nd_manifest_and_hashes(tmp_path, task, model):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    paths = tier_paths("cc-by-nc", tmp_path)
    source = read_jsonl(paths["gold"] / GOLD_FILES[task], model)
    # Both reviews' row licenses disagree with ND membership in the manifest.
    for row in source:
        row.license = "CC BY-NC-ND" if row.pmcid == "PMC1000001" else "CC BY"
    write_jsonl(paths["gold"] / GOLD_FILES[task], source)
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    exported = read_jsonl(bundle / "gold" / GOLD_FILES[task], model)
    assert [r.row_id for r in exported] == [r.row_id for r in source if r.pmcid == "PMC1000001"]
    checksums = json.loads((bundle / "CHECKSUMS.json").read_text())
    assert checksums["records"][task] == {
        row.row_id: record_sha256(row.model_dump(mode="json")) for row in source
    }
    nd_rows = sorted((r for r in source if r.pmcid == "PMC1000002"), key=lambda r: r.row_id)
    assert checksums["withheld_nd_rows"][task] == [r.row_id for r in nd_rows]
    excluded = json.loads((bundle / "EXCLUDED_ND.jsonl").read_text())
    expected = hashlib.sha256("\n".join(
        record_sha256(r.model_dump(mode="json")) for r in nd_rows
    ).encode()).hexdigest()
    assert excluded["row_tasks"][task] == {"n_rows": 2, "sha256": expected}
    # Existing per-review hashes retain exactly their original values.
    for old_task, old_model in (("task1", Task1Gold), ("task2", Task2Gold), ("task3", Task3Gold)):
        old_rows = read_jsonl(paths["gold"] / GOLD_FILES[old_task], old_model)
        hashes = {row.pmcid: record_sha256(row.model_dump(mode="json")) for row in old_rows}
        assert checksums["records"][old_task] == hashes
        assert excluded["gold_sha256"][old_task] == hashes["PMC1000002"]


@pytest.mark.parametrize("task,model", [
    ("task3_numeric", NumericGoldRow), ("task3_rob", RobGoldRow),
])
def test_duplicate_row_id_raises(tmp_path, task, model):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    path = tier_paths("cc-by-nc", tmp_path)["gold"] / GOLD_FILES[task]
    rows = read_jsonl(path, model)
    write_jsonl(path, rows + [rows[0]])
    with pytest.raises(ValueError) as exc:
        export_release("cc-by-nc", tmp_path / "out", root=tmp_path)
    assert all(text in str(exc.value) for text in ("duplicate row_id", "cc-by-nc", task, str(path)))


def test_benchmark_allowlist_bytes_nd_and_hashes(tmp_path, monkeypatch):
    from cochrane_bench.release.export import file_sha256

    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    source = tier_paths("cc-by-nc", tmp_path)["gold"].parent / "search_screen_benchmark"
    source_reviews = (source / "reviews.jsonl").read_bytes().splitlines(keepends=True)
    # Distinct whitespace/CRLF must survive the export.
    source_reviews[0] = b"  " + source_reviews[0].rstrip(b"\n") + b"\r\n"
    (source / "reviews.jsonl").write_bytes(b"".join(source_reviews))
    source_labels = (source / "labels" / "PMC1000001.jsonl").read_bytes()
    (source / "README.md").write_text("PRIVATE README")
    original_open = Path.open
    original_iterdir = Path.iterdir

    def guarded_open(path, *args, **kwargs):
        if path.is_relative_to(source):
            rel = path.relative_to(source)
            assert rel.as_posix() == "reviews.jsonl" or (
                rel.parent.as_posix() == "labels" and rel.name in ("PMC1000001.jsonl", "PMC1000002.jsonl")
            ), f"non-allowlisted source read: {rel}"
        return original_open(path, *args, **kwargs)

    def guarded_iterdir(path):
        assert not path.is_relative_to(source), "benchmark source directory must not be listed"
        return original_iterdir(path)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(Path, "iterdir", guarded_iterdir)
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    benchmark = bundle / "search_screen_benchmark"
    assert (benchmark / "reviews.jsonl").read_bytes() == source_reviews[0]
    assert (benchmark / "labels" / "PMC1000001.jsonl").read_bytes() == source_labels
    assert not (benchmark / "labels" / "PMC1000002.jsonl").exists()
    assert {p.relative_to(benchmark).as_posix() for p in benchmark.rglob("*") if p.is_file()} == {
        "reviews.jsonl", "labels/PMC1000001.jsonl",
    }
    checksums = json.loads((bundle / "CHECKSUMS.json").read_text())
    expected = {
        json.loads(line)["pmcid"]: hashlib.sha256((
            record_sha256(json.loads(line)) + "\n"
            + file_sha256(source / "labels" / f"{json.loads(line)['pmcid']}.jsonl")
        ).encode()).hexdigest()
        for line in source_reviews
    }
    assert checksums["records"]["search_screen_benchmark"] == expected
    excluded = json.loads((bundle / "EXCLUDED_ND.jsonl").read_text())
    assert excluded["search_screen_benchmark_sha256"] == expected["PMC1000002"]
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)
    assert result["tasks"]["search_screen_benchmark"]["matched"] == sorted(expected)


@pytest.mark.parametrize("pmcid", ["../escape", "PMC1/../../escape", "PMC1.jsonl", "", None])
def test_invalid_benchmark_pmcid(tmp_path, pmcid):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    path = tier_paths("cc-by-nc", tmp_path)["gold"].parent / "search_screen_benchmark" / "reviews.jsonl"
    path.write_text(json.dumps({"pmcid": pmcid}) + "\n")
    with pytest.raises(ValueError, match="invalid pmcid"):
        export_release("cc-by-nc", tmp_path / "out", root=tmp_path)
    assert not (tmp_path / "out" / "cc-by-nc").exists()


@pytest.mark.parametrize("problem", ["duplicate", "missing_labels", "missing_nd_labels"])
def test_benchmark_bad_inputs(tmp_path, problem):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    source = tier_paths("cc-by-nc", tmp_path)["gold"].parent / "search_screen_benchmark"
    if problem == "duplicate":
        path = source / "reviews.jsonl"
        path.write_bytes(path.read_bytes() * 2)
        expected = ValueError
    else:
        pmcid = "PMC1000002" if problem == "missing_nd_labels" else "PMC1000001"
        (source / "labels" / f"{pmcid}.jsonl").unlink()
        expected = FileNotFoundError
    with pytest.raises(expected):
        export_release("cc-by-nc", tmp_path / "out", root=tmp_path)
    assert not (tmp_path / "out" / "cc-by-nc").exists()


@pytest.mark.parametrize("task,command", [
    ("task3_numeric", "build-numeric-gold"),
    ("task3_rob", "build-rob-gold"),
    ("search_screen_benchmark", "scripts/pubmed_search_recall/build_benchmark.py"),
])
@pytest.mark.parametrize("empty", [False, True])
def test_additional_inputs_required_before_output(tmp_path, task, command, empty):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    gold = tier_paths("cc-by-nc", tmp_path)["gold"]
    path = (gold.parent / task / "reviews.jsonl" if task == "search_screen_benchmark"
            else gold / GOLD_FILES[task])
    if empty:
        path.write_bytes(b"")
    else:
        path.unlink()
    with pytest.raises(ValueError if empty else FileNotFoundError) as exc:
        export_release("cc-by-nc", tmp_path / "out", root=tmp_path)
    assert command in str(exc.value)
    assert str(path) in str(exc.value)
    assert "cc-by-nc" in str(exc.value)
    assert not (tmp_path / "out" / "cc-by-nc").exists()


@pytest.mark.parametrize("task,model", [
    ("task3_numeric", NumericGoldRow), ("task3_rob", RobGoldRow),
])
@pytest.mark.parametrize("kind", ["mismatched", "missing", "missing_withheld_nd", "extra"])
def test_verify_row_task_classifications(tmp_path, task, model, kind):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    path = tier_paths("cc-by-nc", tmp_path)["gold"] / GOLD_FILES[task]
    rows = read_jsonl(path, model)
    index = 2 if kind == "missing_withheld_nd" else 0
    key = rows[index].row_id
    if kind == "mismatched":
        rows[index].study_id = "Changed"
    elif kind in ("missing", "missing_withheld_nd"):
        rows.pop(index)
    else:
        key = "PMC1000001:new:1"
        rows.append(rows[0].model_copy(update={"row_id": key}))
    write_jsonl(path, rows)
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)["tasks"][task]
    for category in ("mismatched", "missing", "missing_withheld_nd", "extra"):
        assert result[category] == ([key] if category == kind else [])


@pytest.mark.parametrize("kind", ["mismatched", "missing", "missing_withheld_nd", "extra"])
def test_verify_benchmark_classifications(tmp_path, kind):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    source = tier_paths("cc-by-nc", tmp_path)["gold"].parent / "search_screen_benchmark"
    key = "PMC1000002" if kind == "missing_withheld_nd" else "PMC1000001"
    labels = source / "labels" / f"{key}.jsonl"
    if kind == "mismatched":
        labels.write_bytes(labels.read_bytes() + b'{"pmid":"9","label":"included"}\n')
    elif kind in ("missing", "missing_withheld_nd"):
        labels.unlink()
    else:
        key = "PMC1000003"
        (source / "labels" / f"{key}.jsonl").write_bytes(labels.read_bytes())
        with (source / "reviews.jsonl").open("a") as fh:
            fh.write(json.dumps({"pmcid": key}) + "\n")
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)["tasks"]["search_screen_benchmark"]
    for category in ("mismatched", "missing", "missing_withheld_nd", "extra"):
        assert result[category] == ([key] if category == kind else [])


def test_old_checksums_skip_new_parts_even_when_local_inputs_exist(tmp_path):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    path = bundle / "CHECKSUMS.json"
    checksums = json.loads(path.read_text())
    for task in ("task3_numeric", "task3_rob", "search_screen_benchmark"):
        del checksums["records"][task]
    checksums["files"] = {
        rel: digest for rel, digest in checksums["files"].items()
        if rel not in {f"gold/{GOLD_FILES[task]}" for task in ("task3_numeric", "task3_rob")}
        and not rel.startswith("search_screen_benchmark/")
    }
    del checksums["withheld_nd_rows"]
    path.write_text(json.dumps(checksums))
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)
    assert set(result["tasks"]) == {"task1", "task2", "task3", "provenance"}
    assert all(not result["tasks"][task]["extra"] for task in result["tasks"])


@pytest.mark.parametrize("task", ["task3_numeric", "task3_rob", "search_screen_benchmark"])
def test_additional_part_manifest_membership(tmp_path, task):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    gold = tier_paths("cc-by-nc", tmp_path)["gold"]
    if task == "search_screen_benchmark":
        path = gold.parent / task / "reviews.jsonl"
        path.write_text(path.read_text().replace("PMC1000001", "PMC9999999"))
        labels = gold.parent / task / "labels"
        (labels / "PMC9999999.jsonl").write_bytes((labels / "PMC1000001.jsonl").read_bytes())
    else:
        path = gold / GOLD_FILES[task]
        path.write_text(path.read_text().replace("PMC1000001", "PMC9999999"))
    with pytest.raises(ValueError, match="PMC9999999.*absent from the corpus"):
        export_release("cc-by-nc", tmp_path / "out", root=tmp_path)
    assert not (tmp_path / "out" / "cc-by-nc").exists()


@pytest.mark.parametrize("task", ["task3_numeric", "task3_rob", "search_screen_benchmark"])
def test_reviews_only_in_additional_parts_have_attribution(tmp_path, task):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    paths = tier_paths("cc-by-nc", tmp_path)
    manifest = read_jsonl(paths["manifest"], CorpusManifestEntry)
    manifest.append(_manifest_entry("PMC1000003", "cc-by-nc", "CC BY-NC", "CD000003"))
    write_jsonl(paths["manifest"], manifest)
    if task == "search_screen_benchmark":
        directory = paths["gold"].parent / task
        with (directory / "reviews.jsonl").open("a") as fh:
            fh.write(json.dumps({"pmcid": "PMC1000003"}) + "\n")
        (directory / "labels" / "PMC1000003.jsonl").write_bytes(b"")
    else:
        path = paths["gold"] / GOLD_FILES[task]
        first = json.loads(path.read_text().splitlines()[0])
        first.update(pmcid="PMC1000003", row_id="PMC1000003:digest:1")
        with path.open("a") as fh:
            fh.write(json.dumps(first) + "\n")
    resolutions = read_jsonl(paths["pmid_resolution_cache"], ReferenceResolution)
    resolutions.append(resolutions[0].model_copy(update={"pmcid": "PMC1000003"}))
    write_jsonl(paths["pmid_resolution_cache"], resolutions)
    seed_provenance(tmp_path, "cc-by-nc", ("PMC1000001", "PMC1000002", "PMC1000003"))
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    for filename in ("corpus_manifest.jsonl", "pmid_resolution.jsonl", "ATTRIBUTION.md"):
        assert "PMC1000003" in (bundle / filename).read_text()


def test_readme_computed_counts_policy_and_scoring(tmp_path, monkeypatch):
    from cochrane_bench.corpus.policy import (
        EMPTY_CHARACTERISTICS_REVIEWS, EMPTY_REVIEWS, SUPERSEDED_REVIEW_VERSIONS,
    )
    from cochrane_bench.release import export as export_mod

    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    paths = tier_paths("cc-by-nc", tmp_path)
    manifest = read_jsonl(paths["manifest"], CorpusManifestEntry)
    policies = [EMPTY_REVIEWS, set(SUPERSEDED_REVIEW_VERSIONS), EMPTY_CHARACTERISTICS_REVIEWS]
    selected = {next(iter(policy)) for policy in policies}
    manifest += [_manifest_entry(pmcid, "cc-by-nc", "CC BY-NC", "CD000099") for pmcid in selected]
    write_jsonl(paths["manifest"], manifest)
    monkeypatch.setattr(export_mod, "_AGG_KEYS", {
        **export_mod._AGG_KEYS, "task1": ["dynamic_metric_for_test"],
    })
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    text = (bundle / "README.md").read_text()
    for task in ("task1", "task2", "task3", "search_screen_benchmark"):
        assert f"| {task} | 1 | 1 | 1 |" in text
    for task in ("task3_numeric", "task3_rob"):
        assert f"| {task} | 2 | 1 | 1 |" in text
    for label in ("included", "fulltext_excluded", "abstract_excluded"):
        assert f"| {label} | 1 |" in text
    pmcids = {entry.pmcid for entry in manifest}
    assert f"Empty reviews (no included studies): {len(EMPTY_REVIEWS & pmcids)} reviews." in text
    assert f"Superseded versions of a review that has a newer version: {len(set(SUPERSEDED_REVIEW_VERSIONS) & pmcids)} reviews." in text
    assert f"Reviews whose Characteristics of studies tables are empty (Task 3 only): {len(EMPTY_CHARACTERISTICS_REVIEWS & pmcids)} reviews." in text
    assert "CC BY-NC-ND: 1 reviews" in text
    assert "dynamic_metric_for_test" in text
    assert "Task 1/2/3 are scored on the released population (ND reviews excluded)." in text
    assert ("A record hash is the SHA-256 hex digest of the UTF-8 bytes of the record's "
            "canonical JSON: keys sorted at every level, separators `,` and `:` with no "
            "whitespace, and non-ASCII characters written as-is rather than escaped.") in text
    assert ("Numbers are written as in the JSON files of this bundle: integers without "
            "a decimal point, and other numbers in the shortest form that round-trips, "
            "always with a fraction or exponent (for example `1.0`, `0.25`, `1e-05`).") in text
    assert (r'''Strings escape only `\"`, `\\` and control characters (for example a '''
            r"newline as `\n`); `/` and non-ASCII characters are not escaped.") in text
    assert ("To check a downloaded bundle, compute the SHA-256 hex digest of each file's "
            "raw bytes and compare it with the `files` map of CHECKSUMS.json (which lists "
            "every file except CHECKSUMS.json itself); a missing or mismatched file is a failure.") in text
    assert ("The per-review benchmark hash is the SHA-256 hex digest of the UTF-8 string "
            r'''`<record hash of the review's reviews.jsonl row>` + `"\n"` + '''
            "`<file hash of labels/<PMCID>.jsonl>`.") in text
    assert "No Zenodo DOI exists yet. Once published, cite the Zenodo record of this bundle." in text
    for forbidden in (
        "github.com", "cochrane-bench ", "scripts/", "PYTHONPATH", "cochrane_bench",
        "record_sha256", "file_sha256", "score_rob", "verify-release", "score-all",
        "EMPTY_REVIEWS", "SUPERSEDED_REVIEW_VERSIONS", "EMPTY_CHARACTERISTICS_REVIEWS",
    ):
        assert forbidden not in text
    assert "NonCommercial" in (bundle / "LICENSE.txt").read_text()
    assert "\u2014" not in text and "\u2015" not in text


def test_cli_prints_new_parts(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from cochrane_bench.cli.main import app, console

    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(console, "width", 220)
    runner = CliRunner()
    result = runner.invoke(app, ["export-release", "--tier", "cc-by-nc", "--out", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    for text in ("numeric rows", "RoB rows", "benchmark reviews"):
        assert text in result.output
    result = runner.invoke(app, ["verify-release", "--tier", "cc-by-nc",
                                 "--bundle", str(tmp_path / "out" / "cc-by-nc")])
    assert result.exit_code == 0, result.output
    for task in ("task3_numeric", "task3_rob", "search_screen_benchmark"):
        assert task in result.output


@pytest.mark.parametrize("task,model", [
    ("task3_numeric", NumericGoldRow), ("task3_rob", RobGoldRow),
    ("search_screen_benchmark", None),
])
def test_nd_union_and_optional_excluded_fields(tmp_path, task, model):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    paths = tier_paths("cc-by-nc", tmp_path)
    manifest = read_jsonl(paths["manifest"], CorpusManifestEntry)
    manifest.append(_manifest_entry("PMC1000003", "cc-by-nc", "CC BY-NC-ND", "CD000003"))
    write_jsonl(paths["manifest"], manifest)
    if model is None:
        directory = paths["gold"].parent / task
        with (directory / "reviews.jsonl").open("a") as fh:
            fh.write(json.dumps({"pmcid": "PMC1000003"}) + "\n")
        (directory / "labels" / "PMC1000003.jsonl").write_bytes(b"")
    else:
        path = paths["gold"] / GOLD_FILES[task]
        rows = read_jsonl(path, model)
        rows += [
            rows[0].model_copy(update={"pmcid": "PMC1000003", "row_id": f"opaque:{suffix}"})
            for suffix in ("z", "a")
        ]
        write_jsonl(path, rows)
    summary = export_release("cc-by-nc", tmp_path / "out", root=tmp_path)
    bundle = Path(summary["bundle_dir"])
    checksums = json.loads((bundle / "CHECKSUMS.json").read_text())
    assert summary["withheld_nd"] == checksums["withheld_nd"] == ["PMC1000002", "PMC1000003"]
    excluded = {row["pmcid"]: row for row in (
        json.loads(line) for line in (bundle / "EXCLUDED_ND.jsonl").read_text().splitlines()
    )}["PMC1000003"]
    assert excluded["gold_sha256"] == {}
    if model is None:
        assert "row_tasks" not in excluded
        assert excluded["search_screen_benchmark_sha256"] == checksums["records"][task]["PMC1000003"]
    else:
        assert "search_screen_benchmark_sha256" not in excluded
        assert set(excluded["row_tasks"]) == {task}
        assert excluded["row_tasks"][task]["n_rows"] == 2
        assert checksums["withheld_nd_rows"][task][-2:] == ["opaque:a", "opaque:z"]
        # Missing ND classification uses the recorded row_ids, not a PMCID prefix.
        write_jsonl(path, [row for row in rows if row.pmcid != "PMC1000003"])
        result = verify_release(bundle, "cc-by-nc", root=tmp_path)["tasks"][task]
        assert result["missing_withheld_nd"] == ["opaque:a", "opaque:z"]


def test_cli_missing_nd_alone_is_informational(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from cochrane_bench.cli.main import app

    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    paths = tier_paths("cc-by-nc", tmp_path)
    for task, model in (
        ("task1", Task1Gold), ("task2", Task2Gold), ("task3", Task3Gold),
        ("task3_numeric", NumericGoldRow), ("task3_rob", RobGoldRow),
    ):
        path = paths["gold"] / GOLD_FILES[task]
        write_jsonl(path, [row for row in read_jsonl(path, model) if row.pmcid == "PMC1000001"])
    source = paths["gold"].parent / "search_screen_benchmark"
    path = source / "reviews.jsonl"
    path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    (source / "labels" / "PMC1000002.jsonl").unlink()
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    result = CliRunner().invoke(app, ["verify-release", "--tier", "cc-by-nc", "--bundle", str(bundle)])
    assert result.exit_code == 0, result.output
    assert "verify-release: OK" in result.output


@pytest.mark.parametrize("location", ["equal", "inside", "ancestor"])
def test_export_rejects_source_overlap_without_changes(tmp_path, location):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    source = tier_paths("cc-by-nc", tmp_path)["gold"].parent
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    if location == "equal":
        out = source.parent
    elif location == "inside":
        out = source / "nested"
    else:
        out = tmp_path / "out"
        (out / "cc-by-nc").mkdir(parents=True)
        # Use the bundle directory as the data root so its source is a descendant.
        nested_root = out / "cc-by-nc"
        _seed_tier(nested_root, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
        source = tier_paths("cc-by-nc", nested_root)["gold"].parent
        before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    with pytest.raises(ValueError) as exc:
        export_release("cc-by-nc", out, root=nested_root if location == "ancestor" else tmp_path)
    assert str(source.resolve()) in str(exc.value)
    assert str((out / "cc-by-nc").resolve()) in str(exc.value)
    assert {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("task", ["task1", "task2", "task3", "task3_numeric", "task3_rob",
                                 "search_screen_benchmark"])
def test_verify_missing_record_map_reports_extra(tmp_path, task):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    path = bundle / "CHECKSUMS.json"
    checksums = json.loads(path.read_text())
    expected = sorted(checksums["records"].pop(task))
    if task in ("task1", "task2", "task3"):
        checksums["files"].pop(f"gold/{GOLD_FILES[task]}")
    path.write_text(json.dumps(checksums))
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)
    assert result["tasks"][task]["extra"] == expected


@pytest.mark.parametrize("task,model", [("task3_numeric", NumericGoldRow), ("task3_rob", RobGoldRow),
                                       ("search_screen_benchmark", None)])
def test_verify_duplicate_keys_are_mismatched_even_when_last_matches(tmp_path, task, model):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    gold = tier_paths("cc-by-nc", tmp_path)["gold"]
    if model is None:
        path = gold.parent / task / "reviews.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        row = json.loads(lines[0])
        row["n_records"] = 99
        path.write_bytes(json.dumps(row).encode() + b"\n" + b"".join(lines))
        key = row["pmcid"]
    else:
        path = gold / GOLD_FILES[task]
        rows = read_jsonl(path, model)
        key = rows[0].row_id
        changed = rows[0].model_copy(update={"study_id": "Changed"})
        write_jsonl(path, [changed, *rows])
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)["tasks"][task]
    assert result["mismatched"] == [key]
    assert key not in result["matched"]
    assert not result["missing"]


@pytest.mark.parametrize("problem", ["truncated", "invalid_json", "unknown_label", "missing_label",
                                    "non_object", "non_string_label"])
def test_benchmark_labels_fail_before_output(tmp_path, problem):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    source = tier_paths("cc-by-nc", tmp_path)["gold"].parent / "search_screen_benchmark"
    path = source / "reviews.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["n_records"] = 3 if problem == "truncated" else 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    contents = {
        "truncated": b'{"label":"included"}\n\n',
        "invalid_json": b'{\n', "unknown_label": b'{"label":"unknown"}\n',
        "missing_label": b'{}\n', "non_object": b'[]\n',
        "non_string_label": b'{"label":[]}\n',
    }
    (source / "labels" / "PMC1000001.jsonl").write_bytes(contents[problem])
    with pytest.raises(ValueError, match="PMC1000001"):
        export_release("cc-by-nc", tmp_path / "out", root=tmp_path)
    assert not (tmp_path / "out" / "cc-by-nc").exists()


def test_benchmark_zero_records_and_single_labels_read(tmp_path, monkeypatch):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    source = tier_paths("cc-by-nc", tmp_path)["gold"].parent / "search_screen_benchmark"
    path = source / "reviews.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["n_records"] = 0
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    labels = source / "labels" / "PMC1000001.jsonl"
    labels.write_bytes(b"\n")
    original_read = Path.read_bytes
    reads = {}

    def read_once(path):
        if path.parent == source / "labels":
            reads[path] = reads.get(path, 0) + 1
            assert reads[path] == 1
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", read_once)
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path)["bundle_dir"])
    assert (bundle / "search_screen_benchmark" / "labels" / labels.name).read_bytes() == b"\n"
    assert len(reads) == 2


_ND_TERMS_EXPECTED = """Terms of use

No license is granted for the files in this record. No Creative Commons license applies to them.

The source reviews were published in PubMed Central under CC BY-NC-ND. Cochrane and the individual review authors hold copyright in them. The files in this record are adapted from those reviews: they contain excerpted and restructured review text and labels derived from it. They are not offered under a Creative Commons license.

Access is limited to individuals whose access request has been approved. An approved individual may use the files only to peer review this benchmark and to verify its reported results.

Do not redistribute, publish or share the files or any part of them. Do not use them for any commercial purpose. Do not use them to train or fine-tune machine learning models.

Attribute each source review as listed in ATTRIBUTION.md.
"""


def _load_jsonl_dicts(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_nd_only_export_contents_and_public_hash_equality(tmp_path):
    from cochrane_bench.release.export import TASK_SPECS, ROW_TASK_SPECS

    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    normal_result = export_release("cc-by-nc", tmp_path / "out", root=tmp_path)
    result = export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)
    normal = Path(normal_result["bundle_dir"])
    bundle = Path(result["bundle_dir"])
    assert bundle == tmp_path / "out" / "cc-by-nc-nd"
    assert result["nd_only"] is True
    assert result["withheld_nd"] == []
    assert set(normal_result) == {"tier", "bundle_dir", "counts", "withheld_nd"}
    public = json.loads((normal / "CHECKSUMS.json").read_text())
    checksums = json.loads((bundle / "CHECKSUMS.json").read_text())
    assert "nd_only" not in public
    assert checksums["nd_only"] is True
    assert checksums["withheld_nd"] == []
    assert checksums["withheld_nd_rows"] == {"task3_numeric": [], "task3_rob": []}
    for task, filename, _ in TASK_SPECS + ROW_TASK_SPECS:
        rows = _load_jsonl_dicts(bundle / "gold" / filename)
        assert {row["pmcid"] for row in rows} == {"PMC1000002"}
        row_task = task in {spec[0] for spec in ROW_TASK_SPECS}
        keys = public["withheld_nd_rows"][task] if row_task else public["withheld_nd"]
        assert checksums["records"][task] == {key: public["records"][task][key] for key in keys}
        assert set(checksums["records"][task]) == {row["row_id"] if row_task else row["pmcid"] for row in rows}
        assert result["counts"][task] == len(rows)
    benchmark = bundle / "search_screen_benchmark"
    assert {row["pmcid"] for row in _load_jsonl_dicts(benchmark / "reviews.jsonl")} == {"PMC1000002"}
    assert {path.name for path in (benchmark / "labels").iterdir()} == {"PMC1000002.jsonl"}
    source_benchmark = tier_paths("cc-by-nc", tmp_path)["gold"].parent / "search_screen_benchmark"
    assert (benchmark / "labels" / "PMC1000002.jsonl").read_bytes() == (
        source_benchmark / "labels" / "PMC1000002.jsonl"
    ).read_bytes()
    assert checksums["records"]["search_screen_benchmark"] == {
        "PMC1000002": public["records"]["search_screen_benchmark"]["PMC1000002"]
    }
    for filename in ("corpus_manifest.jsonl", "pmid_resolution.jsonl"):
        assert {row["pmcid"] for row in _load_jsonl_dicts(bundle / filename)} == {"PMC1000002"}
    assert (bundle / "REVIEW_HASHES.jsonl").read_bytes() == (normal / "EXCLUDED_ND.jsonl").read_bytes()
    assert (bundle / "TERMS_OF_USE.txt").read_text() == _ND_TERMS_EXPECTED
    assert not (bundle / "EXCLUDED_ND.jsonl").exists()
    assert not (bundle / "LICENSE.txt").exists()
    for path in bundle.rglob("*"):
        assert path.name not in ("ris", "summary.json", "task2_screening.jsonl")
    assert set(checksums["files"]) == {
        path.relative_to(bundle).as_posix() for path in bundle.rglob("*")
        if path.is_file() and path.name != "CHECKSUMS.json"
    }
    attribution = (bundle / "ATTRIBUTION.md").read_text()
    assert "TERMS_OF_USE.txt" in attribution
    assert "LICENSE.txt" not in attribution
    assert "PMC1000002" in attribution and "PMC1000001" not in attribution
    readme = (bundle / "README.md").read_text()
    assert readme.startswith("# Cochrane-bench cc-by-nc ND restricted bundle\n")
    for text in ("10.5281/zenodo.24822161", "10.5281/zenodo.24822163", "No license is granted",
                 "TERMS_OF_USE.txt", "REVIEW_HASHES.jsonl", "| task3_numeric | 2 | 1 |",
                 "| included | 1 |", "| fulltext_excluded | 1 |", "| abstract_excluded | 1 |"):
        assert text in readme
    for text in ("export-release", "cochrane_bench", "scripts/", "github", "LICENSE.txt", "—"):
        assert text not in readme


@pytest.mark.parametrize("tier", ["cc-by", "cc-by-nc"])
def test_nd_only_no_nd_fails_before_output(tmp_path, tier):
    _seed_tier(tmp_path, tier, "PMC1000001", "PMC1000002", "CC BY")
    path = tier_paths(tier, tmp_path)["manifest"]
    entries = read_jsonl(path, CorpusManifestEntry)
    for entry in entries:
        entry.license = "CC BY" if tier == "cc-by" else "CC BY-NC"
    write_jsonl(path, entries)
    with pytest.raises(ValueError, match=f"{tier!r}.*no ND"):
        export_release(tier, tmp_path / "out", root=tmp_path, nd_only=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("empty", [False, True])
def test_nd_only_required_input_fails_before_output(tmp_path, empty):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    path = tier_paths("cc-by-nc", tmp_path)["gold"] / GOLD_FILES["task3_numeric"]
    if empty:
        path.write_text("")
    else:
        path.unlink()
    with pytest.raises(ValueError if empty else FileNotFoundError, match="task3_numeric"):
        export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("nd_only", [False, True])
def test_verify_nd_mode_round_trip(tmp_path, nd_only):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    summary = export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=nd_only)
    result = verify_release(Path(summary["bundle_dir"]), "cc-by-nc", root=tmp_path)
    assert result["nd_only"] is nd_only
    for task, res in result["tasks"].items():
        expected_reviews = ["PMC1000002"] if nd_only else ["PMC1000001", "PMC1000002"]
        expected = {f"{pmcid}:digest:{n}" for pmcid in expected_reviews for n in (1, 2)} if task in (
            "task3_numeric", "task3_rob"
        ) else set(expected_reviews)
        if task in ("bundle_metadata", "provenance"):
            expected = set()
        assert set(res["matched"]) == expected
        for key in ("missing", "extra", "mismatched", "missing_withheld_nd", "non_nd"):
            assert res[key] == [], (task, key)
    assert all(res["status"] == "matched" for res in result["files"].values())


@pytest.mark.parametrize("task", ["task1", "task2", "task3", "task3_numeric", "task3_rob", "search_screen_benchmark"])
@pytest.mark.parametrize("injection", ["records", "file"])
def test_verify_nd_only_detects_non_nd(tmp_path, task, injection, monkeypatch):
    from typer.testing import CliRunner
    from cochrane_bench.cli.main import app, console
    from cochrane_bench.release.export import file_sha256

    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)["bundle_dir"])
    paths = tier_paths("cc-by-nc", tmp_path)
    relative = f"gold/{GOLD_FILES[task]}" if task != "search_screen_benchmark" else "search_screen_benchmark/reviews.jsonl"
    source = paths["gold"].parent / relative
    row = _load_jsonl_dicts(source)[0]
    key = row["row_id"] if task in ("task3_numeric", "task3_rob") else row["pmcid"]
    checksum_path = bundle / "CHECKSUMS.json"
    checksums = json.loads(checksum_path.read_text())
    if injection == "records":
        checksums["records"][task][key] = record_sha256(row)
        expected = key
    else:
        with (bundle / relative).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        checksums["files"][relative] = file_sha256(bundle / relative)
        expected = row["pmcid"]
    checksum_path.write_text(json.dumps(checksums))
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)
    assert expected in result["tasks"][task]["non_nd"]
    assert all(res["status"] == "matched" for res in result["files"].values())
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(console, "width", 220)
    cli = CliRunner().invoke(app, ["verify-release", "--tier", "cc-by-nc", "--bundle", str(bundle)])
    assert cli.exit_code == 1, cli.output
    assert "ND-only" in cli.output
    assert "non_nd" in cli.output
    assert expected in cli.output


@pytest.mark.parametrize("tier", ["cc-by", "all"])
def test_export_nd_only_cli_rejects_no_nd_or_all(tmp_path, monkeypatch, tier):
    from typer.testing import CliRunner
    from cochrane_bench.cli.main import app

    _seed_tier(tmp_path, "cc-by", "PMC1000001", "PMC1000002", "CC BY")
    path = tier_paths("cc-by", tmp_path)["manifest"]
    entries = read_jsonl(path, CorpusManifestEntry)
    for entry in entries:
        entry.license = "CC BY"
    write_jsonl(path, entries)
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    result = CliRunner().invoke(app, ["export-release", "--nd-only", "--tier", tier,
                                    "--out", str(tmp_path / "out")])
    assert result.exit_code == 1, result.output
    expected = "no ND" if tier == "cc-by" else "--nd-only requires"
    assert expected in result.output
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("task", ["task1", "task3_numeric", "search_screen_benchmark"])
def test_nd_only_missing_local_rows_are_failures(tmp_path, task):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)["bundle_dir"])
    paths = tier_paths("cc-by-nc", tmp_path)
    source = (paths["gold"] / GOLD_FILES[task] if task != "search_screen_benchmark"
              else paths["gold"].parent / task / "reviews.jsonl")
    rows = _load_jsonl_dicts(source)
    source.write_text("".join(json.dumps(row) + "\n" for row in rows if row["pmcid"] != "PMC1000002"))
    checksums = json.loads((bundle / "CHECKSUMS.json").read_text())
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)["tasks"][task]
    assert result["missing"] == sorted(checksums["records"][task])
    assert result["missing_withheld_nd"] == []
    assert result["extra"] == []


def test_nd_only_verification_uses_current_manifest_license(tmp_path):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)["bundle_dir"])
    path = tier_paths("cc-by-nc", tmp_path)["manifest"]
    entries = read_jsonl(path, CorpusManifestEntry)
    for entry in entries:
        entry.license = "CC BY-NC"
    write_jsonl(path, entries)
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)
    for task, res in result["tasks"].items():
        assert "PMC1000002" in res["non_nd"]
        if task in ("task3_numeric", "task3_rob"):
            assert {f"PMC1000002:digest:{n}" for n in (1, 2)} <= set(res["non_nd"])
        assert res["matched"] == []
        assert res["extra"] == []


def test_export_nd_only_cli_success(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from cochrane_bench.cli.main import app, console

    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(console, "width", 220)
    result = CliRunner().invoke(app, ["export-release", "--nd-only", "--tier", "cc-by-nc",
                                    "--out", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    bundle = tmp_path / "out" / "cc-by-nc-nd"
    assert json.loads((bundle / "CHECKSUMS.json").read_text())["nd_only"] is True
    assert "cc-by-nc-nd" in result.output


@pytest.mark.parametrize("relative", [
    "corpus_manifest.jsonl", "pmid_resolution.jsonl", "REVIEW_HASHES.jsonl",
    "search_screen_benchmark/labels/PMC1000001.jsonl",
])
def test_verify_nd_only_detects_non_nd_metadata(tmp_path, relative, monkeypatch):
    from typer.testing import CliRunner
    from cochrane_bench.cli.main import app, console
    from cochrane_bench.release.export import file_sha256

    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)["bundle_dir"])
    path = bundle / relative
    if relative.startswith("search_screen_benchmark/"):
        path.write_bytes(b'{"label":"included"}\n')
    else:
        row = _load_jsonl_dicts(path)[0]
        row["pmcid"] = "PMC1000001"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
    checksum_path = bundle / "CHECKSUMS.json"
    checksums = json.loads(checksum_path.read_text())
    checksums["files"][relative] = file_sha256(path)
    checksum_path.write_text(json.dumps(checksums))
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)
    assert result["tasks"]["bundle_metadata"]["non_nd"] == ["PMC1000001"]
    assert all(res["status"] == "matched" for res in result["files"].values())
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(console, "width", 220)
    cli = CliRunner().invoke(app, ["verify-release", "--tier", "cc-by-nc", "--bundle", str(bundle)])
    assert cli.exit_code == 1, cli.output
    assert "bundle_metadata" in cli.output
    assert "non_nd" in cli.output


def test_nd_only_export_replaces_previous_bundle_and_stray_files(tmp_path):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)["bundle_dir"])
    stray = bundle / "LICENSE.txt"
    stray.write_text("stale license")
    export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)
    assert not stray.exists()
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)
    assert all(res["status"] == "matched" for res in result["files"].values())


@pytest.mark.parametrize("checksum", [None, '{"nd_only": false}', '{', '{"nd_only": "true"}'])
def test_nd_only_export_preserves_unrecognized_nonempty_destination(tmp_path, checksum):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = tmp_path / "out" / "cc-by-nc-nd"
    bundle.mkdir(parents=True)
    (bundle / "keep.txt").write_bytes(b"keep me")
    if checksum is not None:
        (bundle / "CHECKSUMS.json").write_text(checksum)
    before = {path.name: path.read_bytes() for path in bundle.iterdir()}
    with pytest.raises(ValueError, match=str(bundle)):
        export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)
    assert {path.name: path.read_bytes() for path in bundle.iterdir()} == before


@pytest.mark.parametrize("kind", ["file", "symlink", "dangling_symlink"])
def test_nd_only_export_rejects_non_directory_destination(tmp_path, kind):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    out = tmp_path / "out"
    out.mkdir()
    bundle = out / "cc-by-nc-nd"
    target = tmp_path / "target"
    if kind == "file":
        bundle.write_bytes(b"keep me")
    else:
        if kind == "symlink":
            target.mkdir()
            (target / "keep.txt").write_bytes(b"keep me")
        bundle.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match=str(bundle)):
        export_release("cc-by-nc", out, root=tmp_path, nd_only=True)
    if kind == "file":
        assert bundle.read_bytes() == b"keep me"
    else:
        assert bundle.is_symlink()
        if kind == "symlink":
            assert (target / "keep.txt").read_bytes() == b"keep me"
        else:
            assert not target.exists()


@pytest.mark.parametrize("separator", ["\u2028", "\u2029"])
def test_nd_only_unicode_separator_round_trip(tmp_path, separator):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    gold = tier_paths("cc-by-nc", tmp_path)["gold"] / GOLD_FILES["task1"]
    rows = read_jsonl(gold, Task1Gold)
    rows[1].eligibility.types_of_studies = f"RCTs{separator}and trials"
    write_jsonl(gold, rows)
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)["bundle_dir"])
    assert separator.encode("utf-8") in (bundle / "gold" / GOLD_FILES["task1"]).read_bytes()
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)
    for task, res in result["tasks"].items():
        if task in ("bundle_metadata", "provenance"):
            expected = []
        elif task in ("task3_numeric", "task3_rob"):
            expected = [f"PMC1000002:digest:{n}" for n in (1, 2)]
        else:
            expected = ["PMC1000002"]
        assert res["matched"] == expected
        for key in ("mismatched", "missing", "missing_withheld_nd", "extra", "non_nd"):
            assert res[key] == [], (task, key)
    assert all(res["status"] == "matched" for res in result["files"].values())


def test_nd_only_manifest_last_entry_wins_for_export_and_verify(tmp_path):
    _seed_tier(tmp_path, "cc-by-nc", "PMC1000001", "PMC1000002", "CC BY-NC")
    bundle = Path(export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)["bundle_dir"])
    manifest = tier_paths("cc-by-nc", tmp_path)["manifest"]
    entries = read_jsonl(manifest, CorpusManifestEntry)
    entries.append(entries[1].model_copy(update={"license": "CC BY-NC"}))
    write_jsonl(manifest, entries)
    before = {path.relative_to(bundle): path.read_bytes() for path in bundle.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="no ND reviews"):
        export_release("cc-by-nc", tmp_path / "out", root=tmp_path, nd_only=True)
    assert {path.relative_to(bundle): path.read_bytes() for path in bundle.rglob("*") if path.is_file()} == before
    result = verify_release(bundle, "cc-by-nc", root=tmp_path)
    for task, res in result["tasks"].items():
        assert res["matched"] == []
        assert res["extra"] == []
        assert "PMC1000002" in res["non_nd"]
        if task in ("task3_numeric", "task3_rob"):
            assert {f"PMC1000002:digest:{n}" for n in (1, 2)} <= set(res["non_nd"])
