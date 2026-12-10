"""Offline correction-envelope and licence routing checks."""

import json

import pytest

from cochrane_bench.corrections_data import (
    LICENSE_DIRS,
    assert_license_dirs_match_manifest,
    assert_license_dirs_present,
    corrections_root,
    license_dir_for,
    load_list,
    required_license_dirs,
)
from cochrane_bench.tasks.task1_corrections import load_task1_corrections


def write_list(root, directory="cc-by", entries=None, **changes):
    envelope = dict(list="sample", format_version=1, license_dir=directory,
                    entries=entries if entries is not None else [dict(tier="cc-by", pmcid="PMC1", comment="", value={})])
    envelope.update(changes)
    path = root / directory / "sample.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(envelope), encoding="utf-8")
    return path


@pytest.mark.parametrize("changes", [{"list": "wrong"}, {"format_version": 2},
                                      {"format_version": True}, {"license_dir": "cc-by-nc"}])
def test_envelope_checks(tmp_path, changes):
    write_list(tmp_path, **changes)
    with pytest.raises(ValueError):
        load_list("sample", root=tmp_path)


def test_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_list("sample", root=tmp_path)
    for directory in LICENSE_DIRS:
        assert str(tmp_path / directory / "sample.json") in str(error.value)


@pytest.mark.parametrize("across_files", [False, True])
def test_duplicate_keys(tmp_path, across_files):
    entry = dict(tier="cc-by-nc", pmcid="PMC1", value={})
    write_list(tmp_path, "cc-by-nc", [entry] if across_files else [entry, entry])
    if across_files:
        write_list(tmp_path, "cc-by-nc-nd", [entry])
    with pytest.raises(ValueError, match="duplicate"):
        load_list("sample", root=tmp_path)


@pytest.mark.parametrize("directory,tier", [("cc-by", "cc-by-nc"), ("cc-by-nc", "cc-by"),
                                            ("cc-by-nc-nd", "cc-by")])
def test_incompatible_tier(tmp_path, directory, tier):
    write_list(tmp_path, directory, [dict(tier=tier, pmcid="PMC1", value={})])
    with pytest.raises(ValueError, match="incompatible tier"):
        load_list("sample", root=tmp_path)


def test_order_and_missing_single_file(tmp_path):
    write_list(tmp_path, "cc-by-nc-nd", [dict(tier="cc-by-nc", pmcid="PMC2", value=["sentence"])])
    write_list(tmp_path)
    entries = load_list("sample", root=tmp_path)
    assert [entry["pmcid"] for entry in entries] == ["PMC1", "PMC2"]
    assert [entry["license_dir"] for entry in entries] == ["cc-by", "cc-by-nc-nd"]


def test_required_nd_file(tmp_path):
    write_list(tmp_path, "cc-by-nc", [])
    assert required_license_dirs("cc-by") == ("cc-by",)
    assert required_license_dirs("cc-by-nc") == ("cc-by-nc", "cc-by-nc-nd")
    with pytest.raises(FileNotFoundError) as error:
        assert_license_dirs_present("sample", "cc-by-nc", root=tmp_path)
    assert str(tmp_path / "cc-by-nc-nd/sample.json") in str(error.value)
    assert "ship with the matching data record" in str(error.value)
    write_list(tmp_path, "cc-by-nc-nd", [])
    assert_license_dirs_present("sample", "cc-by-nc", root=tmp_path)


def test_tier_load_requires_all_missing_paths(tmp_path):
    write_list(tmp_path)
    with pytest.raises(FileNotFoundError) as error:
        load_list("sample", tier="cc-by-nc", root=tmp_path)
    for directory in ("cc-by-nc", "cc-by-nc-nd"):
        assert str(tmp_path / directory / "sample.json") in str(error.value)
    write_list(tmp_path, "cc-by-nc", [])
    with pytest.raises(FileNotFoundError, match="ship with the matching data record") as error:
        load_list("sample", tier="cc-by-nc", root=tmp_path)
    assert str(tmp_path / "cc-by-nc-nd/sample.json") in str(error.value)


def test_tier_load_reads_only_required_directories(tmp_path):
    write_list(tmp_path)
    assert [entry["pmcid"] for entry in load_list("sample", tier="cc-by", root=tmp_path)] == ["PMC1"]
    write_list(tmp_path, "cc-by-nc", [dict(tier="cc-by-nc", pmcid="PMC2", value={})])
    write_list(tmp_path, "cc-by-nc-nd", [dict(tier="cc-by-nc", pmcid="PMC3", value={})])
    assert [entry["pmcid"] for entry in load_list("sample", tier="cc-by-nc", root=tmp_path)] == ["PMC2", "PMC3"]
    write_list(tmp_path, "cc-by-nc", [], format_version=2)
    assert len(load_list("sample", tier="cc-by", root=tmp_path)) == 1


@pytest.mark.parametrize("license_str,expected", [
    ("CC BY", "cc-by"), ("cc by-nc-nd", "cc-by-nc-nd"),
    ("CC BY-NC", "cc-by-nc"), ("CC BY-NC-SA", "cc-by-nc"),
    ("CC0", None), ("", None), ("CC BY-NC-NDextra", "cc-by-nc"),
])
def test_license_dir_for(license_str, expected):
    assert license_dir_for(license_str) == expected


@pytest.mark.parametrize("license_str", ["CC0", "", "CC BY-SA"])
def test_manifest_rejects_unclassified_license(license_str):
    with pytest.raises(ValueError, match="PMC1"):
        assert_license_dirs_match_manifest([dict(pmcid="PMC1", license_dir="cc-by")], {"PMC1": license_str})


def test_manifest_normalizes_license():
    assert_license_dirs_match_manifest(
        [dict(pmcid="PMC1", license_dir="cc-by-nc-nd")], {"PMC1": "cc by-nc-nd"})


@pytest.mark.parametrize("field,value", [("pmcid", "PMC2"), ("tier", "cc-by-nc")])
def test_payload_identity_must_match_entry(tmp_path, field, value):
    write_list(tmp_path, entries=[dict(tier="cc-by", pmcid="PMC1", value={field: value})])
    with pytest.raises(ValueError, match="PMC1") as error:
        load_list("sample", root=tmp_path)
    assert repr(value) in str(error.value)


@pytest.mark.parametrize("field,value", [("pmcid", "PMC2"), ("tier", "cc-by-nc")])
@pytest.mark.parametrize("model_check", [False, True])
def test_task1_payload_identity_must_match_entry(tmp_path, monkeypatch, field, value, model_check):
    from cochrane_bench.tasks import task1_corrections as module

    payload = dict(tier="cc-by", pmcid="PMC1", confirmation_note="Synthetic correction")
    payload[field] = value
    entry = dict(tier="cc-by", pmcid="PMC1", value=payload)
    if model_check:
        monkeypatch.setattr(module, "load_list", lambda *args, **kwargs: [entry])
    else:
        path = write_list(tmp_path, entries=[entry], list="task1_corrections")
        path.rename(path.with_name("task1_corrections.json"))
    with pytest.raises(ValueError, match="PMC1") as error:
        load_task1_corrections(root=tmp_path)
    assert repr(value) in str(error.value)


def test_register_overrides_empty_nc(monkeypatch):
    from cochrane_bench.config.settings import PROJECT_ROOT
    from scripts.register_only_search.finalize import overrides

    root = PROJECT_ROOT / "corrections"
    if not all((root / directory / "register_only_overrides.json").is_file()
               for directory in required_license_dirs("cc-by-nc")):
        pytest.skip("real correction data is not installed")
    monkeypatch.setenv("COCHRANE_BENCH_CORRECTIONS_ROOT", str(root))
    assert overrides("cc-by-nc") == {}


def test_manifest_licenses():
    licenses = {"PMC1": "CC BY", "PMC2": "CC BY-NC", "PMC3": "CC BY-NC-ND"}
    entries = [dict(pmcid=f"PMC{i}", license_dir=directory) for i, directory in enumerate(LICENSE_DIRS, 1)]
    assert_license_dirs_match_manifest(entries + [dict(pmcid="unknown", license_dir="cc-by")], licenses)
    for entry in entries:
        entry["license_dir"] = "wrong"
    with pytest.raises(ValueError) as error:
        assert_license_dirs_match_manifest(entries, licenses)
    assert all(pmcid in str(error.value) for pmcid in licenses)


def test_environment_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_CORRECTIONS_ROOT", str(tmp_path))
    assert corrections_root() == tmp_path


def test_task1_default_cache_can_patch_loader(monkeypatch):
    from cochrane_bench.tasks import task1_corrections as module
    calls = []
    expected = {}
    monkeypatch.setattr(module, "_task1_corrections_cache", {})
    monkeypatch.setattr(module, "load_task1_corrections", lambda root: calls.append(root) or expected)
    assert module.get_task1_corrections() is expected
    assert module.get_task1_corrections() is expected
    assert calls == [corrections_root().resolve()]
    module.clear_task1_corrections_cache()
    assert module.get_task1_corrections() is expected
    assert calls == [corrections_root().resolve()] * 2


def test_task1_cache_tracks_corrections_root(tmp_path, monkeypatch):
    from cochrane_bench.tasks import task1_corrections as module

    monkeypatch.setattr(module, "_task1_corrections_cache", {})
    roots = [tmp_path / "first", tmp_path / "second"]
    for root, pmcid in zip(roots, ["PMC1", "PMC2"]):
        value = dict(tier="cc-by", pmcid=pmcid, confirmation_note="Synthetic correction")
        path = write_list(root, entries=[dict(tier="cc-by", pmcid=pmcid, value=value)],
                          list="task1_corrections")
        path.rename(path.with_name("task1_corrections.json"))

    monkeypatch.setenv("COCHRANE_BENCH_CORRECTIONS_ROOT", str(roots[0]))
    first = module.get_task1_corrections()
    assert set(first) == {("cc-by", "PMC1")}
    monkeypatch.setenv("COCHRANE_BENCH_CORRECTIONS_ROOT", str(roots[1]))
    second = module.get_task1_corrections()
    assert set(second) == {("cc-by", "PMC2")}
    assert second is not first
    monkeypatch.setenv("COCHRANE_BENCH_CORRECTIONS_ROOT", str(roots[0] / "cc-by" / ".."))
    assert module.get_task1_corrections() is first


def test_build_gold_checks_missing_corrections_before_loading_reviews(tmp_path, monkeypatch):
    from cochrane_bench.tasks import build_gold
    monkeypatch.setenv("COCHRANE_BENCH_CORRECTIONS_ROOT", str(tmp_path))

    def unexpected_load(tier):
        pytest.fail("Reviews must not be loaded before corrections are checked")

    monkeypatch.setattr(build_gold, "load_parsed_reviews", unexpected_load)
    with pytest.raises(FileNotFoundError, match="cc-by-nc-nd"):
        build_gold.build_gold_for_tier("cc-by-nc")


def test_build_gold_checks_manifest_before_loading_reviews(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from cochrane_bench.tasks import build_gold
    path = write_list(tmp_path, "cc-by-nc", [dict(tier="cc-by-nc", pmcid="PMC1", value={})],
                      list="task1_corrections")
    path.rename(path.with_name("task1_corrections.json"))
    path = write_list(tmp_path, "cc-by-nc-nd", [], list="task1_corrections")
    path.rename(path.with_name("task1_corrections.json"))
    monkeypatch.setenv("COCHRANE_BENCH_CORRECTIONS_ROOT", str(tmp_path))
    monkeypatch.setattr(build_gold, "tier_paths", lambda tier: {"manifest": tmp_path / "manifest.jsonl"})
    monkeypatch.setattr(build_gold, "read_manifest", lambda path: [SimpleNamespace(pmcid="PMC1", license="CC BY-NC-ND")])

    def unexpected_load(tier):
        pytest.fail("Reviews must not be loaded before manifest licences are checked")

    monkeypatch.setattr(build_gold, "load_parsed_reviews", unexpected_load)
    with pytest.raises(ValueError, match="PMC1"):
        build_gold.build_gold_for_tier("cc-by-nc")


def test_real_task1_round_trip():
    root = corrections_root()
    if not all((root / directory / "task1_corrections.json").is_file() for directory in LICENSE_DIRS):
        pytest.skip("Review correction data ships separately with the matching data records")
    entries = load_list("task1_corrections", root=root)
    corrections = load_task1_corrections(root=root)
    assert len(corrections) == 61
    assert list(corrections) == [(entry["tier"], entry["pmcid"]) for entry in entries]
    assert [model.model_dump(mode="json") for model in corrections.values()] == [entry["value"] for entry in entries]


def test_null_pmcid_loads(tmp_path):
    write_list(tmp_path, entries=[dict(tier="cc-by", pmcid=None, value={})])
    assert load_list("sample", root=tmp_path)[0]["pmcid"] is None


@pytest.mark.parametrize("pmcid", [1, True, [], {}])
def test_invalid_pmcid_names_path(tmp_path, pmcid):
    path = write_list(tmp_path, entries=[dict(tier="cc-by", pmcid=pmcid, value={})])
    with pytest.raises(ValueError, match="pmcid") as error:
        load_list("sample", root=tmp_path)
    assert str(path) in str(error.value)


def test_null_pmcid_duplicate_rejected(tmp_path):
    entry = dict(tier="cc-by", pmcid=None, value={})
    write_list(tmp_path, entries=[entry, entry])
    with pytest.raises(ValueError, match="duplicate"):
        load_list("sample", root=tmp_path)


def test_manifest_skips_null_pmcid():
    class NoLookup(dict):
        def get(self, key):
            pytest.fail("Null pmcid must not be looked up")

    assert_license_dirs_match_manifest(
        [dict(pmcid=None, license_dir="cc-by-nc-nd")], NoLookup())
