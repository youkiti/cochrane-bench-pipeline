"""Load owner-maintained correction data distributed by review licence."""

from __future__ import annotations

import json
import os
from pathlib import Path

from cochrane_bench.config.settings import PROJECT_ROOT
from cochrane_bench.data_io.pmc_oa_client import classify_license_tier, is_nd_license

LICENSE_DIRS = ("cc-by", "cc-by-nc", "cc-by-nc-nd")


def corrections_root() -> Path:
    value = os.environ.get("COCHRANE_BENCH_CORRECTIONS_ROOT")
    return Path(value) if value is not None else PROJECT_ROOT / "corrections"


def load_list(name, *, root=None, tier=None) -> list[dict]:
    root = Path(root) if root is not None else corrections_root()
    directories = LICENSE_DIRS if tier is None else required_license_dirs(tier)
    if tier is not None:
        assert_license_dirs_present(name, tier, root=root)
    paths = [root / directory / f"{name}.json" for directory in directories]
    entries = []
    seen = set()
    found = False
    for directory, path in zip(directories, paths):
        if not path.exists():
            continue
        found = True
        envelope = json.loads(path.read_text(encoding="utf-8"))
        for key, expected in (("list", name), ("format_version", 1), ("license_dir", directory)):
            if envelope.get(key) != expected or (key == "format_version" and type(envelope.get(key)) is not int):
                raise ValueError(f"{path}: invalid {key}; expected {expected!r}")
        for entry in envelope["entries"]:
            if entry["pmcid"] is not None and not isinstance(entry["pmcid"], str):
                raise ValueError(f"{path}: pmcid must be a string or null")
            key = (entry["tier"], entry["pmcid"])
            if key in seen:
                raise ValueError(f"{path}: duplicate correction key {key!r}")
            expected_tier = "cc-by" if directory == "cc-by" else "cc-by-nc"
            if entry["tier"] != expected_tier:
                raise ValueError(f"{path}: incompatible tier for {key!r}")
            value = entry["value"]
            if isinstance(value, dict) and any(
                field in value and value[field] != entry[field] for field in ("pmcid", "tier")
            ):
                raise ValueError(
                    f"{path}: correction key {key!r} disagrees with payload "
                    f"pmcid={value.get('pmcid')!r}, tier={value.get('tier')!r}"
                )
            seen.add(key)
            if tier is None or entry["tier"] == tier:
                entries.append({**entry, "license_dir": directory})
    if not found:
        raise FileNotFoundError("No corrections files found: " + ", ".join(map(str, paths)))
    return entries


def required_license_dirs(tier):
    if tier == "cc-by":
        return ("cc-by",)
    if tier == "cc-by-nc":
        return ("cc-by-nc", "cc-by-nc-nd")
    raise ValueError(f"Unknown tier: {tier!r}")


def assert_license_dirs_present(name, tier, *, root=None):
    root = Path(root) if root is not None else corrections_root()
    missing = [root / directory / f"{name}.json" for directory in required_license_dirs(tier)
               if not (root / directory / f"{name}.json").is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing corrections files: " + ", ".join(map(str, missing))
            + "; the corrections for each licence class ship with the matching data record."
        )


def license_dir_for(license_str: str) -> str | None:
    tier = classify_license_tier(license_str)
    if tier == "cc-by-nc":
        return "cc-by-nc-nd" if is_nd_license(license_str) else "cc-by-nc"
    return tier


def assert_license_dirs_match_manifest(entries, manifest_licenses):
    mismatches = []
    for entry in entries:
        if entry["pmcid"] is None:
            continue
        license = manifest_licenses.get(entry["pmcid"])
        if license is None:
            continue
        expected = license_dir_for(license)
        if entry["license_dir"] != expected:
            mismatches.append(f"{entry['pmcid']}: {entry['license_dir']} disagrees with {license!r} ({expected})")
    if mismatches:
        raise ValueError("Correction licence mismatch: " + "; ".join(mismatches))
