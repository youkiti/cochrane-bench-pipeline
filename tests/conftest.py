import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def review_xml() -> str:
    return (FIXTURES / "review_sample.xml").read_text(encoding="utf-8")


@pytest.fixture
def protocol_xml() -> str:
    return (FIXTURES / "protocol_sample.xml").read_text(encoding="utf-8")


@pytest.fixture
def empty_task1_corrections(tmp_path, monkeypatch):
    """Isolate synthetic reviews from separately distributed corrections."""
    from cochrane_bench.corrections_data import LICENSE_DIRS
    from cochrane_bench.tasks.task1_corrections import clear_task1_corrections_cache

    root = tmp_path / "corrections"
    for directory in LICENSE_DIRS:
        path = root / directory / "task1_corrections.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "list": "task1_corrections", "format_version": 1,
            "license_dir": directory, "entries": [],
        }), encoding="utf-8")
    monkeypatch.setenv("COCHRANE_BENCH_CORRECTIONS_ROOT", str(root))
    clear_task1_corrections_cache()
    yield root
    clear_task1_corrections_cache()


@pytest.fixture
def synthetic_corrections(tmp_path_factory, monkeypatch):
    """Write supplied list entries in an isolated corrections root."""
    from cochrane_bench.corrections_data import LICENSE_DIRS

    root = tmp_path_factory.mktemp("synthetic-corrections")

    def write(lists):
        for name, by_directory in lists.items():
            for directory in LICENSE_DIRS:
                path = root / directory / f"{name}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({
                    "list": name, "format_version": 1,
                    "license_dir": directory, "entries": by_directory.get(directory, []),
                }), encoding="utf-8")
        monkeypatch.setenv("COCHRANE_BENCH_CORRECTIONS_ROOT", str(root))
        return root

    return write
