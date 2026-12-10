"""Shared inputs and output helpers for the register-only search audit."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medline_search_dates.common import norm, require_nonempty_file  # noqa: E402
from cochrane_bench.baseline.inputs import build_task1_input  # noqa: E402
from cochrane_bench.paths import tier_paths  # noqa: E402

DEFINITION = """register_only = true when the review's own electronic searching was
limited to one or more registers of studies — a Cochrane group's Specialised
Register / Study-based Register (e.g. searched via CRS), or another study
register such as the Cochrane COVID-19 Study Register — optionally plus trial
registries (ClinicalTrials.gov, WHO ICTRP, etc.), reference-list checking,
handsearching and contacting authors/experts; AND the review prints no
MEDLINE/PubMed search strategy at all (including one described as used to
build or maintain the register).
register_only = false when the review itself searched any bibliographic
database directly (MEDLINE, PubMed, Embase, CENTRAL, CINAHL, PsycINFO, Web of
Science, …) or prints a MEDLINE/PubMed strategy."""


def gold_rows(tier: str) -> list[dict]:
    path = tier_paths(tier)["gold"] / "task1_protocol.jsonl"
    require_nonempty_file(path, "Build Task 1 gold first.")
    # split("\n"), not splitlines(): gold text can contain U+2028, which
    # splitlines() treats as a line break inside a JSON string.
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    if not rows:
        raise SystemExit(f"no Task 1 gold rows in {path}")
    return sorted(rows, key=lambda row: row["pmcid"])


def strategy_names(row: dict) -> list[str]:
    return [strategy["database"] for strategy in row["search_strategies"]]


def is_candidate(row: dict) -> bool:
    return not any(re.search(r"medline|pubmed", name, re.I) for name in strategy_names(row))


def source_text(tier: str, pmcid: str) -> str:
    paths = tier_paths(tier)
    supplementary = paths["pmc_supplementary"] / pmcid
    source = build_task1_input(
        ET.parse(paths["raw"] / f"{pmcid}.xml").getroot(), pmcid, tier,
        max_chars=sys.maxsize,
        supplementary_dir=supplementary if supplementary.exists() else None,
    )
    if source.truncated:
        raise SystemExit(f"{pmcid}: source text was truncated")
    return source.text


def verified(quote: str, source: str) -> bool:
    return bool(norm(quote)) and norm(quote) in norm(source)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Replace a complete output atomically, using a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False, suffix=".tmp") as stream:
            temporary = Path(stream.name)
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
