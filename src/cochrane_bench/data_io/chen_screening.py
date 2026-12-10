"""Converts the Chen et al. 2025 external Title/Abstract screening dataset
(Mendeley DOI 10.17632/7sgmg89zb6.1, CC BY 4.0) into :class:`ExternalScreeningRecord`
JSONL, for Task 2.

Source zip (already downloaded by the user) is expected at
``data/chen/Title and Abstract Screening Data for Systematic Review.zip`` and
contains two nested zips:

* ``20240827_Systematic_Review_Data.zip`` -- five CSVs (dev/val/random_test/
  heart_test/hiv_test), one row per title/abstract candidate, ``label`` in
  {0.0, 0.5, 1.0} = excluded-at-title/abstract / excluded-at-full-text /
  included (Chan et al. 2025, Research Synthesis Methods).
* ``20240827_Systematic_review_manual_search_data.zip`` -- 22 per-review CSVs
  from a replicated Medline/Embase search (harder, realistically-imbalanced
  set); review metadata and the candidate's title/abstract are packed into
  tagged text fields (``[RTI]...[BG]...[OBJ]...[SEL]...`` /
  ``[TIT]...[ABS]...``) rather than separate columns.

Independent of this repo's own PMC/Cochrane-XML pipeline (no PMCID; the whole
dataset carries its own CC BY 4.0 license regardless of each review's PMC
license), so it is NOT routed through ``tier_paths`` -- everything lives under
``data/chen/`` (already gitignored wholesale).

Streaming throughout (``csv.reader`` + generators, never a fully-materialized
list) because the largest split (``dev``) is ~1.3GB / ~467k rows.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import shutil
import sys
from pathlib import Path
from typing import Iterator, Optional
from zipfile import ZipFile

from cochrane_bench.corpus.manifest import write_jsonl_atomic
from cochrane_bench.schemas import ExternalScreeningRecord

logger = logging.getLogger(__name__)

# csv default field_size_limit (131072) can be too small for long abstracts
# concatenated with a review's background/objective text.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

# Mendeley DOI 10.17632/7sgmg89zb6.1 -- the version-bearing part of the DOI.
# candidate_id is namespaced by this + the exact source CSV filename + the
# CSV's own raw row-index column ("" header), so a future dataset revision
# (different DOI version, reordered/replaced CSV) can never silently collide
# with ids minted against this version.
CHEN_DATASET_VERSION = "7sgmg89zb6.1"

RAW_ZIP_NAME = "Title and Abstract Screening Data for Systematic Review.zip"
_INNER_MAIN_ZIP = (
    "Title and Abstract Screening Data for Systematic Review/"
    "20240827_Systematic_Review_Data.zip"
)
_INNER_MANUAL_ZIP = (
    "Title and Abstract Screening Data for Systematic Review/"
    "20240827_Systematic_review_manual_search_data.zip"
)

# split name -> CSV filename inside the "main" extraction dir
MAIN_SPLITS = {
    "dev": "20240827_dev_set.csv",
    "val": "20240827_val_set.csv",
    "random_test": "20240827_random_test_set.csv",
    "heart_test": "20240827_heart_test_set.csv",
    "hiv_test": "20240827_HIV_test_set.csv",
}

# Cochrane review IDs are not all "CD..." -- Methodology Reviews use "MR...".
# The DOI form ("10.1002/14651858.CD001561.pub3") is the most reliable anchor;
# fall back to a bare two-letter+digits token for the manual_search filenames
# ("CD011218_data_cleaned.csv"), which have no DOI at all.
_DOI_ID_RE = re.compile(r"14651858\.([A-Za-z]{2}\d+)", re.IGNORECASE)
_BARE_ID_RE = re.compile(r"\b([A-Za-z]{2}\d{5,})", re.IGNORECASE)
_TAG_RE = re.compile(r"\[(RTI|BG|OBJ|SEL|TIT|ABS)\]\s*")
_TAG_FIELD = {
    "RTI": "review_title",
    "BG": "background",
    "OBJ": "objective",
    "SEL": "selection_criteria",
    "TIT": "title",
    "ABS": "abstract",
}


def cochrane_id_from_text(text: str) -> Optional[str]:
    m = _DOI_ID_RE.search(text) or _BARE_ID_RE.search(text)
    return m.group(1).upper() if m else None


def _parse_tagged(text: str) -> dict[str, str]:
    """Split ``"[TAG] value [TAG2] value2"`` into ``{field_name: value}``."""
    parts = _TAG_RE.split(text)
    tags, vals = parts[1::2], parts[2::2]
    return {_TAG_FIELD[t]: v.strip() for t, v in zip(tags, vals) if t in _TAG_FIELD}


def _map_main_label(raw: str) -> str:
    v = float(raw)
    if v >= 1.0:
        return "included"
    if v >= 0.5:
        return "excluded_fulltext"
    return "excluded_title_abstract"


def _map_manual_label(raw: str) -> str:
    return "included" if raw.strip().lower() in ("true", "1", "1.0") else "excluded"


# ---------------------------------------------------------------------------
# Extraction (nested zip -> disk, resume-safe)
# ---------------------------------------------------------------------------
def ensure_extracted(chen_dir: Path) -> dict[str, Path]:
    """Extract the two nested zips under ``chen_dir/raw/`` once; a no-op if
    CSVs are already present (re-fetch guard, matches the corpus fetch convention)."""
    raw_zip = chen_dir / RAW_ZIP_NAME
    if not raw_zip.exists():
        raise FileNotFoundError(f"expected source zip at {raw_zip}")

    extract_dir = chen_dir / "raw"
    dirs = {"main": extract_dir / "main", "manual_search": extract_dir / "manual_search"}

    with ZipFile(raw_zip) as outer:
        for key, inner_name, dest_dir in (
            ("main", _INNER_MAIN_ZIP, dirs["main"]),
            ("manual_search", _INNER_MANUAL_ZIP, dirs["manual_search"]),
        ):
            dest_dir.mkdir(parents=True, exist_ok=True)
            if any(dest_dir.glob("*.csv")):
                logger.info("chen: %s already extracted, skipping", key)
                continue
            tmp_zip_path = extract_dir / Path(inner_name).name
            logger.info("chen: extracting %s ...", inner_name)
            with outer.open(inner_name) as src, tmp_zip_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            with ZipFile(tmp_zip_path) as inner_zf:
                inner_zf.extractall(dest_dir)
            tmp_zip_path.unlink()
    return dirs


# ---------------------------------------------------------------------------
# Row -> ExternalScreeningRecord (streaming)
# ---------------------------------------------------------------------------
def iter_main_split(csv_path: Path, split: str) -> Iterator[ExternalScreeningRecord]:
    csv_path = Path(csv_path)
    source_filename = csv_path.name
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            # The CSV's own unnamed first column: a 0-based, contiguous, unique
            # raw row index. Read BEFORE any filtering so every row (even ones
            # later skipped for a missing cochrane_id) is checked -- a missing
            # index means the source file structure changed and needs
            # investigation, not a soft failure.
            raw_row_index = row.get("")
            if raw_row_index is None or not raw_row_index.strip():
                raise ValueError(
                    f"chen[{split}]: missing/blank raw row index (the unnamed "
                    f"\"\" CSV column) in {source_filename} for row with "
                    f"Review_URL={row.get('Review_URL')!r} Title={row.get('Title')!r}"
                )
            cid = cochrane_id_from_text(row.get("Review_URL", "") or "")
            if cid is None:
                logger.warning("chen[%s]: no cochrane_id in Review_URL %r, skipping row", split, row.get("Review_URL"))
                continue
            candidate_id = f"chen:{CHEN_DATASET_VERSION}:{source_filename}:{raw_row_index}"
            yield ExternalScreeningRecord(
                candidate_id=candidate_id,
                split=split,
                cochrane_id=cid,
                review_title=row.get("Review_Title", "") or "",
                background=row.get("Background", "") or "",
                objective=row.get("Objective", "") or "",
                selection_criteria=row.get("Selection_criteria", "") or "",
                title=row.get("Title", "") or "",
                abstract=row.get("Abstract_clean", "") or "",
                label=_map_main_label(row["label"]),
            )


def iter_manual_search(csv_path: Path) -> Iterator[ExternalScreeningRecord]:
    csv_path = Path(csv_path)
    source_filename = csv_path.name
    cid = cochrane_id_from_text(csv_path.stem) or csv_path.stem
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            raw_row_index = row.get("")
            if raw_row_index is None or not raw_row_index.strip():
                raise ValueError(
                    f"chen[manual_search]: missing/blank raw row index (the "
                    f"unnamed \"\" CSV column) in {source_filename} for row "
                    f"with Author={row.get('Author')!r} Publication "
                    f"Year={row.get('Publication Year')!r}"
                )
            review = _parse_tagged(row.get("Review_data", "") or "")
            candidate = _parse_tagged(row.get("Title_Abstract", "") or "")
            pub_year_raw = row.get("Publication Year", "") or ""
            pub_year = int(pub_year_raw) if pub_year_raw.strip().isdigit() else None
            candidate_id = f"chen:{CHEN_DATASET_VERSION}:{source_filename}:{raw_row_index}"
            yield ExternalScreeningRecord(
                candidate_id=candidate_id,
                split="manual_search",
                cochrane_id=cid,
                review_title=review.get("review_title", ""),
                background=review.get("background", ""),
                objective=review.get("objective", ""),
                selection_criteria=review.get("selection_criteria", ""),
                title=candidate.get("title", ""),
                abstract=candidate.get("abstract", ""),
                label=_map_manual_label(row.get("included", "False") or "False"),
                pub_year=pub_year,
                author=row.get("Author", "") or "",
            )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def convert_all(
    chen_dir: Path,
    splits: Optional[list[str]] = None,
    include_manual_search: bool = True,
    force: bool = False,
) -> dict[str, int]:
    """Extract (if needed) and convert every requested split to
    ``data/chen/processed/{split}.jsonl``. Skips a split whose output already
    exists unless ``force``. Returns ``{split: row_count}``.

    NOTE: existing ``data/chen/processed/*.jsonl`` files predate the
    ``candidate_id`` field entirely -- running this without ``force=True``
    (``convert-chen`` without ``--force``) will skip them via the resume-guard
    below, silently leaving old-format files with no ``candidate_id`` on disk.
    A ``--force`` re-run is required after the ``candidate_id`` change to
    regenerate output that has it."""
    dirs = ensure_extracted(chen_dir)
    out_dir = chen_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = splits if splits is not None else list(MAIN_SPLITS)
    counts: dict[str, int] = {}

    for split in wanted:
        if split not in MAIN_SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {list(MAIN_SPLITS)}")
        out_path = out_dir / f"{split}.jsonl"
        if out_path.exists() and not force:
            logger.info("chen[%s]: output exists, skipping (use force=True to rebuild)", split)
            continue
        csv_path = dirs["main"] / MAIN_SPLITS[split]
        n = 0

        def _counted(it, _split=split):
            nonlocal n
            seen_ids: set[str] = set()
            for rec in it:
                if rec.candidate_id in seen_ids:
                    raise ValueError(
                        f"chen[{_split}]: duplicate candidate_id {rec.candidate_id!r} "
                        "(the source CSV's own row-index column should be unique per "
                        "file -- this indicates a corrupted/hand-edited CSV)"
                    )
                seen_ids.add(rec.candidate_id)
                n += 1
                yield rec

        write_jsonl_atomic(out_path, _counted(iter_main_split(csv_path, split)))
        counts[split] = n
        logger.info("chen[%s]: wrote %d records -> %s", split, n, out_path)

    if include_manual_search:
        out_path = out_dir / "manual_search.jsonl"
        if out_path.exists() and not force:
            logger.info("chen[manual_search]: output exists, skipping (use force=True to rebuild)")
        else:
            csv_paths = sorted(dirs["manual_search"].glob("*.csv"))

            def _all_manual() -> Iterator[ExternalScreeningRecord]:
                for p in csv_paths:
                    yield from iter_manual_search(p)

            n = 0

            def _counted2(it):
                nonlocal n
                seen_ids: set[str] = set()
                for rec in it:
                    if rec.candidate_id in seen_ids:
                        raise ValueError(
                            f"chen[manual_search]: duplicate candidate_id "
                            f"{rec.candidate_id!r} (the source CSV's own row-index "
                            "column should be unique per file -- this indicates a "
                            "corrupted/hand-edited CSV)"
                        )
                    seen_ids.add(rec.candidate_id)
                    n += 1
                    yield rec

            write_jsonl_atomic(out_path, _counted2(_all_manual()))
            counts["manual_search"] = n
            logger.info("chen[manual_search]: wrote %d records -> %s", n, out_path)

    return counts


# ---------------------------------------------------------------------------
# Full-text-screening candidate pool (Task 2 part (b) equivalent for Chen)
# ---------------------------------------------------------------------------
_FULLTEXT_POOL_LABELS = {"included", "excluded_fulltext"}


def build_fulltext_pool(processed_dir: Path, split: str, force: bool = False) -> int:
    """Filter an already-converted split's ``{split}.jsonl`` (from
    :func:`convert_all`) down to the full-text-screening candidate pool --
    rows whose ``label`` is ``"included"`` or ``"excluded_fulltext"`` (an
    explicit allowlist, not a blocklist on ``"excluded_title_abstract"``, so a
    future/malformed label value can never be silently admitted).

    ``split == "manual_search"`` is invalid input: that split's label is a
    plain binary included/excluded flag with no title/abstract-vs-full-text
    distinction to pool on (see this module's docstring).

    Writes matching rows to ``processed_dir/{split}_fulltext.jsonl`` via
    :func:`~cochrane_bench.corpus.manifest.write_jsonl_atomic`. Streams the
    input line-by-line (plain JSON load) rather than materializing the whole
    split, since the largest split's converted JSONL can be ~1.3GB. Skips
    (returns 0) if the output already exists and ``force`` is not set. Returns
    the count of rows written."""
    if split == "manual_search":
        raise ValueError(
            "build_fulltext_pool: split='manual_search' is invalid -- that "
            "split's label is a plain included/excluded flag with no "
            "full-text-vs-title-abstract distinction to pool on"
        )

    in_path = processed_dir / f"{split}.jsonl"
    out_path = processed_dir / f"{split}_fulltext.jsonl"
    if out_path.exists() and not force:
        logger.info(
            "chen[%s]: fulltext pool already exists, skipping (use force=True to rebuild)",
            split,
        )
        return 0
    if not in_path.exists():
        raise FileNotFoundError(f"expected converted split at {in_path}; run convert-chen first")

    n = 0

    def _pool() -> Iterator[ExternalScreeningRecord]:
        nonlocal n
        with in_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                if data.get("label") in _FULLTEXT_POOL_LABELS:
                    n += 1
                    yield ExternalScreeningRecord(**data)

    write_jsonl_atomic(out_path, _pool())
    logger.info("chen[%s]: wrote %d fulltext-pool records -> %s", split, n, out_path)
    return n
