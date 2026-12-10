"""Zenodo-ready release bundle export/verify (issue #14).

The benchmark is deposited to Zenodo as **two separate records** -- one per
license tier -- because Zenodo allows one license per record and merging the
tiers into a single record would downgrade the redistributable ``cc-by``
slice to non-commercial. Everything in this module is pure and offline: it
only reads already-built gold/corpus/resolution files under a tier's
``tier_paths`` and writes a self-contained bundle directory. No network, no
gold-building, no scoring -- ``build-gold`` must already have been run.

ND-only mode writes a separate restricted bundle containing only manifest-ND
reviews, with no license grant, TERMS_OF_USE.txt and REVIEW_HASHES.jsonl.
The following rules describe public bundles; input and content exclusions also
apply to the restricted bundle.

Four content rules apply to every bundle, each enforced at a specific point
below (kept close to the code, not just documented here, so a future edit to
the wrong spot can't silently violate one):

1. **``task2_screening.jsonl`` is never exported, in either tier.** It embeds
   PubMed titles/abstracts fetched from NCBI (see ``tasks/screening.py``'s
   module docstring). Abstract copyright sits with each article's publisher,
   not with Cochrane, so it is not ours to redistribute under either
   bundle's licence. Enforced structurally: :data:`TASK_SPECS` below only
   ever names ``GOLD_FILES["task1"]``/``["task2"]``/``["task3"]`` --
   ``GOLD_FILES["task2_fulltext"]`` (the screening file) is never read, so it
   cannot leak into a bundle by omission-of-a-filter the way a denylist
   would. ``task2_search_screen.jsonl`` (PMIDs only) carries the same labels
   without the third-party text and IS exported.

2. **CC BY-NC-ND reviews are excluded from a bundle's gold.** ND forbids
   distributing adapted material, and a gold record excerpts and restructures
   the source review's prose, so it is an adaptation. Enforced in
   :func:`export_release`'s per-task loop: an ND-licensed pmcid's gold row is
   hashed into ``CHECKSUMS.json``'s ``records`` map (so a local rebuilder can
   still verify it byte-identical) but withheld from the exported
   ``gold/*.jsonl`` and instead summarized in ``EXCLUDED_ND.jsonl``. ND
   membership is read from the corpus manifest's ``license`` field (see
   :func:`_is_nd_license`) -- never a hard-coded PMCID list, so a future
   re-enumeration that adds/removes an ND review is picked up automatically.

3. **The ND filter always runs, even for ``cc-by``.** The ``cc-by`` tier
   currently has zero ND reviews (all 68 are plain ``CC BY``), but the rule
   is "no ND in any bundle" -- not "no ND in the NC bundle" -- so
   :func:`export_release` never special-cases the tier out of the check. A
   future re-enumeration could introduce a ``cc-by`` ND review and this
   module must catch it the same way.

4. **A missing or empty gold/manifest input fails loudly, before anything is
   written.** ``corpus/manifest.py``'s ``read_jsonl`` returns ``[]`` for a
   nonexistent path, so running ``export-release`` before ``build-gold`` (or
   before ``enumerate``) would otherwise silently produce a complete,
   well-formed, entirely EMPTY bundle -- this repo has already shipped
   exactly this failure class once (CLAUDE.md: PR #15 recovered 1,323 PMIDs
   that never reached gold because nothing failed loudly; PR #16 found it).
   Since this output goes to a public Zenodo deposit, that must be
   impossible: :func:`export_release` checks the corpus manifest and all
   five gold files and benchmark reviews up front and raises before
   creating the bundle directory.

Numeric and RoB gold are additional row tasks, keyed by row_id in records.
withheld_nd_rows[task] lists sorted ND row_ids, using the manifest license.
Search benchmark reads only reviews.jsonl and its listed labels/<PMCID>.jsonl,
validates PMCID path components, and preserves their bytes. RIS, summary.json,
the source README and primary-study full texts are never read or exported.
Its per-review hash is SHA-256 hex of UTF-8
`record_sha256(review_row_dict) + "\\n" + file_sha256(labels_file)`.
ND reviews are hashed but withheld from both benchmark outputs.
EXCLUDED_ND keeps gold_sha256 unchanged and optionally adds row_tasks[task] =
{"n_rows": int, "sha256": SHA-256 hex of UTF-8 "\\n".join(row hashes ordered
by row_id)}, and search_screen_benchmark_sha256 for reviews present there.
withheld_nd is the union of ND reviews from all parts. Missing/empty additional
inputs fail before output, following rule 4 for Task 1/2/3 (owner decision 2026-12-04).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Optional

from cochrane_bench.corpus.manifest import read_jsonl, read_manifest, write_jsonl
from cochrane_bench.corpus.policy import (
    EMPTY_CHARACTERISTICS_REVIEWS,
    EMPTY_REVIEWS,
    SUPERSEDED_REVIEW_VERSIONS,
)
from cochrane_bench.eval.scoring import _AGG_KEYS
from cochrane_bench.data_io.pmc_oa_client import is_nd_license as _is_nd_license
from cochrane_bench.hashing import canonical_record_json, record_sha256
from cochrane_bench.paths import tier_paths
from cochrane_bench.release.provenance import (
    CANARY, CORRECTION_FILES, PROVENANCE_FILES,
    prepare_provenance, provenance_readme, validate_provenance_destination,
    verify_provenance, write_provenance,
)
from cochrane_bench.schemas import (
    CorpusManifestEntry,
    NumericGoldRow,
    ReferenceResolution,
    RobGoldRow,
    Task1Gold,
    Task2Gold,
    Task3Gold,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES
from cochrane_bench.tasks.resolve_task2_pmids import compact_resolution_rows

# One (task key, gold filename, Pydantic model) triple per review-level task.
# Deliberately does not include GOLD_FILES["task2_fulltext"]
# ("task2_screening.jsonl") -- see rule 1 in the module docstring. This is
# allowlist together with ROW_TASK_SPECS for row-level gold below. Both
# export_release and verify_release iterate these tuples, keeping their
# file selection and record-key conventions consistent.
TASK_SPECS: tuple[tuple[str, str, type], ...] = (
    ("task1", GOLD_FILES["task1"], Task1Gold),
    ("task2", GOLD_FILES["task2"], Task2Gold),
    ("task3", GOLD_FILES["task3"], Task3Gold),
)

ROW_TASK_SPECS: tuple[tuple[str, str, type], ...] = (
    ("task3_numeric", GOLD_FILES["task3_numeric"], NumericGoldRow),
    ("task3_rob", GOLD_FILES["task3_rob"], RobGoldRow),
)

_BUILD_COMMANDS = {
    "task3_numeric": "build-numeric-gold",
    "task3_rob": "build-rob-gold",
    "search_screen_benchmark": "scripts/pubmed_search_recall/build_benchmark.py",
}


def _required_input(path: Path, tier: str, task: str, load):
    """Central missing/empty policy for release inputs, checked before output."""
    command = _BUILD_COMMANDS.get(task, "build-gold")
    hint = (
        f"export_release: tier {tier!r} input for task {task!r} "
        f"({path}) -- run `{command}` before `export-release`."
    )
    if not path.exists():
        raise FileNotFoundError("missing " + hint)
    rows = load()
    if not rows:
        raise ValueError("empty " + hint)
    return rows


def _benchmark_rows(
    directory: Path, duplicated_keys: Optional[set[str]] = None,
) -> list[tuple[dict, bytes]]:
    """Read only review metadata; preserve each original line's bytes."""
    path = directory / "reviews.jsonl"
    if not path.exists():
        return []
    rows = []
    seen = set()
    with path.open("rb") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            pmcid = row.get("pmcid")
            if not isinstance(pmcid, str) or not re.fullmatch(r"PMC\d+", pmcid):
                raise ValueError(f"invalid pmcid {pmcid!r} in {path}")
            if pmcid in seen:
                if duplicated_keys is None:
                    raise ValueError(f"duplicate pmcid {pmcid!r} in {path}")
                duplicated_keys.add(pmcid)
            seen.add(pmcid)
            rows.append((row, line))
    return rows


def _benchmark_hash(row: dict, labels: bytes) -> str:
    content = record_sha256(row) + "\n" + hashlib.sha256(labels).hexdigest()
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


_ND_TERMS_TEXT = """Terms of use

No license is granted for the files in this record. No Creative Commons license applies to them.

The source reviews were published in PubMed Central under CC BY-NC-ND. Cochrane and the individual review authors hold copyright in them. The files in this record are adapted from those reviews: they contain excerpted and restructured review text and labels derived from it. They are not offered under a Creative Commons license.

Access is limited to individuals whose access request has been approved. An approved individual may use the files only to peer review this benchmark and to verify its reported results.

Do not redistribute, publish or share the files or any part of them. Do not use them for any commercial purpose. Do not use them to train or fine-tune machine learning models.

Attribute each source review as listed in ATTRIBUTION.md.
"""


_LICENSE_TEXT = {
    "cc-by": (
        "Creative Commons Attribution 4.0 International (CC BY 4.0)\n"
        "\n"
        "This bundle's content is derived from Cochrane Reviews published in\n"
        "PubMed Central under CC BY 4.0. Cochrane and the individual review\n"
        "authors hold copyright in the original reviews; this benchmark\n"
        "project is not the licensor. This derived content (gold labels and\n"
        "excerpted/restructured text) is offered under the same licence, CC\n"
        "BY 4.0, as a choice of this project so downstream users get the\n"
        "same permissions as the source reviews. CC BY 4.0 requires\n"
        "attribution (see ATTRIBUTION.md) and an indication that this\n"
        "content is a derived/restructured extract rather than the\n"
        "original review text.\n"
        "\n"
        "Legal code: https://creativecommons.org/licenses/by/4.0/legalcode\n"
        "\n"
        "See ATTRIBUTION.md for the per-review attribution (original\n"
        "citation, Cochrane ID, license) this bundle's content requires.\n"
    ),
    "cc-by-nc": (
        "Creative Commons Attribution-NonCommercial 4.0 International\n"
        "(CC BY-NC 4.0)\n"
        "\n"
        "This bundle's content is derived from Cochrane Reviews published in\n"
        "PubMed Central under CC BY-NC 4.0 (or a compatible NC variant).\n"
        "Cochrane and the individual review authors hold copyright in the\n"
        "original reviews; this benchmark project is not the licensor. This\n"
        "derived content (gold labels and excerpted/restructured text) is\n"
        "offered under the same licence, CC BY-NC 4.0, as a choice of this\n"
        "project so downstream users get the same permissions as the source\n"
        "reviews. CC BY-NC 4.0 requires attribution (see ATTRIBUTION.md), an\n"
        "indication that this content is a derived/restructured extract\n"
        "rather than the original review text, and that use is\n"
        "non-commercial.\n"
        "\n"
        "Legal code: https://creativecommons.org/licenses/by-nc/4.0/legalcode\n"
        "\n"
        "See ATTRIBUTION.md for the per-review attribution (original\n"
        "citation, Cochrane ID, license) this bundle's content requires.\n"
        "\n"
        "Reviews originally licensed CC BY-NC-ND are NOT covered by this\n"
        "licence grant for this bundle's gold: ND forbids redistributing\n"
        "adapted material, and gold records are adaptations (excerpted,\n"
        "restructured review text). Those reviews are withheld from\n"
        "gold/*.jsonl -- see EXCLUDED_ND.jsonl.\n"
    ),
}


def _manifest_membership(path: Path) -> tuple[dict[str, CorpusManifestEntry], set[str]]:
    """Resolve manifest entries and ND membership with the last entry winning."""
    entries = {entry.pmcid: entry for entry in read_manifest(path)}
    return entries, {pmcid for pmcid, entry in entries.items() if _is_nd_license(entry.license)}


def _bundle_non_nd(path: Path, nd_pmcids: set[str]) -> set[str]:
    """Inspect JSONL using only LF boundaries, preserving Unicode separators."""
    if not path.exists():
        return set()
    non_nd = set()
    for line in path.read_bytes().split(b"\n"):
        if line.strip():
            pmcid = json.loads(line)["pmcid"]
            if pmcid not in nd_pmcids:
                non_nd.add(pmcid)
    return non_nd


def _prepare_nd_bundle(bundle_dir: Path) -> None:
    """Replace a previous ND bundle, refusing other non-empty destinations."""
    if bundle_dir.is_symlink() or (bundle_dir.exists() and not bundle_dir.is_dir()):
        raise ValueError(f"export_release: ND output must be a real directory: {bundle_dir}")
    if bundle_dir.exists():
        checksum_path = bundle_dir / "CHECKSUMS.json"
        previous_nd = False
        if checksum_path.is_file():
            try:
                checksums = json.loads(checksum_path.read_bytes())
                previous_nd = isinstance(checksums, dict) and checksums.get("nd_only") is True
            except (ValueError, UnicodeDecodeError):
                pass
        if previous_nd:
            shutil.rmtree(bundle_dir)
        elif any(bundle_dir.iterdir()):
            raise ValueError(f"export_release: non-empty ND output is not a previous ND bundle: {bundle_dir}")
    bundle_dir.mkdir(parents=True, exist_ok=True)


# canonical_record_json / record_sha256 used to be defined here; they now
# live in cochrane_bench.hashing (imported above and re-exported by this
# module's own name, so `from cochrane_bench.release.export import
# canonical_record_json, record_sha256` -- e.g. tests/test_release_export.py
# -- keeps working unchanged) because eval/ (gold-review verdict provenance)
# needed the same hashing and importing from release/ would be a layering
# violation (release/ is downstream of eval/+tasks/, not the reverse).


def file_sha256(path: Path) -> str:
    """sha256 hex digest of a file's raw bytes (for ``CHECKSUMS.json``'s
    ``files`` map -- whole-file integrity, independent of the per-record
    canonical hashing above)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_license(bundle_dir: Path, tier: str) -> None:
    (bundle_dir / "LICENSE.txt").write_text(_LICENSE_TEXT[tier], encoding="utf-8")


def _write_attribution(
    bundle_dir: Path, manifest_entries: list[CorpusManifestEntry], nd_only: bool = False,
) -> None:
    lines = [
        "# Attribution",
        "",
        ("Per-review attribution for this bundle, required by TERMS_OF_USE.txt. "
         if nd_only else
         "Per-review attribution for this bundle, required by the licence in LICENSE.txt. ")
        + "Attribute each row below as the original Cochrane "
        "Review it comes from, not as this benchmark.",
        "",
        "| PMCID | Cochrane ID | Citation | License |",
        "|---|---|---|---|",
    ]
    for entry in sorted(manifest_entries, key=lambda e: e.pmcid):
        lines.append(
            f"| {entry.pmcid} | {entry.cochrane_id or ''} | {entry.citation} | {entry.license} |"
        )
    (bundle_dir / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_readme(
    bundle_dir: Path,
    tier: str,
    counts_by_task: dict[str, int],
    kept_pmcids_by_task: dict[str, set[str]],
    withheld_by_task: dict[str, list[str]],
    withheld_nd_pmcids: list[str],
    manifest_pmcids: set[str],
    label_totals: dict[str, int],
) -> None:
    license_name = "CC BY 4.0" if tier == "cc-by" else "CC BY-NC 4.0"
    lines = [
        f"# Cochrane-bench {tier} release bundle",
        "",
        "Evaluation gold for systematic-review automation, derived from Cochrane "
        "reviews in PubMed Central. Each license tier is a separate Zenodo record.",
        f"This bundle is offered under {license_name}; see LICENSE.txt and "
        "ATTRIBUTION.md. Attribute the original review authors and identify this "
        "content as a derived, restructured extract.",
    ]
    if tier == "cc-by-nc":
        lines.append("Use must be noncommercial. ND source reviews are excluded "
                     "from this license grant.")
    lines += ["", "## Contents", ""]
    descriptions = {
        "task1": "objectives, eligibility criteria and search strategies",
        "task2": "included and excluded PMIDs and study mappings",
        "task3": "included studies, extraction schema and extracted values",
        "task3_numeric": "RevMan numeric extraction rows identified by row_id",
        "task3_rob": "RevMan risk-of-bias assessments identified by row_id",
    }
    for task, filename, _ in TASK_SPECS + ROW_TASK_SPECS:
        lines.append(f"- `gold/{filename}`: {descriptions.get(task, task)}.")
    lines += [
        "- `search_screen_benchmark/reviews.jsonl`: review metadata and pasteable PubMed queries.",
        "- `search_screen_benchmark/labels/<PMCID>.jsonl`: retrieved PMID labels and study mappings.",
        "- `corpus_manifest.jsonl`: bibliographic and license metadata for exported reviews.",
        "- `pmid_resolution.jsonl`: PMID resolution audit trail for exported reviews.",
        "- `EXCLUDED_ND.jsonl`: withheld review identifiers, bibliographic facts and hashes, without prose.",
        "- `LICENSE.txt`: license terms for this tier.",
        "- `ATTRIBUTION.md`: per-review source attribution.",
        "- `README.md`: contents, policies, counts and scoring guidance.",
        "- `CHECKSUMS.json`: file integrity hashes (excluding itself) and canonical record hashes, including ND.",
        *provenance_readme(tier),
        "",
        "## Counts",
        "",
        "| Part | Exported rows | Exported reviews | Withheld-ND reviews |",
        "|---|---:|---:|---:|",
    ]
    for task in counts_by_task:
        lines.append(
            f"| {task} | {counts_by_task[task]} | {len(kept_pmcids_by_task[task])} "
            f"| {len(set(withheld_by_task[task]))} |"
        )
    lines += ["", "Exported benchmark label totals (review-record pairs):",
              "", "| Label | Rows |", "|---|---:|"]
    lines += [f"| {label} | {count} |" for label, count in label_totals.items()]
    lines += [
        "",
        "## Exclusion policy",
        "",
        "Protocols and overviews are excluded in both tiers, as are non-review "
        "and excluded article types.",
        f"- Empty reviews (no included studies): {len(EMPTY_REVIEWS & manifest_pmcids)} reviews.",
        f"- Superseded versions of a review that has a newer version: {len(set(SUPERSEDED_REVIEW_VERSIONS) & manifest_pmcids)} reviews.",
        f"- Reviews whose Characteristics of studies tables are empty (Task 3 only): {len(EMPTY_CHARACTERISTICS_REVIEWS & manifest_pmcids)} reviews.",
        f"- CC BY-NC-ND: {len(withheld_nd_pmcids)} reviews withheld from every exported part.",
        "- Abstract text is never shipped: neither `task2_screening.jsonl` nor benchmark `ris/` is exported.",
        "- Benchmark `summary.json` and its source README are not exported.",
        "- Primary-study full texts are never shipped.",
        "",
        "## Hashes and local verification",
        "",
        "CHECKSUMS.json records Task 1/2/3 by PMCID and numeric/RoB by row_id. "
        "withheld_nd is the sorted union of withheld PMCIDs across parts; withheld_nd_rows maps each row task "
        "to its sorted withheld row_ids.",
        "A record hash is the SHA-256 hex digest of the UTF-8 bytes of the record's "
        "canonical JSON: keys sorted at every level, separators `,` and `:` with no "
        "whitespace, and non-ASCII characters written as-is rather than escaped. "
        "Numbers are written as in the JSON files of this bundle: integers without "
        "a decimal point, and other numbers in the shortest form that round-trips, "
        "always with a fraction or exponent (for example `1.0`, `0.25`, `1e-05`). "
        'Strings escape only `\\"`, `\\\\` and control characters (for example a '
        r"newline as `\n`); `/` and non-ASCII characters are not escaped. "
        "A file hash is the SHA-256 hex digest of the file's raw bytes.",
        "The per-review benchmark hash is the SHA-256 hex digest of the UTF-8 string "
        '`<record hash of the review\'s reviews.jsonl row>` + `"\\n"` + '
        '`<file hash of labels/<PMCID>.jsonl>`.',
        "EXCLUDED_ND.jsonl retains gold_sha256 for Task 1/2/3. When present, "
        "row_tasks[task] contains n_rows and sha256, the SHA-256 hex digest of the UTF-8 "
        'string formed by joining the row record hashes, ordered by row_id, with "\\n"; '
        "search_screen_benchmark_sha256 contains that review's benchmark hash.",
        "To check a downloaded bundle, compute the SHA-256 hex digest of each file's "
        "raw bytes and compare it with the `files` map of CHECKSUMS.json (which lists "
        "every file except CHECKSUMS.json itself); a missing or mismatched file is a failure.",
        "To verify a locally rebuilt copy, recompute each record's hash and compare: "
        "a mismatched, extra or missing record is a failure, but a withheld ND "
        "record that is absent from the rebuilt copy is not.",
        "",
        "## Scoring",
        "",
        "Task 1/2/3 are scored on the released population (ND reviews excluded). "
        "Aggregate metrics per task:",
    ]
    for task, _, _ in TASK_SPECS:
        lines.append(f"- {task}: " + ", ".join(f"`{key}`" for key in _AGG_KEYS[task]) + ".")
    lines += [
        "",
        "Numeric gold comes from review authors' RevMan data packages; "
        "RevMan-computed weights, effect estimates, confidence intervals and "
        "DTA sensitivity/specificity are not gold.",
        "Numeric scoring metrics include field_accuracy_exact, field_accuracy_rounded, "
        "row_accuracy_exact and row_accuracy_rounded, with micro and study_macro summaries.",
        "RoB gold contains review authors' assessments from RevMan data packages, "
        "not computed risk estimates.",
        "RoB scoring, with predictions keyed by row_id, reports per tool and overall judgement accuracy, "
        "answered accuracy, Cohen's kappa, review-macro accuracy and support ROUGE-L.",
        "Benchmark labels support search recall of included PMIDs and screening of "
        "the retrieved set. abstract_excluded is inferred: every retrieved record "
        "not reported by the review as included or fulltext_excluded. No benchmark "
        "scorer ships in this bundle.",
        "",
        "## Citation",
        "",
        "No Zenodo DOI exists yet. Once published, cite the Zenodo record of this bundle.",
    ]
    (bundle_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_nd_readme(
    bundle_dir: Path, tier: str, counts_by_task: dict[str, int],
    kept_pmcids_by_task: dict[str, set[str]], label_totals: dict[str, int],
) -> None:
    lines = [
        f"# Cochrane-bench {tier} ND restricted bundle",
        "",
        "No license is granted. No Creative Commons license applies. "
        "The terms in TERMS_OF_USE.txt apply to these excerpted and restructured "
        "Cochrane review texts and derived labels. Cochrane and the individual "
        "review authors hold copyright in the source CC BY-NC-ND reviews.",
        "Only individuals with an approved access request may use these files, "
        "solely to peer review this benchmark and verify its reported results. "
        "Do not redistribute, publish or share any part, use it commercially, "
        "or train or fine-tune machine learning models with it. "
        "Attribute each source review as listed in ATTRIBUTION.md.",
        "",
        "## Other tiers of the same benchmark",
        "",
        "This restricted bundle is a separate Zenodo record from the public tiers:",
        "- cc-by: 10.5281/zenodo.24822161.",
        "- cc-by-nc: 10.5281/zenodo.24822163.",
        "",
        "## Contents",
        "",
    ]
    descriptions = {
        "task1": "objectives, eligibility criteria and search strategies",
        "task2": "included and excluded PMIDs and study mappings",
        "task3": "included studies, extraction schema and extracted values",
        "task3_numeric": "RevMan numeric extraction rows identified by row_id",
        "task3_rob": "RevMan risk-of-bias assessments identified by row_id",
    }
    for task, filename, _ in TASK_SPECS + ROW_TASK_SPECS:
        lines.append(f"- `gold/{filename}`: {descriptions.get(task, task)}.")
    lines += [
        "- `search_screen_benchmark/reviews.jsonl`: review metadata and pasteable PubMed queries.",
        "- `search_screen_benchmark/labels/<PMCID>.jsonl`: retrieved PMID labels and study mappings.",
        "- `corpus_manifest.jsonl`: bibliographic and license metadata for exported reviews.",
        "- `pmid_resolution.jsonl`: PMID resolution audit trail for exported reviews.",
        "- `REVIEW_HASHES.jsonl`: review identifiers, bibliographic facts and hashes.",
        "- `TERMS_OF_USE.txt`: restricted access and use terms, with no license grant.",
        "- `ATTRIBUTION.md`: per-review source attribution.",
        "- `README.md`: contents, policies, counts and scoring guidance.",
        "- `CHECKSUMS.json`: file integrity hashes (excluding itself) and canonical record hashes.",
        *provenance_readme("cc-by-nc-nd"),
        "",
        "## Counts",
        "",
        "| Part | Exported rows | Exported reviews |",
        "|---|---:|---:|",
    ]
    for task, count in counts_by_task.items():
        lines.append(f"| {task} | {count} | {len(kept_pmcids_by_task[task])} |")
    lines += ["", "Exported benchmark label totals (review-record pairs):",
              "", "| Label | Rows |", "|---|---:|"]
    lines += [f"| {label} | {count} |" for label, count in label_totals.items()]
    lines += [
        "",
        "## Exclusion policy",
        "",
        "Only reviews whose corpus manifest license carries ND are included. "
        "Protocols, overviews, non-review and excluded article types, empty reviews "
        "and superseded versions are excluded from the benchmark; reviews with empty "
        "Characteristics tables are excluded from Task 3.",
        "Abstracts, RIS, benchmark summary.json and primary-study full texts are "
        "never shipped. task2_screening.jsonl is never exported.",
        "",
        "## Hashes and local verification",
        "",
        "CHECKSUMS.json records Task 1/2/3 and benchmark reviews by PMCID and "
        "numeric/RoB by row_id. Only ND keys are recorded; withheld_nd and each "
        "withheld_nd_rows list are empty.",
        "A record hash is the SHA-256 hex digest of the UTF-8 bytes of the record's "
        "canonical JSON: keys sorted at every level, separators `,` and `:` with no "
        "whitespace, and non-ASCII characters written as-is rather than escaped. "
        "Numbers are written as in the JSON files of this bundle: integers without "
        "a decimal point, and other numbers in the shortest form that round-trips, "
        "always with a fraction or exponent (for example `1.0`, `0.25`, `1e-05`). "
        'Strings escape only `\\"`, `\\\\` and control characters (for example a '
        r"newline as `\n`); `/` and non-ASCII characters are not escaped. "
        "A file hash is the SHA-256 hex digest of the file's raw bytes.",
        "The per-review benchmark hash is the SHA-256 hex digest of the UTF-8 string "
        '`<record hash of the review\'s reviews.jsonl row>` + `"\\n"` + '
        '`<file hash of labels/<PMCID>.jsonl>`.',
        "REVIEW_HASHES.jsonl retains gold_sha256 for Task 1/2/3. When present, "
        "row_tasks[task] contains n_rows and sha256, the SHA-256 hex digest of the UTF-8 "
        'string formed by joining the row record hashes, ordered by row_id, with "\\n"; '
        "search_screen_benchmark_sha256 contains that review's benchmark hash.",
        "Each record hash equals the hash recorded for the same withheld record "
        "in the public cc-by-nc record's CHECKSUMS.json and EXCLUDED_ND.jsonl.",
        "To check a downloaded bundle, compute the SHA-256 hex digest of each file's "
        "raw bytes and compare it with the files map of CHECKSUMS.json, which lists "
        "every file except itself; a missing or mismatched file is a failure.",
        "To verify a locally rebuilt copy, compare only manifest-ND records. "
        "A mismatched, extra or missing ND record is a failure, as is any non-ND "
        "record in this bundle.",
        "",
        "## Scoring",
        "",
        "Task 1/2/3 are scored on the released ND population. Aggregate metrics per task:",
    ]
    for task, _, _ in TASK_SPECS:
        lines.append(f"- {task}: " + ", ".join(f"`{key}`" for key in _AGG_KEYS[task]) + ".")
    lines += [
        "",
        "Numeric gold comes from review authors' RevMan data packages; "
        "RevMan-computed weights, effect estimates, confidence intervals and "
        "DTA sensitivity/specificity are not gold.",
        "Numeric scoring metrics include field_accuracy_exact, field_accuracy_rounded, "
        "row_accuracy_exact and row_accuracy_rounded, with micro and study_macro summaries.",
        "RoB gold contains review authors' assessments from RevMan data packages, "
        "not computed risk estimates.",
        "RoB scoring, with predictions keyed by row_id, reports per tool and overall judgement accuracy, "
        "answered accuracy, Cohen's kappa, review-macro accuracy and support ROUGE-L.",
        "Benchmark labels support search recall of included PMIDs and screening of "
        "the retrieved set. abstract_excluded is inferred: every retrieved record "
        "not reported by the review as included or fulltext_excluded. No benchmark "
        "scorer ships in this bundle.",
    ]
    (bundle_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_review_hashes(
    path: Path, pmcids: list[str], manifest_by_pmcid: dict,
    rows_by_task: dict, records_by_task: dict, benchmark_hashes: dict,
) -> None:
    """Write matching public/restricted ND review hash summaries."""
    with path.open("w", encoding="utf-8") as fh:
        for pmcid in pmcids:
            entry = manifest_by_pmcid[pmcid]
            row = {
                "pmcid": pmcid,
                "cochrane_id": entry.cochrane_id,
                "license": entry.license,
                "citation": entry.citation,
                "gold_sha256": {
                    task_key: records_by_task[task_key][pmcid]
                    for task_key, _, _ in TASK_SPECS
                    if pmcid in records_by_task[task_key]
                },
            }
            row_tasks = {}
            for task_key, _, _ in ROW_TASK_SPECS:
                review_rows = sorted(
                    (r for r in rows_by_task[task_key] if r.pmcid == pmcid),
                    key=lambda r: r.row_id,
                )
                if review_rows:
                    joined = "\n".join(records_by_task[task_key][r.row_id] for r in review_rows)
                    row_tasks[task_key] = {
                        "n_rows": len(review_rows),
                        "sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
                    }
            if row_tasks:
                row["row_tasks"] = row_tasks
            if pmcid in benchmark_hashes:
                row["search_screen_benchmark_sha256"] = benchmark_hashes[pmcid]
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def export_release(
    tier: str, out_dir: Path, root: Optional[Path] = None, nd_only: bool = False,
    corrections_root: Optional[Path] = None,
) -> dict:
    """Build a Zenodo-ready release bundle for one tier under
    ``<out_dir>/<tier>/`` from already-built gold. Pure, offline; raises
    ``ValueError`` for an unknown tier (via :func:`tier_paths`).
    With ``nd_only=True``, write only manifest-ND reviews under
    ``<out_dir>/<tier>-nd/`` with restricted terms and no license grant.
    An ND-only export with no ND input reviews raises before output.

    Raises ``FileNotFoundError``/``ValueError`` naming the tier and the
    offending path -- before creating any output -- if the corpus manifest or
    any of the five gold files or benchmark reviews is missing or empty
    (rule 4, module docstring), or a row's ``pmcid`` has no corresponding
    corpus-manifest entry (no
    attribution/ND status possible for it). Run `enumerate`/`fetch`/
    `build-gold` and the additional input builders first. Duplicate PMCID or
    row_id keys also raise ``ValueError`` naming the tier, task and file.
    Before writing the benchmark, replace its existing output directory, rejecting files and symlinks.

    Returns a summary dict: ``tier``, ``bundle_dir``, ``counts`` (kept rows
    per task, i.e. excluding withheld ND rows) and ``withheld_nd`` (sorted
    PMCID list). ND-only summaries also contain ``nd_only: True`` and
    have an empty ``withheld_nd`` list.
    """
    paths = tier_paths(tier, root)
    output_path = Path(out_dir) / (f"{tier}-nd" if nd_only else tier)
    bundle_dir = output_path.parent.resolve() / output_path.name if nd_only else output_path.resolve()
    source_dir = paths["gold"].parent.resolve()
    if bundle_dir.is_relative_to(source_dir) or source_dir.is_relative_to(bundle_dir):
        raise ValueError(f"export_release: output {bundle_dir} overlaps source {source_dir}")
    gold_dir = paths["gold"]
    manifest_path = paths["manifest"]

    # Rule 4 (module docstring): fail loudly, before writing anything, rather
    # than exporting a complete, well-formed, EMPTY bundle.
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"export_release: tier {tier!r} has no corpus manifest at "
            f"{manifest_path} -- run `enumerate` (and `fetch`) before "
            f"`export-release`."
        )

    rows_by_task: dict[str, list] = {}
    for task_key, filename, model_cls in TASK_SPECS + ROW_TASK_SPECS:
        gold_path = gold_dir / filename
        rows_by_task[task_key] = _required_input(
            gold_path, tier, task_key,
            lambda: read_jsonl(gold_path, model_cls),
        )
    benchmark_dir = gold_dir.parent / "search_screen_benchmark"
    benchmark_rows = _required_input(
        benchmark_dir / "reviews.jsonl", tier, "search_screen_benchmark",
        lambda: _benchmark_rows(benchmark_dir),
    )
    benchmark_hashes = {}
    benchmark_labels = {}
    benchmark_label_counts = {}
    for row, _ in benchmark_rows:
        pmcid = row["pmcid"]
        labels = (benchmark_dir / "labels" / f"{pmcid}.jsonl").read_bytes()
        lines = [line for line in labels.splitlines() if line.strip()]
        if "n_records" in row and len(lines) != row["n_records"]:
            raise ValueError(f"export_release: labels count disagrees with n_records for {pmcid}")
        counts = dict.fromkeys(("included", "fulltext_excluded", "abstract_excluded"), 0)
        for line in lines:
            try:
                label_row = json.loads(line)
            except (ValueError, UnicodeDecodeError) as exc:
                raise ValueError(f"export_release: invalid labels JSON for {pmcid}") from exc
            if (not isinstance(label_row, dict)
                    or not isinstance(label_row.get("label"), str)
                    or label_row["label"] not in counts):
                raise ValueError(f"export_release: invalid label for {pmcid}")
            counts[label_row["label"]] += 1
        benchmark_labels[pmcid] = labels
        benchmark_label_counts[pmcid] = counts
        benchmark_hashes[pmcid] = _benchmark_hash(row, labels)

    # Rule 2/3 (module docstring): ND membership from the manifest's raw
    # license field, computed unconditionally for every tier -- never
    # special-cased off for cc-by, even though it has none today.
    manifest_by_pmcid, nd_pmcids = _manifest_membership(manifest_path)

    # A gold row's pmcid must have a corpus-manifest entry -- fail loudly,
    # before any bundle file is written, rather than silently filtering it
    # out of `exported_manifest` below. A silently dropped pmcid has two
    # consequences: (1) `_write_attribution` is built from
    # `exported_manifest`, so that review's gold would ship in gold/*.jsonl
    # with NO attribution row, violating the CC BY/CC BY-NC attribution
    # requirement; (2) the ND filter above (`nd_pmcids`) is read from this
    # same manifest, so a pmcid with no manifest entry has unknown ND status
    # and could reach a bundle it should have been withheld from. This also
    # subsumes the "manifest present but empty" edge case: an empty
    # `manifest_by_pmcid` makes every gold pmcid missing here, so it is
    # caught by this same check rather than needing one of its own.
    all_gold_pmcids = {row.pmcid for rows in rows_by_task.values() for row in rows}
    all_gold_pmcids |= {row["pmcid"] for row, _ in benchmark_rows}
    missing_from_manifest = sorted(all_gold_pmcids - set(manifest_by_pmcid))
    if missing_from_manifest:
        raise ValueError(
            f"export_release: tier {tier!r} has gold row(s) for pmcid(s) "
            f"{missing_from_manifest} that are absent from the corpus "
            f"manifest ({manifest_path}) -- no attribution entry can be "
            "written for them and their ND status is unknown. Re-run "
            "`enumerate` (and `fetch`) so the manifest covers every gold "
            "pmcid before `export-release`."
        )

    if nd_only and not (all_gold_pmcids & nd_pmcids):
        raise ValueError(f"export_release: tier {tier!r} has no ND reviews in release inputs")

    provenance_files = prepare_provenance(
        paths, tier,
        all_gold_pmcids & nd_pmcids if nd_only else all_gold_pmcids - nd_pmcids,
        {row.pmcid: record_sha256(row.model_dump(mode="json")) for row in rows_by_task["task1"]},
        manifest_by_pmcid, "cc-by-nc-nd" if nd_only else tier, corrections_root,
    )

    validate_provenance_destination(bundle_dir)

    # Validate duplicate keys before replacing any previous bundle.
    for task_key, filename, _ in TASK_SPECS + ROW_TASK_SPECS:
        is_row_task = task_key in {spec[0] for spec in ROW_TASK_SPECS}
        seen = set()
        for row in rows_by_task[task_key]:
            key = row.row_id if is_row_task else row.pmcid
            if key in seen:
                raise ValueError(
                    f"export_release: duplicate {'row_id' if is_row_task else 'pmcid'} "
                    f"{key!r} in tier {tier!r} gold file for task {task_key!r} "
                    f"({gold_dir / filename})"
                )
            seen.add(key)
    benchmark_key = "search_screen_benchmark"
    benchmark_out = bundle_dir / benchmark_key
    if benchmark_out.is_symlink() or (benchmark_out.exists() and not benchmark_out.is_dir()):
        raise ValueError(f"export_release: benchmark output must be a real directory: {benchmark_out}")
    resolutions = compact_resolution_rows(read_jsonl(paths["pmid_resolution_cache"], ReferenceResolution))
    if nd_only:
        _prepare_nd_bundle(bundle_dir)

    bundle_gold_dir = bundle_dir / "gold"
    bundle_gold_dir.mkdir(parents=True, exist_ok=True)

    written_files: list[str] = []
    withheld_nd_rows: dict[str, list[str]] = {}
    records_by_task: dict[str, dict[str, str]] = {}
    kept_pmcids_by_task: dict[str, set[str]] = {}
    withheld_by_task: dict[str, list[str]] = {}
    counts_by_task: dict[str, int] = {}

    for task_key, filename, model_cls in TASK_SPECS + ROW_TASK_SPECS:
        rows = rows_by_task[task_key]
        hashes: dict[str, str] = {}
        kept = []
        withheld: list[str] = []
        is_row_task = task_key in {spec[0] for spec in ROW_TASK_SPECS}
        withheld_keys = []
        seen = set()
        for row in rows:
            key = row.row_id if is_row_task else row.pmcid
            if key in seen:
                # A checksum manifest silently overwriting a duplicate is the
                # wrong failure mode. Review tasks require unique PMCIDs;
                # row tasks require unique row_ids, even for ND records.
                raise ValueError(
                    f"export_release: duplicate {'row_id' if is_row_task else 'pmcid'} "
                    f"{key!r} in tier {tier!r} gold file for task {task_key!r} "
                    f"({gold_dir / filename})"
                )
            seen.add(key)
            if nd_only and row.pmcid not in nd_pmcids:
                continue
            record_hash = record_sha256(row.model_dump(mode="json"))
            hashes[key] = record_hash
            if row.pmcid in nd_pmcids and not nd_only:
                # Rule 2: hashed into CHECKSUMS.json (below) but withheld
                # from the exported gold/*.jsonl written here.
                withheld.append(row.pmcid)
                withheld_keys.append(key)
            else:
                kept.append(row)
        write_jsonl(bundle_gold_dir / filename, kept)
        written_files.append(f"gold/{filename}")
        if is_row_task:
            withheld_nd_rows[task_key] = sorted(withheld_keys)
        records_by_task[task_key] = hashes
        kept_pmcids_by_task[task_key] = {r.pmcid for r in kept}
        withheld_by_task[task_key] = withheld
        counts_by_task[task_key] = len(kept)

    kept_benchmark = [(row, line) for row, line in benchmark_rows if (row["pmcid"] in nd_pmcids) == nd_only]
    if benchmark_out.is_dir():
        shutil.rmtree(benchmark_out)
    (benchmark_out / "labels").mkdir(parents=True, exist_ok=True)
    (benchmark_out / "reviews.jsonl").write_bytes(b"".join(line for _, line in kept_benchmark))
    written_files.append(f"{benchmark_key}/reviews.jsonl")
    label_totals = dict.fromkeys(("included", "fulltext_excluded", "abstract_excluded"), 0)
    for row, _ in kept_benchmark:
        pmcid = row["pmcid"]
        relative = f"{benchmark_key}/labels/{pmcid}.jsonl"
        labels = benchmark_labels[pmcid]
        (bundle_dir / relative).write_bytes(labels)
        written_files.append(relative)
        for label, count in benchmark_label_counts[pmcid].items():
            label_totals[label] += count
    records_by_task[benchmark_key] = (
        {key: value for key, value in benchmark_hashes.items() if key in nd_pmcids}
        if nd_only else benchmark_hashes
    )
    kept_pmcids_by_task[benchmark_key] = {row["pmcid"] for row, _ in kept_benchmark}
    withheld_by_task[benchmark_key] = [] if nd_only else sorted(set(benchmark_hashes) & nd_pmcids)
    counts_by_task[benchmark_key] = len(kept_benchmark)

    exported_pmcids: set[str] = set()
    for pmcids in kept_pmcids_by_task.values():
        exported_pmcids |= pmcids
    withheld_nd_pmcids = sorted(
        {pmcid for withheld in withheld_by_task.values() for pmcid in withheld}
    )

    # Restrict attribution and metadata to exported reviews in either mode.
    # The missing-from-manifest check above guarantees every entry exists.
    exported_manifest = [manifest_by_pmcid[pmcid] for pmcid in sorted(exported_pmcids)]
    write_jsonl(bundle_dir / "corpus_manifest.jsonl", exported_manifest)

    # pmid_resolution.jsonl: same PMCID restriction. Rows are first compacted
    # to one per reference (compact_resolution_rows, first-seen order
    # preserved, not re-sorted) so an uncompacted source cache file (e.g.
    # left behind by a normal-mode `resolve-task2-pmids` run predating
    # end-of-run compaction) never ships duplicate rows in a bundle.
    exported_resolutions = [r for r in resolutions if r.pmcid in exported_pmcids]
    write_jsonl(bundle_dir / "pmid_resolution.jsonl", exported_resolutions)

    # The public withheld list and restricted exported list use identical
    # review summaries so recipients can compare them line by line.
    hash_filename = "REVIEW_HASHES.jsonl" if nd_only else "EXCLUDED_ND.jsonl"
    _write_review_hashes(
        bundle_dir / hash_filename,
        sorted(exported_pmcids) if nd_only else withheld_nd_pmcids,
        manifest_by_pmcid, rows_by_task, records_by_task, benchmark_hashes,
    )

    if nd_only:
        (bundle_dir / "TERMS_OF_USE.txt").write_text(_ND_TERMS_TEXT, encoding="utf-8")
        _write_nd_readme(
            bundle_dir, tier, counts_by_task, kept_pmcids_by_task, label_totals,
        )
    else:
        _write_license(bundle_dir, tier)
        _write_readme(
            bundle_dir, tier, counts_by_task, kept_pmcids_by_task, withheld_by_task,
            withheld_nd_pmcids, set(manifest_by_pmcid), label_totals,
        )
    _write_attribution(bundle_dir, exported_manifest, nd_only=nd_only)
    written_files.extend([
        "corpus_manifest.jsonl", "pmid_resolution.jsonl", hash_filename,
        "TERMS_OF_USE.txt" if nd_only else "LICENSE.txt", "ATTRIBUTION.md", "README.md",
    ])
    written_files.extend(write_provenance(bundle_dir, provenance_files))

    # CHECKSUMS.json is computed LAST, over every other file just written --
    # it can't hash itself, and doing this last means every other file on
    # disk is in its final state before its checksum is captured.
    files_hashes = {rel: file_sha256(bundle_dir / rel) for rel in written_files}
    checksums = {
        "_canary": CANARY,
        "tier": tier,
        "files": files_hashes,
        "records": records_by_task,
        "withheld_nd": withheld_nd_pmcids,
        "withheld_nd_rows": withheld_nd_rows,
    }
    if nd_only:
        checksums["nd_only"] = True
    (bundle_dir / "CHECKSUMS.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8"
    )

    result = {
        "tier": tier,
        "bundle_dir": str(bundle_dir),
        "counts": counts_by_task,
        "withheld_nd": withheld_nd_pmcids,
    }
    if nd_only:
        result["nd_only"] = True
    return result


def verify_release(bundle_dir: Path, tier: str, root: Optional[Path] = None) -> dict:
    """Offline verification of a release bundle against the tier's CURRENT
    local gold. Recomputes record hashes from ``data/processed/{tier}/gold``
    (via :func:`canonical_record_json`, so the arithmetic is byte-for-byte
    the same as :func:`export_release` used) and file hashes from the bundle
    itself, then reports both against ``<bundle_dir>/CHECKSUMS.json``.

    In ND-only bundles, compare only manifest-ND local rows and report any
    non-ND checksum key or exported row in ``non_nd``. Missing ND rows are
    failures, never ``missing_withheld_nd``.

    In normal bundles, ND handling is not special-cased in the comparison:
    ``CHECKSUMS.json["records"]`` already carries a hash for every gold row
    INCLUDING withheld-ND ones (see :func:`export_release`), and a local gold
    rebuild (``build-gold``) always contains ND rows too -- ND filtering only
    happens at export time, never at gold-build time. So a consumer who has
    rebuilt the tier's gold locally sees withheld ND rows come back
    ``matched`` automatically, through the same comparison as every other
    row. A consumer who has NOT rebuilt an ND review's gold locally (expected
    and fine -- see CLAUDE.md's ND rule) sees it as ``missing_withheld_nd``
    rather than ``missing``: this is the ONE place a missing pmcid is
    legitimate. Any other missing pmcid means the local gold does not cover
    what the bundle claims and is reported in ``missing``, which -- unlike
    ``missing_withheld_nd`` -- is a verification failure.

    Returns a structured dict (``tier``, ``bundle_dir``, ``tasks`` --
    per-part PMCID or row_id lists keyed ``matched``/``mismatched``/``missing``/
    ``missing_withheld_nd``/``extra``/``non_nd``, where ``missing`` is a failure and
    ``missing_withheld_nd`` is expected/informational -- ``files`` --
    per-relative-path bundle-integrity status -- and ``withheld_nd`` passed
    through from the bundle's own checksums, plus the ``nd_only`` flag). Does not print; the CLI command
    renders this and must fail (non-zero exit) on any non-empty
    ``mismatched``, ``extra``, ``missing``, or ``non_nd`` -- never on
    ``missing_withheld_nd`` alone.
    """
    bundle_dir = Path(bundle_dir)
    checksums = json.loads((bundle_dir / "CHECKSUMS.json").read_text(encoding="utf-8"))

    paths = tier_paths(tier, root)
    gold_dir = paths["gold"]
    nd_only = checksums.get("nd_only") is True
    nd_pmcids = _manifest_membership(paths["manifest"])[1]

    tasks: dict[str, dict[str, list[str]]] = {}
    specs = TASK_SPECS + ROW_TASK_SPECS + (("search_screen_benchmark", "", None),)
    for task_key, filename, model_cls in specs:
        has_files = any(
            rel.startswith("search_screen_benchmark/") if task_key == "search_screen_benchmark"
            else rel == f"gold/{filename}"
            for rel in checksums.get("files", {})
        )
        if (not nd_only and task_key not in {spec[0] for spec in TASK_SPECS}
                and task_key not in checksums.get("records", {}) and not has_files):
            continue
        duplicated_keys: set[str] = set()
        non_nd: set[str] = set()
        non_nd_local_keys: set[str] = set()
        seen = set()
        is_row_task = task_key in {spec[0] for spec in ROW_TASK_SPECS}
        if task_key == "search_screen_benchmark":
            directory = gold_dir.parent / task_key
            local_hashes = {}
            for row, _ in _benchmark_rows(directory, duplicated_keys):
                if nd_only and row["pmcid"] not in nd_pmcids:
                    non_nd_local_keys.add(row["pmcid"])
                    continue
                labels = directory / "labels" / f"{row['pmcid']}.jsonl"
                local_hashes[row["pmcid"]] = (
                    _benchmark_hash(row, labels.read_bytes()) if labels.exists() else None
                )
        else:
            local_rows = read_jsonl(gold_dir / filename, model_cls)
            local_hashes = {}
            for row in local_rows:
                key = row.row_id if is_row_task else row.pmcid
                if key in seen and (not nd_only or row.pmcid in nd_pmcids):
                    duplicated_keys.add(key)
                seen.add(key)
                if nd_only and row.pmcid not in nd_pmcids:
                    non_nd_local_keys.add(key)
                    continue
                local_hashes[key] = record_sha256(row.model_dump(mode="json"))
        recorded_hashes: dict[str, str] = checksums.get("records", {}).get(task_key, {})
        withheld_nd_pmcids = set(
            checksums.get("withheld_nd_rows", {}).get(task_key, [])
            if is_row_task else checksums.get("withheld_nd", [])
        )

        if nd_only:
            non_nd.update(set(recorded_hashes) & non_nd_local_keys)
            if not is_row_task:
                non_nd.update(set(recorded_hashes) - nd_pmcids)
            # Inspect actual exported rows even when their file hashes were updated.
            exported_path = (
                bundle_dir / task_key / "reviews.jsonl"
                if task_key == "search_screen_benchmark"
                else bundle_dir / "gold" / filename
            )
            non_nd.update(_bundle_non_nd(exported_path, nd_pmcids))
            duplicated_keys -= non_nd_local_keys - set(local_hashes)

        matched: list[str] = []
        mismatched: list[str] = list(duplicated_keys)
        missing: list[str] = []
        missing_withheld_nd: list[str] = []
        for pmcid, expected_hash in recorded_hashes.items():
            local_hash = local_hashes.get(pmcid)
            if pmcid in non_nd or pmcid in duplicated_keys:
                continue
            if local_hash is None:
                if not nd_only and pmcid in withheld_nd_pmcids:
                    # Legitimate: the consumer has not rebuilt this ND
                    # review's gold locally -- expected, not a failure.
                    missing_withheld_nd.append(pmcid)
                else:
                    # The local gold does not cover a pmcid the bundle
                    # claims -- a real verification failure.
                    missing.append(pmcid)
            elif local_hash == expected_hash:
                matched.append(pmcid)
            else:
                mismatched.append(pmcid)
        extra = [pmcid for pmcid in local_hashes if pmcid not in recorded_hashes]

        nd_present = set()
        if task_key == "search_screen_benchmark":
            directory = bundle_dir / task_key
            exported_rows = []
            for row, _ in _benchmark_rows(directory):
                labels = directory / "labels" / f"{row['pmcid']}.jsonl"
                exported_rows.append((row["pmcid"], row["pmcid"],
                                      _benchmark_hash(row, labels.read_bytes()) if labels.is_file() else None))
        else:
            exported_rows = [
                (row.row_id if is_row_task else row.pmcid, row.pmcid,
                 record_sha256(row.model_dump(mode="json")))
                for row in read_jsonl(bundle_dir / "gold" / filename, model_cls)
            ]
        for key, pmcid, actual_hash in exported_rows:
            if not nd_only and pmcid in nd_pmcids | set(checksums.get("withheld_nd", [])):
                nd_present.add(key)
            if key not in recorded_hashes:
                extra.append(key)
            elif actual_hash != recorded_hashes[key]:
                mismatched.append(key)

        tasks[task_key] = {
            "matched": sorted(matched),
            "mismatched": sorted(set(mismatched)),
            "missing": sorted(missing),
            "missing_withheld_nd": sorted(missing_withheld_nd),
            "extra": sorted(set(extra)),
            "non_nd": sorted(non_nd),
            "nd_present": sorted(nd_present),
        }

    if nd_only:
        non_nd = set()
        for filename in ("corpus_manifest.jsonl", "pmid_resolution.jsonl", "REVIEW_HASHES.jsonl"):
            non_nd.update(_bundle_non_nd(bundle_dir / filename, nd_pmcids))
        labels_dir = bundle_dir / "search_screen_benchmark" / "labels"
        if labels_dir.is_dir():
            non_nd.update(
                path.stem for path in labels_dir.iterdir()
                if path.is_file() and path.suffix == ".jsonl" and path.stem not in nd_pmcids
            )
        tasks["bundle_metadata"] = {
            "matched": [], "mismatched": [], "missing": [],
            "missing_withheld_nd": [], "extra": [], "non_nd": sorted(non_nd), "nd_present": [],
        }

    exported_pmcids = {
        json.loads(line)["pmcid"]
        for line in (bundle_dir / "corpus_manifest.jsonl").read_bytes().split(b"\n")
        if line.strip()
    }
    tasks["provenance"] = verify_provenance(
        bundle_dir, nd_pmcids, nd_only, exported_pmcids,
        set(checksums.get("withheld_nd", [])), "cc-by-nc-nd" if nd_only else tier,
    )

    # Bundle-file integrity: does the bundle on disk still match what
    # CHECKSUMS.json recorded at export time (catches hand-edits/corruption
    # of the bundle itself, independent of whether local gold has drifted).
    files: dict[str, dict[str, str]] = {}
    for rel_path, expected_hash in checksums.get("files", {}).items():
        file_path = bundle_dir / rel_path
        if not file_path.exists():
            files[rel_path] = {"status": "missing"}
        else:
            actual_hash = file_sha256(file_path)
            files[rel_path] = {"status": "matched" if actual_hash == expected_hash else "mismatched"}
    for path in bundle_dir.rglob("*"):
        if path.is_file():
            relative = path.relative_to(bundle_dir).as_posix()
            if relative != "CHECKSUMS.json" and relative not in checksums.get("files", {}):
                files[relative] = {"status": "unlisted"}
    license_class = "cc-by-nc-nd" if nd_only else tier
    required = [f"provenance/{name}" for name in PROVENANCE_FILES]
    required += [f"corrections/{license_class}/{name}" for name in CORRECTION_FILES]
    for relative in required:
        if relative not in checksums.get("files", {}):
            files[relative] = {"status": "not_listed"}

    return {
        "tier": tier,
        "bundle_dir": str(bundle_dir),
        "tasks": tasks,
        "files": files,
        "withheld_nd": checksums.get("withheld_nd", []),
        "nd_only": nd_only,
    }
