"""Offline parse + join for a RevMan "data package" zip.

2024-2026-era Cochrane reviews externalize their included/excluded study
reference lists (author/title/journal/year/DOI, occasionally an embedded
PubMed id) to PMC "Supplementary Material" instead of carrying them in the
JATS ref-list -- so ``cochrane_xml.py``'s ref-list parser finds nothing for
them. The externalized data lives in a RevMan-generated
``{CD}-SUP-NN-dataPackage.zip`` (fetched by
``data_io/pmc_cloud_client.fetch_data_package``), which this module parses
and joins to the review's already-parsed Characteristics-of-studies rows.

This stage is deliberately independent of ``ReviewDocument`` /
``parse_review_xml`` / ``reparse_one`` -- it never triggers a corpus reparse,
and it never resolves a PMID itself (a later, separate, network-backed stage
does that, reading this module's output). Everything here is pure,
offline, and operates on already-downloaded bytes.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from typing import Optional

from cochrane_bench.schemas import (
    CharacteristicsRow,
    PackageReferenceEvidence,
    PackageStudyEvidence,
    ReviewDocument,
    Task2Evidence,
)
from cochrane_bench.text_utils import extract_year, study_key

# ---------------------------------------------------------------------------
# DOI normalization
# ---------------------------------------------------------------------------
_DOI_URL_PREFIX_RE = re.compile(r"^https?://(dx\.)?doi\.org/", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_doi(raw: str) -> str:
    """Normalize a DOI string for reliable equality/lookup.

    Strips a leading ``https://doi.org/`` (or ``http://dx.doi.org/``) URL
    prefix, removes internal whitespace (the real fixture data has one:
    ``"10.1016/ S2213-2600(21)00022-9"``, a stray space that would otherwise
    break every downstream comparison), and lowercases.
    """
    text = _DOI_URL_PREFIX_RE.sub("", raw.strip())
    text = _WHITESPACE_RE.sub("", text)
    return text.lower()


# ---------------------------------------------------------------------------
# Zip member lookup (glob by suffix -- the CD-id prefix varies per review)
# ---------------------------------------------------------------------------
def _find_study_data_member(names: list[str], suffix: str) -> Optional[str]:
    """Find a member under a ``*-study-data/`` directory whose filename ends
    with ``suffix`` (case-insensitive). Never hardcodes a CD id."""
    suffix_low = suffix.lower()
    matches = [
        n
        for n in names
        if n.lower().endswith(suffix_low) and "-study-data/" in n.replace("\\", "/").lower()
    ]
    return matches[0] if matches else None


# ---------------------------------------------------------------------------
# Included side: {CD}-study-data/{CD}.json ("studies" array), else
# {CD}-study-data/{CD}-included.ris fallback.
# ---------------------------------------------------------------------------
def _split_authors(raw: str) -> list[str]:
    """``"Adriaens K, Van Gucht D, Declerck P"`` -> one entry per author."""
    return [a.strip() for a in raw.split(",") if a.strip()]


def _study_crs_id(raw_study: dict) -> Optional[str]:
    for ident in raw_study.get("identifiers") or []:
        if ident.get("name") == "CRS" and ident.get("value"):
            return str(ident["value"])
    return None


def _reference_from_json(raw_ref: dict) -> PackageReferenceEvidence:
    authors_raw = raw_ref.get("authors")
    authors = _split_authors(authors_raw) if isinstance(authors_raw, str) else []

    doi: Optional[str] = None
    embedded_pubmed_raw: Optional[str] = None
    crs_id: Optional[str] = None
    for ident in raw_ref.get("identifiers") or []:
        name = ident.get("name")
        value = ident.get("value")
        if not value:
            continue
        if name in ("DOI", "doi"):
            doi = normalize_doi(str(value))
        elif name == "PUBMED":
            # Verbatim, unverified -- see PackageReferenceEvidence docstring.
            embedded_pubmed_raw = str(value)
        elif name == "CRS":
            crs_id = str(value)

    parts = [str(raw_ref.get(k)) for k in ("authors", "title", "source") if raw_ref.get(k)]

    return PackageReferenceEvidence(
        crs_id=crs_id,
        reference_type=str(raw_ref.get("reference-type") or ""),
        primary=bool(raw_ref.get("primary", False)),
        authors=authors,
        title=str(raw_ref.get("title") or ""),
        source=str(raw_ref.get("source") or ""),
        pub_year=extract_year(str(raw_ref.get("publication-date") or "")),
        volume=str(raw_ref.get("volume") or ""),
        issue=str(raw_ref.get("issue") or ""),
        pages=str(raw_ref.get("pages") or ""),
        doi=doi,
        embedded_pubmed_raw=embedded_pubmed_raw,
        raw_citation=". ".join(parts),
    )


def _study_from_json(raw_study: dict) -> PackageStudyEvidence:
    name = raw_study["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("study entry has no usable 'name'")
    references = [_reference_from_json(r) for r in (raw_study.get("references") or [])]
    return PackageStudyEvidence(
        study_id=name,
        kind="included",
        crs_id=_study_crs_id(raw_study),
        references=references,
    )


def _parse_included_json(
    zf: zipfile.ZipFile, json_member: str
) -> tuple[Optional[list[PackageStudyEvidence]], list[str]]:
    """Returns ``(studies, warnings)``; ``studies`` is ``None`` if the JSON
    itself could not be used at all (caller falls back to RIS)."""
    warnings: list[str] = []
    try:
        data = json.loads(zf.read(json_member).decode("utf-8-sig"))
        studies_field = data["studies"]
        if not isinstance(studies_field, list):
            raise ValueError("'studies' is not a list")
    except Exception as exc:  # whole-file fallback only -- see module docstring
        warnings.append(f"could not read {json_member} ({exc}); falling back to *-included.ris")
        return None, warnings

    out: list[PackageStudyEvidence] = []
    for i, raw_study in enumerate(studies_field):
        try:
            out.append(_study_from_json(raw_study))
        except Exception as exc:
            label = raw_study.get("name") if isinstance(raw_study, dict) else f"index {i}"
            # A single malformed study is skipped with a warning -- it must
            # never take the other (likely hundreds of) good studies with it.
            warnings.append(f"skipped malformed study {label!r} in {json_member}: {exc}")
    return out, warnings


def _parse_included(
    zf: zipfile.ZipFile, names: list[str]
) -> tuple[list[PackageStudyEvidence], list[str]]:
    warnings: list[str] = []
    json_member = _find_study_data_member(names, ".json")
    if json_member is not None:
        studies, json_warnings = _parse_included_json(zf, json_member)
        warnings.extend(json_warnings)
        if studies is not None:
            return studies, warnings
    else:
        warnings.append("no *-study-data/*.json member found; falling back to *-included.ris")

    ris_member = _find_study_data_member(names, "-included.ris")
    if ris_member is None:
        warnings.append("no *-study-data/*-included.ris member found either; no included studies parsed")
        return [], warnings
    text = zf.read(ris_member).decode("utf-8-sig")
    return _group_ris_records(_parse_ris(text), kind="included"), warnings


# ---------------------------------------------------------------------------
# Excluded side: {CD}-study-data/{CD}-excluded.ris (flat RIS, grouped by NS)
# ---------------------------------------------------------------------------
_RIS_LINE_RE = re.compile(r"^([A-Za-z0-9]{2})\s{2}-\s?(.*)$")


def _parse_ris(text: str) -> list[dict]:
    """Minimal stdlib RIS reader for the shape RevMan exports: blank-line
    (or ``ER``-tag) separated records, repeated ``AU`` lines accumulate into
    a list, unknown tags are ignored. Not a general-purpose RIS parser --
    just enough for this repo's fixtures. Caller must decode with
    ``utf-8-sig`` first: these files start with a UTF-8 BOM."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    records: list[dict] = []
    current: dict = {}
    for raw_line in normalized.split("\n"):
        line = raw_line.rstrip()
        if not line.strip():
            if current:
                records.append(current)
                current = {}
            continue
        m = _RIS_LINE_RE.match(line)
        if not m:
            continue  # malformed/unknown line -- ignore rather than fail the whole record
        tag, value = m.group(1).upper(), m.group(2).strip()
        if tag == "AU":
            current.setdefault("AU", []).append(value)
        else:
            current[tag] = value
        if tag == "ER":
            records.append(current)
            current = {}
    if current:
        records.append(current)
    return records


def _normalize_crs(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = str(value).strip()
    if text.upper().startswith("CRS "):
        text = text[4:].strip()
    return text or None


def _join_pages(sp: Optional[str], ep: Optional[str]) -> str:
    sp = str(sp).strip() if sp else ""
    ep = str(ep).strip() if ep else ""
    if sp and ep:
        return f"{sp}-{ep}"
    return sp or ep


# Public alias -- data_io/jats_reference_evidence.py needs the exact same
# first-page/last-page join rule and must not duplicate the logic.
join_pages = _join_pages


def _reference_from_ris(rec: dict) -> PackageReferenceEvidence:
    authors = rec.get("AU") or []
    doi = normalize_doi(rec["DO"]) if rec.get("DO") else None
    parts = [", ".join(authors)] if authors else []
    if rec.get("TI"):
        parts.append(str(rec["TI"]))
    if rec.get("JF"):
        parts.append(str(rec["JF"]))
    return PackageReferenceEvidence(
        crs_id=_normalize_crs(rec.get("C3")),
        reference_type=str(rec.get("TY", "")),
        primary=False,
        authors=list(authors),
        title=str(rec.get("TI", "")),
        source=str(rec.get("JF", "")),
        pub_year=extract_year(str(rec.get("DA", ""))),
        volume=str(rec.get("VL", "")),
        issue=str(rec.get("IS", "")),
        pages=_join_pages(rec.get("SP"), rec.get("EP")),
        doi=doi,
        embedded_pubmed_raw=None,  # RIS has no PUBMED-identifier tag in this export
        raw_citation=". ".join(parts),
    )


def _group_ris_records(records: list[dict], kind: str) -> list[PackageStudyEvidence]:
    """Group flat RIS entries by their ``NS`` tag (the Cochrane study label)
    into one ``PackageStudyEvidence`` per unique value, preserving first-seen
    order. A study can have more than one excluded reference -- rare but
    real (e.g. ``Al-Delaimy 2015`` has 2 in the CD010216 fixture)."""
    order: list[str] = []
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        ns = rec.get("NS")
        if not ns:
            continue  # no study grouping key -- nothing to attach this reference to
        ns = str(ns).strip()
        if ns not in grouped:
            grouped[ns] = []
            order.append(ns)
        grouped[ns].append(rec)

    studies: list[PackageStudyEvidence] = []
    for ns in order:
        recs = grouped[ns]
        exclusion_reason = next((str(r["N1"]) for r in recs if r.get("N1")), "")
        crs_id = next((_normalize_crs(r.get("C3")) for r in recs if r.get("C3")), None)
        studies.append(
            PackageStudyEvidence(
                study_id=ns,
                kind=kind,
                crs_id=crs_id,
                exclusion_reason=exclusion_reason,
                references=[_reference_from_ris(rec) for rec in recs],
            )
        )
    return studies


def _parse_excluded(
    zf: zipfile.ZipFile, names: list[str]
) -> tuple[list[PackageStudyEvidence], list[str]]:
    warnings: list[str] = []
    ris_member = _find_study_data_member(names, "-excluded.ris")
    if ris_member is None:
        warnings.append("no *-study-data/*-excluded.ris member found; no excluded studies parsed")
        return [], warnings
    text = zf.read(ris_member).decode("utf-8-sig")
    return _group_ris_records(_parse_ris(text), kind="excluded"), warnings


def is_characteristics_derived_only(review: ReviewDocument) -> bool:
    """True when it is safe for `build-task2-evidence` (and, downstream,
    ``tasks/search_screen.build_task2_gold``) to attach data-package/
    resolution evidence to ``review`` without risking clobbering real,
    ref-list-derived data.

    A review qualifies only if it never had a categorized excluded-studies
    ref-list (``excluded_studies == []``) AND its ``included_studies`` is
    either empty or entirely the product of
    ``cochrane_xml.derive_included_from_characteristics`` -- which is
    recognizable because that salvage only ever sets ``study_id`` and leaves
    ``pmids``/``dois`` empty on every entry. This must never be true for a
    review that already carries native PMID/DOI data, even if a data-package
    zip happens to be cached for it for some unrelated reason.

    Public (not CLI-private) because both `build-task2-evidence`
    (``cli/main.py``) and the Task 2 gold-building code
    (``tasks/search_screen.py``) need the exact same scope guard, and the
    latter importing from the CLI layer would be backwards layering.
    """
    if review.excluded_studies:
        return False
    return all(not s.pmids and not s.dois for s in review.included_studies)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def parse_data_package_zip(zip_bytes: bytes) -> tuple[list[PackageStudyEvidence], list[str]]:
    """Parse a RevMan data-package zip (in memory, no extraction to disk)
    into included + excluded study evidence. Returns ``(studies, warnings)``."""
    warnings: list[str] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        included, included_warnings = _parse_included(zf, names)
        excluded, excluded_warnings = _parse_excluded(zf, names)
    warnings.extend(included_warnings)
    warnings.extend(excluded_warnings)
    return included + excluded, warnings


def _key_counts(rows: list[CharacteristicsRow]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = study_key(row.study_id)
        counts[key] = counts.get(key, 0) + 1
    return counts


def join_package_to_characteristics(
    studies: list[PackageStudyEvidence],
    characteristics_included: list[CharacteristicsRow],
    characteristics_excluded: list[CharacteristicsRow],
) -> tuple[list[PackageStudyEvidence], list[str], list[str]]:
    """Join package studies to Characteristics-of-studies rows.

    Exact ``text_utils.study_key()`` equality ONLY -- ``keys_reconcile``'s
    fuzzy prefix matching (used elsewhere in this repo for a looser join) is
    deliberately not used here. A package study whose key matches zero or
    more than one Characteristics row of the matching kind is reported into
    ``unmatched_package_study_names``, never guessed at.

    The same fail-closed rule applies on the package side too: if ``studies``
    itself contains more than one entry with the same ``(kind, study_key)``,
    there is no principled way to pick one over the other, so ALL of those
    package-side duplicates are reported into ``unmatched_package_study_names``
    -- none of them is silently joined, even if exactly one Characteristics
    row would otherwise match. The Characteristics row in that case is left
    unclaimed too and so still lands in ``unmatched_characteristics_study_ids``:
    nothing safely matched it.

    Returns ``(joined_studies, unmatched_package_study_names,
    unmatched_characteristics_study_ids)``.
    """
    char_counts = {
        "included": _key_counts(characteristics_included),
        "excluded": _key_counts(characteristics_excluded),
    }

    package_key_counts: dict[tuple[str, str], int] = {}
    for study in studies:
        pkg_key = (study.kind, study_key(study.study_id))
        package_key_counts[pkg_key] = package_key_counts.get(pkg_key, 0) + 1

    joined: list[PackageStudyEvidence] = []
    unmatched_package_names: list[str] = []
    matched_char_keys: set[tuple[str, str]] = set()

    for study in studies:
        pkg_key = (study.kind, study_key(study.study_id))
        if package_key_counts[pkg_key] == 1 and char_counts[study.kind].get(pkg_key[1], 0) == 1:
            joined.append(study)
            matched_char_keys.add(pkg_key)
        else:
            unmatched_package_names.append(study.study_id)

    unmatched_char_ids: list[str] = []
    for kind, rows in (("included", characteristics_included), ("excluded", characteristics_excluded)):
        for row in rows:
            if (kind, study_key(row.study_id)) not in matched_char_keys:
                unmatched_char_ids.append(row.study_id)

    return joined, unmatched_package_names, unmatched_char_ids


def build_task2_evidence(
    pmcid: str,
    tier: str,
    zip_bytes: bytes,
    characteristics_included: list[CharacteristicsRow],
    characteristics_excluded: list[CharacteristicsRow],
) -> Task2Evidence:
    """Orchestrate parse + join for one review's data-package zip bytes."""
    studies, warnings = parse_data_package_zip(zip_bytes)
    joined, unmatched_names, unmatched_char_ids = join_package_to_characteristics(
        studies, characteristics_included, characteristics_excluded
    )
    return Task2Evidence(
        pmcid=pmcid,
        tier=tier,  # type: ignore[arg-type]  # validated against Tier by pydantic
        source="data_package",
        package_sha256=hashlib.sha256(zip_bytes).hexdigest(),
        studies=joined,
        unmatched_package_study_names=unmatched_names,
        unmatched_characteristics_study_ids=unmatched_char_ids,
        warnings=warnings,
    )
