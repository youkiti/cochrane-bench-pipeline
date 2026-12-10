"""Tests for the offline RevMan data-package parse+join stage.

Fixtures are small, hand-built in-memory zips (``zipfile.ZipFile(io.BytesIO(...))``)
mirroring the real shapes confirmed against the 4 cached ``cc-by`` data
packages -- no dependency on ``data/raw/...`` being present on disk. Same
no-mocking-library convention as ``tests/test_pmc_cloud_client.py``.
"""

from __future__ import annotations

import io
import json
import zipfile

from cochrane_bench.data_io.cochrane_data_package import (
    build_task2_evidence,
    is_characteristics_derived_only,
    join_package_to_characteristics,
    normalize_doi,
    parse_data_package_zip,
)
from cochrane_bench.schemas import CharacteristicsRow, PackageStudyEvidence, ReviewDocument, StudyReference

CD = "CD999999"


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Included side: JSON path
# ---------------------------------------------------------------------------


def _included_json(studies: list[dict]) -> bytes:
    return json.dumps({"$schema": "x", "review-level-concepts": [], "studies": studies}).encode(
        "utf-8"
    )


def test_json_included_parse_and_exact_join():
    studies_json = [
        {
            "name": "Adriaens 2014",
            "year": "2014",
            "identifiers": [{"name": "CRS", "value": "4359022"}],
            "references": [
                {
                    "reference-type": "JOURNAL_ARTICLE",
                    "primary": False,
                    "authors": "Adriaens K, Van Gucht D, Declerck P",
                    "title": "Effectiveness of the electronic cigarette",
                    "source": "International Journal of Environmental Research",
                    "publication-date": "2014",
                    "volume": "11",
                    "issue": "11",
                    "pages": "11220-48",
                    "identifiers": [{"name": "CRS", "value": "4359023"}],
                }
            ],
        }
    ]
    zip_bytes = _zip_bytes({f"{CD}-study-data/{CD}.json": _included_json(studies_json)})

    studies, warnings = parse_data_package_zip(zip_bytes)

    # The fixture has no excluded.ris member -- that's an expected,
    # separately-reported warning, not an error in the included-side parse.
    assert warnings == ["no *-study-data/*-excluded.ris member found; no excluded studies parsed"]
    assert len(studies) == 1
    study = studies[0]
    assert study.study_id == "Adriaens 2014"
    assert study.kind == "included"
    assert study.crs_id == "4359022"
    assert len(study.references) == 1
    ref = study.references[0]
    assert ref.crs_id == "4359023"
    assert ref.authors == ["Adriaens K", "Van Gucht D", "Declerck P"]
    assert ref.pub_year == 2014
    assert ref.volume == "11"
    assert ref.issue == "11"

    # Exact join against a matching Characteristics row.
    characteristics_included = [CharacteristicsRow(study_id="Adriaens 2014")]
    joined, unmatched_names, unmatched_char = join_package_to_characteristics(
        studies, characteristics_included, []
    )
    assert len(joined) == 1
    assert joined[0].study_id == "Adriaens 2014"
    assert unmatched_names == []
    assert unmatched_char == []


def test_json_malformed_study_entry_skipped_with_warning_not_whole_file():
    studies_json = [
        {"name": "Good Study 2020", "identifiers": [], "references": []},
        {"identifiers": [], "references": []},  # missing "name" -- malformed
        {"name": "Also Good 2021", "identifiers": [], "references": []},
    ]
    zip_bytes = _zip_bytes({f"{CD}-study-data/{CD}.json": _included_json(studies_json)})

    studies, warnings = parse_data_package_zip(zip_bytes)

    names = {s.study_id for s in studies}
    assert names == {"Good Study 2020", "Also Good 2021"}
    malformed_warnings = [w for w in warnings if "malformed" in w.lower()]
    assert len(malformed_warnings) == 1


def test_embedded_pubmed_raw_stored_verbatim_even_when_doi_shaped():
    # Real corpus bug: a "PUBMED" identifier that is actually a mistagged DOI.
    studies_json = [
        {
            "name": "Rose 2023",
            "identifiers": [],
            "references": [
                {
                    "reference-type": "JOURNAL_ARTICLE",
                    "authors": "Rose JE, Frisbee S",
                    "title": "A trial",
                    "source": "Journal",
                    "publication-date": "2025",
                    "identifiers": [{"name": "PUBMED", "value": "10.1007/s00213-025-06868-x"}],
                }
            ],
        }
    ]
    zip_bytes = _zip_bytes({f"{CD}-study-data/{CD}.json": _included_json(studies_json)})

    studies, warnings = parse_data_package_zip(zip_bytes)

    assert warnings == ["no *-study-data/*-excluded.ris member found; no excluded studies parsed"]
    ref = studies[0].references[0]
    # Stored as-is, untouched -- this PR does not validate/reject it.
    assert ref.embedded_pubmed_raw == "10.1007/s00213-025-06868-x"
    assert ref.doi is None  # was tagged PUBMED, not DOI -- not reclassified either


def test_doi_normalization_url_and_whitespace_forms_match():
    url_form = "https://doi.org/10.1016/S2213-2600(21)00022-9"
    whitespace_form = "10.1016/ S2213-2600(21)00022-9"

    normalized_url = normalize_doi(url_form)
    normalized_whitespace = normalize_doi(whitespace_form)

    assert normalized_url == normalized_whitespace == "10.1016/s2213-2600(21)00022-9"


def test_doi_normalization_applied_in_json_parse():
    studies_json = [
        {
            "name": "Cobb 2021",
            "identifiers": [],
            "references": [
                {
                    "reference-type": "JOURNAL_ARTICLE",
                    "authors": "Cobb C",
                    "title": "T",
                    "source": "S",
                    "publication-date": "2021",
                    "identifiers": [{"name": "DOI", "value": "10.1016/ S2213-2600(21)00022-9"}],
                }
            ],
        }
    ]
    zip_bytes = _zip_bytes({f"{CD}-study-data/{CD}.json": _included_json(studies_json)})
    studies, _ = parse_data_package_zip(zip_bytes)
    assert studies[0].references[0].doi == "10.1016/s2213-2600(21)00022-9"


# ---------------------------------------------------------------------------
# Excluded side: RIS path (with BOM)
# ---------------------------------------------------------------------------

_EXCLUDED_RIS_TEXT = """TY  - JOUR
AU  - Adkison,S.E.
AU  - O'Connor,R.J.
TI  - Electronic nicotine delivery systems
JF  - American Journal of Preventive Medicine
DA  - 2013///
VL  - 44
IS  - 3
SP  - 207
EP  - 15
N1  - No baseline EC use data collected
NS  - Adkison 2013
C3  - CRS 2995733
ER  -

TY  - JOUR
AU  - Al-Delaimy,W.K.
AU  - Myers,M.G.
TI  - E-cigarette use in the past
JF  - American Journal of Public Health
DA  - 2015///
VL  - 105
IS  - 6
SP  - 1213
EP  - 9
N1  - Observational study with no intervention provided
NS  - Al-Delaimy 2015
C3  - CRS 4359025
ER  -

TY  - JOUR
AU  - Donzelli,A.
TI  - E-cigarettes may impair ability to quit
JF  - American Journal of Public Health
DA  - 2015///
VL  - 105
IS  - 11
SP  - e1
N1  - Observational study with no intervention provided
NS  - Al-Delaimy 2015
C3  - CRS 4359026
ER  -
"""


def _bom_encode(text: str) -> bytes:
    return b"\xef\xbb\xbf" + text.encode("utf-8")


def test_ris_excluded_parse_multi_author_reason_id_and_bom():
    zip_bytes = _zip_bytes(
        {f"{CD}-study-data/{CD}-excluded.ris": _bom_encode(_EXCLUDED_RIS_TEXT)}
    )

    studies, warnings = parse_data_package_zip(zip_bytes)

    assert warnings == [
        "no *-study-data/*.json member found; falling back to *-included.ris",
        "no *-study-data/*-included.ris member found either; no included studies parsed",
    ]
    by_id = {s.study_id: s for s in studies}
    assert set(by_id) == {"Adkison 2013", "Al-Delaimy 2015"}

    adkison = by_id["Adkison 2013"]
    assert adkison.kind == "excluded"
    assert adkison.exclusion_reason == "No baseline EC use data collected"
    assert adkison.crs_id == "2995733"
    assert len(adkison.references) == 1
    ref = adkison.references[0]
    # First record specifically -- this is the one that would silently
    # corrupt/drop if decoded with plain "utf-8" instead of "utf-8-sig",
    # because the BOM would attach itself to the "TY" tag.
    assert ref.authors == ["Adkison,S.E.", "O'Connor,R.J."]
    assert ref.title == "Electronic nicotine delivery systems"
    assert ref.pub_year == 2013
    assert ref.pages == "207-15"

    # A study can have >1 excluded reference -- Al-Delaimy 2015 groups two
    # RIS records sharing the same NS tag.
    al_delaimy = by_id["Al-Delaimy 2015"]
    assert len(al_delaimy.references) == 2
    assert al_delaimy.exclusion_reason == "Observational study with no intervention provided"


def test_ris_would_corrupt_first_record_without_utf8_sig():
    """Directly proves the BOM bug the brief flagged: decoding with plain
    'utf-8' leaves a BOM char glued to the first tag, breaking the regex
    match for the very first record."""
    raw = _bom_encode(_EXCLUDED_RIS_TEXT)
    plain_utf8 = raw.decode("utf-8")
    assert plain_utf8.startswith("﻿TY")  # BOM survives -- proves the failure mode
    sig_decoded = raw.decode("utf-8-sig")
    assert sig_decoded.startswith("TY")  # utf-8-sig strips it


def test_ris_excluded_join_exact_match():
    zip_bytes = _zip_bytes(
        {f"{CD}-study-data/{CD}-excluded.ris": _bom_encode(_EXCLUDED_RIS_TEXT)}
    )
    studies, _ = parse_data_package_zip(zip_bytes)
    characteristics_excluded = [
        CharacteristicsRow(study_id="Adkison 2013"),
        CharacteristicsRow(study_id="Al-Delaimy 2015"),
    ]
    joined, unmatched_names, unmatched_char = join_package_to_characteristics(
        studies, [], characteristics_excluded
    )
    assert {s.study_id for s in joined} == {"Adkison 2013", "Al-Delaimy 2015"}
    assert unmatched_names == []
    assert unmatched_char == []


# ---------------------------------------------------------------------------
# Fail-closed join: 0 matches / >1 matches
# ---------------------------------------------------------------------------


def test_join_fail_closed_zero_and_multiple_matches():
    package_studies = [
        PackageStudyEvidence(study_id="No Match 2020", kind="included"),
        PackageStudyEvidence(study_id="Dup Match 2021", kind="included"),
    ]
    characteristics_included = [
        # "No Match 2020" has no corresponding row at all.
        CharacteristicsRow(study_id="Dup Match 2021"),
        CharacteristicsRow(study_id="Dup Match 2021"),  # duplicate -> ambiguous
    ]

    joined, unmatched_names, unmatched_char = join_package_to_characteristics(
        package_studies, characteristics_included, []
    )

    assert joined == []
    assert set(unmatched_names) == {"No Match 2020", "Dup Match 2021"}
    # Neither characteristics row was safely claimed by a unique match.
    assert unmatched_char == ["Dup Match 2021", "Dup Match 2021"]


def test_join_fail_closed_package_side_duplicate_name():
    # Two package-side entries share the same normalized key, and exactly one
    # Characteristics row matches that key. Even though the Characteristics
    # side is unambiguous on its own, there is no principled way to pick
    # which of the two package studies is "the" match -- so BOTH must be
    # reported unmatched, and the joined list must stay empty for this pair.
    package_studies = [
        PackageStudyEvidence(study_id="Foo 2020", kind="included"),
        PackageStudyEvidence(study_id="Foo 2020", kind="included"),
    ]
    characteristics_included = [CharacteristicsRow(study_id="Foo 2020")]

    joined, unmatched_names, unmatched_char = join_package_to_characteristics(
        package_studies, characteristics_included, []
    )

    assert joined == []
    assert unmatched_names == ["Foo 2020", "Foo 2020"]
    # The Characteristics row was never safely claimed by a unique package
    # match either (the package side was ambiguous), so it is just as
    # unmatched as in the zero-match case above.
    assert unmatched_char == ["Foo 2020"]


def test_join_package_side_duplicate_does_not_break_other_studies():
    # A package-side duplicate for one study must not affect an unrelated
    # study in the same batch that has a clean, unambiguous match.
    package_studies = [
        PackageStudyEvidence(study_id="Foo 2020", kind="included"),
        PackageStudyEvidence(study_id="Foo 2020", kind="included"),
        PackageStudyEvidence(study_id="Adriaens 2014", kind="included"),
    ]
    characteristics_included = [
        CharacteristicsRow(study_id="Foo 2020"),
        CharacteristicsRow(study_id="Adriaens 2014"),
    ]

    joined, unmatched_names, unmatched_char = join_package_to_characteristics(
        package_studies, characteristics_included, []
    )

    assert [s.study_id for s in joined] == ["Adriaens 2014"]
    assert unmatched_names == ["Foo 2020", "Foo 2020"]
    assert unmatched_char == ["Foo 2020"]


# ---------------------------------------------------------------------------
# build_task2_evidence orchestration
# ---------------------------------------------------------------------------


def test_build_task2_evidence_stamps_provenance():
    studies_json = [{"name": "Solo 2020", "identifiers": [], "references": []}]
    zip_bytes = _zip_bytes({f"{CD}-study-data/{CD}.json": _included_json(studies_json)})
    characteristics_included = [CharacteristicsRow(study_id="Solo 2020")]

    evidence = build_task2_evidence("PMC00000001", "cc-by", zip_bytes, characteristics_included, [])

    assert evidence.pmcid == "PMC00000001"
    assert evidence.tier == "cc-by"
    assert evidence.source == "data_package"
    assert len(evidence.package_sha256) == 64  # sha256 hexdigest length
    assert len(evidence.studies) == 1
    assert evidence.unmatched_package_study_names == []
    assert evidence.unmatched_characteristics_study_ids == []


# ---------------------------------------------------------------------------
# is_characteristics_derived_only (Task 2 evidence/gold scope guard)
# ---------------------------------------------------------------------------


def test_scope_guard_characteristics_derived_only_true():
    review = ReviewDocument(
        pmcid="PMC1",
        tier="cc-by",
        included_studies=[StudyReference(study_id="Foo 2020")],  # pmids/dois empty
        excluded_studies=[],
    )
    assert is_characteristics_derived_only(review) is True


def test_scope_guard_native_pmid_data_is_false():
    review = ReviewDocument(
        pmcid="PMC2",
        tier="cc-by",
        included_studies=[StudyReference(study_id="Foo 2020", pmids=["12345"])],
        excluded_studies=[],
    )
    assert is_characteristics_derived_only(review) is False


def test_scope_guard_any_excluded_studies_is_false():
    review = ReviewDocument(
        pmcid="PMC3",
        tier="cc-by",
        included_studies=[],
        excluded_studies=[StudyReference(study_id="Bar 2019")],
    )
    assert is_characteristics_derived_only(review) is False


def test_scope_guard_empty_review_is_true():
    review = ReviewDocument(pmcid="PMC4", tier="cc-by")
    assert is_characteristics_derived_only(review) is True
