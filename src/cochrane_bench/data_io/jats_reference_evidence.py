"""Offline: build ``Task2Evidence`` directly from a review's own JATS
reference list, for reviews that have NO RevMan data package and are on the
owner-maintained allowlist ``corpus/policy.py``'s
``JATS_REFERENCE_EVIDENCE_REVIEWS`` -- each entry confirmed by a human
reading the review's JATS XML to have structured study ``<ref-list>``s with
(almost) no embedded PMIDs.

``data_io/cochrane_data_package.py`` exists because 2024-2026-era reviews
externalize their included/excluded study reference lists to a RevMan data
package instead of carrying them in the JATS ref-list. But a review can also
land with NEITHER: PMC12640735 (CD015363, `cc-by`, 2025,
`article_type == "systematic-review"`) has 225 included + 178 excluded + 5
awaiting studies, and every one of its 603 ``<ref>`` entries is a fully
structured JATS ``<mixed-citation>`` (authors, article-title, source, year,
volume, issue, fpage/lpage, and a DOI ``<pub-id>`` on a majority of them) --
but none carries a ``<pub-id pub-id-type="pmid">``, and PMC's S3 OA bucket
has no data package for it at all (confirmed absent, cached as a
``.no_data_package`` sentinel -- see ``data_io/pmc_cloud_client``). Without
this module those 603 structured citations would sit inert: fully parseable,
but never fed into the existing resolution pipeline
(``resolve-task2-pmids`` -> ``reverify-task2-pmids --offline`` ->
``build-gold``), because that pipeline only ever reads ``Task2Evidence``, and
nothing built one for this population.

This module fills exactly that gap: it re-reads the review's own already-
fetched JATS XML bytes and its already-parsed ``StudyReference``s (from
``data_io/cochrane_xml.py``), and re-derives a ``Task2Evidence`` with
``source == "jats_references"`` whose ``PackageReferenceEvidence`` rows carry
the same structured fields resolution already knows how to work with. It is
deliberately independent of ``ReviewDocument``/``parse_review_xml`` in the
sense that it never triggers a corpus reparse and never resolves a PMID
itself -- same contract as ``cochrane_data_package.py``. Everything here is
pure, offline, and operates on already-downloaded/already-parsed data passed
in by the caller.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from typing import Optional

from cochrane_bench.corpus.policy import JATS_REFERENCE_EVIDENCE_REVIEWS
from cochrane_bench.data_io.cochrane_data_package import join_pages, normalize_doi
from cochrane_bench.data_io.pmc_client import extract_text, iter_local, local_name
from cochrane_bench.schemas import (
    ExcludedStudyReason,
    PackageReferenceEvidence,
    PackageStudyEvidence,
    ReviewDocument,
    StudyReference,
    Task2Evidence,
)
from cochrane_bench.text_utils import extract_year, normalize_whitespace, study_key


def has_embedded_pmids(review: ReviewDocument) -> bool:
    """True iff any included/excluded ``StudyReference`` already carries a
    PMID recovered directly from the review's own JATS ref-list. No pipeline
    code consults it any more: eligibility is gated by allowlist membership
    (:func:`is_jats_reference_evidence_eligible`), and the per-study skip in
    :func:`build_jats_reference_evidence` checks each study's own ``pmids``
    directly. Kept as a small public helper (covered by its own tests)."""
    return any(s.pmids for s in (*review.included_studies, *review.excluded_studies))


def is_jats_reference_evidence_eligible(review: ReviewDocument) -> bool:
    """True when ``review`` is a systematic review with included and/or
    excluded studies AND is on the owner-maintained allowlist
    ``corpus/policy.py``'s ``JATS_REFERENCE_EVIDENCE_REVIEWS`` -- exactly the
    population PMC12640735 (CD015363) and PMC12640750 (CD015364) represent:
    fully-structured JATS ``<ref>`` entries, confirmed by a human reading the
    XML to carry (almost) no ``<pub-id pub-id-type="pmid">`` among them. The
    allowlist is a hand-maintained set of PMCIDs, not a threshold on the
    fraction of embedded PMIDs, so this population cannot grow without a
    per-review confirmation -- see ``corpus/policy.py``'s module docstring
    for why.

    Deliberately the OPPOSITE signal from
    ``cochrane_data_package.is_characteristics_derived_only``: that guard is
    False for a review like this one, because it DOES carry real,
    ref-list-derived ``StudyReference``/``ExcludedStudyReason`` data (just no
    PMIDs on it yet) -- ``is_characteristics_derived_only`` exists to protect
    against clobbering native ref-list data with data-package evidence, and
    this review's data already IS the native ref-list data. This function
    instead asks "is there native reference data worth turning into
    ``Task2Evidence`` so the resolution pipeline can still find PMIDs for
    it".

    Only checks the review's OWN parsed state (article_type, studies,
    allowlist membership). The other half of the real gate -- "and this
    review has NO cached RevMan data package either" -- is the CALLER's job
    (checked via the cached zip / ``.no_data_package`` sentinel in
    ``data_io/pmc_cloud_client``), because that is a filesystem/network fact
    this pure module has no business knowing about.
    """
    if review.article_type != "systematic-review":
        return False
    if not (review.included_studies or review.excluded_studies):
        return False
    return review.pmcid in JATS_REFERENCE_EVIDENCE_REVIEWS


# ---------------------------------------------------------------------------
# XML element lookup / extraction
# ---------------------------------------------------------------------------
def _index_ref_elements(root: ET.Element) -> dict[str, ET.Element]:
    """Every element in ``root`` with an ``id`` attribute whose local tag is
    ``ref-list`` or ``ref``, keyed by that id. First occurrence wins (real
    Cochrane JATS never repeats an id, but a duplicate must not raise)."""
    index: dict[str, ET.Element] = {}
    for elem in root.iter():
        if local_name(elem) in ("ref-list", "ref"):
            elem_id = elem.get("id")
            if elem_id and elem_id not in index:
                index[elem_id] = elem
    return index


def _citation_elements_for_study(elem: ET.Element) -> list[ET.Element]:
    """The ``<ref>`` citation elements for one study's indexed ``ref_id``
    element, in document order.

    If ``elem`` is itself a bare ``<ref>`` (the ``_study_from_bare_ref``
    shape in ``cochrane_xml.py``), it is the single citation. If ``elem`` is
    a ``<ref-list>`` (the shape PMC12640735 uses: ``<ref-list
    id="CD015363-bbs2-NNNN">`` wraps one or more ``<ref
    id="CD015363-bib-NNNN">``), its descendant ``<ref>`` elements are the
    citations -- a study can carry more than one reference."""
    if local_name(elem) == "ref":
        return [elem]
    return list(iter_local(elem, "ref"))


def _first_text(cite_elem: ET.Element, tag: str) -> str:
    return extract_text(next(iter_local(cite_elem, tag), None))


def _pub_id_text(cite_elem: ET.Element, id_type: str) -> Optional[str]:
    for pid in iter_local(cite_elem, "pub-id"):
        if (pid.get("pub-id-type") or "").lower() == id_type:
            text = extract_text(pid)
            if text:
                return text
    return None


def _doi_from_citation(cite_elem: ET.Element) -> Optional[str]:
    doi = _pub_id_text(cite_elem, "doi")
    if not doi:
        for link in iter_local(cite_elem, "ext-link"):
            if (link.get("ext-link-type") or "").lower() == "doi":
                text = extract_text(link)
                if text:
                    doi = text
                    break
    # Normalized the same way cochrane_data_package's own DOI extraction is
    # (leading doi.org URL prefix stripped, whitespace removed, lowercased)
    # -- PackageReferenceEvidence.doi's contract is "normalized", regardless
    # of which evidence source built it.
    return normalize_doi(doi) if doi else None


def _authors_from_citation(cite_elem: ET.Element) -> list[str]:
    """One entry per ``<name>`` (formatted ``"Surname Initials"``, matching
    ``cochrane_data_package._split_authors``'s ``"Adriaens K"`` shape, which
    is what ``resolve_task2_pmids._first_author_surname``/``verify_candidate``
    expect), plus ``<string-name>`` and ``<collab>`` text, in document order."""
    authors: list[str] = []
    for elem in cite_elem.iter():
        tag = local_name(elem)
        if tag == "name":
            surname = ""
            given = ""
            for child in elem:
                if local_name(child) == "surname":
                    surname = extract_text(child).strip()
                elif local_name(child) == "given-names":
                    given = extract_text(child).strip()
            parts = [p for p in (surname, given) if p]
            if parts:
                authors.append(normalize_whitespace(" ".join(parts)))
        elif tag in ("string-name", "collab"):
            text = extract_text(elem)
            if text:
                authors.append(text)
    return authors


def _reference_from_citation(
    ref_elem: ET.Element, primary: bool
) -> Optional[PackageReferenceEvidence]:
    """Build one ``PackageReferenceEvidence`` from a ``<ref>``'s
    ``<mixed-citation>`` (fallback ``<element-citation>``). Returns ``None``
    if ``ref_elem`` has neither -- caller records a warning for that case."""
    cite_elem = next(iter_local(ref_elem, "mixed-citation"), None)
    if cite_elem is None:
        cite_elem = next(iter_local(ref_elem, "element-citation"), None)
    if cite_elem is None:
        return None

    pub_type = (cite_elem.get("publication-type") or "").strip().lower()
    # Never map JATS "other" to _NON_JOURNAL_REFERENCE_TYPES downstream --
    # the "other" bucket includes indexed journal articles (CLAUDE.md: "A
    # reference_type of GEN/OTHER is likewise not grounds for
    # non_journal_version").
    reference_type = "JOURNAL_ARTICLE" if pub_type == "journal" else "OTHER"

    title = _first_text(cite_elem, "article-title") or _first_text(cite_elem, "chapter-title")

    return PackageReferenceEvidence(
        crs_id=None,
        reference_type=reference_type,
        primary=primary,
        authors=_authors_from_citation(cite_elem),
        title=title,
        source=_first_text(cite_elem, "source"),
        pub_year=extract_year(_first_text(cite_elem, "year")),
        volume=_first_text(cite_elem, "volume"),
        issue=_first_text(cite_elem, "issue"),
        pages=join_pages(_first_text(cite_elem, "fpage"), _first_text(cite_elem, "lpage")),
        doi=_doi_from_citation(cite_elem),
        embedded_pubmed_raw=_pub_id_text(cite_elem, "pmid"),  # verbatim, unverified
        raw_citation=extract_text(cite_elem),
    )


def _study_evidence(
    study: StudyReference,
    kind: str,
    ref_index: dict[str, ET.Element],
    exclusion_reason: str,
    warnings: list[str],
) -> PackageStudyEvidence:
    elem = ref_index.get(study.ref_id) if study.ref_id else None
    if elem is None:
        warnings.append(
            f"jats-evidence: {kind} study {study.study_id!r}: "
            f"ref_id {study.ref_id!r} not found in XML"
        )
        return PackageStudyEvidence(
            study_id=study.study_id,
            kind=kind,
            exclusion_reason=exclusion_reason,
            references=[],
        )

    references: list[PackageReferenceEvidence] = []
    for i, ref_elem in enumerate(_citation_elements_for_study(elem)):
        reference = _reference_from_citation(ref_elem, primary=(i == 0))
        if reference is None:
            warnings.append(
                f"jats-evidence: {kind} study {study.study_id!r}: "
                f"ref {ref_elem.get('id')!r} has no citation element"
            )
            continue
        references.append(reference)

    return PackageStudyEvidence(
        study_id=study.study_id,
        kind=kind,  # type: ignore[arg-type]
        exclusion_reason=exclusion_reason,
        references=references,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def build_jats_reference_evidence(
    pmcid: str,
    tier: str,
    xml_bytes: bytes,
    review: ReviewDocument,
    excluded_reasons: list[ExcludedStudyReason],
) -> Task2Evidence:
    """Orchestrate parse + build for one review's own JATS XML bytes.
    ``awaiting_studies`` is intentionally skipped -- it is not part of Task 2
    gold. ``excluded_reasons`` (``tasks.search_screen.match_excluded_reasons``'s
    output) supplies the excluded-side ``exclusion_reason`` text, joined by
    ``text_utils.study_key()`` equality.

    A study whose ``pmids`` is already non-empty is ALSO skipped -- no
    ``PackageStudyEvidence`` is emitted for it at all. Its PMID was recovered
    directly from this review's own JATS ref-list and is already native
    gold; re-deriving and re-resolving it here would only re-add the same
    PMID by a longer path. This is what makes an allowlisted review's evidence
    additive-only: it never carries a study the resolve pipeline could
    resolve differently than the native parse already did (see
    PMC12640750/CD015364's excluded study Hu 2022, which keeps its embedded
    PMID and is absent from the built evidence)."""
    root = ET.fromstring(xml_bytes)
    ref_index = _index_ref_elements(root)
    reason_by_key = {study_key(r.study_id): r.reason for r in excluded_reasons if r.reason}

    warnings: list[str] = []
    studies: list[PackageStudyEvidence] = []

    for study in review.included_studies:
        if study.pmids:
            continue
        studies.append(_study_evidence(study, "included", ref_index, "", warnings))
    for study in review.excluded_studies:
        if study.pmids:
            continue
        reason = reason_by_key.get(study_key(study.study_id), "")
        studies.append(_study_evidence(study, "excluded", ref_index, reason, warnings))

    return Task2Evidence(
        pmcid=pmcid,
        tier=tier,  # type: ignore[arg-type]  # validated against Tier by pydantic
        source="jats_references",
        package_sha256=hashlib.sha256(xml_bytes).hexdigest(),
        studies=studies,
        unmatched_package_study_names=[],
        unmatched_characteristics_study_ids=[],
        warnings=warnings,
    )
