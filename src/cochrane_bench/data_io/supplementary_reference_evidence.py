"""Offline Task 2 evidence from Characteristics HTML reference sections.

PMC12548016 has structured study citations in supplementary HTML, but neither
per-study JATS ref-lists nor study-data JSON/RIS in its CSV-only DTA package.
The caller gates this source on the owner-maintained supplementary allowlist.
This pure builder consumes already-fetched bytes and a parsed review: it does
not reparse the corpus, fetch anything, or resolve PMIDs. The resulting
``supplementary_references`` evidence feeds the existing resolution pipeline.
"""

from __future__ import annotations

import hashlib
import re
from typing import Literal
from urllib.parse import unquote

from lxml import html

from cochrane_bench.data_io.cochrane_data_package import (
    join_package_to_characteristics,
    join_pages,
    normalize_doi,
)
from cochrane_bench.schemas import PackageReferenceEvidence, PackageStudyEvidence, ReviewDocument, Task2Evidence
from cochrane_bench.text_utils import extract_year, normalize_whitespace, study_key


def _text(elem) -> str:
    return normalize_whitespace(" ".join(elem.itertext()))


def _reference(li) -> PackageReferenceEvidence:
    citations = li.xpath('.//span[@publication-type]')
    if not citations:
        return PackageReferenceEvidence(raw_citation=_text(li))
    cite = citations[0]
    groups = cite.xpath('./span[@person-group-type="author"]')
    authors = [
        _text(author) for group in groups for author in group.xpath('./span')
        if _text(author).lower().strip(".") != "et al"
    ]
    fields = cite.xpath('./span[not(@person-group-type)]')
    values = [_text(field) for field in fields]
    title, source, year = (values + ["", "", ""])[:3]
    volume = issue = pages = ""
    # Punctuation between spans identifies optional volume/issue/pages; some
    # preprints have pages immediately after the date, with no volume.
    if len(fields) > 3:
        offset = 3
        if ";" in (fields[2].tail or ""):
            volume = values[offset]
            offset += 1
        if offset < len(fields) and "(" in (fields[offset - 1].tail or ""):
            issue = values[offset].strip("()")
            offset += 1
        if offset < len(fields):
            pages = join_pages(values[offset], None)
    doi_links = cite.xpath('.//a[contains(@href, "doi.org/")]')
    doi = None
    if doi_links:
        # Some exports nest doi.org URLs and percent-encode DOI slashes.
        doi = unquote(doi_links[0].get("href"))
        while (normalized := normalize_doi(doi)) != doi:
            doi = normalized
    pub_type = (cite.get("publication-type") or "").upper()
    return PackageReferenceEvidence(
        reference_type="JOURNAL_ARTICLE" if pub_type == "JOURNAL" else pub_type,
        primary=bool(li.xpath('./span[@class="label" and contains(., "*")]')),
        authors=authors, title=title, source=source, pub_year=extract_year(year),
        volume=volume, issue=issue, pages=pages,
        doi=doi,
        raw_citation=_text(li),
    )


def _parse_studies(content: bytes, kind: Literal["included", "excluded"]) -> list[PackageStudyEvidence]:
    root = html.fromstring(content.decode("utf-8-sig"))
    reasons: dict[str, str] = {}
    if kind == "excluded":
        for table in root.xpath('//table'):
            headers = [_text(h).lower() for h in table.xpath('.//tr[1]/th')]
            if headers != ["study", "reason for exclusion"]:
                continue
            for row in table.xpath('.//tr'):
                cells = row.xpath('./td')
                if len(cells) == 2:
                    reasons[study_key(_text(cells[0]))] = _text(cells[1])
    studies: list[PackageStudyEvidence] = []
    for heading in root.xpath('//h2[@id="references"]'):
        for block in heading.itersiblings():
            if block.tag == "h2":
                break
            for label in block.xpath('.//h3'):
                study_id = normalize_whitespace(re.sub(r"\s*\{[^{}]*\}\s*$", "", _text(label)))
                studies.append(PackageStudyEvidence(
                    study_id=study_id, kind=kind,
                    exclusion_reason=reasons.get(study_key(study_id), ""),
                    references=[_reference(li) for li in label.getparent().xpath(
                        './/li[contains(concat(" ", normalize-space(@class), " "), " ref ")]'
                    )],
                ))
    return studies


def build_supplementary_reference_evidence(
    pmcid: str, tier: str, included_html: bytes, excluded_html: bytes, review: ReviewDocument,
) -> Task2Evidence:
    """Build evidence, retaining unmatched studies and reporting exact-key joins."""
    studies = _parse_studies(included_html, "included") + _parse_studies(excluded_html, "excluded")
    _, unmatched_names, unmatched_ids = join_package_to_characteristics(
        studies, review.characteristics_included, review.characteristics_excluded
    )
    return Task2Evidence(
        pmcid=pmcid, tier=tier, source="supplementary_references",
        package_sha256=hashlib.sha256(included_html + excluded_html).hexdigest(),
        studies=studies, unmatched_package_study_names=unmatched_names,
        unmatched_characteristics_study_ids=unmatched_ids,
    )
