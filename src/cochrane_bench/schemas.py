"""Pydantic data models for the whole pipeline.

Every corpus/gold record carries an explicit ``license`` and ``tier`` field so
the redistributable ``cc-by`` slice can never be contaminated by ``cc-by-nc``
content. This module is the single source of truth for data shapes; nothing
should define parallel ad-hoc dicts.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, field_validator, model_serializer

Tier = Literal["cc-by", "cc-by-nc"]

# Article type discriminator: Cochrane's PMC set mixes full reviews with
# protocol-only records and "overview of reviews" records. Task 2/3 need
# included *studies* with PMIDs, so protocols and overviews are routed to
# Task 1 only -- an overview's "included" unit is other Cochrane reviews, not
# primary studies. "non-review" covers editorials/letters/corrections that the
# CDSR enumeration sweeps up but are not systematic reviews (candidates for
# exclusion from the corpus).
ArticleType = Literal[
    "systematic-review", "protocol", "overview", "non-review", "excluded", "unknown"
]


# ---------------------------------------------------------------------------
# PubMed metadata (reused for Task 2 when querying PubMed for study metadata)
# ---------------------------------------------------------------------------
class ArticleRecord(BaseModel):
    """A single PubMed bibliographic record."""

    pmid: str
    title: str = ""
    abstract: str = ""
    journal: str = ""
    pub_year: Optional[int] = None
    authors: list[str] = Field(default_factory=list)
    doi: Optional[str] = None
    # Study-group / consortium author names parsed from PubMed's
    # <CollectiveName> element (e.g. "National AIPO 'Tuberculosis' Study
    # Group"), kept separate from `authors` (personal names only). Defaults
    # to empty so every pre-existing efetch_record_cache.jsonl row
    # (predating this field, thousands of them) still parses unchanged.
    # See tasks/resolve_task2_pmids.verify_candidate's collective-author
    # waiver: without this field, a PubMed record whose only author is a
    # CollectiveName parses to authors == [] and could NEVER be accepted by
    # verify_candidate's (otherwise unconditional) personal-author gate.
    #
    # CACHE-STALENESS GAP: "defaults to empty for pre-existing rows" above
    # is a statement about missing JSON keys, not about correctness --
    # every row ALREADY WRITTEN to efetch_record_cache.jsonl was produced by
    # the parser that predates this field, so it carries
    # collective_authors == [] unconditionally, INCLUDING rows whose PubMed
    # record actually has a <CollectiveName>. Parsing the element correctly
    # from here on does not retroactively repair those cached rows -- an
    # offline reverify-task2-pmids run (which only re-runs verify_candidate
    # over already-cached candidates, no network) cannot recover them. That
    # needs a targeted re-fetch of the affected PMIDs.
    collective_authors: list[str] = Field(default_factory=list)
    # Journal volume, parsed from PubMed's <Journal/JournalIssue/Volume> (see
    # data_io/pubmed_client.parse_pubmed_xml). Compared against
    # PackageReferenceEvidence.volume (stripped + lowercased, exact match
    # required) by tasks/resolve_task2_pmids.verify_candidate's
    # bibliographic-identity path (e): journal + volume + first page pin an
    # article uniquely -- the same signal NCBI's own ECitMatch keys on.
    volume: str = ""
    # First page of the article's pagination -- <Pagination/StartPage> if
    # present, else <Pagination/MedlinePgn> -- normalized via
    # text_utils.first_page() at parse time (see that function's docstring
    # for why only the START of a page range is kept, and why the SAME
    # function must run on both sides of any comparison). Compared against
    # text_utils.first_page(PackageReferenceEvidence.pages) by
    # verify_candidate's path (e) described above.
    #
    # CACHE-STALENESS GAP: same trap as collective_authors above -- every
    # row already written to efetch_record_cache.jsonl was produced by a
    # parser that predates these two fields (this one and `volume`), so it
    # carries volume == "" and first_page == "" unconditionally, INCLUDING
    # rows whose PubMed record actually has both. Parsing them correctly
    # from here on does not retroactively repair those already-cached rows
    # -- that needs a targeted re-fetch, which is exactly what the
    # `refresh-record-cache` CLI command (tasks/resolve_task2_pmids.py)
    # does: it re-fetches every PMID already sitting in the cache so a field
    # added after a row was first written actually reaches it.
    first_page: str = ""


# ---------------------------------------------------------------------------
# NCBI ECitMatch (Citation Matcher) request/response -- data_io/pubmed_client.py.
# Kept as real Pydantic models (not a bare tuple/Optional[str]) because the
# caller needs to distinguish three outcomes -- matched, confirmed not-found,
# and too-ambiguous-to-pick -- from a fourth, unrepresented one: the HTTP
# request itself failing (which raises, same as every other client call in
# this module, rather than being folded into this type).
# ---------------------------------------------------------------------------
class CitationMatcherQuery(BaseModel):
    """One request row for ECitMatch. ``your_key`` is the caller-chosen
    correlation id echoed back in the response line so results can be
    matched back to input rows when several citations are batched into one
    request (NCBI's documented format for that -- see
    ``pubmed_client._build_ecitmatch_bdata``)."""

    your_key: str
    journal: str = ""
    year: Optional[int] = None
    volume: str = ""
    first_page: str = ""
    author_surname: str = ""


class CitationMatcherResult(BaseModel):
    """One ECitMatch response line, parsed.

    ``status`` is explicit rather than folding this into ``Optional[str]``
    for ``pmid``: ``Optional[str]`` cannot tell "NCBI confirmed no match"
    apart from "too many candidate matches to pick one" apart from "we
    never even got a response for this key" -- three states this module's
    callers must treat very differently (unresolved vs. ambiguous vs. a bug
    in request/response correlation)."""

    your_key: str
    status: Literal["found", "not_found", "ambiguous"]
    pmid: Optional[str] = None
    raw_result: str = ""  # verbatim trailing response field, for audit/debug


class JournalCatalogueEntry(BaseModel):
    """One record from NLM's journal-title catalogue (``J_Entrez.txt``,
    fetched by ``data_io/nlm_journals.py``). Tier-independent, offline
    lookup data -- not corpus/gold content, but parsed external data like
    ``ArticleRecord`` so it gets the same Pydantic-model treatment rather
    than a bag of ad-hoc dict fields.

    ``ISSN (Print)``/``ISSN (Online)`` are carried through verbatim (empty
    string when the catalogue leaves the field blank) even though nothing
    currently keys a lookup on them -- kept for provenance/future use, same
    spirit as ``OaRecord.oa_package_tgz_url``."""

    jr_id: str = ""
    journal_title: str = ""
    med_abbr: str = ""
    issn_print: str = ""
    issn_online: str = ""
    iso_abbr: str = ""
    nlm_id: str = ""


# ---------------------------------------------------------------------------
# Phase A: corpus enumeration + tier routing
# ---------------------------------------------------------------------------
class OaRecord(BaseModel):
    """One record returned by the PMC OA Web Service (``oa.fcgi``)."""

    pmcid: str  # "PMC12994130"
    license: str  # raw license string, e.g. "CC BY" / "CC BY-NC"
    tier: Tier  # result of classify_license_tier()
    citation: str = ""  # oa.fcgi citation attribute
    cochrane_id: Optional[str] = None  # "CD015882", parsed from citation
    # Legacy oa_package tgz FTP URL as still emitted by oa.fcgi. DEAD as a
    # download target: NCBI retired FTP oa_package in 2026 (removed 2026-08).
    # Kept only for provenance; supplementary fetches now go through
    # pmc_cloud_client (PMC S3). Never dereference this URL.
    tgz_url: Optional[str] = None
    retracted: bool = False


class CorpusManifestEntry(BaseModel):
    """One line in ``data/processed/{tier}/corpus_manifest.jsonl``.

    ``tier`` is exclusive: a single record is never written to both manifests.
    """

    pmcid: str
    tier: Tier
    license: str = ""  # raw license string (for auditing)
    pmc_uid: str = ""  # ESearch idlist value (numeric)
    cochrane_id: Optional[str] = None
    citation: str = ""
    pub_year: Optional[int] = None
    article_type: Optional[str] = None  # "systematic-review" | "protocol"
    # No OA-package URL is persisted: Supplementary Material is fetched by PMCID
    # from the PMC S3 bucket (pmc_cloud_client), not from oa.fcgi's dead FTP
    # tgz_url, so the manifest needs no download URL.
    xml_downloaded: bool = False  # Phase B completion flag
    parsed: bool = False  # Phase C completion flag


# ---------------------------------------------------------------------------
# Phase C: parsed review document (raw material for every task label)
# ---------------------------------------------------------------------------
class SearchStrategy(BaseModel):
    """One database's line-numbered search strategy (from an Appendix)."""

    database: str  # "MEDLINE" | "CENTRAL" | "Embase" ...
    lines: list[str] = Field(default_factory=list)  # ["#1 (...)", "#2 ...", ...]
    raw_text: str = ""  # fallback raw text


class EligibilityCriteria(BaseModel):
    """PICO-style inclusion criteria (Task 1)."""

    types_of_studies: str = ""
    types_of_participants: str = ""
    types_of_interventions: str = ""
    types_of_outcomes: str = ""  # includes primary/secondary outcomes
    exclusion_notes: str = ""
    # Free-form criteria for reviews that don't use PICO sub-sections: an
    # overview's "Criteria for considering reviews for inclusion" (flat prose),
    # or a review/protocol with a single "Inclusion criteria" block. Captured so
    # such reviews aren't recorded as having no eligibility at all.
    inclusion_criteria_text: str = ""
    # Design-specific criteria sub-sections: a DTA review's "Index tests"/
    # "Target conditions"/"Reference standards", a qualitative review's
    # "Phenomena/Topic of interest" and "Setting(s)" (routing in
    # data_io/cochrane_xml.py's _apply_eligibility_sub). Owner decision
    # 2026-09-29: shown in the review app, requested in the Task 1 prompt and
    # scored as design_criteria_mean -- deliberately NOT folded into
    # eligibility_mean, so that stays comparable with earlier runs (same
    # reasoning as the 2026-09-14 Objectives change).
    index_tests: str = ""
    target_conditions: str = ""
    reference_standards: str = ""
    phenomena_of_interest: str = ""
    settings: str = ""
    # Criteria sub-sections that route to none of the fields above (e.g.
    # "Types of data", "Comorbidities"). Each captured sub-section is stored as
    # "<heading>: <prose>", one per line, in document order. Shown to models in
    # the Task 2 prompt (see baseline/inputs.py) and in the review app, but not
    # scored.
    other_criteria: str = ""

    def is_empty(self) -> bool:
        return not any(
            (
                self.types_of_studies,
                self.types_of_participants,
                self.types_of_interventions,
                self.types_of_outcomes,
                self.inclusion_criteria_text,
                self.index_tests,
                self.target_conditions,
                self.reference_standards,
                self.phenomena_of_interest,
                self.settings,
                self.other_criteria,
            )
        )

    @model_serializer(mode="wrap")
    def _drop_empty_optional_criteria(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Omit each design-specific field and ``other_criteria`` from
        serialized output entirely when it is empty -- the overwhelming
        majority of reviews.

        ``EligibilityCriteria`` is nested inside ``Task1Gold``, whose
        gold-review hash is ``hashing.record_sha256(row.model_dump(mode="json"))``
        (``eval/audit_worklist.py``). Adding these as ordinary fields (even
        with a ``""`` default) would put an empty key into EVERY Task 1 gold
        row's serialized JSON, changing that hash for every review -- not
        just the ones a field actually has content for -- and marking every
        already-recorded Task 1 gold-review verdict stale for no real reason.
        Same pattern as ``Task2Gold._drop_empty_label_conflicts`` above:
        applies to ``model_dump()``/``model_dump_json()`` alike, in any mode,
        because the key is dropped from the wrapped ``dict`` itself. Reading
        a gold row without these keys back in still works unchanged: each
        field's ``= ""`` default fills it in.
        """
        data = handler(self)
        for field in (
            "index_tests", "target_conditions", "reference_standards",
            "phenomena_of_interest", "settings", "other_criteria",
        ):
            if not getattr(self, field):
                data.pop(field, None)
        return data


class StudyReference(BaseModel):
    """One included/excluded study (a study may span several citations)."""

    study_id: str  # "Deligiannidis 2021" (Cochrane study label)
    ref_id: str = ""  # the ref-list element's `id` attribute; set unconditionally by _study_from_ref_list
    pmids: list[str] = Field(default_factory=list)
    dois: list[str] = Field(default_factory=list)
    raw_citation: str = ""


class CharacteristicsRow(BaseModel):
    """One study row from a Characteristics-of-studies table (Task 3)."""

    study_id: str
    # The ref-list rid this row was joined to (see data_io/cochrane_xml.py).
    # Included rows: resolved from the table-wrap <caption>'s own <xref
    # rid=...> when present (primary path, _caption_study_id_and_ref_id --
    # 86.8% of rows at cc-by-nc scale), or -- only when the caption carries no
    # xref at all -- from a document-wide index of <xref ref-type="bibr">
    # citation text elsewhere in the review, but ONLY when that label
    # resolves to exactly one included StudyReference
    # (_resolve_missing_included_ref_ids, fallback path (b)). Excluded rows:
    # unchanged from before -- set only for rows parsed via the wide-table
    # fallback (_parse_excluded_wide_table); empty for vertical-table rows.
    ref_id: str = ""
    methods: str = ""
    participants: str = ""
    interventions: str = ""
    outcomes: str = ""
    notes: str = ""
    # Verbatim row (field name -> value) for anything outside the fixed fields.
    raw_fields: dict[str, str] = Field(default_factory=dict)


class ExcludedStudyReason(BaseModel):
    """One excluded study's reason for exclusion (Task 2 part (b)). ``ref_id``
    is the XML rid this was joined on when a join was possible; empty if the
    reason text was recovered but no exact XML-level match to a StudyReference
    existed (e.g. a plain-text wide-table row with no xref)."""

    ref_id: str = ""
    study_id: str
    pmids: list[str] = Field(default_factory=list)
    reason: str = ""


# ---------------------------------------------------------------------------
# Task 2 evidence: RevMan "data package" zip (PMC Supplementary Material).
# 2024-2026-era reviews externalize their included/excluded study reference
# lists there instead of carrying them in the JATS ref-list -- see
# data_io/cochrane_data_package.py. Independent of ReviewDocument: this is a
# separate, durable, provenanced artifact, not folded into StudyReference
# (which predates multi-reference-per-study and can't represent the
# cardinality below without losing data).
# ---------------------------------------------------------------------------
class PackageReferenceEvidence(BaseModel):
    """One reference (citation) attached to a package study.

    A study can carry many references -- up to dozens for a living review
    with continuous updates -- so resolution to a PMID (a later stage, not
    this one) must operate per-reference, not per-study, or it silently
    drops data. ``embedded_pubmed_raw`` is deliberately not named ``pmid``:
    the data package sometimes tags an identifier ``"PUBMED"`` that turns
    out, on inspection, to actually be a mistagged DOI. This module only
    stores it verbatim as an unverified candidate; verifying it is a later
    stage's job, not this one's.
    """

    crs_id: Optional[str] = None
    reference_type: str = ""  # "JOURNAL_ARTICLE" | ... (RevMan reference-type)
    primary: bool = False
    authors: list[str] = Field(default_factory=list)
    title: str = ""
    source: str = ""  # journal/publisher
    pub_year: Optional[int] = None
    volume: str = ""
    issue: str = ""
    pages: str = ""
    # Normalized: any "https://doi.org/" prefix stripped, lowercased, internal
    # whitespace removed (real fixture: "10.1016/ S2213-2600(21)00022-9").
    doi: Optional[str] = None
    embedded_pubmed_raw: Optional[str] = None  # unverified -- see class docstring
    raw_citation: str = ""


class PackageStudyEvidence(BaseModel):
    """One study group (included or excluded) recovered from the data-package
    zip, joined to a Characteristics-of-studies row by exact
    ``text_utils.study_key()`` equality. Mirrors ``StudyReference``/
    ``ExcludedStudyReason`` in spirit, but is its own model because it is
    per-reference (see ``PackageReferenceEvidence``) rather than a flat
    pmid/doi list."""

    study_id: str  # the package's own study "name"; matched via study_key()
    kind: Literal["included", "excluded"]
    crs_id: Optional[str] = None
    exclusion_reason: str = ""  # excluded side only (RIS N1 tag)
    references: list[PackageReferenceEvidence] = Field(default_factory=list)


class Task2Evidence(BaseModel):
    """Durable, provenanced Task 2 evidence parsed from one review's RevMan
    data-package zip, or (see below) its own JATS reference list; saved to
    ``data/interim/{tier}/task2_evidence/{pmcid}.json``.

    Deliberately independent of ``ReviewDocument``/``parse_review_xml``:
    building this never triggers (and is never triggered by) a corpus
    reparse -- it is a standalone offline join stage that a later, separate
    PMID-resolution stage reads. It never resolves a PMID itself.

    ``unmatched_package_study_names``/``unmatched_characteristics_study_ids``
    exist because the join above is *exact* ``study_key()`` equality only --
    the fuzzy/prefix matching ``text_utils.keys_reconcile`` offers elsewhere
    in this repo is deliberately not used here. A package study name with
    zero or more than one matching Characteristics row is reported here,
    never guessed at.

    ``source == "jats_references"`` (added 2026-09-02): built by
    ``data_io/jats_reference_evidence.py`` for a review that has NO RevMan
    data package AND no embedded PMIDs on any of its own ``StudyReference``
    rows -- e.g. PMC12640735 (CD015363), whose 603 JATS ``<ref>`` entries are
    fully structured (authors/title/source/year/volume/issue/pages/DOI) but
    carry no ``<pub-id pub-id-type="pmid">`` at all. For that source,
    ``studies``/``references`` are built directly from the review's own
    ``StudyReference``/``ref-list`` structure rather than a data-package zip,
    so the existing resolution pipeline (``resolve-task2-pmids`` ->
    ``reverify-task2-pmids --offline`` -> ``build-gold``) can still turn them
    into PMIDs.
    """

    pmcid: str
    tier: Tier
    source: Literal["data_package", "jats_references", "supplementary_references", "none"] = "none"
    # sha256 of the source bytes this evidence was built from: the RevMan zip
    # for `data_package`, the review's own JATS XML bytes for
    # `jats_references`; included then excluded HTML bytes concatenated for
    # `supplementary_references`.
    package_sha256: Optional[str] = None
    studies: list[PackageStudyEvidence] = Field(default_factory=list)
    unmatched_package_study_names: list[str] = Field(default_factory=list)
    unmatched_characteristics_study_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Task 2 PMID resolution: verifies each Task2Evidence reference against real
# NCBI records -- see tasks/resolve_task2_pmids.py. Kept separate from
# Task2Evidence (which only ever stores what the data package itself claims,
# unverified) so "what the package says" and "what we could actually confirm
# on PubMed" are never conflated in one record.
# ---------------------------------------------------------------------------
class Task2PmidCandidate(BaseModel):
    """One PMID considered for one reference, via one resolution method.

    Every attempt is recorded here, not just the winner -- an unverified or
    rejected candidate (e.g. a numeric-looking embedded id that turned out
    to belong to a different article) is exactly the kind of "we tried and
    it didn't check out" fact a later audit needs, and silently dropping it
    would make a wrong-but-plausible-looking PMID indistinguishable from one
    that was never considered at all.
    """

    method: Literal[
        "embedded",
        "doi",
        "citation_matcher",
        "bibliographic_search",
        "title_year",
        "title_words",
        "journal_page_search",
        "author_journal_search",
    ]
    candidate_pmid: str  # "" when the method produced no candidate to verify
    # (e.g. ECitMatch itself returned NOT_FOUND/AMBIGUOUS, or a search
    # returned zero hits) -- the attempt is still recorded, just with
    # nothing to EFetch-verify.
    verified: bool
    reject_reason: str = ""


class ReferenceResolution(BaseModel):
    """The resolved-or-exhausted outcome for one ``PackageReferenceEvidence``.

    Deliberately one row per *reference*, not per study: a study can carry
    many references (up to dozens for a long-running living review), and a
    per-study record could only hold one PMID, silently losing every
    reference beyond the first. ``reference_index`` (position within
    ``PackageStudyEvidence.references``) is what makes a row's identity
    unambiguous -- ``crs_id`` is frequently absent on real data, so it can't
    be relied on as the addressing key.

    ``status`` is three-valued rather than a bare ``Optional[resolved_pmid]``
    because "we tried and found nothing" (``unresolved``) and "we tried and
    found more than one candidate that both independently verified"
    (``ambiguous``, ``resolved_pmid`` stays ``None`` -- never picked
    arbitrarily) are both real, distinct, human-actionable outcomes that a
    plain ``None`` cannot tell apart.

    ``cache_key`` is deliberately versioned (``"v1:{method}:{value}"``) so
    that a future change to how a method's key is computed (e.g. a
    normalization fix) can never be silently satisfied by an old row
    computed under different rules -- bump the version prefix and every
    stale cache entry stops matching instead of quietly reusing a wrong
    answer. Persisted to
    ``data/interim/{tier}/pmid_resolution_cache.jsonl``: this file is BOTH
    the durable per-reference audit trail AND the cross-run/cross-reference
    cache (many rows -- for different references that happen to share a
    DOI, embedded id, or citation fingerprint -- can carry byte-identical
    ``cache_key``/``resolved_pmid``/``candidates`` content by design).
    """

    pmcid: str
    tier: Tier
    study_id: str
    kind: Literal["included", "excluded"]
    reference_index: int
    crs_id: Optional[str] = None
    cache_key: str
    status: Literal["resolved", "unresolved", "ambiguous"] = "unresolved"
    resolved_pmid: Optional[str] = None
    method: str = ""
    candidates: list[Task2PmidCandidate] = Field(default_factory=list)
    # Offline, structural classification of WHY this row is unresolved --
    # computed by tasks/resolve_task2_pmids.classify_unresolved as a pure
    # function of the reference itself, never from a search result (CLAUDE.md:
    # a transient empty search must never be recorded as "not in PubMed").
    # Populated only when status == "unresolved"; left "" for every other
    # status. Defaults to "" so an existing on-disk cache row (thousands of
    # them, predating this field) still parses unchanged.
    #
    # "registry_record" / "non_journal_version" / "preprint_version" are the
    # three version-type labels classify_unresolved writes now (issue #17
    # item 6): each is a structural claim about THIS CITED VERSION only, not
    # about the study -- e.g. a conference-abstract reference tagged
    # "non_journal_version" may still have a separate PubMed-indexed journal
    # publication of the same study. "not_in_pubmed" is legacy-only: nothing
    # writes it any more, but it stays in the Literal so pre-rename rows
    # already sitting in pmid_resolution_cache.jsonl still parse;
    # `reverify-task2-pmids --offline` migrates every unresolved row away
    # from it by recomputing unresolved_reason with the current classifier.
    unresolved_reason: Literal[
        "",
        "registry_record",
        "non_journal_version",
        "preprint_version",
        "insufficient_metadata",
        "no_match_found",
        "not_in_pubmed",
    ] = ""


# ---------------------------------------------------------------------------
# Issue #17 step 0: frozen "no verified PubMed PMID" study worklist.
# Built offline by tasks/task2_study_worklist.py from the (already-built)
# pmid_resolution_cache.jsonl + task2_evidence/*.json; never resolves a PMID
# itself. Saved to data/processed/{tier}/task2_study_worklist.jsonl -- under
# processed/ (not interim/), same as gold_review, because this file grows a
# human adjudication payload over time.
# ---------------------------------------------------------------------------
class Task2WorklistReference(BaseModel):
    """Frozen bibliographic snapshot of one reference belonging to a
    ``Task2StudyWorklistEntry``, joined from that reference's
    ``PackageReferenceEvidence`` (bibliographic facts) and its own
    ``ReferenceResolution`` row (resolution outcome) at build time.

    ``candidate_pmids`` deliberately keeps every PMID the resolution
    pipeline considered for THIS reference (pulled from
    ``ReferenceResolution.candidates``) rather than dropping them on the
    floor: for the richer strata (A/B -- see ``Task2StudyWorklistEntry``) a
    previously-considered candidate is exactly the first thing a human
    adjudicator should look at, since it may have been rejected only because
    the pipeline's verification rules are stricter than a human's judgment
    needs to be -- the same "every attempt is a fact worth keeping" argument
    ``Task2PmidCandidate``'s own docstring makes for the live cache. These are
    not all rejections, though: a reference whose own
    ``ReferenceResolution.status`` is ``"ambiguous"`` can carry ``verified``
    candidates here too -- only a non-ambiguous, non-empty ``resolved_pmid``
    triggers the resolved-sibling exemption (see ``Task2StudyWorklistEntry``)
    that would otherwise have kept its study out of the worklist entirely.
    """

    reference_index: int
    crs_id: Optional[str] = None
    reference_type: str = ""
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    source: str = ""
    pub_year: Optional[int] = None
    volume: str = ""
    issue: str = ""
    pages: str = ""
    doi: Optional[str] = None
    embedded_pubmed_raw: Optional[str] = None
    # Copied verbatim from the reference's ReferenceResolution row at build
    # time -- "" for a row whose status isn't "unresolved". See
    # ReferenceResolution.unresolved_reason for what each value structurally
    # claims (and does NOT claim -- e.g. "non_journal_version" is a claim
    # about this cited version only, never that the study has no PubMed
    # version at all).
    # Deliberately a bare str, not ReferenceResolution's Literal: this is a
    # frozen snapshot, and it must keep parsing even after the source
    # Literal's membership changes (e.g. a future rename, or retiring the
    # already-legacy "not_in_pubmed").
    unresolved_reason: str = ""
    candidate_pmids: list[str] = Field(default_factory=list)


class Task2StudyWorklistEntry(BaseModel):
    """One study in issue #17's frozen population of Cochrane studies that
    currently have NO verified PubMed PMID at all.

    Population (computed by ``tasks/task2_study_worklist.build_study_worklist``):
    every study with at least one reference row that is
    ``status == "unresolved"`` and ``unresolved_reason == "no_match_found"``,
    MINUS any such study that also carries a sibling reference already
    ``status == "resolved"`` with a non-empty ``resolved_pmid`` -- a study
    covered by one resolved reference is not a gold-loss risk (issue #17
    owner decision), even though this specific reference never resolved.
    This is a STUDY-level population on purpose: ``Task2Gold`` only needs one
    verified PMID per study, so per-reference gaps that a sibling already
    closes are not worklist material.

    Frozen once built, on purpose: later stages (network candidate
    generation, human adjudication, gold updates) must all read the SAME
    population, or a later, larger ``resolve-task2-pmids`` run could
    silently change what "the worklist" means out from under an adjudicator
    partway through it -- the same problem ``scripts/audit_task2_recall.py``'s
    ``SampleManifest`` solves for its own sample. ``tasks/task2_study_worklist.py``
    enforces this: an existing manifest whose population has drifted is left
    untouched (and the run fails loudly) unless the caller explicitly passes
    ``--refreeze``.

    ``stratum`` (A/B/C/D, computed once at build time from this study's
    joined references -- see the builder module for the exact rule) is a
    ROUTING HINT for human adjudication effort, not a claim about whether the
    study is in PubMed: a "D" stratum (no DOI, no rich+journal metadata) is
    simply a study that will be hard for a human to search for, not one
    that's confirmed absent from PubMed.

    ``verified_pmids`` is POSITIVE-ONLY: a PMID belongs here only once it has
    been POSITIVELY CONFIRMED to be either the same report as one of this
    study's references, or a different report of the same underlying study.
    An empty or failed search must NEVER write anything here -- this is the
    direct study-level application of CLAUDE.md's "never record 'this
    reference is not in PubMed' because a search came back empty" rule, and
    it matters even more here than elsewhere in the pipeline, because this
    worklist's whole population is already built from failed searches
    (``no_match_found`` rows).

    ``adjudicated_by``/``adjudicated_on`` are never stamped by the builder --
    only a human (or automated) adjudication step, a later chunk of issue
    #17, writes them. The builder must stay a pure function of its inputs so
    two runs over an unchanged population produce a byte-identical file.
    """

    pmcid: str
    tier: Tier
    study_id: str
    kind: Literal["included", "excluded"]
    cochrane_id: Optional[str] = None
    stratum: Literal["A", "B", "C", "D"]
    # Excluded side only (PackageStudyEvidence.exclusion_reason, a RIS N1
    # tag) -- real context a human adjudicator needs when deciding whether a
    # candidate PMID plausibly belongs to this study.
    exclusion_reason: str = ""
    references: list[Task2WorklistReference] = Field(default_factory=list)

    # --- adjudication payload (all empty/default at build time) ---
    state: Literal[
        "pending",
        "candidate_found",
        "resolved_same_report",
        "resolved_same_study_other_report",
        "no_verified_pmid",
        "ambiguous",
        "insufficient_metadata",
    ] = "pending"
    verified_pmids: list[str] = Field(default_factory=list)
    rationale: str = ""
    adjudicated_by: str = ""
    adjudicated_on: str = ""  # ISO date; stamped by the adjudication step, not the builder


class Task2AdjudicationLedgerEntry(BaseModel):
    """One human-confirmed PMID <-> study pairing, feeding issue #17's
    study-level Task 2 estimand (owner decision, issue comment 5446536989:
    "手動採用は別の curated ledger に、study key、PMID、`same_report` /
    `same_study_other_report`、根拠、判定者、確認日を残す"). Saved to
    ``data/processed/{tier}/task2_adjudication_ledger.jsonl`` -- under
    ``processed/`` (not ``interim/``), same reasoning as
    ``task2_study_worklist``: this file accumulates human judgment that
    exists nowhere else, not a disposable rebuild of upstream data.

    Distinct from ``Task2StudyWorklistEntry`` on purpose: that model is the
    frozen POPULATION to adjudicate (one row per study, every candidate
    reference attached, adjudication fields starting empty); this is the
    OUTCOME of adjudicating one such row -- one row per POSITIVELY CONFIRMED
    pmid<->study pair, the durable, gold-build-facing record that
    ``tasks/task2_adjudication_ledger.py`` merges into
    ``tasks/search_screen.build_task2_gold``. A worklist entry's own
    ``verified_pmids``/``rationale``/``adjudicated_by``/``adjudicated_on``
    exist for the same judgment at the worklist layer; this ledger is the
    separate, append-only record the owner's plan asks for, not a
    duplicate of them.

    POSITIVE-ONLY -- the same rule as ``Task2StudyWorklistEntry.verified_pmids``
    and CLAUDE.md's "never record 'this reference is not in PubMed' because
    a search came back empty", applied at the study level: a row exists ONLY
    for a PMID a human has positively confirmed to be either the same report
    as one of ``study_id``'s references, or a different report of the same
    underlying study. A failed or empty search NEVER writes a row here --
    there is no "adjudicated: not found" state by design; a study with no
    confirmed PMID simply has no ledger row, exactly like an unconfirmed
    worklist entry stays ``verified_pmids == []``. The NEGATIVE side of that
    same coin -- "this study has no PubMed-indexed record at all, after
    every known candidate was exhausted" -- is deliberately NOT expressed
    here either: that is a separate, study-level terminal determination,
    ``Task2StudyClosure`` (below), reached by a human closing the whole
    worklist entry, not a state this model's own vocabulary has any room
    for.

    ``relation`` mirrors the same-report / same-study-other-report split in
    ``Task2StudyWorklistEntry.state``'s
    ``resolved_same_report``/``resolved_same_study_other_report`` values --
    kept here as the audit trail for a human revisiting the call later;
    ``pmid_to_study_id`` (``Task2Gold``) only needs to know a study's PMID
    was confirmed at all, not which of the two it was.
    """

    pmcid: str
    tier: Tier
    study_id: str
    kind: Literal["included", "excluded"]
    # Constrained (not a bare str) so a writer that bypasses the HTTP
    # endpoint's own regex check -- e.g. a future batch-import CLI -- cannot
    # append a DOI/accession-shaped "pmid" that then flows unchecked into
    # gold. Every row written through the endpoint already satisfies this
    # pattern, so existing on-disk rows revalidate; a malformed row failing
    # loudly on read is the desired behavior.
    pmid: str = Field(pattern=r"^[0-9]{1,9}$")
    relation: Literal["same_report", "same_study_other_report"]
    rationale: str = ""
    adjudicated_by: str
    adjudicated_on: str  # ISO date string, e.g. "2026-08-28"


class Task2CandidateRejection(BaseModel):
    """One human verdict that a specific candidate PMID is NOT the study it
    was queued against. Saved to
    ``data/processed/{tier}/task2_candidate_rejection.jsonl`` -- under
    ``processed/`` (not ``interim/``), same reasoning as
    ``task2_adjudication_ledger``: this file accumulates human judgment that
    exists nowhere else, not a disposable rebuild of upstream data.

    This is the mirror image of ``Task2AdjudicationLedgerEntry`` -- but NOT
    its logical negation. The ledger records a POSITIVE determination that a
    candidate PMID IS this study; this model records an equally POSITIVE
    determination that a candidate PMID IS NOT this study. Both are verdicts
    about one specific candidate PMID that was actually surfaced to a human
    for this study -- neither one is, and neither should ever be read as, a
    claim that the underlying study has no PubMed-indexed record at all.
    That claim belongs only to a study-level terminal determination (e.g.
    ``no_verified_pmid``/``insufficient_metadata``/``ambiguous`` on
    ``Task2StudyWorklistEntry.state``), reached by a human closing the whole
    study -- a separate, later decision this model plays no part in. See
    ``Task2StudyClosure`` (below) for that determination.
    CLAUDE.md's rule against recording "this reference is not in PubMed"
    from a search that simply came back empty applies here for the same
    reason it applies to the ledger: an empty search is not evidence of
    absence, and rejecting one candidate is not evidence the study has no
    other, still-unseen candidate.

    Deliberately excluded from gold: a rejection narrows what a human still
    has to look at, and never adds to or subtracts from ``Task2Gold`` --
    ``tasks/build_gold.py`` and ``tasks/search_screen.py`` have no knowledge
    of this file's existence.

    ``rationale`` is OPTIONAL (2026-09-15 owner decision): the positive
    determination this model records is the human's explicit action --
    rejecting one specific candidate PMID after viewing the side-by-side
    comparison the adjudication UI renders -- not the presence of typed
    text. That action is already the load-bearing fact distinguishing a
    rejection from CLAUDE.md's forbidden "the search came back empty, so
    record it as absent": there is no "empty search" state in this model's
    vocabulary at all, since a row only ever exists once a human has looked
    at a specific candidate and rejected it. The UI still pre-fills the
    rejection textarea from the queue edge's ``auto_rationale`` and a
    reviewer may edit or replace it, but an empty rationale is accepted.
    ``pmid``'s pattern stays schema-level (not just an HTTP endpoint's own
    check) for the same reason it always was: a writer that bypasses that
    endpoint (e.g. a future batch-import CLI) must not be able to append a
    rejection with no candidate PMID at all.
    """

    pmcid: str
    tier: Tier
    study_id: str
    kind: Literal["included", "excluded"]
    # Same constraint, same reason as Task2AdjudicationLedgerEntry.pmid: a
    # writer that bypasses the HTTP endpoint's own regex check -- e.g. a
    # future batch-import CLI -- cannot append a DOI/accession-shaped
    # "pmid" that would then be compared unchecked against queue
    # candidate_pmid values.
    pmid: str = Field(pattern=r"^[0-9]{1,9}$")  # the rejected candidate PMID
    # Optional (2026-09-15 owner decision) -- see this model's own docstring
    # for why: the positive determination is the human's explicit rejection
    # of this one candidate PMID, not the presence of free-text. A non-empty
    # value is still stored exactly as typed, same as every other free-text
    # field in this module.
    rationale: str = ""
    adjudicated_by: str
    adjudicated_on: str  # ISO date string, e.g. "2026-08-28"


class Task2StudyClosure(BaseModel):
    """One human verdict that a STUDY -- not a single candidate PMID -- is
    being closed out of issue #17's human queue: no further candidate is
    expected to turn up (or none can be judged at all). Saved to
    ``data/processed/{tier}/task2_study_closure.jsonl`` -- under
    ``processed/`` (not ``interim/``), same reasoning as
    ``task2_candidate_rejection``/``task2_adjudication_ledger``: this file
    accumulates human judgment that exists nowhere else, not a disposable
    rebuild of upstream data.

    This is a POSITIVE human determination, the same family as
    ``Task2AdjudicationLedgerEntry`` (this PMID IS this study) and
    ``Task2CandidateRejection`` (this candidate PMID is NOT this study) --
    but its SUBJECT is different: those two are verdicts about ONE candidate
    PMID a human actually looked at; this one is a verdict about the STUDY
    ITSELF, closing the whole worklist entry. Both of those models' own
    docstrings point here for exactly this claim ("that claim belongs only
    to a study-level terminal determination... reached by a human closing
    the whole study") -- this is that determination.

    PMID-FREE ON PURPOSE, unlike the ledger/rejection: closing a study never
    names a PMID -- a ``pending`` study with zero candidates can close on
    ``no_verified_pmid`` having seen nothing at all, so there is no PMID to
    attach a verdict to. Never increases or decreases any PMID count
    anywhere, so it has ZERO effect on gold: ``tasks/build_gold.py`` and
    ``tasks/search_screen.py`` have no knowledge of this file's existence --
    the same guarantee ``Task2CandidateRejection``'s own docstring gives for
    rejections. Likewise never folded back into
    ``Task2StudyWorklistEntry.state`` by ``tasks/process_study_worklist.py``
    -- that module is untouched by this feature; a study's closed/open
    status is projected live, at read time, by
    ``tasks/task2_study_status.py``, not written into the frozen worklist
    row.

    ``reason`` reuses the exact three human-terminal vocabulary values
    ``Task2StudyWorklistEntry.state`` already carries
    (``no_verified_pmid``/``ambiguous``/``insufficient_metadata``) -- see
    that field's own ``Literal`` for what each means; this model does not
    reinterpret them, only records which one a human chose for this study
    and why.

    ``rationale`` is OPTIONAL (2026-09-15 owner decision, same reasoning as
    ``Task2CandidateRejection.rationale``): the "positive determination, not
    an empty-search inference" guarantee for a closure is already carried by
    the still-required ``reason`` (the three-value ``Literal`` below) and the
    human's explicit action of closing the study in the adjudication UI --
    between them they record WHICH terminal state a human chose and THAT a
    human chose it. Free-text ``rationale`` added nothing beyond that and is
    now friction, not a guarantee; a non-empty value is still stored exactly
    as typed when a reviewer writes one.

    ``search_attestations`` is a SEARCH-SURFACE AUDIT TRAIL, not evidence --
    it records WHAT the adjudicator says they searched (e.g. "PubMed title
    phrase", "author + journal", "registry accession", "Crossref/OpenAlex"),
    never a query string or a result set; this module trusts the human
    self-report as-is and stores each entry VERBATIM (no normalization or
    dedup). OPTIONAL (2026-09-15 owner decision): defaults to an empty list,
    and an omitted field or an explicit ``[]`` are both accepted -- a study
    can be closed with no stated search surface at all, the same "human's
    explicit close action is the guarantee" reasoning ``rationale`` above
    gives, plus (for ``no_verified_pmid``) the server's own existing guard
    that every known candidate on the study is already settled before a
    closure is accepted. An entry that IS present must still be non-blank
    after stripping, and entries are stored verbatim with no dedup.

    Schema-level enforcement below only rejects a blank entry inside
    ``search_attestations`` -- it does NOT require the list to be non-empty,
    so a writer that bypasses the HTTP endpoint (e.g. a future batch-import
    CLI) can append a closure with no stated search surface at all; that is
    now an accepted shape, not a gap.

    ``known_candidate_pmids`` fixes what this closure's judgment was actually
    MADE AGAINST: the exact set of candidate PMIDs sitting on this study's
    adjudication-queue edges at the moment it was closed. This is a
    MACHINE-OBSERVED FACT, not a human self-report -- distinct in kind from
    ``search_attestations`` above (what a human SAYS they searched) -- and it
    exists so ``tasks/task2_study_status.effective_study_status`` can tell
    "a candidate that was already known and accounted for when this study
    was closed" apart from "a candidate that showed up only AFTER closure"
    (e.g. from a later ``discover-study-candidates`` run once
    ``DISCOVERY_QUERY_VERSION`` bumps, or from a later ``resolve-task2-pmids``
    pass) -- only the latter can invalidate the closure's premise. STAMPED
    SERVER-SIDE ONLY: ``review_app/app.py``'s ``post_adjudication_close``
    unconditionally overwrites whatever value a client sends with the
    queue's own candidate PMIDs at write time, the exact same "a client's
    value is trusted for comparison, never written to disk unverified"
    treatment ``TaskVerdict.gold_hash`` gets (see that field's docstring) --
    for the identical reason: a field that exists to make a human record
    (or a later staleness check) trustworthy must not be a plain client
    input a writer could fake. Defaults to an empty list so every
    closure written before this field existed (on disk: zero rows, as of
    this field's introduction -- there is no migration burden) still
    parses; an empty list is also the CONSERVATIVE reading for
    ``effective_study_status``'s staleness check -- it means "no candidate
    was known to be accounted for", so EVERY still-unsettled candidate on
    such a row reads as new and pushes the closure toward ``stale``, rather
    than staying silently closed. Losing track of a legacy closure by
    surfacing it for re-review is the safe failure direction; staying
    closed and burying a real candidate is not.
    """

    pmcid: str
    tier: Tier
    study_id: str
    kind: Literal["included", "excluded"]
    reason: Literal["no_verified_pmid", "ambiguous", "insufficient_metadata"]
    # Optional (2026-09-15 owner decision) -- see this model's own docstring
    # for why: `reason` plus the human's explicit close action in the UI
    # already carry the "positive determination, not an empty-search
    # inference" guarantee. A non-empty value is still stored exactly as
    # typed when a reviewer writes one.
    rationale: str = ""
    # Optional (2026-09-15 owner decision) -- see this model's own docstring
    # for why: a study can be closed with no stated search surface at all.
    # An entry that IS present must still be non-blank after stripping (see
    # _attestations_reject_blank_entries below).
    search_attestations: list[str] = Field(default_factory=list)
    known_candidate_pmids: list[str] = Field(default_factory=list)
    adjudicated_by: str
    adjudicated_on: str  # ISO date string, e.g. "2026-08-28"

    @field_validator("search_attestations")
    @classmethod
    def _attestations_reject_blank_entries(cls, value: list[str]) -> list[str]:
        # No longer requires at least one entry (2026-09-15 owner decision)
        # -- an empty list is accepted. Still rejects a blank entry among
        # the ones that ARE present, the same non-blank-after-stripping rule
        # as before.
        if any(not v.strip() for v in value):
            raise ValueError(
                "search_attestations entries must not be empty or whitespace-only"
            )
        return value


class Task2AdjudicationQueueRow(BaseModel):
    """One ``(study, reference, candidate PMID)`` edge awaiting human
    adjudication -- regenerated FROM SCRATCH by every ``process-study-worklist``
    run (``tasks/process_study_worklist.py``) and saved to
    ``data/processed/{tier}/task2_adjudication_queue.jsonl``.

    This file is a machine-rebuilt VIEW, never a place to write a human
    judgment: a human's decision belongs in
    ``data/processed/{tier}/task2_adjudication_ledger.jsonl``
    (``Task2AdjudicationLedgerEntry``) instead, and the next
    ``process-study-worklist`` run folds that ledger back into
    ``task2_study_worklist.jsonl``'s adjudication state (see that module).
    Any edit made directly to this file is silently discarded the next time
    it is regenerated.

    One row per EDGE, not per study or per reference: a study can carry
    several references, each with its own set of still-unverified candidate
    PMIDs, and collapsing to one row per study/reference would either lose
    candidates or force an arbitrary pick. The edge set is driven purely by
    candidates, independent of the owning study's
    ``Task2StudyWorklistEntry.state`` -- a study already
    ``resolved_same_report`` via one reference can still surface OTHER,
    still-unresolved references' candidates here, because a sibling being
    resolved does not mean every reference is.

    A reference contributes NO rows once ITS OWN ``ReferenceResolution.status
    == "resolved"`` in the current ``pmid_resolution_cache.jsonl`` -- that
    reference no longer needs a human's judgment. ``candidate_pmid`` values
    are the union of the worklist's frozen ``Task2WorklistReference.
    candidate_pmids`` snapshot and whatever the CURRENT cache row for that
    reference carries -- so a candidate a later resolve/reverify run
    rejected (or a fresh one it added) both show up, even though the frozen
    snapshot alone cannot see either.

    ``proposed_by_methods``/``reject_reasons`` are read off the CURRENT
    cache row's ``Task2PmidCandidate`` entries for this exact
    ``candidate_pmid`` -- empty for a candidate that only exists in the
    frozen snapshot (its originating method/rejection is no longer live).
    The ``record_*`` fields are a snapshot of ``efetch_record_cache.jsonl``
    for ``candidate_pmid``, joined offline -- never fetched here (this
    module makes no network calls); left empty/``None`` when the cache has
    no cached record for that PMID.
    """

    # --- study identification ---
    pmcid: str
    tier: Tier
    study_id: str
    kind: Literal["included", "excluded"]
    cochrane_id: Optional[str] = None
    stratum: Literal["A", "B", "C", "D"]
    exclusion_reason: str = ""

    # --- reference bibliographic snapshot (from Task2WorklistReference) ---
    reference_index: int
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    source: str = ""
    pub_year: Optional[int] = None
    volume: str = ""
    issue: str = ""
    pages: str = ""
    doi: Optional[str] = None

    # --- candidate ---
    candidate_pmid: str
    proposed_by_methods: list[str] = Field(default_factory=list)
    reject_reasons: list[str] = Field(default_factory=list)
    # Whether the CURRENT verify_candidate (unmodified -- see
    # tasks/resolve_task2_pmids.verify_candidate) accepts this candidate
    # against this reference: True if EITHER the resolution cache's own
    # Task2PmidCandidate.verified is True for this pmid, OR (issue #17 study-
    # level chunk B) a Task2DiscoveryRow candidate for this reference carries
    # this pmid with verify_accepted=True. This is a PRIORITY SIGNAL for the
    # human queue, never an auto-adopt: a candidate can appear here with
    # verifier_accepted=False (verify_candidate rejected it, e.g. on a year
    # mismatch) and still be exactly the row a human should look at first --
    # rejection is a matching-rule artifact, not proof the candidate is wrong.
    verifier_accepted: bool = False

    # --- candidate-side EFetch snapshot (efetch_record_cache.jsonl), offline
    # join only -- see class docstring. Empty/None when no cached record. ---
    record_title: str = ""
    record_journal: str = ""
    record_year: Optional[int] = None
    record_volume: str = ""
    record_first_page: str = ""
    record_authors: list[str] = Field(default_factory=list)
    # PubMed <CollectiveName> author(s), e.g. a study-group/consortium byline
    # -- see ArticleRecord.collective_authors' docstring on the collective-
    # author waiver. A candidate record whose only "author" is a
    # CollectiveName parses record_authors == [] and must still be
    # comparable against a reference's personal-name citation, so this is
    # kept separate rather than merged into record_authors.
    record_collective_authors: list[str] = Field(default_factory=list)
    record_doi: Optional[str] = None


# ---------------------------------------------------------------------------
# Issue #17 study-level chunk B: network candidate DISCOVERY for a frozen
# worklist reference (see tasks/discover_study_candidates.py). Independent of
# ReferenceResolution/Task2PmidCandidate above on purpose -- this is a
# year-FREE title+author search over references the year-anchored
# resolve-task2-pmids pipeline already gave up on (``no_match_found``), so a
# reference with a wrong/missing year in the source citation gets a second,
# structurally different chance. NEVER auto-adopts a candidate: every row
# here is triage material for a human, fed into
# tasks/process_study_worklist.build_adjudication_queue alongside the
# existing resolution-cache candidates. verify_candidate itself (see
# tasks/resolve_task2_pmids.py) is never modified or loosened for this --
# only the SEARCH is looser (no year term); a loosened search must never
# become a loosened match (CLAUDE.md).
# ---------------------------------------------------------------------------
class Task2DiscoveryCandidate(BaseModel):
    """One PMID a discovery search surfaced for one worklist reference, with
    the CURRENT (unmodified) ``verify_candidate``'s verdict attached purely
    as a priority signal for the human queue -- see
    ``Task2AdjudicationQueueRow.verifier_accepted``'s docstring for why a
    rejected candidate is still worth recording, not proof of a wrong PMID."""

    pmid: str
    verify_accepted: bool = False
    reject_reason: str = ""  # "" when verify_accepted is True


class Task2DiscoveryRow(BaseModel):
    """Frozen discovery result for one worklist reference; saved to
    ``data/interim/{tier}/study_worklist_discovery.jsonl``
    (:func:`paths.tier_paths`'s ``"study_worklist_discovery"`` key). One row
    per reference identity (``pmcid``/``study_id``/``kind``/
    ``reference_index`` -- the same 4-tuple ``ReferenceResolution``'s own
    docstring names as unambiguous), appended once per reference per
    discovery run and read back through
    :func:`tasks.discover_study_candidates.compact_discovery_rows` (same
    same-key-last-wins convention as
    ``tasks.resolve_task2_pmids.compact_resolution_rows`` -- see that
    function's docstring and CLAUDE.md's "Resolve cache needs compaction"
    note for why a reader, not just a writer, must dedupe).

    ``query_version`` is this row's discovery STRATEGY version (bumped
    whenever the query-building logic changes materially) -- a row whose
    ``query_version`` is behind the code's current constant is treated as
    stale and re-attempted on the next discovery run even without
    ``--refresh``, the same "bump the version, stale rows stop matching"
    convention ``ReferenceResolution.cache_key``'s versioning uses.

    ``outcome`` is a CLAIM ABOUT THE QUERIES THEMSELVES, never about PubMed's
    actual contents (CLAUDE.md: "never record 'this reference is not in
    PubMed' because a search came back empty"):

    - ``"no_hits"``: every query this row's ``queries`` records ran to
      completion and returned zero hits. This caches "this exact query
      strategy found nothing" -- it is NOT a claim that no PubMed-indexed
      version of the study exists; a later, different query strategy (a
      ``query_version`` bump) may still find it.
    - ``"query_too_broad"``: at least one query exceeded the hit cap and was
      never fetched, and no OTHER query in this row found a within-cap,
      non-empty result either. Deliberately distinct from ``"no_hits"`` --
      unlike a genuine zero-hit query, an over-cap query never actually
      looked at its results, so this is a signal worth surfacing to a human
      or a later, narrower discovery wave, not silently folding into
      ``"no_hits"``.
    - ``"candidates_found"``: some query returned 1..cap hits; ``candidates``
      is non-empty (every hit from that query, EFetch-verified).

    ``queries`` records the exact ESearch ``term`` strings actually issued,
    in the order tried -- deliberately never includes an API key (CLAUDE.md:
    never let a request URL/query carry a credential into a log/persisted
    file; this module's queries never contain one to begin with, since the
    key travels as a separate request parameter, not inside ``term``)."""

    pmcid: str
    tier: Tier
    study_id: str
    kind: Literal["included", "excluded"]
    reference_index: int
    query_version: int
    searched_on: str  # ISO date
    outcome: Literal["candidates_found", "no_hits", "query_too_broad"]
    queries: list[str] = Field(default_factory=list)
    candidates: list[Task2DiscoveryCandidate] = Field(default_factory=list)


class ReviewDocument(BaseModel):
    """Parsed result for one review; saved to
    ``data/interim/{tier}/parsed/PMC*.json``."""

    pmcid: str
    tier: Tier
    license: str = ""
    cochrane_id: Optional[str] = None
    pmid: Optional[str] = None
    doi: Optional[str] = None
    title: str = ""
    article_type: str = "unknown"  # systematic-review | protocol | unknown
    pub_year: Optional[int] = None

    # --- Task 1 raw material ---
    objectives: str = ""
    eligibility: EligibilityCriteria = Field(default_factory=EligibilityCriteria)
    search_methods_text: str = ""  # "Search methods" prose
    search_strategies: list[SearchStrategy] = Field(default_factory=list)

    # --- Task 2/3 raw material ---
    included_studies: list[StudyReference] = Field(default_factory=list)
    excluded_studies: list[StudyReference] = Field(default_factory=list)
    awaiting_studies: list[StudyReference] = Field(default_factory=list)
    characteristics_included: list[CharacteristicsRow] = Field(default_factory=list)
    characteristics_excluded: list[CharacteristicsRow] = Field(default_factory=list)

    # --- overview-of-reviews raw material (article_type == "overview") ---
    # "References to included/excluded reviews": the included unit is a
    # Cochrane review (StudyReference.study_id is the review's citation label,
    # not a primary study). Not consumed by Task 2/3 gold.
    included_reviews: list[StudyReference] = Field(default_factory=list)
    excluded_reviews: list[StudyReference] = Field(default_factory=list)

    # --- parse diagnostics ---
    parse_warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Phase D: gold labels (per task). Every gold row carries ``tier``.
# ---------------------------------------------------------------------------
class Task1Gold(BaseModel):
    pmcid: str
    tier: Tier
    cochrane_id: Optional[str] = None
    objectives: str = ""
    eligibility: EligibilityCriteria
    search_strategies: list[SearchStrategy]
    needs_review: bool = False  # flag for expert validation


# ---------------------------------------------------------------------------
# Task 2 label conflicts: a PMID that lands in BOTH `included_pmids` and
# `excluded_pmids` for the same review -- see `tasks/task2_label_conflicts.py`
# for the resolver that produces these rows and `corpus/policy.py`'s
# TASK2_PMID_MISATTRIBUTIONS for the owner-maintained override list it reads.
# Owner decision, 2026-09-22: a review's own raw JATS XML / data package was
# read by hand for every such PMID in the `cc-by` tier (13 rows / 8 reviews).
# The default reading is `duplicate_reference` -- a DIFFERENT VERSION of the
# same underlying study (a duplicate publication, a post-hoc analysis, a
# thesis of an already-included journal article, ...) is cited on both the
# included and excluded side, exactly as the review's own text has it; the
# PMID resolves to `included` in that default case. A PMID that instead
# belongs to a genuinely DIFFERENT study, and was only attached to the wrong
# side's reference by a citation error in the source review (confirmed by
# reading the raw XML, never guessed at), is a `misattributed_pmid` --
# handled only through `corpus/policy.py`'s hand-maintained
# TASK2_PMID_MISATTRIBUTIONS allowlist, never a threshold, for the same
# reason `JATS_REFERENCE_EVIDENCE_REVIEWS`/`EMPTY_REVIEWS` are lists rather
# than rules: each entry is a deliberate, per-PMID human confirmation.
# ---------------------------------------------------------------------------
class Task2LabelConflict(BaseModel):
    """One PMID that was resolved out of a same-review included/excluded
    label conflict by `tasks/task2_label_conflicts.resolve_task2_label_conflicts`.

    Kept as its own gold-adjacent record (not folded into free text on
    `ExcludedStudyReason`/`Task2Gold`) so a consumer -- most concretely, the
    Task 1 search-strategy evaluator this field exists to unblock -- can
    mechanically pull every conflict-resolved PMID out of gold and exclude it
    from precision/recall scoring, rather than parsing prose to find them.
    """

    pmid: str
    # Which label this PMID was actually kept under in `Task2Gold` after
    # resolution: "included" means it was dropped from `excluded_pmids`
    # (and from every `ExcludedStudyReason.pmids` list) but stays in
    # `included_pmids`; "excluded" means the reverse.
    resolved_label: Literal["included", "excluded"]
    # "duplicate_reference": the review's own text genuinely cites this PMID
    # on both the included side (one version of a study) and the excluded
    # side (a different version of the SAME study -- a duplicate
    # publication, post-hoc analysis, or thesis of an already-included
    # article). "misattributed_pmid": a different study's PMID was attached
    # to the wrong side's reference by a citation error in the source
    # review, resolved only via `corpus/policy.py`'s owner-confirmed
    # TASK2_PMID_MISATTRIBUTIONS allowlist.
    kind: Literal["duplicate_reference", "misattributed_pmid"]
    # The included-side and excluded-side study(ies) this PMID was attached
    # to before resolution (see the resolver's own docstring for how each is
    # derived from `Task2Gold.pmid_to_study_id`/`excluded_reasons`).
    included_study_ids: list[str] = Field(default_factory=list)
    excluded_study_ids: list[str] = Field(default_factory=list)
    # The excluded-side reason text(s) this PMID carried before resolution
    # (the review's own wording, joined with " / " when more than one
    # ExcludedStudyReason row named this PMID; "" when none did).
    excluded_reason: str = ""
    # The owner's confirmation note from TASK2_PMID_MISATTRIBUTIONS -- empty
    # for the default `duplicate_reference` resolution, which needed no
    # per-PMID human override to reach.
    note: str = ""


class Task2Gold(BaseModel):
    pmcid: str
    tier: Tier
    cochrane_id: Optional[str] = None
    included_pmids: list[str] = Field(default_factory=list)
    excluded_pmids: list[str] = Field(default_factory=list)
    # included studies for which no PMID could be resolved (study_id list)
    included_without_pmid: list[str] = Field(default_factory=list)
    # Study-ref-level exclusion reasons; populated by a later chunk of this
    # feature (join logic built from excluded_studies + characteristics_excluded).
    # Kept at the study-ref level (not flattened to a PMID -> reason dict) because
    # a single PMID can appear under more than one excluded-study ref with
    # conflicting reason text -- PMID-level ambiguity is resolved explicitly at
    # scoring time, not silently by dict-key overwrite here.
    excluded_reasons: list[ExcludedStudyReason] = Field(default_factory=list)
    # PMID -> "package_{method}" (e.g. "package_doi", "package_citation_matcher"),
    # for every pmid added via Task2Evidence/ReferenceResolution merging in
    # `tasks/search_screen.build_task2_gold`. A pmid already present in
    # `review.included_studies`/`review.excluded_studies` before that merging
    # -- whether from a real categorized ref-list, the bare-<ref> fix, or this
    # feature's own legacy-flat-ref salvage -- deliberately gets NO entry here:
    # absence means "recovered directly from the review's own XML, no PubMed
    # lookup involved", one real category, never conflated with a
    # network-verified resolution.
    pmid_provenance: dict[str, str] = Field(default_factory=dict)
    needs_review: bool = False
    # --- issue #17 study-level estimand (owner decision, issue comment
    # 5446536989): "Primary score は PMID 数ではなく study ID に縮約して
    # 計算" -- eval/metrics.score_task2 reduces both prediction and gold
    # PMIDs through this map before scoring.
    #
    # PMID -> the study identities (`text_utils.study_key(study_id)`, NOT
    # raw study_id/CRS labels) it belongs to, for EVERY pmid in
    # `included_pmids`/`excluded_pmids`. Built in ONE place --
    # `tasks/search_screen.build_task2_gold` -- from the exact same sources
    # that build `included_pmids`/`excluded_pmids` (native
    # `review.included_studies`/`excluded_studies`, the evidence-merge
    # `*_by_key` dicts, and the curated `Task2AdjudicationLedgerEntry`
    # ledger), so this map can never disagree with those two lists about
    # which pmids exist -- computing it independently (e.g. from a
    # differently-shaped pass over the same review) is exactly the kind of
    # drift this field must not have.
    #
    # A pmid that legitimately names more than one study -- real, not
    # hypothetical: see `excluded_reasons`'s own docstring above for a pmid
    # shared by two excluded-study refs -- maps to ALL of them, which is why
    # the value is a LIST and not a single study_key. Measured over the
    # built corpus (531 reviews, both tiers): 453 pmids across 120 reviews
    # name more than one study, one of them naming 7. Collapsing those to a
    # single winner would drop 580 study associations out of the reference
    # standard `eval/metrics.score_task2` scores against -- i.e. it would
    # shrink the study population of 120 reviews -- which is precisely what
    # a STUDY-level estimand must not do.
    #
    # The list is `sorted(set(...))`, deterministic independent of dict/set
    # iteration order upstream, which is what makes two builds of the same
    # inputs byte-identical; an insertion-ordered list would not survive
    # e.g. a set() reordering between Python runs.
    #
    # Additive field: absent from gold JSONL written before this existed,
    # defaults to {} there -- see eval/metrics.score_task2's documented
    # backward-compatible degeneration (empty map -> per-pmid identity,
    # numerically identical to the old flat-PMID-set score) for what that
    # means for scoring.
    pmid_to_study_id: dict[str, list[str]] = Field(default_factory=dict)
    # The report-level PMID reference standard the owner's plan names
    # explicitly ("`all_verified_pmids`: study に対応すると確認された全
    # PMID"). This is EXACTLY `sorted(pmid_to_study_id)` -- a derived VIEW
    # of that map's key set, never an independently-built second opinion.
    # Do not read a mismatch between this list and
    # `sorted(pmid_to_study_id)` as two signals to reconcile: there is only
    # one signal (`pmid_to_study_id`), and a mismatch would mean the
    # builder failed to construct them together, not that either one is
    # "more right". Kept as its own field anyway (instead of making every
    # caller recompute the sort) because eval/scoring's secondary
    # report-level `included_pmids`/`excluded_pmids` diagnostics are scored
    # against precisely this reference standard.
    all_verified_pmids: list[str] = Field(default_factory=list)
    # PMIDs that landed in BOTH included_pmids and excluded_pmids before
    # resolution, and how `tasks/task2_label_conflicts.resolve_task2_label_conflicts`
    # resolved each one -- see `Task2LabelConflict`'s own docstring above.
    # Sorted by pmid, deterministic like `all_verified_pmids`. Empty for
    # every review with no such conflict (the overwhelming majority) and for
    # every gold row built before this field existed. Additive field: absent
    # from gold JSONL written before this existed, defaults to [] there.
    label_conflicts: list[Task2LabelConflict] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _drop_empty_label_conflicts(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Omit ``label_conflicts`` from serialized output entirely when it
        is empty -- the overwhelming majority of reviews.

        ``eval/audit_worklist.py``'s gold-review hash is
        ``hashing.record_sha256(row.model_dump(mode="json"))``, and adding
        ``label_conflicts`` as an ordinary field (even with a ``[]``
        default) would put a ``"label_conflicts": []`` key into EVERY Task 2
        gold row's serialized JSON, changing that hash for every review --
        not just the (today: 8 `cc-by`) reviews this field actually has
        content for -- and marking every already-recorded Task 2
        gold-review verdict stale for no real reason. Same "only the
        affected rows' hash may change" guarantee
        ``tasks/task1_corrections.py``'s module docstring makes for
        the loaded Task 1 corrections, enforced here structurally instead of by
        convention: applies to ``model_dump()``/``model_dump_json()`` alike
        (both route through this serializer), in any mode, because the key
        is dropped from the wrapped ``dict`` itself rather than by a
        mode-specific include/exclude rule. A non-empty ``label_conflicts``
        is serialized normally (key present, populated) -- only the empty
        case is special-cased. Reading a gold row with no
        ``label_conflicts`` key back in (``Task2Gold.model_validate_json``)
        still works unchanged: the field's ``default_factory=list`` fills it
        in as ``[]``, exactly as for any other field JSON never had until it
        was added.
        """
        data = handler(self)
        if not self.label_conflicts:
            data.pop("label_conflicts", None)
        return data


class Task3Gold(BaseModel):
    pmcid: str
    tier: Tier
    cochrane_id: Optional[str] = None
    included_study_ids: list[str] = Field(default_factory=list)
    extraction_schema: list[str] = Field(default_factory=list)  # sheet columns
    rows: list[CharacteristicsRow] = Field(default_factory=list)
    needs_review: bool = False
    # A Cochrane review names studies under TWO independent naming schemes --
    # `included_study_ids` (ref-list labels, e.g. "Anh 2011") and `rows`
    # (Characteristics-table labels, e.g. "RV1 Anh 2011-PHL") -- and the owner
    # decision is that the ref-list is study *identity*; `rows` is deliberately
    # NOT renamed/merged onto that identity (renaming would collapse multiple
    # per-site Characteristics rows for one multi-site trial, e.g. "RV5 Armah
    # 2010-GHA"/"-KEN"/"-MLI", onto the single ref-list label "Armah 2010" via
    # dict-key overwrite, silently losing rows). This field is the join table
    # instead: `CharacteristicsRow.ref_id` (a row's own ref-list rid, set by
    # data_io/cochrane_xml.py) -> the ref-list study_id it names. A consumer
    # (the Task 3 scorer) can recover a row's ref-list identity through this
    # map without ever touching `rows` itself. Values legitimately repeat
    # (several rows' ref_ids can map to the same ref-list study_id); this is
    # fine and by design, since the dict is keyed by each row's own ref_id, not
    # by the shared target label, so no row's entry is ever overwritten by
    # another's. Empty when a row's ref_id could not be resolved to a real
    # included StudyReference (see cochrane_xml.py) or when the review has no
    # included ref-list at all. Additive field: absent from gold JSONL written
    # before this existed, and defaults to {} there.
    ref_id_to_study_id: dict[str, str] = Field(default_factory=dict)


class ScreeningRecord(BaseModel):
    """One PubMed record with its included/excluded screening label (Task 2
    enrichment). Title/abstract are fetched from PubMed so a model can be scored
    on screening the record from the review's search strategy."""

    pmid: str
    title: str = ""
    abstract: str = ""
    label: Literal["included", "excluded"]
    # Only meaningful when label == "excluded"; stays "" for "included" records
    # and for excluded records whose reason couldn't be resolved or was
    # ambiguous across multiple ExcludedStudyReason entries (see
    # ScreeningDataset.ambiguous_reason_pmids).
    exclusion_reason: str = ""
    # Set only for a PMID that Task2Gold.label_conflicts resolved (i.e. one
    # that was in BOTH included_pmids and excluded_pmids before resolution;
    # see Task2LabelConflict's docstring). "" for every ordinary record --
    # which is the overwhelming majority, since gold resolves a conflict to
    # one label before this dataset is even built.
    label_conflict_kind: str = ""
    # The study id(s) this PMID was attached to on the OPPOSITE side from
    # `label` before resolution (Task2LabelConflict.excluded_study_ids when
    # label == "included", Task2LabelConflict.included_study_ids when
    # label == "excluded"). Empty unless label_conflict_kind is set.
    conflicting_study_ids: list[str] = Field(default_factory=list)


class ScreeningFulltextManifestRow(BaseModel):
    """Local OA evidence pinned to one review/candidate pair."""

    pmcid: str
    pmid: str
    report_pmcid: str
    xml_url: str
    xml_md5: str
    license: str
    label: Literal["included", "excluded"]


class ScreeningDataset(BaseModel):
    """The screening dataset for one review: its included/excluded PMIDs
    enriched with title/abstract. Never exported, in EITHER tier -- the
    embedded abstract text carries the article's publisher's copyright, not
    Cochrane's, regardless of the review's own licence."""

    pmcid: str
    tier: Tier
    cochrane_id: Optional[str] = None
    records: list[ScreeningRecord] = Field(default_factory=list)
    # PMIDs in the gold that PubMed returned no record for (withdrawn, etc.).
    unresolved_pmids: list[str] = Field(default_factory=list)
    # PMIDs that appeared in BOTH included_pmids and excluded_pmids in the
    # gold; no ScreeningRecord is emitted for these at all, they are just
    # listed here for a human validator to look at.
    ambiguous_label_pmids: list[str] = Field(default_factory=list)
    # Excluded PMIDs that map to more than one distinct reason text across
    # different excluded-study-refs; a ScreeningRecord IS still emitted for
    # these (label="excluded"), but exclusion_reason is left "" rather than
    # guessing which reason to use.
    ambiguous_reason_pmids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# External Task 2 screening data: Chan/He/Leung/Verspoor 2025 ("A comprehensive
# systematic review dataset...", Research Synthesis Methods), Mendeley DOI
# 10.17632/7sgmg89zb6.1, CC BY 4.0. Pre-built title/abstract screening candidates
# across ~8.6k Cochrane reviews -- independent of this repo's own PMC/XML
# pipeline (no PMCID, keyed by Cochrane ID instead), so kept as its own record
# type rather than retrofit into ScreeningRecord/ScreeningDataset above.
# ---------------------------------------------------------------------------
class ExternalScreeningRecord(BaseModel):
    """One title/abstract screening candidate from the Chen et al. 2025
    external dataset. Three-way label distinguishes the two boundaries Task 2
    cares about (CLAUDE.md): did the candidate advance past title/abstract
    screening, and was it finally included. ``excluded`` (no stage known) is
    used only for the ``manual_search`` split, which carries a plain
    included/not-included flag with no full-text-vs-title-abstract distinction."""

    # Stable across a future dataset revision: namespaces by dataset version +
    # exact source CSV filename + the dataset's own raw row-index column, so a
    # replacement/reordered CSV can never silently collide with an older
    # version's ids (see data_io/chen_screening.py CHEN_DATASET_VERSION).
    candidate_id: str = Field(min_length=1)
    source: str = "chen2024"
    split: str  # dev | val | random_test | heart_test | hiv_test | manual_search
    cochrane_id: str
    review_title: str = ""
    background: str = ""
    objective: str = ""
    selection_criteria: str = ""
    title: str = ""
    abstract: str = ""
    label: Literal["included", "excluded_fulltext", "excluded_title_abstract", "excluded"]
    pub_year: Optional[int] = None
    author: str = ""


# ---------------------------------------------------------------------------
# Task B: human gold-validation (local review app, decision 1 / option B).
# One reviewer verdict per (review, task); saved to
# ``data/processed/{tier}/gold_review/{pmcid}.json``, one file per review.
# ---------------------------------------------------------------------------
class TaskVerdict(BaseModel):
    """One task's human verdict for a single review."""

    task: Literal["task1", "task2", "task3"]
    status: Literal["ok", "needs_fix", "unsure"]
    note: str = ""
    # Who judged THIS task. Empty string means "not recorded at this
    # granularity" -- either this row predates the field (every
    # pre-existing gold_review/*.json file has "") or a caller built a
    # TaskVerdict without knowing the per-task judge; a reader that needs a
    # name for such a row falls back to the enclosing GoldReviewVerdict's
    # own `reviewer` field (see that field's docstring for what it means
    # now that this per-task field exists). Stamped server-side
    # (review_app/app.py's post_verdict, via eval.gold_review.merge_verdict)
    # from the POSTed GoldReviewVerdict's `reviewer` for every task in THIS
    # save; a task carried over unchanged from a prior save keeps whatever
    # reviewer (if any) it already had -- see merge_verdict's docstring.
    # Exists so eval.gold_review_report's by_reviewer breakdown can
    # attribute each task to the human who actually judged it, rather than
    # to whoever happened to save the file most recently (before this field,
    # a save that only touched task2 would still get task1's earlier
    # judgement counted under the NEW reviewer's name).
    reviewer: str = ""
    # ISO timestamp of when THIS task was judged. Empty string means
    # "unknown -- see the enclosing GoldReviewVerdict's own `reviewed_at`",
    # the same fallback convention as `reviewer` above: every pre-existing
    # row (predating this field) has "". Stamped server-side by
    # review_app/app.py's post_verdict (one timestamp generated per POST,
    # passed into both eval.gold_review.merge_verdict and save_verdict) for
    # every task in THIS save; a task carried over unchanged from a prior
    # save keeps its own previous `reviewed_at`, never re-stamped "now" by
    # an unrelated save that never touched it -- see merge_verdict's
    # docstring.
    reviewed_at: str = ""
    # sha256 (cochrane_bench.hashing.record_sha256) of the gold row this
    # task's verdict was judged against, AT THE TIME it was judged --
    # provenance, not a live pointer. The CLIENT is expected to supply this
    # value as a DECLARATION of "this is the gold I actually had on screen
    # when I judged it", sourced from the GET /api/review/{pmcid} response's
    # `gold_hashes` field (see that field's own comment in review_app/
    # app.py's get_review). NOTE: as of this field's introduction,
    # review_app/static/app.js does not yet read `gold_hashes` back into a
    # POST -- that is separate, not-yet-done client work; do not assume the
    # shipped UI already round-trips this. The server (review_app/app.py's
    # post_verdict) VERIFIES whatever declaration IS supplied against the
    # CURRENT on-disk gold hash for every task in the POST body and rejects
    # the whole save with 409 if any task's declared hash disagrees, before
    # anything is written -- see post_verdict's own docstring for the
    # all-or-nothing check. Only once
    # every declared hash matches does the value actually get persisted
    # (and at that point the persisted value equals the current hash, by
    # construction of the check that just passed -- the client's value is
    # trusted for COMPARISON, never written to disk unverified). Empty
    # string means "out of provenance" -- either this row predates the
    # field (every pre-existing gold_review/*.json file has "") or a caller
    # constructed a TaskVerdict without knowing the gold hash (and, for a
    # task with no gold at all right now, "" is also the correct value --
    # there is nothing to hash against). eval.audit_worklist.annotate_reviewed
    # treats "" the same as a detected mismatch (stale_tasks reason
    # "no_provenance") rather than as "assumed fresh" -- an unknown
    # provenance must never be silently read as verified-against-current-gold.
    gold_hash: str = ""
    # Provenance for a MACHINE carry-forward of `gold_hash` ONLY, distinct
    # from the human judgement above -- see
    # `eval.carry_forward_verdicts`'s module docstring for the operation
    # this records. `status`/`note`/`reviewer`/`reviewed_at` above are
    # NEVER touched by that operation: they stay exactly what the human
    # recorded when they judged this task. `gold_hash` itself is updated to
    # the CURRENT gold row's hash only after
    # `carry_forward_verdicts.apply_tier` has confirmed both (a) the OLD
    # gold row this verdict was judged against can be located (a row in one
    # of the supplied old-gold directories whose hash matches this
    # verdict's PRE-update `gold_hash`) and (b) that old row and the
    # CURRENT gold row are identical once every whitespace character is
    # stripped from both (`carry_forward_verdicts.strip_whitespace`) -- i.e.
    # the only change between the two gold rows was where word-boundary
    # whitespace fell (the 2026-09-17 `<break/>` fix, PR #73, is the
    # motivating case), never any actual content. Both fields default to
    # "" so every pre-existing `gold_review/*.json` file (which has
    # neither) still loads unchanged; "" on
    # `carried_forward_from_gold_hash` means "this task's `gold_hash` has
    # never been carried forward".
    #
    # `carried_forward_from_gold_hash` holds only the ONE hash `gold_hash`
    # most recently replaced -- not a chain of every hash this verdict has
    # ever carried through. A verdict carried forward a second time loses
    # the record of the first hop, keeping only the most recent one. This
    # matches `gold_review/*.json` being a snapshot of CURRENT state rather
    # than an append-only history (see `eval.gold_review.save_verdict`'s
    # docstring: only the state of the model just written survives, never a
    # log of prior saves) -- there is no history file for this to append
    # to.
    carried_forward_from_gold_hash: str = ""
    # UTC ISO timestamp of when the carry-forward above happened -- distinct
    # from `reviewed_at`, which stays the time a HUMAN judged this task and
    # is never touched by a carry-forward. "" means "never carried forward"
    # (same convention as the field above).
    carried_forward_at: str = ""


class GoldReviewVerdict(BaseModel):
    """A reviewer's verdicts for one review, across all tasks they judged."""

    pmcid: str
    tier: Tier
    # Free text; local single-user tool. Historically "who validated this
    # review" -- now means "whoever saved this file MOST RECENTLY" (the
    # per-task judge lives on TaskVerdict.reviewer instead; see that
    # field's docstring for the split). Kept, not removed, for three
    # reasons: (a) backward compatibility with every gold_review/*.json
    # file already on disk, which only ever had this field; (b) it is the
    # FALLBACK value eval.gold_review_report.gold_review_report actually
    # reads for a TaskVerdict whose own `reviewer` is "" (a pre-existing
    # row, or a task carried over unchanged from before that field
    # existed) -- see that report's `by_reviewer` docstring; (c) it is
    # itself real audit information -- "who last touched this file" -- even
    # once every task carries its own attribution.
    reviewer: str = ""
    verdicts: list[TaskVerdict] = Field(default_factory=list)
    overall_note: str = ""
    reviewed_at: str = ""  # ISO timestamp, stamped server-side on save


class RetractRequest(BaseModel):
    """Identity of one row to remove -- either a ledger confirmation or a
    candidate rejection -- for the adjudication UI's
    ``/api/adjudication/retract`` (ledger) and
    ``/api/adjudication/reject/retract`` (rejection) endpoints. Both files
    key a row by the same ``(pmcid, kind, study_id, pmid)`` identity, so
    retract reuses this one schema rather than defining a near-duplicate for
    each file.

    Removing a row only UNDOES a previously recorded verdict -- "this PMID
    was confirmed" or "this PMID was rejected" -- it never itself records a
    new verdict in either direction (positive-only rule)."""

    pmcid: str
    kind: str
    study_id: str
    pmid: str


class StudyCloseRetractRequest(BaseModel):
    """Identity of one study-closure row to remove, for
    ``POST /api/adjudication/close/retract``. Deliberately its own schema
    rather than reusing ``RetractRequest`` above: a closure
    (``Task2StudyClosure``) is PMID-free by design (see that model's
    docstring) -- it is a verdict about the STUDY, not about any one
    candidate PMID -- so it has no ``pmid`` field for ``RetractRequest``'s
    identity shape to carry. The remaining three fields are exactly the
    ``(pmcid, kind, study_id)`` triple ``Task2StudyClosure`` itself is keyed
    on.

    Removing a row only UNDOES a previously recorded closure -- it never
    itself records a new verdict (positive-only rule, same as
    ``RetractRequest``)."""

    pmcid: str
    kind: str
    study_id: str


class WorklistEntry(BaseModel):
    """One row in an ``audit-worklist`` output / the review app's worklist.

    Priority (decision 1 / option B): every review with a ``parse_warnings``
    entry or a gold row with ``needs_review`` is always included; on top of
    that, a seeded random sample of "green" (no-warning, no-needs_review)
    reviews is added for spot-audit (``is_green_sample``).
    """

    pmcid: str
    tier: Tier
    cochrane_id: Optional[str] = None
    title: str = ""
    warning_buckets: list[str] = Field(default_factory=list)
    needs_review: bool = False
    source_url: str = ""
    has_task1_gold: bool = False
    has_task2_gold: bool = False
    has_task3_gold: bool = False
    is_green_sample: bool = False
    # Whether this review is in the *priority* set (see
    # eval.audit_worklist.is_priority_entry / NON_PRIORITY_WARNING_BUCKETS):
    # a prioritizable warning bucket or needs_review == True. This is NOT the
    # same thing as "warning_buckets is non-empty" -- some buckets (e.g.
    # "characteristics_excluded", pure shape provenance) are excluded from
    # priority routing on purpose, so a review can carry warning_buckets and
    # still be is_priority == False.
    is_priority: bool = False
    # All of the fields below are annotated at read time by
    # eval.audit_worklist.annotate_reviewed (from the review's current gold
    # + its GoldReviewVerdict file, if any), never persisted as part of the
    # worklist build itself, and never left at their class defaults once
    # annotate_reviewed has run over an entry.
    #
    # Task names (sorted) that have a verdict recorded in the review's
    # GoldReviewVerdict file, regardless of whether that verdict is stale.
    reviewed_tasks: list[str] = Field(default_factory=list)
    # task -> reason, for every reviewed_tasks entry whose verdict is NOT
    # trustworthy against the review's CURRENT gold. Exactly one of three
    # reasons, each a positive determination (never inferred from the
    # others):
    #   "gold_changed"  -- current gold row's hash != TaskVerdict.gold_hash
    #                      (the gold was rebuilt/edited since this task was
    #                      judged).
    #   "no_provenance" -- gold exists now, but TaskVerdict.gold_hash == ""
    #                      (verdict predates the gold_hash field -- unknown
    #                      whether it matches; treated as untrustworthy, not
    #                      assumed fresh).
    #   "orphaned"      -- a verdict exists for this task but this task's
    #                      gold does not exist at all right now (e.g. the
    #                      task's gold row was dropped in a later build, or
    #                      the review never had gold for that task and was
    #                      judged anyway).
    stale_tasks: dict[str, str] = Field(default_factory=dict)
    # Single, mutually-exclusive summary of the two fields above plus
    # gold coverage, decided in this priority order:
    #   1. no GoldReviewVerdict file at all         -> "unreviewed"
    #   2. stale_tasks is non-empty                 -> "stale"
    #   3. a task with CURRENT gold has no verdict   -> "partial"
    #   4. otherwise                                 -> "complete"
    # Rule 1 is decided by annotate_reviewed itself (a fact about a MISSING
    # verdict file); rules 2-4 are eval.gold_review.verdict_state's pure
    # priority order, shared with eval.gold_review_report so the two never
    # disagree about what "stale"/"partial"/"complete" means.
    # "Required" tasks are exactly the ones with gold right now (annotate_
    # reviewed derives this from its own live gold-hash read, not from this
    # entry's has_taskN_gold -- the two agree whenever this entry came from
    # build_worklist run against the same gold files, but annotate_reviewed
    # itself only trusts the live read) -- a task with no gold at all cannot
    # be validated, so it is never "missing" for the purposes of "partial".
    # Note this means a review with NO gold for any task can still reach
    # "stale" (never "complete") if a verdict exists for a task that
    # currently has no gold: an orphaned verdict is stale_tasks-non-empty,
    # so rule 2 fires before rule 3 (whose required-task set would
    # otherwise be vacuously satisfied) ever gets a chance to call it
    # "complete".
    validation_state: Literal["unreviewed", "partial", "stale", "complete"] = "unreviewed"
    # True iff validation_state == "complete" -- i.e. NOT merely "a verdict
    # file exists" (that was this field's old, weaker meaning before the
    # completeness/provenance work: a single task's verdict used to mark an
    # entire multi-task review "reviewed"). Kept as its own bool (rather than
    # requiring every caller to compare validation_state itself) because
    # existing callers (the review app's progress counter, CLI/report
    # consumers) already read `reviewed` as a plain flag.
    reviewed: bool = False


class NumericAnalysisContext(BaseModel):
    """RevMan analysis labels, retained independently of numeric values."""

    analysis_group: str = ""
    analysis_number: str = ""
    analysis_name: str = ""
    analysis_group_name: str = ""
    outcome: str = ""
    data_type: Literal["dichotomous", "continuous", "giv", "o_e", "dta"]
    data_type_raw: str = ""
    effect_measure: str = ""
    log_scale: str = ""
    data_source: str = ""
    experimental_intervention: str = ""
    control_intervention: str = ""
    experimental_group_label: str = ""
    control_group_label: str = ""
    subgroup: str = ""
    subgroup_number: str = ""
    test_number: str = ""
    test_name: str = ""
    subgroup_by: str = ""
    subgroup_item: str = ""


class NumericAnalysisRow(NumericAnalysisContext):
    """Offline parse with verbatim CSV numbers; as_reported requires human checking."""

    study: str = ""
    study_year: str = ""
    footnotes: str = ""
    values: dict[str, str] = Field(default_factory=dict)
    provenance: Literal["as_reported", "derived_suspected", "unknown"] = "unknown"
    provenance_signals: list[str] = Field(default_factory=list)


class NumericGoldRow(NumericAnalysisRow):
    pmcid: str
    tier: Tier
    license: str
    row_id: str
    study_id: str
    pmids: list[str] = Field(default_factory=list)
    study_join: Literal["pmid", "without_pmid", "unmatched"]


class NumericReport(BaseModel):
    pmid: str
    pmcid: str
    is_pmc_openaccess: bool = False
    license: str = ""
    xml_url: str = ""
    pdf_url: str = ""
    xml_md5: str = ""
    pdf_md5: str = ""
    media_urls: list[str] = Field(default_factory=list)


class NumericReportCacheRow(BaseModel):
    """One successful PMID lookup, including confirmed absence of a PMC link."""

    pmid: str
    reports: list[NumericReport] = Field(default_factory=list)
    multiple_pmcids: bool = False


class NumericReportLink(BaseModel):
    pmcid: str
    tier: Tier
    license: str
    study_id: str
    pmids: list[str] = Field(default_factory=list)
    unresolved_pmids: list[str] = Field(default_factory=list)
    multiple_pmcids_pmids: list[str] = Field(default_factory=list)
    reports: list[NumericReport] = Field(default_factory=list)


class NumericGoldSummary(BaseModel):
    data_packages_found: int = 0
    reviews_with_task2_and_package: int = 0
    reviews_with_analysis_rows: int = 0
    review_study_pairs: int = 0
    pairs_with_pmid: int = 0
    pairs_with_pmc_report: int = 0
    pairs_with_oa_report: int = 0
    pmids_total: int = 0
    pmids_unresolved: int = 0
    pmids_with_pmc_report: int = 0
    pmids_with_oa_report: int = 0
    pmc_reports_distinct: int = 0
    oa_reports_distinct: int = 0
    rows_total: int = 0
    rows_of_oa_linked_studies: int = 0
    rows_by_data_type: dict[str, int] = Field(default_factory=dict)
    rows_by_provenance: dict[str, int] = Field(default_factory=dict)
    rows_by_signal: dict[str, int] = Field(default_factory=dict)
    reviews_with_at_least_3_oa_studies: int = 0
    reviews_with_at_least_5_oa_studies: int = 0
    reviews_with_at_least_10_oa_studies: int = 0
    reviews_with_unreadable_package: list[str] = Field(default_factory=list)


class NumericStageCounts(BaseModel):
    expected: int = 0
    fetched: int = 0
    cached: int = 0
    failed: int = 0


class NumericFigureCounts(NumericStageCounts):
    unmatched: int = 0
    unsupported: int = 0


class NumericTaskDocument(BaseModel):
    pmid: str
    pmcid: str
    licence: str
    xml_path: Optional[str] = None
    pdf_path: Optional[str] = None


class NumericTaskItem(NumericAnalysisContext):
    row_id: str
    # The CSV's own Study label: a DTA study's separate 2x2 tables
    # ("X 2021 [A]", "X 2021 [B]") share one study_id and every analysis label.
    study: str = ""
    # The gold row's footnote, verbatim: it often states the time point or which
    # arms were combined, which the item labels alone do not.
    footnotes: str = ""
    fields: list[str]


class NumericTask(BaseModel):
    pmcid: str
    tier: Tier
    license: str
    study_id: str
    documents: list[NumericTaskDocument]
    items: list[NumericTaskItem]
    gold: dict[str, dict[str, str]]


class NumericTaskCounts(BaseModel):
    written: int = 0
    skipped_without_oa: int = 0
    documents_with_invalid_url: int = 0


RobTool = Literal["rob1", "rob2", "quadas2", "quips", "epoc_its", "unknown"]
RobJudgement = Literal["", "low", "high", "unclear", "some_concerns", "yes", "no", "not_applicable", "low_concern", "high_concern", "unclear_concern", "other"]


class RobContext(BaseModel):
    level: Literal["study", "result"]
    domain: str
    outcome: str = ""
    data_type_raw: str = ""
    effect_measure: str = ""
    analysis_group: str = ""
    analysis_number: str = ""
    analysis_name: str = ""
    subgroup: str = ""


class RobAssessmentRow(RobContext):
    study: str
    tool: RobTool
    source_file: Literal["risk_of_bias_csv", "data_rows_csv"]
    judgement: str
    judgement_norm: RobJudgement
    support: str = ""
    support_html: str = ""


class RobGoldRow(RobAssessmentRow):
    pmcid: str
    tier: Tier
    license: str
    row_id: str
    study_id: str
    pmids: list[str] = Field(default_factory=list)
    study_join: Literal["pmid", "without_pmid", "unmatched"]


class RobGoldSummary(BaseModel):
    data_packages_found: int = 0
    reviews_with_rob_rows: int = 0
    review_study_pairs: int = 0
    assessments_total: int = 0
    assessments_by_tool: dict[str, int] = Field(default_factory=dict)
    assessments_by_level: dict[str, int] = Field(default_factory=dict)
    assessments_by_source_file: dict[str, int] = Field(default_factory=dict)
    assessments_by_judgement_norm: dict[str, int] = Field(default_factory=dict)
    assessments_with_support: int = 0
    pairs_with_oa_report: int = 0
    reviews_with_unreadable_package: list[str] = Field(default_factory=list)


class RobTaskItem(RobContext):
    row_id: str
    study: str
    has_support: bool


class RobTask(BaseModel):
    pmcid: str
    tier: Tier
    license: str
    study_id: str
    tool: RobTool
    documents: list[NumericTaskDocument]
    items: list[RobTaskItem]
    gold: dict[str, dict[str, str]]
