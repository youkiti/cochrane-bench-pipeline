"""Tests for `data_io/jats_reference_evidence.py` -- Task2Evidence built
directly from a review's own JATS reference list, for reviews with no RevMan
data package that are on the owner-confirmed allowlist
`corpus/policy.py`'s `JATS_REFERENCE_EVIDENCE_REVIEWS` (owner decision,
2026-09-02, e.g. PMC12640735/CD015363 and PMC12640750/CD015364). Pure logic
+ a small CLI regression, offline.
"""

from __future__ import annotations

import hashlib

import pytest

from cochrane_bench.corpus.manifest import write_jsonl
from cochrane_bench.data_io.jats_reference_evidence import (
    build_jats_reference_evidence,
    has_embedded_pmids,
    is_jats_reference_evidence_eligible,
)
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import (
    CharacteristicsRow,
    CorpusManifestEntry,
    ExcludedStudyReason,
    ReferenceResolution,
    ReviewDocument,
    StudyReference,
    Task2Evidence,
)
from cochrane_bench.tasks.search_screen import build_task2_gold

# ---------------------------------------------------------------------------
# Fixture XML: mirrors PMC12640735's real shape -- a study-level
# <ref-list id="...-bbs2-NNNN"> wrapping one or more <ref id="...-bib-NNNN">,
# each with a <mixed-citation>. Plus one bare <ref> study (the
# `_study_from_bare_ref` shape `cochrane_xml.py` already handles elsewhere).
# ---------------------------------------------------------------------------
_JATS_XML = """<article>
<back>
<ref-list id="X-bbs2-0001">
<title>Abel 2021-USA</title>
<ref id="X-bib-0001">
<mixed-citation publication-type="journal">
<name><surname>Abel</surname><given-names>MK</given-names></name>, Other B.
<article-title>Effects of X on Y</article-title>. <source>J Test</source>
<year>2021</year>;<volume>5</volume>(<issue>6</issue>):<fpage>9</fpage>-<lpage>16</lpage>.
<pub-id pub-id-type="doi">10.1/x</pub-id>
</mixed-citation>
</ref>
<ref id="X-bib-0002">
<mixed-citation publication-type="other">
<collab>Some Study Group</collab>.
<article-title>Conference report on X</article-title>. <source>Conf Proc</source>
<year>2020</year>.
</mixed-citation>
</ref>
</ref-list>
<ref-list id="X-bbs2-0002">
<title>Baker 2019-UK</title>
<ref id="X-bib-0003">
<mixed-citation publication-type="journal">
<name><surname>Baker</surname><given-names>JL</given-names></name>.
<article-title>Excluded study report</article-title>. <source>Excl J</source>
<year>2019</year>;<volume>3</volume>(<issue>1</issue>):<fpage>1</fpage>-<lpage>5</lpage>.
<pub-id pub-id-type="doi">10.2/y</pub-id>
</mixed-citation>
</ref>
</ref-list>
<ref id="X-bib-0099">
<mixed-citation publication-type="journal">
<name><surname>Carter</surname><given-names>TR</given-names></name>.
<article-title>Bare ref study report</article-title>. <source>Bare J</source>
<year>2018</year>.
</mixed-citation>
</ref>
</back>
</article>
"""

_XML_BYTES = _JATS_XML.encode("utf-8")


def _review(
    included: list[StudyReference],
    excluded: list[StudyReference],
    article_type: str = "systematic-review",
) -> ReviewDocument:
    return ReviewDocument(
        pmcid="PMC12640735",
        tier="cc-by",
        article_type=article_type,
        included_studies=included,
        excluded_studies=excluded,
    )


_INCLUDED = [
    StudyReference(study_id="Abel 2021-USA", ref_id="X-bbs2-0001"),
    StudyReference(study_id="Ghost 2022", ref_id="missing-id"),
    StudyReference(study_id="Carter 2018", ref_id="X-bib-0099"),
]
_EXCLUDED = [StudyReference(study_id="Baker 2019-UK", ref_id="X-bbs2-0002")]
_EXCLUDED_REASONS = [
    ExcludedStudyReason(
        ref_id="X-bbs2-0002", study_id="Baker 2019-UK", reason="Wrong population."
    )
]


def _build_fixture_evidence() -> Task2Evidence:
    review = _review(_INCLUDED, _EXCLUDED)
    return build_jats_reference_evidence(
        "PMC12640735", "cc-by", _XML_BYTES, review, _EXCLUDED_REASONS
    )


# ---------------------------------------------------------------------------
# build_jats_reference_evidence
# ---------------------------------------------------------------------------
def test_source_and_package_sha256():
    evidence = _build_fixture_evidence()
    assert evidence.source == "jats_references"
    assert evidence.package_sha256 == hashlib.sha256(_XML_BYTES).hexdigest()
    assert evidence.pmcid == "PMC12640735"
    assert evidence.tier == "cc-by"
    assert evidence.unmatched_package_study_names == []
    assert evidence.unmatched_characteristics_study_ids == []


def test_reference_counts_per_study():
    evidence = _build_fixture_evidence()
    by_id = {s.study_id: s for s in evidence.studies}
    assert len(by_id["Abel 2021-USA"].references) == 2
    assert len(by_id["Ghost 2022"].references) == 0
    assert len(by_id["Carter 2018"].references) == 1
    assert len(by_id["Baker 2019-UK"].references) == 1


def test_primary_flags():
    evidence = _build_fixture_evidence()
    by_id = {s.study_id: s for s in evidence.studies}
    refs = by_id["Abel 2021-USA"].references
    assert refs[0].primary is True
    assert refs[1].primary is False


def test_authors_and_collab():
    evidence = _build_fixture_evidence()
    by_id = {s.study_id: s for s in evidence.studies}
    refs = by_id["Abel 2021-USA"].references
    assert refs[0].authors == ["Abel MK"]
    assert refs[1].authors == ["Some Study Group"]  # <collab>, no <name>


def test_pages_and_pub_year():
    evidence = _build_fixture_evidence()
    by_id = {s.study_id: s for s in evidence.studies}
    ref = by_id["Abel 2021-USA"].references[0]
    assert ref.pages == "9-16"
    assert ref.pub_year == 2021
    assert ref.volume == "5"
    assert ref.issue == "6"
    assert ref.title == "Effects of X on Y"
    assert ref.source == "J Test"


def test_doi():
    evidence = _build_fixture_evidence()
    by_id = {s.study_id: s for s in evidence.studies}
    assert by_id["Abel 2021-USA"].references[0].doi == "10.1/x"
    assert by_id["Baker 2019-UK"].references[0].doi == "10.2/y"
    assert by_id["Abel 2021-USA"].references[1].doi is None  # no DOI in the "other" ref


def test_reference_type_mapping():
    evidence = _build_fixture_evidence()
    by_id = {s.study_id: s for s in evidence.studies}
    refs = by_id["Abel 2021-USA"].references
    assert refs[0].reference_type == "JOURNAL_ARTICLE"  # publication-type="journal"
    assert refs[1].reference_type == "OTHER"  # publication-type="other"


def test_exclusion_reason_filled_from_excluded_reasons():
    evidence = _build_fixture_evidence()
    by_id = {s.study_id: s for s in evidence.studies}
    assert by_id["Baker 2019-UK"].exclusion_reason == "Wrong population."
    assert by_id["Baker 2019-UK"].kind == "excluded"
    assert by_id["Abel 2021-USA"].exclusion_reason == ""
    assert by_id["Abel 2021-USA"].kind == "included"


def test_not_found_ref_id_warns_and_emits_zero_references():
    evidence = _build_fixture_evidence()
    by_id = {s.study_id: s for s in evidence.studies}
    assert by_id["Ghost 2022"].references == []
    assert any(
        "Ghost 2022" in w and "missing-id" in w and "not found in XML" in w
        for w in evidence.warnings
    )


def test_bare_ref_study_single_citation():
    evidence = _build_fixture_evidence()
    by_id = {s.study_id: s for s in evidence.studies}
    refs = by_id["Carter 2018"].references
    assert len(refs) == 1
    assert refs[0].primary is True
    assert refs[0].authors == ["Carter TR"]
    assert refs[0].title == "Bare ref study report"


def test_awaiting_studies_skipped():
    """awaiting_studies is not part of Task 2 gold -- never fed in, so it
    cannot appear in the built evidence regardless of what's in the XML."""
    review = _review(_INCLUDED, _EXCLUDED)
    review.awaiting_studies = [StudyReference(study_id="Pending 2024", ref_id="X-bib-0099")]
    evidence = build_jats_reference_evidence(
        "PMC12640735", "cc-by", _XML_BYTES, review, _EXCLUDED_REASONS
    )
    assert "Pending 2024" not in {s.study_id for s in evidence.studies}


def test_build_evidence_skips_studies_with_embedded_pmid():
    """A study that already carries an embedded PMID gets no evidence row at
    all -- its PMID is already native gold, and re-deriving it here would
    only re-add the same PMID by a longer path (owner decision 2026-09-02,
    surfaced by PMC12640750/CD015364's excluded study Hu 2022). The other
    studies are unaffected."""
    included_with_one_pmid = [
        StudyReference(study_id="Abel 2021-USA", ref_id="X-bbs2-0001", pmids=["123"]),
        StudyReference(study_id="Ghost 2022", ref_id="missing-id"),
        StudyReference(study_id="Carter 2018", ref_id="X-bib-0099"),
    ]
    review = _review(included_with_one_pmid, _EXCLUDED)
    evidence = build_jats_reference_evidence(
        "PMC12640735", "cc-by", _XML_BYTES, review, _EXCLUDED_REASONS
    )
    study_ids = {s.study_id for s in evidence.studies}
    assert "Abel 2021-USA" not in study_ids
    assert study_ids == {"Ghost 2022", "Carter 2018", "Baker 2019-UK"}


# ---------------------------------------------------------------------------
# has_embedded_pmids / is_jats_reference_evidence_eligible
# ---------------------------------------------------------------------------
def test_has_embedded_pmids_false_when_no_study_carries_one():
    review = _review(_INCLUDED, _EXCLUDED)
    assert has_embedded_pmids(review) is False


def test_has_embedded_pmids_true_when_any_study_carries_one():
    included = [StudyReference(study_id="Abel 2021-USA", ref_id="X-bbs2-0001", pmids=["123"])]
    review = _review(included, [])
    assert has_embedded_pmids(review) is True


def test_eligible_systematic_review_with_studies_no_pmids():
    review = _review(_INCLUDED, _EXCLUDED)
    assert is_jats_reference_evidence_eligible(review) is True


def test_eligible_when_allowlisted_even_with_an_embedded_pmid():
    """Owner decision 2026-09-02: eligibility is allowlist membership, not
    "zero embedded pmids" -- PMC12640750/CD015364 is on the allowlist despite
    one excluded study (Hu 2022) carrying a native PMID."""
    included = [StudyReference(study_id="Abel 2021-USA", ref_id="X-bbs2-0001", pmids=["123"])]
    review = _review(included, [])
    review.pmcid = "PMC12640750"
    assert is_jats_reference_evidence_eligible(review) is True


def test_ineligible_when_not_on_the_allowlist():
    """A review with zero embedded pmids is still ineligible unless a human
    has confirmed it and added its PMCID to
    `corpus/policy.py`'s `JATS_REFERENCE_EVIDENCE_REVIEWS`."""
    review = _review(_INCLUDED, _EXCLUDED)
    review.pmcid = "PMC00000001"
    assert is_jats_reference_evidence_eligible(review) is False


def test_ineligible_for_protocol():
    review = _review(_INCLUDED, _EXCLUDED, article_type="protocol")
    assert is_jats_reference_evidence_eligible(review) is False


def test_ineligible_with_no_studies_at_all():
    review = _review([], [])
    assert is_jats_reference_evidence_eligible(review) is False


# ---------------------------------------------------------------------------
# Gold merge (build_task2_gold)
# ---------------------------------------------------------------------------
def test_gold_merge_resolves_jats_evidence_with_provenance_and_needs_review():
    review = _review(_INCLUDED, _EXCLUDED)
    # Native-parse-derived Characteristics row -- `build_task2_gold`'s own
    # `_match_excluded_reasons` call needs this to produce the "Baker
    # 2019-UK" reason row that the jats-evidence merge then fills pmids
    # onto (see `_evidence_applies`/the merge block's jats branch).
    review.characteristics_excluded = [
        CharacteristicsRow(
            study_id="Baker 2019-UK",
            ref_id="X-bbs2-0002",
            raw_fields={"reason for exclusion": "Wrong population."},
        )
    ]
    evidence = _build_fixture_evidence()
    resolutions = [
        ReferenceResolution(
            pmcid="PMC12640735",
            tier="cc-by",
            study_id="Abel 2021-USA",
            kind="included",
            reference_index=0,
            cache_key="v1:title_year:x",
            status="resolved",
            resolved_pmid="11111111",
            method="title_year",
        ),
        ReferenceResolution(
            pmcid="PMC12640735",
            tier="cc-by",
            study_id="Baker 2019-UK",
            kind="excluded",
            reference_index=0,
            cache_key="v1:doi:10.2/y",
            status="resolved",
            resolved_pmid="22222222",
            method="doi",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)

    assert "11111111" in gold.included_pmids
    assert "22222222" in gold.excluded_pmids
    assert gold.pmid_provenance["11111111"] == "jats_title_year"
    assert gold.pmid_provenance["22222222"] == "jats_doi"
    # title_year is a heuristic/search-based method -> forces needs_review.
    assert gold.needs_review is True
    # Exactly one reason row for the excluded study -- not duplicated by
    # `_evidence_contribution` (which builds none for this source) AND the
    # review's own `_match_excluded_reasons` call.
    baker_reasons = [r for r in gold.excluded_reasons if r.study_id == "Baker 2019-UK"]
    assert len(baker_reasons) == 1
    assert baker_reasons[0].reason == "Wrong population."
    assert baker_reasons[0].pmids == ["22222222"]
    # Abel 2021-USA is now resolved -> no longer in included_without_pmid.
    assert "Abel 2021-USA" not in gold.included_without_pmid
    # Ghost 2022 and Carter 2018 remain unresolved (no matching resolution).
    assert "Ghost 2022" in gold.included_without_pmid
    assert "Carter 2018" in gold.included_without_pmid


def test_gold_merge_gate_skips_jats_evidence_when_review_not_allowlisted():
    """A review whose PMCID is not on `corpus/policy.py`'s
    `JATS_REFERENCE_EVIDENCE_REVIEWS` must not merge jats_references evidence
    at all, even if evidence/resolutions happen to be passed in for it --
    membership is the gate, not any fact derivable from the review's own
    parsed state."""
    review = _review(_INCLUDED, _EXCLUDED)
    review.pmcid = "PMC00000001"
    evidence = _build_fixture_evidence()
    resolutions = [
        ReferenceResolution(
            pmcid="PMC00000001",
            tier="cc-by",
            study_id="Baker 2019-UK",
            kind="excluded",
            reference_index=0,
            cache_key="v1:doi:10.2/y",
            status="resolved",
            resolved_pmid="22222222",
            method="doi",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)
    assert gold.excluded_pmids == []  # evidence never merged
    assert gold.pmid_provenance == {}
    assert gold.included_pmids == []


def test_gold_merge_is_additive_when_a_study_has_a_native_pmid():
    """Owner decision 2026-09-02 (PMC12640750/CD015364's excluded study Hu
    2022): a study that already carries an embedded PMID keeps it untouched
    -- `build_jats_reference_evidence` emits no evidence row for it, so the
    gold merge can only ever ADD pmids for the PMID-less remainder, never
    overwrite or duplicate a native one."""
    excluded_with_native_pmid = [
        StudyReference(study_id="Baker 2019-UK", ref_id="X-bbs2-0002", pmids=["99999999"]),
    ]
    review = _review(_INCLUDED, excluded_with_native_pmid)
    review.characteristics_excluded = [
        CharacteristicsRow(
            study_id="Baker 2019-UK",
            ref_id="X-bbs2-0002",
            raw_fields={"reason for exclusion": "Wrong population."},
        )
    ]
    evidence = build_jats_reference_evidence(
        "PMC12640735", "cc-by", _XML_BYTES, review, _EXCLUDED_REASONS
    )
    # Baker already has a native pmid -> no evidence row emitted for it.
    assert "Baker 2019-UK" not in {s.study_id for s in evidence.studies}

    resolutions = [
        ReferenceResolution(
            pmcid="PMC12640735",
            tier="cc-by",
            study_id="Abel 2021-USA",
            kind="included",
            reference_index=0,
            cache_key="v1:title_year:x",
            status="resolved",
            resolved_pmid="11111111",
            method="title_year",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)

    assert "11111111" in gold.included_pmids
    assert gold.excluded_pmids == ["99999999"]
    baker_reasons = [r for r in gold.excluded_reasons if r.study_id == "Baker 2019-UK"]
    assert len(baker_reasons) == 1
    assert baker_reasons[0].pmids == ["99999999"]
    assert "99999999" not in gold.pmid_provenance  # native pmids have no provenance label


# ---------------------------------------------------------------------------
# CLI: build-task2-evidence's new jats branch
# ---------------------------------------------------------------------------
@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


def test_cli_build_task2_evidence_jats_branch(data_root):
    """`build-task2-evidence` must build source == "jats_references" evidence
    for an allowlisted entry with a confirmed-absent `.no_data_package`
    sentinel (no cached zip), must skip a sibling entry that has NEITHER a
    zip NOR a sentinel (fetch-data-packages has not censused it yet --
    "unchecked" is not "confirmed no package"), and must skip a third entry
    that IS censused-absent and parsed but is NOT on the allowlist (owner
    decision 2026-09-02: allowlist membership, not "no embedded pmids", is
    the gate)."""
    from typer.testing import CliRunner

    from cochrane_bench.cli.main import app
    from cochrane_bench.data_io.pmc_cloud_client import NO_DATA_PACKAGE_SENTINEL

    paths = tier_paths("cc-by", root=data_root)
    paths["manifest"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        paths["manifest"],
        [
            CorpusManifestEntry(pmcid="PMC12640750", tier="cc-by"),
            CorpusManifestEntry(pmcid="PMC_UNCHECKED", tier="cc-by"),
            CorpusManifestEntry(pmcid="PMC_NOT_LISTED", tier="cc-by"),
        ],
    )

    for pmcid in ("PMC12640750", "PMC_NOT_LISTED"):
        sentinel_dir = paths["pmc_supplementary"] / pmcid
        sentinel_dir.mkdir(parents=True, exist_ok=True)
        (sentinel_dir / NO_DATA_PACKAGE_SENTINEL).write_text("", encoding="utf-8")
    # PMC_UNCHECKED: directory exists (fetch-supplementary ran) but neither a
    # zip nor the sentinel -- fetch-data-packages specifically has not run.
    (paths["pmc_supplementary"] / "PMC_UNCHECKED").mkdir(parents=True, exist_ok=True)

    paths["parsed"].mkdir(parents=True, exist_ok=True)
    paths["raw"].mkdir(parents=True, exist_ok=True)
    for pmcid in ("PMC12640750", "PMC_UNCHECKED", "PMC_NOT_LISTED"):
        review = _review(_INCLUDED, _EXCLUDED)
        review.pmcid = pmcid
        (paths["parsed"] / f"{pmcid}.json").write_text(
            review.model_dump_json(), encoding="utf-8"
        )
        (paths["raw"] / f"{pmcid}.xml").write_bytes(_XML_BYTES)

    runner = CliRunner()
    result = runner.invoke(app, ["build-task2-evidence", "--tier", "cc-by"])
    assert result.exit_code == 0, result.output

    evidence_dir = paths["task2_evidence"]
    eligible_path = evidence_dir / "PMC12640750.json"
    assert eligible_path.exists()
    built = Task2Evidence.model_validate_json(eligible_path.read_text(encoding="utf-8"))
    assert built.source == "jats_references"
    assert not (evidence_dir / "PMC_UNCHECKED.json").exists()
    assert not (evidence_dir / "PMC_NOT_LISTED.json").exists()
