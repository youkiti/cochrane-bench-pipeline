import json
import re

import pytest

from cochrane_bench.corpus.policy import EMPTY_REVIEWS
from cochrane_bench.data_io.cochrane_xml import parse_review_xml
from cochrane_bench.schemas import (
    CharacteristicsRow,
    PackageReferenceEvidence,
    PackageStudyEvidence,
    ReferenceResolution,
    ReviewDocument,
    SearchStrategy,
    StudyReference,
    Task2AdjudicationLedgerEntry,
    Task2Evidence,
)
from cochrane_bench.tasks import build_gold as bg
from cochrane_bench.tasks.data_extraction import build_task3_gold
from cochrane_bench.tasks.protocol import build_task1_gold
from cochrane_bench.tasks.search_screen import (
    _match_excluded_reasons,
    _reduce_pmid_to_study_id,
    build_task2_gold,
)
from cochrane_bench.text_utils import study_key


def test_build_gold_routing_excludes_non_reviews_and_overviews(tmp_path, monkeypatch):
    """Non-review and owner-``excluded`` articles get NO gold; a protocol is
    dropped from the corpus entirely by `corpus/policy.py` in both tiers
    (owner decision, 2026-08-13 for cc-by-nc, extended to `cc-by` on
    2026-09-15) and so gets NO gold either, same as an overview (owner
    decision, 2026-09-02); everything else gets all three tasks
    (REMAINING_WORK.md §3, docs/DECISIONS_NEEDED20260709.md decision 1)."""
    reviews = [
        ReviewDocument(
            pmcid="PMC_REV",
            tier="cc-by",
            article_type="systematic-review",
            # A real-corpus systematic-review always has included studies;
            # the three that don't are the confirmed EMPTY_REVIEWS entries
            # corpus/policy.py excludes. Give this fixture one so it doesn't
            # trip `assert_no_unregistered_empty_reviews` -- that guard's own
            # behaviour is exercised separately below.
            included_studies=[StudyReference(study_id="Placeholder 2020")],
        ),
        ReviewDocument(pmcid="PMC_PROT", tier="cc-by", article_type="protocol"),
        ReviewDocument(pmcid="PMC_OV", tier="cc-by", article_type="overview"),
        ReviewDocument(pmcid="PMC_NON", tier="cc-by", article_type="non-review"),
        ReviewDocument(pmcid="PMC_EXCL", tier="cc-by", article_type="excluded"),
    ]
    captured: dict[str, list[str]] = {}
    monkeypatch.setattr(bg, "load_parsed_reviews", lambda tier: reviews)
    monkeypatch.setattr(
        bg,
        "tier_paths",
        lambda tier: {
            "gold": tmp_path,
            "manifest": tmp_path / "corpus_manifest.jsonl",
            # None of these exist -> _load_task2_evidence_by_pmcid /
            # _load_resolutions_by_pmcid / _load_task2_ledger_by_pmcid all
            # return empty ({}), same as a tier where PR1/PR2/the ledger
            # have never been touched.
            "task2_evidence": tmp_path / "task2_evidence",
            "pmid_resolution_cache": tmp_path / "pmid_resolution_cache.jsonl",
            "task2_adjudication_ledger": tmp_path / "task2_adjudication_ledger.jsonl",
        },
    )
    monkeypatch.setattr(
        bg, "write_jsonl",
        lambda path, rows: captured.__setitem__(path.name, [r.pmcid for r in rows]),
    )
    bg.build_gold_for_tier("cc-by")
    # Task 1: only the systematic review -- the protocol and the overview
    # are both dropped by corpus/policy.py before Task 1 is built, same as
    # the non-review and the excluded review.
    assert set(captured[bg.GOLD_FILES["task1"]]) == {"PMC_REV"}
    # Task 2/3: systematic reviews only (protocol/overview/non-review/excluded out).
    assert set(captured[bg.GOLD_FILES["task2"]]) == {"PMC_REV"}
    assert set(captured[bg.GOLD_FILES["task3"]]) == {"PMC_REV"}


def test_build_gold_for_tier_calls_the_empty_review_guard(tmp_path, monkeypatch):
    """Wiring test, not a `corpus/policy.py` unit test: proves
    `build_gold_for_tier` actually calls
    `corpus.policy.assert_empty_review_invariants` on the reviews
    `split_by_policy` kept (invariant 1: unregistered empty review), rather
    than the call site quietly going missing while `test_corpus_policy.py`'s
    unit tests for the guard itself stay green (the failure mode this test
    exists to catch: fully wired in tests of the policy function, never
    actually called from production code). An unregistered empty review
    here (`systematic-review` with no included_studies/included_reviews, not
    in `EMPTY_REVIEWS`) must stop the tier's gold build with the same
    `ValueError` the guard itself raises, before any gold is written."""
    reviews = [
        ReviewDocument(
            pmcid="PMC_EMPTY_UNREGISTERED",
            tier="cc-by",
            article_type="systematic-review",
            included_studies=[],
        ),
    ]
    monkeypatch.setattr(bg, "load_parsed_reviews", lambda tier: reviews)
    monkeypatch.setattr(
        bg,
        "tier_paths",
        lambda tier: {
            "gold": tmp_path,
            "manifest": tmp_path / "corpus_manifest.jsonl",
            "task2_evidence": tmp_path / "task2_evidence",
            "pmid_resolution_cache": tmp_path / "pmid_resolution_cache.jsonl",
            "task2_adjudication_ledger": tmp_path / "task2_adjudication_ledger.jsonl",
        },
    )
    with pytest.raises(ValueError, match="PMC_EMPTY_UNREGISTERED"):
        bg.build_gold_for_tier("cc-by")


def test_build_gold_for_tier_calls_the_stale_registration_guard(tmp_path, monkeypatch):
    """Wiring test for the other half of `assert_empty_review_invariants`
    (invariant 2: stale registration), which looks at the `dropped` half
    `split_by_policy` returns rather than the `kept` half. Passing only
    `kept` to the guard would never exercise this invariant at all, so this
    test must fail loudly if that wiring regresses, even though
    `test_corpus_policy.py`'s unit tests for the guard function itself stay
    green. A registered `EMPTY_REVIEWS` pmcid that now carries a non-empty
    `included_studies` must stop the tier's gold build with the same
    `ValueError` the guard itself raises, before any gold is written."""
    registered_pmcid = sorted(EMPTY_REVIEWS)[0]
    reviews = [
        ReviewDocument(
            pmcid=registered_pmcid,
            tier="cc-by",
            article_type="unknown",
            included_studies=[StudyReference(study_id="Newly Found 2026")],
        ),
    ]
    monkeypatch.setattr(bg, "load_parsed_reviews", lambda tier: reviews)
    monkeypatch.setattr(
        bg,
        "tier_paths",
        lambda tier: {
            "gold": tmp_path,
            "manifest": tmp_path / "corpus_manifest.jsonl",
            "task2_evidence": tmp_path / "task2_evidence",
            "pmid_resolution_cache": tmp_path / "pmid_resolution_cache.jsonl",
            "task2_adjudication_ledger": tmp_path / "task2_adjudication_ledger.jsonl",
        },
    )
    with pytest.raises(ValueError, match=re.escape(registered_pmcid)):
        bg.build_gold_for_tier("cc-by")


@pytest.mark.parametrize("tier", ["cc-by", "cc-by-nc"])
def test_build_gold_excludes_empty_characteristics_from_task3_only(tmp_path, monkeypatch, tier):
    reviews = [
        ReviewDocument(
            pmcid=pmcid,
            tier=tier,
            article_type="systematic-review",
            included_studies=[StudyReference(study_id="Study 2020")],
            characteristics_included=[CharacteristicsRow(study_id="Study 2020", notes=notes)],
        )
        for pmcid, notes in [("PMC7192094", ""), ("PMC_ORDINARY", "Trial details")]
    ]
    monkeypatch.setattr(bg, "load_parsed_reviews", lambda tier: reviews)
    monkeypatch.setattr(bg, "tier_paths", lambda tier: {
        "gold": tmp_path,
        "manifest": tmp_path / "corpus_manifest.jsonl",
        "task2_evidence": tmp_path / "task2_evidence",
        "pmid_resolution_cache": tmp_path / "pmid_resolution_cache.jsonl",
        "task2_adjudication_ledger": tmp_path / "task2_adjudication_ledger.jsonl",
    })
    bg.build_gold_for_tier(tier)
    for task in ("task1", "task2", "task3"):
        rows = [json.loads(line) for line in (tmp_path / bg.GOLD_FILES[task]).read_text(encoding="utf-8").split("\n") if line.strip()]
        expected = {"PMC_ORDINARY"} if task == "task3" else {r.pmcid for r in reviews}
        assert {r["pmcid"] for r in rows} == expected
        if task in ("task1", "task2"):
            builder = build_task1_gold if task == "task1" else build_task2_gold
            assert rows == [builder(r).model_dump(mode="json") for r in reviews]


def test_build_gold_rejects_unregistered_empty_characteristics_before_writing(tmp_path, monkeypatch):
    review = ReviewDocument(
        pmcid="PMC_BLANK_UNREGISTERED",
        tier="cc-by",
        article_type="systematic-review",
        included_studies=[StudyReference(study_id="Study 2020")],
        characteristics_included=[CharacteristicsRow(study_id="Study 2020", raw_fields={"notes": " \t"})],
    )
    monkeypatch.setattr(bg, "load_parsed_reviews", lambda tier: [review])
    monkeypatch.setattr(bg, "tier_paths", lambda tier: {
        "gold": tmp_path,
        "manifest": tmp_path / "corpus_manifest.jsonl",
        "task2_evidence": tmp_path / "task2_evidence",
        "pmid_resolution_cache": tmp_path / "pmid_resolution_cache.jsonl",
        "task2_adjudication_ledger": tmp_path / "task2_adjudication_ledger.jsonl",
    })
    with pytest.raises(ValueError, match="PMC_BLANK_UNREGISTERED"):
        bg.build_gold_for_tier("cc-by")
    assert all(not (tmp_path / filename).exists() for filename in bg.GOLD_FILES.values())


def _doc(review_xml):
    doc = parse_review_xml(review_xml, "PMC12994130")
    doc.tier = "cc-by"
    doc.license = "CC BY"
    doc.cochrane_id = "CD015882"
    return doc


def test_task1_gold(review_xml):
    review = _doc(review_xml)
    review.objectives = "Assess treatment benefits"
    gold = build_task1_gold(review)
    assert gold.objectives == review.objectives
    assert gold.tier == "cc-by"
    assert gold.cochrane_id == "CD015882"
    assert not gold.eligibility.is_empty()
    assert gold.search_strategies
    assert gold.needs_review is False


def test_task1_gold_empty_objectives_needs_review(review_xml):
    review = _doc(review_xml)
    review.objectives = ""
    assert build_task1_gold(review).needs_review is True


@pytest.mark.parametrize("tier", ["cc-by", "cc-by-nc"])
def test_task1_gold_normalized_before_needs_review(review_xml, tier):
    review = _doc(review_xml)
    review.tier = tier
    review.objectives = "Assess treatment benefits"
    review.search_strategies = [SearchStrategy(
        database="MEDLINE 1946 to present",
        lines=["Indexes=SCI-EXPANDED", "24 or/16,21,23 (592)"],
    )]
    gold = build_task1_gold(review)
    assert gold.search_strategies == [SearchStrategy(
        database="MEDLINE", lines=["24 or/16,21,23 (592)"],
        raw_text="24 or/16,21,23 (592)",
    )]
    assert gold.needs_review is False
    review.search_strategies[0].lines = ["Indexes=SCI-EXPANDED"]
    gold = build_task1_gold(review)
    assert gold.search_strategies == []
    assert gold.needs_review is True


@pytest.mark.parametrize("tier", ["cc-by", "cc-by-nc"])
def test_task1_gold_normalizes_after_correction(review_xml, monkeypatch, tier):
    from cochrane_bench.tasks.task1_corrections import Task1Correction

    review = _doc(review_xml)
    review.tier = tier
    original_name = "MEDLINE (Ovid) 1946 to present"
    lines = ["Date run: 2020", "24 or/16,21,23 (592)"]
    review.search_methods_text = ""
    review.search_strategies = [SearchStrategy(
        database=original_name, lines=["old query"], raw_text="\n".join(lines),
    )]
    correction = Task1Correction(
        pmcid=review.pmcid, tier=tier, confirmation_note="test",
        remove_databases=(original_name,),
        add_strategies=(SearchStrategy(database="Embase 1947‐Present", lines=lines),),
    )
    monkeypatch.setattr(
        'cochrane_bench.tasks.task1_corrections.get_task1_corrections',
        lambda: {(tier, review.pmcid): correction},
    )
    gold = build_task1_gold(review)
    assert gold.search_strategies == [SearchStrategy(
        database="Embase", lines=[lines[1]], raw_text=lines[1],
    )]
    assert review.search_strategies[0].database == original_name
    assert correction.add_strategies[0].lines == lines


def test_task2_gold(review_xml):
    gold = build_task2_gold(_doc(review_xml))
    assert gold.tier == "cc-by"
    # deduped + sorted across studies
    assert gold.included_pmids == ["28619981", "34190962", "34190963"]
    assert gold.excluded_pmids == ["30819558"]
    assert gold.included_without_pmid == []
    assert gold.needs_review is False


def test_task2_gold_flags_needs_review():
    from cochrane_bench.schemas import ReviewDocument, StudyReference

    review = ReviewDocument(
        pmcid="PMCX",
        tier="cc-by",
        included_studies=[StudyReference(study_id="No PMID 2020")],
    )
    gold = build_task2_gold(review)
    assert gold.included_pmids == []
    assert gold.included_without_pmid == ["No PMID 2020"]
    assert gold.needs_review is True


_BARE_REF_CATEGORIZED_LIST_XML = (
    "<article>"
    "<front><article-meta>"
    "<article-id pub-id-type='pmcid'>PMC4916932</article-id>"
    "<title-group><article-title>LF-LAM for TB diagnosis review</article-title></title-group>"
    "</article-meta></front>"
    "<body><sec><title>Objectives</title><p>Assess X.</p></sec></body>"
    "<back>"
    "<sec><title>Characteristics of excluded studies [ordered by study ID]</title>"
    "<p><table-wrap><table><thead>"
    "<tr><th>Study</th><th>Reason for exclusion</th></tr>"
    "</thead><tbody>"
    "<tr><td><xref rid='bbs2-0013' ref-type='bibr'>Achkar 2011</xref></td>"
    "<td>Review/editorial/commentary</td></tr>"
    "</tbody></table></table-wrap></p>"
    "</sec>"
    "<ref-list><title>References</title>"
    "<ref-list id='bbs1-0001'><title>References to studies included in this review</title>"
    "<ref id='bbs2-0001'><mixed-citation publication-type='journal'>"
    "<name name-style='western'><surname>Steingart</surname><given-names>KR</given-names></name>, et al. "
    "<article-title>Xpert accuracy.</article-title> <source>IJTLD</source><year>2014</year>."
    "<pub-id pub-id-type='pmid'>25087616</pub-id></mixed-citation></ref>"
    "</ref-list>"
    "<ref-list id='bbs1-0002'><title>References to studies excluded from this review</title>"
    "<ref id='bbs2-0013'><mixed-citation publication-type='journal'>"
    "<name name-style='western'><surname>Achkar</surname><given-names>JM</given-names></name>, et al. "
    "<article-title>Adjunctive tests.</article-title> <source>JID</source><year>2011</year>."
    "<pub-id pub-id-type='pmid'>21996695</pub-id></mixed-citation></ref>"
    "</ref-list>"
    "</ref-list>"
    "</back></article>"
)


def test_task2_gold_bare_ref_categorized_list_recovers_pmids_and_reason():
    """End-to-end regression (PMC4916932/CD011420 and 5 other NC-tier
    reviews): before cochrane_xml.py's ``_study_from_bare_ref`` fallback
    (see test_cochrane_xml.py::test_excluded_studies_bare_ref_categorized_list),
    a review whose included/excluded ref-lists nest bare <ref> studies
    directly (no per-study <ref-list>) produced included_pmids=[],
    excluded_pmids=[] and excluded_reasons=[] -- even though the
    Characteristics wide-table parser had already recovered the exclusion
    reason text. Confirms build_task2_gold now surfaces both PMIDs and the
    joined reason for this shape."""
    doc = parse_review_xml(_BARE_REF_CATEGORIZED_LIST_XML, "PMC4916932")
    doc.tier = "cc-by-nc"
    gold = build_task2_gold(doc)
    assert gold.included_pmids == ["25087616"]
    assert gold.excluded_pmids == ["21996695"]
    assert len(gold.excluded_reasons) == 1
    assert gold.excluded_reasons[0].pmids == ["21996695"]
    assert gold.excluded_reasons[0].reason == "Review/editorial/commentary"
    assert gold.needs_review is False


def test_task3_gold(review_xml):
    gold = build_task3_gold(_doc(review_xml))
    assert gold.tier == "cc-by"
    assert gold.included_study_ids == ["Deligiannidis 2021", "Kanes 2017"]
    # canonical field order preserved
    assert gold.extraction_schema == [
        "methods",
        "participants",
        "interventions",
        "outcomes",
        "notes",
    ]
    assert len(gold.rows) == 2
    assert gold.needs_review is False
    # ref_id_to_study_id joins each row's own ref-list rid (see
    # test_cochrane_xml.py::test_characteristics_included) back to the
    # ref-list's canonical study label -- here study_id and the ref-list
    # label happen to be identical strings, but the mapping is still built
    # from ref_id, not from a study_id string comparison.
    assert gold.ref_id_to_study_id == {"s1": "Deligiannidis 2021", "s2": "Kanes 2017"}


def test_task3_gold_ref_id_to_study_id_keeps_every_row_for_shared_study():
    """Regression for the "multiple Characteristics rows, one ref-list study"
    shape (real corpus case: a multi-site trial like "Armah 2010" gets
    per-country Characteristics rows "RV5 Armah 2010-GHA"/"-KEN"/"-MLI", all
    citing the SAME ref-list entry). `rows` must keep all three under their
    own distinct labels (no renaming/merging -- see Task3Gold.rows'
    docstring), and `ref_id_to_study_id` must still let every one of them
    resolve to the shared ref-list identity via its own ref_id, without any
    row being dropped by a dict-key collision."""
    review = ReviewDocument(
        pmcid="PMCX",
        tier="cc-by",
        included_studies=[StudyReference(study_id="Armah 2010", ref_id="s1")],
        characteristics_included=[
            CharacteristicsRow(study_id="RV5 Armah 2010-GHA", ref_id="s1", methods="RCT, Ghana."),
            CharacteristicsRow(study_id="RV5 Armah 2010-KEN", ref_id="s1", methods="RCT, Kenya."),
            CharacteristicsRow(study_id="RV5 Armah 2010-MLI", ref_id="s1", methods="RCT, Mali."),
        ],
    )
    gold = build_task3_gold(review)
    assert {r.study_id for r in gold.rows} == {
        "RV5 Armah 2010-GHA",
        "RV5 Armah 2010-KEN",
        "RV5 Armah 2010-MLI",
    }
    assert len(gold.rows) == 3
    assert gold.ref_id_to_study_id == {"s1": "Armah 2010"}


def test_task3_gold_falls_back_to_characteristics_when_no_ref_list():
    """Regression: 2024+ reviews with Characteristics recovered from
    Supplementary Material HTML (no primary-study ref-list in the JATS body,
    see docs/report20260708.md §8.3) must not report included_study_ids=[]
    while `rows` is populated."""
    from cochrane_bench.schemas import CharacteristicsRow, ReviewDocument

    review = ReviewDocument(
        pmcid="PMCX",
        tier="cc-by",
        characteristics_included=[
            CharacteristicsRow(study_id="Avila 2024", methods="RCT"),
            CharacteristicsRow(study_id="Higgins 2024", methods="Cohort"),
        ],
    )
    gold = build_task3_gold(review)
    assert gold.included_study_ids == ["Avila 2024", "Higgins 2024"]
    assert gold.needs_review is False


# ---------------------------------------------------------------------------
# _match_excluded_reasons
# ---------------------------------------------------------------------------
def test_match_excluded_reasons_exact_ref_id():
    excluded = [StudyReference(study_id="Smith 2019", ref_id="s1", pmids=["111"])]
    characteristics = [
        CharacteristicsRow(
            study_id="Smith 2019",
            ref_id="s1",
            raw_fields={"reason for exclusion": "Wrong population."},
        ),
    ]
    reasons = _match_excluded_reasons(excluded, characteristics)
    assert len(reasons) == 1
    assert reasons[0].ref_id == "s1"
    assert reasons[0].study_id == "Smith 2019"
    assert reasons[0].pmids == ["111"]
    assert reasons[0].reason == "Wrong population."


def test_match_excluded_reasons_study_key_fallback():
    """ref_id empty on the characteristics side (vertical-table shape, the
    real corpus case -- see review_sample.xml's Meltzer-Brody 2019 row) and
    ref_id present-but-non-matching on the characteristics side must both
    fall back to study_key equality."""
    excluded = [
        StudyReference(study_id="Meltzer-Brody 2019", ref_id="s3", pmids=["30819558"]),
        StudyReference(study_id="Jones 2020", ref_id="s4", pmids=["444"]),
    ]
    characteristics = [
        # empty ref_id (vertical-table row)
        CharacteristicsRow(
            study_id="Meltzer-Brody 2019",
            ref_id="",
            raw_fields={"reason for exclusion": "Not an RCT."},
        ),
        # non-empty but non-matching ref_id (wide-table row with a different rid)
        CharacteristicsRow(
            study_id="Jones 2020",
            ref_id="other-rid",
            raw_fields={"reason for exclusion": "Wrong comparator."},
        ),
    ]
    reasons = {r.study_id: r for r in _match_excluded_reasons(excluded, characteristics)}
    assert reasons["Meltzer-Brody 2019"].reason == "Not an RCT."
    assert reasons["Meltzer-Brody 2019"].ref_id == "s3"  # from the StudyReference
    assert reasons["Jones 2020"].reason == "Wrong comparator."
    assert reasons["Jones 2020"].ref_id == "s4"


def test_match_excluded_reasons_keys_reconcile_fallback():
    """Registry-suffix case (mirrors test_keys_reconcile /
    _reconcile_study_ids): the excluded-studies ref-list appends a trial-
    registry id the Characteristics caption omits."""
    excluded = [
        StudyReference(
            study_id="2v4v Draper 2013-UK EUCTR2008-006773-32-GB",
            ref_id="",
            pmids=["555"],
        )
    ]
    characteristics = [
        CharacteristicsRow(
            study_id="2v4v Draper 2013-UK",
            ref_id="",
            raw_fields={"reason for exclusion": "Wrong outcome."},
        ),
    ]
    reasons = _match_excluded_reasons(excluded, characteristics)
    assert len(reasons) == 1
    assert reasons[0].reason == "Wrong outcome."
    assert reasons[0].study_id == "2v4v Draper 2013-UK EUCTR2008-006773-32-GB"


def test_match_excluded_reasons_no_match_is_silently_omitted():
    excluded = [StudyReference(study_id="Nobody 2020", ref_id="s9", pmids=["999"])]
    characteristics: list[CharacteristicsRow] = []
    assert _match_excluded_reasons(excluded, characteristics) == []


def test_match_excluded_reasons_skips_empty_reason():
    excluded = [StudyReference(study_id="Smith 2019", ref_id="s1", pmids=["111"])]
    characteristics = [
        CharacteristicsRow(study_id="Smith 2019", ref_id="s1", raw_fields={"reason for exclusion": ""}),
    ]
    assert _match_excluded_reasons(excluded, characteristics) == []


# ---------------------------------------------------------------------------
# needs_review coverage threshold (Task2Gold.excluded_reasons)
# ---------------------------------------------------------------------------
def test_task2_gold_needs_review_low_reason_coverage():
    review = ReviewDocument(
        pmcid="PMCX",
        tier="cc-by",
        excluded_studies=[
            StudyReference(study_id="Smith 2019", ref_id="s1", pmids=["111"]),
            StudyReference(study_id="Jones 2020", ref_id="s2", pmids=["222"]),
            StudyReference(study_id="Lee 2021", ref_id="s3", pmids=["333"]),
        ],
        characteristics_excluded=[
            CharacteristicsRow(
                study_id="Smith 2019",
                ref_id="s1",
                raw_fields={"reason for exclusion": "Wrong population."},
            ),
            # Jones 2020 / Lee 2021 have no matching characteristics row.
        ],
    )
    gold = build_task2_gold(review)
    assert gold.excluded_pmids == ["111", "222", "333"]
    assert len(gold.excluded_reasons) == 1
    # 1/3 coverage < 50% -> flagged even though included studies are fine.
    assert gold.needs_review is True


def test_task2_gold_no_needs_review_when_coverage_ok():
    review = ReviewDocument(
        pmcid="PMCX",
        tier="cc-by",
        excluded_studies=[
            StudyReference(study_id="Smith 2019", ref_id="s1", pmids=["111"]),
            StudyReference(study_id="Jones 2020", ref_id="s2", pmids=["222"]),
        ],
        characteristics_excluded=[
            CharacteristicsRow(
                study_id="Smith 2019",
                ref_id="s1",
                raw_fields={"reason for exclusion": "Wrong population."},
            ),
            CharacteristicsRow(
                study_id="Jones 2020",
                ref_id="s2",
                raw_fields={"reason for exclusion": "Wrong comparator."},
            ),
        ],
    )
    gold = build_task2_gold(review)
    # 2/2 = 100% coverage -> not flagged.
    assert gold.needs_review is False


def test_task2_gold_no_needs_review_when_no_excluded_pmids():
    """Zero excluded_pmids must never trigger the coverage condition."""
    review = ReviewDocument(pmcid="PMCX", tier="cc-by")
    gold = build_task2_gold(review)
    assert gold.excluded_pmids == []
    assert gold.needs_review is False


# ---------------------------------------------------------------------------
# build_task2_gold: Task2Evidence/ReferenceResolution merging (issue #3 PR3)
# ---------------------------------------------------------------------------
def test_task2_gold_no_evidence_args_matches_original_behavior(review_xml):
    """Explicit backward-compat check: calling `build_task2_gold` with no
    evidence/resolutions args at all (existing callers/tests) is unaffected
    by this feature -- the exact PMID sets a currently-non-empty Task 2
    review already has must never change."""
    doc = _doc(review_xml)
    gold = build_task2_gold(doc)
    assert gold.included_pmids == ["28619981", "34190962", "34190963"]
    assert gold.excluded_pmids == ["30819558"]
    assert gold.included_without_pmid == []
    assert gold.pmid_provenance == {}
    assert gold.needs_review is False


def test_task2_gold_scope_guard_ignores_evidence_for_native_review(review_xml):
    """A review that already has native ref-list-derived pmids is completely
    unaffected by evidence/resolutions passed for it, even if a stale/
    leftover Task2Evidence file happens to exist for it -- mirrors PR1's
    `is_characteristics_derived_only` scope guard."""
    doc = _doc(review_xml)
    evidence = Task2Evidence(
        pmcid=doc.pmcid,
        tier=doc.tier,
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Deligiannidis 2021",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            )
        ],
    )
    resolutions = [
        ReferenceResolution(
            pmcid=doc.pmcid,
            tier=doc.tier,
            study_id="Deligiannidis 2021",
            kind="included",
            reference_index=0,
            cache_key="v1:doi:x",
            status="resolved",
            resolved_pmid="99999999",
            method="doi",
        )
    ]
    gold = build_task2_gold(doc, evidence, resolutions)
    assert gold.included_pmids == ["28619981", "34190962", "34190963"]
    assert "99999999" not in gold.included_pmids
    assert gold.pmid_provenance == {}


def test_task2_gold_merges_evidence_and_resolutions():
    """Positive merge: a characteristics-derived-only review + a small
    Task2Evidence fixture + matching ReferenceResolution rows -> resolved
    pmids are unioned into included/excluded_pmids, pmid_provenance records
    the resolving method, and the excluded side picks up a RIS-sourced
    exclusion_reason it had zero of before (real corpus gap this PR closes)."""
    review = ReviewDocument(
        pmcid="PMC9000001",
        tier="cc-by-nc",
        included_studies=[StudyReference(study_id="Foo 2020")],  # pmids/dois empty
        excluded_studies=[],
    )
    evidence = Task2Evidence(
        pmcid="PMC9000001",
        tier="cc-by-nc",
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Foo 2020",
                kind="included",
                references=[
                    PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE", doi="10.1/foo"),
                ],
            ),
            PackageStudyEvidence(
                study_id="Bar 2019",
                kind="excluded",
                exclusion_reason="Wrong population.",
                references=[
                    PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE"),
                ],
            ),
        ],
    )
    resolutions = [
        ReferenceResolution(
            pmcid="PMC9000001",
            tier="cc-by-nc",
            study_id="Foo 2020",
            kind="included",
            reference_index=0,
            cache_key="v1:doi:10.1/foo",
            status="resolved",
            resolved_pmid="12345678",
            method="doi",
        ),
        ReferenceResolution(
            pmcid="PMC9000001",
            tier="cc-by-nc",
            study_id="Bar 2019",
            kind="excluded",
            reference_index=0,
            cache_key="v1:citation_matcher:x",
            status="resolved",
            resolved_pmid="87654321",
            method="citation_matcher",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)
    assert gold.included_pmids == ["12345678"]
    assert gold.included_without_pmid == []
    assert gold.excluded_pmids == ["87654321"]
    assert len(gold.excluded_reasons) == 1
    assert gold.excluded_reasons[0].study_id == "Bar 2019"
    assert gold.excluded_reasons[0].reason == "Wrong population."
    assert gold.excluded_reasons[0].pmids == ["87654321"]
    assert gold.excluded_reasons[0].ref_id == ""
    assert gold.pmid_provenance == {
        "12345678": "package_doi",
        "87654321": "package_citation_matcher",
    }
    # citation_matcher is a heuristic/search-based method -> forces needs_review.
    assert gold.needs_review is True


def test_task2_gold_unresolved_and_ambiguous_references_contribute_nothing():
    """A reference whose ReferenceResolution status is "unresolved" or
    "ambiguous" (or missing entirely) must never leak a pmid -- only
    status == "resolved" rows contribute."""
    review = ReviewDocument(
        pmcid="PMC9000004",
        tier="cc-by-nc",
        included_studies=[StudyReference(study_id="Foo 2020")],
        excluded_studies=[],
    )
    evidence = Task2Evidence(
        pmcid="PMC9000004",
        tier="cc-by-nc",
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Foo 2020",
                kind="included",
                references=[
                    PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE"),
                    PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE"),
                ],
            ),
        ],
    )
    resolutions = [
        ReferenceResolution(
            pmcid="PMC9000004",
            tier="cc-by-nc",
            study_id="Foo 2020",
            kind="included",
            reference_index=0,
            cache_key="v1:doi:x",
            status="unresolved",
        ),
        ReferenceResolution(
            pmcid="PMC9000004",
            tier="cc-by-nc",
            study_id="Foo 2020",
            kind="included",
            reference_index=1,
            cache_key="v1:doi:y",
            status="ambiguous",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)
    assert gold.included_pmids == []
    assert gold.included_without_pmid == ["Foo 2020"]
    assert gold.pmid_provenance == {}


def test_task2_gold_needs_review_forced_by_heuristic_resolution_method():
    review = ReviewDocument(
        pmcid="PMC9000002",
        tier="cc-by-nc",
        included_studies=[StudyReference(study_id="Foo 2020")],
        excluded_studies=[],
    )
    evidence = Task2Evidence(
        pmcid="PMC9000002",
        tier="cc-by-nc",
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Foo 2020",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
    )
    resolutions = [
        ReferenceResolution(
            pmcid="PMC9000002",
            tier="cc-by-nc",
            study_id="Foo 2020",
            kind="included",
            reference_index=0,
            cache_key="v1:title_year:x",
            status="resolved",
            resolved_pmid="11111111",
            method="title_year",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)
    assert gold.pmid_provenance == {"11111111": "package_title_year"}
    assert gold.needs_review is True


def test_task2_gold_needs_review_forced_by_title_words_heuristic_method():
    """`title_words` is the least-corroborated resolution method (relaxed
    AND-of-words search, bibliographic_match=False, no independent
    bibliographic check) -- a gold PMID sourced from it must force
    needs_review just like citation_matcher/title_year."""
    review = ReviewDocument(
        pmcid="PMC9000007",
        tier="cc-by-nc",
        included_studies=[StudyReference(study_id="Foo 2020")],
        excluded_studies=[],
    )
    evidence = Task2Evidence(
        pmcid="PMC9000007",
        tier="cc-by-nc",
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Foo 2020",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
    )
    resolutions = [
        ReferenceResolution(
            pmcid="PMC9000007",
            tier="cc-by-nc",
            study_id="Foo 2020",
            kind="included",
            reference_index=0,
            cache_key="v1:title_words:x",
            status="resolved",
            resolved_pmid="44444444",
            method="title_words",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)
    assert gold.pmid_provenance == {"44444444": "package_title_words"}
    assert gold.needs_review is True


def test_task2_gold_needs_review_forced_by_author_journal_search_heuristic_method():
    """`author_journal_search` (issue #17 step 7) has no title term at all
    (author+journal[+year] only, bibliographic_match=False) -- the single
    least-corroborated method in the pipeline, so a gold PMID sourced from
    it must force needs_review the same as every other heuristic method."""
    review = ReviewDocument(
        pmcid="PMC9000008",
        tier="cc-by-nc",
        included_studies=[StudyReference(study_id="Foo 2020")],
        excluded_studies=[],
    )
    evidence = Task2Evidence(
        pmcid="PMC9000008",
        tier="cc-by-nc",
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Foo 2020",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
    )
    resolutions = [
        ReferenceResolution(
            pmcid="PMC9000008",
            tier="cc-by-nc",
            study_id="Foo 2020",
            kind="included",
            reference_index=0,
            cache_key="v1:author_journal_search:x",
            status="resolved",
            resolved_pmid="55555555",
            method="author_journal_search",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)
    assert gold.pmid_provenance == {"55555555": "package_author_journal_search"}
    assert gold.needs_review is True


def test_task2_gold_needs_review_not_forced_by_doi_or_embedded_method():
    """`doi`/`embedded` are EFetch-verified, not heuristic -- must not force
    needs_review on their own (the review might still end up needs_review
    True via a pre-existing condition, but not from these methods alone)."""
    review = ReviewDocument(
        pmcid="PMC9000003",
        tier="cc-by-nc",
        included_studies=[
            StudyReference(study_id="Foo 2020"),
            StudyReference(study_id="Baz 2021"),
        ],
        excluded_studies=[],
    )
    evidence = Task2Evidence(
        pmcid="PMC9000003",
        tier="cc-by-nc",
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Foo 2020",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
            PackageStudyEvidence(
                study_id="Baz 2021",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
    )
    resolutions = [
        ReferenceResolution(
            pmcid="PMC9000003",
            tier="cc-by-nc",
            study_id="Foo 2020",
            kind="included",
            reference_index=0,
            cache_key="v1:doi:x",
            status="resolved",
            resolved_pmid="22222222",
            method="doi",
        ),
        ReferenceResolution(
            pmcid="PMC9000003",
            tier="cc-by-nc",
            study_id="Baz 2021",
            kind="included",
            reference_index=0,
            cache_key="v1:embedded:333",
            status="resolved",
            resolved_pmid="33333333",
            method="embedded",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)
    assert gold.pmid_provenance == {
        "22222222": "package_doi",
        "33333333": "package_embedded",
    }
    assert gold.needs_review is False


def test_task2_gold_pmid_provenance_prefers_heuristic_when_seen_second():
    """Two different studies whose references independently resolve to the
    SAME final pmid, non-heuristic (`doi`) first and heuristic
    (`citation_matcher`) second in `evidence.studies` iteration order. The
    heuristic occurrence must not be silently dropped by a first-write-wins
    `setdefault` -- `pmid_provenance` must surface the heuristic label (the
    true risk level for that pmid) and `needs_review` must be forced."""
    review = ReviewDocument(
        pmcid="PMC9000005",
        tier="cc-by-nc",
        included_studies=[
            StudyReference(study_id="Alpha 2020"),
            StudyReference(study_id="Beta 2021"),
        ],
        excluded_studies=[],
    )
    evidence = Task2Evidence(
        pmcid="PMC9000005",
        tier="cc-by-nc",
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Alpha 2020",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
            PackageStudyEvidence(
                study_id="Beta 2021",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
    )
    resolutions = [
        ReferenceResolution(
            pmcid="PMC9000005",
            tier="cc-by-nc",
            study_id="Alpha 2020",
            kind="included",
            reference_index=0,
            cache_key="v1:doi:x",
            status="resolved",
            resolved_pmid="999",
            method="doi",
        ),
        ReferenceResolution(
            pmcid="PMC9000005",
            tier="cc-by-nc",
            study_id="Beta 2021",
            kind="included",
            reference_index=0,
            cache_key="v1:citation_matcher:x",
            status="resolved",
            resolved_pmid="999",
            method="citation_matcher",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)
    assert gold.pmid_provenance["999"] == "package_citation_matcher"
    assert gold.needs_review is True


def test_task2_gold_pmid_provenance_prefers_heuristic_when_seen_first():
    """Mirror of the above with the heuristic (`title_year`) occurrence
    processed FIRST and the non-heuristic (`embedded`) occurrence SECOND, to
    prove the fix isn't order-dependent: the heuristic label must still win
    regardless of which reference is encountered first."""
    review = ReviewDocument(
        pmcid="PMC9000006",
        tier="cc-by-nc",
        included_studies=[
            StudyReference(study_id="Gamma 2020"),
            StudyReference(study_id="Delta 2021"),
        ],
        excluded_studies=[],
    )
    evidence = Task2Evidence(
        pmcid="PMC9000006",
        tier="cc-by-nc",
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Gamma 2020",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
            PackageStudyEvidence(
                study_id="Delta 2021",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
    )
    resolutions = [
        ReferenceResolution(
            pmcid="PMC9000006",
            tier="cc-by-nc",
            study_id="Gamma 2020",
            kind="included",
            reference_index=0,
            cache_key="v1:title_year:x",
            status="resolved",
            resolved_pmid="999",
            method="title_year",
        ),
        ReferenceResolution(
            pmcid="PMC9000006",
            tier="cc-by-nc",
            study_id="Delta 2021",
            kind="included",
            reference_index=0,
            cache_key="v1:embedded:999",
            status="resolved",
            resolved_pmid="999",
            method="embedded",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)
    assert gold.pmid_provenance["999"] == "package_title_year"
    assert gold.needs_review is True


# ---------------------------------------------------------------------------
# build_task2_gold: issue #17 study-level estimand --
# pmid_to_study_id / all_verified_pmids (owner decision, issue comment
# 5446536989)
# ---------------------------------------------------------------------------
def test_task2_gold_pmid_to_study_id_matches_native_ref_list(review_xml):
    """pmid_to_study_id must cover EXACTLY the pmids in
    included_pmids/excluded_pmids, each mapped to a real study_key of the
    correspondingly-labeled native study; all_verified_pmids is exactly its
    sorted key set."""
    doc = _doc(review_xml)
    gold = build_task2_gold(doc)
    assert set(gold.pmid_to_study_id) == set(gold.included_pmids) | set(gold.excluded_pmids)
    assert gold.all_verified_pmids == sorted(gold.pmid_to_study_id)

    included_keys = {study_key(s.study_id) for s in doc.included_studies}
    excluded_keys = {study_key(s.study_id) for s in doc.excluded_studies}
    for pmid in gold.included_pmids:
        assert gold.pmid_to_study_id[pmid]  # never an empty list
        assert set(gold.pmid_to_study_id[pmid]) <= included_keys
    for pmid in gold.excluded_pmids:
        assert gold.pmid_to_study_id[pmid]
        assert set(gold.pmid_to_study_id[pmid]) <= excluded_keys
    # Sorted, so two builds over differently-ordered inputs stay byte-identical.
    for study_ids in gold.pmid_to_study_id.values():
        assert study_ids == sorted(set(study_ids))


def test_task2_gold_pmid_to_study_id_keeps_every_study_a_pmid_names_native():
    """A pmid shared by two native excluded-study refs (real case -- see
    Task2Gold.excluded_reasons's own docstring) maps to BOTH studies, not to
    one winner. Collapsing to a single key would delete the losing study
    from the study-level reference standard entirely; measured over the
    built corpus that is 580 study associations across 120 reviews."""
    review = ReviewDocument(
        pmcid="PMCTIE1",
        tier="cc-by",
        excluded_studies=[
            StudyReference(study_id="Zeta 2020", pmids=["555"]),
            StudyReference(study_id="Alpha 2019", pmids=["555"]),
        ],
    )
    gold = build_task2_gold(review)
    assert gold.pmid_to_study_id["555"] == [study_key("Alpha 2019"), study_key("Zeta 2020")]
    assert study_key("Alpha 2019") < study_key("Zeta 2020")  # sorted, not insertion order


def test_task2_gold_pmid_to_study_id_keeps_every_study_a_pmid_names_evidence():
    """Same rule applies to a pmid two evidence-merged studies both resolve
    to (mirrors test_task2_gold_pmid_provenance_prefers_heuristic_* above,
    which uses the identical fixture shape for a different field)."""
    review = ReviewDocument(
        pmcid="PMCTIE2",
        tier="cc-by-nc",
        included_studies=[
            StudyReference(study_id="Gamma 2020"),
            StudyReference(study_id="Delta 2021"),
        ],
        excluded_studies=[],
    )
    evidence = Task2Evidence(
        pmcid="PMCTIE2",
        tier="cc-by-nc",
        source="data_package",
        studies=[
            PackageStudyEvidence(
                study_id="Gamma 2020",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
            PackageStudyEvidence(
                study_id="Delta 2021",
                kind="included",
                references=[PackageReferenceEvidence(reference_type="JOURNAL_ARTICLE")],
            ),
        ],
    )
    resolutions = [
        ReferenceResolution(
            pmcid="PMCTIE2",
            tier="cc-by-nc",
            study_id="Gamma 2020",
            kind="included",
            reference_index=0,
            cache_key="v1:doi:x",
            status="resolved",
            resolved_pmid="999",
            method="doi",
        ),
        ReferenceResolution(
            pmcid="PMCTIE2",
            tier="cc-by-nc",
            study_id="Delta 2021",
            kind="included",
            reference_index=0,
            cache_key="v1:embedded:999",
            status="resolved",
            resolved_pmid="999",
            method="embedded",
        ),
    ]
    gold = build_task2_gold(review, evidence, resolutions)
    assert gold.pmid_to_study_id["999"] == [study_key("Delta 2021"), study_key("Gamma 2020")]
    assert study_key("Delta 2021") < study_key("Gamma 2020")  # sorted, not insertion order


def test_task2_gold_no_evidence_or_ledger_pmid_to_study_id_empty_for_empty_review():
    review = ReviewDocument(pmcid="PMCX", tier="cc-by")
    gold = build_task2_gold(review)
    assert gold.pmid_to_study_id == {}
    assert gold.all_verified_pmids == []


def test_reduce_pmid_to_study_id_key_order_is_sorted_not_insertion_order():
    """``_reduce_pmid_to_study_id`` must sort the returned dict's KEY order,
    not just each value list -- otherwise the key order silently inherits
    ``candidates``'s own order, which upstream comes from iterating
    ``dict[str, set[str]]`` values (see ``_collect_pmid_candidates``) and so
    varies with Python's per-process hash seed. That produced a real bug:
    build-gold, run twice on identical input, emitted byte-different
    task2_search_screen.jsonl (only the pmid_to_study_id key order differed;
    semantically identical under sort_keys=True) -- 4 of 62 cc-by rows and 16
    of 265 cc-by-nc rows.

    A single process has a FIXED hash seed for its lifetime, so calling the
    function twice in this test and comparing cannot reproduce that
    cross-process non-determinism. Instead this builds ``candidates`` with an
    insertion order that is deliberately NOT sorted order (descending, and
    not even alphabetical) and asserts the output key order is sorted
    regardless -- the only way that can hold is if the function sorts keys
    itself rather than trusting insertion order."""
    candidates = {
        "999": ["zeta"],
        "555": ["alpha", "alpha"],
        "111": ["gamma", "beta"],
    }
    result = _reduce_pmid_to_study_id(candidates)
    assert list(result.keys()) == sorted(result.keys())
    assert list(result.keys()) == ["111", "555", "999"]
    # Values are still deduped and sorted, same as before this test's focus.
    assert result == {"111": ["beta", "gamma"], "555": ["alpha"], "999": ["zeta"]}


# ---------------------------------------------------------------------------
# build_task2_gold: issue #17 curated adjudication ledger merge
# ---------------------------------------------------------------------------
def _ledger_entry(**kwargs) -> Task2AdjudicationLedgerEntry:
    defaults = dict(
        pmcid="PMC_LEDGER",
        tier="cc-by-nc",
        study_id="Jones 2020",
        kind="included",
        pmid="55556666",
        relation="same_report",
        rationale="Matched by hand via title+year.",
        adjudicated_by="reviewer_a",
        adjudicated_on="2026-08-28",
    )
    defaults.update(kwargs)
    return Task2AdjudicationLedgerEntry(**defaults)


def test_task2_gold_ledger_merges_included_pmid_same_report():
    """Ledger merge is not gated on is_characteristics_derived_only: this
    review already has a real native pmid (Smith 2019), so the guard is
    False, yet the ledger entry for the OTHER (no-native-pmid) study still
    applies."""
    review = ReviewDocument(
        pmcid="PMC_LEDGER",
        tier="cc-by-nc",
        included_studies=[
            StudyReference(study_id="Smith 2019", pmids=["11112222"]),
            StudyReference(study_id="Jones 2020"),  # no native pmid
        ],
        excluded_studies=[],
    )
    ledger = [_ledger_entry()]
    gold = build_task2_gold(review, ledger_entries=ledger)

    assert gold.included_pmids == ["11112222", "55556666"]
    assert gold.pmid_to_study_id["55556666"] == [study_key("Jones 2020")]
    assert gold.pmid_provenance == {"55556666": "ledger_same_report"}
    assert gold.needs_review is False  # ledger provenance must not force review
    # An INCLUDED-kind ledger confirmation IS a resolved pmid for that study
    # -- "Jones 2020" must no longer appear in included_without_pmid, or this
    # one gold record would simultaneously claim (via pmid_to_study_id/
    # included_pmids) that Jones 2020 has a confirmed pmid and (via
    # included_without_pmid) that it has none. Mirrors the evidence path's
    # identical `covered_keys` pruning a few lines above this one in
    # build_task2_gold.
    assert gold.included_without_pmid == []


def test_task2_gold_ledger_excluded_kind_does_not_prune_included_without_pmid():
    """An EXCLUDED-kind ledger entry must never prune included_without_pmid
    -- that list is included-side only, so an excluded-side confirmation for
    a DIFFERENT study_id has nothing to do with it."""
    review = ReviewDocument(
        pmcid="PMC_LEDGER_MIXED",
        tier="cc-by-nc",
        included_studies=[StudyReference(study_id="Jones 2020")],  # no native pmid
        excluded_studies=[StudyReference(study_id="Nobody 2020")],  # no native pmid
    )
    ledger = [
        _ledger_entry(
            pmcid="PMC_LEDGER_MIXED",
            study_id="Nobody 2020",
            kind="excluded",
            pmid="77778888",
            relation="same_study_other_report",
        )
    ]
    gold = build_task2_gold(review, ledger_entries=ledger)

    assert gold.excluded_pmids == ["77778888"]
    # Jones 2020 got no ledger (or any other) confirmation -- still unresolved.
    assert gold.included_without_pmid == ["Jones 2020"]


def test_task2_gold_ledger_merges_excluded_pmid_other_report():
    review = ReviewDocument(
        pmcid="PMC_LEDGER_EXCL",
        tier="cc-by-nc",
        included_studies=[],
        excluded_studies=[StudyReference(study_id="Nobody 2020")],  # no native pmid
    )
    ledger = [
        _ledger_entry(
            pmcid="PMC_LEDGER_EXCL",
            study_id="Nobody 2020",
            kind="excluded",
            pmid="77778888",
            relation="same_study_other_report",
        )
    ]
    gold = build_task2_gold(review, ledger_entries=ledger)

    assert gold.excluded_pmids == ["77778888"]
    assert gold.pmid_to_study_id["77778888"] == [study_key("Nobody 2020")]
    assert gold.pmid_provenance == {"77778888": "ledger_same_study_other_report"}


def _reason_only_review(pmcid: str) -> ReviewDocument:
    """Excluded study that exists only as a Characteristics reason row (no
    parsed excluded_studies entry), the shape a reference-less review has."""
    return ReviewDocument(
        pmcid=pmcid,
        tier="cc-by-nc",
        included_studies=[],
        excluded_studies=[],
        characteristics_excluded=[
            CharacteristicsRow(
                study_id="Nobody 2020",
                raw_fields={"reason for exclusion": "Wrong population"},
            )
        ],
    )


def test_task2_gold_ledger_excluded_pmid_lands_on_reason_row_without_warning(caplog):
    review = _reason_only_review("PMC_LEDGER_ROW")
    ledger = [
        _ledger_entry(
            pmcid="PMC_LEDGER_ROW", study_id="Nobody 2020", kind="excluded",
            pmid="77778888", relation="same_study_other_report",
        )
    ]
    with caplog.at_level("WARNING"):
        gold = build_task2_gold(review, ledger_entries=ledger)

    assert [r.pmids for r in gold.excluded_reasons] == [["77778888"]]
    assert gold.excluded_reasons[0].reason == "Wrong population"
    assert gold.excluded_pmids == ["77778888"]
    assert gold.pmid_to_study_id["77778888"] == [study_key("Nobody 2020")]
    assert not any("matches no known" in r.message for r in caplog.records)


def test_task2_gold_ledger_excluded_pmid_unions_with_existing_row_pmids():
    review = ReviewDocument(
        pmcid="PMC_LEDGER_UNION",
        tier="cc-by-nc",
        included_studies=[],
        excluded_studies=[StudyReference(study_id="Nobody 2020", pmids=["33334444"])],
        characteristics_excluded=[
            CharacteristicsRow(
                study_id="Nobody 2020",
                raw_fields={"reason for exclusion": "Wrong population"},
            )
        ],
    )
    ledger = [
        _ledger_entry(pmcid="PMC_LEDGER_UNION", study_id="Nobody 2020", kind="excluded",
                      pmid="22221111", relation="same_study_other_report"),
        _ledger_entry(pmcid="PMC_LEDGER_UNION", study_id="Nobody 2020", kind="excluded",
                      pmid="33334444", relation="same_report"),
    ]
    gold = build_task2_gold(review, ledger_entries=ledger)

    assert [r.pmids for r in gold.excluded_reasons] == [["22221111", "33334444"]]
    assert gold.excluded_pmids == ["22221111", "33334444"]


def test_task2_gold_ledger_excluded_entry_matching_no_row_warns_and_adds_no_row(caplog):
    review = _reason_only_review("PMC_LEDGER_NOROW")
    ledger = [
        _ledger_entry(
            pmcid="PMC_LEDGER_NOROW", study_id="Someone Else 2001", kind="excluded",
            pmid="55550000", relation="same_report",
        )
    ]
    with caplog.at_level("WARNING"):
        gold = build_task2_gold(review, ledger_entries=ledger)

    assert any("matches no known" in r.message for r in caplog.records)
    assert "55550000" in gold.excluded_pmids
    assert [(r.study_id, r.pmids) for r in gold.excluded_reasons] == [("Nobody 2020", [])]


def test_task2_gold_ledger_included_entry_leaves_excluded_reasons_unchanged():
    review = _reason_only_review("PMC_LEDGER_INCL")
    review.included_studies = [StudyReference(study_id="Nobody 2020")]
    ledger = [
        _ledger_entry(pmcid="PMC_LEDGER_INCL", study_id="Nobody 2020", kind="included",
                      pmid="66660000")
    ]
    gold = build_task2_gold(review, ledger_entries=ledger)

    assert [r.pmids for r in gold.excluded_reasons] == [[]]
    assert gold.included_pmids == ["66660000"]


def test_task2_gold_ledger_provenance_never_added_to_heuristic_set():
    """ledger_same_report/ledger_same_study_other_report must never trigger
    the heuristic-method needs_review path -- a human confirmation is the
    opposite of a machine guess."""
    from cochrane_bench.tasks.search_screen import _HEURISTIC_RESOLUTION_METHODS

    assert "ledger_same_report" not in _HEURISTIC_RESOLUTION_METHODS
    assert "ledger_same_study_other_report" not in _HEURISTIC_RESOLUTION_METHODS


def test_task2_gold_ledger_entry_for_unknown_study_is_honored_but_warns(caplog):
    """A ledger row whose study_key matches no study known to the review is
    still honored (never silently dropped -- CLAUDE.md), but logs a warning
    (the review's own data may have changed since the worklist was frozen)."""
    review = ReviewDocument(
        pmcid="PMC_LEDGER_UNK",
        tier="cc-by-nc",
        included_studies=[StudyReference(study_id="Smith 2019", pmids=["11112222"])],
        excluded_studies=[],
    )
    ledger = [
        _ledger_entry(
            pmcid="PMC_LEDGER_UNK",
            study_id="Nonexistent 2099",
            kind="included",
            pmid="99990000",
        )
    ]
    with caplog.at_level("WARNING"):
        gold = build_task2_gold(review, ledger_entries=ledger)

    assert "99990000" in gold.included_pmids
    assert gold.pmid_to_study_id["99990000"] == [study_key("Nonexistent 2099")]
    assert any("matches no known" in r.message for r in caplog.records)


def test_task2_gold_ledger_candidate_shares_tie_break_with_native_not_an_override():
    """A ledger-confirmed pmid that also already resolves natively to a
    DIFFERENT study goes through the SAME lexicographic-min tie-break as any
    other multi-study pmid -- there is no separate "ledger always wins"
    override path."""
    review = ReviewDocument(
        pmcid="PMC_LEDGER_TIE",
        tier="cc-by-nc",
        included_studies=[
            StudyReference(study_id="Zeta 2020", pmids=["12121212"]),
            StudyReference(study_id="Alpha 2019"),
        ],
        excluded_studies=[],
    )
    ledger = [
        _ledger_entry(
            pmcid="PMC_LEDGER_TIE",
            study_id="Alpha 2019",
            kind="included",
            pmid="12121212",
        )
    ]
    gold = build_task2_gold(review, ledger_entries=ledger)
    assert gold.pmid_to_study_id["12121212"] == [study_key("Alpha 2019"), study_key("Zeta 2020")]
    assert study_key("Alpha 2019") < study_key("Zeta 2020")  # sanity on the fixture


def test_task2_gold_empty_or_absent_ledger_is_byte_identical(review_xml):
    """Required backward-compat property: no ledger_entries arg, an explicit
    empty list, and an explicit None must all produce byte-identical gold."""
    doc = _doc(review_xml)
    gold_default = build_task2_gold(doc)
    gold_empty = build_task2_gold(doc, ledger_entries=[])
    gold_none = build_task2_gold(doc, evidence=None, resolutions=None, ledger_entries=None)
    assert gold_default == gold_empty == gold_none


@pytest.fixture(autouse=True)
def empty_corrections_without_data(empty_task1_corrections):
    """Always isolate synthetic gold from installed correction records."""
