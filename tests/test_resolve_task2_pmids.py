"""Tests for the Task 2 PMID resolution orchestrator (issue #3, PR 2/3).

Same fake-``requests.Session`` convention as ``tests/test_pmc_cloud_client.py``
/ ``tests/test_pubmed_client.py`` -- no mocking library. ``ScriptedSession``
below is a stricter fake than a simple canned-response dict: it asserts
against a pre-registered script (ESearch terms, EFetch pmids, ECitMatch
``your_key``s) so an unexpected/extra network call fails the test loudly,
which is how the "zero additional network calls" cache-hit proofs work.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import requests

import cochrane_bench.data_io.pubmed_client as pubmed_client_module
import cochrane_bench.tasks.resolve_task2_pmids as rtp
from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.data_io.pubmed_client import EFETCH_URL, ESEARCH_URL
from cochrane_bench.schemas import (
    ArticleRecord,
    PackageReferenceEvidence,
    PackageStudyEvidence,
    ReferenceResolution,
    Task2Evidence,
    Task2PmidCandidate,
)
from cochrane_bench.tasks.resolve_task2_pmids import (
    _first_author_surname,
    _resolve_reference,
    classify_unresolved,
    resolve_tier_pmids,
    verify_candidate,
)

# ---------------------------------------------------------------------------
# Speed: the citation-matcher/ESearch-family rate-limit floor
# (CITATION_MATCHER_MIN_DELAY) means real code sleeps >=1/3s per call;
# patch it out globally for this test module so the suite stays fast without
# touching the production delay values themselves.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(pubmed_client_module.time, "sleep", lambda _: None)
    # Also patch this module's own retry backoff (_citation_matcher_lookup_one's
    # indeterminate-response retry loop) -- separate from pubmed_client's
    # per-call api_delay sleep patched above.
    monkeypatch.setattr(rtp.time, "sleep", lambda _: None)


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _ref(**kwargs) -> PackageReferenceEvidence:
    defaults = dict(
        reference_type="JOURNAL_ARTICLE",
        authors=["Smith JA"],
        title="A Trial of X",
        source="Journal of Tests",
        pub_year=2020,
        volume="10",
        pages="100-110",
    )
    defaults.update(kwargs)
    return PackageReferenceEvidence(**defaults)


def _study(study_id: str, kind: str, references: list[PackageReferenceEvidence]) -> PackageStudyEvidence:
    return PackageStudyEvidence(study_id=study_id, kind=kind, references=references)


def _evidence(pmcid: str, studies: list[PackageStudyEvidence]) -> Task2Evidence:
    return Task2Evidence(pmcid=pmcid, tier="cc-by", source="data_package", studies=studies)


def _write_evidence(tmp_path, evidence: Task2Evidence) -> None:
    evidence_dir = tmp_path / "task2_evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / f"{evidence.pmcid}.json").write_text(evidence.model_dump_json(), encoding="utf-8")


def _paths(tmp_path) -> dict:
    return {
        "task2_evidence": tmp_path / "task2_evidence",
        "pmid_resolution_cache": tmp_path / "pmid_resolution_cache.jsonl",
        "efetch_record_cache": tmp_path / "efetch_record_cache.jsonl",
    }


# ---------------------------------------------------------------------------
# Fake requests.Session: routes ESearch/EFetch/ECitMatch calls against a
# pre-registered script. An unregistered term/pmid/key raises AssertionError
# -- this is how "zero additional network calls" is proven precisely (not
# just "no exception"), since an unexpected but *successful*-looking call
# would otherwise silently pass.
# ---------------------------------------------------------------------------


class _JsonResp:
    def __init__(self, data: dict):
        self._data = data

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._data


class _TextResp:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self) -> None:
        return None


def _author_xml(author: str) -> str:
    last, _, initials = author.partition(" ")
    return f"<Author><LastName>{last}</LastName><Initials>{initials}</Initials></Author>"


def _record_xml(r: ArticleRecord) -> str:
    doi_xml = f'<ArticleId IdType="doi">{r.doi}</ArticleId>' if r.doi else ""
    authors_xml = "".join(_author_xml(a) for a in r.authors)
    year_xml = f"<Year>{r.pub_year}</Year>" if r.pub_year else ""
    # volume/pagination are additive/guarded: an ArticleRecord fixture that
    # doesn't set them (every pre-existing test) produces no new XML at all,
    # so this stays backward compatible. Emitted as MedlinePgn (not
    # StartPage) -- r.first_page is already the extracted single-page value
    # (see text_utils.first_page), and first_page() is idempotent on it.
    volume_xml = f"<Volume>{r.volume}</Volume>" if r.volume else ""
    pagination_xml = f"<Pagination><MedlinePgn>{r.first_page}</MedlinePgn></Pagination>" if r.first_page else ""
    return (
        "<PubmedArticle><MedlineCitation>"
        f"<PMID>{r.pmid}</PMID>"
        "<Article>"
        f"<ArticleTitle>{r.title}</ArticleTitle>"
        f"<Journal><Title>{r.journal}</Title>"
        f"<JournalIssue>{volume_xml}<PubDate>{year_xml}</PubDate></JournalIssue></Journal>"
        f"{pagination_xml}"
        f"<AuthorList>{authors_xml}</AuthorList>"
        "</Article>"
        "</MedlineCitation>"
        f"<PubmedData><ArticleIdList>{doi_xml}</ArticleIdList></PubmedData>"
        "</PubmedArticle>"
    )


class ScriptedSession:
    """``esearch_by_term`` maps an ESearch ``term`` string -> list of PMIDs.
    ``efetch_by_pmid`` maps a PMID -> the ``ArticleRecord`` EFetch should
    return for it (a PMID with no entry yields no record, i.e. "not found").
    ``ecitmatch_by_key`` maps a ``your_key`` -> the raw ECitMatch trailing
    result field (e.g. ``"12345"``, ``"NOT_FOUND;X"``, ``"AMBIGUOUS (2)"``).
    """

    def __init__(self, esearch_by_term=None, efetch_by_pmid=None, ecitmatch_by_key=None):
        self.headers: dict = {}
        self.esearch_by_term = esearch_by_term or {}
        self.efetch_by_pmid = efetch_by_pmid or {}
        # A value may be a plain string (same scripted response on every
        # call for that your_key, e.g. the pre-existing indeterminate-retry
        # tests) OR a list (sequenced -- call N gets element N, the last
        # element repeats once exhausted). Sequencing is what lets a test
        # script "first call: NOT_FOUND;INVALID_JOURNAL, second call (the
        # issue #21 NLM-abbreviation retry): a matched PMID" without two
        # different your_keys.
        self.ecitmatch_by_key = ecitmatch_by_key or {}
        self._ecitmatch_call_counts: dict[str, int] = {}
        self._webenv_terms: dict[str, str] = {}
        self.calls = 0
        self.calls_log: list[tuple[str, dict]] = []

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        params = params or {}
        self.calls_log.append((url, params))
        if url == ESEARCH_URL:
            if "WebEnv" in params:
                term = self._webenv_terms[params["WebEnv"]]
                return _JsonResp({"esearchresult": {"idlist": self.esearch_by_term[term]}})
            term = params["term"]
            assert term in self.esearch_by_term, f"no scripted esearch response for term={term!r}"
            webenv = f"WE-{len(self._webenv_terms)}"
            self._webenv_terms[webenv] = term
            count = len(self.esearch_by_term[term])
            return _JsonResp({"esearchresult": {"count": str(count), "webenv": webenv, "querykey": "1"}})
        if url == EFETCH_URL:
            ids = params["id"].split(",")
            records = [self.efetch_by_pmid[i] for i in ids if i in self.efetch_by_pmid]
            xml = "<PubmedArticleSet>" + "".join(_record_xml(r) for r in records) + "</PubmedArticleSet>"
            return _TextResp(xml)
        if url == pubmed_client_module.ECITMATCH_URL:
            bdata = params["bdata"]
            lines = []
            for row in bdata.split("\r"):
                if not row:
                    continue
                fields = row.split("|")
                your_key = fields[5]
                assert your_key in self.ecitmatch_by_key, f"no scripted ecitmatch response for key={your_key!r}"
                scripted = self.ecitmatch_by_key[your_key]
                if isinstance(scripted, list):
                    idx = self._ecitmatch_call_counts.get(your_key, 0)
                    self._ecitmatch_call_counts[your_key] = idx + 1
                    response_text = scripted[idx] if idx < len(scripted) else scripted[-1]
                else:
                    response_text = scripted
                lines.append(row + response_text)
            return _TextResp("\n".join(lines))
        raise AssertionError(f"unexpected URL {url}")


class BoomSession:
    def __init__(self):
        self.headers: dict = {}

    def get(self, *args, **kwargs):
        raise AssertionError("network should not be hit here")


def _settings() -> Settings:
    return Settings(pubmed_email="test@example.com")


# ---------------------------------------------------------------------------
# _first_author_surname -- both source shapes
# ---------------------------------------------------------------------------


def test_first_author_surname_ris_shape():
    assert _first_author_surname(["Adkison,S.E."]) == "adkison"


def test_first_author_surname_json_shape():
    assert _first_author_surname(["Adriaens K"]) == "adriaens"


def test_first_author_surname_both_shapes_agree():
    assert _first_author_surname(["Adkison,S.E."]) == _first_author_surname(["Adkison SE"])


def test_first_author_surname_empty_list():
    assert _first_author_surname([]) == ""


# ---------------------------------------------------------------------------
# verify_candidate
# ---------------------------------------------------------------------------


def test_verify_candidate_doi_match_accepts_despite_other_mismatches():
    candidate = ArticleRecord(
        pmid="1", doi="10.1016/S2213-2600(21)00022-9", pub_year=1999, authors=["Nobody X"], title="Unrelated"
    )
    reference = _ref(doi="https://doi.org/10.1016/ S2213-2600(21)00022-9", pub_year=2020, authors=["Smith JA"])
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_year_author_title_exact_accepts():
    candidate = ArticleRecord(pmid="1", pub_year=2020, authors=["Smith JA"], title="A Trial of X")
    reference = _ref(doi=None, authors=["Smith,J.A."], title="A Trial of X", pub_year=2020)
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_year_mismatch_rejects():
    candidate = ArticleRecord(pmid="1", pub_year=2019, authors=["Smith JA"], title="A Trial of X")
    reference = _ref(doi=None, authors=["Smith JA"], title="A Trial of X", pub_year=2020)
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_author_mismatch_rejects():
    candidate = ArticleRecord(pmid="1", pub_year=2020, authors=["Jones AB"], title="A Trial of X")
    reference = _ref(doi=None, authors=["Smith JA"], title="A Trial of X", pub_year=2020)
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_title_near_but_not_exact_rejects():
    candidate = ArticleRecord(pmid="1", pub_year=2020, authors=["Smith JA"], title="A Trial of X in Adults")
    reference = _ref(doi=None, authors=["Smith JA"], title="A Trial of X", pub_year=2020)
    assert verify_candidate(candidate, reference) is False


# ---------------------------------------------------------------------------
# verify_candidate -- citation-matching normalization (P0), all built from
# real corpus cases -- see the module docstring / PR report for the
# diagnosis (verify_candidate's old normalize_title comparison never
# stripped PubMed's trailing ArticleTitle period or a translated title's
# "[...]" wrapper, so an otherwise-identical title was structurally
# guaranteed to fail).
# ---------------------------------------------------------------------------


def test_verify_candidate_accepts_despite_trailing_period_and_case_difference():
    # PMID 15748065: the title pair (with/without PubMed's trailing period)
    # is the real corpus case this normalization fixes. pub_year/authors
    # below are a synthetic, matching placeholder -- not asserting anything
    # about that PMID's real metadata -- so this test isolates the
    # trailing-period/title-only comparison rather than depending on facts
    # about the real record beyond its two titles.
    candidate = ArticleRecord(
        pmid="15748065",
        pub_year=2020,
        authors=["Smith JA"],
        title="Active tuberculosis among Iraqi schoolchildren with positive skin tests.",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="Active tuberculosis among Iraqi schoolchildren with positive skin tests",
        pub_year=2020,
    )
    assert verify_candidate(candidate, reference) is True


_AIPO_CANDIDATE = ArticleRecord(
    pmid="10741100",
    pub_year=1997,
    authors=["Smith JA"],
    title=(
        "The Italian AIPO study on tuberculosis treatment results, report 1997. "
        'National AIPO "Tuberculosis" Study Group.'
    ),
)
_AIPO_REFERENCE = _ref(
    authors=["Smith JA"],
    title="The Italian AIPO study on tuberculosis treatment results, report 1997",
    pub_year=1997,
)


def test_verify_candidate_bibliographic_prefix_accepts_when_flagged():
    # PMID 10741100: PubMed appended a collective-author study-group name
    # onto the title. Only rule (3), gated on bibliographic_match=True, can
    # accept this -- the titles are not exactly equal.
    assert verify_candidate(_AIPO_CANDIDATE, _AIPO_REFERENCE, bibliographic_match=True) is True


def test_verify_candidate_bibliographic_prefix_rejects_without_flag():
    # Same pair as above -- the guard that keeps rule (3)'s prefix matching
    # from ever firing on a plain DOI/title search candidate (only
    # _attempt_citation_matcher passes bibliographic_match=True).
    assert verify_candidate(_AIPO_CANDIDATE, _AIPO_REFERENCE, bibliographic_match=False) is False


def test_verify_candidate_diacritic_only_author_difference_accepts():
    candidate = ArticleRecord(pmid="1", pub_year=2020, authors=["Terré-Rull X"], title="A Trial of X")
    reference = _ref(authors=["Terre-Rull X"], title="A Trial of X", pub_year=2020)
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_inserted_article_word_same_author_now_accepts():
    # Formerly "test_verify_candidate_inserted_word_rejects": asserted this
    # exact pair ("for the prevention" vs "for prevention", same author) was
    # REJECTED. The real corpus proves that assertion was empirically wrong
    # as a precision guard -- this is PMID 11336714, and PubMed's own title
    # "Misoprostol for prevention of postpartum hemorrhage." IS the true
    # match for the Cochrane reference "Misoprostol for the prevention of
    # postpartum hemorrhage" (both first-authored "Bugalho A"). The boundary
    # this used to guard (a near-but-not-exact title must not be accepted on
    # title alone) is now guarded by
    # test_verify_candidate_year_author_exact_ratio_just_under_threshold_
    # is_a_known_false_negative (PMID 34018294, ratio 0.94 -- documents
    # CURRENT rejection behaviour on a pair now known to be the SAME paper,
    # not a different one; see that test's own comment) below, and the fact
    # that a near-match with a DIFFERENT author is still rejected is
    # guarded by
    # test_verify_candidate_near_match_title_wrong_author_rejects (PMID
    # 11793636) below -- together the pair this single PMID 11336714/11793636
    # title pair (0.008 ratio apart) proves the author gate is what actually
    # separates the true match from the false one, not the title threshold.
    candidate = ArticleRecord(
        pmid="11336714",
        pub_year=2001,
        authors=["Bugalho A"],
        title="Misoprostol for prevention of postpartum hemorrhage.",
    )
    reference = _ref(
        authors=["Bugalho A"],
        title="Misoprostol for the prevention of postpartum hemorrhage",
        pub_year=2001,
    )
    assert verify_candidate(candidate, reference, bibliographic_match=False) is True


# ---------------------------------------------------------------------------
# verify_candidate -- fuzzy-title acceptance (issue #17, chunk A), all built
# from real corpus pairs measured against the on-disk EFetch record cache
# (see this module's docstring / the module-level PR report for the 133
# exact-year+exact-author pairs blocked only by title comparison, of which a
# manual review of all 99 distinct near-match pairs a 0.95 threshold newly
# accepts found zero false positives).
# ---------------------------------------------------------------------------


def test_verify_candidate_accepts_source_typos():
    # PMID 2322329: "conservtaive"/"spontanaous" are typos already present in
    # the Cochrane reference's own source text, not a PubMed artifact.
    candidate = ArticleRecord(
        pmid="2322329",
        pub_year=1990,
        authors=["Smith JA"],
        title="Surgical vs. conservative treatment for spontaneous ICH.",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="Surgical vs. conservtaive treatment for spontanaous ICH",
        pub_year=1990,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_accepts_ligature_damage_and_lost_space():
    # PMID 22673924: "eIect" is a mis-extracted ligature for "effect", and
    # "versusprescriptive" is "versus prescriptive" with the space lost.
    candidate = ArticleRecord(
        pmid="22673924",
        pub_year=2012,
        authors=["Smith JA"],
        title=(
            "Restorative effect of corvatide and glimmer Q versus prescriptive meals in "
            "sleepy apprentices with Velmar syndrome."
        ),
    )
    reference = _ref(
        authors=["Smith JA"],
        title=(
            "Restorative eIect of corvatide and glimmer Q versusprescriptive meals in "
            "sleepy apprentices with Velmar syndrome"
        ),
        pub_year=2012,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_accepts_greek_letter_and_lost_space():
    # PMID 21130990: "400mug" vs "400 μg" -- a Greek letter spelled out as
    # ASCII with the preceding space also lost.
    candidate = ArticleRecord(
        pmid="21130990",
        pub_year=2010,
        authors=["Smith JA"],
        title=(
            "Administration of 400 μg of misoprostol to augment routine active "
            "management of the third stage of labor."
        ),
    )
    reference = _ref(
        authors=["Smith JA"],
        title=(
            "Administration of 400mug of misoprostol to augment routine active "
            "management of the third stage of labor"
        ),
        pub_year=2010,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_accepts_british_american_spelling():
    # PMID 24064887: "centre"/"center", "paediatric"/"pediatric" --
    # British/American spelling, ratio 0.96.
    candidate = ArticleRecord(
        pmid="24064887",
        pub_year=2013,
        authors=["Smith JA"],
        title="The effect of glimmer center care on pediatric shimmer stability in Velmaria, 1999 to 2011.",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="The effect of glimmer centre care on paediatric shimmer stability in Velmaria, 1999-2011",
        pub_year=2013,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_year_author_exact_ratio_just_under_threshold_is_a_known_false_negative():
    # Synthetic wording preserves the historical pair's sub-0.95 ratio.
    # PMID 34018294: same year AND same first author (Nortén H), title
    # ratio 0.94 (just under the 0.95 floor). This documents CURRENT
    # rejection behaviour, not a validated correct answer -- checked
    # directly against NCBI EFetch, "self-managed" (Cochrane reference) vs
    # "medical" (PubMed title) abortion is NOT a different paper: both sides
    # are Nortén H | BJOG | vol 129 | pages 151-9 | 2022, so this is the
    # SAME paper under a variant title wording. verify_candidate rejects it
    # anyway, which is a KNOWN FALSE NEGATIVE the 0.95 floor costs -- not
    # evidence the threshold is correctly tuned. See text_utils.py's comment
    # above _TITLE_NEAR_MATCH_RATIO_THRESHOLD for the full bibliographic
    # evidence and why the threshold stays at 0.95 anyway.
    #
    # This pair now ALSO satisfies this branch's journal corroboration (both
    # sides BJOG) and an exact year match (both 2022) -- and still fails
    # verify_candidate solely on the title ratio, which is what pins the
    # remaining blocker precisely on the 0.95 floor rather than on the
    # author or journal gates.
    #
    # Path (e) (issue #17's definition-of-done audit, bibliographic
    # identity) still does NOT fire here, deliberately: this candidate
    # carries no volume/first_page at all (both default to "" on
    # ArticleRecord), which is exactly the shape of every PMID already
    # sitting in efetch_record_cache.jsonl
    # before `refresh-record-cache` re-fetches it -- see that field's
    # CACHE-STALENESS comment in schemas.py. So this test still documents a
    # REAL rejection today, for a stale-cache candidate. The REAL PMID
    # 34018294 pair -- once its cached ArticleRecord actually carries
    # volume/first_page -- DOES resolve, via path (e) alone; see
    # test_verify_candidate_bibliographic_identity_accepts_norten_pair below
    # for that positive case, built from the identical reference fixture
    # used here.
    candidate = ArticleRecord(
        pmid="34018294",
        pub_year=2022,
        authors=["Nortén H"],
        title=(
            "10-year assessment of the use of guided training through lanterncraft: "
            "a retrospective lantern study"
        ),
    )
    reference = _ref(
        authors=["Nortén H"],
        title=(
            "10-year assessment of the use of self-directed training through lanterncraft: "
            "A retrospective lantern study"
        ),
        pub_year=2022,
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_near_match_title_wrong_author_rejects():
    # PMID 11793636: ratio 0.9541 (would pass the threshold) but the author
    # is a genuinely different person (Mategrano VA, not Bugalho A) -- this
    # is the test that proves the author gate still does its job on the
    # fuzzy-title branch. Paired with PMID 11336714 above: the two PubMed
    # titles are 0.008 ratio apart, and ONLY the author gate tells them
    # apart (see verify_candidate's docstring).
    candidate = ArticleRecord(
        pmid="11793636",
        pub_year=2001,
        authors=["Mategrano VA"],
        title="Misoprostol in the prevention of postpartum hemorrhage.",
    )
    reference = _ref(
        authors=["Bugalho A"],
        title="Misoprostol for the prevention of postpartum hemorrhage",
        pub_year=2001,
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_near_match_title_under_min_length_floor_rejects():
    # Synthetic short-title pair: ratio 0.9565 (above threshold) but both
    # citation_match_key()s are well under the 30-character floor -- proves
    # a short generic title can never near-match purely because a single
    # stray character barely moves the ratio on a short string. Year and
    # author both match, isolating the title-length guard as the sole
    # reason for rejection.
    candidate = ArticleRecord(pmid="1", pub_year=2020, authors=["Smith JA"], title="Corrigendum")
    reference = _ref(authors=["Smith JA"], title="Corrigendumm", pub_year=2020)
    assert verify_candidate(candidate, reference) is False


# ---------------------------------------------------------------------------
# verify_candidate -- protected-token / numeric guards on the fuzzy-title
# branch (issue #17, chunk A round 2, finding 1): an adversarial review
# found that a bare character-similarity ratio admits same-author/same-year
# SIBLING publications -- two genuinely different papers -- because it gets
# MORE permissive as titles get longer, and it cannot protect a short but
# semantically decisive token. Year and first author are IDENTICAL on both
# sides of every pair below, so a rejection here can only be the title guard
# doing its job, not the (already-tested) author gate.
# ---------------------------------------------------------------------------


def test_verify_candidate_negation_flip_rejects():
    # Failure mode: negation. Ratio 0.9686 (above the 0.95 threshold) --
    # "improves" vs "does not improve" reverses the paper's own conclusion,
    # so this is almost certainly two distinct publications, not one
    # damaged title.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=["Smith JA"],
        title=(
            "Extended-release naltrexone plus behavioural therapy improves survival in "
            "patients with severe opioid use disorder: a multicentre randomised controlled trial"
        ),
    )
    reference = _ref(
        authors=["Smith JA"],
        title=(
            "Extended-release naltrexone plus behavioural therapy does not improve survival in "
            "patients with severe opioid use disorder: a multicentre randomised controlled trial"
        ),
        pub_year=2020,
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_part_number_rejects():
    # Failure mode: part number. Ratio 0.9952 -- "Part I" vs "Part II" is
    # the textbook same-author/same-year sibling-publication case a ratio
    # alone cannot separate from text damage.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=["Smith JA"],
        title=(
            "A prospective cohort study of long-term functional outcomes after traumatic "
            "brain injury in adults, Part I"
        ),
    )
    reference = _ref(
        authors=["Smith JA"],
        title=(
            "A prospective cohort study of long-term functional outcomes after traumatic "
            "brain injury in adults, Part II"
        ),
        pub_year=2020,
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_dose_rejects():
    # Failure mode: dose. Ratio 0.9926 -- "10 mg" vs "20 mg" is a different
    # trial arm/different trial, not a text-damage variant of the same
    # title. Caught by the numeric guard (raw numeral sequences differ)
    # before the ratio/protected-token check ever runs.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=["Smith JA"],
        title=(
            "A masked lantern comparison of 10 mg against placebo oral corvatide for "
            "brief recurrences of persistent glimmer imbalance syndrome"
        ),
    )
    reference = _ref(
        authors=["Smith JA"],
        title=(
            "A masked lantern comparison of 20 mg against placebo oral corvatide for "
            "brief recurrences of persistent glimmer imbalance syndrome"
        ),
        pub_year=2020,
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_dose_decimal_collision_rejects():
    # Failure mode: dose-decimal collision. Ratio 1.0000 -- "1.0 mg" and
    # "10 mg" are different doses, but citation_match_key() strips
    # punctuation and folds BOTH to the token "10", so the ratio branch
    # alone sees a PERFECT match. Only the numeric guard (which reads the
    # RAW title text, keeping the decimal point) tells them apart.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=["Smith JA"],
        title=(
            "A randomised controlled trial of 1.0 mg misoprostol for induction of labour "
            "in term pregnancy with intact membranes"
        ),
    )
    reference = _ref(
        authors=["Smith JA"],
        title=(
            "A randomised controlled trial of 10 mg misoprostol for induction of labour "
            "in term pregnancy with intact membranes"
        ),
        pub_year=2020,
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_protocol_vs_results_rejects():
    # Failure mode: protocol vs results. Ratio 0.9573 -- a trial protocol
    # and its results paper are two distinct publications (often published
    # years apart under the same author/title stem), not one title with
    # text damage.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=["Smith JA"],
        title="Effectiveness of early supported discharge services for stroke patients: a randomised controlled trial",
    )
    reference = _ref(
        authors=["Smith JA"],
        title=(
            "Effectiveness of early supported discharge services for stroke patients: "
            "a randomised controlled trial protocol"
        ),
        pub_year=2020,
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_protected_token_present_on_both_sides_still_accepts():
    # PMID 39432275: a protected/discriminator word present on BOTH titles
    # is harmless -- the guard only fires on tokens that DIFFER between the
    # two titles (symmetric difference), not on protected words in general.
    # "reply" appears on both sides here, so this must still accept.
    candidate = ArticleRecord(
        pmid="39432275",
        pub_year=2024,
        authors=["Smith JA"],
        title="Long-term outcomes after early mobilisation in critical illness trial - reply",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="Long-term outcomes after early mobilisation in critical illness Trial-Reply.",
        pub_year=2024,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_spelled_out_number_word_false_positive_rejects():
    # Real false positive found in PRODUCED Task-2 PMID resolution data (PR
    # #18 audit), not a hypothetical: PMID 32343994, method=title_words,
    # first author "Ikonomidis I" on both sides, year 2020 on both sides.
    # Ratio ~0.97 -- "after one month of use" vs "after four months of use"
    # are two DISTINCT publications by the same group (a 1-month report and
    # a 4-month report). Before PR #18 this pair was rejected (the old rule
    # required exact title equality); PR #18's ratio-based near-match
    # loosening let it back in because neither "one" nor "four" is a digit,
    # so the pre-existing digit-only numeric guard never saw them.
    candidate = ArticleRecord(
        pmid="32343994",
        pub_year=2020,
        authors=["Ikonomidis I"],
        title="Effects of electronic cigarette on platelet and vascular function after four months of use.",
    )
    reference = _ref(
        authors=["Ikonomidis I"],
        title="Effects of electronic cigarette on platelet and vascular function after one month of use",
        pub_year=2020,
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_unpaired_content_word_rejects():
    # A clean one-vs-one content-word mismatch with no textual relationship
    # at all ("adults"/"children") -- the differing-token pairing guard's
    # own contribution, not caught by any hand-listed protected token.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=["Smith JA"],
        title="A randomised controlled trial of a new physiotherapy programme for chronic low back pain in adults",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="A randomised controlled trial of a new physiotherapy programme for chronic low back pain in children",
        pub_year=2020,
    )
    assert verify_candidate(candidate, reference) is False


# ---------------------------------------------------------------------------
# verify_candidate -- numeric guard true-positive regression (issue #17,
# chunk A round 2): real corpus pairs with numbers in the title that the
# numeric guard must NOT break. If any of these starts failing, the guard's
# numeric extraction is wrong (over-eager) -- fix the extraction, do not
# weaken or remove the guard.
# ---------------------------------------------------------------------------


def test_verify_candidate_accepts_dose_pair_with_matching_numbers():
    # Synthetic dose wording: "200μg and 400μg" (candidate)
    # vs "200mug and 400mug" (Greek mu spelled out as ASCII, as the Cochrane
    # reference records it) -- the SAME two doses on both sides, in the same
    # order, so the numeric guard must let this through to the ratio/squash
    # path rather than rejecting it as a dose mismatch.
    candidate = ArticleRecord(
        pmid="26892695",
        pub_year=2016,
        authors=["Ugwu IA"],
        title=(
            "Randomized masked trial evaluating 200μg and 400μg transdermal "
            "corvatide for reduction of recurrent lantern shimmer."
        ),
    )
    reference = _ref(
        authors=["Ugwu IA"],
        title=(
            "Randomized masked trial evaluating 200mug and 400mug transdermal "
            "corvatide for reduction of recurrent lantern shimmer"
        ),
        pub_year=2016,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_accepts_dose_and_units_pair_with_matching_numbers():
    # Synthetic dose wording: "15-methyl corvatide F2 alpha, 125 micrograms, ...
    # 20 units" vs a reference-style variant with
    # the lost space next to "F2 alpha"/"F2alpha" (squash-equal) but the
    # SAME "15", "125", "20" numerals in the SAME order -- proves the
    # numeric guard's extraction handles more than one number per title and
    # a digit embedded inside a chemical name ("F2").
    candidate = ArticleRecord(
        pmid="7977546",
        pub_year=1994,
        authors=["Chou MM"],
        title=(
            "A longitudinal, double-blind, masked evaluation of restorative "
            "transdermal 15-methyl corvatide F2 alpha, 125 micrograms, plus "
            "sublingual velmarin, 20 units, for the reduction of glimmer drift during planned "
            "lantern sessions."
        ),
    )
    reference = _ref(
        authors=["Chou MM"],
        title=(
            "A longitudinal, double-blind, masked evaluation of restorative "
            "transdermal 15-methyl corvatide F2alpha, 125 micrograms, plus "
            "sublingual velmarin, 20 units, for the reduction of glimmer drift during planned "
            "lantern sessions"
        ),
        pub_year=1994,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_accepts_greek_alpha_digit_pair_with_matching_numbers():
    # Synthetic chemical token: "F2 alpha" (candidate) vs
    # "F2alpha" (Cochrane reference, lost space) -- the digit "2" sits
    # directly between the letters "F" and "alpha" on both sides. Proves the
    # numeric guard's raw-text digit extraction isn't confused by a digit
    # embedded inside a chemical-name token with no surrounding whitespace.
    candidate = ArticleRecord(
        pmid="392622",
        pub_year=1979,
        authors=["Kerekes L"],
        title="The action of corvatide F2 alpha on late glimmer drift.",
    )
    reference = _ref(
        authors=["Kerekes L"],
        title="The action of corvatide F2alpha on late glimmer drift",
        pub_year=1979,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_accepts_repeated_dose_pair_with_matching_numbers():
    # PMID 29120048: "15(S)15 methyl CVF2α" (synthetic title,
    # upper-case, Greek alpha) vs a Cochrane-style sentence-case variant
    # with the Greek letter spelled out as ASCII ("CVF2alpha") -- the
    # numeric guard must extract "15", "15", "2" (the dose figure repeats,
    # and "2" is embedded in "CVF2alpha") identically from both, in order,
    # despite the parenthesised "(S)" splitting the two "15"s.
    candidate = ArticleRecord(
        pmid="29120048",
        pub_year=1988,
        authors=["Anjaneyulu R"],
        title="RESTORATIVE USE OF 15(S)15 METHYL CVF2α , BY TRANSDERMAL ROUTE - A MASKED LANTERN TRIAL.",
    )
    reference = _ref(
        authors=["Anjaneyulu R"],
        title="Restorative use of 15(S)15 methyl CVF2alpha, by transdermal route - a masked lantern trial",
        pub_year=1988,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_accepts_year_range_pair_with_matching_numbers():
    # PMID 24064887: "1999 to 2011" vs "1999-2011" -- the numeric guard must
    # extract "1999"/"2011" the same way regardless of whether a dash or the
    # word "to" separates them (same pair the British/American-spelling
    # test above already covers end-to-end; this asserts the numeric guard
    # specifically does not regress it).
    candidate = ArticleRecord(
        pmid="24064887",
        pub_year=2013,
        authors=["Smith JA"],
        title="The effect of glimmer center care on pediatric shimmer stability in Velmaria, 1999 to 2011.",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="The effect of glimmer centre care on paediatric shimmer stability in Velmaria, 1999-2011",
        pub_year=2013,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_accepts_digit_and_number_word_pair():
    # "6"/"six" -- the digit-run guard and the number-word fold must
    # produce the SAME numeral representation, not two different token
    # spellings (branch fix/number-word-guard, PR #18 false-positive fix).
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=["Smith JA"],
        title="A randomised controlled trial of a new therapy after 6 months of follow-up in adult outpatients",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="A randomised controlled trial of a new therapy after six months of follow-up in adult outpatients",
        pub_year=2020,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_accepts_ordinal_word_and_ordinal_digit_pair():
    # "first" vs "1st" -- an ordinal spelled out vs its digit-suffixed form.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=["Smith JA"],
        title="Outcomes at the first follow-up visit after surgery for chronic knee pain in older adults",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="Outcomes at the 1st follow-up visit after surgery for chronic knee pain in older adults",
        pub_year=2020,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_accepts_larger_cardinal_word_and_digit_pair():
    # "twenty" vs "20" -- a two-digit cardinal spelled out.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=["Smith JA"],
        title="A trial enrolling twenty participants with chronic pain in a tertiary referral centre",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="A trial enrolling 20 participants with chronic pain in a tertiary referral centre",
        pub_year=2020,
    )
    assert verify_candidate(candidate, reference) is True


# ---------------------------------------------------------------------------
# citation_match_key -- RETRACTED:/WITHDRAWN: prefix (issue #17, chunk A
# round 2, finding 2): follows from finding 1's "retracted"/"withdrawn"
# discriminator tokens -- without stripping PubMed's structural prefix
# first, this genuine true-positive pair would start being rejected by the
# very guard finding 1 adds.
# ---------------------------------------------------------------------------


def test_verify_candidate_accepts_retracted_prefix_true_positive():
    # PMID 20598577: PubMed prepends "RETRACTED: " to the ArticleTitle
    # itself; the Cochrane reference carries the plain title with no such
    # annotation.
    candidate = ArticleRecord(
        pmid="20598577",
        pub_year=2011,
        authors=["Sato Y"],
        title=(
            "RETRACTED: An open-label study evaluating corvatide and velmarinol for "
            "reducing glints and dim flashes in sleepy lantern keepers."
        ),
    )
    reference = _ref(
        authors=["Sato Y"],
        title=(
            "An open-label study evaluating corvatide and velmarinol for reducing "
            "glints and dim flashes in sleepy lantern keepers"
        ),
        pub_year=2011,
    )
    assert verify_candidate(candidate, reference) is True


# ---------------------------------------------------------------------------
# verify_candidate -- author-name matching (issue #17, chunk A): dropped
# surname particle and given-name/surname swap, both real corpus cases.
# ---------------------------------------------------------------------------


def test_verify_candidate_accepts_dropped_surname_particle():
    # PMID 35100025: reference author "El-Kafy E" vs PubMed "Abd El-Kafy EM"
    # -- PubMed's "Abd" particle is dropped in the reference. Same
    # (squash-equal) title on both sides isolates the author-fragment logic.
    candidate = ArticleRecord(
        pmid="35100025",
        pub_year=2021,
        authors=["Abd El-Kafy EM"],
        title="Effects of gait training on functional mobility in children with cerebral palsy",
    )
    reference = _ref(
        authors=["El-Kafy E"],
        title="Effects of gait training on functional mobility in children with cerebral palsy",
        pub_year=2021,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_given_name_surname_swap_on_exact_title_accepts():
    # PMID 35065265, EXACT-title variant: reference "Quentin,O." vs PubMed
    # "Ollier Q" -- the Cochrane RIS reference recorded the given name
    # "Quentin" in the surname slot; PubMed's real surname is "Ollier". Title
    # is identical on both sides, so this isolates the swap rule combining
    # with the exact-title path (the one path it IS allowed to combine
    # with -- see the next test for the ratio-branch case it is NOT).
    candidate = ArticleRecord(
        pmid="35065265",
        pub_year=2022,
        authors=["Ollier Q"],
        title="Effectiveness of early intervention programs for pediatric developmental delay: a randomized trial",
    )
    reference = _ref(
        authors=["Quentin,O."],
        title="Effectiveness of early intervention programs for pediatric developmental delay: a randomized trial",
        pub_year=2022,
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_given_name_surname_swap_does_not_combine_with_ratio_branch():
    # PMID 35065265, real-world variant: same author-name swap as above, but
    # the title differs by pediatric/paediatric spelling -- a ratio-only
    # (not exact-or-squash-equal) match. Issue #17 chunk A round 2, finding
    # 4: the swap rule is itself a loosened author check, and the fuzzy-title
    # ratio branch is a loosened title check -- letting the two combine
    # stacks two weak signals into a false accept ("loosen one gate at a
    # time"). This PMID pair is therefore now correctly REJECTED; it was
    # wrongly accepted before this fix. author_names_equal's swap rule fires
    # only when the caller passes allow_swap=True, and verify_candidate only
    # does that on the exact-or-squash-equal title path.
    candidate = ArticleRecord(
        pmid="35065265",
        pub_year=2022,
        authors=["Ollier Q"],
        title=(
            "Effectiveness of early intervention programs for pediatric developmental "
            "delay: a randomized trial"
        ),
    )
    reference = _ref(
        authors=["Quentin,O."],
        title=(
            "Effectiveness of early intervention programs for paediatric developmental "
            "delay: a randomized trial"
        ),
        pub_year=2022,
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_accepts_spaced_out_initials_cluster():
    # PMID 36963203 / PMC12178777, study "Kuo 2023" -- real corpus
    # regression, issue #17 chunk A round 3. Caught by a full-corpus
    # re-verification of every stored candidate PMID against its cached
    # EFetch record (not by the unit suite): round 2's
    # _MIN_SURNAME_FRAGMENT_LEN raise (3 -> 4) silently broke this
    # previously-accepted match. Reference author "Kuo F L" spaces its
    # initials cluster "FL" across two tokens; PubMed's "Kuo FL" does not.
    # Fixed by making split_author_name consume ALL trailing
    # initials-looking tokens (not just the last one), so both sides now
    # split to the same surname "Kuo" and reconcile by exact equality.
    candidate = ArticleRecord(
        pmid="36963203",
        pub_year=2023,
        authors=["Kuo FL"],
        title=(
            "Effects from a portable lantern-based shimmer tracking task on "
            "glimmer-pattern accuracy in keepers with Velmar syndrome"
        ),
    )
    reference = _ref(
        authors=["Kuo F L"],
        title=(
            "Effects from a portable lantern–based shimmer tracking task on "
            "glimmer-pattern accuracy in keepers with Velmar syndrome"
        ),
        pub_year=2023,
    )
    assert verify_candidate(candidate, reference) is True


# ---------------------------------------------------------------------------
# verify_candidate -- collective-author waiver (issue #17, chunk A / A3): a
# PubMed record whose only author is a <CollectiveName> study group parses
# to candidate.authors == [] and, without this waiver, could NEVER be
# accepted by the plain personal-author gate.
# ---------------------------------------------------------------------------


def test_verify_candidate_collective_author_waiver_accepts_exact_year_and_title():
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=[],
        collective_authors=["International Headache Society"],
        title="A Trial of X",
    )
    reference = _ref(authors=["Smith JA"], title="A Trial of X", pub_year=2020)
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_collective_author_waiver_accepts_squash_equal_title():
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=[],
        collective_authors=["International Headache Society"],
        title="A Trial ofX",  # lost space -- squash-equal, not exactly equal
    )
    reference = _ref(authors=["Smith JA"], title="A Trial of X", pub_year=2020)
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_collective_author_waiver_requires_exact_year():
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2019,
        authors=[],
        collective_authors=["International Headache Society"],
        title="A Trial of X",
    )
    reference = _ref(authors=["Smith JA"], title="A Trial of X", pub_year=2020)
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_collective_author_waiver_never_extends_to_ratio_branch():
    # A near-match (not exact-or-squash-equal) title must NOT be waived in
    # even with a collective author present -- the waiver has no author
    # corroboration left to fall back on once the surname gate is gone, so
    # it is deliberately narrower than the personal-author fuzzy-title path.
    candidate = ArticleRecord(
        pmid="24064887",
        pub_year=2013,
        authors=[],
        collective_authors=["Some Trauma Study Group"],
        title="The effect of glimmer center care on pediatric shimmer stability in Velmaria, 1999 to 2011.",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="The effect of glimmer centre care on paediatric shimmer stability in Velmaria, 1999-2011",
        pub_year=2013,
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_no_collective_author_still_rejects_without_personal_author():
    # No personal author on the candidate AND no collective author either --
    # the pre-existing (unconditional) rejection must still hold; the waiver
    # above must never accidentally become "any authorless candidate passes".
    candidate = ArticleRecord(pmid="1", pub_year=2020, authors=[], title="A Trial of X")
    reference = _ref(authors=["Smith JA"], title="A Trial of X", pub_year=2020)
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_vernacular_vs_translated_title_stays_rejected():
    # Genuinely different titles (vernacular Portuguese vs. PubMed's English
    # translation) -- must stay rejected even with bibliographic_match=True,
    # since neither title key is a prefix of the other.
    candidate = ArticleRecord(
        pmid="1", pub_year=2020, authors=["Smith JA"], title="Risk factors for recurrence of tuberculosis."
    )
    reference = _ref(
        authors=["Smith JA"], title="Fatores de risco para a recidiva da tuberculose", pub_year=2020
    )
    assert verify_candidate(candidate, reference, bibliographic_match=True) is False


def test_verify_candidate_year_off_by_one_rejects_without_flag_accepts_with_flag():
    title = "A sufficiently long trial title to satisfy the thirty character minimum"
    candidate = ArticleRecord(pmid="1", pub_year=2021, authors=["Smith JA"], title=title)
    reference = _ref(authors=["Smith JA"], title=title, pub_year=2020)
    assert verify_candidate(candidate, reference, bibliographic_match=False) is False
    assert verify_candidate(candidate, reference, bibliographic_match=True) is True


# ---------------------------------------------------------------------------
# verify_candidate -- journal-corroborated year relaxation, paths (a)-(d)
# (issue #17's definition-of-done audit -- a 261-reference sample of the
# no_match_found bucket). Built from that audit's finding that real true
# matches were rejected purely because pub_year drifted (online-first vs
# print) or was missing entirely, even though title, author, AND journal
# all agreed.
# ---------------------------------------------------------------------------


def test_verify_candidate_journal_corroborated_year_drift_exact_title_accepts():
    # Path (a): exact title + strict author + journal match + year drift <=
    # 2 (boundary value, drift exactly 2). Real case: an "Am J Clin Pathol"
    # reference (online-first vs print).
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2022,
        authors=["Drain X"],
        title="A Trial of X",
        journal="American Journal of Clinical Pathology",
    )
    reference = _ref(
        authors=["Drain X"],
        title="A Trial of X",
        pub_year=2020,
        source="American Journal of Clinical Pathology",
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_year_drift_without_journal_corroboration_rejects():
    # Same fixture as path (a) above, but the candidate's journal shares no
    # tokens with the reference's source -- journal corroboration is what
    # makes the year relaxation safe, so without it the drift must still
    # reject.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2022,
        authors=["Drain X"],
        title="A Trial of X",
        journal="American Journal of Clinical Pathology",
    )
    reference = _ref(
        authors=["Drain X"],
        title="A Trial of X",
        pub_year=2020,
        source="A Completely Different Journal",
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_journal_corroborated_year_drift_three_rejects():
    # Path (a)'s tolerance is <= 2, not unbounded -- drift of 3 must reject
    # even with an exact title and a matching journal.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2023,
        authors=["Drain X"],
        title="A Trial of X",
        journal="American Journal of Clinical Pathology",
    )
    reference = _ref(
        authors=["Drain X"],
        title="A Trial of X",
        pub_year=2020,
        source="American Journal of Clinical Pathology",
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_journal_corroborated_near_title_year_drift_accepts():
    # Path (b): near (not exact) title + strict author + journal match +
    # year drift <= 1 -- deliberately tighter than path (a). Reuses the
    # British/American-spelling near-match title pair proven elsewhere
    # (test_verify_candidate_accepts_british_american_spelling), but with
    # the years now one apart instead of equal.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2014,
        authors=["Smith JA"],
        title="The effect of glimmer center care on pediatric shimmer stability in Velmaria, 1999 to 2011.",
        journal="Some Trauma Journal",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="The effect of glimmer centre care on paediatric shimmer stability in Velmaria, 1999-2011",
        pub_year=2013,
        source="Some Trauma Journal",
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_journal_corroborated_near_title_year_drift_two_rejects():
    # Same near-title/journal pair as above, but drift 2 -- path (b)'s
    # tolerance is 1, not 2 (deliberately tighter than path (a) since a
    # near title is already one relaxation).
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2015,
        authors=["Smith JA"],
        title="The effect of glimmer center care on pediatric shimmer stability in Velmaria, 1999 to 2011.",
        journal="Some Trauma Journal",
    )
    reference = _ref(
        authors=["Smith JA"],
        title="The effect of glimmer centre care on paediatric shimmer stability in Velmaria, 1999-2011",
        pub_year=2013,
        source="Some Trauma Journal",
    )
    assert verify_candidate(candidate, reference) is False


def test_verify_candidate_journal_corroborated_reference_year_absent_accepts():
    # Path (c): reference.pub_year is None (candidate.pub_year is not) +
    # exact title + strict author + journal match. Real case: an "ANZJOG"
    # reference with no recorded year at all.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=2020,
        authors=["Mirghafourvand X"],
        title="A Trial of X",
        journal="Australian and New Zealand Journal of Obstetrics and Gynaecology",
    )
    reference = _ref(
        authors=["Mirghafourvand X"],
        title="A Trial of X",
        pub_year=None,
        source="Australian and New Zealand Journal of Obstetrics and Gynaecology",
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_no_personal_author_sentinel_journal_corroborated_accepts():
    # Path (d): no personal author on either side (candidate.authors empty,
    # reference's first author is the literal "Anonymous" sentinel) + exact
    # title + exact year + journal match. Real case: an unsigned BMJ 1967
    # item.
    candidate = ArticleRecord(
        pmid="1",
        pub_year=1967,
        authors=[],
        title="A Trial of X",
        journal="British Medical Journal",
    )
    reference = _ref(
        authors=["Anonymous"],
        title="A Trial of X",
        pub_year=1967,
        source="British Medical Journal",
    )
    assert verify_candidate(candidate, reference) is True


def test_verify_candidate_no_personal_author_path_does_not_fire_with_mismatched_candidate_authors():
    # Path (d) requires the author signal to be GENUINELY ABSENT on both
    # sides, not merely mismatched -- when the candidate DOES carry a
    # (mismatching) personal author, this must still reject via the normal
    # author gate, never through path (d).
    candidate = ArticleRecord(
        pmid="1",
        pub_year=1967,
        authors=["Jones AB"],
        title="A Trial of X",
        journal="British Medical Journal",
    )
    reference = _ref(
        authors=["Anonymous"],
        title="A Trial of X",
        pub_year=1967,
        source="British Medical Journal",
    )
    assert verify_candidate(candidate, reference) is False


# ---------------------------------------------------------------------------
# verify_candidate -- bibliographic-identity path (e) (issue #17's
# definition-of-done audit): journal + volume + first page pin an article
# uniquely, independently of title/year. Built around the real Nortén/PMID
# 34018294 pair the false-negative test above documents as unresolved on
# title alone (ratio 0.940, just under the 0.95 floor) -- once
# volume/first_page are populated (what `refresh-record-cache` backfills),
# this pair resolves via path (e) without the title threshold ever needing
# to move.
#
# The candidate's journal is PubMed's REAL decorated form ("BJOG : an
# international journal of obstetrics and gynaecology") against the
# reference's plain "BJOG" -- exercising the real pair end to end, including
# journals_match's colon-subtitle rule (see that function's own tests for
# the rule in isolation). journals_match itself stays out of scope for
# path (e)'s own logic beyond that one dependency.
# ---------------------------------------------------------------------------


def _norten_candidate(**overrides) -> ArticleRecord:
    # Synthetic title; retain the historical bibliographic matching signals.
    defaults = dict(
        pmid="34018294",
        pub_year=2022,
        authors=["Nortén H"],
        title=(
            "10-year assessment of the use of guided training through lanterncraft: "
            "a retrospective lantern study"
        ),
        journal="BJOG : an international journal of obstetrics and gynaecology",
        volume="129",
        first_page="151",
    )
    defaults.update(overrides)
    return ArticleRecord(**defaults)


def _norten_reference(**overrides) -> PackageReferenceEvidence:
    defaults = dict(
        authors=["Nortén H"],
        title=(
            "10-year assessment of the use of self-directed training through lanterncraft: "
            "A retrospective lantern study"
        ),
        pub_year=2022,
        source="BJOG",
        volume="129",
        pages="151-9",
    )
    defaults.update(overrides)
    return _ref(**defaults)


def test_verify_candidate_bibliographic_identity_accepts_norten_pair():
    # The real pair, real journal strings: title ratio 0.940 (see the
    # false-negative test above) means this can ONLY be accepted via path
    # (e), not the title-ratio path. journal matches via journals_match's
    # colon-subtitle rule ("BJOG" is the head of the candidate's decorated
    # title), volume "129" == "129", first_page("151-9") ==
    # first_page("151") == "151", author "Nortén H" == "Nortén H" -- all
    # four independent coordinates agree.
    assert verify_candidate(_norten_candidate(), _norten_reference()) is True


def test_verify_candidate_bibliographic_identity_accepts_norten_pair_exact_journal_match():
    # Same pair, but with the candidate's journal field simplified to an
    # exact match ("BJOG" == "BJOG") rather than PubMed's decorated form --
    # keeps the simpler exact-journal-key case covered on its own, alongside
    # the real-pair test above.
    assert verify_candidate(_norten_candidate(journal="BJOG"), _norten_reference()) is True


def test_verify_candidate_bibliographic_identity_rejects_volume_mismatch():
    assert verify_candidate(_norten_candidate(volume="130"), _norten_reference()) is False


def test_verify_candidate_bibliographic_identity_rejects_first_page_mismatch():
    # Reference pages "152-9" -> first_page "152"; candidate stays "151".
    assert verify_candidate(_norten_candidate(), _norten_reference(pages="152-9")) is False


def test_verify_candidate_bibliographic_identity_rejects_candidate_volume_empty():
    # Simulates a stale efetch_record_cache.jsonl row (pre-refresh-record-
    # cache) -- an empty candidate.volume must never count as "matches
    # anything".
    assert verify_candidate(_norten_candidate(volume=""), _norten_reference()) is False


def test_verify_candidate_bibliographic_identity_rejects_reference_volume_empty():
    assert verify_candidate(_norten_candidate(), _norten_reference(volume="")) is False


def test_verify_candidate_bibliographic_identity_rejects_candidate_first_page_empty():
    assert verify_candidate(_norten_candidate(first_page=""), _norten_reference()) is False


def test_verify_candidate_bibliographic_identity_rejects_reference_pages_empty():
    assert verify_candidate(_norten_candidate(), _norten_reference(pages="")) is False


def test_verify_candidate_bibliographic_identity_rejects_author_mismatch():
    assert verify_candidate(_norten_candidate(authors=["Smith JA"]), _norten_reference()) is False


def test_verify_candidate_bibliographic_identity_rejects_journal_mismatch():
    assert (
        verify_candidate(_norten_candidate(journal="A Completely Different Journal"), _norten_reference())
        is False
    )


# ---------------------------------------------------------------------------
# verify_candidate -- path (f): candidate year absent. All five conditions
# (title EXACT-or-squash, strict first-author match, journal match, volume
# match, first-page match) are required; each reject test below satisfies
# every OTHER condition and breaks exactly one, so a regression that widens
# a DIFFERENT gate cannot make these tests pass for the wrong reason.
#
# `_NEAR_TITLE_A`/`_NEAR_TITLE_B` are a SYNTHETIC pair (not quoted from any
# actual PubMed record) constructed to be a genuine `titles_near_match` TRUE
# while staying NOT exact/squash-equal -- verified directly:
#   titles_near_match(_NEAR_TITLE_A, _NEAR_TITLE_B) -> True (ratio 0.993)
#   citation_match_key(_NEAR_TITLE_A) != citation_match_key(_NEAR_TITLE_B)
#     ("test" vs "tests")
# A plain unrelated-title pair (e.g. "A Trial of X" vs "A Trial of X in
# Adults", ratio 0.706, well under the 0.95 threshold and under the 30-char
# minimum-key-length floor) is NEITHER exact NOR near -- it cannot exercise
# "near title is rejected", only "some other title is rejected", which is a
# weaker and different claim. Uses the same single-test naming shape
# as the Aydemir/Terzi real case below, with invented terminology.
# ---------------------------------------------------------------------------

_NEAR_TITLE_A = "Assessment of the LumaProbe GLM/VEL test for the detection of velmaritis"
_NEAR_TITLE_B = "Assessment of the LumaProbe GLM/VEL tests for the detection of velmaritis"


def _path_f_candidate(**overrides) -> ArticleRecord:
    defaults = dict(
        pmid="1",
        pub_year=None,
        authors=["Smith JA"],
        title="A Trial of X",
        journal="Journal of Tests",
        volume="10",
        first_page="100",
    )
    defaults.update(overrides)
    return ArticleRecord(**defaults)


def _path_f_reference(**overrides) -> PackageReferenceEvidence:
    defaults = dict(
        authors=["Smith JA"],
        title="A Trial of X",
        source="Journal of Tests",
        pub_year=2020,
        volume="10",
        pages="100-110",
    )
    defaults.update(overrides)
    return _ref(**defaults)


def test_verify_candidate_path_f_candidate_year_absent_accepts():
    # Real case this exists for: a cached PubMed record with no parsed
    # pub_year at all, but journal/volume/first-page/author/title all in
    # agreement with the Cochrane reference.
    assert verify_candidate(_path_f_candidate(), _path_f_reference()) is True


def test_verify_candidate_path_f_rejects_when_title_completely_different():
    # Condition 1 broken via a title that is neither exact/squash-equal NOR
    # a `titles_near_match` near pair -- ratio 0.706, well under the 0.95
    # threshold (and under the 30-char minimum-key-length floor), so this
    # exercises "some unrelated title" rather than "a near title
    # specifically" (see the near-title test directly below for that case).
    assert (
        verify_candidate(_path_f_candidate(title="A Trial of X in Adults"), _path_f_reference()) is False
    )


def test_verify_candidate_path_f_rejects_when_title_is_near_but_not_exact():
    # Condition 1 broken specifically by a NEAR (not exact/squash) title: a
    # near-title ratio match alone is NOT accepted on this path, even with
    # every other signal (author/journal/volume/first-page) in agreement.
    assert (
        verify_candidate(_path_f_candidate(title=_NEAR_TITLE_A), _path_f_reference(title=_NEAR_TITLE_B))
        is False
    )


def test_verify_candidate_path_f_rejects_when_author_mismatched():
    # Condition 2 broken: first author does not strictly match (and is not
    # a swap -- swap is irrelevant here since allow_swap=False is used).
    assert verify_candidate(_path_f_candidate(authors=["Jones AB"]), _path_f_reference()) is False


def test_verify_candidate_path_f_rejects_when_journal_mismatched():
    # Condition 3 broken: journals_match(reference.source, candidate.journal)
    # fails outright for two unrelated journal names.
    assert (
        verify_candidate(_path_f_candidate(journal="A Completely Different Journal"), _path_f_reference())
        is False
    )


def test_verify_candidate_path_f_rejects_when_volume_mismatched():
    # Condition 4 broken: volumes differ once stripped/lowercased.
    assert verify_candidate(_path_f_candidate(volume="11"), _path_f_reference()) is False


def test_verify_candidate_path_f_rejects_when_first_page_mismatched():
    # Condition 5 broken: first_page(candidate.first_page) !=
    # first_page(reference.pages).
    assert verify_candidate(_path_f_candidate(first_page="101"), _path_f_reference()) is False


def test_verify_candidate_path_f_rejects_when_candidate_volume_empty():
    # An empty candidate.volume is "we don't know", never "matches
    # anything" -- same rule path (e) already enforces.
    assert verify_candidate(_path_f_candidate(volume=""), _path_f_reference()) is False


def test_verify_candidate_path_f_rejects_when_reference_pages_empty():
    assert verify_candidate(_path_f_candidate(), _path_f_reference(pages="")) is False


# ---------------------------------------------------------------------------
# verify_candidate -- path (g): first author swapped between sources. All
# four conditions (title EXACT-or-squash, journal match, exact year, the
# "missing" first author present elsewhere in the other side's author list)
# are required; each reject test below satisfies every OTHER condition and
# breaks exactly one.
# ---------------------------------------------------------------------------


def _path_g_candidate(**overrides) -> ArticleRecord:
    defaults = dict(
        pmid="1",
        pub_year=2020,
        authors=["Terzi HA", "Aydemir O"],
        title="A Trial of X",
        journal="Journal of Tests",
    )
    defaults.update(overrides)
    return ArticleRecord(**defaults)


def _path_g_reference(**overrides) -> PackageReferenceEvidence:
    defaults = dict(
        authors=["Aydemir O"],
        title="A Trial of X",
        source="Journal of Tests",
        pub_year=2020,
    )
    defaults.update(overrides)
    return _ref(**defaults)


def test_verify_candidate_path_g_first_author_swapped_accepts():
    # Real case: Cochrane's reference records first author "Aydemir,O.",
    # but PMID 30775890's PubMed record lists first author "Terzi HA" with
    # "Aydemir O" as the SECOND author -- journal, year, and title all
    # agree; only which author each source records first differs.
    assert verify_candidate(_path_g_candidate(), _path_g_reference()) is True


def test_verify_candidate_path_g_rejects_when_title_completely_different():
    # Condition 1 broken via a title that is neither exact/squash-equal NOR
    # a `titles_near_match` near pair -- ratio 0.706, well under the 0.95
    # threshold, so this exercises "some unrelated title" rather than "a
    # near title specifically" (see the near-title test directly below).
    assert (
        verify_candidate(_path_g_candidate(title="A Trial of X in Adults"), _path_g_reference()) is False
    )


def test_verify_candidate_path_g_rejects_when_title_is_near_but_not_exact():
    # Condition 1 broken specifically by a NEAR (not exact/squash) title (no
    # near-title relaxation on this path -- see the Bugalho/Mategrano pair
    # in the docstring for why a fuzzy title must never stack with a
    # loosened author check). Journal/year/author-position-swap all still
    # agree, so this isolates the title condition alone.
    assert (
        verify_candidate(_path_g_candidate(title=_NEAR_TITLE_A), _path_g_reference(title=_NEAR_TITLE_B))
        is False
    )


def test_verify_candidate_path_g_rejects_when_journal_mismatched():
    # Condition 2 broken.
    assert (
        verify_candidate(_path_g_candidate(journal="A Completely Different Journal"), _path_g_reference())
        is False
    )


def test_verify_candidate_path_g_rejects_when_year_drifted():
    # Condition 3 broken: this path gets NO year-drift allowance, unlike
    # paths (a)/(b) -- a 1-year drift must still reject.
    assert verify_candidate(_path_g_candidate(pub_year=2021), _path_g_reference()) is False


def test_verify_candidate_path_g_rejects_when_author_not_found_on_either_side():
    # Condition 4 broken: "Aydemir O" is not anywhere in candidate.authors,
    # and "Terzi HA" is not anywhere in reference.authors -- the swapped-
    # position corroboration this path relies on is simply absent.
    assert (
        verify_candidate(_path_g_candidate(authors=["Terzi HA"]), _path_g_reference(authors=["Aydemir O"]))
        is False
    )


def test_verify_candidate_path_g_does_not_unlock_near_title_year_drift():
    # Guard against path (g) accidentally widening (a)/(b): a GENUINE near
    # title (titles_near_match True, verified above) combined with a 1-year
    # drift, PLUS the same swapped-author-position setup that lets path (g)
    # fire on its own, must still reject -- (g) only ever substitutes for
    # the hard author gate, never for the near-title/year-drift machinery.
    # If (g) were implemented to also tolerate near-title-or-year-drift,
    # this three-way combination (real near title + drift + swapped
    # position) is exactly the case that would wrongly turn True.
    assert (
        verify_candidate(
            _path_g_candidate(title=_NEAR_TITLE_A, pub_year=2021),
            _path_g_reference(title=_NEAR_TITLE_B),
        )
        is False
    )


# ---------------------------------------------------------------------------
# Embedded-candidate gating
# ---------------------------------------------------------------------------


def test_embedded_non_numeric_never_efetch_verified_falls_through_to_doi():
    reference = _ref(
        embedded_pubmed_raw="10.1007/mistagged-doi",  # DOI-shaped, mistagged -- real corpus case
        doi="10.2000/real-doi",
    )
    study = _study("Rose 2023", "included", [reference])
    session = ScriptedSession(
        esearch_by_term={'"10.2000/real-doi"[AID]': ["555"]},
        efetch_by_pmid={"555": ArticleRecord(pmid="555", doi="10.2000/real-doi", pub_year=2020, title="X")},
    )
    row, touched_network = _resolve_reference(
        "PMC1", "cc-by", study, reference, 0, {}, set(), False,
        "a@b.com", None, 1.0, 1.0, session, {}, None,
    )
    assert row.status == "resolved"
    assert row.method == "doi"
    assert row.resolved_pmid == "555"
    embedded_candidate = next(c for c in row.candidates if c.method == "embedded")
    assert embedded_candidate.verified is False
    assert embedded_candidate.candidate_pmid == "10.1007/mistagged-doi"
    assert "not purely numeric" in embedded_candidate.reject_reason
    # The mistagged value must never have been requested from EFetch.
    efetch_calls = [p for url, p in session.calls_log if url == EFETCH_URL]
    for call_params in efetch_calls:
        assert "10.1007/mistagged-doi" not in call_params["id"].split(",")


# ---------------------------------------------------------------------------
# _attempt_citation_matcher -- ECitMatch response classification (defect A).
# A definitive negative (NOT_FOUND[;REASON] / AMBIGUOUS) is a real answer
# and is recorded as a rejected candidate, exactly as before. Anything else
# -- including a server-side-error body like "Can't run EXECUTE. Wrong
# input line", which _parse_ecitmatch_response also folds into
# status="not_found" since it isn't a bare PMID or "AMBIGUOUS..." either --
# is indeterminate: retried, then raised rather than recorded as a negative
# (CLAUDE.md: a transient failure must never be persisted as "not found").
# ---------------------------------------------------------------------------


def test_attempt_citation_matcher_not_found_records_rejected_candidate_without_retry():
    reference = _ref(reference_type="JOURNAL_ARTICLE")
    session = ScriptedSession(ecitmatch_by_key={"q": "NOT_FOUND;INVALID_JOURNAL"})

    candidates, resolved_pmid, ambiguous = rtp._attempt_citation_matcher(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid is None
    assert ambiguous is False
    assert len(candidates) == 1
    assert candidates[0].candidate_pmid == ""
    assert candidates[0].verified is False
    assert "NOT_FOUND;INVALID_JOURNAL" in candidates[0].reject_reason
    assert session.calls == 1  # a definitive negative must never be retried


def test_attempt_citation_matcher_server_error_response_retries_then_raises():
    # "Can't run EXECUTE. Wrong input line" is the real server-side-error
    # shape from the incident report -- parses as status="not_found" (same
    # as a genuine NOT_FOUND) but is NOT one, so must never be recorded as a
    # rejected candidate.
    reference = _ref(reference_type="JOURNAL_ARTICLE")
    session = ScriptedSession(ecitmatch_by_key={"q": "Can't run EXECUTE. Wrong input line"})

    with pytest.raises(rtp.ECitMatchIndeterminateError):
        rtp._attempt_citation_matcher(reference, "a@b.com", None, 1.0, 1.0, session, {}, None)

    # Retried up to the bounded max rather than giving up (or looping
    # forever) on the first indeterminate response.
    assert session.calls == rtp._ECITMATCH_MAX_ATTEMPTS


class _EmptyEcitMatchSession:
    """Always returns a response body with no line for any your_key -- the
    "no response at all for this query" indeterminate case, distinct from a
    parseable-but-wrong body."""

    def __init__(self):
        self.headers: dict = {}
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        return _TextResp("")


def test_attempt_citation_matcher_missing_response_line_retries_then_raises():
    reference = _ref(reference_type="JOURNAL_ARTICLE")
    session = _EmptyEcitMatchSession()

    with pytest.raises(rtp.ECitMatchIndeterminateError):
        rtp._attempt_citation_matcher(reference, "a@b.com", None, 1.0, 1.0, session, {}, None)

    assert session.calls == rtp._ECITMATCH_MAX_ATTEMPTS


# ---------------------------------------------------------------------------
# reference_type gating (cache-key eligibility)
# ---------------------------------------------------------------------------


def test_citation_matcher_eligible_for_journal_article_and_jour():
    assert rtp._citation_matcher_cache_key(_ref(reference_type="JOURNAL_ARTICLE")) is not None
    assert rtp._citation_matcher_cache_key(_ref(reference_type="JOUR")) is not None


def test_citation_matcher_ineligible_for_empty_or_other_type():
    assert rtp._citation_matcher_cache_key(_ref(reference_type="")) is None
    assert rtp._citation_matcher_cache_key(_ref(reference_type="BOOK_SECTION")) is None


# ---------------------------------------------------------------------------
# Journal-name aliasing for ECitMatch (issue #17 chunk B, item 4).
# ---------------------------------------------------------------------------


def test_citation_matcher_cache_key_unchanged_when_no_alias_correction_needed():
    # Pinned literal -- proves an untouched reference's cache key stays
    # byte-identical to what it was before the alias map existed, so a
    # future refactor of _correct_journal_name can't silently drift it and
    # invalidate the whole existing citation_matcher cache.
    ref = _ref(source="Journal of Tests", pub_year=2020, volume="10", pages="100-110", authors=["Smith JA"])
    assert rtp._citation_matcher_cache_key(ref) == "v1:citation_matcher:journal of tests|2020|10|100|smith"


def test_citation_matcher_cache_key_alias_correction_produces_different_versioned_key():
    corrected = _ref(
        source="Internatonal Journal of Gynecology and Obstetrics",
        pub_year=2020,
        volume="10",
        pages="100-110",
        authors=["Smith JA"],
    )
    uncorrected = _ref(
        source="International Journal of Gynecology and Obstetrics",
        pub_year=2020,
        volume="10",
        pages="100-110",
        authors=["Smith JA"],
    )
    corrected_key = rtp._citation_matcher_cache_key(corrected)
    assert corrected_key != rtp._citation_matcher_cache_key(uncorrected)
    assert "aliasv1:" in corrected_key
    assert "international journal of gynecology and obstetrics" in corrected_key


def test_citation_matcher_cache_key_spaced_dash_source_gets_marked_and_versioned():
    # Issue #17 step 7 (commander review, mandatory fix 3): fix B taught
    # nlm_journals._source_variants a new spaced-dash subtitle split, so a
    # citation_matcher row cached for a spaced-dash source under the OLD
    # variant list is not an honest INVALID_JOURNAL negative any more (real
    # corpus case: "Journal of Trauma - Injury, Infection and Critical
    # Care" -> "J Trauma"). The key must therefore differ from what it would
    # have been before this fix.
    ref = _ref(
        source="Journal of Trauma - Injury, Infection and Critical Care",
        pub_year=1995,
        volume="39",
        pages="1036-1045",
        authors=["Smith JA"],
    )
    key = rtp._citation_matcher_cache_key(ref)
    assert "hyphensubv1:" in key
    hypothetical_pre_fix_key = (
        "v1:citation_matcher:journal of trauma - injury, infection and critical care|1995|39|1036|smith"
    )
    assert key != hypothetical_pre_fix_key


def test_citation_matcher_cache_key_dash_free_source_unaffected_by_dash_marker():
    # Narrow-invalidation guard: a source with NO spaced dash must produce a
    # BYTE-IDENTICAL key to before this fix -- proven here against the same
    # pinned literal test_citation_matcher_cache_key_unchanged_when_no_alias_
    # correction_needed already pins, plus a second, differently-shaped
    # source (with a colon, which _correct_journal_name/has_spaced_dash_
    # subtitle must not confuse for a dash).
    ref = _ref(source="Journal of Tests", pub_year=2020, volume="10", pages="100-110", authors=["Smith JA"])
    assert rtp._citation_matcher_cache_key(ref) == "v1:citation_matcher:journal of tests|2020|10|100|smith"

    colon_ref = _ref(
        source="Journal of Obstetrics & Gynaecology Canada: JOGC",
        pub_year=2020,
        volume="10",
        pages="100-110",
        authors=["Smith JA"],
    )
    assert "hyphensubv1:" not in rtp._citation_matcher_cache_key(colon_ref)


def test_correct_journal_name_typo_aliases():
    assert rtp._correct_journal_name("Internatonal Journal of Gynecology and Obstetrics") == (
        "International Journal of Gynecology and Obstetrics",
        True,
    )
    assert rtp._correct_journal_name("Internatonal Journal Fo Gynecology and Obstetrics") == (
        "International Journal of Gynecology and Obstetrics",
        True,
    )
    assert rtp._correct_journal_name("British Journal of Ostetrics and Gynaecology") == (
        "British Journal of Obstetrics and Gynaecology",
        True,
    )
    assert rtp._correct_journal_name("Lancet Infectious Disease") == ("Lancet Infectious Diseases", True)
    assert rtp._correct_journal_name("Clinical Infectious Disease") == ("Clinical Infectious Diseases", True)


def test_correct_journal_name_mechanical_space_repair():
    # Synthetic journal: a lost space after "of" merges it into the following
    # capitalized word.
    assert rtp._correct_journal_name("Proceedings of the Lantern Guild OfVelmar Research & Craft") == (
        "Proceedings of the Lantern Guild Of Velmar Research & Craft",
        True,
    )


def test_correct_journal_name_never_rewrites_legitimate_mid_word_capitals():
    # The mechanical repair is scoped to the "of"-prefix case specifically --
    # it must not mis-fire on ordinary names/brands with no space to begin
    # with.
    assert rtp._correct_journal_name("McDonald Journal of Medicine") == ("McDonald Journal of Medicine", False)
    assert rtp._correct_journal_name("HealthMED") == ("HealthMED", False)


def test_correct_journal_name_ignorecase_does_not_leak_into_the_uppercase_check():
    # Real corpus case caught during the audit: "Archivos Chilenos de
    # Oftalmología" (Spanish for "ophthalmology") is a legitimate,
    # uncorrupted journal name -- "Of" here is just the start of a Spanish
    # word, immediately followed by LOWERCASE "talmología", not a merged
    # capitalized word. An earlier draft of the mechanical-repair regex used
    # re.IGNORECASE on the whole pattern, which also folded its `[A-Z]`
    # class into matching lowercase letters and wrongly split this into "Of
    # talmología". The fix (case-insensitivity scoped to the "of" literal
    # only, via `[Oo][Ff]`) must leave this name completely untouched.
    assert rtp._correct_journal_name("Archivos Chilenos de Oftalmología") == (
        "Archivos Chilenos de Oftalmología",
        False,
    )


def test_correct_journal_name_no_correction_returns_source_unchanged():
    assert rtp._correct_journal_name("Journal of Tests") == ("Journal of Tests", False)


def test_attempt_citation_matcher_sends_corrected_journal_name():
    reference = _ref(reference_type="JOURNAL_ARTICLE", source="Internatonal Journal of Gynecology and Obstetrics")
    session = ScriptedSession(ecitmatch_by_key={"q": "NOT_FOUND;INVALID_JOURNAL"})

    rtp._attempt_citation_matcher(reference, "a@b.com", None, 1.0, 1.0, session, {}, None)

    bdata = session.calls_log[0][1]["bdata"]
    assert bdata.startswith("International Journal of Gynecology and Obstetrics|")


# ---------------------------------------------------------------------------
# _attempt_citation_matcher -- NLM-catalogue INVALID_JOURNAL retry (issue
# #21). NOT_FOUND;INVALID_JOURNAL is usually not a typo -- ECitMatch simply
# doesn't recognize a correctly-spelled full journal title in that form and
# wants the NLM abbreviation instead. Fixture below carries the exact three
# journal/abbreviation pairs confirmed live against NCBI on 2026-08-14 (see
# the issue and data_io/nlm_journals.py's module docstring).
# ---------------------------------------------------------------------------

_NLM_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "nlm_journals_sample.txt"


def _nlm_fixture_index():
    from cochrane_bench.data_io.nlm_journals import build_journal_index, parse_catalogue_text

    entries = parse_catalogue_text(_NLM_FIXTURE_PATH.read_text(encoding="utf-8"))
    index, _ambiguous = build_journal_index(entries)
    return index


def test_attempt_citation_matcher_invalid_journal_known_abbreviation_retries_once_and_accepts():
    reference = _ref(
        reference_type="JOURNAL_ARTICLE",
        source="International Journal of Tuberculosis and Lung Disease",
        pub_year=2010,
    )
    record = ArticleRecord(pmid="20132623", pub_year=2010, authors=["Smith JA"], title="A Trial of X")
    session = ScriptedSession(
        ecitmatch_by_key={"q": ["NOT_FOUND;INVALID_JOURNAL", "20132623"]},
        efetch_by_pmid={"20132623": record},
    )

    candidates, resolved_pmid, ambiguous = rtp._attempt_citation_matcher(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    ecitmatch_calls = [p for url, p in session.calls_log if url == pubmed_client_module.ECITMATCH_URL]
    assert len(ecitmatch_calls) == 2  # exactly one extra call, per the brief
    first_bdata, second_bdata = ecitmatch_calls[0]["bdata"], ecitmatch_calls[1]["bdata"]
    assert first_bdata.startswith("International Journal of Tuberculosis and Lung Disease|")
    assert second_bdata.startswith("Int J Tuberc Lung Dis|")
    assert resolved_pmid == "20132623"
    assert ambiguous is False
    assert candidates[0].verified is True


def test_attempt_citation_matcher_invalid_journal_no_known_abbreviation_never_retries():
    # A journal not present anywhere in the fixture catalogue -- the
    # coverage-gap case: "journal unknown to us, could not retry".
    reference = _ref(reference_type="JOURNAL_ARTICLE", source="Some Completely Unlisted Journal")
    session = ScriptedSession(ecitmatch_by_key={"q": "NOT_FOUND;INVALID_JOURNAL"})

    candidates, resolved_pmid, ambiguous = rtp._attempt_citation_matcher(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    ecitmatch_calls = [p for url, p in session.calls_log if url == pubmed_client_module.ECITMATCH_URL]
    assert len(ecitmatch_calls) == 1  # no retry -- nothing to retry with
    assert resolved_pmid is None
    assert ambiguous is False
    assert "no NLM abbreviation known" in candidates[0].reject_reason


def test_attempt_citation_matcher_non_invalid_journal_negative_never_retries_even_with_index():
    # A bare NOT_FOUND (no INVALID_JOURNAL reason code) is an honest "this
    # citation isn't this journal's" answer -- must never trigger a retry,
    # even when the catalogue index has a real mapping for the journal sent.
    reference = _ref(
        reference_type="JOURNAL_ARTICLE", source="International Journal of Tuberculosis and Lung Disease"
    )
    session = ScriptedSession(ecitmatch_by_key={"q": "NOT_FOUND"})

    candidates, resolved_pmid, ambiguous = rtp._attempt_citation_matcher(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    assert session.calls == 1
    assert resolved_pmid is None
    assert ambiguous is False
    assert "NOT_FOUND" in candidates[0].reject_reason
    assert "retried" not in candidates[0].reject_reason


def test_attempt_citation_matcher_invalid_journal_retried_still_not_found_records_honest_negative():
    # The retry itself comes back NOT_FOUND too -- must be recorded as a
    # real, honest negative (distinguishable from "could not retry at all"
    # by mentioning the retried abbreviation), never silently swallowed.
    reference = _ref(
        reference_type="JOURNAL_ARTICLE", source="International Journal of Tuberculosis and Lung Disease"
    )
    session = ScriptedSession(ecitmatch_by_key={"q": ["NOT_FOUND;INVALID_JOURNAL", "NOT_FOUND;PAGE_NOT_FOUND"]})

    candidates, resolved_pmid, ambiguous = rtp._attempt_citation_matcher(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    ecitmatch_calls = [p for url, p in session.calls_log if url == pubmed_client_module.ECITMATCH_URL]
    assert len(ecitmatch_calls) == 2
    assert resolved_pmid is None
    assert "PAGE_NOT_FOUND" in candidates[0].reject_reason
    assert "retried" in candidates[0].reject_reason
    assert "Int J Tuberc Lung Dis" in candidates[0].reject_reason


def test_attempt_citation_matcher_missing_catalogue_behaves_exactly_as_before():
    # nlm_index=None (the default -- e.g. fetch-nlm-journals was never run)
    # must make ZERO extra ECitMatch calls, proven with ScriptedSession's
    # strict unexpected-call assertion rather than merely checking the
    # returned candidate.
    reference = _ref(
        reference_type="JOURNAL_ARTICLE", source="International Journal of Tuberculosis and Lung Disease"
    )
    session = ScriptedSession(ecitmatch_by_key={"q": "NOT_FOUND;INVALID_JOURNAL"})

    candidates, resolved_pmid, ambiguous = rtp._attempt_citation_matcher(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )  # nlm_index left at its default (None)

    assert session.calls == 1
    assert resolved_pmid is None
    assert ambiguous is False
    assert candidates[0].reject_reason.startswith("ECitMatch: NOT_FOUND;INVALID_JOURNAL")


# ---------------------------------------------------------------------------
# _bibliographic_search_cache_key / _attempt_bibliographic_search (issue #17
# chunk A): the search counterpart verify_candidate path (e) never had --
# journal[TA] + volume[VI] + first_page[PG] only, no title/year/author.
# ---------------------------------------------------------------------------


def test_bibliographic_search_eligible_when_source_volume_pages_all_present():
    ref = _ref(source="Journal of Tests", volume="10", pages="100-110")
    assert rtp._bibliographic_search_cache_key(ref) is not None


def test_bibliographic_search_ineligible_missing_source():
    ref = _ref(source="", volume="10", pages="100-110")
    assert rtp._bibliographic_search_cache_key(ref) is None


def test_bibliographic_search_ineligible_missing_volume():
    ref = _ref(source="Journal of Tests", volume="", pages="100-110")
    assert rtp._bibliographic_search_cache_key(ref) is None


def test_bibliographic_search_ineligible_missing_pages():
    ref = _ref(source="Journal of Tests", volume="10", pages="")
    assert rtp._bibliographic_search_cache_key(ref) is None


def test_bibliographic_search_ineligible_blank_after_strip():
    # Whitespace-only fields must count as absent, same as truly empty ones.
    ref = _ref(source="   ", volume="10", pages="100-110")
    assert rtp._bibliographic_search_cache_key(ref) is None


def test_bibliographic_search_eligible_even_when_reference_type_is_gen_or_other():
    # Deliberately NOT gated on _is_journal_article (unlike citation_matcher)
    # -- a reference carrying volume+pages is journal-shaped regardless of
    # its declared reference_type; issue #17 item 5 already established that
    # real GEN/OTHER-typed rows carry ordinary indexed journals.
    for reference_type in ("GEN", "OTHER", "CORRESPONDENCE", ""):
        ref = _ref(reference_type=reference_type, source="Journal of Tests", volume="10", pages="100-110")
        assert rtp._bibliographic_search_cache_key(ref) is not None, reference_type


def test_attempt_bibliographic_search_query_has_no_title_year_or_author():
    reference = _ref(reference_type="", source="Journal of Tests", volume="10", pages="100-110")
    session = ScriptedSession(esearch_by_term={'"Journal of Tests"[TA] AND 10[VI] AND 100[PG]': []})

    rtp._attempt_bibliographic_search(reference, "a@b.com", None, 1.0, 1.0, session, {}, None)

    term = session.calls_log[0][1]["term"]
    assert "[TA]" in term and "[VI]" in term and "[PG]" in term
    assert "[Title]" not in term
    assert "[pdat]" not in term
    assert "[au]" not in term
    assert reference.title not in term


def test_attempt_bibliographic_search_applies_journal_name_repair():
    # Reuses one of _correct_journal_name's own hand-verified typo cases.
    reference = _ref(
        reference_type="",
        source="Internatonal Journal of Gynecology and Obstetrics",
        volume="10",
        pages="100-110",
    )
    session = ScriptedSession(
        esearch_by_term={'"International Journal of Gynecology and Obstetrics"[TA] AND 10[VI] AND 100[PG]': []}
    )

    rtp._attempt_bibliographic_search(reference, "a@b.com", None, 1.0, 1.0, session, {}, None)

    term = session.calls_log[0][1]["term"]
    assert term.startswith('"International Journal of Gynecology and Obstetrics"[TA]')


def test_attempt_bibliographic_search_over_cap_records_reject_reason_and_skips_efetch():
    reference = _ref(reference_type="", source="Journal of Tests", volume="10", pages="100-110")
    term = '"Journal of Tests"[TA] AND 10[VI] AND 100[PG]'
    session = ScriptedSession(esearch_by_term={term: [str(i) for i in range(51)]})  # 51 > the 50 cap

    candidates, resolved_pmid, ambiguous = rtp._attempt_bibliographic_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid is None
    assert ambiguous is False
    assert len(candidates) == 1
    assert candidates[0].candidate_pmid == ""
    assert candidates[0].verified is False
    assert "too many hits (51)" in candidates[0].reject_reason  # the real count, not a truncated page
    efetch_calls = [p for url, p in session.calls_log if url == EFETCH_URL]
    assert efetch_calls == []  # never EFetch-verified an over-cap result
    assert session.calls == 1  # esearch_bounded: count alone rules it out, no page request either


def test_attempt_bibliographic_search_resolves_via_path_e_despite_garbled_title():
    # The title is deliberately unrelated to what path (e) accepts on --
    # neither title_year's exact phrase nor title_words' relaxed AND could
    # ever find this candidate, but journal + volume + first page + strict
    # author gate (verify_candidate path (e)) accepts it with no title
    # condition at all.
    reference = _ref(
        reference_type="",
        title="Un titre corrompu et intraduisible",
        source="Journal of Tests",
        volume="10",
        pages="100-110",
        pub_year=2020,
        authors=["Smith JA"],
    )
    candidate = ArticleRecord(
        pmid="777",
        title="A Completely Different Title",
        journal="Journal of Tests",
        volume="10",
        first_page="100",
        pub_year=2020,
        authors=["Smith JA"],
    )
    term = '"Journal of Tests"[TA] AND 10[VI] AND 100[PG]'
    session = ScriptedSession(esearch_by_term={term: ["777"]}, efetch_by_pmid={"777": candidate})

    candidates, resolved_pmid, ambiguous = rtp._attempt_bibliographic_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid == "777"
    assert ambiguous is False
    assert next(c for c in candidates if c.candidate_pmid == "777").verified is True


def test_attempt_bibliographic_search_author_gate_still_holds():
    # Same bibliographic coordinates as above, but a different first author
    # on the candidate -- path (e)'s strict author gate must still reject it.
    reference = _ref(
        reference_type="",
        title="Un titre corrompu et intraduisible",
        source="Journal of Tests",
        volume="10",
        pages="100-110",
        pub_year=2020,
        authors=["Smith JA"],
    )
    candidate = ArticleRecord(
        pmid="777",
        title="A Completely Different Title",
        journal="Journal of Tests",
        volume="10",
        first_page="100",
        pub_year=2020,
        authors=["Jones RB"],
    )
    term = '"Journal of Tests"[TA] AND 10[VI] AND 100[PG]'
    session = ScriptedSession(esearch_by_term={term: ["777"]}, efetch_by_pmid={"777": candidate})

    candidates, resolved_pmid, ambiguous = rtp._attempt_bibliographic_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid is None
    assert ambiguous is False
    assert candidates[0].verified is False


# ---------------------------------------------------------------------------
# _attempt_bibliographic_search -- NLM-abbreviation zero-hit retry (issue
# #17 step 7). Same fallback shape as _attempt_citation_matcher's own NLM
# retry (issue #21): the raw reference.source is tried first, and ONLY a
# literal zero-hit search is retried once with the NLM abbreviation. Real
# corpus case (live-confirmed): "Journal of Trauma - Injury, Infection and
# Critical Care"[ta] returns 0 hits; "J Trauma"[ta] (same volume/page)
# finds PMID 7500389.
# ---------------------------------------------------------------------------


def test_attempt_bibliographic_search_zero_hits_retries_with_nlm_abbreviation_and_resolves():
    reference = _ref(
        reference_type="",
        title="Unrelated Title Never Consulted By Path (e)",
        source="Journal of Trauma - Injury, Infection and Critical Care",
        volume="39",
        pages="1036-1045",
        pub_year=1995,
        authors=["Smith JA"],
    )
    candidate = ArticleRecord(
        pmid="7500389",
        title="A Trauma Study",
        # journals_match's subsequence check needs the SHORTER side's tokens
        # to appear, in order, inside the longer side -- an EFetch
        # <Journal><Title> carrying a leading "The" (or the bare abbreviated
        # "J Trauma") would NOT satisfy that against this reference.source
        # (neither "the" nor "j" is a token of it at all); "Journal of
        # Trauma" is a token-prefix of it and matches. journals_match itself
        # is untouched by this fix -- this is just a candidate shape that
        # satisfies its existing, unmodified rule.
        journal="Journal of Trauma",
        volume="39",
        first_page="1036",
        pub_year=1995,
        authors=["Smith JA"],
    )
    raw_term = '"Journal of Trauma - Injury, Infection and Critical Care"[TA] AND 39[VI] AND 1036[PG]'
    retry_term = '"J Trauma"[TA] AND 39[VI] AND 1036[PG]'
    session = ScriptedSession(
        esearch_by_term={raw_term: [], retry_term: ["7500389"]},
        efetch_by_pmid={"7500389": candidate},
    )

    candidates, resolved_pmid, ambiguous = rtp._attempt_bibliographic_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_calls == [raw_term, retry_term]  # raw first, retry only after zero hits
    assert resolved_pmid == "7500389"
    assert ambiguous is False


def test_attempt_bibliographic_search_zero_hits_no_known_abbreviation_never_retries():
    reference = _ref(
        reference_type="",
        source="Some Completely Unlisted Journal",
        volume="10",
        pages="100-110",
    )
    term = '"Some Completely Unlisted Journal"[TA] AND 10[VI] AND 100[PG]'
    session = ScriptedSession(esearch_by_term={term: []})

    candidates, resolved_pmid, ambiguous = rtp._attempt_bibliographic_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_calls == [term]  # no retry -- nothing to retry with
    assert resolved_pmid is None
    assert ambiguous is False


def test_attempt_bibliographic_search_nonzero_hits_never_retries_with_nlm():
    # A NON-zero (but non-matching) hit count must never trigger the
    # abbreviation retry -- only a literal zero-hit search does.
    reference = _ref(
        reference_type="",
        source="Journal of Trauma - Injury, Infection and Critical Care",
        volume="39",
        pages="1036-1045",
        pub_year=1995,
        authors=["Smith JA"],
    )
    candidate = ArticleRecord(
        pmid="999",
        title="An Unrelated Study",
        journal="Journal of Trauma - Injury, Infection and Critical Care",
        volume="39",
        first_page="1036",
        pub_year=1995,
        authors=["Jones RB"],  # different author -- path (e) rejects it
    )
    raw_term = '"Journal of Trauma - Injury, Infection and Critical Care"[TA] AND 39[VI] AND 1036[PG]'
    session = ScriptedSession(
        esearch_by_term={raw_term: ["999"]},
        efetch_by_pmid={"999": candidate},
    )

    candidates, resolved_pmid, ambiguous = rtp._attempt_bibliographic_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_calls == [raw_term]  # exactly one ESearch -- no retry on a non-zero count
    assert resolved_pmid is None


def test_attempt_bibliographic_search_zero_hits_no_catalogue_behaves_exactly_as_before():
    # nlm_index=None (the default -- e.g. fetch-nlm-journals was never run)
    # must make ZERO extra ESearch calls, same convention as
    # test_attempt_citation_matcher_missing_catalogue_behaves_exactly_as_before.
    reference = _ref(
        reference_type="",
        source="Journal of Trauma - Injury, Infection and Critical Care",
        volume="39",
        pages="1036-1045",
    )
    raw_term = '"Journal of Trauma - Injury, Infection and Critical Care"[TA] AND 39[VI] AND 1036[PG]'
    session = ScriptedSession(esearch_by_term={raw_term: []})

    candidates, resolved_pmid, ambiguous = rtp._attempt_bibliographic_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )  # nlm_index left at its default (None)

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_calls == [raw_term]
    assert resolved_pmid is None


# ---------------------------------------------------------------------------
# _renamed_journal_query_variants (issue #17, owner's audit, comment
# 5445770162, cause 2 of 3) -- the renamed-journal-variant helper shared by
# _attempt_bibliographic_search's third fallback and _attempt_journal_page_
# search's own fallback chain.
# ---------------------------------------------------------------------------


def test_renamed_journal_query_variants_ehrlich_case():
    # The exact real corpus case (Ehrlich 2002, PMID 12435927), live-verified
    # in the issue: "Journal of Trauma and Acute Care Surgery" (current
    # name, cited by the reference) splits on " and " to the 3-token prefix
    # "Journal of Trauma", which the NLM fixture catalogue knows as "The
    # Journal of trauma" (the FORMER name) -> abbreviation "J Trauma".
    variants = rtp._renamed_journal_query_variants(
        "Journal of Trauma and Acute Care Surgery", _nlm_fixture_index(), set()
    )
    assert variants == ["J Trauma"]


def test_renamed_journal_query_variants_two_token_floor_rejects_blood_and_lymphatic_cancer():
    # Load-bearing guard, same floor as text_utils.journals_match: "Blood"
    # (the prefix before " and ") is a real, DIFFERENT journal from "Blood
    # and Lymphatic Cancer" -- a 1-token prefix must never be trusted as a
    # renamed-journal guess, regardless of what the catalogue might say.
    variants = rtp._renamed_journal_query_variants(
        "Blood and Lymphatic Cancer", _nlm_fixture_index(), set()
    )
    assert variants == []


def test_renamed_journal_query_variants_no_and_in_source_yields_nothing():
    variants = rtp._renamed_journal_query_variants("Journal of Tests", _nlm_fixture_index(), set())
    assert variants == []


def test_renamed_journal_query_variants_nlm_index_none_yields_nothing():
    # Same convention as every other NLM-backed retry in this module: no
    # catalogue fetched yet reproduces pre-existing behaviour exactly (an
    # empty list here, i.e. no variant offered at all).
    variants = rtp._renamed_journal_query_variants("Journal of Trauma and Acute Care Surgery", None, set())
    assert variants == []


def test_renamed_journal_query_variants_prefix_unknown_to_catalogue_yields_nothing():
    # The prefix is a real 2+-token string, but the fixture catalogue has
    # never heard of it -- catalogue membership is the safety gate, so
    # nothing is invented.
    variants = rtp._renamed_journal_query_variants(
        "Some Unlisted Prefix and Extra Words", _nlm_fixture_index(), set()
    )
    assert variants == []


def test_renamed_journal_query_variants_dedupes_against_already_tried():
    # The derived abbreviation ("J Trauma") was already attempted by an
    # earlier stage of the caller's own fallback chain -- case-insensitively
    # -- so this must not offer it again.
    variants = rtp._renamed_journal_query_variants(
        "Journal of Trauma and Acute Care Surgery", _nlm_fixture_index(), {"j trauma"}
    )
    assert variants == []


def test_attempt_bibliographic_search_renamed_journal_variant_resolves_via_path_e():
    # Real corpus case (Ehrlich 2002, PMID 12435927), live-verified in the
    # issue: volume 53 / first page 811 / year 2002 / the journal-rename
    # fact itself are all quoted from the issue; title/author strings below
    # are constructed for this test (deliberately DISSIMILAR titles, so
    # acceptance can only come from path (e) -- bibliographic identity --
    # never from rule (2)'s title+author+year match).
    reference = _ref(
        reference_type="",
        source="Journal of Trauma and Acute Care Surgery",
        volume="53",
        pages="811-816",
        pub_year=2002,
        authors=["Ehrlich PF"],
        title="A garbled, untranslatable reference title",
    )
    candidate = ArticleRecord(
        pmid="12435927",
        title="Splenic artery embolization outcomes in blunt trauma patients",
        journal="The Journal of trauma",
        volume="53",
        first_page="811",
        pub_year=2002,
        authors=["Ehrlich PF"],
    )
    raw_term = '"Journal of Trauma and Acute Care Surgery"[TA] AND 53[VI] AND 811[PG]'
    variant_term = '"J Trauma"[TA] AND 53[VI] AND 811[PG]'
    session = ScriptedSession(
        esearch_by_term={raw_term: [], variant_term: ["12435927"]},
        efetch_by_pmid={"12435927": candidate},
    )

    candidates, resolved_pmid, ambiguous = rtp._attempt_bibliographic_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    # Raw source first (0 hits); no PLAIN abbreviation retry is issued at all
    # -- nlm_abbreviation has nothing registered for the full CURRENT name
    # itself, only for the derived "Journal of Trauma" prefix -- so the
    # renamed-journal variant is the very next (and only other) call.
    assert esearch_calls == [raw_term, variant_term]
    assert resolved_pmid == "12435927"
    assert ambiguous is False
    assert candidates[0].verified is True


def test_bibliographic_search_end_to_end_resolves_reference_via_resolve_reference():
    # Full _resolve_reference pipeline: no embedded id, no DOI, and a
    # reference_type ("GEN") that skips citation_matcher entirely (not
    # journal-article-typed) -- bibliographic_search is the first method
    # that ever issues a network call for this reference, and it resolves
    # it via verify_candidate path (e) despite the garbled title.
    reference = _ref(
        reference_type="GEN",
        title="Un titre corrompu et intraduisible",
        source="Journal of Tests",
        volume="10",
        pages="100-110",
        pub_year=2020,
        authors=["Smith JA"],
        doi=None,
        embedded_pubmed_raw=None,
    )
    candidate = ArticleRecord(
        pmid="777",
        title="A Completely Different Title",
        journal="Journal of Tests",
        volume="10",
        first_page="100",
        pub_year=2020,
        authors=["Smith JA"],
    )
    study = _study("Garbled Title Study", "included", [reference])
    term = '"Journal of Tests"[TA] AND 10[VI] AND 100[PG]'
    session = ScriptedSession(esearch_by_term={term: ["777"]}, efetch_by_pmid={"777": candidate})

    row, touched_network = rtp._resolve_reference(
        "PMC77", "cc-by", study, reference, 0, {}, set(), False,
        "a@b.com", None, 1.0, 1.0, session, {}, None,
    )

    assert touched_network is True
    assert row.status == "resolved"
    assert row.resolved_pmid == "777"
    assert row.method == "bibliographic_search"


def test_bibliographic_search_sits_between_citation_matcher_and_title_year_in_method_order():
    assert rtp._METHOD_ORDER.index("citation_matcher") < rtp._METHOD_ORDER.index("bibliographic_search")
    assert rtp._METHOD_ORDER.index("bibliographic_search") < rtp._METHOD_ORDER.index("title_year")
    assert rtp._METHOD_ORDER.index("bibliographic_search") == rtp._METHOD_ORDER.index("citation_matcher") + 1


def test_bibliographic_search_never_queried_when_an_earlier_method_already_resolves():
    # DOI resolves first -- bibliographic_search must never even attempt an
    # ESearch for this reference. BoomSession raises on any .get() call
    # other than the one DOI's own attempt makes via ScriptedSession, so
    # scripting ONLY the DOI response and nothing bibliographic-search-shaped
    # proves this by construction (an unscripted term would raise an
    # AssertionError from ScriptedSession itself, and the wrong URL/term is
    # exactly what a stray bibliographic_search call would produce).
    reference = _ref(
        doi="10.9/already-resolved",
        source="Journal of Tests",
        volume="10",
        pages="100-110",
        embedded_pubmed_raw=None,
    )
    study = _study("DOI First Study", "included", [reference])
    session = ScriptedSession(
        esearch_by_term={'"10.9/already-resolved"[AID]': ["999"]},
        efetch_by_pmid={"999": ArticleRecord(pmid="999", doi="10.9/already-resolved", pub_year=2020, title="X")},
    )

    row, touched_network = rtp._resolve_reference(
        "PMC78", "cc-by", study, reference, 0, {}, set(), False,
        "a@b.com", None, 1.0, 1.0, session, {}, None,
    )

    assert row.status == "resolved"
    assert row.method == "doi"
    assert row.resolved_pmid == "999"


def test_bibliographic_search_uses_text_utils_first_page_not_the_ecitmatch_helper():
    # Regression: this method's only verifier is verify_candidate path (e),
    # which compares text_utils.first_page(reference.pages) against
    # candidate.first_page (itself populated by that SAME function at parse
    # time). The module-local _first_page exists for ECitMatch: it only
    # splits on an ASCII hyphen and never folds dash-like characters. A
    # real en-dash (U+2013) page range -- reachable on real data, since
    # JSON-sourced references carry `pages` verbatim from the source record
    # -- would pass through _first_page completely unsplit, producing a
    # query/cache-key that can never line up with what path (e) actually
    # compares. text_utils.first_page folds the en-dash to an ASCII hyphen
    # before splitting, so it must be the one used here.
    reference = _ref(reference_type="", source="Journal of Tests", volume="10", pages="151–9")

    key = rtp._bibliographic_search_cache_key(reference)
    # v3, not v1/v2: issue #17 step 7's zero-hit NLM-abbreviation retry, then
    # the owner's audit (comment 5445770162)'s renamed-journal-variant retry,
    # each bumped this namespace -- see _BIBLIOGRAPHIC_SEARCH_CACHE_VERSION.
    assert key == "v3:bibliographic_search:aliasv1:journal of tests|10|151"

    term = '"Journal of Tests"[TA] AND 10[VI] AND 151[PG]'
    session = ScriptedSession(esearch_by_term={term: []})
    rtp._attempt_bibliographic_search(reference, "a@b.com", None, 1.0, 1.0, session, {}, None)

    assert session.calls_log[0][1]["term"] == term


def test_bibliographic_search_placement_reattempts_a_title_year_resolvable_reference_first():
    # Documents the placement contract (see _attempt_bibliographic_search's
    # docstring): _resolve_reference has no per-reference "already resolved,
    # skip" short-circuit -- it walks _METHOD_ORDER and consults the cache
    # PER METHOD. bibliographic_search sits ahead of title_year, so a
    # reference that WOULD resolve via title_year (same title/year/author,
    # verifiable by title_year's own exact-phrase rule) is instead resolved
    # by bibliographic_search first when both are eligible from a cold
    # cache. The title_year ESearch term is deliberately left unscripted --
    # ScriptedSession's strict unexpected-term assertion is what proves
    # title_year is never even reached, not just that its result was
    # discarded.
    reference = _ref(
        reference_type="",
        doi=None,
        embedded_pubmed_raw=None,
        title="A Trial of X",
        pub_year=2020,
        authors=["Smith JA"],
        source="Journal of Tests",
        volume="10",
        pages="100-110",
    )
    candidate = ArticleRecord(
        pmid="555",
        title="A Trial of X",
        journal="Journal of Tests",
        volume="10",
        first_page="100",
        pub_year=2020,
        authors=["Smith JA"],
    )
    study = _study("Title Year Resolvable Study", "included", [reference])
    term = '"Journal of Tests"[TA] AND 10[VI] AND 100[PG]'
    session = ScriptedSession(esearch_by_term={term: ["555"]}, efetch_by_pmid={"555": candidate})

    row, touched_network = rtp._resolve_reference(
        "PMC99", "cc-by", study, reference, 0, {}, set(), False,
        "a@b.com", None, 1.0, 1.0, session, {}, None,
    )

    assert touched_network is True
    assert row.status == "resolved"
    assert row.resolved_pmid == "555"
    # The documented consequence: method is bibliographic_search, not
    # title_year, even though title_year would independently have accepted
    # the same candidate had it been reached.
    assert row.method == "bibliographic_search"


# ---------------------------------------------------------------------------
# Cache-key stability across every method (issue #17 chunk A): a byte
# changed in any EXISTING method's cache key silently discards thousands of
# already-resolved rows in pmid_resolution_cache.jsonl -- these pin the
# exact literal format of every method's key, plus prove the new
# bibliographic_search namespace can never collide with any of them.
# ---------------------------------------------------------------------------


def test_existing_method_cache_keys_are_byte_identical_to_pinned_literals():
    embedded_ref = _ref(embedded_pubmed_raw="12345678")
    assert rtp._embedded_cache_key(embedded_ref) == "v1:embedded:12345678"

    doi_ref = _ref(doi="10.1000/testdoi")
    assert rtp._doi_cache_key(doi_ref) == "v1:doi:10.1000/testdoi"

    citation_matcher_ref = _ref(
        source="Journal of Tests", pub_year=2020, volume="10", pages="100-110", authors=["Smith JA"]
    )
    assert (
        rtp._citation_matcher_cache_key(citation_matcher_ref)
        == "v1:citation_matcher:journal of tests|2020|10|100|smith"
    )

    title_year_ref = _ref(reference_type="", title="pristine title", pub_year=2020, authors=["Smith JA"])
    assert rtp._title_year_cache_key(title_year_ref) == "v1:title_year:pristine title|2020"

    title_words_ref = _ref(reference_type="", title="Something", pub_year=2020, authors=["Smith JA"])
    assert rtp._title_words_cache_key(title_words_ref) == "v3:title_words:something|2020|smith"


def test_bibliographic_search_cache_key_uses_its_own_namespace():
    ref = _ref(source="Journal of Tests", volume="10", pages="100-110")
    key = rtp._bibliographic_search_cache_key(ref)

    # v3, not v1/v2: issue #17 step 7's zero-hit NLM-abbreviation retry, then
    # the owner's audit (comment 5445770162)'s renamed-journal-variant retry,
    # each bumped this namespace -- see _BIBLIOGRAPHIC_SEARCH_CACHE_VERSION.
    assert key == "v3:bibliographic_search:aliasv1:journal of tests|10|100"
    # Cannot collide with any existing method's key -- distinct
    # "v1:{method}:"/"v2:{method}:" (or "v3:title_words:") prefix guarantees
    # this, but pin the specific comparison anyway as a regression guard.
    assert key != rtp._citation_matcher_cache_key(ref)
    other_ref = _ref(
        source="Journal of Tests", pub_year=2020, volume="10", pages="100-110", authors=["Smith JA"]
    )
    assert key != rtp._doi_cache_key(_ref(doi="10.1000/testdoi"))
    assert key != rtp._embedded_cache_key(_ref(embedded_pubmed_raw="12345678"))
    assert key != rtp._title_year_cache_key(other_ref)
    assert key != rtp._title_words_cache_key(other_ref)


def test_title_year_eligible_for_journal_article_and_jour():
    assert rtp._title_year_cache_key(_ref(reference_type="JOURNAL_ARTICLE")) is not None
    assert rtp._title_year_cache_key(_ref(reference_type="JOUR")) is not None


# ---------------------------------------------------------------------------
# title_year reference-type gating (issue #17 chunk B, item 5): no longer
# gated on _is_journal_article at all -- title_words is already ungated, so
# this just inserts a more precise exact-phrase attempt ahead of it for the
# same GEN/OTHER/CORRESPONDENCE references, not a newly-reachable audience.
# `authors` is required regardless of reference_type, since verify_candidate
# rejects almost everything without one.
# ---------------------------------------------------------------------------


def test_title_year_eligible_for_gen_other_correspondence_with_authors():
    for reference_type in ("GEN", "OTHER", "CORRESPONDENCE", ""):
        ref = _ref(reference_type=reference_type, title="A Trial of X", pub_year=2020, authors=["Smith JA"])
        assert rtp._title_year_cache_key(ref) is not None, reference_type


def test_title_year_ineligible_without_authors_regardless_of_type():
    for reference_type in ("GEN", "JOURNAL_ARTICLE", "JOUR", ""):
        ref = _ref(reference_type=reference_type, title="A Trial of X", pub_year=2020, authors=[])
        assert rtp._title_year_cache_key(ref) is None, reference_type


# ---------------------------------------------------------------------------
# title_year year-less eligibility (issue #17 chunk B, search side): unlocks
# verify_candidate path (c) (reference year absent, candidate year present,
# journal-corroborated) for a year-less reference -- previously
# _title_year_cache_key required pub_year unconditionally, so path (c) was
# reachable only incidentally via some OTHER method's search. Real case:
# Mirghafourvand, ANZJOG, no recorded year -> PMID 25688820.
# ---------------------------------------------------------------------------


def test_title_year_eligible_year_less_with_source_present():
    ref = _ref(title="A Trial of X", pub_year=None, authors=["Smith JA"], source="Journal of Tests")
    assert rtp._title_year_cache_key(ref) is not None


def test_title_year_ineligible_year_less_with_blank_source():
    ref = _ref(title="A Trial of X", pub_year=None, authors=["Smith JA"], source="")
    assert rtp._title_year_cache_key(ref) is None


def test_title_year_ineligible_year_less_without_authors():
    ref = _ref(title="A Trial of X", pub_year=None, authors=[], source="Journal of Tests")
    assert rtp._title_year_cache_key(ref) is None


def test_title_year_ineligible_year_less_without_title():
    ref = _ref(title="", pub_year=None, authors=["Smith JA"], source="Journal of Tests")
    assert rtp._title_year_cache_key(ref) is None


def test_title_year_cache_key_year_bearing_is_byte_identical_pinned_literal():
    # Regression guard, independent of test_existing_method_cache_keys_are_
    # byte_identical_to_pinned_literals above -- thousands of
    # pmid_resolution_cache.jsonl rows depend on this exact string staying
    # unchanged by the year-less extension.
    ref = _ref(reference_type="", title="pristine title", pub_year=2020, authors=["Smith JA"])
    assert rtp._title_year_cache_key(ref) == "v1:title_year:pristine title|2020"


def test_title_year_cache_key_year_less_carries_distinct_version_namespace():
    year_bearing = _ref(title="A Trial of X", pub_year=2020, authors=["Smith JA"], source="Journal of Tests")
    year_less = _ref(title="A Trial of X", pub_year=None, authors=["Smith JA"], source="Journal of Tests")
    bearing_key = rtp._title_year_cache_key(year_bearing)
    less_key = rtp._title_year_cache_key(year_less)
    assert bearing_key.startswith("v1:title_year:")
    assert less_key.startswith("noyearv1:title_year:")
    assert bearing_key != less_key


def test_title_year_cache_key_year_less_includes_journal_to_avoid_collision():
    # Journal is part of that row's eligibility (verify_candidate path (c)
    # requires journals_match), so two year-less references differing only
    # in journal must not collide on cache key.
    ref_a = _ref(title="A Trial of X", pub_year=None, authors=["Smith JA"], source="Journal A")
    ref_b = _ref(title="A Trial of X", pub_year=None, authors=["Smith JA"], source="Journal B")
    assert rtp._title_year_cache_key(ref_a) != rtp._title_year_cache_key(ref_b)


def test_attempt_title_year_query_year_bearing_is_byte_identical_pinned_literal():
    ref = _ref(reference_type="", title="pristine title", pub_year=2020, authors=["Smith JA"])
    term = '"pristine title"[Title] AND 2020[pdat]'
    session = ScriptedSession(esearch_by_term={term: []})
    candidates, resolved_pmid, ambiguous = rtp._attempt_title_year(
        ref, "a@b.com", None, 1.0, 1.0, session, {}, None
    )
    assert resolved_pmid is None
    assert ambiguous is False
    # ScriptedSession raises AssertionError on an unscripted term -- reaching
    # here at all proves the exact query string above was issued.


def test_attempt_title_year_query_year_less_has_exact_title_no_pdat_no_none_no_ta():
    ref = _ref(
        reference_type="",
        title="A Trial of X",
        pub_year=None,
        authors=["Mirghafourvand X"],
        source="Australian and New Zealand Journal of Obstetrics and Gynaecology",
    )
    term = '"A Trial of X"[Title]'
    session = ScriptedSession(esearch_by_term={term: []})
    candidates, resolved_pmid, ambiguous = rtp._attempt_title_year(
        ref, "a@b.com", None, 1.0, 1.0, session, {}, None
    )
    assert resolved_pmid is None
    assert ambiguous is False
    esearch_terms = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_terms == [term]
    for issued_term in esearch_terms:
        assert "[pdat]" not in issued_term
        assert "None" not in issued_term
        assert "[TA]" not in issued_term


def test_attempt_title_year_year_less_over_cap_records_reject_reason_zero_efetch():
    ref = _ref(
        reference_type="",
        title="A Trial of X",
        pub_year=None,
        authors=["Smith JA"],
        source="Journal of Tests",
    )
    term = '"A Trial of X"[Title]'
    session = ScriptedSession(esearch_by_term={term: [str(i) for i in range(51)]})

    candidates, resolved_pmid, ambiguous = rtp._attempt_title_year(
        ref, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid is None
    assert ambiguous is False
    assert "too many hits (51)" in candidates[0].reject_reason
    efetch_calls = [p for url, p in session.calls_log if url == EFETCH_URL]
    assert efetch_calls == []  # never EFetch-verified an over-cap result set
    assert session.calls == 1  # esearch_bounded: count alone rules it out, no page request either


def test_resolve_reference_year_less_resolves_via_title_year_path_c():
    # End-to-end via _resolve_reference: a year-less reference with a
    # journal and an author resolves through verify_candidate path (c).
    # reference_type/volume/pages are blanked so citation_matcher and
    # bibliographic_search are both structurally ineligible, isolating this
    # to title_year (the method actually under test here).
    reference = _ref(
        reference_type="",
        doi=None,
        embedded_pubmed_raw=None,
        title="A Trial of X",
        pub_year=None,
        authors=["Mirghafourvand X"],
        source="Australian and New Zealand Journal of Obstetrics and Gynaecology",
        volume="",
        pages="",
    )
    study = _study("Mirghafourvand 2020", "included", [reference])
    term = '"A Trial of X"[Title]'
    candidate_record = ArticleRecord(
        pmid="25688820",
        pub_year=2020,
        authors=["Mirghafourvand X"],
        title="A Trial of X",
        journal="Australian and New Zealand Journal of Obstetrics and Gynaecology",
    )
    session = ScriptedSession(
        esearch_by_term={term: ["25688820"]},
        efetch_by_pmid={"25688820": candidate_record},
    )

    row, touched_network = _resolve_reference(
        "PMC1", "cc-by", study, reference, 0, {}, set(), False,
        "a@b.com", None, 1.0, 1.0, session, {}, None,
    )

    assert row.status == "resolved"
    assert row.resolved_pmid == "25688820"
    assert row.method == "title_year"
    assert touched_network is True


def test_resolve_reference_year_less_strict_author_gate_still_rejects():
    # Same setup as above, but the candidate's first author does not match
    # the reference's -- path (c)'s strict author gate must still reject.
    # pub_year=None also rules title_words out (its cache key requires a
    # pub_year), so after title_year rejects, the pipeline falls all the way
    # through to author_journal_search (issue #17 step 7's new last resort,
    # eligible here since it does NOT require a pub_year) -- scripted below
    # to also return nothing, so the reference ends genuinely unresolved.
    reference = _ref(
        reference_type="",
        doi=None,
        embedded_pubmed_raw=None,
        title="A Trial of X",
        pub_year=None,
        authors=["Mirghafourvand X"],
        source="Australian and New Zealand Journal of Obstetrics and Gynaecology",
        volume="",
        pages="",
    )
    study = _study("Mirghafourvand 2020", "included", [reference])
    term = '"A Trial of X"[Title]'
    candidate_record = ArticleRecord(
        pmid="25688820",
        pub_year=2020,
        authors=["Jones AB"],
        title="A Trial of X",
        journal="Australian and New Zealand Journal of Obstetrics and Gynaecology",
    )
    author_journal_term = 'mirghafourvand[au] AND "Australian and New Zealand Journal of Obstetrics and Gynaecology"[ta]'
    session = ScriptedSession(
        esearch_by_term={term: ["25688820"], author_journal_term: []},
        efetch_by_pmid={"25688820": candidate_record},
    )

    row, touched_network = _resolve_reference(
        "PMC1", "cc-by", study, reference, 0, {}, set(), False,
        "a@b.com", None, 1.0, 1.0, session, {}, None,
    )

    assert row.status == "unresolved"
    assert row.resolved_pmid is None


def test_citation_matcher_eligibility_unchanged_for_gen_other_correspondence():
    # citation_matcher stays gated on _is_journal_article -- ECitMatch is
    # genuinely venue-based, unlike title_year/title_words.
    for reference_type in ("GEN", "OTHER", "CORRESPONDENCE"):
        ref = _ref(reference_type=reference_type, title="A Trial of X", pub_year=2020, authors=["Smith JA"])
        assert rtp._citation_matcher_cache_key(ref) is None, reference_type


def test_reference_with_no_doi_and_ineligible_type_ends_unresolved_never_touches_network():
    # authors=[] (on top of the ineligible type/doi/embedded) is required
    # here since P1: title_words is eligible on title+pub_year+authors alone
    # and deliberately does NOT gate on reference_type -- with authors
    # present this reference would now be eligible for that one method, and
    # BoomSession would (correctly) raise. Blanking authors keeps every
    # title-based method genuinely ineligible, preserving this test's
    # "nothing eligible -> zero network calls" intent. volume/pages are ALSO
    # blanked (issue #17 chunk A): bibliographic_search is eligible on
    # source+volume+first_page alone, independent of authors/reference_type
    # -- the _ref() defaults carry both, so leaving them in place would make
    # this reference newly eligible for that one method too.
    reference = _ref(
        reference_type="", doi=None, embedded_pubmed_raw=None, authors=[], volume="", pages=""
    )
    study = _study("Nobody 2020", "included", [reference])
    row, touched_network = _resolve_reference(
        "PMC1", "cc-by", study, reference, 0, {}, set(), False,
        "a@b.com", None, 1.0, 1.0, BoomSession(), {}, None,
    )
    assert row.status == "unresolved"
    assert row.resolved_pmid is None
    assert row.candidates == []  # nothing was even eligible to attempt
    assert touched_network is False
    # title + pub_year both present (only authors blanked) -- NOT
    # insufficient_metadata (that rule needs BOTH pub_year and authors
    # missing). Not a registry/non-journal-type/preprint either -> honest
    # no_match_found, even though zero methods were ever attempted for it.
    assert row.unresolved_reason == "no_match_found"


# ---------------------------------------------------------------------------
# Cache hit within one run (same DOI, two references)
# ---------------------------------------------------------------------------


def test_cache_hit_within_one_run_shares_a_single_network_round_trip(tmp_path, monkeypatch):
    ref1 = _ref(doi="10.5/shared", embedded_pubmed_raw=None)
    ref2 = _ref(doi="10.5/shared", embedded_pubmed_raw=None)
    evidence = _evidence(
        "PMC1",
        [_study("Study A", "included", [ref1]), _study("Study B", "included", [ref2])],
    )
    _write_evidence(tmp_path, evidence)
    session = ScriptedSession(
        esearch_by_term={'"10.5/shared"[AID]': ["900"]},
        efetch_by_pmid={"900": ArticleRecord(pmid="900", doi="10.5/shared", pub_year=2020, title="X")},
    )

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = resolve_tier_pmids(_settings(), "cc-by", session=session)

    assert stats["references"] == 2
    assert stats["cache_hits"] == 1
    assert stats["new_resolutions"] == 1
    assert stats["resolved_doi"] == 2
    # esearch: 1 count-call + 1 page-call; efetch: 1 call. Exactly 3 total --
    # proves the second reference never re-touched the network.
    assert session.calls == 3


# ---------------------------------------------------------------------------
# Cross-run cache hit
# ---------------------------------------------------------------------------


def test_cross_run_cache_hit_zero_network_calls(tmp_path, monkeypatch):
    reference = _ref(doi="10.7/prior", embedded_pubmed_raw=None)
    evidence = _evidence("PMC2", [_study("Study C", "included", [reference])])
    _write_evidence(tmp_path, evidence)

    cache_key = rtp._doi_cache_key(reference)
    prior_row = ReferenceResolution(
        pmcid="PMC-OLD",
        tier="cc-by",
        study_id="Old Study",
        kind="included",
        reference_index=0,
        cache_key=cache_key,
        status="resolved",
        resolved_pmid="42",
        method="doi",
        candidates=[Task2PmidCandidate(method="doi", candidate_pmid="42", verified=True)],
    )
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [prior_row])
    # Record cache pre-seeded too -- proves a fully warm cross-run cache
    # (resolution cache AND record cache both warm) touches the network zero
    # times, not just the resolution step in isolation. Without this, the
    # prewarm step in resolve_tier_pmids would itself EFetch pmid "42" (it
    # was seen as a candidate above) and BoomSession would raise.
    write_jsonl(
        tmp_path / "efetch_record_cache.jsonl",
        [ArticleRecord(pmid="42", doi="10.7/prior", pub_year=2020, title="X")],
    )

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = resolve_tier_pmids(_settings(), "cc-by", session=BoomSession())

    assert stats["cache_hits"] == 1
    assert stats["new_resolutions"] == 0
    assert stats["record_cache_prewarmed"] == 0
    rows = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    new_row = [r for r in rows if r.pmcid == "PMC2"][0]
    assert new_row.resolved_pmid == "42"
    assert new_row.status == "resolved"


# ---------------------------------------------------------------------------
# Cache hit re-verification (defect B): a cache hit must trust the cached
# row's candidate PMIDs (a pure function of the cache key) but NEVER its
# `verified` flags (a function of the specific reference that produced the
# cached row) -- see module docstring.
# ---------------------------------------------------------------------------


def test_cache_hit_reverifies_against_current_reference_not_stale_verified_flag():
    # Regression test for the real TRAAP-2 corpus case: a citation_matcher
    # cache_key is source|year|volume|first_page|surname -- deliberately
    # title-free -- so two references can share one exactly while having
    # different titles. `other_reference` stands in for whatever reference
    # a PRIOR run resolved this cache_key against (title did not match
    # candidate pmid "500"); `matching_reference` shares the same
    # fingerprint but its title DOES match pmid "500". The second must get
    # its OWN verdict, not inherit the first's verified=False.
    other_reference = _ref(title="An Unrelated Study of Y")
    matching_reference = _ref(title="A Trial of X")  # candidate's real title
    cache_key = rtp._citation_matcher_cache_key(other_reference)
    assert cache_key == rtp._citation_matcher_cache_key(matching_reference)  # same fingerprint, different title

    stale_row = ReferenceResolution(
        pmcid="PMC-OLD", tier="cc-by", study_id="Other 2020", kind="included", reference_index=0,
        cache_key=cache_key, status="unresolved", resolved_pmid=None, method="",
        candidates=[
            Task2PmidCandidate(
                method="citation_matcher", candidate_pmid="500", verified=False,
                reject_reason="EFetch record did not match reference (DOI/year/author/title)",
            ),
        ],
    )
    cache_index = {cache_key: stale_row}
    record_cache = {
        "500": ArticleRecord(pmid="500", pub_year=2020, authors=["Smith JA"], title="A Trial of X"),
    }
    study = _study("TRAAP-2 2021", "included", [matching_reference])

    # BoomSession: pmid "500" is already in record_cache, so re-verification
    # must cost zero network calls -- proves this is a pure record-cache
    # re-check, not a fresh ESearch/ECitMatch.
    row, touched_network = _resolve_reference(
        "PMC12043208", "cc-by", study, matching_reference, 4, cache_index, set(), False,
        "a@b.com", None, 1.0, 1.0, BoomSession(), record_cache, None,
    )

    assert touched_network is False
    assert row.status == "resolved"
    assert row.method == "citation_matcher"
    assert row.resolved_pmid == "500"
    candidate = next(c for c in row.candidates if c.method == "citation_matcher")
    assert candidate.verified is True  # must NOT inherit the stale row's verified=False


def test_cache_hit_with_all_cached_candidates_empty_falls_through_as_no_pubmed_hits():
    # A cached candidate list whose PMIDs are all empty (the method searched
    # and found nothing) must still produce the "no PubMed hits"
    # fall-through, not an error. volume/pages blanked (issue #17 chunk A)
    # so bibliographic_search -- eligible on source+volume+first_page alone
    # -- doesn't become a second, unscripted live attempt after the doi
    # cache hit falls through; BoomSession would (correctly) raise on it.
    reference = _ref(
        reference_type="", doi="10.5/empty-search", embedded_pubmed_raw=None, authors=[], volume="", pages=""
    )
    study = _study("Empty Search 2020", "included", [reference])
    cache_key = rtp._doi_cache_key(reference)
    stale_row = ReferenceResolution(
        pmcid="PMC-OLD", tier="cc-by", study_id="Old", kind="included", reference_index=0,
        cache_key=cache_key, status="unresolved", resolved_pmid=None, method="",
        candidates=[
            Task2PmidCandidate(method="doi", candidate_pmid="", verified=False, reject_reason="no PubMed hits"),
        ],
    )
    cache_index = {cache_key: stale_row}

    row, touched_network = _resolve_reference(
        "PMC1", "cc-by", study, reference, 0, cache_index, set(), False,
        "a@b.com", None, 1.0, 1.0, BoomSession(), {}, None,
    )

    assert touched_network is False
    assert row.status == "unresolved"
    assert row.resolved_pmid is None
    candidate = next(c for c in row.candidates if c.method == "doi")
    assert candidate.verified is False
    assert candidate.reject_reason == "no PubMed hits"


# ---------------------------------------------------------------------------
# --refresh-unresolved
# ---------------------------------------------------------------------------


def test_refresh_unresolved_only_requeries_unresolved_rows(tmp_path, monkeypatch):
    ref_resolved = _ref(reference_type="", doi="10.8/already-good", embedded_pubmed_raw=None)
    ref_unresolved = _ref(reference_type="", doi="10.8/needs-retry", embedded_pubmed_raw=None)
    evidence = _evidence(
        "PMC3",
        [
            _study("Study Resolved", "included", [ref_resolved]),
            _study("Study Unresolved", "included", [ref_unresolved]),
        ],
    )
    _write_evidence(tmp_path, evidence)

    resolved_key = rtp._doi_cache_key(ref_resolved)
    unresolved_key = rtp._doi_cache_key(ref_unresolved)
    prior_resolved = ReferenceResolution(
        pmcid="PMC-OLD", tier="cc-by", study_id="Old", kind="included", reference_index=0,
        cache_key=resolved_key, status="resolved", resolved_pmid="111", method="doi",
        candidates=[Task2PmidCandidate(method="doi", candidate_pmid="111", verified=True)],
    )
    prior_unresolved = ReferenceResolution(
        pmcid="PMC-OLD2", tier="cc-by", study_id="Old2", kind="included", reference_index=0,
        cache_key=unresolved_key, status="unresolved", resolved_pmid=None, method="",
        candidates=[Task2PmidCandidate(method="doi", candidate_pmid="", verified=False, reject_reason="no PubMed hits")],
    )
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [prior_resolved, prior_unresolved])
    # Pre-seed the record cache for pmid "111" (the already-resolved DOI's
    # candidate) -- otherwise resolve_tier_pmids's prewarm step would EFetch
    # it too, on top of the 3 calls the comment below accounts for.
    write_jsonl(
        tmp_path / "efetch_record_cache.jsonl",
        [ArticleRecord(pmid="111", doi="10.8/already-good", pub_year=2020, title="X")],
    )

    # Only doi "10.8/needs-retry" has a scripted response -- if the
    # "already-good" DOI is queried at all, this fake raises.
    session = ScriptedSession(
        esearch_by_term={'"10.8/needs-retry"[AID]': ["222"]},
        efetch_by_pmid={"222": ArticleRecord(pmid="222", doi="10.8/needs-retry", pub_year=2020, title="X")},
    )

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = resolve_tier_pmids(_settings(), "cc-by", session=session, refresh_unresolved=True)

    assert stats["record_cache_prewarmed"] == 0
    assert stats["new_resolutions"] == 1
    assert stats["cache_hits"] == 1
    rows = {r.study_id: r for r in read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution) if r.pmcid == "PMC3"}
    assert rows["Study Resolved"].resolved_pmid == "111"
    assert rows["Study Resolved"].status == "resolved"
    assert rows["Study Unresolved"].resolved_pmid == "222"
    assert rows["Study Unresolved"].status == "resolved"
    # esearch (2 calls) + efetch (1 call) for the retried DOI only.
    assert session.calls == 3


# ---------------------------------------------------------------------------
# --limit
# ---------------------------------------------------------------------------


def test_limit_caps_new_resolutions_cache_hits_dont_count(tmp_path, monkeypatch):
    cached_ref1 = _ref(reference_type="", doi="10.9/cached-1", embedded_pubmed_raw=None)
    new_ref1 = _ref(reference_type="", doi="10.9/new-1", embedded_pubmed_raw=None)
    cached_ref2 = _ref(reference_type="", doi="10.9/cached-2", embedded_pubmed_raw=None)
    new_ref2 = _ref(reference_type="", doi="10.9/new-2", embedded_pubmed_raw=None)
    new_ref3 = _ref(reference_type="", doi="10.9/new-3", embedded_pubmed_raw=None)  # must never be attempted
    evidence = _evidence(
        "PMC4",
        [_study("Study X", "included", [cached_ref1, new_ref1, cached_ref2, new_ref2, new_ref3])],
    )
    _write_evidence(tmp_path, evidence)

    prior_rows = [
        ReferenceResolution(
            pmcid="OLD", tier="cc-by", study_id="Old", kind="included", reference_index=0,
            cache_key=rtp._doi_cache_key(cached_ref1), status="resolved", resolved_pmid="1",
            method="doi", candidates=[Task2PmidCandidate(method="doi", candidate_pmid="1", verified=True)],
        ),
        ReferenceResolution(
            pmcid="OLD", tier="cc-by", study_id="Old", kind="included", reference_index=1,
            cache_key=rtp._doi_cache_key(cached_ref2), status="resolved", resolved_pmid="2",
            method="doi", candidates=[Task2PmidCandidate(method="doi", candidate_pmid="2", verified=True)],
        ),
    ]
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", prior_rows)
    # Pre-seed the record cache for the two cached rows' own candidate PMIDs
    # ("1"/"2") -- a cache hit now re-verifies against the record cache (see
    # module docstring), so it needs the record; the real prewarm step would
    # supply this from a warm efetch_record_cache.jsonl, which this test
    # simulates directly rather than also scripting EFetch responses for
    # them (matching test_cross_run_cache_hit_zero_network_calls's convention).
    write_jsonl(
        tmp_path / "efetch_record_cache.jsonl",
        [
            ArticleRecord(pmid="1", doi="10.9/cached-1", pub_year=2020, title="X"),
            ArticleRecord(pmid="2", doi="10.9/cached-2", pub_year=2020, title="X"),
        ],
    )

    # No scripted response for "10.9/new-3" -- proves --limit stopped the
    # run before it was ever attempted.
    session = ScriptedSession(
        esearch_by_term={
            '"10.9/new-1"[AID]': ["11"],
            '"10.9/new-2"[AID]': ["12"],
        },
        efetch_by_pmid={
            "11": ArticleRecord(pmid="11", doi="10.9/new-1", pub_year=2020, title="X"),
            "12": ArticleRecord(pmid="12", doi="10.9/new-2", pub_year=2020, title="X"),
        },
    )

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = resolve_tier_pmids(_settings(), "cc-by", session=session, limit=2)

    assert stats["new_resolutions"] == 2
    assert stats["cache_hits"] == 2
    assert stats["references"] == 4  # new_ref3 was never reached


# ---------------------------------------------------------------------------
# Ambiguous: multiple disagreeing verified candidates
# ---------------------------------------------------------------------------


def test_multiple_disagreeing_verified_candidates_yield_ambiguous():
    reference = _ref(reference_type="", doi="10.9/dup", embedded_pubmed_raw=None)
    study = _study("Dup Study", "included", [reference])
    session = ScriptedSession(
        esearch_by_term={'"10.9/dup"[AID]': ["601", "602"]},
        efetch_by_pmid={
            "601": ArticleRecord(pmid="601", doi="10.9/dup", pub_year=2020, title="A"),
            "602": ArticleRecord(pmid="602", doi="10.9/dup", pub_year=2021, title="B"),
        },
    )
    row, touched_network = _resolve_reference(
        "PMC5", "cc-by", study, reference, 0, {}, set(), False,
        "a@b.com", None, 1.0, 1.0, session, {}, None,
    )
    assert row.status == "ambiguous"
    assert row.resolved_pmid is None
    verified = [c for c in row.candidates if c.verified]
    assert {c.candidate_pmid for c in verified} == {"601", "602"}


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------


def test_end_to_end_mixed_evidence_produces_expected_rows_and_cache(tmp_path, monkeypatch):
    ref_doi = _ref(doi="10.11/e2e", embedded_pubmed_raw=None)
    ref_embedded = _ref(doi=None, embedded_pubmed_raw="333")
    # volume/pages blanked (issue #17 chunk A) on top of the pre-existing
    # ineligibility for every other method -- bibliographic_search is
    # eligible on source+volume+first_page alone, independent of
    # title/pub_year, so leaving the _ref() defaults in place would make
    # this reference newly eligible for that one method too. source/authors
    # are deliberately left at the _ref() defaults ("Journal of Tests" /
    # ["Smith JA"]) -- author_journal_search (issue #17 step 7) is eligible
    # on source+author ALONE regardless of title/volume/pages, so this
    # reference is (correctly) still eligible for it; scripted below to
    # return nothing so it stays genuinely unresolvable end to end.
    ref_unresolvable = _ref(
        reference_type="", doi=None, embedded_pubmed_raw=None, title="", pub_year=None, volume="", pages=""
    )

    evidence = _evidence(
        "PMC6",
        [
            _study("DOI Study", "included", [ref_doi]),
            _study("Embedded Study", "included", [ref_embedded]),
            _study("Unresolvable Study", "excluded", [ref_unresolvable]),
        ],
    )
    _write_evidence(tmp_path, evidence)

    session = ScriptedSession(
        esearch_by_term={
            '"10.11/e2e"[AID]': ["444"],
            'smith[au] AND "Journal of Tests"[ta]': [],
        },
        efetch_by_pmid={
            "444": ArticleRecord(pmid="444", doi="10.11/e2e", pub_year=2020, title="X"),
            "333": ArticleRecord(pmid="333", pub_year=2020, authors=["Smith JA"], title="A Trial of X"),
        },
    )

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = resolve_tier_pmids(_settings(), "cc-by", session=session)

    assert stats["references"] == 3
    assert stats["resolved_doi"] == 1
    assert stats["resolved_embedded"] == 1
    assert stats["unresolved"] == 1

    rows = {r.study_id: r for r in read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)}
    assert rows["DOI Study"].resolved_pmid == "444"
    assert rows["DOI Study"].method == "doi"
    assert rows["Embedded Study"].resolved_pmid == "333"
    assert rows["Embedded Study"].method == "embedded"
    assert rows["Unresolvable Study"].status == "unresolved"
    assert rows["Unresolvable Study"].resolved_pmid is None
    assert rows["Unresolvable Study"].kind == "excluded"

    # _verify_pmids persisted the two EFetch-fetched records (pmids 444/333)
    # to the record cache as a side effect -- proves the on-demand path (not
    # just _prewarm_record_cache) writes through to disk.
    persisted_pmids = {r.pmid for r in read_jsonl(tmp_path / "efetch_record_cache.jsonl", ArticleRecord)}
    assert persisted_pmids == {"444", "333"}


# ---------------------------------------------------------------------------
# compact_resolution_rows (2026-08-27 incident): enforces
# pmid_resolution_cache.jsonl's one-row-per-reference invariant.
# ---------------------------------------------------------------------------


def _resolution_row(
    pmcid: str = "PMC1",
    study_id: str = "Study A",
    kind: str = "included",
    reference_index: int = 0,
    cache_key: str = "v1:doi:x",
    status: str = "unresolved",
    resolved_pmid=None,
) -> ReferenceResolution:
    return ReferenceResolution(
        pmcid=pmcid, tier="cc-by", study_id=study_id, kind=kind, reference_index=reference_index,
        cache_key=cache_key, status=status, resolved_pmid=resolved_pmid,
    )


def test_compact_resolution_rows_empty_list_returns_empty_list():
    assert rtp.compact_resolution_rows([]) == []


def test_compact_resolution_rows_last_row_wins_for_repeated_identity():
    stale = _resolution_row(status="unresolved", cache_key="v1:test:stale")
    current = _resolution_row(status="resolved", resolved_pmid="123", cache_key="v1:test:current")

    compacted = rtp.compact_resolution_rows([stale, current])

    assert len(compacted) == 1
    assert compacted[0].status == "resolved"
    assert compacted[0].resolved_pmid == "123"
    assert compacted[0].cache_key == "v1:test:current"


def test_compact_resolution_rows_preserves_first_seen_order_of_identities():
    first = _resolution_row(study_id="Study A")
    second = _resolution_row(study_id="Study B")
    # Repeat "Study A" AFTER "Study B" is first seen -- if compaction moved
    # updated identities to the end (like a plain re-append would), "Study A"
    # would come out after "Study B"; first-seen order requires it stay first.
    first_updated = _resolution_row(study_id="Study A", status="resolved", resolved_pmid="1")

    compacted = rtp.compact_resolution_rows([first, second, first_updated])

    assert [r.study_id for r in compacted] == ["Study A", "Study B"]
    assert compacted[0].status == "resolved"  # last-wins value for Study A


def test_compact_resolution_rows_does_not_merge_identities_differing_only_in_kind():
    included = _resolution_row(study_id="Same Study", kind="included")
    excluded = _resolution_row(study_id="Same Study", kind="excluded")

    compacted = rtp.compact_resolution_rows([included, excluded])

    assert len(compacted) == 2
    assert {r.kind for r in compacted} == {"included", "excluded"}


def test_compact_resolution_rows_does_not_merge_identities_differing_only_in_reference_index():
    ref0 = _resolution_row(study_id="Same Study", reference_index=0)
    ref1 = _resolution_row(study_id="Same Study", reference_index=1)

    compacted = rtp.compact_resolution_rows([ref0, ref1])

    assert len(compacted) == 2
    assert {r.reference_index for r in compacted} == {0, 1}


def test_compact_resolution_rows_does_not_merge_distinct_references_sharing_a_cache_key():
    # Two DIFFERENT references (different study_id) can legitimately share a
    # cache_key (e.g. same DOI cited twice) -- compaction must key on the
    # reference identity, never on cache_key, or these would wrongly merge
    # into one row.
    row_a = _resolution_row(study_id="Study A", cache_key="v1:doi:shared")
    row_b = _resolution_row(study_id="Study B", cache_key="v1:doi:shared")

    compacted = rtp.compact_resolution_rows([row_a, row_b])

    assert len(compacted) == 2
    assert {r.study_id for r in compacted} == {"Study A", "Study B"}


# ---------------------------------------------------------------------------
# resolve_tier_pmids end-of-run compaction (2026-08-27 incident): normal
# mode append_jsonl's a row per reference every run, even on a pure cache
# hit -- proving this self-heals is the exact incident scenario.
# ---------------------------------------------------------------------------


def test_resolve_tier_pmids_second_run_over_same_evidence_does_not_double_the_cache_file(tmp_path, monkeypatch):
    reference = _ref(doi="10.13/repeat-run", embedded_pubmed_raw=None)
    study = _study("Repeat Study", "included", [reference])
    _write_evidence(tmp_path, _evidence("PMC10", [study]))

    session = ScriptedSession(
        esearch_by_term={'"10.13/repeat-run"[AID]': ["700"]},
        efetch_by_pmid={"700": ArticleRecord(pmid="700", doi="10.13/repeat-run", pub_year=2020, title="X")},
    )
    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))

    stats1 = resolve_tier_pmids(_settings(), "cc-by", session=session)
    assert stats1["new_resolutions"] == 1
    rows_after_first = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert len(rows_after_first) == 1

    # Second run over the SAME evidence: every reference is a cache hit
    # (no new network call needed beyond the record-cache prewarm, which is
    # itself already warm), yet the pre-fix code still append_jsonl'd a row
    # -- doubling the file. BoomSession-style strictness isn't needed here;
    # ScriptedSession already asserts against its script, so an unexpected
    # ESearch/ECitMatch call would fail loudly.
    stats2 = resolve_tier_pmids(_settings(), "cc-by", session=session)
    assert stats2["cache_hits"] == 1
    assert stats2["new_resolutions"] == 0
    assert stats2["resolved_doi"] == 1

    rows_after_second = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert len(rows_after_second) == 1
    assert rows_after_second[0].resolved_pmid == "700"
    assert rows_after_second[0].method == "doi"


def test_resolve_tier_pmids_normal_mode_heals_a_pre_duplicated_cache_file(tmp_path, monkeypatch):
    reference = _ref(doi="10.14/heal", embedded_pubmed_raw=None)
    study = _study("Heal Study", "included", [reference])
    _write_evidence(tmp_path, _evidence("PMC11", [study]))

    stale_row = ReferenceResolution(
        pmcid="PMC11", tier="cc-by", study_id="Heal Study", kind="included", reference_index=0,
        cache_key="v1:doi:10.14/heal", status="resolved", resolved_pmid="800", method="doi",
        candidates=[Task2PmidCandidate(method="doi", candidate_pmid="800", verified=True)],
    )
    current_row = stale_row.model_copy()
    # Seed the file with the SAME identity written twice -- stale first,
    # current (identical here, since this is a pure cache-hit scenario)
    # last -- exactly what a doubled file from a prior buggy run looks like.
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [stale_row, current_row])
    write_jsonl(
        tmp_path / "efetch_record_cache.jsonl",
        [ArticleRecord(pmid="800", doi="10.14/heal", pub_year=2020, title="X")],
    )

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    resolve_tier_pmids(_settings(), "cc-by", session=BoomSession())

    rows = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert len(rows) == 1
    assert rows[0].resolved_pmid == "800"


# ---------------------------------------------------------------------------
# EFetch record cache (P0.5) -- _prewarm_record_cache
# ---------------------------------------------------------------------------


class _CountingEfetchSession:
    """Records each EFETCH_URL call's id list (batch sizes/count) and, right
    before answering, snapshots how many rows ``record_cache_path`` already
    has on disk -- used to prove batches are persisted incrementally rather
    than accumulated in memory and written once at the end. ``records_by_pmid``
    maps a pmid to the ArticleRecord EFetch should return for it (a pmid with
    no entry yields no record, i.e. "not found"), same convention as
    ``ScriptedSession`` above."""

    def __init__(self, records_by_pmid: dict, record_cache_path):
        self.headers: dict = {}
        self.records_by_pmid = records_by_pmid
        self.record_cache_path = record_cache_path
        self.efetch_calls: list[list[str]] = []
        self.disk_rows_before_each_call: list[int] = []

    def get(self, url, params=None, timeout=None):
        params = params or {}
        assert url == EFETCH_URL, f"unexpected URL {url}"
        self.disk_rows_before_each_call.append(len(read_jsonl(self.record_cache_path, ArticleRecord)))
        ids = params["id"].split(",")
        self.efetch_calls.append(ids)
        records = [self.records_by_pmid[i] for i in ids if i in self.records_by_pmid]
        xml = "<PubmedArticleSet>" + "".join(_record_xml(r) for r in records) + "</PubmedArticleSet>"
        return _TextResp(xml)


def _resolution_rows_for_pmids(pmids: list[str]) -> list[ReferenceResolution]:
    return [
        ReferenceResolution(
            pmcid="PMC1",
            tier="cc-by",
            study_id=f"Study {i}",
            kind="included",
            reference_index=0,
            cache_key=f"v1:doi:{i}",
            status="resolved",
            resolved_pmid=pmid,
            method="doi",
            candidates=[Task2PmidCandidate(method="doi", candidate_pmid=pmid, verified=True)],
        )
        for i, pmid in enumerate(pmids)
    ]


def test_prewarm_record_cache_batches_at_200_and_persists_after_each_batch(tmp_path):
    pmids = [str(1000 + i) for i in range(250)]  # > EFETCH_BATCH_SIZE (200) -- forces 2 batches
    records_by_pmid = {pmid: ArticleRecord(pmid=pmid, pub_year=2020, title=f"Title {pmid}") for pmid in pmids}
    resolution_rows = _resolution_rows_for_pmids(pmids)
    record_cache_path = tmp_path / "efetch_record_cache.jsonl"
    session = _CountingEfetchSession(records_by_pmid, record_cache_path)
    record_cache: dict = {}

    fetched = rtp._prewarm_record_cache(
        resolution_rows, record_cache, record_cache_path, "a@b.com", None, 1.0, session
    )

    assert fetched == 250
    # Two EFetch calls, neither exceeding the documented batch-size cap.
    assert [len(c) for c in session.efetch_calls] == [200, 50]
    # The second batch's EFetch call happened only after the first batch's
    # 200 records were already flushed to disk -- proves "persist after each
    # batch", not "accumulate in memory and write once at the end"
    # (CLAUDE.md's incremental-persistence rule).
    assert session.disk_rows_before_each_call == [0, 200]
    assert len(record_cache) == 250
    assert len(read_jsonl(record_cache_path, ArticleRecord)) == 250


def test_prewarm_record_cache_second_run_with_warm_cache_makes_zero_efetch_calls(tmp_path):
    pmids = [str(3000 + i) for i in range(5)]
    records_by_pmid = {pmid: ArticleRecord(pmid=pmid, pub_year=2020, title=f"Title {pmid}") for pmid in pmids}
    resolution_rows = _resolution_rows_for_pmids(pmids)
    record_cache_path = tmp_path / "efetch_record_cache.jsonl"

    first_session = _CountingEfetchSession(records_by_pmid, record_cache_path)
    record_cache: dict = {}
    fetched_first = rtp._prewarm_record_cache(
        resolution_rows, record_cache, record_cache_path, "a@b.com", None, 1.0, first_session
    )
    assert fetched_first == 5
    assert len(first_session.efetch_calls) == 1

    # Simulate a fresh process: reload the record cache from what the first
    # "run" persisted, then prewarm again with a session that raises on any
    # network call -- zero EFetch calls proves the warm cache is honored.
    reloaded_record_cache = {r.pmid: r for r in read_jsonl(record_cache_path, ArticleRecord)}
    fetched_second = rtp._prewarm_record_cache(
        resolution_rows, reloaded_record_cache, record_cache_path, "a@b.com", None, 1.0, BoomSession()
    )
    assert fetched_second == 0


def test_prewarm_record_cache_not_found_pmid_is_not_cached_as_a_negative_entry(tmp_path):
    resolution_rows = _resolution_rows_for_pmids(["999999"])
    record_cache_path = tmp_path / "efetch_record_cache.jsonl"
    # Empty records_by_pmid -- EFetch legitimately returns nothing for this pmid.
    session = _CountingEfetchSession(records_by_pmid={}, record_cache_path=record_cache_path)
    record_cache: dict = {}

    fetched = rtp._prewarm_record_cache(
        resolution_rows, record_cache, record_cache_path, "a@b.com", None, 1.0, session
    )

    assert fetched == 0
    assert "999999" not in record_cache
    assert read_jsonl(record_cache_path, ArticleRecord) == []
    # A second prewarm call re-attempts the same pmid rather than treating
    # the prior miss as a permanent "not found" -- CLAUDE.md: a transient
    # miss persisted as "not found" would become a permanent wrong answer.
    fetched_again = rtp._prewarm_record_cache(
        resolution_rows, record_cache, record_cache_path, "a@b.com", None, 1.0, session
    )
    assert fetched_again == 0
    assert len(session.efetch_calls) == 2


# ---------------------------------------------------------------------------
# refresh_tier_record_cache / `refresh-record-cache` (issue #17's
# definition-of-done audit, part 2): re-fetches EVERY pmid already in
# efetch_record_cache.jsonl, not just missing ones -- the general fix for
# the cache-staleness trap.
# ---------------------------------------------------------------------------


class _RefreshEfetchSession:
    """EFETCH-only fake for refresh_tier_record_cache tests.

    ``records_by_pmid`` maps a pmid to the ``ArticleRecord`` EFetch should
    return for it -- a pmid with no entry is silently OMITTED from the
    response, simulating a withdrawn PMID (or an incomplete batch).

    ``fail_from_batch`` (1-indexed, by DISTINCT id-list seen -- not by raw
    call count, since a retried call repeats the same id-list) makes every
    call belonging to that batch or later raise
    ``requests.ConnectionError`` (a ``requests.RequestException``, so
    ``pubmed_client._get_with_retry`` retries it the documented number of
    times before giving up) -- simulating a persistent transient outage
    that outlasts every transport-level retry, not a one-off blip.

    ``zero_records_from_batch`` (same 1-indexed-by-distinct-chunk
    convention) instead answers HTTP 200 with an XML body that parses to
    ZERO records for that batch -- simulating the "200 with an unusable
    body" failure (an unparseable/error response, see
    ``pubmed_client.parse_pubmed_xml``'s ``ET.ParseError`` handling), NOT a
    genuine "every PMID in this batch was withdrawn" shortfall.
    """

    def __init__(
        self,
        records_by_pmid: dict,
        fail_from_batch: int | None = None,
        zero_records_from_batch: int | None = None,
    ):
        self.headers: dict = {}
        self.records_by_pmid = records_by_pmid
        self.fail_from_batch = fail_from_batch
        self.zero_records_from_batch = zero_records_from_batch
        self.efetch_calls: list[list[str]] = []
        self._seen_chunks: list[tuple] = []

    def get(self, url, params=None, timeout=None):
        params = params or {}
        assert url == EFETCH_URL, f"unexpected URL {url}"
        ids = tuple(params["id"].split(","))
        self.efetch_calls.append(list(ids))
        if ids not in self._seen_chunks:
            self._seen_chunks.append(ids)
        batch_index = self._seen_chunks.index(ids) + 1
        if self.fail_from_batch is not None and batch_index >= self.fail_from_batch:
            raise requests.ConnectionError("simulated persistent transient network failure")
        if self.zero_records_from_batch is not None and batch_index >= self.zero_records_from_batch:
            return _TextResp("<PubmedArticleSet></PubmedArticleSet>")
        records = [self.records_by_pmid[i] for i in ids if i in self.records_by_pmid]
        xml = "<PubmedArticleSet>" + "".join(_record_xml(r) for r in records) + "</PubmedArticleSet>"
        return _TextResp(xml)


def test_refresh_tier_record_cache_full_refresh_populates_new_fields(tmp_path, monkeypatch):
    old_records = [
        ArticleRecord(pmid="1", pub_year=2020, title="Old Title 1", authors=["Smith JA"]),
        ArticleRecord(pmid="2", pub_year=2021, title="Old Title 2", authors=["Jones AB"]),
    ]
    record_cache_path = tmp_path / "efetch_record_cache.jsonl"
    write_jsonl(record_cache_path, old_records)

    refreshed = {
        "1": ArticleRecord(
            pmid="1", pub_year=2020, title="Old Title 1", authors=["Smith JA"],
            journal="J", volume="10", first_page="100",
        ),
        "2": ArticleRecord(
            pmid="2", pub_year=2021, title="Old Title 2", authors=["Jones AB"],
            journal="J", volume="20", first_page="200",
        ),
    }
    session = _RefreshEfetchSession(refreshed)
    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))

    stats = rtp.refresh_tier_record_cache(_settings(), "cc-by", session=session)

    assert stats == {
        "rows_read": 2,
        "unique_pmids": 2,
        "records_refetched": 2,
        "records_carried_forward": 0,
    }
    rows = {r.pmid: r for r in read_jsonl(record_cache_path, ArticleRecord)}
    assert rows["1"].volume == "10"
    assert rows["1"].first_page == "100"
    assert rows["2"].volume == "20"
    assert rows["2"].first_page == "200"
    # Sidecar cleaned up once the refresh completes.
    assert not (tmp_path / "efetch_record_cache.refresh.jsonl").exists()


def test_refresh_tier_record_cache_resumes_from_sidecar_without_refetching(tmp_path, monkeypatch):
    old_records = [
        ArticleRecord(pmid="1", pub_year=2020, title="T1"),
        ArticleRecord(pmid="2", pub_year=2021, title="T2"),
    ]
    record_cache_path = tmp_path / "efetch_record_cache.jsonl"
    write_jsonl(record_cache_path, old_records)

    # Simulate an interrupted prior run: pmid "1" already refreshed and
    # sitting in the sidecar from that run.
    sidecar_path = tmp_path / "efetch_record_cache.refresh.jsonl"
    refreshed_1 = ArticleRecord(pmid="1", pub_year=2020, title="T1", volume="10", first_page="100")
    write_jsonl(sidecar_path, [refreshed_1])

    # This fake only knows how to answer for pmid "2" -- proven below by
    # asserting the resumed run's own call log never mentions pmid "1".
    refreshed_2 = ArticleRecord(pmid="2", pub_year=2021, title="T2", volume="20", first_page="200")
    session = _RefreshEfetchSession({"2": refreshed_2})
    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))

    stats = rtp.refresh_tier_record_cache(_settings(), "cc-by", session=session)

    assert stats["records_refetched"] == 1  # only pmid "2" -- "1" resumed from the sidecar
    assert stats["records_carried_forward"] == 0
    assert session.efetch_calls == [["2"]]
    rows = {r.pmid: r for r in read_jsonl(record_cache_path, ArticleRecord)}
    assert rows["1"].volume == "10"  # carried over from the sidecar, never re-fetched
    assert rows["2"].volume == "20"
    assert not sidecar_path.exists()


def test_refresh_tier_record_cache_failing_batch_aborts_without_touching_real_cache(tmp_path, monkeypatch):
    pmids = [str(1000 + i) for i in range(250)]  # > EFETCH_BATCH_SIZE (200) -- forces 2 batches
    old_records = [ArticleRecord(pmid=pmid, pub_year=2020, title=f"Old {pmid}") for pmid in pmids]
    record_cache_path = tmp_path / "efetch_record_cache.jsonl"
    write_jsonl(record_cache_path, old_records)

    refreshed = {
        pmid: ArticleRecord(pmid=pmid, pub_year=2020, title=f"Old {pmid}", volume="10", first_page="100")
        for pmid in pmids
    }
    # The second distinct batch (the trailing 50 pmids) always fails --
    # simulates a persistent outage that outlasts every transport-level
    # retry, not a one-off blip that a retry would absorb.
    session = _RefreshEfetchSession(refreshed, fail_from_batch=2)
    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))

    with pytest.raises(rtp.RecordCacheRefreshError):
        rtp.refresh_tier_record_cache(_settings(), "cc-by", session=session)

    # The real cache is completely untouched -- still the 250 OLD rows, none
    # of them refreshed (never overwritten with a partial/negative result).
    rows_after = read_jsonl(record_cache_path, ArticleRecord)
    assert len(rows_after) == 250
    assert all(r.volume == "" for r in rows_after)

    # The sidecar carries exactly the first (successful) batch's 200
    # records, left intact so a re-run resumes from here rather than
    # re-fetching them.
    sidecar_path = tmp_path / "efetch_record_cache.refresh.jsonl"
    sidecar_rows = {r.pmid: r for r in read_jsonl(sidecar_path, ArticleRecord)}
    assert len(sidecar_rows) == 200
    assert all(r.volume == "10" for r in sidecar_rows.values())


def test_refresh_tier_record_cache_zero_records_batch_aborts_without_touching_real_cache(tmp_path, monkeypatch):
    # Distinct from the partial-shortfall case (a few withdrawn PMIDs among
    # 200, tested below): a batch that returns HTTP 200 but ZERO records
    # for a non-empty chunk is the "200 with an unusable body" failure
    # class (e.g. an unparseable response silently parsing to []) -- NOT
    # "every one of these PMIDs happened to be withdrawn". Carrying all of
    # them forward would mark a transient miss as durably "done" in the
    # sidecar, so this must abort instead, exactly like a transport
    # failure (CLAUDE.md rule 5: never persist a transient failure as a
    # negative/complete result).
    pmids = [str(1000 + i) for i in range(250)]  # > EFETCH_BATCH_SIZE (200) -- forces 2 batches
    old_records = [ArticleRecord(pmid=pmid, pub_year=2020, title=f"Old {pmid}") for pmid in pmids]
    record_cache_path = tmp_path / "efetch_record_cache.jsonl"
    write_jsonl(record_cache_path, old_records)

    refreshed = {
        pmid: ArticleRecord(pmid=pmid, pub_year=2020, title=f"Old {pmid}", volume="10", first_page="100")
        for pmid in pmids
    }
    # The second distinct batch (the trailing 50 pmids) always comes back
    # with an empty (but HTTP-200) body.
    session = _RefreshEfetchSession(refreshed, zero_records_from_batch=2)
    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))

    with pytest.raises(rtp.RecordCacheRefreshError):
        rtp.refresh_tier_record_cache(_settings(), "cc-by", session=session)

    # The real cache is completely untouched.
    rows_after = read_jsonl(record_cache_path, ArticleRecord)
    assert len(rows_after) == 250
    assert all(r.volume == "" for r in rows_after)

    # The sidecar carries only the first (successful) batch's 200 records --
    # the second batch's 50 PMIDs are NOT in it (not marked "done"), so a
    # resumed run will retry them rather than treating the zero-record
    # response as a real, permanent answer.
    sidecar_path = tmp_path / "efetch_record_cache.refresh.jsonl"
    sidecar_rows = {r.pmid: r for r in read_jsonl(sidecar_path, ArticleRecord)}
    assert len(sidecar_rows) == 200
    assert set(sidecar_rows) == set(pmids[:200])


def test_refresh_tier_record_cache_missing_pmid_in_response_carries_old_row_forward(tmp_path, monkeypatch):
    old_1 = ArticleRecord(pmid="1", pub_year=2020, title="Old 1", authors=["Smith JA"])
    old_2 = ArticleRecord(pmid="2", pub_year=2021, title="Old 2", authors=["Jones AB"])
    record_cache_path = tmp_path / "efetch_record_cache.jsonl"
    write_jsonl(record_cache_path, [old_1, old_2])

    # pmid "2" is withdrawn/missing from the (successful) EFetch response.
    refreshed_1 = ArticleRecord(
        pmid="1", pub_year=2020, title="Old 1", authors=["Smith JA"], volume="10", first_page="100"
    )
    session = _RefreshEfetchSession({"1": refreshed_1})
    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))

    stats = rtp.refresh_tier_record_cache(_settings(), "cc-by", session=session)

    assert stats["records_refetched"] == 1
    assert stats["records_carried_forward"] == 1
    rows = {r.pmid: r for r in read_jsonl(record_cache_path, ArticleRecord)}
    assert rows["1"].volume == "10"
    assert rows["2"] == old_2  # unchanged -- carried forward, never dropped


# ---------------------------------------------------------------------------
# classify_unresolved (P2a) -- pure/offline; structural facts about the
# reference only, never derived from a search result (CLAUDE.md).
# ---------------------------------------------------------------------------


def test_classify_unresolved_no_title_is_insufficient_metadata():
    ref = _ref(title="", pub_year=2020, authors=["Smith JA"])
    assert classify_unresolved(ref, "Smith 2020") == "insufficient_metadata"


def test_classify_unresolved_no_year_and_no_authors_is_insufficient_metadata():
    ref = _ref(title="A Trial of X", pub_year=None, authors=[])
    assert classify_unresolved(ref, "Smith 2020") == "insufficient_metadata"


def test_classify_unresolved_year_present_without_authors_is_not_insufficient_metadata():
    # Only "no pub_year AND no authors" (both missing) counts -- either alone
    # present is enough metadata to have queried something.
    ref = _ref(title="A Trial of X", pub_year=2020, authors=[])
    assert classify_unresolved(ref, "Smith 2020") != "insufficient_metadata"


def test_classify_unresolved_insufficient_metadata_takes_precedence_over_registry():
    # A registry-accession study_id with no title/year/authors is still "we
    # had nothing to query", not a confirmed version determination -- rule
    # (1) must be checked before the structural version-label rules.
    ref = _ref(title="", pub_year=None, authors=[])
    assert classify_unresolved(ref, "NCT01234567") == "insufficient_metadata"


def test_classify_unresolved_trial_registry_via_source_host():
    ref = _ref(source="ClinicalTrials.gov", title="A Trial of X", pub_year=2020, authors=["Smith JA"])
    assert classify_unresolved(ref, "Smith 2020") == "registry_record"


def test_classify_unresolved_trial_registry_via_study_id_accession():
    ref = _ref(source="Journal of Tests", title="A Trial of X", pub_year=2020, authors=["Smith JA"])
    assert classify_unresolved(ref, "NCT01234567") == "registry_record"


def test_classify_unresolved_trial_registry_via_isrctn_accession():
    ref = _ref(title="A Trial of X", pub_year=2020, authors=["Smith JA"])
    assert classify_unresolved(ref, "ISRCTN12345678") == "registry_record"


def test_classify_unresolved_reference_type_conference_proc():
    ref = _ref(reference_type="CONFERENCE_PROC", title="A Trial of X", pub_year=2020, authors=["Smith JA"])
    assert classify_unresolved(ref, "Smith 2020") == "non_journal_version"


def test_classify_unresolved_reference_type_personal_communication():
    ref = _ref(reference_type="PCOMM", title="A Trial of X", pub_year=2020, authors=["Smith JA"])
    assert classify_unresolved(ref, "Smith 2020") == "non_journal_version"


def test_classify_unresolved_reference_type_book_section():
    ref = _ref(reference_type="BOOK_SECTION", title="A Trial of X", pub_year=2020, authors=["Smith JA"])
    assert classify_unresolved(ref, "Smith 2020") == "non_journal_version"


def test_classify_unresolved_preprint_via_medrxiv_doi():
    ref = _ref(doi="10.1101/2019.03.17.654321", title="A Trial of X", pub_year=2020, authors=["Smith JA"])
    assert classify_unresolved(ref, "Smith 2020") == "preprint_version"


def test_classify_unresolved_preprint_via_doi_org_prefixed_url():
    # normalize_doi strips the https://doi.org/ prefix before the 10.1101
    # check -- a preprint DOI stored as a full URL must still be recognized.
    ref = _ref(doi="https://doi.org/10.1101/2019.03.17.654321", title="A Trial of X", pub_year=2020, authors=["Smith JA"])
    assert classify_unresolved(ref, "Smith 2020") == "preprint_version"


def test_classify_unresolved_preprint_via_biorxiv_source():
    ref = _ref(source="bioRxiv", doi=None, title="A Trial of X", pub_year=2020, authors=["Smith JA"])
    assert classify_unresolved(ref, "Smith 2020") == "preprint_version"


def test_classify_unresolved_real_journals_typed_gen_or_other_are_no_match_found():
    # Regression guard: reference_type NOT being a journal type is not, on
    # its own, grounds for non_journal_version. These three (real corpus
    # rows, types GEN/OTHER) are all PubMed-indexed journals -- the searches
    # were bad, not the coverage. This is the single most important behavior
    # in this classifier: getting it wrong would have mislabeled real,
    # PubMed-indexed references as permanently absent from PubMed.
    cases = [
        ("GEN", "Journal of Maternal-Fetal & Neonatal Medicine"),
        ("GEN", "Journal of the American Geriatrics Society"),
        ("OTHER", "International Journal of Infectious Diseases"),
    ]
    for reference_type, source in cases:
        ref = _ref(
            reference_type=reference_type,
            source=source,
            title="A Randomized Trial of Something Real",
            pub_year=2019,
            authors=["Smith JA"],
        )
        assert classify_unresolved(ref, "Smith 2019") == "no_match_found", source


def test_classify_unresolved_plain_journal_article_is_no_match_found():
    ref = _ref()  # default fixture: JOURNAL_ARTICLE, title/year/authors all present
    assert classify_unresolved(ref, "Smith 2020") == "no_match_found"


def test_classify_unresolved_never_returns_legacy_not_in_pubmed():
    # Guard against the legacy label creeping back in as a live return value
    # (issue #17 item 6): the three structural cases now return
    # registry_record / non_journal_version / preprint_version, never the
    # old merged "not_in_pubmed" string. "not_in_pubmed" stays valid ONLY as
    # an already-on-disk legacy value the schema still accepts (see the
    # round-trip test in the schema back-compat block below) -- this
    # function itself must never produce it.
    cases = [
        _ref(source="ClinicalTrials.gov", title="A Trial of X", pub_year=2020, authors=["Smith JA"]),
        _ref(reference_type="CONFERENCE_PROC", title="A Trial of X", pub_year=2020, authors=["Smith JA"]),
        _ref(doi="10.1101/2019.03.17.654321", title="A Trial of X", pub_year=2020, authors=["Smith JA"]),
    ]
    for ref in cases:
        assert classify_unresolved(ref, "Smith 2020") != "not_in_pubmed"


# ---------------------------------------------------------------------------
# _resolve_reference wiring: the final unresolved row carries the classified
# unresolved_reason; a resolved/ambiguous row never does.
# ---------------------------------------------------------------------------


def test_resolve_reference_unresolved_row_carries_classified_reason():
    # title/pub_year/authors are all present (the _ref() defaults), so this
    # reference IS eligible for bibliographic_search, title_year, title_words,
    # journal_page_search (issue #17, owner's audit, comment 5445770162) AND
    # author_journal_search (issue #17 step 7, the last resort) even though
    # reference_type/doi/embedded rule it out of every earlier method --
    # none of these gate on reference_type (issue #17 chunk B item 5 for
    # title_year/title_words, chunk A for bibliographic_search; see each
    # method's cache-key fn). A ScriptedSession (not BoomSession) is required
    # here for exactly that reason: every one of these ESearches (including
    # title_words' own author-constrained variant) really is attempted, just
    # returns nothing, before classify_unresolved runs on the exhausted
    # reference.
    reference = _ref(reference_type="", doi=None, embedded_pubmed_raw=None, source="ClinicalTrials.gov")
    study = _study("Registry 2020", "included", [reference])
    session = ScriptedSession(
        esearch_by_term={
            '"ClinicalTrials.gov"[TA] AND 10[VI] AND 100[PG]': [],
            '"A Trial of X"[Title] AND 2020[pdat]': [],
            "trial[Title] AND 2020[pdat]": [],
            "trial[Title] AND smith[au]": [],
            '"ClinicalTrials.gov"[TA] AND 100[PG] AND smith[au] AND 2020[pdat]': [],
            'smith[au] AND "ClinicalTrials.gov"[ta] AND 2020[pdat]': [],
        }
    )
    row, _ = _resolve_reference(
        "PMC1", "cc-by", study, reference, 0, {}, set(), False,
        "a@b.com", None, 1.0, 1.0, session, {}, None,
    )
    assert row.status == "unresolved"
    assert row.unresolved_reason == "registry_record"


def test_resolve_reference_resolved_row_leaves_reason_empty():
    reference = _ref(doi="10.5/found", embedded_pubmed_raw=None)
    study = _study("Found 2020", "included", [reference])
    session = ScriptedSession(
        esearch_by_term={'"10.5/found"[AID]': ["1"]},
        efetch_by_pmid={"1": ArticleRecord(pmid="1", doi="10.5/found", pub_year=2020, title="X")},
    )
    row, _ = _resolve_reference(
        "PMC1", "cc-by", study, reference, 0, {}, set(), False,
        "a@b.com", None, 1.0, 1.0, session, {}, None,
    )
    assert row.status == "resolved"
    assert row.unresolved_reason == ""


# ---------------------------------------------------------------------------
# Schema back-compat: an existing on-disk ReferenceResolution row (thousands
# of them, predating unresolved_reason) must still parse.
# ---------------------------------------------------------------------------


def test_reference_resolution_without_unresolved_reason_field_parses_with_empty_default():
    import json

    old_row = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "study_id": "Old Study",
        "kind": "included",
        "reference_index": 0,
        "cache_key": "v1:doi:x",
        "status": "unresolved",
        "resolved_pmid": None,
        "method": "",
        "candidates": [],
        # no "unresolved_reason" key at all -- this is exactly the shape of
        # every pre-P2a row in the real pmid_resolution_cache.jsonl files.
    }
    row = ReferenceResolution.model_validate_json(json.dumps(old_row))
    assert row.unresolved_reason == ""


def test_reference_resolution_legacy_not_in_pubmed_reason_still_parses():
    # This is exactly the shape of a pre-rename row (issue #17 item 6):
    # classify_unresolved no longer returns "not_in_pubmed", but the
    # Literal keeps accepting it so the hundreds of rows already sitting
    # in data/interim/*/pmid_resolution_cache.jsonl still parse until
    # `reverify-task2-pmids --offline` migrates them.
    old_row = {
        "pmcid": "PMC1",
        "tier": "cc-by",
        "study_id": "Old Study",
        "kind": "included",
        "reference_index": 0,
        "cache_key": "v1:doi:x",
        "status": "unresolved",
        "resolved_pmid": None,
        "method": "",
        "candidates": [],
        "unresolved_reason": "not_in_pubmed",
    }
    row = ReferenceResolution.model_validate(old_row)
    assert row.unresolved_reason == "not_in_pubmed"


# ---------------------------------------------------------------------------
# title_words (P1) -- the last-resort, relaxed AND-of-title-words search.
# ---------------------------------------------------------------------------


def test_title_words_stages_stage1_is_full_list_then_round_robin_fallbacks():
    title = (
        "The Very Long Trial Title About Something Important And Clinically "
        "Relevant For Adults With Chronic Disease Management"
    )
    stages = rtp._title_words_stages(title)
    # Stage 1: the full eligible word list, in title order, capped at
    # _TITLE_WORDS_MAX_TERMS (12) -- "disease"/"management" (the 13th/14th
    # eligible words) fall off the cap, same as the pre-restaging algorithm.
    assert stages[0] == [
        "very",
        "long",
        "trial",
        "title",
        "about",
        "something",
        "important",
        "clinically",
        "relevant",
        "adults",
        "with",
        "chronic",
    ]
    assert len(stages[0]) == rtp._TITLE_WORDS_MAX_TERMS
    # Stages 2..N: round-robin fallback subsets, tried only when stage 1
    # fails. Pairwise disjoint -- the complementary-subset property (no
    # fallback stage's word set nests inside another's).
    fallback_stages = stages[1:]
    assert fallback_stages == [
        ["very", "trial", "about", "important", "relevant", "with", "disease"],
        ["long", "title", "something", "clinically", "adults", "chronic", "management"],
    ]
    all_fallback_words = [w for stage in fallback_stages for w in stage]
    assert len(all_fallback_words) == len(set(all_fallback_words))


def test_title_words_stages_complementary_subsets_exclude_damaged_words():
    # Real corpus case, PMID 2322329: "conservtaive"/"spontanaous" are typos
    # already present in the Cochrane reference's own source text (see
    # test_verify_candidate_accepts_source_typos above). Stage 1 (the full
    # list) ANDs both damaged words together and is expected to fail here --
    # that expected failure is what triggers the fallback stages. A naive
    # "rank by rarity, drop from the tail" selection for those fallback
    # stages would keep BOTH damaged words in every one of them (a damaged
    # token is itself maximally rare); round-robin assignment instead
    # guarantees at least one FALLBACK stage excludes both.
    title = "Surgical vs. conservtaive treatment for spontanaous ICH"
    stages = rtp._title_words_stages(title)
    damaged = {"conservtaive", "spontanaous"}
    assert stages[0] == ["surgical", "conservtaive", "treatment", "spontanaous"]  # stage 1 is the full list
    fallback_stages = stages[1:]
    assert any(not (damaged & set(stage)) for stage in fallback_stages), (
        f"no FALLBACK stage excludes both damaged words: {fallback_stages}"
    )


def test_title_words_stages_stage1_capped_at_twelve_fallbacks_capped_at_eight():
    words = [f"word{n:02d}xxx" for n in range(30)]  # 30 distinct >=4-char words
    title = " ".join(words)
    stages = rtp._title_words_stages(title)
    assert len(stages) == 3  # stage 1 (full list) + 2 round-robin fallback stages
    assert len(stages[0]) == rtp._TITLE_WORDS_MAX_TERMS
    for stage in stages[1:]:
        assert len(stage) <= rtp._TITLE_WORDS_STAGE_TERM_CAP


def test_title_words_stages_repeated_word_stays_in_one_fallback_stage():
    # Round-robin bucketing assigns by word POSITION, not word VALUE. A word
    # that occurs twice in a title, at two eligible-word positions of
    # different parity, would -- before de-duplication -- land in BOTH
    # fallback buckets purely by coincidence of position, breaking the
    # pairwise-disjoint property this function's docstring promises: a
    # single damaged occurrence of that repeated word could then poison
    # every fallback stage, exactly the failure round-robin bucketing exists
    # to prevent. Here "trauma" occurs at eligible-word positions 3 (odd)
    # and 6 (even) -- different parity -- before de-duplication.
    title = "Early Versus Delayed Trauma Care For Severe Trauma Injuries"
    stages = rtp._title_words_stages(title)
    # Stage 1 (the full eligible word list) is de-duplicated -- "trauma"
    # appears once, in its first-occurrence position, not twice.
    assert stages[0] == [
        "early",
        "versus",
        "delayed",
        "trauma",
        "care",
        "severe",
        "injuries",
    ]
    fallback_stages = stages[1:]
    all_fallback_words = [w for stage in fallback_stages for w in stage]
    # Pairwise disjoint: every word (including the repeated one) appears in
    # at most one fallback stage.
    assert len(all_fallback_words) == len(set(all_fallback_words))
    assert sum(w == "trauma" for w in all_fallback_words) == 1


def test_title_words_stages_single_word_title_drops_duplicate_fallback():
    # When the whole eligible word list fits in one round-robin bucket (here:
    # a single eligible word), the fallback stage would be textually
    # identical to stage 1 -- a wasted repeat of a query already known to
    # have failed. It must be dropped, not issued as a second ESearch call.
    stages = rtp._title_words_stages("Something")
    assert stages == [["something"]]


def test_title_words_cache_key_v3_differs_from_v2_and_v1():
    # Degenerate case where the new stage-1 word list happens to be
    # textually identical to what an OLDER (unstaged, single-list) algorithm
    # would have produced for this short a title -- version bumps (v1->v2,
    # issue #17 chunk B; v2->v3, issue #17 step 7) are exactly what stop an
    # older row from satisfying the current strategy here.
    ref = _ref(title="Something", pub_year=2020, authors=["Smith JA"])
    new_key = rtp._title_words_cache_key(ref)
    assert new_key == "v3:title_words:something|2020|smith"
    assert new_key != "v2:title_words:something|2020"
    assert new_key != "v1:title_words:something|2020"


def test_title_words_eligible_for_gen_typed_reference_unlike_citation_matcher():
    # The whole point of title_words: reach the GEN/OTHER-typed real-journal
    # references citation_matcher structurally can't (gated on
    # _is_journal_article).
    ref = _ref(reference_type="GEN", title="A Trial of X", pub_year=2020, authors=["Smith JA"])
    assert rtp._citation_matcher_cache_key(ref) is None
    assert rtp._title_words_cache_key(ref) is not None


def test_title_words_ineligible_without_authors():
    ref = _ref(title="A Trial of X", pub_year=2020, authors=[])
    assert rtp._title_words_cache_key(ref) is None


def test_title_words_ineligible_without_pub_year():
    ref = _ref(title="A Trial of X", pub_year=None)
    assert rtp._title_words_cache_key(ref) is None


def test_attempt_title_words_more_than_50_hits_short_circuits_without_efetch_or_paging():
    # authors=[] deliberately (unlike the module's realistic default): this
    # test isolates the pre-existing year-constrained-query over-cap
    # behaviour, which is unaffected by issue #17 step 7's added
    # author-constrained variant -- that addition (and its own over-cap
    # handling) gets its own dedicated tests below. A real reference reaching
    # this attempt fn always has authors (title_words_cache_key requires it),
    # so this is a deliberately narrowed fixture, not a realistic one.
    ref = _ref(reference_type="", title="Something", pub_year=2020, authors=[])
    term = "something[Title] AND 2020[pdat]"
    session = ScriptedSession(esearch_by_term={term: [str(i) for i in range(51)]})

    candidates, resolved_pmid, ambiguous = rtp._attempt_title_words(
        ref, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid is None
    assert ambiguous is False
    assert "too many hits (51)" in candidates[0].reject_reason  # the real count, not a truncated page of it
    efetch_calls = [p for url, p in session.calls_log if url == EFETCH_URL]
    assert efetch_calls == []  # never EFetch-verified a 51-hit result set
    assert session.calls == 1  # esearch_bounded: count alone rules it out, no page request either


def test_attempt_title_words_author_variant_also_over_cap_records_its_own_reject_reason():
    # Issue #17 step 7: when a first-author surname IS available, an
    # over-cap year-constrained query falls through to the author-constrained
    # variant (same stage) rather than moving straight to the next stage --
    # and an over-cap author-constrained query is handled the same way,
    # labelled distinctly in its own reject_reason.
    ref = _ref(reference_type="", title="Something", pub_year=2020, authors=["Smith JA"])
    year_term = "something[Title] AND 2020[pdat]"
    author_term = "something[Title] AND smith[au]"
    session = ScriptedSession(
        esearch_by_term={
            year_term: [str(i) for i in range(51)],
            author_term: [str(i) for i in range(60)],
        }
    )

    candidates, resolved_pmid, ambiguous = rtp._attempt_title_words(
        ref, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid is None
    assert ambiguous is False
    assert len(candidates) == 2
    assert "too many hits (51)" in candidates[0].reject_reason
    assert "year-constrained" in candidates[0].reject_reason
    assert "too many hits (60)" in candidates[1].reject_reason
    assert "author-constrained" in candidates[1].reject_reason
    efetch_calls = [p for url, p in session.calls_log if url == EFETCH_URL]
    assert efetch_calls == []
    assert session.calls == 2


def test_attempt_title_words_accepts_strict_match():
    ref = _ref(reference_type="", title="Something Unique Enough", pub_year=2020, authors=["Smith JA"])
    # stage 1 (the full word list, ANDed together) alone resolves it
    term = "something[Title] AND unique[Title] AND enough[Title] AND 2020[pdat]"
    session = ScriptedSession(
        esearch_by_term={term: ["777"]},
        efetch_by_pmid={
            "777": ArticleRecord(pmid="777", pub_year=2020, authors=["Smith JA"], title="Something Unique Enough")
        },
    )

    candidates, resolved_pmid, ambiguous = rtp._attempt_title_words(
        ref, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid == "777"
    assert ambiguous is False


def test_attempt_title_words_stops_at_first_verifying_stage_and_bounds_esearch_calls(monkeypatch):
    ref = _ref(reference_type="", title="Something Unique Enough", pub_year=2020, authors=["Smith JA"])
    # 3 eligible words -> stage 1 is the full AND ("something"+"unique"+
    # "enough"); the 2 round-robin fallback stages are ["something",
    # "enough"] and ["unique"]. Stage 1 and the first fallback find nothing
    # on EITHER the year- or author-constrained variant (issue #17 step 7);
    # only the last-resort fallback's year-constrained variant resolves --
    # its own author-constrained sibling is never even attempted, since the
    # year one already resolved it.
    session = ScriptedSession(
        esearch_by_term={
            "something[Title] AND unique[Title] AND enough[Title] AND 2020[pdat]": [],
            "something[Title] AND unique[Title] AND enough[Title] AND smith[au]": [],
            "something[Title] AND enough[Title] AND 2020[pdat]": [],
            "something[Title] AND enough[Title] AND smith[au]": [],
            "unique[Title] AND 2020[pdat]": ["777"],
        },
        efetch_by_pmid={
            "777": ArticleRecord(pmid="777", pub_year=2020, authors=["Smith JA"], title="Something Unique Enough")
        },
    )
    esearch_bounded_calls = []
    real_esearch_bounded = rtp.esearch_bounded

    def spy(*args, **kwargs):
        esearch_bounded_calls.append(args[0] if args else kwargs["term"])
        return real_esearch_bounded(*args, **kwargs)

    monkeypatch.setattr(rtp, "esearch_bounded", spy)

    candidates, resolved_pmid, ambiguous = rtp._attempt_title_words(
        ref, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid == "777"
    # 5 queries: (stage1 year, stage1 author, stage2 year, stage2 author,
    # stage3 year) -- stage3's own author variant is never reached.
    assert len(esearch_bounded_calls) == 5
    assert len(esearch_bounded_calls) <= 2 * (1 + rtp._TITLE_WORDS_STAGE_COUNT)


def test_attempt_title_words_verifies_all_50_hits_when_returned():
    # The old separate _TITLE_WORDS_MAX_VERIFY=20 cap silently never checked
    # a correct PMID sitting past position 20; this proves every one of the
    # (up to _TITLE_WORDS_MAX_HITS) hits is now verified.
    ref = _ref(reference_type="", title="Something", pub_year=2020, authors=["Smith JA"])
    term = "something[Title] AND 2020[pdat]"
    pmids = [str(i) for i in range(1, 51)]  # exactly 50 -- at the hit cap, not over it
    records = {p: ArticleRecord(pmid=p, pub_year=2020, authors=["Nobody X"], title="Unrelated") for p in pmids}
    records["37"] = ArticleRecord(pmid="37", pub_year=2020, authors=["Smith JA"], title="Something")
    session = ScriptedSession(esearch_by_term={term: pmids}, efetch_by_pmid=records)

    candidates, resolved_pmid, ambiguous = rtp._attempt_title_words(
        ref, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid == "37"
    verified = [c.candidate_pmid for c in candidates if c.verified]
    assert verified == ["37"]
    assert len(candidates) == 50  # all 50 hits were verified, not just the first 20


def test_attempt_title_words_rejects_prefix_title_that_citation_matcher_would_accept():
    # Proves bibliographic_match=False is actually threaded through
    # _attempt_title_words -> _verify_pmids -> verify_candidate: reuses the
    # AIPO fixtures above, where PubMed appended a collective-author
    # study-group name onto the title (a word-boundary-prefix relationship).
    # _attempt_citation_matcher would accept this candidate
    # (bibliographic_match=True, corroborated by ECitMatch); title_words has
    # no such corroboration and must reject it on every stage/variant -- a
    # loosened *search* must never become a loosened *match*. _AIPO_REFERENCE
    # carries authors=["Smith JA"], so issue #17 step 7's author-constrained
    # variant is ALSO tried for every stage -- scripted here to return the
    # same (still-rejected) candidate.
    stages = rtp._title_words_stages(_AIPO_REFERENCE.title)
    author_surname = rtp._first_author_surname(_AIPO_REFERENCE.authors)
    esearch_by_term = {}
    for words in stages:
        word_terms = " AND ".join(f"{w}[Title]" for w in words)
        esearch_by_term[f"{word_terms} AND {_AIPO_REFERENCE.pub_year}[pdat]"] = [_AIPO_CANDIDATE.pmid]
        esearch_by_term[f"{word_terms} AND {author_surname}[au]"] = [_AIPO_CANDIDATE.pmid]
    session = ScriptedSession(
        esearch_by_term=esearch_by_term,
        efetch_by_pmid={_AIPO_CANDIDATE.pmid: _AIPO_CANDIDATE},
    )

    candidates, resolved_pmid, ambiguous = rtp._attempt_title_words(
        _AIPO_REFERENCE, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid is None
    assert ambiguous is False
    assert len(candidates) == 2 * len(stages)  # every stage AND variant was tried; none accepted
    assert all(c.verified is False for c in candidates)


def test_title_words_is_last_in_method_order():
    # author_journal_search (issue #17 step 7) is now the true last resort
    # -- see test_author_journal_search_is_last_in_method_order below --
    # but title_words must still immediately follow title_year, unchanged.
    assert rtp._METHOD_ORDER.index("title_year") == rtp._METHOD_ORDER.index("title_words") - 1


# ---------------------------------------------------------------------------
# _journal_page_search_cache_key / _attempt_journal_page_search (issue #17,
# owner's audit, comment 5445770162, cause 3 of 3): the volume-corruption
# route -- journal + first page + author (+ year when available),
# deliberately VOLUME-FREE. Placed immediately before author_journal_search
# in _METHOD_ORDER (see that tuple's comment and
# test_journal_page_search_immediately_precedes_author_journal_search
# above).
# ---------------------------------------------------------------------------


def test_journal_page_search_cache_key_eligible_with_year():
    ref = _ref(source="Journal of Tests", authors=["Smith JA"], pages="100-110", pub_year=2020)
    assert rtp._journal_page_search_cache_key(ref) is not None


def test_journal_page_search_cache_key_eligible_without_year():
    # Same reasoning as _author_journal_search_cache_key's own year: the
    # OTHER corrupted-bibliography case in the owner's audit (Vespa) has no
    # recorded year either -- journal + first page + author is already a
    # meaningfully narrow query without one.
    ref = _ref(source="Journal of Tests", authors=["Smith JA"], pages="100-110", pub_year=None)
    assert rtp._journal_page_search_cache_key(ref) is not None


def test_journal_page_search_cache_key_ineligible_missing_source():
    ref = _ref(source="", authors=["Smith JA"], pages="100-110")
    assert rtp._journal_page_search_cache_key(ref) is None


def test_journal_page_search_cache_key_ineligible_missing_first_page():
    ref = _ref(source="Journal of Tests", authors=["Smith JA"], pages="")
    assert rtp._journal_page_search_cache_key(ref) is None


def test_journal_page_search_cache_key_ineligible_missing_author():
    ref = _ref(source="Journal of Tests", authors=[], pages="100-110")
    assert rtp._journal_page_search_cache_key(ref) is None


def test_journal_page_search_cache_key_uses_its_own_namespace():
    ref = _ref(source="Journal of Tests", authors=["Smith JA"], pages="100-110", pub_year=2020)
    key = rtp._journal_page_search_cache_key(ref)

    assert key == "v1:journal_page_search:aliasv1:journal of tests|smith|2020|100"
    assert key != rtp._author_journal_search_cache_key(ref)
    assert key != rtp._bibliographic_search_cache_key(
        _ref(source="Journal of Tests", volume="10", pages="100-110")
    )
    assert key != rtp._citation_matcher_cache_key(ref)
    assert key != rtp._title_year_cache_key(ref)
    assert key != rtp._title_words_cache_key(ref)


def test_attempt_journal_page_search_query_has_no_volume_term():
    reference = _ref(
        reference_type="",
        source="Journal of Tests",
        authors=["Smith JA"],
        pub_year=2020,
        volume="999",  # deliberately present -- must never enter the query
        pages="100-110",
    )
    term = '"Journal of Tests"[TA] AND 100[PG] AND smith[au] AND 2020[pdat]'
    session = ScriptedSession(esearch_by_term={term: []})

    rtp._attempt_journal_page_search(reference, "a@b.com", None, 1.0, 1.0, session, {}, None)

    sent_term = session.calls_log[0][1]["term"]
    assert "[VI]" not in sent_term
    assert "999" not in sent_term
    assert "[PG]" in sent_term and "[au]" in sent_term and "[pdat]" in sent_term


def test_attempt_journal_page_search_resolves_with_year():
    reference = _ref(
        reference_type="",
        title="A Trial of X",
        source="Journal of Tests",
        authors=["Smith JA"],
        pub_year=2020,
        volume="10",
        pages="100-110",
    )
    candidate = ArticleRecord(
        pmid="55555", title="A Trial of X", journal="Journal of Tests", pub_year=2020, authors=["Smith JA"]
    )
    term = '"Journal of Tests"[TA] AND 100[PG] AND smith[au] AND 2020[pdat]'
    session = ScriptedSession(esearch_by_term={term: ["55555"]}, efetch_by_pmid={"55555": candidate})

    candidates, resolved_pmid, ambiguous = rtp._attempt_journal_page_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid == "55555"
    assert ambiguous is False


def test_attempt_journal_page_search_resolves_without_year():
    reference = _ref(
        reference_type="",
        title="A Trial of X",
        source="Journal of Tests",
        authors=["Smith JA"],
        pub_year=None,
        volume="10",
        pages="100-110",
    )
    candidate = ArticleRecord(
        pmid="55555", title="A Trial of X", journal="Journal of Tests", pub_year=2020, authors=["Smith JA"]
    )
    term = '"Journal of Tests"[TA] AND 100[PG] AND smith[au]'
    session = ScriptedSession(esearch_by_term={term: ["55555"]}, efetch_by_pmid={"55555": candidate})

    candidates, resolved_pmid, ambiguous = rtp._attempt_journal_page_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert "[pdat]" not in term
    assert resolved_pmid == "55555"
    assert ambiguous is False


def test_attempt_journal_page_search_zero_hits_retries_with_nlm_abbreviation_and_resolves():
    reference = _ref(
        reference_type="",
        title="A Trial of X",
        source="Journal of Trauma - Injury, Infection and Critical Care",
        authors=["Smith JA"],
        pub_year=1995,
        volume="",
        pages="1036-1045",
    )
    candidate = ArticleRecord(
        pmid="7500389", title="A Trial of X", journal="J Trauma", pub_year=1995, authors=["Smith JA"]
    )
    raw_term = '"Journal of Trauma - Injury, Infection and Critical Care"[TA] AND 1036[PG] AND smith[au] AND 1995[pdat]'
    retry_term = '"J Trauma"[TA] AND 1036[PG] AND smith[au] AND 1995[pdat]'
    session = ScriptedSession(
        esearch_by_term={raw_term: [], retry_term: ["7500389"]},
        efetch_by_pmid={"7500389": candidate},
    )

    candidates, resolved_pmid, ambiguous = rtp._attempt_journal_page_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_calls == [raw_term, retry_term]
    assert resolved_pmid == "7500389"
    assert ambiguous is False


def test_attempt_journal_page_search_renamed_journal_variant_resolves():
    # Combines item 2's renamed-journal-variant mechanism with this method's
    # own volume-free query shape: "Journal of Trauma and Acute Care
    # Surgery" (Ehrlich 2002's real current-name source) has no PLAIN NLM
    # abbreviation of its own, so the raw query and the plain-abbreviation
    # retry both find nothing; only the derived "Journal of Trauma" ->
    # "J Trauma" renamed-journal variant does. The real volume (53) is set
    # on the reference but never enters the query -- the whole point of this
    # method. Title is IDENTICAL on both sides (unlike the dedicated
    # bibliographic_search path-(e) test above) -- this test is about the
    # SEARCH mechanism, so acceptance goes via the ordinary rule (2), which
    # is not itself under test here.
    reference = _ref(
        reference_type="",
        title="A Trial of X",
        source="Journal of Trauma and Acute Care Surgery",
        authors=["Ehrlich PF"],
        pub_year=2002,
        volume="53",
        pages="811-816",
    )
    candidate = ArticleRecord(
        pmid="12435927",
        title="A Trial of X",
        journal="The Journal of trauma",
        pub_year=2002,
        authors=["Ehrlich PF"],
    )
    raw_term = '"Journal of Trauma and Acute Care Surgery"[TA] AND 811[PG] AND ehrlich[au] AND 2002[pdat]'
    variant_term = '"J Trauma"[TA] AND 811[PG] AND ehrlich[au] AND 2002[pdat]'
    session = ScriptedSession(
        esearch_by_term={raw_term: [], variant_term: ["12435927"]},
        efetch_by_pmid={"12435927": candidate},
    )

    candidates, resolved_pmid, ambiguous = rtp._attempt_journal_page_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    # No plain-abbreviation retry appears at all -- nlm_abbreviation has
    # nothing registered for the full current name itself.
    assert esearch_calls == [raw_term, variant_term]
    assert resolved_pmid == "12435927"
    assert ambiguous is False
    assert candidates[0].verified is True


def test_attempt_journal_page_search_zero_hits_no_known_abbreviation_never_retries():
    reference = _ref(
        reference_type="",
        source="Some Completely Unlisted Journal",
        authors=["Smith JA"],
        pub_year=2020,
        volume="",
        pages="100-110",
    )
    term = '"Some Completely Unlisted Journal"[TA] AND 100[PG] AND smith[au] AND 2020[pdat]'
    session = ScriptedSession(esearch_by_term={term: []})

    candidates, resolved_pmid, ambiguous = rtp._attempt_journal_page_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_calls == [term]  # no retry, and no renamed-journal-variant attempt -- nothing to retry with
    assert resolved_pmid is None


def test_attempt_journal_page_search_nonzero_hits_never_retries_with_nlm():
    reference = _ref(
        reference_type="",
        source="Journal of Trauma - Injury, Infection and Critical Care",
        authors=["Smith JA"],
        pub_year=1995,
        volume="",
        pages="1036-1045",
    )
    candidate = ArticleRecord(
        pmid="999",
        title="An Unrelated Study",
        journal="Journal of Trauma - Injury, Infection and Critical Care",
        pub_year=1995,
        authors=["Jones RB"],  # author mismatch -- rejected, but still counts as a non-zero hit
    )
    raw_term = '"Journal of Trauma - Injury, Infection and Critical Care"[TA] AND 1036[PG] AND smith[au] AND 1995[pdat]'
    session = ScriptedSession(esearch_by_term={raw_term: ["999"]}, efetch_by_pmid={"999": candidate})

    candidates, resolved_pmid, ambiguous = rtp._attempt_journal_page_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_calls == [raw_term]  # exactly one ESearch -- no retry on a non-zero count
    assert resolved_pmid is None


def test_attempt_journal_page_search_over_cap_records_reject_reason_and_skips_efetch():
    reference = _ref(
        reference_type="", source="Journal of Tests", authors=["Smith JA"], pub_year=2020, volume="", pages="100-110"
    )
    term = '"Journal of Tests"[TA] AND 100[PG] AND smith[au] AND 2020[pdat]'
    session = ScriptedSession(esearch_by_term={term: [str(i) for i in range(51)]})

    candidates, resolved_pmid, ambiguous = rtp._attempt_journal_page_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid is None
    assert ambiguous is False
    assert len(candidates) == 1
    assert candidates[0].candidate_pmid == ""
    assert "too many hits (51)" in candidates[0].reject_reason
    efetch_calls = [p for url, p in session.calls_log if url == EFETCH_URL]
    assert efetch_calls == []
    assert session.calls == 1


def test_attempt_journal_page_search_no_catalogue_behaves_exactly_as_before():
    # nlm_index=None (the default -- e.g. fetch-nlm-journals was never run)
    # must make ZERO extra ESearch calls -- same convention as every other
    # NLM-backed retry in this module.
    reference = _ref(
        reference_type="",
        source="Journal of Trauma - Injury, Infection and Critical Care",
        authors=["Smith JA"],
        pub_year=1995,
        volume="",
        pages="1036-1045",
    )
    raw_term = '"Journal of Trauma - Injury, Infection and Critical Care"[TA] AND 1036[PG] AND smith[au] AND 1995[pdat]'
    session = ScriptedSession(esearch_by_term={raw_term: []})

    candidates, resolved_pmid, ambiguous = rtp._attempt_journal_page_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )  # nlm_index left at its default (None)

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_calls == [raw_term]
    assert resolved_pmid is None


def test_journal_page_search_never_queried_when_an_earlier_method_already_resolves():
    # Same convention as test_bibliographic_search_never_queried_when_an_
    # earlier_method_already_resolves / test_author_journal_search_never_
    # queried_when_an_earlier_method_already_resolves: DOI resolves first --
    # journal_page_search must never even attempt an ESearch. An unscripted
    # term would raise AssertionError from ScriptedSession itself.
    reference = _ref(
        doi="10.9/already-resolved",
        source="Journal of Tests",
        authors=["Smith JA"],
        pages="100-110",
        embedded_pubmed_raw=None,
    )
    study = _study("DOI First Study", "included", [reference])
    session = ScriptedSession(
        esearch_by_term={'"10.9/already-resolved"[AID]': ["999"]},
        efetch_by_pmid={"999": ArticleRecord(pmid="999", doi="10.9/already-resolved", pub_year=2020, title="X")},
    )

    row, touched_network = rtp._resolve_reference(
        "PMC1", "cc-by", study, reference, 0, {}, set(), False, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert row.status == "resolved"
    assert row.method == "doi"


def test_pilarowski_volume_corruption_bibliographic_search_fails_journal_page_search_resolves():
    # Real corpus case, live-verified in the issue (Pilarowski 2021, PMID
    # 33394052): the reference's recorded volume is CORRUPT ("23"); the
    # article is actually in volume "223" --
    #
    #     "J Infect Dis"[ta] AND 23[vi]  AND 1139[pg]  -> n=0
    #     "J Infect Dis"[ta] AND 223[vi] AND 1139[pg]  -> n=1  = 33394052
    #
    # (journal/volume/first-page/year quoted from the issue's live
    # verification; title/full-author-name are constructed for this test,
    # deliberately IDENTICAL on both sides so rule (2) -- title+author+year
    # -- is unambiguously what accepts this candidate, not path (e), which
    # can NEVER fire here: path (e) requires an exact volume match and
    # "23" != "223" by construction, regardless of title.)
    reference = _ref(
        reference_type="",
        title="SARS-CoV-2 antigen testing in a community setting",
        source="J Infect Dis",
        authors=["Pilarowski G"],
        pub_year=2021,
        volume="23",
        pages="1139-1145",
    )
    candidate = ArticleRecord(
        pmid="33394052",
        title="SARS-CoV-2 antigen testing in a community setting",
        journal="J Infect Dis",
        volume="223",
        first_page="1139",
        pub_year=2021,
        authors=["Pilarowski G"],
    )

    # (1) bibliographic_search: the volume-bearing query is built from the
    # reference's own corrupt volume and genuinely finds nothing.
    bib_term = '"J Infect Dis"[TA] AND 23[VI] AND 1139[PG]'
    bib_session = ScriptedSession(esearch_by_term={bib_term: []})
    _, bib_resolved_pmid, _ = rtp._attempt_bibliographic_search(
        reference, "a@b.com", None, 1.0, 1.0, bib_session, {}, None
    )
    assert bib_resolved_pmid is None

    # (2) journal_page_search: the SAME reference, volume-free query --
    # finds the correct PMID.
    jps_term = '"J Infect Dis"[TA] AND 1139[PG] AND pilarowski[au] AND 2021[pdat]'
    jps_session = ScriptedSession(esearch_by_term={jps_term: ["33394052"]}, efetch_by_pmid={"33394052": candidate})
    candidates, resolved_pmid, ambiguous = rtp._attempt_journal_page_search(
        reference, "a@b.com", None, 1.0, 1.0, jps_session, {}, None
    )
    assert resolved_pmid == "33394052"
    assert ambiguous is False
    assert candidates[0].verified is True

    # (3) Acceptance mechanism, asserted directly: verify_candidate's rule
    # (2) (title+author+year) runs and returns BEFORE path (e) is ever
    # reached in the function body -- proving rule (2)'s own preconditions
    # hold (exact title, exact author, exact year) alongside a deliberately
    # mismatched volume is what proves this candidate was accepted via rule
    # (2), never via path (e) (which this mismatched volume makes
    # structurally unreachable regardless).
    assert reference.volume != candidate.volume
    assert rtp.verify_candidate(candidate, reference) is True


def test_attempt_journal_page_search_intact_volume_accepted_via_path_e():
    # The general case _attempt_journal_page_search's own docstring warns
    # about: this method's eligibility (source + first page + author
    # surname) says NOTHING about whether reference.volume is itself
    # correct -- an INTACT-volume reference can reach this method too (e.g.
    # after bibliographic_search's own no-author query came back over its
    # hit cap and was rejected on count alone), and when it does, path (e)
    # is exactly as available to it as to any other method's candidate.
    # Titles below are deliberately DISSIMILAR so rule (2)/paths (a)-(c)
    # (which all require a title match) cannot be what accepts this
    # candidate -- only path (e) has no title condition at all.
    reference = _ref(
        reference_type="",
        title="A garbled, unrelated reference title",
        source="Journal of Tests",
        authors=["Smith JA"],
        pub_year=2020,
        volume="10",  # INTACT -- equals the candidate's own volume below
        pages="100-110",
    )
    candidate = ArticleRecord(
        pmid="424242",
        title="Something entirely different about an unrelated topic",
        journal="Journal of Tests",
        volume="10",
        first_page="100",
        pub_year=2020,
        authors=["Smith JA"],
    )
    term = '"Journal of Tests"[TA] AND 100[PG] AND smith[au] AND 2020[pdat]'
    session = ScriptedSession(esearch_by_term={term: ["424242"]}, efetch_by_pmid={"424242": candidate})

    candidates, resolved_pmid, ambiguous = rtp._attempt_journal_page_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid == "424242"
    assert ambiguous is False
    assert candidates[0].verified is True
    # Confirm the mechanism directly: intact (equal) volumes, dissimilar
    # titles -- rule (2)/paths (a)-(c) cannot have accepted this pair, so
    # path (e) is what did.
    assert reference.volume == candidate.volume
    assert rtp.verify_candidate(candidate, reference) is True


# ---------------------------------------------------------------------------
# _author_journal_search_cache_key / _attempt_author_journal_search (issue
# #17 step 7): last-resort method -- {surname}[au] AND "{journal}"[ta], plus
# AND {year}[pdat] when available. No title term at all, so it reaches a
# reference whose title search already failed for a reason unrelated to
# author/journal (a damaged/reordered/translated title).
# ---------------------------------------------------------------------------


def test_author_journal_search_is_last_in_method_order():
    # author_journal_search stays LAST even after journal_page_search's
    # insertion immediately ahead of it (issue #17, owner's audit, comment
    # 5445770162): journal_page_search is strictly narrower (four
    # coordinates vs three -- see its own docstring) and so belongs ahead of
    # the loosest method in the chain, but author_journal_search itself is
    # still only ever appended TO, never inserted before -- CLAUDE.md
    # "Inserting a method into _METHOD_ORDER": appending, not inserting, is
    # what keeps this from re-attempting every reference an earlier method
    # already resolved under a brand-new cache namespace.
    assert rtp._METHOD_ORDER[-1] == "author_journal_search"


def test_journal_page_search_immediately_precedes_author_journal_search():
    # The insertion point itself: journal_page_search must sit directly
    # before the tuple's last entry, not merely somewhere earlier in it.
    assert rtp._METHOD_ORDER[-2] == "journal_page_search"


def test_author_journal_search_cache_key_eligible_with_year():
    ref = _ref(source="Journal of Tests", authors=["Smith JA"], pub_year=2020)
    assert rtp._author_journal_search_cache_key(ref) is not None


def test_author_journal_search_cache_key_eligible_without_year():
    # Real corpus case: Mirghafourvand, ANZJOG, no recorded pub_year.
    ref = _ref(source="Journal of Tests", authors=["Smith JA"], pub_year=None)
    assert rtp._author_journal_search_cache_key(ref) is not None


def test_author_journal_search_cache_key_ineligible_missing_source():
    ref = _ref(source="", authors=["Smith JA"])
    assert rtp._author_journal_search_cache_key(ref) is None


def test_author_journal_search_cache_key_ineligible_missing_author():
    ref = _ref(source="Journal of Tests", authors=[])
    assert rtp._author_journal_search_cache_key(ref) is None


def test_author_journal_search_cache_key_uses_its_own_namespace():
    ref = _ref(source="Journal of Tests", authors=["Smith JA"], pub_year=2020)
    key = rtp._author_journal_search_cache_key(ref)

    assert key == "v1:author_journal_search:aliasv1:journal of tests|smith|2020"
    assert key != rtp._bibliographic_search_cache_key(
        _ref(source="Journal of Tests", volume="10", pages="100-110")
    )
    assert key != rtp._citation_matcher_cache_key(ref)
    assert key != rtp._title_year_cache_key(ref)
    assert key != rtp._title_words_cache_key(ref)


def test_attempt_author_journal_search_query_has_no_title_term():
    reference = _ref(reference_type="", source="Journal of Tests", authors=["Smith JA"], pub_year=2020)
    session = ScriptedSession(esearch_by_term={'smith[au] AND "Journal of Tests"[ta] AND 2020[pdat]': []})

    rtp._attempt_author_journal_search(reference, "a@b.com", None, 1.0, 1.0, session, {}, None)

    term = session.calls_log[0][1]["term"]
    assert "[au]" in term and "[ta]" in term and "[pdat]" in term
    assert "[Title]" not in term
    assert reference.title not in term


def test_attempt_author_journal_search_resolves_with_year():
    # Real corpus case (live-confirmed, issue #17 audit): Allegue[au] AND
    # "JMIR Rehabil Assist Technol"[ta] AND 2022[pdat] -> n=2, including the
    # correct PMID 35731560.
    reference = _ref(
        reference_type="",
        title="A Trial of X",
        source="JMIR Rehabilitation and Assistive Technology",
        authors=["Allegue DR"],
        pub_year=2022,
        volume="",
        pages="",
    )
    candidate = ArticleRecord(
        pmid="35731560",
        title="A Trial of X",
        journal="JMIR Rehabilitation and Assistive Technology",
        pub_year=2022,
        authors=["Allegue DR"],
    )
    term = 'allegue[au] AND "JMIR Rehabilitation and Assistive Technology"[ta] AND 2022[pdat]'
    session = ScriptedSession(esearch_by_term={term: ["35731560"]}, efetch_by_pmid={"35731560": candidate})

    candidates, resolved_pmid, ambiguous = rtp._attempt_author_journal_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid == "35731560"
    assert ambiguous is False


def test_attempt_author_journal_search_resolves_without_year():
    # Real corpus case (live-confirmed): Mirghafourvand[au] AND "Aust N Z J
    # Obstet Gynaecol"[ta] (no year) -> n=1, PMID 25688820.
    reference = _ref(
        reference_type="",
        title="A Trial of X",
        source="Australian and New Zealand Journal of Obstetrics and Gynaecology",
        authors=["Mirghafourvand X"],
        pub_year=None,
        volume="",
        pages="",
    )
    candidate = ArticleRecord(
        pmid="25688820",
        title="A Trial of X",
        journal="Australian and New Zealand Journal of Obstetrics and Gynaecology",
        pub_year=2020,
        authors=["Mirghafourvand X"],
    )
    term = 'mirghafourvand[au] AND "Australian and New Zealand Journal of Obstetrics and Gynaecology"[ta]'
    session = ScriptedSession(esearch_by_term={term: ["25688820"]}, efetch_by_pmid={"25688820": candidate})

    candidates, resolved_pmid, ambiguous = rtp._attempt_author_journal_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert "[pdat]" not in term
    assert resolved_pmid == "25688820"
    assert ambiguous is False


def test_attempt_author_journal_search_zero_hits_retries_with_nlm_abbreviation_and_resolves():
    reference = _ref(
        reference_type="",
        title="A Trial of X",
        source="Journal of Trauma - Injury, Infection and Critical Care",
        authors=["Smith JA"],
        pub_year=1995,
        volume="",
        pages="",
    )
    candidate = ArticleRecord(
        pmid="7500389",
        title="A Trial of X",
        journal="J Trauma",
        pub_year=1995,
        authors=["Smith JA"],
    )
    raw_term = 'smith[au] AND "Journal of Trauma - Injury, Infection and Critical Care"[ta] AND 1995[pdat]'
    retry_term = 'smith[au] AND "J Trauma"[ta] AND 1995[pdat]'
    session = ScriptedSession(
        esearch_by_term={raw_term: [], retry_term: ["7500389"]},
        efetch_by_pmid={"7500389": candidate},
    )

    candidates, resolved_pmid, ambiguous = rtp._attempt_author_journal_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_calls == [raw_term, retry_term]
    assert resolved_pmid == "7500389"
    assert ambiguous is False


def test_attempt_author_journal_search_zero_hits_no_known_abbreviation_never_retries():
    reference = _ref(
        reference_type="",
        source="Some Completely Unlisted Journal",
        authors=["Smith JA"],
        pub_year=2020,
        volume="",
        pages="",
    )
    term = 'smith[au] AND "Some Completely Unlisted Journal"[ta] AND 2020[pdat]'
    session = ScriptedSession(esearch_by_term={term: []})

    candidates, resolved_pmid, ambiguous = rtp._attempt_author_journal_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_calls == [term]
    assert resolved_pmid is None


def test_attempt_author_journal_search_nonzero_hits_never_retries_with_nlm():
    reference = _ref(
        reference_type="",
        source="Journal of Trauma - Injury, Infection and Critical Care",
        authors=["Smith JA"],
        pub_year=1995,
        volume="",
        pages="",
    )
    candidate = ArticleRecord(
        pmid="999",
        title="An Unrelated Study",
        journal="Journal of Trauma - Injury, Infection and Critical Care",
        pub_year=1995,
        authors=["Jones RB"],  # author mismatch -- rejected, but still counts as a non-zero hit
    )
    raw_term = 'smith[au] AND "Journal of Trauma - Injury, Infection and Critical Care"[ta] AND 1995[pdat]'
    session = ScriptedSession(
        esearch_by_term={raw_term: ["999"]},
        efetch_by_pmid={"999": candidate},
    )

    candidates, resolved_pmid, ambiguous = rtp._attempt_author_journal_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None, nlm_index=_nlm_fixture_index()
    )

    esearch_calls = [p["term"] for url, p in session.calls_log if url == ESEARCH_URL and "term" in p]
    assert esearch_calls == [raw_term]
    assert resolved_pmid is None


def test_attempt_author_journal_search_over_cap_records_reject_reason_and_skips_efetch():
    reference = _ref(
        reference_type="", source="Journal of Tests", authors=["Smith JA"], pub_year=2020, volume="", pages=""
    )
    term = 'smith[au] AND "Journal of Tests"[ta] AND 2020[pdat]'
    session = ScriptedSession(esearch_by_term={term: [str(i) for i in range(51)]})

    candidates, resolved_pmid, ambiguous = rtp._attempt_author_journal_search(
        reference, "a@b.com", None, 1.0, 1.0, session, {}, None
    )

    assert resolved_pmid is None
    assert ambiguous is False
    assert len(candidates) == 1
    assert candidates[0].candidate_pmid == ""
    assert "too many hits (51)" in candidates[0].reject_reason
    efetch_calls = [p for url, p in session.calls_log if url == EFETCH_URL]
    assert efetch_calls == []
    assert session.calls == 1


def test_author_journal_search_never_queried_when_an_earlier_method_already_resolves():
    # Same convention as
    # test_bibliographic_search_never_queried_when_an_earlier_method_already_resolves:
    # DOI resolves first -- author_journal_search must never even attempt an
    # ESearch. An unscripted term would raise AssertionError from
    # ScriptedSession itself.
    reference = _ref(
        doi="10.9/already-resolved",
        source="Journal of Tests",
        authors=["Smith JA"],
        embedded_pubmed_raw=None,
    )
    study = _study("DOI First Study", "included", [reference])
    session = ScriptedSession(
        esearch_by_term={'"10.9/already-resolved"[AID]': ["999"]},
        efetch_by_pmid={"999": ArticleRecord(pmid="999", doi="10.9/already-resolved", pub_year=2020, title="X")},
    )

    row, touched_network = rtp._resolve_reference(
        "PMC78", "cc-by", study, reference, 0, {}, set(), False,
        "a@b.com", None, 1.0, 1.0, session, {}, None,
    )

    assert row.status == "resolved"
    assert row.method == "doi"
    assert row.resolved_pmid == "999"


# ---------------------------------------------------------------------------
# reverify_tier_pmids -- offline reverification of pmid_resolution_cache.jsonl
# against the CURRENT verify_candidate rules, using only what is already on
# disk (no ESearch/ECitMatch call, at most a bounded EFetch top-up). All
# tests below run with offline=True (zero network calls at all) except the
# dedicated --offline test, which proves that flag's effect precisely by
# handing it a BoomSession that raises on any .get() call.
# ---------------------------------------------------------------------------


def test_reverify_flips_old_normalization_failure_to_resolved(tmp_path, monkeypatch):
    # Real corpus case (PMID 15748065): a stale candidate rejected under the
    # OLD normalize_title comparison (PubMed's trailing ArticleTitle period)
    # must flip to resolved once reverified under citation_match_key.
    reference = _ref(
        reference_type="",
        doi=None,
        embedded_pubmed_raw=None,
        authors=["Smith JA"],
        title="Active tuberculosis among Iraqi schoolchildren with positive skin tests",
        pub_year=2020,
    )
    study = _study("TB Study", "included", [reference])
    _write_evidence(tmp_path, _evidence("PMC1", [study]))

    stale_row = ReferenceResolution(
        pmcid="PMC1", tier="cc-by", study_id="TB Study", kind="included", reference_index=0,
        cache_key="v1:test:tb", status="unresolved", resolved_pmid=None, method="",
        candidates=[
            Task2PmidCandidate(
                method="title_year", candidate_pmid="15748065", verified=False,
                reject_reason="EFetch record did not match reference (DOI/year/author/title)",
            ),
        ],
        unresolved_reason="no_match_found",
    )
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [stale_row])
    write_jsonl(
        tmp_path / "efetch_record_cache.jsonl",
        [ArticleRecord(
            pmid="15748065", pub_year=2020, authors=["Smith JA"],
            title="Active tuberculosis among Iraqi schoolchildren with positive skin tests.",
        )],
    )

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = rtp.reverify_tier_pmids(_settings(), "cc-by", offline=True)

    assert stats["rows_read"] == 1
    assert stats["rows_reverified"] == 1
    assert stats["newly_resolved"] == 1
    assert stats["newly_resolved_title_year"] == 1

    rows = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert rows[0].status == "resolved"
    assert rows[0].resolved_pmid == "15748065"
    assert rows[0].method == "title_year"
    assert rows[0].candidates[0].verified is True


def test_reverify_bibliographic_prefix_flips_when_candidate_method_is_citation_matcher(tmp_path, monkeypatch):
    study = _study("AIPO Study", "included", [_AIPO_REFERENCE])
    _write_evidence(tmp_path, _evidence("PMC2", [study]))

    row = ReferenceResolution(
        pmcid="PMC2", tier="cc-by", study_id="AIPO Study", kind="included", reference_index=0,
        cache_key="v1:test:aipo-cm", status="unresolved", resolved_pmid=None, method="",
        candidates=[
            Task2PmidCandidate(
                method="citation_matcher", candidate_pmid=_AIPO_CANDIDATE.pmid, verified=False,
                reject_reason="stale",
            ),
        ],
        unresolved_reason="no_match_found",
    )
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [row])
    write_jsonl(tmp_path / "efetch_record_cache.jsonl", [_AIPO_CANDIDATE])

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = rtp.reverify_tier_pmids(_settings(), "cc-by", offline=True)

    assert stats["newly_resolved"] == 1
    assert stats["newly_resolved_citation_matcher"] == 1
    rows = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert rows[0].status == "resolved"
    assert rows[0].resolved_pmid == _AIPO_CANDIDATE.pmid
    assert rows[0].method == "citation_matcher"


def test_reverify_bibliographic_prefix_does_not_flip_when_candidate_method_is_title_year(tmp_path, monkeypatch):
    # Identical pair to the test above, except the STORED CANDIDATE's own
    # method is "title_year" -- proves bibliographic_match is derived from
    # the candidate's own method, not the row's (stale) terminal method.
    study = _study("AIPO Study 2", "included", [_AIPO_REFERENCE])
    _write_evidence(tmp_path, _evidence("PMC3", [study]))

    row = ReferenceResolution(
        pmcid="PMC3", tier="cc-by", study_id="AIPO Study 2", kind="included", reference_index=0,
        cache_key="v1:test:aipo-ty", status="unresolved", resolved_pmid=None, method="",
        candidates=[
            Task2PmidCandidate(
                method="title_year", candidate_pmid=_AIPO_CANDIDATE.pmid, verified=False,
                reject_reason="stale",
            ),
        ],
        unresolved_reason="no_match_found",
    )
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [row])
    write_jsonl(tmp_path / "efetch_record_cache.jsonl", [_AIPO_CANDIDATE])

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = rtp.reverify_tier_pmids(_settings(), "cc-by", offline=True)

    assert stats["newly_resolved"] == 0
    assert stats["still_unresolved"] == 1
    rows = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert rows[0].status == "unresolved"
    assert rows[0].candidates[0].verified is False


def test_reverify_leaves_already_resolved_row_byte_identical(tmp_path, monkeypatch):
    reference = _ref(doi="10.5/already-resolved")
    study = _study("Resolved Study", "included", [reference])
    _write_evidence(tmp_path, _evidence("PMC4", [study]))

    row = ReferenceResolution(
        pmcid="PMC4", tier="cc-by", study_id="Resolved Study", kind="included", reference_index=0,
        cache_key="v1:test:already-resolved", status="resolved", resolved_pmid="999", method="doi",
        candidates=[Task2PmidCandidate(method="doi", candidate_pmid="999", verified=True)],
    )
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [row])
    # Deliberately do NOT seed the record cache with pmid "999" -- proves a
    # resolved row is never even looked up against the record cache.
    before = row.model_dump_json()

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = rtp.reverify_tier_pmids(_settings(), "cc-by", offline=True)

    assert stats["rows_reverified"] == 0
    assert stats["candidates_skipped_missing_record"] == 0
    rows = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert len(rows) == 1
    assert rows[0].model_dump_json() == before


def test_reverify_two_verifying_candidates_yield_ambiguous(tmp_path, monkeypatch):
    reference = _ref(
        reference_type="", doi=None, embedded_pubmed_raw=None,
        authors=["Smith JA"], title="A Trial of X", pub_year=2020,
    )
    study = _study("Dup Study", "included", [reference])
    _write_evidence(tmp_path, _evidence("PMC5", [study]))

    row = ReferenceResolution(
        pmcid="PMC5", tier="cc-by", study_id="Dup Study", kind="included", reference_index=0,
        cache_key="v1:test:dup", status="unresolved", resolved_pmid=None, method="",
        candidates=[
            Task2PmidCandidate(method="title_year", candidate_pmid="601", verified=False, reject_reason="stale"),
            Task2PmidCandidate(method="title_words", candidate_pmid="602", verified=False, reject_reason="stale"),
        ],
        unresolved_reason="no_match_found",
    )
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [row])
    write_jsonl(
        tmp_path / "efetch_record_cache.jsonl",
        [
            ArticleRecord(pmid="601", pub_year=2020, authors=["Smith JA"], title="A Trial of X"),
            ArticleRecord(pmid="602", pub_year=2020, authors=["Smith JA"], title="A Trial of X"),
        ],
    )

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = rtp.reverify_tier_pmids(_settings(), "cc-by", offline=True)

    assert stats["newly_ambiguous"] == 1
    rows = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert rows[0].status == "ambiguous"
    assert rows[0].resolved_pmid is None


def test_reverify_missing_record_candidate_is_skipped_not_flipped(tmp_path, monkeypatch):
    reference = _ref(reference_type="", doi=None, embedded_pubmed_raw=None)
    study = _study("Missing Record Study", "included", [reference])
    _write_evidence(tmp_path, _evidence("PMC6", [study]))

    row = ReferenceResolution(
        pmcid="PMC6", tier="cc-by", study_id="Missing Record Study", kind="included", reference_index=0,
        cache_key="v1:test:missing", status="unresolved", resolved_pmid=None, method="",
        candidates=[
            Task2PmidCandidate(method="title_year", candidate_pmid="700", verified=False, reject_reason="stale"),
        ],
        unresolved_reason="no_match_found",
    )
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [row])
    # efetch_record_cache.jsonl left absent -- pmid "700" has no cached record.

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = rtp.reverify_tier_pmids(_settings(), "cc-by", offline=True)

    assert stats["candidates_skipped_missing_record"] == 1
    assert stats["still_unresolved"] == 1
    rows = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert rows[0].status == "unresolved"
    assert rows[0].candidates[0].verified is False
    assert rows[0].candidates[0].reject_reason == "stale"  # left untouched


def test_reverify_row_with_no_matching_reference_is_left_untouched(tmp_path, monkeypatch):
    # No evidence file at all for pmcid "PMC7" -- the reference lookup misses.
    (tmp_path / "task2_evidence").mkdir(parents=True, exist_ok=True)

    row = ReferenceResolution(
        pmcid="PMC7", tier="cc-by", study_id="Ghost Study", kind="included", reference_index=0,
        cache_key="v1:test:ghost", status="unresolved", resolved_pmid=None, method="",
        candidates=[
            Task2PmidCandidate(method="title_year", candidate_pmid="800", verified=False, reject_reason="stale"),
        ],
        unresolved_reason="",
    )
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [row])
    write_jsonl(tmp_path / "efetch_record_cache.jsonl", [ArticleRecord(pmid="800", pub_year=2020, title="X")])
    before = row.model_dump_json()

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = rtp.reverify_tier_pmids(_settings(), "cc-by", offline=True)

    assert stats["rows_skipped_no_reference"] == 1
    assert stats["rows_reverified"] == 0
    rows = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert rows[0].model_dump_json() == before


def test_reverify_backfills_unresolved_reason_for_unclassified_rows(tmp_path, monkeypatch):
    reference = _ref(source="ClinicalTrials.gov", reference_type="", doi=None, embedded_pubmed_raw=None)
    study = _study("Registry Study", "included", [reference])
    _write_evidence(tmp_path, _evidence("PMC8", [study]))

    row = ReferenceResolution(
        pmcid="PMC8", tier="cc-by", study_id="Registry Study", kind="included", reference_index=0,
        cache_key="v1:test:registry", status="unresolved", resolved_pmid=None, method="",
        candidates=[],
        unresolved_reason="",  # pre-P2a row -- never classified
    )
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [row])
    write_jsonl(tmp_path / "efetch_record_cache.jsonl", [])

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = rtp.reverify_tier_pmids(_settings(), "cc-by", offline=True)

    assert stats["still_unresolved"] == 1
    assert stats["still_unresolved_registry_record"] == 1
    rows = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert rows[0].unresolved_reason == "registry_record"


def test_reverify_offline_flag_makes_zero_network_calls(tmp_path, monkeypatch):
    reference = _ref(doi="10.12/offline-check")
    study = _study("Offline Study", "included", [reference])
    _write_evidence(tmp_path, _evidence("PMC9", [study]))

    row = ReferenceResolution(
        pmcid="PMC9", tier="cc-by", study_id="Offline Study", kind="included", reference_index=0,
        cache_key="v1:test:offline", status="unresolved", resolved_pmid=None, method="",
        candidates=[
            Task2PmidCandidate(method="doi", candidate_pmid="900", verified=False, reject_reason="stale"),
        ],
        unresolved_reason="no_match_found",
    )
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [row])
    # efetch_record_cache.jsonl left empty -- pmid "900" is uncached, so a
    # non-offline run would try to prewarm it over the network. BoomSession
    # raises on any .get() call, so a stray network call fails this test.

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = rtp.reverify_tier_pmids(_settings(), "cc-by", session=BoomSession(), offline=True)

    assert stats["record_cache_prewarmed"] == 0
    assert stats["candidates_skipped_missing_record"] == 1


def test_reverify_on_a_duplicated_cache_file_counts_per_reference_and_writes_back_compacted(
    tmp_path, monkeypatch
):
    # Real corpus case (PMID 15748065): a stale candidate rejected under the
    # OLD normalize_title comparison, but this time the cache file was left
    # duplicated by a prior buggy normal-mode run (2026-08-27 incident) --
    # the SAME reference's row appears twice, stale first, current last.
    reference = _ref(
        reference_type="",
        doi=None,
        embedded_pubmed_raw=None,
        authors=["Smith JA"],
        title="Active tuberculosis among Iraqi schoolchildren with positive skin tests",
        pub_year=2020,
    )
    study = _study("TB Study", "included", [reference])
    _write_evidence(tmp_path, _evidence("PMC1", [study]))

    def _row(reject_reason: str) -> ReferenceResolution:
        return ReferenceResolution(
            pmcid="PMC1", tier="cc-by", study_id="TB Study", kind="included", reference_index=0,
            cache_key="v1:test:tb", status="unresolved", resolved_pmid=None, method="",
            candidates=[
                Task2PmidCandidate(
                    method="title_year", candidate_pmid="15748065", verified=False,
                    reject_reason=reject_reason,
                ),
            ],
            unresolved_reason="no_match_found",
        )

    # Two copies of the identical identity -- exactly what append_jsonl-every-
    # run left behind before end-of-run compaction existed.
    write_jsonl(tmp_path / "pmid_resolution_cache.jsonl", [_row("stale"), _row("stale")])
    write_jsonl(
        tmp_path / "efetch_record_cache.jsonl",
        [ArticleRecord(
            pmid="15748065", pub_year=2020, authors=["Smith JA"],
            title="Active tuberculosis among Iraqi schoolchildren with positive skin tests.",
        )],
    )

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = rtp.reverify_tier_pmids(_settings(), "cc-by", offline=True)

    # Counts are per-REFERENCE, not per raw file line -- doubled on disk but
    # a single reference underneath.
    assert stats["rows_read"] == 1
    assert stats["rows_reverified"] == 1
    assert stats["newly_resolved"] == 1
    assert stats["duplicate_rows_dropped"] == 1

    rows = read_jsonl(tmp_path / "pmid_resolution_cache.jsonl", ReferenceResolution)
    assert len(rows) == 1
    assert rows[0].status == "resolved"
    assert rows[0].resolved_pmid == "15748065"


# ---------------------------------------------------------------------------
# resolve_tier_pmids stats / resolve-task2-pmids CLI table: `resolved_<method>`
# keys must be DERIVED from _METHOD_ORDER, not hand-copied (2026-08-27 review
# fix, issue #17 P2 -- `author_journal_search` resolved real references but
# was silently missing from both the stats dict's zero-seeding and the CLI
# table, because both were a hard-coded list of the six methods that existed
# before it). These tests prove the derivation, not just that the current six
# (now seven) methods happen to be listed: each one appends a FAKE method
# onto a monkeypatched copy of _METHOD_ORDER and checks it is picked up
# automatically -- a hand-copied list has no way to grow itself, so it could
# not pass these.
# ---------------------------------------------------------------------------


def test_resolve_tier_pmids_stats_seeds_every_method_order_key_even_with_no_hits(
    tmp_path, monkeypatch
):
    """Zero evidence -> zero references -> the aggregation loop
    (`stats[f"resolved_{row.method}"] = ...`) never runs at all, so every
    `resolved_<method>` key present in the returned stats must come from the
    up-front seeding, not from counting a hit. Proves the seeding is keyed
    off _METHOD_ORDER (rather than a hand-written list) by extending it with
    a method that has never existed in production."""
    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    fake_order = rtp._METHOD_ORDER + ("zz_fake_method",)
    monkeypatch.setattr(rtp, "_METHOD_ORDER", fake_order)

    stats = resolve_tier_pmids(_settings(), "cc-by", session=BoomSession())

    assert stats["references"] == 0
    for method in fake_order:
        # Plain __getitem__, not .get(): a missing key (the pre-fix bug for
        # any method with zero hits) raises KeyError here instead of
        # silently reading as 0-via-default, which is exactly the failure
        # mode this test exists to catch.
        assert stats[f"resolved_{method}"] == 0


def test_reverify_tier_pmids_stats_seeds_every_method_order_key_even_with_no_hits(
    tmp_path, monkeypatch
):
    """Same proof as
    test_resolve_tier_pmids_stats_seeds_every_method_order_key_even_with_no_hits,
    for reverify_tier_pmids' own `newly_resolved_<method>` seeding (the
    "twin" gap the reviewer flagged: identical hand-copied-list pattern,
    same file, currently latent only because nothing outside this module
    reads a per-method `newly_resolved_*` key today). Zero rows on disk ->
    the per-row loop never runs, so every `newly_resolved_<method>` key must
    come from the up-front seeding. Extends _METHOD_ORDER with a method that
    has never existed in production to prove the seeding is derived, not a
    hand-written list that happens to be current."""
    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    fake_order = rtp._METHOD_ORDER + ("zz_fake_method",)
    monkeypatch.setattr(rtp, "_METHOD_ORDER", fake_order)

    stats = rtp.reverify_tier_pmids(_settings(), "cc-by", offline=True)

    assert stats["rows_read"] == 0
    for method in fake_order:
        # Plain __getitem__, not .get(): a missing key raises KeyError here
        # instead of silently reading as 0-via-default.
        assert stats[f"newly_resolved_{method}"] == 0


def test_resolve_tier_pmids_stats_reconcile_with_references_across_real_methods(
    tmp_path, monkeypatch
):
    """End-to-end over four references resolved by four DIFFERENT real
    methods (embedded, doi, title_year, author_journal_search -- the last
    resort method whose omission from the stats dict was the actual review
    finding) plus one genuinely unresolved reference, then asserts the core
    invariant the bug broke silently: summing every _METHOD_ORDER breakdown
    key plus unresolved plus ambiguous reconciles exactly with `references`.
    Before the fix, this sum would UNDERCOUNT by however many references
    resolved via a method missing its seeded key -- here, author_journal_search
    -- because `stats.get(f"resolved_{row.method}", 0) + 1` still creates the
    key on a hit, so the dict itself was never wrong; only a caller that
    assumed a fixed, hand-written key set (the CLI table) silently dropped
    it. Iterating _METHOD_ORDER itself (as this test and the fixed CLI both
    now do) is what makes the sum trustworthy."""
    ref_embedded = _ref(doi=None, embedded_pubmed_raw="700", reference_type="")
    ref_doi = _ref(doi="10.17/e2e", embedded_pubmed_raw=None, reference_type="")

    # title_year resolves this one outright (exact year/author/title match,
    # same shape as test_resolve_reference_title_year_relaxed_when_no_year --
    # the eligible-methods set here is {title_year, title_words,
    # author_journal_search}: reference_type="" and blank volume/pages keep
    # citation_matcher/bibliographic_search out).
    ref_title_year = _ref(
        reference_type="", doi=None, embedded_pubmed_raw=None,
        title="A Trial of Y", pub_year=2019, authors=["Kim JH"],
        source="Journal of Alpha", volume="", pages="",
    )

    # author_journal_search resolves this one: same shape as
    # test_resolve_reference_year_less_strict_author_gate_still_rejects
    # (pub_year=None keeps title_words ineligible -- its cache key requires
    # a pub_year -- so title_year is the only earlier attempt, and it must
    # be scripted to fail so the reference actually falls through to
    # author_journal_search), except this time the author_journal_search
    # ESearch term is scripted to return a candidate that DOES verify.
    ref_author_journal = _ref(
        reference_type="", doi=None, embedded_pubmed_raw=None,
        title="A Trial of Z", pub_year=None, authors=["Mirghafourvand X"],
        source="Australian and New Zealand Journal of Obstetrics and Gynaecology",
        volume="", pages="",
    )

    # Genuinely unresolvable: no identifiers, no source/author -- every
    # method is ineligible, so it costs zero network calls and lands in
    # "unresolved" without ever touching the ScriptedSession's script.
    ref_unresolvable = _ref(
        reference_type="", doi=None, embedded_pubmed_raw=None,
        title="", pub_year=None, authors=[], source="", volume="", pages="",
    )

    evidence = _evidence(
        "PMC20",
        [
            _study("Embedded Study", "included", [ref_embedded]),
            _study("DOI Study", "included", [ref_doi]),
            _study("Title Year Study", "included", [ref_title_year]),
            _study("Author Journal Study", "included", [ref_author_journal]),
            _study("Unresolvable Study", "excluded", [ref_unresolvable]),
        ],
    )
    _write_evidence(tmp_path, evidence)

    title_year_term = '"A Trial of Y"[Title] AND 2019[pdat]'
    title_year_candidate = ArticleRecord(
        pmid="800", pub_year=2019, authors=["Kim JH"], title="A Trial of Y",
    )

    rejected_title_year_term = '"A Trial of Z"[Title]'
    rejected_title_year_candidate = ArticleRecord(
        pmid="810", pub_year=2020, authors=["Jones AB"], title="A Trial of Z",
    )
    author_journal_term = (
        'mirghafourvand[au] AND '
        '"Australian and New Zealand Journal of Obstetrics and Gynaecology"[ta]'
    )
    author_journal_candidate = ArticleRecord(
        pmid="820", pub_year=2020, authors=["Mirghafourvand X"], title="A Trial of Z",
        journal="Australian and New Zealand Journal of Obstetrics and Gynaecology",
    )

    doi_candidate = ArticleRecord(
        pmid="830", doi="10.17/e2e", pub_year=2020, authors=["Other Author"], title="Unrelated Title",
    )

    session = ScriptedSession(
        esearch_by_term={
            '"10.17/e2e"[AID]': ["830"],
            title_year_term: ["800"],
            rejected_title_year_term: ["810"],
            author_journal_term: ["820"],
        },
        efetch_by_pmid={
            "700": ArticleRecord(pmid="700", pub_year=2020, authors=["Smith JA"], title="A Trial of X"),
            "830": doi_candidate,
            "810": rejected_title_year_candidate,
            "800": title_year_candidate,
            "820": author_journal_candidate,
        },
    )

    monkeypatch.setattr(rtp, "tier_paths", lambda tier: _paths(tmp_path))
    stats = resolve_tier_pmids(_settings(), "cc-by", session=session)

    assert stats["references"] == 5
    assert stats["resolved_embedded"] == 1
    assert stats["resolved_doi"] == 1
    assert stats["resolved_title_year"] == 1
    assert stats["resolved_author_journal_search"] == 1
    assert stats["unresolved"] == 1
    assert stats["ambiguous"] == 0

    total_resolved = sum(stats[f"resolved_{method}"] for method in rtp._METHOD_ORDER)
    assert total_resolved + stats["unresolved"] + stats["ambiguous"] == stats["references"]


def test_resolve_task2_pmids_cli_table_derives_columns_from_method_order(
    monkeypatch, tmp_path
):
    """CLI regression test (issue #17 P2 review fix): resolve-task2-pmids's
    table must build one "resolved (<method>)" column per _METHOD_ORDER
    entry, in that tuple's order, and show 0 (never omit the column) for a
    method with no hits this run. Proven by monkeypatching a fake method
    onto the end of _METHOD_ORDER and canned stats where it has zero hits --
    a hard-coded six/seven-column table has no way to grow a column for it,
    and the pre-fix code would have silently dropped whichever method's
    breakdown the table's author never hand-added (as it did for
    author_journal_search)."""
    from typer.testing import CliRunner

    import rich.table as rich_table_module

    from cochrane_bench.cli.main import app

    fake_order = rtp._METHOD_ORDER + ("zz_fake_method",)
    monkeypatch.setattr(rtp, "_METHOD_ORDER", fake_order)

    canned_stats = {
        "references": 11,
        "cache_hits": 0,
        "new_resolutions": 11,
        **{f"resolved_{m}": 0 for m in fake_order},
        "unresolved": 2,
        "ambiguous": 1,
        "record_cache_prewarmed": 0,
    }
    canned_stats["resolved_embedded"] = 3
    canned_stats["resolved_author_journal_search"] = 5
    # zz_fake_method deliberately left at its seeded 0 -- exercises "shown as
    # 0", not "present only when nonzero". Reconciles: 3 + 5 + 2 + 1 == 11.

    monkeypatch.setattr(rtp, "resolve_task2_pmids", lambda *a, **k: {"cc-by": canned_stats})
    monkeypatch.setenv("PUBMED_EMAIL", "test@example.com")

    added_columns: list = []
    added_rows: list = []
    original_add_column = rich_table_module.Table.add_column
    original_add_row = rich_table_module.Table.add_row

    def _record_add_column(self, header="", *args, **kwargs):
        added_columns.append(header)
        return original_add_column(self, header, *args, **kwargs)

    def _record_add_row(self, *renderables, **kwargs):
        added_rows.append(renderables)
        return original_add_row(self, *renderables, **kwargs)

    monkeypatch.setattr(rich_table_module.Table, "add_column", _record_add_column)
    monkeypatch.setattr(rich_table_module.Table, "add_row", _record_add_row)

    runner = CliRunner()
    result = runner.invoke(app, ["resolve-task2-pmids", "--tier", "cc-by"])
    assert result.exit_code == 0, result.output

    expected_columns = (
        ["tier", "references"]
        + [f"resolved ({m})" for m in fake_order]
        + ["unresolved", "ambiguous", "cache hits", "new resolutions"]
    )
    assert added_columns == expected_columns

    assert len(added_rows) == 1
    row = added_rows[0]
    resolved_cells = row[2 : 2 + len(fake_order)]
    assert resolved_cells == tuple(str(canned_stats[f"resolved_{m}"]) for m in fake_order)
    # The never-hit fake method's column is "0", not simply absent from the row.
    assert resolved_cells[-1] == "0"

    total_resolved = sum(canned_stats[f"resolved_{m}"] for m in fake_order)
    assert total_resolved + canned_stats["unresolved"] + canned_stats["ambiguous"] == canned_stats["references"]
