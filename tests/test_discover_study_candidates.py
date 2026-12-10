"""Tests for issue #17 study-level chunk B
(tasks/discover_study_candidates.py): year-free title+author PubMed
candidate discovery for still-unresolved worklist references.

Same fake-``requests.Session`` convention as ``tests/test_resolve_task2_pmids.py``
(no mocking library) -- ``ScriptedSession`` asserts against a pre-registered
script so an unexpected/extra network call fails the test loudly, which is
how the resume/--limit chunk-resumability proofs below work. Fully
offline/synthetic -- no dependency on data/, no real network.
"""

from __future__ import annotations

import pytest

import cochrane_bench.data_io.pubmed_client as pubmed_client_module
import cochrane_bench.tasks.discover_study_candidates as dsc
from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl, write_jsonl
from cochrane_bench.data_io.pubmed_client import EFETCH_URL, ESEARCH_URL
from cochrane_bench.schemas import (
    ArticleRecord,
    ReferenceResolution,
    Task2DiscoveryCandidate,
    Task2DiscoveryRow,
    Task2StudyClosure,
    Task2StudyWorklistEntry,
    Task2WorklistReference,
)
from cochrane_bench.tasks.discover_study_candidates import (
    DISCOVERY_QUERY_VERSION,
    _build_discovery_queries,
    _is_reference_eligible,
    compact_discovery_rows,
    discover_tier_candidates,
)
from cochrane_bench.tasks.resolve_task2_pmids import _title_words_stages

TIER = "cc-by-nc"


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(pubmed_client_module.time, "sleep", lambda _: None)


# ---------------------------------------------------------------------------
# Fixture builders -- mirrors tests/test_process_study_worklist.py's and
# tests/test_resolve_task2_pmids.py's own conventions.
# ---------------------------------------------------------------------------
def _worklist_ref(reference_index: int = 0, **kwargs) -> Task2WorklistReference:
    defaults = dict(
        reference_index=reference_index,
        title="A Trial of Vitamin D",
        authors=["Smith JA"],
        source="Journal of Tests",
        pub_year=2020,
        volume="10",
        issue="2",
        pages="100-110",
        doi=None,
        candidate_pmids=[],
    )
    defaults.update(kwargs)
    return Task2WorklistReference(**defaults)


def _entry(
    study_id: str = "Foo 2020",
    kind: str = "included",
    references=None,
    state: str = "pending",
    pmcid: str = "PMC1",
    stratum: str = "B",
    exclusion_reason: str = "",
    tier: str = TIER,
) -> Task2StudyWorklistEntry:
    return Task2StudyWorklistEntry(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        stratum=stratum,
        exclusion_reason=exclusion_reason,
        references=references if references is not None else [_worklist_ref()],
        state=state,
    )


def _resolution_row(
    pmcid: str = "PMC1",
    study_id: str = "Foo 2020",
    kind: str = "included",
    reference_index: int = 0,
    status: str = "unresolved",
    resolved_pmid=None,
    tier: str = TIER,
) -> ReferenceResolution:
    return ReferenceResolution(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        reference_index=reference_index,
        cache_key=f"v1:test:{pmcid}:{study_id}:{reference_index}",
        status=status,
        resolved_pmid=resolved_pmid,
        unresolved_reason="no_match_found" if status == "unresolved" else "",
    )


def _discovery_row(
    pmcid: str = "PMC1",
    study_id: str = "Foo 2020",
    kind: str = "included",
    reference_index: int = 0,
    outcome: str = "no_hits",
    query_version: int = DISCOVERY_QUERY_VERSION,
    candidates=None,
    tier: str = TIER,
) -> Task2DiscoveryRow:
    return Task2DiscoveryRow(
        pmcid=pmcid,
        tier=tier,
        study_id=study_id,
        kind=kind,
        reference_index=reference_index,
        query_version=query_version,
        searched_on="2026-08-30",
        outcome=outcome,
        queries=["dummy query"],
        candidates=candidates or [],
    )


def _paths(tmp_path) -> dict:
    return {
        "task2_study_worklist": tmp_path / "task2_study_worklist.jsonl",
        "pmid_resolution_cache": tmp_path / "pmid_resolution_cache.jsonl",
        "study_worklist_discovery": tmp_path / "study_worklist_discovery.jsonl",
        "efetch_record_cache": tmp_path / "efetch_record_cache.jsonl",
        # Issue #17 study-level closure (schemas.Task2StudyClosure) --
        # discover_tier_candidates now reads this path unconditionally (see
        # its own closed_keys computation), so every test that fakes
        # discover_study_candidates.tier_paths via this dict needs the key
        # even when the test never writes a closure file itself (read_jsonl
        # returns [] for a path that doesn't exist).
        "task2_study_closure": tmp_path / "task2_study_closure.jsonl",
    }


def _settings() -> Settings:
    return Settings(pubmed_email="test@example.com")


# ---------------------------------------------------------------------------
# Fake requests.Session -- ESearch + EFetch only (this module never calls
# ECitMatch). An unregistered term/pmid raises AssertionError, which is what
# makes "this reference must not be re-queried" provable.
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
    return (
        "<PubmedArticle><MedlineCitation>"
        f"<PMID>{r.pmid}</PMID>"
        "<Article>"
        f"<ArticleTitle>{r.title}</ArticleTitle>"
        f"<Journal><Title>{r.journal}</Title>"
        f"<JournalIssue><PubDate>{year_xml}</PubDate></JournalIssue></Journal>"
        f"<AuthorList>{authors_xml}</AuthorList>"
        "</Article>"
        "</MedlineCitation>"
        f"<PubmedData><ArticleIdList>{doi_xml}</ArticleIdList></PubmedData>"
        "</PubmedArticle>"
    )


class ScriptedSession:
    """``esearch_by_term`` maps an ESearch ``term`` string -> list of PMIDs
    (its length is the ESearch ``count``, e.g. 51 dummy entries simulates an
    over-cap query without any of them actually being paged through).
    ``efetch_by_pmid`` maps a PMID -> the ``ArticleRecord`` EFetch should
    return for it."""

    def __init__(self, esearch_by_term=None, efetch_by_pmid=None):
        self.headers: dict = {}
        self.esearch_by_term = esearch_by_term or {}
        self.efetch_by_pmid = efetch_by_pmid or {}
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
        raise AssertionError(f"unexpected URL {url}")


class BoomSession:
    def __init__(self):
        self.headers: dict = {}

    def get(self, *args, **kwargs):
        raise AssertionError("network should not be hit here")


# ---------------------------------------------------------------------------
# _build_discovery_queries -- no year term, correct shape, reuses
# resolve_task2_pmids._title_words_stages.
# ---------------------------------------------------------------------------
def test_build_discovery_queries_has_no_year_term():
    title = "Influence of glimmer Q enrichment upon lantern shimmer readings"
    queries = _build_discovery_queries(title, "smith")
    assert queries
    for q in queries:
        assert "[pdat]" not in q
        assert "2020" not in q
        assert "smith[Author]" in q


def test_build_discovery_queries_first_is_exact_title_phrase():
    queries = _build_discovery_queries("A Trial of X", "smith")
    assert queries[0] == '"A Trial of X"[Title] AND smith[Author]'


def test_build_discovery_queries_single_short_word_title_has_no_fallback_stage():
    # "X" is 1 char -- below _TITLE_WORDS_MIN_LEN, so _title_words_stages
    # yields no eligible words at all and no fallback stage is issued.
    queries = _build_discovery_queries("X", "smith")
    assert queries == ['"X"[Title] AND smith[Author]']


def test_build_discovery_queries_reuses_title_words_stages():
    title = "Influence of glimmer Q enrichment upon lantern shimmer readings in older adults"
    surname = "jones"
    queries = _build_discovery_queries(title, surname)
    stages = _title_words_stages(title)
    assert len(queries) == 1 + len(stages)
    for stage, q in zip(stages, queries[1:]):
        for word in stage:
            assert f"{word}[Title]" in q
        assert q.endswith(f"{surname}[Author]")


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------
def test_reference_eligible_with_title_and_authors():
    ref = _worklist_ref(title="A Trial of X", authors=["Smith JA"])
    eligible, surname = _is_reference_eligible(ref)
    assert eligible is True
    assert surname == "smith"


def test_reference_not_eligible_empty_title():
    ref = _worklist_ref(title="", authors=["Smith JA"])
    eligible, _ = _is_reference_eligible(ref)
    assert eligible is False


def test_reference_not_eligible_whitespace_only_title():
    ref = _worklist_ref(title="   ", authors=["Smith JA"])
    eligible, _ = _is_reference_eligible(ref)
    assert eligible is False


def test_reference_not_eligible_empty_authors():
    ref = _worklist_ref(title="A Trial of X", authors=[])
    eligible, _ = _is_reference_eligible(ref)
    assert eligible is False


# ---------------------------------------------------------------------------
# compact_discovery_rows -- same-identity last-wins.
# ---------------------------------------------------------------------------
def test_compact_discovery_rows_last_wins():
    old = _discovery_row(outcome="no_hits")
    new = _discovery_row(outcome="candidates_found", candidates=[Task2DiscoveryCandidate(pmid="1")])
    compacted = compact_discovery_rows([old, new])
    assert len(compacted) == 1
    assert compacted[0].outcome == "candidates_found"


def test_compact_discovery_rows_preserves_distinct_identities():
    a = _discovery_row(reference_index=0)
    b = _discovery_row(reference_index=1)
    compacted = compact_discovery_rows([a, b])
    assert len(compacted) == 2


# ---------------------------------------------------------------------------
# _run_discovery_queries -- outcome semantics.
# ---------------------------------------------------------------------------
def test_run_discovery_queries_over_cap_is_query_too_broad():
    ref = _worklist_ref(title="X", authors=["Smith JA"])  # single short-word title -> one query only
    term = '"X"[Title] AND smith[Author]'
    session = ScriptedSession(esearch_by_term={term: [str(i) for i in range(51)]})  # 51 > the 50 cap
    outcome, queries, pmids = dsc._run_discovery_queries(
        ref, "smith", "test@example.com", None, 0.0, session
    )
    assert outcome == "query_too_broad"
    assert queries == [term]
    assert pmids == []


def test_run_discovery_queries_all_stages_zero_is_no_hits():
    ref = _worklist_ref(title="X", authors=["Smith JA"])
    term = '"X"[Title] AND smith[Author]'
    session = ScriptedSession(esearch_by_term={term: []})
    outcome, queries, pmids = dsc._run_discovery_queries(
        ref, "smith", "test@example.com", None, 0.0, session
    )
    assert outcome == "no_hits"
    assert queries == [term]
    assert pmids == []


def test_run_discovery_queries_stops_at_first_stage_with_hits():
    ref = _worklist_ref(title="A Trial of Vitamin D", authors=["Smith JA"])
    exact_term = '"A Trial of Vitamin D"[Title] AND smith[Author]'
    # No scripted response for any title-words fallback term -- if the loop
    # tried one after finding a hit here, ScriptedSession would raise.
    session = ScriptedSession(esearch_by_term={exact_term: ["777"]})
    outcome, queries, pmids = dsc._run_discovery_queries(
        ref, "smith", "test@example.com", None, 0.0, session
    )
    assert outcome == "candidates_found"
    assert queries == [exact_term]
    assert pmids == ["777"]


def test_run_discovery_queries_falls_back_to_title_words_stage_after_zero_hit_exact_phrase():
    ref = _worklist_ref(title="A Trial of Vitamin D", authors=["Smith JA"])
    exact_term = '"A Trial of Vitamin D"[Title] AND smith[Author]'
    stage_terms = _build_discovery_queries("A Trial of Vitamin D", "smith")[1:]
    assert stage_terms  # sanity: this title does have a fallback stage
    session = ScriptedSession(
        esearch_by_term={exact_term: [], stage_terms[0]: ["555"]}
    )
    outcome, queries, pmids = dsc._run_discovery_queries(
        ref, "smith", "test@example.com", None, 0.0, session
    )
    assert outcome == "candidates_found"
    assert queries == [exact_term, stage_terms[0]]
    assert pmids == ["555"]


# ---------------------------------------------------------------------------
# _discover_reference -- verify_candidate wired in as a priority signal only.
# ---------------------------------------------------------------------------
def test_discover_reference_records_accepted_candidate(tmp_path):
    ref = _worklist_ref(title="A Trial of Vitamin D", authors=["Smith JA"], pub_year=2020)
    exact_term = '"A Trial of Vitamin D"[Title] AND smith[Author]'
    record = ArticleRecord(
        pmid="777", title="A Trial of Vitamin D", journal="Journal of Tests", pub_year=2020, authors=["Smith JA"]
    )
    session = ScriptedSession(esearch_by_term={exact_term: ["777"]}, efetch_by_pmid={"777": record})
    record_cache: dict[str, ArticleRecord] = {}
    record_cache_path = tmp_path / "efetch_record_cache.jsonl"

    row = dsc._discover_reference(
        "PMC1", TIER, "Foo 2020", "included", ref, "smith",
        "test@example.com", None, 0.0, 0.0, session, record_cache, record_cache_path,
    )

    assert row.outcome == "candidates_found"
    assert row.candidates == [Task2DiscoveryCandidate(pmid="777", verify_accepted=True, reject_reason="")]
    assert row.query_version == DISCOVERY_QUERY_VERSION
    # Shared record cache is populated AND persisted (double-fetch guard
    # reused unmodified from resolve_task2_pmids._fetch_missing_records).
    assert record_cache["777"] == record
    assert read_jsonl(record_cache_path, ArticleRecord) == [record]


def test_discover_reference_records_rejected_candidate_with_reason(tmp_path):
    ref = _worklist_ref(title="A Trial of Vitamin D", authors=["Smith JA"], pub_year=2020)
    exact_term = '"A Trial of Vitamin D"[Title] AND smith[Author]'
    wrong_record = ArticleRecord(
        pmid="888", title="A Completely Unrelated Study", journal="Other Journal", pub_year=2020, authors=["Jones B"]
    )
    session = ScriptedSession(esearch_by_term={exact_term: ["888"]}, efetch_by_pmid={"888": wrong_record})

    row = dsc._discover_reference(
        "PMC1", TIER, "Foo 2020", "included", ref, "smith",
        "test@example.com", None, 0.0, 0.0, session, {}, tmp_path / "efetch_record_cache.jsonl",
    )

    assert row.outcome == "candidates_found"  # ESearch DID find something -- verify just rejected it
    assert len(row.candidates) == 1
    assert row.candidates[0].pmid == "888"
    assert row.candidates[0].verify_accepted is False
    assert row.candidates[0].reject_reason != ""


def test_discover_reference_no_hits_has_no_candidates(tmp_path):
    ref = _worklist_ref(title="X", authors=["Smith JA"])
    term = '"X"[Title] AND smith[Author]'
    session = ScriptedSession(esearch_by_term={term: []})

    row = dsc._discover_reference(
        "PMC1", TIER, "Foo 2020", "included", ref, "smith",
        "test@example.com", None, 0.0, 0.0, session, {}, tmp_path / "efetch_record_cache.jsonl",
    )

    assert row.outcome == "no_hits"
    assert row.candidates == []


# ---------------------------------------------------------------------------
# discover_tier_candidates -- I/O orchestrator: eligibility, resume, --limit,
# --refresh, and the FileNotFoundError contract.
# ---------------------------------------------------------------------------
def test_discover_tier_candidates_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(dsc, "tier_paths", lambda tier: _paths(tmp_path))
    entry = _entry(
        references=[_worklist_ref(title="A Trial of Vitamin D", authors=["Smith JA"], pub_year=2020)]
    )
    write_jsonl(_paths(tmp_path)["task2_study_worklist"], [entry])
    exact_term = '"A Trial of Vitamin D"[Title] AND smith[Author]'
    record = ArticleRecord(
        pmid="777", title="A Trial of Vitamin D", journal="Journal of Tests", pub_year=2020, authors=["Smith JA"]
    )
    session = ScriptedSession(esearch_by_term={exact_term: ["777"]}, efetch_by_pmid={"777": record})

    stats = discover_tier_candidates(_settings(), TIER, session=session)

    assert stats["eligible_references"] == 1
    assert stats["skipped_already_run"] == 0
    assert stats["candidates_found"] == 1
    assert stats["no_hits"] == 0
    assert stats["query_too_broad"] == 0
    assert stats["candidate_pmids_found"] == 1
    assert stats["verify_accepted"] == 1

    rows = read_jsonl(_paths(tmp_path)["study_worklist_discovery"], Task2DiscoveryRow)
    assert len(rows) == 1
    assert rows[0].outcome == "candidates_found"
    assert rows[0].candidates[0].pmid == "777"
    assert rows[0].candidates[0].verify_accepted is True


def test_discover_tier_candidates_skips_reference_already_resolved(tmp_path, monkeypatch):
    monkeypatch.setattr(dsc, "tier_paths", lambda tier: _paths(tmp_path))
    entry = _entry(references=[_worklist_ref(reference_index=0)])
    write_jsonl(_paths(tmp_path)["task2_study_worklist"], [entry])
    append_jsonl(
        _paths(tmp_path)["pmid_resolution_cache"],
        _resolution_row(reference_index=0, status="resolved", resolved_pmid="999"),
    )

    stats = discover_tier_candidates(_settings(), TIER, session=BoomSession())

    assert stats["eligible_references"] == 0


def test_discover_tier_candidates_skips_studies_in_non_eligible_states(tmp_path, monkeypatch):
    monkeypatch.setattr(dsc, "tier_paths", lambda tier: _paths(tmp_path))
    entry = _entry(state="resolved_same_report")
    write_jsonl(_paths(tmp_path)["task2_study_worklist"], [entry])

    stats = discover_tier_candidates(_settings(), TIER, session=BoomSession())

    assert stats["eligible_references"] == 0


def _closure_row(**overrides):
    base = dict(
        pmcid="PMC1",
        tier=TIER,
        study_id="Foo 2020",
        kind="included",
        reason="no_verified_pmid",
        rationale="Exhausted every known candidate; none matched.",
        search_attestations=["PubMed title phrase", "author + journal"],
        adjudicated_by="reviewer_a",
        adjudicated_on="2026-08-31",
    )
    base.update(overrides)
    return Task2StudyClosure(**base)


def test_discover_tier_candidates_still_searches_closed_study_with_new_work(tmp_path, monkeypatch):
    # 2026-08-31 fix (issue #17 owner review): a CLOSED study
    # (schemas.Task2StudyClosure) must still be SEARCHED when there is new
    # discovery work to do (an unexplored reference, as here) -- a closure
    # is deliberately never folded back into the worklist row's own `state`
    # (see that model's docstring), and `closure_stale`
    # (tasks/task2_study_status.py) can ONLY ever detect a new candidate if
    # discovery is still allowed to surface one for a closed study. Gating
    # discovery on closure (the PREVIOUS, now-removed behavior) would have
    # permanently walled off the one input `closure_stale` depends on.
    monkeypatch.setattr(dsc, "tier_paths", lambda tier: _paths(tmp_path))
    entry = _entry(
        state="pending",
        references=[_worklist_ref(title="A Trial of Vitamin D", authors=["Smith JA"], pub_year=2020)],
    )
    write_jsonl(_paths(tmp_path)["task2_study_worklist"], [entry])
    append_jsonl(_paths(tmp_path)["task2_study_closure"], _closure_row())
    exact_term = '"A Trial of Vitamin D"[Title] AND smith[Author]'
    record = ArticleRecord(
        pmid="777", title="A Trial of Vitamin D", journal="Journal of Tests", pub_year=2020, authors=["Smith JA"]
    )
    session = ScriptedSession(esearch_by_term={exact_term: ["777"]}, efetch_by_pmid={"777": record})

    stats = discover_tier_candidates(_settings(), TIER, session=session)

    assert stats["eligible_references"] == 1
    assert stats["candidates_found"] == 1
    # The operator-visible signal that a closure actually became
    # re-evaluation material this run.
    assert stats["closed_study_references_searched"] == 1

    rows = read_jsonl(_paths(tmp_path)["study_worklist_discovery"], Task2DiscoveryRow)
    assert len(rows) == 1
    assert rows[0].outcome == "candidates_found"


def test_discover_tier_candidates_closed_study_still_respects_normal_resume_rule(
    tmp_path, monkeypatch
):
    # Steady state (same DISCOVERY_QUERY_VERSION, no --refresh): a CLOSED
    # study's already-tried reference is skipped by the exact SAME
    # per-reference resume rule that skips an OPEN study's already-tried
    # reference -- there is no closure-specific skip any more (see the
    # previous test). BoomSession proves no network call happens.
    monkeypatch.setattr(dsc, "tier_paths", lambda tier: _paths(tmp_path))
    entry = _entry(state="pending", references=[_worklist_ref(reference_index=0)])
    write_jsonl(_paths(tmp_path)["task2_study_worklist"], [entry])
    append_jsonl(_paths(tmp_path)["task2_study_closure"], _closure_row())
    append_jsonl(
        _paths(tmp_path)["study_worklist_discovery"],
        _discovery_row(reference_index=0, outcome="no_hits", query_version=DISCOVERY_QUERY_VERSION),
    )

    stats = discover_tier_candidates(_settings(), TIER, session=BoomSession())

    assert stats["eligible_references"] == 1
    assert stats["skipped_already_run"] == 1
    assert stats["closed_study_references_searched"] == 0
    # The pre-existing row is left exactly as it was -- nothing appended.
    rows = read_jsonl(_paths(tmp_path)["study_worklist_discovery"], Task2DiscoveryRow)
    assert len(rows) == 1


def test_discover_tier_candidates_resume_skips_already_run_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(dsc, "tier_paths", lambda tier: _paths(tmp_path))
    entry = _entry(references=[_worklist_ref(reference_index=0)])
    write_jsonl(_paths(tmp_path)["task2_study_worklist"], [entry])
    append_jsonl(
        _paths(tmp_path)["study_worklist_discovery"],
        _discovery_row(reference_index=0, outcome="no_hits", query_version=DISCOVERY_QUERY_VERSION),
    )

    stats = discover_tier_candidates(_settings(), TIER, session=BoomSession())

    assert stats["eligible_references"] == 1
    assert stats["skipped_already_run"] == 1
    # The pre-existing row is left exactly as it was -- nothing appended.
    rows = read_jsonl(_paths(tmp_path)["study_worklist_discovery"], Task2DiscoveryRow)
    assert len(rows) == 1


def test_discover_tier_candidates_stale_query_version_is_not_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(dsc, "tier_paths", lambda tier: _paths(tmp_path))
    # title="X" has no eligible title-word fallback stage (see
    # test_build_discovery_queries_single_short_word_title_has_no_fallback_stage),
    # so a scripted 0-hit exact-phrase response is the WHOLE story here -- no
    # further, unscripted fallback query gets issued.
    ref = _worklist_ref(reference_index=0, title="X", authors=["Smith JA"], pub_year=2020)
    entry = _entry(references=[ref])
    write_jsonl(_paths(tmp_path)["task2_study_worklist"], [entry])
    append_jsonl(
        _paths(tmp_path)["study_worklist_discovery"],
        _discovery_row(reference_index=0, outcome="no_hits", query_version=DISCOVERY_QUERY_VERSION - 1),
    )
    exact_term = '"X"[Title] AND smith[Author]'
    session = ScriptedSession(esearch_by_term={exact_term: []})

    stats = discover_tier_candidates(_settings(), TIER, session=session)

    assert stats["skipped_already_run"] == 0
    assert stats["no_hits"] == 1


def test_discover_tier_candidates_refresh_reruns_existing_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(dsc, "tier_paths", lambda tier: _paths(tmp_path))
    ref = _worklist_ref(reference_index=0, title="X", authors=["Smith JA"], pub_year=2020)
    entry = _entry(references=[ref])
    write_jsonl(_paths(tmp_path)["task2_study_worklist"], [entry])
    append_jsonl(
        _paths(tmp_path)["study_worklist_discovery"],
        _discovery_row(reference_index=0, outcome="no_hits", query_version=DISCOVERY_QUERY_VERSION),
    )
    exact_term = '"X"[Title] AND smith[Author]'
    session = ScriptedSession(esearch_by_term={exact_term: []})

    stats = discover_tier_candidates(_settings(), TIER, session=session, refresh=True)

    assert stats["skipped_already_run"] == 0
    assert stats["no_hits"] == 1
    rows = read_jsonl(_paths(tmp_path)["study_worklist_discovery"], Task2DiscoveryRow)
    assert len(rows) == 2  # appended, not replaced -- the reader compacts
    compacted = compact_discovery_rows(rows)
    assert len(compacted) == 1


def test_discover_tier_candidates_limit_is_chunk_resumable(tmp_path, monkeypatch):
    monkeypatch.setattr(dsc, "tier_paths", lambda tier: _paths(tmp_path))
    # title="X" (no fallback stage -- see the note in
    # test_discover_tier_candidates_stale_query_version_is_not_skipped) keeps
    # each reference's discovery down to exactly one ESearch term, so the
    # scripts below fully account for every call either session may see.
    ref_a = _worklist_ref(reference_index=0, title="X", authors=["Alphason AA"], pub_year=2019)
    ref_b = _worklist_ref(reference_index=0, title="X", authors=["Betason BB"], pub_year=2021)
    entry_a = _entry(pmcid="PMC1", study_id="A", references=[ref_a])
    entry_b = _entry(pmcid="PMC2", study_id="B", references=[ref_b])
    write_jsonl(_paths(tmp_path)["task2_study_worklist"], [entry_a, entry_b])

    term_a = '"X"[Title] AND alphason[Author]'
    term_b = '"X"[Title] AND betason[Author]'

    session1 = ScriptedSession(esearch_by_term={term_a: []})
    stats1 = discover_tier_candidates(_settings(), TIER, session=session1, limit=1)
    assert stats1["eligible_references"] == 2
    assert stats1["no_hits"] == 1  # only ref_a attempted this run

    rows_after_first = read_jsonl(_paths(tmp_path)["study_worklist_discovery"], Task2DiscoveryRow)
    assert len(rows_after_first) == 1
    assert rows_after_first[0].study_id == "A"

    # session2 is NOT scripted for term_a -- if ref_a were re-attempted here,
    # ScriptedSession would raise AssertionError.
    session2 = ScriptedSession(esearch_by_term={term_b: []})
    stats2 = discover_tier_candidates(_settings(), TIER, session=session2)
    assert stats2["skipped_already_run"] == 1  # ref_a, via resume
    assert stats2["no_hits"] == 1  # ref_b, newly attempted

    rows_after_second = read_jsonl(_paths(tmp_path)["study_worklist_discovery"], Task2DiscoveryRow)
    assert len(rows_after_second) == 2


def test_discover_tier_candidates_raises_if_worklist_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(dsc, "tier_paths", lambda tier: _paths(tmp_path))
    with pytest.raises(FileNotFoundError, match="build-task2-study-worklist"):
        discover_tier_candidates(_settings(), TIER, session=BoomSession())
