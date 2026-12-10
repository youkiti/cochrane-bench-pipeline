"""End-to-end pipeline test with the network stubbed out.

Exercises enumerate -> fetch/parse -> build-gold entirely offline via injected
fake fetch functions, and asserts the cc-by / cc-by-nc separation invariant.
"""

from pathlib import Path

import pytest

from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.build_corpus import build_corpus, load_parsed_reviews
from cochrane_bench.corpus.enumerate_corpus import enumerate_corpus
from cochrane_bench.corpus.manifest import read_jsonl, read_manifest
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import OaRecord, Task1Gold, Task2Gold, Task3Gold
from cochrane_bench.tasks.build_gold import build_gold

FIXTURES = Path(__file__).parent / "fixtures"

_NC_XML = """<article article-type="research-article"><front><article-meta>
  <article-id pub-id-type="pmcid">PMC13329900</article-id>
  <title-group><article-title>NC review of X (Review)</article-title></title-group>
  <pub-date><year>2025</year></pub-date></article-meta></front>
<body>
  <sec><title>Criteria for considering studies for this review</title>
    <sec><title>Types of studies</title><p>RCTs.</p></sec></sec>
  <ref-list><title>References to studies included in this review</title>
    <ref-list><title>Nc Study 2022 {published data only}</title>
      <ref><mixed-citation>Nc.<pub-id pub-id-type="pmid">11112222</pub-id></mixed-citation></ref>
    </ref-list></ref-list>
</body></article>"""

# A third NC record, structurally an unexecuted *protocol* (no included
# studies, no Characteristics tables -- correct for a protocol, since the
# studies haven't been run yet). The abstract boilerplate is the parser's
# only reliable protocol signal (see cochrane_xml.py's
# `_PROTOCOL_ABSTRACT_RE`), so it must be reproduced verbatim.
_NC_PROTOCOL_XML = """<article article-type="systematic-review"><front><article-meta>
  <article-id pub-id-type="pmcid">PMC14000000</article-id>
  <title-group><article-title>Protocol for a review of Y</article-title></title-group>
  <abstract><p>This is a protocol for a Cochrane Review.</p></abstract>
  <pub-date><year>2025</year></pub-date></article-meta></front>
<body>
  <sec><title>Criteria for considering studies for this review</title>
    <sec><title>Types of studies</title><p>RCTs.</p></sec></sec>
</body></article>"""


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture
def settings():
    return Settings(pubmed_email="test@example.com")


def _fake_search(**kwargs):
    return ["12994130", "13329900"]


def _fake_confirm(pmcid, **kwargs):
    if pmcid == "PMC12994130":
        return OaRecord(
            pmcid="PMC12994130",
            license="CC BY",
            tier="cc-by",
            citation="CDSR 2026; CD015882",
            cochrane_id="CD015882",
        )
    if pmcid == "PMC13329900":
        return OaRecord(
            pmcid="PMC13329900",
            license="CC BY-NC",
            tier="cc-by-nc",
            citation="CDSR 2025; CD016000",
            cochrane_id="CD016000",
        )
    return None


def _fake_fetch(pmcid, **kwargs):
    if pmcid == "PMC12994130":
        return (FIXTURES / "review_sample.xml").read_text(encoding="utf-8")
    if pmcid == "PMC13329900":
        return _NC_XML
    raise AssertionError(f"unexpected fetch for {pmcid}")


def test_full_pipeline_and_tier_separation(data_root, settings, empty_task1_corrections):
    # --- Phase A: enumerate ---
    counts = enumerate_corpus(
        settings, tier="all", search_fn=_fake_search, confirm_fn=_fake_confirm
    )
    assert counts == {"cc-by": 1, "cc-by-nc": 1}

    by_manifest = read_manifest(tier_paths("cc-by")["manifest"])
    nc_manifest = read_manifest(tier_paths("cc-by-nc")["manifest"])
    assert [e.pmcid for e in by_manifest] == ["PMC12994130"]
    assert [e.pmcid for e in nc_manifest] == ["PMC13329900"]
    # every manifest entry's tier matches its file
    assert all(e.tier == "cc-by" for e in by_manifest)
    assert all(e.tier == "cc-by-nc" for e in nc_manifest)

    # --- Phase B+C: fetch + parse ---
    stats = build_corpus(settings, tier="all", fetch_fn=_fake_fetch)
    assert stats["cc-by"]["parsed"] == 1
    assert stats["cc-by-nc"]["parsed"] == 1

    by_reviews = load_parsed_reviews("cc-by")
    assert by_reviews[0].tier == "cc-by"
    assert by_reviews[0].license == "CC BY"
    assert by_reviews[0].cochrane_id == "CD015882"

    # --- Phase D: gold ---
    gold_counts = build_gold(tier="all")
    assert gold_counts["cc-by"]["task2"] == 1

    by_task2 = read_jsonl(tier_paths("cc-by")["gold"] / "task2_search_screen.jsonl", Task2Gold)
    nc_task2 = read_jsonl(tier_paths("cc-by-nc")["gold"] / "task2_search_screen.jsonl", Task2Gold)

    # THE invariant: no NC PMID/PMCID may appear anywhere in the BY gold.
    by_pmids = {p for g in by_task2 for p in g.included_pmids}
    assert "11112222" not in by_pmids
    assert all(g.tier == "cc-by" for g in by_task2)
    assert all(g.pmcid != "PMC13329900" for g in by_task2)
    assert nc_task2[0].included_pmids == ["11112222"]
    assert all(g.tier == "cc-by-nc" for g in nc_task2)


def test_full_pipeline_excludes_nc_protocol_from_gold(data_root, settings, empty_task1_corrections):
    """Extends the tier-separation invariant above with corpus/policy.py's
    tier-scoped exclusion (owner decision 2026-08-13): the run enumerates,
    fetches, and parses an NC protocol exactly like any other review (Phase
    A-C are untouched by the policy -- PMC14000000 lands in
    `data/interim/cc-by-nc/parsed/` same as the others), but build-gold
    (Phase D) must drop it before Task 1 is built.

    Before this change, `build_gold_for_tier` only skipped
    `protocol`/`overview` for Task 2/3 and still emitted a Task 1 row for
    every protocol regardless of tier -- so `task1_pmcids` below would have
    included "PMC14000000" and `gold_counts["cc-by-nc"]` would have no
    `policy_excluded` key at all (KeyError). Both assertions FAIL against
    pre-change code.
    """

    def _search(**kwargs):
        return ["12994130", "13329900", "14000000"]

    def _confirm(pmcid, **kwargs):
        if pmcid == "PMC14000000":
            return OaRecord(
                pmcid="PMC14000000",
                license="CC BY-NC",
                tier="cc-by-nc",
                citation="CDSR 2025; CD016100",
                cochrane_id="CD016100",
            )
        return _fake_confirm(pmcid, **kwargs)

    def _fetch(pmcid, **kwargs):
        if pmcid == "PMC14000000":
            return _NC_PROTOCOL_XML
        return _fake_fetch(pmcid, **kwargs)

    enumerate_corpus(settings, tier="all", search_fn=_search, confirm_fn=_confirm)
    build_corpus(settings, tier="all", fetch_fn=_fetch)

    # Sanity check: Phase C classified it as a protocol, same as the real
    # parser would -- otherwise this test would be exercising the wrong path.
    nc_article_types = {r.pmcid: r.article_type for r in load_parsed_reviews("cc-by-nc")}
    assert nc_article_types["PMC14000000"] == "protocol"

    gold_counts = build_gold(tier="all")
    assert gold_counts["cc-by-nc"]["policy_excluded"] == 1
    assert gold_counts["cc-by"]["policy_excluded"] == 0

    nc_task1_pmcids = {
        g.pmcid
        for g in read_jsonl(tier_paths("cc-by-nc")["gold"] / "task1_protocol.jsonl", Task1Gold)
    }
    assert "PMC14000000" not in nc_task1_pmcids
    # The other NC review (a systematic-review, not a protocol) is unaffected.
    assert "PMC13329900" in nc_task1_pmcids


def test_resume_skips_existing(data_root, settings):
    enumerate_corpus(settings, tier="cc-by", search_fn=_fake_search, confirm_fn=_fake_confirm)
    build_corpus(settings, tier="cc-by", fetch_fn=_fake_fetch)

    # second fetch run with a fetch_fn that would explode if called
    def _boom(pmcid, **kwargs):
        raise AssertionError("fetch_fn should not be called on resume")

    stats = build_corpus(settings, tier="cc-by", resume=True, fetch_fn=_boom)
    assert stats["cc-by"]["fetched"] == 0
    assert stats["cc-by"]["parsed"] == 0  # already parsed, skipped


def test_enumerate_resume_dedups(data_root, settings):
    c1 = enumerate_corpus(settings, tier="cc-by", search_fn=_fake_search, confirm_fn=_fake_confirm)
    assert c1["cc-by"] == 1
    c2 = enumerate_corpus(settings, tier="cc-by", search_fn=_fake_search, confirm_fn=_fake_confirm)
    assert c2["cc-by"] == 0  # already in manifest
    assert len(read_manifest(tier_paths("cc-by")["manifest"])) == 1
