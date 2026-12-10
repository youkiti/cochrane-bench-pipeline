"""Tests for `eval/quality.py::quality_report`'s tier-scoped corpus policy
handling (corpus/policy.py: protocols are excluded from the benchmark
corpus in both tiers -- cc-by-nc since 2026-08-13, cc-by since 2026-09-15).
Mirrors how owner-excluded (`article_type == "excluded"`) reviews are
already tested: dropped from every coverage/warning count, but listed
separately so the exclusion stays visible.

Offline, synthetic ReviewDocuments written directly under a tmp
COCHRANE_BENCH_DATA_ROOT (same pattern as tests/test_build_gold.py /
tests/test_audit_worklist.py) -- no dependency on the real data/ tree.
"""

from __future__ import annotations

import pytest

from cochrane_bench.eval.quality import quality_report
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import ReviewDocument


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


def _write_review(
    tier: str, pmcid: str, article_type: str, parse_warnings: list[str] | None = None
) -> None:
    parsed_dir = tier_paths(tier)["parsed"]
    parsed_dir.mkdir(parents=True, exist_ok=True)
    review = ReviewDocument(
        pmcid=pmcid,
        tier=tier,
        article_type=article_type,
        parse_warnings=list(parse_warnings or []),
    )
    (parsed_dir / f"{pmcid}.json").write_text(review.model_dump_json(), encoding="utf-8")


def test_nc_protocol_appears_in_policy_excluded_not_in_coverage(data_root):
    """Before this change, quality_report had no policy filter at all: the
    protocol below would have been counted in coverage["total"] (2, not 1)
    and coverage["protocols"] (1, not 0), and report["policy_excluded"]
    wouldn't exist (KeyError). Every assertion here would FAIL against
    pre-change code."""
    _write_review("cc-by-nc", "PMC1", "protocol")
    _write_review("cc-by-nc", "PMC2", "systematic-review")

    report = quality_report("cc-by-nc")

    assert report["policy_excluded"] == [{"pmcid": "PMC1", "article_type": "protocol"}]
    assert report["coverage"]["total"] == 1
    assert report["coverage"]["protocols"] == 0
    assert report["coverage"]["policy_excluded"] == 1
    # The kept systematic-review must still be counted -- policy-excluded
    # only removes the protocol, not the rest of the tier.
    assert report["coverage"]["with_warnings"] == 0


def test_by_protocol_is_policy_excluded(data_root):
    """Owner decision 2026-09-15: the cc-by tier's protocol is excluded from
    the corpus too (corpus/policy.py's cc-by entry now includes "protocol",
    matching cc-by-nc) -- mirrors
    test_nc_protocol_appears_in_policy_excluded_not_in_coverage above."""
    _write_review("cc-by", "PMC3", "protocol")
    _write_review("cc-by", "PMC4", "systematic-review")

    report = quality_report("cc-by")

    assert report["policy_excluded"] == [{"pmcid": "PMC3", "article_type": "protocol"}]
    assert report["coverage"]["total"] == 1
    assert report["coverage"]["protocols"] == 0
    assert report["coverage"]["policy_excluded"] == 1


def test_policy_excluded_list_sorted_by_pmcid(data_root):
    _write_review("cc-by-nc", "PMC9", "protocol")
    _write_review("cc-by-nc", "PMC2", "protocol")
    _write_review("cc-by-nc", "PMC5", "protocol")

    report = quality_report("cc-by-nc")

    assert [row["pmcid"] for row in report["policy_excluded"]] == ["PMC2", "PMC5", "PMC9"]


def test_search_unpublished_bucket_is_informative(data_root):
    """Issue #11, part A3: `search-unpublished:` records that the XML
    genuinely carries no search-strategy appendix/sec/table at all -- a
    provenance note, not an actionable parser gap (unlike `search:`, which
    means a candidate structure was found but couldn't be parsed) -- so it
    must land in `informative_warning_buckets`, not `actionable_warning_buckets`."""
    _write_review(
        "cc-by",
        "PMC4",
        "systematic-review",
        parse_warnings=[
            "search-unpublished: no search-strategy appendix or table in the XML"
        ],
    )

    report = quality_report("cc-by")

    assert report["informative_warning_buckets"].get("search-unpublished") == 1
    assert "search-unpublished" not in report["actionable_warning_buckets"]
