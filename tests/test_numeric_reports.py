"""Fake-session tests of report linking, local fetches and downstream inputs."""

import hashlib
import json
import logging

import pytest
import requests
from typer.testing import CliRunner

from cochrane_bench.cli.main import app
from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl
from cochrane_bench.data_io.pmc_cloud_client import S3_BASE_URL
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import NumericGoldRow, NumericReport, NumericReportCacheRow, NumericReportLink
from cochrane_bench.tasks.build_gold import GOLD_FILES
from cochrane_bench.tasks.numeric_fulltexts import fetch_numeric_fulltexts
from cochrane_bench.tasks.numeric_gold import write_numeric_summary
from cochrane_bench.tasks.numeric_report_links import (
    ELINK_URL, fetch_report_metadata, link_numeric_reports, parse_elink, rebuild_numeric_report_links,
)
from cochrane_bench.tasks.numeric_tasks import build_numeric_tasks, safe_study_filename
from cochrane_bench.tasks import numeric_fulltexts, numeric_report_links


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    monkeypatch.setattr(numeric_report_links, "RETRY_BACKOFF_BASE", 0)
    monkeypatch.setattr(numeric_fulltexts, "RETRY_BACKOFF_BASE", 0)
    monkeypatch.setattr(numeric_report_links.time, "sleep", lambda _: None)


class Response:
    def __init__(self, payload=None, text="", content=b"", status_code=200):
        self.payload, self.text, self.content = payload, text, content
        self.status_code = status_code

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


class Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        assert self.responses, "unexpected network call"
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def settings():
    return Settings(pubmed_email="test@example.invalid", pubmed_api_key="fake", api_delay=0, _env_file=None)


def listing(pmcid=None):
    prefix = f"<CommonPrefixes><Prefix>{pmcid}.1/</Prefix></CommonPrefixes>" if pmcid else ""
    return Response(text='<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                    f"{prefix}<IsTruncated>false</IsTruncated></ListBucketResult>")


def report(pmid="1", pmcid="PMC10", oa=True):
    md5 = hashlib.md5(b"content").hexdigest()
    return NumericReport(
        pmid=pmid, pmcid=pmcid, is_pmc_openaccess=oa, license="CC BY-NC",
        xml_url=f"s3://pmc-oa-opendata/{pmcid}.1/{pmcid}.1.xml?md5={md5}",
        pdf_url=f"s3://pmc-oa-opendata/{pmcid}.1/{pmcid}.1.pdf?md5={md5}",
        xml_md5=md5, pdf_md5=md5,
    )


def metadata(pmid="1", pmcid="PMC10"):
    r = report(pmid, pmcid)
    return Response(payload={"pmcid": pmcid, "pmid": int(pmid), "version": 1,
                             "is_pmc_openaccess": True, "license_code": r.license,
                             "xml_url": r.xml_url, "pdf_url": r.pdf_url})


def numeric_row(study="Example", pmids=None, row_id="row1", **changes):
    values = dict(pmcid="PMC100", tier="cc-by", license="CC BY", row_id=row_id,
                  study_id=study, study=study, study_join="pmid", pmids=pmids or ["1"],
                  data_type="dichotomous", analysis_number="1", analysis_name="Outcome",
                  experimental_group_label="Treatment", control_group_label="Control",
                  values={"experimental_cases": "2", "experimental_n": "20", "control_cases": "1", "control_n": "30"})
    values.update(changes)
    return NumericGoldRow(**values)


def seed(monkeypatch, tmp_path, rows=None):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    paths = tier_paths("cc-by")
    write_jsonl(paths["gold"] / GOLD_FILES["task3_numeric"], rows or [numeric_row(pmids=["1", "2", "3"])])
    return paths


def test_elink_pairs_and_negatives():
    assert parse_elink({"linksets": [
        {"ids": ["2"]}, {"ids": ["1"], "linksetdbs": [
            {"linkname": "pubmed_other", "links": ["999"]},
            {"linkname": "pubmed_pmc", "links": ["11", "10"]}]},
        {"ids": ["3"], "linksetdbs": [{"linkname": "other", "links": ["9"]}]},
    ]}, ["1", "2", "3"]) == {"1": ["PMC10", "PMC11"], "2": [], "3": []}
    with pytest.raises(ValueError):
        parse_elink({"linksets": [{"ids": ["1", "2"]}]}, ["1", "2"])
    with pytest.raises(ValueError):
        parse_elink({"error": "failure"}, ["1"])


def test_s3_metadata_and_missing_prefix():
    sess = Session([listing("PMC10"), metadata()])
    assert fetch_report_metadata("1", "PMC10", sess) == report()
    assert sess.calls[1][0] == f"{S3_BASE_URL}/PMC10.1/PMC10.1.json"
    missing = fetch_report_metadata("2", "PMC20", Session([listing()]))
    assert not missing.is_pmc_openaccess and missing.license == "" and missing.xml_url == ""


def test_link_cache_resume_and_offline_projection(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path)
    sess = Session([Response(payload={"linksets": [
        {"ids": ["2"]}, {"ids": ["1"], "linksetdbs": [{"linkname": "pubmed_pmc", "links": ["10", "11"]}]},
        {"ids": ["3"], "linksetdbs": [{"linkname": "pubmed_pmc", "links": ["30"]}]},
    ]}), listing("PMC10"), metadata(), listing("PMC11"), metadata("1", "PMC11"), listing()])
    counts = link_numeric_reports("cc-by", settings(), sess)
    assert counts.model_dump() == {"expected": 3, "fetched": 3, "cached": 0, "failed": 0}
    url, params = sess.calls[0]
    assert url == ELINK_URL
    assert [value for key, value in params if key == "id"] == ["1", "2", "3"]
    assert ("email", "test@example.invalid") in params and ("api_key", "fake") in params
    cache = read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow)
    assert [r.pmid for r in cache] == ["1", "2", "3"]
    assert cache[0].multiple_pmcids and cache[1].reports == []
    assert cache[2].reports[0].is_pmc_openaccess is False
    links = read_jsonl(paths["numeric_report_links"], NumericReportLink)
    assert links[0].multiple_pmcids_pmids == ["1"]
    assert links[0].unresolved_pmids == []
    first = paths["numeric_report_links"].read_bytes()
    assert link_numeric_reports("cc-by", settings(), Session([])).cached == 3
    rebuild_numeric_report_links("cc-by")
    assert paths["numeric_report_links"].read_bytes() == first
    summary = write_numeric_summary("cc-by")
    assert summary.pairs_with_pmc_report == summary.pairs_with_oa_report == summary.rows_of_oa_linked_studies == 1
    assert summary.pmids_total == 3 and summary.pmids_unresolved == 0
    assert summary.pmids_with_pmc_report == 2 and summary.pmids_with_oa_report == 1
    assert summary.pmc_reports_distinct == 3 and summary.oa_reports_distinct == 2


def test_failed_batch_is_retryable_and_other_batch_continues(monkeypatch, tmp_path):
    pmids = [str(n) for n in range(201)]
    paths = seed(monkeypatch, tmp_path, [numeric_row(pmids=pmids)])
    bad = sorted(pmids)[0]
    sess = RequestFailsFor({bad})
    counts = link_numeric_reports("cc-by", settings(), sess)
    assert counts.failed == 1 and counts.fetched == 200
    assert all(len(ids) <= numeric_report_links.ELINK_BATCH_SIZE for ids in sess.batches())
    cached = [r.pmid for r in read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow)]
    assert cached == sorted(p for p in pmids if p != bad)
    retry = Session([Response(payload={"linksets": [{"ids": [bad]}]})])
    assert link_numeric_reports("cc-by", settings(), retry).fetched == 1
    assert [p for k, p in retry.calls[0][1] if k == "id"] == [bad]


class RequestFailsFor(Session):
    """Answers every PMID with an empty linkset, but breaks any request that asks for a bad one."""

    def __init__(self, bad, error=requests.exceptions.ChunkedEncodingError("synthetic")):
        super().__init__([])
        self.bad, self.error = set(bad), error

    def batches(self):
        return [[p for k, p in params if k == "id"] for _, params in self.calls]

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        ids = [p for k, p in params if k == "id"]
        if self.bad & set(ids):
            raise self.error
        return Response(payload={"linksets": [{"ids": [p]} for p in ids]})


def test_elink_requests_are_batched_by_fifty(monkeypatch, tmp_path):
    pmids = [str(n) for n in range(100)]
    seed(monkeypatch, tmp_path, [numeric_row(pmids=pmids)])
    sess = RequestFailsFor(set())
    counts = link_numeric_reports("cc-by", settings(), sess)
    assert numeric_report_links.ELINK_BATCH_SIZE == 50
    assert [len(ids) for ids in sess.batches()] == [50, 50]
    assert counts.fetched == 100 and counts.failed == 0


def test_elink_chunked_encoding_error_is_bisected(monkeypatch, tmp_path, caplog):
    pmids = ["1", "2", "3", "4", "5"]
    paths = seed(monkeypatch, tmp_path, [numeric_row(pmids=pmids)])
    sess = RequestFailsFor({"3"})
    counts = link_numeric_reports("cc-by", settings(), sess)
    assert counts.fetched == 4 and counts.failed == 1
    assert [r.pmid for r in read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow)] == ["1", "2", "4", "5"]
    assert ["3"] in sess.batches() and ["1", "2"] in sess.batches()
    assert "ELink failed for PMID 3: ChunkedEncodingError" in caplog.text
    assert "omitted" not in caplog.text


def test_elink_outage_stops_after_consecutive_transport_failures(monkeypatch, tmp_path, caplog):
    pmids = [f"{n:03d}" for n in range(120)]
    paths = seed(monkeypatch, tmp_path, [numeric_row(pmids=pmids)])
    sess = RequestFailsFor(set(pmids))
    counts = link_numeric_reports("cc-by", settings(), sess)
    # each request is attempted RETRY_MAX_ATTEMPTS times by the retry helper
    attempts = sess.batches()
    assert len(attempts) == 3 * numeric_report_links.RETRY_MAX_ATTEMPTS
    batches = [attempts[i] for i in range(0, len(attempts), numeric_report_links.RETRY_MAX_ATTEMPTS)]
    assert numeric_report_links.ELINK_MAX_CONSECUTIVE_TRANSPORT_FAILURES == 3
    assert [len(b) for b in batches] == [50, 25, 25]
    assert len({tuple(b) for b in batches}) == 3
    assert counts.failed == 120 and counts.fetched == 0
    assert read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow) == []
    assert caplog.text.count("ELink requests stopped after 3 consecutive transport failures") == 1
    assert "120 PMIDs left unresolved" in caplog.text
    assert "omitted" not in caplog.text and "ELink failed for PMID" not in caplog.text


def test_elink_stop_keeps_earlier_work_and_refresh(monkeypatch, tmp_path):
    pmids = [f"{n:03d}" for n in range(60)]
    paths = seed(monkeypatch, tmp_path, [numeric_row(pmids=pmids)])
    sess = RequestFailsFor(set(pmids[50:]))
    counts = link_numeric_reports("cc-by", settings(), sess)
    assert counts.fetched == 50 and counts.failed == 10
    cached = [r.pmid for r in read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow)]
    assert cached == pmids[:50]


@pytest.mark.parametrize("command, target, failed, exit_code", [
    ("link-numeric-reports", "cochrane_bench.tasks.numeric_report_links.link_numeric_reports", 1, 1),
    ("link-numeric-reports", "cochrane_bench.tasks.numeric_report_links.link_numeric_reports", 0, 0),
    ("fetch-numeric-fulltexts", "cochrane_bench.tasks.numeric_fulltexts.fetch_numeric_fulltexts", 2, 1),
    ("fetch-numeric-fulltexts", "cochrane_bench.tasks.numeric_fulltexts.fetch_numeric_fulltexts", 0, 0),
])
def test_network_stage_exit_code_reports_failures(monkeypatch, tmp_path, command, target, failed, exit_code):
    from cochrane_bench.schemas import NumericStageCounts

    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("PUBMED_EMAIL", "test@example.invalid")
    seen = []

    def fake(tier, settings, *args, **kwargs):
        seen.append(tier)
        # only the first tier fails: later tiers must still be processed
        return NumericStageCounts(expected=1, failed=failed if tier == "cc-by" else 0)

    monkeypatch.setattr(target, fake)
    result = CliRunner().invoke(app, [command, "--tier", "all"])
    assert seen == ["cc-by", "cc-by-nc"]
    assert result.exit_code == exit_code, result.output


def test_missing_linkset_and_metadata_failure_are_not_negative(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path)
    sess = Session([Response(payload={"linksets": [
        {"ids": ["1"]}, {"ids": ["2"], "linksetdbs": [{"linkname": "pubmed_pmc", "links": ["20"]}]}]}),
        requests.ConnectionError("metadata unavailable")])
    counts = link_numeric_reports("cc-by", settings(), sess)
    assert counts.fetched == 1 and counts.failed == 2
    assert [r.pmid for r in read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow)] == ["1"]
    assert read_jsonl(paths["numeric_report_links"], NumericReportLink)[0].unresolved_pmids == ["2", "3"]


def seed_links(paths, reports=None):
    write_jsonl(paths["numeric_report_links"], [NumericReportLink(
        pmcid="PMC100", tier="cc-by", license="CC BY", study_id="Example", pmids=["1"],
        reports=reports if reports is not None else [report()])])


def test_fulltext_md5_rejection_and_resume(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path)
    seed_links(paths)
    first = fetch_numeric_fulltexts("cc-by", settings(), Session([
        Response(content=b"wrong"), Response(content=b"content"), Response(content=b"content")]))
    assert first.model_dump() == {"expected": 2, "fetched": 2, "cached": 0, "failed": 0}
    directory = paths["included_fulltext"] / "PMC10"
    assert (directory / "PMC10.1.xml").read_bytes() == b"content"
    assert not list(directory.glob("*.part"))
    second = fetch_numeric_fulltexts("cc-by", settings(), Session([]))
    assert second.model_dump() == {"expected": 2, "fetched": 0, "cached": 2, "failed": 0}
    assert fetch_numeric_fulltexts("cc-by", settings(), Session([])).cached == 2
    (directory / "PMC10.1.xml").write_bytes(b"corrupted cached file")
    assert fetch_numeric_fulltexts("cc-by", settings(), Session([Response(content=b"content")])).fetched == 1


def test_fulltext_non_oa_dedup_and_missing_checksum(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path)
    r = report()
    r.xml_url = r.xml_url.split("?")[0]
    seed_links(paths, [r, r, report(pmcid="PMC30", oa=False)])
    result = fetch_numeric_fulltexts("cc-by", settings(), Session([Response(content=b"content")]))
    assert result.expected == 2 and result.failed == 1 and result.fetched == 1


def test_numeric_tasks_shape_safe_names_and_skip(monkeypatch, tmp_path):
    dangerous = "../Example/Study\\2020"
    footnote = "Control group split to avoid double-counting"
    paths = seed(monkeypatch, tmp_path, [numeric_row(study=dangerous, footnotes=footnote),
                                         numeric_row(study="No OA", row_id="row2")])
    write_jsonl(paths["numeric_report_link_cache"], [NumericReportCacheRow(pmid="1", reports=[report()])])
    rebuild_numeric_report_links("cc-by")
    links = read_jsonl(paths["numeric_report_links"], NumericReportLink)
    for link in links:
        if link.study_id == "No OA":
            link.reports = [report(oa=False)]
    write_jsonl(paths["numeric_report_links"], links)
    fetch_numeric_fulltexts("cc-by", settings(), Session([Response(content=b"content"), Response(content=b"content")]))
    counts = build_numeric_tasks("cc-by")
    assert counts.written == counts.skipped_without_oa == 1
    files = list(paths["numeric_tasks"].rglob("*.json"))
    assert len(files) == 1 and files[0].parent == paths["numeric_tasks"] / "PMC100"
    assert files[0].name == safe_study_filename(dangerous)
    assert safe_study_filename("A/B") != safe_study_filename("A\\B")
    task = json.loads(files[0].read_text())
    assert task["study_id"] == dangerous and task["pmcid"] == "PMC100"
    assert task["tier"] == "cc-by" and task["license"] == "CC BY"
    assert task["gold"] == {"row1": numeric_row().values}
    assert task["items"][0]["fields"] == list(numeric_row().values)
    assert task["items"][0]["experimental_group_label"] == "Treatment"
    assert "values" not in task["items"][0]
    assert task["items"][0]["footnotes"] == footnote
    assert task["items"][0]["study"] == dangerous
    document = task["documents"][0]
    assert document["licence"] == "CC BY-NC"
    assert document["xml_path"] == "data/raw/cc-by/included_fulltext/PMC10/PMC10.1.xml"
    assert (tmp_path / document["pdf_path"]).is_file()
    before = files[0].read_bytes()
    build_numeric_tasks("cc-by")
    assert files[0].read_bytes() == before
    write_jsonl(paths["numeric_report_links"], [])
    with pytest.raises(ValueError, match="refused to delete 1 task files because no task was written"):
        build_numeric_tasks("cc-by")
    assert files[0].read_bytes() == before


def test_tasks_missing_downloads_are_null(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path, [numeric_row()])
    seed_links(paths)
    build_numeric_tasks("cc-by")
    path = next(paths["numeric_tasks"].rglob("*.json"))
    assert json.loads(path.read_text())["documents"][0]["xml_path"] is None


def test_summary_oa_thresholds(monkeypatch, tmp_path):
    rows = [numeric_row(study=f"Study {n}", row_id=str(n)) for n in range(10)]
    paths = seed(monkeypatch, tmp_path, rows)
    write_jsonl(paths["numeric_report_link_cache"], [NumericReportCacheRow(pmid="1", reports=[report()])])
    rebuild_numeric_report_links("cc-by")
    summary = write_numeric_summary("cc-by")
    assert summary.reviews_with_at_least_3_oa_studies == 1
    assert summary.reviews_with_at_least_5_oa_studies == 1
    assert summary.reviews_with_at_least_10_oa_studies == 1
    assert summary.rows_of_oa_linked_studies == summary.pairs_with_oa_report == 10
    assert summary.pmids_total == summary.pmids_with_pmc_report == summary.pmids_with_oa_report == 1
    assert summary.pmc_reports_distinct == summary.oa_reports_distinct == 1
    assert summary.pmids_unresolved == 0


def test_summary_report_counts_deduplicate_pmids_and_pmcids(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path, [
        numeric_row(study="Study A", pmids=["1", "2", "3", "4"]),
        numeric_row(study="Study B", pmids=["1", "5"], row_id="row2"),
    ])
    write_jsonl(paths["numeric_report_link_cache"], [
        NumericReportCacheRow(pmid="1", reports=[report(), report(pmcid="PMC20", oa=False)], multiple_pmcids=True),
        NumericReportCacheRow(pmid="2", reports=[report(pmid="2")]),
        NumericReportCacheRow(pmid="3"),
        NumericReportCacheRow(pmid="5", reports=[report(pmid="5", pmcid="PMC30", oa=False)]),
        NumericReportCacheRow(pmid="99", reports=[report(pmid="99", pmcid="PMC99")]),
    ])
    rebuild_numeric_report_links("cc-by")
    summary = write_numeric_summary("cc-by")
    assert summary.pmids_total == 5 and summary.pmids_unresolved == 1
    assert summary.pmids_with_pmc_report == 3 and summary.pmids_with_oa_report == 2
    assert summary.pmc_reports_distinct == 3 and summary.oa_reports_distinct == 1


@pytest.mark.parametrize("command", ["build-numeric-gold", "build-numeric-tasks"])
def test_offline_cli(monkeypatch, tmp_path, command):
    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("PUBMED_EMAIL", "")
    result = CliRunner().invoke(app, [command, "--tier", "all"])
    assert result.exit_code == 0, result.output
    assert "cc-by" in result.output and "cc-by-nc" in result.output


def test_existing_scorer_does_not_iterate_numeric_gold(monkeypatch, tmp_path):
    from cochrane_bench.eval.scoring import score_tier

    paths = seed(monkeypatch, tmp_path, [numeric_row()])
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    (prediction_dir / GOLD_FILES["task3_numeric"]).write_bytes(
        (paths["gold"] / GOLD_FILES["task3_numeric"]).read_bytes())
    result = score_tier("cc-by", prediction_dir)
    assert result["tasks"] == {}
    assert result["skipped_tasks"] == ["task1", "task2", "task3", "task2_fulltext"]


@pytest.mark.parametrize("stage", ["elink", "metadata", "fulltext"])
def test_request_errors_never_log_secrets(monkeypatch, tmp_path, caplog, stage):
    paths = seed(monkeypatch, tmp_path, [numeric_row()])
    caplog.set_level(logging.INFO)
    error = requests.HTTPError("429 for url: https://x/?api_key=SECRETKEY&email=a@b",
                               response=Response(status_code=429))
    if stage == "elink":
        result = link_numeric_reports("cc-by", settings(), Session([error] * numeric_report_links.RETRY_MAX_ATTEMPTS))
    elif stage == "metadata":
        sess = Session([Response(payload={"linksets": [{"ids": ["1"], "linksetdbs": [
            {"linkname": "pubmed_pmc", "links": ["10"]}]}]}), error])
        result = link_numeric_reports("cc-by", settings(), sess)
    else:
        r = report()
        r.pdf_url = ""
        seed_links(paths, [r])
        result = fetch_numeric_fulltexts("cc-by", settings(), Session([error] * numeric_fulltexts.RETRY_MAX_ATTEMPTS))
    assert result.failed == 1
    assert "HTTPError (HTTP 429)" in caplog.text
    assert all("SECRETKEY" not in record.getMessage() and "a@b" not in record.getMessage()
               for record in caplog.records)


@pytest.mark.parametrize("failure", [requests.ConnectionError("offline"), Response(status_code=429),
                                   Response(status_code=503), Response(status_code=501)])
def test_elink_transport_retry_success(monkeypatch, tmp_path, failure):
    seed(monkeypatch, tmp_path, [numeric_row()])
    sleeps = []
    monkeypatch.setattr(numeric_report_links.time, "sleep", sleeps.append)
    sess = Session([failure, Response(payload={"linksets": [{"ids": ["1"]}]})])
    result = link_numeric_reports("cc-by", settings(), sess)
    assert result.fetched == 1 and result.failed == 0
    assert len(sess.calls) == 2
    assert sleeps.count(settings().effective_api_delay) >= 2


def test_elink_bad_linkset_isolated(monkeypatch, tmp_path, caplog):
    paths = seed(monkeypatch, tmp_path, [numeric_row(pmids=["1", "2", "3", "4", "5"])])

    class IsolatingSession(Session):
        def get(self, url, params=None, timeout=None):
            self.calls.append((url, params))
            return Response(payload={"linksets": [
                {"ids": [p], **({"error": "bad PMID"} if p == "3" else {})}
                for k, p in params if k == "id"]})

    sess = IsolatingSession([])
    result = link_numeric_reports("cc-by", settings(), sess)
    assert result.fetched == 4 and result.failed == 1
    assert [r.pmid for r in read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow)] == ["1", "2", "4", "5"]
    batches = [[p for k, p in params if k == "id"] for _, params in sess.calls]
    assert batches == [["1", "2", "3", "4", "5"], ["1", "2"], ["3", "4", "5"], ["3"], ["4", "5"]]
    assert "ELink failed for PMID 3" in caplog.text


@pytest.mark.parametrize("recover", [True, False])
def test_elink_payload_retry_without_bisection(monkeypatch, tmp_path, recover):
    paths = seed(monkeypatch, tmp_path)
    good = Response(payload={"linksets": [{"ids": [p]} for p in ("1", "2", "3")]})
    bad = Response(payload={"error": "rate limited"})
    sess = Session([bad, bad, good if recover else bad])
    result = link_numeric_reports("cc-by", settings(), sess)
    assert result.fetched == (3 if recover else 0)
    assert result.failed == (0 if recover else 3)
    assert len(sess.calls) == 3
    assert all([p for k, p in params if k == "id"] == ["1", "2", "3"] for _, params in sess.calls)
    assert len(read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow)) == (3 if recover else 0)


def test_elink_non_json_body_is_retried_and_batch_failure_logs_once(monkeypatch, tmp_path, caplog):
    seed(monkeypatch, tmp_path)

    class NotJson(Response):
        def json(self):
            raise ValueError("Expecting value")

    good = Response(payload={"linksets": [{"ids": [p]} for p in ("1", "2", "3")]})
    assert link_numeric_reports("cc-by", settings(), Session([NotJson(), good])).fetched == 3
    seed(monkeypatch, tmp_path / "second")
    sess = Session([NotJson()] * numeric_report_links.PAYLOAD_MAX_ATTEMPTS)
    caplog.clear()
    assert link_numeric_reports("cc-by", settings(), sess).failed == 3
    assert "ELink batch failed (3 PMIDs)" in caplog.text and "omitted" not in caplog.text


@pytest.mark.parametrize("failure", [requests.ConnectionError("offline"), Response(status_code=429),
                                   Response(status_code=501)])
def test_fulltext_retry_throttle_ua_and_progress(monkeypatch, tmp_path, caplog, failure):
    paths = seed(monkeypatch, tmp_path)
    seed_links(paths)
    sleeps = []
    monkeypatch.setattr(numeric_fulltexts.time, "sleep", sleeps.append)
    caplog.set_level(logging.INFO, logger=numeric_fulltexts.__name__)
    sess = Session([failure, Response(content=b"content"), Response(content=b"content")])
    counts = fetch_numeric_fulltexts("cc-by", settings(), sess)
    assert counts.fetched == counts.expected == 2 and counts.failed == 0
    assert len(sess.calls) == 3
    assert sleeps.count(settings().effective_api_delay) >= 3
    assert sess.headers["User-Agent"] == "cochrane-bench/0.1 (https://github.com/youkiti/cochrane-bench)"
    assert [r.message for r in caplog.records if r.levelno == logging.INFO] == [
        "1/2 PMC10 xml fetched", "2/2 PMC10 pdf fetched"]
    caplog.clear()
    fetch_numeric_fulltexts("cc-by", settings(), Session([]))
    assert [r.message for r in caplog.records if r.levelno == logging.INFO] == [
        "1/2 PMC10 xml cached", "2/2 PMC10 pdf cached"]


@pytest.mark.parametrize("status", [403, 404])
def test_fulltext_superseded_version_no_retry(monkeypatch, tmp_path, caplog, status):
    paths = seed(monkeypatch, tmp_path)
    r = report()
    r.pdf_url = ""
    seed_links(paths, [r])
    caplog.set_level(logging.INFO)
    sess = Session([Response(status_code=status)])
    counts = fetch_numeric_fulltexts("cc-by", settings(), sess)
    assert counts.failed == 1 and len(sess.calls) == 1
    assert "superseded PMC version" in caplog.text and "link-numeric-reports --refresh" in caplog.text
    assert f"1/1 PMC10 xml failed: HTTPError (HTTP {status})" in caplog.text


def test_fulltext_md5_exhausted_preserves_old_file(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path)
    r = report()
    r.pdf_url = ""
    seed_links(paths, [r])
    path = numeric_fulltexts.report_file_path("cc-by", r, "xml")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"old")
    sess = Session([Response(content=b"truncated")] * numeric_fulltexts.RETRY_MAX_ATTEMPTS)
    assert fetch_numeric_fulltexts("cc-by", settings(), sess).failed == 1
    assert path.read_bytes() == b"old" and not list(path.parent.glob("*.part"))


@pytest.mark.parametrize("fail", [False, True])
def test_refresh_metadata_keeps_mapping_and_compacts(monkeypatch, tmp_path, fail):
    paths = seed(monkeypatch, tmp_path, [numeric_row(pmids=["1", "2", "3"])])
    old = NumericReportCacheRow(pmid="1", reports=[report()])
    negative = NumericReportCacheRow(pmid="2")
    write_jsonl(paths["numeric_report_link_cache"], [old, negative, old])
    updated = metadata()
    updated.payload["xml_url"] = updated.payload["xml_url"].replace("PMC10.1", "PMC10.2")
    updated.payload["pdf_url"] = updated.payload["pdf_url"].replace("PMC10.1", "PMC10.2")
    prefix = listing("PMC10")
    prefix.text = prefix.text.replace("PMC10.1", "PMC10.2")
    sess = Session([Response(payload={"linksets": [{"ids": ["3"]}]})]
                   + ([requests.ConnectionError("offline")] if fail else [prefix, updated]))
    counts = link_numeric_reports("cc-by", settings(), sess, refresh=True)
    assert counts.expected == 3 and counts.cached == 1
    assert counts.failed == int(fail) and counts.fetched == (1 if fail else 2)
    elink_calls = [params for url, params in sess.calls if url == ELINK_URL]
    assert len(elink_calls) == 1
    assert [p for k, p in elink_calls[0] if k == "id"] == ["3"]
    cache = read_jsonl(paths["numeric_report_link_cache"], NumericReportCacheRow)
    assert [r.pmid for r in cache] == ["1", "2", "3"]
    assert ("PMC10.1" if fail else "PMC10.2") in cache[0].reports[0].xml_url
    if fail:
        assert cache[0] == old


def test_refresh_cli_flag(monkeypatch, tmp_path):
    from cochrane_bench.schemas import NumericStageCounts

    monkeypatch.setenv("COCHRANE_BENCH_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("PUBMED_EMAIL", "test@example.invalid")
    calls = []

    def fake_link(tier, settings, refresh=False):
        calls.append((tier, refresh))
        return NumericStageCounts()

    monkeypatch.setattr(numeric_report_links, "link_numeric_reports", fake_link)
    result = CliRunner().invoke(app, ["link-numeric-reports", "--tier", "cc-by", "--refresh"])
    assert result.exit_code == 0, result.output
    assert calls == [("cc-by", True)]


def test_empty_tasks_warn_and_stale_cleanup(monkeypatch, tmp_path, caplog):
    paths = seed(monkeypatch, tmp_path, [numeric_row()])
    assert build_numeric_tasks("cc-by").written == 0
    assert "No numeric task was written" in caplog.text
    obsolete = paths["numeric_tasks"] / "PMC100" / "obsolete.json"
    obsolete.parent.mkdir(parents=True)
    obsolete.write_text("{}", encoding="utf-8")
    seed_links(paths)
    assert build_numeric_tasks("cc-by").written == 1
    assert not obsolete.exists()


def test_invalid_task_url_continues_later_studies(monkeypatch, tmp_path, caplog):
    paths = seed(monkeypatch, tmp_path, [numeric_row(), numeric_row(study="Later", row_id="row2", pmids=["2"])])
    bad = report()
    bad.xml_url = "s3://other-bucket/PMC10.1/PMC10.1.xml"
    write_jsonl(paths["numeric_report_link_cache"], [NumericReportCacheRow(pmid="1", reports=[bad]),
                                                 NumericReportCacheRow(pmid="2", reports=[report("2", "PMC20")])])
    rebuild_numeric_report_links("cc-by")
    counts = build_numeric_tasks("cc-by")
    assert counts.written == 2 and counts.documents_with_invalid_url == 1
    task = json.loads((paths["numeric_tasks"] / "PMC100" / safe_study_filename("Example")).read_text())
    assert task["documents"][0]["xml_path"] is None
    assert "PMC10 xml" in caplog.text


@pytest.mark.parametrize("payload", [None, {"error": "failure"}, {}, {"linksets": {}}])
def test_elink_payload_error_class(payload):
    with pytest.raises(numeric_report_links.ELinkPayloadError):
        parse_elink(payload, ["1", "2"])


@pytest.mark.parametrize("linksets", [[{"ids": ["1"], "error": "failure"}], [{"ids": ["1", "2"]}],
                                    [{"ids": ["3"]}], [{"ids": ["1"]}, {"ids": ["1"]}],
                                    [{"ids": ["1"], "linksetdbs": [None]}], [{"ids": ["1"], "linksetdbs": "x"}],
                                    [{"ids": ["1"], "linksetdbs": [{"linkname": "pubmed_pmc", "links": "123"}]}]])
def test_elink_linkset_error_class(linksets):
    with pytest.raises(numeric_report_links.ELinkLinksetError):
        parse_elink({"linksets": linksets}, ["1", "2"])



def test_media_urls_filtered_and_old_cache_compatible():
    good = "s3://pmc-oa-opendata/PMC10.2/flow.jpg?md5=" + "a" * 32
    payload = metadata().payload
    payload["media_urls"] = [good, good.replace("PMC10", "PMC11"),
                             good.replace("a" * 32, "bad"),
                             good.replace("flow.jpg", "../flow.jpg"),
                             good.replace("flow.jpg", "dir/flow.jpg"),
                             good.replace("flow.jpg", "%2e%2e.jpg"), None, 12]
    actual = fetch_report_metadata("1", "PMC10", Session([listing("PMC10"), Response(payload)]))
    assert actual.media_urls == [good]
    assert NumericReport.model_validate({"pmid": "1", "pmcid": "PMC10"}).media_urls == []
    row = NumericReportCacheRow.model_validate({"pmid": "1", "reports": [{"pmid": "1", "pmcid": "PMC10"}]})
    assert row.reports[0].media_urls == []


def figure_report(monkeypatch, tmp_path):
    paths = seed(monkeypatch, tmp_path)
    xml = (
        '<article xmlns:xlink="http://www.w3.org/1999/xlink"><body><!-- comment -->'
        '<fig><graphic xlink:href="flow.jpg"/><graphic xlink:href="flow.jpg"/></fig>'
        '<table-wrap><graphic xlink:href="results"/></table-wrap>'
        '<fig><graphic xlink:href="scan.tif"/><graphic xlink:href="absent"/></fig>'
        '<p><graphic xlink:href="ignore.jpg"/></p></body></article>'
    ).encode()
    r = report()
    r.xml_md5 = hashlib.md5(xml).hexdigest()
    r.xml_url = r.xml_url.split("?")[0] + "?md5=" + r.xml_md5
    checksum = hashlib.md5(b"image").hexdigest()
    r.media_urls = [f"s3://pmc-oa-opendata/PMC10.1/{name}?md5={checksum}"
                    for name in ("flow.jpg", "results.jpg", "results.png", "scan.tif")]
    path = numeric_fulltexts.report_file_path("cc-by", r, "xml")
    path.parent.mkdir(parents=True)
    path.write_bytes(xml)
    link = NumericReportLink(pmcid="PMC100", tier="cc-by", license="CC BY",
                             study_id="Example", reports=[r])
    write_jsonl(paths["numeric_report_links"], [link, link])
    return path, r


def test_fetch_figures_match_name_stem_resume_and_counts(monkeypatch, tmp_path):
    path, r = figure_report(monkeypatch, tmp_path)
    sess = Session([Response(content=b"image"), Response(content=b"image")])
    counts = numeric_fulltexts.fetch_report_figures("cc-by", settings(), sess)
    assert counts.model_dump() == {"expected": 2, "fetched": 2, "cached": 0, "failed": 0,
                                   "unmatched": 1, "unsupported": 1}
    assert [url.rsplit("/", 1)[-1] for url, _ in sess.calls] == ["flow.jpg", "results.jpg"]
    assert (path.parent / "flow.jpg").read_bytes() == b"image"
    assert not list(path.parent.glob("*.part"))
    cached = numeric_fulltexts.fetch_report_figures("cc-by", settings(), Session([]))
    assert cached.cached == 2 and cached.fetched == 0
    path.write_bytes(b"bad XML checksum")
    assert numeric_fulltexts.fetch_report_figures("cc-by", settings(), Session([])).expected == 0


def test_fetch_figures_md5_mismatch_retried_then_failed(monkeypatch, tmp_path):
    path, r = figure_report(monkeypatch, tmp_path)
    sess = Session([Response(content=b"wrong")] * 3 + [Response(content=b"image")])
    counts = numeric_fulltexts.fetch_report_figures("cc-by", settings(), sess)
    assert counts.failed == 1 and counts.fetched == 1 and len(sess.calls) == 4
    assert not (path.parent / "flow.jpg").exists()
    assert not list(path.parent.glob("*.part"))


@pytest.mark.parametrize("names,expected", [
    (["flow.png", "flow.gif"], "flow.png"),
    (["flow.gif", "flow.webp"], "flow.gif"),
    (["flow.webp", "flow.jpeg"], None),
    (["flow.jpg", "flow.JPG"], None),
    (["flow.webp"], "flow.webp"),
])
def test_image_stem_preference_and_ambiguity(names, expected):
    assert numeric_fulltexts.match_image("flow", names) == expected
    assert numeric_fulltexts.match_image("../flow", names) is None


@pytest.mark.parametrize("enabled,failed,expected_exit", [
    (True, 1, 1), (True, 0, 0), (False, 1, 0),
])
def test_cli_figures_default_counts_and_opt_out(monkeypatch, tmp_path, enabled, failed, expected_exit):
    from cochrane_bench.schemas import NumericFigureCounts, NumericStageCounts

    seed(monkeypatch, tmp_path)
    monkeypatch.setenv("PUBMED_EMAIL", "test@example.invalid")
    order = []

    def fetch(tier, settings):
        order.append("fulltexts")
        return NumericStageCounts()

    def figures(tier, settings):
        order.append("figures")
        return NumericFigureCounts(expected=1, failed=failed, unmatched=2, unsupported=3)

    monkeypatch.setattr(numeric_fulltexts, "fetch_numeric_fulltexts", fetch)
    monkeypatch.setattr(numeric_fulltexts, "fetch_report_figures", figures)
    args = ["fetch-numeric-fulltexts", "--tier", "cc-by"]
    if not enabled:
        args.append("--no-figures")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == expected_exit, result.output
    assert order == (["fulltexts", "figures"] if enabled else ["fulltexts"])
    if enabled:
        assert "fetch-numeric-figures" in result.output
        assert "unmatched" in result.output and "unsupported" in result.output
