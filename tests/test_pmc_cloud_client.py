"""Tests for the anonymous S3 (pmc-oa-opendata) client.

The network is stubbed out with small hand-rolled fake ``requests.Session``
objects (see ``tests/test_license_and_oa.py`` / ``tests/test_pipeline_offline.py``
for the repo convention of injecting fakes rather than using a mocking
library -- there is no ``requests-mock``/``responses``/``unittest.mock`` usage
here).
"""

import io
import zipfile
from pathlib import Path

from cochrane_bench.data_io.pmc_cloud_client import (
    NO_DATA_PACKAGE_SENTINEL,
    S3_BASE_URL,
    fetch_data_package,
    fetch_supplementary_files,
    list_data_package_keys,
    list_supplementary_keys,
    resolve_latest_prefix,
)

# ---------------------------------------------------------------------------
# Fake requests.Session plumbing
# ---------------------------------------------------------------------------


class FakeResponse:
    """Stand-in for ``requests.Response``: exposes ``.text``/``.content`` and
    a no-op ``.raise_for_status()``."""

    def __init__(self, text: str = "", content: bytes | None = None):
        self.text = text
        self.content = content if content is not None else text.encode("utf-8")

    def raise_for_status(self) -> None:
        return None


class FakeS3Session:
    """Routes ``.get(url, params=..., timeout=...)`` calls to canned S3
    responses.

    ``list_pages`` maps ``(prefix, delimiter, continuation_token)`` -> raw
    ListObjectsV2 XML text (one entry per page, so pagination can be
    exercised by registering a ``continuation_token`` other than ``None``).
    ``objects`` maps a full S3 key -> the bytes returned by the object GET.
    """

    def __init__(self, list_pages: dict | None = None, objects: dict | None = None):
        self.headers: dict = {}
        self.list_pages = list_pages or {}
        self.objects = objects or {}
        self.get_calls = 0

    def get(self, url, params=None, timeout=None):
        self.get_calls += 1
        params = params or {}
        if params.get("list-type") == "2":
            key = (params["prefix"], params.get("delimiter"), params.get("continuation-token"))
            assert key in self.list_pages, f"no fake list response registered for {key}"
            return FakeResponse(text=self.list_pages[key])
        # Object GET: url == f"{S3_BASE_URL}/{key}", no list-type param.
        assert url.startswith(S3_BASE_URL + "/"), url
        key = url[len(S3_BASE_URL) + 1 :]
        assert key in self.objects, f"no fake object response registered for {key}"
        return FakeResponse(content=self.objects[key])


class BoomSession:
    """A session whose ``.get`` always raises -- used to prove that a code
    path never touches the network."""

    def __init__(self):
        self.headers: dict = {}

    def get(self, *args, **kwargs):
        raise AssertionError("network should not be hit here")


# ---------------------------------------------------------------------------
# S3 XML fixtures (exact shapes returned by the real pmc-oa-opendata bucket)
# ---------------------------------------------------------------------------

# ListObjectsV2 with delimiter="/": two article versions as CommonPrefixes.
VERSION_LISTING_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
    "<Name>pmc-oa-opendata</Name><Prefix>PMC12994130.</Prefix><KeyCount>2</KeyCount>"
    "<MaxKeys>1000</MaxKeys><Delimiter>/</Delimiter><IsTruncated>false</IsTruncated>"
    "<CommonPrefixes><Prefix>PMC12994130.1/</Prefix></CommonPrefixes>"
    "<CommonPrefixes><Prefix>PMC12994130.2/</Prefix></CommonPrefixes>"
    "</ListBucketResult>"
)

# ListObjectsV2 with delimiter="/" and no CommonPrefixes: article not in the bucket.
EMPTY_LISTING_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
    "<Name>pmc-oa-opendata</Name><Prefix>PMC00000000.</Prefix><KeyCount>0</KeyCount>"
    "<MaxKeys>1000</MaxKeys><Delimiter>/</Delimiter><IsTruncated>false</IsTruncated>"
    "</ListBucketResult>"
)

# ListObjectsV2 with no delimiter: article-version objects, including the two
# Supplementary Material HTML exports plus the JATS XML, a data-package zip,
# and a figure JPEG that must all be filtered out.
OBJECT_LISTING_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
    "<Name>pmc-oa-opendata</Name><Prefix>PMC12994130.2/</Prefix><KeyCount>5</KeyCount>"
    "<IsTruncated>false</IsTruncated>"
    "<Contents><Key>PMC12994130.2/CD015882-SUP-01-searchStrategy.html</Key></Contents>"
    "<Contents><Key>PMC12994130.2/CD015882-SUP-02-other.html</Key></Contents>"
    "<Contents><Key>PMC12994130.2/PMC12994130.2.xml</Key></Contents>"
    "<Contents><Key>PMC12994130.2/CD015882-SUP-06-dataPackage.zip</Key></Contents>"
    "<Contents><Key>PMC12994130.2/CD015882-SUP-03-figure.jpg</Key></Contents>"
    "</ListBucketResult>"
)

# Two-page truncated object listing for the pagination test: page 1 signals
# IsTruncated=true with a NextContinuationToken, page 2 completes the list.
PAGE1_TRUNCATED_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
    "<Name>pmc-oa-opendata</Name><Prefix>PMC12994130.2/</Prefix><KeyCount>1</KeyCount>"
    "<IsTruncated>true</IsTruncated><NextContinuationToken>tok</NextContinuationToken>"
    "<Contents><Key>PMC12994130.2/CD015882-SUP-01-searchStrategy.html</Key></Contents>"
    "</ListBucketResult>"
)
PAGE2_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
    "<Name>pmc-oa-opendata</Name><Prefix>PMC12994130.2/</Prefix><KeyCount>1</KeyCount>"
    "<IsTruncated>false</IsTruncated>"
    "<Contents><Key>PMC12994130.2/CD015882-SUP-02-other.html</Key></Contents>"
    "</ListBucketResult>"
)


# ---------------------------------------------------------------------------
# resolve_latest_prefix
# ---------------------------------------------------------------------------


def test_resolve_latest_prefix_picks_highest_version():
    session = FakeS3Session(list_pages={("PMC12994130.", "/", None): VERSION_LISTING_XML})
    assert resolve_latest_prefix("PMC12994130", session) == "PMC12994130.2/"


def test_resolve_latest_prefix_missing_article_returns_none():
    session = FakeS3Session(list_pages={("PMC00000000.", "/", None): EMPTY_LISTING_XML})
    assert resolve_latest_prefix("PMC00000000", session) is None


# ---------------------------------------------------------------------------
# list_supplementary_keys
# ---------------------------------------------------------------------------


def test_list_supplementary_keys_filters_to_sup_html():
    session = FakeS3Session(list_pages={("PMC12994130.2/", None, None): OBJECT_LISTING_XML})
    keys = list_supplementary_keys("PMC12994130.2/", session)
    assert keys == [
        "PMC12994130.2/CD015882-SUP-01-searchStrategy.html",
        "PMC12994130.2/CD015882-SUP-02-other.html",
    ]


def test_s3_list_pagination_via_list_supplementary_keys():
    session = FakeS3Session(
        list_pages={
            ("PMC12994130.2/", None, None): PAGE1_TRUNCATED_XML,
            ("PMC12994130.2/", None, "tok"): PAGE2_XML,
        }
    )
    keys = list_supplementary_keys("PMC12994130.2/", session)
    assert keys == [
        "PMC12994130.2/CD015882-SUP-01-searchStrategy.html",
        "PMC12994130.2/CD015882-SUP-02-other.html",
    ]
    assert session.get_calls == 2  # both pages were fetched


# ---------------------------------------------------------------------------
# fetch_supplementary_files
# ---------------------------------------------------------------------------


def _fetch_session(body1: bytes, body2: bytes) -> FakeS3Session:
    return FakeS3Session(
        list_pages={
            ("PMC12994130.", "/", None): VERSION_LISTING_XML,
            ("PMC12994130.2/", None, None): OBJECT_LISTING_XML,
        },
        objects={
            "PMC12994130.2/CD015882-SUP-01-searchStrategy.html": body1,
            "PMC12994130.2/CD015882-SUP-02-other.html": body2,
        },
    )


def test_fetch_supplementary_files_downloads_sup_html(tmp_path):
    dest_dir = tmp_path / "PMC12994130"
    body1 = b"<html>search strategy body</html>"
    body2 = b"<html>other sup body</html>"
    session = _fetch_session(body1, body2)

    result = fetch_supplementary_files("PMC12994130", dest_dir, session=session)

    assert len(result) == 2
    assert all(isinstance(p, Path) for p in result)
    assert {p.name for p in result} == {
        "CD015882-SUP-01-searchStrategy.html",
        "CD015882-SUP-02-other.html",
    }
    assert all(p.parent == dest_dir for p in result)
    contents = {p.name: p.read_bytes() for p in result}
    assert contents["CD015882-SUP-01-searchStrategy.html"] == body1
    assert contents["CD015882-SUP-02-other.html"] == body2


def test_fetch_supplementary_files_resume_skips_network(tmp_path):
    dest_dir = tmp_path / "PMC12994130"
    body1 = b"<html>search strategy body</html>"
    body2 = b"<html>other sup body</html>"

    first = fetch_supplementary_files(
        "PMC12994130", dest_dir, session=_fetch_session(body1, body2)
    )
    assert len(first) == 2

    # Second call: a session whose .get() always raises proves the re-fetch
    # guard returns the cached files without touching the network at all.
    second = fetch_supplementary_files(
        "PMC12994130", dest_dir, session=BoomSession(), resume=True
    )

    assert sorted(p.name for p in second) == sorted(p.name for p in first)
    assert second == sorted(dest_dir.glob("*.html"))


def test_fetch_supplementary_files_missing_article_returns_empty(tmp_path):
    dest_dir = tmp_path / "PMC00000000"  # does not exist yet
    session = FakeS3Session(list_pages={("PMC00000000.", "/", None): EMPTY_LISTING_XML})

    result = fetch_supplementary_files("PMC00000000", dest_dir, session=session)

    assert result == []
    assert not dest_dir.exists()


# ---------------------------------------------------------------------------
# list_data_package_keys
# ---------------------------------------------------------------------------


def test_list_data_package_keys_filters_to_data_package_zip():
    # Reuses OBJECT_LISTING_XML -- the same fixture
    # test_list_supplementary_keys_filters_to_sup_html asserts filters the
    # dataPackage.zip key OUT of the *supplementary* listing.
    session = FakeS3Session(list_pages={("PMC12994130.2/", None, None): OBJECT_LISTING_XML})
    keys = list_data_package_keys("PMC12994130.2/", session)
    assert keys == ["PMC12994130.2/CD015882-SUP-06-dataPackage.zip"]


def test_list_supplementary_keys_still_excludes_data_package_zip():
    """Guards the contract this PR must not disturb: the pre-existing
    list_supplementary_keys/list_data_package_keys split stays exclusive."""
    session = FakeS3Session(list_pages={("PMC12994130.2/", None, None): OBJECT_LISTING_XML})
    sup_keys = list_supplementary_keys("PMC12994130.2/", session)
    pkg_keys = list_data_package_keys("PMC12994130.2/", session)
    assert set(sup_keys).isdisjoint(pkg_keys)


# ---------------------------------------------------------------------------
# fetch_data_package
# ---------------------------------------------------------------------------


def _make_zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


def _data_package_session(zip_bytes: bytes) -> FakeS3Session:
    return FakeS3Session(
        list_pages={
            ("PMC12994130.", "/", None): VERSION_LISTING_XML,
            ("PMC12994130.2/", None, None): OBJECT_LISTING_XML,
        },
        objects={"PMC12994130.2/CD015882-SUP-06-dataPackage.zip": zip_bytes},
    )


def test_fetch_data_package_downloads_when_none_cached(tmp_path):
    dest_dir = tmp_path / "PMC12994130"
    zip_bytes = _make_zip_bytes({"CD015882-study-data/CD015882.json": b'{"studies": []}'})
    session = _data_package_session(zip_bytes)

    result = fetch_data_package("PMC12994130", dest_dir, session=session)

    assert result is not None
    assert result.name == "CD015882-SUP-06-dataPackage.zip"
    assert result.parent == dest_dir
    assert result.read_bytes() == zip_bytes
    assert not (dest_dir / NO_DATA_PACKAGE_SENTINEL).exists()


def test_fetch_data_package_resume_cached_zip_skips_network(tmp_path):
    dest_dir = tmp_path / "PMC12994130"
    zip_bytes = _make_zip_bytes({"CD015882-study-data/CD015882.json": b'{"studies": []}'})

    first = fetch_data_package("PMC12994130", dest_dir, session=_data_package_session(zip_bytes))
    assert first is not None

    # A session whose .get() always raises proves resume returns the cached
    # zip without touching the network at all.
    second = fetch_data_package("PMC12994130", dest_dir, session=BoomSession(), resume=True)

    assert second == first
    assert second.read_bytes() == zip_bytes


def test_fetch_data_package_resume_sentinel_skips_network(tmp_path):
    dest_dir = tmp_path / "PMC00000000"
    session = FakeS3Session(list_pages={("PMC00000000.", "/", None): EMPTY_LISTING_XML})

    first = fetch_data_package("PMC00000000", dest_dir, session=session)
    assert first is None
    assert (dest_dir / NO_DATA_PACKAGE_SENTINEL).exists()

    # A subsequent call with a BoomSession proves the sentinel is honored
    # with zero network calls -- absence is a cached, terminal fact.
    second = fetch_data_package("PMC00000000", dest_dir, session=BoomSession(), resume=True)
    assert second is None


def test_fetch_data_package_no_package_writes_sentinel(tmp_path):
    dest_dir = tmp_path / "PMC12994130"
    # An object listing with no *-dataPackage.zip key at all.
    listing = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        "<Name>pmc-oa-opendata</Name><Prefix>PMC12994130.2/</Prefix><KeyCount>1</KeyCount>"
        "<IsTruncated>false</IsTruncated>"
        "<Contents><Key>PMC12994130.2/CD015882-SUP-01-searchStrategy.html</Key></Contents>"
        "</ListBucketResult>"
    )
    session = FakeS3Session(
        list_pages={
            ("PMC12994130.", "/", None): VERSION_LISTING_XML,
            ("PMC12994130.2/", None, None): listing,
        }
    )

    result = fetch_data_package("PMC12994130", dest_dir, session=session)

    assert result is None
    assert (dest_dir / NO_DATA_PACKAGE_SENTINEL).exists()

    # Re-run with a BoomSession: no re-query of S3 for a review already
    # confirmed to have no data package.
    second = fetch_data_package("PMC12994130", dest_dir, session=BoomSession(), resume=True)
    assert second is None


def test_fetch_data_package_rejects_truncated_download(tmp_path):
    dest_dir = tmp_path / "PMC12994130"
    session = _data_package_session(b"not actually a zip file")

    try:
        result = fetch_data_package("PMC12994130", dest_dir, session=session)
    except Exception:
        result = None  # either raising or returning falls into the assertions below

    # Whatever the contract, a corrupt download must never leave behind a
    # file that a later resume check would mistake for a complete package.
    assert not any(
        p.name.lower().endswith("-datapackage.zip") for p in dest_dir.glob("*") if dest_dir.exists()
    )
    assert result is None

    # And it must not have written the "no package" sentinel either -- this
    # is a download failure, not a confirmed absence.
    assert not (dest_dir / NO_DATA_PACKAGE_SENTINEL).exists()

    # A subsequent call with a good zip must still succeed (nothing corrupt
    # was left behind to poison the resume check).
    good_zip = _make_zip_bytes({"CD015882-study-data/CD015882.json": b'{"studies": []}'})
    retried = fetch_data_package("PMC12994130", dest_dir, session=_data_package_session(good_zip))
    assert retried is not None
    assert retried.read_bytes() == good_zip
