from cochrane_bench.data_io.pmc_oa_client import (
    classify_license_tier,
    parse_oa_response,
    uid_to_pmcid,
)


def test_classify_license_tier():
    assert classify_license_tier("CC BY") == "cc-by"
    assert classify_license_tier("cc by") == "cc-by"
    assert classify_license_tier("  CC   BY ") == "cc-by"
    assert classify_license_tier("CC BY-NC") == "cc-by-nc"
    assert classify_license_tier("CC BY-NC-SA") == "cc-by-nc"
    assert classify_license_tier("CC BY-NC-ND") == "cc-by-nc"
    assert classify_license_tier("CC0") is None
    assert classify_license_tier("") is None
    # BY-SA (share-alike, no NC) is not adopted by either tier.
    assert classify_license_tier("CC BY-SA") is None


OA_BY = """<OA><record id="PMC12994130"
    citation="Cochrane Database Syst Rev. 2026 Mar 17; 2026(3):CD015882"
    license="CC BY" retracted="no">
  <link format="tgz" href="ftp://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_package/23/e8/PMC12994130.tar.gz"/>
</record></OA>"""

OA_NC = """<OA><record id="PMC13329900" citation="CDSR 2025; CD016000"
    license="CC BY-NC" retracted="no"/></OA>"""

OA_RETRACTED = """<OA><record id="PMC1" citation="x" license="CC BY" retracted="yes"/></OA>"""

OA_ERROR = """<OA><error code="idIsNotOpenAccess">not OA</error></OA>"""


def test_parse_oa_response_by():
    rec = parse_oa_response(OA_BY, "PMC12994130")
    assert rec is not None
    assert rec.tier == "cc-by"
    assert rec.cochrane_id == "CD015882"
    assert rec.tgz_url.endswith("PMC12994130.tar.gz")
    assert rec.retracted is False


def test_parse_oa_response_nc():
    rec = parse_oa_response(OA_NC, "PMC13329900")
    assert rec is not None
    assert rec.tier == "cc-by-nc"
    assert rec.cochrane_id == "CD016000"


def test_parse_oa_response_rejects():
    assert parse_oa_response(OA_RETRACTED, "PMC1") is None
    assert parse_oa_response(OA_ERROR, "PMC1") is None
    assert parse_oa_response("<garbage", "PMC1") is None


def test_uid_to_pmcid():
    assert uid_to_pmcid("12994130") == "PMC12994130"
    assert uid_to_pmcid("PMC12994130") == "PMC12994130"
