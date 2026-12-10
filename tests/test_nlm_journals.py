"""Tests for the NLM journal catalogue fetch + offline index (issue #21).

Fully offline: the network is stubbed with a small hand-rolled fake
``requests.Session`` (this repo's convention -- see
``tests/test_pmc_cloud_client.py``/``tests/test_resolve_task2_pmids.py``, no
mocking library), and the parsing/index-building tests below never touch the
network at all -- they read the real-format fixture
``tests/fixtures/nlm_journals_sample.txt``, which carries the three journal
records confirmed live against NCBI's actual ECitMatch/catalogue on
2026-08-14 (see the issue and the module docstring in
``data_io/nlm_journals.py``) plus a deliberately colliding pair for the
ambiguous-key test.
"""

from __future__ import annotations

from pathlib import Path

from cochrane_bench.data_io.nlm_journals import (
    _source_variants,
    build_journal_index,
    fetch_nlm_journal_catalogue,
    has_spaced_dash_subtitle,
    load_journal_index,
    nlm_abbreviation,
    normalize_journal_name,
    parse_catalogue_text,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "nlm_journals_sample.txt"


def _fixture_entries():
    return parse_catalogue_text(FIXTURE_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Fake requests.Session plumbing (fetch_nlm_journal_catalogue).
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self) -> None:
        return None


class _FakeCatalogueSession:
    def __init__(self, text: str):
        self.headers: dict = {}
        self.text = text
        self.get_calls = 0

    def get(self, url, timeout=None):
        self.get_calls += 1
        return _FakeResponse(self.text)


class BoomSession:
    """A session whose ``.get`` always raises -- proves a code path never
    touches the network."""

    def __init__(self):
        self.headers: dict = {}

    def get(self, *args, **kwargs):
        raise AssertionError("network should not be hit here")


# ---------------------------------------------------------------------------
# parse_catalogue_text -- real-format fixture.
# ---------------------------------------------------------------------------


def test_parse_catalogue_text_reads_every_record():
    entries = _fixture_entries()
    # 6 original entries + 7 added for the variant-retry fixtures (Trials,
    # Zhonghua Jie He He Hu Xi Za Zhi, Can J Anaesth, J Obstet Gynaecol Can,
    # J Evol Med Dent Sci, BJOG, Diss Abstr Int) + 2 added for the spaced-dash
    # subtitle split fixtures (J Trauma, Evid Based Complement Alternat Med)
    # -- see _source_variants.
    assert len(entries) == 15


def test_parse_catalogue_text_fields():
    entries = _fixture_entries()
    tb = next(e for e in entries if e.med_abbr == "Int J Tuberc Lung Dis")
    assert tb.jr_id == "20773"
    assert tb.journal_title.startswith("The international journal of tuberculosis")
    assert tb.issn_print == "1027-3719"
    assert tb.issn_online == "1815-7920"
    assert tb.iso_abbr == "Int J Tuberc Lung Dis"
    assert tb.nlm_id == "9706389"


def test_parse_catalogue_text_blank_issn_online_is_empty_string():
    entries = _fixture_entries()
    amb = next(e for e in entries if e.med_abbr == "J Ambig Stud A")
    assert amb.issn_print == ""
    assert amb.issn_online == ""


# ---------------------------------------------------------------------------
# normalize_journal_name -- the individual rules, pinned.
# ---------------------------------------------------------------------------


def test_normalize_journal_name_drops_leading_the():
    assert normalize_journal_name("The Lancet") == normalize_journal_name("Lancet")


def test_normalize_journal_name_ampersand_to_and():
    assert normalize_journal_name("Nicotine & Tobacco Research") == normalize_journal_name(
        "Nicotine and Tobacco Research"
    )


def test_normalize_journal_name_drops_nlm_subtitle():
    assert normalize_journal_name("Some Journal : the official journal of Some Society") == normalize_journal_name(
        "Some Journal"
    )


def test_normalize_journal_name_drops_parallel_title():
    # Real Can J Anaesth catalogue record: NLM separates the English and
    # French titles with " = ". Without stripping it, the whole bilingual
    # blob normalizes as one string and never equals the English title alone.
    assert normalize_journal_name(
        "Canadian journal of anaesthesia = Journal canadien d'anesthesie"
    ) == normalize_journal_name("Canadian journal of anaesthesia")


# ---------------------------------------------------------------------------
# build_journal_index / nlm_abbreviation -- the three real mappings from the
# issue (INVALID_JOURNAL -> NLM abbreviation, confirmed live 2026-08-14).
# ---------------------------------------------------------------------------


def test_index_resolves_tuberculosis_journal_ampersand_free_case():
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("International Journal of Tuberculosis and Lung Disease", index) == (
        "Int J Tuberc Lung Dis"
    )


def test_index_resolves_nicotine_tobacco_ampersand_case():
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("Nicotine & Tobacco Research", index) == "Nicotine Tob Res"


def test_index_resolves_maternal_fetal_ampersand_and_subtitle_case():
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("Journal of Maternal-Fetal & Neonatal Medicine", index) == (
        "J Matern Fetal Neonatal Med"
    )


def test_index_source_already_an_abbreviation_resolves_to_itself():
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("Int J Tuberc Lung Dis", index) == "Int J Tuberc Lung Dis"


def test_index_ambiguous_key_maps_to_none_never_picked_arbitrarily():
    # "Journal of ambiguous studies" and "The journal of ambiguous studies :
    # official journal of the fictitious society for ambiguity" normalize to
    # the identical key but carry DIFFERENT MedAbbr values (J Ambig Stud A /
    # J Ambig Stud B) -- must map to None, never arbitrarily pick one, since
    # a wrong journal fed to ECitMatch produces a confidently WRONG PMID.
    index, ambiguous_count = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("Journal of Ambiguous Studies", index) is None
    assert ambiguous_count >= 1
    # The individual abbreviations are NOT ambiguous with each other and
    # must still resolve on their own.
    assert nlm_abbreviation("J Ambig Stud A", index) == "J Ambig Stud A"
    assert nlm_abbreviation("J Ambig Stud B", index) == "J Ambig Stud B"


# ---------------------------------------------------------------------------
# nlm_abbreviation -- variant retry (issue #21 round 2): trailing period,
# bracket suffix, colon split. Real corpus cases confirmed live 2026-08-14
# against the actual NLM catalogue.
# ---------------------------------------------------------------------------


def test_variant_trailing_period_still_resolves():
    # normalize_journal_name already strips a trailing "." as punctuation
    # (see _NON_WORD_WS_RE), so this doesn't exercise anything the raw-source
    # lookup wouldn't already handle on its own -- it pins that the rule-2
    # rewrite in _source_variants exists and doesn't break a case that
    # already resolves. Deliberately NOT
    # "International Journal of Gynecology and Obstetrics." -- that fails
    # for an unrelated British/American spelling reason even after stripping
    # the period; see the module's "what NOT to do" note.
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("International Journal of Tuberculosis and Lung Disease.", index) == (
        "Int J Tuberc Lung Dis"
    )


def test_variant_bracket_suffix_pre_bracket_wins():
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("Trials [electronic Resource]", index) == "Trials"


def test_variant_bracket_suffix_contents_wins():
    # Depends on the " = " parallel-title strip in normalize_journal_name
    # (test_normalize_journal_name_drops_parallel_title): without it, the
    # catalogue's "Canadian journal of anaesthesia = Journal canadien
    # d'anesthesie" JournalTitle normalizes as one blob that never equals
    # "Canadian Journal of Anaesthesia" alone.
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("Journal Canadien d'Anesthesie [Canadian Journal of Anaesthesia]", index) == (
        "Can J Anaesth"
    )


def test_variant_bracket_suffix_pre_bracket_transliteration_wins():
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert (
        nlm_abbreviation(
            "Zhonghua Jie He He Hu Xi za Zhi [Chinese Journal of Tuberculosis and Respiratory Diseases]",
            index,
        )
        == "Zhonghua Jie He He Hu Xi Za Zhi"
    )


def test_variant_colon_split_left_wins():
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("Journal of Obstetrics & Gynaecology Canada: JOGC", index) == (
        "J Obstet Gynaecol Can"
    )
    assert nlm_abbreviation("BJOG: an International Journal of Obstetrics & Gynaecology", index) == "BJOG"
    # Split on the FIRST colon only -- the left side here must be
    # "Dissertation Abstracts International", not "Dissertation Abstracts
    # International: Section B".
    assert (
        nlm_abbreviation(
            "Dissertation Abstracts International: Section B: The Sciences and Engineering", index
        )
        == "Diss Abstr Int"
    )


def test_variant_colon_split_right_wins():
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("JEMDS: Journal of Evolution of Medical and Dental Sciences", index) == (
        "J Evol Med Dent Sci"
    )


def test_source_variants_splits_spaced_hyphen_subtitle():
    # Real corpus case (issue #17 audit, PMID 7500389): NLM only catalogues
    # "Journal of Trauma"; the Cochrane reference.source carries the fuller
    # "Journal of Trauma - Injury, Infection and Critical Care" with a
    # SPACED hyphen subtitle separator (not a colon, so rule 4 never fires).
    variants = _source_variants("Journal of Trauma - Injury, Infection and Critical Care")
    assert "Journal of Trauma" in variants


def test_source_variants_does_not_split_word_internal_hyphen():
    # "Evidence-Based" has no whitespace around its hyphen -- must not be
    # treated as a dash-separated subtitle. (normalize_journal_name would
    # fold the hyphen to a space anyway, so this pins _source_variants
    # itself rather than relying on that downstream fold to mask a bug.)
    variants = _source_variants("Evidence-Based Complementary and Alternative Medicine")
    assert variants == ["Evidence-Based Complementary and Alternative Medicine"]


def test_has_spaced_dash_subtitle_true_for_spaced_dash():
    # Public helper (issue #17 step 7's commander-review mandatory fix 3) --
    # tasks/resolve_task2_pmids.py's _citation_matcher_cache_key uses this to
    # decide, without reaching into the private _HYPHEN_SUBTITLE_RE, whether
    # the new rule 5 split could possibly affect a given source.
    assert has_spaced_dash_subtitle("Journal of Trauma - Injury, Infection and Critical Care") is True


def test_has_spaced_dash_subtitle_false_for_word_internal_hyphen():
    assert has_spaced_dash_subtitle("Evidence-Based Complementary and Alternative Medicine") is False


def test_has_spaced_dash_subtitle_false_for_plain_or_empty_source():
    assert has_spaced_dash_subtitle("Journal of Tests") is False
    assert has_spaced_dash_subtitle("") is False


def test_variant_hyphen_subtitle_split_resolves_journal_of_trauma():
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert (
        nlm_abbreviation("Journal of Trauma - Injury, Infection and Critical Care", index)
        == "J Trauma"
    )


def test_variant_hyphen_subtitle_split_does_not_break_hyphenated_journal_name():
    # Evidence-Based Complementary and Alternative Medicine's own hyphen is
    # word-internal (no surrounding whitespace) and must resolve via the raw
    # source / existing punctuation-folding, not a spurious dash split.
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert (
        nlm_abbreviation("Evidence-Based Complementary and Alternative Medicine", index)
        == "Evid Based Complement Alternat Med"
    )


def test_variant_ambiguous_key_still_yields_none():
    # A colon-suffixed query whose LEFT side normalizes to the fixture's
    # deliberately ambiguous key ("Journal of ambiguous studies" / "The
    # journal of ambiguous studies : official journal of..." -> MedAbbr
    # "J Ambig Stud A" / "J Ambig Stud B") must still resolve to None -- the
    # "never guess" guarantee applies to every variant, not just the raw
    # source.
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("Journal of Ambiguous Studies: A Journal", index) is None


# ---------------------------------------------------------------------------
# load_journal_index / nlm_abbreviation -- missing-catalogue fallback.
# ---------------------------------------------------------------------------


def test_load_journal_index_missing_file_returns_none(tmp_path):
    assert load_journal_index(tmp_path / "does_not_exist.txt") is None


def test_load_journal_index_reads_real_fixture(tmp_path):
    index = load_journal_index(FIXTURE_PATH)
    assert index is not None
    assert nlm_abbreviation("Nicotine & Tobacco Research", index) == "Nicotine Tob Res"


def test_nlm_abbreviation_none_index_returns_none():
    assert nlm_abbreviation("Anything At All", None) is None


def test_nlm_abbreviation_empty_source_returns_none():
    index, _ambiguous = build_journal_index(_fixture_entries())
    assert nlm_abbreviation("", index) is None


# ---------------------------------------------------------------------------
# fetch_nlm_journal_catalogue -- re-fetch guard, injectable session.
# ---------------------------------------------------------------------------


def test_fetch_nlm_journal_catalogue_downloads_when_absent(tmp_path):
    dest = tmp_path / "nlm_journals" / "J_Entrez.txt"
    session = _FakeCatalogueSession("--------------------------------------------------------\n")
    result = fetch_nlm_journal_catalogue(dest, session=session)
    assert result == dest
    assert dest.exists()
    assert session.get_calls == 1


def test_fetch_nlm_journal_catalogue_resume_skips_network(tmp_path):
    dest = tmp_path / "J_Entrez.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("already cached", encoding="utf-8")
    # BoomSession proves resume genuinely never touches the network.
    result = fetch_nlm_journal_catalogue(dest, session=BoomSession())
    assert result == dest
    assert dest.read_text(encoding="utf-8") == "already cached"


def test_fetch_nlm_journal_catalogue_force_redownloads(tmp_path):
    dest = tmp_path / "J_Entrez.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("stale", encoding="utf-8")
    session = _FakeCatalogueSession("fresh")
    fetch_nlm_journal_catalogue(dest, session=session, force=True)
    assert session.get_calls == 1
    assert dest.read_text(encoding="utf-8") == "fresh"


def test_fetch_nlm_journal_catalogue_no_leftover_part_file(tmp_path):
    dest = tmp_path / "J_Entrez.txt"
    session = _FakeCatalogueSession("content")
    fetch_nlm_journal_catalogue(dest, session=session)
    assert not (dest.parent / (dest.name + ".part")).exists()
