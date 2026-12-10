import pytest

from cochrane_bench.corpus.manifest import iter_jsonl_fields
from cochrane_bench.paths import resolve_tiers, tier_paths
from cochrane_bench.text_utils import (
    author_names_equal,
    citation_author_key,
    citation_match_key,
    citation_squash_key,
    extract_cochrane_id,
    is_hit_count_lines,
    is_search_noise_line,
    journals_match,
    keys_reconcile,
    keys_reconcile_loose,
    normalize_dashes,
    normalize_title,
    numeric_runs_equal,
    split_author_name,
    strip_study_id_suffix,
    study_key,
    titles_near_match,
)


def test_tier_paths_rejects_bad_tier():
    with pytest.raises(ValueError):
        tier_paths("cc-by-sa")
    with pytest.raises(ValueError):
        tier_paths("all")  # "all" is not a concrete tier


def test_tier_paths_are_separated(tmp_path):
    by = tier_paths("cc-by", root=tmp_path)
    nc = tier_paths("cc-by-nc", root=tmp_path)
    # Every path must live under its own tier subtree -- no shared file.
    for key in by:
        # Normalise the OS separator so the assertions hold on Windows too.
        by_str = str(by[key]).replace("\\", "/")
        assert "cc-by-nc" not in by_str
        assert str(by[key]) != str(nc[key])
        assert "/cc-by/" in by_str.replace("cc-by-nc", "X") or key == "reports"


def test_resolve_tiers():
    assert resolve_tiers("all") == ["cc-by", "cc-by-nc"]
    assert resolve_tiers("cc-by") == ["cc-by"]
    with pytest.raises(ValueError):
        resolve_tiers("nope")


def test_normalize_dashes():
    # en dash / non-breaking hyphen fold to ascii hyphen
    assert normalize_dashes("SAGE‑547") == "SAGE-547"
    assert normalize_dashes("a–b") == "a-b"


def test_strip_study_id_suffix():
    assert strip_study_id_suffix("Deligiannidis 2021 {published data only}") == "Deligiannidis 2021"
    assert strip_study_id_suffix("Kanes 2017 [published and unpublished]") == "Kanes 2017"


def test_study_key_matches_across_dash_variants():
    assert study_key("Smith–2020 {published}") == study_key("Smith-2020")


def test_extract_cochrane_id():
    assert extract_cochrane_id("Cochrane Database Syst Rev. 2026(3):CD015882") == "CD015882"
    assert extract_cochrane_id("no id here") is None


def test_keys_reconcile():
    # exact match
    assert keys_reconcile("smith 2019", "smith 2019")
    # word-boundary prefix: a trial-registry id appended to the shorter key
    # (the common "References to included studies" vs "Characteristics"
    # caption asymmetry this helper exists to bridge)
    assert keys_reconcile(
        "2v4v draper 2013-uk", "2v4v draper 2013-uk euctr2008-006773-32-gb"
    )
    assert keys_reconcile("smith 2019", "smith 2019 nct01")
    # order-independent
    assert keys_reconcile("smith 2019 nct01", "smith 2019")
    # no word boundary -- must NOT conflate genuinely distinct sibling studies
    assert not keys_reconcile("smith 2019", "smith 2019a")
    assert not keys_reconcile("smith 2019", "jones 2020")
    # empty key never reconciles with anything (even another empty key would
    # be meaningless to match on)
    assert not keys_reconcile("", "smith 2019")


def test_keys_reconcile_loose():
    """Warning-triage variant used only by
    cochrane_xml._reconcile_study_ids -- Task 2 gold matching stays on the
    strict keys_reconcile above. Cases are the verified real-corpus mismatch
    patterns from the 12 remaining NC-tier reconcile warnings (issue #11)."""
    # (a) trailing single-letter year suffix: one reference covering several
    # per-site Characteristics tables.
    assert keys_reconcile_loose("drain 2014", "drain 2014a")
    # diacritics folded on both sides.
    assert keys_reconcile_loose("penata 2016", "peñata 2016")
    # (b) leading surname particle dropped on one side.
    assert keys_reconcile_loose("rie 2013", "van rie 2013")
    assert keys_reconcile_loose("palud 2014", "le palud 2014")
    # (c) inserted middle initial.
    assert keys_reconcile_loose("kim 2015", "kim ch 2015")
    # diacritics + (a) year-letter strip + country-code tail (the tail is
    # tolerated for free by keys_reconcile's own word-boundary-prefix rule
    # once the year-letter suffix is stripped -- no extra transform needed).
    assert keys_reconcile_loose(
        "gonzález 2014", "gonzalez 2014a ben gab moz tan"
    )

    # Distinct lettered sibling studies must NOT reconcile -- the whole
    # point of the both-sides guard: a candidate pair always keeps at least
    # one side untransformed, so "2019a"/"2019b" can never both fold to the
    # same bare-year key at once.
    assert not keys_reconcile_loose("smith 2019a", "smith 2019b")
    # Year typo -- not a pattern any transform covers; stays warned for a
    # human validator.
    assert not keys_reconcile_loose("osman 2991", "osman 1992")
    # Leading non-particle token ("rv1") -- no rule covers an arbitrary
    # prefixed token, only the specific particle list.
    assert not keys_reconcile_loose("anh 2011", "rv1 anh 2011-phl")
    # Completely different studies.
    assert not keys_reconcile_loose("smith 2019", "jones 2019")

    # Everything keys_reconcile already accepts must still be accepted.
    assert keys_reconcile_loose("smith 2019", "smith 2019")
    assert keys_reconcile_loose(
        "2v4v draper 2013-uk", "2v4v draper 2013-uk euctr2008-006773-32-gb"
    )
    assert keys_reconcile_loose("smith 2019", "smith 2019 nct01")
    assert keys_reconcile_loose("smith 2019 nct01", "smith 2019")
    assert not keys_reconcile_loose("", "smith 2019")


def test_is_search_noise_line():
    """Segments that are neither a search-strategy line nor a real database
    heading -- shared by the JATS blob-paragraph pass (cochrane_xml) and the
    Supplementary-Material HTML segment pass (cochrane_supplementary_html)."""
    # A visual dash/underscore ruler.
    assert is_search_noise_line("--------------------------------")
    assert is_search_noise_line("____________")
    # "Search Date:" / "Date last searched:" / "Date searched:" run notes.
    assert is_search_noise_line("Search Date: 1 January 2015")
    assert is_search_noise_line("Date last searched: 13 August 2024")
    assert is_search_noise_line("Date searched: 13 August 2024")
    # F6: a bare "Search Strategy:"/"Search Strategies" section label, with
    # or without the trailing colon.
    assert is_search_noise_line("Search Strategy:")
    assert is_search_noise_line("search strategy")
    assert is_search_noise_line("Search Strategies")
    assert is_search_noise_line("SEARCH STRATEGY:")

    # A real heading that merely CONTAINS the phrase must NOT be treated as
    # noise -- the label rule is anchored at both ends.
    assert not is_search_noise_line("CENTRAL search strategy")
    assert not is_search_noise_line("Search strategy for MEDLINE (Ovid)")
    # An ordinary database heading / search line is not noise.
    assert not is_search_noise_line("Ovid FAKEBASE(R) 1946 to Present")
    assert not is_search_noise_line("1 exp fake-antagonists/ (76928)")


def test_is_hit_count_lines():
    """P1/P2c: a per-line RESULT-COUNT column/row (a "Searches |
    Results"/"Hits" table's count column, a Supplementary-Material HTML
    export's transposed query-then-count sequence, or a single-count
    strategy the table/flat-pass collapsed to one line) rather than genuine
    query text -- shared by the JATS table parser's gutter-join path, its
    standard per-column pass, its final strategy-level filter in
    _parse_search_strategies, and the HTML parser's final-strategy filter."""
    assert is_hit_count_lines(["870", "1,788"])
    assert is_hit_count_lines(["4054", "1221", "5241"])
    assert is_hit_count_lines(["23 079", "42"])  # internal-whitespace separator
    # P2c: a SINGLE all-numeric line is sufficient on its own -- it is never
    # a real query line either way (>=2 missed the equally common
    # single-count shapes: a table-mangled column reduced to one row, a
    # flat-appendix strategy whose only content collapsed to one count).
    assert is_hit_count_lines(["870"])
    assert not is_hit_count_lines([])
    # Real query text is not hit-count text, single line or multi.
    assert not is_hit_count_lines(["1 exp Foo/"])
    assert not is_hit_count_lines(["1 exp Foo/", "2 foo*.tw."])
    assert not is_hit_count_lines(
        ['S1 (MM "Prenatal Care")', 'S2 (MM "Perinatal Care")']
    )
    # Empty entries are ignored, not counted against the >=80% threshold.
    assert is_hit_count_lines(["870", "", "1,788"])


def test_citation_match_key_strips_trailing_period():
    # A PubMed ArticleTitle almost always ends with a period the Cochrane
    # reference title never carries.
    assert citation_match_key("A Trial of X.") == citation_match_key("A Trial of X")
    assert citation_match_key("A Trial of X.") == "a trial of x"


def test_citation_match_key_strips_translated_title_brackets():
    assert citation_match_key("[Some translated title].") == citation_match_key("Some translated title")


def test_citation_match_key_diacritic_insensitive():
    assert citation_match_key("Zürcher") == citation_match_key("Zurcher")
    assert citation_match_key("Sitjà-Rabert") == citation_match_key("Sitja-Rabert")


def test_citation_match_key_differs_from_normalize_title():
    # normalize_title deliberately keeps punctuation (it backs
    # study_key()/_title_year_cache_key, whose cached rows must stay valid);
    # citation_match_key strips it -- the two must never be interchangeable.
    text = "Community outreach: An indicator."
    assert citation_match_key(text) != normalize_title(text)
    assert citation_match_key(text) == "community outreach an indicator"


def test_citation_match_key_genuinely_different_titles_still_differ():
    assert citation_match_key("Risk factors for recurrence of tuberculosis.") != citation_match_key(
        "Fatores de risco para a recidiva da tuberculose"
    )


def test_citation_author_key_diacritic_insensitive():
    assert citation_author_key("Terré-Rull") == citation_author_key("Terre-Rull")


# ---------------------------------------------------------------------------
# journals_match (issue #17's definition-of-done audit): PackageReferenceEvidence
# .source vs ArticleRecord.journal, used by verify_candidate as a
# corroborating signal.
# ---------------------------------------------------------------------------


def test_journals_match_exact():
    assert journals_match("Clinical Microbiology and Infection", "Clinical Microbiology and Infection") is True


def test_journals_match_token_containment_lancet():
    # PubMed decorates the plain journal title with "The"/a trailing period.
    assert journals_match("Lancet Infectious Diseases", "The Lancet. Infectious diseases") is True


def test_journals_match_token_containment_clinical_microbiology():
    ref = "Clinical Microbiology and Infection"
    cand = (
        "Clinical microbiology and infection : the official publication of the "
        "European Society of Clinical Microbiology and Infectious Diseases"
    )
    assert journals_match(ref, cand) is True


def test_journals_match_token_containment_maternal_fetal_medicine():
    ref = "Journal of Maternal-Fetal & Neonatal Medicine"
    cand = (
        "The journal of maternal-fetal & neonatal medicine : the official journal of "
        "the European Association of Perinatal Medicine"
    )
    assert journals_match(ref, cand) is True


def test_journals_match_diabetes_diabetes_care_rejects():
    # Real corpus pair: reference "Bril 2018, Diabetes" is an ADA conference
    # abstract in the journal *Diabetes*; PMID 31332029 is an unrelated
    # article in the DIFFERENT journal *Diabetes Care*. A plain substring/
    # containment check with no token-count floor would wrongly accept this
    # -- "Diabetes" is a literal prefix of "Diabetes Care" both as a
    # substring and as a single-token subset.
    assert journals_match("Diabetes", "Diabetes Care") is False
    assert journals_match("Diabetes Care", "Diabetes") is False


def test_journals_match_single_token_shorter_side_rejected():
    # Generic single-token-shorter-side case (distinct journal), confirming
    # the 2-token floor is not specific to the Diabetes/Diabetes Care pair.
    assert journals_match("Cell", "Cell Metabolism") is False


def test_journals_match_reversed_word_order_rejects():
    # Two DIFFERENT real journals whose names share the same two words in
    # different order -- token-SET containment alone would wrongly accept
    # this (both are >= 2 tokens, so the floor above does not catch it
    # either); requiring the shorter side's tokens to appear in the SAME
    # ORDER in the longer side is what rejects it. Checked both argument
    # orders since "shorter"/"longer" is decided by token count, not by
    # which parameter each string was passed as.
    assert journals_match("Diabetes Care", "Primary Care Diabetes") is False
    assert journals_match("Primary Care Diabetes", "Diabetes Care") is False


def test_journals_match_noncontiguous_subsequence_accepts():
    # Real ANZJOG pair: PubMed inserts "and" in the MIDDLE of the shorter
    # title (between "obstetrics" and "gynaecology"), not just at an end --
    # "&" normalizes away on both sides via citation_match_key. A
    # CONTIGUOUS-sublist check would reject this; the subsequence check
    # (order preserved, gaps allowed) still accepts it.
    ref = "Australian & New Zealand Journal of Obstetrics & Gynaecology"
    cand = "The Australian & New Zealand journal of obstetrics and gynaecology"
    assert journals_match(ref, cand) is True


def test_journals_match_empty_side_rejected():
    assert journals_match("", "Diabetes Care") is False
    assert journals_match("Diabetes Care", "") is False
    assert journals_match("", "") is False


# ---------------------------------------------------------------------------
# journals_match -- colon-subtitle rule (issue #17's definition-of-done
# audit, follow-up): a single-token journal name ("BJOG", "Gut") hits the
# 2-token floor above and so cannot accept via containment at all, even
# though PubMed's decorated form unambiguously names the same journal via a
# colon-introduced subtitle.
# ---------------------------------------------------------------------------


def test_journals_match_colon_subtitle_bjog_accepts():
    assert journals_match("BJOG", "BJOG : an international journal of obstetrics and gynaecology") is True


def test_journals_match_colon_subtitle_gut_accepts():
    assert journals_match("Gut", "Gut : journal of the British Society of Gastroenterology") is True


def test_journals_match_no_colon_extra_word_still_rejected():
    # The colon rule must never generalize to "any single-token journal name
    # is a prefix of a longer one" -- with no colon to split on, "Blood"
    # (like "Diabetes" above) stays rejected against "Blood advances", a
    # genuinely different journal.
    assert journals_match("Blood", "Blood advances") is False


# ---------------------------------------------------------------------------
# journals_match -- leading-"The" strip (issue #17 comment 5445770162): the
# full matrix from the fix's own docstring, confirming it flips EXACTLY the
# renamed-journal (Ehrlich) pair and changes nothing else -- including every
# pre-existing docstring example and guard pair re-asserted here unchanged.
# ---------------------------------------------------------------------------


def test_journals_match_renamed_journal_pubmed_side_shorter_accepts():
    # THE bug this fix exists for: real corpus case (Ehrlich 2002, PMID
    # 12435927) -- NLM indexes the journal's FORMER name ("The Journal of
    # trauma") as a separate catalogue entry from the CURRENT name the
    # Cochrane reference cites ("Journal of Trauma and Acute Care Surgery").
    # Before the fix this was False: the PubMed side is the SHORTER one, so
    # "the" sits in the token list that must be found as a subsequence, not
    # skipped as a gap -- and the reference's tokens contain no "the" for it
    # to match against.
    assert journals_match("Journal of Trauma and Acute Care Surgery", "The Journal of trauma") is True


def test_journals_match_renamed_journal_pubmed_side_longer_still_accepts():
    # The mirror image (candidate LONGER, carries "the") already worked
    # before this fix -- via the accident this fix removes (a "the" sitting
    # in the longer side is just a subsequence gap) -- and must still work
    # after it (now via exact-key equality once "the" is dropped from both
    # sides, not via the accident).
    assert journals_match("Journal of Infectious Diseases", "The Journal of infectious diseases") is True


def test_journals_match_anzjog_still_accepts():
    assert journals_match(
        "Australian & New Zealand Journal of Obstetrics & Gynaecology",
        "The Australian & New Zealand journal of obstetrics and gynaecology",
    ) is True


def test_journals_match_clinical_microbiology_still_accepts():
    ref = "Clinical Microbiology and Infection"
    cand = (
        "Clinical microbiology and infection : the official publication of the "
        "European Society of Clinical Microbiology and Infectious Diseases"
    )
    assert journals_match(ref, cand) is True


def test_journals_match_maternal_fetal_medicine_still_accepts():
    ref = "Journal of Maternal-Fetal & Neonatal Medicine"
    cand = (
        "The journal of maternal-fetal & neonatal medicine : the official journal of "
        "the European Association of Perinatal Medicine"
    )
    assert journals_match(ref, cand) is True


def test_journals_match_lancet_respiratory_medicine_still_accepts():
    assert journals_match("Lancet Respiratory Medicine", "The Lancet. Respiratory medicine") is True


def test_journals_match_international_journal_infectious_diseases_still_accepts():
    ref = "International Journal of Infectious Diseases"
    cand = "International journal of infectious diseases : IJID : official publication of the International Society for Infectious Diseases"
    assert journals_match(ref, cand) is True


def test_journals_match_bjog_colon_subtitle_still_accepts():
    assert journals_match("BJOG", "BJOG : an international journal of obstetrics and gynaecology") is True


def test_journals_match_gut_colon_subtitle_still_accepts():
    assert journals_match("Gut", "Gut : journal of the British Society of Gastroenterology") is True


def test_journals_match_diabetes_diabetes_care_still_rejects():
    # 2-token floor / Bril guard -- unaffected, neither side carries "the".
    assert journals_match("Diabetes", "Diabetes Care") is False


def test_journals_match_blood_blood_advances_still_rejects():
    assert journals_match("Blood", "Blood advances") is False


def test_journals_match_diabetes_care_primary_care_diabetes_still_rejects():
    # Order guard -- unaffected, neither side carries "the".
    assert journals_match("Diabetes Care", "Primary Care Diabetes") is False


# ---------------------------------------------------------------------------
# citation_match_key -- trademark/registered/copyright signs, Greek letters,
# and the handful of Latin letters NFKD leaves intact (issue #17, chunk A).
# ---------------------------------------------------------------------------


def test_citation_match_key_strips_trademark_sign():
    # Real corpus cases: "CapitalBio™", "Panbio™", "CLINITEST®".
    assert citation_match_key("CapitalBio™ MTB/NTM kit") == citation_match_key("CapitalBio MTB/NTM kit")
    assert citation_match_key("CLINITEST® reader") == citation_match_key("CLINITEST reader")


def test_citation_match_key_strips_circled_registered_sign():
    assert citation_match_key("ProductNameⓇ device") == citation_match_key("ProductName device")


def test_citation_match_key_greek_letter_transliterated_to_latin_spelling():
    # Real corpus cases: "PGF2α" vs "PGF2alpha", "400 μg" vs "400mug"
    # (the latter also needs citation_squash_key -- see that test below).
    assert citation_match_key("PGF2α") == citation_match_key("PGF2alpha")
    assert citation_match_key("400 μg") == citation_match_key("400 mug")


def test_citation_match_key_latin_letter_fold():
    # Real corpus cases: "Akinci"/"Akıncı", "Hoj"/"Høj".
    assert citation_match_key("Akıncı") == citation_match_key("Akinci")
    assert citation_match_key("Høj") == citation_match_key("Hoj")


def test_citation_match_key_does_not_strip_bare_ascii_tm_text():
    # Real corpus cases "Xbox KinectTM"/"Wii SportsTM" spell the mark out as
    # literal ASCII "TM" -- too dangerous to blanket-strip (could be part of
    # a real word), so these are reconciled by the fuzzy-ratio branch
    # (titles_near_match), not by citation_match_key itself.
    assert citation_match_key("Xbox KinectTM") == "xbox kinecttm"


# ---------------------------------------------------------------------------
# citation_squash_key / titles_near_match (issue #17, chunk A).
# ---------------------------------------------------------------------------


def test_citation_squash_key_removes_all_whitespace():
    assert citation_squash_key("versus prescriptive") == citation_squash_key("versusprescriptive")
    assert citation_squash_key("Trial-Reply") == citation_squash_key("Trial - Reply")


def test_citation_squash_key_lost_space_next_to_trademark_sign():
    # PMID 29246776: PubMed's ArticleTitle lost the space that should
    # separate a trademark-marked product name from the following word
    # ("Loopamp™MTBC" vs "Loopamp™ MTBC"). This pair's real PubMed year
    # (2018) differs from the reference's (2017), so it can never be used as
    # a verify_candidate test (year mismatch rejects unconditionally) --
    # exercised directly against citation_squash_key/titles_near_match
    # instead.
    a = "Evaluation of Loopamp™ MTBC detection kit for the diagnosis of tuberculosis"
    b = "Evaluation of Loopamp™MTBC detection kit for the diagnosis of tuberculosis"
    assert citation_squash_key(a) == citation_squash_key(b)
    assert titles_near_match(a, b) is True


def test_titles_near_match_ratio_threshold_accepts_source_typo():
    # PMID 2322329 (see also the verify_candidate-level test of the same
    # pair): source typos "conservtaive"/"spontanaous", ratio comfortably
    # above 0.95.
    a = "Surgical vs. conservative treatment for spontaneous ICH."
    b = "Surgical vs. conservtaive treatment for spontanaous ICH"
    assert titles_near_match(a, b) is True


def test_titles_near_match_ratio_just_under_threshold_is_a_known_false_negative():
    # Synthetic wording preserves the historical pair's sub-0.95 ratio.
    # PMID 34018294: ratio 0.94, just under the 0.95 floor. This documents
    # CURRENT behaviour, not a validated correct answer --
    # checked directly against NCBI EFetch, this pair is in fact the SAME
    # paper (Nortén H | BJOG | vol 129 | pages 151-9 | 2022 on both sides;
    # the Cochrane package's "self-managed" is a variant wording of the
    # published "medical"), so 0.95 rejecting it is a KNOWN FALSE NEGATIVE
    # the threshold costs, not evidence the threshold is correct. See
    # text_utils.py's comment above _TITLE_NEAR_MATCH_RATIO_THRESHOLD and
    # verify_candidate's docstring for the full evidence and why the
    # threshold is being left at 0.95 anyway.
    a = "10-year assessment of the use of guided training through lanterncraft: a retrospective lantern study"
    b = (
        "10-year assessment of the use of self-directed training through lanterncraft: "
        "A retrospective lantern study"
    )
    assert titles_near_match(a, b) is False


def test_titles_near_match_short_title_under_min_length_floor_rejects():
    # High ratio (0.9565) but both citation_match_key()s are well under the
    # 30-character floor -- a short generic title ("Corrigendum") must never
    # near-match purely because a single stray character barely moves the
    # ratio on a short string.
    assert titles_near_match("Corrigendum", "Corrigendumm") is False


def test_titles_near_match_exact_equal_short_titles_not_gated_by_length_floor():
    # The length floor only guards the FUZZY paths (squash/ratio); plain
    # citation_match_key equality is unconditional and is verify_candidate's
    # own responsibility, not titles_near_match's -- but confirm
    # citation_squash_key equality for an EXACT match (trivially also
    # squash-equal) is still short-circuited away by the floor, i.e. a
    # short but genuinely identical title relies on the caller's own exact
    # equality check, not on titles_near_match.
    assert titles_near_match("Letter", "Letter") is False


# ---------------------------------------------------------------------------
# titles_near_match -- protected-token / numeric guards (issue #17, chunk A
# round 2, finding 1): a character-similarity ratio alone admits same-
# author/same-year SIBLING publications that differ only by a short but
# semantically decisive word. These mirror the verify_candidate-level tests
# of the same five pairs in test_resolve_task2_pmids.py, exercised directly
# against titles_near_match to isolate the guard from the author/year gates.
# ---------------------------------------------------------------------------


def test_titles_near_match_negation_flip_rejects():
    # Failure mode: negation ("improves" vs "does not improve"). Ratio
    # 0.9686 -- above threshold without the guard.
    a = (
        "Extended-release naltrexone plus behavioural therapy improves survival in "
        "patients with severe opioid use disorder: a multicentre randomised controlled trial"
    )
    b = (
        "Extended-release naltrexone plus behavioural therapy does not improve survival in "
        "patients with severe opioid use disorder: a multicentre randomised controlled trial"
    )
    assert titles_near_match(a, b) is False


def test_titles_near_match_part_number_rejects():
    # Failure mode: part number ("Part I" vs "Part II"). Ratio 0.9952.
    a = "A prospective cohort study of long-term functional outcomes after traumatic brain injury in adults, Part I"
    b = "A prospective cohort study of long-term functional outcomes after traumatic brain injury in adults, Part II"
    assert titles_near_match(a, b) is False


def test_titles_near_match_dose_rejects():
    # Failure mode: dose ("10 mg" vs "20 mg"). Ratio 0.9926. Caught by the
    # numeric guard, which reads the raw title text independently of the
    # citation_match_key-based ratio/protected-token checks.
    a = (
        "A masked lantern comparison of 10 mg against placebo oral corvatide for "
        "brief recurrences of persistent glimmer imbalance syndrome"
    )
    b = (
        "A masked lantern comparison of 20 mg against placebo oral corvatide for "
        "brief recurrences of persistent glimmer imbalance syndrome"
    )
    assert titles_near_match(a, b) is False


def test_titles_near_match_dose_decimal_collision_rejects():
    # Failure mode: dose-decimal collision ("1.0 mg" vs "10 mg"). Ratio
    # 1.0000 on citation_match_key() alone -- "1.0" and "10" both strip to
    # the token "10", so only the RAW-text numeric guard (which keeps the
    # decimal point) tells them apart.
    a = "A randomised controlled trial of 1.0 mg misoprostol for induction of labour in term pregnancy with intact membranes"
    b = "A randomised controlled trial of 10 mg misoprostol for induction of labour in term pregnancy with intact membranes"
    assert titles_near_match(a, b) is False


def test_titles_near_match_protocol_vs_results_rejects():
    # Failure mode: protocol vs results ("...trial" vs "...trial
    # protocol"). Ratio 0.9573.
    a = "Effectiveness of early supported discharge services for stroke patients: a randomised controlled trial"
    b = "Effectiveness of early supported discharge services for stroke patients: a randomised controlled trial protocol"
    assert titles_near_match(a, b) is False


def test_titles_near_match_protected_token_present_on_both_sides_still_accepts():
    # PMID 39432275: "reply" appears on BOTH titles, so the protected-token
    # guard (which only fires on tokens that DIFFER between the two titles)
    # must not reject this pair.
    a = "Long-term outcomes after early mobilisation in critical illness trial - reply"
    b = "Long-term outcomes after early mobilisation in critical illness Trial-Reply."
    assert titles_near_match(a, b) is True


def test_titles_near_match_numeric_guard_applies_to_squash_path_too():
    # The numeric guard runs before EITHER acceptance path -- including
    # citation_squash_key equality (verified squash-equal below), which
    # (being computed on top of citation_match_key) would otherwise treat
    # "1.0" and "10" as identical just like the ratio path does.
    a = "A randomised controlled trial of 1.0 mg misoprostol for induction of labour in nulliparous women with unfavourable cervix"
    b = "A randomised controlled trial of 10mg misoprostol for induction of labour in nulliparous women with unfavourable cervix"
    assert citation_squash_key(a) == citation_squash_key(b)
    assert titles_near_match(a, b) is False


# ---------------------------------------------------------------------------
# titles_near_match / numeric_runs_equal -- number-word numeral folding and
# the differing-token pairing guard (PR #18 false-positive fix, branch
# fix/number-word-guard).
# ---------------------------------------------------------------------------


def test_titles_near_match_spelled_out_number_word_false_positive_rejects():
    # Real false positive found in PRODUCED Task-2 PMID resolution data (PR
    # #18 audit), not a hypothetical: PMID 32343994, "Ikonomidis I" on both
    # sides, 2020 on both sides, ratio ~0.97 -- but "after one month of use"
    # and "after four months of use" are two DISTINCT publications by the
    # same group (a 1-month report and a 4-month report). Before PR #18 this
    # pair was rejected (the old rule required exact title equality); PR
    # #18's ratio-based near-match loosening let it back in because neither
    # "one" nor "four" is a digit, so the pre-existing digit-only numeric
    # guard never saw them -- it is exactly the "10 mg"/"20 mg" failure mode
    # the guard was written for, wearing words instead of digits.
    a = "Effects of electronic cigarette on platelet and vascular function after one month of use"
    b = "Effects of electronic cigarette on platelet and vascular function after four months of use."
    assert titles_near_match(a, b) is False


def test_numeric_runs_equal_digit_and_number_word_forms_agree():
    # "6"/"six" must normalize to the identical numeral -- the digit-run
    # guard and the number-word fold have to produce the SAME
    # representation, not two different token spellings.
    a = "A randomised controlled trial of a new therapy after 6 months of follow-up in adult outpatients"
    b = "A randomised controlled trial of a new therapy after six months of follow-up in adult outpatients"
    assert numeric_runs_equal(a, b) is True
    assert titles_near_match(a, b) is True


def test_numeric_runs_equal_ordinal_word_and_ordinal_digit_agree():
    # "first" vs "1st" -- an ordinal spelled out vs its digit-suffixed form.
    assert (
        numeric_runs_equal(
            "Outcomes at the first follow-up visit after surgery",
            "Outcomes at the 1st follow-up visit after surgery",
        )
        is True
    )


def test_numeric_runs_equal_larger_cardinal_word_and_digit_agree():
    # "twenty" vs "20" -- a two-digit cardinal spelled out.
    assert (
        numeric_runs_equal(
            "A trial enrolling twenty participants with chronic pain",
            "A trial enrolling 20 participants with chronic pain",
        )
        is True
    )


def test_titles_near_match_pmid_24064887_numeric_token_exemption_stays_green():
    # PMID 24064887: dash-merged "1999-2011" (citation_match_key token
    # "19992011") vs word-separated "1999 to 2011" (tokens "1999"/"to"/
    # "2011") -- "19992011" does not read as a spelling variant of either
    # half, so numeric tokens must stay EXEMPT from the differing-token
    # pairing guard (see _unpaired_content_token_remains's docstring) even
    # after the number-word folding added alongside it.
    a = "The effect of glimmer center care on pediatric shimmer stability in Velmaria, 1999 to 2011."
    b = "The effect of glimmer centre care on paediatric shimmer stability in Velmaria, 1999-2011"
    assert titles_near_match(a, b) is True


def test_titles_near_match_unpaired_content_word_rejects():
    # A clean one-vs-one content-word mismatch with no textual relationship
    # at all ("adults"/"children") -- the differing-token pairing guard's
    # own contribution, not caught by any hand-listed protected token.
    a = "A randomised controlled trial of a new physiotherapy programme for chronic low back pain in adults"
    b = "A randomised controlled trial of a new physiotherapy programme for chronic low back pain in children"
    assert titles_near_match(a, b) is False


def test_titles_near_match_spelling_variant_content_word_accepts():
    # A genuine spelling-variant content-word difference must still accept
    # -- "haemoglobin"/"hemoglobin" (British/American spelling), high
    # character similarity.
    a = "A randomised controlled trial of iron supplementation and haemoglobin response in pregnant women"
    b = "A randomised controlled trial of iron supplementation and hemoglobin response in pregnant women"
    assert titles_near_match(a, b) is True


def test_titles_near_match_function_word_only_difference_accepts():
    # An inserted function word ("the") is never itself grounds for
    # rejection -- it is excluded from the differing-token guard entirely.
    a = "Corvatide for reduction of glimmer instability in a masked longitudinal lantern trial"
    b = "Corvatide for the reduction of glimmer instability in a masked longitudinal lantern trial"
    assert titles_near_match(a, b) is True


# ---------------------------------------------------------------------------
# split_author_name / author_names_equal (issue #17, chunk A).
# ---------------------------------------------------------------------------


def test_split_author_name_comma_shape():
    assert split_author_name("Adkison,S.E.") == ("Adkison", "S.E.")


def test_split_author_name_space_shape():
    assert split_author_name("Adriaens K") == ("Adriaens", "K")


def test_split_author_name_multi_word_surname_space_shape():
    # PMID 35100025: the old "cut at whichever of ','/' ' comes first" logic
    # truncated this to "Abd" -- splitting at the LAST token instead
    # recovers the full multi-word surname.
    assert split_author_name("Abd El-Kafy EM") == ("Abd El-Kafy", "EM")


def test_split_author_name_single_token_is_all_surname():
    assert split_author_name("Smith") == ("Smith", "")


def test_split_author_name_empty_string():
    assert split_author_name("") == ("", "")


def test_split_author_name_trailing_word_not_mistaken_for_initials():
    # A lowercase/mixed-case trailing token is a real surname word, not an
    # initials cluster -- must not be split off.
    assert split_author_name("Van Der Berg") == ("Van Der Berg", "")


def test_split_author_name_consumes_all_trailing_initials_tokens():
    # PMID 36963203 / PMC12178777 (study "Kuo 2023"), issue #17 chunk A
    # round 3: caught by a full-corpus re-verification of every stored
    # candidate PMID (verify_candidate re-run against cached EFetch records),
    # not by the unit suite -- this was a regression introduced by round 2's
    # _MIN_SURNAME_FRAGMENT_LEN raise, whose actual root cause is here. The
    # reference author "Kuo F L" has its initials cluster "FL" spaced out
    # across two tokens; the old "consume only the LAST token" logic mis-
    # split this as surname "Kuo F" / initials "L" (wrongly treating "F" as
    # part of a two-word surname), which then could only reconcile with
    # PubMed's "Kuo FL" via the fragment path -- and the round-2 length floor
    # rejected "kuo" (3 chars) there. Consuming every qualifying trailing
    # token fixes the split itself, so the exact-surname-equality path fires
    # instead and the fragment path is never even reached.
    assert split_author_name("Kuo F L") == ("Kuo", "F L")


def test_split_author_name_fix_3a_examples():
    # The four cases enumerated in the round-3 brief for the greedy-
    # trailing-initials-consumption fix, pinned individually so a future
    # "simplify back to last-token-only" change is caught immediately.
    assert split_author_name("Abd El-Kafy EM") == ("Abd El-Kafy", "EM")
    assert split_author_name("Le Goff J") == ("Le Goff", "J")
    assert split_author_name("Smith JA") == ("Smith", "JA")
    assert split_author_name("Ollier Q") == ("Ollier", "Q")


def test_author_names_equal_dropped_surname_particle():
    # PMID 35100025 / "Bonis" vs "De Bonis" (real cases).
    assert author_names_equal("El-Kafy E", "Abd El-Kafy EM") is True
    assert author_names_equal("Bonis", "De Bonis") is True


def test_author_names_equal_whitespace_squash():
    # Real case: "Le Goff,J." vs "LeGoff J".
    assert author_names_equal("Le Goff,J.", "LeGoff J") is True


def test_author_names_equal_dropped_fragment_requires_min_length():
    # A one-letter fragment must never match -- the length floor on the
    # surname-fragment rule.
    assert author_names_equal("E", "Abd El-Kafy EM") is False


def test_author_names_equal_bare_particle_does_not_reconcile_with_compound_surname():
    # issue #17, chunk A round 2, finding 5, superseded in round 3: a bare
    # surname particle ("van", "der", "del", "dos", "abd", ...) must never
    # reconcile with ANY compound surname sharing it, even though it denotes
    # a different person's surname on its own. Round 2 enforced this via a
    # length floor (_MIN_SURNAME_FRAGMENT_LEN raised 3 -> 4), which also
    # wrongly rejected genuine three-letter surnames (see the next test) --
    # round 3 replaced it with an audited particle stoplist
    # (_SURNAME_PARTICLES) and reverted the floor to 3. Pinned here
    # separately from the next test so neither behaviour gets "simplified"
    # back into a bare length check.
    assert author_names_equal("van", "van der Berg") is False
    assert author_names_equal("abd", "Abd El-Kafy") is False


def test_author_names_equal_genuine_three_letter_surname_fragment_reconciles():
    # issue #17, chunk A round 3: a genuine three-letter surname ("Kuo") must
    # reconcile with a compound/spaced form via the fragment path -- this is
    # exactly what the round-2 _MIN_SURNAME_FRAGMENT_LEN=4 floor wrongly
    # blocked, and what motivated replacing it with the particle stoplist
    # (previous test) instead of a length floor. "Kuo" is not a surname
    # particle, so it must still reconcile here even though it is only 3
    # characters -- unlike "van"/"abd" above.
    assert author_names_equal("Kuo", "Kuo Chen JH") is True


def test_author_names_equal_given_surname_swap():
    # Real cases: "Quentin,O." vs "Ollier Q" (PMID 35065265), "Devi,P.K." vs
    # "Pk D" (PMID 29120042), "Damaris,M." vs "Magdalene D". allow_swap must
    # be passed explicitly -- it defaults to False (see the next test) so
    # the caller (verify_candidate) controls when the swap rule may fire.
    assert author_names_equal("Quentin,O.", "Ollier Q", allow_swap=True) is True
    assert author_names_equal("Devi,P.K.", "Pk D", allow_swap=True) is True
    assert author_names_equal("Damaris,M.", "Magdalene D", allow_swap=True) is True


def test_author_names_equal_swap_rejected_without_allow_swap():
    # allow_swap defaults to False -- verify_candidate only passes True on
    # its exact-or-squash-equal title path (issue #17, chunk A round 2,
    # finding 4: the swap rule must not combine with the fuzzy-title ratio
    # branch, since stacking two loosened checks together is how a false
    # accept slips through).
    assert author_names_equal("Quentin,O.", "Ollier Q") is False


def test_author_names_equal_false_positive_guards_stay_rejected():
    # PMID 11793636: not a swap, not a fragment -- genuinely different
    # people.
    assert author_names_equal("Bugalho A", "Mategrano VA") is False
    # PMID 26216402: same -- neither a swap nor a fragment.
    assert author_names_equal("Llorens X", "Worthen-Chaudhari L") is False


def test_iter_jsonl_fields_streams_only_requested_fields(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        '{"candidate_id": "c1", "label": "included", "other": "x"}\n'
        "\n"  # blank line must be skipped
        '{"candidate_id": "c2", "label": "excluded", "other": "y"}\n',
        encoding="utf-8",
    )

    rows = list(iter_jsonl_fields(path, ["candidate_id", "label"]))
    assert rows == [
        {"candidate_id": "c1", "label": "included"},
        {"candidate_id": "c2", "label": "excluded"},
    ]
    assert all("other" not in r for r in rows)


def test_iter_jsonl_fields_missing_file_yields_nothing(tmp_path):
    assert list(iter_jsonl_fields(tmp_path / "missing.jsonl", ["a"])) == []


# ---------------------------------------------------------------------------
# journals_match -- the leading-"The" retry's CONTIGUOUS-PREFIX guard (this
# PR's review). An unconditional strip in front of the ordinary gap-tolerant
# subsequence test flips 53 corpus journal pairs from False to True, at least
# 27 of which are DIFFERENT journals: dropping "the" from the shorter side
# lets it match in the MIDDLE of the longer one. The retry requires the
# shorter key to HEAD the longer one, which is the shape every genuine
# renamed-journal pair has and none of these have.
# ---------------------------------------------------------------------------


def test_journals_match_the_retry_rejects_shorter_key_in_middle_of_longer():
    # "journal of infectious diseases" sits in the MIDDLE of "international
    # journal of infectious diseases" -- a different journal, not a rename.
    assert (
        journals_match(
            "International Journal of Infectious Diseases", "The Journal of infectious diseases"
        )
        is False
    )
    assert (
        journals_match("American Journal of Geriatric Psychiatry", "The American journal of psychiatry")
        is False
    )
    assert (
        journals_match("Nigerian Journal of Surgical Research", "The Journal of surgical research")
        is False
    )
    assert (
        journals_match("Japanese Journal of Infectious Diseases", "The Journal of infectious diseases")
        is False
    )
    assert (
        journals_match("American Journal of Emergency Medicine", "The Journal of emergency medicine")
        is False
    )


def test_journals_match_the_retry_needs_a_the_to_strip():
    # Nothing to strip on either side -> the retry never runs, so this pair
    # is decided by the first pass alone, exactly as before. "diabetes care"
    # heads "diabetes care" but "primary care diabetes" reorders it.
    assert journals_match("Diabetes Care", "Primary Care Diabetes") is False


def test_journals_match_the_retry_keeps_two_token_floor():
    # A one-token key after stripping is still below the floor -- the retry
    # runs the SAME rules, so it inherits that guard rather than bypassing it.
    assert journals_match("Blood", "The Blood advances") is False



@pytest.mark.parametrize("count", ["(1,042)", "[750]", "(23 079)", "[1.042]"])
def test_enclosed_hit_counts(count):
    assert is_hit_count_lines([count])
    assert not is_hit_count_lines(["S1 asthma " + count])


@pytest.mark.parametrize("prefix", [
    "Interface{dash}EBSCOhost Research Databases", "Search Screen{dash}Advanced Search",
    "Search modes{dash}Boolean/Phrase", "Limiters{dash}Published Date: 2016",
    "Expanders{dash}Related words", "Database{dash}CINAHL Plus with Full Text 871",
])
@pytest.mark.parametrize("dash", ["-", "‐", "–"])
def test_ebsco_run_metadata_prefixes(prefix, dash):
    from cochrane_bench.text_utils import is_ebsco_run_metadata

    assert is_ebsco_run_metadata("  " + prefix.format(dash=f" {dash} "))
    assert is_ebsco_run_metadata(prefix.format(dash=dash))


@pytest.mark.parametrize("text", [
    "Database: CINAHL", "Database - ", "Interface - Ovid", "CINAHL (Ebsco)",
    "S1 TI asthma", "S1 TI asthma Database ‐ CINAHL 871", "TI Search modes - Boolean/Phrase",
])
def test_ebsco_run_metadata_preserves_headings_and_queries(text):
    from cochrane_bench.text_utils import is_ebsco_run_metadata

    assert not is_ebsco_run_metadata(text)
