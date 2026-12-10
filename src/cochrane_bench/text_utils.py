"""Shared text-normalization helpers.

Cochrane XML varies review-to-review in punctuation and section titles.
Centralising normalization here (rather than duplicating it in each parser)
keeps title/study-id matching consistent across the codebase.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter

# Dash-like code points that show up inside study IDs, search lines and titles:
# hyphen (U+2010), non-breaking hyphen (U+2011), figure dash (U+2012),
# en dash (U+2013), em dash (U+2014), minus sign (U+2212).
_DASH_CHARS = "‐‑‒–—−"
_DASH_RE = re.compile(f"[{_DASH_CHARS}]")
_WS_RE = re.compile(r"\s+")


def normalize_dashes(text: str) -> str:
    """Fold all dash-like characters to an ASCII hyphen-minus."""
    return _DASH_RE.sub("-", text)


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace (incl. newlines) to a single space, trimmed."""
    return _WS_RE.sub(" ", text).strip()


def normalize_title(text: str) -> str:
    """Normalize a section/study title for matching.

    Lowercase, fold dashes, collapse whitespace, strip. Use for *matching*
    only; keep the original for display.
    """
    return normalize_whitespace(normalize_dashes(text)).lower()


def first_page(pages: str) -> str:
    """Extract and normalize the START of a page-range string.

    Shared by BOTH sides of a bibliographic-identity comparison --
    ``data_io/pubmed_client.parse_pubmed_xml`` runs a fetched PubMed
    record's ``StartPage``/``MedlinePgn`` through this function while
    parsing (populating ``schemas.ArticleRecord.first_page``), and
    ``tasks/resolve_task2_pmids.verify_candidate`` applies it to the
    Cochrane reference's own ``pages`` field at comparison time -- being ONE
    function used by both sides, rather than two similar snippets, is the
    whole point: any drift between two independently-written normalizations
    would silently break comparability between the two sources.

    Takes the part before the first dash (any dash-like character, folded
    to ASCII via :func:`normalize_dashes` first, so an en-dash/figure-dash
    range still splits correctly), then strips whitespace and lowercases.
    A string with no dash at all (e.g. an e-locator like ``"e0150487"``) is
    returned whole (lowercased).

    The range's END is deliberately ignored: PubMed's unabbreviated
    ``"151-159"`` and the Cochrane data package's abbreviated ``"151-9"``
    denote the identical page range, but their END values ("159" vs "9") do
    not compare equal at all -- only the START is a stable, comparable value
    across the two sources.

    >>> first_page("151-9")
    '151'
    >>> first_page("602-7")
    '602'
    >>> first_page("1089.e1-1089.e6")
    '1089.e1'
    >>> first_page("e0150487")
    'e0150487'
    >>> first_page("S40-1")
    's40'
    >>> first_page("")
    ''
    """
    if not pages:
        return ""
    return normalize_dashes(pages).split("-", 1)[0].strip().lower()


_NON_WORD_WS_RE = re.compile(r"[^\w\s]")

# ---------------------------------------------------------------------------
# Character folding applied BEFORE the NFKD/combining-mark step of
# citation_match_key -- for things NFKD does not fold away, or folds away
# *wrong* (into stray literal text rather than nothing). All three tables
# below feed a single str.translate() call (see _CITATION_CHAR_FOLD_TABLE).
#
# Trademark/registered/copyright/service-mark signs, plus the enclosed-
# alphanumeric ("circled letter") variants of the same four marks (e.g. the
# circled-R Ⓡ, U+24C7). These must be stripped BEFORE NFKD, not after: NFKD
# does not leave them untouched -- U+2122 (™) and U+2120 (℠) each have a
# compatibility decomposition to the literal ASCII letters "TM"/"SM", and
# each circled-letter form decomposes to a single bare letter (Ⓡ -> "R").
# Left alone, NFKD would turn e.g. "Loopamp™MTBC" into "LoopampTMMTBC" --
# stray text with no counterpart on a candidate title that never carried the
# mark at all, which is worse than doing nothing. Stripping the glyph itself
# first removes it cleanly instead. Real corpus cases: "CapitalBio™",
# "Panbio™", "CLINITEST®". The literal ASCII spellings ("Xbox KinectTM",
# "Wii SportsTM") are deliberately NOT stripped here -- "TM"/"R" as bare text
# is too dangerous to blanket-strip (could be part of a real word); those are
# instead reconciled by the fuzzy-ratio branch in titles_near_match().
_TRADEMARK_CHARS = "™®©℠ⒸⓅⓇⓈ"

# Greek letters -> their conventional Latin spelling. Real corpus cases:
# "PGF2α" vs "PGF2alpha", "400 μg" vs "400mug". NFKD does not touch Greek
# letters (they are not compatibility-equivalent to Latin ones), so this has
# to happen here rather than falling out of the existing NFKD step.
_GREEK_TO_LATIN: dict[str, str] = {
    "α": "alpha", "Α": "alpha",
    "β": "beta", "Β": "beta",
    "γ": "gamma", "Γ": "gamma",
    "δ": "delta", "Δ": "delta",
    "ε": "epsilon", "Ε": "epsilon",
    "ζ": "zeta", "Ζ": "zeta",
    "η": "eta", "Η": "eta",
    "θ": "theta", "Θ": "theta",
    "ι": "iota", "Ι": "iota",
    "κ": "kappa", "Κ": "kappa",
    "λ": "lambda", "Λ": "lambda",
    "μ": "mu", "Μ": "mu",
    "ν": "nu", "Ν": "nu",
    "ξ": "xi", "Ξ": "xi",
    "ο": "omicron", "Ο": "omicron",
    "π": "pi", "Π": "pi",
    "ρ": "rho", "Ρ": "rho",
    "σ": "sigma", "ς": "sigma", "Σ": "sigma",
    "τ": "tau", "Τ": "tau",
    "υ": "upsilon", "Υ": "upsilon",
    "φ": "phi", "Φ": "phi",
    "χ": "chi", "Χ": "chi",
    "ψ": "psi", "Ψ": "psi",
    "ω": "omega", "Ω": "omega",
}

# Latin letters NFKD leaves intact (they are not "letter + combining mark"
# decompositions, so the existing NFKD/drop-combining-marks step never
# touches them). Real corpus cases: "Akinci"/"Akıncı", "Hoj"/"Høj".
_LATIN_LETTER_FOLD: dict[str, str] = {
    "ı": "i", "İ": "i",
    "ø": "o", "Ø": "o",
    "ł": "l", "Ł": "l",
    "đ": "d", "Đ": "d",
    "ħ": "h",
    "ß": "ss",
    "æ": "ae", "Æ": "ae",
    "œ": "oe", "Œ": "oe",
    "þ": "th", "Þ": "th",
    "ð": "d", "Ð": "d",
}

_CITATION_CHAR_FOLD_TABLE = str.maketrans(
    {**{ch: "" for ch in _TRADEMARK_CHARS}, **_GREEK_TO_LATIN, **_LATIN_LETTER_FOLD}
)

# PubMed prepends this structural annotation to ArticleTitle itself (not a
# separate field) when the article has been retracted/withdrawn -- it is not
# part of the title the Cochrane reference carries. Real corpus case, PMID
# 20598577: the reference's title vs PubMed's "RETRACTED: <same title>".
# Stripped ONLY as a leading occurrence, case-insensitive,
# with an optional "ARTICLE" and the trailing colon -- covers "RETRACTED:",
# "RETRACTED ARTICLE:", and "WITHDRAWN:".
_RETRACTED_PREFIX_RE = re.compile(r"^\s*(retracted(\s+article)?|withdrawn)\s*:\s*", re.IGNORECASE)


def citation_match_key(text: str) -> str:
    """Normalize a bibliographic citation *title* for matching a Cochrane
    reference's title against a fetched PubMed ``ArticleTitle``.

    Deliberately separate from :func:`normalize_title` -- that function
    backs ``study_key()``/``_title_year_cache_key`` in
    ``tasks/resolve_task2_pmids.py``, whose cached rows (thousands of real
    network results in ``pmid_resolution_cache.jsonl``) must stay valid
    across this change, so it is never touched here.

    A PubMed ``ArticleTitle`` almost always ends with a trailing period, and
    a translated title is wrapped in ``[...]``; the Cochrane data package
    carries neither. Comparing via plain :func:`normalize_title` (which only
    lowercases/folds dashes/collapses whitespace) is therefore structurally
    guaranteed to reject an otherwise-identical title. This normalization
    additionally: strips a leading ``RETRACTED:``/``RETRACTED ARTICLE:``/
    ``WITHDRAWN:`` annotation PubMed prepends to the title itself (see
    ``_RETRACTED_PREFIX_RE``), folds trademark/registered/copyright/
    service-mark signs (including their enclosed-alphanumeric variants) away
    and transliterates Greek letters and a handful of Latin letters NFKD does
    not touch to their conventional Latin spelling (see
    ``_CITATION_CHAR_FOLD_TABLE`` above), then NFKD-decomposes and drops
    combining marks (so diacritic variants like ``terré-rull``/
    ``terre-rull`` compare equal), folds dashes, and then strips every
    character that is neither a word character nor whitespace -- which is
    what actually removes the trailing period and the ``[...]`` wrapper (and,
    incidentally, the now-folded-to-ASCII dash itself; harmless, since both
    sides of any comparison go through the same normalization).
    """
    text = _RETRACTED_PREFIX_RE.sub("", text)
    folded_chars = text.translate(_CITATION_CHAR_FOLD_TABLE)
    decomposed = unicodedata.normalize("NFKD", folded_chars)
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    folded = normalize_dashes(without_marks)
    stripped = _NON_WORD_WS_RE.sub("", folded)
    return normalize_whitespace(stripped).lower()


def citation_squash_key(text: str) -> str:
    """``citation_match_key()`` with ALL whitespace removed.

    Reconciles a lost/inserted space that a plain (whitespace-preserving)
    ``citation_match_key`` comparison would otherwise treat as a mismatch --
    real corpus cases: ``versusprescriptive`` vs ``versus prescriptive``,
    ``Trial-Reply`` vs ``Trial - Reply`` (the hyphen is itself stripped by
    ``citation_match_key``, leaving only the whitespace difference), and
    ``400mug`` vs ``400 μg`` (once the Greek letter has been transliterated
    to ``mu`` by ``citation_match_key`` itself). Used by
    :func:`titles_near_match` as an exact-equality fast path that is
    insensitive to word-spacing damage alone.
    """
    return citation_match_key(text).replace(" ", "")


# titles_near_match: threshold and length floor as named constants (rather
# than inline literals) so both the acceptance rule and its precision guard
# are visible at a glance and easy to re-tune together.
#
# 0.95 accepts every one of the 99 manually reviewed true-positive pairs
# (British/American spelling, trademark signs, Greek-letter/ligature/typo
# damage) with zero false positives among them.
#
# The nearest REJECTED pair at exact year+exact author, PMID 34018294 at
# ratio 0.94, used to be cited right here as the reason 0.95 is correct --
# documented as "a genuinely different paper" ("self-managed" vs "medical"
# abortion). Checked directly against NCBI EFetch, that claim is FALSE: the
# Cochrane reference is Nortén H | BJOG | vol 129 | pages 151-9 | 2022, and
# PMID 34018294 is Nortén H | BJOG: an international journal of obstetrics
# and gynaecology | vol 129, issue 1 | pages 151-159 | 2022 -- same journal,
# volume, page range, year, and first author. Two different papers cannot
# occupy the same journal/volume/pages; this is the SAME paper, and the
# Cochrane data package simply carries a variant wording of its title (see
# ``resolve_task2_pmids.verify_candidate``'s docstring, rule (2), for where
# this is also referenced). So 0.95 currently REJECTS this true match -- a
# KNOWN FALSE NEGATIVE the floor costs, not a precision success. The
# threshold stays at 0.95 anyway: one corrected example is far too thin a
# margin to re-tune a threshold measured against 99 manually reviewed pairs,
# and 0.94 vs 0.95 alone does not tell you which side of the line is wrong.
# Do not cite this pair again as a justification for why 0.95 is correct.
#
# Follow-up this points to: ``schemas.ArticleRecord`` carries no volume or
# first-page field, so nothing in ``verify_candidate`` -- including the
# journal-corroboration rules -- can see that this pair shares
# journal+volume+page range; it still falls through to the title-ratio
# check alone and fails only there. Parsing volume/first-page into
# ``ArticleRecord`` would let a future rule accept a pair like this on
# bibliographic identity without touching the title threshold at all -- but
# it needs a targeted re-fetch of ``efetch_record_cache.jsonl``, because
# every row already cached was produced by a parser that predates such a
# field (the same cache-staleness trap already documented for
# ``ArticleRecord.collective_authors`` in ``schemas.py``).
#
# A character-similarity ratio alone cannot be trusted at this threshold,
# though: it gets MORE permissive as titles get longer, so it will happily
# accept two DIFFERENT sibling publications (same authors/year) that differ
# only by a short but semantically decisive word -- "improves" vs "does not
# improve", "Part I" vs "Part II", "10 mg" vs "20 mg", a "protocol" suffix.
# See the protected-token / numeric guards below, which exist specifically
# to catch this class; do not "fix" a future false positive by raising this
# threshold instead of tightening a guard.
_TITLE_NEAR_MATCH_RATIO_THRESHOLD = 0.95
# 30 chars (on the SHORTER of the two keys): guards against a short, generic
# title ("Letter", "Corrigendum") trivially high-ratio-matching an unrelated
# one just by being short.
_TITLE_NEAR_MATCH_MIN_KEY_LEN = 30

# Number-word folding, shared by the numeral-run extraction below AND the
# differing-token pairing guard inside titles_near_match: a spelled-out
# cardinal/ordinal number word folds to its digit-string value, so "four
# months" and "4 months" -- or "6 months" and "six months" -- compare as the
# identical numeral rather than as two unrelated tokens on either side of a
# guard. Real false positive this closes: PR #18, PMID 32343994 --
# "...platelet and vascular function after one month of use" vs "...after
# four months of use", two distinct publications by the same group/year (a
# 1-month report and a 4-month report) that the pre-existing DIGIT-only
# guard could not tell apart because neither side had an actual digit.
# Compounds ("twenty-one", "four hundred") are NOT parsed as a single
# arithmetic value -- each word folds independently. That is enough to
# reconcile the corpus cases seen so far without needing full number-word
# parsing; a title using a compound consistently on both sides still folds
# to the same multi-token sequence.
_NUMBER_WORD_VALUES: dict[str, str] = {
    # Cardinals one..twenty, then the tens words, then the two multipliers.
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
    "ninety": "90", "hundred": "100", "thousand": "1000",
    # Ordinals first..twentieth.
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5",
    "sixth": "6", "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10",
    "eleventh": "11", "twelfth": "12", "thirteenth": "13", "fourteenth": "14",
    "fifteenth": "15", "sixteenth": "16", "seventeenth": "17",
    "eighteenth": "18", "nineteenth": "19", "twentieth": "20",
}

# Numeric runs, extracted from RAW (pre-normalization) title text. Digit
# runs keep internal "." and "," so a decimal/thousands separator survives
# -- deliberately NOT derived from citation_match_key(), which strips all
# punctuation and so folds "1.0" and "10" to the identical token "10" (the
# actual mechanism behind the dose-decimal false positive this guard exists
# to catch: "...trial of 1.0 mg misoprostol" vs "...trial of 10 mg
# misoprostol", ratio 1.0000 on citation_match_key but different doses).
#
# Alternated with a case-insensitive, word-boundary match on any
# _NUMBER_WORD_VALUES key -- sorted longest-first so a longer word is tried
# before a shorter one that happens to be its own prefix (e.g.
# "thirteen"/"thirteenth"; the trailing \b would reject the short match
# anyway, since "thirteen" immediately followed by "th" has no word boundary
# between them, but trying the longest alternative first avoids relying on
# that backtrack).
_NUMERIC_RUN_RE = re.compile(r"\d[\d.,]*")
_NUMBER_WORD_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_NUMBER_WORD_VALUES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_NUMERIC_TOKEN_RE = re.compile(f"{_NUMERIC_RUN_RE.pattern}|{_NUMBER_WORD_RE.pattern}", re.IGNORECASE)


def _extract_numeric_runs(text: str) -> list[str]:
    """Ordered list of numeral tokens in ``text`` (RAW, not citation-key
    normalized -- see ``_NUMERIC_TOKEN_RE``): each is either a digit run
    (trailing ``.``/``,`` stripped as a sentence/clause-boundary artifact --
    a genuine decimal or thousands separator never ends on the separator
    character itself, a real number reads ``1.0``/``10,000``, never
    ``1.``/``10,``) or a recognised cardinal/ordinal number word, folded to
    its digit-string value via ``_NUMBER_WORD_VALUES`` -- see that table's
    comment for why ("one month"/"four months", PMID 32343994)."""
    runs = []
    for match in _NUMERIC_TOKEN_RE.finditer(text):
        token = match.group(0)
        runs.append(token.rstrip(".,") if token[0].isdigit() else _NUMBER_WORD_VALUES[token.lower()])
    return runs


def numeric_runs_equal(a: str, b: str) -> bool:
    """True when ``a`` and ``b`` carry the identical ordered sequence of raw
    numeral tokens -- digit runs AND spelled-out number words folded to a
    common digit representation (see ``_extract_numeric_runs``). Applied
    unconditionally in :func:`titles_near_match` -- both its squash-equality
    and ratio paths -- because citation_match_key() itself (which both paths
    compare on) already collapses "1.0" and "10" to the same key, so a check
    built ON TOP of citation_match_key can never see this class of
    difference; it has to run on the raw text instead.

    Deliberately PUBLIC (not ``_``-prefixed): the identical collision also
    reaches a caller comparing raw ``citation_match_key`` output for EXACT
    equality outside this function entirely --
    ``tasks/resolve_task2_pmids.verify_candidate``'s plain ``cand_key ==
    ref_key`` shortcut is such a case. Two titles differing ONLY by a
    "1.0"/"10" style dose become EXACTLY equal citation_match_keys (the
    decimal point is stripped, not just fuzzily matched), so they never
    reach ``titles_near_match`` at all -- that function's internal guard
    cannot protect a path it is never called on. ``verify_candidate`` calls
    this function directly on its own exact/squash title-equality check for
    that reason."""
    return _extract_numeric_runs(a) == _extract_numeric_runs(b)


# Differing-token pairing guard (path 2 ONLY -- see titles_near_match; path 1
# is exact modulo whitespace, so its tokens can never differ).
#
# The obvious "general" version of this guard -- reject if ANY token in the
# symmetric difference is neither a function word nor paired with a
# near-variant on the other side, full stop -- was tried first and measured
# against the real corpus's own 117 recovered rows (the full-corpus
# verify-side re-verification harness, not just the unit suite). It broke 8
# of them. Every failure was an INSERTED/DROPPED single content word with NO
# counterpart on the other side at all -- e.g. PMID 21865419 has an extra
# "assay", PMID 30568325 an extra "living", PMID 16134519 a bracketed
# "[Chinese]" language tag, PMID 7977546 a dropped "alpha" -- structurally
# indistinguishable from the genuinely dangerous unpaired insertions this
# guard exists to catch ("protocol" vs its results paper, PMID 39432275's
# "reply" -- no, that one is paired; see the protocol/results test). A
# purely structural rule cannot tell "assay" (harmless, real true positive)
# apart from "protocol" (a different publication) -- only knowing the
# specific word can, which is exactly what the pre-existing hand-curated
# lists below already do and are kept for.
#
# A second, narrower attempt -- only reject a clean ONE-vs-ONE token
# mismatch (both sides contribute exactly one non-function, non-numeric
# token, e.g. "adults"/"children") -- avoids all 8 insertion failures above
# (none of them are 1-vs-1), but collides with a DIFFERENT real recovered
# row at the same 1-vs-1 shape: PMID 12383143, the Cochrane reference
# mistranscribes "clinical research" as "clinical records" -- a genuine
# transcription error, not a spelling variant, ratio("records", "research")
# = 0.40. A real "different word, still the same paper" 1-vs-1 pair can
# therefore sit BELOW a spelling-variant-tolerant ratio (0.7, see
# _TOKEN_PAIR_RATIO_THRESHOLD's old value) while still needing to be
# accepted -- so this guard's 1-vs-1 check uses a much more permissive
# threshold (0.35) that only catches a pair with almost no character
# overlap at all, like "adults"/"children" (0.14) or "one"/"four" (0.29,
# though that pair is rejected earlier by the numeral guard regardless) --
# see _TOKEN_PAIR_RATIO_THRESHOLD below for the exact numbers.
_FUNCTION_WORDS = frozenset(
    {"a", "an", "the", "of", "in", "for", "on", "to", "and", "with", "at", "by", "from", "into", "versus", "vs"}
)

# 0.35: must accept PMID 12383143's "records"/"research" (0.40, a real
# transcription-error true positive) while rejecting a "adults"/"children"
# style content swap (0.14) with no textual relationship at all. Roman
# numerals ("i"/"ii", 0.67) are comfortably ABOVE this threshold and so
# would NOT be caught by this check alone -- that is why
# _ROMAN_NUMERAL_TOKENS below is still needed rather than folded into this
# single scoped check; there is no one threshold that both accepts
# "records"/"research" (0.40) and rejects "i"/"ii" (0.67), since the former
# must be an accept and the latter must be a reject and 0.40 < 0.67.
_TOKEN_PAIR_RATIO_THRESHOLD = 0.35

# Ordinal digit forms ("1st", "21st") are already caught by the digit-run
# half of _NUMERIC_TOKEN_RE for the numeral guard above, but
# citation_match_key's tokenizer keeps "1st" as ONE token (word characters
# include digits), so it never equals the word form "first" as a bare
# string. Folded here to its digit value for the SAME reason
# _NUMBER_WORD_VALUES exists -- just for the digit-suffixed spelling of an
# ordinal rather than the word spelling.
_ORDINAL_DIGIT_SUFFIX_RE = re.compile(r"^(\d+)(?:st|nd|rd|th)$")


def _fold_numeral_token(token: str) -> str:
    """Canonicalize a single citation_match_key() token (already lowercase,
    already stripped to word characters) to a digit-string if it denotes a
    numeral -- a bare digit run, a spelled-out cardinal/ordinal word
    (``_NUMBER_WORD_VALUES``), or a digit-plus-ordinal-suffix token
    (``"1st"``) -- so ``"6"``, ``"six"``, and ``"6th"`` all fold to the
    identical token ``"6"``. Any other token is returned unchanged. Used to
    build the token multisets the differing-token pairing guard compares,
    so a numeral spelled two different ways on either side of a real match
    (``"after 6 months"``/``"after six months"``) never even shows up as a
    difference, rather than needing to survive the pairing check below."""
    if token.isdigit():
        return token
    folded = _NUMBER_WORD_VALUES.get(token)
    if folded is not None:
        return folded
    match = _ORDINAL_DIGIT_SUFFIX_RE.match(token)
    return match.group(1) if match else token


def _content_token_counts(key: str) -> Counter[str]:
    """``Counter`` of ``key``'s whitespace-split tokens, each folded through
    :func:`_fold_numeral_token` first (so a numeral spelled differently on
    each side never appears as a difference at all)."""
    return Counter(_fold_numeral_token(tok) for tok in key.split())


# Protected-token guard (issue #17, chunk A round 2), kept alongside the
# scoped pairing check above -- see that check's own comment for why the
# real corpus still needs both. Each list is an audited, deliberately small
# set curated against real corpus pairs -- NOT a general stopword list.
# Adding an entry costs recall (it can reject a genuine match), so a new
# entry needs its own corpus-backed reason, not just "seems related".
_ROMAN_NUMERAL_TOKENS = frozenset({"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"})

_NEGATION_TOKENS = frozenset(
    {"not", "no", "non", "never", "without", "lack", "lacks", "absence", "absent", "failure", "fails", "neither", "nor"}
)

_DISCRIMINATOR_TOKENS = frozenset(
    {
        "protocol",
        "erratum",
        "corrigendum",
        "correction",
        "retraction",
        "retracted",
        "withdrawn",
        "comment",
        "editorial",
        "addendum",
        "supplement",
        "secondary",
        "subgroup",
        "posthoc",
        "extension",
        "rejoinder",
        "part",
        "pilot",
        "interim",
        "followup",
    }
)

_PROTECTED_DIFFERING_TOKENS = _ROMAN_NUMERAL_TOKENS | _NEGATION_TOKENS | _DISCRIMINATOR_TOKENS


def _unpaired_content_token_remains(key_a: str, key_b: str) -> bool:
    """True when ``key_a``/``key_b`` should be rejected on token-difference
    grounds -- either of two independent signals, each covering a class the
    other cannot (see the guard's module-level comment for why one rule
    alone is not enough):

    1. The symmetric difference of the two (numeral-folded)
       ``citation_match_key()`` token multisets contains a hand-listed
       protected token (``_PROTECTED_DIFFERING_TOKENS``) -- catches an
       unpaired/insertion-shaped difference (no counterpart on the other
       side at all, or a many-token difference like a negation flip) that
       is specifically known-dangerous, e.g. "Part I"/"Part II"'s "i"/"ii",
       a negation's "not", or a trial "protocol" vs its results paper.
    2. A clean ONE-vs-ONE content-token mismatch: exactly one non-function,
       non-numeric token differs on each side, and their character-
       similarity ratio is below ``_TOKEN_PAIR_RATIO_THRESHOLD`` -- catches
       a genuine word-for-word substitution with no textual relationship at
       all (e.g. "adults"/"children") that no hand list could anticipate.
       Deliberately NOT extended to a 1-vs-many or many-vs-many difference
       (see the module comment for the real recovered pairs a broader
       version of this check breaks)."""
    counts_a = _content_token_counts(key_a)
    counts_b = _content_token_counts(key_b)
    diff_a = counts_a - counts_b
    diff_b = counts_b - counts_a
    if (set(diff_a) | set(diff_b)) & _PROTECTED_DIFFERING_TOKENS:
        return True

    def _content_tokens(counts: Counter[str]) -> list[str]:
        return [
            token
            for token, n in counts.items()
            if token not in _FUNCTION_WORDS and not token.isdigit()
            for _ in range(n)
        ]

    left = _content_tokens(diff_a)
    right = _content_tokens(diff_b)
    if len(left) == 1 and len(right) == 1:
        ratio = difflib.SequenceMatcher(None, left[0], right[0], autojunk=False).ratio()
        if ratio < _TOKEN_PAIR_RATIO_THRESHOLD:
            return True
    return False


def titles_near_match(a: str, b: str) -> bool:
    """True when two citation titles are the same paper despite superficial
    text damage -- lost/inserted spaces, British/American spelling, source
    typos, ligature-mangled characters, or a dropped/inserted article --
    that an exact :func:`citation_match_key` comparison would reject.

    Two independent acceptance paths, either sufficient on its own:

    1. :func:`citation_squash_key` equality (whitespace-insensitive exact
       match) -- e.g. ``versusprescriptive``/``versus prescriptive``.
    2. ``difflib.SequenceMatcher`` ratio on the two ``citation_match_key``s
       is at least ``_TITLE_NEAR_MATCH_RATIO_THRESHOLD`` (0.95) -- e.g.
       ``conservtaive``/``conservative`` (source typo), ``paediatric``/
       ``pediatric`` (spelling), ``eIect``/``effect`` (ligature damage).

    Both paths are additionally guarded:

    - ``_TITLE_NEAR_MATCH_MIN_KEY_LEN``: returns False outright unless the
      SHORTER of the two ``citation_match_key()``s is at least 30 characters
      long, so a short generic title can never near-match purely by being
      short enough for a stray character to dominate the ratio.
    - Numeric guard (:func:`numeric_runs_equal`, applied to BOTH paths):
      the raw numeral sequences of ``a`` and ``b`` -- digit runs AND
      spelled-out number words -- must match exactly, e.g. ``"...trial of
      10 mg versus..."`` vs ``"...trial of 20 mg versus..."``, the
      dose/decimal collision ``"1.0"``/``"10"`` (both fold to the same
      ``citation_match_key`` token, so this has to run on the raw text --
      see that function's docstring), or ``"one month"``/``"four months"``
      (PMID 32343994 -- see ``_NUMBER_WORD_VALUES``).
    - Differing-token guard (path 2 ONLY -- see
      ``_unpaired_content_token_remains``): rejects outright if the
      symmetric difference of the two ``citation_match_key`` token sets
      contains a hand-listed protected token (roman numeral, negation, or
      publication-type discriminator) OR is a clean one-vs-one content-word
      mismatch with near-zero character similarity -- catches same-author/
      same-year sibling publications a character-similarity ratio cannot
      tell apart: "Part I" vs "Part II", "improves survival" vs "does not
      improve survival", "...trial" vs "...trial protocol", "adults" vs
      "children".

    This function alone does NOT decide whether two titles denote the same
    *reference* -- callers (``tasks/resolve_task2_pmids.verify_candidate``)
    must additionally require an exact year and author match; see that
    function's docstring for the PMID 11336714/11793636 pair that makes the
    author gate load-bearing even at a 0.008 ratio gap.
    """
    key_a = citation_match_key(a)
    key_b = citation_match_key(b)
    if min(len(key_a), len(key_b)) < _TITLE_NEAR_MATCH_MIN_KEY_LEN:
        return False
    if not numeric_runs_equal(a, b):
        return False
    if citation_squash_key(a) == citation_squash_key(b):
        return True
    # autojunk=False: autojunk defaults to True and, on sequences longer than
    # 200 characters, silently treats characters occurring in >=1% of the
    # sequence as "junk" for matching purposes -- changing the ratio exactly
    # on this corpus's long titles (real corpus pair PMID 7977546 is over
    # 215 characters once normalized). Must be explicit; the default is not
    # safe here.
    ratio = difflib.SequenceMatcher(None, key_a, key_b, autojunk=False).ratio()
    if ratio < _TITLE_NEAR_MATCH_RATIO_THRESHOLD:
        return False
    return not _unpaired_content_token_remains(key_a, key_b)


def citation_author_key(surname: str) -> str:
    """Same normalization as :func:`citation_match_key`, applied to an
    author surname -- so e.g. ``terré-rull`` and ``terre-rull`` compare
    equal in ``verify_candidate`` (``tasks/resolve_task2_pmids.py``)."""
    return citation_match_key(surname)


_LEADING_THE_TOKEN_RE = re.compile(r"^the\s+")


def _drop_leading_the(key: str) -> str:
    """Strip a leading ``"the "`` token from an already-:func:`citation_match_key`
    -normalized string (lowercased, so the match is a plain literal prefix,
    no ``re.IGNORECASE`` needed).

    Precedent: ``data_io/nlm_journals.normalize_journal_name`` already strips
    a leading ``"The "`` for the identical documented reason (NLM's
    ``JournalTitle`` convention) -- this is the same rule, reimplemented
    here rather than imported, because it operates on a
    ``citation_match_key`` output (word characters + single spaces only,
    already lowercased) rather than on raw catalogue text."""
    return _LEADING_THE_TOKEN_RE.sub("", key)


def journals_match(reference_source: str, candidate_journal: str) -> bool:
    """True when ``reference_source`` (``PackageReferenceEvidence.source``)
    and ``candidate_journal`` (``ArticleRecord.journal``) plausibly denote
    the same journal -- a corroborating signal used by
    ``tasks/resolve_task2_pmids.verify_candidate`` to make relaxing the
    publication-year tolerance safe (journal alone is never enough to
    accept a candidate; see that function's docstring for the paths that
    require it alongside author and title).

    Compares on :func:`citation_match_key` of each side (reused, not
    reimplemented -- that function already folds case/diacritics/
    punctuation consistently for exactly this kind of bibliographic-string
    comparison). Exact key equality accepts outright.

    Otherwise, ORDER-PRESERVING SUBSEQUENCE containment: the SHORTER key's
    whitespace-split token list must appear, in the same relative order, as
    a (not necessarily contiguous) subsequence of the LONGER key's token
    list. Deliberately a subsequence check, not a token-SET containment
    check (an earlier version of this function used one) -- set containment
    ignores word order and so also accepts two DIFFERENT real journals
    whose names happen to share the same words: ``"Diabetes Care"``
    (tokens ``{diabetes, care}``) is a set-subset of ``"Primary Care
    Diabetes"``'s tokens (``{primary, care, diabetes}``), and both are >= 2
    tokens so the floor below does not catch it either -- but they are
    unrelated journals. Requiring the ORDER to also match rejects that pair
    (``diabetes, care`` is not a subsequence of ``primary, care,
    diabetes``) while still accepting every genuine containment case, since
    a real "PubMed decorated the plain title" difference only ever ADDS
    tokens around the original ones, never reorders them.

    Deliberately a SUBSEQUENCE, not a contiguous sublist: PubMed sometimes
    inserts a word in the *middle* of the shorter title, not just at its
    ends -- e.g. ``"Australian & New Zealand Journal of Obstetrics &
    Gynaecology"`` (``&`` normalizes away, tokens ``..., obstetrics,
    gynaecology``) vs PubMed's ``"The Australian & New Zealand journal of
    obstetrics and gynaecology"`` (``..., obstetrics, and, gynaecology`` --
    an inserted ``and`` sits BETWEEN ``obstetrics`` and ``gynaecology``). A
    contiguous-sublist check would reject that real pair; a subsequence
    check still accepts it because ``obstetrics`` and ``gynaecology`` still
    appear in order, just with something else between them. Other real
    pairs this reconciles: ``"Clinical Microbiology and Infection"`` against
    PubMed's ``"Clinical microbiology and infection : the official
    publication of the European Society of Clinical Microbiology and
    Infectious Diseases"``; ``"Journal of Maternal-Fetal & Neonatal
    Medicine"`` against ``"The journal of maternal-fetal & neonatal
    medicine : ..."``; ``"Lancet Respiratory Medicine"`` against ``"The
    Lancet. Respiratory medicine"``; ``"International Journal of
    Infectious Diseases"`` against ``"International journal of infectious
    diseases : IJID : ..."``.

    Guard, load-bearing -- do NOT omit: containment additionally requires
    the SHORTER side to have at least 2 tokens. Without this floor,
    ``"Diabetes"`` (1 token) is trivially a subsequence of ``"Diabetes
    care"``'s tokens -- but those are two DIFFERENT journals. Real corpus
    pair: the reference "Bril 2018, Diabetes" is an ADA conference abstract
    published in the journal *Diabetes*; PMID 31332029 is an unrelated
    article in the different journal *Diabetes Care*. The 2-token floor
    rejects that pair (distinct from, and in addition to, the ``"Diabetes
    Care"``/``"Primary Care Diabetes"`` pair above, which the order check
    alone already rejects) while still accepting every multi-word
    containment case above (each has >= 2 tokens on its shorter side).

    THIRD rule, additional to the two above (issue #17's definition-of-done
    audit): if ``candidate_journal`` contains a colon, also accept when
    ``reference_source``'s key equals the key of the candidate's HEAD --
    everything before the first colon, split on the literal ``":"``
    character BEFORE any normalization (``citation_match_key`` strips
    punctuation, so the colon itself is long gone by the time keys are
    compared). PubMed routinely appends a colon-introduced subtitle to a
    journal's real title -- ``"BJOG"`` vs ``"BJOG : an international journal
    of obstetrics and gynaecology"``, ``"Gut"`` vs ``"Gut : journal of the
    British Society of Gastroenterology"`` -- and a single-token journal
    name like ``"BJOG"`` is exactly what the 2-token floor above rejects,
    even though the subtitle makes the identity unambiguous. This rule does
    NOT weaken that floor for the general case: a journal name with no
    colon and one extra word (``"Diabetes"`` vs ``"Diabetes care"``,
    ``"Blood"`` vs ``"Blood advances"``) is still a genuinely different
    journal and must still be rejected -- there is no colon for this rule
    to split on, so it never fires for that shape at all. A colon
    specifically signals "subtitle follows"; a bare extra word does not.

    Empty/missing on either side (or a key that normalizes to empty)
    returns False unconditionally -- "we don't know the journal" must never
    be treated as corroboration.

    Leading-"The" retry (issue #17 comment 5445770162, tightened by this
    PR's own review). A renamed journal whose FORMER name NLM indexes as
    its own catalogue entry can leave the PubMed side both SHORTER than the
    reference and carrying a leading "The":

        journals_match("Journal of Trauma and Acute Care Surgery",
                        "The Journal of trauma")   # Ehrlich 2002, PMID 12435927

    The three rules above cannot see through that. The subsequence test
    checks the SHORTER token list against the LONGER one, so a "the" in the
    LONGER side is skipped as one of the gaps that test already tolerates
    (which is why ``"Lancet Respiratory Medicine"`` vs ``"The Lancet.
    Respiratory medicine"`` has always worked), but a "the" in the SHORTER
    side is a token that must itself be FOUND -- and ``reference_source``
    has no "the" for it to match against.

    The fix is a SECOND PASS, not a rewrite of the first: the three rules
    run unchanged on the unstripped keys, and only if they all fail is
    :func:`_drop_leading_the` applied to both sides and the rules retried.
    That ordering is what makes this change strictly non-regressive -- no
    pair this function accepted before can be rejected now, because nothing
    reaches the retry unless the original rules already returned False.

    The retry deliberately replaces the gap-tolerant subsequence test with
    a CONTIGUOUS-PREFIX test. Dropping "the" is not free: measured over the
    corpus's own journal strings (2,043 distinct ``reference.source`` values
    x 1,346 distinct ``ArticleRecord.journal`` values), an unconditional
    strip in front of the ordinary subsequence test flips 53 pairs from
    False to True, and at least 27 of those are DIFFERENT journals --

        "International Journal of Infectious Diseases" / "The Journal of infectious diseases"
        "American Journal of Geriatric Psychiatry"     / "The American journal of psychiatry"
        "Nigerian Journal of Surgical Research"        / "The Journal of surgical research"

    -- because "the" was doing real discriminating work in exactly the
    position an unconditional strip removes it from. Every one of those has
    the shorter key sitting in the MIDDLE of the longer one; every
    renamed-journal pair this retry exists for has it at the FRONT
    (``"journal of trauma"`` heads ``"journal of trauma and acute care
    surgery"``). Requiring a contiguous prefix keeps the latter and rejects
    the former, so the retry never introduces a class of looseness the
    first pass does not already have.

    This matters because ``verify_candidate``'s path (d) accepts with NO
    author gate at all -- exact title + exact year + this function -- and
    paths (a)-(c) let this function stand in for a year mismatch. A
    loosened *search* must never become a loosened *match* (CLAUDE.md), and
    that applies to this function as much as it does to a query.

    Safe to change with no cache-invalidation consequence at all (unlike
    ``citation_match_key``/``normalize_title``, which back
    ``pmid_resolution_cache.jsonl`` cache keys and ``study_key()``, and must
    never be touched for exactly that reason): this function backs no cache
    key anywhere in the codebase -- every call site is inside
    ``tasks/resolve_task2_pmids.verify_candidate``, called fresh on every
    verification, cached or not (see that function's docstring: "each
    candidate's ``verified`` flag is NEVER trusted from the cached row").
    So this fix is measurable purely offline, via
    ``reverify-task2-pmids --offline`` re-deciding every cached candidate
    against the corrected rule -- no re-query, no cache-version bump, no
    invalidation bookkeeping anywhere.
    """
    if not reference_source or not candidate_journal:
        return False
    ref_key = citation_match_key(reference_source)
    cand_key = citation_match_key(candidate_journal)
    if not ref_key or not cand_key:
        return False
    # First pass: the three rules, on the keys exactly as they are. This
    # branch is byte-identical in behaviour to the function before the
    # leading-"the" retry existed at all.
    if _journal_keys_match(ref_key, cand_key, candidate_journal, contiguous=False, strip_the=False):
        return True
    # Second pass: reached ONLY for a pair the first pass rejected, and only
    # when there is actually a leading "the" to strip -- see the docstring
    # for why the token test tightens to a contiguous prefix here.
    the_ref_key = _drop_leading_the(ref_key)
    the_cand_key = _drop_leading_the(cand_key)
    if (the_ref_key, the_cand_key) == (ref_key, cand_key):
        return False
    if not the_ref_key or not the_cand_key:
        return False
    return _journal_keys_match(
        the_ref_key, the_cand_key, candidate_journal, contiguous=True, strip_the=True
    )


def _journal_keys_match(
    ref_key: str,
    cand_key: str,
    candidate_journal: str,
    *,
    contiguous: bool,
    strip_the: bool,
) -> bool:
    """:func:`journals_match`'s three rules, factored out so its
    leading-"the" retry runs the SAME rules rather than a parallel
    reimplementation of them that could drift.

    ``contiguous`` selects the token test: ``False`` is the original
    order-preserving, gap-tolerant subsequence check; ``True`` is the
    stricter contiguous-prefix check the retry uses. ``strip_the`` applies
    :func:`_drop_leading_the` to the colon-head key, so that rule sees the
    same normalization as the two keys handed in."""
    if ref_key == cand_key:
        return True
    if ":" in candidate_journal:
        head_key = citation_match_key(candidate_journal.split(":", 1)[0])
        if strip_the:
            head_key = _drop_leading_the(head_key)
        if head_key and ref_key == head_key:
            return True
    ref_tokens = ref_key.split()
    cand_tokens = cand_key.split()
    shorter, longer = (ref_tokens, cand_tokens) if len(ref_tokens) <= len(cand_tokens) else (cand_tokens, ref_tokens)
    if len(shorter) < 2:
        return False
    if contiguous:
        # Contiguous prefix: `shorter` must HEAD `longer`, no gaps at all.
        # "journal of trauma" heads "journal of trauma and acute care
        # surgery"; "journal of infectious diseases" does NOT head
        # "international journal of infectious diseases".
        return longer[: len(shorter)] == shorter
    # Order-preserving subsequence test: repeatedly consume `longer_iter`
    # (a shared iterator) looking for each token of `shorter` in turn -- `x
    # in iterator` advances the SAME iterator up through a match (or
    # exhausts it), so a later token can only match a LATER position, which
    # is exactly the subsequence property. All of `shorter`'s tokens must
    # be found this way for `shorter` to be a subsequence of `longer`.
    longer_iter = iter(longer)
    return all(token in longer_iter for token in shorter)


# ---------------------------------------------------------------------------
# First-author matching: split a raw upstream author-name string into
# (surname, initials), then decide whether two such names plausibly denote
# the same person. Used by ``tasks/resolve_task2_pmids.verify_candidate``'s
# author gate -- deliberately pure/offline, no network dependency.
# ---------------------------------------------------------------------------

# A trailing whitespace-separated token is treated as an initials cluster
# (rather than the last word of a multi-word surname) only when it is short
# enough that a real surname word would be unusual at this length -- "EM" in
# "Abd El-Kafy EM", "Q" in "Ollier Q", "VA" in "Mategrano VA".
_INITIALS_TOKEN_MAX_LEN = 4


def _looks_like_initials_token(token: str) -> bool:
    """True when ``token`` (the LAST whitespace-separated piece of a
    space-shape author string) looks like an initials cluster: short,
    alphabetic once any periods are stripped (``"S.E."`` -> ``"SE"``), and
    uppercase in the source. A lowercase or mixed-case trailing token (a real
    surname word, e.g. the second word of a multi-word surname) is never
    treated as initials -- this is what keeps ``"Abd El-Kafy EM"`` splitting
    at ``EM`` rather than at ``Kafy``."""
    cleaned = token.replace(".", "")
    if not cleaned or not cleaned.isalpha():
        return False
    if len(cleaned) > _INITIALS_TOKEN_MAX_LEN:
        return False
    return cleaned == cleaned.upper()


def split_author_name(author: str) -> tuple[str, str]:
    """Split one upstream "first author" string into ``(surname, initials)``,
    tolerant of the two source shapes this corpus mixes (see
    ``tasks/resolve_task2_pmids._first_author_surname``, which this function
    replaces the innards of): RIS-sourced ``"Surname,Initials"`` (comma, no
    space, e.g. ``"Adkison,S.E."``) and JSON/PubMed-sourced
    ``"Surname Initials"`` (space-separated, e.g. ``"Smith JA"``).

    For the comma shape, the surname is everything before the comma --
    unconditionally, even when it contains internal spaces (RIS never puts
    initials before the comma). For the space shape, trailing whitespace-
    separated tokens are consumed GREEDILY from the right for as long as
    each one :func:`_looks_like_initials_token`, stopping at the first token
    that is not (a real surname word) or once only one token would remain
    (never consuming so much that the surname would be empty); if no
    trailing token qualifies at all (a single-token author, or a trailing
    token that reads like a real word), the whole string is the surname and
    initials is ``""``.

    This is deliberately more careful than a naive "cut at the first comma
    or space" (the previous behaviour): ``"Abd El-Kafy EM"`` has a
    MULTI-WORD surname, so cutting at the first space would wrongly reduce
    it to ``"Abd"`` -- unable to ever match the reference's ``"El-Kafy E"``.
    Splitting at the LAST token instead correctly recovers surname
    ``"Abd El-Kafy"`` / initials ``"EM"`` (real corpus case, PMID 35100025).

    And consuming only the LAST token is itself not enough: an initials
    cluster is sometimes spaced out across MULTIPLE trailing tokens, e.g.
    ``"Kuo F L"`` (real corpus case, PMID 36963203 / PMC12178777) is one
    person's surname "Kuo" plus initials "FL" written with a stray space,
    not a two-word surname "Kuo F" plus initials "L" -- consuming only
    ``"L"`` left the surname as ``"Kuo F"``, which then failed to reconcile
    with PubMed's ``"Kuo FL"`` and dropped a true match. Consuming every
    qualifying trailing token recovers surname ``"Kuo"`` / initials
    ``"F L"``.
    """
    if not author:
        return "", ""
    first = author.strip()
    if not first:
        return "", ""
    if "," in first:
        surname, _, initials = first.partition(",")
        return surname.strip(), initials.strip()
    tokens = first.split()
    if len(tokens) <= 1:
        return first, ""
    split_at = len(tokens)
    while split_at > 1 and _looks_like_initials_token(tokens[split_at - 1]):
        split_at -= 1
    if split_at == len(tokens):
        return first, ""
    return " ".join(tokens[:split_at]), " ".join(tokens[split_at:])


# 3, not a higher floor: raising this to exclude bare particles (see
# _SURNAME_PARTICLES below) also excludes genuine three-letter surnames --
# "Kuo", "Lee", "Kim", "Ito", "Bui" are all common in this corpus -- so a
# raw length floor is the wrong instrument for "reject a bare particle
# standing in for a whole surname". _MIN_SURNAME_FRAGMENT_LEN=3 keeps a
# one- or two-letter fragment from matching anything; _SURNAME_PARTICLES
# below does the particle-specific rejection instead.
_MIN_SURNAME_FRAGMENT_LEN = 3

# Surname particles that, standing ALONE as the shorter fragment, must never
# reconcile with a compound surname merely because they are its first or
# last word -- e.g. a bare reference author "van" must not match candidate
# "van der Berg" (a different, unrelated person could equally be "van
# ANYTHING"). Matched on the citation_author_key-normalized fragment (so
# case/diacritics/punctuation are already folded away). This list is
# deliberately an audited stoplist, not a length floor: genuine short
# surnames ("Kuo", "Lee", "Kim", "Ito", "Bui") are NOT particles and must
# still reconcile via the fragment path below.
_SURNAME_PARTICLES = frozenset(
    {
        "van",
        "von",
        "der",
        "den",
        "del",
        "della",
        "de",
        "di",
        "da",
        "das",
        "dos",
        "du",
        "la",
        "le",
        "el",
        "al",
        "bin",
        "ibn",
        "abd",
        "mac",
        "mc",
        "saint",
        "st",
        "ter",
        "ten",
        "op",
    }
)


def _surnames_reconcile(a: str, b: str) -> bool:
    """True if two (already-split) surname strings plausibly denote the same
    surname: exact ``citation_author_key`` equality, equality once ALL
    whitespace is squashed (``"Le Goff"`` == ``"LeGoff"``, real case), or one
    is a token-boundary prefix/suffix fragment of the other with the shorter
    fragment at least ``_MIN_SURNAME_FRAGMENT_LEN`` characters AND not itself
    a bare surname particle (:data:`_SURNAME_PARTICLES`) -- a dropped
    particle/prefix, e.g. ``"El-Kafy"`` vs ``"Abd El-Kafy"`` (real, PMID
    35100025) or ``"Bonis"`` vs ``"De Bonis"``. The length floor keeps a
    one-letter fragment from matching anything; the particle stoplist keeps
    a bare particle (``"van"``, ``"abd"``, ...) from matching ANY compound
    surname that happens to start or end with it, without also rejecting
    genuine short surnames like ``"Kuo"`` (issue #17, chunk A round 3 --
    round 2's fix raised the length floor to 4 for this, which wrongly
    rejected three-letter surnames too; see the round-3 fix in
    :func:`split_author_name` for the actual root cause of the regression
    this was covering for, PMID 36963203)."""
    key_a = citation_author_key(a)
    key_b = citation_author_key(b)
    if not key_a or not key_b:
        return False
    if key_a == key_b:
        return True
    if key_a.replace(" ", "") == key_b.replace(" ", ""):
        return True
    shorter, longer = (key_a, key_b) if len(key_a) <= len(key_b) else (key_b, key_a)
    if len(shorter) < _MIN_SURNAME_FRAGMENT_LEN:
        return False
    if shorter in _SURNAME_PARTICLES:
        return False
    return longer.startswith(shorter + " ") or longer.endswith(" " + shorter)


def _first_letter(text: str) -> str:
    """First alphabetic character of ``text``, lowercased; ``""`` if none."""
    for ch in text:
        if ch.isalpha():
            return ch.lower()
    return ""


def _is_given_surname_swap(ref_surname: str, ref_initials: str, cand_surname: str, cand_initials: str) -> bool:
    """True when the two (surname, initials) pairs agree ONLY once given
    name and surname are understood to have been swapped between the two
    sources -- a real shape the Cochrane data package's RIS side and PubMed
    disagree on for some references, e.g. reference ``"Quentin,O."`` vs
    PubMed ``"Ollier Q"`` (real, PMID 35065265): PubMed's actual surname is
    "Ollier", but the RIS reference recorded the given name "Quentin" in the
    surname slot instead. Detected structurally, without knowing which side
    is "right": the reference's surname-initial equals the candidate's
    initials'-initial, AND the candidate's surname-initial equals the
    reference's initials'-initial -- i.e. the two (surname-initial,
    initials-initial) pairs are exact mirrors of each other.

    This is a NAME-EQUALITY rule, not a bypass of the author gate -- both
    sides must still carry initials for it to even apply, so it cannot fire
    on a name pair that merely happens to share one initial letter by
    coincidence. That is what keeps the two documented false-positive pairs
    correctly rejected: ``"Bugalho A"`` vs ``"Mategrano VA"`` (PMID
    11793636) and ``"Llorens ..."`` vs ``"Worthen-Chaudhari ..."`` (PMID
    26216402) are not swaps -- their surname/initials letters don't mirror.
    """
    if not ref_initials or not cand_initials:
        return False
    ref_surname_initial = _first_letter(ref_surname)
    cand_surname_initial = _first_letter(cand_surname)
    ref_initials_initial = _first_letter(ref_initials)
    cand_initials_initial = _first_letter(cand_initials)
    if not (ref_surname_initial and cand_surname_initial and ref_initials_initial and cand_initials_initial):
        return False
    return ref_surname_initial == cand_initials_initial and cand_surname_initial == ref_initials_initial


def author_names_equal(ref_author: str, cand_author: str, *, allow_swap: bool = False) -> bool:
    """True when two raw upstream "first author" strings plausibly denote
    the same person -- the author gate ``tasks/resolve_task2_pmids
    .verify_candidate`` applies before ever considering title similarity
    (see that function's docstring for why the gate must stay hard: the
    PMID 11336714/11793636 pair is separated ONLY by this check).

    Splits both sides via :func:`split_author_name`, then accepts surname
    reconciliation (:func:`_surnames_reconcile` -- exact, whitespace-
    squashed, or a dropped-particle fragment) unconditionally. Returns False
    if either side has no surname at all (nothing to compare).

    A given-name/surname swap (:func:`_is_given_surname_swap`) is accepted
    ONLY when the caller passes ``allow_swap=True`` -- deliberately NOT the
    default, and deliberately controlled by the CALLER rather than inferred
    here from anything about the names themselves. Reason (issue #17, chunk
    A round 2 -- "loosen one gate at a time"): the swap rule is already a
    loosened author check (it accepts a name pair that is not equal, merely
    structurally consistent with a transposition), and stacking it with the
    fuzzy-title ratio branch -- itself a loosened title check -- lets two
    independently weak signals combine into a false accept, e.g. same
    author+year, title differing only by "pediatric"/"paediatric" (a
    ratio-only match). ``verify_candidate`` passes ``allow_swap=True`` only
    on its exact-or-squash-equal title path, never on the ratio path."""
    ref_surname, ref_initials = split_author_name(ref_author)
    cand_surname, cand_initials = split_author_name(cand_author)
    if not ref_surname or not cand_surname:
        return False
    if _surnames_reconcile(ref_surname, cand_surname):
        return True
    if not allow_swap:
        return False
    return _is_given_surname_swap(ref_surname, ref_initials, cand_surname, cand_initials)


def strip_study_id_suffix(title: str) -> str:
    """Turn a ref-list study title into a clean study_id.

    Removes Cochrane provenance suffixes like ``{published data only}`` and
    trailing braces/brackets, then normalizes dashes and whitespace.

    >>> strip_study_id_suffix("Deligiannidis 2021 {published data only}")
    'Deligiannidis 2021'
    """
    # Drop any {...} / [...] provenance annotations.
    cleaned = re.sub(r"\s*[\{\[].*?[\}\]]\s*$", "", title)
    cleaned = re.sub(r"\s*[\{\[].*?[\}\]]", " ", cleaned)
    return normalize_whitespace(normalize_dashes(cleaned))


def study_key(study_id: str) -> str:
    """Canonical key for cross-referencing a study across sections."""
    return normalize_title(strip_study_id_suffix(study_id))


_COCHRANE_ID_RE = re.compile(r"\bCD\d{5,6}\b", re.IGNORECASE)


def extract_cochrane_id(text: str) -> str | None:
    """Pull a Cochrane review id (e.g. ``CD015882``) out of a citation string."""
    if not text:
        return None
    m = _COCHRANE_ID_RE.search(text)
    return m.group(0).upper() if m else None


_SEARCH_LINE_RE = re.compile(r"^\s*(?:S[0-9]{1,3}\s+\S|#?\s*\d+\s*[.)]?\s*\S)")


def is_search_line(text: str) -> bool:
    """Heuristic for "this paragraph is a numbered search-strategy line"
    (e.g. ``"#1 MeSH descriptor: [Dizziness]"`` / ``"1. vitamin D.mp."``).

    Shared by the JATS parser (``cochrane_xml.py``) and the Supplementary
    Material HTML parser (``cochrane_supplementary_html.py``) since both
    Cochrane export formats number search lines the same way.
    """
    return bool(_SEARCH_LINE_RE.match(text))


# A visual dash/underscore ruler, e.g. "--------------------------------".
# Deliberately a narrower character set than ``_DASH_CHARS`` above (ASCII
# ``-``/``_``, hyphen U+2010, en/em dash U+2013/U+2014 only): a ruler line in
# the real corpus is built from one of these, and without this skip rule the
# "database heading" captured for the strategy that follows would be the
# ruler itself rather than the real preceding heading line (e.g. "Ovid
# FAKEBASE(R) 1946 to Present").
_SEARCH_NOISE_SEPARATOR_RE = re.compile(r"^[-_‐–—]{5,}$")

# A "Search Date: ...", "Date last searched: ...", or "Date searched: ..."
# run note sometimes embedded alongside a search strategy's heading/lines --
# not itself a heading or a search line, just metadata about when the search
# was run. "Date last searched" is the label the 2024+ Supplementary
# Material export uses in place of "Search Date" (verified against the real
# corpus: without this variant, that export's date-note segment is captured
# as the recorded database heading instead of the real one).
_SEARCH_NOISE_DATE_RE = re.compile(
    r"^(?:Search\s+date|Date\s+last\s+searched|Date\s+searched|Date\s+search\s+conducted|Date\s+of\s+search)\b", re.IGNORECASE
)

# A bare strategy or query-column label ("Strategy:", "# Searches",
# "Most recent queries"; PMC8133397, PMC12001871, PMC5450880), with
# no database name attached -- e.g. a blob <p> whose segments are the real
# database heading ("Ovid APA PsycInfo <Inception to March Week 1 2022>"),
# then a standalone "Search Strategy:" label, then a ruler, then the numbered
# lines. Without this rule the label -- being the LAST non-noise heading
# segment before the numbered lines -- steals the heading slot from the real
# database name. Anchored at BOTH ends (unlike the date-note rule, which only
# anchors the start) so it matches only the bare label itself, never a real
# heading that happens to contain the phrase, e.g. "CENTRAL search strategy"
# or a sentence like "Search strategy for MEDLINE (Ovid)".
_SEARCH_NOISE_LABEL_RE = re.compile(
    r"^(?:search strateg(?:y|ies)|strategy|#?\s*searches|"
    r"most recent queries)\s*:?$", re.IGNORECASE
)


def is_search_noise_line(text: str) -> bool:
    """A visual dash/underscore ruler, a "Search Date"/"Date last
    searched"/"Date searched" run note, or a bare strategy/query-column
    label -- segments that are neither a strategy line
    nor a database heading. Shared by the JATS parser (cochrane_xml) and the
    Supplementary-Material HTML parser (cochrane_supplementary_html), same as
    is_search_line."""
    return bool(
        _SEARCH_NOISE_SEPARATOR_RE.match(text)
        or _SEARCH_NOISE_DATE_RE.match(text)
        or _SEARCH_NOISE_LABEL_RE.match(text)
    )


_EBSCO_RUN_METADATA_RE = re.compile(
    r"^\s*(?:Interface\s*[-‐–]\s*EBSCO|Search Screen\s*[-‐–]|"
    r"Search modes\s*[-‐–]|Limiters\s*[-‐–]|Expanders\s*[-‐–]|"
    r"Database\s*[-‐–]\s*\S)", re.IGNORECASE,
)


def is_ebsco_run_metadata(text: str) -> bool:
    """True for an EBSCO export's run settings, rather than a query or heading."""
    return bool(_EBSCO_RUN_METADATA_RE.match(text))


# A "Date:"/"Date range:" run-metadata label -- the same idea as
# _SEARCH_NOISE_DATE_RE's "Search date"/"Date last searched"/"Date of
# search" labels above, but for the plain "Date:"/"Date range:" wording some
# search appendices use instead (e.g. "Date range: from inception to 1st
# November 2019", "Date: 26 May 2016").
_DATE_LABEL_RE = re.compile(r"^Date(?:\s+range)?\s*:", re.IGNORECASE)

# A Web of Science run-settings line that alternates with the numbered query
# lines in a WoS search appendix, e.g. "Indexes=SCI-EXPANDED, SSCI, CPCI-S
# Timespan=1980-2016" or "Databases=SCI-EXPANDED Timespan=1980-2020" -- these
# describe how the WoS session was configured, not a database name.
#
# Deliberately NOT one of :func:`is_run_metadata_heading`'s unconditional
# members: every other predicate there is safe to reject ANYWHERE it is
# checked -- a bare date, a WoS "Refined by" filter, a CENTRAL
# issue label are never themselves a real database name in ANY context. A
# WoS settings line is different: it is genuine metadata when it falls
# between two WoS query lines (or right after the WoS heading itself), but
# it is the ONLY heading-shaped text naming that database when it happens to
# sit after unrelated content -- real corpus cases where treating it as
# metadata unconditionally actively LOSES the database boundary: PMC9208960
# (an Embase-Ovid strategy's last line, "9 and 18", directly precedes a
# stray "Indexes=SCI-EXPANDED, SSCI, CPCI-S, CPCI-SSH (Web of Science)" that
# names the NEXT strategy, not Embase), PMC9309033 (the same shape, but the
# preceding "heading" is itself a mis-classified LILACS query line -- see
# :func:`wos_settings_is_metadata`'s docstring), and PMC8642787/PMC9536247
# (a CAB Abstracts run-settings line sitting between a Medline strategy and
# a table of WoS query lines). Use :func:`is_wos_settings_line` plus
# :func:`wos_settings_is_metadata` at call sites that track a "current
# strategy" instead -- see that function's docstring for the two-rule
# context check.
_WOS_SETTINGS_RE = re.compile(r"^(?:indexes|databases)\s*=", re.IGNORECASE)


def is_wos_settings_line(text: str) -> bool:
    """True for a WoS run-settings line (``"Indexes=..."``/
    ``"Databases=..."``, see :data:`_WOS_SETTINGS_RE`) -- callers that track
    a "current strategy" must additionally consult
    :func:`wos_settings_is_metadata` before deciding to skip it; unlike
    :func:`is_run_metadata_heading`, this predicate alone does NOT mean
    "always metadata" (see :data:`_WOS_SETTINGS_RE`'s comment for why)."""
    return bool(_WOS_SETTINGS_RE.match(text.strip()))


# A line that continues a Web of Science numbered strategy already in
# progress -- either a recognised WoS field tag (TS=/TI=/AB=/AU=/SO=/TOPIC:/
# TITLE:, checked against the real corpus reviews this rule was built for:
# PMC8890130's "#25 TS=(...)", PMC9309033's "#1 TOPIC: (...)", PMC5721625's
# "TI= (doctor* or ...)") or a leading "#<digits>". A leading "#<digits>" is
# accepted here even with no field tag because WoS combination/hit-count
# lines carry none -- PMC5721625's hit-count annotation "# 14 18,287" and
# its set-combination line "#15 AND #8" are both unambiguously WoS by this
# convention alone. Cochrane CENTRAL ("#1 MeSH descriptor: [...]") and
# PubMed ("#1 ...") strategies number their lines with a leading "#" too,
# so a settings line right after a CENTRAL/PubMed "#"-numbered strategy
# would also be treated as a WoS continuation by this regex; that is a
# known limitation, and on the 2026-09-18 full two-tier reparse no such
# adjacency occurred (no non-WoS strategy gained lines). Used only by
# :func:`wos_settings_is_metadata`'s rule (b).
_WOS_CONTINUATION_LINE_RE = re.compile(
    r"^\s*#\s*\d+|\bTS\s*=|\bTI\s*=|\bAB\s*=|\bAU\s*=|\bSO\s*=|\bTOPIC\s*:|\bTITLE\s*:",
    re.IGNORECASE,
)


def wos_settings_is_metadata(current_lines: list[str], in_wos_block: bool) -> bool:
    """True when a WoS run-settings line (:func:`is_wos_settings_line`)
    found while walking a "current strategy" (``current_lines``, the lines
    accumulated so far under whatever heading is currently open) should be
    skipped as metadata, rather than becoming the heading of a NEW strategy
    -- exactly the ``continue``/"otherwise" fork every one of this
    function's three call sites (the JATS flat ``<p>`` walk and its D1
    unnumbered fallback in ``cochrane_xml.py``, and the Supplementary
    Material HTML ``<p>`` walk in ``cochrane_supplementary_html.py``)
    implements around it.

    Two rules, either sufficient on its own:

    (a) ``current_lines`` is empty (the settings line directly follows a
        heading with no query lines under it yet) AND ``in_wos_block`` is
        True. ``in_wos_block`` is NOT simply "does the heading just seen
        mention Web of Science" -- callers must maintain it as a value that
        PERSISTS across a heading assignment whose text itself looks like a
        query line (a mis-classified content paragraph standing in for a
        heading, not a genuine one), updating it only on a heading that does
        NOT look like a query line. Two real corpus cases with IDENTICAL
        local state (empty ``current_lines``, a heading just set) that
        require OPPOSITE answers show why the plain heading-text check is
        not enough: PMC12853414's settings line directly follows a genuine
        WoS heading (synthetic example: "6 Lantern Citation Index and
        Glimmer Lantern Citation Index (Web of Science)").
        ``in_wos_block`` is True from that heading itself, so this rule
        correctly skips it (the following 27 lines stay under that real
        heading). PMC9309033's settings line directly
        follows "Search on: (anti-retroviral$ OR ...)" -- not a real
        heading at all, but LILACS's own un-numbered query content,
        mis-classified as a heading because it carries no line number,
        immediately after ANOTHER mis-classified heading ("LILACS" itself,
        0 lines). Because that text looks like a query
        (``_looks_like_query_line``: it has ``OR``/``$``), a correct caller
        leaves ``in_wos_block`` at whatever it was before -- False, from the
        last GENUINE heading, "CINAHL (EBSCOHost)" -- so this rule does NOT
        skip the settings line, and it correctly becomes the new heading
        "Indexes = SCI-EXPANDED, SSCI, CPCI-S (Web of Science)" for the 4
        real WoS query lines that follow (neither rule here ever fires for
        this settings line, so it is read like any other heading). The same
        "inherit across a bogus heading" behaviour is what keeps
        PMC5721625/PMC7387759/PMC8078611/PMC8795871 merged: each has a
        genuine "...(Web of Science)"-named heading near the top of its WoS
        appendix, but that appendix then interleaves un-numbered field-tag
        query lines (which fail :func:`~cochrane_bench.data_io.cochrane_xml.
        _looks_like_query_line`'s numbering-free heading check and so
        wrongly become their own zero-line "headings") with settings lines;
        without inheritance, every one of those settings lines would
        surface as its own spurious one-line "Indexes=..." strategy instead
        of staying merged into the strategy the real heading opened.

    (b) ``current_lines`` is non-empty AND its LAST line continues a WoS
        strategy (:data:`_WOS_CONTINUATION_LINE_RE`) -- the ordinary
        alternating shape (PMC8890130, PMC10472972: a numbered WoS query
        line, then a settings line, repeated). When the last line does NOT
        look like WoS syntax (PMC9208960's Embase ``".mp."`` line,
        PMC8642787/PMC9536247's Medline ``"19 11 and 18"``), the settings
        line is NOT metadata -- it becomes a new heading, exactly as it
        would with no WoS-specific handling at all.
    """
    if current_lines:
        return bool(_WOS_CONTINUATION_LINE_RE.search(current_lines[-1]))
    return in_wos_block


# A WoS "Refined by: [excluding] WEB OF SCIENCE CATEGORIES: ( ... )" line -- a
# post-hoc category filter applied to the same WoS session, not a heading.
_WOS_REFINED_BY_RE = re.compile(
    r"^refined by\b.*web of science categories", re.IGNORECASE | re.DOTALL
)

_MONTH_NAME_RE = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)"
)
_DAY_NUM_RE = r"\d{1,2}(?:st|nd|rd|th)?"
_DAY_MONTH_YEAR_RE = rf"{_DAY_NUM_RE}\s+{_MONTH_NAME_RE}\s+\d{{4}}"
_MONTH_DAY_YEAR_RE = rf"{_MONTH_NAME_RE}\s+{_DAY_NUM_RE}\s+\d{{4}}"

# A bare date, date range, or run timestamp used with no database name
# attached at all, e.g. "26 May 2016", "26 to 31 March 2020", "1 January
# 2020 to 25 March 2020", "September 17 2016 15:06". This is a FULL match,
# so a genuine database name that merely CONTAINS a date qualifier (e.g.
# "Embase.com (Elsevier) from inception to 17 April 2019") is unaffected --
# any text before or after the date makes the match fail.
_BARE_DATE_RE = re.compile(
    rf"^(?:{_DAY_MONTH_YEAR_RE}(?:\s+to\s+{_DAY_MONTH_YEAR_RE})?"
    rf"|{_DAY_NUM_RE}\s+to\s+{_DAY_MONTH_YEAR_RE}"
    rf"|{_MONTH_DAY_YEAR_RE}(?:\s+\d{{1,2}}:\d{{2}})?)\.?$",
    re.IGNORECASE,
)

# A CENTRAL issue label with no database name attached, e.g. "Issue 3 of 12,
# March 2024" or the shorter "Issue 1, 2024" (no "of <n>", no month name).
# Anchored so a real database name that merely mentions an issue in passing
# (e.g. "The Cochrane Library (Wiley) 2018, Issue 10", "Cochrane Library,
# Issue 1, 2024") is unaffected -- both alternatives require the WHOLE text
# to start with "Issue", so a name with a prefix before it never matches --
# this only matches when the WHOLE text is the issue label.
_ISSUE_LABEL_RE = re.compile(
    rf"^Issue\s+\d+\s+of\s+\d+(?:,\s*{_MONTH_NAME_RE}\s+\d{{4}})?\.?$"
    rf"|^Issue\s+\d+,\s*\d{{4}}\.?$",
    re.IGNORECASE,
)

# A standalone hit-count-log line with no database name attached: either a
# per-date run log entry ("27 April 2016: 2884 records", "9 October 2019:
# 93") or a "Total: 4235 records" summary line. This is a FULL match, so a
# genuine database name that merely mentions a count in passing is
# unaffected. Real corpus case, PMC7141932: the run log's own "Total: ..."
# line was being captured as the following (real) strategy's database name
# once the log lines themselves were dropped as metadata line-by-line (see
# ``tasks/task1_normalize.is_strategy_metadata_line``) -- this closes the
# other half of that same shape, so neither the log lines nor their total
# ever become a heading.
_RUN_RECORD_COUNT_RE = re.compile(
    rf"^(?:{_DAY_MONTH_YEAR_RE}|{_MONTH_DAY_YEAR_RE}|total)\s*:\s*\d[\d,]*\s*(?:records?)?\.?$",
    re.IGNORECASE,
)

# Closed run-log labels observed between a database heading and its queries
# (PMC6953356, PMC8795871, PMC12320217, PMC11318083, PMC9109771).
# Do not reject database names merely containing these words.
_RUN_LABEL_RE = re.compile(
    r"^(?:searched\s*:|number of results\s*:\s*\d[\d,]*\s*$|"
    r"(?:original|updated) search executed(?:\s*\(in EBSCOhost\))?\s*:|"
    r"date limit\s+\d{4}\s+to\s+date\s*$|"
    r"methodological filters\s*:\s*none\s*$|"
    r"limits\s*:\s*no limits were used\s*$)",
    re.IGNORECASE,
)


def is_run_metadata_heading(text: str) -> bool:
    """True if ``text`` is search-run metadata -- a WoS "Refined by"
    category filter, a "Date:"/"Date range:" label, a bare date/date
    range/timestamp, a CENTRAL issue label, a labeled run log, or a standalone hit-count-log
    line (:data:`_RUN_RECORD_COUNT_RE`) -- rather than a real database
    name, so it can never become a strategy's ``database`` name or split
    one strategy into several just because it doesn't look like a numbered
    query line.

    This is the predicate every CONTEXT-FREE place that assigns a
    ``database`` name in ``cochrane_xml.py``/``cochrane_supplementary_html.py``
    must consult before treating a non-query paragraph, table heading, or
    section title as a heading: the table-heading-above-a-table check, a
    child ``<sec>`` title, and the Supplementary-Material HTML ``<h1>``-
    ``<h3>`` heading tag. A genuine database name that merely CONTAINS a
    date or issue qualifier (e.g. "CINAHL, EbscoHost <1980 to present>
    (searched 6 August 2019).", "PubMed 24 May 2018 - 9 March 2020
    (searched 9 March 2020)") is unaffected: every check here requires
    either an anchored label prefix or that the WHOLE text is metadata,
    never just part of it.

    A WoS run-settings line (``"Indexes=..."``/``"Databases=..."``) is
    deliberately NOT one of this predicate's members (2026-09-18, see
    :data:`_WOS_SETTINGS_RE`'s comment) -- unlike the members above, it is
    only sometimes metadata, depending on where it falls relative to the
    numbered WoS query lines around it. The JATS flat-paragraph walk and its
    D1 unnumbered-appendix fallback in ``cochrane_xml.py``, and the
    Supplementary-Material HTML paragraph walk, each track a "current
    strategy" as they go and must consult :func:`is_wos_settings_line` plus
    :func:`wos_settings_is_metadata` for that line instead of this function.
    The context-free call sites named above have no such tracking available
    (a table heading, a child ``<sec>`` title, and an ``<h1>``-``<h3>`` tag
    are each decided from a single piece of text with no notion of "the
    strategy in progress"), so a WoS settings line reaching any of them is
    read like any other non-query text -- it becomes a heading rather than
    being rejected as metadata.
    """
    text = text.strip()
    return bool(
        _WOS_REFINED_BY_RE.match(text)
        or _DATE_LABEL_RE.match(text)
        or _BARE_DATE_RE.fullmatch(text)
        or _ISSUE_LABEL_RE.fullmatch(text)
        or _RUN_RECORD_COUNT_RE.fullmatch(text)
        or _RUN_LABEL_RE.match(text)
    )


# A purely-numeric hit-count line, e.g. "870", "1,788", "23 079" -- digits
# with an optional thousands separator (comma, period, or an internal
# whitespace run, all three observed in the real corpus).
_HIT_COUNT_LINE_RE = re.compile(r"^(?:[\d,.\s]+|\([\d,.\s]+\)|\[[\d,.\s]+\])$")


def is_hit_count_lines(lines: list[str]) -> bool:
    """True if ``lines`` (>=1 non-empty) are >=80% purely-numeric hit-count
    text rather than query text.

    A "Searches | Results"/"Hits" table's per-line result-count column (or,
    in the Supplementary-Material HTML export, a transposed query-then-count
    row sequence) would otherwise be captured as a bogus strategy: a bare
    count like "870" satisfies :func:`is_search_line`'s ``\\d+`` then ``\\S``
    via ordinary regex backtracking, exactly as a real numbered query line
    does. A SINGLE all-numeric line is sufficient on its own -- it is never a
    real query line either way, and requiring >=2 missed the equally common
    single-count shapes (a table-mangled column reduced to one row, or a
    flat-appendix strategy whose only content collapsed to one count). The
    >=80% fraction rule is unchanged, so multi-line behavior stays identical.
    Shared by the JATS table parser (cochrane_xml -- both the gutter-join
    path and the standard per-column pass, plus a final strategy-level
    filter in ``_parse_search_strategies``) and the Supplementary-Material
    HTML parser's final-strategy filter (cochrane_supplementary_html), same
    as is_search_line.
    """
    non_empty = [ln for ln in lines if ln]
    if not non_empty:
        return False
    numeric = [ln for ln in non_empty if _HIT_COUNT_LINE_RE.match(ln)]
    return len(numeric) / len(non_empty) >= 0.8


def keys_reconcile(a: str, b: str) -> bool:
    """True if two study keys plausibly denote the same study.

    Exact match, or one is a *word-boundary* prefix of the other. The prefix
    case is common and benign: the ``References to included studies`` heading
    often appends a trial-registry id to the author-year-country label
    (``"2v4v Draper 2013-UK EUCTR2008-006773-32-GB"``) that the matching
    ``Characteristics`` caption omits (``"2v4v Draper 2013-UK"``). The
    word-boundary requirement keeps genuine sibling studies distinct --
    ``"smith 2019"`` does not reconcile with ``"smith 2019a"`` (no space) but
    does with ``"smith 2019 nct01"``.
    """
    if a == b:
        return True
    lo, hi = (a, b) if len(a) <= len(b) else (b, a)
    return bool(lo) and hi.startswith(lo + " ")


def _fold_diacritics(text: str) -> str:
    """NFKD-decompose and drop combining marks, e.g. "peñata" -> "penata".
    Used only by :func:`keys_reconcile_loose` -- never applied to the
    persistent cache keys :func:`normalize_title`/:func:`study_key` produce."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


# (a) A single letter directly attached to a 4-digit year, e.g. the "a" in
# "drain 2014a" -- one reference covering several per-site Characteristics
# tables ("drain 2014a"/"2014b"/"2014c").
_YEAR_LETTER_SUFFIX_RE = re.compile(r"\b(\d{4})[a-z]\b")


def _strip_year_letter_suffix(key: str) -> str:
    return _YEAR_LETTER_SUFFIX_RE.sub(r"\1", key)


# (b) Leading surname particles sometimes dropped by one side of a
# ref-list/Characteristics pair, e.g. "van rie 2013" vs "rie 2013".
_LEADING_PARTICLES = frozenset(
    {"van", "von", "de", "del", "da", "der", "le", "la", "el"}
)


def _strip_leading_particle(key: str) -> str:
    tokens = key.split(" ")
    if len(tokens) >= 3 and tokens[0] in _LEADING_PARTICLES:
        return " ".join(tokens[1:])
    return key


_YEAR_TOKEN_RE = re.compile(r"^\d{4}$")


def _drop_middle_initial(key: str) -> str:
    """(c) Remove the first short (<=3 char, purely alphabetic) inner token
    -- neither the first nor the last -- when ``key`` carries a bare 4-digit
    year token, e.g. "kim ch 2015" -> "kim 2015" (an inserted middle initial
    one side's caption carries and the other omits)."""
    tokens = key.split(" ")
    if len(tokens) < 3 or not any(_YEAR_TOKEN_RE.match(t) for t in tokens):
        return key
    for i in range(1, len(tokens) - 1):
        if tokens[i].isalpha() and len(tokens[i]) <= 3:
            return " ".join(tokens[:i] + tokens[i + 1 :])
    return key


def keys_reconcile_loose(a: str, b: str) -> bool:
    """Warning-triage variant of :func:`keys_reconcile` -- used ONLY by
    ``cochrane_xml._reconcile_study_ids``'s ``reconcile:`` warning. Task 2
    gold matching deliberately stays on the strict :func:`keys_reconcile`;
    this function must never be substituted there.

    Diacritics are folded on both sides first (NFKD-normalize, drop
    combining marks -- inputs are already lowercase from
    :func:`study_key`). The pair then matches if the strict
    :func:`keys_reconcile` comparison (exact, or a word-boundary prefix)
    succeeds either as-is, or after applying AT MOST ONE of the following
    transformations to AT MOST ONE side of the pair (the other side always
    stays at its original, already-diacritic-folded text -- never two
    transformed sides, and never two of these stacked on one side):

    a. year-letter strip -- a single letter directly attached to a 4-digit
       year, e.g. ``"drain 2014a"`` -> ``"drain 2014"``.
    b. leading-particle strip -- a surname particle
       (van/von/de/del/da/der/le/la/el) dropped from one side, e.g.
       ``"van rie 2013"`` -> ``"rie 2013"``.
    c. middle-initial drop -- one short inner token removed when the key
       carries a bare 4-digit year, e.g. ``"kim ch 2015"`` -> ``"kim 2015"``.

    This is a small, deliberately narrow variant set tuned to real corpus
    mismatch patterns for warning suppression -- not a general fuzzy
    matcher. Restricting every comparison to at most one transformed side is
    what keeps it safe: it structurally cannot fold ``"smith 2019a"`` and
    ``"smith 2019b"`` to the same key at the same time (both letter-stripped
    would falsely reconcile genuinely distinct lettered sibling studies),
    because a candidate pair always keeps at least one side untransformed.
    """
    a = _fold_diacritics(a)
    b = _fold_diacritics(b)
    if keys_reconcile(a, b):
        return True
    for transform in (
        _strip_year_letter_suffix,
        _strip_leading_particle,
        _drop_middle_initial,
    ):
        candidate_a = transform(a)
        if candidate_a != a and keys_reconcile(candidate_a, b):
            return True
        candidate_b = transform(b)
        if candidate_b != b and keys_reconcile(a, candidate_b):
            return True
    return False


_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def extract_year(text: str) -> int | None:
    """Pull the first 4-digit year out of a citation string."""
    if not text:
        return None
    m = _YEAR_RE.search(text)
    return int(m.group(0)) if m else None
