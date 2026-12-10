"""Tier-scoped corpus membership policy: which ``article_type``s the owner
has decided are not part of the benchmark corpus for a given tier.

Owner decision, 2026-08-13: **protocol articles are excluded from the
`cc-by-nc` benchmark corpus.** They are 191 of 463 parsed `cc-by-nc` reviews
(41%) -- a protocol carries eligibility criteria and a search strategy but no
executed studies, so (per `tasks/build_gold.py`'s existing Task 2/3 filter)
it only ever produced Task 1 gold. Task 1-only rows on 41% of the tier were
judged not worth the corpus-size inflation. The `cc-by` tier originally kept
its single protocol unchanged -- it was the small, already-hand-curated
redistributable slice, and one row was not judged worth a special case.

Owner decision, 2026-09-15 (JST, cc-by gold visual review): **the `cc-by`
tier's one protocol is excluded too, so `cc-by` now matches `cc-by-nc`'s
`protocol` policy exactly.** PMC12994130, the tier's only
`article_type == "protocol"` review, was flagged `needs_fix` on all three
Task 1/2/3 gold rows in the gold-review app with the note "これはプロトコルなので
レコードとしては除外" ("this is a protocol, so exclude it as a record") -- the
owner decided a lone protocol row is not worth keeping as a special case any
more than the 191 `cc-by-nc` ones were. Same enforcement as every other entry
in this module: Phase D/E only, never Phase A/B/C, so PMC12994130's fetched
XML and `data/interim/cc-by/parsed/PMC12994130.json` stay on disk untouched
and the policy is reversible without re-fetching.

Owner decision, 2026-09-02: **overview articles (Cochrane "overviews of
reviews", `article_type == "overview"`) are excluded from the benchmark
corpus in BOTH tiers.** An overview's included unit is other Cochrane
reviews, not primary studies, so it can never carry Task 2/3 gold, and its
Task 1 eligibility criteria describe which *reviews* to include -- a
different task from the primary-study systematic reviews this benchmark
scores. It surfaced because PMC10091483 (CD013588, an overview) appeared in
the cc-by gold-validation worklist (issue #13). Affected reviews (counted by
`article_type` in `data/interim/{tier}/parsed/*.json`): `cc-by` 3
(PMC10091483, PMC5461882, PMC8572368); `cc-by-nc` 6 (PMC5618451, PMC5618470,
PMC5621087, PMC5621088, PMC6517209, PMC8407250).

This is enforced in **Phase D/E only** (``tasks/build_gold.py``,
``eval/quality.py``, ``eval/audit_worklist.py``) -- never in Phase A/B/C
(enumerate/fetch/parse). Concretely: the excluded reviews' fetched XML and
`data/interim/{tier}/parsed/*.json` stay on disk untouched. This keeps the
policy reversible by editing one dict and re-running Phase D, with no
re-fetch and no re-parse of the 531-review corpus. Flip a review out of
this policy and its Task 1 gold reappears on the next `build-gold` run.

Owner decision, 2026-09-02: **``non-review``/``excluded`` article_types are
not corpus members in ANY tier, and that is now enforced by THIS module
rather than by each consumer re-testing ``article_type`` inline.**
``non-review`` is an editorial/letter/etc. the CDSR sweep caught; ``excluded``
is a review the owner excluded outright (``docs/DECISIONS_NEEDED20260709.md``
decision 1). This surfaced because PMC11580791 (a CDSR editorial,
``article_type == "non-review"``, `cc-by`) appeared in the `cc-by`
gold-validation worklist with no gold in any task -- `tasks/build_gold.py`
filtered it inline before building gold, but `eval/audit_worklist.py` and
`eval/quality.py` only applied this module's tier-scoped policy, which didn't
know about it yet. Centralizing it here means every consumer of
:func:`excluded_article_types` / :func:`split_by_policy` sees one filter,
with no second copy that can drift.

This module is declared in ONE place so no second copy of "which
article_types don't count" can drift out of sync with this one:
``tasks/build_gold.py``, ``eval/quality.py``, and ``eval/audit_worklist.py``
all import :func:`excluded_article_types` / :func:`split_by_policy` from
here rather than re-testing ``article_type`` inline.

Owner decision, 2026-09-02: **which reviews may use JATS-reference-derived
Task 2 evidence (``data_io/jats_reference_evidence.py``) is a hand-maintained
allowlist, not a threshold.** A review qualifies for this evidence source
only when a human has actually read its JATS XML and confirmed it has
structured study ``<ref-list>``s with (almost) no embedded PMIDs and no
RevMan data package -- a rule phrased as "zero embedded PMIDs" would have
rejected PMC12640750 outright over a single embedded PMID on one excluded
study, even though the review is otherwise the same shape as PMC12640735.
Keeping this as an explicit, per-review-confirmed list (rather than a
percentage/count threshold) means the JATS-derived population cannot grow
silently as new reviews are parsed -- each addition is a deliberate,
recorded decision. This constant is tier-independent (both entries happen to
be `cc-by`), so it is a plain ``frozenset[str]`` with no per-tier structure
and no import-time consistency guard like the one above.

Two further conditions still apply at the caller
(:func:`data_io.jats_reference_evidence.is_jats_reference_evidence_eligible`)
and are NOT relaxed by membership in this set: the review's
``.no_data_package`` sentinel must be present (confirmed absent, not merely
unchecked -- see ``data_io/pmc_cloud_client.py``), and ``article_type`` must
be ``"systematic-review"``.

Confirmations on record (both 2026-09-02, by reading each review's JATS XML):

* PMC12640735 (CD015363, `cc-by`, 2025, HPV vaccination NMA): 225 included +
  178 excluded studies, 0 embedded PMIDs among them.
* PMC12640750 (CD015364, `cc-by`, 2025, the sister HPV-vaccination NMA): 63
  included + 48 excluded studies, 1 embedded PMID -- on excluded study Hu
  2022 (ref_id ``CD015364-bbs2-0081``, PMID 35640980). The evidence builder
  skips any study that already carries an embedded PMID (see
  ``data_io/jats_reference_evidence.build_jats_reference_evidence``), so Hu
  2022 keeps its native PMID and the merge only ever adds PMIDs for the
  other 110 studies.

Owner decision, 2026-09-17: supplementary-reference Task 2 evidence is
restricted to ``SUPPLEMENTARY_REFERENCE_EVIDENCE_REVIEWS``, a hand-maintained
list, not a threshold. PMC12548016 has 23 included and 103 excluded studies
whose references live in Characteristics HTML. Its JATS has only a numbered
bibliography (two background PMIDs, no per-study ref-lists), and its DTA
data package has CSVs only, no study-data JSON or RIS. Each addition requires
human confirmation, so this population cannot grow silently.

Owner decision, 2026-09-16: **three specific reviews with zero included
studies ("empty reviews") are excluded from the benchmark corpus, in BOTH
tiers, by an explicit hand-maintained PMCID list -- not by any automated rule
keyed on the ``empty-review:`` parse warning.** An empty review found no
studies that met its own inclusion criteria, so -- exactly like a protocol --
it has no executed studies and can never carry Task 2/3 gold; it would only
ever produce a Task 1-only row, and the owner judged three rows not worth
keeping as corpus members any more than the earlier protocol rows were. All
three already carry ``data_io/cochrane_xml.py``'s ``empty-review:`` parse
warning, but that warning is deliberately NOT the exclusion trigger: the
owner considered and rejected excluding by warning (or by any
included-studies-count threshold), because a warning-based rule would exclude
silently as new reviews are parsed, with no per-review human confirmation --
the same reasoning that keeps :data:`JATS_REFERENCE_EVIDENCE_REVIEWS` a
confirmed allowlist rather than a threshold. All three ``article_type ==
"unknown"``, so they cannot be reached by :data:`EXCLUDED_ARTICLE_TYPES_BY_TIER`
at all -- this is a separate, orthogonal exclusion mechanism, unioned into
:func:`split_by_policy`'s drop decision alongside the article_type checks.

Confirmed empty reviews, by reading each review's own text (0 included
studies each; counted from ``data/interim/{tier}/parsed/{pmcid}.json``):

* PMC9997546 (`cc-by`, 2023, "Pharmacological interventions for persistent
  postural-perceptual dizziness (PPPD)"): abstract Main results states "We
  identified no studies that met our inclusion criteria" (0 included / 1
  excluded / 0 awaiting).
* PMC10012405 (`cc-by-nc`, 2023, "Therapeutics for treating mpox in
  humans"): the Authors' conclusions and the What's new section both state
  that the review is empty (0 included / 2 excluded / 5 awaiting).
* PMC10368521 (`cc-by-nc`, 2023; title not quoted): the abstract's
  Main results state that no trial met the inclusion criteria
  (0 included / 0 excluded / 2 awaiting).

Same enforcement as every other entry in this module: Phase D/E only, never
Phase A/B/C, so all three reviews' fetched XML and
``data/interim/{tier}/parsed/{pmcid}.json`` stay on disk untouched and the
policy is reversible without re-fetching.

**Build-time guard, as a separate function:** :func:`assert_empty_review_invariants`
takes BOTH halves that :func:`split_by_policy` already returned -- ``kept``
(reviews that already passed the ``article_type`` checks above) and
``dropped`` -- plus the tier, and enforces two invariants in each direction:

1. **Unregistered empty review.** Among ``kept``, any review with empty
   ``included_studies`` AND empty ``included_reviews`` that is NOT in
   :data:`EMPTY_REVIEWS` raises ``ValueError`` naming its pmcid, rather than
   silently letting an unreviewed empty review flow into gold as a
   Task-1-only row.
2. **Stale registration.** Among ``dropped``, any review whose pmcid IS in
   :data:`EMPTY_REVIEWS` but that now has a non-empty ``included_studies`` OR
   a non-empty ``included_reviews`` raises ``ValueError`` naming its pmcid and
   how many included_studies/included_reviews it actually has, rather than
   silently continuing to drop a review from the corpus after it has stopped
   being empty. This matters concretely for PMC10012405 (mpox): today its
   RCT review body is empty, but it also describes a non-randomized-studies
   review of tecovirimat/brincidofovir safety data that the parser does not
   currently put into ``included_studies`` -- if a future parser change ever
   starts capturing that material, this review must stop being silently
   dropped the moment it is no longer actually empty, which is exactly what a
   registration-only guard (checking only invariant 1) would fail to catch.

Both invariants raise via the same function call: if either is violated the
call raises exactly one ``ValueError``, and if both are violated at once the
single message names every offending pmcid for both invariants (see
:func:`assert_empty_review_invariants`'s own docstring and
``tests/test_corpus_policy.py`` for the exact wording and ordering).

The function deliberately lives on its own rather than being folded back into
:func:`split_by_policy`: that function is a pure partition used by read-only
consumers (``eval/quality.py``, ``eval/audit_worklist.py``, and --
transitively -- the review app) whose whole job is to *show* the owner a
data-quality problem, not to crash while doing it; only
``tasks/build_gold.py``'s Phase D (``build_gold_for_tier``) actually writes
gold, so only Phase D calls this guard, immediately after its
:func:`split_by_policy` call, passing it both the ``kept`` and ``dropped``
halves that call returned. This mirrors the existing division of labour in
this module: the policy knowledge (which article_types, which PMCIDs) lives
here regardless of who calls it; *when* to enforce it as a hard failure is a
decision each caller makes for itself, the same way ``excluded_article_types``
is plain data that ``build_gold_for_tier``, ``eval/quality.py`` and
``eval/audit_worklist.py`` each consume without any of them being forced to
also enforce a build-time invariant. It fires **only in Phase D** -- nothing
else in the codebase calls it. It deliberately does NOT fire for
``eval/quality.py``, ``eval/audit_worklist.py``, or (transitively, since it
calls ``audit_worklist`` at startup) the review app: those three exist to
*surface* a data-quality problem to the owner, and either invariant's
violation is exactly the kind of problem they should keep running long enough
to show -- an unregistered empty review stays visible in the worklist via its
own ``empty-review:`` parse warning (``data_io/cochrane_xml.py``) rather than
taking the whole tool down with it. Either violation therefore stops only
``build-gold`` for that tier, before it writes a single gold row, rather than
being silently dropped, silently kept in gold, or (for invariant 2) silently
dropped from the corpus after it stopped being empty -- the owner would
rather look at a hard failure at the one place gold is actually written, and
either add a PMCID or reconsider an existing one, than have gold silently
include or drop a review nobody has actually re-confirmed.

Invariant 1 also checks ``included_reviews``, purely as a forward-compatible
safety net: an overview's included unit is other Cochrane reviews, so it
normally has empty ``included_studies`` by design, and today that can never
reach the guard because ``overview`` is already dropped by the
``article_type`` check above -- but if that article_type policy is ever
relaxed, a real overview must not be misclassified as an empty review by this
guard. Invariant 1 is meant to run only on the post-article_type-filter
``kept`` set, deliberately: a ``protocol`` also has 0 included studies by
design and is expected to be dropped for that separate, article_type-keyed
reason already, before this guard would ever see it -- calling it on the
unfiltered input would misfire on every protocol that policy hasn't already
removed.

Owner decision, 2026-09-17: **reviews whose own Characteristics of included
studies tables contain only labels, with no content, are excluded from Task 3
gold by an explicit PMCID list.** Task 3 only; Task 1/2 gold and corpus
membership unchanged. Confirmed by reading each review's raw JATS
"Characteristics of included studies [ordered by study ID]" section (all
three are `cc-by-nc`):

* PMC7192094 (CD013597, hand hygiene rapid review): 14 tables with only a
  "Notes" label each (608 section characters); actual characteristics are
  in body Table 4, "Summary of included trials", which the owner chose not
  to extract.
* PMC10355136 (CD013603, integrated health services scoping review): 191
  tables with only "Study characteristics / Notes" labels; key
  characteristics are in body Table 4.
* PMC9726273 (CD015477, COVID-19 vaccines): 42 tables with only
  "Methods / Participants / Interventions / Outcomes / Notes" labels and
  no content (3581 section characters).

This is a list, not a rule: the owner keeps per-review confirmation rather
than excluding automatically on blank rows, for the same reason as
:data:`EMPTY_REVIEWS` and :data:`JATS_REFERENCE_EVIDENCE_REVIEWS`.
:func:`assert_empty_characteristics_invariants` checks both directions over
reviews that would get Task 3 gold: unregistered all-blank tables and stale
registrations (zero rows or any non-blank value) both stop the build.
Enforced only in Phase D by ``tasks/build_gold.py``, before any gold file is
written; nothing is re-parsed or re-fetched, and the policy is reversible.

Owner decision, 2026-09-22: **a PMID that lands in BOTH a review's included and
excluded Task 2 gold is resolved, not dropped -- with one hand-maintained
override list, :data:`TASK2_PMID_MISATTRIBUTIONS`, for the rare citation
error.** Before this decision, ``tasks/screening.py``'s ``build_screening_dataset``
silently dropped every such PMID from both labels and only listed it, by name,
in ``ScreeningDataset.ambiguous_label_pmids`` (``cc-by`` 13 PMIDs / 8 reviews,
``cc-by-nc`` 66 PMIDs / 48 reviews). The owner read every ``cc-by`` occurrence
against the review's own raw JATS XML and/or RevMan data package: 12 of the 13
are a genuine ``duplicate_reference`` -- the review itself cites a DIFFERENT
VERSION of the same underlying study (a duplicate publication, a post-hoc
analysis, a thesis of an already-included journal article) on both the
included and excluded side, e.g. ``Gärtner 2013`` (included) /
``Gartner 2013`` (excluded, reason "Duplicate"), ``ORATORIO 2017`` (included)
/ its post-hoc analyses ``Wolinsky 2018``/``Fox 2018`` (excluded), and
``Sampson 2019`` (included, the journal article) / ``Sampson 2020a``
(excluded, the thesis of the same study, whose own reference carries the
journal article's DOI/PMID). The DEFAULT resolution for this shape is
``resolved_label="included"`` -- the PMID is kept on the included side and
dropped from ``excluded_pmids``/every ``ExcludedStudyReason.pmids`` list it
appeared in, but the excluded-side reason row itself is NOT deleted, so the
"this version was a duplicate" text stays available as Task 2(b) gold. The
one exception, PMC9933422, is a genuine ``misattributed_pmid``: its included
study "ROMIO Study 2012" cites a 2011 conference abstract (Cho & Cheung,
*Contact Lens and Anterior Eye* 2011;34:S2-3) whose reference in the review's
own XML carries the DOI ``10.1016/j.clae.2013.09.007`` and PMID ``24144551``
of a DIFFERENT paper -- the excluded study "Chan 2014" (orthokeratology in
one pair of identical twins, same journal, 2014;37(2):116-9), which is the
paper that PMID actually belongs to. This is why the override list keys on
PMID, not on PMCID alone: only that one PMID's resolution flips, and every
other conflicting PMID in the same review (if any) still gets the default
``duplicate_reference``/``included`` reading. The mechanism, like every other
list in this module, is a hand-maintained allowlist (never a threshold), and
its entries record the correct side rather than merely flagging "this one is
different" -- so :func:`tasks.task2_label_conflicts.resolve_task2_label_conflicts`
(the sole reader) can apply it directly without re-deriving which side is
right. Enforced Phase D only (``tasks/build_gold.py``, after
``build_task2_gold``, before gold is written) -- nothing is re-fetched or
re-parsed, and the raw source review's own XML/data package is untouched.
Every entry not matching an actual included/excluded conflict on its review
(a stale registration, e.g. after a parser or evidence-merge change removes
the conflict) raises ``ValueError`` naming the pmcid and pmid, rather than
silently becoming a no-op -- see that function's own docstring. This decision
applies to both tiers automatically for the default reading; only
:data:`TASK2_PMID_MISATTRIBUTIONS`'s entries, each individually
owner-confirmed, override it.

Owner decision, 2026-09-27: **six PMIDs attached to studies they do not report
are removed from Task 2 gold by :data:`TASK2_GOLD_PMID_REMOVALS`.** This is an
explicit owner-maintained list, never a threshold, with a factual note for
each removal. Applied in Phase D only (``tasks/build_gold.py``), after label
conflicts are resolved; nothing is re-fetched or re-parsed. The policy is
reversible by editing the list and rebuilding gold. A listed PMID absent
from both included and excluded gold raises ``ValueError`` naming the pmcid
and pmid, so stale entries cannot silently become no-ops. The list is
tier-independent; all current entries are ``cc-by``.

Owner decision, 2026-09-22: **only the newest version of each Cochrane review
article is a corpus member, in either tier -- older versions are excluded by
an explicit, hand-maintained PMCID list, :data:`SUPERSEDED_REVIEW_VERSIONS`.**
The corpus enumerates PMC OA reviews by PMCID, and a Cochrane review that has
been updated (e.g. ``CD006103.pub8`` -> ``CD006103.pub9``) gets a NEW PMCID
per version, so a superseded version was flowing into the benchmark as an
independent review -- counting it separately inflates ``n`` and the apparent
detection power, and double-scores a system against the same underlying study
set (CD006103's pub8 and pub9 share an identical 245-study Task 2 judgement
set). Same shape as :data:`EMPTY_REVIEWS`: a hand-maintained list, not a
threshold on some automatic signal, so the excluded population cannot grow
silently as new reviews are parsed -- each entry is a version pair a human
has confirmed. 4 `cc-by` pairs + 21 `cc-by-nc` pairs (28 superseded PMCIDs
total); the list is tier-independent (a plain ``dict[str, str]``, like
:data:`EMPTY_REVIEWS`) because a PMCID belongs to exactly one tier.

Version identity is read from the review's own parsed ``doi`` (``ReviewDocument.doi``),
never from ``cochrane_id``/publisher-id -- the publisher-id can omit the
version suffix entirely (PMC6434239's publisher-id is ``CD008521`` with no
``.pub4``, while its DOI is ``10.1002/14651858.CD008521.pub4``), so it cannot
be trusted to distinguish versions. :func:`cochrane_article_version` parses a
DOI of the form ``10.1002/14651858.<ID>`` or ``10.1002/14651858.<ID>.pubN``
(``<ID>`` a two-letter-prefix Cochrane article id such as ``CD015016`` or
``MR000008``) into ``(article_id, version)``, treating a missing ``.pubN`` as
version 1; a DOI that doesn't match this shape returns ``None`` rather than
raising, so a review with an unparseable or absent DOI is simply excluded
from grouping (it cannot be compared against any other review's version).

Same enforcement as every other entry in this module: Phase D/E only, never
Phase A/B/C, so every superseded review's fetched XML and
``data/interim/{tier}/parsed/{pmcid}.json`` stay on disk untouched and the
policy is reversible without re-fetching. :func:`assert_superseded_version_invariants`
mirrors :func:`assert_empty_review_invariants`'s build-time-guard shape and is
called only from ``tasks/build_gold.py``'s Phase D, immediately after that
existing call -- never from :func:`split_by_policy` itself, and never by the
read-only consumers (``eval/quality.py``, ``eval/audit_worklist.py``, the
review app), which must keep running to surface a version-policy problem
rather than crash on one. It checks two invariants over the ``(kept,
dropped)`` pair :func:`split_by_policy` already returned:

1. **Duplicate article id among kept.** Two or more ``kept`` reviews whose DOI
   parses to the same ``article_id`` means an older version was not
   registered in :data:`SUPERSEDED_REVIEW_VERSIONS` -- both/all offending
   pmcids and the shared article id are named in the raised ``ValueError``. A
   ``kept`` review whose DOI does not parse is not grouped at all (it cannot
   be compared), so it never trips this invariant on its own.
2. **Stale registration.** A ``dropped`` review whose pmcid IS registered in
   :data:`SUPERSEDED_REVIEW_VERSIONS` but for which ``kept`` contains no
   review sharing its article id at a strictly higher version number -- i.e.
   the registration no longer reflects reality (the real newest version was
   itself dropped for an unrelated reason, or the version numbers were
   misread when the entry was written). This also fires when the dropped
   review's own DOI fails to parse, since a version that cannot be read
   cannot be confirmed superseded by anything.

Unlike :func:`assert_empty_review_invariants`, this guard takes no ``tier``
argument: grouping is entirely by ``article_id``, which is derived from the
DOI and is meaningless to scope by tier (a PMCID belongs to exactly one
tier already, via ``split_by_policy``'s per-tier ``reviews`` input), so there
is nothing tier-specific for the guard itself to report.

Confirmed superseded versions (by parsing every kept-corpus review's
``ReviewDocument.doi`` and grouping by article id -- the newest version per
article id is kept, everything else is listed here):

* `cc-by`: PMC10169257 (CD006103.pub8) -> PMC10303407 (CD006103.pub9);
  PMC11776059 (CD010216.pub9) -> PMC12599494 (CD010216.pub10); PMC9841767
  (CD015016.pub2) -> PMC10075508 (CD015016.pub3); PMC11706636
  (CD016058.pub2) -> PMC12645533 (CD016058.pub3).
* `cc-by-nc`: 21 pairs across CD001233, CD006404, CD008145, CD008521 (two
  older versions, pub4 and pub5, both superseded by the same pub6),
  CD009261, CD009593 (two older versions), CD011420, CD011444, CD011525,
  CD011689, CD012688, CD012768 (two older versions), CD012776, CD013359
  (two older versions), CD013398, CD013639, CD013652, CD013665 (two older
  versions), CD013705 (three older versions), CD015017, CD015395 -- see
  :data:`SUPERSEDED_REVIEW_VERSIONS` for the exact pmcid pairs and versions.

Orthogonal to one other, older ``article_type`` filter -- do not conflate:

* ``build_gold_for_tier``'s ``article_type in ("protocol", "overview")``
  filter (applied downstream of this module) says "corpus member, but lacks
  Task 2/3 material" -- it still gets Task 1 gold. This module's policy says
  "not a corpus member at all in this tier" -- it gets no gold, in no task,
  and is dropped before ``_coverage``/warning-bucketing/worklist sampling
  ever see it. Now that this module excludes both ``protocol`` and
  ``overview`` from both tiers (the 2026-09-15 decision above extended
  ``protocol`` to `cc-by`, matching the ``overview`` exclusion that already
  covered both tiers), that downstream filter is a no-op in practice -- a
  protocol or overview never reaches it as a corpus member any more in
  either tier. It stays in place regardless, as the safety net if this
  policy is ever relaxed for either article_type/tier combination.
"""

from __future__ import annotations

import re
from collections import defaultdict

from cochrane_bench.paths import VALID_TIERS
from cochrane_bench.schemas import CharacteristicsRow, ReviewDocument

# Matches the Cochrane-DOI shape `10.1002/14651858.<ID>` or
# `10.1002/14651858.<ID>.pub<N>`, anchored to the end of the string so a
# doi.org URL prefix (if present) doesn't prevent a match. See
# :func:`cochrane_article_version`.
_COCHRANE_DOI_VERSION_RE = re.compile(
    r"14651858\.([A-Za-z]{2}\d+)(?:\.pub(\d+))?$", re.IGNORECASE
)

def cochrane_article_version(doi: str | None) -> tuple[str, int] | None:
    """Parse a Cochrane review DOI into ``(article_id, version)``.

    ``doi`` is expected to look like ``10.1002/14651858.CD015016`` (version 1,
    implicit) or ``10.1002/14651858.CD015016.pub3`` (version 3); ``article_id``
    is returned upper-cased (``"CD015016"``). Returns ``None`` for ``None``,
    an empty string, or any string that doesn't end in this shape -- this
    function never raises, so a review with a missing or malformed DOI is
    simply excluded from version grouping rather than aborting the caller.
    See the module docstring's 2026-09-22 owner decision for why
    ``ReviewDocument.doi`` (not ``cochrane_id``/publisher-id, which can omit
    the version suffix) is the source of version identity.
    """
    if not doi:
        return None
    match = _COCHRANE_DOI_VERSION_RE.search(doi.strip())
    if not match:
        return None
    article_id = match.group(1).upper()
    version = int(match.group(2)) if match.group(2) else 1
    return (article_id, version)


EXCLUDED_ARTICLE_TYPES_BY_TIER: dict[str, frozenset[str]] = {
    "cc-by": frozenset({"protocol", "overview"}),
    "cc-by-nc": frozenset({"protocol", "overview"}),
}

# Tier-independent: these article_types are not corpus members in ANY tier --
# `non-review` is an editorial/letter/etc. the CDSR sweep caught, `excluded`
# is a review the owner excluded outright (docs/DECISIONS_NEEDED20260709.md
# decision 1). Unioned into `excluded_article_types` below (owner decision,
# 2026-09-02) so `split_by_policy` drops them too, in every tier.
NON_CORPUS_ARTICLE_TYPES: frozenset[str] = frozenset({"non-review", "excluded"})

# Hand-maintained allowlist of PMCIDs the owner has confirmed, by reading the
# JATS XML, may use JATS-reference-derived Task 2 evidence -- see the module
# docstring's "which reviews may use JATS-reference-derived Task 2 evidence"
# paragraph for the rationale and the per-PMCID confirmation notes.
JATS_REFERENCE_EVIDENCE_REVIEWS: frozenset[str] = frozenset({"PMC12640735", "PMC12640750"})

# See the module docstring's 2026-09-17 supplementary-reference evidence paragraph.
SUPPLEMENTARY_REFERENCE_EVIDENCE_REVIEWS: frozenset[str] = frozenset({"PMC12548016"})

# Hand-maintained allowlist of PMCIDs the owner has confirmed, by reading
# each review's own text, are "empty reviews" (0 included studies) -- see
# the module docstring's 2026-09-16 owner-decision paragraph for the
# per-PMCID confirmation notes and the rationale for a list rather than a
# threshold or an ``empty-review:`` warning-based rule. Flat and
# tier-independent like `JATS_REFERENCE_EVIDENCE_REVIEWS` above (PMCIDs are
# globally unique), even though these three happen to span both tiers.
EMPTY_REVIEWS: frozenset[str] = frozenset({"PMC9997546", "PMC10012405", "PMC10368521"})

# Hand-maintained, tier-independent Task 3 exclusions -- see the module
# docstring's 2026-09-17 owner decision for per-review source confirmation.
EMPTY_CHARACTERISTICS_REVIEWS: frozenset[str] = frozenset(
    {"PMC7192094", "PMC10355136", "PMC9726273"}
)

# Hand-maintained, tier-independent allowlist of superseded Cochrane review
# versions -- see the module docstring's 2026-09-22 owner decision. Every
# non-newest version of a Cochrane article (by `cochrane_article_version` on
# `ReviewDocument.doi`) is listed here, keyed by its own pmcid, mapping to a
# human-readable note naming the version and the pmcid of the version that
# superseded it. A PMCID belongs to exactly one tier, so this dict -- like
# `EMPTY_REVIEWS` -- needs no per-tier structure even though its entries span
# both tiers.
SUPERSEDED_REVIEW_VERSIONS: dict[str, str] = {
    "PMC10169257": "CD006103.pub8, superseded by CD006103.pub9 (PMC10303407)",  # cc-by
    "PMC11776059": "CD010216.pub9, superseded by CD010216.pub10 (PMC12599494)",  # cc-by
    "PMC9841767": "CD015016.pub2, superseded by CD015016.pub3 (PMC10075508)",  # cc-by
    "PMC11706636": "CD016058.pub2, superseded by CD016058.pub3 (PMC12645533)",  # cc-by
    "PMC6953206": "CD001233.pub3, superseded by CD001233.pub4 (PMC10061553)",  # cc-by-nc
    "PMC6353203": "CD006404.pub3, superseded by CD006404.pub4 (PMC9209011)",  # cc-by-nc
    "PMC4981642": "CD008145.pub3, superseded by CD008145.pub4 (PMC10698843)",  # cc-by-nc
    "PMC6434239": "CD008521.pub4, superseded by CD008521.pub6 (PMC8597890)",  # cc-by-nc
    "PMC6816010": "CD008521.pub5, superseded by CD008521.pub6 (PMC8597890)",  # cc-by-nc
    "PMC7389520": "CD009261.pub6, superseded by CD009261.pub7 (PMC9040710)",  # cc-by-nc
    "PMC6555588": "CD009593.pub4, superseded by CD009593.pub6 (PMC12305759)",  # cc-by-nc
    "PMC12045032": "CD009593.pub5, superseded by CD009593.pub6 (PMC12305759)",  # cc-by-nc
    "PMC4916932": "CD011420.pub2, superseded by CD011420.pub3 (PMC6802713)",  # cc-by-nc
    "PMC5875065": "CD011444.pub2, superseded by CD011444.pub3 (PMC6517148)",  # cc-by-nc
    "PMC6887842": "CD011525.pub2, superseded by CD011525.pub3 (PMC8406727)",  # cc-by-nc
    "PMC6388086": "CD011689.pub3, superseded by CD011689.pub4 (PMC12002006)",  # cc-by-nc
    "PMC6532761": "CD012688.pub2, superseded by CD012688.pub3 (PMC8763033)",  # cc-by-nc
    "PMC6513199": "CD012768.pub2, superseded by CD012768.pub4 (PMC12320217)",  # cc-by-nc
    "PMC8078545": "CD012768.pub3, superseded by CD012768.pub4 (PMC12320217)",  # cc-by-nc
    "PMC6262905": "CD012776.pub2, superseded by CD012776.pub3 (PMC8142305)",  # cc-by-nc
    "PMC8078611": "CD013359.pub2, superseded by CD013359.pub4 (PMC12548016)",  # cc-by-nc
    "PMC9446385": "CD013359.pub3, superseded by CD013359.pub4 (PMC12548016)",  # cc-by-nc
    "PMC8642787": "CD013398.pub3, superseded by CD013398.pub4 (PMC9536247)",  # cc-by-nc
    "PMC8078565": "CD013639.pub4, superseded by CD013639.pub5 (PMC9109458)",  # cc-by-nc
    "PMC7387103": "CD013652, superseded by CD013652.pub2 (PMC9671206)",  # cc-by-nc
    "PMC7386785": "CD013665, superseded by CD013665.pub3 (PMC9121352)",  # cc-by-nc
    "PMC8407425": "CD013665.pub2, superseded by CD013665.pub3 (PMC9121352)",  # cc-by-nc
    "PMC8078202": "CD013705, superseded by CD013705.pub4 (PMC12661640)",  # cc-by-nc
    "PMC8078597": "CD013705.pub2, superseded by CD013705.pub4 (PMC12661640)",  # cc-by-nc
    "PMC9305720": "CD013705.pub3, superseded by CD013705.pub4 (PMC12661640)",  # cc-by-nc
    "PMC8406455": "CD015017.pub2, superseded by CD015017.pub3 (PMC9215332)",  # cc-by-nc
    "PMC9487421": "CD015395.pub2, superseded by CD015395.pub3 (PMC10688265)",  # cc-by-nc
}

# Hand-maintained, owner-confirmed override for the rare Task 2 label
# conflict (a PMID in BOTH included_pmids and excluded_pmids) that is a
# genuine citation error rather than the default `duplicate_reference`
# reading -- see the module docstring's 2026-09-22 owner decision for the
# full rationale and per-PMID confirmation notes. Keyed pmcid -> pmid ->
# (the side this PMID actually belongs to, the owner's confirmation note),
# not a flat PMID set, because only this specific PMID's resolution flips;
# every other conflicting PMID on the same review (if any) still gets the
# default reading. Read only by
# `tasks.task2_label_conflicts.resolve_task2_label_conflicts`, which raises
# if an entry no longer names an actual included/excluded conflict on its
# review (a stale registration) rather than silently becoming a no-op.
TASK2_PMID_MISATTRIBUTIONS: dict[str, dict[str, tuple[str, str]]] = {
    "PMC9933422": {
        "24144551": (
            "excluded",
            "Included study 'ROMIO Study 2012' cites a 2011 conference abstract "
            "(Cho & Cheung, Contact Lens and Anterior Eye 2011;34:S2-3) whose "
            "reference carries the DOI 10.1016/j.clae.2013.09.007 and PMID "
            "24144551 of a different paper -- excluded study 'Chan 2014' "
            "(orthokeratology in one pair of identical twins, same journal "
            "2014;37(2):116-9). The PMID belongs to the excluded study, so the "
            "included side is the error (owner-confirmed against the raw JATS "
            "XML, 2026-09-22).",
        ),
    },
}

# Owner-confirmed Task 2 gold removals (2026-09-27), all cc-by.
# pmcid -> {pmid -> note}; applied only in Phase D.
TASK2_GOLD_PMID_REMOVALS: dict[str, dict[str, str]] = {
    "PMC10175042": {
        "36702122": "The review tags its Loiselle 2018 thesis citation, excluded as a thesis, with the PMID of the later journal article; the thesis exclusion lands on a journal article.",
    },
    "PMC12599494": {
        "26929207": "The data package DOI for Lucchiari 2022's conference-abstract reference resolves to the whole APOS 2016 abstract supplement, not the cited abstract.",
        "31565800": "The review's registry citation for Skelton 2022 (ACTRN12617000905369) carries the title and PMC link of a different Cochrane review (PMC6953262); the error is on the review side.",
    },
    "PMC12640735": {
        "36647323": "The JATS DOI for the Hikari 2022 / Megumi 2023 conference abstracts resolves to the whole JSOG 74th congress supplement.",
    },
    "PMC12645533": {
        "38116264": "The data package DOI resolves to a baseline-characteristics paper of a 2023 trial of 13-24-year-olds, not the linked Graham 2021 young-adult trial.",
    },
    "PMC5449577": {
        "18380534": "The review's own reference marks a narrative review on natriuretic peptides by the trial authors as a report of Krupicka 2010; it does not report the trial.",
    },
}

# Consistency guard, enforced at import time: every tier known to
# `paths.VALID_TIERS` must have an explicit entry here, even if that entry is
# the empty set. Without this guard, adding a tier to VALID_TIERS but
# forgetting to update this dict would make `excluded_article_types` fall
# through to a KeyError at first call (loud, but only at first use) or --
# worse, if the lookup used `.get(tier, frozenset())` instead of `[tier]` --
# silently default to "exclude nothing", which is the wrong failure mode for
# a policy module: a missing entry should be impossible to ship, not a quiet
# no-op discovered by someone noticing a tier's corpus count looks too big.
_missing_tiers = set(VALID_TIERS) - set(EXCLUDED_ARTICLE_TYPES_BY_TIER)
if _missing_tiers:
    raise RuntimeError(
        f"corpus/policy.py: EXCLUDED_ARTICLE_TYPES_BY_TIER is missing an entry "
        f"for tier(s) {sorted(_missing_tiers)!r}; every tier in paths.VALID_TIERS "
        f"must have an explicit policy entry (use frozenset() to exclude nothing)"
    )


def excluded_article_types(tier: str) -> frozenset[str]:
    """The set of ``article_type`` values that are not benchmark-corpus
    members in ``tier``. Raises ``ValueError`` for an unknown tier (mirrors
    ``paths.tier_paths``'s error shape so callers see a consistent message
    whichever choke point rejected the tier)."""
    if tier not in EXCLUDED_ARTICLE_TYPES_BY_TIER:
        raise ValueError(f"unknown tier {tier!r}; expected one of {VALID_TIERS}")
    return EXCLUDED_ARTICLE_TYPES_BY_TIER[tier] | NON_CORPUS_ARTICLE_TYPES


def split_by_policy(
    reviews: list[ReviewDocument], tier: str
) -> tuple[list[ReviewDocument], list[ReviewDocument]]:
    """Partition ``reviews`` into ``(kept, dropped)`` per ``tier``'s policy,
    preserving input order in both halves.

    Returns both halves -- not just ``kept`` -- so a caller is structurally
    forced to have the dropped set in hand and can surface its count rather
    than let it vanish. This mirrors the repo's existing convention of never
    silently dropping records (see ``audit_worklist.build_worklist``'s
    ``dropped_green_count``, which reports how many green reviews were left
    out of a sample rather than just returning the sample).

    Also drops any review whose pmcid is in :data:`EMPTY_REVIEWS` (owner
    decision 2026-09-16, see the module docstring) or in
    :data:`SUPERSEDED_REVIEW_VERSIONS` (owner decision 2026-09-22 -- an older
    version of a Cochrane review article that a newer PMCID has superseded).
    This function itself never raises on an unregistered empty review or an
    unregistered duplicate review version -- it is a pure partition, used by
    read-only consumers that must keep running to show the owner a
    data-quality problem rather than crash on one. A caller that goes on to
    *write* gold from the ``kept`` half (today, only
    ``tasks/build_gold.py``'s Phase D) must separately call
    :func:`assert_empty_review_invariants` and
    :func:`assert_superseded_version_invariants` on the ``kept`` and
    ``dropped`` halves this function returns; see those functions' own
    docstrings and the module docstring's "Build-time guard" paragraph for
    the invariants they enforce and why they are not enforced here.
    """
    excluded_types = excluded_article_types(tier)
    kept: list[ReviewDocument] = []
    dropped: list[ReviewDocument] = []
    for review in reviews:
        if (
            review.article_type in excluded_types
            or review.pmcid in EMPTY_REVIEWS
            or review.pmcid in SUPERSEDED_REVIEW_VERSIONS
        ):
            dropped.append(review)
        else:
            kept.append(review)

    return kept, dropped


def _characteristics_row_is_blank(row: CharacteristicsRow) -> bool:
    return not any(str(value).strip() for value in row.raw_fields.values()) and not any(
        value.strip()
        for value in (row.methods, row.participants, row.interventions, row.outcomes, row.notes)
    )


def assert_empty_characteristics_invariants(reviews: list[ReviewDocument], tier: str) -> None:
    """Check both directions of the Task 3 exclusion list before writing gold.

    ``reviews`` contains only reviews that would otherwise get Task 3 gold.
    Report every unregistered all-blank review and stale registration in one
    ``ValueError``. Zero rows alone are not an unregistered all-blank review.
    """
    unregistered: list[str] = []
    stale: list[str] = []
    for review in reviews:
        all_blank = bool(review.characteristics_included) and all(
            _characteristics_row_is_blank(row) for row in review.characteristics_included
        )
        if review.pmcid in EMPTY_CHARACTERISTICS_REVIEWS:
            if not all_blank:
                stale.append(review.pmcid)
        elif all_blank:
            unregistered.append(review.pmcid)

    errors: list[str] = []
    if unregistered:
        errors.append(
            f"unregistered empty Characteristics review(s) {sorted(unregistered)!r} "
            f"in tier {tier!r} have non-empty rows, all blank, but are not in "
            f"corpus.policy.EMPTY_CHARACTERISTICS_REVIEWS. Read the review's "
            f"Characteristics section and either register its pmcid with a "
            f"confirmation note or fix the parse."
        )
    if stale:
        errors.append(
            f"review(s) registered in corpus.policy.EMPTY_CHARACTERISTICS_REVIEWS "
            f"no longer have non-empty rows, all blank, in tier {tier!r}: "
            f"{sorted(stale)!r}. Re-check the review's Characteristics section "
            f"and remove its pmcid from EMPTY_CHARACTERISTICS_REVIEWS."
        )
    if errors:
        raise ValueError("assert_empty_characteristics_invariants: " + " | ".join(errors))


def assert_empty_review_invariants(
    kept: list[ReviewDocument], dropped: list[ReviewDocument], tier: str
) -> None:
    """Raise ``ValueError`` if either of two "empty review" invariants is
    violated, checking both directions between :data:`EMPTY_REVIEWS` and the
    reviews' own ``included_studies``/``included_reviews``:

    1. **Unregistered empty review**: a review in ``kept`` has zero
       ``included_studies`` AND zero ``included_reviews`` but is NOT a
       confirmed :data:`EMPTY_REVIEWS` entry.
    2. **Stale registration**: a review in ``dropped`` IS a confirmed
       :data:`EMPTY_REVIEWS` entry, but now has a non-empty
       ``included_studies`` OR a non-empty ``included_reviews`` -- i.e. it is
       no longer actually empty, yet the allowlist would keep silently
       dropping it from the corpus.

    ``kept`` and ``dropped`` are meant to be exactly the two halves
    :func:`split_by_policy` already returned for ``tier``: ``kept`` reviews
    already passed the ``article_type`` checks, so a ``protocol``/``overview``
    (0 included studies/reviews by design) never reaches invariant 1 at all;
    ``dropped`` reviews are whatever :func:`split_by_policy` removed,
    including every :data:`EMPTY_REVIEWS` entry it saw. If both invariants
    are violated in the same call, one ``ValueError`` is raised naming every
    offending pmcid for both. See the module docstring's "Build-time guard"
    paragraph for the full rationale, including why this lives as its own
    function rather than inside :func:`split_by_policy`: only a caller that
    actually writes gold (``tasks/build_gold.py``'s Phase D, immediately
    after its :func:`split_by_policy` call) enforces these invariants as a
    hard failure; read-only consumers of :func:`split_by_policy`
    (``eval/quality.py``, ``eval/audit_worklist.py``, and -- transitively --
    the review app) never call this function and so never crash on either
    violation -- an unregistered empty review stays visible to the owner via
    the review's own ``empty-review:`` parse warning instead.
    """
    unregistered_empty = [
        review.pmcid
        for review in kept
        if not review.included_studies and not review.included_reviews
    ]

    no_longer_empty = [
        review
        for review in dropped
        if review.pmcid in EMPTY_REVIEWS
        and (review.included_studies or review.included_reviews)
    ]

    errors: list[str] = []
    if unregistered_empty:
        errors.append(
            f"unregistered empty review(s) {sorted(unregistered_empty)!r} in tier "
            f"{tier!r} have zero included_studies and zero included_reviews but are "
            f"not in corpus.policy.EMPTY_REVIEWS. Read the review's own text "
            f"(abstract / Authors' conclusions / What's new) to confirm it is a "
            f"genuine empty review (no studies met its inclusion criteria) and add "
            f"its pmcid to EMPTY_REVIEWS with a confirmation note; if it is not "
            f"actually empty, fix the parse instead."
        )
    if no_longer_empty:
        details = ", ".join(
            f"{review.pmcid} ({len(review.included_studies)} included_studies, "
            f"{len(review.included_reviews)} included_reviews)"
            for review in sorted(no_longer_empty, key=lambda review: review.pmcid)
        )
        errors.append(
            f"review(s) registered in corpus.policy.EMPTY_REVIEWS are no longer "
            f"empty, in tier {tier!r}: {details}. Read the review's own text again "
            f"to reconfirm whether it should still be excluded, then either remove "
            f"its pmcid from EMPTY_REVIEWS or add a note explaining why it should "
            f"still be dropped despite no longer being empty."
        )
    if errors:
        raise ValueError(
            "assert_empty_review_invariants: " + " | ".join(errors)
        )


def assert_superseded_version_invariants(
    kept: list[ReviewDocument], dropped: list[ReviewDocument]
) -> None:
    """Raise ``ValueError`` if either of two "superseded review version"
    invariants is violated, checking both directions between
    :data:`SUPERSEDED_REVIEW_VERSIONS` and the reviews' own
    ``doi``-derived Cochrane article versions (:func:`cochrane_article_version`):

    1. **Duplicate article id among kept**: two or more reviews in ``kept``
       whose DOI parses to the same ``article_id`` -- i.e. an older version
       was not registered in :data:`SUPERSEDED_REVIEW_VERSIONS`. A ``kept``
       review whose DOI does not parse (:func:`cochrane_article_version`
       returns ``None``) is excluded from grouping entirely, since it cannot
       be compared to any other review's version.
    2. **Stale registration**: a review in ``dropped`` IS a confirmed
       :data:`SUPERSEDED_REVIEW_VERSIONS` entry, but ``kept`` contains no
       review sharing its article id at a strictly higher version number --
       either because the real newest version was itself dropped for an
       unrelated reason, or because the registration's version numbers no
       longer match reality. This also fires when the dropped review's own
       DOI fails to parse, since an unreadable version can never be confirmed
       superseded by anything in ``kept``.

    ``kept`` and ``dropped`` are meant to be exactly the two halves
    :func:`split_by_policy` already returned: every :data:`SUPERSEDED_REVIEW_VERSIONS`
    entry present in the tier's input is in ``dropped`` (that is what
    :func:`split_by_policy` now does), so invariant 2 only ever looks at
    reviews actually seen for this tier -- a registered pmcid absent from
    both halves (not part of this tier's corpus at all) is silently skipped
    by both invariants, exactly like :func:`assert_empty_review_invariants`
    skips an :data:`EMPTY_REVIEWS` entry from another tier. If both
    invariants are violated in the same call, one ``ValueError`` is raised
    naming every offending pmcid/article id for both.

    Unlike :func:`assert_empty_review_invariants`, this function takes no
    ``tier`` argument -- grouping is entirely by ``article_id`` (derived from
    the DOI), and a PMCID already belongs to exactly one tier by construction
    of ``split_by_policy``'s per-tier input, so there is nothing tier-scoped
    left for this guard to report. See the module docstring's 2026-09-22
    owner decision for the full rationale, including why this lives as its
    own function -- called only by ``tasks/build_gold.py``'s Phase D,
    immediately after its existing :func:`assert_empty_review_invariants`
    call -- rather than inside :func:`split_by_policy` itself: read-only
    consumers (``eval/quality.py``, ``eval/audit_worklist.py``, and --
    transitively -- the review app) must keep running to surface a
    version-policy problem to the owner rather than crash on one.
    """
    by_article_id: dict[str, list[str]] = defaultdict(list)
    for review in kept:
        version = cochrane_article_version(review.doi)
        if version is None:
            continue
        article_id, _ = version
        by_article_id[article_id].append(review.pmcid)

    duplicate_groups = {
        article_id: pmcids for article_id, pmcids in by_article_id.items() if len(pmcids) > 1
    }

    stale: list[str] = []
    for review in dropped:
        if review.pmcid not in SUPERSEDED_REVIEW_VERSIONS:
            continue
        own_version = cochrane_article_version(review.doi)
        if own_version is None:
            stale.append(review.pmcid)
            continue
        article_id, version_num = own_version
        has_newer_kept_version = any(
            (kept_version := cochrane_article_version(kept_review.doi)) is not None
            and kept_version[0] == article_id
            and kept_version[1] > version_num
            for kept_review in kept
        )
        if not has_newer_kept_version:
            stale.append(review.pmcid)

    errors: list[str] = []
    if duplicate_groups:
        details = "; ".join(
            f"{article_id}: {sorted(pmcids)!r}"
            for article_id, pmcids in sorted(duplicate_groups.items())
        )
        errors.append(
            f"kept reviews share a Cochrane article id with no version "
            f"registered as superseded: {details}. Read each older version's "
            f"DOI, confirm which is newest, and add every other pmcid to "
            f"corpus.policy.SUPERSEDED_REVIEW_VERSIONS."
        )
    if stale:
        errors.append(
            f"review(s) registered in corpus.policy.SUPERSEDED_REVIEW_VERSIONS "
            f"have no newer version of the same article among kept reviews: "
            f"{sorted(stale)!r}. Re-check the registered pmcid's own DOI and the "
            f"DOI of the pmcid it is supposed to be superseded by, then fix or "
            f"remove the registration."
        )
    if errors:
        raise ValueError("assert_superseded_version_invariants: " + " | ".join(errors))
