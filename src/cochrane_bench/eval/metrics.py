"""Phase E: scoring model output against gold.

Task 2 (set precision/recall/F1) is fully objective and dependency-free.
Task 1/3 text similarity uses a lightweight token-level ROUGE-L / F1 that needs
no third-party package; if ``rouge-score`` is installed it can be swapped in by
the caller, but the built-in keeps the core install lean.
"""

from __future__ import annotations

import re
from typing import Iterable

from cochrane_bench.schemas import (
    CharacteristicsRow,
    ScreeningDataset,
    Task1Gold,
    Task2Gold,
    Task3Gold,
)
from cochrane_bench.text_utils import keys_reconcile, normalize_dashes, study_key

_TOKEN_RE = re.compile(r"\w+")


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalize_dashes(text).lower())


def prf(pred_set: set, gold_set: set) -> dict[str, float]:
    """Precision / recall / F1 for two sets.

    Both-empty is treated as *perfect agreement* (all 1.0), not 0.0: a review
    that genuinely has nothing to find (e.g. no included PMIDs) and a prediction
    that correctly also finds nothing is a correct answer, and should not drag a
    benchmark mean down. This matches the both-empty convention of ``rouge_l``
    and ``token_jaccard``. (If empty-gold reviews should instead be *excluded*
    from the aggregate, do that in the caller -- see docs/REMAINING_WORK.md §5.)
    """
    if not pred_set and not gold_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


_VALID_LABELS = {"included", "excluded"}


def _classification_metrics(
    pred_by_key: dict[str, str], gold_by_key: dict[str, str]
) -> dict:
    """Accuracy + per-class precision/recall/F1 for a closed candidate pool.

    Both dicts' *values* must already be normalized to exactly ``"included"``/
    ``"excluded"`` by the caller -- this is a defensive check on a caller bug,
    not a place callers should rely on for normalization.

    A key present in ``gold_by_key`` but missing from ``pred_by_key`` counts as
    incorrect for accuracy (abstention is penalized, not ignored). A key
    present in ``pred_by_key`` but absent from ``gold_by_key`` is out of scope
    for the per-class set computation (this is a closed-candidate-pool score,
    not an open one) and is ignored there, though callers may still want to
    surface it separately (e.g. as an ``unexpected_predictions``-style
    diagnostic) -- that is not this function's job.
    """
    bad = [
        v
        for v in list(pred_by_key.values()) + list(gold_by_key.values())
        if v not in _VALID_LABELS
    ]
    if bad:
        raise ValueError(
            f"_classification_metrics expects only {_VALID_LABELS} values, got {bad!r}"
        )

    if gold_by_key:
        correct = sum(
            1 for k, v in gold_by_key.items() if pred_by_key.get(k) == v
        )
        accuracy = correct / len(gold_by_key)
    else:
        accuracy = 1.0

    out: dict = {"accuracy": accuracy}
    for cls in ("included", "excluded"):
        gold_set = {k for k, v in gold_by_key.items() if v == cls}
        pred_set = {
            k for k, v in pred_by_key.items() if v == cls and k in gold_by_key
        }
        out[cls] = prf(pred_set, gold_set)
    return out


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(pred: str, gold: str) -> float:
    """Token-level ROUGE-L F1 (LCS-based). Returns 0..1."""
    p_tok, g_tok = _tokens(pred), _tokens(gold)
    if not p_tok or not g_tok:
        return 1.0 if not p_tok and not g_tok else 0.0
    lcs = _lcs_length(p_tok, g_tok)
    if lcs == 0:
        return 0.0
    precision = lcs / len(p_tok)
    recall = lcs / len(g_tok)
    return 2 * precision * recall / (precision + recall)


def _default_encoder(model_name: str = "all-MiniLM-L6-v2"):
    """Lazily build a default sentence-transformers encoder. Kept behind an
    optional import so the core install stays dependency-free (like the optional
    ``rouge-score`` extra)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        raise ImportError(
            "embedding_similarity needs the optional 'embed' extra: "
            "pip install -e '.[embed]' (or pass your own `encoder`)."
        ) from exc
    return SentenceTransformer(model_name)


def embedding_similarity(pred: str, gold: str, encoder=None) -> float:
    """Cosine similarity of sentence embeddings -- a *semantic* alternative to
    ROUGE-L for Task 1/3 (captures paraphrase that LCS/token overlap misses).

    ``encoder`` is any object exposing ``encode(list[str]) -> sequence of
    vectors`` (e.g. a sentence-transformers ``SentenceTransformer``). If omitted,
    a default model is built lazily via the optional ``embed`` extra. Empty-set
    handling matches the other metrics: both-empty -> 1.0, one-empty -> 0.0.
    Returns 0..1. Kept out of the default scorers on purpose -- the core ships
    dependency-free ROUGE-L; a caller opts into embeddings explicitly."""
    p, g = pred.strip(), gold.strip()
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    if encoder is None:
        encoder = _default_encoder()
    va, vb = encoder.encode([p, g])
    dot = sum(float(a) * float(b) for a, b in zip(va, vb))
    na = sum(float(a) * float(a) for a in va) ** 0.5
    nb = sum(float(b) * float(b) for b in vb) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def token_jaccard(pred: str, gold: str) -> float:
    p, g = set(_tokens(pred)), set(_tokens(gold))
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    return len(p & g) / len(p | g)


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


# ---------------------------------------------------------------------------
# score_task1 search-line normalization (owner decision, 2026-09-09; the
# operator-adjacency guard below generalized the same day, review round 1,
# to cover Ovid's bare-number combination notation alongside CENTRAL/RevMan's
# "#N" notation).
#
# Plain string comparison (normalize_dashes + lowercase + strip, the ONLY
# normalization search_lines used to get) cannot tell a near-perfect
# recovery from no answer at all: gold's own line-numbering/hit-count
# annotation is scorer noise, not part of the query. Concrete corpus case
# (PMC9997546) -- these two lines are the SAME query, but scored F1 0.000
# under plain string comparison:
#   gold: "1 MESH DESCRIPTOR Dizziness EXPLODE ALL AND CENTRAL:TARGET 809"
#   pred: "#1 MESH DESCRIPTOR Dizziness EXPLODE ALL AND CENTRAL:TARGET"
#
# Two things are stripped before comparison. Both strips share ONE guard --
# a line's own index/hit-count annotation is never directly adjacent to a
# boolean operator (AND/OR/NOT); when a leading or trailing number IS
# adjacent to one, that number is itself a set operand, not annotation, and
# must be left alone:
#   1. a trailing hit-count number (Ovid/CENTRAL's line-count column, e.g.
#      the "809"/"42" above) -- only when the line's LAST token is a bare
#      number AND the token immediately before it is not AND/OR/NOT. The
#      operator guard is what keeps this from misreading a combination
#      line's own last operand as a hit count -- both CENTRAL/RevMan's
#      "#N" notation (last token "#6" in "#5 AND #6" is not digits-only to
#      begin with, so it was always safe) and Ovid's BARE-number notation
#      (last token "7" in "6 and 7" IS digits-only, so without the operator
#      guard it reads as a hit count and gets shaved off, corrupting the
#      set reference). See _strip_trailing_hit_count.
#   2. a leading enumeration prefix ("1 ", "#1 ", "12. ", "3) ") -- the
#      line's OWN index, which gold and a model rarely agree on how to
#      spell even when the query text itself is identical -- only when the
#      token AFTER it is not AND/OR/NOT. Again this covers both notations:
#      "#5 AND #6" (bare combination, no separate own-index -- its first
#      "#N" IS the formula's first operand) and Ovid's "6 AND 7" (same
#      shape, no "#" sigil). A line that DOES carry a separate own-index
#      ahead of a formula (e.g. "#4 #1 AND #2 AND #3", or Ovid's
#      "8 6 and 7") has a non-operator token right after the first number
#      ("#1"/"6"), so the leading strip still applies to it. See
#      _strip_leading_line_number.
# Both rules are pinned in both directions by test_metrics.py's
# test_normalize_search_line_* -- gold "13 #5 AND #6 42" / pred "#5 AND #6",
# and gold "8 6 and 7 847" / pred "6 and 7", must each normalize identically.
# ---------------------------------------------------------------------------
_LEADING_LINE_NUM_TOKEN_RE = re.compile(r"^#?\d+[.)]?$")
_BOOLEAN_OPERATORS = {"AND", "OR", "NOT"}


def _strip_leading_line_number(text: str) -> str:
    tokens = text.split()
    if len(tokens) < 2:
        return text
    if not _LEADING_LINE_NUM_TOKEN_RE.match(tokens[0]):
        return text
    if tokens[1].upper() in _BOOLEAN_OPERATORS:
        return text
    return " ".join(tokens[1:])


def _strip_trailing_hit_count(text: str) -> str:
    tokens = text.split()
    if len(tokens) < 2 or not re.fullmatch(r"[\d,]+|\(\d[\d,]*\)", tokens[-1]):
        return text
    if tokens[-2].upper() in _BOOLEAN_OPERATORS:
        return text
    return " ".join(tokens[:-1])


def _normalize_search_line(line: str) -> str:
    """Canonical form of one ``SearchStrategy.lines`` entry for
    ``score_task1``'s ``search_lines`` comparison -- see the module comment
    above for the full rationale. Both strips key off the immediately
    adjacent token (not the whole line), so trailing-then-leading order does
    not change the result for any corpus shape seen so far."""
    text = normalize_dashes(line).strip()
    text = _strip_trailing_hit_count(text)
    text = _strip_leading_line_number(text)
    return re.sub(r"\s+", " ", text).strip().lower()


# ---------------------------------------------------------------------------
# Task scorers
# ---------------------------------------------------------------------------
def score_task1(pred: Task1Gold, gold: Task1Gold) -> dict:
    """Objectives and eligibility fields via ROUGE-L; search lines via set
    precision/recall/F1. ``objectives_rouge_l`` is separate from eligibility
    scores to preserve comparability (owner decision 2026-09-14).

    ``search_lines`` (the PRIMARY search-strategy score) compares
    :func:`_normalize_search_line`-normalized lines -- see that function and
    the module comment above it for why a plain string comparison silently
    scores a perfectly-recovered query as a total miss. ``search_lines_
    verbatim`` is the ORIGINAL plain-string (dash-fold + lowercase + strip
    only) comparison kept alongside it as a secondary, stricter diagnostic:
    does the prediction reproduce gold's own numbering/hit-count annotation
    too, not just the query text. Gold itself is never rewritten by this
    normalization -- only the scorer's own comparison keys change."""
    fields = [
        "types_of_studies",
        "types_of_participants",
        "types_of_interventions",
        "types_of_outcomes",
    ]
    elig = {
        f: rouge_l(getattr(pred.eligibility, f), getattr(gold.eligibility, f))
        for f in fields
    }

    design_criteria = {
        f: rouge_l(getattr(pred.eligibility, f), getattr(gold.eligibility, f))
        for f in (
            "index_tests", "target_conditions", "reference_standards",
            "phenomena_of_interest", "settings",
        )
        if getattr(gold.eligibility, f)
    }

    def _lines_verbatim(strategies) -> set[str]:
        out = set()
        for s in strategies:
            out.update(normalize_dashes(line).lower().strip() for line in s.lines)
        return out

    def _lines_normalized(strategies) -> set[str]:
        out = set()
        for s in strategies:
            out.update(_normalize_search_line(line) for line in s.lines)
        return out

    search = prf(
        _lines_normalized(pred.search_strategies), _lines_normalized(gold.search_strategies)
    )
    search_verbatim = prf(
        _lines_verbatim(pred.search_strategies), _lines_verbatim(gold.search_strategies)
    )
    return {
        "objectives_rouge_l": rouge_l(pred.objectives, gold.objectives),
        "eligibility_rouge_l": elig,
        "eligibility_mean": _mean(elig.values()),
        "design_criteria_rouge_l": design_criteria,
        "design_criteria_mean": _mean(design_criteria.values()) if design_criteria else None,
        "search_lines": search,
        "search_lines_verbatim": search_verbatim,
    }


# The two tags below are a closed, 2-member set (never extended at runtime,
# never derived from user/PMID/study-label data), so a ("study", key) element
# can NEVER equal a ("pmid", pmid) element regardless of what characters key
# or pmid contain -- unlike a formatted-string sentinel (e.g. f"pmid:{pmid}"),
# which would only be improbable-but-not-impossible to collide with a real
# study_key: study_key() (normalize_title(strip_study_id_suffix(...))) keeps
# punctuation (CLAUDE.md: "folds dashes and whitespace but keeps
# punctuation"), so e.g. study_key("pmid:12345") == "pmid:12345" -- a string
# sentinel scheme really can collide with a study label that happens to look
# like one. A tuple's first element is a structural type tag, not text that
# any study_key/pmid could ever equal, so the two tags partition the whole
# space by construction, not merely by convention.
_STUDY_TAG = "study"
_UNMATCHED_PMID_TAG = "pmid"


def _reduce_pmids_to_study_ids(
    pmids: Iterable[str], pmid_to_study_id: dict[str, list[str]]
) -> set[tuple[str, str]]:
    """Reduce a set of PMIDs to the study identities they name, via gold's
    ``Task2Gold.pmid_to_study_id`` -- the issue #17 study-level estimand
    (owner decision, issue comment 5446536989). Two PMIDs a prediction
    offers for the SAME study collapse to one ``(_STUDY_TAG, key)`` element
    here (one point of credit, not two); a PMID absent from the map --
    gold's own PMID that was never actually attached to a confirmed study
    identity, or a prediction's PMID gold never verified at all -- gets its
    own ``(_UNMATCHED_PMID_TAG, pmid)`` element instead, so it always counts
    as its own miss/false-positive rather than silently vanishing or merging
    with another unmatched guess. ``prf`` takes plain sets and only ever
    calls ``&``/``len`` on them, so a set of 2-tuples works unchanged.

    A PMID naming SEVERAL studies expands to one element per study, not to
    a single chosen one: that shape is common (453 pmids over 120 reviews
    in the built corpus, up to 7 studies each), and collapsing it would
    delete those studies from the reference standard entirely. Expanding
    means a prediction that offers such a PMID is credited with every study
    it names -- which is the correct reading of the gold, since gold itself
    knows the PMID is the only evidence any of those studies has.

    When ``pmid_to_study_id`` is empty (every gold row written before that
    field existed), EVERY pmid falls through to its own
    ``(_UNMATCHED_PMID_TAG, pmid)`` element -- the reduction degenerates to
    plain per-PMID identity, so the scores :func:`score_task2` returns are
    then numerically identical to comparing the flat PMID sets directly
    (see ``test_score_task2_backward_compat_empty_pmid_to_study_id``)."""
    reduced: set[tuple[str, str]] = set()
    for pmid in pmids:
        study_ids = pmid_to_study_id.get(pmid)
        if study_ids:
            reduced.update((_STUDY_TAG, study_id) for study_id in study_ids)
        else:
            reduced.add((_UNMATCHED_PMID_TAG, pmid))
    return reduced


def score_task2(pred: Task2Gold, gold: Task2Gold) -> dict:
    """Study-ID-reduced included/excluded precision/recall/F1 (PRIMARY --
    issue #17's study-level estimand, owner decision issue comment
    5446536989: "Primary score は PMID 数ではなく study ID に縮約して計算
    し、同一 study に複数 PMID があっても 1 study として数える"), plus the
    original flat PMID-set precision/recall/F1 (SECONDARY, report-level
    diagnostic -- "report-level の PMID 網羅性は secondary diagnostic とし
    て報告する").

    ``"included"``/``"excluded"`` are the primary, study-ID-reduced scores:
    both ``pred`` and ``gold``'s PMIDs are reduced through GOLD's
    ``pmid_to_study_id`` (never pred's own, which a prediction has no
    business supplying) via :func:`_reduce_pmids_to_study_ids` before
    ``prf`` compares them. ``"included_pmids"``/``"excluded_pmids"`` are the
    unreduced flat-PMID-set scores this function returned before issue #17 --
    kept byte-for-byte (same ``prf`` call, same inputs) as the secondary
    diagnostic the owner's plan asks for.

    Backward compatible by construction: see
    :func:`_reduce_pmids_to_study_ids`'s docstring for what an empty
    ``gold.pmid_to_study_id`` does to the primary score.
    """
    included_pmids_score = prf(set(pred.included_pmids), set(gold.included_pmids))
    excluded_pmids_score = prf(set(pred.excluded_pmids), set(gold.excluded_pmids))
    return {
        "included": prf(
            _reduce_pmids_to_study_ids(pred.included_pmids, gold.pmid_to_study_id),
            _reduce_pmids_to_study_ids(gold.included_pmids, gold.pmid_to_study_id),
        ),
        "excluded": prf(
            _reduce_pmids_to_study_ids(pred.excluded_pmids, gold.pmid_to_study_id),
            _reduce_pmids_to_study_ids(gold.excluded_pmids, gold.pmid_to_study_id),
        ),
        "included_pmids": included_pmids_score,
        "excluded_pmids": excluded_pmids_score,
    }


def score_task2_study_level(
    pred: ScreeningDataset, gold: ScreeningDataset, pmid_to_study_id: dict[str, list[str]]
) -> dict:
    """Recall of studies represented by gold-included records in one review."""
    predicted_included = {r.pmid for r in pred.records if r.label == "included"}
    included_studies: set[tuple[str, str]] = set()
    found: set[tuple[str, str]] = set()
    for record in gold.records:
        if record.label != "included":
            continue
        study_ids = pmid_to_study_id.get(record.pmid, [])
        # Keep singleton PMIDs distinct from study IDs with the same text.
        studies = {("study", sid) for sid in study_ids} if study_ids else {("pmid", record.pmid)}
        included_studies.update(studies)
        if record.pmid in predicted_included:
            found.update(studies)
    return {
        "n_included_studies": len(included_studies),
        "n_found": len(found),
        "included_study_recall": len(found) / len(included_studies) if included_studies else None,
    }


def score_task2_fulltext(pred: ScreeningDataset, gold: ScreeningDataset) -> dict:
    """Full-text-screening classification + exclusion-reason quality, for one
    review's :class:`ScreeningDataset` (native labels, already
    "included"/"excluded" -- no normalization needed)."""
    gold_by_key = {r.pmid: r.label for r in gold.records}
    pred_by_key = {r.pmid: r.label for r in pred.records}
    classification = _classification_metrics(pred_by_key, gold_by_key)

    pred_by_pmid = {r.pmid: r for r in pred.records}
    exclusion_reason_scores: list[float] = []
    for gold_record in gold.records:
        if gold_record.label != "excluded" or not gold_record.exclusion_reason:
            continue
        pred_record = pred_by_pmid.get(gold_record.pmid)
        # Gate on correct classification first: a prediction that labels the
        # candidate "included" cannot get credit for exclusion-reason text --
        # there is no valid exclusion reason for a study it didn't mark
        # excluded, regardless of any text overlap.
        if pred_record is None or pred_record.label != "excluded":
            exclusion_reason_scores.append(0.0)
            continue
        exclusion_reason_scores.append(
            rouge_l(pred_record.exclusion_reason, gold_record.exclusion_reason)
        )

    return {
        "classification": classification,
        "exclusion_reason_scores": exclusion_reason_scores,
    }



# ---------------------------------------------------------------------------
# Task 3 fuzzy identity matching: ONE shared bipartite matcher backs both
# study_identification (matching id strings) and extraction-cell row matching
# (matching CharacteristicsRow objects) -- see _tiered_match's docstring for
# the full design. Both matching problems reduce to the same shape: gold
# items, each carrying one or more candidate "identity strings" (a
# Characteristics row can be named under two different Cochrane conventions
# -- see CharacteristicsRow.ref_id / Task3Gold.ref_id_to_study_id); pred
# items, each carrying exactly one identity string (a prediction never has an
# established XML ref_id to resolve through). A single deterministic,
# maximum-cardinality algorithm decides both, replacing two independent
# first-fit-greedy matchers that used to live here.
# ---------------------------------------------------------------------------
def _identity_source_cost(
    gold_str: str, pred_str: str, source_index: int, key_of: dict[str, str]
) -> int | None:
    """Cost of matching ONE gold identity string (``source_index`` says which
    of the gold item's candidate identities this is -- 0 = its own label, 1 =
    a Characteristics row's resolved ref-list identity) against one pred
    identity string. Three strictness tiers, cheapest first:

    0. exact string equality.
    1. :func:`~cochrane_bench.text_utils.study_key` equality -- tolerates the
       registry-suffix/cosmetic differences that function normalizes away
       (e.g. ``"2v Bhatla 2010-IND 104479HPV-031"`` vs ``"2v Bhatla
       2010-IND"``).
    2. :func:`~cochrane_bench.text_utils.keys_reconcile` on the ``study_key``
       pair -- a strict word-boundary-prefix tolerance (see that function's
       docstring); deliberately NOT ``keys_reconcile_loose``, which is
       reserved for parser warning-triage only.

    Returns ``strictness * 2 + source_index`` (0..5) for whichever tier
    accepts the pair -- the cheapest tier, if more than one does -- or
    ``None`` if none does. The ``* 2 + source_index`` encoding is what makes
    an exact match on a WORSE source (cost 1) still beat a merely
    ``study_key``-equal match on the BETTER source (cost 2): see
    :func:`_tiered_match`'s docstring for why that relative ordering is
    deliberate."""
    if gold_str == pred_str:
        return source_index
    gold_key = key_of.get(gold_str, "")
    pred_key = key_of.get(pred_str, "")
    if not gold_key or not pred_key:
        return None
    if gold_key == pred_key:
        return 2 + source_index
    if keys_reconcile(gold_key, pred_key):
        return 4 + source_index
    return None


def _identity_cost(
    gold_identities: tuple[str, ...], pred_str: str, key_of: dict[str, str]
) -> int | None:
    """Cost of matching a gold item (its ordered tuple of candidate identity
    strings) against one pred identity string: the MINIMUM
    :func:`_identity_source_cost` over every source the gold item carries, or
    ``None`` if none of them match at any strictness tier."""
    best: int | None = None
    for source_index, gold_str in enumerate(gold_identities):
        cost = _identity_source_cost(gold_str, pred_str, source_index, key_of)
        if cost is not None and (best is None or cost < best):
            best = cost
    return best


def _build_cost_edges(
    gold_identities_list: list[tuple[str, ...]],
    pred_identities_list: list[str],
    key_of: dict[str, str],
) -> list[dict[int, int]]:
    """``edges[g] = {p: cost}`` for every pred index ``p`` (into
    ``pred_identities_list``) that has SOME admissible cost against gold
    index ``g`` (into ``gold_identities_list``) -- a non-edge (no strictness
    tier matches on any source) is simply omitted from the dict rather than
    stored as e.g. ``None``, so downstream code never has to distinguish
    "no edge" from "cost 0"."""
    edges: list[dict[int, int]] = []
    for gold_identities in gold_identities_list:
        row_edges: dict[int, int] = {}
        for pred_index, pred_str in enumerate(pred_identities_list):
            cost = _identity_cost(gold_identities, pred_str, key_of)
            if cost is not None:
                row_edges[pred_index] = cost
        edges.append(row_edges)
    return edges


def _max_cardinality_tiered_match(edges: list[dict[int, int]]) -> dict[int, int]:
    """Maximum-cardinality bipartite matching over ``edges`` (``edges[g] =
    {pred_index: cost}``, gold/pred both addressed by 0-based index into
    whatever CANONICALLY ORDERED lists the caller built them from -- see
    :func:`_tiered_match`), biased toward the cheapest edges among the
    matchings that achieve that maximum cardinality.

    Incremental Kuhn's algorithm (stdlib), run in six passes for cost tiers
    0..5 in ascending order: at the start of tier ``c``, every edge with
    ``cost <= c`` becomes ADMITTED (tier 5 admits every edge that exists at
    all, since costs never exceed 5), then one augmenting-path search is
    attempted from every gold vertex not yet matched, in ascending
    gold-index order. A gold vertex's admitted candidates are tried in
    ``(cost, pred_index)`` order -- explicitly sorted, never relying on
    dict/set iteration order -- so within one augmenting-path search the
    cheapest, lowest-index option is always preferred first. Two cheap
    guards skip work that cannot change the outcome: the tier loop stops
    once every gold vertex is matched, and a tier whose admitted edge count
    is unchanged from the previous tier (no new edge became admitted) is
    skipped entirely, since the augmenting-path search would run against an
    identical graph and find nothing new.

    The augmenting-path search itself (``_augment``, below) is an
    explicit-stack ITERATIVE depth-first search, not a Python-recursive one
    -- on purpose, and not as a size-based optimization: recursion depth
    grows one frame per vertex along the alternating path, so a
    Python-recursive version hits ``sys.getrecursionlimit()`` (1000 by
    default) on a sufficiently large or densely-connected input regardless
    of how big this benchmark's corpus happens to be today. Measured over
    the real gold corpus (``data/processed/{cc-by,cc-by-nc}/gold/
    task3_data_extraction.jsonl``, 327 reviews, 12,465 rows), the largest
    review is PMC10687884 with 758 Characteristics rows -- already within
    25% of the recursive ceiling -- and the pred side is model-generated,
    so its row count is not bounded by the corpus at all. The explicit
    stack has no interpreter-imposed depth limit, so it scales with input
    size instead of failing above a fixed threshold.

    Because every possible edge is admitted by the final tier and an
    augmenting-path search is attempted from every still-unmatched gold
    vertex at every tier, no augmenting path can remain once tier 5
    finishes -- by Berge's theorem ("a matching is maximum if and only if it
    admits no augmenting path") that means the result IS a
    maximum-cardinality matching, not merely a plausible-looking one. The
    ascending admission order is what biases WHICH maximum matching gets
    found: a strict match gets first claim on a pred item, and a looser
    match only reaches for the leftovers (re-homing an already-matched gold
    vertex via the standard Kuhn augmenting-path step when doing so grows
    the matching), rather than the reverse."""
    match_gold_to_pred: dict[int, int] = {}
    match_pred_to_gold: dict[int, int] = {}

    def _augment(start_g: int, admitted: list[list[int]], visited: set[int]) -> bool:
        """Iterative depth-first augmenting-path search from ``start_g`` --
        an explicit-stack rewrite of the textbook recursive Kuhn's-algorithm
        step, kept as a nested closure only to reuse ``match_gold_to_pred``/
        ``match_pred_to_gold`` from the enclosing scope exactly as the
        recursive version did (see the enclosing function's docstring for
        why this must not recurse).

        Each stack frame is ``[g, idx]``: ``g`` is the gold vertex that
        frame is searching from, and ``idx`` is the index into
        ``admitted[g]`` to resume from -- standing in for a paused
        recursive call's place in its own ``for`` loop. ``pending_p[i]``,
        parallel to ``stack[i]``, is the candidate frame ``i`` was
        mid-recursing on when it pushed a child, i.e. the local variable a
        recursive frame would still be holding while its call to
        ``_augment(match_pred_to_gold[p], ...)`` was pending; it is read
        back only once the child directly above it finishes, exactly when
        the recursive call would have returned, and used to decide that
        frame's own action (claim ``p`` for ``g`` and keep propagating
        success upward, or resume its own loop after a failed child)."""
        stack: list[list[int]] = [[start_g, 0]]
        pending_p: list[int | None] = [None]
        child_success: bool | None = None

        while stack:
            g, idx = stack[-1]
            candidates = admitted[g]

            if child_success is not None:
                p = pending_p[-1]
                if child_success:
                    match_pred_to_gold[p] = g
                    match_gold_to_pred[g] = p
                    stack.pop()
                    pending_p.pop()
                    continue  # child_success stays True: propagate to the frame above
                child_success = None  # consumed; resume this frame's own loop below

            advanced = False
            while idx < len(candidates):
                p = candidates[idx]
                idx += 1
                if p in visited:
                    continue
                visited.add(p)
                if p not in match_pred_to_gold:
                    match_pred_to_gold[p] = g
                    match_gold_to_pred[g] = p
                    stack.pop()
                    pending_p.pop()
                    child_success = True
                else:
                    stack[-1][1] = idx
                    pending_p[-1] = p
                    stack.append([match_pred_to_gold[p], 0])
                    pending_p.append(None)
                advanced = True
                break
            if not advanced:
                stack.pop()
                pending_p.pop()
                child_success = False

        return bool(child_success)

    prev_edge_count = -1
    for tier in range(6):
        if len(match_gold_to_pred) == len(edges):
            break
        admitted: list[list[int]] = []
        edge_count = 0
        for row_edges in edges:
            candidates = [p for p, cost in row_edges.items() if cost <= tier]
            candidates.sort(key=lambda p: (row_edges[p], p))
            admitted.append(candidates)
            edge_count += len(candidates)
        if edge_count == prev_edge_count:
            continue
        prev_edge_count = edge_count
        for g in range(len(edges)):
            if g not in match_gold_to_pred:
                _augment(g, admitted, set())

    return match_gold_to_pred


def _tiered_match(
    gold_identities_list: list[tuple[str, ...]], pred_identities_list: list[str]
) -> dict[int, int]:
    """The one shared matcher behind both Task 3 sub-scores
    (:func:`_study_identification_f1` and :func:`_match_gold_rows_to_pred_rows`)
    -- superseding the two independent first-fit-greedy matchers that used to
    exist here, which shared a bug family: each consumed its pred pool in
    whatever order the CALLER's input (or, for study ids, a ``set``'s
    hash-dependent iteration order) happened to present it, so the winning
    assignment -- and therefore the score -- could depend on input order or
    even on ``PYTHONHASHSEED``.

    ``gold_identities_list`` and ``pred_identities_list`` MUST already be in
    the caller's CANONICAL order (sorted by content, never by input/hash
    order -- see the two callers) before this function is reached: the
    result is addressed purely by position in these two lists, so an
    out-of-order caller silently reintroduces the exact input-order
    dependence this function exists to remove.

    Each gold item is a tuple of one or more candidate identity strings
    (source index 0 = its own label; source index 1, when present, = a
    Characteristics row's resolved ref-list identity -- see
    :func:`_match_gold_rows_to_pred_rows`). Each pred item is exactly ONE
    identity string; a prediction has no established XML ``ref_id`` to
    resolve through, so this never reads a resolution off ``pred``.

    The cost of a (gold, pred) pair is the MINIMUM, over every source the
    gold item carries, of :func:`_identity_source_cost` -- 0..5, cheapest
    first: exact-on-own-label (0), exact-on-resolved-identity (1),
    study_key-equal-on-own-label (2), study_key-equal-on-resolved-identity
    (3), keys_reconcile-on-own-label (4), keys_reconcile-on-resolved-identity
    (5). This ordering keeps the four match strengths the scorer has always
    recognised in their old relative priority (exact < study_key <
    keys_reconcile) while ALSO giving the resolved ref-list identity its own
    strictness ladder instead of only ever being tried at exact equality -- a
    gold row's resolved identity can now win a match via keys_reconcile
    (cost 5) exactly as its own label can (cost 4), a combination that
    previously had no path at all.

    Matching itself is :func:`_max_cardinality_tiered_match`: a
    maximum-cardinality matching (no gold item that COULD be matched is ever
    left unmatched for want of trying), biased toward the cheapest edges
    among the matchings that achieve that maximum -- see that function's
    docstring for the tiered-admission mechanics.

    Returns ``{gold_index: pred_index}`` (positions into the two input
    lists) for every gold item that could be matched at all; a gold item
    with no admissible edge to any pred item is simply absent from the
    result, same as the "no match" outcome the two callers have always
    handled."""
    # study_key() is precomputed once per DISTINCT identity string here,
    # rather than inside the O(gold x pred) cost-matrix build below, which
    # would otherwise recompute the same string's key many times over.
    key_of: dict[str, str] = {}
    for gold_identities in gold_identities_list:
        for s in gold_identities:
            if s not in key_of:
                key_of[s] = study_key(s)
    for s in pred_identities_list:
        if s not in key_of:
            key_of[s] = study_key(s)
    edges = _build_cost_edges(gold_identities_list, pred_identities_list, key_of)
    return _max_cardinality_tiered_match(edges)


def _row_content_key(row: CharacteristicsRow) -> tuple[str, str, str, str, str, str, str]:
    """Canonical sort key for one Characteristics row -- the full comparable
    content tuple, so two rows differing in nothing scoring-relevant sort
    identically (a stable sort then keeps them in whatever relative order
    they started, which is fine: they are interchangeable for scoring
    purposes). Used to put BOTH ``gold.rows`` and ``pred.rows`` into a
    canonical, input-order-independent sequence before :func:`_tiered_match`
    ever sees them -- see that function's docstring for why order-
    independence matters here."""
    return (
        row.study_id,
        row.ref_id,
        row.methods,
        row.participants,
        row.interventions,
        row.outcomes,
        row.notes,
    )


def _row_identities(row: CharacteristicsRow, ref_id_to_study_id: dict[str, str]) -> tuple[str, ...]:
    """A gold Characteristics row's candidate identity strings for
    :func:`_tiered_match`: its own ``study_id`` (source 0) always, plus --
    when ``row.ref_id`` is non-empty -- the resolved ref-list identity
    ``ref_id_to_study_id.get(row.ref_id, "")`` (source 1), UNLESS that
    resolution is empty or duplicates the own label already at source 0 (no
    point offering the matcher the same string twice under two source
    indices)."""
    identities = [row.study_id]
    if row.ref_id:
        resolved = ref_id_to_study_id.get(row.ref_id, "")
        if resolved and resolved != row.study_id:
            identities.append(resolved)
    return tuple(identities)


def _match_gold_rows_to_pred_rows(
    gold: Task3Gold, pred: Task3Gold
) -> dict[int, CharacteristicsRow]:
    """Maximum-cardinality 1:1 assignment from each ``gold.rows`` entry to AT
    MOST ONE ``pred.rows`` entry, via the shared :func:`_tiered_match` (see
    that function's docstring for the full matching design, and the
    module-level comment above it for why one matcher backs both Task 3
    sub-scores).

    Without a shared pred pool that gets consumed, a prediction that emits a
    single row for a multi-site trial gold represents with several per-site
    Characteristics rows (e.g. "RV5 Armah 2010-GHA"/"-KEN"/"-MLI", all
    resolving via ``ref_id`` to the one ref-list study "Armah 2010") would
    get that ONE row credited against EVERY gold row naming the same study --
    rewarding under-generation instead of penalizing it. A bipartite 1:1
    matching enforces a shared pool structurally, which is what prevents
    that.

    Both ``gold.rows`` and ``pred.rows`` are sorted into a canonical order
    (:func:`_row_content_key`) before matching -- this is what makes the
    result independent of the order either list arrived in (permuting
    ``pred.rows`` used to change which gold row won a shared candidate,
    since the pre-existing matcher consumed pred rows in ``pred.rows``'s own
    list order).

    Returns ``{id(gold_row): matched pred_row}`` -- keyed by object identity
    (not ``study_id``, which the real corpus already guarantees unique per
    review but a synthetic/adversarial ``Task3Gold`` need not) -- omitting
    any gold row left unmatched. The caller treats a missing key exactly
    like the previous "no match" (``p_row = None``) outcome."""
    gold_sorted = sorted(gold.rows, key=_row_content_key)
    pred_sorted = sorted(pred.rows, key=_row_content_key)
    gold_identities_list = [_row_identities(g_row, gold.ref_id_to_study_id) for g_row in gold_sorted]
    pred_identities_list = [p_row.study_id for p_row in pred_sorted]
    match_gold_to_pred = _tiered_match(gold_identities_list, pred_identities_list)
    return {id(gold_sorted[g]): pred_sorted[p] for g, p in match_gold_to_pred.items()}


def _study_identification_f1(pred_ids: list[str], gold_ids: list[str]) -> dict[str, float]:
    """Same precision/recall/F1 definition as :func:`prf`, but with ``tp``
    counted via the shared fuzzy matcher (:func:`_tiered_match`) instead of
    exact set intersection -- plain ``pred_set & gold_set`` cannot credit the
    registry-suffix/naming-scheme variation real study-id pairs carry (see
    :func:`_match_gold_rows_to_pred_rows`, the row-level analogue), but a
    straight fuzzy membership test without the 1:1 constraint would let one
    gold id double-count against several pred ids (or vice versa).

    Precision/recall denominators stay ``len(pred_set)``/``len(gold_set)`` on
    the plain deduplicated sets -- only ``tp`` goes through the fuzzy
    matcher. ``pred_set``/``gold_set`` are sorted before being handed to
    :func:`_tiered_match`, never iterated in raw ``set`` order: a ``set``'s
    iteration order for strings depends on ``PYTHONHASHSEED``, so a matcher
    driven directly off ``set`` order would make this score vary across
    otherwise-identical process runs -- exactly the bug the previous greedy
    matcher had."""
    pred_set, gold_set = set(pred_ids), set(gold_ids)
    if not pred_set and not gold_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    pred_sorted = sorted(pred_set)
    gold_sorted = sorted(gold_set)
    match_gold_to_pred = _tiered_match([(g,) for g in gold_sorted], pred_sorted)
    tp = len(match_gold_to_pred)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def score_task3(pred: Task3Gold, gold: Task3Gold) -> dict:
    """``study_identification``: fuzzy maximum-cardinality 1:1 study-id
    precision/recall/F1 (see :func:`_study_identification_f1`) -- NOT a plain
    set intersection, since real pred/gold study-id pairs can differ by
    registry suffix or naming scheme while still denoting the same study.
    ``extraction_rouge_l_mean``: mean per-cell ROUGE-L over gold Characteristics
    rows 1:1-matched (see :func:`_match_gold_rows_to_pred_rows`) to a pred
    row, each match consuming its pred row so it cannot also be credited to a
    different gold row."""
    study_f1 = _study_identification_f1(pred.included_study_ids, gold.included_study_ids)

    row_matches = _match_gold_rows_to_pred_rows(gold, pred)
    fields = ["methods", "participants", "interventions", "outcomes", "notes"]

    cell_scores: list[float] = []
    for g_row in gold.rows:
        p_row = row_matches.get(id(g_row))
        for f in fields:
            g_val = getattr(g_row, f)
            if not g_val:
                continue
            p_val = getattr(p_row, f) if p_row else ""
            cell_scores.append(rouge_l(p_val, g_val))

    # A review with no extractable gold cells (a protocol, an overview, or one
    # whose Characteristics fields are empty) imposes no extraction demand -- it
    # is vacuously satisfied and scores 1.0, not 0.0, so it doesn't drag the
    # corpus mean (same both-empty convention as prf / rouge_l; see §5).
    return {
        "study_identification": study_f1,
        "extraction_rouge_l_mean": _mean(cell_scores) if cell_scores else 1.0,
    }


def aggregate(scores: list[dict], keys: list[str]) -> dict:
    """Average a list of nested score dicts along the given leaf keys.

    ``keys`` are dotted paths, e.g. ``["included.f1", "excluded.f1"]``.
    """
    out = {}
    for key in keys:
        vals = []
        for s in scores:
            node = s
            for part in key.split("."):
                node = node.get(part, {}) if isinstance(node, dict) else {}
            if isinstance(node, (int, float)):
                vals.append(float(node))
        out[key] = _mean(vals)
    return out


def aggregate_reason_scores(scores: list[dict]) -> dict:
    """Macro + micro means of ``exclusion_reason_scores`` across a list of
    already-scored :func:`score_task2_fulltext` results (one dict per review).

    Not a simple dotted-path average (unlike :func:`aggregate`) because it
    needs each review's raw per-candidate list to compute both a macro mean
    (review-level: average of each review's own mean, ignoring reviews with no
    scorable candidates -- they are excluded from the average, not counted as
    0 or 1) and a micro mean (candidate-level: average over every individual
    score flattened across all reviews, which over-weights reviews with more
    scorable candidates -- the reason it's the secondary number).
    """
    review_means: list[float] = []
    all_scores: list[float] = []
    for s in scores:
        per_review_scores = s.get("exclusion_reason_scores", [])
        if per_review_scores:
            review_means.append(_mean(per_review_scores))
            all_scores.extend(per_review_scores)

    return {
        "exclusion_reason_macro_mean": _mean(review_means) if review_means else None,
        "exclusion_reason_micro_mean": _mean(all_scores) if all_scores else None,
        "exclusion_reason_n_reviews": len(review_means),
        "exclusion_reason_n_candidates": len(all_scores),
    }
