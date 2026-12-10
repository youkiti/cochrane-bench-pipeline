#!/usr/bin/env python
"""Independent recall audit for Task 2 PMID resolution (issue #17).

Samples references whose latest ``pmid_resolution_cache.jsonl`` row says
``unresolved`` / ``no_match_found`` and probes PubMed with FOUR raw ESearch
queries that are deliberately independent of the resolution pipeline's own
search paths (no ECitMatch, no pipeline query normalization):

  1. title_phrase       "<title>"[Title]
  2. author_journal_year <surname>[au] AND "<journal>"[ta] AND <year>[pdat]
  3. journal_vol_page    "<journal>"[ta] AND <volume>[vi] AND <first page>[pg]
  4. title_words_author  <informative title words>[Title] AND <surname>[au]

Candidate PMIDs are EFetched and scored with
``SequenceMatcher(None, citation_match_key(a), citation_match_key(b),
autojunk=False).ratio()``; a ratio >= 0.85 is a *machine hit*. The final call
on every hit (same paper / other publication of the same study / different
paper) is a human judgment -- this script only produces the classification
sheet, it never writes anything into ``data/interim`` or the gold files.

Design provenance: this reconstructs the seeded audit described in issue #17
(original 2026-08-13 run, seed retaken as 20260818 for the 2026-08-18 rerun).
The original script was never committed; this one is, so step-7 reruns stay
reproducible. Population membership changes between runs as the pipeline
improves, so a fixed seed reproduces the *sampling procedure*, not the exact
sample of an earlier run. Within one out dir, however, the sample IS exact:
the first real run freezes its draw into ``sample_manifest.json``, and every
resume audits that frozen sample even if the live population has since
drifted (one concurrent cache append reshuffles a fresh draw -- measured:
~82 of 261 keys change). Redraw by pointing ``--out-dir`` somewhere fresh.

Ground rules honored (CLAUDE.md):
  - one JSONL row appended per processed reference; rerunning resumes by key
  - results.jsonl only ever holds rows from ONE frozen draw (rows outside the
    manifest's sample abort the run) -- the report's rate/CI never mix draws
  - transient NCBI failures RAISE (after pubmed_client's retry layers) --
    they are never persisted as "no hits"
  - probe queries are logged, request URLs (which carry the API key) are not

Typical usage, from the main checkout's repo root:

  PYTHONIOENCODING=utf-8 python scripts/audit_task2_recall.py --dry-run
  PYTHONIOENCODING=utf-8 python scripts/audit_task2_recall.py --limit 3
  PYTHONIOENCODING=utf-8 python scripts/audit_task2_recall.py
  PYTHONIOENCODING=utf-8 python scripts/audit_task2_recall.py --report
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import requests
from pydantic import BaseModel, Field

from cochrane_bench.config.settings import Settings
from cochrane_bench.corpus.manifest import append_jsonl, read_jsonl
from cochrane_bench.data_io.pubmed_client import (
    CITATION_MATCHER_MIN_DELAY,
    efetch_by_pmids,
    esearch_bounded,
)
from cochrane_bench.paths import VALID_TIERS, data_root, tier_paths
from cochrane_bench.schemas import (
    ArticleRecord,
    PackageReferenceEvidence,
    ReferenceResolution,
    Task2Evidence,
)
from cochrane_bench.tasks.resolve_task2_pmids import _build_reference_lookup
from cochrane_bench.text_utils import citation_match_key

# A probe whose true hit count exceeds this is recorded as overflow (count
# only, no ids) -- same idea as the pipeline's _TITLE_WORDS_MAX_HITS guard.
MAX_HITS_PER_PROBE = 50
# Machine-hit threshold from the issue #17 audit design.
HIT_RATIO_THRESHOLD = 0.85
# journal+volume+page candidates below the title threshold are still worth a
# human look (translated/broken titles -- the Picon case), but only when the
# probe was selective enough to mean something.
AUX_BIBLIO_MAX_COUNT = 5
# Backoff before the second EFetch round: parse_pubmed_xml returns [] on a
# malformed HTTP-200 body, and back-to-back rounds land inside the same NCBI
# throttling window, so the retry has to wait the blip out to mean anything.
EFETCH_RETRY_BACKOFF_SECONDS = 5.0

_STOPWORDS = frozenset(
    """a an the of in on for and or with to at by from into after before during
    versus vs study trial randomized randomised controlled randomly effect
    effects efficacy safety treatment therapy patients patient clinical use
    using among between comparison compared""".split()
)


# ---------------------------------------------------------------------------
# Persisted rows
# ---------------------------------------------------------------------------
class AuditProbe(BaseModel):
    name: str
    query: str
    count: int
    ids: list[str] = Field(default_factory=list)
    overflow: bool = False


class AuditHit(BaseModel):
    pmid: str
    ratio: Optional[float] = None  # None when either side has no title
    probes: list[str] = Field(default_factory=list)
    title: str = ""
    journal: str = ""
    pub_year: Optional[int] = None
    first_author: str = ""
    volume: str = ""
    first_page: str = ""
    # Cross-reference against the pipeline's own attempt log for this
    # reference: had it ever seen this PMID, and why was it rejected?
    pipeline_methods: list[str] = Field(default_factory=list)
    pipeline_reject_reasons: list[str] = Field(default_factory=list)


class AuditResult(BaseModel):
    tier: str
    pmcid: str
    study_id: str
    kind: str
    reference_index: int
    reference_type: str = ""
    ref_title: str = ""
    ref_authors: list[str] = Field(default_factory=list)
    ref_source: str = ""
    ref_pub_year: Optional[int] = None
    ref_volume: str = ""
    ref_issue: str = ""
    ref_pages: str = ""
    ref_doi: Optional[str] = None
    probes: list[AuditProbe] = Field(default_factory=list)
    candidate_count: int = 0
    hits: list[AuditHit] = Field(default_factory=list)  # ratio >= threshold
    aux_biblio: list[AuditHit] = Field(default_factory=list)  # below threshold
    best_ratio: Optional[float] = None

    def key(self) -> tuple[str, str, str, str, int]:
        return (self.tier, self.pmcid, self.study_id, self.kind, self.reference_index)


# ---------------------------------------------------------------------------
# Population / sampling
# ---------------------------------------------------------------------------
# Same shape and order as AuditResult.key().
SampleKey = tuple[str, str, str, str, int]


class SampleManifest(BaseModel):
    """Frozen at the first real (non-dry-run) draw so interrupted runs resume
    the SAME sample. The population is re-derived from the live cache on every
    invocation, and a single concurrent ``resolve-task2-pmids`` append
    reshuffles a fresh ``random.sample`` draw (measured: ~82 of 261 keys
    change) -- without this freeze, a resumed run would append rows from a
    different sample and the report would present the union as one sample
    with one Wilson CI."""

    seed: int
    n: int
    population_size: int
    keys: list[SampleKey]


def load_latest() -> tuple[
    dict[SampleKey, ReferenceResolution],
    dict[tuple[str, str, int], PackageReferenceEvidence],
]:
    """Latest cache row per reference across both tiers, plus the lookup that
    joins a row back to its bibliographic metadata."""
    latest: dict[SampleKey, ReferenceResolution] = {}
    lookup: dict[tuple[str, str, int], PackageReferenceEvidence] = {}
    for tier in VALID_TIERS:
        paths = tier_paths(tier)
        for row in read_jsonl(paths["pmid_resolution_cache"], ReferenceResolution):
            # file order == chronological; last line wins
            latest[(tier, row.pmcid, row.study_id, row.kind, row.reference_index)] = row
        evidence_list = [
            Task2Evidence.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted(paths["task2_evidence"].glob("*.json"))
        ]
        # PMCIDs are unique across tiers, so one merged lookup is safe.
        lookup.update(_build_reference_lookup(evidence_list))
    return latest, lookup


def population_keys(latest: dict[SampleKey, ReferenceResolution]) -> list[SampleKey]:
    """Every reference whose LATEST cache row is unresolved/no_match_found.
    Sorted so the list order (which random.sample depends on) is stable."""
    return sorted(
        key
        for key, row in latest.items()
        if row.status == "unresolved" and row.unresolved_reason == "no_match_found"
    )


def resolve_sample_key(
    key: SampleKey,
    latest: dict[SampleKey, ReferenceResolution],
    lookup: dict[tuple[str, str, int], PackageReferenceEvidence],
) -> tuple[str, ReferenceResolution, PackageReferenceEvidence]:
    tier, pmcid, study_id, _kind, reference_index = key
    row = latest.get(key)
    if row is None:
        raise RuntimeError(
            f"sampled reference {key} no longer has a pmid_resolution_cache "
            f"row -- was the cache rebuilt? Redraw with a fresh --out-dir."
        )
    reference = lookup.get((pmcid, study_id, reference_index))
    if reference is None:
        # Measured 0 join misses on real data; fail loudly, never skip.
        raise RuntimeError(
            f"no task2_evidence reference for cache row "
            f"{tier}/{pmcid}/{study_id}/#{reference_index}"
        )
    return tier, row, reference


def draw_sample(population: list, seed: int, n: int) -> list:
    if n >= len(population):
        return list(population)
    return random.Random(seed).sample(population, n)


# ---------------------------------------------------------------------------
# Probe construction (deliberately naive -- independent of pipeline
# normalization; only light cleaning so the query string itself is valid)
# ---------------------------------------------------------------------------
def _clean_for_query(text: str) -> str:
    # Quotes would end the phrase early; brackets would read as field tags.
    return re.sub(r"\s+", " ", re.sub(r'["\[\]]', " ", text)).strip().rstrip(".").strip()


def _first_author_surname(authors: list[str]) -> str:
    if not authors:
        return ""
    first = authors[0].strip()
    if "," in first:
        surname = first.split(",", 1)[0]
    else:
        surname = first.split(" ", 1)[0]
    surname = surname.strip()
    if not surname or any(ch.isdigit() for ch in surname):
        return ""
    return surname


def _probe_first_page(pages: str) -> str:
    return re.split(r"[-‐‑‒–—―]", pages, 1)[0].strip()


def _title_words(title: str) -> list[str]:
    tokens = [t for t in re.split(r"[^a-z0-9]+", title.lower()) if len(t) >= 3]
    seen: list[str] = []
    for tok in tokens:
        if tok not in _STOPWORDS and tok not in seen:
            seen.append(tok)
    # Longer tokens as a cheap rarity proxy; stable sort keeps title order
    # among equals so the query is deterministic.
    return sorted(seen, key=len, reverse=True)[:6]


def build_probes(ref: PackageReferenceEvidence) -> list[tuple[str, str]]:
    probes: list[tuple[str, str]] = []
    title = _clean_for_query(ref.title or "")
    journal = _clean_for_query(ref.source or "")
    surname = _clean_for_query(_first_author_surname(ref.authors))
    volume = _clean_for_query(ref.volume or "")
    first_page = _clean_for_query(_probe_first_page(ref.pages or ""))
    year = ref.pub_year

    if len(title) >= 15:
        probes.append(("title_phrase", f'"{title}"[Title]'))
    if surname and journal and year:
        probes.append(
            ("author_journal_year", f'{surname}[au] AND "{journal}"[ta] AND {year}[pdat]')
        )
    if journal and volume and first_page:
        probes.append(
            ("journal_vol_page", f'"{journal}"[ta] AND "{volume}"[vi] AND "{first_page}"[pg]')
        )
    words = _title_words(title)
    if surname and len(words) >= 3:
        word_clause = " AND ".join(f"{w}[Title]" for w in words)
        probes.append(("title_words_author", f"{word_clause} AND {surname}[au]"))
    return probes


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def title_ratio(ref_title: str, record_title: str) -> Optional[float]:
    a = citation_match_key(ref_title) if ref_title else ""
    b = citation_match_key(record_title) if record_title else ""
    if not a or not b:
        return None
    # autojunk=False: the default silently changes the ratio on titles >200
    # chars (same reason text_utils.titles_near_match passes it).
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def make_hit(
    pmid: str,
    ratio: Optional[float],
    probe_names: list[str],
    record: ArticleRecord,
    row: ReferenceResolution,
) -> AuditHit:
    seen = [c for c in row.candidates if c.candidate_pmid == pmid]
    return AuditHit(
        pmid=pmid,
        ratio=ratio,
        probes=probe_names,
        title=record.title,
        journal=record.journal,
        pub_year=record.pub_year,
        first_author=(record.authors[0] if record.authors else ""),
        volume=record.volume,
        first_page=record.first_page,
        pipeline_methods=[c.method for c in seen],
        pipeline_reject_reasons=[c.reject_reason for c in seen if c.reject_reason],
    )


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# ---------------------------------------------------------------------------
# Main audit loop
# ---------------------------------------------------------------------------
def run_audit(args: argparse.Namespace) -> None:
    settings = Settings()
    errors = settings.validate_required()
    if errors:
        for err in errors:
            print(err)
        sys.exit(2)
    email = settings.pubmed_email
    api_key = settings.pubmed_api_key
    search_delay = max(settings.api_delay, CITATION_MATCHER_MIN_DELAY)
    efetch_delay = settings.effective_api_delay

    out_dir = Path(args.out_dir)
    results_path = out_dir / "results.jsonl"
    records_path = out_dir / "records.jsonl"
    manifest_path = out_dir / "sample_manifest.json"

    latest, lookup = load_latest()
    pop_keys = population_keys(latest)

    if manifest_path.exists():
        manifest = SampleManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        if (manifest.seed, manifest.n) != (args.seed, args.n):
            print(
                f"{manifest_path} was drawn with seed={manifest.seed} n={manifest.n}, "
                f"but this run asked for seed={args.seed} n={args.n}; rerun with the "
                f"manifest's parameters or redraw with a fresh --out-dir"
            )
            sys.exit(2)
        sample_keys: list[SampleKey] = list(manifest.keys)
        pop_key_set = set(pop_keys)
        drifted = sum(1 for k in sample_keys if k not in pop_key_set)
        if drifted:
            print(
                f"note: {drifted} sampled reference(s) are no longer no_match_found "
                f"in the live cache; the sample stays frozen at its draw "
                f"(see {manifest_path.name})",
                flush=True,
            )
    else:
        sample_keys = draw_sample(pop_keys, args.seed, args.n)

    print(
        f"population={len(pop_keys)} "
        f"({', '.join(f'{t}={sum(1 for k in pop_keys if k[0] == t)}' for t in VALID_TIERS)}) "
        f"sample={len(sample_keys)} seed={args.seed}",
        flush=True,
    )

    if args.dry_run:
        for tier, pmcid, study_id, kind, reference_index in sample_keys:
            print(f"{tier}\t{pmcid}\t{study_id}\t{kind}\t{reference_index}")
        return

    sample = [resolve_sample_key(k, latest, lookup) for k in sample_keys]
    if args.limit is not None:
        sample = sample[: args.limit]

    # Warm record cache: the pipeline's per-tier EFetch caches (READ ONLY)
    # plus this audit's own fetches. Audit rows load last so they win.
    record_cache: dict[str, ArticleRecord] = {}
    for tier in VALID_TIERS:
        for rec in read_jsonl(tier_paths(tier)["efetch_record_cache"], ArticleRecord):
            record_cache[rec.pmid] = rec
    for rec in read_jsonl(records_path, ArticleRecord):
        record_cache[rec.pmid] = rec

    done = {r.key() for r in read_jsonl(results_path, AuditResult)}
    stray = done - set(sample_keys)
    if stray:
        print(
            f"{results_path} contains {len(stray)} row(s) outside this sample "
            f"(e.g. {sorted(stray)[0]}) -- it predates the sample manifest or "
            f"mixes draws. Move it aside (or redraw with a fresh --out-dir) "
            f"before resuming: the report must never pool rows from different "
            f"draws into one rate/CI."
        )
        sys.exit(2)
    if not manifest_path.exists():
        # Freeze the draw BEFORE any network work so a first-run crash still
        # leaves the sample pinned for the resume.
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = SampleManifest(
            seed=args.seed,
            n=args.n,
            population_size=len(pop_keys),
            keys=sample_keys,
        )
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    if done:
        print(f"resume: {len(done)} references already processed", flush=True)

    session = requests.Session()
    processed = 0
    for idx, (tier, row, ref) in enumerate(sample, 1):
        key = (tier, row.pmcid, row.study_id, row.kind, row.reference_index)
        if key in done:
            continue

        executed: list[AuditProbe] = []
        candidate_probes: dict[str, list[str]] = {}
        for name, query in build_probes(ref):
            time.sleep(search_delay)
            count, ids = esearch_bounded(
                query,
                email=email,
                api_key=api_key,
                api_delay=search_delay,
                session=session,
                max_ids=MAX_HITS_PER_PROBE,
            )
            executed.append(
                AuditProbe(name=name, query=query, count=count, ids=ids, overflow=count > MAX_HITS_PER_PROBE)
            )
            for pmid in ids:
                candidate_probes.setdefault(pmid, []).append(name)

        missing = [p for p in candidate_probes if p not in record_cache]
        # Two rounds: parse_pubmed_xml returns [] on a malformed body, which
        # would otherwise turn one transient blip into "record missing".
        for attempt in range(2):
            if not missing:
                break
            if attempt:
                time.sleep(EFETCH_RETRY_BACKOFF_SECONDS)
            for rec in efetch_by_pmids(
                missing, email=email, api_key=api_key, api_delay=efetch_delay, session=session
            ):
                record_cache[rec.pmid] = rec
                append_jsonl(records_path, rec)
            missing = [p for p in missing if p not in record_cache]
        if missing:
            # Ground rule: a transient NCBI failure must RAISE, never be
            # persisted -- writing this reference as a done row would score
            # the unfetched candidates as "no hit" forever, because resume
            # skips done keys and never revisits them.
            raise RuntimeError(
                f"EFetch returned no parseable record for candidate PMID(s) "
                f"{missing} of {tier}/{row.pmcid}/{row.study_id}"
                f"#{row.reference_index} after retry; aborting so a rerun "
                f"retries this reference"
            )

        jvp_count = next((p.count for p in executed if p.name == "journal_vol_page"), None)
        hits: list[AuditHit] = []
        aux: list[AuditHit] = []
        for pmid, probe_names in candidate_probes.items():
            record = record_cache[pmid]  # guaranteed: missing raised above
            ratio = title_ratio(ref.title, record.title)
            hit = make_hit(pmid, ratio, probe_names, record, row)
            if ratio is not None and ratio >= HIT_RATIO_THRESHOLD:
                hits.append(hit)
            elif (
                "journal_vol_page" in probe_names
                and jvp_count is not None
                and jvp_count <= AUX_BIBLIO_MAX_COUNT
            ):
                aux.append(hit)
        hits.sort(key=lambda h: h.ratio or 0.0, reverse=True)
        aux.sort(key=lambda h: h.ratio or 0.0, reverse=True)

        result = AuditResult(
            tier=tier,
            pmcid=row.pmcid,
            study_id=row.study_id,
            kind=row.kind,
            reference_index=row.reference_index,
            reference_type=ref.reference_type,
            ref_title=ref.title,
            ref_authors=ref.authors[:3],
            ref_source=ref.source,
            ref_pub_year=ref.pub_year,
            ref_volume=ref.volume,
            ref_issue=ref.issue,
            ref_pages=ref.pages,
            ref_doi=ref.doi,
            probes=executed,
            candidate_count=len(candidate_probes),
            hits=hits,
            aux_biblio=aux,
            best_ratio=(hits[0].ratio if hits else None),
        )
        append_jsonl(results_path, result)
        done.add(key)
        processed += 1
        # Print AFTER the write (a cp932 print crash must not lose the row).
        print(
            f"[{idx}/{len(sample)}] {tier} {row.pmcid} {row.study_id} #{row.reference_index}"
            f" probes={len(executed)} candidates={len(candidate_probes)} hits={len(hits)}",
            flush=True,
        )

    print(f"done: {processed} newly processed, {len(done)} total in {results_path}", flush=True)


# ---------------------------------------------------------------------------
# Classification sheet
# ---------------------------------------------------------------------------
def _fmt_ref(r: AuditResult) -> str:
    authors = "; ".join(r.ref_authors) or "(no authors)"
    bits = [r.ref_source or "(no journal)", str(r.ref_pub_year or "?")]
    if r.ref_volume:
        bits.append(f"vol {r.ref_volume}")
    if r.ref_pages:
        bits.append(f"pp {r.ref_pages}")
    return f"{authors}. *{r.ref_title or '(no title)'}*. {' | '.join(bits)}"


def _fmt_hit(h: AuditHit) -> str:
    ratio = f"{h.ratio:.3f}" if h.ratio is not None else "n/a"
    bits = [h.journal or "(no journal)", str(h.pub_year or "?")]
    if h.volume:
        bits.append(f"vol {h.volume}")
    if h.first_page:
        bits.append(f"p {h.first_page}")
    pipeline = "never a pipeline candidate"
    if h.pipeline_methods:
        pipeline = f"pipeline saw it via {','.join(sorted(set(h.pipeline_methods)))}"
        if h.pipeline_reject_reasons:
            pipeline += f"; rejected: {'; '.join(sorted(set(h.pipeline_reject_reasons)))}"
    return (
        f"ratio {ratio} | [PMID {h.pmid}](https://pubmed.ncbi.nlm.nih.gov/{h.pmid}/) "
        f"{h.first_author}. *{h.title}*. {' | '.join(bits)} | probes: {','.join(h.probes)} | {pipeline}"
    )


def write_report(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    results = read_jsonl(out_dir / "results.jsonl", AuditResult)
    n = len(results)
    with_hits = [r for r in results if r.hits]
    aux_only = [r for r in results if not r.hits and r.aux_biblio]
    lo, hi = wilson_ci(len(with_hits), n)

    lines = [
        "# Task 2 recall audit -- hits for manual classification",
        "",
        f"Seed {args.seed}, sample {n} of the current `no_match_found` population.",
        f"Machine hits (title ratio >= {HIT_RATIO_THRESHOLD}): "
        f"**{len(with_hits)}/{n}** ({len(with_hits) / n:.1%} , 95% CI {lo:.1%}-{hi:.1%})."
        if n
        else "No results yet.",
        f"References with only sub-threshold journal+vol+page candidates: {len(aux_only)}.",
        "",
        "Classify each reference below: `same_paper` / `other_version` / `different_paper`.",
        "",
        "## Machine hits",
        "",
    ]
    with_hits.sort(key=lambda r: r.best_ratio or 0.0, reverse=True)
    for i, r in enumerate(with_hits, 1):
        lines.append(f"### {i}. {r.tier} {r.pmcid} / {r.study_id} / {r.kind} #{r.reference_index}")
        lines.append("")
        lines.append(f"- ref ({r.reference_type or 'no type'}): {_fmt_ref(r)}")
        for h in r.hits[:3]:
            lines.append(f"- hit: {_fmt_hit(h)}")
        lines.append("- **classification:** ")
        lines.append("")

    if aux_only:
        lines += ["## Sub-threshold journal+vol+page candidates (optional look)", ""]
        for r in aux_only:
            lines.append(f"### aux: {r.tier} {r.pmcid} / {r.study_id} / {r.kind} #{r.reference_index}")
            lines.append("")
            lines.append(f"- ref ({r.reference_type or 'no type'}): {_fmt_ref(r)}")
            for h in r.aux_biblio[:3]:
                lines.append(f"- candidate: {_fmt_hit(h)}")
            lines.append("- **classification:** ")
            lines.append("")

    report_path = out_dir / "hits_for_classification.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {report_path} ({len(with_hits)} machine-hit refs, {len(aux_only)} aux refs)")


def main() -> None:
    try:  # never let a cp932 console kill the loop (see memory: long loops)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--n", type=int, default=261)
    parser.add_argument("--limit", type=int, default=None, help="process only the first K sampled refs")
    parser.add_argument("--dry-run", action="store_true", help="print the sample keys and exit (no network)")
    parser.add_argument("--report", action="store_true", help="only rebuild the classification sheet")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = str(data_root() / "data" / "audit" / f"issue17_seed{args.seed}")
    if args.report:
        write_report(args)
    else:
        run_audit(args)


if __name__ == "__main__":
    main()
