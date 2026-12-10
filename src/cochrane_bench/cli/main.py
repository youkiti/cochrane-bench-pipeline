"""Typer CLI. Each command maps to a pipeline phase; all accept ``--tier``.

    cochrane-bench enumerate  --tier all    # Phase A
    cochrane-bench fetch      --tier all    # Phase B+C
    cochrane-bench build-gold --tier all    # Phase D
    cochrane-bench score TASK --tier cc-by  # Phase E
    cochrane-bench report     --tier all    # parse-quality summary
    cochrane-bench emit-baseline-prompts --system SYS --task TASK    # baseline harness
    cochrane-bench ingest-baseline-responses --system SYS --task TASK
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from cochrane_bench.config.settings import Settings
from cochrane_bench.tasks.screening_fulltext import MIN_RECORDS_PER_REVIEW

# Cochrane content (and this CLI's own em-dashes) contain non-ASCII; a legacy
# Windows console defaults to a locale codepage (e.g. cp932) that cannot encode
# them and Rich crashes mid-render. Force UTF-8 so output is portable.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

app = typer.Typer(add_completion=False, help="Cochrane-bench pipeline CLI.")
console = Console()


def _setup_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


def _require_settings(need_network: bool = True) -> Settings:
    settings = Settings()
    _setup_logging(settings)
    if need_network:
        errors = settings.validate_required()
        if errors:
            for err in errors:
                console.print(f"[red]config error:[/red] {err}")
            raise typer.Exit(code=1)
    return settings


@app.command()
def enumerate(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    resume: bool = typer.Option(True, help="skip PMCIDs already in a manifest"),
) -> None:
    """Phase A: enumerate CDSR candidates and route them into tier manifests."""
    from cochrane_bench.corpus.enumerate_corpus import enumerate_corpus

    settings = _require_settings()
    counts = enumerate_corpus(settings, tier=tier, resume=resume)
    for t, n in counts.items():
        console.print(f"[green]{t}[/green]: {n} new records")


@app.command()
def fetch(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    resume: bool = typer.Option(True, help="skip already-fetched/parsed reviews"),
    fetch_supplementary: bool = typer.Option(
        False,
        "--fetch-supplementary/--no-fetch-supplementary",
        help="also pull OA-package Supplementary Material HTML from PMC S3 "
        "(recovers 2024+ living-review tables/search strategies)",
    ),
) -> None:
    """Phase B+C: download each review's XML and parse it."""
    from cochrane_bench.corpus.build_corpus import build_corpus

    settings = _require_settings()
    stats = build_corpus(
        settings, tier=tier, resume=resume, fetch_supplementary=fetch_supplementary
    )
    for t, s in stats.items():
        console.print(f"[green]{t}[/green]: {s}")


@app.command()
def reparse(
    pmcid: str = typer.Option(..., "--pmcid", help="e.g. PMC11165671"),
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier, not 'all')"),
    fetch_supplementary: bool = typer.Option(
        False,
        "--fetch-supplementary/--no-fetch-supplementary",
        help="also (re-)pull Supplementary Material HTML before parsing",
    ),
) -> None:
    """Re-parse one already-fetched review from cached raw XML (bypasses
    --resume). Use after fixing the parser to verify/regenerate a single
    review without re-running the whole tier. Follow with `build-gold` to
    refresh that tier's gold JSONL."""
    from cochrane_bench.corpus.build_corpus import reparse_one

    settings = _require_settings(need_network=fetch_supplementary)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)
    try:
        review = reparse_one(
            tier,
            pmcid,
            fetch_supplementary=fetch_supplementary,
            api_delay=settings.effective_api_delay,
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]reparsed[/green] {pmcid} ({tier}): article_type={review.article_type!r}")
    if review.parse_warnings:
        for w in review.parse_warnings:
            console.print(f"  [yellow]warning:[/yellow] {w}")


@app.command("reparse-all")
def reparse_all_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    fetch_supplementary: bool = typer.Option(
        False,
        "--fetch-supplementary/--no-fetch-supplementary",
        help="also (re-)pull Supplementary Material HTML before parsing",
    ),
) -> None:
    """Re-parse every manifest entry (one or both tiers) from cached raw XML.
    Use after fixing the parser to regenerate the whole corpus without
    re-running `fetch`. Follow with `build-gold` to refresh gold from the
    update."""
    from cochrane_bench.corpus.build_corpus import reparse_all as _reparse_all

    _require_settings(need_network=fetch_supplementary)
    counts = _reparse_all(tier=tier, fetch_supplementary=fetch_supplementary)
    for t, c in counts.items():
        console.print(f"[green]{t}[/green]: {c}")


@app.command("fetch-data-packages")
def fetch_data_packages_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    resume: bool = typer.Option(
        True,
        help="skip reviews whose data-package presence/absence is already cached",
    ),
) -> None:
    """Fetch each review's RevMan "data package" zip from PMC S3 (Task 2
    evidence for the ~33 2024-2026-era reviews with no PMID-bearing ref-list
    in their JATS XML). Its own command, independent of `fetch`/`reparse-all`
    -- those short-circuit before this could ever run for an already-parsed
    review (see pmc_cloud_client.fetch_data_package). Offline join happens
    separately via `build-task2-evidence`."""
    import requests

    from cochrane_bench.corpus.manifest import read_manifest
    from cochrane_bench.data_io.pmc_cloud_client import (
        find_cached_data_package_zip,
        fetch_data_package,
    )
    from cochrane_bench.paths import resolve_tiers, tier_paths

    settings = _require_settings()
    table = Table(title="fetch-data-packages")
    table.add_column("tier")
    table.add_column("fetched", justify="right")
    table.add_column("already-cached", justify="right")
    table.add_column("confirmed-absent", justify="right")
    table.add_column("failed", justify="right")

    for t in resolve_tiers(tier):
        paths = tier_paths(t)
        entries = read_manifest(paths["manifest"])
        session = requests.Session()
        fetched = cached = absent = failed = 0
        for entry in entries:
            dest_dir = paths["pmc_supplementary"] / entry.pmcid
            had_zip_before = find_cached_data_package_zip(dest_dir) is not None
            try:
                result = fetch_data_package(
                    entry.pmcid,
                    dest_dir,
                    session=session,
                    api_delay=settings.effective_api_delay,
                    resume=resume,
                )
            except Exception as exc:  # never let one review kill the run
                failed += 1
                logging.getLogger(__name__).warning(
                    "data-package fetch failed for %s: %s", entry.pmcid, exc
                )
                continue
            if result is None:
                absent += 1  # confirmed absent (just learned, or already known)
            elif had_zip_before:
                cached += 1
            else:
                fetched += 1
        table.add_row(t, str(fetched), str(cached), str(absent), str(failed))
    console.print(table)


@app.command("build-task2-evidence")
def build_task2_evidence_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Offline: parse each review's already-fetched data-package zip and join
    it to the review's Characteristics-of-studies rows -> Task2Evidence at
    data/interim/{tier}/task2_evidence/{pmcid}.json. Run `fetch-data-packages`
    first. Never touches a review that already has native ref-list-derived
    included/excluded data (see `is_characteristics_derived_only`). For a
    review with NO cached data package (confirmed absent via the
    `.no_data_package` sentinel, not merely unchecked) and listed in
    `corpus/policy.py`'s `JATS_REFERENCE_EVIDENCE_REVIEWS`, also builds
    evidence from the review's own JATS reference list (see
    `data_io/jats_reference_evidence.py`), never overwriting an existing
    evidence file. Allowlisted supplementary references may replace only an
    empty data-package evidence file, using both Characteristics HTML files."""
    from cochrane_bench.corpus.policy import SUPPLEMENTARY_REFERENCE_EVIDENCE_REVIEWS
    from cochrane_bench.data_io.supplementary_reference_evidence import build_supplementary_reference_evidence
    from cochrane_bench.corpus.manifest import read_manifest
    from cochrane_bench.data_io.cochrane_data_package import (
        build_task2_evidence,
        is_characteristics_derived_only,
    )
    from cochrane_bench.data_io.jats_reference_evidence import (
        build_jats_reference_evidence,
        is_jats_reference_evidence_eligible,
    )
    from cochrane_bench.data_io.pmc_cloud_client import (
        NO_DATA_PACKAGE_SENTINEL,
        find_cached_data_package_zip,
    )
    from cochrane_bench.paths import resolve_tiers, tier_paths
    from cochrane_bench.schemas import ReviewDocument, Task2Evidence
    from cochrane_bench.tasks.search_screen import match_excluded_reasons

    _require_settings(need_network=False)
    table = Table(title="build-task2-evidence")
    table.add_column("tier")
    table.add_column("has package", justify="right")
    table.add_column("evidence built", justify="right")
    table.add_column("skipped (scope guard)", justify="right")
    table.add_column("unmatched (package)", justify="right")
    table.add_column("unmatched (characteristics)", justify="right")
    table.add_column("jats eligible", justify="right")
    table.add_column("jats evidence built", justify="right")
    table.add_column("supp evidence built", justify="right")

    for t in resolve_tiers(tier):
        paths = tier_paths(t)
        entries = read_manifest(paths["manifest"])
        out_dir = paths["task2_evidence"]
        has_package = built = skipped = unmatched_pkg = unmatched_char = 0
        jats_eligible = jats_built = supp_built = 0

        for entry in entries:
            evidence_path = out_dir / f"{entry.pmcid}.json"
            if entry.pmcid in SUPPLEMENTARY_REFERENCE_EVIDENCE_REVIEWS:
                existing = None
                if evidence_path.exists():
                    existing = Task2Evidence.model_validate_json(evidence_path.read_text(encoding="utf-8"))
                    if existing.source != "data_package" or existing.studies:
                        continue
                supp_dir = paths["pmc_supplementary"] / entry.pmcid
                included_files = sorted(supp_dir.glob("*-characteristicsOfIncludedStudies.html"))
                excluded_files = sorted(supp_dir.glob("*-characteristicsOfExcludedStudies.html"))
                parsed_path = paths["parsed"] / f"{entry.pmcid}.json"
                if len(included_files) == len(excluded_files) == 1 and parsed_path.exists():
                    review = ReviewDocument.model_validate_json(parsed_path.read_text(encoding="utf-8"))
                    evidence = build_supplementary_reference_evidence(
                        entry.pmcid, entry.tier, included_files[0].read_bytes(),
                        excluded_files[0].read_bytes(), review,
                    )
                    out_dir.mkdir(parents=True, exist_ok=True)
                    evidence_path.write_text(evidence.model_dump_json(indent=2), encoding="utf-8")
                    if existing is not None:
                        logging.getLogger(__name__).info("%s: replaced empty data_package evidence with supplementary references", entry.pmcid)
                    supp_built += 1
                    continue

            zip_path = find_cached_data_package_zip(paths["pmc_supplementary"] / entry.pmcid)

            if zip_path is not None:
                has_package += 1

                parsed_path = paths["parsed"] / f"{entry.pmcid}.json"
                if not parsed_path.exists():
                    continue  # nothing parsed yet to join against
                review = ReviewDocument.model_validate_json(
                    parsed_path.read_text(encoding="utf-8")
                )

                if not is_characteristics_derived_only(review):
                    skipped += 1
                    continue

                evidence = build_task2_evidence(
                    entry.pmcid,
                    entry.tier,
                    zip_path.read_bytes(),
                    review.characteristics_included,
                    review.characteristics_excluded,
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                evidence_path.write_text(evidence.model_dump_json(indent=2), encoding="utf-8")
                built += 1
                unmatched_pkg += len(evidence.unmatched_package_study_names)
                unmatched_char += len(evidence.unmatched_characteristics_study_ids)
                continue

            # No cached data-package zip. Only attempt the JATS-reference
            # fallback when fetch-data-packages has actually censused this
            # review (the .no_data_package sentinel is present) -- an entry
            # with neither a zip nor a sentinel is merely "unchecked", not
            # "confirmed no package", and must be skipped rather than
            # treated as eligible.
            sentinel_path = paths["pmc_supplementary"] / entry.pmcid / NO_DATA_PACKAGE_SENTINEL
            if not sentinel_path.exists():
                continue

            parsed_path = paths["parsed"] / f"{entry.pmcid}.json"
            if not parsed_path.exists():
                continue
            review = ReviewDocument.model_validate_json(parsed_path.read_text(encoding="utf-8"))

            if not is_jats_reference_evidence_eligible(review):
                continue
            jats_eligible += 1

            if evidence_path.exists():
                continue  # never overwrite an existing evidence file

            xml_path = paths["raw"] / f"{entry.pmcid}.xml"
            if not xml_path.exists():
                continue  # nothing fetched yet to build evidence from

            excluded_reasons = match_excluded_reasons(
                review.excluded_studies, review.characteristics_excluded
            )
            jats_evidence = build_jats_reference_evidence(
                entry.pmcid,
                entry.tier,
                xml_path.read_bytes(),
                review,
                excluded_reasons,
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            evidence_path.write_text(jats_evidence.model_dump_json(indent=2), encoding="utf-8")
            jats_built += 1

        table.add_row(
            t,
            str(has_package),
            str(built),
            str(skipped),
            str(unmatched_pkg),
            str(unmatched_char),
            str(jats_eligible),
            str(jats_built),
            str(supp_built),
        )
    console.print(table)


@app.command(name="build-gold")
def build_gold(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Phase D: generate task1/2/3 gold from parsed reviews (no network)."""
    from cochrane_bench.tasks.build_gold import build_gold as _build

    _require_settings(need_network=False)
    counts = _build(tier=tier)
    for t, c in counts.items():
        console.print(f"[green]{t}[/green]: {c}")


def _numeric_table(title: str, tier: str, counts) -> None:
    table = Table(title=f"{title} — {tier}")
    table.add_column("metric")
    table.add_column("count", justify="right")
    values = counts if isinstance(counts, dict) else counts.model_dump()
    for name, value in values.items():
        if isinstance(value, dict):
            for key, count in value.items():
                table.add_row(f"{name}: {key}", str(count))
        elif isinstance(value, list):
            table.add_row(name, f"{len(value)}: {', '.join(value)}" if value else "0")
        else:
            table.add_row(name, str(value))
    console.print(table)


@app.command("build-numeric-gold")
def build_numeric_gold(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Build numeric extraction gold and counts from cached packages (offline)."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.numeric_gold import build_numeric_gold_for_tier

    _require_settings(need_network=False)
    for t in resolve_tiers(tier):
        _numeric_table("build-numeric-gold", t, build_numeric_gold_for_tier(t))


@app.command("build-rob-gold")
def build_rob_gold(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Build risk-of-bias gold from cached packages (offline)."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.rob_gold import build_rob_gold_for_tier

    _require_settings(need_network=False)
    for t in resolve_tiers(tier):
        _numeric_table("build-rob-gold", t, build_rob_gold_for_tier(t))


@app.command("build-rob-tasks")
def build_rob_tasks(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Build per-study risk-of-bias task files (offline)."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.rob_tasks import build_rob_tasks as _build

    _require_settings(need_network=False)
    for t in resolve_tiers(tier):
        _numeric_table("build-rob-tasks", t, _build(t))


@app.command("link-numeric-reports")
def link_numeric_reports(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    refresh: bool = typer.Option(False, help="Refresh S3 metadata for cached reports"),
) -> None:
    """Resume PMID/PMC OA lookups and rebuild study links and counts."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.numeric_report_links import link_numeric_reports as _link

    settings = _require_settings()
    failed = False
    for t in resolve_tiers(tier):
        counts = _link(t, settings, refresh=refresh)
        _numeric_table("link-numeric-reports", t, counts)
        failed = failed or counts.failed > 0
    if failed:
        raise typer.Exit(code=1)


@app.command("fetch-numeric-fulltexts")
def fetch_numeric_fulltexts(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    figures: bool = typer.Option(True, "--figures/--no-figures"),
) -> None:
    """Resume MD5-verified included-study XML/PDF and figure downloads from PMC S3."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.numeric_fulltexts import fetch_numeric_fulltexts as _fetch
    from cochrane_bench.tasks.numeric_fulltexts import fetch_report_figures

    settings = _require_settings()
    failed = False
    for t in resolve_tiers(tier):
        counts = _fetch(t, settings)
        _numeric_table("fetch-numeric-fulltexts", t, counts)
        failed = failed or counts.failed > 0
        if figures:
            figure_counts = fetch_report_figures(t, settings)
            _numeric_table("fetch-numeric-figures", t, figure_counts)
            failed = failed or figure_counts.failed > 0
    if failed:
        raise typer.Exit(code=1)


@app.command("build-numeric-tasks")
def build_numeric_tasks(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Write per-study downstream extraction inputs (offline, OA studies only)."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.numeric_tasks import build_numeric_tasks as _build

    _require_settings(need_network=False)
    for t in resolve_tiers(tier):
        _numeric_table("build-numeric-tasks", t, _build(t))


@app.command()
def report(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Write a parse-quality summary under reports/{tier}/."""
    from cochrane_bench.eval.quality import write_quality_reports

    _require_settings(need_network=False)
    reports = write_quality_reports(tier=tier)
    for t, rep in reports.items():
        cov = rep["coverage"]
        table = Table(title=f"parse quality — {t}")
        table.add_column("metric")
        table.add_column("value", justify="right")
        for k, v in cov.items():
            table.add_row(k, str(v))
        console.print(table)


@app.command()
def score(
    task: str = typer.Argument(..., help="task1 | task2 | task3"),
    pred: Path = typer.Option(..., "--pred", help="predictions JSONL"),
    gold: Path = typer.Option(..., "--gold", help="gold JSONL"),
    out: Optional[Path] = typer.Option(None, "--out", help="write scores JSON here"),
) -> None:
    """Phase E: score predictions against gold for one task."""
    from cochrane_bench.eval.scoring import score_file

    _require_settings(need_network=False)
    result = score_file(task, pred, gold)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    console.print_json(text)


@app.command("enrich-screening")
def enrich_screening_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Task 2 enrichment: fetch PubMed title/abstract for each included/excluded
    PMID -> data/processed/{tier}/gold/task2_screening.jsonl (network)."""
    from cochrane_bench.tasks.screening import enrich_screening

    settings = _require_settings()  # needs network for EFetch
    out = enrich_screening(settings, tier=tier)
    for t, counts in out.items():
        console.print(f"[green]{t}[/green]: {counts}")


@app.command("fetch-nlm-journals")
def fetch_nlm_journals_cmd(
    force: bool = typer.Option(
        False, "--force", help="re-download even if a cached copy already exists"
    ),
) -> None:
    """Download/refresh NLM's journal title/abbreviation catalogue
    (J_Entrez.txt) into data/raw/nlm_journals/. Tier-independent -- run once
    (or with --force to refresh) BEFORE `resolve-task2-pmids`: that command's
    ECitMatch retry for a NOT_FOUND;INVALID_JOURNAL rejection (issue #21)
    looks up the reference's journal here, and silently skips the retry
    (today's pre-issue-#21 behaviour) when no catalogue is cached."""
    import requests

    from cochrane_bench.data_io.nlm_journals import (
        build_journal_index,
        fetch_nlm_journal_catalogue,
        parse_catalogue_text,
    )
    from cochrane_bench.paths import nlm_journal_catalogue_path

    _require_settings(need_network=True)
    dest_path = nlm_journal_catalogue_path()
    already_cached = dest_path.exists()

    fetch_nlm_journal_catalogue(dest_path, session=requests.Session(), force=force)

    entries = parse_catalogue_text(dest_path.read_text(encoding="utf-8"))
    index, ambiguous_key_count = build_journal_index(entries)
    action = "re-fetched" if force or not already_cached else "already cached"
    console.print(
        f"[green]{action}[/green] {dest_path} -- {len(entries)} journal records, "
        f"{len(index)} unique lookup keys ({ambiguous_key_count} ambiguous keys dropped)"
    )


@app.command("resolve-task2-pmids")
def resolve_task2_pmids_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        help=(
            "cap the number of NEW (non-cache-hit) resolutions attempted, per tier -- "
            "does NOT bound the EFetch record-cache prewarm, which always runs first "
            "and fetches every not-yet-cached candidate PMID from the resolution cache"
        ),
    ),
    refresh_unresolved: bool = typer.Option(
        False,
        "--refresh-unresolved",
        help="re-query only previously-unresolved cache entries instead of skipping them",
    ),
) -> None:
    """Task 2 evidence -> verified PMIDs: resolve each PackageReferenceEvidence
    recovered by `build-task2-evidence` against real NCBI records (embedded id
    -> DOI search -> Citation Matcher -> bibliographic search (journal +
    volume + first page only) -> title+year search -> relaxed
    AND-of-title-words search -> journal+page search (volume-free, for a
    corrupted-volume reference) -> author+journal search (last resort), each
    EFetch-verified, never guessed). Writes/updates
    data/interim/{tier}/pmid_resolution_cache.jsonl. Run `build-task2-evidence`
    first. Network (NCBI E-utilities)."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.resolve_task2_pmids import _METHOD_ORDER, resolve_task2_pmids

    settings = _require_settings()  # needs network for ESearch/EFetch/ECitMatch
    out = resolve_task2_pmids(settings, tier=tier, limit=limit, refresh_unresolved=refresh_unresolved)

    table = Table(title="resolve-task2-pmids")
    table.add_column("tier")
    table.add_column("references", justify="right")
    # Columns generated from _METHOD_ORDER (2026-08-27 review fix, issue #17
    # P2), in that tuple's order (== the actual attempt order), rather than
    # hardcoded one-per-method: a hardcoded list silently drops a newly
    # appended method from this table (it still resolves references, and the
    # underlying stats dict still counts it -- it just never gets a column
    # here), which is exactly how `author_journal_search` went missing
    # despite resolving real references. Deriving from _METHOD_ORDER makes
    # the next appended method appear automatically.
    for method in _METHOD_ORDER:
        table.add_column(f"resolved ({method})", justify="right")
    table.add_column("unresolved", justify="right")
    table.add_column("ambiguous", justify="right")
    table.add_column("cache hits", justify="right")
    table.add_column("new resolutions", justify="right")
    for t in resolve_tiers(tier):
        stats = out[t]
        table.add_row(
            t,
            str(stats["references"]),
            *(str(stats[f"resolved_{method}"]) for method in _METHOD_ORDER),
            str(stats["unresolved"]),
            str(stats["ambiguous"]),
            str(stats["cache_hits"]),
            str(stats["new_resolutions"]),
        )
    console.print(table)


@app.command("reverify-task2-pmids")
def reverify_task2_pmids_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    offline: bool = typer.Option(
        False,
        "--offline",
        help=(
            "skip the EFetch record-cache top-up and re-verify using only what is "
            "already cached -- zero network calls"
        ),
    ),
) -> None:
    """Re-decide every row in a tier's pmid_resolution_cache.jsonl against the
    CURRENT verify_candidate rules, without asking NCBI anything new (unlike
    `resolve-task2-pmids --refresh-unresolved`, which re-queries ECitMatch/
    ESearch for every stale row -- ~25-30 minutes for the real corpus). Tops
    up efetch_record_cache.jsonl for any candidate PMID not yet fetched
    (bounded network; skip entirely with --offline for a zero-network run),
    then re-verifies every non-resolved row purely from what's already on
    disk. A resolved row is never touched, so this command can only ever add
    resolutions, never withdraw one -- see reverify_tier_pmids' docstring for
    why that is a deliberate safety choice rather than (as it once was) a
    guarantee that re-verifying a resolved row is a no-op. Backfills
    unresolved_reason for every row left unresolved. Run
    `resolve-task2-pmids` first."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.resolve_task2_pmids import reverify_task2_pmids

    settings = _require_settings(need_network=not offline)
    out = reverify_task2_pmids(settings, tier=tier, offline=offline)

    table = Table(title="reverify-task2-pmids")
    table.add_column("tier")
    table.add_column("rows read", justify="right")
    table.add_column("rows re-verified", justify="right")
    table.add_column("newly resolved", justify="right")
    table.add_column("newly ambiguous", justify="right")
    table.add_column("still unresolved", justify="right")
    table.add_column("candidates skipped (no record)", justify="right")
    table.add_column("rows skipped (no reference)", justify="right")
    table.add_column("record cache prewarmed", justify="right")
    for t in resolve_tiers(tier):
        stats = out[t]
        table.add_row(
            t,
            str(stats["rows_read"]),
            str(stats["rows_reverified"]),
            str(stats["newly_resolved"]),
            str(stats["newly_ambiguous"]),
            str(stats["still_unresolved"]),
            str(stats["candidates_skipped_missing_record"]),
            str(stats["rows_skipped_no_reference"]),
            str(stats["record_cache_prewarmed"]),
        )
    console.print(table)


@app.command("refresh-record-cache")
def refresh_record_cache_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Re-fetch EVERY PMID already in a tier's efetch_record_cache.jsonl, so a
    field added to ArticleRecord after those rows were first written (e.g.
    this feature's volume/first_page, or collective_authors before it)
    actually reaches them -- see schemas.ArticleRecord's CACHE-STALENESS
    comment. General fix for the cache-staleness trap, not a one-off: run
    again any time a future ArticleRecord field needs backfilling. Batches
    EFetch at EFETCH_BATCH_SIZE, persists incrementally to a sidecar file so
    an interrupted run resumes without re-fetching what's already done, and
    only replaces the real cache once every PMID is accounted for -- see
    tasks/resolve_task2_pmids.refresh_tier_record_cache's docstring for the
    full contract (including why a failed batch aborts the whole run rather
    than touching the real cache). Network (NCBI EFetch)."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.resolve_task2_pmids import refresh_record_cache

    settings = _require_settings()  # needs network for EFetch
    out = refresh_record_cache(settings, tier=tier)

    table = Table(title="refresh-record-cache")
    table.add_column("tier")
    table.add_column("rows read", justify="right")
    table.add_column("unique PMIDs", justify="right")
    table.add_column("records re-fetched", justify="right")
    table.add_column("records carried forward", justify="right")
    for t in resolve_tiers(tier):
        stats = out[t]
        table.add_row(
            t,
            str(stats["rows_read"]),
            str(stats["unique_pmids"]),
            str(stats["records_refetched"]),
            str(stats["records_carried_forward"]),
        )
    console.print(table)


@app.command("pmid-resolution-report")
def pmid_resolution_report_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Audit report crossing PR1's Task2Evidence with PR2's
    ReferenceResolution cache: per-pmcid package studies joined, reference
    candidates seen, accepted PMIDs by resolution method (including the
    title_words fallback), unresolved counts broken out by unresolved_reason
    (registry_record / non_journal_version / preprint_version /
    insufficient_metadata / no_match_found / unclassified for cache rows
    written before that field existed -- plus the legacy not_in_pubmed value
    a pre-rename cache row may still carry until reverify-task2-pmids
    --offline recomputes it), ambiguous counts,
    unmatched studies, and the review's actual built Task2Gold
    `needs_review`. Writes reports/{tier}/pmid_resolution.json. Offline --
    reads already-built evidence/resolution/gold files; run
    `build-task2-evidence` / `resolve-task2-pmids` / `build-gold` first.

    NOTE: unresolved_by_reason only populates for cache rows written AFTER
    the unresolved_reason field was added -- classify_unresolved only runs
    when a row is constructed during resolution, so pre-existing rows keep
    unresolved_reason="" and land in the "unclassified" bucket until they
    are re-resolved. Run `resolve-task2-pmids --refresh-unresolved` to
    backfill it for every already-unresolved reference."""
    from cochrane_bench.eval.pmid_resolution_report import write_pmid_resolution_reports

    _require_settings(need_network=False)
    reports = write_pmid_resolution_reports(tier=tier)
    for t, rep in reports.items():
        totals = rep["totals"]
        table = Table(title=f"pmid resolution — {t}")
        table.add_column("metric")
        table.add_column("value", justify="right")
        for k, v in totals.items():
            if isinstance(v, dict):
                # Flatten breakdown dicts (accepted_pmids_by_method,
                # unresolved_by_reason) into one row per sub-key rather than
                # printing a raw dict repr -- the JSON report itself is
                # untouched, this only affects table display.
                for sub_k, sub_v in v.items():
                    table.add_row(f"{k}.{sub_k}", str(sub_v))
            else:
                table.add_row(k, str(v))
        console.print(table)


@app.command("build-task2-study-worklist")
def build_task2_study_worklist_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    refreeze: bool = typer.Option(
        False,
        "--refreeze",
        help="accept a drifted population and rewrite the frozen worklist "
        "(adjudication fields are preserved for surviving studies)",
    ),
) -> None:
    """Issue #17 step 0 (offline, deterministic): freeze the population of
    Cochrane studies with NO verified PubMed PMID at all into
    data/processed/{tier}/task2_study_worklist.jsonl, so later stages
    (network candidate generation, human adjudication, gold updates) all
    operate on one fixed population instead of one that drifts under them as
    resolve-task2-pmids improves. Population = studies with >=1
    unresolved/no_match_found reference and no sibling reference already
    resolved to a non-empty PMID. Never resolves a PMID itself, never
    touches the network or gold -- run build-task2-evidence /
    resolve-task2-pmids / build-gold as usual first.

    Refuses to overwrite an existing worklist whose population has drifted
    (studies added and/or removed) unless --refreeze is passed, so a later,
    larger resolve-task2-pmids run can never silently swap the population
    out from under an adjudicator partway through the frozen list. A
    --refreeze that drops a row which already carries human adjudication
    appends that row (never overwrites) to
    data/processed/{tier}/task2_study_worklist_dropped.jsonl before
    rewriting the worklist, so a positively-confirmed PMID or rationale is
    never silently destroyed."""
    from cochrane_bench.paths import resolve_tiers, tier_paths
    from cochrane_bench.tasks.task2_study_worklist import build_and_freeze

    _require_settings(need_network=False)
    tiers = resolve_tiers(tier)
    exit_code = 0
    strata_totals: dict[str, dict[str, int]] = {}
    kind_totals = {"included": 0, "excluded": 0}

    for t in tiers:
        result = build_and_freeze(t, refreeze=refreeze)
        summary = result["summary"]
        freeze = result["freeze"]

        table = Table(title=f"task2 study worklist — {t}")
        table.add_column("stratum")
        table.add_column("included", justify="right")
        table.add_column("excluded", justify="right")
        table.add_column("total", justify="right")
        for stratum in ("A", "B", "C", "D"):
            counts = summary["strata"].get(stratum, {"included": 0, "excluded": 0})
            table.add_row(
                stratum,
                str(counts["included"]),
                str(counts["excluded"]),
                str(counts["included"] + counts["excluded"]),
            )
            bucket = strata_totals.setdefault(stratum, {"included": 0, "excluded": 0})
            bucket["included"] += counts["included"]
            bucket["excluded"] += counts["excluded"]
        console.print(table)
        console.print(
            f"[cyan]{t}[/cyan]: {summary['study_count']} studies "
            f"({summary['included_count']} included / {summary['excluded_count']} excluded), "
            f"{summary['reference_count']} references, {summary['review_count']} reviews"
        )
        kind_totals["included"] += summary["included_count"]
        kind_totals["excluded"] += summary["excluded_count"]

        worklist_path = tier_paths(t)["task2_study_worklist"]
        if freeze["written"]:
            verb = (
                "wrote"
                if freeze["first_freeze"]
                else "refroze" if freeze["refrozen"] else "rewrote"
            )
            console.print(f"[green]{verb}[/green] {worklist_path} ({freeze['entry_count']} rows)")
            if freeze["dropped_adjudicated_count"]:
                dropped = freeze["dropped_adjudicated_count"]
                appended = freeze["sidecar_appended_count"]
                already_recorded = dropped - appended
                if appended:
                    detail = f"appended {appended} to {freeze['dropped_sidecar_path']}"
                    if already_recorded:
                        detail += f" ({already_recorded} already recorded)"
                else:
                    detail = f"{already_recorded} already recorded in the sidecar"
                console.print(
                    f"[yellow]warning:[/yellow] --refreeze dropped {dropped} adjudicated "
                    f"row(s) no longer in the population -> {detail}"
                )
        else:
            exit_code = 1
            console.print(
                f"[red]refusing to write[/red] {worklist_path}: population drifted "
                f"(+{freeze['added_count']} / -{freeze['removed_count']}); pass "
                f"--refreeze to accept the new population"
            )
            _DRIFT_PRINT_LIMIT = 20
            for key in freeze["added"][:_DRIFT_PRINT_LIMIT]:
                console.print(f"  [green]+[/green] {key}")
            if freeze["added_count"] > _DRIFT_PRINT_LIMIT:
                console.print(f"  ... and {freeze['added_count'] - _DRIFT_PRINT_LIMIT} more")
            for key in freeze["removed"][:_DRIFT_PRINT_LIMIT]:
                console.print(f"  [red]-[/red] {key}")
            if freeze["removed_count"] > _DRIFT_PRINT_LIMIT:
                console.print(f"  ... and {freeze['removed_count'] - _DRIFT_PRINT_LIMIT} more")

    if len(tiers) > 1:
        console.print(
            f"[bold]total[/bold]: included {kind_totals['included']} / "
            f"excluded {kind_totals['excluded']}"
        )
        for stratum in ("A", "B", "C", "D"):
            counts = strata_totals.get(stratum, {"included": 0, "excluded": 0})
            console.print(
                f"  stratum {stratum}: included {counts['included']} / "
                f"excluded {counts['excluded']} / total "
                f"{counts['included'] + counts['excluded']}"
            )

    if exit_code:
        raise typer.Exit(code=exit_code)


@app.command("discover-study-candidates")
def discover_study_candidates_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        help=(
            "cap the number of NEW discovery attempts per tier -- unlike "
            "resolve-task2-pmids's --limit, this one IS chunk-resumable: each "
            "reference's discovery result is cached under its own key the "
            "moment it is found, so a later run (no --limit, or a higher one) "
            "picks up exactly where this one left off at zero extra network "
            "cost for references already discovered"
        ),
    ),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        help="re-run discovery even for a reference whose cache row already matches the current query strategy",
    ),
) -> None:
    """Issue #17 study-level chunk B (network): for every still-unresolved
    reference of a pending/candidate_found worklist study (title+authors both
    present), search PubMed by title+first-author surname with NO YEAR TERM
    at all -- the one search resolve-task2-pmids's year-anchored pipeline
    never tries, for a reference whose source citation's year is wrong or
    missing. NEVER auto-adopts a candidate: verify_candidate (unmodified) is
    run purely as a priority signal for a human, feeding
    process-study-worklist's adjudication queue via the new
    verifier_accepted flag. Writes/updates
    data/interim/{tier}/study_worklist_discovery.jsonl. Run
    build-task2-study-worklist first, and process-study-worklist afterward to
    fold discovered candidates into the queue. Network (NCBI ESearch/EFetch)."""
    from cochrane_bench.paths import resolve_tiers, tier_paths
    from cochrane_bench.tasks.discover_study_candidates import discover_tier_candidates

    settings = _require_settings(need_network=True)
    tiers = resolve_tiers(tier)

    for t in tiers:
        worklist_path = tier_paths(t)["task2_study_worklist"]
        if not worklist_path.exists():
            console.print(
                f"[red]skipping {t}[/red]: {worklist_path} does not exist -- "
                f"run build-task2-study-worklist --tier {t} first"
            )
            continue

        stats = discover_tier_candidates(settings, t, limit=limit, refresh=refresh)

        table = Table(title=f"discover-study-candidates — {t}")
        table.add_column("metric")
        table.add_column("value", justify="right")
        table.add_row("eligible references", str(stats["eligible_references"]))
        table.add_row("skipped (already run)", str(stats["skipped_already_run"]))
        table.add_row("candidates_found", str(stats["candidates_found"]))
        table.add_row("no_hits", str(stats["no_hits"]))
        table.add_row("query_too_broad", str(stats["query_too_broad"]))
        table.add_row("candidate PMIDs found", str(stats["candidate_pmids_found"]))
        table.add_row("verify_accepted", str(stats["verify_accepted"]))
        # Issue #17 owner review fix (2026-08-31): discovery no longer skips
        # a closed study wholesale (see discover_study_candidates.py's
        # _ELIGIBLE_STATES comment) -- this row is how an operator sees a
        # closure actually became re-evaluation material this run.
        table.add_row(
            "closed-study references searched", str(stats["closed_study_references_searched"])
        )
        console.print(table)


@app.command("process-study-worklist")
def process_study_worklist_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Issue #17 study-level chunk A (offline, deterministic): re-derive
    data/processed/{tier}/task2_study_worklist.jsonl's adjudication state
    from the CURRENT pmid_resolution_cache.jsonl / task2_adjudication_ledger.jsonl,
    and rebuild data/processed/{tier}/task2_adjudication_queue.jsonl, the
    per-(study, reference, candidate PMID) human-adjudication queue.

    Never touches the network. Only rows this module itself owns
    (adjudicated_by == "" or already starting with "machine:") are ever
    updated -- a human-adjudicated row is left byte-for-byte untouched.
    State only ever moves pending -> candidate_found -> resolved_* (a
    cache/ledger regression never demotes an already-advanced row), and a
    re-run over unchanged inputs is a no-op: no byte changes, no
    adjudicated_on re-stamp. A tier missing its worklist file is skipped
    with a pointer to build-task2-study-worklist rather than aborting the
    whole run.

    Also prints a READ-ONLY effective-status summary (issue #17 study-level
    closures -- task2_study_closure.jsonl, schemas.Task2StudyClosure) after
    the state/queue tables above: this summary never writes anything and
    never folds a closure into the worklist row's own `state` (that stays
    this command's exclusive write surface, byte-identical whether or not
    any study has been closed) -- see tasks/task2_study_status.py for where
    a closure's effect actually surfaces."""
    from cochrane_bench.paths import resolve_tiers, tier_paths
    from cochrane_bench.tasks.process_study_worklist import process_tier

    _require_settings(need_network=False)
    tiers = resolve_tiers(tier)

    _STATE_DISPLAY_ORDER = (
        "pending",
        "candidate_found",
        "resolved_same_report",
        "resolved_same_study_other_report",
        "no_verified_pmid",
        "ambiguous",
        "insufficient_metadata",
    )
    # Not a member of Task2StudyWorklistEntry.state's vocabulary -- a
    # dedicated bucket for the data-corruption case effective_study_status
    # flags via its own `conflict` field (a ledger confirmation AND a
    # closure both exist for the same study). Filing such a study under its
    # closure's `effective_state` (e.g. "no_verified_pmid") would silently
    # claim "no verified PMID" for a study that in fact HAS one -- see the
    # loop below.
    _CONFLICT_LABEL = "conflict (ledger+closure)"

    for t in tiers:
        worklist_path = tier_paths(t)["task2_study_worklist"]
        if not worklist_path.exists():
            console.print(
                f"[red]skipping {t}[/red]: {worklist_path} does not exist -- "
                f"run build-task2-study-worklist --tier {t} first"
            )
            continue

        summary = process_tier(t)

        table = Table(title=f"task2 study worklist state — {t}")
        table.add_column("state")
        table.add_column("count", justify="right")
        for state in _STATE_DISPLAY_ORDER:
            count = summary["state_counts"].get(state, 0)
            if count:
                table.add_row(state, str(count))
        console.print(table)

        if summary["transitions"]:
            trans_table = Table(title=f"transitions — {t}")
            trans_table.add_column("transition")
            trans_table.add_column("count", justify="right")
            for label, count in sorted(summary["transitions"].items()):
                trans_table.add_row(label, str(count))
            console.print(trans_table)
        else:
            console.print(f"[cyan]{t}[/cyan]: no state transitions this run")

        queue_path = tier_paths(t)["task2_adjudication_queue"]
        console.print(
            f"[green]{t}[/green]: wrote {queue_path} "
            f"({summary['queue_row_count']} rows, "
            f"{summary['queue_study_count']} studies, "
            f"{summary['queue_pmid_count']} distinct candidate PMIDs)"
        )

        # Read-only effective-status summary (issue #17 study-level
        # closures -- schemas.Task2StudyClosure): this table NEVER writes
        # anything, unlike everything above -- process_tier's own
        # worklist/queue byte-identical contract is untouched by this
        # feature (see tasks/task2_study_closure.py's module docstring). Uses
        # tasks.task2_study_status.effective_study_status, the single place
        # this logic lives -- same function review_app/adjudication.py's
        # worklist/detail payloads use, so the CLI and the UI can never
        # disagree about what "closed"/"stale"/"conflict" means.
        from cochrane_bench.tasks.task2_study_status import (
            effective_study_status,
            load_status_inputs,
            orphan_closures,
        )

        status_inputs = load_status_inputs(t)
        effective_counts: dict[str, int] = {}
        closure_reason_counts: dict[str, int] = {}
        stale_count = 0
        conflict_count = 0
        for entry in status_inputs["entries"]:
            key = (entry.pmcid, entry.kind, entry.study_id)
            status = effective_study_status(
                entry,
                status_inputs["edges_by_study"].get(key, []),
                status_inputs["ledger_by_study"].get(key, []),
                status_inputs["rejection_by_study"].get(key, []),
                status_inputs["closure_by_study"].get(key),
            )
            if status["conflict"]:
                # The ledger wins for ranking (effective_study_status's own
                # docstring), but `effective_state` still unconditionally
                # reports the closure's reason -- counting a conflicted
                # study under that reason here would double-report it: once
                # (wrongly) as e.g. "no_verified_pmid" in this table, and
                # again under the stale/conflict/orphan line below. A
                # dedicated row keeps every bucket in this table mutually
                # exclusive.
                effective_counts[_CONFLICT_LABEL] = effective_counts.get(_CONFLICT_LABEL, 0) + 1
            else:
                effective_counts[status["effective_state"]] = (
                    effective_counts.get(status["effective_state"], 0) + 1
                )
            if status["closed"]:
                closure_reason_counts[status["closure_reason"]] = (
                    closure_reason_counts.get(status["closure_reason"], 0) + 1
                )
            if status["closure_stale"]:
                stale_count += 1
            if status["conflict"]:
                conflict_count += 1
        orphan_count = len(orphan_closures(status_inputs["entries"], status_inputs["closures"]))

        status_table = Table(title=f"effective study status — {t}")
        status_table.add_column("effective_state")
        status_table.add_column("count", justify="right")
        for state in _STATE_DISPLAY_ORDER:
            count = effective_counts.get(state, 0)
            if count:
                status_table.add_row(state, str(count))
        if effective_counts.get(_CONFLICT_LABEL):
            status_table.add_row(
                f"[red]{_CONFLICT_LABEL}[/red]", str(effective_counts[_CONFLICT_LABEL])
            )
        console.print(status_table)

        if closure_reason_counts:
            closure_table = Table(title=f"closures by reason — {t}")
            closure_table.add_column("reason")
            closure_table.add_column("count", justify="right")
            for reason, count in sorted(closure_reason_counts.items()):
                closure_table.add_row(reason, str(count))
            console.print(closure_table)

        # Stale/conflict/orphan should be rare-to-never in practice (the
        # /close endpoint's own guards prevent conflict, and staleness only
        # arises from a later discovery/resolve run surfacing a new
        # candidate) -- flagged in red whenever any is non-zero so they
        # can't scroll past unnoticed.
        flag_color = "red" if (stale_count or conflict_count or orphan_count) else "cyan"
        console.print(
            f"[{flag_color}]{t}[/{flag_color}]: stale_closure={stale_count} "
            f"conflict={conflict_count} orphan_closure={orphan_count}"
        )


@app.command("close-doi-zero-studies")
def close_doi_zero_studies_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    apply: bool = typer.Option(
        False,
        "--apply",
        help="write task2_study_closure.jsonl rows for the selected studies "
        "(default: dry run, writes nothing)",
    ),
) -> None:
    """Owner decision 2026-09-15 (issue #17 study-level adjudication queue):
    machine-close a NARROW class of task2_study_worklist.jsonl studies --
    every reference carries a DOI, the cached PubMed DOI search for every
    one of them came back with zero hits, and no other resolution method
    (live cache, discovery cache, worklist snapshot) has ever produced a
    candidate PMID for the study. See tasks/doi_zero_closure.py's module
    docstring for the full seven-rule selection and this repo's CLAUDE.md
    for the measured risk the owner accepted before approving this
    exception to CLAUDE.md's own "never record absence from an empty
    search" rule. A study with ANY candidate PMID anywhere stays in the
    human queue untouched.

    Offline only -- never touches the network. DRY RUN by default: prints
    the selected studies and a skip-reason breakdown, writes nothing.
    --apply writes one Task2StudyClosure per selected study
    (adjudicated_by="machine:doi-zero-hits") via the same
    tasks/task2_study_closure.append_closure chokepoint every other closure
    writer uses; a closure is never folded back into
    task2_study_worklist.jsonl's own state (tasks/task2_study_status.py is
    where its effect surfaces). A re-run after --apply is a no-op: an
    already-closed study is skipped (reason "already_closed"), so this
    command is safe to run again."""
    from cochrane_bench.paths import resolve_tiers, tier_paths
    from cochrane_bench.tasks.doi_zero_closure import apply_tier, select_tier

    _require_settings(need_network=False)
    tiers = resolve_tiers(tier)

    for t in tiers:
        worklist_path = tier_paths(t)["task2_study_worklist"]
        if not worklist_path.exists():
            console.print(
                f"[red]skipping {t}[/red]: {worklist_path} does not exist -- "
                f"run build-task2-study-worklist --tier {t} first"
            )
            continue

        if apply:
            result = apply_tier(t)
        else:
            selected, skip_counts = select_tier(t)
            result = {"selected": selected, "skip_counts": skip_counts}

        title_suffix = "" if apply else " (dry run)"
        table = Table(title=f"close-doi-zero-studies — {t}{title_suffix}")
        table.add_column("pmcid")
        table.add_column("study_id")
        table.add_column("kind")
        table.add_column("doi")
        for study in result["selected"]:
            table.add_row(study.pmcid, study.study_id, study.kind, "; ".join(study.dois))
        console.print(table)

        if result["skip_counts"]:
            skip_table = Table(title=f"skip reasons — {t}")
            skip_table.add_column("reason")
            skip_table.add_column("count", justify="right")
            for reason, count in sorted(result["skip_counts"].items()):
                skip_table.add_row(reason, str(count))
            console.print(skip_table)

        # Always printed, even at zero selected -- CLAUDE.md's "no silent
        # success" rule.
        verb = "closed" if apply else "would close"
        skipped_total = sum(result["skip_counts"].values())
        console.print(
            f"[green]{t}[/green]: {verb} {len(result['selected'])} studies "
            f"({skipped_total} skipped)"
        )


@app.command("close-unindexed-source-studies")
def close_unindexed_source_studies_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    apply: bool = typer.Option(
        False,
        "--apply",
        help="write task2_study_closure.jsonl rows for the selected studies "
        "(default: dry run, writes nothing)",
    ),
) -> None:
    """Owner decision 2026-09-29: close candidate-free studies whose cited
    references all have owner-listed unindexed sources or positive structural
    non-journal determinations. See tasks/unindexed_source_closure.py for the
    ordered selection rules.

    Offline only, dry run by default. --apply writes closures with
    adjudicated_by="machine:unindexed-source" through
    tasks/task2_study_closure.append_closure. A re-run is a no-op
    ("already_closed"). A closure can be retracted in the review app like
    any other closure."""
    from cochrane_bench.paths import resolve_tiers, tier_paths
    from cochrane_bench.tasks.unindexed_source_closure import apply_tier, select_tier

    _require_settings(need_network=False)
    tiers = resolve_tiers(tier)

    for t in tiers:
        worklist_path = tier_paths(t)["task2_study_worklist"]
        if not worklist_path.exists():
            console.print(
                f"[red]skipping {t}[/red]: {worklist_path} does not exist -- "
                f"run build-task2-study-worklist --tier {t} first"
            )
            continue

        if apply:
            result = apply_tier(t)
        else:
            selected, skip_counts = select_tier(t)
            result = {"selected": selected, "skip_counts": skip_counts}

        title_suffix = "" if apply else " (dry run)"
        table = Table(title=f"close-unindexed-source-studies — {t}{title_suffix}")
        table.add_column("pmcid")
        table.add_column("study_id")
        table.add_column("kind")
        table.add_column("sources")
        for study in result["selected"]:
            table.add_row(study.pmcid, study.study_id, study.kind, "; ".join(study.sources))
        console.print(table)

        if result["skip_counts"]:
            skip_table = Table(title=f"skip reasons — {t}")
            skip_table.add_column("reason")
            skip_table.add_column("count", justify="right")
            for reason, count in sorted(result["skip_counts"].items()):
                skip_table.add_row(reason, str(count))
            console.print(skip_table)

        # Always printed, even at zero selected -- CLAUDE.md's "no silent
        # success" rule.
        verb = "closed" if apply else "would close"
        skipped_total = sum(result["skip_counts"].values())
        console.print(
            f"[green]{t}[/green]: {verb} {len(result['selected'])} studies "
            f"({skipped_total} skipped)"
        )


@app.command("carry-forward-verdicts")
def carry_forward_verdicts_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    old_gold: list[Path] = typer.Option(
        ...,
        "--old-gold",
        help="directory holding task1_protocol.jsonl / task2_search_screen.jsonl / "
        "task3_data_extraction.jsonl as they looked at the time the verdict being "
        "carried forward was judged -- typically built by checking out that earlier "
        "commit and running reparse-all then build-gold into a scratch "
        "COCHRANE_BENCH_DATA_ROOT. Repeatable; directories are searched in the order "
        "given, and the first one holding a row matching a verdict's recorded hash "
        "wins.",
    ),
    apply: bool = typer.Option(
        False,
        "--apply",
        help="write the carried-forward gold_hash for every task verdict classified "
        "carry_forward (default: dry run, writes nothing)",
    ),
) -> None:
    """Owner decision 2026-09-20: let a stale gold-review verdict's
    `TaskVerdict.gold_hash` advance to the CURRENT gold hash WITHOUT a human
    re-judging it, but only for a task whose gold row changed by WHITESPACE
    ALONE since it was judged (see eval/carry_forward_verdicts.py's module
    docstring for the full rationale and the motivating 2026-09-17
    `<break/>` fix, PR #73). Never touches `status`/`note`/`reviewer`/
    `reviewed_at` -- those stay exactly what the human recorded; only
    `gold_hash` plus the two new provenance fields
    (`carried_forward_from_gold_hash`, `carried_forward_at`) are updated,
    and only for tasks that pass BOTH gates: the OLD gold row can be
    located by hash in one of `--old-gold`'s directories, AND that old row
    equals the CURRENT gold row once all whitespace is stripped from both.

    Offline only -- never touches the network. DRY RUN by default: prints
    the classification table and writes nothing. `--apply` writes the
    carry_forward-classified tasks only; every other state (fresh,
    no_provenance, orphaned, content_changed, not_reproduced, an unreadable
    verdict file) is left byte-for-byte untouched. Idempotent: a second
    `--apply` run reclassifies every just-carried task as fresh and writes
    nothing further.

    `--apply` re-checks each task's CURRENT on-disk gold_hash immediately
    before writing it, because the review app can be open and in use at
    the same time this command runs: if a human re-judged that exact task
    since the plan was built, the planned carry-forward is skipped (never
    silently applied over a fresh human judgement) and reported under
    "skipped (changed since plan)" in red plus counted in the summary
    line -- see eval/carry_forward_verdicts.py's `apply_tier` docstring for
    the full rationale."""
    from cochrane_bench.eval.carry_forward_verdicts import STATES, apply_tier, plan_tier
    from cochrane_bench.paths import resolve_tiers

    _require_settings(need_network=False)
    tiers = resolve_tiers(tier)

    for t in tiers:
        skipped_changed_since_plan: list = []
        try:
            if apply:
                result = apply_tier(t, old_gold)
                plan = result["plan"]
                written_count = len(result["written"])
                skipped_changed_since_plan = result["skipped_changed_since_plan"]
            else:
                plan = plan_tier(t, old_gold)
                written_count = len(plan.carry_forward)
        except ValueError as exc:
            console.print(f"[red]error:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        title_suffix = "" if apply else " (dry run)"
        if plan.carry_forward:
            rows_table = Table(title=f"carry-forward-verdicts — {t}{title_suffix}")
            rows_table.add_column("pmcid")
            rows_table.add_column("task")
            rows_table.add_column("old_hash")
            rows_table.add_column("new_hash")
            rows_table.add_column("found_in")
            for row in plan.carry_forward:
                rows_table.add_row(
                    row.pmcid,
                    row.task,
                    row.old_gold_hash[:12],
                    row.new_gold_hash[:12],
                    row.found_in,
                )
            console.print(rows_table)

        # Always printed, even at zero -- CLAUDE.md's "no silent success"
        # rule. Every one of the seven states appears as a row, even a
        # zero count, so nothing is silently absent. "unit" is spelled out
        # per row because it is NOT uniform across states: every state
        # except unreadable_verdict_file counts individual task verdicts,
        # while unreadable_verdict_file counts whole gold_review/*.json
        # files (see eval.carry_forward_verdicts.STATES's own comment) --
        # the summary line below sums across states regardless, so this
        # column is what lets a reader see that its total mixes two units.
        counts_table = Table(title=f"verdict classification — {t}")
        counts_table.add_column("state")
        counts_table.add_column("count", justify="right")
        counts_table.add_column("unit")
        for state in STATES:
            unit = "files" if state == "unreadable_verdict_file" else "task verdicts"
            counts_table.add_row(state, str(plan.counts.get(state, 0)), unit)
        console.print(counts_table)

        if plan.unreadable_files:
            for path in plan.unreadable_files:
                console.print(f"[red]unreadable verdict file:[/red] {path}")

        # apply-time-only: a task planned as carry_forward whose gold_hash
        # no longer matched the plan when we actually went to write it --
        # a human re-judged it (in the review app) between plan_tier
        # reading the file and this write. Never silently dropped -- listed
        # in red and counted in the summary below, same as an unreadable
        # file.
        if skipped_changed_since_plan:
            for row in skipped_changed_since_plan:
                console.print(
                    f"[red]skipped (changed since plan):[/red] {row.pmcid}/{row.task} "
                    f"(planned old_hash {row.old_gold_hash[:12]}, "
                    f"current gold_hash on disk no longer matches)"
                )

        verb = "carried forward" if apply else "would carry forward"
        other = sum(count for state, count in plan.counts.items() if state != "carry_forward")
        skipped_suffix = (
            f", {len(skipped_changed_since_plan)} skipped (changed since plan)"
            if apply
            else ""
        )
        console.print(
            f"[green]{t}[/green]: {verb} {written_count} task verdicts "
            f"({other} other{skipped_suffix})"
        )


@app.command("score-all")
def score_all(
    pred_dir: Path = typer.Option(
        ..., "--pred-dir", help="dir of prediction JSONLs (named like the gold files)"
    ),
    tier: str = typer.Option("cc-by", help="cc-by | cc-by-nc"),
    gold_dir: Optional[Path] = typer.Option(
        None, "--gold-dir", help="gold dir (default: data/processed/{tier}/gold)"
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", help="output path (default: reports/{tier}/scores.json)"
    ),
) -> None:
    """Phase E: score all three tasks for a tier -> reports/{tier}/scores.json."""
    from cochrane_bench.eval.scoring import score_tier

    _require_settings(need_network=False)
    report = score_tier(tier, pred_dir, gold_dir=gold_dir, out_path=out)
    table = Table(title=f"scores — {tier}")
    table.add_column("task")
    table.add_column("n_evaluated", justify="right")
    table.add_column("aggregate")
    for task, res in report["tasks"].items():
        table.add_row(
            task, str(res["n_evaluated"]), json.dumps(res["aggregate"], ensure_ascii=False)
        )
    for task in report["skipped_tasks"]:
        table.add_row(task, "-", "[dim]skipped (no prediction file)[/dim]")
    console.print(table)


@app.command("emit-baseline-prompts")
def emit_baseline_prompts_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    system: str = typer.Option(
        ..., help="baseline system name (path segment only, e.g. claude-sonnet)"
    ),
    task: str = typer.Option(..., help="task1 | task2 | task3"),
    limit: Optional[int] = typer.Option(
        None, help="emit at most N new units of work per tier this run"
    ),
    sample_records: int = typer.Option(
        20, "--sample-records", help="task2 only: records sampled per review (frozen on first run)"
    ),
    seed: int = typer.Option(
        42, help="task2 only: sampling seed (frozen alongside --sample-records on first run)"
    ),
    max_chars: Optional[int] = typer.Option(
        None,
        "--max-chars",
        help=(
            "task1/task3 only: override baseline/inputs.py's "
            "DEFAULT_MAX_CHARS_TASK1/DEFAULT_MAX_CHARS_TASK3 truncation cutoff for "
            "this run (default: each builder's own default). Never applied to "
            "task2's eligibility-text cap."
        ),
    ),
) -> None:
    """Baseline harness, stage 1: build each task's model input from the
    tier's own gold population + already-fetched raw JATS XML (offline -- no
    LLM/network call; see baseline/inputs.py for the per-task input design)
    and write one prompt .txt file per unit of work to
    data/baseline/{tier}/{system}/{task}/prompts/{key}.txt (key is the
    pmcid for task1/task3, "{pmcid}__{pmid}" for task2). Never overwrites a
    prompt that already exists (resume-safe). Follow with an out-of-process
    LLM call per prompt file (e.g. a Claude Code subagent) writing its raw
    text response to
    data/baseline/{tier}/{system}/{task}/responses/{key}.json, then
    `ingest-baseline-responses` to turn those into a scoreable prediction
    JSONL."""
    from cochrane_bench.baseline.emit import emit_baseline_prompts
    from cochrane_bench.paths import resolve_tiers

    _require_settings(need_network=False)
    if task not in ("task1", "task2", "task3"):
        console.print(f"[red]error:[/red] --task must be task1, task2, or task3 (got {task!r})")
        raise typer.Exit(code=1)
    for t in resolve_tiers(tier):
        counts = emit_baseline_prompts(
            t,
            system,
            task,
            limit=limit,
            sample_records=sample_records,
            seed=seed,
            max_chars=max_chars,
        )
        console.print(f"[green]{t}[/green]/{system}/{task}: {counts}")


@app.command("ingest-baseline-responses")
def ingest_baseline_responses_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    system: str = typer.Option(
        ..., help="baseline system name (path segment only, e.g. claude-sonnet)"
    ),
    task: str = typer.Option(..., help="task1 | task2 | task3"),
) -> None:
    """Baseline harness, stage 2: read each response .json file left under
    data/baseline/{tier}/{system}/{task}/responses/ (see
    `emit-baseline-prompts`, which does not itself produce these -- the LLM
    call happens out-of-process) and turn it into a prediction row in
    data/predictions/{tier}/{system}/{task}.jsonl -- the SAME Pydantic shape
    eval.scoring.score_file reads as gold, so no adapter is needed to score
    it, e.g.:
        cochrane-bench score task1 \\
          --pred data/predictions/{tier}/{system}/task1.jsonl \\
          --gold data/processed/{tier}/gold/task1_protocol.jsonl
    (task2's predictions score against task2_fulltext/task2_screening.jsonl
    -- see eval/scoring.py's _TASK_MODELS). A response that fails to parse
    is recorded as an abstention (baseline/ingest.py's Abstention) rather
    than raising; no row is written for it, so score_file's own
    synthesized-empty-prediction fallback scores it as a maximally-penalized
    miss."""
    from cochrane_bench.baseline.ingest import ingest_baseline_responses
    from cochrane_bench.paths import resolve_tiers

    _require_settings(need_network=False)
    if task not in ("task1", "task2", "task3"):
        console.print(f"[red]error:[/red] --task must be task1, task2, or task3 (got {task!r})")
        raise typer.Exit(code=1)
    for t in resolve_tiers(tier):
        counts = ingest_baseline_responses(t, system, task)
        console.print(f"[green]{t}[/green]/{system}/{task}: {counts}")


@app.command("emit-task2-review-prompts")
def emit_task2_review_prompts_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    system: str = typer.Option(
        ..., help="baseline system name (path segment only, e.g. claude-sonnet)"
    ),
    limit: Optional[int] = typer.Option(
        None, help="emit at most N new reviews per tier this run"
    ),
    max_chars: Optional[int] = typer.Option(
        None,
        "--max-chars",
        help=(
            "override baseline/inputs.py's DEFAULT_MAX_CHARS_TASK2_REVIEW "
            "per-chunk character budget for this run (default: that "
            "builder's own default)"
        ),
    ),
) -> None:
    """Task 2 review-batch baseline, stage 1 (see baseline/review_batch.py):
    judge a WHOLE review's screening population (every record in
    task2_screening.jsonl, no sampling) in as few model calls as possible,
    instead of task2's one-prompt-per-sampled-record design. Writes one
    frozen input JSON + one-or-more prompt .txt files per review to
    data/baseline/{tier}/{system}/task2_review/{inputs,prompts}/. Follow
    with an out-of-process LLM call per prompt file writing its raw text
    response to data/baseline/{tier}/{system}/task2_review/responses/{key}.json
    (or .txt), then `ingest-task2-review-responses`."""
    from cochrane_bench.baseline.review_batch import emit_task2_review_prompts
    from cochrane_bench.paths import resolve_tiers

    _require_settings(need_network=False)
    kwargs: dict = {}
    if max_chars is not None:
        kwargs["max_chars"] = max_chars
    for t in resolve_tiers(tier):
        counts = emit_task2_review_prompts(t, system, limit=limit, **kwargs)
        console.print(f"[green]{t}[/green]/{system}/task2_review: {counts}")


@app.command("ingest-task2-review-responses")
def ingest_task2_review_responses_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    system: str = typer.Option(
        ..., help="baseline system name (path segment only, e.g. claude-sonnet)"
    ),
) -> None:
    """Task 2 review-batch baseline, stage 2: read each chunk's response
    file left under data/baseline/{tier}/{system}/task2_review/responses/
    (see `emit-task2-review-prompts`) and write
    data/predictions/{tier}/{system}/task2_review.jsonl -- the SAME
    ScreeningDataset shape eval.scoring.score_file reads for
    task="task2_fulltext", so no adapter is needed to score it. A review is
    written only once ALL of its chunks parse successfully; a review with
    any still-missing/still-unparsed chunk is left out this run (counted
    "partial") and picked up automatically once the rest of its responses
    land."""
    from cochrane_bench.baseline.review_batch import ingest_task2_review_responses
    from cochrane_bench.paths import resolve_tiers

    _require_settings(need_network=False)
    for t in resolve_tiers(tier):
        counts = ingest_task2_review_responses(t, system)
        console.print(f"[green]{t}[/green]/{system}/task2_review: {counts}")


@app.command("screening-qc")
def screening_qc_cmd(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier, not 'all')"),
    system_a: str = typer.Option(
        ..., "--system-a", help="first system's task2_review predictions"
    ),
    system_b: str = typer.Option(
        ..., "--system-b", help="second system's task2_review predictions"
    ),
) -> None:
    """Cross-tabulate two systems' task2_review predictions against gold
    (see eval/screening_qc.py): per-system accuracy/recall/precision,
    inter-model agreement (raw + Cohen's kappa), and a worklist of records
    both systems agree on but disagree with gold about, for human review.
    Writes reports/{tier}/screening_qc_{system_a}_vs_{system_b}.json
    (tracked, counts/labels only) and
    data/baseline/{tier}/qc/screening_qc_{system_a}_vs_{system_b}_worklist.jsonl
    (gitignored -- carries PubMed title/abstract-derived text; see that
    module's docstring for why the split is required, not optional)."""
    from cochrane_bench.eval.screening_qc import run_screening_qc

    _require_settings(need_network=False)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)
    summary = run_screening_qc(tier, system_a, system_b)
    console.print(
        f"[green]{tier}[/green]: n_reviews={summary['n_reviews']} "
        f"n_records={summary['n_records']} accuracy_a={summary['accuracy_a']} "
        f"accuracy_b={summary['accuracy_b']} model_agreement={summary['model_agreement']} "
        f"cohen_kappa={summary['cohen_kappa']} "
        f"both_disagree_with_gold={summary['both_disagree_with_gold']}"
    )


@app.command("freeze-task1-review")
def freeze_task1_review_cmd(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier)"),
    pmcids_file: Optional[Path] = typer.Option(None, "--pmcids-file"),
) -> None:
    """Freeze Task 1 gold and source text for independent offline readers."""
    from cochrane_bench.eval.machine_review import freeze_task1_review

    _require_settings(need_network=False)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)
    try:
        pmcids = ([line.strip() for line in pmcids_file.read_text(encoding="utf-8").splitlines()
                   if line.strip()] if pmcids_file is not None else None)
        console.print(freeze_task1_review(tier, pmcids))
    except (ValueError, OSError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("emit-task1-review-prompts")
def emit_task1_review_prompts_cmd(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier)"),
    reader: str = typer.Option(...),
) -> None:
    """Emit immutable Task 1 prompts for one reader."""
    from cochrane_bench.eval.machine_review import emit_task1_review_prompts

    _require_settings(need_network=False)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)
    try:
        counts = emit_task1_review_prompts(tier, reader)
    except (ValueError, OSError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(counts)
    if counts["conflicting"]:
        raise typer.Exit(code=1)


@app.command("ingest-task1-review-responses")
def ingest_task1_review_responses_cmd(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier)"),
    reader: str = typer.Option(...),
) -> None:
    """Validate reader responses and record quote verification or abstentions."""
    from cochrane_bench.eval.machine_review import ingest_task1_review_responses

    _require_settings(need_network=False)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)
    try:
        console.print(ingest_task1_review_responses(tier, reader))
    except (ValueError, OSError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("apply-machine-verdicts")
def apply_machine_verdicts_cmd(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier)"),
    reader_a: Optional[str] = typer.Option(None, "--reader-a"),
    reader_b: Optional[str] = typer.Option(None, "--reader-b"),
    apply: bool = typer.Option(False, "--apply", help="Write passing machine ok verdicts"),
) -> None:
    """Plan machine verdicts by default; always regenerate the human queue."""
    from cochrane_bench.eval.machine_review import apply_machine_verdicts, plan_machine_verdicts

    _require_settings(need_network=False)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)
    try:
        result = (apply_machine_verdicts if apply else plan_machine_verdicts)(tier, reader_a, reader_b)
        console.print(result.counts)
    except (ValueError, OSError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("freeze-disagreement-triage")
def freeze_disagreement_triage_cmd(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier)"),
    system_a: str = typer.Option(..., "--system-a"),
    system_b: str = typer.Option(..., "--system-b"),
) -> None:
    """Freeze the screening-QC disagreement population once for offline readers."""
    from cochrane_bench.eval.disagreement_triage import freeze_disagreement_triage

    _require_settings(need_network=False)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)
    try:
        console.print(freeze_disagreement_triage(tier, system_a, system_b))
    except (ValueError, FileExistsError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("emit-triage-prompts")
def emit_triage_prompts_cmd(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier)"),
    reader: str = typer.Option(...),
    max_chars: int = typer.Option(60000, "--max-chars", min=1),
) -> None:
    """Emit immutable, character-budgeted prompts for one independent reader."""
    from cochrane_bench.eval.disagreement_triage import emit_triage_prompts

    _require_settings(need_network=False)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)
    try:
        counts = emit_triage_prompts(tier, reader, max_chars)
    except (ValueError, FileNotFoundError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(counts)
    if counts["conflicting"]:
        raise typer.Exit(code=1)


@app.command("ingest-triage-responses")
def ingest_triage_responses_cmd(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier)"),
    reader: str = typer.Option(...),
) -> None:
    """Validate offline reader responses and rebuild quote-checked judgments."""
    from cochrane_bench.eval.disagreement_triage import ingest_triage_responses

    _require_settings(need_network=False)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)
    try:
        console.print(ingest_triage_responses(tier, reader))
    except (ValueError, FileNotFoundError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("summarize-disagreement-triage")
def summarize_disagreement_triage_cmd(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier)"),
    reader_a: str = typer.Option(..., "--reader-a"),
    reader_b: str = typer.Option(..., "--reader-b"),
    sample_per_category: int = typer.Option(15, "--sample-per-category", min=0),
    seed: int = typer.Option(0),
    full_categories: str = typer.Option("G1,G2,C", "--full-categories"),
    sample_categories: str = typer.Option("I,M", "--sample-categories"),
) -> None:
    """Join readers and adjudications into owner review and a counts-only report."""
    from cochrane_bench.eval.disagreement_triage import summarize_disagreement_triage

    _require_settings(need_network=False)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)
    try:
        console.print(summarize_disagreement_triage(
            tier, reader_a, reader_b, sample_per_category, seed,
            full_categories=tuple(c.strip() for c in full_categories.split(",")) if full_categories.strip() else (),
            sample_categories=tuple(c.strip() for c in sample_categories.split(",")) if sample_categories.strip() else (),
        ))
    except (ValueError, FileNotFoundError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("audit-worklist")
def audit_worklist_cmd(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier, not 'all')"),
    sample_green: int = typer.Option(
        0, "--sample-green", help="size of the seeded random green-review sample"
    ),
    seed: int = typer.Option(0, "--seed", help="RNG seed for the green sample (reproducible)"),
    out: Optional[Path] = typer.Option(None, "--out", help="write the worklist JSON here"),
) -> None:
    """Task B (decision 1 / option B): build the gold-validation worklist --
    every parse_warnings/needs_review review, plus a seeded random sample of
    green (no-warning) reviews for spot-audit. Feeds `review-ui`."""
    from cochrane_bench.eval.audit_worklist import audit_worklist_report

    _require_settings(need_network=False)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)

    report = audit_worklist_report(tier, sample_green=sample_green, seed=seed)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        console.print(f"[green]wrote[/green] {out} ({report['total_count']} entries)")
    else:
        console.print_json(text)
    console.print(
        f"[cyan]worklist[/cyan]: {report['priority_count']} priority "
        f"(warning/needs_review) + {report['green_sample_count']} green sample "
        f"= {report['total_count']} total"
    )
    # Never silently drop the rest of the green pool -- always report it.
    console.print(
        f"[yellow]green reviews NOT sampled:[/yellow] {report['dropped_green_count']}"
    )


@app.command("gold-review-report")
def gold_review_report_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    sample_green: int = typer.Option(
        10,
        "--sample-green",
        help="green-sample size for worklist_progress only (matches review-ui's default)",
    ),
    seed: int = typer.Option(
        0, "--seed", help="RNG seed for worklist_progress's green sample (matches review-ui's default)"
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        help="write the combined {tier: report} JSON here; omit to print only",
    ),
) -> None:
    """Issue #13's gold-review agreement-rate report: crosses every
    GoldReviewVerdict file on disk (data/processed/{tier}/gold_review/*.json
    -- the report's population, NOT the review-ui worklist -- see
    eval/gold_review_report.py's module docstring for why a verdict outside
    the current worklist sample must still be counted) against the tier's
    CURRENT gold hashes to report how many judged tasks are still fresh vs.
    stale (eval.gold_review.classify_verdict_tasks -- the same function
    audit-worklist's annotate_reviewed uses), and the acceptance rate at
    which a human validator accepted the machine-generated gold as-is
    (`agreement_rate` -- a single-reviewer acceptance rate, NOT inter-rater
    agreement/kappa; see the module docstring). Offline -- reads whatever
    gold/gold_review files already exist; run build-gold first.

    Deliberately does NOT write under reports/{tier}/ by default the way
    `report`/`pmid-resolution-report` do: reports/cc-by/*.json is
    git-tracked, and a default write would dirty that tracked file every
    time a single verdict gets saved from review-ui. Pass --out explicitly
    to write anywhere else."""
    from cochrane_bench.eval.gold_review_report import build_gold_review_reports

    _require_settings(need_network=False)
    reports = build_gold_review_reports(tier, sample_green=sample_green, seed=seed)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")

    def _fmt_rate(rate: Optional[float]) -> str:
        return "N/A" if rate is None else f"{rate:.1%}"

    for t, rep in reports.items():
        table = Table(title=f"gold review — {t}")
        table.add_column("metric")
        table.add_column("value", justify="right")
        table.add_row("verdict_count", str(rep["verdict_count"]))
        for state, count in rep["state_counts"].items():
            table.add_row(f"state_counts.{state}", str(count))
        for population in ("all", "fresh"):
            overall = rep["overall"][population]
            table.add_row(f"overall.{population}.judged", str(overall["judged"]))
            table.add_row(f"overall.{population}.ok", str(overall["ok"]))
            table.add_row(f"overall.{population}.needs_fix", str(overall["needs_fix"]))
            table.add_row(f"overall.{population}.unsure", str(overall["unsure"]))
            table.add_row(
                f"overall.{population}.agreement_rate", _fmt_rate(overall["agreement_rate"])
            )
        wp = rep["worklist_progress"]
        table.add_row("worklist_progress.total_count", str(wp["total_count"]))
        table.add_row("worklist_progress.priority_count", str(wp["priority_count"]))
        table.add_row("worklist_progress.green_sample_count", str(wp["green_sample_count"]))
        for state, count in wp["state_counts"].items():
            table.add_row(f"worklist_progress.state_counts.{state}", str(count))
        console.print(table)

        if rep["by_reviewer"]:
            reviewer_table = Table(title=f"gold review by reviewer — {t}")
            reviewer_table.add_column("reviewer")
            reviewer_table.add_column("judged", justify="right")
            reviewer_table.add_column("ok", justify="right")
            reviewer_table.add_column("needs_fix", justify="right")
            reviewer_table.add_column("unsure", justify="right")
            reviewer_table.add_column("agreement_rate", justify="right")
            for name, counts in rep["by_reviewer"].items():
                reviewer_table.add_row(
                    name or "(legacy: reviewer unset)",
                    str(counts["judged"]),
                    str(counts["ok"]),
                    str(counts["needs_fix"]),
                    str(counts["unsure"]),
                    _fmt_rate(counts["agreement_rate"]),
                )
            console.print(reviewer_table)

    if out is not None:
        console.print(f"[green]wrote[/green] {out}")


@app.command("review-ui")
def review_ui(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier, not 'all')"),
    port: int = typer.Option(8000, "--port", help="localhost port to bind"),
    sample_green: int = typer.Option(
        10, "--sample-green", help="green-sample size for the worklist"
    ),
    seed: int = typer.Option(0, "--seed", help="RNG seed for the green sample"),
) -> None:
    """Launch the local human-review app: gold validation (Task B / issue
    #13) at ``/`` and study-level PMID adjudication (issue #17) at
    ``/adjudication``.

    Binds 127.0.0.1 ONLY -- never 0.0.0.0 -- because this app serves each
    review's complete parsed source text (not merely the gold excerpts), is
    unauthenticated, and writes: it persists reviewer verdicts back to disk.
    It also writes the curated Task 2 adjudication ledger (which feeds
    build-gold) and, with live preview, performs an outbound NCBI EFetch
    that appends to efetch_record_cache.jsonl. It also renders no
    licence/attribution wrapper, which both tiers'
    licences require of a redistribution. Binding 0.0.0.0 would turn a
    personal, single-user tool into an open writable server republishing
    full review text without the attribution its licence requires. Requires
    the optional 'review' extra (``pip install -e '.[review]'``)."""
    _require_settings(need_network=False)
    if tier not in ("cc-by", "cc-by-nc"):
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)

    try:
        import uvicorn
    except ImportError as exc:
        console.print(
            "[red]error:[/red] review-ui needs the optional 'review' extra: "
            "pip install -e '.[review]'"
        )
        raise typer.Exit(code=1) from exc

    from cochrane_bench.review_app.app import create_app

    app_instance = create_app(tier, sample_green=sample_green, seed=seed)
    url = f"http://127.0.0.1:{port}"
    console.print(
        f"[green]cochrane-bench review-ui[/green]: {url}  "
        f"(tier={tier}, 127.0.0.1 only -- open this in your browser)\n"
        f"  gold検証: {url}/   PMID判定: {url}/adjudication"
    )
    uvicorn.run(app_instance, host="127.0.0.1", port=port)


@app.command("convert-chen")
def convert_chen(
    splits: Optional[list[str]] = typer.Option(
        None,
        "--split",
        help="split(s) to convert (repeatable); default: all of dev/val/random_test/"
        "heart_test/hiv_test",
    ),
    manual_search: bool = typer.Option(
        True,
        "--manual-search/--no-manual-search",
        help="also convert the 22-review manual-search-replication CSVs",
    ),
    force: bool = typer.Option(False, "--force", help="rebuild outputs that already exist"),
) -> None:
    """Convert the external Chen et al. 2025 Title/Abstract screening dataset
    (Mendeley, CC BY 4.0) from data/chen/*.zip into data/chen/processed/*.jsonl.
    Offline; no network. See src/cochrane_bench/data_io/chen_screening.py.

    NOTE: existing data/chen/processed/*.jsonl files predate the
    candidate_id field -- re-run with --force to regenerate output that
    carries it (without --force the resume-guard skips files that already
    exist, silently leaving old-format output on disk)."""
    from cochrane_bench.data_io.chen_screening import convert_all
    from cochrane_bench.paths import data_root

    _require_settings(need_network=False)
    chen_dir = data_root() / "data" / "chen"
    counts = convert_all(
        chen_dir, splits=splits, include_manual_search=manual_search, force=force
    )
    if not counts:
        console.print("[yellow]nothing to do[/yellow] (all requested outputs already exist; pass --force to rebuild)")
        return
    table = Table(title="chen conversion")
    table.add_column("split")
    table.add_column("records", justify="right")
    for split, n in counts.items():
        table.add_row(split, str(n))
    console.print(table)


@app.command("chen-fulltext-pool")
def chen_fulltext_pool_cmd(
    splits: Optional[list[str]] = typer.Option(
        None,
        "--split",
        help="split(s) to build the fulltext-screening pool for (repeatable); "
        "default: all of dev/val/random_test/heart_test/hiv_test",
    ),
    force: bool = typer.Option(False, "--force", help="rebuild outputs that already exist"),
) -> None:
    """Filter each already-converted Chen split (data/chen/processed/{split}.jsonl)
    down to the full-text-screening candidate pool (label in included/
    excluded_fulltext) -> data/chen/processed/{split}_fulltext.jsonl. Offline;
    no network. Run `convert-chen` first. See build_fulltext_pool in
    src/cochrane_bench/data_io/chen_screening.py."""
    from cochrane_bench.data_io.chen_screening import MAIN_SPLITS, build_fulltext_pool
    from cochrane_bench.paths import data_root

    _require_settings(need_network=False)
    processed_dir = data_root() / "data" / "chen" / "processed"
    wanted = splits if splits is not None else list(MAIN_SPLITS)

    table = Table(title="chen fulltext pool")
    table.add_column("split")
    table.add_column("records", justify="right")
    for split in wanted:
        n = build_fulltext_pool(processed_dir, split, force=force)
        table.add_row(split, str(n))
    console.print(table)


@app.command("score-chen-fulltext")
def score_chen_fulltext_cmd(
    split: str = typer.Option(
        ..., "--split", help="split name being scored (dev/val/random_test/heart_test/"
        "hiv_test); for bookkeeping/display only, included in the output"
    ),
    pred: Path = typer.Option(..., "--pred", help="prediction JSONL (candidate_id/label rows)"),
    gold: Path = typer.Option(
        ..., "--gold", help="gold fulltext-pool JSONL (data/chen/processed/{split}_fulltext.jsonl)"
    ),
    out: Optional[Path] = typer.Option(None, "--out", help="write scores JSON here"),
) -> None:
    """Score predictions against a Chen full-text-screening pool gold file
    (from `chen-fulltext-pool`)."""
    from cochrane_bench.eval.chen_scoring import score_chen_fulltext_split

    _require_settings(need_network=False)
    result = {"split": split, **score_chen_fulltext_split(pred, gold)}
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    console.print_json(text)


@app.command("export-release")
def export_release_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    out: Optional[Path] = typer.Option(
        None, "--out", help="output dir (default: release_root(), i.e. <data_root>/release)"
    ),
    nd_only: bool = typer.Option(False, "--nd-only", help="export only ND reviews with restricted terms and no license"),
) -> None:
    """Build a Zenodo-ready release bundle per tier under <out>/<tier>/ from
    already-built gold (issue #14: two separate Zenodo records, one per
    license tier). Offline -- run `build-gold` first. `task2_screening.jsonl`
    is never exported (see release/export.py's module docstring, rule 1);
    CC BY-NC-ND reviews are withheld from a bundle's gold and summarized in
    EXCLUDED_ND.jsonl instead (rule 2). Fails loudly (rule 4) if the corpus
    manifest or any gold file is missing or empty for a requested tier --
    never writes a partial or empty bundle. With --nd-only and a single
    tier, export only ND reviews under <out>/<tier>-nd/ with restricted
    terms and no license grant."""
    from cochrane_bench.paths import release_root, resolve_tiers
    from cochrane_bench.release.export import export_release

    _require_settings(need_network=False)
    if nd_only and tier not in ("cc-by", "cc-by-nc"):
        console.print("[red]error:[/red] --nd-only requires --tier cc-by or cc-by-nc")
        raise typer.Exit(code=1)
    out_dir = out if out is not None else release_root()
    table = Table(title="export-release")
    table.add_column("tier")
    table.add_column("task1", justify="right")
    table.add_column("task2", justify="right")
    table.add_column("task3", justify="right")
    table.add_column("numeric rows", justify="right")
    table.add_column("RoB rows", justify="right")
    table.add_column("benchmark reviews", justify="right")
    table.add_column("withheld (ND)", justify="right")
    table.add_column("bundle dir")
    for t in resolve_tiers(tier):
        try:
            result = export_release(t, out_dir, nd_only=nd_only)
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[red]error:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        counts = result["counts"]
        table.add_row(
            t,
            str(counts["task1"]),
            str(counts["task2"]),
            str(counts["task3"]),
            str(counts["task3_numeric"]),
            str(counts["task3_rob"]),
            str(counts["search_screen_benchmark"]),
            str(len(result["withheld_nd"])),
            result["bundle_dir"],
        )
    console.print(table)


@app.command("verify-release")
def verify_release_cmd(
    bundle: Path = typer.Option(
        ..., "--bundle", help="release bundle dir (the <out>/<tier>/ dir written by export-release)"
    ),
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier, not 'all' -- a bundle dir is always one tier's)"),
) -> None:
    """Offline: recompute file + per-record hashes from the LOCAL gold and
    compare against a release bundle's CHECKSUMS.json. Exits non-zero on any
    mismatch/extra/missing (a `missing` pmcid is a failure -- the local gold
    does not cover what the bundle claims; a `missing_withheld_nd` pmcid is
    NOT a failure -- it just means this ND review hasn't been rebuilt
    locally, see release/export.py's `verify_release` docstring) so it can
    gate a release. Run `export-release` first (on this machine or another)
    to produce the bundle being checked. ND-only bundles compare only
    manifest-ND local rows and fail on any non-ND checksum key or bundled row."""
    from cochrane_bench.paths import VALID_TIERS
    from cochrane_bench.release.export import verify_release

    _require_settings(need_network=False)
    if tier not in VALID_TIERS:
        console.print(f"[red]error:[/red] --tier must be cc-by or cc-by-nc (got {tier!r})")
        raise typer.Exit(code=1)

    result = verify_release(bundle, tier)
    if result["nd_only"]:
        console.print("ND-only restricted bundle")

    table = Table(title=f"verify-release — {tier}")
    table.add_column("task")
    table.add_column("matched", justify="right")
    table.add_column("mismatched", justify="right")
    table.add_column("missing", justify="right")
    table.add_column("missing (ND, ok)", justify="right")
    table.add_column("extra", justify="right")
    table.add_column("non_nd", justify="right")
    table.add_column("nd_present", justify="right")
    ok = True
    for task_key, res in result["tasks"].items():
        table.add_row(
            task_key,
            str(len(res["matched"])),
            str(len(res["mismatched"])),
            str(len(res["missing"])),
            str(len(res["missing_withheld_nd"])),
            str(len(res["extra"])),
            str(len(res["non_nd"])),
            str(len(res.get("nd_present", []))),
        )
        if (res["mismatched"] or res["extra"] or res["missing"] or res["non_nd"]
                or res.get("nd_present")):
            ok = False
    console.print(table)
    for task_key, res in result["tasks"].items():
        if res["mismatched"]:
            console.print(f"[red]{task_key} mismatched:[/red] {res['mismatched']}")
        if res["missing"]:
            console.print(
                f"[red]{task_key} missing (not covered by local gold):[/red] {res['missing']}"
            )
        if res["non_nd"]:
            console.print(f"[red]{task_key} non_nd:[/red] {res['non_nd']}")
        if res.get("nd_present"):
            console.print(f"[red]{task_key} nd_present:[/red] {res['nd_present']}")
        if res["extra"]:
            console.print(f"[yellow]{task_key} extra (local-only):[/yellow] {res['extra']}")

    file_problems = {p: r["status"] for p, r in result["files"].items() if r["status"] != "matched"}
    if file_problems:
        ok = False
        console.print(f"[red]file integrity problems:[/red] {file_problems}")

    if not ok:
        raise typer.Exit(code=1)
    console.print("[green]verify-release: OK[/green]")


@app.command()
def version() -> None:
    """Print the package version."""
    from cochrane_bench import __version__

    console.print(__version__)




@app.command("link-screening-fulltexts")
def link_screening_fulltexts_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    refresh: bool = typer.Option(False, help="Refresh cached S3 report metadata"),
) -> None:
    """Resume screening PMID/PMC OA report lookup."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.screening_fulltext import link_screening_fulltexts

    settings = _require_settings()
    failed = False
    for t in resolve_tiers(tier):
        counts = link_screening_fulltexts(t, settings, refresh=refresh)
        _numeric_table("link-screening-fulltexts", t, counts)
        failed = failed or counts.failed > 0
    if failed:
        raise typer.Exit(code=1)


@app.command("fetch-screening-fulltexts")
def fetch_screening_fulltexts_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
) -> None:
    """Resume MD5-verified OA screening XML downloads."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.screening_fulltext import fetch_screening_fulltexts

    settings = _require_settings()
    failed = False
    for t in resolve_tiers(tier):
        counts = fetch_screening_fulltexts(t, settings)
        _numeric_table("fetch-screening-fulltexts", t, counts)
        failed = failed or counts.failed > 0
    if failed:
        raise typer.Exit(code=1)


@app.command("build-screening-fulltext-gold")
def build_screening_fulltext_gold_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    min_records: int = typer.Option(
        MIN_RECORDS_PER_REVIEW, help="Leave out reviews with fewer kept records",
    ),
) -> None:
    """Build the locally verified OA screening population offline."""
    from cochrane_bench.paths import resolve_tiers
    from cochrane_bench.tasks.screening_fulltext import build_screening_fulltext_gold

    _require_settings(need_network=False)
    failed = False
    for t in resolve_tiers(tier):
        counts = build_screening_fulltext_gold(t, min_records_per_review=min_records)
        _numeric_table("build-screening-fulltext-gold", t, counts)
        failed = failed or bool(counts["missing_or_mismatched_xml_pmids"] or counts["absent_link_cache_pmids"])
    if failed:
        raise typer.Exit(code=1)


@app.command("emit-task2-fulltext-prompts")
def emit_task2_fulltext_prompts_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    system: str = typer.Option(..., help="baseline system name (path segment only)"),
    limit: Optional[int] = typer.Option(None, help="emit at most N new reviews per tier"),
) -> None:
    """Freeze screening inputs and emit one full-text prompt per record."""
    from cochrane_bench.baseline.fulltext_batch import emit_task2_fulltext_prompts
    from cochrane_bench.paths import resolve_tiers

    _require_settings(need_network=False)
    for t in resolve_tiers(tier):
        console.print(f"{t}/{system}: {emit_task2_fulltext_prompts(t, system, limit=limit)}")


@app.command("ingest-task2-fulltext-responses")
def ingest_task2_fulltext_responses_cmd(
    tier: str = typer.Option("all", help="cc-by | cc-by-nc | all"),
    system: str = typer.Option(..., help="baseline system name (path segment only)"),
) -> None:
    """Ingest complete per-record response sets into review predictions."""
    from cochrane_bench.baseline.fulltext_batch import ingest_task2_fulltext_responses
    from cochrane_bench.paths import resolve_tiers

    _require_settings(need_network=False)
    for t in resolve_tiers(tier):
        console.print(f"{t}/{system}: {ingest_task2_fulltext_responses(t, system)}")


@app.command("compare-screening-fulltext")
def compare_screening_fulltext_cmd(
    tier: str = typer.Option(..., help="cc-by | cc-by-nc (single tier)"),
    abstract_system: str = typer.Option(..., help="abstract-only task2_review system"),
    fulltext_system: str = typer.Option(..., help="full-text screening system"),
    out: Optional[Path] = typer.Option(None, help="comparison JSON output path"),
) -> None:
    """Score and compare abstract and full-text predictions on the OA population."""
    from cochrane_bench.eval.screening_fulltext_compare import compare_screening_fulltext
    from cochrane_bench.paths import predictions_path, tier_paths
    from cochrane_bench.tasks.screening_fulltext import SCREENING_OA_GOLD_FILE

    _require_settings(need_network=False)
    paths = tier_paths(tier)
    abstract = predictions_path(tier, abstract_system, "task2_review")
    fulltext = predictions_path(tier, fulltext_system, "task2_fulltext_oa")
    out = out or paths["reports"] / f"screening_fulltext_compare_{abstract_system}_vs_{fulltext_system}.json"
    compare_screening_fulltext(abstract, fulltext, paths["gold"] / SCREENING_OA_GOLD_FILE, out)
    console.print(f"Wrote {out}")


if __name__ == "__main__":
    app()
