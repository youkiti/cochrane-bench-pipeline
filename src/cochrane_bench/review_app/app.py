"""FastAPI app for the human-review UI: gold validation + PMID adjudication.

A local, single-user tool with two pages:

- ``/`` -- Task B gold validation (issue #13): compare each review's
  source/parsed text against its gold, recording an OK / needs_fix / unsure
  verdict per task. See ``docs/HANDOFF.md`` (section "タスクB") for the full
  spec and design tokens.
- ``/adjudication`` -- issue #17's study-level PMID adjudication: work
  through the machine-built queue (``task2_adjudication_queue.jsonl``) study
  by study, confirming candidate PMIDs into the curated ledger
  (``task2_adjudication_ledger.jsonl``) or rejecting one as not being this
  study into ``task2_candidate_rejection.jsonl``, paste-check PMIDs for
  pending studies with no candidates, and -- once every known candidate is
  exhausted -- close the STUDY ITSELF (``no_verified_pmid``/``ambiguous``/
  ``insufficient_metadata``) into ``task2_study_closure.jsonl``. See
  ``review_app/adjudication.py`` and ``tasks/task2_study_status.py``.

``create_app(tier, ...)`` is a factory (not a module-level singleton) so tests
can build one against a scratch ``COCHRANE_BENCH_DATA_ROOT`` and drive it with
FastAPI's ``TestClient`` -- no live server, no network (the one deliberate
exception: ``/api/adjudication/pmid_preview?live=1`` EFetches a single pasted
PMID on explicit request).

Safety: the CLI (`cochrane-bench review-ui`) binds this app to 127.0.0.1 only.
This module never itself decides the bind address, but nothing here renders
or forwards data anywhere except back to the localhost caller.
"""

from __future__ import annotations

import datetime as _dt
import re
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from cochrane_bench.corpus.manifest import read_jsonl
from cochrane_bench.eval.audit_worklist import annotate_reviewed, build_worklist
from cochrane_bench.eval.gold_review import (
    load_verdict,
    merge_verdict,
    save_verdict,
    verdict_path,
)
from cochrane_bench.hashing import record_sha256
from cochrane_bench.paths import tier_paths
from cochrane_bench.review_app import adjudication as adj
from cochrane_bench.schemas import (
    ArticleRecord,
    GoldReviewVerdict,
    RetractRequest,
    ReviewDocument,
    StudyCloseRetractRequest,
    Task1Gold,
    Task2AdjudicationLedgerEntry,
    Task2AdjudicationQueueRow,
    Task2CandidateRejection,
    Task2Gold,
    Task2StudyClosure,
    Task3Gold,
)
from cochrane_bench.tasks.build_gold import GOLD_FILES
from cochrane_bench.tasks.process_study_worklist import MACHINE_RESOLVED_STATES
from cochrane_bench.tasks.task2_adjudication_ledger import (
    append_ledger_entry,
    load_ledger_entries,
    write_ledger_entries,
)
from cochrane_bench.tasks.task2_candidate_rejection import (
    append_rejection,
    load_rejections,
    write_rejections,
)
from cochrane_bench.tasks.task2_study_closure import (
    append_closure,
    load_closures,
    write_closures,
)
from cochrane_bench.tasks.task2_study_status import effective_study_status

STATIC_DIR = Path(__file__).parent / "static"

# Guards every read-modify-write of ALL THREE of a tier's human-adjudication
# record files: the ledger (task2_adjudication_ledger.jsonl), the candidate
# rejections (task2_candidate_rejection.jsonl), and the study closures
# (task2_study_closure.jsonl). FastAPI runs sync endpoints concurrently on a
# threadpool, and post_adjudication_retract/post_adjudication_reject_retract/
# post_adjudication_close_retract each do a full load -> filter -> atomic
# rewrite of their own file while post_adjudication_verdict/
# post_adjudication_reject/post_adjudication_close append to theirs --
# without a shared lock, a retract's load can snapshot its file BEFORE a
# concurrent append lands, then its rewrite clobbers that just-appended row
# (a classic lost update). A second, independent reason one lock has to
# cover all three files: each of the three "write a verdict" endpoints
# checks the OTHER files for a conflicting row before writing its own (409
# if one already exists there) -- that check reads other files while
# (potentially) writing its own, so all three files need to be stable
# TOGETHER for the whole operation, not just individually. One process-wide
# lock, not per-tier and not a separate lock per file, keeps this simple;
# the adjudication UI is a local single-user tool, so contention is not a
# concern.
_ledger_write_lock = threading.Lock()

# Guards every read-modify-write of a review's Task B verdict file
# (gold_review/{pmcid}.json), the same shape of risk _ledger_write_lock
# guards for the adjudication ledger above: post_verdict does a full
# load_verdict -> merge_verdict -> save_verdict, and the new per-task DELETE
# endpoint (delete_verdict_task) does load -> filter -> save/unlink. Without
# a shared lock, two concurrent requests for the SAME pmcid (FastAPI runs
# sync endpoints on a threadpool) can each snapshot the same on-disk verdict
# before either writes, and the second write then clobbers the first's task
# judgements -- a lost update, exactly what merge_verdict's whole
# carry-over-untouched-tasks design exists to prevent, except this time the
# race is between two REQUESTS rather than between "posted" and "existing"
# within one request. One process-wide lock, not per-pmcid, keeps this
# simple; the review app is a local single-user tool, so contention is not a
# concern.
_verdict_write_lock = threading.Lock()

# Syntactic check only (a PMCID is "PMC" + digits -- see schemas.py's
# ArticleRecord/OaRecord etc., which all comment the same "PMC12994130"
# shape) -- mirrors review_app/adjudication.py's `_PMID_RE`/`is_valid_pmid`
# in spirit. Guards the two endpoints that turn a URL PATH SEGMENT into a
# filesystem path via `verdict_path`/`load_verdict`/`save_verdict`
# (post_verdict, delete_verdict_task): unlike every OTHER pmcid this app
# reads (worklist entries, gold rows -- all sourced from files this process
# itself wrote), a path segment is attacker/typo-controlled input, and
# `delete_verdict_task` in particular calls `.unlink()` on the path it
# builds from it. `.fullmatch`, not `.match`: `$` in the pattern matches
# just before a trailing newline, so `.match("PMC1\n")` would be True even
# though "PMC1\n" is not a bare PMCID.
_PMCID_RE = re.compile(r"^PMC[0-9]+$")


def _require_valid_pmcid(pmcid: str) -> None:
    """Raise 400 for a syntactically invalid pmcid -- shared by every
    endpoint that builds a verdict-file path from a URL path segment
    (post_verdict, delete_verdict_task), so the guard can't drift between
    the two."""
    if not _PMCID_RE.fullmatch(pmcid):
        raise HTTPException(status_code=400, detail=f"invalid pmcid {pmcid!r}")


def _load_review(tier: str, pmcid: str) -> Optional[ReviewDocument]:
    path = tier_paths(tier)["parsed"] / f"{pmcid}.json"
    if not path.exists():
        return None
    return ReviewDocument.model_validate_json(path.read_text(encoding="utf-8"))


def _load_gold_models(
    tier: str, pmcid: str
) -> dict[str, Optional[Task1Gold | Task2Gold | Task3Gold]]:
    """The three (possibly-missing) gold rows for one review -- one linear
    scan per gold file, each read exactly once per call. Both
    :func:`_find_gold` (the review endpoint's display dict) and
    ``post_verdict`` (per-task ``gold_hash`` provenance) go through this
    single loader so a request never re-reads the same gold file twice for
    the same review.
    """
    gold_dir = tier_paths(tier)["gold"]
    task1 = next(
        (g for g in read_jsonl(gold_dir / GOLD_FILES["task1"], Task1Gold) if g.pmcid == pmcid),
        None,
    )
    task2 = next(
        (g for g in read_jsonl(gold_dir / GOLD_FILES["task2"], Task2Gold) if g.pmcid == pmcid),
        None,
    )
    task3 = next(
        (g for g in read_jsonl(gold_dir / GOLD_FILES["task3"], Task3Gold) if g.pmcid == pmcid),
        None,
    )
    return {"task1": task1, "task2": task2, "task3": task3}


def _gold_hashes_from_models(
    models: dict[str, Optional[Task1Gold | Task2Gold | Task3Gold]]
) -> dict[str, str]:
    """task -> sha256, for every task in ``models`` that has a gold row.

    Hashes the model's OWN ``model_dump(mode="json")`` directly via
    :func:`record_sha256` -- deliberately NOT :func:`_find_gold`'s display
    dict, which adds a derived ``excluded_reason_coverage`` field to task2
    that was never actually written to ``gold/task2.jsonl``. Hashing that
    derived dict would produce a hash a local gold rebuild could never
    reproduce, since it hashes something that isn't in the gold file.
    """
    return {
        task: record_sha256(model.model_dump(mode="json"))
        for task, model in models.items()
        if model is not None
    }


def _find_gold(models: dict[str, Optional[Task1Gold | Task2Gold | Task3Gold]]) -> dict:
    """The review endpoint's display dict, built from an already-loaded
    ``models`` dict (see :func:`_load_gold_models`) rather than loading gold
    itself -- ``get_review`` needs the same ``models`` dict a second time
    (for :func:`_gold_hashes_from_models`), and gold is otherwise a
    three-file linear scan per request; loading it once and passing it to
    both callers avoids reading the same gold files twice for one request.
    """
    task1, task2, task3 = models["task1"], models["task2"], models["task3"]
    task2_dict = task2.model_dump() if task2 else None
    if task2_dict is not None:
        if task2.excluded_pmids:
            reasoned_pmids = {p for r in task2.excluded_reasons for p in r.pmids}
            covered = sum(1 for p in task2.excluded_pmids if p in reasoned_pmids)
            task2_dict["excluded_reason_coverage"] = covered / len(task2.excluded_pmids)
        else:
            task2_dict["excluded_reason_coverage"] = None

    return {
        "task1": task1.model_dump() if task1 else None,
        "task2": task2_dict,
        "task3": task3.model_dump() if task3 else None,
    }


def create_app(tier: str, sample_green: int = 10, seed: int = 0) -> FastAPI:
    """Build the review app bound to a single tier.

    ``tier`` is fixed for the lifetime of the app instance (never taken from
    request input) so a running server can't be tricked into reading/writing
    the other tier's directory.
    """
    if tier not in ("cc-by", "cc-by-nc"):
        raise ValueError(f"tier must be 'cc-by' or 'cc-by-nc', got {tier!r}")

    app = FastAPI(title="Cochrane-bench gold review", description=f"tier={tier}")

    @app.middleware("http")
    async def revalidate_static_files(request, call_next):
        response = await call_next(request)
        # Edited static files must reach the browser without a hard reload.
        if request.url.path in ("/", "/adjudication") or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/worklist")
    def get_worklist() -> dict:
        entries, dropped_green_count = build_worklist(tier, sample_green, seed)
        annotate_reviewed(entries, tier)
        today = _dt.datetime.now().astimezone().date()
        today_completed = set()
        for entry in entries:
            if entry.validation_state != "complete":
                continue
            verdict = load_verdict(tier, entry.pmcid)
            if verdict is None:
                continue
            for task_verdict in verdict.verdicts:
                if task_verdict.reviewer.startswith("machine:"):
                    continue
                timestamp = task_verdict.reviewed_at or verdict.reviewed_at
                try:
                    reviewed_date = _dt.datetime.fromisoformat(timestamp).astimezone().date()
                except (ValueError, OverflowError, OSError):
                    continue
                if reviewed_date == today:
                    today_completed.add(entry.pmcid)
                    break
        return {
            "tier": tier,
            "sample_green": sample_green,
            "seed": seed,
            "total_count": len(entries),
            "reviewed_count": sum(1 for e in entries if e.reviewed),
            "dropped_green_count": dropped_green_count,
            "today_completed_pmcids": sorted(today_completed),
            "today_date": today.isoformat(),
            "entries": [e.model_dump() for e in entries],
        }

    @app.get("/api/review/{pmcid}")
    def get_review(pmcid: str) -> dict:
        review = _load_review(tier, pmcid)
        if review is None:
            raise HTTPException(status_code=404, detail=f"no parsed review for {pmcid!r} in tier {tier!r}")
        existing = load_verdict(tier, pmcid)
        models = _load_gold_models(tier, pmcid)
        return {
            "review": review.model_dump(),
            "gold": _find_gold(models),
            # task -> sha256 of the gold CURRENTLY on disk, for every task
            # that has gold right now (a task with no gold is simply absent
            # -- same convention as _gold_hashes_from_models itself). The
            # client is expected to read this back into each TaskVerdict it
            # later POSTs as that task's `gold_hash` DECLARATION ("this is
            # what I actually had on screen when I judged it") -- see
            # post_verdict below for how that declaration gets verified
            # against the (possibly different, if gold was rebuilt in the
            # meantime) hash at save time.
            "gold_hashes": _gold_hashes_from_models(models),
            "source_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
            "existing_verdict": existing.model_dump() if existing else None,
        }

    @app.post("/api/verdict/{pmcid}")
    def post_verdict(pmcid: str, verdict: GoldReviewVerdict) -> dict:
        _require_valid_pmcid(pmcid)
        if verdict.pmcid != pmcid:
            raise HTTPException(
                status_code=400,
                detail=f"body pmcid {verdict.pmcid!r} does not match path pmcid {pmcid!r}",
            )
        if verdict.tier != tier:
            raise HTTPException(
                status_code=400,
                detail=f"this app is bound to tier {tier!r}, got verdict.tier={verdict.tier!r}",
            )
        if not verdict.reviewer.strip():
            # Mirrors post_adjudication_verdict's adjudicated_by guard below --
            # a verdict with no named reviewer is unattributable forever once
            # written (there is no later step that fills this in), so it must
            # never reach save_verdict. The client (app.js's saveVerdicts)
            # already checks this before POSTing so a user normally never
            # hits this 400, but the server is the actual source of truth.
            raise HTTPException(
                status_code=400, detail="reviewer must name the human validator"
            )
        if not verdict.verdicts:
            # An empty `verdicts` list must never reach save_verdict:
            # verdict_state() returns "complete" when both required_tasks
            # AND judged_tasks are empty (its own docstring says so), so a
            # saved-but-empty verdict file would read as a fully validated
            # review with zero human judgement in it, and
            # `annotate_reviewed`/`reviewed_count` would count it. Mirrors
            # the empty-reviewer guard above: reject at the boundary rather
            # than persist something meaningless.
            raise HTTPException(status_code=400, detail="verdicts must not be empty")

        # The whole read-modify-write -- gold_hash verification, merge, and
        # save -- happens under _verdict_write_lock (see that lock's own
        # comment): without it, two concurrent saves for the same pmcid can
        # each pass the gold_hash check against a stale snapshot, then race
        # to write, and the loser's write silently clobbers the winner's.
        with _verdict_write_lock:
            gold_hashes = _gold_hashes_from_models(_load_gold_models(tier, pmcid))
            # gold_hash is now a CLIENT DECLARATION ("this is the gold I
            # actually judged against"), not a value the server silently
            # overwrites -- see TaskVerdict.gold_hash's docstring. Verify
            # every posted task's declaration against the CURRENT on-disk
            # hash and reject the WHOLE save (all-or-nothing, nothing
            # written) if even one disagrees: a mismatch means the gold was
            # rebuilt/edited after the human loaded this review, so saving
            # anyway would record "verified against current gold" for a
            # gold nobody actually looked at -- precisely the hole this
            # provenance feature exists to close.
            mismatched = sorted(
                v.task for v in verdict.verdicts if v.gold_hash != gold_hashes.get(v.task, "")
            )
            if mismatched:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "message": (
                            "gold has changed since this review was loaded for "
                            f"task(s) {', '.join(mismatched)} -- reload the review "
                            "and re-judge before saving; nothing was saved."
                        ),
                        "tasks": mismatched,
                    },
                )
            # One timestamp for this whole save, passed into BOTH
            # merge_verdict (per-task reviewed_at, for tasks judged this
            # save) and save_verdict (the file-level reviewed_at) so they
            # always agree about when this exact save happened -- see
            # merge_verdict's docstring.
            reviewed_at = _dt.datetime.now(_dt.timezone.utc).isoformat()
            existing = load_verdict(tier, pmcid)
            merged = merge_verdict(existing, verdict, gold_hashes, reviewed_at=reviewed_at)
            saved = save_verdict(merged, reviewed_at=reviewed_at)
        return {"saved": True, "verdict": saved.model_dump()}

    @app.delete("/api/verdict/{pmcid}/{task}")
    def delete_verdict_task(pmcid: str, task: str) -> dict:
        """The orphaned-verdict escape hatch (issue #13 follow-on): a task
        whose gold has been dropped entirely can never become "complete"
        again by re-judging (there's nothing to judge against, and
        merge_verdict/post_verdict would just write gold_hash="" and
        classify_verdict_tasks would call it "orphaned" again), so a review
        with such a task stuck in its verdict file can never leave
        ``stale_reviews``. This endpoint removes exactly that one task's
        verdict so the review can reach ``complete`` again on its remaining
        (still-live) tasks.

        Deliberately NOT a general-purpose verdict eraser: a task whose gold
        still exists must be RE-JUDGED (POST), never deleted -- see the 400
        guard below. Locked the same as post_verdict's read-modify-write
        (see _verdict_write_lock's comment) since this is exactly the same
        load -> modify -> save shape, racing against the same concurrent
        POSTs.
        """
        _require_valid_pmcid(pmcid)
        with _verdict_write_lock:
            existing = load_verdict(tier, pmcid)
            if existing is None:
                raise HTTPException(
                    status_code=404, detail=f"no verdict file for {pmcid!r} in tier {tier!r}"
                )
            by_task = {v.task: v for v in existing.verdicts}
            if task not in by_task:
                raise HTTPException(
                    status_code=404,
                    detail=f"no verdict for task {task!r} in {pmcid!r}'s verdict file",
                )
            gold_hashes = _gold_hashes_from_models(_load_gold_models(tier, pmcid))
            if task in gold_hashes:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"task {task!r} currently has gold -- re-judge it instead "
                        "of deleting; delete only removes verdicts that are "
                        "orphaned (no gold left to judge against at all)"
                    ),
                )
            remaining = [v for v in existing.verdicts if v.task != task]
            if not remaining:
                # No task verdicts left in this file at all -- remove the
                # file itself rather than leave an empty-`verdicts` file
                # behind (see post_verdict's empty-verdicts guard: such a
                # file must never exist, or annotate_reviewed/
                # gold_review_report would need to special-case it forever).
                verdict_path(tier, pmcid).unlink()
                return {"deleted": True, "verdict": None}
            updated = existing.model_copy(update={"verdicts": remaining})
            saved = save_verdict(updated)
        return {"deleted": True, "verdict": saved.model_dump()}

    # ------------------------------------------------------------------
    # Adjudication mode (issue #17) -- see review_app/adjudication.py.
    # ------------------------------------------------------------------
    # pmid -> ArticleRecord, loaded lazily on first use and shared for the
    # app's lifetime. The on-disk cache is append-only and entries are never
    # invalidated (paths.py), so within-session staleness is not a concern;
    # records this app itself live-fetches are added to both dict and file.
    #
    # Lock-guarded double-checked init: FastAPI runs sync endpoints
    # concurrently on a threadpool, so an unguarded check-then-act ("is
    # record_cache None? if so, build it") lets two first requests both
    # parse the full multi-MB cache file, and last-wins assignment can then
    # discard a record the OTHER thread's concurrent live-fetch already
    # added. A plain closure variable (not a dict-as-cell) is enough here --
    # `nonlocal` gives the same "lazily-initialized single slot" shape
    # without an arbitrary string key.
    record_cache: Optional[dict[str, ArticleRecord]] = None
    record_cache_init_lock = threading.Lock()

    def _record_cache() -> dict[str, ArticleRecord]:
        nonlocal record_cache
        if record_cache is None:
            with record_cache_init_lock:
                if record_cache is None:
                    record_cache = adj.load_record_cache(tier)
        return record_cache

    def _require_study(pmcid: str, kind: str, study_id: str):
        entry = adj.find_worklist_entry(tier, pmcid, kind, study_id)
        if entry is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"study ({pmcid!r}, {kind!r}, {study_id!r}) is not in tier "
                    f"{tier!r}'s frozen worklist -- run build-task2-study-worklist?"
                ),
            )
        return entry

    def _study_key_matches(row, pmcid: str, kind: str, study_id: str) -> bool:
        """Shared ``(pmcid, kind, study_id)`` identity check -- every
        ledger/rejection/closure row carries these three fields under the
        same names, so one helper covers all three files' filtering rather
        than repeating the same three-way ``and`` at each call site."""
        return row.pmcid == pmcid and row.kind == kind and row.study_id == study_id

    def _require_no_closure(pmcid: str, kind: str, study_id: str) -> None:
        """Freeze guard shared by ``/verdict``, ``/reject`` and
        ``/reject/retract``: while a study is closed
        (``task2_study_closure.jsonl``), none of the three candidate-level
        writers may touch it -- retracting a rejection out from under a
        ``no_verified_pmid`` closure would silently invalidate the premise
        that closure was written on (see ``Task2StudyClosure``'s and
        ``post_adjudication_close``'s own docstrings), and confirming/
        rejecting a candidate for an already-closed study is exactly the
        "study is not actually settled" case ``post_adjudication_close``'s
        own guards exist to prevent. MUST be called from inside
        ``_ledger_write_lock`` (see that lock's comment) so the check and
        the write it guards happen atomically. Must be called BEFORE any
        write in the caller -- raises, writes nothing itself."""
        if any(_study_key_matches(c, pmcid, kind, study_id) for c in load_closures(tier)):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"study ({pmcid!r}, {kind!r}, {study_id!r}) is closed -- retract the "
                    "closure (POST /api/adjudication/close/retract) before writing a "
                    "candidate-level verdict for it."
                ),
            )

    @app.get("/adjudication")
    def adjudication_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "adjudication.html")

    @app.get("/api/adjudication/worklist")
    def get_adjudication_worklist() -> dict:
        return adj.build_adjudication_worklist(tier)

    @app.get("/api/adjudication/study")
    def get_adjudication_study(pmcid: str, kind: str, study_id: str) -> dict:
        detail = adj.study_detail(tier, pmcid, kind, study_id)
        if detail is None:
            raise HTTPException(
                status_code=404,
                detail=f"study ({pmcid!r}, {kind!r}, {study_id!r}) not in tier {tier!r}'s worklist",
            )
        return detail

    @app.post("/api/adjudication/verdict")
    def post_adjudication_verdict(entry: Task2AdjudicationLedgerEntry) -> dict:
        if entry.tier != tier:
            raise HTTPException(
                status_code=400,
                detail=f"this app is bound to tier {tier!r}, got entry.tier={entry.tier!r}",
            )
        if entry.pmid != entry.pmid.strip():
            # In practice entry.pmid's own schema pattern
            # (Task2AdjudicationLedgerEntry, schemas.py) already rejects any
            # leading/trailing whitespace via a 422 before FastAPI ever calls
            # this handler -- kept explicit (never silently normalized) so
            # the rule still holds if that pattern is ever loosened.
            raise HTTPException(
                status_code=400,
                detail=f"pmid must not have leading/trailing whitespace: {entry.pmid!r}",
            )
        if not adj.is_valid_pmid(entry.pmid):
            raise HTTPException(status_code=400, detail=f"invalid PMID {entry.pmid!r}")
        if not entry.adjudicated_by.strip():
            raise HTTPException(
                status_code=400, detail="adjudicated_by must name the human adjudicator"
            )
        _require_study(entry.pmcid, entry.kind, entry.study_id)
        # append_ledger_entry is the write chokepoint: it stamps a blank
        # adjudicated_on itself now (not this endpoint) and returns the
        # entry it actually wrote, so the response reflects the stamped
        # value. Locked against a concurrent retract's load-filter-rewrite
        # (see _ledger_write_lock) -- which now also covers the conflict
        # check just below.
        with _ledger_write_lock:
            # Frozen while this study is closed -- see _require_no_closure's
            # own docstring. Checked first so a closed study is refused
            # before the (cheaper but less informative) rejection-conflict
            # check below.
            _require_no_closure(entry.pmcid, entry.kind, entry.study_id)
            # Symmetric to post_adjudication_reject's own ledger check: a
            # human must retract a standing rejection of this exact
            # candidate before confirming it, rather than this endpoint
            # silently overriding that earlier call. Nothing is written on
            # this path.
            existing_rejections = load_rejections(tier)
            if any(
                r.pmcid == entry.pmcid
                and r.kind == entry.kind
                and r.study_id == entry.study_id
                and r.pmid == entry.pmid
                for r in existing_rejections
            ):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"PMID {entry.pmid!r} has already been rejected for this "
                        "study -- retract that rejection "
                        "(POST /api/adjudication/reject/retract) before confirming it."
                    ),
                )
            entry = append_ledger_entry(tier, entry)
        return {"saved": True, "entry": entry.model_dump()}

    @app.post("/api/adjudication/retract")
    def post_adjudication_retract(req: RetractRequest) -> dict:
        # Atomic full rewrite minus the one identity -- the ledger's own
        # last-wins dedupe cannot express a removal, so this is the one
        # place write_ledger_entries' compaction role is exercised. Locked
        # against a concurrent verdict append (see _ledger_write_lock) --
        # without it, this load could snapshot the file before that append
        # lands, and this rewrite would then clobber the just-appended row.
        with _ledger_write_lock:
            entries = load_ledger_entries(tier)
            kept = [
                e
                for e in entries
                if not (
                    e.pmcid == req.pmcid
                    and e.kind == req.kind
                    and e.study_id == req.study_id
                    and e.pmid == req.pmid
                )
            ]
            removed = len(entries) - len(kept)
            if removed:
                write_ledger_entries(tier, kept)
        return {"removed": removed}

    @app.post("/api/adjudication/reject")
    def post_adjudication_reject(entry: Task2CandidateRejection) -> dict:
        if entry.tier != tier:
            raise HTTPException(
                status_code=400,
                detail=f"this app is bound to tier {tier!r}, got entry.tier={entry.tier!r}",
            )
        if entry.pmid != entry.pmid.strip():
            # Mirrors post_adjudication_verdict's identical guard just
            # above: Task2CandidateRejection.pmid's own schema pattern
            # already rejects any leading/trailing whitespace via a 422
            # before FastAPI ever calls this handler -- kept explicit so
            # the rule still holds if that pattern is ever loosened.
            raise HTTPException(
                status_code=400,
                detail=f"pmid must not have leading/trailing whitespace: {entry.pmid!r}",
            )
        if not adj.is_valid_pmid(entry.pmid):
            raise HTTPException(status_code=400, detail=f"invalid PMID {entry.pmid!r}")
        if not entry.adjudicated_by.strip():
            raise HTTPException(
                status_code=400, detail="adjudicated_by must name the human adjudicator"
            )
        _require_study(entry.pmcid, entry.kind, entry.study_id)
        # append_rejection is the write chokepoint (mirrors
        # append_ledger_entry): it stamps a blank adjudicated_on itself.
        # Locked against a concurrent reject/retract's load-filter-rewrite
        # AND against post_adjudication_verdict (see _ledger_write_lock).
        with _ledger_write_lock:
            # Frozen while this study is closed -- see _require_no_closure's
            # own docstring.
            _require_no_closure(entry.pmcid, entry.kind, entry.study_id)
            # Symmetric to post_adjudication_verdict's rejection check
            # above: a human must retract a standing ledger confirmation of
            # this exact candidate before rejecting it. Nothing is written
            # on this path.
            existing_ledger = load_ledger_entries(tier)
            if any(
                e.pmcid == entry.pmcid
                and e.kind == entry.kind
                and e.study_id == entry.study_id
                and e.pmid == entry.pmid
                for e in existing_ledger
            ):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"PMID {entry.pmid!r} is already confirmed in the ledger for "
                        "this study -- retract that confirmation "
                        "(POST /api/adjudication/retract) before rejecting it."
                    ),
                )
            entry = append_rejection(tier, entry)
        return {"saved": True, "entry": entry.model_dump()}

    @app.post("/api/adjudication/reject/retract")
    def post_adjudication_reject_retract(req: RetractRequest) -> dict:
        # Same load -> filter -> atomic rewrite shape as
        # post_adjudication_retract, against the rejection file instead of
        # the ledger; reuses RetractRequest (pmcid/kind/study_id/pmid is
        # the same identity in both files) rather than a near-duplicate
        # schema. Locked for the same reason as post_adjudication_retract
        # (see _ledger_write_lock).
        with _ledger_write_lock:
            # Frozen while this study is closed -- see _require_no_closure's
            # own docstring: retracting a rejection out from under a
            # no_verified_pmid closure would invalidate the premise that
            # closure was written on (every known candidate was rejected).
            _require_no_closure(req.pmcid, req.kind, req.study_id)
            entries = load_rejections(tier)
            kept = [
                e
                for e in entries
                if not (
                    e.pmcid == req.pmcid
                    and e.kind == req.kind
                    and e.study_id == req.study_id
                    and e.pmid == req.pmid
                )
            ]
            removed = len(entries) - len(kept)
            if removed:
                write_rejections(tier, kept)
        return {"removed": removed}

    @app.post("/api/adjudication/close")
    def post_adjudication_close(entry: Task2StudyClosure) -> dict:
        """Issue #17's study-level terminal determination (see
        ``schemas.Task2StudyClosure``): a human closes a WHOLE study out of
        the queue once no viable PMID is going to be found (or none can be
        judged). PMID-free by construction (the schema itself carries no
        ``pmid`` field), so this endpoint's own guards are about the STUDY,
        not any one candidate:

        - 400: bad tier / blank ``adjudicated_by`` (same shape as
          ``post_adjudication_verdict``/``post_adjudication_reject``).
        - 404: the study is not in this tier's frozen worklist
          (``_require_study``).
        - 409: the study already has a ledger confirmation -- retract it
          first (a confirmed study is never "unresolved").
        - 409: the study is already closed -- retract the existing closure
          first (no silent overwrite; also makes a retried POST idempotent
          rather than double-writing).
        - 409: the frozen worklist row is already machine-resolved
          (``entry.state in MACHINE_RESOLVED_STATES``) or already carries a
          ``verified_pmids`` entry -- a study with a verified PMID is not an
          "unresolved" study to close.
        - 409, ``reason == "no_verified_pmid"`` ONLY: at least one queue
          edge for this study has neither a ledger row nor a rejection row
          covering its candidate PMID -- "close out every KNOWN candidate
          first". Deliberately NOT required for ``ambiguous``/
          ``insufficient_metadata``: metadata too thin to search, or a
          genuine ambiguity, can be true independent of how many machine
          candidates happen to exist.

        Every guard above runs BEFORE any write, all under
        ``_ledger_write_lock`` so the checks and the eventual
        ``append_closure`` happen atomically against a concurrent request.

        ``entry.known_candidate_pmids`` -- whatever the client sends, if
        anything -- is UNCONDITIONALLY DISCARDED and replaced with the
        queue's own candidate PMIDs at write time (see
        ``schemas.Task2StudyClosure.known_candidate_pmids``'s own
        docstring): this is a machine-observed fact the server, not the
        client, is authoritative for.
        """
        if entry.tier != tier:
            raise HTTPException(
                status_code=400,
                detail=f"this app is bound to tier {tier!r}, got entry.tier={entry.tier!r}",
            )
        if not entry.adjudicated_by.strip():
            raise HTTPException(
                status_code=400, detail="adjudicated_by must name the human adjudicator"
            )
        worklist_entry = _require_study(entry.pmcid, entry.kind, entry.study_id)

        with _ledger_write_lock:
            if any(
                _study_key_matches(e, entry.pmcid, entry.kind, entry.study_id)
                for e in load_ledger_entries(tier)
            ):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "this study already has a confirmed PMID in the ledger -- "
                        "retract it (POST /api/adjudication/retract) before closing "
                        "the study."
                    ),
                )
            if any(
                _study_key_matches(c, entry.pmcid, entry.kind, entry.study_id)
                for c in load_closures(tier)
            ):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "this study is already closed -- retract the existing closure "
                        "(POST /api/adjudication/close/retract) before closing it again."
                    ),
                )
            if worklist_entry.state in MACHINE_RESOLVED_STATES or worklist_entry.verified_pmids:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "this study already has a machine- or ledger-verified PMID -- "
                        "a study with verified_pmids cannot be closed."
                    ),
                )
            # Read the queue ONCE, for every reason -- not just
            # "no_verified_pmid"'s own guard below -- because
            # `known_candidate_pmids` (stamped below, from THIS read) is
            # recorded regardless of `reason`. Reading the same file twice
            # for one request was the previous shape's own wart.
            study_edges = [
                row
                for row in read_jsonl(
                    tier_paths(tier)["task2_adjudication_queue"], Task2AdjudicationQueueRow
                )
                if _study_key_matches(row, entry.pmcid, entry.kind, entry.study_id)
            ]
            if entry.reason == "no_verified_pmid":
                study_rejections = [
                    r for r in load_rejections(tier)
                    if _study_key_matches(r, entry.pmcid, entry.kind, entry.study_id)
                ]
                # No ledger rows passed here (the guard above already
                # proved there are none for this study) -- pending_edges is
                # then exactly "edges with no rejection covering their
                # candidate PMID", which is the fact this guard needs. Reuse
                # of task2_study_status.effective_study_status, not a
                # re-derivation, per this feature's single-projection rule.
                status = effective_study_status(worklist_entry, study_edges, [], study_rejections, None)
                if status["pending_edges"]:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"{len(status['pending_edges'])} queued candidate(s) for this "
                            "study have not been rejected yet -- reject every known "
                            "candidate (POST /api/adjudication/reject), or close with "
                            "reason='ambiguous'/'insufficient_metadata' instead, before "
                            "closing with reason='no_verified_pmid'."
                        ),
                    )
            # known_candidate_pmids is STAMPED HERE, from the queue read
            # above -- never taken from the client's own POST body, which is
            # discarded unconditionally (whatever `entry.known_candidate_pmids`
            # arrived as, valid or not, is overwritten). Same treatment as
            # TaskVerdict.gold_hash (see that field's own docstring): a field
            # that exists to make a later staleness check trustworthy must
            # not be a value a client could fake or simply forget to send.
            known_candidate_pmids = sorted({row.candidate_pmid for row in study_edges})
            entry = entry.model_copy(update={"known_candidate_pmids": known_candidate_pmids})
            entry = append_closure(tier, entry)
        return {"saved": True, "entry": entry.model_dump()}

    @app.post("/api/adjudication/close/retract")
    def post_adjudication_close_retract(req: StudyCloseRetractRequest) -> dict:
        # Same load -> filter -> atomic rewrite shape as
        # post_adjudication_retract/post_adjudication_reject_retract, against
        # the closure file; PMID-free (StudyCloseRetractRequest, not
        # RetractRequest -- see that schema's own docstring for why).
        # Locked for the same reason as the other retract endpoints (see
        # _ledger_write_lock).
        with _ledger_write_lock:
            entries = load_closures(tier)
            kept = [e for e in entries if not _study_key_matches(e, req.pmcid, req.kind, req.study_id)]
            removed = len(entries) - len(kept)
            if removed:
                write_closures(tier, kept)
        return {"removed": removed}

    @app.get("/api/adjudication/pmid_preview")
    def get_pmid_preview(
        pmid: str, pmcid: str, kind: str, study_id: str, live: bool = False
    ) -> dict:
        pmid = pmid.strip()
        if not adj.is_valid_pmid(pmid):
            raise HTTPException(status_code=400, detail=f"invalid PMID {pmid!r}")
        entry = _require_study(pmcid, kind, study_id)
        record_cache = _record_cache()
        fetch_email = ""
        fetch_api_key = None
        fetch_delay = 0.34
        allow_fetch = False
        # Cache-first ALWAYS: missing credentials only matter when the PMID
        # actually needs a live fetch, so a cached record must never be
        # blocked behind the PUBMED_EMAIL check.
        if live and pmid not in record_cache:
            from cochrane_bench.config.settings import Settings

            settings = Settings()
            if not settings.pubmed_email:
                return {
                    "pmid": pmid,
                    "found": False,
                    "fetched_live": False,
                    "record": None,
                    "per_reference": [],
                    "error": "live fetch needs PUBMED_EMAIL in .env (see README)",
                }
            fetch_email = settings.pubmed_email
            fetch_api_key = settings.pubmed_api_key
            fetch_delay = settings.effective_api_delay
            allow_fetch = True
        return adj.pmid_preview(
            tier,
            pmid,
            entry,
            record_cache,
            allow_fetch=allow_fetch,
            fetch_email=fetch_email,
            fetch_api_key=fetch_api_key,
            fetch_delay=fetch_delay,
        )

    # Mounted last so it doesn't shadow the routes above.
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app
