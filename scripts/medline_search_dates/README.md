# MEDLINE/PubMed last-search-date audit pipeline

Extracts, for every Task 1 review in both license tiers, the latest date on
which MEDLINE/PubMed was searched. This directory packages a one-off
2026-09-14 audit (see the module docstrings) into a reproducible pipeline.
`scripts/` is not a Python package -- each script adds this directory to
`sys.path` itself and does `import common as c`, so they run standalone with
`python scripts/medline_search_dates/<script>.py ...`.

## Pipeline order

1. **Sonnet read-through** (out of process -- not run by any script here). A
   subagent reads each review's raw XML + supplementary HTML by eye against
   `sonnet_brief.md`'s rules and writes one JSON per review to
   `<sonnet-dir>/<tier>/<PMCID>.json` (see the brief's "Output" section for
   the exact shape).
2. `regex_compare.py --tier <tier>` -- an independent regex extractor
   (deliberately frozen; it has known recall gaps, e.g. it misses a date in a
   sentence that never names MEDLINE/PubMed) cross-checks each Sonnet row and
   writes `<work-dir>/regex/<PMCID>.json` + `<work-dir>/compare_<tier>.jsonl`.
3. `triage.py --tier <tier>` and `sweep.py` -- bucket the disagreements
   (`<work-dir>/triage_<tier>.txt`) and sweep both tiers for patterns worth a
   second look (`<work-dir>/sweep.txt`; unincorporated update searches,
   register-sourced dates, supplementary-search notes, Pregnancy & Childbirth
   register sentences).
4. **Human adjudication** (out of process). The owner decided the rules up
   front -- see the repo `CLAUDE.md`'s Decisions entry "The last
   MEDLINE/PubMed search date is recorded outside gold, read by eye and
   verified by code (2026-09-14)" for the numbered rules themselves. Each
   per-review override in the triage/sweep output was then adjudicated
   against those rules by reading the review's own source text, and recorded
   in `corrections/<license_dir>/medline_search_date_overrides.json`, where every entry
   carries an `adjudication` note naming the rule it applies.
5. `finalize.py --tier all` -- applies `OVERRIDES` on top of every Sonnet row,
   re-verifies every quote against the review's own source text, and writes
   the final table to `<out-dir>/<tier>/medline_last_search_date.jsonl`.
   Prints `UNVERIFIED: none` when every quote (both `quote` and
   `incorporated_quote`) is found verbatim in the review's own text; any row
   printed there needs the override table fixed, not the extractor.

Only step 5's output is a committed data product (see "Where things live"
below); steps 1-3 and the OVERRIDES table's own supporting notes are audit
scaffolding, not something re-run automatically.

## Where things live

- **Intermediates** (Sonnet JSON, regex candidates, compare/triage/sweep
  output) live under the gitignored `data/audit/medline_search_dates/` in the
  data root -- nothing under there is committed.
- **Final tables** live under `reports/<tier>/medline_last_search_date.jsonl`
  in the data root, the same convention `tier_paths()["reports"]` and the
  `report`/`build-gold` CLI commands use (`reports/cc-by/` is tracked in git,
  `reports/cc-by-nc/` is gitignored -- see the repo `CLAUDE.md`'s two-tier
  redistribution policy).

## Default directories

Every script accepts `--sonnet-dir` / `--work-dir` (steps 2-4) or `--out-dir`
(finalize.py, step 5); when omitted they default to, relative to
`cochrane_bench.paths.data_root()` (i.e. `$COCHRANE_BENCH_DATA_ROOT` when set,
else the project root):

- `--sonnet-dir` -> `<data-root>/data/audit/medline_search_dates/sonnet`
  (containing one `<tier>/` subdir per tier)
- `--work-dir` -> `<data-root>/data/audit/medline_search_dates`
- `--out-dir` -> `<data-root>/reports` (finalize.py then writes
  `<out-dir>/<tier>/medline_last_search_date.jsonl`, matching
  `tier_paths(tier)["reports"]`)

Review source text (raw XML + supplementary HTML) is always resolved through
`cochrane_bench.paths.tier_paths(tier)`'s `"raw"` / `"pmc_supplementary"`
entries, i.e. `<data-root>/data/raw/<tier>/pmc_xml` and
`<data-root>/data/raw/<tier>/pmc_supplementary`.

## Running from a worktree

This repo's editable install is per-checkout (see the top-level `CLAUDE.md`,
"Working in a git worktree"). From a worktree, run with the worktree's own
`src/` on `PYTHONPATH` and point `COCHRANE_BENCH_DATA_ROOT` at wherever
`data/` actually lives (usually the main checkout):

```bash
COCHRANE_BENCH_DATA_ROOT=<main checkout> PYTHONPATH=src PYTHONUTF8=1 \
  python scripts/medline_search_dates/finalize.py --tier all --out-dir <scratch dir>
```

Never point `--out-dir`/`--work-dir` at the main checkout's tracked
`reports/cc-by/` from a worktree run -- write to a scratch directory and diff
or copy the result over deliberately instead.
