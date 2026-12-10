# Register-only search audit

Records the owner's 2026-09-28 register-only search flag for every Task 1
review in both tiers, outside gold. No gold fields, gold hashes, or verdict
hashes change. No readers or LLM calls are run by these scripts.

## Definition

`register_only = true` when the review's own electronic searching was limited
to one or more registers of studies: a Cochrane group's Specialised Register /
Study-based Register (e.g. via CRS), or another study register such as the
Cochrane COVID-19 Study Register. Trial registries (ClinicalTrials.gov, WHO
ICTRP, etc.), reference-list checking, handsearching, and contacting
authors/experts may accompany the register. The review must print no
MEDLINE/PubMed strategy at all, including a strategy used to build or maintain
the register.

`register_only = false` when the review itself searched any bibliographic
database directly (MEDLINE, PubMed, Embase, CENTRAL, CINAHL, PsycINFO, Web of
Science, etc.) or prints a MEDLINE/PubMed strategy.

## Pipeline order

Run from the repository root with `PYTHONPATH=src` and `PYTHONUTF8=1`.
Each standalone script adds its own directory to `sys.path`. Inputs use
`tier_paths` and respect `COCHRANE_BENCH_DATA_ROOT`.

1. Run `python scripts/register_only_search/candidates.py --tier all`.
   A candidate has no gold strategy database name matching `medline|pubmed`
   case-insensitively. Writes `<work-dir>/<tier>/candidates.jsonl` with
   `pmcid` and `gold_strategy_names`, and `prompts/<PMCID>.txt` in that tier.
   Prompts include the definition, output instructions, and untruncated
   `build_task1_input` text from raw XML and the review's supplementary
   directory when present. Identical prompts are preserved; differing
   existing prompts cause a non-zero exit.
2. Two readers work out of process, each writing
   `<work-dir>/<tier>/<reader>/<PMCID>.json`. Return one JSON object without
   fences, with exactly `pmcid` (string), `register_only` (boolean),
   `registers` and `other_sources` (lists of strings), `quote` (the verbatim
   sentence(s) stating what was searched), and `note` (string).
3. Run `python scripts/register_only_search/finalize.py --tier all --reader-a a --reader-b b`.
   Reader labels must differ. Each candidate answer must parse strictly and
   its nonempty quote must occur in that review's source text after the
   MEDLINE audit's `common.norm` normalization. Missing, malformed, or
   unverified answers count as null. Two valid agreeing answers yield
   `agreed`, taking quote and source lists from reader A; otherwise the
   flag is null and status is `needs_owner`. Non-candidates are false with
   status `not_candidate` and basis `gold has a MEDLINE/PubMed strategy`.
4. The owner decides unresolved cases by adding entries to
   `corrections/<license_dir>/register_only_overrides.json`: PMCID → `{"register_only": bool, "adjudication": str}`,
   optionally with `quote`. Rerun finalize. Overrides apply last with status
   `adjudicated`; an unverifiable override quote exits non-zero naming the
   PMCID before any output is replaced.

Finalization atomically replaces `<out-dir>/<tier>/register_only_search.jsonl`,
sorted by PMCID, with one row per Task 1 gold review. Rows contain `pmcid`,
`tier`, `register_only`, `status`, `basis`, `registers`, `other_sources`,
`quote`, and `readers` (label → boolean or null). It prints status/value
counts and all `needs_owner` PMCIDs.

Both scripts accept `--tier cc-by|cc-by-nc|all` and `--work-dir` (default
`<data-root>/data/audit/register_only_search`). Finalize accepts `--out-dir`
(default `<data-root>/reports`). `reports/cc-by-nc/` is gitignored.
When using another checkout as the data root, explicitly set work/output
directories to OS temporary directories so that checkout stays read-only.

## Pre-filter limitation

The pre-filter trusts gold strategy names. A review whose MEDLINE strategy
is mis-named in gold becomes a candidate and is then judged by the readers.
A register-only review whose gold nonetheless carries a MEDLINE-named
strategy cannot be found by this filter: by the owner's definition, such a
review prints a MEDLINE strategy, so it is false anyway. Candidate status
alone is never a positive register-only judgment.
