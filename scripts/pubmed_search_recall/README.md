# PubMed search recall QC

This side-file pipeline compares included Task 2 PMIDs with records retrieved
by Task 1 MEDLINE/PubMed strategies. It does not change gold, gold hashes, or
review verdicts. Only `run_pubmed.py` contacts PubMed; preparation, translation,
and reporting are offline. Rule and model translations are independent inputs.

Pipeline order: select → translate_rules → model emit → external readers →
model ingest → run_pubmed (once per translator) → report.

## Paths and execution

Run from the repository root with `PYTHONPATH=src` and `PYTHONUTF8=1`.
Each script adds its own directory to `sys.path`. Inputs use `tier_paths`
and respect `COCHRANE_BENCH_DATA_ROOT`.

All commands accept `--tier cc-by|cc-by-nc|all` (default `all`) and
`--work-dir`. The default for each tier is
`<data-root>/data/interim/<tier>/pubmed_search_recall/`. An explicit work
directory is used directly for a single tier; with `--tier all`, outputs
are separated into `<work-dir>/cc-by/` and `<work-dir>/cc-by-nc/`.
When reading another checkout's data, always set an explicit work directory
under the OS temp directory to keep that checkout read-only.

Preparation and run outputs stay under the resolved work directory; reports
default to the tier reports directory. JSONL is UTF-8, one object per line.
Preparation/report rows are sorted by `(pmcid, strategy_index, segment)`
(reviews by PMCID) and use atomic sibling-file replacement. Run logs append
in execution order, flushing and fsyncing after every finished unit.
Translation and ingestion checkpoints are replaced after every strategy.
Reruns reconstruct the output from current inputs; prompt files are immutable
unless deleted deliberately. Gold JSONL is split on `"\n"`, preserving U+2028
inside strings.

## Select

```
python scripts/pubmed_search_recall/select_strategies.py --tier cc-by --work-dir <temp-work-dir>
```

Reads `task1_protocol.jsonl` and `task2_search_screen.jsonl` under the tier's
gold directory and `reports/<tier>/medline_last_search_date.jsonl`.
Population is the Task 1/Task 2 intersection. Every nonempty strategy whose
database name matches `medline|pubmed` case-insensitively is eligible;
strategy indices retain their zero-based gold positions. Empty matching
strategies are recorded in review exclusion notes.

Only `medline_last_incorporated_search_date` supplies the cutoff. Month-only
dates become the last day of that month (`cutoff_basis=month_end`); full dates
use `cutoff_basis=day`. There is no last-search-date fallback. Missing sidecar
rows or dates exclude the review. Malformed dates fail visibly.

`reviews.jsonl` retains every population review, included PMIDs and their
study mappings, the number of included studies without PMIDs, all strategy
names, selection counts, status, reason, and exclusion notes. Exclusion
precedence is no nonempty named strategy, no cutoff, then no included PMIDs.
`strategies.jsonl` contains selected strategies and verbatim gold lines,
detected dialect, and cutoff metadata. Counts and a zero-selection message
are printed. Matching strategy counts can therefore exceed selected counts.

## Translate with rules

```
python scripts/pubmed_search_recall/translate_rules.py --tier cc-by --work-dir <temp-work-dir>
```

Writes validated translations to `translations/rules.jsonl`. Each step
records its original number, verbatim source, reported hit count, PubMed
query, fidelity, and notes. References use `#S<n>`; they always point backward
to non-null queries. Queries are never executed here. The Boolean parser is
independently callable and preserves Ovid left-to-right Boolean precedence
with explicit parentheses. Group fields distribute over terms; proximity
uses the specified distance convention and falls back to AND for truncation,
unsupported fields, complex operands, or more than 200 cartesian pairs.

Dialect is detected from syntax, not the database name. Strong Ovid syntax
takes priority over incidental EBSCO-like tokens such as N1 inside Ovid terms.
PubMed syntax takes priority when PubMed tags are present. This is a
strategy-level decision; genuinely mixed strategies may need model translation.
Counts are inferred across a strategy using unmistakable terminal counts;
Boolean numeric operands are preserved even in strategies printing counts.
Printed Unicode range dashes are normalized for parsing, while source stays
verbatim. MeSH qualifier expansions include historical abbreviations.
An Ovid field suffix at the end of the line body may omit its closing period
when every code is a known field or date field (for example, `humans.sh` or
`(randomized or placebo).ti,ab`). It translates like the closed form and records
`Field suffix missing its closing period`.

Unknown fields, malformed expressions and unhandled constructs remain
explicit null steps. Null references propagate with narrower OR and broader
AND/right-hand NOT. Non-MEDLINE `use` steps and Emtree-only fields are null.
Where both MEDLINE and other segment restrictions are explicit, steps used
exclusively by other segments are also marked `not_medline`; shared ancestors
remain available. Unknown segment codes are untranslatable.

Strategy date restrictions are removed, not translated into PubMed date filters.
This includes Ovid date assignments and date-only field groups, date limits,
and removable PubMed date ranges joined by AND. A date-only step has fidelity
`date_limit` and a null query. Applying a date restriction to another operand
keeps that operand with fidelity `broader`; mixed limits retain non-date
conditions. Date-limit null operands are dropped from AND/OR and from the
right of NOT with fidelity `broader`. The note is
`Date restriction removed; entry-date cutoff applied separately`.
PubMed date restrictions that cannot be removed cleanly are retained with
`Date restriction kept (could not remove cleanly)`.
Only the entry-date cutoff applied by `run_pubmed.py` constrains the dates:
an update search window must not exclude studies found by earlier searches.
Null date steps are not executed.

There is a schema conflict for all-null strategies: every source line must
be retained, but `final_step` must point to a non-null query. Such attempts are retained in full in
`translations/rules-failures.jsonl`, as `{pmcid, strategy_index, segment, error,
translation}` envelopes, and the command exits nonzero. They are never
inserted into the valid translation stream. This sidecar also preserves
line coverage for unresolved strategies without inventing step identities
or repairing gold. A source-coverage check runs on every attempt; its count,
strategy dialect counts, step fidelity counts, and the 20 most frequent
untranslatable notes are printed across both valid and failed attempts.

## Independent model translation

```
python scripts/pubmed_search_recall/model_translation.py emit --tier cc-by --work-dir <temp-work-dir>
python scripts/pubmed_search_recall/model_translation.py ingest --tier cc-by --work-dir <temp-work-dir> --label reader
```

Emit writes one `model_prompts/<PMCID>__<strategy_index>__<segment>.txt` per segment.
Each prompt contains only the selected strategy, metadata, schema and
translation conventions, including the measured PubMed truncation/proximity
behavior. It instructs the external reader to answer only from that text and
not open other files. Identical prompts are preserved; a differing existing
prompt causes a nonzero exit naming the file. No model is invoked here.

Place external answers in
`model_answers/<label>/<PMCID>__<strategy_index>__<segment>.json`. Ingest accepts a plain
JSON object or one enclosing Markdown code fence, forces the translator to
`model:<label>`, checks identity and metadata, verifies all sources against
gold after whitespace normalization, and applies the shared schema validator.
It writes valid rows to `translations/model-<label>.jsonl` and lists all
missing/invalid answers both on stdout and in
`translations/model-<label>-problems.jsonl`. Any problem causes a nonzero exit;
`--allow-missing` permits partial results including listed invalid answers.
Labels must be single safe path components. Model answers that cannot supply
a valid final query require resolution before they can enter the valid stream.

## Segment model

One translation/run unit is `(pmcid, strategy_index, segment)`. Shared
`segment_strategy` splits successive run-on printed numbers into steps and
starts a new segment when numbering restarts. A candidate number splits only
outside double quotes and at parenthesis depth zero in the current step body,
after a completed-query boundary: `/`, `.`, `)`, `"`, `]`, `$`, `*`, `?`,
`#`, a digit (hit count or combination operand), or an Ovid qualifier suffix
such as `/su` or `/su, th`. Numbers within query text remain in that step.
Unnumbered lines in numbered strategies are retained as annotations. Balanced unnumbered queries become
independent segments; wrapped unbalanced lines are joined into one query.
Duplicate segments are dropped with notes and retained source coverage.
Source coverage is checked before translation and ingestion. Model prompts
contain a fixed skeleton: step numbers, sources, reported counts and segment
identity cannot change; readers fill only queries, fidelities and notes.

A non-PubMed strategy with no numbered lines and more than one segment has
unknown combination semantics. A single unnumbered query has no combination
ambiguity and remains eligible for recall.
Its units can run, but the report labels the review `combination_unknown`,
lists its PMCID in the summary, and excludes it from review/tier recall.
Independent unnumbered PubMed queries can be unioned normally.

## Run

```
python scripts/pubmed_search_recall/run_pubmed.py --tier cc-by --work-dir <temp-work-dir> --translator rules
python scripts/pubmed_search_recall/run_pubmed.py --tier cc-by --work-dir <temp-work-dir> --translator model-reader
```

Reads `translations/<NAME>.jsonl`, strategies and reviews; uses repository
`Settings` for `pubmed_email` and `pubmed_api_key`. Every ESearch uses POST,
JSON responses, and timeouts of 10 seconds connect / 120 seconds read.
A single process waits 0.12 seconds per request with an API key, 0.4 without;
`--api-delay` overrides this. Run translators sequentially to retain that rate.
Only the ESearch endpoint is allowed. Five attempts with exponential backoff
and jitter cover connection/timeouts, truncated bodies, HTTP 400/429/5xx,
non-JSON bodies, missing counts, and ESearch ERROR payloads. An ERROR containing
`number of wildcards` raises `WildcardLimit` immediately without retries.
Exception text is reduced to class and HTTP status; credentials, request URLs
and POST parameters are never printed or persisted.

Retrieval uses `client_eval_v1`: each non-null step becomes a set of included
PMIDs, with references resolved to previously computed sets. AND, OR and NOT
are evaluated left to right (parentheses first) using intersection, union and
set difference. Operators are uppercase AND/OR/NOT and lowercase or/not;
lowercase and remains literal text, matching measured PubMed behavior.
Quoted phrases and field tags retain their text.

A subtree with no references and at most 200 wildcard characters is searched
with an included-PMID restriction (UID chunks of at most 200) and
`("1800/01/01"[edat] : "YYYY/MM/DD"[edat])`. Returned IDs must belong to the
chunk and their list length must equal the count. Larger subtrees are split
and combined locally. PubMed rejects more than 256 wildcards after expanding
history references, so history combinations cannot reliably determine recall.
A wildcard rejection also triggers local splitting; an indivisible leaf that
exceeds the budget or receives that rejection fails with `WildcardLimit`.
Membership records every executed step for all included PMIDs, including empty
sets. Missed PMIDs retain separate existence and within-cutoff checks.
Retrieval requests do not create or depend on history searches.

Per-step full hit counts are diagnostics from a separate history pass, using
`#S<n>` substitution and the same date clause. Failures produce `count: null`
and a short `count_error` class, without failing retrieval. `Wrong subquery`
output messages mean `history_evicted`; dependent steps get
`upstream_count_unavailable` without a request. PubMed history holds at most
100 searches; long strategies accept unavailable counts without periodic
WebEnv resets, because references can reach arbitrarily far back.
Per-step warnings and errors merge diagnostics across retrieval subqueries
and count responses, deduplicating list values. Reported hits, fidelity and
successful count query translations are retained.

For both translators, execution normalizes ` & ` to ` and ` inside quoted
strings immediately followed by MeSH heading, major-topic or subheading tags
(including long MeSH tag names). Each executed step records the boolean
`qualifier_ampersand_normalised`. Rules and model guidance also use `and` in
qualifier names, such as `administration and dosage`.

`runs/<NAME>.jsonl` is append-only. The identity is tier, PMCID, strategy index,
segment, translator, cutoff_date, included_sha, method (`client_eval_v1`) and
SHA-256 of canonical JSON containing steps/final_step
(sorted keys, compact separators, UTF-8 without ASCII escaping). The cutoff comes
from the current strategy; included_sha is SHA-256 of the current review's sorted,
de-duplicated PMID strings joined by `\n` and encoded as UTF-8. Readers compact
by this identity with the last row winning. Older methods and rows missing identity
fields are ignored by resume and reports without deleting their rows. An ok row is skipped on resume.
Changed translations, cutoffs or included-PMID populations rerun.
Failed units retry by default (`--no-retry-failed`
disables this). `--limit N` processes at most N pending units. Every unit prints
progress, followed by ok/failed/skipped totals; zero pending is explicit.
Failed rows contain no fabricated count or retrieved set and cause nonzero exit.

## Report

```
python scripts/pubmed_search_recall/report.py --tier cc-by --work-dir <temp-work-dir> --translators rules,model-reader
```

Accepts one or two translator names. `--reports-dir` overrides the default
`tier_paths(tier)["reports"]`; with `--tier all` an explicit reports directory
gets tier subdirectories. Outputs are atomically written:

- `pubmed_search_recall.jsonl`: all population reviews, exclusions, strategy/
  segment summaries, current unit recall and per-translator results.
- `pubmed_search_recall_summary.json`: review counts, exclusions by reason,
  PMID and study micro/macro recall, perfect-recall review names, missed-PMID
  category/provenance counts, line-check counts and step `count_error` totals
  by class (`count_errors_by_class`). Input paths and SHA-256
  values, plus raw/compacted/current run row counts, identify the counted inputs.
- `<work-dir>/line_checks.jsonl`: aligned step queries/counts, source, reported
  hits, fidelities, warnings/errors, affected translators and flag reasons.

Only runs matching current translation hashes, cutoffs, included-PMID hashes and
`client_eval_v1` count. A review is complete for a translator
when every segment of every selected strategy has an ok run. Missing, failed
and untranslatable units are listed; incomplete reviews have null recall and
are excluded from aggregates. Their observed partial retrieved union remains
available, but is not a complete missed set. Complete reviews union all units.
A study is found when any of its included PMIDs is retrieved; multi-study PMID
mappings are retained and unmapped PMIDs are singleton studies. Studies without
PMIDs are reported separately and are not in the study recall denominator.

Step comparisons flag zero versus nonzero, or differences strictly greater
than 5 and 10% relative to the smaller count. Independently, each translator's
count/reported-hits ratio outside [0.5, 2] (positive reported hits only), and any
nonempty PubMed diagnostics, are flagged. These checks also work with one
translator, except the between-translator comparison. Null counts are skipped
for count comparisons and ratios; available warnings/errors remain visible.

Complete, eligible reviews classify misses in order: `not_in_pubmed`,
`entered_after_cutoff`, `retrieved_by_other_translator` (both complete),
`translation_uncertain`, `not_retrieved_by_strategy`. Each retains Task 2
`pmid_provenance` (absent means embedded), study IDs and blocking steps.
The summary groups all non-embedded provenance as machine-resolved.
For multiple units, blocking steps include strategy index and segment for
every unit. Reference-only Boolean expressions are walked from the final step:
AND follows missing operands, OR reports the combined concept, and NOT reports
the excluded operand when its left side contains the PMID. Mixed text queries
are leaves. Inline composite NOT operands use their owning step because they
have no printed step identity.

Uncertainty examines each blocking step and all its descendants through
`#S` references, including the leaves of a combined concept block. Traversal
starts with the block's direction, preserves it through AND/OR and the first
NOT operand, and inverts it for every later NOT operand. Nested NOT operands
can invert it again. A step reached in both directions is checked under both:

- For `missing`, a step triggers uncertainty with fidelity `narrower`,
  `approximate` or `untranslatable`; a zero observed count with positive reported
  hits or a positive count from the other translator; or a count/reported-hits
  ratio strictly below 0.5.
- For `excluded_by_not`, a step triggers uncertainty with fidelity `broader`,
  `approximate` or `untranslatable`; a count/reported-hits ratio strictly above
  2.0; or an other-translator count strictly less than half its observed count.

Ratios require positive reported hits. Missing counts do not trigger count
checks. Other-translator counts come from current successful units, even if
that translator's review is incomplete. PubMed warnings, errors and general
line-check flags alone do not cause uncertainty. Fidelity `broader` alone does
not cause uncertainty on a missing path; `exact`, `identity` and `date_limit`
alone do not cause it on either path.

Every missed entry includes `uncertain_steps: [{step, direction, reason}]` (empty when
no trigger applies), with strategy index and segment added for multiple units.
Each distinct step/direction/reason is retained once, even when reached through several
references. Reasons identify the fidelity or directional count condition.
Evidence remains available even when an earlier category takes precedence.

Each review's translator result also includes `blocking_summary`:
`[{strategy_index, segment, step, source, how, n_missed}]`. It counts distinct
missed PMIDs per blocking step and direction across all missed categories,
sorted by `n_missed` descending, then by unit, step, source and direction for
ties. The largest losing concept block is listed first. Incomplete or
combination-unknown results have an empty summary.

## Tests

```
python -m pytest -q tests/test_pubmed_search_recall.py
python -m pytest -q
```

Fixtures cover selection and paths, date handling, syntax and count parsing,
field/qualifier/truncation/proximity transformations, limits and segments,
null propagation, schema rejection, line coverage, prompt/answer handling,
POST retries, history substitution, UID chunking, durable resume, credential
redaction, complete/incomplete populations, study recall, missed categories,
Boolean blocking steps, line thresholds and provenance summaries. All execution
tests inject fake sessions; no test calls NCBI.

## Search-and-screening benchmark

The local benchmark extends the recall pipeline after `report.py` has scored
both `rules` and `model-opus`. Its population is the intersection of their
`complete` reviews in `reports/<tier>/pubmed_search_recall.jsonl` (currently 50
cc-by reviews). Combination-unknown, no-MEDLINE-strategy and no-included-PMID
reviews are excluded. Selected reviews not complete for both translators are listed
in `summary.json` under `excluded_reviews` with reason `translation_incomplete`,
translator statuses and per-translator `missing_units` as stored in the report.
They contribute no PMIDs to record collection, labels, RIS, review rows or build
totals. Reviews excluded at selection are not added to this list.
The saved report supplies the population and unit inventory;
current translation/cutoff/included-PMID identities select ledger rows. Rerun the
recall report after changing the selected strategies or scored population.

```
python scripts/pubmed_search_recall/fetch_result_sets.py --tier cc-by --work-dir <work-dir>
python scripts/pubmed_search_recall/fetch_records.py --tier cc-by --work-dir <work-dir>
python scripts/pubmed_search_recall/build_benchmark.py --tier cc-by --work-dir <work-dir> --output-dir <local-output-dir>
```

These two fetch commands also contact PubMed; the builder is entirely offline.
Live execution is separate from tests, which inject fake sessions. Both fetchers
use POST, repository `Settings`, the existing credential-safe error classes and
a process-wide request limiter with starts spaced by 0.12 seconds with a key /
0.4 seconds without. `--api-delay` overrides that interval. Both fetch commands
accept `--workers` (default 4), bounding outstanding HTTP requests across threads;
retries use the same limiter and release their slot before backoff.
Tier/work-directory defaults and `--tier all` follow the preceding pipeline.
When reading another checkout's data, use explicit writable `--work-dir` and
`--output-dir` paths. The default dataset destination is
`<data-root>/data/processed/<tier>/search_screen_benchmark/`, under gitignored
`data/`. Keep fetched abstracts and generated RIS local; publication is undecided.

`fetch_result_sets.py` expands final-step `#S` references into Boolean trees,
normalizes MeSH qualifier ampersands and uses query budgets of 250 wildcards and
1,900 Boolean operators, below PubMed's 256-wildcard and 2,048-operator limits.
Both budgets include carried filters and UID chunks, including joining ANDs. It
packs OR branches, carries the lowest-hit fitting AND operand as a filter, and
subtracts NOT operands using bounded UID chunks when necessary. No request uses
history parameters or references. Searches exceeding 9,999 hits split their
inclusive entry-date range into consecutive day ranges; a single day over that
limit fails with `SliceTooLarge`. Each range requests count and IDs together with
`retmax=9999`; cached overflowing counts skip the request before splitting.
AND planning still uses count-only requests. An indivisible operand over the available
wildcard or operator budget fails with `WildcardLimit` or `OperatorLimit`.
Server rejections for either limit trigger splitting without retries; an
indivisible leaf retains the rejection class. When no AND child fits, intermediate
sets are limited to 2,000,000 PMIDs (`ResultTooLarge`). IDs must be numeric, unique,
and agree with the count; responses that disagree with an existing cached count
fail validation. Units, date halves, packed OR groups, AND planning and operands,
and NOT UID chunks run concurrently. Each structural fan-out owns its executor,
so a parent never waits for descendants in its own pool. `--workers 1` runs serially.

Sorted PMID files are atomically replaced at
`result_sets/<translator>/<PMCID>__<index>__<segment>.txt`. The append-only
`result_sets/<translator>.jsonl` ledger is flushed and fsynced after every unit.
Its `full_set_v1` identity reuses the recall identity fields, with the new method.
New rows add `implementation: concurrent_v1` without changing resume identity.
A persistence lock covers the atomic file replacement and flushed, fsynced ledger
append for each finished unit. Terminal date slices are sorted by start, end and
source steps. Progress emits one line per completed unit and a final summary.
Rows record file SHA-256, count, actual ESearch request attempts (including
retries), terminal date slices, source-step diagnostics and consistency against
the current included-restricted run. A mismatch is reported on its progress line and retained rather
than failing retrieval. Failed units have no fabricated empty result or count.
Resume requires a current ok identity and a matching file hash; failed or corrupt
units retry. `--translators rules,model-opus` can select either or both translators;
`--limit N` caps pending units across the selected translators.

`fetch_records.py` collects all current ok result sets plus the population's
included and full-text-excluded gold PMIDs, including missed gold records. It
requests MEDLINE in concurrent batches of 200 (`--batch-size` overrides the size),
compares returned PMID fields against each
batch, and retries each absent ID individually once before recording
`not_returned`. Each request has the transport/HTTP retry policy (connection or
read failure, 400/429/5xx); a 200 body without a PMID field retries up to five
attempts too. Thus an individually absent ID can produce five HTTP attempts.
Permanent HTTP failures abort instead of being marked absent. Completed batches
append to `records/medline_cache.jsonl` with flush/fsync. Only a last row with
MEDLINE text is skipped on resume; `not_returned` IDs are checked again. Resume
streams the cache and retains only fetched PMID membership, with last-row-wins
semantics. Completed batches append under a persistence lock; missing IDs also
retry concurrently through the shared limiter.

`build_benchmark.py` unions every strategy/segment from both translations per
review. Task 2 gold supplies `included` and `fulltext_excluded`; every other
retrieved record is `abstract_excluded`. Gold PMIDs missed by the search are
listed separately and never added to its screening input. Abstract exclusion is
inferred, not reviewer-reported. Study recall uses any included PMID per study,
with unmapped PMIDs treated as singleton studies, matching the recall report.
Studies without PMIDs are reported outside that denominator. Source strategy date
restrictions were removed where possible by translation; the entry-date cutoff
is applied separately. Retained restrictions remain visible in the final query.

The builder validates all reviews before generating UTF-8 output in a sibling
staging directory. After all conversions succeed, it renames the previous output
away, renames staging into place, and removes the old directory. Failed generation
leaves the published output untouched; a failed publication rename restores it.
Files for reviews no longer present are removed with the old directory.

MEDLINE lookup uses `records/medline_cache.sqlite`, built with standard-library
SQLite in batches from the JSONL cache, with the last row for each PMID winning.
The index stores cache size, nanosecond mtime, source path and physical line count.
A changed size or mtime triggers an atomic rebuild; an unchanged cache reuses the
index. `--index-path PATH` places the index elsewhere (with `--tier all`, PATH is a
directory containing one index per tier). Cache fingerprints stream in bounded
chunks. PMID sets are read during validation and loaded again for only one review
at a time during generation. Labels and RIS are written record by record, with
MEDLINE queries limited to 900 PMIDs. Index path and timings go to stderr; output
files remain deterministic.

The builder It raises on conflicting
gold labels (naming the PMID), missing/stale/corrupt unit results, non-deterministic
failures, or consistency mismatches. If the latest ledger row for a unit's current
identity is failed with `SliceTooLarge`, `ResultTooLarge`, `WildcardLimit`, or
`OperatorLimit`, the whole review (all units and both translators) is excluded.
Other unit results must still pass validation, including units of excluded reviews.
Excluded reviews appear in `summary.json` and printed summary under
`excluded_reviews`, with `pmcid`, reason `result_set_failed`, and failed `units`
(`strategy_index`, `segment`, `translator`, `error_class`). The datasheet lists
one line per excluded review with its reason and error classes. They contribute
no review rows, labels, RIS, review count or totals; rebuilding also removes
their previous label and RIS files. Their other ok units and gold PMIDs may still
be fetched into the MEDLINE cache by `fetch_records.py`; those cached records
enter benchmark outputs only if retrieved by a retained review. `--allow-mismatch` permits the last case and lists the
units and differences in review metadata. Included gold changes require updated
selection/recall inputs. Output ordering is deterministic (PMIDs numerically).

- `reviews.jsonl`: identifiers, cutoff/basis, database/translator/unit query and
  counts, label counts, missed gold PMIDs, union PMID/study recall, missing records,
  allowed mismatches and input SHA-256 references. Queries include the date clause
  and are reference-free; very large ones still need the evaluator's splitting.
- `labels/<PMCID>.jsonl`: PMID, label, study IDs, explicit gold exclusion reason
  when available, and `retrieved_by`. Study IDs are lists to preserve multi-study
  mappings; absent IDs and reasons are null.
- `ris/<PMCID>.ris`: screening records with abstracts, without labels, in UTF-8
  with LF endings. Missing MEDLINE records remain in labels and counts but are
  omitted from RIS and listed as `records_missing`.
  Book and report records carry their title in MEDLINE `BTI`, which supplies the
  RIS title when `TI` is absent. A chapter's book title is written as `T2`.
- `README.md` and `summary.json`: datasheet, counts over review-record pairs,
  PMID/study micro/macro recall and reference SHA-256 values, including the cache.

Review-derived labels follow the tier's licence. Abstracts belong to article
publishers and must not be redistributed without checking their rights. Today's
PubMed indexing, translation approximations and missing metadata remain limits;
an entry-date cutoff does not recreate the historical database snapshot.

```
python -m pytest -q tests/test_search_screen_benchmark.py
python -m pytest -q
```

### Optional review size limit

Pass `--max-review-records 50000` to both `fetch_records.py` and
`build_benchmark.py` for cc-by-nc. The default is no limit. The size is the
number of distinct PMIDs in the union of every unit across both translators,
computed one review at a time. A size equal to the limit is retained; gold
PMIDs outside the search results do not count toward the limit.

Oversized reviews are excluded from all benchmark outputs and listed in
`summary.json` under `excluded_reviews` with reason `result_set_too_large`
and `n_records`; the datasheet lists their PMCID, reason and size. A deterministic
result-set failure takes precedence, so each review is listed once. All unit
validation still applies. Both scripts print the limit, and the summary records
`max_review_records` (null when unset).

With the limit enabled, record fetching uses only retained reviews' search
results and included/full-text-excluded gold PMIDs. It prints the number of
size exclusions and the distinct PMIDs needed only by those reviews, including
missed gold PMIDs, that are saved. Shared PMIDs are still fetched. Without the
option, fetching retains its existing treatment of successful units and gold
PMIDs from failed reviews. Existing cache records are not removed.

## Translation normalization

- Ovid publication-type headings use canonical NLM names with [pt], including Clinical Studies; other plural Trials/Studies headings remain MeSH topics.
- A closed MeSH alias table maps observed old or variant names, records each mapping, and preserves fidelity.
- Ovid es means ethics and eh means ethnology; historical ra and ri remain supported.
- Heading names containing and/not stay intact; slash-adjacent Boolean operators are recognized.
- Limit N to Human(s), including the humans-only label, uses humans[mh] in every dialect.
- Qualitative clinical-query limits use the three published sensitivity, specificity and balance filters, with approximate fidelity: Wong, Wilczynski & Haynes, Medinfo 2004;11:311–6; NLM PubMed Health Services Research Queries; [Booth 2016, Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC4855695/).
- Register-maintenance strategies (PMC8094402, 0) and (PMC11075124, 3) are excluded with review notes; remaining indices are preserved.
- Model prompts render the same three qualitative filters from the shared dictionary.
- Model ingest quotes unquoted single-word text-field operands only at query start or after a Boolean operator or opening parenthesis, preserving multi-word operands, wildcards, references, quoted text and modified tags; changed steps receive a note and the summary prints their count.
- Model ingest normalises Unicode dashes (U+2010–U+2015 and U+2212) to ASCII hyphens in non-null queries, preserves source text, adds `Unicode dashes normalised at ingest` to changed steps, and prints `dash_steps` in the summary.
- Model ingest rejects the whole unit as `invalid` when a non-null query contains `PLACEHOLDER` (case-insensitive substring), `__[A-Za-z0-9]+__`, `...`, `…`, or whole-word `TODO`/`TBD` (case-insensitive), including inside quoted phrases, unless the same marker text occurs in that step's source (case-insensitive). For `PLACEHOLDER` glued to word characters, the entire word must occur in the source; the problem names the step and matched marker in `model-<label>-problems.jsonl`, and `--allow-missing` permits continuation.
