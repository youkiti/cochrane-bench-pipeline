# Numeric extraction baseline

Offline tools around an out-of-process LLM run on the numeric extraction tasks
(`data/processed/<tier>/numeric_tasks/`, see `docs/numeric_extraction_gold.md`).
Both scripts import `cochrane_bench`, so run them from the repository root with
`PYTHONPATH=src` (or with the package installed), and `PYTHONUTF8=1` on Windows.

All paths below are under `--data-root`, in `data/baseline/<tier>/<system>/numeric/`
for the baseline and `data/interim/<tier>/numeric_reference_check/` for the reference
check.

Both `task.json` and `check.json` may carry `review_context`: `timing_rules` quotes
the review's Methods from `corrections/<license_dir>/numeric_timing_rules.json`, verified
against the review's raw XML when used, and `outcome_definitions` is the Task 1 gold
`eligibility.types_of_outcomes` text from `task1_protocol.jsonl`. Use these to choose
the time point. Reviews without a list entry get only the outcome definitions
(omitted when empty or absent); each run prints which reviews have no timing rules.

## Baseline: `numeric_baseline.py`

Run in this order, each with `--data-root`, `--tier` and `--system`:

1. `emit` renders each study's report XML to plain text and writes, per study,
   `inputs/<task_id>/` with `prompt.txt`, `task.json` (items only, never gold; an item
   carries `review_note` when the gold row has a footnote) and one `report_<PMCID>.txt`
   per report, plus locally available figure images. `manifest.jsonl` freezes each task's item number to `row_id` mapping.
   It refuses to run when `responses/` already holds files.
2. An agent answers each study (outside this script) and a workflow result file is
   produced.
3. `collect --workflow-output <json>` splits that file into `responses/<task_id>.json`.
   It refuses to write over existing responses unless `--replace` is given (which
   deletes the existing `*.json` first), and a duplicate `task_id` in the result is an
   error.
4. `score --report <path> [--reference <final.jsonl>]` compares each field of each
   response with gold. A response whose item numbers are not whole numbers in range, or
   repeat, counts as unparseable. A non-null value that is not a number counts as
   answered and wrong (`n_unparseable_values`). With `--reference` the report gains a
   `reference_adjusted` block (see below); no other key changes.
5. `coverage --report <path>` cross-tabulates each field's outcome (correct, wrong,
   unanswered) against whether the gold number is printed in the report texts.

## Reference check: `reference_check.py`

Gold is the number the review authors entered; the model only sees the open-access
reports, which may not contain it. The reference check records, per gold value, what
the reports say. Each field gets one of four labels:

- `reported`: the reports state this number for this analysis.
- `derivable`: not printed, but follows by simple arithmetic from numbers the reports
  state for this analysis.
- `different_value`: the reports state a number for this same analysis and it differs
  from gold.
- `not_in_documents`: the reports give no number for this analysis for this field.

Code verifies that, for `reported` and `different_value`, the number the reader gives
is printed in its own quote, as digits or as a whole word for 0 to 20 ("no", "none",
"one", ...). A `different_value` that fails this is invalid (`value_not_in_quote`); a
`reported` that fails it is kept as `derivable` with `label_as_given` `reported` (the
agreement statistics use the reader's own label); a `different_value` that
equals gold is invalid (`value_equals_gold`); and when one reader says `reported` and
the other `derivable` the field is not a split but `agreed` with label `derivable`,
because scoring treats the two alike (counted as `n_agreed_reported_vs_derivable`).
For a split or incomplete field, exactly one valid text-sourced `reported` or
`derivable` judgment is adopted as `single_valid`. A figure-sourced judgment
requires agreement from both readers or owner adjudication. The owner chose to include `derivable` even though code
does not check its arithmetic. Agreement statistics still use all pairs of valid
judgments and their original labels, including pairs settled as `single_valid`.

`freeze --force` is refused while `responses/`, `judgments/`, `reask/`, `final.jsonl`,
`owner_review.jsonl` or `adjudications.jsonl` exist; move the whole work directory aside
first. `ingest` stamps each judgment with the sha256 of `frozen.jsonl`, and `summarize`
stops when a judgments file was ingested from a different freeze. `score --reference`
stops when a reference row's `row_id` or gold differs from the task it is applied to.
In `score` and `coverage`, items that look the same to the model are skipped only when
their gold values differ.

Run in this order, each with `--data-root` and `--tier`:

1. `freeze` writes the report texts and figure images, `check.json`, `prompt.txt` per study and
   `frozen.jsonl`. It refuses to run again unless `--force`.
2. Two independent readers, each an agent with file access, answer every study into
   `responses/<reader>/<task_id>.json`, told to read only that study's directory.
3. `ingest --reader <name>` verifies each judgment (valid label, a quote that occurs in
   the named report text after whitespace, dash and case folding (figure quotes skip
   this text check), a numeric value, and
   for `reported`/`derivable` a value equal to gold) and writes `judgments/<reader>.jsonl`
   and `reask/<reader>.jsonl` (the invalid ones, to be asked again). It exits 1 when a
   response file is missing or unparseable.
4. `summarize --reader-a <a> --reader-b <b> --report <path>` combines the two readers
   into `final.jsonl` (status `agreed`, `split`, `incomplete`, `single_valid` or `adjudicated`) and
   `owner_review.jsonl` (every split or incomplete item plus a deterministic sample per
   label). An optional `adjudications.jsonl` in the working directory (or
   `--adjudications <path>`) overrides a field. The `--report` file holds counts only.
   Use `--sample-by label_and_data_type` to take up to `--sample-per-label` items per (severity label, data type), instead of the default `--sample-by label`.
   A `single_valid` field adopts the sole valid text-sourced `reported` or `derivable` side and
   needs no owner review; items containing it are excluded from the fully agreed
   sample. `score --reference` scores `single_valid` fields as settled references.

`final.jsonl` is what `score --reference` reads: a field with `reported` or
`derivable` is correct when the prediction equals gold; `not_in_documents` is correct
when the prediction is unanswered; `different_value` is correct when it equals the
document value. Fields without a settled label are not scored.

## Limits

- The runs are agentic: the executors are agents with file access that are told to
  read only their own directory, not controlled single-call API runs.
- `coverage` counts a gold number as "printed" when it occurs as a number anywhere in
  the report texts, ignoring position and sign, so it is an upper bound on what can be
  copied.
- The rounding tolerance for measured fields works on gold strings that are RevMan CSV
  float text, so `292.0` may be an integer the review wrote as 292, and the tolerance
  then accepts a prediction that rounds to it.


## Figure inputs

`link-numeric-reports --refresh` refreshes cached PMC media URLs.
`fetch-numeric-fulltexts` downloads figures by default (`--no-figures` disables
this step), after XML/PDF downloads. Only graphics inside figures or table wraps
are selected. Images are checked against the advertised MD5 and resumed per file;
figure counts separately show expected, fetched, cached, failed, unmatched hrefs
and unsupported formats. Unmatched and unsupported images do not fail the command.

`emit` and reference-check `freeze` attach locally available JPG/JPEG, PNG, GIF
and WebP images beside the report texts, named `fig_<PMCID>_<original file name>`.
The `figures` list in `task.json` or `check.json` names these files, and the
rendered `[FIGURE]` or image-only `[TABLE]` line links them with `[IMAGE: ...]`.
Both stages print attached-image and missing-reference counts and record image
SHA256 hashes. Frozen files distinguish `kind: image` from `kind: text`; ingest
checks both kinds for changes. Old frozen entries without `kind` remain text.

The model and both reference-check readers must open and read all attached images
with the Read tool, staying inside their task directory. Participant-flow diagrams
can supply analysed N per arm; tables published as images can supply results.
Numbers printed only in figures count as stated in the report (`reported`). For
such evidence, the reader uses the image filename as `report_file` and quotes the
printed text containing the number, copied as printed, at most 300 characters.
Image judgments have `source: figure` and `quote_ok: null`: their quotes cannot
be verified against the rendered text, but numeric/value checks still apply.
A figure judgment alone never settles a field as `single_valid`; it remains
`split` or `incomplete` for the owner. Agreement between both valid readers is
unchanged. The summary counts fields with any valid figure judgment in
`n_fields_figure_sourced`, and owner judgment views include `source`.
