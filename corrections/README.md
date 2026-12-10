# Review-derived corrections

These owner-maintained data lists are loaded separately from the Python code:
`task1_corrections`, `numeric_timing_rules`, `medline_search_date_overrides`,
`register_only_overrides`, `unindexed_sources`, and `outcome_only_parentheticals`.

Entries belong in `cc-by/`, `cc-by-nc/`, or `cc-by-nc-nd/` according to the
review's own licence. ND reviews retain the `cc-by-nc` tier in their entries.
Every list has a file in every licence directory; empty lists have an empty
`entries` array. A missing file means that licence's data record is not installed.
Each UTF-8 JSON file has the ordered envelope
`list`, `format_version` (1), `license_dir`, and `entries`. Each entry has
`tier`, `pmcid`, `comment`, and `value`; comments preserve the owner's source
notes and are not model fields.

Use a null `pmcid` when the originating reviews were not identified; at most
one such entry per tier per list is allowed, and it is skipped in manifest
licence checks. Keep such entries in the most restrictive applicable licence
directory.

Every added line of review text must occur verbatim in that review's own
source; the code verifies this invariant when applying corrections or rules.
These files are data derived from the reviews and are distributed with the
matching data record under that record's licence.

By default the loader reads this directory. Set
`COCHRANE_BENCH_CORRECTIONS_ROOT` to use another directory with the same layout.
