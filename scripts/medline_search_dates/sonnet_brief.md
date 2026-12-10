# Brief: last MEDLINE search date, read by eye

You are reading Cochrane systematic reviews by eye to record ONE fact per review:
**the most recent date on which MEDLINE was searched** (any platform: Ovid MEDLINE,
MEDLINE ALL, MEDLINE via PubMed, PubMed, MEDLINE In-Process / Epub Ahead of Print,
MEDLINE (EBSCO), etc.), including update searches / re-runs.

Your batch (list of PMCIDs) and tier are given in the message that sent you here.

## Where to read (ONLY these files)
- Full-text JATS XML: `<data-root>\data\raw\<tier>\pmc_xml\<PMCID>.xml`
- Supplementary material, if the dir exists:
  `<data-root>\data\raw\<tier>\pmc_supplementary\<PMCID>\`
  (only `.html` files; ignore images/pdf/zip/nxml). In 2024+ reviews the search
  strategies and their dates often live ONLY here -- always check it when it exists.

The XML files are 200-700 KB with very long lines; do not Read them whole. Use Grep with
bounded context, e.g. pattern `.{0,200}MEDLINE.{0,200}` with `-o`, and also search
`PubMed`, `searched`, `[Ss]earch date`, `most recent search`, `last searched`,
`update search`, `re-?ran`, `to present`, `Register included`. Keep the `.{0,N}` bounds
at 200 or less or Grep omits the line. Check: the abstract's Search methods, the main
"Electronic searches" section, "Searching other resources", "Results of the search",
the search-strategy appendices, and supplementary HTML.

## HARD rules
- Do NOT read anything under `data\processed`, `data\interim`, `reports`, `src`, `tests`,
  or any scratchpad file other than this brief and your own outputs. Answer only from
  the review files above.
- Do NOT run git. Do NOT edit any repository file. Only write your output files.
- If you run Python, set `PYTHONUTF8=1` first (the console is cp932).

## Decision rules (owner-decided -- follow exactly)
1. **A date counts only if tied to MEDLINE/PubMed**: MEDLINE/PubMed is named with the
   date, or a sentence gives a date for a database list that includes MEDLINE/PubMed.
2. **Latest search event wins.** A later search event (update search, re-run, top-up)
   always supersedes an earlier one, even when the later event only gives an
   all-databases date or only a month. Appendix tables that still show an earlier date
   are stale when the main text reports a later search.
3. **Within ONE search event**, when several dates a few days apart describe it, pick in
   this order: (a) a MEDLINE-specific run date ("Ovid MEDLINE ... searched 10 January
   2022", "Date of most recent search: 26 February 2024" in the MEDLINE row);
   (b) a MEDLINE-specific coverage end ("MEDLINE 1946 to 2 March 2023",
   "<1946 to March 02, 2023>"); (c) the all-databases run date ("On 3 March 2023 we
   searched CENTRAL, MEDLINE ..."). Put the others in `all_medline_dates`.
4. **Cochrane Group Specialised Register**: if the review searched a Specialised Register
   and the register description gives MEDLINE its own date / update code (e.g.
   "MEDLINE (via OVID) to update 20220405" = 2022-04-05), that date COUNTS
   (`date_kind` = `coverage_end`). A register search date with no MEDLINE-specific date
   does not count.
5. **An update search that names no databases** but is clearly a re-run of the review's
   search (e.g. "One final update search was run on the 26th of September 2022")
   COUNTS (`date_kind` = `search_run`); say so in notes.
6. **Supplementary PubMed searches** (e.g. "We searched PubMed for studies linked to the
   included trials in September and October 2018") COUNT, like any other PubMed search.
7. NOT search dates: "assessed as up to date", publication / What's New event dates
   (unless the entry itself states a search date), reference "accessed" dates, trial
   registry / CENTRAL / Embase-only dates, planned date limits in a protocol.
8. Status: `found`; `not_reported` (MEDLINE/PubMed searched, no date given);
   `medline_not_searched`; `protocol_no_search` (a protocol written in future tense --
   no search run yet); `ambiguous` (explain in notes).
9. Precision: write `YYYY-MM-DD` when the day is given, `YYYY-MM` for month only
   ("February 2020", "December Week 5 2021" -> `2021-12`), `YYYY` for year only. For a
   range of days ("11th and 12th February 2019") use the last day.

## Quote rules (a script verifies these)
- `quote` is copied VERBATIM from the source, as the text reads with XML/HTML tags
  removed and entities decoded (write `&` not `&amp;`), <= 300 chars, and contains the
  date. Do not paraphrase, fix typos, or add ellipses.

## Output
For each PMCID write, with the Write tool, as soon as that review is done:
`<data-root>\data\audit\medline_search_dates\sonnet\<tier>\<PMCID>.json`

```json
{
  "pmcid": "PMC...",
  "status": "found | not_reported | medline_not_searched | protocol_no_search | ambiguous",
  "medline_last_search_date": "YYYY-MM-DD | YYYY-MM | YYYY | null",
  "date_kind": "search_run | coverage_end | null",
  "database_label": "MEDLINE label as written",
  "quote": "verbatim text containing the date",
  "source_file": "pmc_xml/PMC....xml | pmc_supplementary/PMC.../<file>.html",
  "all_medline_dates": [{"date": "...", "quote": "verbatim", "source_file": "..."}],
  "notes": "conflicts, which rule (2-6) decided it, anything a checker should see"
}
```

Final reply: one line per PMCID with status and date, then a list of the reviews you
think a human should double-check.
