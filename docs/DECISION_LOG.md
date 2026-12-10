# Cochrane-bench decision log

Each entry: date (JST), the decision, why, and what it changed. "Owner" is the dataset maintainer
(Yuki Kataoka). Text from CC BY-NC and CC BY-NC-ND reviews is not quoted; such reviews are referred
to by PMCID and section name. Counts refer to the state right after the decision.

## Corpus and licences

| Date | Decision | Reason | Effect |
|---|---|---|---|
| 2026-07 | Enumerate Cochrane reviews 2016-2026 through the PMC OA Web Service and route each by its licence string: `CC BY` to the CC BY tier, any `CC BY-NC*` to the CC BY-NC tier. Build both with one pipeline; never merge their outputs. | The OA service's licence string is the cleanest licence ground truth. | 68 CC BY and 463 CC BY-NC reviews enumerated. |
| 2026-08-13 | Exclude protocols from the CC BY-NC corpus (extended to CC BY on 2026-09-15). | Protocols have no executed studies and only ever produce Task 1 gold. | 191 CC BY-NC protocols and 1 CC BY protocol (PMC12994130) excluded; parsed files kept. |
| 2026-08-14 | Publish both tiers, as two Zenodo records with one licence each. Withhold CC BY-NC-ND rows from the public bundles. Never export `task2_screening.jsonl`. | CC BY-NC permits non-commercial redistribution with attribution; CC BY alone (n = 62 at the time) lacks power to rank close systems; Zenodo allows one licence per record; ND forbids distributing adaptations; abstracts belong to publishers. | Two public records; 20 of 21 ND reviews had gold and were withheld. |
| 2026-08-26 | Task 2(b) is scored on every review with Task 2 gold, using the review XML's exclusion data; RevMan package evidence only fills gaps. | The package census is final (packages exist only for 2024 and later reviews), so an evidence-only population (n = 32) cannot grow and has no ranking power. | No scoring code changed. |
| 2026-09-02 | Exclude overviews of reviews in both tiers. | Their included unit is reviews, not primary studies. | CC BY 3, CC BY-NC 6 excluded. |
| 2026-09-02 | Drop `non-review` and `excluded` article types in the shared corpus policy. | A CC BY editorial (PMC11580791) reached the validation worklist. | One list for every consumer. |
| 2026-09-16 | Exclude reviews with no included studies, by an explicit PMCID list checked in both directions at build time. | Like protocols, they can carry only Task 1 gold. | PMC9997546 (CC BY), PMC10012405 and PMC10368521 (CC BY-NC). |
| 2026-09-17 | Exclude from Task 3 only the reviews whose Characteristics of included studies tables are empty in the source, by an explicit list. | The owner read each review's section and confirmed it empty. | PMC7192094, PMC10355136, PMC9726273 (CC BY-NC). |
| 2026-09-22 | Keep only the newest version of each review, read from the review DOI, by an explicit list checked in both directions. | Several versions of the same review double-counted identical study sets. | 32 superseded versions (CC BY 4, CC BY-NC 28); CC BY gold 61 to 57, CC BY-NC 263 to 235. |
| 2026-12-04 | Release 1.0.0 of the CC BY (10.5281/zenodo.24822161) and CC BY-NC (10.5281/zenodo.24822163) records, including numeric, risk-of-bias and search-benchmark gold. | Owner's card. | Built from private main `08d0a23`. |
| 2026-12-05 | Put the withheld CC BY-NC-ND rows in a separate restricted record with no licence and terms of use (10.5281/zenodo.24852474). | ND forbids distributing adaptations; restricted access for peer review and verification only. | 19 Task 1/2, 18 Task 3 rows; hashes equal the public bundle's withheld hashes. |
| 2026-12-04/05 | Version 1.0.1 of all three records adds numeric reference labels (labels only); files of all versions set to restricted access. | Needed by a downstream data-extraction evaluation. | 942 / 3,986 / 152 values. |
| 2026-12-10 | Publish the method as a methods document, the code as a separate public repository with no history, and the data as tiered records. Keep the CC BY-NC-ND record as it is (restricted, no licence). Keep the CC BY and CC BY-NC files available on request. | The value of the data lies in the processing of the source text; the private history contains source text and cannot be made public. Whether the ND reviews may be distributed in any form is unresolved; the owner chose to keep the current arrangement. | This document, the methods document and release 1.1.0. |
| 2026-12-10 | Move every list containing review text (Task 1 corrections, numeric time-point rules, MEDLINE search-date and register-only overrides) from the code into per-licence data files shipped with the matching record. Code licence MIT. | The public code must contain no review text; the lists are data derived from the reviews. | 61 Task 1 corrections (CC BY 9, CC BY-NC 43, CC BY-NC-ND 9). Rebuilt Task 1 gold hashes equal release 1.0.0. |

## Task 1 (protocol extraction)

| Date | Decision | Reason | Effect |
|---|---|---|---|
| 2026-09-09 | Baseline inputs are redacted per task (Task 1: reference list removed; Task 3: Characteristics tables removed; Task 2 baseline is full-text screening). | Gold is derived from the review's structured XML; handing it over would make scoring a transcription check. | Baselines are agentic runs, labelled as such. |
| 2026-09-14 | Task 1 includes the review's Objectives, scored separately (`objectives_rouge_l`), not in `eligibility_mean`. | The review question was missing from Task 1. | All Task 1 hashes changed once. |
| 2026-09-14 | Correct Task 1 gold by a per-review list applied at gold-build time, never by parser heuristics; every added line must occur verbatim in the review's own text. | Prose searches and test-set pseudo-strategies would need corpus-wide heuristics with silent side effects. | First entries PMC8733777, PMC11165671, PMC11342417. |
| 2026-09-15 to 09-17 | Extend the verification sources to the original strategy's raw text, the raw XML and the supplementary search HTML; add removal of all strategies with a count guard. | Some correct search text exists only in those places. | 7 CC BY and 9 CC BY-NC entries. |
| 2026-09-17 | Normalise search lines at gold-build time: drop search-log metadata, legends, Web of Science settings lines and database-name coverage qualifiers; keep a query line's own hit count. | Run metadata is not part of a query. | Hashes changed for reviews carrying such lines. |
| 2026-09-17 | Parser reads row-per-database tables one strategy per row, counts EBSCO `S` lines, and keeps real database names. | Recurring structural shapes in the owner's CC BY-NC review. | Task 1 changed for 12 CC BY and 168 CC BY-NC reviews; Task 2/3 unchanged. |
| 2026-09-18 | Run metadata (dates, issue labels, settings lines) is never a database name. | 82 CC BY-NC reviews had such names. | Task 1 changed for 30 CC BY-NC reviews. |
| 2026-09-18 | Read the newer template's Outcome measures section that sits beside the criteria section. | Outcomes were empty for 3 CC BY and 21 CC BY-NC gold rows. | Those rows changed. |
| 2026-09-22 | Criteria sub-sections that match no slot are kept in `other_criteria`, unscored. | Some reviews' criteria were silently dropped. | 4 CC BY and 41 CC BY-NC rows changed. |
| 2026-09-29 | DTA and qualitative criteria get their own fields, scored as `design_criteria_mean`. | They had no field. | 3 CC BY and 41 CC BY-NC rows changed. |
| 2026-09-20/21 | Read matrix tables whose bold database heading row repeats one band at a time; drop run logs at gold-build time. | Several databases were merged into one strategy. | 13 CC BY Task 1 rows changed. |
| 2026-09-28 | Run-log labels, bare strategy labels and standalone coverage ranges are not names or lines. | Findings of the machine readers. | 1 CC BY and 13 CC BY-NC rows changed. |
| 2026-09-28 | The correction list may also replace whole eligibility fields, each segment verified against the raw XML; 45 CC BY-NC corrections in three batches; drop the Cochrane Library `ID Search` table header. | Owner's CC BY-NC Task 1 review. | Exactly the corrected rows changed each time. |
| 2026-10-05 | Split a per-database paragraph on its line separators (U+2028, `<break/>`). | Strategies were glued into one line. | 7 CC BY and 13 CC BY-NC rows changed. |
| 2026-10-05 | Drop dated run-log lines (`Searched <date> ...`); split a nested-section appendix by correction; drop bracketed concept-block labels by correction. | Owner re-judgement. | PMC10552071, PMC10234253 (CC BY), PMC8094402 (CC BY-NC). |

## Task 2 (search and screening)

| Date | Decision | Reason | Effect |
|---|---|---|---|
| 2026-08 | An empty search is never evidence that a reference is not in PubMed; only structural facts give a positive determination. Accept a PMID only on two independent signals. | Most references whose only evidence was an empty search were in core indexed journals. | `pmid_resolution.jsonl` provenance. |
| 2026-09-02 | Use the review's own structured references as evidence for two CC BY reviews without PMIDs or a data package, by allowlist (PMC12640735, PMC12640750); 2026-09-17 the same for supplementary references (PMC12548016). | These reviews were otherwise unscoreable. | n = 3. |
| 2026-09-15 | Close candidate-free studies whose every DOI search returned zero hits, stamped as machine. | Narrow exception; a new candidate re-opens the study. | 99 CC BY-NC studies. |
| 2026-09-24 | Score full-text screening also at the study level. | Labels are per study and copied to each record; companion reports were penalised. | New keys; record-level keys unchanged. |
| 2026-09-27 | An exclusion whose only stated reason is that outcomes were not measured is triaged as "needs the full text". | Models cannot judge it from an abstract. | 84 CC BY and 264 CC BY-NC reason rows match. |
| 2026-09-27 | Remove six PMIDs that do not report the study they are attached to, by an explicit list. | Owner's check of the triage. | 5 CC BY reviews. |
| 2026-09-29 | Close candidate-free studies whose every cited source PubMed does not index, by an explicit source list built source by source. | The queue exists to find PMIDs. | 137 CC BY-NC studies; list of 105 sources. |
| 2026-09-29 | Study-level PMID queue finished; ledger PMIDs reach gold. | | 9 CC BY-NC reviews changed. |
| 2026-09-29/30 | PubMed search-recall QC and the search-and-screening benchmark: MEDLINE/PubMed-named strategies only; two independent translations (rules and a model); cutoff by entry date at the last incorporated search; union of both translations; three labels; RIS with abstracts kept private. | Benchmark for writing searches. | CC BY 50 reviews. |
| 2026-10-01 | CC BY-NC benchmark: exclude reviews whose union result exceeds 50,000 records, each diagnosed; fix translator errors found by that diagnosis. | Register-maintenance searches, living-database feeds and missing final lines are broad by source design. | CC BY-NC 203 reviews; 11 excluded by size, 5 by translation. |
| 2026-10-02 | Book and report records take their title from `BTI`. | Titles were empty for Bookshelf records. | RIS only; labels unchanged. |

## Task 3 (data extraction)

| Date | Decision | Reason | Effect |
|---|---|---|---|
| 2026-10-10/11 | Numeric gold from RevMan data packages; fields from the analysis data type; never assign `as_reported` automatically; flag likely derived rows. | Measure per-arm numbers first. | CC BY 350 rows, CC BY-NC 8,503 rows. |
| 2026-11-04 | The review's own time-point rule (verbatim from its Methods, checked against the XML) goes into the task text. | Some values cannot be judged without it. | 19 reviews have rules. |
| 2026-11-04 | A field with only one valid reader judgement (`reported` or `derivable`, quote found, value equal to gold) is settled as `single_valid`. | Owner's card. | CC BY 41, CC BY-NC 645 values. |
| 2026-11-04 | Risk-of-bias gold from the data packages for every tool; the PDF forest-plot route was measured and dropped. | Packages cover only 7 of 1,392 analyses as PDF plots. | CC BY 1,139, CC BY-NC 15,443 assessments. |
| 2026-11-09 | Figure images of included reports are part of the input; a number printed only in a figure counts as stated, but a figure-sourced judgement never settles a field alone. | Participant-flow diagrams held numbers the text did not. | Reference check re-run in both tiers. |
| 2026-11-25/26 | CC BY-NC split and incomplete fields are adjudicated by Fable (`claude-fable-5-2`, medium) under six owner rules; its unsure answers and failed checks go to the owner. | Volume. | 182 values by Fable. |

## Gold review

| Date | Decision | Reason | Effect |
|---|---|---|---|
| 2026-09-15 | The free-text rationale and search attestations of a study closure are optional; reason and the explicit close action remain required. | Friction without added information. | |
| 2026-09-20 | A verdict's hash may be carried forward when the old and new gold rows differ only in whitespace (checked by rebuilding the old gold from the commit it was judged under). | Re-reading unchanged content buys nothing. | 57 CC BY verdicts carried forward. |
| 2026-09-27, 09-29 (twice) | Three one-off carry-forwards after owner-ordered changes, each under per-review gates. | Owner decisions; not a standing rule. | 3, 9 and 8 verdicts. |
| 2026-09-28 | Machine verdicts when every gate passes (Task 2/3 consistency checks; Task 1 lint plus two model readers); never `needs_fix`; trial-registry and grey-literature searches out of scope. | Human-reviewed green Task 2/3 rows had 0 of 13 `needs_fix`; Task 1 had 4 of 13. | CC BY-NC: Task 2 189, Task 3 182, Task 1 94 machine `ok`. |
