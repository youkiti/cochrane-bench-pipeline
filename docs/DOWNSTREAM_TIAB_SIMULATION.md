# Downstream use: title and abstract screening simulation

The title-and-abstract screening simulation (tiab-screening-simulation) draws its review sets from
the Cochrane-bench search-and-screening benchmark: a development set of 186 reviews and an external
test set of 61 reviews. `downstream_tiab_simulation.csv` maps every one of the 247 reviews to the
Zenodo record that holds its labels and compares the simulation's record and included counts with
the record's label files.

How the sets were formed: the development list has 191 rows; 2 reviews (CD014513, CD012768) were
dropped by the simulation and 3 (CD009593, CD009820, CD014841) have no included record after the
cutoff, leaving 186. The test list has 61 rows.

| Set | Reviews | In CC BY record | In CC BY-NC record | Only in restricted CC BY-NC-ND record | Counts match |
|---|---|---|---|---|---|
| Development | 186 | 36 | 141 | 9 | 186 of 186 |
| External test | 61 | 13 | 43 | 5 | 61 of 61 |

Counts compared per review: number of labelled records (simulation `n_records`) and number of
`included` labels (simulation `r_final`). All 247 agree. Development set totals: 806,749 records,
4,579 included; test set totals: 383,511 records, 2,629 included. The reviews only in the restricted
record account for 34,957 records and 355 included (development) and 12,843 records and 76
included (test).

Consequences for readers of the simulation's results:

- The 9 development and 5 test reviews whose source licence is CC BY-NC-ND are not in either public
  record. Their labels are in the restricted record 10.5281/zenodo.24852474 (terms of use, no
  licence), and the same records' hashes are listed in the CC BY-NC record's `EXCLUDED_ND.jsonl`.
  A recipient of only the public records can reproduce 177 of 186 development and 56 of 61 test
  reviews.
- Labels are identical in versions 1.0.0 and 1.0.1 of each record (1.0.1 only adds numeric
  reference labels).

Checked on 2026-12-10 against the published release zips of all three records.
