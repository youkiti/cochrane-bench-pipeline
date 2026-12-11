# Cochrane-bench pipeline

Code that builds the Cochrane-bench data records: a benchmark for systematic-review automation
derived from Cochrane reviews in the PubMed Central open-access subset.

- Methods and datasheet: `docs/METHODS.md` (also deposited as its own record,
  10.5281/zenodo.25063588).
- Code: this snapshot is deposited as 10.5281/zenodo.25063590 (version 1.1.0).
- Decision log: `docs/DECISION_LOG.md`.
- Data: three Zenodo records, cited by their concept DOIs, which cover all versions (version
  1.1.0 in parentheses): CC BY 10.5281/zenodo.24822160 (10.5281/zenodo.25063591), CC BY-NC
  10.5281/zenodo.24822162 (10.5281/zenodo.25063592), restricted CC BY-NC-ND
  10.5281/zenodo.24852473 (10.5281/zenodo.25063593). Files are released on request.

This repository is a single-commit snapshot of the maintainers' working repository. Its history
is not published because it contains text from the source reviews.

## What is not in this repository

- No review text. Owner-maintained lists that quote reviews (Task 1 corrections, numeric
  time-point rules, MEDLINE search-date and register-only overrides) are data. They ship as
  `corrections/<licence class>/*.json` inside the data record of the matching licence class.
  Each record's `corrections/` holds one subdirectory (`cc-by/`, `cc-by-nc/` or `cc-by-nc-nd/`).
  Copy those subdirectories into `corrections/` here (giving `corrections/cc-by/...`), or point
  `COCHRANE_BENCH_CORRECTIONS_ROOT` at a directory that contains them.
- No fetched data. `data/` is created by the pipeline from PMC and NCBI.

## Rebuilding gold

```bash
python -m pip install -e '.[dev]'
cp .env.example .env                         # set PUBMED_EMAIL (NCBI requires a contact address)
cochrane-bench enumerate --tier cc-by        # PMC OA Web Service
cochrane-bench fetch --tier cc-by --fetch-supplementary
cochrane-bench reparse-all --tier cc-by --fetch-supplementary
cochrane-bench fetch-data-packages --tier cc-by
cochrane-bench build-task2-evidence --tier cc-by
cochrane-bench fetch-nlm-journals
cochrane-bench resolve-task2-pmids --tier cc-by   # NCBI; answers may differ from the release
cochrane-bench reverify-task2-pmids --tier cc-by --offline
cochrane-bench build-gold --tier cc-by       # needs corrections/cc-by/
```

`--fetch-supplementary` is required: about a third of the reviews (the 2024+ template) carry
their search strategies and Characteristics of studies only in Supplementary Material HTML, and
an XML-only parse cannot reproduce their gold. Task 1 and Task 3 gold depend only on the fetched
files (XML and supplementary HTML) and the corrections. Task 2 gold also
depends on PMID resolution, which queries NCBI and may give other answers today; compare with the
release's `pmid_resolution.jsonl`. The full order of steps is in `docs/METHODS.md`, section 3.

Compare each rebuilt record with the `CHECKSUMS.json` of the data record: a record hash is the
SHA-256 of the record's canonical JSON. PMC may have replaced article files since the release;
the data record's `provenance/input_manifest.jsonl` lists the file MD5 used. Results that depend
on PubMed (PMID resolution, search results) or on language models cannot be re-run identically;
the data record ships those results frozen.

`build-gold --tier cc-by-nc` needs both `corrections/cc-by-nc/` and `corrections/cc-by-nc-nd/`;
without the restricted record, the CC BY-NC-ND reviews cannot be rebuilt.

## Tests

```bash
python -m pytest -q
```

The suite runs offline on synthetic fixtures and needs neither `data/` nor `corrections/`.

## Licence

Code: MIT (`LICENSE`). Data: see each data record.
