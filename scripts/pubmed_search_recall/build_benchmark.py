#!/usr/bin/env python
"""Build local search-and-screening labels and RIS inputs from cached PubMed data."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sqlite3
import tempfile
import time
from contextlib import closing
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_result_sets as sets
import recall_common as c
import report
from cochrane_bench.paths import data_root, tier_paths

LABELS = ('included', 'fulltext_excluded', 'abstract_excluded')


def medline_fields(text):
    fields = defaultdict(list)
    tag = None
    for line in text.splitlines():
        match = re.match(r'^([A-Z0-9]{2,4}) *- (.*)$', line)
        if match:
            tag = match[1]
            fields[tag].append(match[2].strip())
        elif line.startswith('      ') and tag:
            fields[tag][-1] += ' ' + line.strip()
    return fields


def medline_to_ris(pmid, text):
    fields = medline_fields(text)
    if fields.get('PMID') != [pmid]:
        raise ValueError(f'{pmid}: cached MEDLINE PMID does not match')
    lines = []

    def add(tag, value):
        lines.append(f'{tag}  - {value}\n')

    add('TY', 'JOUR')
    add('ID', pmid)
    add('AN', pmid)
    title_source = 'TI' if fields.get('TI') else 'BTI'
    for source, target in [(title_source, 'TI'), ('AB', 'AB')]:
        for value in fields.get(source, []):
            add(target, value)
    for author in fields.get('FAU') or fields.get('AU', []):
        add('AU', author)
    for date in fields.get('DP', []):
        year = re.search(r'\b[0-9]{4}\b', date)
        if year:
            add('PY', year[0])
        add('DA', date)
    for source, target in [('JT', 'JO'), ('JT', 'T2'), ('TA', 'J2'), ('VI', 'VL'), ('IP', 'IS')]:
        for value in fields.get(source, []):
            add(target, value)
        if target == 'T2' and fields.get('TI'):
            for value in fields.get('BTI', []):
                add('T2', value)
    for pages in fields.get('PG', []):
        start, separator, end = pages.partition('-')
        add('SP', start)
        if separator:
            add('EP', end)
    dois = []
    for value in [*fields.get('LID', []), *fields.get('AID', [])]:
        match = re.fullmatch(r'(.*?)\s*\[doi\]', value)
        if match and match[1].strip() not in dois:
            dois.append(match[1].strip())
    for doi in dois:
        add('DO', doi)
    for source, target in [('IS', 'SN'), ('LA', 'LA'), ('MH', 'KW'), ('OT', 'KW'), ('PT', 'M3')]:
        for value in fields.get(source, []):
            add(target, value)
    add('UR', f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/')
    add('ER', '')
    return ''.join(lines) + '\n'


def jsonl(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)


def gold_label(gold, pmid, included, excluded):
    label = 'included' if pmid in included else 'fulltext_excluded' if pmid in excluded else 'abstract_excluded'
    study, reason = None, None
    if label != 'abstract_excluded':
        study = gold.get('pmid_to_study_id', {}).get(pmid)
        study = [study] if isinstance(study, str) else study
    if label == 'fulltext_excluded':
        reasons = [r for r in gold.get('excluded_reasons', []) if pmid in r.get('pmids', [])]
        study = study or sorted({r['study_id'] for r in reasons if r.get('study_id')}) or None
        reason = '; '.join(sorted({r['reason'] for r in reasons if r.get('reason')})) or None
    return dict(pmid=pmid, label=label, study_id=sorted(set(study)) if study else None, exclusion_reason=reason)


def fingerprint(path):
    try:
        shown = path.resolve().relative_to(data_root().resolve()).as_posix()
    except ValueError:
        shown = path.name
    return dict(path=shown, sha256=sets.sha256(path) if path.exists() else None)


def cache_signature(path):
    stat = path.stat() if path.exists() else None
    return dict(source=str(path.resolve()), size=stat.st_size if stat else None,
                mtime_ns=stat.st_mtime_ns if stat else None)


def record_index(cache_path, index_path=None):
    """Atomically index the last row for each PMID without retaining the cache."""
    index_path = index_path or cache_path.with_suffix('.sqlite')
    if index_path.resolve() == cache_path.resolve():
        raise ValueError('Index must not replace the MEDLINE cache')
    signature = cache_signature(cache_path)
    if index_path.exists():
        with closing(sqlite3.connect(index_path)) as connection:
            metadata = dict(connection.execute('SELECT key, value FROM metadata'))
        if all(json.loads(metadata.get(key, 'null')) == value for key, value in signature.items()):
            return index_path
    index_path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=index_path.name + '.', suffix='.tmp', dir=index_path.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        with closing(sqlite3.connect(temporary)) as connection:
            connection.execute('CREATE TABLE records (pmid TEXT PRIMARY KEY, medline_text TEXT, status TEXT)')
            connection.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
            batch, lines = [], 0
            def insert_batch():
                with connection:
                    connection.executemany('INSERT OR REPLACE INTO records VALUES (?, ?, ?)', batch)
                batch.clear()
            if cache_path.exists():
                with cache_path.open(encoding='utf-8') as stream:
                    for line in stream:
                        lines += 1
                        if line.strip():
                            row = json.loads(line)
                            text = row.get('medline_text')
                            batch.append((row['pmid'], text, 'fetched' if text else row.get('status')))
                            if len(batch) >= 1000:
                                insert_batch()
            insert_batch()
            if cache_signature(cache_path) != signature:
                raise ValueError('MEDLINE cache changed while building its index')
            with connection:
                connection.executemany('INSERT INTO metadata VALUES (?, ?)',
                                       [(key, json.dumps(value)) for key, value in
                                        dict(signature, lines=lines).items()])
        os.replace(temporary, index_path)
    finally:
        temporary.unlink(missing_ok=True)
    return index_path


def record_chunks(connection, pmids):
    """Yield numerically ordered chunks with at most 900 cached MEDLINE records."""
    ordered = sorted(pmids, key=int)
    for start in range(0, len(ordered), 900):
        chunk = ordered[start:start + 900]
        placeholders = ','.join('?' for _ in chunk)
        texts = dict(connection.execute(
            f'SELECT pmid, medline_text FROM records WHERE pmid IN ({placeholders})', chunk))
        yield chunk, texts


def publish(staging, output_dir):
    """Replace a directory using sibling renames, restoring it if publication fails."""
    backup = None
    if output_dir.exists():
        backup = Path(tempfile.mkdtemp(prefix=output_dir.name + '.old-', dir=output_dir.parent))
        backup.rmdir()
        output_dir.rename(backup)
    try:
        staging.rename(output_dir)
    except BaseException:
        if backup is not None:
            backup.rename(output_dir)
        raise
    if backup is not None:
        shutil.rmtree(backup)


def build(tier, work, output_dir=None, *, allow_mismatch=False, index_path=None,
          max_review_records=None):
    print(f'max_review_records={max_review_records}', file=sys.stderr, flush=True)
    started = time.perf_counter()
    paths = tier_paths(tier)
    output_dir = output_dir or paths['gold'].parent / 'search_screen_benchmark'
    population, excluded_reviews = sets.load_result_sets(
        tier, work, allow_mismatch=allow_mismatch, max_review_records=max_review_records)
    task1_path, task2_path = (paths['gold'] / name for name in ('task1_protocol.jsonl', 'task2_search_screen.jsonl'))
    task1 = {r['pmcid']: r for r in c.read_jsonl(task1_path)}
    task2 = {r['pmcid']: r for r in c.read_jsonl(task2_path)}
    for entry in population:
        pmcid = entry['review']['pmcid']
        gold = task2[pmcid]
        task1[pmcid]['cochrane_id']
        included, excluded = set(gold['included_pmids']), set(gold['excluded_pmids'])
        if included & excluded:
            raise ValueError(f'{pmcid}: included and fulltext_excluded conflict: {sorted(included & excluded, key=int)}')
        if included != set(entry['review']['included_pmids']):
            raise ValueError(f'{pmcid}: stale selected included PMIDs; rerun selection and recall')
        strategy = entry['units'][0]['strategy']
        for unit in entry['units']:
            if any(unit['strategy'][key] != strategy[key] for key in ('cutoff_date', 'cutoff_basis')):
                raise ValueError(f'{pmcid}: inconsistent cutoffs')
            tree, _ = sets.inline_final(unit['translation'])
            clause = sets.date_clause(dt.date(1800, 1, 1), dt.date.fromisoformat(strategy['cutoff_date']))
            sets.query_text(tree, [clause])
    cache_path = work / 'records' / 'medline_cache.jsonl'
    signature = cache_signature(cache_path)
    indexed = record_index(cache_path, index_path)
    print(f'index_path={indexed} index_seconds={time.perf_counter() - started:.3f}', file=sys.stderr, flush=True)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output_dir.name + '.staging-', dir=output_dir.parent))
    try:
        with closing(sqlite3.connect(indexed)) as connection:
            result = generate(tier, work, staging, population, excluded_reviews, task1, task2, connection,
                              max_review_records=max_review_records)
        if cache_signature(cache_path) != signature:
            raise ValueError('MEDLINE cache changed during build')
        publish(staging, output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f'build_seconds={time.perf_counter() - started:.3f}', file=sys.stderr, flush=True)
    print(json.dumps(result[1], ensure_ascii=False, sort_keys=True, indent=2))
    return result


def generate(tier, work, output_dir, population, excluded_reviews, task1, task2, connection,
             *, max_review_records=None):
    paths = tier_paths(tier)
    task1_path, task2_path = (paths['gold'] / name for name in ('task1_protocol.jsonl', 'task2_search_screen.jsonl'))
    cache_path = work / 'records' / 'medline_cache.jsonl'
    references = dict(gold=[fingerprint(task1_path), fingerprint(task2_path)],
                      report=fingerprint(paths['reports'] / 'pubmed_search_recall.jsonl'),
                      reviews=fingerprint(work / 'reviews.jsonl'),
                      strategies=fingerprint(work / 'strategies.jsonl'),
                      records=fingerprint(cache_path),
                      translations={n: fingerprint(work / 'translations' / f'{n}.jsonl') for n in sets.TRANSLATORS},
                      result_sets=[])
    reviews = []
    totals = Counter({label: 0 for label in LABELS})
    def generate_review(entry):
        pmcid = entry['review']['pmcid']
        gold = task2[pmcid]
        included, excluded = set(gold['included_pmids']), set(gold['excluded_pmids'])
        by_translator = {n: set() for n in sets.TRANSLATORS}
        units, mismatches = [], []
        for unit in entry['units']:
            by_translator[unit['name']].update(unit['pmids'])
            strategy, row = unit['strategy'], unit['translation']
            tree, _ = sets.inline_final(row)
            clause = sets.date_clause(dt.date(1800, 1, 1), dt.date.fromisoformat(strategy['cutoff_date']))
            unit_fingerprint = fingerprint(unit['path'])
            references['result_sets'].append(unit_fingerprint)
            units.append(dict(strategy_index=row['strategy_index'], segment=row['segment'],
                              database=strategy['database'], translator=unit['name'],
                              query=sets.query_text(tree, [clause]), count=len(unit['pmids']),
                              translation_sha=unit['identity']['translation_sha'], result_set=unit_fingerprint))
            if unit['mismatch']:
                mismatches.append(dict(strategy_index=row['strategy_index'], segment=row['segment'],
                                       translator=unit['name'],
                                       ledger_difference=unit['ledger'].get('consistency_difference', []),
                                       current_difference=unit['current_consistency'].get('consistency_difference', [])))
        pmids = set().union(*by_translator.values())
        missing = []
        counts = {label: 0 for label in LABELS}
        labels_path = output_dir / 'labels' / f'{pmcid}.jsonl'
        ris_path = output_dir / 'ris' / f'{pmcid}.ris'
        labels_path.parent.mkdir(exist_ok=True)
        ris_path.parent.mkdir(exist_ok=True)
        with labels_path.open('w', encoding='utf-8', newline='\n') as labels, \
                ris_path.open('w', encoding='utf-8', newline='\n') as ris:
            for chunk, texts in record_chunks(connection, pmids):
                for pmid in chunk:
                    label = gold_label(gold, pmid, included, excluded)
                    label['retrieved_by'] = [n for n in sets.TRANSLATORS if pmid in by_translator[n]]
                    labels.write(jsonl([label]))
                    counts[label['label']] += 1
                    text = texts.get(pmid)
                    if text:
                        ris.write(medline_to_ris(pmid, text))
                    else:
                        missing.append(pmid)
        totals.update(counts)
        studies = {s for p in included for s in report.study_ids(gold, p)}
        found_studies = {s for p in included & pmids for s in report.study_ids(gold, p)}
        strategy = entry['units'][0]['strategy']
        return dict(pmcid=pmcid, cochrane_id=task1[pmcid]['cochrane_id'], tier=tier,
                            cutoff_date=strategy['cutoff_date'], cutoff_basis=strategy['cutoff_basis'],
                            units=units, n_records=len(pmids), counts=counts, n_included_pmids=len(included),
                            included_not_retrieved=sorted(included - pmids, key=int),
                            fulltext_excluded_not_retrieved=sorted(excluded - pmids, key=int),
                            included_recall=report.fraction(len(included & pmids), len(included)),
                            n_included_studies=len(studies), included_studies_retrieved=len(found_studies),
                            included_study_recall=report.fraction(len(found_studies), len(studies)),
                            included_studies_without_pmids=len(gold.get('included_without_pmid', [])),
                            records_missing=missing, consistency_mismatches=mismatches,
                            reference=dict(gold=references['gold'], translations=references['translations'],
                                           result_sets=[u['result_set'] for u in units]))
    for entry in population:
        with sets.review_pmids(entry):
            reviews.append(generate_review(entry))
    summary = dict(tier=tier, reviews=len(reviews), excluded_reviews=excluded_reviews,
                   max_review_records=max_review_records,
                   records=sum(r['n_records'] for r in reviews),
                   label_totals=dict(totals), records_missing=sum(len(r['records_missing']) for r in reviews),
                   included_not_retrieved=sum(len(r['included_not_retrieved']) for r in reviews),
                   fulltext_excluded_not_retrieved=sum(len(r['fulltext_excluded_not_retrieved']) for r in reviews),
                   pmid_micro_recall=report.fraction(totals['included'], sum(r['n_included_pmids'] for r in reviews)),
                   pmid_macro_recall=report.fraction(sum(r['included_recall'] for r in reviews), len(reviews)),
                   study_micro_recall=report.fraction(sum(r['included_studies_retrieved'] for r in reviews),
                                                      sum(r['n_included_studies'] for r in reviews)),
                   study_macro_recall=report.fraction(sum(r['included_study_recall'] for r in reviews), len(reviews)),
                   reference=references)
    c.atomic_text(output_dir / 'reviews.jsonl', jsonl(reviews))
    c.atomic_text(output_dir / 'summary.json', json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    c.atomic_text(output_dir / 'README.md', datasheet(summary))
    return reviews, summary


def datasheet(summary):
    exclusions = '\n'.join(
        f"- {review['pmcid']}: {review['reason']} "
        + (f"({', '.join(f'{name}={status}' for name, status in review['translators'].items())})."
           if review['reason'] == 'translation_incomplete' else f"(n_records={review['n_records']})." if review['reason'] == 'result_set_too_large' else
           f"({', '.join(sorted({unit['error_class'] for unit in review['units']}))}).")
        for review in summary['excluded_reviews']) or 'None.'
    size_policy = (f"Reviews with a search-result union above {summary['max_review_records']} records "
                   "are also excluded; their n_records is listed below and in summary.json.\n"
                   if summary.get('max_review_records') is not None else '')
    return f'''# Search-and-screening benchmark ({summary['tier']})

This local dataset contains {summary['reviews']} reviews and {summary['records']} review-record
pairs. Counts sum across reviews; the same PMID can occur in several reviews.

- `reviews.jsonl`: review metadata, pasteable queries including entry-date cutoff,
  unit counts, recall, missed gold PMIDs, missing metadata and input SHA-256 values.
- `labels/<PMCID>.jsonl`: PMID, label, study IDs, exclusion reason and translators
  that retrieved the record. Study IDs preserve multiple mappings when present.
- `ris/<PMCID>.ris`: screening inputs with bibliographic metadata and abstracts;
  labels are not embedded. Records without cached MEDLINE text are omitted from
  RIS and listed as `records_missing`; they remain in the labels and result set.
  Book and report titles in MEDLINE `BTI` supply the RIS title when `TI` is absent,
  while a chapter's book title is written as `T2`.
- `summary.json`: aggregate counts, PMID/study micro and macro recall, references,
  and `excluded_reviews` with failed units and error classes.

Population comprises reviews scored complete by `report.py` for both rules and
model-opus, except reviews with current deterministic result-set failures
(`SliceTooLarge`, `ResultTooLarge`, `WildcardLimit`, `OperatorLimit`). All units of
those reviews are excluded from labels, RIS, review rows and aggregate counts.
Selected reviews not complete for both translators are listed in `excluded_reviews`
with reason `translation_incomplete`, translator statuses and per-translator
`missing_units` as stored in the report; they contribute no benchmark outputs or totals.
Other failed, missing, stale or corrupt results still prevent a build.
{size_policy}Every selected MEDLINE/PubMed strategy and segment of retained reviews is included. The
search result is the UNION of rules and Opus translations. Source date restrictions
are removed where the translator can remove them cleanly (retained restrictions
remain visible in the query). The cutoff is PubMed entry date (`edat`), from
1800-01-01 through the last incorporated MEDLINE search date, inclusive. Month-only
cutoffs use the month's final day. No history references are used; Boolean sets
are combined locally and large searches are split into entry-date ranges.

Task 2 gold `included_pmids` gives `included`; `excluded_pmids` gives
`fulltext_excluded`; every other retrieved PMID is `abstract_excluded`.
Abstract exclusion is inferred, not reviewer-reported. Reasons are attached only
when a gold exclusion-reason row explicitly names the PMID. Gold PMIDs the search
did not return are listed separately and are NOT added to the result set. A study
is retrieved if any included PMID is found; unmapped PMIDs are singleton studies.
Studies without PMIDs are outside the study-recall denominator. Present-day PubMed
indexing and translation approximations can differ from the historical search;
an entry-date cutoff does not reconstruct a historical database snapshot.
A single date slice above 9,999 records cannot be fetched and fails the unit.
Consistency mismatches require an explicit override and are listed per review.

Review-derived labels follow the tier's licence ({summary['tier']}). Abstracts in
the RIS are the publishers' copyright and must not be redistributed without
checking. These files are kept locally under gitignored data; publishing is a
separate decision.

Excluded reviews:

{exclusions}

Counts: included={summary['label_totals']['included']},
fulltext_excluded={summary['label_totals']['fulltext_excluded']},
abstract_excluded={summary['label_totals']['abstract_excluded']},
missing MEDLINE={summary['records_missing']}.
PMID recall (micro/macro): {summary['pmid_micro_recall']} / {summary['pmid_macro_recall']}.
Study recall (micro/macro): {summary['study_micro_recall']} / {summary['study_macro_recall']}.
'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    c.arguments(parser)
    parser.add_argument('--max-review-records', type=int)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--index-path', type=Path, help='SQLite cache index (a directory when --tier all)')
    parser.add_argument('--allow-mismatch', action='store_true')
    args = parser.parse_args(argv)
    for tier, work in c.work_dirs(args):
        destination = args.output_dir / tier if args.output_dir and args.tier == 'all' else args.output_dir
        index = args.index_path / tier / 'medline_cache.sqlite' if args.index_path and args.tier == 'all' else args.index_path
        build(tier, work, destination, allow_mismatch=args.allow_mismatch, index_path=index,
              max_review_records=args.max_review_records)


if __name__ == '__main__':
    main()
