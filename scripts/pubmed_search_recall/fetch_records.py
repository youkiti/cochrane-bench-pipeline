#!/usr/bin/env python
"""Cache MEDLINE records for scored search results and their gold-labelled PMIDs."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import threading
from request_limiter import SessionPool, parallel_map, shared_limiter
import random
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_result_sets as sets
import recall_common as c
import run_pubmed as runner
from cochrane_bench.config import Settings
from cochrane_bench.data_io.pubmed_client import EFETCH_URL, _eutils_params
from cochrane_bench.paths import tier_paths


def medline_records(text):
    """Split on PMID fields, retaining the original MEDLINE record text."""
    starts = list(re.finditer(r'^PMID- ([0-9]+)\s*$', text, re.M))
    records = {}
    for i, match in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        pmid = match[1]
        if pmid in records:
            raise runner.SearchFailure('DuplicatePMID')
        records[pmid] = text[match.start():end].strip() + '\n'
    return records


def post_with_retry(session, url, params, *, api_delay=0, sleep=time.sleep, jitter=random.random, limiter=None):
    if url != EFETCH_URL:
        raise runner.SearchFailure('URLNotAllowed')
    limiter = limiter or shared_limiter(api_delay)
    failure = runner.SearchFailure('EmptyMedlinePayload')
    for attempt in range(5):
        status = None
        try:
            with limiter:
                response = session.post(url, data=params, timeout=(10, 120))
            status = response.status_code
            if status >= 400:
                failure = runner.SearchFailure('HTTPError', status)
                if status not in (400, 429) and status < 500:
                    raise failure
            elif re.search(r'^PMID- [0-9]+\s*$', response.text, re.M):
                return response.text
            else:
                failure = runner.SearchFailure('EmptyMedlinePayload', status)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
            failure = runner.SearchFailure(type(exc).__name__, status)
        if attempt < 4:
            sleep(2 ** attempt + jitter())
    raise failure


def collect_pmids(tier, work, *, max_review_records=None):
    print(f'max_review_records={max_review_records}', flush=True)
    excluded_reviews = []
    if max_review_records is not None:
        _, excluded_reviews = sets.load_result_sets(
            tier, work, allow_mismatch=True, max_review_records=max_review_records)
    excluded = {r['pmcid']: r['reason'] for r in excluded_reviews}
    size_pmids = set()
    population = sets.load_population(tier, work)
    gold = {r['pmcid']: r for r in c.read_jsonl(tier_paths(tier)['gold'] / 'task2_search_screen.jsonl')}
    ledgers = {n: sets.compact(runner.optional_rows(work / 'result_sets' / f'{n}.jsonl'))
               for n in sets.TRANSLATORS}
    pmids = set()
    for entry in population:
        review = gold[entry['review']['pmcid']]
        reason = excluded.get(review['pmcid'])
        if reason == 'result_set_failed':
            continue
        target = size_pmids if reason == 'result_set_too_large' else pmids
        target.update(map(str, review['included_pmids']))
        target.update(map(str, review['excluded_pmids']))
        for unit in entry['units']:
            row = ledgers[unit['name']].get(runner.run_key(unit['identity']))
            path = sets.result_path(work, unit['name'], unit['uid'])
            if row and row['status'] == 'ok':
                if not sets.verified_file(path, row):
                    raise ValueError(f'{unit["uid"]}: missing or corrupt result-set file')
                with path.open(encoding='utf-8') as stream:
                    target.update(line.rstrip('\r\n') for line in stream)
    if any(not re.fullmatch(r'[0-9]+', p) for p in pmids):
        raise ValueError('Invalid PMID')
    print(f'excluded_for_size={sum(r["reason"] == "result_set_too_large" for r in excluded_reviews)} '
          f'pmids_saved={sum(p not in pmids for p in size_pmids)}', flush=True)
    return pmids


def cached_pmids(path):
    fetched = set()
    if path.exists():
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if row.get('medline_text'):
                        fetched.add(row['pmid'])
                    else:
                        fetched.discard(row['pmid'])
    return fetched


def fetch_pmids(pmids, work, *, session=None, settings=None, api_delay=None, sleep=time.sleep,
                workers=4, batch_size=200):
    settings = settings or Settings()
    api_delay = (0.12 if settings.pubmed_api_key else 0.4) if api_delay is None else api_delay
    if api_delay < 0:
        raise ValueError('delay must be nonnegative')
    if any(not isinstance(p, str) or not re.fullmatch(r'[0-9]+', p) for p in pmids):
        raise ValueError('Invalid PMID')
    limiter = shared_limiter(api_delay, workers)
    if batch_size < 1:
        raise ValueError('batch size must be positive')
    persistence_lock = threading.Lock()
    path = work / 'records' / 'medline_cache.jsonl'
    pending = sorted(set(pmids) - cached_pmids(path), key=int)
    totals = dict(requested=len(pending), fetched=0, not_returned=0, skipped=len(set(pmids)) - len(pending))
    owned = session is None
    session = SessionPool(requests.Session) if owned else session

    def fetch(ids):
        params = dict(_eutils_params(settings.pubmed_email, settings.pubmed_api_key),
                      db='pubmed', rettype='medline', retmode='text', id=','.join(ids))
        try:
            records = medline_records(post_with_retry(session, EFETCH_URL, params,
                                      api_delay=api_delay, sleep=sleep, limiter=limiter))
        except runner.SearchFailure as exc:
            if exc.error_class != 'EmptyMedlinePayload':
                raise
            records = {}
        if not records.keys() <= set(ids):
            raise runner.SearchFailure('UnexpectedPMID')
        return records

    def process(start):
        batch = pending[start:start + batch_size]
        records = fetch(batch)
        missing = [p for p in batch if p not in records]
        for found in parallel_map(lambda p: fetch([p]), missing, workers):
            records.update(found)
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        rows = [dict(pmid=p, medline_text=records[p], fetched_at=now) if p in records else
                dict(pmid=p, status='not_returned', checked_at=now) for p in batch]
        with persistence_lock:
            sets.append_rows(path, runner.redact(rows, settings.pubmed_api_key))
            totals['fetched'] += len(records)
            totals['not_returned'] += len(batch) - len(records)
            print(f'[{start // batch_size + 1}/{(len(pending) + batch_size - 1) // batch_size}] '
                  f'requested={len(batch)} fetched={len(records)} '
                  f'not_returned={len(batch) - len(records)}', flush=True)

    try:
        if not pending:
            print('0 pending PMIDs', flush=True)
        parallel_map(process, range(0, len(pending), batch_size), workers)
    finally:
        if owned:
            session.close()
    print(' '.join(f'{k}={v}' for k, v in totals.items()), flush=True)
    return totals


def run(tier, work, *, max_review_records=None, **kwargs):
    return fetch_pmids(collect_pmids(tier, work, max_review_records=max_review_records), work, **kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    c.arguments(parser)
    parser.add_argument('--max-review-records', type=int)
    parser.add_argument('--api-delay', type=float)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=200)
    args = parser.parse_args(argv)
    try:
        for tier, work in c.work_dirs(args):
            run(tier, work, api_delay=args.api_delay, workers=args.workers, batch_size=args.batch_size,
                max_review_records=args.max_review_records)
    except runner.SearchFailure as exc:
        raise SystemExit(str(exc)) from None


if __name__ == '__main__':
    main()
