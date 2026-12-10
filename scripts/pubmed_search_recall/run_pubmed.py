#!/usr/bin/env python
"""Execute translated search units with durable, resumable PubMed results."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from request_limiter import shared_limiter
import recall_common as c
import pubmed_query as pq
from cochrane_bench.config import Settings
from cochrane_bench.data_io.pubmed_client import ESEARCH_URL, _eutils_params

KEY_FIELDS = ('tier', 'pmcid', 'strategy_index', 'segment', 'translator', 'translation_sha', 'method',
              'cutoff_date', 'included_sha')


def translator_name(value):
    if not re.fullmatch(r'rules|model-[A-Za-z0-9_.-]+', value):
        raise argparse.ArgumentTypeError('expected rules or model-<label>')
    return value


def translation_sha(row):
    payload = {k: row[k] for k in ('steps', 'final_step')}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode('utf-8')).hexdigest()


def unit_id(row):
    return tuple(row[k] for k in ('pmcid', 'strategy_index', 'segment'))


def run_key(row):
    return tuple(row[k] for k in KEY_FIELDS)


def identity(row, name, strategy, included):
    return dict(tier=row['tier'], pmcid=row['pmcid'], strategy_index=row['strategy_index'],
                segment=row['segment'], translator=name, translation_sha=translation_sha(row),
                method='client_eval_v1', cutoff_date=strategy['cutoff_date'],
                included_sha=hashlib.sha256('\n'.join(sorted(set(map(str, included)))).encode('utf-8')).hexdigest())


def compact(rows):
    return {run_key(row): row for row in rows if row.get('method') == 'client_eval_v1'
            and all(field in row for field in KEY_FIELDS)}


def optional_rows(path):
    return c.read_jsonl(path) if path.exists() else []


class SearchFailure(Exception):
    def __init__(self, error_class, status=None, webenv=False):
        self.error_class = error_class
        self.status = status
        self.webenv = webenv
        super().__init__(error_class + (f' HTTP {status}' if status is not None else ''))


def post_with_retry(session, url, params, *, api_delay=0, sleep=time.sleep, jitter=random.random, limiter=None):
    """Retry only the allowlisted endpoint; never expose request exception text."""
    if url != ESEARCH_URL:
        raise SearchFailure('URLNotAllowed')
    limiter = limiter or shared_limiter(api_delay)
    failure = SearchFailure('InvalidPayload')
    for attempt in range(5):
        status = None
        try:
            with limiter:
                response = session.post(url, data=params, timeout=(10, 120))
            status = response.status_code
            if status >= 400:
                failure = SearchFailure('HTTPError', status)
                if status not in (400, 429) and status < 500:
                    raise failure
            else:
                try:
                    result = response.json()['esearchresult']
                    error = result.get('ERROR')
                    if error:
                        if 'number of wildcards' in str(error).lower():
                            raise SearchFailure('WildcardLimit')
                        if 'number of boolean operators' in str(error).lower():
                            raise SearchFailure('OperatorLimit')
                        history = bool(re.search(r'webenv|history|query\s*key|query\s*#', str(error), re.I))
                        failure = SearchFailure('EsearchError', status, history)
                    else:
                        int(result['count'])
                        return result
                except (ValueError, KeyError, TypeError, AttributeError):
                    failure = SearchFailure('InvalidPayload', status)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
            failure = SearchFailure(type(exc).__name__, status)
        if attempt < 4:
            sleep(2 ** attempt + jitter())
    raise failure


def redact(value, secret):
    if isinstance(value, str):
        return value.replace(secret, '[REDACTED]') if secret else value
    if isinstance(value, list):
        return [redact(v, secret) for v in value]
    if isinstance(value, dict):
        return {redact(k, secret): redact(v, secret) for k, v in value.items()}
    return value


def normalise_qualifier_ampersands(query):
    return re.sub(r'"[^"]*"(?=\[(?:mh|majr|sh|MeSH Terms|MeSH Subheading))',
                  lambda match: match[0].replace(' & ', ' and '), query, flags=re.I)


class DiagnosticList(list):
    """Insertion-ordered JSON list with a persistent hashable membership index."""
    def __init__(self, values=()):
        super().__init__(values)
        self.seen = set()
        self.unhashable = []
        for value in values:
            try:
                self.seen.add(value)
            except TypeError:
                self.unhashable.append(value)

    def add(self, item):
        try:
            if item in self.seen or item in self.unhashable:
                return
            self.seen.add(item)
        except TypeError:
            if item in self:
                return
            self.unhashable.append(item)
        self.append(item)


def merge_diagnostics(target, source):
    for key, value in source.items():
        if isinstance(value, list):
            values = target.setdefault(key, DiagnosticList())
            if not isinstance(values, DiagnosticList):
                values = target[key] = DiagnosticList(values)
            for item in value:
                values.add(item)
        else:
            target[key] = value


def execute_unit(row, strategy, included, session, settings, api_delay, sleep=time.sleep):
    c.validate_translation(row)
    c.check_sources(row, strategy)
    date = dt.date.fromisoformat(strategy['cutoff_date']).strftime('%Y/%m/%d')
    clause = f'("1800/01/01"[edat] : "{date}"[edat])'
    included = set(map(str, included))
    if any(not re.fullmatch(r'\d+', p) for p in included):
        raise ValueError('Invalid PMID')
    env, keys, sets, steps = None, {}, {}, []

    def search(term, retmax=0, history=False):
        nonlocal env
        params = dict(_eutils_params(settings.pubmed_email, settings.pubmed_api_key),
                      db='pubmed', retmode='json', term=term, retmax=retmax)
        if history:
            params['usehistory'] = 'y'
            if env:
                params['WebEnv'] = env
        result = post_with_retry(session, ESEARCH_URL, params, api_delay=api_delay, sleep=sleep)
        if history:
            if not result.get('webenv') or not result.get('querykey'):
                raise SearchFailure('MissingHistory', webenv=True)
            env = result['webenv']
        return result

    def diagnostics(result, observed):
        for source, target in [('warninglist', 'warnings'), ('errorlist', 'errors')]:
            merge_diagnostics(observed[target], result.get(source, {}))

    def uids(pmids, prefix='', suffix='', observed=None):
        found = set()
        values = sorted(pmids)
        for start in range(0, len(values), 200):
            chunk = values[start:start + 200]
            term = prefix + '(' + ' OR '.join(p + '[uid]' for p in chunk) + ')' + suffix
            result = search(term, len(chunk))
            if observed is not None:
                diagnostics(result, observed)
            ids = result.get('idlist')
            if (not isinstance(ids, list) or len(ids) != int(result['count'])
                    or not set(map(str, ids)) <= set(chunk)):
                raise SearchFailure('InvalidUIDPayload')
            found.update(map(str, ids))
        return found

    def evaluate(node, observed):
        uid_operators = max(0, min(len(included), 200) - 1)
        available_ops = pq.OPERATOR_BUDGET - uid_operators - 2 - pq.filter_operators(clause)
        pending, values = [('visit', node)], []
        while pending:
            action, current = pending.pop()
            if action == 'combine':
                operator, size = current
                operands = values[-size:]
                del values[-size:]
                combined = operands[0].copy()
                for operand in operands[1:]:
                    if operator == 'AND':
                        combined.intersection_update(operand)
                    elif operator == 'OR':
                        combined.update(operand)
                    else:
                        combined.difference_update(operand)
                values.append(combined)
                continue
            if current[0] == 'ref':
                assert current[1] in sets
                values.append(sets[current[1]])
                continue
            ref_free = not pq.refs(current)
            budget = pq.wildcards(current)
            operator_cost = pq.operators(current)
            failure = 'WildcardLimit' if budget > 200 else 'OperatorLimit'
            if ref_free and budget <= 200 and operator_cost <= available_ops:
                try:
                    values.append(uids(included, f'({pq.render(current)}) AND ',
                                       f' AND {clause}', observed))
                    continue
                except SearchFailure as exc:
                    if exc.error_class not in ('WildcardLimit', 'OperatorLimit'):
                        raise
                    failure = exc.error_class
            if current[0] == 'leaf':
                raise SearchFailure(failure)
            children = current[1]
            if ref_free and current[0] == 'OR' and (budget > 200 or operator_cost > available_ops):
                groups, group, total, total_ops = [], [], 0, 0
                for child in children:
                    cost = pq.wildcards(child)
                    child_ops = pq.operators(child)
                    if group and (total + cost > 200 or total_ops + child_ops + 1 > available_ops):
                        groups.append(group[0] if len(group) == 1 else ('OR', group))
                        group, total, total_ops = [], 0, 0
                    total_ops += child_ops + bool(group)
                    group.append(child)
                    total += cost
                if group:
                    groups.append(group[0] if len(group) == 1 else ('OR', group))
                children = groups
            pending.append(('combine', (current[0], len(children))))
            pending.extend(('visit', child) for child in reversed(children))
        return values[0]

    prepared = []
    for step in row['steps']:
        if step['query'] is None:
            continue
        query = normalise_qualifier_ampersands(step['query'])
        tree = pq.parse(query)
        observed = dict(step=step['step'], count=None, warnings={}, errors={},
                        reported_hits=step['reported_hits'], fidelity=step['fidelity'],
                        qualifier_ampersand_normalised=query != step['query'])
        sets[step['step']] = evaluate(tree, observed)
        steps.append(observed)
        prepared.append((step['step'], tree, observed))

    def count_query(node):
        return pq.render(node, reference=lambda number: '#' + keys[number])

    for number, tree, observed in prepared:
        if not pq.refs(tree) <= keys.keys():
            observed['count_error'] = 'upstream_count_unavailable'
            continue
        try:
            result = search(f'({count_query(tree)}) AND {clause}', history=True)
            diagnostics(result, observed)
            if any(str(message).startswith('Wrong subquery') for message in
                   result.get('warninglist', {}).get('outputmessages', [])):
                raise SearchFailure('history_evicted')
            keys[number] = str(result['querykey'])
            observed.update(query_key=keys[number], count=int(result['count']),
                            querytranslation=result.get('querytranslation'))
        except SearchFailure as exc:
            observed['count_error'] = exc.error_class

    retrieved = sets[row['final_step']]
    missed = included - retrieved
    exists = uids(missed)
    within = uids(missed, suffix=f' AND {clause}')
    return dict(status='ok', cutoff_date=strategy['cutoff_date'], webenv_restarts=0,
                steps=steps, final_step=row['final_step'],
                final_count=next(s['count'] for s in steps if s['step'] == row['final_step']),
                included=len(included), retrieved=sorted(retrieved), missed=sorted(missed),
                missed_in_pubmed=sorted(exists), missed_within_cutoff=sorted(within),
                membership={str(number): sorted(members) for number, members in sets.items()})


def run(tier, work, name, *, session=None, settings=None, limit=None, api_delay=None,
        retry_failed=True, sleep=time.sleep):
    translator_name(name)
    settings = settings or Settings()
    if api_delay is None:
        api_delay = 0.12 if settings.pubmed_api_key else 0.4
    if api_delay < 0 or (limit is not None and limit < 0):
        raise ValueError('delay and limit must be nonnegative')
    rows = [r for r in c.read_jsonl(work / 'translations' / f'{name}.jsonl') if r['tier'] == tier]
    rows = list({unit_id(r): r for r in rows}.values())
    strategies = {(s['pmcid'], s['strategy_index']): s for s in c.read_jsonl(work / 'strategies.jsonl')}
    reviews = {r['pmcid']: r for r in c.read_jsonl(work / 'reviews.jsonl')}
    path = work / 'runs' / f'{name}.jsonl'
    previous = compact(optional_rows(path))
    pending, skipped = [], 0
    for row in rows:
        current = identity(row, name, strategies[(row['pmcid'], row['strategy_index'])],
                           reviews[row['pmcid']]['included_pmids'])
        old = previous.get(run_key(current))
        if old and (old['status'] == 'ok' or not retry_failed):
            skipped += 1
        else:
            pending.append(row)
    if limit is not None:
        pending = pending[:limit]
    counts = dict(ok=0, failed=0, skipped=skipped)
    if not pending:
        print('0 pending units')
    owned = session is None
    session = requests.Session() if owned else session
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(pending, 1):
            result = identity(row, name, strategies[(row['pmcid'], row['strategy_index'])],
                              reviews[row['pmcid']]['included_pmids'])
            try:
                result.update(execute_unit(row, strategies[(row['pmcid'], row['strategy_index'])],
                                          reviews[row['pmcid']]['included_pmids'], session, settings,
                                          api_delay, sleep))
            except Exception as exc:
                safe = exc if isinstance(exc, SearchFailure) else SearchFailure(type(exc).__name__)
                result.update(status='failed', error_class=safe.error_class, error_message=str(safe),
                              webenv_restarts=getattr(exc, 'webenv_restarts', 0))
            result['run_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
            result = redact(result, settings.pubmed_api_key)
            with path.open('a', encoding='utf-8', newline='\n') as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            counts[result['status']] += 1
            progress = (f"final={result['final_count']} retrieved={len(result['retrieved'])}/{result['included']}"
                        if result['status'] == 'ok' else f"failed={result['error_message']}")
            print(f"[{i}/{len(pending)}] {row['pmcid']} s{row['strategy_index']} g{row['segment']} {progress}", flush=True)
    finally:
        if owned:
            session.close()
    print(' '.join(f'{key}={value}' for key, value in counts.items()))
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    c.arguments(parser)
    parser.add_argument('--translator', required=True, type=translator_name)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--api-delay', type=float)
    parser.add_argument('--retry-failed', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    failed = False
    for tier, work in c.work_dirs(args):
        failed |= bool(run(tier, work, args.translator, limit=args.limit, api_delay=args.api_delay,
                           retry_failed=args.retry_failed)['failed'])
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
