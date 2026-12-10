#!/usr/bin/env python
"""Fetch complete, history-free PubMed result sets for scored search units."""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import threading
from request_limiter import SessionPool, parallel_map, shared_limiter
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pubmed_query as pq
import recall_common as c
import run_pubmed as runner
from cochrane_bench.config import Settings
from cochrane_bench.data_io.pubmed_client import ESEARCH_URL, _eutils_params
from cochrane_bench.paths import tier_paths

TRANSLATORS = ('rules', 'model-opus')
BUDGET = 250
OPERATOR_BUDGET = pq.OPERATOR_BUDGET
operators = pq.operators
filter_operators = pq.filter_operators
MAX_IDS = 9999
MAX_INTERMEDIATE = 2_000_000
METHOD = 'full_set_v1'
DETERMINISTIC_FAILURES = frozenset({'SliceTooLarge', 'ResultTooLarge', 'WildcardLimit', 'OperatorLimit'})


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def append_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def date_clause(start, end):
    return f'("{start:%Y/%m/%d}"[edat] : "{end:%Y/%m/%d}"[edat])'


def query_text(node, filt):
    return ' AND '.join(f'({text})' for text in [pq.render(node), *filt])


def inline_final(row):
    """Return a reference-free tree and node-identity -> source-step provenance."""
    parsed, owners = {}, {}
    for step in row['steps']:
        if step['query'] is not None:
            parsed[step['step']] = pq.parse(runner.normalise_qualifier_ampersands(step['query']))
    expanded, visiting = {}, set()

    def step_tree(number):
        if number in visiting:
            raise ValueError('Cyclic step reference')
        if number not in expanded:
            visiting.add(number)
            expanded[number] = walk(parsed[number], number)
            visiting.remove(number)
        return expanded[number]

    def walk(node, owner):
        if node[0] == 'ref':
            child = step_tree(node[1])
            # A wrapper retains the referencing step without mutating a shared subtree.
            result = ('AND', [child])
        elif node[0] == 'leaf':
            result = ('leaf', node[1])
        else:
            result = (node[0], [walk(child, owner) for child in node[1]])
        owners[id(result)] = owner
        return result

    tree = step_tree(row['final_step'])
    assert not pq.refs(tree)
    return tree, owners


class Evaluator:
    def __init__(self, session, settings, cutoff_date, *, api_delay=0, sleep=time.sleep,
                 owners=None, workers=4, limiter=None):
        self.session, self.settings = session, settings
        self.api_delay, self.sleep = api_delay, sleep
        self.start = dt.date(1800, 1, 1)
        self.end = dt.date.fromisoformat(cutoff_date)
        if self.end < self.start:
            raise ValueError('Cutoff precedes 1800')
        self.clause = date_clause(self.start, self.end)
        self.owners = owners or {}
        self.workers = workers
        self.limiter = limiter or shared_limiter(api_delay, workers)
        self.lock = threading.RLock()
        self.steps = {}
        self.counts = {}
        self.requests = 0
        self.slices = []

    def search(self, term, retmax, steps=frozenset()):
        params = dict(_eutils_params(self.settings.pubmed_email, self.settings.pubmed_api_key),
                      db='pubmed', retmode='json', term=term, retmax=retmax)
        evaluator = self

        class CountedSession:
            def post(self, *args, **kwargs):
                with evaluator.lock:
                    evaluator.requests += 1
                return evaluator.session.post(*args, **kwargs)

        result = runner.post_with_retry(CountedSession(), ESEARCH_URL, params,
                                       api_delay=self.api_delay, sleep=self.sleep, limiter=self.limiter)
        for source in ('warninglist', 'errorlist'):
            messages = result.get(source, {})
            assert not any(str(m).startswith('Wrong subquery')
                           for m in messages.get('outputmessages', [])), 'Wrong subquery'
        assert not any(str(m).startswith('Wrong subquery')
                       for m in result.get('outputmessages', [])), 'Wrong subquery'
        with self.lock:
            for step in sorted(steps):
                observed = self.steps.setdefault(step, dict(step=step, warnings={}, errors={}))
                for source, target in (('warninglist', 'warnings'), ('errorlist', 'errors')):
                    runner.merge_diagnostics(observed[target], result.get(source, {}))
        return result

    def remember_count(self, term, count):
        if count < 0:
            raise runner.SearchFailure('InvalidCount')
        with self.lock:
            if term in self.counts and self.counts[term] != count:
                raise runner.SearchFailure('InvalidIDList')
            self.counts[term] = count
        return count

    def count(self, term, steps=frozenset()):
        with self.lock:
            cached = self.counts.get(term)
        if cached is not None:
            return cached
        return self.remember_count(term, int(self.search(term, 0, steps)['count']))

    def fetch(self, term, steps=frozenset(), max_size=None):
        """Partition the inclusive entry-date range; never page beyond 9,999."""
        def slice_fetch(bounds):
            start, end = bounds
            sliced = term.replace(self.clause, date_clause(start, end))
            with self.lock:
                count = self.counts.get(sliced)
            if count is None or count <= MAX_IDS:
                result = self.search(sliced, MAX_IDS, steps)
                count = self.remember_count(sliced, int(result['count']))
            if count > MAX_IDS:
                if start == end:
                    raise runner.SearchFailure('SliceTooLarge')
                middle = start + (end - start) // 2
                halves = parallel_map(slice_fetch, [(start, middle),
                                      (middle + dt.timedelta(days=1), end)], self.workers)
                return self.check_size(set.union(*halves), max_size)
            ids = result.get('idlist')
            if (not isinstance(ids, list) or len(ids) != count
                    or any(not isinstance(p, str) or not re.fullmatch(r'[0-9]+', p) for p in ids)
                    or len(set(ids)) != len(ids)):
                raise runner.SearchFailure('InvalidIDList')
            with self.lock:
                self.slices.append(dict(start=start.isoformat(), end=end.isoformat(), count=count,
                                        steps=sorted(steps)))
            return set(ids)

        if self.clause not in term:
            raise ValueError('Missing entry-date clause')
        return slice_fetch((self.start, self.end))

    def node_steps(self, node):
        found, pending = set(), [node]
        while pending:
            current = pending.pop()
            if id(current) in self.owners:
                found.add(self.owners[id(current)])
            if current[0] not in ('leaf', 'ref'):
                pending.extend(current[1])
        return found

    def query(self, node, filt, *, count_only=False, steps=frozenset(), max_size=None):
        steps = steps | self.node_steps(node)
        term = query_text(node, filt)
        return self.count(term, steps) if count_only else self.fetch(term, steps, max_size)

    def check_size(self, values, max_size=None):
        if max_size is not None and len(values) > max_size:
            raise runner.SearchFailure('ResultTooLarge')
        return values

    def evaluate(self, node, filt=None, *, steps=frozenset(), max_size=None):
        filt = [self.clause] if filt is None else filt
        if id(node) in self.owners:
            steps = steps | {self.owners[id(node)]}
        return self.check_size(self._evaluate(node, filt, steps, max_size), max_size)

    def carried_operands(self, children, filt, steps, max_size):
        if self.workers == 1:
            return [self.evaluate(child, filt, steps=steps, max_size=max_size) for child in children]

        def branch(child):
            evaluator = copy.copy(self)
            # Counts and their lock remain shared; speculative observations are local.
            evaluator.steps, evaluator.slices, evaluator.requests = {}, [], 0
            try:
                values = evaluator.evaluate(child, filt, steps=steps, max_size=max_size)
                return evaluator, values, None
            except Exception as exc:
                return evaluator, None, exc

        outcomes = parallel_map(branch, children, self.workers)
        with self.lock:
            self.requests += sum(evaluator.requests for evaluator, _, _ in outcomes)
            values = []
            for evaluator, result, error in outcomes:
                self.slices.extend(evaluator.slices)
                for step, observed in evaluator.steps.items():
                    target = self.steps.setdefault(step, dict(step=step, warnings={}, errors={}))
                    for key in ('warnings', 'errors'):
                        runner.merge_diagnostics(target[key], observed[key])
                if error is not None:
                    raise error
                values.append(result)
        return values

    def _evaluate(self, node, filt, steps, max_size):
        def evaluate(child, filters=filt, limit=max_size, context=steps):
            return self.evaluate(child, filters, steps=context, max_size=limit)

        available = BUDGET - sum(text.count('*') for text in filt)
        available_ops = OPERATOR_BUDGET - sum(filter_operators(text) + 1 for text in filt)
        rejected = False
        failure = 'WildcardLimit' if pq.wildcards(node) > available else 'OperatorLimit'
        if pq.wildcards(node) <= available and operators(node) <= available_ops:
            try:
                return self.query(node, filt, steps=steps, max_size=max_size)
            except runner.SearchFailure as exc:
                if exc.error_class not in ('WildcardLimit', 'OperatorLimit'):
                    raise
                failure, rejected = exc.error_class, True
        operator, children = node
        if operator in ('leaf', 'ref'):
            raise runner.SearchFailure(failure)
        if len(children) == 1:
            return evaluate(children[0])
        if operator == 'OR':
            groups, group, cost, op_cost = [], [], 0, 0
            for child in children:
                size = pq.wildcards(child)
                child_ops = operators(child)
                if group and (size + cost > available or op_cost + child_ops + 1 > available_ops):
                    groups.append(group)
                    group, cost, op_cost = [], 0, 0
                op_cost += child_ops + bool(group)
                group.append(child)
                cost += size
            if group:
                groups.append(group)
            if rejected and len(groups) == 1:
                middle = len(children) // 2
                groups = [children[:middle], children[middle:]]
            result = set()
            packed = [group[0] if len(group) == 1 else ('OR', group) for group in groups]
            for values in parallel_map(evaluate, packed, self.workers):
                result.update(values)
                self.check_size(result, max_size)
            return result
        if operator == 'AND':
            def candidate(pair):
                i, child = pair
                if (rejected or pq.wildcards(child) * 2 > available
                        or (operators(child) + 1) * 2 > available_ops):
                    return None
                try:
                    return self.query(child, filt, count_only=True, steps=steps), i
                except runner.SearchFailure as exc:
                    if exc.error_class not in ('WildcardLimit', 'OperatorLimit'):
                        raise
                    return None
            candidates = [value for value in parallel_map(candidate, enumerate(children), self.workers)
                          if value is not None]
            if candidates:
                _, chosen = min(candidates)
                rest = [child for i, child in enumerate(children) if i != chosen]
                carried = [*filt, pq.render(children[chosen])]
                context = steps | self.node_steps(children[chosen])
                try:
                    values = self.carried_operands(rest, carried, context, max_size)
                    return set.intersection(*values) if values else set()
                except runner.SearchFailure as exc:
                    if exc.error_class not in ('WildcardLimit', 'OperatorLimit'):
                        raise
            values = parallel_map(lambda child: evaluate(child, limit=MAX_INTERMEDIATE),
                                  children, self.workers)
            return set.intersection(*values) if values else set()
        if operator == 'NOT':
            first, *subtracted = children
            result = evaluate(first)
            for child in subtracted:
                if (not rejected and pq.wildcards(child) + pq.wildcards(first) <= available
                        and operators(child) + operators(first) + 1 <= available_ops):
                    result.difference_update(evaluate(child, [*filt, pq.render(first)]))
                else:
                    values = sorted(result, key=int)
                    chunk_size = min(200, available_ops)
                    if values and chunk_size < 1:
                        raise runner.SearchFailure('OperatorLimit')
                    def subtract(start):
                        chunk = set(values[start:start + chunk_size])
                        uid = '(' + ' OR '.join(p + '[uid]' for p in sorted(chunk, key=int)) + ')'
                        found = evaluate(child, [*filt, uid])
                        if not found <= chunk:
                            raise runner.SearchFailure('InvalidUIDPayload')
                        return found
                    for found in parallel_map(subtract, range(0, len(values), max(1, chunk_size)),
                                              self.workers):
                        result.difference_update(found)
            return result
        raise ValueError('Unknown Boolean operator')


def identity(row, name, strategy, included):
    return dict(runner.identity(row, name, strategy, included), method=METHOD)


def compact(rows):
    return {runner.run_key(row): row for row in rows if row.get('method') == METHOD
            and all(field in row for field in runner.KEY_FIELDS)}


def result_path(work, name, uid):
    pmcid, index, segment = uid
    if not re.fullmatch(r'PMC[0-9]+', pmcid) or not isinstance(index, int) or not isinstance(segment, int):
        raise ValueError('Invalid unit filename')
    if name not in TRANSLATORS:
        raise ValueError('Unsupported translator')
    return work / 'result_sets' / name / f'{pmcid}__{index}__{segment}.txt'


def verified_file(path, row):
    return bool(row and row.get('status') == 'ok' and path.is_file()
                and sha256(path) == row.get('file_sha256'))


def consistency(pmids, included, current_run):
    if not current_run or current_run.get('status') != 'ok':
        return dict(consistency='no_run')
    difference = sorted((pmids & set(included)) ^ set(current_run['retrieved']), key=int)
    return dict(consistency='mismatch' if difference else 'match', consistency_difference=difference)


def load_population(tier, work):
    """Use the saved report's scored population and expected strategy/segment inventory."""
    paths = tier_paths(tier)
    report_path = paths['reports'] / 'pubmed_search_recall.jsonl'
    scored = [r for r in c.read_jsonl(report_path) if r['tier'] == tier and all(
        r.get('translators', {}).get(n, {}).get('status') == 'complete' for n in TRANSLATORS)]
    reviews = {r['pmcid']: r for r in c.read_jsonl(work / 'reviews.jsonl') if r['tier'] == tier}
    strategies = {(r['pmcid'], r['strategy_index']): r
                  for r in c.read_jsonl(work / 'strategies.jsonl') if r['tier'] == tier}
    translations = {n: {runner.unit_id(r): r for r in c.read_jsonl(work / 'translations' / f'{n}.jsonl')
                        if r['tier'] == tier} for n in TRANSLATORS}
    runs = {n: runner.compact(runner.optional_rows(work / 'runs' / f'{n}.jsonl')) for n in TRANSLATORS}
    population = []
    for report_row in sorted(scored, key=lambda r: r['pmcid']):
        pmcid = report_row['pmcid']
        review = reviews[pmcid]
        expected = {(pmcid, s['strategy_index'], segment['segment'])
                    for s in report_row['strategies'] for segment in s['segments']}
        current_expected = {(pmcid, s['strategy_index'], segment['segment'])
                            for s in strategies.values() if s['pmcid'] == pmcid
                            for segment in c.segment_strategy(s['lines'])}
        if not expected or expected != current_expected:
            raise ValueError(f'{pmcid}: stale report strategy inventory; rerun report')
        units = []
        for name in TRANSLATORS:
            for uid in sorted(expected):
                row = translations[name].get(uid)
                if row is None:
                    raise ValueError(f'{pmcid}: missing translation {name} {uid}')
                strategy = strategies[(pmcid, uid[1])]
                try:
                    c.validate_translation(row)
                    c.check_sources(row, strategy)
                except ValueError as exc:
                    raise ValueError(f'{uid} {name}: {exc}') from exc
                current = identity(row, name, strategy, review['included_pmids'])
                run_id = dict(current, method='client_eval_v1')
                units.append(dict(name=name, uid=uid, translation=row, strategy=strategy,
                                  identity=current, run=runs[name].get(runner.run_key(run_id))))
        population.append(dict(review=review, units=units))
    return population


def read_unit_pmids(path, row, uid):
    values = set()
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            pmid = line.rstrip('\r\n')
            if not re.fullmatch(r'[0-9]+', pmid) or pmid in values:
                raise ValueError(f'{uid}: invalid result-set contents')
            values.add(pmid)
    if len(values) != row['count']:
        raise ValueError(f'{uid}: invalid result-set contents')
    return values


@contextmanager
def review_pmids(entry):
    """Load one review's verified unit sets and release them even on failure."""
    try:
        for unit in entry['units']:
            if not verified_file(unit['path'], unit['ledger']):
                raise ValueError(f'{unit["uid"]}: result set changed during build')
            unit['pmids'] = read_unit_pmids(unit['path'], unit['ledger'], unit['uid'])
        yield entry
    finally:
        for unit in entry['units']:
            unit.pop('pmids', None)


def load_result_sets(tier, work, *, allow_mismatch=False, max_review_records=None):
    """Return verified reviews and exclusions; reject other invalid results."""
    if max_review_records is not None and max_review_records < 0:
        raise ValueError('max_review_records must be nonnegative')
    population = load_population(tier, work)
    ledgers = {n: compact(runner.optional_rows(work / 'result_sets' / f'{n}.jsonl')) for n in TRANSLATORS}
    included, excluded = [], []
    report_path = tier_paths(tier)['reports'] / 'pubmed_search_recall.jsonl'
    for row in c.read_jsonl(report_path):
        if row['tier'] != tier or row['status'] == 'excluded':
            continue
        translators = {name: row.get('translators', {}).get(name, {}).get('status')
                       for name in TRANSLATORS}
        if not all(status == 'complete' for status in translators.values()):
            excluded.append(dict(pmcid=row['pmcid'], reason='translation_incomplete',
                                 translators=translators,
                                 missing_units={name: row.get('translators', {}).get(name, {}).get('missing_units', [])
                                                for name in TRANSLATORS}))
    for entry in population:
        failed_units = []
        review_union = set()
        for unit in entry['units']:
            row = ledgers[unit['name']].get(runner.run_key(unit['identity']))
            path = result_path(work, unit['name'], unit['uid'])
            if (row and row.get('status') == 'failed'
                    and row.get('error_class') in DETERMINISTIC_FAILURES):
                failed_units.append(dict(strategy_index=unit['uid'][1], segment=unit['uid'][2],
                                         translator=unit['name'], error_class=row['error_class']))
                continue
            if not verified_file(path, row):
                raise ValueError(f'{unit["uid"]} {unit["name"]}: failed, missing or stale result set')
            values = read_unit_pmids(path, row, unit['uid'])
            check = consistency(values, entry['review']['included_pmids'], unit['run'])
            mismatch = row.get('consistency') == 'mismatch' or check['consistency'] == 'mismatch'
            if mismatch and not allow_mismatch:
                raise ValueError(f'{unit["uid"]} {unit["name"]}: consistency mismatch')
            unit.update(ledger=row, path=path, mismatch=mismatch, current_consistency=check)
            if max_review_records is not None:
                review_union.update(values)
            del values
        if failed_units:
            excluded.append(dict(pmcid=entry['review']['pmcid'], reason='result_set_failed',
                                 units=failed_units))
        elif max_review_records is not None and len(review_union) > max_review_records:
            excluded.append(dict(pmcid=entry['review']['pmcid'], reason='result_set_too_large',
                                 n_records=len(review_union)))
        else:
            included.append(entry)
        del review_union
    return included, sorted(excluded, key=lambda row: row['pmcid'])


def run(tier, work, names=TRANSLATORS, *, session=None, settings=None, limit=None,
        api_delay=None, sleep=time.sleep, workers=4):
    if not names or len(set(names)) != len(names) or not set(names) <= set(TRANSLATORS):
        raise ValueError('expected rules,model-opus or one of these translators')
    settings = settings or Settings()
    api_delay = (0.12 if settings.pubmed_api_key else 0.4) if api_delay is None else api_delay
    if api_delay < 0 or (limit is not None and limit < 0):
        raise ValueError('delay and limit must be nonnegative')
    limiter = shared_limiter(api_delay, workers)
    persistence_lock = threading.Lock()
    population = load_population(tier, work)
    ledgers = {n: compact(runner.optional_rows(work / 'result_sets' / f'{n}.jsonl')) for n in names}
    pending, skipped = [], 0
    for entry in population:
        for unit in entry['units']:
            name = unit['name']
            if name not in names:
                continue
            path = result_path(work, name, unit['uid'])
            if verified_file(path, ledgers[name].get(runner.run_key(unit['identity']))):
                skipped += 1
            else:
                pending.append((entry['review'], unit, path))
    if limit is not None:
        pending = pending[:limit]
    totals = dict(ok=0, failed=0, skipped=skipped)
    if not pending:
        print('0 pending units', flush=True)
    owned = session is None
    session = SessionPool(requests.Session) if owned else session
    def process(task):
        i, (review, unit, path) = task
        result = dict(unit['identity'], implementation='concurrent_v1')
        evaluator = None
        try:
            c.validate_translation(unit['translation'])
            c.check_sources(unit['translation'], unit['strategy'])
            tree, owners = inline_final(unit['translation'])
            evaluator = Evaluator(session, settings, result['cutoff_date'], api_delay=api_delay,
                                  sleep=sleep, owners=owners, workers=workers, limiter=limiter)
            pmids = evaluator.evaluate(tree)
            result.update(status='ok', count=len(pmids), file_sha256=hashlib.sha256(''.join(
                              p + '\n' for p in sorted(pmids, key=int)).encode('utf-8')).hexdigest(),
                          **consistency(pmids, review['included_pmids'], unit['run']))
        except Exception as exc:
            result.update(status='failed', error_class=exc.error_class if isinstance(
                exc, runner.SearchFailure) else type(exc).__name__)
        result.update(requests=evaluator.requests if evaluator else 0,
                      date_slices=sorted(evaluator.slices, key=lambda s: (s['start'], s['end'], s['steps'])) if evaluator else [],
                      steps=[evaluator.steps[n] for n in sorted(evaluator.steps)] if evaluator else [],
                      run_at=dt.datetime.now(dt.timezone.utc).isoformat())
        result = runner.redact(result, settings.pubmed_api_key)
        with persistence_lock:
            if result['status'] == 'ok':
                try:
                    c.atomic_text(path, ''.join(p + '\n' for p in sorted(pmids, key=int)))
                except Exception as exc:
                    for key in ('count', 'file_sha256', 'consistency', 'consistency_difference'):
                        result.pop(key, None)
                    result.update(status='failed', error_class=type(exc).__name__)
            append_rows(work / 'result_sets' / f'{unit["name"]}.jsonl', [result])
            totals[result['status']] += 1
            print(f'[{i}/{len(pending)}] {result["pmcid"]} s{result["strategy_index"]} '
                  f'g{result["segment"]} {unit["name"]} count={result.get("count")} '
                  f'requests={result["requests"]} consistency={result.get("consistency", "failed")} '
                  f'error={result.get("error_class", "none")}', flush=True)
    try:
        parallel_map(process, enumerate(pending, 1), workers)
    finally:
        if owned:
            session.close()
    print(' '.join(f'{k}={v}' for k, v in totals.items()), flush=True)
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    c.arguments(parser)
    parser.add_argument('--translators', default=','.join(TRANSLATORS))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--api-delay', type=float)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    failed = False
    for tier, work in c.work_dirs(args):
        failed |= bool(run(tier, work, args.translators.split(','), limit=args.limit,
                           api_delay=args.api_delay, workers=args.workers)['failed'])
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
