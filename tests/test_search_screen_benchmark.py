"""Offline search-result evaluation, MEDLINE caching and screening dataset fixtures."""
from __future__ import annotations

import copy
import datetime as dt
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/pubmed_search_recall'))
import build_benchmark as build
import fetch_records as records
import fetch_result_sets as full
import pubmed_query as pq
import recall_common as c
import report
import run_pubmed as runner
import translate_rules as rules

SECRET = 'SECRET-API-KEY'
SETTINGS = SimpleNamespace(pubmed_email='test@example.invalid', pubmed_api_key=SECRET)
OPTIONS = dict(settings=SETTINGS, api_delay=0, sleep=lambda _: None)


class Response:
    def __init__(self, count=0, ids=None, *, status=200, text='', **extra):
        self.status_code, self.text = status, text
        self.result = dict(count=str(count), idlist=[] if ids is None else ids, **extra)

    def json(self):
        return {'esearchresult': self.result}


class Session:
    def __init__(self, handler=None, responses=(), endpoint=runner.ESEARCH_URL):
        self.handler, self.responses, self.endpoint = handler, list(responses), endpoint
        self.calls = []

    def post(self, url, data, timeout):
        assert url == self.endpoint and timeout == (10, 120)
        assert 'usehistory' not in data and 'WebEnv' not in data
        assert not re.search(r'#(?:S)?[0-9]+', data.get('term', ''))
        self.calls.append(dict(data))
        value = self.handler(data) if self.handler else self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


def evaluator(session=None, **kwargs):
    return full.Evaluator(session or Session(), SETTINGS, '1800-01-04', sleep=lambda _: None,
                          workers=kwargs.pop('workers', 1), **kwargs)


def search_session(pmids, **extra):
    return Session(lambda p: Response(len(pmids), list(pmids) if p['retmax'] else [], **extra))


def wild(name, count):
    return ('leaf', name + '*' * count)


def test_under_budget_single_fetch_and_no_history():
    session = search_session(['1', '2'])
    ev = evaluator(session)
    assert ev.evaluate(pq.parse('a AND (b OR c)')) == {'1', '2'}
    assert [p['retmax'] for p in session.calls] == [9999]
    assert ev.requests == 1
    assert all(ev.clause in p['term'] for p in session.calls)


def test_or_packing_and_overweight_child_recursion():
    ev = evaluator()
    calls = []
    ev.fetch = lambda term, *context: calls.append(term) or {str(len(calls))}
    node = ('OR', [wild('a', 100), wild('b', 100), wild('c', 100),
                   ('AND', [('leaf', 'small'), ('OR', [wild('d', 150), wild('e', 150)])])])
    ev.count = lambda term, *context: 1
    assert ev.evaluate(node) == {'1', '2', '3', '4'}
    assert len(calls) == 4
    assert 'a' + '*' * 100 in calls[0] and 'b' + '*' * 100 in calls[0]
    assert all(term.count('*') <= 250 for term in calls)
    assert all('small' in term for term in calls[2:])


def test_and_smallest_count_filter_and_count_cache():
    ev = evaluator()
    count_queries, fetched = [], []
    def count_search(term, retmax, *context):
        count_queries.append(term)
        return {'count': '2' if 'tiny' in term else '30'}
    ev.search = count_search
    ev.fetch = lambda term, *context: fetched.append(term) or {'1'}
    tree = ('AND', [('leaf', 'large'), ('leaf', 'tiny'), ('OR', [wild('a', 140), wild('b', 140)])])
    assert ev.evaluate(tree) == {'1'}
    assert len(count_queries) == 2
    assert len(fetched) == 3 and all('(tiny)' in term for term in fetched)
    ev.evaluate(tree)
    assert len(count_queries) == 2


def test_and_no_fitting_child_intersects_and_bounds_intermediates(monkeypatch):
    ev = evaluator()
    node = ('AND', [('OR', [wild('a', 200), wild('b', 200)]),
                    ('OR', [wild('c', 200), wild('d', 200)])])
    ev.fetch = lambda term, *context: {'1', '2'} if 'a' + '*' in term or 'b' + '*' in term else {'2', '3'}
    assert ev.evaluate(node) == {'2'}
    monkeypatch.setattr(full, 'MAX_INTERMEDIATE', 1)
    with pytest.raises(runner.SearchFailure, match='ResultTooLarge'):
        ev.evaluate(node)


def test_not_carries_first_operand_without_uid_fallback():
    ev = evaluator()
    fetched = []
    def fetch(term, *context):
        fetched.append(term)
        return {'1'} if 'b' + '*' in term else {'2'} if 'c' + '*' in term else {'1', '2', '3'}
    ev.fetch = fetch
    assert ev.evaluate(('NOT', [wild('a', 100), wild('b', 100), wild('c', 100)])) == {'3'}
    assert len(fetched) == 3 and all('a' + '*' * 100 in term for term in fetched)
    assert all('[uid]' not in term for term in fetched)


def test_not_uid_chunks_and_overbudget_subtraction():
    fetched = []
    universe = {str(i) for i in range(1, 402)}
    def handler(params):
        term = params['term']
        fetched.append(term)
        ids = re.findall(r'([0-9]+)\[uid\]', term)
        assert len(ids) <= 200 and term.count('*') <= 250
        values = {p for p in ids if int(p) % 2 == 0} if ids else universe
        return Response(len(values), sorted(values, key=int) if params['retmax'] else [])
    session = Session(handler)
    tree = ('NOT', [wild('a', 150), ('OR', [wild('b', 150), wild('c', 150)])])
    assert evaluator(session).evaluate(tree) == {p for p in universe if int(p) % 2}
    assert sum('[uid]' in term for term in fetched) == 6


def test_inline_nested_references_normalization_and_step_diagnostics():
    row = dict(steps=[dict(step=1, query='"Drug/administration & dosage"[mh]'),
                      dict(step=2, query='#S1 OR other'),
                      dict(step=3, query='#S2 AND #S1')], final_step=3)
    tree, owners = full.inline_final(row)
    assert not pq.refs(tree)
    assert pq.render(tree).count('administration and dosage') == 2
    session = search_session(['1'], warninglist={'phrasesnotfound': ['x']}, errorlist={'fieldsnotfound': ['y']})
    ev = evaluator(session, owners=owners)
    assert ev.evaluate(tree) == {'1'}
    assert set(ev.steps) == {1, 2, 3}
    assert all(step['warnings']['phrasesnotfound'] == ['x'] for step in ev.steps.values())
    assert all(step['errors']['fieldsnotfound'] == ['y'] for step in ev.steps.values())


def test_diagnostics_only_name_steps_in_the_requested_branch():
    row = dict(steps=[dict(step=1, query='a' + '*' * 200), dict(step=2, query='b' + '*' * 200),
                      dict(step=3, query='#S1 OR #S2')], final_step=3)
    tree, owners = full.inline_final(row)
    session = Session(lambda p: Response(warninglist={'phrasesnotfound': [p['term'][2]]}))
    ev = evaluator(session, owners=owners)
    ev.evaluate(tree)
    assert len(ev.steps[1]['warnings']['phrasesnotfound']) == 1
    assert len(ev.steps[2]['warnings']['phrasesnotfound']) == 1


def test_date_slicing_recursive_inclusive_halves():
    def handler(params):
        dates = re.findall(r'"([0-9/]+)"\[edat\]', params['term'])
        first, last = (dt.datetime.strptime(s, '%Y/%m/%d').date() for s in dates)
        count = (last - first).days * 10000 + 1
        return Response(count, [str(first.day)] if params['retmax'] else [])
    session = Session(handler)
    ev = evaluator(session)
    assert ev.evaluate(('leaf', 'term')) == {'1', '2', '3', '4'}
    assert len(ev.slices) == 4 and ev.requests == 7
    assert [(s['start'], s['end']) for s in ev.slices] == [(f'1800-01-0{i}', f'1800-01-0{i}') for i in range(1, 5)]
    assert all(p['retmax'] in (0, 9999) and 'retstart' not in p for p in session.calls)


def test_single_day_overflow():
    session = Session(lambda p: Response(10000))
    ev = full.Evaluator(session, SETTINGS, '1800-01-01', sleep=lambda _: None)
    with pytest.raises(runner.SearchFailure, match='SliceTooLarge'):
        ev.evaluate(('leaf', 'term'))
    assert len(session.calls) == 1


@pytest.mark.parametrize('ids,count', [(['1'], 2), (['x'], 1), (['1', '1'], 2), ([1], 1), (None, 1)])
def test_idlist_validation(ids, count):
    session = Session(responses=[Response(count, ids)])
    with pytest.raises(runner.SearchFailure, match='InvalidIDList'):
        evaluator(session).evaluate(('leaf', 'x'))


def test_changed_count_rejected():
    ev = evaluator(Session(responses=[Response(1), Response(2, ['1', '2'])]))
    ev.query(('leaf', 'x'), [ev.clause], count_only=True)
    with pytest.raises(runner.SearchFailure, match='InvalidIDList'):
        ev.evaluate(('leaf', 'x'))


def test_wildcard_rejection_not_retried_and_wrong_subquery_asserted():
    session = Session(responses=[Response(ERROR='number of wildcards (*) exceeds 256')])
    with pytest.raises(runner.SearchFailure, match='WildcardLimit'):
        evaluator(session).evaluate(('leaf', 'x'))
    assert len(session.calls) == 1
    session = Session(responses=[Response(warninglist={'outputmessages': ['Wrong subquery #12']})])
    with pytest.raises(AssertionError, match='Wrong subquery'):
        evaluator(session).evaluate(('leaf', 'x'))
    with pytest.raises(runner.SearchFailure, match='WildcardLimit'):
        evaluator().evaluate(wild('x', 251))


def bounded_session(values=('1',)):
    def handler(params):
        term = params['term']
        assert len(re.findall(r'\b(?:AND|OR|NOT)\b', term)) <= 1900
        assert term.count('*') <= 250
        return Response(len(values), list(values) if params['retmax'] else [])
    return Session(handler)


def test_and_full_wildcard_blocks_intersect_within_budgets():
    def handler(params):
        term = params['term']
        assert term.count('*') <= full.BUDGET
        assert full.filter_operators(term) <= full.OPERATOR_BUDGET
        values = ['1', '2'] if 'a0*' in term else ['2', '3']
        return Response(len(values), values if params['retmax'] else [])
    session = Session(handler)
    tree = ('AND', [pq.parse(' OR '.join(f'{prefix}{i}*' for i in range(250)))
                    for prefix in ('a', 'b')])
    assert evaluator(session).evaluate(tree) == {'2'}
    assert len(session.calls) == 2


@pytest.mark.parametrize('limit', ['WildcardLimit', 'OperatorLimit'])
@pytest.mark.parametrize('max_intermediate', [1, 10])
def test_and_carried_limit_retries_with_incoming_filter(monkeypatch, limit, max_intermediate):
    ev = evaluator()
    fetched = []
    ev.count = lambda term, *context: 1
    def fetch(term, *context):
        fetched.append(term)
        assert '(incoming)' in term
        assert term.count('*') <= full.BUDGET
        assert full.filter_operators(term) <= full.OPERATOR_BUDGET
        if '(tiny)' in term and 'b*' in term:
            raise runner.SearchFailure(limit)
        if '(tiny)' in term and 'a*' in term:
            return {'9'}
        return {'1', '2'} if '(tiny)' in term else {'2', '3'}
    ev.fetch = fetch
    tree = ('AND', [('leaf', 'tiny'), wild('a', 140), wild('b', 140)])
    monkeypatch.setattr(full, 'MAX_INTERMEDIATE', max_intermediate)
    if max_intermediate == 1:
        with pytest.raises(runner.SearchFailure, match='ResultTooLarge'):
            ev.evaluate(tree, [ev.clause, 'incoming'])
    else:
        assert ev.evaluate(tree, [ev.clause, 'incoming']) == {'2'}
        assert len(fetched) == 5
        assert all('(tiny)' not in term for term in fetched[-2:])
    assert not hasattr(ev, 'max_size')
    assert '(tiny)' in fetched[0] and '(tiny)' in fetched[1]


def test_operator_tree_and_quoted_filter_counts():
    node = ('AND', [pq.parse('a OR b OR c')])
    assert full.operators(node) == 2
    assert full.filter_operators('"AND OR NOT" OR x AND y NOT z') == 3
    session = search_session(['1'])
    ev = evaluator(session)
    tree = pq.parse(' OR '.join(f't{i}' for i in range(1900)))
    assert ev.evaluate(tree, [ev.clause, '"AND OR NOT"']) == {'1'}
    assert len(session.calls) == 2
    assert all(full.filter_operators(p['term']) <= 1900 for p in session.calls)


def test_operator_budget_splits_or_chain():
    session = bounded_session()
    tree = pq.parse(' OR '.join(f't{i}' + ('*' if i < 216 else '') for i in range(4000)))
    assert evaluator(session).evaluate(tree) == {'1'}
    assert len(session.calls) == 3


@pytest.mark.parametrize('limit,message', [
    ('OperatorLimit', 'number of Boolean operators exceeds 2048'),
    ('WildcardLimit', 'number of wildcards (*) exceeds 256'),
])
@pytest.mark.parametrize('operator', ['OR', 'AND', 'NOT'])
def test_server_limit_splits_node(limit, message, operator):
    calls = []
    def handler(params):
        calls.append(params['term'])
        if len(calls) == 1:
            return Response(ERROR=message)
        return Response(1, ['1'] if params['retmax'] else [])
    session = Session(handler)
    expected = set() if operator == 'NOT' else {'1'}
    assert evaluator(session).evaluate(pq.parse(f'a {operator} b')) == expected
    assert calls.count(calls[0]) == 1
    leaf_session = Session(responses=[Response(ERROR=message)])
    with pytest.raises(runner.SearchFailure, match=limit):
        evaluator(leaf_session).evaluate(('leaf', 'a'))
    assert len(leaf_session.calls) == 1


def test_operator_budget_and_filter_carry():
    session = bounded_session()
    tree = ('AND', [pq.parse(' OR '.join(f'a{i}' for i in range(1900))),
                    pq.parse(' OR '.join(f'b{i}' for i in range(1900)))])
    assert evaluator(session).evaluate(tree) == {'1'}
    assert len(session.calls) == 2


@pytest.mark.parametrize('filter_size', [0, 1850])
def test_uid_chunks_respect_operator_budget(filter_size):
    universe = {str(i) for i in range(1, 402)}
    chunks = []
    def handler(params):
        term = params['term']
        assert len(re.findall(r'\b(?:AND|OR|NOT)\b', term)) <= 1900
        assert term.count('*') <= 250
        ids = re.findall(r'([0-9]+)\[uid\]', term)
        assert len(ids) <= 200
        if ids:
            chunks.append(ids)
        values = {p for p in ids if int(p) % 2 == 0} if ids else universe
        return Response(len(values), sorted(values, key=int) if params['retmax'] else [])
    ev = evaluator(Session(handler))
    filt = [ev.clause]
    if filter_size:
        filt.append(' OR '.join(f'f{i}' for i in range(filter_size + 1)))
    first = pq.parse(' OR '.join(f'a{i}' for i in range(1800)))
    child = pq.parse(' OR '.join(f'b{i}' for i in range(1800)))
    assert ev.evaluate(('NOT', [first, child]), filt) == {p for p in universe if int(p) % 2}
    assert chunks
    assert max(map(len, chunks)) == (48 if filter_size else 200)


def test_consistency():
    assert full.consistency({'1', '9'}, ['1', '2'], dict(status='ok', retrieved=['1']))['consistency'] == 'match'
    mismatch = full.consistency({'1', '9'}, ['1', '2'], dict(status='ok', retrieved=['2']))
    assert mismatch == dict(consistency='mismatch', consistency_difference=['1', '2'])
    assert full.consistency(set(), [], None) == dict(consistency='no_run')
    assert full.consistency(set(), [], dict(status='failed')) == dict(consistency='no_run')


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setenv('COCHRANE_BENCH_DATA_ROOT', str(tmp_path / 'data-root'))
    work = tmp_path / 'work'
    strategy = dict(pmcid='PMC1', tier='cc-by', strategy_index=0, database='MEDLINE', lines=['1 cancer.ti.'],
                    dialect='ovid', cutoff_date='2020-02-29', cutoff_basis='month_end')
    gold = dict(pmcid='PMC1', included_pmids=['1', '2', '4', '6'], excluded_pmids=['3', '7'],
                pmid_to_study_id={'1': ['study-a'], '2': ['study-a']}, included_without_pmid=['no-pmid'],
                excluded_reasons=[dict(pmids=['3'], study_id='excluded-study', reason='Wrong population')])
    review = dict(gold, tier='cc-by', status='selected', reason=None, included_without_pmid=1)
    c.write_jsonl(work / 'strategies.jsonl', [strategy])
    c.write_jsonl(work / 'reviews.jsonl', [review])
    paths = full.tier_paths('cc-by')
    c.write_jsonl(paths['gold'] / 'task1_protocol.jsonl', [dict(pmcid='PMC1', cochrane_id='CD000001')])
    c.write_jsonl(paths['gold'] / 'task2_search_screen.jsonl', [gold])
    for name in full.TRANSLATORS:
        row = rules.translate(strategy)
        row['translator'] = 'rules' if name == 'rules' else 'model:opus'
        c.write_jsonl(work / 'translations' / f'{name}.jsonl', [row])
        current = runner.identity(row, name, strategy, gold['included_pmids'])
        found = ['1'] if name == 'rules' else ['2', '4']
        run = dict(current, status='ok', retrieved=found, missed=sorted(set(gold['included_pmids']) - set(found)),
                   missed_in_pubmed=[], missed_within_cutoff=[], steps=[], membership={},
                   final_count=2, included=4)
        c.write_jsonl(work / 'runs' / f'{name}.jsonl', [run])
    # Generate the population fixture using the real reporting logic.
    report.report('cc-by', work, list(full.TRANSLATORS))
    return work


def populate_results(work):
    for name, pmids in [('rules', ['1', '3', '5']), ('model-opus', ['2', '4', '5', '10'])]:
        assert full.run('cc-by', work, [name], session=search_session(pmids), **OPTIONS)['ok'] == 1


def test_resume_failure_retry_integrity_identity_and_redaction(inputs, capsys):
    work = inputs
    bad = Session(responses=[requests.ConnectionError(f'{SECRET} https://private.invalid')] * 5)
    assert full.run('cc-by', work, ['rules'], session=bad, **OPTIONS)['failed'] == 1
    ledger_path = work / 'result_sets/rules.jsonl'
    row = c.read_jsonl(ledger_path)[0]
    assert row['requests'] == 5 and row['error_class'] == 'ConnectionError'
    assert 'count' not in row and not list((work / 'result_sets').rglob('*.txt'))
    good = lambda: search_session(['1'], warninglist={'outputmessages': [SECRET]})
    assert full.run('cc-by', work, ['rules'], session=good(), **OPTIONS)['ok'] == 1
    assert full.run('cc-by', work, ['rules'], session=Session(), **OPTIONS)['skipped'] == 1
    assert '0 pending units' in capsys.readouterr().out
    path = work / 'result_sets/rules/PMC1__0__0.txt'
    path.write_text('9\n', encoding='utf-8')
    assert full.run('cc-by', work, ['rules'], session=good(), **OPTIONS)['ok'] == 1
    translation_path = work / 'translations/rules.jsonl'
    translation = c.read_jsonl(translation_path)[0]
    translation['steps'][0]['query'] = 'changed[ti]'
    c.write_jsonl(translation_path, [translation])
    assert full.run('cc-by', work, ['rules'], session=good(), **OPTIONS)['ok'] == 1
    assert c.read_jsonl(ledger_path)[-1]['consistency'] == 'no_run'
    assert SECRET not in capsys.readouterr().out
    assert all(SECRET not in p.read_text(encoding='utf-8') for p in work.rglob('*') if p.is_file())
    base = c.read_jsonl(ledger_path)[-1]
    for field in ('included_sha', 'cutoff_date', 'translation_sha', 'method'):
        changed = dict(base, **{field: 'changed'})
        assert runner.run_key(changed) != runner.run_key(base)


@pytest.mark.parametrize('change', ['included', 'cutoff'])
def test_resume_current_inputs_invalidate(inputs, change):
    full.run('cc-by', inputs, ['rules'], session=search_session(['1']), **OPTIONS)
    path = inputs / ('reviews.jsonl' if change == 'included' else 'strategies.jsonl')
    rows = c.read_jsonl(path)
    if change == 'included':
        rows[0]['included_pmids'].append('99')
    else:
        rows[0]['cutoff_date'] = '2021-01-01'
    c.write_jsonl(path, rows)
    assert full.run('cc-by', inputs, ['rules'], session=search_session(['1']), **OPTIONS)['ok'] == 1


@pytest.mark.parametrize('name', full.TRANSLATORS)
@pytest.mark.parametrize('problem', ['source', 'invalid_translation'])
def test_population_rejects_stale_translation_before_cache_reuse(inputs, tmp_path, name, problem):
    populate_results(inputs)
    if problem == 'source':
        path = inputs / 'strategies.jsonl'
        strategies = c.read_jsonl(path)
        strategies[0]['lines'] = ['1 asthma.ti.']
        c.write_jsonl(path, strategies)
        other = next(n for n in full.TRANSLATORS if n != name)
        path = inputs / 'translations' / f'{other}.jsonl'
        rows = c.read_jsonl(path)
        rows[0]['steps'][0]['source'] = rules.translate(strategies[0])['steps'][0]['source']
        c.write_jsonl(path, rows)
        message = 'source mismatch'
    else:
        path = inputs / 'translations' / f'{name}.jsonl'
        rows = c.read_jsonl(path)
        rows[0]['final_step'] = 99
        c.write_jsonl(path, rows)
        message = 'final_step'
    session = Session()
    output = tmp_path / 'benchmark'
    for action in (lambda: full.load_population('cc-by', inputs),
                   lambda: full.run('cc-by', inputs, session=session, **OPTIONS),
                   lambda: build.build('cc-by', inputs, output)):
        with pytest.raises(ValueError, match=message) as failure:
            action()
        assert "('PMC1', 0, 0)" in str(failure.value)
        assert name in str(failure.value)
    assert not session.calls and not output.exists()


def test_limit_and_mismatch_print(inputs, capsys):
    assert full.run('cc-by', inputs, session=search_session(['9']), limit=1, **OPTIONS)['ok'] == 1
    assert 'consistency=mismatch' in capsys.readouterr().out
    assert len(c.read_jsonl(inputs / 'result_sets/rules.jsonl')) == 1
    assert not (inputs / 'result_sets/model-opus.jsonl').exists()


MEDLINE = '''PMID- 1
TI  - A realistic title about smoking
      and treatment.
AB  - First part of the abstract.
      More detail with café.
FAU - Smith, Jane
FAU - Jones, Alex
AU  - Smith J
DP  - 2024 Mar 12
JT  - Journal of Testing
TA  - J Test
VI  - 12
IP  - 3
PG  - 276-282
LID - 10.1234/example [doi]
LID - S1234 [pii]
AID - 10.1234/example [doi]
IS  - 1234-5678 (Electronic)
IS  - 9876-5432 (Print)
LA  - eng
MH  - Smoking/*therapy
MH  - Humans
OT  - cessation
PT  - Journal Article
PT  - Randomized Controlled Trial
'''


def test_medline_ris_realistic_and_no_abstract():
    ris = build.medline_to_ris('1', MEDLINE)
    assert ris.startswith('TY  - JOUR\nID  - 1\nAN  - 1\n')
    for line in ['TI  - A realistic title about smoking and treatment.',
                 'AB  - First part of the abstract. More detail with café.', 'AU  - Smith, Jane',
                 'AU  - Jones, Alex', 'PY  - 2024', 'DA  - 2024 Mar 12',
                 'JO  - Journal of Testing', 'T2  - Journal of Testing', 'J2  - J Test',
                 'VL  - 12', 'IS  - 3', 'SP  - 276', 'EP  - 282',
                 'SN  - 1234-5678 (Electronic)', 'SN  - 9876-5432 (Print)',
                 'LA  - eng', 'KW  - Smoking/*therapy', 'KW  - Humans', 'KW  - cessation',
                 'M3  - Journal Article', 'M3  - Randomized Controlled Trial']:
        assert line + '\n' in ris
    assert ris.count('DO  - 10.1234/example\n') == 1
    assert 'S1234' not in ris and 'AU  - Smith J' not in ris and '\r' not in ris
    assert ris.endswith('UR  - https://pubmed.ncbi.nlm.nih.gov/1/\nER  - \n\n')
    simple = build.medline_to_ris('2', 'PMID- 2\nTI  - Title\nAU  - Doe J\n')
    assert 'AB  - ' not in simple and 'AU  - Doe J\n' in simple
    assert records.medline_records(MEDLINE + '\nPMID- 2\nTI  - Title\n') == {
        '1': MEDLINE, '2': 'PMID- 2\nTI  - Title\n'}


def test_medline_ris_book_title():
    text = '''PMID- 25642519
STAT- Publisher
PB  - NIHR Journals Library
CTI - Efficacy and Mechanism Evaluation
DP  - 2014 Jul
BTI - Imaging perfusion deficits, arterial patency and thrombolysis safety and efficacy
      in acute ischaemic stroke.
AB  - BACKGROUND: Intravenous thrombolysis ...
'''
    title = ('Imaging perfusion deficits, arterial patency and thrombolysis safety and efficacy '
             'in acute ischaemic stroke.')
    assert build.medline_fields(text)['BTI'] == [title]
    ris = build.medline_to_ris('25642519', text)
    assert [line for line in ris.splitlines() if line.startswith('TI  - ')] == ['TI  - ' + title]
    assert 'T2  - ' not in ris
    assert ris.index('TI  - ') < ris.index('AB  - ')
    assert ris.startswith('TY  - JOUR\n')


def test_medline_ris_chapter_book_title():
    text = ('PMID- 1\nTI  - PMM2-CDG.\nBTI - GeneReviews((R))\n'
            'AB  - Chapter abstract.\nDP  - 2024\nPT  - Review\nPT  - Book Chapter\n')
    ris = build.medline_to_ris('1', text)
    assert [line for line in ris.splitlines() if line.startswith('TI  - ')] == ['TI  - PMM2-CDG.']
    assert [line for line in ris.splitlines() if line.startswith('T2  - ')] == ['T2  - GeneReviews((R))']
    assert ris.index('TI  - ') < ris.index('AB  - ') < ris.index('DA  - ') < ris.index('T2  - ')


def test_medline_ris_without_title():
    ris = build.medline_to_ris('1', 'PMID- 1\nAB  - Abstract only.\n')
    assert 'TI  - ' not in ris


def medline_session(handler):
    return Session(handler, endpoint=records.EFETCH_URL)


def test_records_batches_200_resume_and_fsync(tmp_path, monkeypatch):
    syncs = []
    monkeypatch.setattr(full.os, 'fsync', lambda fd: syncs.append(fd))
    def handler(p):
        assert p['rettype'] == 'medline' and p['retmode'] == 'text' and p['db'] == 'pubmed'
        return Response(text='\n'.join(f'PMID- {i}\nTI  - title\n' for i in p['id'].split(',')))
    session = medline_session(handler)
    pmids = {str(i) for i in range(1, 402)}
    result = records.fetch_pmids(pmids, tmp_path, session=session, **OPTIONS)
    assert result == dict(requested=401, fetched=401, not_returned=0, skipped=0)
    assert sorted(len(p['id'].split(',')) for p in session.calls) == [1, 200, 200]
    assert len(syncs) == 3
    assert records.fetch_pmids(pmids, tmp_path, session=Session(), **OPTIONS)['requested'] == 0


def test_records_missing_single_retry_and_resume(tmp_path):
    def handler(p):
        ids = [i for i in p['id'].split(',') if i != '2']
        return Response(text='\n'.join(f'PMID- {i}\nTI  - title\n' for i in ids))
    session = medline_session(handler)
    totals = records.fetch_pmids({'1', '2', '3'}, tmp_path, session=session, **OPTIONS)
    assert totals['fetched'] == 2 and totals['not_returned'] == 1
    assert [p['id'] for p in session.calls] == ['1,2,3'] + ['2'] * 5
    rows = c.read_jsonl(tmp_path / 'records/medline_cache.jsonl')
    assert rows[1]['status'] == 'not_returned' and 'medline_text' not in rows[1]
    session = medline_session(lambda p: Response(text='PMID- 2\nTI  - now present\n'))
    assert records.fetch_pmids({'1', '2', '3'}, tmp_path, session=session, **OPTIONS)['fetched'] == 1
    assert session.calls[0]['id'] == '2'


def test_missing_batch_member_found_on_individual_retry(tmp_path):
    session = Session(endpoint=records.EFETCH_URL, responses=[Response(text='PMID- 1\nTI  - One\n'),
                                                             Response(text='PMID- 2\nTI  - Two\n')])
    assert records.fetch_pmids({'1', '2'}, tmp_path, session=session, **OPTIONS)['not_returned'] == 0
    assert [p['id'] for p in session.calls] == ['1,2', '2']


@pytest.mark.parametrize('bad', [Response(text='temporarily unavailable'), Response(status=400), Response(status=429),
                                Response(status=503), requests.Timeout(SECRET), requests.ConnectionError(SECRET)])
def test_efetch_retry_allowlist_and_empty_200(bad):
    session = Session(endpoint=records.EFETCH_URL, responses=[bad, Response(text='PMID- 1\n')])
    waits = []
    assert records.post_with_retry(session, records.EFETCH_URL, {'id': '1'}, sleep=waits.append,
                                   jitter=lambda: 0) == 'PMID- 1\n'
    assert len(session.calls) == 2 and waits == [1]


def test_efetch_permanent_error_and_secret(tmp_path, capsys):
    session = Session(endpoint=records.EFETCH_URL, responses=[requests.Timeout(SECRET)] * 5)
    with pytest.raises(runner.SearchFailure, match='Timeout') as failure:
        records.fetch_pmids({'1'}, tmp_path, session=session, **OPTIONS)
    assert SECRET not in str(failure.value) and SECRET not in capsys.readouterr().out
    assert not (tmp_path / 'records/medline_cache.jsonl').exists()
    with pytest.raises(runner.SearchFailure, match='URLNotAllowed'):
        records.post_with_retry(session, runner.ESEARCH_URL, {})
    session = Session(endpoint=records.EFETCH_URL, responses=[Response(status=403)])
    with pytest.raises(runner.SearchFailure, match='HTTP 403'):
        records.post_with_retry(session, records.EFETCH_URL, {}, sleep=lambda _: None)
    assert len(session.calls) == 1


def test_record_population_union_plus_missed_gold(inputs):
    populate_results(inputs)
    assert records.collect_pmids('cc-by', inputs) == {'1', '2', '3', '4', '5', '6', '7', '10'}


def test_build_labels_recall_missing_metadata_and_determinism(inputs, tmp_path):
    populate_results(inputs)
    full.append_rows(inputs / 'records/medline_cache.jsonl', [dict(pmid='1', medline_text=MEDLINE),
        *[dict(pmid=p, medline_text=f'PMID- {p}\nTI  - Title\n') for p in ['2', '3', '4', '5']],
        dict(pmid='10', status='not_returned', checked_at='fixed')])
    output = tmp_path / 'benchmark'
    reviews, summary = build.build('cc-by', inputs, output)
    row = reviews[0]
    assert row['cochrane_id'] == 'CD000001' and row['cutoff_basis'] == 'month_end'
    assert row['n_records'] == 6
    assert row['counts'] == dict(included=3, fulltext_excluded=1, abstract_excluded=2)
    assert row['included_not_retrieved'] == ['6'] and row['fulltext_excluded_not_retrieved'] == ['7']
    assert row['included_recall'] == .75
    assert row['n_included_studies'] == 3 and row['included_studies_retrieved'] == 2
    assert row['included_studies_without_pmids'] == 1 and row['records_missing'] == ['10']
    labels = c.read_jsonl(output / 'labels/PMC1.jsonl')
    assert [l['pmid'] for l in labels] == ['1', '2', '3', '4', '5', '10']
    assert labels[0]['retrieved_by'] == ['rules'] and labels[1]['retrieved_by'] == ['model-opus']
    assert labels[4]['retrieved_by'] == ['rules', 'model-opus']
    assert labels[2]['study_id'] == ['excluded-study'] and labels[2]['exclusion_reason'] == 'Wrong population'
    assert labels[4]['label'] == 'abstract_excluded' and labels[4]['study_id'] is None
    assert summary['pmid_micro_recall'] == .75 and summary['study_macro_recall'] == 2 / 3
    assert all('#S' not in u['query'] and '[edat]' in u['query'] for u in row['units'])
    assert all(u['result_set']['sha256'] and u['translation_sha'] for u in row['units'])
    ris = (output / 'ris/PMC1.ris').read_bytes()
    assert b'ID  - 10\n' not in ris and b'included' not in ris and b'\r' not in ris
    before = {p.relative_to(output): p.read_bytes() for p in output.rglob('*') if p.is_file()}
    build.build('cc-by', inputs, output)
    assert before == {p.relative_to(output): p.read_bytes() for p in output.rglob('*') if p.is_file()}
    assert 'publishers' in (output / 'README.md').read_text(encoding='utf-8')



@pytest.mark.parametrize('error_class', sorted(full.DETERMINISTIC_FAILURES))
@pytest.mark.parametrize('names', [('rules',), full.TRANSLATORS])
def test_build_excludes_deterministic_failure_review(inputs, tmp_path, capsys, error_class, names):
    populate_results(inputs)
    paths = full.tier_paths('cc-by')
    sources = [*inputs.rglob('*.jsonl'), paths['gold'] / 'task1_protocol.jsonl',
               paths['gold'] / 'task2_search_screen.jsonl',
               paths['reports'] / 'pubmed_search_recall.jsonl']
    for path in sources:
        rows = c.read_jsonl(path)
        full.append_rows(path, [json.loads(json.dumps(row).replace('PMC1', 'PMC2')) for row in rows])
    for name in full.TRANSLATORS:
        source = full.result_path(inputs, name, ('PMC1', 0, 0))
        target = full.result_path(inputs, name, ('PMC2', 0, 0))
        text = source.read_text(encoding='utf-8') + ('99\n' if name == 'model-opus' else '')
        c.atomic_text(target, text)
        ledger = inputs / 'result_sets' / f'{name}.jsonl'
        row = c.read_jsonl(ledger)[-1]
        full.append_rows(ledger, [dict(row, count=len(text.splitlines()), file_sha256=full.sha256(target))])
    full.append_rows(inputs / 'records/medline_cache.jsonl',
                     [dict(pmid='99', medline_text='PMID- 99\nTI  - Excluded review only\n')])
    output = tmp_path / 'output'
    before, _ = build.build('cc-by', inputs, output)
    retained_labels = (output / 'labels/PMC1.jsonl').read_bytes()
    retained_ris = (output / 'ris/PMC1.ris').read_bytes()
    assert (output / 'labels/PMC2.jsonl').exists()
    assert 'ID  - 99' in (output / 'ris/PMC2.ris').read_text(encoding='utf-8')
    for name in names:
        ledger = inputs / 'result_sets' / f'{name}.jsonl'
        row = c.read_jsonl(ledger)[-1]
        full.append_rows(ledger, [dict(row, status='failed', error_class=error_class)])
    expected = [dict(pmcid='PMC2', reason='result_set_failed',
                     units=[dict(strategy_index=0, segment=0, translator=name,
                                 error_class=error_class) for name in names])]
    capsys.readouterr()
    reviews, summary = build.build('cc-by', inputs, output)
    printed = json.loads(capsys.readouterr().out)
    assert reviews == before[:1] == c.read_jsonl(output / 'reviews.jsonl')
    assert summary['excluded_reviews'] == printed['excluded_reviews'] == expected
    assert json.loads((output / 'summary.json').read_text(encoding='utf-8')) == summary
    assert summary['reviews'] == 1 and summary['records'] == 6
    assert summary['label_totals'] == reviews[0]['counts']
    assert summary['pmid_micro_recall'] == .75 and summary['study_macro_recall'] == 2 / 3
    assert all('PMC2' not in row['path'] for row in summary['reference']['result_sets'])
    assert (output / 'labels/PMC1.jsonl').read_bytes() == retained_labels
    assert (output / 'ris/PMC1.ris').read_bytes() == retained_ris
    assert not (output / 'labels/PMC2.jsonl').exists()
    assert not (output / 'ris/PMC2.ris').exists()
    assert f'- PMC2: result_set_failed ({error_class}).' in (
        output / 'README.md').read_text(encoding='utf-8')
    if names == ('rules',):
        assert '99' in records.collect_pmids('cc-by', inputs)


@pytest.mark.parametrize('problem', ['ConnectionError', 'missing_ledger', 'stale', 'missing_file', 'corrupt'])
def test_deterministic_failure_does_not_hide_other_invalid_units(inputs, tmp_path, problem):
    populate_results(inputs)
    ledger = inputs / 'result_sets/rules.jsonl'
    row = c.read_jsonl(ledger)[-1]
    full.append_rows(ledger, [dict(row, status='failed', error_class='SliceTooLarge')])
    ledger = inputs / 'result_sets/model-opus.jsonl'
    row = c.read_jsonl(ledger)[-1]
    if problem == 'ConnectionError':
        full.append_rows(ledger, [dict(row, status='failed', error_class=problem)])
    elif problem == 'missing_ledger':
        c.write_jsonl(ledger, [])
    elif problem == 'stale':
        c.write_jsonl(ledger, [dict(row, translation_sha='stale', status='failed',
                                  error_class='SliceTooLarge')])
    else:
        path = full.result_path(inputs, 'model-opus', ('PMC1', 0, 0))
        if problem == 'missing_file':
            path.unlink()
        else:
            path.write_text('99\n', encoding='utf-8')
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='failed, missing or stale result set'):
        build.build('cc-by', inputs, output)
    assert not output.exists()


def test_latest_current_success_supersedes_deterministic_failure(inputs, tmp_path):
    populate_results(inputs)
    ledger = inputs / 'result_sets/rules.jsonl'
    row = c.read_jsonl(ledger)[-1]
    full.append_rows(ledger, [dict(row, status='failed', error_class='SliceTooLarge'), row,
                             dict(row, translation_sha='stale', status='failed',
                                  error_class='OperatorLimit')])
    reviews, summary = build.build('cc-by', inputs, tmp_path / 'output')
    assert len(reviews) == 1 and summary['excluded_reviews'] == []


@pytest.mark.parametrize('problem', ['conflict', 'missing', 'failed', 'mismatch', 'corrupt', 'translation', 'missing_ledger', 'stale', 'connection'])
def test_build_raises_before_writes(inputs, tmp_path, problem):
    populate_results(inputs)
    if problem == 'conflict':
        path = full.tier_paths('cc-by')['gold'] / 'task2_search_screen.jsonl'
        rows = c.read_jsonl(path)
        rows[0]['excluded_pmids'].append('1')
        c.write_jsonl(path, rows)
    elif problem == 'missing':
        (inputs / 'result_sets/rules/PMC1__0__0.txt').unlink()
    elif problem == 'corrupt':
        (inputs / 'result_sets/rules/PMC1__0__0.txt').write_text('99\n')
    elif problem == 'missing_ledger':
        c.write_jsonl(inputs / 'result_sets/rules.jsonl', [])
    elif problem == 'stale':
        path = inputs / 'result_sets/rules.jsonl'
        row = c.read_jsonl(path)[-1]
        c.write_jsonl(path, [dict(row, translation_sha='stale', status='failed',
                                error_class='SliceTooLarge')])
    elif problem == 'connection':
        path = inputs / 'result_sets/rules.jsonl'
        full.append_rows(path, [dict(c.read_jsonl(path)[-1], status='failed',
                                     error_class='ConnectionError')])
    elif problem == 'translation':
        c.write_jsonl(inputs / 'translations/rules.jsonl', [])
    else:
        path = inputs / 'result_sets/rules.jsonl'
        row = c.read_jsonl(path)[-1]
        row.update(status='failed') if problem == 'failed' else row.update(consistency='mismatch', consistency_difference=['1'])
        full.append_rows(path, [row])
    output = tmp_path / 'output'
    with pytest.raises(ValueError) as failure:
        build.build('cc-by', inputs, output)
    assert 'PMC1' in str(failure.value) and not output.exists()
    if problem == 'mismatch':
        rows, _ = build.build('cc-by', inputs, output, allow_mismatch=True)
        assert rows[0]['consistency_mismatches'][0]['ledger_difference'] == ['1']


def test_population_excludes_any_translator_not_complete(inputs):
    path = full.tier_paths('cc-by')['reports'] / 'pubmed_search_recall.jsonl'
    rows = c.read_jsonl(path)
    rows[0]['translators']['model-opus']['status'] = 'combination_unknown'
    c.write_jsonl(path, rows)
    assert full.load_population('cc-by', inputs) == []
    assert full.run('cc-by', inputs, session=Session(), **OPTIONS) == dict(ok=0, failed=0, skipped=0)


@pytest.mark.parametrize('name', full.TRANSLATORS)
@pytest.mark.parametrize('threshold', [None, 0])
def test_translation_incomplete_exclusions(inputs, tmp_path, name, threshold):
    populate_results(inputs)
    path = full.tier_paths('cc-by')['reports'] / 'pubmed_search_recall.jsonl'
    complete = c.read_jsonl(path)[0]
    incomplete = copy.deepcopy(complete)
    incomplete['pmcid'] = 'PMC2'
    missing = [dict(strategy_index=0, segment=0, reason='untranslatable', detail='structure')]
    incomplete['translators'][name].update(status='incomplete', missing_units=missing)
    selected_out = dict(copy.deepcopy(incomplete), pmcid='PMC3', status='excluded',
                        reason='no_medline_named_strategy')
    other_tier = dict(copy.deepcopy(incomplete), pmcid='PMC4', tier='cc-by-nc')
    c.write_jsonl(path, [incomplete, selected_out, other_tier, complete])
    expected = [dict(pmcid='PMC2', reason='translation_incomplete',
                     translators={n: 'incomplete' if n == name else 'complete' for n in full.TRANSLATORS},
                     missing_units={n: missing if n == name else [] for n in full.TRANSLATORS})]
    if threshold == 0:
        expected.insert(0, dict(pmcid='PMC1', reason='result_set_too_large', n_records=6))
    population, excluded = full.load_result_sets('cc-by', inputs, max_review_records=threshold)
    assert excluded == expected
    assert [r['review']['pmcid'] for r in population] == ([] if threshold == 0 else ['PMC1'])
    assert records.collect_pmids('cc-by', inputs, max_review_records=threshold) == (
        set() if threshold == 0 else {'1', '2', '3', '4', '5', '6', '7', '10'})
    output = tmp_path / 'output'
    rows, summary = build.build('cc-by', inputs, output, max_review_records=threshold)
    assert summary['excluded_reviews'] == expected
    assert json.loads((output / 'summary.json').read_text(encoding='utf-8')) == summary
    assert [r['pmcid'] for r in rows] == ([] if threshold == 0 else ['PMC1'])
    assert c.read_jsonl(output / 'reviews.jsonl') == rows
    assert summary['reviews'] == len(rows)
    assert summary['records'] == (0 if threshold == 0 else 6)
    assert summary['label_totals'] == (dict.fromkeys(build.LABELS, 0) if threshold == 0 else rows[0]['counts'])
    for pmcid in ('PMC2', 'PMC3', 'PMC4'):
        assert not (output / f'labels/{pmcid}.jsonl').exists()
        assert not (output / f'ris/{pmcid}.ris').exists()
    assert '- PMC2: translation_incomplete (' in (output / 'README.md').read_text(encoding='utf-8')


def test_shared_operator_budget_helpers():
    assert full.OPERATOR_BUDGET == pq.OPERATOR_BUDGET == 1900
    assert full.operators is pq.operators
    assert full.filter_operators is pq.filter_operators
    node = pq.parse('("AND OR"[tiab] OR asthma[tiab]) NOT (x AND y)')
    assert pq.operators(node) == 3
    assert pq.filter_operators(pq.render(node)) == 3


@pytest.mark.parametrize('seed', range(4))
@pytest.mark.parametrize('case', ['packed_or', 'carried_and', 'fallback_and', 'uid_not', 'nested', 'dates'])
def test_concurrent_fixed_universe_equivalence(seed, case):
    import random
    import time

    universe = {str(i) for i in range(1, 36001 if case == 'dates' else 402)}
    leaves = dict(a=universe, b={p for p in universe if int(p) % 2 == 0},
                  c={p for p in universe if int(p) % 3 == 0},
                  tiny={p for p in universe if int(p) % 7 == 0})
    trees = {
        'packed_or': ('OR', [wild('b', 150), wild('c', 150), wild('tiny', 150)]),
        'carried_and': ('AND', [('leaf', 'tiny'), ('OR', [wild('b', 150), wild('c', 150)])]),
        'fallback_and': ('AND', [('OR', [wild('a', 150), wild('b', 150)]),
                                 ('OR', [wild('c', 150), wild('tiny', 150)])]),
        'uid_not': ('NOT', [wild('a', 150), ('OR', [wild('b', 150), wild('c', 150)])]),
        'nested': ('OR', [('AND', [('leaf', 'tiny'), ('OR', [wild('b', 150), wild('c', 150)])]),
                           ('NOT', [wild('a', 150), wild('b', 150)])]),
        'dates': ('leaf', 'a'),
    }
    tree = trees[case]

    def interpret(node, dates=universe):
        op, value = node
        if op == 'leaf':
            if value == 'DATE':
                return dates
            if value.endswith('[uid]'):
                return {value[:-5]} & universe
            return leaves[value.rstrip('*')]
        parts = [interpret(child, dates) for child in value]
        if op == 'OR':
            return set.union(*parts)
        if op == 'AND':
            return set.intersection(*parts)
        return parts[0] - set.union(*parts[1:])

    def handler(params):
        term = params['term']
        time.sleep(random.Random(f'{seed}:{term}').random() / 1000)
        bounds = re.findall(r'"1800/01/(0[1-4])"\[edat\]', term)
        start, end = map(int, bounds)
        dates = {p for p in universe if start <= (int(p) - 1) % 4 + 1 <= end}
        normalized = re.sub(r'\("1800/01/0[1-4]"\[edat\] : "1800/01/0[1-4]"\[edat\]\)',
                            'DATE', term)
        values = interpret(pq.parse(normalized), dates)
        return Response(len(values), sorted(values, key=int)[:params['retmax']],
                        warninglist={'quotedphrasesnotfound': ['same diagnostic']})

    owners, pending = {}, [tree]
    while pending:
        node = pending.pop()
        owners[id(node)] = len(owners) + 1
        if node[0] != 'leaf':
            pending.extend(node[1])
    serial = evaluator(Session(handler), workers=1, owners=owners)
    concurrent = evaluator(Session(handler), workers=4, owners=owners)
    expected = interpret(tree)
    assert serial.evaluate(tree) == concurrent.evaluate(tree) == expected
    assert sorted(map(lambda row: json.dumps(row, sort_keys=True), serial.slices)) == sorted(
        map(lambda row: json.dumps(row, sort_keys=True), concurrent.slices))
    assert serial.steps == concurrent.steps
    if case == 'dates':
        assert serial.requests == concurrent.requests == 2 * len(serial.slices) - 1 == 7


def test_cached_overflow_skips_root_request():
    session = search_session(['1'])
    ev = evaluator(session)
    ev.counts[full.query_text(('leaf', 'a'), [ev.clause])] = 10000
    assert ev.evaluate(('leaf', 'a')) == {'1'}
    assert ev.requests == 2
    assert all(ev.clause not in call['term'] for call in session.calls)


def test_global_limiter_concurrent_endpoints_and_retries(monkeypatch):
    import threading
    import time
    import request_limiter as admission

    class Clock:
        now = 0.0
        def sleep(self, delay):
            self.now += delay
    clock = Clock()
    limiter = admission.RequestLimiter(.125, 4, clock=lambda: clock.now, sleep=clock.sleep)
    monkeypatch.setattr(admission, 'GLOBAL_LIMITER', limiter)
    lock = threading.Lock()
    starts, outstanding, attempts = [], [], {}
    active = 0

    class MixedSession:
        def post(self, url, data, timeout):
            nonlocal active
            key = data['id']
            with lock:
                starts.append(clock.now)
                active += 1
                outstanding.append(active)
                attempts[key] = attempts.get(key, 0) + 1
                attempt = attempts[key]
            try:
                time.sleep(.003)
                if attempt == 1:
                    return Response(status=429)
                return Response(text='PMID- 1\n') if url == records.EFETCH_URL else Response()
            finally:
                with lock:
                    active -= 1

    def call(index):
        fn, url = ((records.post_with_retry, records.EFETCH_URL) if index % 2 else
                   (runner.post_with_retry, runner.ESEARCH_URL))
        return fn(MixedSession(), url, {'id': str(index)}, api_delay=.125,
                  sleep=lambda _: None, jitter=lambda: 0)
    admission.parallel_map(call, range(24), 16)
    assert len(starts) == 48
    assert all(b - a >= .125 for a, b in zip(starts, starts[1:]))
    assert 1 < max(outstanding) <= 4
    assert limiter.in_flight == 0


def test_retry_backoff_releases_request_slot():
    from request_limiter import RequestLimiter
    limiter = RequestLimiter(0, 1)
    waits = []
    def backoff(delay):
        assert limiter.in_flight == 0
        with limiter:
            waits.append(delay)
    session = Session(responses=[Response(status=429), Response()])
    runner.post_with_retry(session, runner.ESEARCH_URL, {}, limiter=limiter,
                           sleep=backoff, jitter=lambda: 0)
    assert waits == [1]


def test_concurrent_resume_after_persistence_exception(inputs, monkeypatch):
    original = full.append_rows
    finished = []
    def crash(path, rows):
        if finished:
            raise RuntimeError('simulated interruption')
        original(path, rows)
        finished.extend(rows)
    monkeypatch.setattr(full, 'append_rows', crash)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        full.run('cc-by', inputs, session=search_session(['1']), workers=4, **OPTIONS)
    monkeypatch.setattr(full, 'append_rows', original)
    assert full.run('cc-by', inputs, session=search_session(['1']), workers=4, **OPTIONS) == dict(
        ok=1, failed=0, skipped=1)
    rows = [row for name in full.TRANSLATORS
            for row in c.read_jsonl(inputs / 'result_sets' / f'{name}.jsonl')]
    assert len(rows) == 2
    assert all(row['method'] == 'full_set_v1' and row['implementation'] == 'concurrent_v1' for row in rows)
    assert len({runner.run_key(row) for row in rows}) == 2
    assert runner.run_key(finished[0]) in {runner.run_key(row) for row in rows}


@pytest.mark.parametrize('seed', range(3))
def test_records_concurrent_equivalence_and_streaming_resume(tmp_path, monkeypatch, seed):
    import random
    import time
    def handler(params):
        time.sleep(random.Random(f"{seed}:{params['id']}").random() / 1000)
        ids = params['id'].split(',')
        returned = [p for p in ids if int(p) % 11 and (len(ids) == 1 or int(p) % 5)]
        return Response(text='\n'.join(f'PMID- {p}\nTI  - title {p}\n' for p in returned))
    pmids = {str(i) for i in range(1, 62)}
    outputs = []
    for workers in (1, 4):
        work = tmp_path / str(workers)
        path = work / 'records/medline_cache.jsonl'
        full.append_rows(path, [dict(pmid='1', medline_text='old'), dict(pmid='1', status='not_returned'),
                               dict(pmid='2', status='not_returned'), dict(pmid='2', medline_text='saved')])
        assert records.cached_pmids(path) == {'2'}
        monkeypatch.setattr(runner, 'optional_rows', lambda _: pytest.fail('cache must stream'))
        totals = records.fetch_pmids(pmids, work, session=medline_session(handler), workers=workers,
                                    batch_size=13, **OPTIONS)
        rows = c.read_jsonl(path)
        outputs.append((totals, {r['pmid']: (r.get('medline_text'), r.get('status')) for r in rows}))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize('seed', range(4))
def test_concurrent_carried_fallback_discards_speculative_observations(seed):
    import random
    import time
    tree = ('AND', [('leaf', 'tiny'), wild('a', 140), wild('b', 140), wild('c', 140)])
    def handler(params):
        term = params['term']
        time.sleep(random.Random(f'{seed}:{term}').random() / 1000)
        if '(tiny)' in term and 'b*' in term:
            return Response(ERROR='number of wildcards exceeds 256')
        values = ['2'] if '(tiny)' in term else ['2', '3']
        return Response(len(values), values if params['retmax'] else [],
                        warninglist={'quotedphrasesnotfound': [term]})
    owners = {id(node): i for i, node in enumerate(tree[1], 1)}
    serial = evaluator(Session(handler), workers=1, owners=owners)
    concurrent = evaluator(Session(handler), workers=4, owners=owners)
    assert serial.evaluate(tree) == concurrent.evaluate(tree) == {'2'}
    assert sorted(json.dumps(row, sort_keys=True) for row in serial.slices) == sorted(
        json.dumps(row, sort_keys=True) for row in concurrent.slices)
    assert serial.steps == concurrent.steps


def test_atomic_result_file_failure_is_recorded(inputs, monkeypatch):
    def fail(*args):
        raise OSError('simulated write failure')
    monkeypatch.setattr(c, 'atomic_text', fail)
    assert full.run('cc-by', inputs, ['rules'], session=search_session(['1']), **OPTIONS)['failed'] == 1
    row = c.read_jsonl(inputs / 'result_sets/rules.jsonl')[0]
    assert row['error_class'] == 'OSError'
    assert all(key not in row for key in ('count', 'file_sha256', 'consistency'))


# Captured from the original builder; fingerprints are fixed to remove run timestamps.
LEGACY_OUTPUT_BYTES = {'labels/PMC1.jsonl': b'{"exclusion_reason": null, "label": "included", "pmid": "1", "retrieved_by": ["rules'
                      b'"], "study_id": ["study-a"]}\n{"exclusion_reason": null, "label": "included", "pmid":'
                      b' "2", "retrieved_by": ["model-opus"], "study_id": ["study-a"]}\n{"exclusion_reason": '
                      b'"Wrong population", "label": "fulltext_excluded", "pmid": "3", "retrieved_by": ["rul'
                      b'es"], "study_id": ["excluded-study"]}\n{"exclusion_reason": null, "label": "included"'
                      b', "pmid": "4", "retrieved_by": ["model-opus"], "study_id": null}\n{"exclusion_reason"'
                      b': null, "label": "abstract_excluded", "pmid": "5", "retrieved_by": ["rules", "model-'
                      b'opus"], "study_id": null}\n{"exclusion_reason": null, "label": "abstract_excluded", "'
                      b'pmid": "10", "retrieved_by": ["model-opus"], "study_id": null}\n',
 'README.md': b'# Search-and-screening benchmark (cc-by)\n\nThis local dataset contains 1 reviews and 6 re'
              b'view-record\npairs. Counts sum across reviews; the same PMID can occur in several reviews'
              b'.\n\n- `reviews.jsonl`: review metadata, pasteable queries including entry-date cutoff,\n  '
              b'unit counts, recall, missed gold PMIDs, missing metadata and input SHA-256 values.\n- `labels'
              b'/<PMCID>.jsonl`: PMID, label, study IDs, exclusion reason and translators\n  that retrieved t'
              b'he record. Study IDs preserve multiple mappings when present.\n- `ris/<PMCID>.ris`: screening'
              b' inputs with bibliographic metadata and abstracts;\n  labels are not embedded. Records withou'
              b't cached MEDLINE text are omitted from\n  RIS and listed as `records_missing`; they remain in'
              b' the labels and result set.\n'
              b'  Book and report titles in MEDLINE `BTI` supply the RIS title when `TI` is absent,\n'
              b"  while a chapter's book title is written as `T2`.\n"
              b'- `summary.json`: aggregate counts, PMID/study micro and macro r'
              b'ecall, references,\n  and `excluded_reviews` with failed units and error classes.\n\nPopula'
              b'tion comprises reviews scored complete by `report.py` for both rules and\nmodel-opus, except '
              b'reviews with current deterministic result-set failures\n(`SliceTooLarge`, `ResultTooLarge`, `'
              b'WildcardLimit`, `OperatorLimit`). All units of\nthose reviews are excluded from labels, RIS, '
              b'review rows and aggregate counts.\n'
              b'Selected reviews not complete for both translators are listed in `excluded_reviews`\n'
              b'with reason `translation_incomplete`, translator statuses and per-translator\n'
              b'`missing_units` as stored in the report; they contribute no benchmark outputs or totals.\n'
              b'Other failed, missing, stale or corrupt results still prev'
              b'ent a build.\nEvery selected MEDLINE/PubMed strategy and segment of retained reviews is inclu'
              b'ded. The\nsearch result is the UNION of rules and Opus translations. Source date restrictions'
              b'\nare removed where the translator can remove them cleanly (retained restrictions\nremain '
              b'visible in the query). The cutoff is PubMed entry date (`edat`), from\n1800-01-01 through the'
              b" last incorporated MEDLINE search date, inclusive. Month-only\ncutoffs use the month's final "
              b'day. No history references are used; Boolean sets\nare combined locally and large searches ar'
              b'e split into entry-date ranges.\n\nTask 2 gold `included_pmids` gives `included`; `exclude'
              b'd_pmids` gives\n`fulltext_excluded`; every other retrieved PMID is `abstract_excluded`.\nA'
              b'bstract exclusion is inferred, not reviewer-reported. Reasons are attached only\nwhen a gold '
              b'exclusion-reason row explicitly names the PMID. Gold PMIDs the search\ndid not return are lis'
              b'ted separately and are NOT added to the result set. A study\nis retrieved if any included PMI'
              b'D is found; unmapped PMIDs are singleton studies.\nStudies without PMIDs are outside the stud'
              b'y-recall denominator. Present-day PubMed\nindexing and translation approximations can differ '
              b'from the historical search;\nan entry-date cutoff does not reconstruct a historical database '
              b'snapshot.\nA single date slice above 9,999 records cannot be fetched and fails the unit.\n'
              b'Consistency mismatches require an explicit override and are listed per review.\n\nReview-d'
              b"erived labels follow the tier's licence (cc-by). Abstracts in\nthe RIS are the publishers' co"
              b'pyright and must not be redistributed without\nchecking. These files are kept locally under g'
              b'itignored data; publishing is a\nseparate decision.\n\nExcluded reviews:\n\nNone.\n\nCounts'
              b': included=3,\nfulltext_excluded=1,\nabstract_excluded=2,\nmissing MEDLINE=1.\nPMID recall ('
              b'micro/macro): 0.75 / 0.75.\nStudy recall (micro/macro): 0.6666666666666666 / 0.66666666666666'
              b'66.\n',
 'reviews.jsonl': b'{"cochrane_id": "CD000001", "consistency_mismatches": [], "counts": {"abstract_excluded"'
                  b': 2, "fulltext_excluded": 1, "included": 3}, "cutoff_basis": "month_end", "cutoff_date":'
                  b' "2020-02-29", "fulltext_excluded_not_retrieved": ["7"], "included_not_retrieved": ["6"]'
                  b', "included_recall": 0.75, "included_studies_retrieved": 2, "included_studies_without_pm'
                  b'ids": 1, "included_study_recall": 0.6666666666666666, "n_included_pmids": 4, "n_included'
                  b'_studies": 3, "n_records": 6, "pmcid": "PMC1", "records_missing": ["10"], "reference": {'
                  b'"gold": [{"path": "task1_protocol.jsonl", "sha256": "fixture-sha256"}, {"path": "task2_s'
                  b'earch_screen.jsonl", "sha256": "fixture-sha256"}], "result_sets": [{"path": "PMC1__0__0.'
                  b'txt", "sha256": "fixture-sha256"}, {"path": "PMC1__0__0.txt", "sha256": "fixture-sha256"'
                  b'}], "translations": {"model-opus": {"path": "model-opus.jsonl", "sha256": "fixture-sha25'
                  b'6"}, "rules": {"path": "rules.jsonl", "sha256": "fixture-sha256"}}}, "tier": "cc-by", "u'
                  b'nits": [{"count": 3, "database": "MEDLINE", "query": "(\\"cancer\\"[ti]) AND ((\\"1800/'
                  b'01/01\\"[edat] : \\"2020/02/29\\"[edat]))", "result_set": {"path": "PMC1__0__0.txt", "s'
                  b'ha256": "fixture-sha256"}, "segment": 0, "strategy_index": 0, "translation_sha": "a91c6b'
                  b'1ba5e33abba57127e52e4407e494101a49eefca772f8af332d443c3f0b", "translator": "rules"}, {"c'
                  b'ount": 4, "database": "MEDLINE", "query": "(\\"cancer\\"[ti]) AND ((\\"1800/01/01\\"[eda'
                  b't] : \\"2020/02/29\\"[edat]))", "result_set": {"path": "PMC1__0__0.txt", "sha256": "fi'
                  b'xture-sha256"}, "segment": 0, "strategy_index": 0, "translation_sha": "a91c6b1ba5e33abba'
                  b'57127e52e4407e494101a49eefca772f8af332d443c3f0b", "translator": "model-opus"}]}\n',
 'ris/PMC1.ris': b'TY  - JOUR\nID  - 1\nAN  - 1\nTI  - title 1\nUR  - https://pubmed.ncbi.nlm.nih.gov/1/\nER'
                 b'  - \n\nTY  - JOUR\nID  - 2\nAN  - 2\nTI  - title 2\nUR  - https://pubmed.ncbi.nlm.nih.gov'
                 b'/2/\nER  - \n\nTY  - JOUR\nID  - 3\nAN  - 3\nTI  - title 3\nUR  - https://pubmed.ncbi.n'
                 b'lm.nih.gov/3/\nER  - \n\nTY  - JOUR\nID  - 4\nAN  - 4\nTI  - title 4\nUR  - https://pub'
                 b'med.ncbi.nlm.nih.gov/4/\nER  - \n\nTY  - JOUR\nID  - 5\nAN  - 5\nTI  - title 5\nUR  - h'
                 b'ttps://pubmed.ncbi.nlm.nih.gov/5/\nER  - \n\n',
 'summary.json': b'{\n  "excluded_reviews": [],\n  "fulltext_excluded_not_retrieved": 1,\n  "included_not_'
                 b'retrieved": 1,\n  "label_totals": {\n    "abstract_excluded": 2,\n    "fulltext_exclude'
                 b'd": 1,\n    "included": 3\n  },\n  "pmid_macro_recall": 0.75,\n  "pmid_micro_recall": 0.'
                 b'75,\n  "records": 6,\n  "records_missing": 1,\n  "reference": {\n    "gold": [\n      {\n '
                 b'       "path": "task1_protocol.jsonl",\n        "sha256": "fixture-sha256"\n      },\n '
                 b'     {\n        "path": "task2_search_screen.jsonl",\n        "sha256": "fixture-sha25'
                 b'6"\n      }\n    ],\n    "records": {\n      "path": "medline_cache.jsonl",\n      "sha25'
                 b'6": "fixture-sha256"\n    },\n    "report": {\n      "path": "pubmed_search_recall.json'
                 b'l",\n      "sha256": "fixture-sha256"\n    },\n    "result_sets": [\n      {\n        "pa'
                 b'th": "PMC1__0__0.txt",\n        "sha256": "fixture-sha256"\n      },\n      {\n        "'
                 b'path": "PMC1__0__0.txt",\n        "sha256": "fixture-sha256"\n      }\n    ],\n    "revi'
                 b'ews": {\n      "path": "reviews.jsonl",\n      "sha256": "fixture-sha256"\n    },\n    "'
                 b'strategies": {\n      "path": "strategies.jsonl",\n      "sha256": "fixture-sha256"\n  '
                 b'  },\n    "translations": {\n      "model-opus": {\n        "path": "model-opus.jsonl",'
                 b'\n        "sha256": "fixture-sha256"\n      },\n      "rules": {\n        "path": "rules'
                 b'.jsonl",\n        "sha256": "fixture-sha256"\n      }\n    }\n  },\n  "reviews": 1,\n  "st'
                 b'udy_macro_recall": 0.6666666666666666,\n  "study_micro_recall": 0.6666666666666666,\n  "ti'
                 b'er": "cc-by"\n}\n'}


def output_bytes(output):
    return {p.relative_to(output).as_posix(): p.read_bytes()
            for p in output.rglob('*') if p.is_file()}


def test_streaming_build_matches_legacy_bytes(inputs, tmp_path, monkeypatch):
    populate_results(inputs)
    full.append_rows(inputs / 'records/medline_cache.jsonl',
                     [dict(pmid=str(i), medline_text=f'PMID- {i}\nTI  - title {i}\n') for i in range(1, 6)])
    monkeypatch.setattr(build, 'fingerprint', lambda path: dict(path=path.name, sha256='fixture-sha256'))
    output = tmp_path / 'output'
    build.build('cc-by', inputs, output)
    expected = dict(LEGACY_OUTPUT_BYTES)
    summary = json.loads(expected['summary.json'])
    summary['max_review_records'] = None
    expected['summary.json'] = (json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    assert output_bytes(output) == expected


def test_record_index_last_row_rebuild_and_reuse(tmp_path, monkeypatch):
    import os
    import sqlite3
    from contextlib import closing

    cache = tmp_path / 'medline_cache.jsonl'
    full.append_rows(cache, [dict(pmid='1', medline_text='old'), dict(pmid='1', status='not_returned'),
                             dict(pmid='2', status='not_returned'), dict(pmid='2', medline_text='new'),
                             dict(pmid='3', medline_text='', status='not_returned')])
    with cache.open('a', encoding='utf-8') as stream:
        stream.write('\n')
    index = build.record_index(cache)
    def contents():
        with closing(sqlite3.connect(index)) as connection:
            return (list(connection.execute('SELECT * FROM records ORDER BY pmid')),
                    {k: json.loads(v) for k, v in connection.execute('SELECT * FROM metadata')})
    rows, metadata = contents()
    assert rows == [('1', None, 'not_returned'), ('2', 'new', 'fetched'), ('3', '', 'not_returned')]
    assert metadata['lines'] == 6
    assert metadata['size'] == cache.stat().st_size
    assert metadata['mtime_ns'] == cache.stat().st_mtime_ns
    stamp = index.stat().st_mtime_ns
    original_open = Path.open
    def no_cache_read(path, *args, **kwargs):
        assert path != cache, 'unchanged cache should not be read'
        return original_open(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', no_cache_read)
        assert build.record_index(cache) == index
    assert index.stat().st_mtime_ns == stamp
    full.append_rows(cache, [dict(pmid='1', medline_text='latest')])
    build.record_index(cache)
    assert contents()[0][0] == ('1', 'latest', 'fetched')
    before = cache.stat()
    os.utime(cache, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    build.record_index(cache)
    assert contents()[1]['mtime_ns'] == cache.stat().st_mtime_ns
    assert contents()[1]['lines'] == 7
    saved = index.read_bytes()
    with cache.open('a', encoding='utf-8') as stream:
        stream.write('invalid JSON\n')
    with pytest.raises(json.JSONDecodeError):
        build.record_index(cache)
    assert index.read_bytes() == saved
    assert not list(tmp_path.glob('*.tmp*'))


def test_record_lookup_chunks_and_streaming_fingerprint(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing

    cache = tmp_path / 'cache.jsonl'
    full.append_rows(cache, [dict(pmid=str(i), medline_text=f'PMID- {i}\n') for i in range(1, 1902)])
    expected = report.fingerprint(cache)
    monkeypatch.setattr(Path, 'read_bytes', lambda _: pytest.fail('fingerprint must stream'))
    assert build.fingerprint(cache) == expected
    with closing(sqlite3.connect(build.record_index(cache))) as connection:
        connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 900)
        chunks = list(build.record_chunks(connection, {str(i) for i in range(1, 1903)}))
    assert [len(ids) for ids, _ in chunks] == [900, 900, 102]
    assert [p for ids, _ in chunks for p in ids] == [str(i) for i in range(1, 1903)]
    assert '1902' not in chunks[-1][1]


@pytest.mark.parametrize('problem', ['conflict', 'stale', 'cutoff', 'conversion', 'publish'])
def test_failure_preserves_published_directory(inputs, tmp_path, monkeypatch, problem):
    populate_results(inputs)
    output = tmp_path / 'output'
    build.build('cc-by', inputs, output)
    before = output_bytes(output)
    if problem in ('conflict', 'stale'):
        path = full.tier_paths('cc-by')['gold'] / 'task2_search_screen.jsonl'
        rows = c.read_jsonl(path)
        rows[0]['excluded_pmids' if problem == 'conflict' else 'included_pmids'].append('1' if problem == 'conflict' else '99')
        c.write_jsonl(path, rows)
    elif problem == 'cutoff':
        original = full.load_result_sets
        def inconsistent(*args, **kwargs):
            population, excluded = original(*args, **kwargs)
            unit = population[0]['units'][-1]
            unit['strategy'] = dict(unit['strategy'], cutoff_basis='different')
            return population, excluded
        monkeypatch.setattr(full, 'load_result_sets', inconsistent)
    elif problem == 'conversion':
        full.append_rows(inputs / 'records/medline_cache.jsonl', [dict(pmid='1', medline_text='PMID- 99\n')])
    else:
        original = Path.rename
        def fail_publication(path, target):
            if '.staging-' in path.name:
                raise OSError('simulated publication failure')
            return original(path, target)
        monkeypatch.setattr(Path, 'rename', fail_publication)
    with pytest.raises((ValueError, OSError)):
        build.build('cc-by', inputs, output)
    assert output_bytes(output) == before
    assert not list(tmp_path.glob('output.staging-*'))
    assert not list(tmp_path.glob('output.old-*'))


@pytest.mark.parametrize('threshold', [None, 6])
def test_build_only_retains_one_reviews_unit_sets(inputs, tmp_path, monkeypatch, threshold):
    import weakref

    populate_results(inputs)
    paths = full.tier_paths('cc-by')
    sources = [*inputs.rglob('*.jsonl'), paths['gold'] / 'task1_protocol.jsonl',
               paths['gold'] / 'task2_search_screen.jsonl', paths['reports'] / 'pubmed_search_recall.jsonl']
    for path in sources:
        rows = c.read_jsonl(path)
        full.append_rows(path, [json.loads(json.dumps(row).replace('PMC1', f'PMC{i}'))
                                for i in range(2, 6) for row in rows])
    for i in range(2, 6):
        for name in full.TRANSLATORS:
            source = full.result_path(inputs, name, ('PMC1', 0, 0))
            c.atomic_text(full.result_path(inputs, name, (f'PMC{i}', 0, 0)), source.read_text(encoding='utf-8'))
    live, observed = {}, []
    original = full.read_unit_pmids
    def tracked(path, row, uid):
        assert {review for ref, review in live.values() if ref() is not None} <= {uid[0]}
        values = original(path, row, uid)
        live[id(values)] = (weakref.ref(values), uid[0])
        observed.append(uid[0])
        return values
    monkeypatch.setattr(full, 'read_unit_pmids', tracked)
    output = tmp_path / 'output'
    output.mkdir()
    c.atomic_text(output / 'labels/PMC999.jsonl', 'obsolete')
    reviews, _ = build.build('cc-by', inputs, output, max_review_records=threshold)
    assert len(reviews) == 5
    assert len(observed) == 20  # Two units per review, validation and generation.
    assert all(ref() is None for ref, _ in live.values())
    assert not (output / 'labels/PMC999.jsonl').exists()


@pytest.mark.parametrize('threshold', [None, 6, 5, 0])
def test_review_union_limit_and_default(inputs, tmp_path, threshold):
    populate_results(inputs)
    population, excluded = full.load_result_sets('cc-by', inputs, max_review_records=threshold)
    expected = ([dict(pmcid='PMC1', reason='result_set_too_large', n_records=6)]
                if threshold is not None and threshold < 6 else [])
    assert excluded == expected
    assert len(population) == (0 if expected else 1)
    reviews, summary = build.build('cc-by', inputs, tmp_path / 'output', max_review_records=threshold)
    assert summary['max_review_records'] == threshold
    assert summary['excluded_reviews'] == expected
    assert summary['records'] == (0 if expected else 6)
    assert len(reviews) == len(population)
    if expected:
        assert '- PMC1: result_set_too_large (n_records=6).' in (
            tmp_path / 'output/README.md').read_text(encoding='utf-8')
        assert not list((tmp_path / 'output').glob('labels/*'))
        assert not list((tmp_path / 'output').glob('ris/*'))


def test_fetch_limit_retains_shared_pmids_and_gold(inputs, tmp_path, capsys):
    populate_results(inputs)
    paths = full.tier_paths('cc-by')
    for path in [*inputs.rglob('*.jsonl'), paths['gold'] / 'task1_protocol.jsonl',
                 paths['gold'] / 'task2_search_screen.jsonl',
                 paths['reports'] / 'pubmed_search_recall.jsonl']:
        full.append_rows(path, [json.loads(json.dumps(row).replace('PMC1', 'PMC2'))
                                for row in c.read_jsonl(path)])
    for name in full.TRANSLATORS:
        source = full.result_path(inputs, name, ('PMC1', 0, 0))
        target = full.result_path(inputs, name, ('PMC2', 0, 0))
        text = source.read_text(encoding='utf-8') + ('99\n' if name == 'rules' else '')
        c.atomic_text(target, text)
        ledger = inputs / 'result_sets' / f'{name}.jsonl'
        row = c.read_jsonl(ledger)[-1]
        full.append_rows(ledger, [dict(row, count=len(text.splitlines()), file_sha256=full.sha256(target))])
    gold_path = paths['gold'] / 'task2_search_screen.jsonl'
    gold = c.read_jsonl(gold_path)
    gold[1]['excluded_pmids'].append('98')
    c.write_jsonl(gold_path, gold)
    assert records.collect_pmids('cc-by', inputs) == {'1', '2', '3', '4', '5', '6', '7', '10', '98', '99'}
    session = medline_session(lambda p: Response(text='\n'.join(
        f'PMID- {i}\nTI  - title\n' for i in p['id'].split(','))))
    records.run('cc-by', inputs, max_review_records=6, session=session, **OPTIONS)
    assert {i for call in session.calls for i in call['id'].split(',')} == {'1', '2', '3', '4', '5', '6', '7', '10'}
    assert 'excluded_for_size=1 pmids_saved=2' in capsys.readouterr().out
    output = tmp_path / 'output'
    build.build('cc-by', inputs, output)
    reviews, summary = build.build('cc-by', inputs, output, max_review_records=6)
    assert [r['pmcid'] for r in reviews] == ['PMC1']
    assert summary['excluded_reviews'] == [dict(pmcid='PMC2', reason='result_set_too_large', n_records=7)]
    assert not (output / 'labels/PMC2.jsonl').exists()
    assert not (output / 'ris/PMC2.ris').exists()
    assert all('PMC2' not in r['path'] for r in summary['reference']['result_sets'])
    ledger = inputs / 'result_sets/rules.jsonl'
    row = c.read_jsonl(ledger)[0]
    full.append_rows(ledger, [dict(row, status='failed', error_class='SliceTooLarge')])
    population, excluded = full.load_result_sets('cc-by', inputs, max_review_records=6)
    assert population == []
    assert [(r['pmcid'], r['reason']) for r in excluded] == [
        ('PMC1', 'result_set_failed'), ('PMC2', 'result_set_too_large')]


def test_failure_precedes_size_limit(inputs):
    populate_results(inputs)
    ledger = inputs / 'result_sets/rules.jsonl'
    row = c.read_jsonl(ledger)[-1]
    full.append_rows(ledger, [dict(row, status='failed', error_class='SliceTooLarge')])
    population, excluded = full.load_result_sets('cc-by', inputs, max_review_records=1)
    assert population == []
    assert len(excluded) == 1 and excluded[0]['reason'] == 'result_set_failed'
    assert records.collect_pmids('cc-by', inputs, max_review_records=1) == set()


@pytest.mark.parametrize('module', [records, build])
def test_limit_cli_forwarding(monkeypatch, tmp_path, module):
    calls = []
    monkeypatch.setattr(module, 'run' if module is records else 'build',
                        lambda *args, **kwargs: calls.append(kwargs))
    module.main(['--tier', 'cc-by', '--work-dir', str(tmp_path), '--max-review-records', '50000'])
    assert calls[0]['max_review_records'] == 50000


def test_negative_review_limit_rejected(inputs):
    with pytest.raises(ValueError, match='nonnegative'):
        full.load_result_sets('cc-by', inputs, max_review_records=-1)
