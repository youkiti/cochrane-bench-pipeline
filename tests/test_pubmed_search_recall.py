"""Offline strategy selection, parser, translation, and model ingestion fixtures."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts/pubmed_search_recall'
sys.path.insert(0, str(SCRIPTS))
import recall_common as c
import select_strategies as selection
import translate_rules as rules
import model_translation as model


def strategy(lines, dialect='ovid', index=0):
    return dict(pmcid='PMC1', tier='cc-by', strategy_index=index, database='MEDLINE', lines=lines,
                dialect=dialect, cutoff_date='2020-02-29', cutoff_basis='month_end')


def translated(line):
    return rules.translate(strategy([line]))['steps'][0]


@pytest.mark.parametrize('line', [
    '"pyrethrins" [MeSH]', 'Drug combinations [Mesh]',
    'drug [MeSH Major Topic]', 'trial [Publication Type]', 'drug [TIAB]',
    'drug [MH]', 'drug [Title/Abstract]', 'drug [MeSH Subheading]',
    '"2003/01/01" [Date ‐ Publication]', '#21 Search (#20) AND #17',
    '21. Search (#20) AND #17',
])
def test_pubmed_printed_tag_and_history_detection(line):
    assert c.detect_dialect([line]) == 'pubmed'


@pytest.mark.parametrize('tag', [
    'mesh', 'mh', 'majr', 'mesh major topic', 'mesh terms', 'mesh subheading',
    'sh', 'tiab', 'ti', 'ab', 'tw', 'pt', 'publication type', 'title/abstract',
    'title', 'abstract', 'all fields', 'text word', 'la', 'language', 'dp',
    'date - publication', 'date – publication', 'date — publication',
    'edat', 'nm', 'sb', 'au', 'ta', 'journal',
])
def test_pubmed_tag_vocabulary_precedes_ovid(tag):
    assert c.detect_dialect(['exp cancer/', f'cancer [{tag.upper()}]']) == 'pubmed'


def test_selection():
    task1 = [dict(pmcid=f'PMC{i}', search_strategies=[
        dict(database='Ovid MeDlInE', lines=['1 exp Dizziness/']),
        dict(database='PubMed', lines=['cancer[tiab]']),
        dict(database='Embase', lines=['1 exp cancer/']),
        dict(database='MEDLINE empty', lines=[' ', ''])]) for i in range(5)]
    task1[1]['search_strategies'] = [dict(database='Embase', lines=['MEDLINE'])]
    task2 = [dict(pmcid=f'PMC{i}', included_pmids=['20', '10'] if i != 3 else [],
                  included_without_pmid=['study'], pmid_to_study_id={'10': ['a'], '99': ['excluded']}) for i in range(4)]
    dates = [dict(pmcid=f'PMC{i}', medline_last_incorporated_search_date='2020-02',
                  medline_last_search_date='2024-01-01') for i in (0, 1, 3)]
    selected, reviews = selection.select('cc-by', task1, task2, dates)
    assert len(reviews) == 4 and len(selected) == 2
    assert [s['strategy_index'] for s in selected] == [0, 1]
    assert selected[0]['cutoff_date'] == '2020-02-29'
    assert selected[0]['cutoff_basis'] == 'month_end'
    assert [r['reason'] for r in reviews] == [None, 'no_medline_named_strategy', 'no_cutoff_date', 'no_included_pmids']
    assert reviews[0]['included_pmids'] == ['10', '20']
    assert reviews[0]['pmid_to_study_id'] == {'10': ['a']}
    assert reviews[0]['included_without_pmid'] == 1
    assert reviews[0]['exclusion_notes']
    assert selection.cutoff(None) == (None, None)
    assert selection.cutoff('') == (None, None)
    assert selection.cutoff('2022-01-03') == ('2022-01-03', 'day')


@pytest.mark.parametrize('lines,hits,bodies', [
    (['1 exp Dizziness/ 5763', '6 1 or 2 or 3 or 4 or 5 59217'], [5763, 59217], ['exp Dizziness/', '1 or 2 or 3 or 4 or 5']),
    (['1 exp Dizziness/', '6 1 or 2 or 3 or 4 or 5'], [None, None], ['exp Dizziness/', '1 or 2 or 3 or 4 or 5']),
    (['17 1 and 2 and 16 (5,161)'], [5161], ['1 and 2 and 16']),
    (['1 exp Dizziness/ 5,763'], [5763], ['exp Dizziness/']),
    (['Search #1 Search: cancer[tiab] 12'], [12], ['cancer[tiab]']),
])
def test_counts(lines, hits, bodies):
    parsed = c.parse_lines(lines)
    assert [s['reported_hits'] for s in parsed] == hits
    assert [s['body'] for s in parsed] == bodies


@pytest.mark.parametrize('text,dialect', [
    ('cancer[MeSH Terms]', 'pubmed'), ('exp Dizziness/', 'ovid'), ('cancer.tw.', 'ovid'),
    ('a adj3 b', 'ovid'), ('or/1-5', 'ovid'), ('MH "Cancer+"', 'ebsco'),
    ('TI cancer', 'ebsco'), ('S1 OR S2', 'ebsco'), ('a N3 b', 'ebsco'),
    ('arbitrary prose', 'unknown'), ('exp Femoral Fractures/\nN1.tw.', 'ovid')])
def test_dialect(text, dialect):
    assert c.detect_dialect([text]) == dialect


@pytest.mark.parametrize('text,expected', [
    ('exp Dizziness/', '"Dizziness"[mh]'), ('Dizziness/', '"Dizziness"[mh:noexp]'),
    ('exp *Dizziness/', '"Dizziness"[majr]'), ('*Dizziness/', '"Dizziness"[majr:noexp]'),
    ('Dizziness/th', '"Dizziness/therapy"[mh:noexp]'),
    ('exp Dizziness/dt, tu', '("Dizziness/drug therapy"[mh] OR "Dizziness/therapeutic use"[mh])'),
    ('drug therapy.fs.', '"drug therapy"[sh]'),
    ('th.fs.', '"therapy"[sh]'),
    ('27 exp animals/ not humans.sh. 4894687', '("animals"[mh] NOT "humans"[mh:noexp])')])
def test_headings(text, expected):
    step = translated(text)
    assert step['query'] == expected
    assert step['fidelity'] == 'exact'


def test_unknown_qualifier():
    step = translated('exp Dizziness/zz')
    assert step['query'] == '"Dizziness"[mh]' and step['fidelity'] == 'broader'
    assert 'Unknown qualifier' in step['notes'][0]
    assert len(rules.QUALIFIERS) >= 76


@pytest.mark.parametrize('suffix,tag', [('ti', 'ti'), ('ab', 'ab'), ('ti,ab', 'tiab'), ('ab,ti', 'tiab'),
    ('tw', 'tiab'), ('kw', 'ot'), ('kf', 'ot'), ('ot', 'ot'), ('pt', 'pt'), ('sh', 'mh:noexp'),
    ('hw', 'mh'), ('rn', 'nm'), ('nm', 'nm'), ('jn', 'ta'), ('jw', 'ta'), ('au', 'au'), ('mp', 'tw'), ('af', 'all')])
def test_fields(suffix, tag):
    step = translated(f'cancer.{suffix}.')
    assert step['query'] == f'"cancer"[{tag}]'
    assert step['fidelity'] == ('approximate' if suffix in ('mp', 'af') else 'exact')


def test_field_distribution_and_precedence():
    assert translated('(alpha or beta).ti,ab,kw,kf.')['query'] == '(("alpha"[ot] OR "alpha"[tiab]) OR ("beta"[ot] OR "beta"[tiab]))'
    assert translated('(a or b adj2 c).ti,ab.')['query'] == '("a"[tiab] OR "b c"[tiab:~1])'
    assert translated('a.ti. or b.ti. and c.ti.')['query'] == '(("a"[ti] OR "b"[ti]) AND "c"[ti])'
    assert translated('unfielded')['fidelity'] == 'approximate'


@pytest.mark.parametrize('text,query,fidelity', [('cancer$.ti.', '"cancer*"[ti]', 'exact'),
    ('cancer*.ti.', '"cancer*"[ti]', 'exact'), ('cancer$2.ti.', '"cancer*"[ti]', 'broader')])
def test_truncation(text, query, fidelity):
    step = translated(text)
    assert (step['query'], step['fidelity']) == (query, fidelity)


@pytest.mark.parametrize('text,query,fidelity', [
    ('(heart failure adj3 chronic).ti,ab.', '"heart failure chronic"[tiab:~2]', 'exact'),
    ('(heart adj failure).ti.', '"heart failure"[ti]', 'exact'),
    ('(heart adj1 failure).ti.', '"heart failure"[ti]', 'exact'),
    ('(chronic adj3 dizz$).ti,ab.', '("chronic"[tiab] AND "dizz*"[tiab])', 'broader'),
    ('(heart adj3 failure).ab.', '("heart"[ab] AND "failure"[ab])', 'broader'),
    ('((alpha or beta) adj3 (gamma or delta)).ti.', '("alpha gamma"[ti:~2] OR "alpha delta"[ti:~2] OR "beta gamma"[ti:~2] OR "beta delta"[ti:~2])', 'exact'),
])
def test_proximity(text, query, fidelity):
    step = translated(text)
    assert (step['query'], step['fidelity']) == (query, fidelity)



@pytest.mark.parametrize('word,expected,count,fidelity', [
    ('h?emorrhag$', ['hemorrhag*', 'haemorrhag*'], 27, 'exact'),
    ('wom#n', ['women', 'woman'], 26, 'exact'),
    ('behavio?r$', ['behavior*', 'behaviour*'], 27, 'exact'),
    ('re?train$', ['retrain*', 'reetrain*'], 27, 'exact'),
    ('jd?177', ['jd177', 'jda177'], 27, 'exact'),
    ('nurse?', ['nurse', 'nursea'], 27, 'exact'),
    ('h?emorrhag$2', ['hemorrhag*', 'haemorrhag*'], 27, 'broader'),
])
def test_wildcard_variants(word, expected, count, fidelity):
    step = translated(word + '.ti,ab,kw.')
    assert step['fidelity'] == fidelity
    assert step['query'].count('[tiab]') == count
    assert step['query'].count('[ot]') == count
    for variant in expected:
        for tag in ('tiab', 'ot'):
            assert f'"{variant}"[{tag}]' in step['query']
    assert not __import__('re').search(r'"\w{0,3}\*"', step['query'])


def test_wildcard_product_limits():
    step = translated('abcd?x?z.ti.')
    assert step['fidelity'] == 'exact'
    assert step['query'].count('[ti]') == 728
    assert '"abcdxaz"[ti]' in step['query']
    for word in ('abcd?x?y?z', 'abcd#x#y#z'):
        step = translated(word + '.ti.')
        assert step['query'] == '"abcd*"[ti]'
        assert step['fidelity'] == 'broader'
        assert any('729' in note for note in step['notes'])
    for word in ('abc?x?y?z', 'ab#x#y#z', 'a?$', 'ab#$2'):
        step = translated(word + '.ti.')
        assert step['query'] is None and step['fidelity'] == 'untranslatable'
        assert any('shorter than 4' in note for note in step['notes'])


def test_wildcards_in_phrases_and_proximity():
    step = translated('(organi?ational adj2 justice).ti,ab.')
    assert step['fidelity'] == 'exact'
    assert step['query'].count('[tiab:~1]') == 27
    for spelling in ('organizational', 'organisational'):
        assert f'"{spelling} justice"[tiab:~1]' in step['query']
    step = translated('"wom#n nurse?".ti.')
    assert step['fidelity'] == 'exact' and step['query'].count('[ti]') == 702
    assert '"women nurse"[ti]' in step['query']
    assert '"woman nursea"[ti]' in step['query']
    step = translated('(wom#n nurse adj2 justice).ti.')
    assert step['fidelity'] == 'exact'
    assert '"women nurse justice"[ti:~1]' in step['query']
    for text in ('(wom#n adj2 nurse?).ti.', '(wom#n nurse? adj2 justice).ti.'):
        step = translated(text)
        assert step['fidelity'] == 'broader' and ' AND ' in step['query']
        assert ':~' not in step['query']
        assert any('200 pairs' in note for note in step['notes'])
    step = translated('(behavio?r$ adj2 therapy).ti.')
    assert step['fidelity'] == 'broader' and ' AND ' in step['query']
    assert '"behavior*"[ti]' in step['query']
    assert any('PubMed drops proximity' in note for note in step['notes'])


@pytest.mark.parametrize('text,query,fidelity', [
    ('electr$ cigar$.ti,ab.', '"electr* cigar*"[tiab]', 'exact'),
    ('psycho$ therap$', '"psycho* therap*"[tw]', 'approximate'),
    ('psycho$ therap$.ti.', '"psycho* therap*"[ti]', 'exact'),
])
def test_truncated_nonfinal_phrase_words(text, query, fidelity):
    step = translated(text)
    assert (step['query'], step['fidelity']) == (query, fidelity)


@pytest.mark.parametrize('line,body,fragment', [
    ('9 sport$.tw. (8', 'sport$.tw.', '(8'),
    ('11 exercise$.tw. (2', 'exercise$.tw.', '(2'),
    ('9 sport$.tw. (8,123', 'sport$.tw.', '(8,123'),
])
def test_stray_unbalanced_hit_counts(line, body, fragment):
    parsed = c.parse_lines([line])[0]
    note = f'Dropped stray unbalanced hit-count fragment "{fragment}"'
    assert parsed['body'] == body and parsed['source'] == line
    assert parsed['reported_hits'] is None and parsed['notes'] == [note]
    step = translated(line)
    assert step['fidelity'] == 'exact' and step['query'] == translated(body)['query']
    assert step['source'] == line and step['notes'] == [note]
    source = strategy([line])
    prompt = model.prompt(source, c.segment_strategy([line])[0])
    bodies = prompt.split('Parsed step bodies (translate these; preserve source and existing notes):\n')[1]
    assert json.loads(bodies.split('\n\nAnnotations')[0]) == [dict(step=parsed['step'], body=body)]
    assert json.dumps(note) in prompt
    assert json.dumps(line) in prompt


def test_hit_count_fragment_requires_balanced_prefix():
    line = '1 (sport$.tw. or (8'
    assert c.parse_lines([line])[0]['body'] == '(sport$.tw. or (8'
    assert not c.parse_lines([line])[0]['notes']
    assert c.parse_lines(['1 sport$.tw. (8)'])[0]['reported_hits'] == 8


def test_proximity_fallback_groups():
    for left, right in [('alpha or beta$', 'gamma or delta'),
                        (' or '.join('word'+str(i) for i in range(15)), ' or '.join('other'+str(i) for i in range(15)))]:
        step = translated(f'(({left}) adj3 ({right})).ti,ab.')
        assert step['fidelity'] == 'broader'
        assert ' AND ' in step['query'] and ':~' not in step['query']
        assert step['notes']


def test_combinations_limits_segments_and_nulls():
    previous = {i: '"cancer"[tiab]' for i in range(1, 11)}
    for expr, count in [('or/1-10', 10), ('and/1,3,5', 3), ('or/1-3,7', 4), ('or/1‐3', 3)]:
        q, f, _ = rules.ovid(expr, previous)
        assert q.count('#S') == count and f == 'identity'
    assert rules.ovid('remove duplicates from 3', previous)[:2] == ('#S3', 'identity')
    for expr, query in [('english language', 'english[la]'), ('humans', 'humans[mh]'),
                        ('(randomized controlled trial or controlled clinical trial)', '"controlled clinical trial"[pt]'),
                        ('review', '"review"[pt]')]:
        q, f, _ = rules.ovid('limit 1 to ' + expr, previous)
        assert query in q and f == 'exact'
    q, f, notes = rules.ovid('limit 1 to unknown filter', previous)
    assert (q, f) == ('#S1', 'broader') and notes
    for code in ('medall', 'mesz', 'prmz', 'ppez'):
        assert rules.ovid('1 use ' + code, previous)[:2] == ('#S1', 'identity')
    for code in ('oemezd', 'emez', 'emczd', 'psyh', 'psyc'):
        assert rules.ovid('1 use ' + code, previous)[:2] == (None, 'not_medline')
    previous[2] = None
    for expr, expected in [('1 or 2', 'narrower'), ('1 and 2', 'broader'), ('1 not 2', 'broader')]:
        q, f, notes = rules.ovid(expr, previous)
        assert (q, f) == ('#S1', expected) and notes
    assert rules.ovid('2 or 2', previous)[0] is None
    assert rules.ovid('2 not 1', previous)[0] is None


@pytest.mark.parametrize('text', [
    'ed=20100101-20221231', 'yr="2020"', 'dt="2020"', 'ez="2020"',
    'da="2020"', 'ep="2020"', '(201* or 202*).yr.',
    *[f'(2010 or 2020).{suffix}.' for suffix in
      ('ed', 'dt', 'dt,ez,da', 'yr,dp,dt,ep,ez', 'ep', 'ez', 'da', 'dp')],
])
def test_dates(text):
    assert rules.ovid(text, {}) == (None, 'date_limit', [rules.DATE_NOTE])


@pytest.mark.parametrize('text,query', [
    ('limit 1 to yr="2010 - Current"', '#S1'),
    ('limit 1 to (english language and yr="2010 -Current")', '(#S1 AND english[la])'),
    ('limit 1 to (yr="2010 -Current" and english language)', '(#S1 AND english[la])'),
    ('limit 1 to last 5 years', '#S1'),
    *[(f'limit 1 to {field}=2020', '#S1') for field in ('ed', 'dt', 'ez', 'da', 'ep')],
    ('1 and ed=20100101-20221231', '#S1'),
    ('119 not (1$ or 2$).ed.', '#S119'),
])
def test_date_operand_removal(text, query):
    q, fidelity, notes = rules.ovid(text, {1: 'query', 119: 'query'})
    assert (q, fidelity) == (query, 'broader')
    assert rules.DATE_NOTE in notes


@pytest.mark.parametrize('operator', ['and', 'or', 'not'])
def test_date_null_reference_and_validator(operator):
    row = rules.translate(strategy(['1 cancer.ti.', '2 (201* or 202*).yr.',
                                    f'3 1 {operator} 2']))
    c.validate_translation(row)
    assert row['steps'][1]['fidelity'] == 'date_limit'
    assert row['steps'][2]['query'] == '#S1'
    assert row['steps'][2]['fidelity'] == 'broader'
    assert rules.DATE_NOTE in row['steps'][2]['notes']
    assert not any('Null' in note for note in row['steps'][2]['notes'])


@pytest.mark.parametrize('date', [
    '2010:2020[dp]', '("2010/01/01"[dp] : "2020"[dp])',
    '("2010"[Date - Publication] : "3000"[Date - Publication])',
    *[f'2010:2020[{tag}]' for tag in ('pdat', 'edat', 'crdt', 'mhda', 'dcom', 'lr')],
])
@pytest.mark.parametrize('embedded', [False, True])
def test_pubmed_date_removal(date, embedded):
    query = f'cancer[ti] AND {date}' + (' AND humans[mh]' if embedded else '')
    q, fidelity, notes = rules.pubmed(query, {})
    assert q == 'cancer[ti]' + (' AND humans[mh]' if embedded else '')
    assert fidelity == 'broader' and rules.DATE_NOTE in notes


def test_pubmed_date_unclean_and_date_only():
    text = 'cancer[ti] OR 2010:2020[dp]'
    q, _, notes = rules.pubmed(text, {})
    assert q == text and 'Date restriction kept (could not remove cleanly)' in notes
    assert rules.pubmed('2010:2020[dp]', {})[:2] == (None, 'date_limit')


def test_prompt_date_rule():
    assert 'Remove every date restriction; a date-only step is date_limit with null query' in model.GUIDANCE
    assert rules.DATE_NOTE in model.GUIDANCE
    assert '[dp] range' not in model.GUIDANCE
    assert 'ed= maps to [edat]' not in model.GUIDANCE


def test_unclear_date_and_unsupported_fields():
    assert rules.ovid('1 and ez="2020"', {1: 'query'})[:2] == ('#S1', 'broader')
    assert rules.ovid('1 and da="2020"', {1: 'query'})[:2] == ('#S1', 'broader')
    assert translated('cancer.dq.')['query'] is None
    assert translated('cancer.de.')['query'] is None


def test_real_examples_and_annotation():
    lines = [
        '1. exp case control studies/ or exp cohort studies/ or Case control.tw. or (cohort adj (study or studies)).tw. or Cohort analy$.tw.',
        '2. (e-cig$ or ecig$ or electr$ cigar$ or electronic nicotine).mp. or (vape or vapes or vaping).ti,ab. or exp Electronic Nicotine Delivery Systems/',
        '1. e-cig$.mp. [mp=title, abstract, original title, name of substance word, subject heading word, protocol supplementary concept, rare disease supplementary concept, unique identifier]',
    ]
    for line in lines:
        assert translated(line)['query'] is not None
    assert any('annotation' in n for n in translated(lines[-1])['notes'])


def test_pubmed():
    row = rules.translate(strategy(['Search #1 Search: cancer[tiab] (10)', '#2 #1 AND humans[mh]'], 'pubmed'))
    assert row['steps'][0]['query'] == 'cancer[tiab]'
    assert row['steps'][1]['query'] == '#S1 AND humans[mh]'
    c.validate_translation(row)
    assert rules.translate(strategy(['(cancer[tiab]]'], 'pubmed'))['steps'][0]['query'] is None
    assert rules.translate(strategy(['mystery'], 'unknown'))['steps'][0]['query'] is None


@pytest.mark.parametrize('text,query,fidelity', [
    ('MH "Cancer+"', '"Cancer"[mh]', 'exact'), ('MH "Cancer"', '"Cancer"[mh:noexp]', 'exact'),
    ('MM "Cancer+"', '"Cancer"[majr]', 'exact'), ('TI cancer', '"cancer"[ti]', 'exact'),
    ('AB cancer', '"cancer"[ab]', 'exact'), ('TX cancer', '"cancer"[tw]', 'approximate'),
    ('cancer', '"cancer"[tw]', 'approximate'),
])
def test_ebsco(text, query, fidelity):
    assert rules.ebsco(text, {})[:2] == (query, fidelity)
    assert rules.ebsco('TI (heart N3 failure)', {})[1] == 'broader'
    assert rules.ebsco('S1 OR S2', {1: 'a', 2: 'b'})[0] == '(#S1 OR #S2)'


@pytest.mark.parametrize('mutation', ['duplicate', 'descending', 'forward', 'nullref', 'bare', 'nullness', 'final', 'type', 'notes'])
def test_validator_rejects(mutation):
    row = rules.translate(strategy(['1 cancer.ti.', '2 1']))
    c.validate_translation(row)
    if mutation == 'duplicate': row['steps'][1]['step'] = 1
    elif mutation == 'descending': row['steps'].reverse()
    elif mutation == 'forward': row['steps'][0]['query'] = '#S2'
    elif mutation == 'nullref': row['steps'][0].update(query=None, fidelity='untranslatable')
    elif mutation == 'bare': row['steps'][1]['query'] = '#1'
    elif mutation == 'nullness': row['steps'][0]['query'] = None
    elif mutation == 'final': row['final_step'] = 99
    elif mutation == 'type': row['steps'][0]['step'] = True
    else: row['steps'][0]['notes'] = 'bad'
    with pytest.raises(ValueError, match=r'PMC1/strategy 0/step'):
        c.validate_translation(row)


def test_final_step_and_coverage():
    source = strategy(['1 cancer.ti.', '2 cancer.dq.'])
    row = rules.translate(source)
    assert row['final_step'] == 1 and row['notes']
    c.check_sources(row, source)
    c.validate_translation(row)
    row['steps'].pop()
    with pytest.raises(ValueError, match='coverage'):
        c.check_sources(row, source)


def test_emit_ingest(tmp_path, capsys):
    source = strategy(['1 cancer.ti.'])
    model.emit(tmp_path, [source])
    path = tmp_path / 'model_prompts/PMC1__0__0.txt'
    before = path.stat().st_mtime_ns
    model.emit(tmp_path, [source])
    assert path.stat().st_mtime_ns == before
    prompt = path.read_text(encoding='utf-8')
    assert 'do not open any other file' in prompt and 'DROPS proximity' in prompt
    for guidance in ('zero or one character', 'exactly one character', '26 letters a-z',
                     '729 variants', 'truncation stem shorter than 4 characters',
                     '"electr* cigar*"[tiab]', '6,693 hits', '"Hip/surgery"[mh:noexp]',
                     '"Hip/su" returns 0 hits', '200-pair cap'):
        assert guidance in prompt
    assert 'In-word #/? truncate' not in prompt
    answer = rules.translate(source)
    answer_path = tmp_path / 'model_answers/test/PMC1__0__0.json'
    c.atomic_text(answer_path, '```json\n' + json.dumps(answer) + '\n```')
    assert not model.ingest(tmp_path, [source], 'test')
    assert c.read_jsonl(tmp_path / 'translations/model-test.jsonl')[0]['translator'] == 'model:test'
    answer['steps'][0]['source'] = 'different'
    c.atomic_text(answer_path, json.dumps(answer))
    assert model.ingest(tmp_path, [source], 'test')
    assert 'source mismatch' in capsys.readouterr().out
    c.atomic_text(answer_path, '{invalid')
    assert model.ingest(tmp_path, [source], 'test')
    assert 'invalid' in capsys.readouterr().out
    answer_path.unlink()
    assert model.ingest(tmp_path, [source], 'test')
    assert not model.ingest(tmp_path, [source], 'test', True)
    assert 'missing=1' in capsys.readouterr().out
    c.atomic_text(path, 'changed')
    with pytest.raises(SystemExit, match='refusing to overwrite'):
        model.emit(tmp_path, [source])


def test_ingest_restores_omitted_sources(tmp_path, capsys):
    source = strategy(['1 cancer.ti.', '2 tumour.ti.', '3 1 or 2'])
    model.emit(tmp_path, [source])
    answer = rules.translate(source)
    for step in answer['steps']:
        del step['source'], step['reported_hits']
    answer_path = tmp_path / 'model_answers/test/PMC1__0__0.json'
    c.atomic_text(answer_path, json.dumps(answer))
    assert not model.ingest(tmp_path, [source], 'test')
    ingested = c.read_jsonl(tmp_path / 'translations/model-test.jsonl')[0]
    assert [s['source'] for s in ingested['steps']] == ['1 cancer.ti.', '2 tumour.ti.', '3 1 or 2']
    answer['steps'] = answer['steps'][:2]
    c.atomic_text(answer_path, json.dumps(answer))
    assert model.ingest(tmp_path, [source], 'test')
    assert 'step numbers differ from the skeleton' in capsys.readouterr().out


def test_jsonl_unicode_and_sort(tmp_path):
    path = tmp_path / 'rows.jsonl'
    c.write_jsonl(path, [dict(pmcid='PMC2', value='a\u2028b'), dict(pmcid='PMC1')])
    assert [r['pmcid'] for r in c.read_jsonl(path)] == ['PMC1', 'PMC2']
    assert c.read_jsonl(path)[1]['value'] == 'a\u2028b'


def test_nested_combination_and_annotated_segments():
    q, f, _ = rules.ovid('(or/1‐3) or 4', {i: 'query' for i in range(1, 5)})
    assert q == '(((#S1 OR #S2) OR #S3) OR #S4)' and f == 'identity'
    assert rules.ovid('1 use ppez [MEDLINE]', {1: 'query'})[:2] == ('#S1', 'identity')
    assert rules.ovid('1 use oemezd [Embase]', {1: 'query'})[:2] == (None, 'not_medline')
    assert translated('cancer.dq.')['fidelity'] == 'not_medline'


def test_validator_missing_schema_fields():
    for key in ('source', 'query', 'reported_hits'):
        row = rules.translate(strategy(['1 cancer.ti.']))
        del row['steps'][0][key]
        with pytest.raises(ValueError, match='missing step fields'):
            c.validate_translation(row)


def test_all_null_failure_persisted(tmp_path, capsys):
    c.write_jsonl(tmp_path / 'strategies.jsonl', [strategy(['mystery'], 'unknown')])
    with pytest.raises(SystemExit):
        rules.main(['--tier', 'cc-by', '--work-dir', str(tmp_path)])
    assert c.read_jsonl(tmp_path / 'translations/rules.jsonl') == []
    failure = c.read_jsonl(tmp_path / 'translations/rules-failures.jsonl')[0]
    assert failure['translation']['steps'][0]['source'] == 'mystery'
    assert '1/1 strategies passed' in capsys.readouterr().out


def test_exclusive_emtree_ancestry_and_shared_terms():
    row = rules.translate(strategy(['1 exp shared/', '2 exp medline/', '3 exp emtree/',
                                    '4 1 or 2', '5 1 or 3', '6 4 use medall', '7 5 use emez']))
    assert row['steps'][0]['query'] is not None
    assert row['steps'][1]['query'] is not None
    assert row['steps'][2]['fidelity'] == 'not_medline'
    assert row['steps'][4]['fidelity'] == 'not_medline'
    assert row['final_step'] == 6
    c.validate_translation(row)


def test_cli_selection_paths_and_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('COCHRANE_BENCH_DATA_ROOT', str(tmp_path))
    for tier in ('cc-by', 'cc-by-nc'):
        c.write_jsonl(tmp_path / 'reports' / tier / 'medline_last_search_date.jsonl', [dict(pmcid='PMC1')])
        gold = tmp_path / 'data/processed' / tier / 'gold'
        c.write_jsonl(gold / 'task1_protocol.jsonl', [dict(pmcid='PMC1', search_strategies=[])])
        c.write_jsonl(gold / 'task2_search_screen.jsonl', [dict(pmcid='PMC1', included_pmids=[])])
    selection.main(['--tier', 'all', '--work-dir', str(tmp_path / 'work')])
    assert (tmp_path / 'work/cc-by/strategies.jsonl').exists()
    assert (tmp_path / 'work/cc-by-nc/reviews.jsonl').exists()
    assert '0 selected' in capsys.readouterr().out
    selection.main(['--tier', 'cc-by'])
    assert (tmp_path / 'data/interim/cc-by/pubmed_search_recall/reviews.jsonl').exists()


@pytest.mark.parametrize('change', ['pmcid', 'strategy_index', 'tier', 'source_whitespace'])
def test_ingest_identity_and_normalization(tmp_path, change):
    source = strategy(['1 cancer.ti.'])
    answer = rules.translate(source)
    if change == 'source_whitespace':
        answer['steps'][0]['source'] = '1   cancer.ti. '
    else:
        answer[change] = 9 if change == 'strategy_index' else 'wrong'
    c.atomic_text(tmp_path / 'model_answers/a/PMC1__0__0.json', json.dumps(answer))
    assert model.ingest(tmp_path, [source], 'a') == (change != 'source_whitespace')


def test_bare_count_without_field_syntax():
    parsed = c.parse_lines(['S1 TI cancer 123', 'S2 S1 OR S1 456'])
    assert [s['reported_hits'] for s in parsed] == [123, 456]
    assert parsed[1]['body'] == 'S1 OR S1'
    assert c.detect_dialect(['1 TI cancer']) == 'ebsco'


@pytest.mark.parametrize('line,bodies,hits', [
    ('1. Hip/ 2. Knee/ 3. or/1-2', ['Hip/', 'Knee/', 'or/1-2'], [None]*3),
    ('1 Hip/ 2 Knee/ 3 or/1-2', ['Hip/', 'Knee/', 'or/1-2'], [None]*3),
    ('1 exp Dizziness/ 5763 2 Vertigo/ 10478', ['exp Dizziness/', 'Vertigo/'], [5763, 10478]),
    ('1 Hip/ 3 Knee/', ['Hip/ 3 Knee/'], [None]),
])
def test_run_on(line, bodies, hits):
    segments = c.segment_strategy([line])
    steps = segments[0]['steps']
    assert [s['body'] for s in steps] == bodies
    assert [s['reported_hits'] for s in steps] == hits
    assert ''.join(s['source'] for s in steps) == line


def test_restarts_annotations_and_duplicates():
    lines = ['Searched July 2019', '1 Hip/ 2 Knee/', 'MEDLINE heading', '1 Arm/', '2 Leg/']
    segments = c.segment_strategy(lines)
    assert len(segments) == 2
    assert [a['line_index'] for s in segments for a in s['annotations']] == [0, 2]
    assert [[s['step'] for s in seg['steps']] for seg in segments] == [[1, 2], [1, 2]]
    c.assert_coverage(lines, segments)
    duplicates = c.segment_strategy(['1 Hip/', '2 Knee/', '1 Hip/', '2 Knee/'])
    assert len(duplicates) == 1
    assert any('Dropped duplicate segment' in n for n in duplicates[0]['notes'])
    assert len(duplicates[0]['annotations']) == 2


def test_unnumbered_queries_and_wrapping():
    assert len(c.segment_strategy(['cancer[ti]', 'trial[ti]'])) == 2
    segments = c.segment_strategy(['(cancer[ti] OR', 'trial[ti])'])
    assert len(segments) == 1
    assert segments[0]['steps'][0]['source'] == '(cancer[ti] OR trial[ti])'
    assert segments[0]['notes'] == ['Joined wrapped query lines into one step']


@pytest.mark.parametrize('right,expected', [('broader', 'narrower'), ('narrower', 'broader'), ('untranslatable', 'broader')])
def test_not_direction(right, expected):
    q = None if right == 'untranslatable' else 'B'
    assert rules.join('not', rules.result('A'), rules.result(q, right))[1] == expected


@pytest.mark.parametrize('query,count', [('(cancer[ti]))', 1), ('cancer[ti])))', 3)])
def test_surplus_trailing_parentheses(query, count):
    q, fidelity, notes = rules.pubmed(query, {})
    assert c.balanced(q) and fidelity == 'approximate'
    assert notes == [f"Removed {count} surplus trailing ')'"]


@pytest.mark.parametrize('query', ['cancer[ti]) OR trial[ti]', '((cancer[ti]', '"cancer[ti])', '(cancer[ti]) ]'])
def test_other_imbalances(query):
    with pytest.raises(ValueError, match='unbalanced'):
        rules.pubmed(query, {})


@pytest.mark.parametrize('field,value', [('step', 2), ('source', 'other'), ('reported_hits', 3), ('segment', 1)])
def test_ingest_skeleton_mismatch(tmp_path, field, value):
    source = strategy(['1 cancer.ti. 20'])
    row = rules.translate(source)
    (row if field == 'segment' else row['steps'][0])[field] = value
    c.atomic_text(tmp_path / 'model_answers/a/PMC1__0__0.json', json.dumps(row))
    assert model.ingest(tmp_path, [source], 'a')
    assert c.read_jsonl(tmp_path / 'translations/model-a.jsonl') == []


def test_segmentation_failure_persisted(tmp_path, monkeypatch, capsys):
    source = strategy(['1 Hip/ 2 Knee/'])
    c.write_jsonl(tmp_path / 'strategies.jsonl', [source])
    monkeypatch.setattr(c, 'split_numbered', lambda line: ['1 Hip/'])
    with pytest.raises(AssertionError, match='concatenation'):
        c.segment_strategy(source['lines'])
    with pytest.raises(SystemExit):
        rules.main(['--tier', 'cc-by', '--work-dir', str(tmp_path)])
    assert '0/1 strategies passed' in capsys.readouterr().out
    assert 'Segmentation failed' in c.read_jsonl(tmp_path / 'translations/rules-failures.jsonl')[0]['error']
    with pytest.raises(SystemExit):
        model.emit(tmp_path, [source])
    assert c.read_jsonl(tmp_path / 'translations/model-prompt-problems.jsonl')
    assert model.ingest(tmp_path, [source], 'a')
    assert c.read_jsonl(tmp_path / 'translations/model-a-problems.jsonl')


def test_missing_dates_file(tmp_path, monkeypatch):
    monkeypatch.setenv('COCHRANE_BENCH_DATA_ROOT', str(tmp_path))
    with pytest.raises(SystemExit, match='medline_last_search_date.jsonl'):
        selection.main(['--tier', 'cc-by', '--work-dir', str(tmp_path / 'work')])
    assert not (tmp_path / 'work').exists()


def test_segment_prompt_skeleton_and_sort(tmp_path):
    source = strategy(['annotation', '1 Hip/ 2 Knee/', '1 Arm/'])
    model.emit(tmp_path, [source])
    for segment in c.segment_strategy(source['lines']):
        path = tmp_path / f"model_prompts/PMC1__0__{segment['segment']}.txt"
        text = path.read_text(encoding='utf-8')
        skeleton = json.loads(text.split('Fixed JSON skeleton:\n')[1].split('\n\nParsed step bodies')[0])
        assert [(s['step'], s['source'], s['reported_hits']) for s in skeleton['steps']] == [
            (s['step'], s['source'], s['reported_hits']) for s in segment['steps']]
        assert all(s['query'] is None and s['fidelity'] == '' for s in skeleton['steps'])
    path = tmp_path / 'sorted.jsonl'
    c.write_jsonl(path, [dict(pmcid='PMC1', strategy_index=0, segment=i) for i in [2, 0, 1]])
    assert [r['segment'] for r in c.read_jsonl(path)] == [0, 1, 2]

# Execution fixtures never contact PubMed.
import copy
from types import SimpleNamespace
import requests
import run_pubmed as runner
import report as reporting


class FakeResponse:
    def __init__(self, payload=None, status=200):
        self.payload = payload
        self.status_code = status

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def response(count=0, ids=None, **extra):
    return FakeResponse(dict(esearchresult=dict(count=str(count), webenv='environment', querykey='11',
                                               idlist=ids or [], **extra)))


class FakeSession:
    def __init__(self, responses=None, handler=None):
        self.responses = list(responses or [])
        self.handler = handler
        self.calls = []

    def post(self, url, data, timeout):
        assert url == runner.ESEARCH_URL and timeout == (10, 120)
        self.calls.append(dict(data))
        result = self.handler(data, len(self.calls)) if self.handler else self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def execution_inputs(tmp_path, lines=None, pmids=None):
    source = strategy(lines or ['1 cancer.ti.', '2 1'])
    row = rules.translate(source)
    review = dict(pmcid='PMC1', tier='cc-by', status='selected', reason=None,
                  included_pmids=pmids or ['1', '2'], pmid_to_study_id={'1': ['study']}, included_without_pmid=1)
    c.write_jsonl(tmp_path / 'strategies.jsonl', [source])
    c.write_jsonl(tmp_path / 'reviews.jsonl', [review])
    c.write_jsonl(tmp_path / 'translations/rules.jsonl', [row])
    return source, row, review


def settings():
    return SimpleNamespace(pubmed_email='test@example.invalid', pubmed_api_key='SECRET-API-TOKEN')


@pytest.mark.parametrize('bad', [FakeResponse(ValueError('SECRET-API-TOKEN')), FakeResponse({}, 400),
    FakeResponse({}, 503), FakeResponse({'esearchresult': {}}),
    FakeResponse({'esearchresult': {'ERROR': 'rate limit'}}),
    requests.ConnectionError('SECRET-API-TOKEN'), requests.Timeout('SECRET-API-TOKEN')])
def test_post_retry(bad):
    session = FakeSession([bad, response()])
    waits = []
    assert runner.post_with_retry(session, runner.ESEARCH_URL, {}, sleep=waits.append, jitter=lambda: 0)['count'] == '0'
    assert len(session.calls) == 2 and waits == [1]


def test_retry_allowlist_and_permanent_status():
    session = FakeSession([response()])
    with pytest.raises(runner.SearchFailure, match='URLNotAllowed'):
        runner.post_with_retry(session, 'https://example.invalid', {})
    assert not session.calls
    session = FakeSession([FakeResponse({}, 403)])
    with pytest.raises(runner.SearchFailure, match='HTTP 403'):
        runner.post_with_retry(session, runner.ESEARCH_URL, {}, sleep=lambda _: None)
    assert len(session.calls) == 1


def test_execution_substitution_date_diagnostics_and_membership(tmp_path):
    source, row, review = execution_inputs(tmp_path)
    session = FakeSession([response(1, ['1'], warninglist={'phrasesnotfound': ['cancer']}, errorlist={'fieldsnotfound': ['x']}),
                           response(10), response(5), response(1, ['2']), response(1, ['2'])])
    result = runner.execute_unit(row, source, review['included_pmids'], session, settings(), 0, lambda _: None)
    assert session.calls[0]['term'].endswith('AND ("1800/01/01"[edat] : "2020/02/29"[edat])')
    assert session.calls[2]['term'].startswith('(#11) AND')
    assert all('WebEnv' not in session.calls[i] for i in (0, 1, 3, 4))
    assert session.calls[2]['WebEnv'] == 'environment'
    assert result['membership'] == {'1': ['1'], '2': ['1']}
    assert result['retrieved'] == ['1'] and result['missed'] == ['2']
    assert result['steps'][0]['warnings'] == {'phrasesnotfound': ['cancer']}
    assert result['steps'][0]['errors'] == {'fieldsnotfound': ['x']}


@pytest.mark.parametrize('misses', [False, True])
def test_uid_chunks_and_no_unnecessary_membership(tmp_path, misses):
    source, row, review = execution_inputs(tmp_path, ['1 cancer.ti.'], [str(i) for i in range(1, 402)])
    def handler(params, number):
        ids = re.findall(r'(\d+)\[uid\]', params['term'])
        assert len(ids) <= 200
        if ids:
            assert params['retmax'] == len(ids)
        found = [] if misses and 'cancer' in params['term'] else ids
        return response(len(found), found)
    session = FakeSession(handler=handler)
    result = runner.execute_unit(row, source, review['included_pmids'], session, settings(), 0, lambda _: None)
    assert len(session.calls) == (10 if misses else 4)
    assert len(result['missed_in_pubmed']) == (401 if misses else 0)
    assert result['membership'] == {'1': [] if misses else sorted(review['included_pmids'])}


def test_failure_resume_hash_compaction_and_secret(tmp_path, capsys):
    source, row, review = execution_inputs(tmp_path, ['1 cancer.ti.'])
    bad = FakeSession([requests.ConnectionError('SECRET-API-TOKEN https://private.invalid')] * 5)
    options = dict(settings=settings(), api_delay=0, sleep=lambda _: None)
    assert runner.run('cc-by', tmp_path, 'rules', session=bad, **options)['failed'] == 1
    path = tmp_path / 'runs/rules.jsonl'
    failed = c.read_jsonl(path)[0]
    assert failed['status'] == 'failed' and 'retrieved' not in failed and 'final_count' not in failed
    assert runner.run('cc-by', tmp_path, 'rules', session=FakeSession(), retry_failed=False, **options)['skipped'] == 1
    good = lambda: FakeSession([response(2, ['1', '2']), response(2)])
    assert runner.run('cc-by', tmp_path, 'rules', session=good(), **options)['ok'] == 1
    assert runner.run('cc-by', tmp_path, 'rules', session=FakeSession(), **options)['skipped'] == 1
    row['steps'][0]['query'] = 'changed[ti]'
    c.write_jsonl(tmp_path / 'translations/rules.jsonl', [row])
    assert runner.run('cc-by', tmp_path, 'rules', session=good(), **options)['ok'] == 1
    rows = c.read_jsonl(path)
    assert len(rows) == 3 and len(runner.compact(rows)) == 2
    assert all(r['status'] == 'ok' for r in runner.compact(rows).values())
    assert 'SECRET-API-TOKEN' not in capsys.readouterr().out
    assert all('SECRET-API-TOKEN' not in p.read_text(encoding='utf-8') for p in tmp_path.rglob('*') if p.is_file())


def test_history_error_is_only_a_count_failure(tmp_path):
    source, row, review = execution_inputs(tmp_path)
    error = FakeResponse({'esearchresult': {'ERROR': 'Unable to obtain query from WebEnv history'}})
    session = FakeSession([response(2, ['1', '2'])] + [error] * 5)
    result = runner.execute_unit(row, source, review['included_pmids'], session, settings(), 0, lambda _: None)
    assert result['retrieved'] == ['1', '2'] and result['webenv_restarts'] == 0
    assert [s['count_error'] for s in result['steps']] == ['EsearchError', 'upstream_count_unavailable']
    assert result['final_count'] is None


def tree_translation(queries):
    return dict(steps=[dict(step=i, source=f'line {i}', query=q, fidelity='exact', reported_hits=None)
                       for i, q in enumerate(queries, 1)], final_step=len(queries))


@pytest.mark.parametrize('queries,members,expected', [
    (['a', 'b', '#S1 AND #S2'], {'1': ['p']}, [(2, 'missing')]),
    (['a', 'b', '#S1 OR #S2'], {}, [(3, 'missing')]),
    (['a', 'b', 'c', '(#S1 AND #S2) OR #S3'], {'1': ['p']}, [(4, 'missing')]),
    (['a', 'b', '#S1 NOT #S2'], {'1': ['p'], '2': ['p']}, [(2, 'excluded_by_not')]),
    (['a', 'b', '#S1 NOT #S2'], {'2': ['p']}, [(1, 'missing')]),
    (['a', '#S1 AND cancer[ti]'], {'1': ['p']}, [(2, 'missing')]),
    (['a', 'b', '#S1 AND #S2'], {}, [(1, 'missing'), (2, 'missing')]),
    (['a', 'b', '#S1 AND #S2', 'c', '#S3 AND #S4'], {'1': ['p']}, [(2, 'missing'), (4, 'missing')]),
])
def test_blocking_trees(queries, members, expected):
    result = reporting.blocking_steps(tree_translation(queries), {'membership': members}, 'p')
    assert [(b['step'], b['how']) for b in result] == expected


@pytest.mark.parametrize('a,b,reported,reasons', [(100, 110, None, []), (10, 15, None, []),
    (100, 111, None, ['translator_count_difference']), (0, 1, None, ['zero_vs_nonzero']),
    (0, 0, None, []), (50, 50, 100, []), (200, 200, 100, []),
    (49, 49, 100, ['rules:reported_hits_ratio', 'model-a:reported_hits_ratio'])])
def test_line_thresholds(a, b, reported, reasons):
    uid = ('PMC1', 0, 0)
    t = tree_translation(['a'])
    t['steps'][0]['reported_hits'] = reported
    translations = {n: {uid: t} for n in ('rules', 'model-a')}
    runs = {n: {uid: dict(status='ok', steps=[dict(step=1, count=count)])} for n, count in [('rules', a), ('model-a', b)]}
    flags = reporting.line_checks(translations, runs, ['rules', 'model-a'])
    assert (flags[0]['reasons'] if flags else []) == reasons


def write_run(work, name, translation, included, retrieved, exists=None, within=None):
    missed = sorted(set(included) - set(retrieved))
    source = next(s for s in c.read_jsonl(work / 'strategies.jsonl')
                  if (s['pmcid'], s['strategy_index']) == (translation['pmcid'], translation['strategy_index']))
    row = dict(runner.identity(translation, name, source, included), status='ok', included=len(included), retrieved=retrieved,
               missed=missed, missed_in_pubmed=missed if exists is None else exists,
               missed_within_cutoff=missed if within is None else within, membership={},
               final_count=len(retrieved), final_step=translation['final_step'],
               steps=[dict(step=s['step'], count=len(retrieved), warnings={}, errors={}) for s in translation['steps']])
    c.write_jsonl(work / 'runs' / f'{name}.jsonl', [row])
    return row


def report_gold(tmp_path, monkeypatch, reviews):
    monkeypatch.setenv('COCHRANE_BENCH_DATA_ROOT', str(tmp_path / 'data-root'))
    paths = reporting.tier_paths('cc-by')
    c.write_jsonl(paths['gold'] / 'task2_search_screen.jsonl', reviews)
    c.write_jsonl(paths['gold'] / 'task1_protocol.jsonl', [])
    c.write_jsonl(paths['reports'] / 'medline_last_search_date.jsonl', [])


def test_report_categories_studies_provenance_and_current_hash(tmp_path, monkeypatch):
    source, translation, review = execution_inputs(tmp_path, ['1 cancer.ti.'], ['1', '2', '3', '4', '5'])
    review['pmid_to_study_id'] = {'1': ['A'], '2': ['A'], '3': ['B']}
    c.write_jsonl(tmp_path / 'reviews.jsonl', [review])
    review['pmid_provenance'] = {'3': 'package_title'}
    report_gold(tmp_path, monkeypatch, [review])
    model_row = copy.deepcopy(translation)
    model_row['translator'] = 'model:a'
    c.write_jsonl(tmp_path / 'translations/model-a.jsonl', [model_row])
    write_run(tmp_path, 'rules', translation, review['included_pmids'], ['1'], exists=['3', '4', '5'], within=['4', '5'])
    write_run(tmp_path, 'model-a', model_row, review['included_pmids'], ['1', '4'])
    rows, summary = reporting.report('cc-by', tmp_path, ['rules', 'model-a'], tmp_path / 'out')
    result = rows[0]['translators']['rules']
    assert result['n_studies'] == 4 and result['studies_found'] == 1
    assert result['pmid_recall'] == .2 and result['study_recall'] == .25
    assert [m['category'] for m in result['missed']] == ['not_in_pubmed', 'entered_after_cutoff',
                                                                  'retrieved_by_other_translator', 'not_retrieved_by_strategy']
    assert all(m['blocking_steps'] for m in result['missed'])
    assert summary['translators']['rules']['missed_by_category_provenance']['entered_after_cutoff'] == {'machine-resolved': 1}
    assert summary['reference']['translators']['rules']['run_rows'] == 1
    assert summary['reference']['gold'][0]['sha256']
    translation['steps'][0]['fidelity'] = 'broader'
    c.write_jsonl(tmp_path / 'translations/rules.jsonl', [translation])
    rows, _ = reporting.report('cc-by', tmp_path, ['rules'], tmp_path / 'out')
    assert rows[0]['status'] == 'incomplete' and rows[0]['translators']['rules']['pmid_recall'] is None
    write_run(tmp_path, 'rules', translation, review['included_pmids'], ['1'])
    rows, _ = reporting.report('cc-by', tmp_path, ['rules'], tmp_path / 'out')
    assert {m['category'] for m in rows[0]['translators']['rules']['missed']} == {'not_retrieved_by_strategy'}


def test_report_complete_incomplete_excluded_combination_unknown(tmp_path, monkeypatch):
    source, translation, review = execution_inputs(tmp_path, ['1 cancer.ti.'])
    excluded = dict(review, pmcid='PMC0', status='excluded', reason='no_cutoff_date')
    unknown = dict(review, pmcid='PMC8733777')
    other = dict(source, pmcid=unknown['pmcid'], lines=['cancer.ti.', 'trial.ti.', 'exclude.ti.'])
    translations = [translation] + [rules.translate(other, s) for s in c.segment_strategy(other['lines'])]
    c.write_jsonl(tmp_path / 'strategies.jsonl', [source, other])
    c.write_jsonl(tmp_path / 'reviews.jsonl', [review, excluded, unknown])
    c.write_jsonl(tmp_path / 'translations/rules.jsonl', translations)
    records = [write_run(tmp_path, 'rules', t, review['included_pmids'], ['1', '2']) for t in translations]
    c.write_jsonl(tmp_path / 'runs/rules.jsonl', records)
    report_gold(tmp_path, monkeypatch, [review, excluded, unknown])
    rows, summary = reporting.report('cc-by', tmp_path, ['rules'], tmp_path / 'out')
    assert [r['status'] for r in rows] == ['excluded', 'complete', 'combination_unknown']
    assert rows[2]['translators']['rules']['pmid_recall'] is None
    assert len(rows[2]['translators']['rules']['units']) == 3
    assert all(u['pmid_recall'] is None for u in rows[2]['translators']['rules']['units'])
    assert summary['combination_unknown'] == ['PMC8733777']
    assert summary['translators']['rules']['n_reviews_complete'] == 1
    assert summary['translators']['rules']['n_reviews_excluded'] == 2
    records.append(dict(runner.identity(translation, 'rules', source, review['included_pmids']), status='failed', error_class='Timeout'))
    c.write_jsonl(tmp_path / 'runs/rules.jsonl', records)
    rows, summary = reporting.report('cc-by', tmp_path, ['rules'], tmp_path / 'out')
    assert rows[1]['translators']['rules']['missing_units'][0]['reason'] == 'failed'
    assert summary['translators']['rules']['pmid_micro_recall'] is None


def test_report_missing_invalid_and_multi_unit_blocks(tmp_path, monkeypatch):
    source, translation, review = execution_inputs(tmp_path, ['1 cancer.ti.'])
    second = dict(source, strategy_index=1)
    second_row = rules.translate(second)
    c.write_jsonl(tmp_path / 'strategies.jsonl', [source, second])
    report_gold(tmp_path, monkeypatch, [review])
    write_run(tmp_path, 'rules', translation, review['included_pmids'], ['1'])
    c.write_jsonl(tmp_path / 'translations/rules-failures.jsonl', [dict(pmcid='PMC1', strategy_index=1, segment=0)])
    rows, _ = reporting.report('cc-by', tmp_path, ['rules'], tmp_path / 'out')
    assert rows[0]['translators']['rules']['missing_units'][0]['reason'] == 'untranslatable'
    c.write_jsonl(tmp_path / 'translations/rules.jsonl', [translation, second_row])
    first_run = c.read_jsonl(tmp_path / 'runs/rules.jsonl')[0]
    second_run = write_run(tmp_path, 'rules', second_row, review['included_pmids'], ['1'])
    second_run['steps'][0]['warnings'] = {'outputmessages': ['unknown phrase']}
    c.write_jsonl(tmp_path / 'runs/rules.jsonl', [first_run, second_run])
    rows, _ = reporting.report('cc-by', tmp_path, ['rules'], tmp_path / 'out')
    miss = rows[0]['translators']['rules']['missed'][0]
    assert miss['category'] == 'not_retrieved_by_strategy'
    assert miss['uncertain_steps'] == []
    assert [b['strategy_index'] for b in miss['blocking_steps']] == [0, 1]
    assert c.read_jsonl(tmp_path / 'line_checks.jsonl')[0]['reasons'] == ['rules:pubmed_diagnostics']


def test_limit_default_delay_and_response_redaction(tmp_path, capsys, monkeypatch):
    _, _, _ = execution_inputs(tmp_path, ['1 cancer.ti.'])
    no_calls = FakeSession()
    assert runner.run('cc-by', tmp_path, 'rules', session=no_calls, settings=settings(), limit=0)['ok'] == 0
    assert not no_calls.calls and '0 pending units' in capsys.readouterr().out
    waits = []
    session = FakeSession([response(2, ['1', '2'], warninglist={'outputmessages': ['SECRET-API-TOKEN']}),
                           response(2, querytranslation='SECRET-API-TOKEN')])
    import request_limiter as admission
    limiter = admission.RequestLimiter()
    monkeypatch.setattr(admission, 'GLOBAL_LIMITER', limiter)
    runner.run('cc-by', tmp_path, 'rules', session=session, settings=settings(), sleep=waits.append)
    assert waits == []
    assert limiter.min_interval == 0.12
    assert 'SECRET-API-TOKEN' not in (tmp_path / 'runs/rules.jsonl').read_text(encoding='utf-8')
    assert 'SECRET-API-TOKEN' not in capsys.readouterr().out


def test_low_reported_hits_ratio_makes_translation_uncertain(tmp_path, monkeypatch):
    _, translation, review = execution_inputs(tmp_path, ['1 cancer.ti. 100'])
    report_gold(tmp_path, monkeypatch, [review])
    write_run(tmp_path, 'rules', translation, review['included_pmids'], ['1'])
    rows, summary = reporting.report('cc-by', tmp_path, ['rules'], tmp_path / 'out')
    assert rows[0]['translators']['rules']['missed'][0]['category'] == 'translation_uncertain'
    assert summary['translators']['rules']['line_checks_by_reason'] == {'rules:reported_hits_ratio': 1}
    assert summary['translators']['rules']['missed_by_category_provenance'] == {'translation_uncertain': {'embedded': 1}}


def test_other_translator_must_be_complete(tmp_path, monkeypatch):
    source, translation, review = execution_inputs(tmp_path, ['1 cancer.ti.'])
    second_source = dict(source, strategy_index=1)
    second = rules.translate(second_source)
    c.write_jsonl(tmp_path / 'strategies.jsonl', [source, second_source])
    c.write_jsonl(tmp_path / 'translations/rules.jsonl', [translation, second])
    c.write_jsonl(tmp_path / 'translations/model-a.jsonl', [dict(translation, translator='model:a')])
    report_gold(tmp_path, monkeypatch, [review])
    first_run = write_run(tmp_path, 'rules', translation, review['included_pmids'], ['1'])
    second_run = write_run(tmp_path, 'rules', second, review['included_pmids'], ['1'])
    c.write_jsonl(tmp_path / 'runs/rules.jsonl', [first_run, second_run])
    write_run(tmp_path, 'model-a', translation, review['included_pmids'], ['1', '2'])
    rows, summary = reporting.report('cc-by', tmp_path, ['rules', 'model-a'], tmp_path / 'out')
    assert rows[0]['translators']['rules']['missed'][0]['category'] == 'not_retrieved_by_strategy'
    assert summary['translators']['rules']['n_reviews_complete'] == 1
    assert summary['translators']['model-a']['n_reviews_incomplete'] == 1


def test_new_clis(tmp_path, monkeypatch):
    _, translation, review = execution_inputs(tmp_path, ['1 cancer.ti.'])
    monkeypatch.setattr(runner, 'Settings', settings)
    monkeypatch.setattr(runner.requests, 'Session', lambda: SimpleNamespace(close=lambda: None))
    runner.main(['--tier', 'cc-by', '--work-dir', str(tmp_path), '--translator', 'rules', '--limit', '0'])
    report_gold(tmp_path, monkeypatch, [review])
    write_run(tmp_path, 'rules', translation, review['included_pmids'], ['1', '2'])
    reporting.main(['--tier', 'cc-by', '--work-dir', str(tmp_path), '--translators', 'rules',
                    '--reports-dir', str(tmp_path / 'out')])
    assert (tmp_path / 'out/pubmed_search_recall_summary.json').exists()
    with pytest.raises(ValueError, match='one or two'):
        reporting.report('cc-by', tmp_path, ['rules', 'rules'])


@pytest.mark.parametrize('lines,unknown', [
    (['cancer.ti.'], False),
    (['cancer.ti.', 'trial.ti.', 'exclude.ti.'], True),
])
def test_unnumbered_combination_requires_multiple_segments(tmp_path, monkeypatch, lines, unknown):
    source, _, review = execution_inputs(tmp_path, lines)
    translations = [rules.translate(source, segment) for segment in c.segment_strategy(lines)]
    c.write_jsonl(tmp_path / 'translations/rules.jsonl', translations)
    runs = [write_run(tmp_path, 'rules', row, review['included_pmids'], ['1', '2'])
            for row in translations]
    c.write_jsonl(tmp_path / 'runs/rules.jsonl', runs)
    report_gold(tmp_path, monkeypatch, [review])
    rows, summary = reporting.report('cc-by', tmp_path, ['rules'], tmp_path / 'out')
    assert rows[0]['status'] == ('combination_unknown' if unknown else 'complete')
    assert summary['combination_unknown'] == ([review['pmcid']] if unknown else [])
    assert rows[0]['translators']['rules']['pmid_recall'] == (None if unknown else 1)


def test_classify_date_removal_broader(tmp_path):
    _, translation, review = execution_inputs(
        tmp_path, ['1 (201* or 202*).yr.', '2 cancer.ti. and 1'])
    c.validate_translation(translation)
    run = write_run(tmp_path, 'rules', translation, review['included_pmids'], ['1'])
    run['steps'] = [step for step in run['steps'] if step['step'] != 1]
    uid = runner.unit_id(translation)
    category, blocks, uncertain = reporting.classify('2', {uid: run}, {uid: translation}, set(), {})
    assert category == 'not_retrieved_by_strategy'
    assert uncertain == []
    assert blocks[0]['fidelity'] == 'broader'
    assert all(block['fidelity'] != 'date_limit' for block in blocks)

import pubmed_query as pq


@pytest.mark.parametrize('query,rendered', [
    ('a OR b AND c NOT d', '(((a OR b) AND c) NOT d)'),
    ('a not b not c', '(a NOT b NOT c)'),
    ('a or (b AND (#S1 NOT #S2))', '(a OR (b AND (#S1 NOT #S2)))'),
    ('asthma[tiab] and copd[tiab]', 'asthma[tiab] and copd[tiab]'),
    ('"AND ( heart failure"[MeSH Terms:noexp] OR body  mass index[tiab]',
     '("AND ( heart failure"[MeSH Terms:noexp] OR body  mass index[tiab])'),
    ('"X/therapy"[mh:noexp] AND "heart failure"[tiab:~2]',
     '("X/therapy"[mh:noexp] AND "heart failure"[tiab:~2])'),
    ('word[tag ( AND OR )] OR "not OR )"[tiab]', '(word[tag ( AND OR )] OR "not OR )"[tiab])'),
    ('a And b Or c Not d', 'a And b Or c Not d'),
])
def test_pubmed_query_parser(query, rendered):
    tree = pq.parse(query)
    assert pq.render(tree) == rendered
    assert pq.parse(rendered) == tree


@pytest.mark.parametrize('query', ['', '(a', 'a)', 'a AND', 'NOT a', 'a OR OR b',
                                  '"unclosed', 'a[unclosed', '(a)(b)'])
def test_pubmed_query_invalid(query):
    with pytest.raises(ValueError):
        pq.parse(query)


def test_pubmed_query_refs_and_wildcards():
    tree = pq.parse('(#S1 OR #S12) NOT ("#S3 AND *"[tiab] OR word*)')
    assert pq.refs(tree) == {1, 12}
    assert pq.wildcards(tree) == 2
    assert pq.parse('#S7') == ('ref', 7)


def execute_queries(tmp_path, queries, session, included=('1', '2', '3')):
    source, row, _ = execution_inputs(tmp_path, [f'{i} term{i}.ti.' for i in range(1, len(queries) + 1)])
    for step, query in zip(row['steps'], queries):
        step['query'] = query
    return runner.execute_unit(row, source, included, session, settings(), 0, lambda _: None)


def test_local_reference_boolean_membership(tmp_path):
    session = FakeSession([response(2, ['1', '2']), response(2, ['2', '3'])] + [response(10)] * 6)
    result = execute_queries(tmp_path, ['a', 'b', '#S1 AND #S2', '#S1 OR #S2',
                                       '#S1 NOT #S2', '#S4'], session)
    assert result['membership'] == {'1': ['1', '2'], '2': ['2', '3'], '3': ['2'],
                                    '4': ['1', '2', '3'], '5': ['1'], '6': ['1', '2', '3']}
    assert len([p for p in session.calls if p['retmax']]) == 2
    assert all('#S' not in p['term'] for p in session.calls)


WILDCARD_ERROR = FakeResponse({'esearchresult': {'ERROR':
    'Search Backend failed: Status: 500. Cannot search because the number of wildcards (*) exceeds 256.'}})


@pytest.mark.parametrize('over_budget', [False, True])
def test_wildcard_split_and_diagnostics(tmp_path, over_budget):
    query = (' '.join(['a*'] * 101) + ' OR ' + ' '.join(['b*'] * 100)) if over_budget else 'a* OR b*'
    diagnostics = dict(warninglist={'quotedphrasesnotfound': ['phrase']}, errorlist={'fieldsnotfound': ['field']})
    session = FakeSession(([] if over_budget else [WILDCARD_ERROR]) +
                          [response(1, ['1'], **diagnostics), response(1, ['2'], **diagnostics), WILDCARD_ERROR])
    result = execute_queries(tmp_path, [query], session, ('1', '2'))
    assert result['retrieved'] == ['1', '2']
    assert result['steps'][0]['warnings'] == diagnostics['warninglist']
    assert result['steps'][0]['errors'] == diagnostics['errorlist']
    assert result['steps'][0]['count_error'] == 'WildcardLimit'
    assert len(session.calls) == (3 if over_budget else 4)


def test_wildcard_leaf_failure_not_retried(tmp_path):
    session = FakeSession([WILDCARD_ERROR])
    with pytest.raises(runner.SearchFailure, match='WildcardLimit'):
        execute_queries(tmp_path, ['a*'], session)
    assert len(session.calls) == 1


def test_operator_limit_not_retried():
    session = FakeSession([FakeResponse({'esearchresult': {'ERROR':
        'Search Backend failed: Status: 500. Cannot search because the number of Boolean operators exceeds 2048.'}})])
    waits = []
    with pytest.raises(runner.SearchFailure, match='OperatorLimit'):
        runner.post_with_retry(session, runner.ESEARCH_URL, {}, sleep=waits.append)
    assert len(session.calls) == 1
    assert waits == []


def test_wildcard_leaf_failure_persisted(tmp_path):
    execution_inputs(tmp_path, ['1 cancer.ti.'])
    assert runner.run('cc-by', tmp_path, 'rules', session=FakeSession([WILDCARD_ERROR]),
                      settings=settings(), api_delay=0, sleep=lambda _: None)['failed'] == 1
    assert c.read_jsonl(tmp_path / 'runs/rules.jsonl')[0]['error_class'] == 'WildcardLimit'


def test_history_eviction_and_independent_counts(tmp_path):
    session = FakeSession([response(3, ['1', '2', '3']), response(3, ['1', '2', '3']), response(100),
                           response(0, warninglist={'outputmessages': ['Wrong subquery #12', 'No items found.']}),
                           response(42)])
    result = execute_queries(tmp_path, ['a', '#S1', '#S2 NOT #S1', 'b', '#S4 OR #S3'], session)
    assert result['retrieved'] == ['1', '2', '3']
    assert [s.get('count_error') for s in result['steps']] == [None, 'history_evicted',
        'upstream_count_unavailable', None, 'upstream_count_unavailable']
    assert len(session.calls) == 5


@pytest.mark.parametrize('ids,count', [(['999'], 1), (['1'], 2)])
def test_uid_validation(tmp_path, ids, count):
    with pytest.raises(runner.SearchFailure, match='InvalidUIDPayload'):
        execute_queries(tmp_path, ['a'], FakeSession([response(count, ids)]))


@pytest.mark.parametrize('tag', ['mh', 'MH:noexp', 'majr', 'sh', 'MeSH Terms:noexp', 'MeSH Subheading'])
@pytest.mark.parametrize('translator', ['rules', 'model:test'])
def test_execution_qualifier_normalisation(tmp_path, tag, translator):
    source, row, _ = execution_inputs(tmp_path, ['1 Insulin/ad'])
    row['translator'] = translator
    row['steps'][0]['query'] = f'"Insulin/administration & dosage"[{tag}]'
    session = FakeSession([response(1, ['1']), response(10)])
    result = runner.execute_unit(row, source, ['1'], session, settings(), 0, lambda _: None)
    assert all('administration and dosage' in p['term'] for p in session.calls)
    assert result['steps'][0]['qualifier_ampersand_normalised'] is True
    assert ' & ' in row['steps'][0]['query']


def test_qualifier_spelling_and_non_mesh_preservation():
    for code, name in rules.QUALIFIERS.items():
        assert ' & ' not in name
        assert f'/{name}"' in rules.heading(f'Insulin/{code}')[0]
    assert 'Spell qualifier names with "and", never "&"' in model.GUIDANCE
    query = '"a & b"[tiab] OR a & b[sh] OR "a & b" [mh]'
    assert runner.normalise_qualifier_ampersands(query) == query


def test_old_method_ignored_by_resume_and_report(tmp_path, monkeypatch):
    _, row, review = execution_inputs(tmp_path, ['1 cancer.ti.'])
    report_gold(tmp_path, monkeypatch, [review])
    write_run(tmp_path, 'rules', row, review['included_pmids'], ['1', '2'])
    path = tmp_path / 'runs/rules.jsonl'
    old = c.read_jsonl(path)[0]
    del old['method']
    c.write_jsonl(path, [old])
    assert runner.compact([old]) == {}
    output, _ = reporting.report('cc-by', tmp_path, ['rules'])
    assert output[0]['translators']['rules']['missing_units'][0]['reason'] == 'missing_run'
    session = FakeSession([response(2, ['1', '2']), WILDCARD_ERROR])
    assert runner.run('cc-by', tmp_path, 'rules', session=session, settings=settings(),
                      api_delay=0, sleep=lambda _: None)['ok'] == 1
    output, summary = reporting.report('cc-by', tmp_path, ['rules'])
    assert output[0]['translators']['rules']['complete']
    assert summary['translators']['rules']['count_errors_by_class'] == {'WildcardLimit': 1}
    assert c.read_jsonl(tmp_path / 'line_checks.jsonl') == []
    assert len(c.read_jsonl(path)) == 2


def test_reference_free_compound_chunks(tmp_path):
    included = [str(i) for i in range(1, 402)]
    def handler(params, number):
        if not params['retmax']:
            return response(999)
        ids = re.findall(r'(\d+)\[uid\]', params['term'])
        assert params['term'].startswith('(((a* OR b*) AND c)) AND ')
        assert params['term'].endswith('AND ("1800/01/01"[edat] : "2020/02/29"[edat])')
        assert params['retmax'] == len(ids) <= 200
        assert 'WebEnv' not in params and 'usehistory' not in params
        return response(len(ids), ids)
    session = FakeSession(handler=handler)
    result = execute_queries(tmp_path, ['a* OR b* AND c'], session, included)
    assert result['retrieved'] == sorted(included)
    assert len(session.calls) == 4


def test_long_history_eviction_does_not_affect_retrieval(tmp_path):
    def handler(params, number):
        if params['retmax']:
            return response(3, ['1', '2', '3'])
        count_calls = number - 1
        if count_calls == 101:
            return response(0, warninglist={'outputmessages': ['Wrong subquery #11']})
        return response(3)
    session = FakeSession(handler=handler)
    result = execute_queries(tmp_path, ['a'] + ['#S1'] * 100 + ['#S101'] * 23, session)
    assert result['retrieved'] == ['1', '2', '3']
    assert len(result['membership']) == 124
    assert result['steps'][100]['count_error'] == 'history_evicted'
    assert all(s['count_error'] == 'upstream_count_unavailable' for s in result['steps'][101:])
    assert len(session.calls) == 102
    assert 'WebEnv' not in session.calls[1]
    assert all(p.get('WebEnv') == 'environment' for p in session.calls[2:])


@pytest.mark.parametrize('suffix', ['/', '/px', '/zz'])
def test_quoted_heading(suffix):
    query = rules.heading('"conditioning (psychology)"' + suffix)[0]
    assert '""' not in query
    pq.parse(query)


def test_quoted_heading_strategy_line():
    line = '27. learning/ or "conditioning (psychology)"/ or problem‐based learning/ or problem solving/'
    query = translated(line)['query']
    assert '"conditioning (psychology)"[mh:noexp]' in query
    assert '""' not in query
    pq.parse(query)


@pytest.mark.parametrize('operator', ['OR', 'AND', 'NOT'])
def test_pubmed_query_long_chain(operator):
    tree = pq.parse(f' {operator} '.join(['word*'] * 5000))
    assert tree[0] == operator and len(tree[1]) == 5000
    pending, depth = [(tree, 1)], 0
    while pending:
        node, level = pending.pop()
        depth = max(depth, level)
        if node[0] not in ('leaf', 'ref'):
            pending.extend((child, level + 1) for child in node[1])
    assert depth <= 3
    assert pq.wildcards(tree) == 5000
    assert pq.refs(tree) == set()
    assert pq.parse(pq.render(tree)) == tree


@pytest.mark.parametrize('query,expected', [
    ('a OR b AND c', ('AND', [('OR', [('leaf', 'a'), ('leaf', 'b')]), ('leaf', 'c')])),
    ('a OR (b OR c)', ('OR', [('leaf', 'a'), ('leaf', 'b'), ('leaf', 'c')])),
    ('(a AND b) AND c', ('AND', [('leaf', 'a'), ('leaf', 'b'), ('leaf', 'c')])),
    ('a NOT (b NOT c)', ('NOT', [('leaf', 'a'), ('NOT', [('leaf', 'b'), ('leaf', 'c')])])),
    ('(a NOT b) NOT c', ('NOT', [('NOT', [('leaf', 'a'), ('leaf', 'b')]), ('leaf', 'c')])),
])
def test_pubmed_query_nary_grouping(query, expected):
    assert pq.parse(query) == expected


@pytest.mark.parametrize('costs,packed', [
    ([1] * 501, [200, 200, 101]),
    ([70, 60, 80, 90, 30], [130, 200]),
    ([0, 200, 0, 1], [200, 1]),
])
def test_over_budget_or_packing(tmp_path, costs, packed):
    query = ' OR '.join(' '.join([f'term{i}*'] * cost) if cost else f'term{i}'
                        for i, cost in enumerate(costs))
    calls = []
    def handler(params, number):
        if params['retmax']:
            calls.append(params['term'])
            assert params['term'].count('*') <= 200
            return response(1, [str(len(calls))])
        return response(99)
    session = FakeSession(handler=handler)
    result = execute_queries(tmp_path, [query], session,
                             tuple(str(i) for i in range(1, len(packed) + 1)))
    assert [query.count('*') for query in calls] == packed
    assert result['retrieved'] == [str(i) for i in range(1, len(packed) + 1)]
    assert len(session.calls) == len(packed) + 1


@pytest.mark.parametrize('query,expected', [
    ('#S1 AND #S2 AND #S3', ['2']),
    ('#S1 OR #S2 OR #S3', ['1', '2', '3']),
    ('#S1 NOT #S2 NOT #S3', []),
    ('#S1 NOT (#S2 NOT #S3)', ['1', '2']),
])
def test_nary_reference_evaluation(tmp_path, query, expected):
    session = FakeSession([response(2, ['1', '2']), response(2, ['2', '3']),
                           response(2, ['1', '2'])] + [response(10)] * 4
                          + [response(0)] * 2)
    result = execute_queries(tmp_path, ['a', 'b', 'c', query], session)
    assert result['retrieved'] == expected


def test_long_mixed_query_traversal_and_evaluation(tmp_path):
    query = '#S1' + ' OR #S1 AND #S1' * 2500
    tree = pq.parse(query)
    assert pq.refs(tree) == {1}
    assert pq.wildcards(tree) == 0
    assert pq.render(tree).count('#S1') == 5001
    session = FakeSession([response(3, ['1', '2', '3']), response(3), response(3)])
    result = execute_queries(tmp_path, ['a', query], session)
    assert result['retrieved'] == ['1', '2', '3']
    assert len(session.calls) == 3


@pytest.mark.parametrize('operator,expected', [('AND', ['2']), ('NOT', ['1'])])
def test_over_budget_compound_or_child(tmp_path, operator, expected):
    left = ' '.join(['left*'] * 101)
    right = ' '.join(['right*'] * 100)
    query = f'({left} {operator} {right}) OR tail*'
    session = FakeSession([response(2, ['1', '2']), response(1, ['2']), response(0),
                           response(10), response(0), response(0)])
    result = execute_queries(tmp_path, [query], session)
    assert result['retrieved'] == expected
    retrieval = [p for p in session.calls if p['retmax'] and '*' in p['term']]
    assert [p['term'].count('*') for p in retrieval] == [101, 100, 1]


def test_packed_or_server_wildcard_failure(tmp_path):
    query = ' OR '.join(f'term{i}*' for i in range(201))
    session = FakeSession([WILDCARD_ERROR] + [response(1, ['1'])] * 201 + [response(10)])
    result = execute_queries(tmp_path, [query], session, ('1',))
    assert result['retrieved'] == ['1']
    assert len(session.calls) == 203
    assert session.calls[0]['term'].count('*') == 200


@pytest.mark.parametrize('line', [
    '59 exp animals/ not humans.sh',
    '1 (randomized or placebo).ti,ab',
    '1 (2019 or 2020).yr',
    '1 placebo.TI, AB',
])
def test_terminal_unclosed_field_suffix(line):
    actual, closed = translated(line), translated(line + '.')
    assert actual['query'] == closed['query']
    assert actual['fidelity'] == closed['fidelity']
    assert actual['notes'] == closed['notes'] + ['Field suffix missing its closing period']
    assert actual['source'] == line
    if line.startswith('59'):
        assert actual['query'] == '("animals"[mh] NOT "humans"[mh:noexp])'
        assert actual['fidelity'] == 'exact'


@pytest.mark.parametrize('line', [
    '1 e.g', '1 vs', '1 cancer.vs', '1 cancer.ti,unknown',
    '1 humans.sh not animals/', '1 "humans.sh"',
])
def test_unclosed_suffix_requires_known_terminal_fields(line):
    assert 'Field suffix missing its closing period' not in translated(line)['notes']


@pytest.mark.parametrize('how,fidelity,count,reported,other_count,reasons', [
    ('missing', 'broader', 100, 100, 100, []),
    ('missing', 'exact', 100, 100, 100, []),
    ('missing', 'identity', 100, None, None, []),
    ('missing', 'date_limit', None, 100, 100, []),
    ('missing', 'narrower', None, None, None, ['fidelity:narrower']),
    ('missing', 'approximate', None, None, None, ['fidelity:approximate']),
    ('missing', 'untranslatable', None, None, None, ['fidelity:untranslatable']),
    ('missing', 'exact', 0, 100, None,
     ['zero_count_with_reported_hits', 'reported_hits_ratio_below_0.5']),
    ('missing', 'exact', 0, None, 10, ['zero_count_with_other_translator_hits']),
    ('missing', 'exact', 30, 100, None, ['reported_hits_ratio_below_0.5']),
    ('missing', 'exact', 50, 100, None, []),
    ('missing', 'exact', 300, 100, 1, []),
    ('missing', 'exact', None, 100, 10, []),
    ('missing', 'exact', 0, 0, 0, []),
    ('excluded_by_not', 'broader', None, None, None, ['fidelity:broader']),
    ('excluded_by_not', 'exact', 100, 100, 100, []),
    ('excluded_by_not', 'narrower', 30, 100, 100, []),
    ('excluded_by_not', 'approximate', None, None, None, ['fidelity:approximate']),
    ('excluded_by_not', 'untranslatable', None, None, None, ['fidelity:untranslatable']),
    ('excluded_by_not', 'exact', 201, 100, None, ['reported_hits_ratio_above_2']),
    ('excluded_by_not', 'exact', 200, 100, 100, []),
    ('excluded_by_not', 'exact', 100, None, 49, ['other_translator_count_below_half']),
    ('excluded_by_not', 'exact', 100, None, 0, ['other_translator_count_below_half']),
    ('excluded_by_not', 'exact', None, 100, 0, []),
])
def test_directional_uncertainty_descendants(how, fidelity, count, reported, other_count, reasons):
    uid = ('PMC1', 0, 0)
    translation = tree_translation(['a', 'b', '#S1 OR #S2', '#S3 OR #S2'])
    members = {}
    if how == 'excluded_by_not':
        translation = tree_translation(['a', 'b', '#S1 OR #S2', '#S3 OR #S2', 'c', '#S5 NOT #S4'])
        members = {str(n): ['p'] for n in range(1, 6)}
    translation['steps'][0].update(fidelity=fidelity, reported_hits=reported)
    run = dict(missed_in_pubmed=['p'], missed_within_cutoff=['p'], membership=members,
               steps=[dict(step=1, count=count, warnings={'quotedphrasesnotfound': ['variant']},
                           errors={'outputmessages': ['diagnostic']}),
                      dict(step=4, count=None, warnings={'quotedphrasesnotfound': ['variant']})])
    other_units = {uid: dict(steps=[dict(step=1, count=other_count)])}
    category, blocks, uncertain = reporting.classify('p', {uid: run}, {uid: translation}, set(), other_units)
    assert category == ('translation_uncertain' if reasons else 'not_retrieved_by_strategy')
    assert [(b['step'], b['how']) for b in blocks] == [(4, how)]
    assert uncertain == [dict(step=1, direction=how, reason=reason) for reason in reasons]


def test_report_blocking_summary_counts_and_order(tmp_path, monkeypatch):
    source, translation, review = execution_inputs(
        tmp_path, ['1 cancer.ti.', '2 trial.ti.', '3 1 and 2'], ['1', '2', '3'])
    second = dict(source, strategy_index=1)
    second_translation = rules.translate(second)
    c.write_jsonl(tmp_path / 'strategies.jsonl', [source, second])
    c.write_jsonl(tmp_path / 'translations/rules.jsonl', [translation, second_translation])
    report_gold(tmp_path, monkeypatch, [review])
    first_run = write_run(tmp_path, 'rules', translation, review['included_pmids'], [])
    second_run = write_run(tmp_path, 'rules', second_translation, review['included_pmids'], [])
    first_run['membership'] = {'1': ['1'], '2': ['2', '3'], '3': []}
    second_run['membership'] = {'1': ['1', '2', '3'], '2': [], '3': []}
    c.write_jsonl(tmp_path / 'runs/rules.jsonl', [first_run, second_run])
    rows, _ = reporting.report('cc-by', tmp_path, ['rules'], tmp_path / 'out')
    result = rows[0]['translators']['rules']
    assert result['blocking_summary'] == [
        dict(strategy_index=1, segment=0, step=2, source='2 trial.ti.', how='missing', n_missed=3),
        dict(strategy_index=0, segment=0, step=1, source='1 cancer.ti.', how='missing', n_missed=2),
        dict(strategy_index=0, segment=0, step=2, source='2 trial.ti.', how='missing', n_missed=1),
    ]
    assert all(m['uncertain_steps'] == [] for m in result['missed'])


def test_uncertain_steps_keep_unit_identity():
    translation = tree_translation(['a'])
    translation['steps'][0]['fidelity'] = 'narrower'
    uids = [('PMC1', 0, 0), ('PMC1', 0, 1)]
    run = dict(missed_in_pubmed=['p'], missed_within_cutoff=['p'], membership={}, steps=[])
    category, _, uncertain = reporting.classify(
        'p', dict.fromkeys(uids, run), dict.fromkeys(uids, translation), set(), {})
    assert category == 'translation_uncertain'
    assert uncertain == [
        dict(step=1, direction='missing', reason='fidelity:narrower', strategy_index=0, segment=segment)
        for segment in (0, 1)
    ]


@pytest.mark.parametrize('line,bodies', [
    ('1 (type 2 diabetes).ti.', ['(type 2 diabetes).ti.']),
    ('1 "type 2 diabetes"[tiab]', ['"type 2 diabetes"[tiab]']),
    ('1 type 2 diabetes.ti.', ['type 2 diabetes.ti.']),
    ('1 (type 2 diabetes).ti. 2 trial.ti.', ['(type 2 diabetes).ti.', 'trial.ti.']),
    ('1 "type 2 diabetes"[tiab] 2 trial[ti]', ['"type 2 diabetes"[tiab]', 'trial[ti]']),
    ('1 type 2 diabetes.ti. 2 trial.ti.', ['type 2 diabetes.ti.', 'trial.ti.']),
    ('1 Hip/ 2 Hip/su 3. trial.ti.', ['Hip/', 'Hip/su', 'trial.ti.']),
    ('1 Hip/su, th 2 Knee/', ['Hip/su, th', 'Knee/']),
    ('1 Hip/ 2 Knee/ 3 1 or 2 4 trial.ti.', ['Hip/', 'Knee/', '1 or 2', 'trial.ti.']),
    # Stray characters printed in real run-on strategies must not stop later splits.
    ('8 6 and 7 9 sport$.tw. (8 10 (physical adj3 training).tw. 11 exercise$.tw. (2 12 9 or 10 or 11',
     ['6 and 7', 'sport$.tw. (8', '(physical adj3 training).tw.', 'exercise$.tw. (2', '9 or 10 or 11']),
    ('21 Depression/ 22 Depressive Disorder/th ) 23 anxiety/ 24 21 or 22 or 23',
     ['Depression/', 'Depressive Disorder/th )', 'anxiety/', '21 or 22 or 23']),
])
def test_run_on_query_boundaries(line, bodies):
    fragments = c.split_numbered(line)
    assert ''.join(fragments) == line
    assert [c.numbered(fragment, 1)[1] for fragment in fragments] == bodies


@pytest.mark.parametrize('change', ['cutoff', 'included', 'legacy_cutoff', 'legacy_included'])
def test_selection_identity_invalidates_run_and_report(tmp_path, monkeypatch, change):
    source, translation, review = execution_inputs(tmp_path, ['1 cancer.ti.'])
    report_gold(tmp_path, monkeypatch, [review])
    old = write_run(tmp_path, 'rules', translation, review['included_pmids'], ['1', '2'])
    if change == 'cutoff':
        source['cutoff_date'] = '2021-03-31'
        c.write_jsonl(tmp_path / 'strategies.jsonl', [source])
    elif change == 'included':
        review['included_pmids'].append('3')
        c.write_jsonl(tmp_path / 'reviews.jsonl', [review])
    else:
        del old['cutoff_date' if change == 'legacy_cutoff' else 'included_sha']
        c.write_jsonl(tmp_path / 'runs/rules.jsonl', [old])
    output, _ = reporting.report('cc-by', tmp_path, ['rules'], tmp_path / 'out')
    result = output[0]['translators']['rules']
    assert result['missing_units'][0]['reason'] == 'missing_run'
    assert result['pmid_recall'] is None and result['missed'] == []
    session = FakeSession([response(len(review['included_pmids']), review['included_pmids']), response(3)])
    counts = runner.run('cc-by', tmp_path, 'rules', session=session, settings=settings(),
                        api_delay=0, sleep=lambda _: None)
    assert counts == dict(ok=1, failed=0, skipped=0)
    current = c.read_jsonl(tmp_path / 'runs/rules.jsonl')[-1]
    assert current['cutoff_date'] == source['cutoff_date']
    assert current['included_sha'] == __import__('hashlib').sha256(
        '\n'.join(sorted(set(review['included_pmids']))).encode('utf-8')).hexdigest()
    assert all(p + '[uid]' in session.calls[0]['term'] for p in review['included_pmids'])
    output, _ = reporting.report('cc-by', tmp_path, ['rules'], tmp_path / 'out')
    assert output[0]['translators']['rules']['pmid_recall'] == 1


def test_included_identity_ignores_order_and_duplicates(tmp_path):
    source, translation, _ = execution_inputs(tmp_path, ['1 cancer.ti.'])
    assert runner.identity(translation, 'rules', source, ['2', '1', '2']) == runner.identity(
        translation, 'rules', source, ['1', '2'])


@pytest.mark.parametrize('queries,members,step,fidelity,directions', [
    (['a', 'b', '#S1 NOT #S2', 'c', '#S3 OR #S4'],
     {'1': ['p'], '2': ['p']}, 2, 'broader', ['excluded_by_not']),
    (['a', 'b', 'c', '#S2 NOT #S3', '#S1 NOT #S4', 'd', '#S5 OR #S6'],
     {'1': ['p'], '2': ['p'], '4': ['p']}, 3, 'narrower', ['missing']),
    (['a', 'b', '#S1 NOT (#S2 NOT #S1)', 'c', '#S3 OR #S4'],
     {'2': ['p']}, 1, 'narrower', ['missing']),
    (['a', 'b', '#S1 NOT #S2 NOT #S1', 'c', '#S3 OR #S4'],
     {'1': ['p'], '2': ['p']}, 1, 'approximate', ['excluded_by_not', 'missing']),
])
def test_uncertainty_descendant_not_polarity(queries, members, step, fidelity, directions):
    uid = ('PMC1', 0, 0)
    translation = tree_translation(queries)
    translation['steps'][step - 1]['fidelity'] = fidelity
    run = dict(missed_in_pubmed=['p'], missed_within_cutoff=['p'], membership=members, steps=[])
    category, _, uncertain = reporting.classify('p', {uid: run}, {uid: translation}, set(), {})
    assert category == 'translation_uncertain'
    assert uncertain == [dict(step=step, direction=direction, reason='fidelity:' + fidelity)
                         for direction in directions]


@pytest.mark.parametrize('line,body,attributes', [
    ('#21 Search (#20) AND #17', '(#20) AND #17', {}),
    ('#18 Search corvatide OR lumetrin OR velmar OR glimmer OR lantern Field: Title/Abstract',
     'corvatide OR lumetrin OR velmar OR glimmer OR lantern', {'field': 'Title/Abstract'}),
    ('#15 Search “vaporizer mat*” Field: Title/Abstract', '"vaporizer mat*"', {'field': 'Title/Abstract'}),
    ('#11 Search (#9) AND #10 Filters: Publication date from 2011/03/17;', '(#9) AND #10',
     {'filters': 'Publication date from 2011/03/17'}),
    ('#11 Search #8 AND #9 Limits: Publication Date from 2010 to 2019', '#8 AND #9',
     {'filters': 'Publication Date from 2010 to 2019'}),
    ('#27 #23 NOT#26', '#23 NOT #26', {}),
    ('#24(randomized controlled trial[pt] OR placebo[tiab])',
     '(randomized controlled trial[pt] OR placebo[tiab])', {}),
    ('#3 Search #1) or #2', '#1 or #2', {}),
    ('13 or/1‐12 [Mobile device]', 'or/1‐12', {}),
    ('26 and/12,25 [Lantern groups] (2551)', 'and/12,25', {}),
    ('2 hepatitis‐c or or hep c', 'hepatitis‐c or hep c', {}),
])
def test_printed_body_normalization(line, body, attributes):
    step = c.parse_lines([line])[0]
    assert step['source'] == line
    assert step['body'] == body
    for key, value in attributes.items():
        assert step[key] == value
    if line.startswith('26 '):
        assert step['reported_hits'] == 2551
    if not line.startswith('#24'):
        assert step['notes']


def test_history_descending_sources_and_fidelity():
    lines = ['#3 Search #1) or #2', '#2 Search placebo Field: Title', '#1 Search “vaporizer mat*” Field: Title/Abstract']
    segments = c.segment_strategy(lines)
    assert len(segments) == 1
    assert [s['step'] for s in segments[0]['steps']] == [1, 2, 3]
    assert [s['line_index'] for s in segments[0]['steps']] == [2, 1, 0]
    assert [s['source'] for s in segments[0]['steps']] == lines[::-1]
    row = rules.translate(strategy(lines, 'pubmed'), segments[0])
    assert [s['query'] for s in row['steps']] == ['"vaporizer mat*"[tiab]', '"placebo"[ti]', '(#S1 OR #S2)']
    assert row['steps'][-1]['fidelity'] == 'approximate'
    c.validate_translation(row)


@pytest.mark.parametrize('field,tag', [('Title/Abstract', 'tiab'), ('Title', 'ti'),
                                      ('All Fields', 'all'), ('MeSH Terms', 'mh'), ('Text Word', 'tw')])
def test_history_fields_preserve_explicit_tags(field, tag):
    q, fidelity, notes = rules.history('drug OR "other drug" OR trial[pt]', {}, field)
    assert q == f'"drug"[{tag}] OR "other drug"[{tag}] OR trial[pt]'
    assert fidelity == 'exact'
    q, fidelity, notes = rules.history('drug', {}, 'unrecognized')
    assert q == 'drug' and 'Unknown history field' in notes[0]


@pytest.mark.parametrize('line', [
    '#10 Search (((#7 AND #8))) AND (“"[Date ‐ Publication] : ""[Date ‐ Publication])',
    '#11 Search (((#1 AND #7 AND #8 AND #9))) AND ("1989/01/01"[Date ‐ Publication] : "xxxx/xx/xx"[Date ‐ Publication])',
    '#11 Search (#9) AND #10 Filters: Publication date from 2011/03/17;',
    '#11 Search #8 AND #9 Limits: Publication Date from 2010 to 2019',
])
def test_history_date_restrictions(line):
    step = c.parse_lines([line])[0]
    query, fidelity, notes = rules.history(step['body'], dict.fromkeys(range(1, 11), 'term'),
                                          step.get('field'), step.get('filters'))
    assert 'Date' not in query and 'xxxx' not in query
    assert fidelity == 'broader' and rules.DATE_NOTE in notes


def test_history_metadata_and_prompt():
    line = '#1 Search trial Sort by: PublicationDate Filters: English; Humans; Clinical Trial; Free full text; Publication date from 2011/03/17; Field: Title/Abstract'
    segment = c.segment_strategy([line])[0]
    step = segment['steps'][0]
    assert step['body'] == 'trial' and step['field'] == 'Title/Abstract'
    row = rules.translate(strategy([line], 'pubmed'), segment)
    actual = row['steps'][0]
    assert all(term in actual['query'] for term in ['"trial"[tiab]', 'english[la]', 'humans[mh]', '"Clinical Trial"[pt]'])
    assert actual['fidelity'] == 'broader' and rules.DATE_NOTE in actual['notes']
    assert any('Unsupported filter' in note for note in actual['notes'])
    prompt = model.prompt(strategy([line], 'pubmed'), segment)
    assert '"field": "Title/Abstract"' in prompt and '"filters":' in prompt
    assert 'English language -> AND english[la]' in prompt


def test_leading_heading_run_on_preserves_coverage():
    line = '[Humanitarian Crises] 1. CRISIS INTERVENTION/ 2. DISASTERS/'
    segments = c.segment_strategy([line])
    assert len(segments) == 1
    assert [s['body'] for s in segments[0]['steps']] == ['CRISIS INTERVENTION/', 'DISASTERS/']
    assert ''.join(s['source'] for s in segments[0]['steps']) == line
    assert segments[0]['steps'][0]['notes']


@pytest.mark.parametrize('tag', ['MeSH', 'mh:noexp', 'Subheading', 'Supplementary Concept', 'Filter', 'PDAT'])
def test_bracket_fields_are_not_annotations(tag):
    assert c.parse_lines([f'1 drug[{tag}]'])[0]['body'] == f'drug[{tag}]'


@pytest.mark.parametrize('body,expected,fidelity', [
    ('Malaria ti, ab, MeSH', '("Malaria"[tiab] OR "Malaria"[mh])', 'exact'),
    ('trial pt', '"trial"[pt]', 'exact'),
    ('drug tw, kw', '("drug"[tw] OR "drug"[ot])', 'exact'),
    ('glimmer or velmar* or corvat* ti, ab', '"glimmer"[tiab] OR "velmar*"[tiab] OR "corvat*"[tiab]', 'exact'),
    ('Tuberculosis [MeSH]', 'Tuberculosis [MeSH]', 'exact'),
    ('iron', '"iron"[tw]', 'approximate'),
])
def test_cidg_fields(body, expected, fidelity):
    query, actual_fidelity, notes = rules.cidg(body, {})
    assert (query, actual_fidelity) == (expected, fidelity)


def test_cidg_detection_and_combinations():
    lines = ['1 iron', '2 ferrous', '3 IRON COMPOUNDS', '4 1 or 2 or 3', '5 supplem*', '6 4 and 5', '7 5 not 6']
    assert c.detect_dialect(lines) == 'cidg'
    assert c.detect_dialect(['1 Velmar [MeSH]', '2 Velmar ti, ab', '3 1 or 2']) == 'cidg'
    row = rules.translate(strategy(lines, 'cidg'))
    c.validate_translation(row)
    assert row['steps'][-1]['query'] == '(#S5 NOT #S6)'
    assert c.detect_dialect(['("IMCI") OR ("IMNCI") in All fields']) == 'unknown'


@pytest.mark.parametrize('combination', ['1 or 2', '#1 OR #2', '(1 and 2)', '1 not 2'])
def test_unnumbered_combination_uses_line_order(combination):
    lines = ['exp cancer/', 'trial.pt.', combination]
    segments = c.segment_strategy(lines)
    assert len(segments) == 1
    assert [s['step'] for s in segments[0]['steps']] == [1, 2, 3]
    assert segments[0]['steps'][-1]['body'] == combination
    row = rules.translate(strategy(lines), segments[0])
    c.validate_translation(row)
    assert '#S1' in row['steps'][-1]['query'] and '#S2' in row['steps'][-1]['query']


def test_numbered_combination_keeps_explicit_number():
    lines = ['1 exp cancer/', '2 trial.pt.', '3 1 and 2']
    assert c.segment_strategy(lines)[0]['steps'][-1]['body'] == '1 and 2'
    lines = ['#1: cancer/ #2: trial.pt. #3: #1 and #2', '#4: #3']
    segment = c.segment_strategy(lines)[0]
    assert [s['step'] for s in segment['steps']] == [1, 2, 3, 4]
    c.validate_translation(rules.translate(strategy(lines), segment))


def test_slash_separated_ovid_fields():
    for body in ['MTBDR*.ti/ab.', 'Genotype MTBDR*.ti/ab']:
        query, fidelity, notes = rules.ovid(body, {})
        assert '[tiab]' in query and notes == ['Normalized slash-separated title/abstract suffix']


def test_supplementary_concept_date_strategy():
    line = '("severe acute respiratory syndrome coronavirus 2"[Supplementary Concept] OR "COVID-19" [Supplementary Concept]) AND (2019/11/01:3000/12/31[PDAT])'
    assert c.detect_dialect([line]) == 'pubmed'
    step = rules.translate(strategy([line], 'pubmed'))['steps'][0]
    assert step['query'] == '("severe acute respiratory syndrome coronavirus 2"[Supplementary Concept] OR "COVID-19" [Supplementary Concept])'
    assert step['fidelity'] == 'broader'


@pytest.mark.parametrize('combination', ['69 not 70', '60 and 61 and 71'])
def test_long_implicit_strategy_retains_first_operand(combination):
    lines = ['drug.mp.'] * 71 + [combination]
    segment = c.segment_strategy(lines)[0]
    assert len(segment['steps']) == 72
    assert segment['steps'][-1]['body'] == combination
    assert segment['steps'][-1]['step'] == 72
    row = rules.translate(strategy(lines), segment)
    c.validate_translation(row)
    assert row['steps'][-1]['fidelity'] == 'identity'


def test_bracket_label_is_not_a_field_prefix():
    step = c.parse_lines(['3 1 or 2 [Title set]'])[0]
    assert step['body'] == '1 or 2'
    assert step['notes'] == ['Dropped bracketed annotation: [Title set]']


def test_field_metadata_changes_segment_identity():
    segments = c.segment_strategy(['1 Search drug Field: Title', '1 Search drug Field: All Fields'])
    assert len(segments) == 2


def test_unbalanced_term_query_is_not_repaired_as_reference_combination():
    line = '((echinococcosis[MeSH Major Topic])) OR ((humans[Filter])))) OR drug[tiab]'
    step = rules.translate(strategy([line], 'pubmed'))['steps'][0]
    assert step['query'] is None
    assert 'mixed or unbalanced parentheses/tags/quotes' in step['notes']



def test_cidg_mixed_explicit_and_default_fields():
    query, fidelity, notes = rules.cidg('malaria[MeSH] OR fever', {})
    assert query == 'malaria[MeSH] OR "fever"[tw]'
    assert fidelity == 'approximate' and notes


def test_leading_known_field_is_not_a_heading_label():
    assert c.leading_label('[MeSH] 1. cancer/') == '[MeSH] 1. cancer/'


@pytest.mark.parametrize('tag', sorted(c.PUBMED_FIELD_NAMES))
@pytest.mark.parametrize('suffix', ['', ':noexp', ':~3'])
def test_pubmed_fields_survive_annotation_boundaries(tag, suffix):
    field = f'[{tag.upper()}{suffix}]'
    for body in [f'drug{field}', f'exp Drug Therapy/ {field}', f'or/1-12 {field}']:
        assert c.parse_lines(['13 ' + body])[0]['body'] == body
    line = f'{field} 1. drug/'
    assert c.leading_label(line) == line


@pytest.mark.parametrize('body', [
    'drug[tiab] AND Smith[Author]', '"x"[Publication Date]', '12345678[PMID]',
    'drug[unrecognized]', 'drug*[unrecognized]', '"drug"[unrecognized]',
    'drug [unrecognized]', 'drug [unrecognized] AND placebo',
    'drug/ [unrecognized] AND placebo', '[unrecognized] drug/',
])
def test_brackets_without_annotation_context_remain(body):
    assert c.parse_lines(['1 ' + body])[0]['body'] == body


@pytest.mark.parametrize('line,body,hits', [
    ('13 or/1‐12 [Mobile device]', 'or/1‐12', None),
    ('26 and/12,25 [Lantern groups] (2551)', 'and/12,25', 2551),
    ('1 exp Drug Therapy/ [Drug Therapy]', 'exp Drug Therapy/', None),
    ('1 Drug Therapy/th [Therapy]', 'Drug Therapy/th', None),
    ('1 drug[tiab] (2551) [Search results]', 'drug[tiab]', 2551),
])
def test_annotations_require_complete_query_boundary(line, body, hits):
    step = c.parse_lines([line])[0]
    assert (step['body'], step['reported_hits']) == (body, hits)
    assert any('annotation' in note for note in step['notes'])


@pytest.mark.parametrize('body,expected', [
    ('drug[tiab] placebo', 'drug[tiab] "placebo"[ti]'),
    ('"a" "b"', '"a"[ti] "b"[ti]'),
    ('young people', '"young people"[ti]'),
    ('young people drug[tiab] older people', '"young people"[ti] drug[tiab] "older people"[ti]'),
    ('"a" [Title/Abstract] "b"', '"a" [Title/Abstract] "b"[ti]'),
    ('Smith[Author] placebo', 'Smith[Author] "placebo"[ti]'),
    ('assay*OR antigen', '"assay*"[ti] OR "antigen"[ti]'),
])
def test_history_tags_each_untagged_run_or_phrase(body, expected):
    assert rules.history(body, {}, 'Title')[0] == expected


@pytest.mark.parametrize('body,expected', [
    ('Malaria AND falciparum ti, ab', '"Malaria"[tiab] AND "falciparum"[tiab]'),
    ('malaria[MeSH] fever', 'malaria[MeSH] "fever"[tw]'),
    ('"a" "b" ti, ab', '"a"[tiab] "b"[tiab]'),
    ('young people ti, ab', '"young people"[tiab]'),
])
def test_cidg_tags_each_untagged_run_or_phrase(body, expected):
    assert rules.cidg(body, {})[0] == expected


def test_pubmed_date_removal_after_parenthesis_repair():
    query, fidelity, notes = rules.pubmed('(drug[tiab] AND (2000:2020[dp])))', {})
    assert query == '(drug[tiab])'
    assert fidelity == 'broader'
    assert notes == ["Removed 1 surplus trailing ')'", rules.DATE_NOTE]


@pytest.mark.parametrize('line,step,body', [
    ('54.32 AND 53', 54, '32 AND 53'),
    ('24."Velmar Lantern and Glimmer Transfer".ab,ti.', 24, '"Velmar Lantern and Glimmer Transfer".ab,ti.'),
    ('113.Training.ab,ti.', 113, 'Training.ab,ti.'),
])
def test_numbered_line_without_space_after_delimiter(line, step, body):
    assert c.numbered(line, 1) == (step, body)


@pytest.mark.parametrize('text,expected', [
    ('Malaria [Mesh, ti, ab]', '("Malaria"[tiab] OR "Malaria"[mh])'),
    ('tuberculosis [ti, ab ]', '"tuberculosis"[tiab]'),
])
def test_cidg_bracketed_field_list(text, expected):
    assert c.is_pubmed_field(text[text.index('['):])
    assert rules.cidg(text, {})[0] == expected


@pytest.mark.parametrize('annotation', [
    '15 or/13‐14 [Filter: Velmar Population 2019‐‐MEDLINE]',
    '41 or/39‐40 [All results MEDLINE]',
])
def test_ovid_annotation_dialect(annotation):
    assert c.detect_dialect(['1 exp Asthma/', '2 asthma.ti,ab,kw,kf.',
                             '3 asthma adj3 treatment', annotation]) == 'ovid'


@pytest.mark.parametrize('line,expected', [
    ('asthma[tiab]', 'pubmed'), ('pyrethrins [MeSH]', 'pubmed'),
    ('"x" [MeSH]', 'pubmed'), ('asthma* [tiab]', 'pubmed'),
    ('[All results MEDLINE]', 'unknown'), ('1 or 2 [All results MEDLINE]', 'unknown'),
    ('3 1 or 2 [All results MEDLINE]', 'unknown'),
    ('asthma  [tiab]', 'unknown'), ('asthma\t[tiab]', 'unknown'),
    ('#1 Search asthma', 'pubmed'),
])
def test_dialect_tag_attachment(line, expected):
    assert c.detect_dialect([line]) == expected


def test_dialect_evidence_counts_lines():
    assert c.detect_dialect(['exp asthma/', 'asthma.ti.',
                             'a[tiab] OR b[tiab] OR c[tiab]']) == 'ovid'
    assert c.detect_dialect(['asthma[tiab]', 'copd[tiab]', 'exp asthma/']) == 'pubmed'
    assert c.detect_dialect(['#1 Search asthma', '#2 Search copd']) == 'pubmed'


@pytest.mark.parametrize('wildcard_count', [0, 201])
def test_evaluation_packs_both_budgets(tmp_path, wildcard_count):
    query = ' OR '.join(f'term{i}' + ('*' if i < wildcard_count else '')
                        for i in range(2200))
    included = tuple(str(i) for i in range(1, 202))
    evaluation = []
    def handler(params, number):
        if params.get('usehistory'):
            return response(5000)
        term = params['term']
        assert pq.operators(pq.parse(term)) <= pq.OPERATOR_BUDGET
        assert pq.wildcards(pq.parse(term)) <= 200
        ids = re.findall(r'(\d+)\[uid\]', term)
        evaluation.append(term)
        return response(len(ids), ids)
    result = execute_queries(tmp_path, [query], FakeSession(handler=handler), included)
    assert result['retrieved'] == sorted(included)
    assert len(evaluation) >= 4
    assert any(pq.operators(pq.parse(term)) == pq.OPERATOR_BUDGET for term in evaluation)


@pytest.mark.parametrize('query', ['a OR b', 'a AND b', 'a NOT b'])
def test_evaluation_splits_operator_rejection(tmp_path, query):
    error = FakeResponse({'esearchresult': {'ERROR':
        'number of Boolean operators exceeds 2048'}})
    session = FakeSession([error, response(1, ['1']), response(1, ['2']),
                           response(10), response(0), response(0)])
    result = execute_queries(tmp_path, [query], session, ('1', '2'))
    assert result['retrieved'] == {'a OR b': ['1', '2'], 'a AND b': [],
                                    'a NOT b': ['1']}[query]
    assert all(pq.operators(pq.parse(p['term'])) <= pq.OPERATOR_BUDGET
               and p['term'].count('*') <= 200 for p in session.calls)


def test_evaluation_operator_leaf_rejection(tmp_path):
    session = FakeSession([FakeResponse({'esearchresult': {'ERROR':
        'number of Boolean operators exceeds 2048'}})])
    with pytest.raises(runner.SearchFailure, match='OperatorLimit'):
        execute_queries(tmp_path, ['asthma[tiab]'], session)
    assert len(session.calls) == 1


@pytest.mark.parametrize("pmcid,dialect,line,number,hits,expected", [('PMC11342417',
  'pubmed',
  '#4 #1 AND #2 AND #3 (= 3,811)',
  4,
  3811,
  ('AND', [('ref', 1), ('ref', 2), ('ref', 3)])),
 ('PMC4916937',
  'cidg',
  '11 4‐10/OR',
  11,
  None,
  ('OR', [('ref', 4), ('ref', 5), ('ref', 6), ('ref', 7), ('ref', 8), ('ref', 9), ('ref', 10)])),
 ('PMC6354574',
  'cidg',
  '19 8‐18/OR',
  19,
  None,
  ('OR',
   [('ref', 8),
    ('ref', 9),
    ('ref', 10),
    ('ref', 11),
    ('ref', 12),
    ('ref', 13),
    ('ref', 14),
    ('ref', 15),
    ('ref', 16),
    ('ref', 17),
    ('ref', 18)])),
 ('PMC6699674',
  'cidg',
  '16 6‐15/OR',
  16,
  None,
  ('OR',
   [('ref', 6),
    ('ref', 7),
    ('ref', 8),
    ('ref', 9),
    ('ref', 10),
    ('ref', 11),
    ('ref', 12),
    ('ref', 13),
    ('ref', 14),
    ('ref', 15)])),
 ('PMC6923519',
  'cidg',
  '13 6‐10/OR',
  13,
  None,
  ('OR', [('ref', 6), ('ref', 7), ('ref', 8), ('ref', 9), ('ref', 10)])),
 ('PMC6953336',
  'pubmed',
  '#2 Search velmar and (corvatide or CV) Field: Title/Abstract',
  2,
  None,
  ('AND',
   [('leaf', '"velmar"[tiab]'), ('OR', [('leaf', '"corvatide"[tiab]'), ('leaf', '"CV"[tiab]')])])),
 ('PMC7156140',
  'cidg',
  '15 5‐14/OR',
  15,
  None,
  ('OR',
   [('ref', 5),
    ('ref', 6),
    ('ref', 7),
    ('ref', 8),
    ('ref', 9),
    ('ref', 10),
    ('ref', 11),
    ('ref', 12),
    ('ref', 13),
    ('ref', 14)])),
 ('PMC8094389',
  'pubmed',
  '#3 Search (((lumetric* AND (glimmer* or shimmer* or flicker* or lantern*)) or "velmar market*" or '
  '"glimmer market*") AND (Velmar* or Quandry* or Lumera* or Lumeran* or Corvata*)). Field: Title/Abstract',
  3,
  None,
  ('AND',
   [('OR',
     [('AND',
       [('leaf', '"lumetric*"[tiab]'),
        ('OR',
         [('leaf', '"glimmer*"[tiab]'),
          ('leaf', '"shimmer*"[tiab]'),
          ('leaf', '"flicker*"[tiab]'),
          ('leaf', '"lantern*"[tiab]')])]),
      ('leaf', '"velmar market*"[tiab]'),
      ('leaf', '"glimmer market*"[tiab]')]),
    ('OR',
     [('leaf', '"Velmar*"[tiab]'),
      ('leaf', '"Quandry*"[tiab]'),
      ('leaf', '"Lumera*"[tiab]'),
      ('leaf', '"Lumeran*"[tiab]'),
      ('leaf', '"Corvata*"[tiab]')])])),
 ('PMC8479726',
  'pubmed',
  '#12 (corvatide or lumetrin or double‐glimmer* or single‐glimmer*) [Title/Abstract]',
  12,
  None,
  ('OR',
   [('leaf', '"corvatide"[Title/Abstract]'),
    ('leaf', '"lumetrin"[Title/Abstract]'),
    ('leaf', '"double‐glimmer*"[Title/Abstract]'),
    ('leaf', '"single‐glimmer*"[Title/Abstract]')])),
 ('PMC9651131',
  'cidg',
  '9 ((Lantern adj 2 polishing*) OR polishing* OR (lantern adj 2 brightening*) OR brightening* OR '
  'beadwork OR tinsel* OR glimmer recovery OR bead fill OR shimmer ground OR (wrapping adj 2 glimmer '
  'storage vessel) OR (wrapping adj 2 glimmer surface) OR relantern*) mp',
  9,
  None,
  ('OR',
   [('AND', [('leaf', '"Lantern"[tw]'), ('leaf', '"polishing*"[tw]')]),
    ('leaf', '"polishing*"[tw]'),
    ('AND', [('leaf', '"lantern"[tw]'), ('leaf', '"brightening*"[tw]')]),
    ('leaf', '"brightening*"[tw]'),
    ('leaf', '"beadwork"[tw]'),
    ('leaf', '"tinsel*"[tw]'),
    ('leaf', '"glimmer recovery"[tw]'),
    ('leaf', '"bead fill"[tw]'),
    ('leaf', '"shimmer ground"[tw]'),
    ('AND', [('leaf', '"wrapping"[tw]'), ('leaf', '"glimmer storage vessel"[tw]')]),
    ('AND', [('leaf', '"wrapping"[tw]'), ('leaf', '"glimmer surface"[tw]')]),
    ('leaf', '"relantern*"[tw]')]))])
def test_live_source_translation_parses(pmcid, dialect, line, number, hits, expected):
    from pubmed_query import parse

    lines = [f'{i} placeholder[tiab]' for i in range(1, number)] + [line]
    step = rules.translate(strategy(lines, dialect))['steps'][-1]
    assert step['reported_hits'] == hits
    assert parse(step['query']) == expected


@pytest.mark.parametrize('dialect', ['ovid', 'cidg'])
@pytest.mark.parametrize('body,operator,numbers', [
    ('1-9/or', 'OR', list(range(1, 10))),
    ('5-14/AND', 'AND', list(range(5, 15))),
    ('1,3,5/and', 'AND', [1, 3, 5]),
    ('1–3/OR', 'OR', [1, 2, 3]),
])
def test_reverse_combinations(dialect, body, operator, numbers):
    from pubmed_query import parse

    query = getattr(rules, dialect)(body, dict.fromkeys(range(1, 15), 'placeholder'))[0]
    assert parse(query) == (operator, [('ref', n) for n in numbers])


@pytest.mark.parametrize('dialect', ['pubmed', 'cidg'])
def test_group_field_preserves_explicit_tags_and_quotes(dialect):
    from pubmed_query import parse

    query = getattr(rules, dialect)('(cancer[ti] or ("heart and lung" OR fever)) [Title/Abstract]', {})[0]
    assert parse(query) == ('OR', [('leaf', 'cancer[ti]'),
                                 ('leaf', '"heart and lung"[Title/Abstract]'),
                                 ('leaf', '"fever"[Title/Abstract]')])


@pytest.mark.parametrize('annotation', ['(= 3,811)', '(=3811)', '(3811)'])
def test_history_parenthesized_counts(annotation):
    step = c.parse_lines(['#4 #1 AND #2 AND #3 ' + annotation])[0]
    assert step['reported_hits'] == 3811
    assert step['body'] == '#1 AND #2 AND #3'


def test_spaced_ovid_proximity_and_literal_pubmed_and():
    from pubmed_query import parse

    assert rules.ovid('(heart adj 2 failure).ti,ab.', {}) == rules.ovid('(heart adj2 failure).ti,ab.', {})
    assert rules.pubmed('heart[tiab] and lung[tiab]', {})[0] == 'heart[tiab] and lung[tiab]'
    assert parse(rules.cidg('heart and (lung or fever) ti, ab', {})[0])[0] == 'AND'


@pytest.mark.parametrize('history_prefix', ['', 'Search '])
@pytest.mark.parametrize('pmcid,number,body,final,expected', [
    ('PMC6611223', 14, '10 or 11 or 12 or 13', '9 and 14',
     '(((#S10 OR #S11) OR #S12) OR #S13)'),
    ('PMC7192368', 20, '9 or 10 or 11 or 12 or 13 or 14 or 15 or 16 or 17 or 18',
     '8 and 20', '(((((((((#S9 OR #S10) OR #S11) OR #S12) OR #S13) OR #S14) OR #S15) OR #S16) OR #S17) OR #S18)'),
])
def test_pubmed_bare_review_combinations(pmcid, number, body, final, expected, history_prefix):
    lines = [f'{n} {history_prefix}drug[tiab]' for n in range(1, number)]
    lines += [f'{number} {history_prefix}{body}', f'{number + 1} {history_prefix}{final}']
    source = strategy(lines, 'pubmed')
    source.update(pmcid=pmcid, tier='cc-by-nc')
    row = rules.translate(source)
    assert row['steps'][-2]['query'] == expected
    assert row['steps'][-1]['query'] == f'(#S{final.split()[0]} AND #S{number})'
    assert [step['fidelity'] for step in row['steps'][-2:]] == ['identity', 'identity']
    c.validate_translation(row)


@pytest.mark.parametrize('body,expected', [
    ('(1 OR 2) and 3', '((#S1 OR #S2) AND #S3)'),
    ('#4 not #5', '(#S4 NOT #S5)'),
    ('1 oR 2 AnD 3', '((#S1 OR #S2) AND #S3)'),
    ('Search: 1 or 2', '(#S1 OR #S2)'),
    ('1', '#S1'),
])
def test_pubmed_pure_combinations(body, expected):
    assert rules.pubmed(body, dict.fromkeys(range(1, 6), 'drug[tiab]')) == (expected, 'identity', [])


@pytest.mark.parametrize('body', ['2019 and covid[tiab]', '1 and covid', '1 and 2[tiab]',
                                  '"1" and 2', '1 and 6', '6'])
def test_pubmed_noncombinations_remain_literal(body):
    assert rules.pubmed(body, dict.fromkeys([1, 2, 2019], 'drug[tiab]')) == (body, 'exact', [])


def test_pubmed_combination_nulls_and_segment_scope():
    previous = rules.PreviousQueries()
    previous.update({1: 'drug[tiab]', 2: None})
    for body in ('1 or 2', '1 and 2', '2 not 1'):
        assert rules.pubmed(body, previous) == rules.ovid(body, previous)
    previous.fidelities[2] = 'date_limit'
    assert rules.pubmed('1 and 2', previous) == rules.ovid('1 and 2', previous)
    with pytest.raises(ValueError, match='unknown or forward step reference 3'):
        rules.pubmed('#1 and #3', previous)
    source = strategy(['1 drug[tiab]', '2 placebo[tiab]', '1 other[tiab]', '2 1 and 2'], 'pubmed')
    segments = c.segment_strategy(source['lines'])
    assert len(segments) == 2
    assert rules.translate(source, segments[1])['steps'][-1]['query'] == '1 and 2'


def test_pubmed_combination_preserves_parenthesis_repair():
    query, fidelity, notes = rules.pubmed('(((#4) OR #3) OR #2 OR #1',
                                         dict.fromkeys(range(1, 5), 'drug[tiab]'))
    assert query == '(((#S4 OR #S3) OR #S2) OR #S1)'
    assert fidelity == 'approximate'
    assert notes == ["Appended 1 missing trailing ')'"]


def test_diagnostic_merge_order_and_nonhashable_values():
    target = {'messages': ['first', {'nested': [1]}]}
    runner.merge_diagnostics(target, {'messages': ['first', 'second', {'nested': [1]}, [2]]})
    runner.merge_diagnostics(target, {'messages': ['third', 'second', [2], {'nested': [3]}]})
    assert target == {'messages': ['first', {'nested': [1]}, 'second', [2], 'third', {'nested': [3]}]}
    values = target['messages']
    for _ in range(10):
        runner.merge_diagnostics(target, {'messages': [f'phrase-{i}' for i in range(3000)]})
    assert target['messages'] is values
    assert values[6:] == [f'phrase-{i}' for i in range(3000)]


def test_pubmed_missing_single_trailing_parenthesis_is_appended():
    line = ('((a[tiab]) OR (b[tiab])) AND (((c[tiab] OR d[tiab]) OR (e[tiab])) OR (f[tiab])')
    query, fidelity, notes = rules.pubmed(line, {})
    assert query.endswith('(f[tiab]))') and fidelity == 'approximate'
    assert "Appended 1 missing trailing ')'" in notes
    import pubmed_query as pq
    pq.parse(query)
    # Two missing closing parentheses are not guessed.
    with pytest.raises(ValueError):
        rules.pubmed('((a[tiab] OR (b[tiab]', {})


@pytest.mark.parametrize('tier', ['cc-by', 'cc-by-nc'])
@pytest.mark.parametrize('line,canonical', [
    ('randomized controlled trial/', 'Randomized Controlled Trial'),
    ('exp Randomized Controlled Trial/', 'Randomized Controlled Trial'),
    ('meta analysis/', 'Meta-Analysis'), ('Meta-Analysis/', 'Meta-Analysis'),
    ('Network Meta-Analysis/', 'Network Meta-Analysis'),
    ('"systematic review"/', 'Systematic Review'),
    ('Controlled Clinical Trial/', 'Controlled Clinical Trial'),
    ('clinical trial, phase iii/', 'Clinical Trial, Phase III'),
    ('Interactive Tutorial/', 'Interactive Tutorial'),
    ('Patient Education Handout/', 'Patient Education Handout'),
    ('exp Clinical Studies/', 'Clinical Study'),
    ('exp *Randomized Controlled Trial/', 'Randomized Controlled Trial'),
])
def test_publication_type_headings(tier, line, canonical):
    source = strategy(['1 ' + line])
    source['tier'] = tier
    step = rules.translate(source)['steps'][0]
    assert step['query'] == f'"{canonical}"[pt]'
    assert step['fidelity'] == 'exact'


@pytest.mark.parametrize('old,new', rules.MESH_ALIASES.items())
def test_observed_mesh_aliases(old, new):
    step = translated('1 exp *' + old + '/')
    assert step['query'] == f'"{new}"[majr]'
    assert step['fidelity'] == 'exact'
    assert f'MeSH name mapped: {old} -> {new}' in step['notes']


@pytest.mark.parametrize('line,query', [
    ('1 Humans/', '"Humans"[mh:noexp]'),
    ('1 Drug Industry/es [Ethics]', '"Drug Industry/ethics"[mh:noexp]'),
    ('1 Drug Industry/eh', '"Drug Industry/ethnology"[mh:noexp]'),
    ('1 Drug Industry/ra,ri', '("Drug Industry/radiography"[mh:noexp] OR "Drug Industry/radionuclide imaging"[mh:noexp])'),
    ('8 Insect Bites and Stings/', '"Insect Bites and Stings"[mh:noexp]'),
    ('40 Body Weights and Measures/', '"Body Weights and Measures"[mh:noexp]'),
    ('114. exp animals/not humans/', '("animals"[mh] NOT "humans"[mh:noexp])'),
    ('1 randomized.ab.', '"randomized"[ab]'),
    ('1 groups.tw.', '"groups"[tiab]'),
])
def test_heading_operators_qualifiers_and_rule_words(line, query):
    assert translated(line)['query'] == query


@pytest.mark.parametrize('dialect', ['ovid', 'pubmed', 'cidg', 'ebsco', 'unknown'])
@pytest.mark.parametrize('line', ['12 Limit 11 to Human', '7 Limit 6 to humans',
                                 '12 Limit 11 to "humans only (removes records about animals)"'])
def test_human_limits_across_dialects(dialect, line):
    number = int(re.search(r'Limit (\d+)', line)[1])
    source = strategy([f'{number} cancer[tiab]', line], dialect)
    # Unknown dialects can still apply a limit to a preceding supported limit.
    if dialect == 'unknown':
        previous = rules.PreviousQueries()
        previous[number] = 'cancer[tiab]'
        assert rules.ovid(line.split(' ', 1)[1], previous)[0] == f'(#S{number} AND humans[mh])'
    else:
        source['lines'][0] = (f'{number} cancer.ti.' if dialect == 'ovid' else
                              f'{number} TI cancer' if dialect == 'ebsco' else f'{number} cancer[tiab]')
        assert rules.translate(source)['steps'][-1]['query'] == f'(#S{number} AND humans[mh])'
    if dialect == 'unknown':
        assert 'unknown dialect' not in rules.translate(source)['steps'][-1]['notes']


@pytest.mark.parametrize('label,query', rules.QUALITATIVE_FILTERS.items())
@pytest.mark.parametrize('wrapper', ['{}', '"{}"', '({})'])
def test_qualitative_limits(label, query, wrapper):
    condition = wrapper.format(f'qualitative ({label})')
    value, fidelity, notes = rules.ovid('limit 1 to ' + condition, {1: 'cancer[tiab]'})
    assert value == f'(#S1 AND ({query}))'
    assert fidelity == 'approximate'
    assert 'Wong, Wilczynski & Haynes 2004' in notes[0]
    assert f'#SN AND ({query}); fidelity approximate.' in model.GUIDANCE


@pytest.mark.parametrize('tag', ['ti', 'ab', 'tiab', 'tw', 'ot', 'title', 'title/abstract', 'text word', 'AB'])
def test_ingest_single_words(tag):
    assert model.quote_single_word_fields(f'randomized[{tag}]') == f'"randomized"[{tag}]'


@pytest.mark.parametrize('query', [
    '"randomized controlled trial"[pt]', 'random*[tiab]', '#S12', '#12',
    '#S12[ti]', '#12[ab]', '"Heart Diseases"[mh]', 'word[tiab:~2]',
    'word[tw:noexp]', '"groups[ab] randomized"[tiab]',
])
def test_ingest_quoting_negatives(query):
    assert model.quote_single_word_fields(query) == query


@pytest.mark.parametrize('tier', ['cc-by', 'cc-by-nc'])
def test_ingest_quoting_notes_and_summary(tmp_path, capsys, tier):
    source = strategy(['1 randomized.ab.', '2 groups.ab.', '3 1 or 2'])
    source['tier'] = tier
    row = rules.translate(source)
    row['steps'][0]['query'] = 'randomized[ab]'
    row['steps'][1]['query'] = 'groups[ab]'
    c.atomic_text(tmp_path / 'model_answers/opus/PMC1__0__0.json', json.dumps(row))
    assert not model.ingest(tmp_path, [source], 'opus', allow_missing=True)
    saved = c.read_jsonl(tmp_path / 'translations/model-opus.jsonl')[0]
    assert saved['steps'][0]['query'] == '"randomized"[ab]'
    assert saved['steps'][1]['query'] == '"groups"[ab]'
    for step in saved['steps'][:2]:
        assert step['notes'][-1] == 'Single-word field terms quoted at ingest'
    assert saved['steps'][2] == row['steps'][2]
    assert 'quoted_steps=2' in capsys.readouterr().out


@pytest.mark.parametrize('dash', ['\u2010', '\u2011', '\u2012', '\u2013', '\u2014', '\u2015', '\u2212', '-'])
def test_ingest_unicode_dashes_notes_and_summary(tmp_path, capsys, dash):
    source = strategy([f'1 post{dash}trauma$.tw.', '2 limit 1 to yr="2020"'])
    row = rules.translate(source)
    query = f'(anxi*[tw] OR "post{dash}trauma*"[tw] OR "posttrauma"[tw])'
    row['steps'][0]['query'] = query
    row['translator'] = 'model:opus'
    c.atomic_text(tmp_path / 'model_answers/opus/PMC1__0__0.json', json.dumps(row))
    assert not model.ingest(tmp_path, [source], 'opus', allow_missing=True)
    saved = c.read_jsonl(tmp_path / 'translations/model-opus.jsonl')[0]
    assert saved['steps'][0]['query'] == '(anxi*[tw] OR "post-trauma*"[tw] OR "posttrauma"[tw])'
    if dash != '-':
        row['steps'][0]['query'] = query.replace(dash, '-')
        row['steps'][0]['notes'].append('Unicode dashes normalised at ingest')
    assert saved == row
    assert f'dash_steps={int(dash != "-")}' in capsys.readouterr().out


@pytest.mark.parametrize('pmcid,index', [('PMC8094402', 0), ('PMC11075124', 3)])
def test_register_maintenance_exclusions_preserve_indices(pmcid, index):
    searches = [dict(database='MEDLINE', lines=['1 Humans/']) for _ in range(index + 2)]
    rows, reviews = selection.select('cc-by', [dict(pmcid=pmcid, search_strategies=searches)],
        [dict(pmcid=pmcid, included_pmids=['1'])],
        [dict(pmcid=pmcid, medline_last_incorporated_search_date='2020-01-01')])
    assert [r['strategy_index'] for r in rows] == [i for i in range(index + 2) if i != index]
    assert reviews[0]['exclusion_notes'] == [
        f'strategy {index}: register-maintenance strategy excluded (owner decision 2026-10-01)']
    for i, search in enumerate(searches):
        if i != index:
            search['database'] = 'Embase'
    rows, reviews = selection.select('cc-by', [dict(pmcid=pmcid, search_strategies=searches)],
        [dict(pmcid=pmcid, included_pmids=['1'])], [])
    assert rows == []
    assert reviews[0]['reason'] == 'no_medline_named_strategy'


def test_heading_scan_preserves_quoted_qualifiers_and_boolean_context():
    assert rules.ovid('exp "intracranial embolism and thrombosis"/rh or intracranial hemorrhages/rh', {})[0] == (
        '("intracranial embolism and thrombosis/rehabilitation"[mh] OR '
        '"intracranial hemorrhages/rehabilitation"[mh:noexp])')
    assert rules.ovid('cancer.ti. and Humans/', {})[0] == '("cancer"[ti] AND "Humans"[mh:noexp])'
    assert rules.ovid('limit 1 to ("in data review" or in process or "pubmed not medline")', {1: 'x'})[2] == [
        'Unsupported limit dropped: "in data review" or in process or "pubmed not medline"']


@pytest.mark.parametrize('line,query', [
    ('exp *Body Weights and Measures/th, dt',
     '("Body Weights and Measures/therapy"[majr] OR "Body Weights and Measures/drug therapy"[majr])'),
    ('exp Insect Bites and Stings/',
     '"Insect Bites and Stings"[mh]'),
    ('limit 1 to QUALITATIVE MAXIMIZES SENSITIVITY',
     '(#S1 AND (interview*[tiab] OR psychology[sh:noexp] OR "health services administration"[mh]))'),
])
def test_heading_qualifiers_and_unwrapped_qualitative(line, query):
    assert rules.ovid(line, {1: 'x'})[0] == query


def test_ingest_quoting_preserves_layout():
    assert model.quote_single_word_fields(' (groups[ab]  OR random*[tiab])\nAND #S12') == (
        ' ("groups"[ab]  OR random*[tiab])\nAND #S12')


def test_slash_adjacent_operator_scan_preserves_quoted_text():
    assert rules.parse_expression('"yes/not now".ti.') == ('field', 'ti', ('term', '"yes/not now"'))


@pytest.mark.parametrize('expression,query', [
    ('1 or Asthma/', '(#S1 OR "Asthma"[mh:noexp])'),
    ('1 not Animals/', '(#S1 NOT "Animals"[mh:noexp])'),
    ('#3 and Neoplasms/', '(#S3 AND "Neoplasms"[mh:noexp])'),
    ('exp Neoplasms/ or 2', '("Neoplasms"[mh] OR #S2)'),
    ('S1 or Asthma/', '(#S1 OR "Asthma"[mh:noexp])'),
    ('#S1 or Asthma/', '(#S1 OR "Asthma"[mh:noexp])'),
])
def test_heading_scan_separates_step_operands(expression, query):
    assert rules.ovid(expression, {1: 'x', 2: 'y', 3: 'z'})[0] == query


@pytest.mark.parametrize('operand', ['1-3', '1', '#1', 'S1', '#S1', 'cancer[tiab]',
                                    'cancer.ti.', '"cancer"', 'cancer*', '(cancer)', 'Cancer/'])
def test_heading_scan_does_not_absorb_nonplain_operands(operand):
    node = rules.parse_expression(operand + ' or Insect Bites and Stings/')
    assert node[0] == 'or'
    assert node[2] == ('term', 'Insect Bites and Stings/')


@pytest.mark.parametrize('query,expected', [
    ('heart failure[tiab]', 'heart failure[tiab]'),
    ('(heart failure[tiab] OR randomized[ab])', '(heart failure[tiab] OR "randomized"[ab])'),
    ('asthma[tiab] AND copd[tiab]', '"asthma"[tiab] AND "copd"[tiab]'),
    ('heart "failure"[tiab] randomized[ab]', 'heart "failure"[tiab] randomized[ab]'),
])
def test_ingest_quotes_only_complete_single_word_operands(query, expected):
    assert model.quote_single_word_fields(query) == expected


@pytest.mark.parametrize('fields,tags', [('Mesh, ti, ab', ['tiab', 'mh']),
                                        ('ti, ab, kw', ['tiab', 'ot'])])
def test_cidg_group_field_list_matches_ungrouped_terms(fields, tags):
    malaria = rules.cidg('malaria [' + fields + ']', {})[0]
    fever = rules.cidg('fever [' + fields + ']', {})[0]
    assert malaria == '(' + ' OR '.join(f'"malaria"[{tag}]' for tag in tags) + ')'
    query, fidelity, notes = rules.cidg('(malaria OR fever) [' + fields + ']', {})
    assert re.sub(r'\(\s*|\s*\)', lambda m: m[0].strip(), query) == f'({malaria} OR {fever})'
    assert (fidelity, notes) == ('exact', [])


@pytest.mark.parametrize('line,step,body', [
    ('2020:2024[dp] AND cancer[tiab]', 1, '2020:2024[dp] AND cancer[tiab]'),
    ('2020/01/01:2024/12/31[dp] AND cancer[tiab]', 1,
     '2020/01/01:2024/12/31[dp] AND cancer[tiab]'),
    ('12: asthma[tiab]', 12, 'asthma[tiab]'),
    ('12:asthma', 12, 'asthma'),
])
def test_numbering_preserves_leading_date_ranges(line, step, body):
    assert c.numbered(line, 1) == (step, body)
    parsed = c.segment_strategy([line])[0]['steps'][0]
    assert (parsed['step'], parsed['body']) == (step, body)


@pytest.mark.parametrize('query,marker', [
    ('COUNTRY_PLACEHOLDER', 'COUNTRY_PLACEHOLDER'),
    ('LMIC63_PLACEHOLDER', 'LMIC63_PLACEHOLDER'),
    ('child "birthPLACEHOLDER"[tiab]', 'birthPLACEHOLDER'),
    ('birthplaceholder[tiab]', 'birthplaceholder'),
    ('__CONT__', '__CONT__'),
    ('__a12__', '__a12__'),
    ('cancer[tiab] OR ...', '...'),
    ('cancer[tiab] OR …', '…'),
    ('TODO[tiab]', 'TODO'),
    ('TBD[tiab]', 'TBD'),
    ('todo[tiab]', 'todo'),
    ('tbd[tiab]', 'tbd'),
])
@pytest.mark.parametrize('quoted', [False, True])
@pytest.mark.parametrize('allow_missing', [False, True])
def test_ingest_rejects_incomplete_queries(tmp_path, query, marker, quoted, allow_missing):
    source = strategy(['1 cancer.ti.', '2 tumour.ti.'])
    row = rules.translate(source)
    row['steps'][0]['query'] = f'"{query}"[tiab]' if quoted else query
    c.atomic_text(tmp_path / 'model_answers/test/PMC1__0__0.json', json.dumps(row))
    assert model.ingest(tmp_path, [source], 'test', allow_missing) == (not allow_missing)
    assert c.read_jsonl(tmp_path / 'translations/model-test.jsonl') == []
    problems = c.read_jsonl(tmp_path / 'translations/model-test-problems.jsonl')
    assert len(problems) == 1
    problem = problems[0]
    assert (problem['pmcid'], problem['strategy_index'], problem['segment']) == ('PMC1', 0, 0)
    assert problem['status'] == 'invalid'
    assert problem['error'] == f"step 1: incomplete query marker {marker!r}"


def test_ingest_accepts_complete_queries(tmp_path):
    source = strategy(['12 cancer.ti.', '13 12', '14 limit 13 to yr="2020"'])
    row = rules.translate(source)
    row['steps'][0]['query'] = '"post-trauma*"[tw] OR "Insulin/administration and dosage"[mh]'
    row['steps'][1]['query'] = '#S12 OR "mastodon"[tw] OR "TBDase"[tw]'
    row['steps'][2].update(query=None, fidelity='date_limit')
    row['final_step'] = 13
    row['translator'] = 'model:test'
    row['notes'].append('TODO PLACEHOLDER __CONT__ ... … TBD')
    c.atomic_text(tmp_path / 'model_answers/test/PMC1__0__0.json', json.dumps(row))
    assert not model.ingest(tmp_path, [source], 'test')
    assert c.read_jsonl(tmp_path / 'translations/model-test.jsonl') == [row]
    assert c.read_jsonl(tmp_path / 'translations/model-test-problems.jsonl') == []


@pytest.mark.parametrize('line', [
    '2019/01/01:2024/12/31[dp]', '2020:2024/12[dp]',
    '2020:2024/12/31[dp]',
])
def test_date_range_is_unnumbered(line):
    assert c.NUMBERED.match(line) is None
    assert c.numbered(line, 1) == (1, line)


@pytest.mark.parametrize('line,step,body', [
    ('3:1 or 2', 3, '1 or 2'), ('12:1234', 12, '1234'),
    ('12345:2024', 12345, '2024'), ('2020:123', 2020, '123'),
    ('2020: 2024', 2020, '2024'),
])
def test_numeric_colon_step_labels(line, step, body):
    assert c.numbered(line, 1) == (step, body)


def test_compact_colon_combination_translation():
    row = rules.translate(strategy(['1 asthma.ti.', '2 cancer.ti.', '3:1 or 2']))
    c.validate_translation(row)
    assert [s['step'] for s in row['steps']] == [1, 2, 3]
    assert row['final_step'] == 3
    assert row['steps'][-1]['query'] == '(#S1 OR #S2)'


@pytest.mark.parametrize('source_text,query,accepted', [
    ('TBD.ti.', 'TBD[tiab]', True),
    ('placeholder.ti.', '"placeholder"[tiab]', True),
    ('a ... b.ti.', '"a ... b"[tiab]', True),
    ('a b.ti.', '"a ... b"[tiab]', False),
    ('India OR China.ti.', 'COUNTRY_PLACEHOLDER', False),
    ('child birth.ti.', 'child "birthPLACEHOLDER"[tiab]', False),
    ('placeholder.ti.', 'COUNTRY_PLACEHOLDER', False),
    ('placeholder.ti.', 'child "birthPLACEHOLDER"[tiab]', False),
    ('country_placeholder.ti.', 'COUNTRY_PLACEHOLDER', True),
    ('birthplaceholder.ti.', 'child "birthPLACEHOLDER"[tiab]', True),
    ('__x__.ti.', '__X__[tiab]', True),
    ('TBD.ti.', 'TBD[tiab] OR __X__', False),
    ('cancer.ti.', 'TBD[tiab]', False),
])
def test_ingest_markers_require_same_step_source(tmp_path, source_text, query, accepted):
    source = strategy(['1 ' + source_text, '2 TBD placeholder ... __X__.ti.'])
    row = rules.translate(source)
    row['steps'][0].update(query=query, fidelity='exact')
    c.atomic_text(tmp_path / 'model_answers/test/PMC1__0__0.json', json.dumps(row))
    assert model.ingest(tmp_path, [source], 'test') == (not accepted)
    rows = c.read_jsonl(tmp_path / 'translations/model-test.jsonl')
    problems = c.read_jsonl(tmp_path / 'translations/model-test-problems.jsonl')
    assert len(rows) == int(accepted)
    assert len(problems) == int(not accepted)
    if problems:
        assert 'step 1: incomplete query marker' in problems[0]['error']
