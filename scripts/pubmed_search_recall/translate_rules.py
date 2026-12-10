#!/usr/bin/env python
"""Translate selected strategies offline, retaining unsupported lines for inspection."""
from __future__ import annotations

import argparse
import itertools
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_common as c
from pubmed_query import _tokens

# Canonical NLM publication types accepted as Ovid headings.
NLM_PUBLICATION_TYPES = (
    'Adaptive Clinical Trial',
    'Case Reports',
    'Clinical Study',
    'Clinical Trial',
    'Clinical Trial, Phase I',
    'Clinical Trial, Phase II',
    'Clinical Trial, Phase III',
    'Clinical Trial, Phase IV',
    'Clinical Trial Protocol',
    'Comment',
    'Comparative Study',
    'Controlled Clinical Trial',
    'Editorial',
    'Equivalence Trial',
    'Evaluation Study',
    'Guideline',
    'Interactive Tutorial',
    'Letter',
    'Meta-Analysis',
    'Multicenter Study',
    'Network Meta-Analysis',
    'News',
    'Observational Study',
    'Patient Education Handout',
    'Practice Guideline',
    'Pragmatic Clinical Trial',
    'Randomized Controlled Trial',
    'Review',
    'Systematic Review',
    'Twin Study',
    'Validation Study',
)
PUBLICATION_TYPE_HEADINGS = {re.sub(r"[-\s]", "", name).lower(): name
                             for name in NLM_PUBLICATION_TYPES}
# PMC6564085 uses the plural Clinical Studies as a publication type.
PUBLICATION_TYPE_HEADINGS["clinicalstudies"] = "Clinical Study"

MESH_ALIASES = {
    'clinical trial as topic': 'Clinical Trials as Topic',  # PMC10241722, PMC10790339, PMC9936832
    'cell phones': 'Cell Phone',  # PMC10966941, PMC11285297, PMC6791116
    'cellular phone': 'Cell Phone',  # PMC5461870
    'lifestyle': 'Life Style',  # PMC5865125
    'rotavirus infection': 'Rotavirus Infections',  # PMC10192509
    'respiration artificial': 'Respiration, Artificial',  # PMC11064768
    'insurance health': 'Insurance, Health',  # PMC8092637
    'product labelling': 'Product Labeling',  # PMC5846184, PMC6564085
    'agents, sweetening': 'Sweetening Agents',  # PMC6564085
    'body weight change': 'Body Weight Changes',  # PMC11102824, PMC11102828, PMC12151630
    'antiinfective agents, local': 'Anti-Infective Agents, Local',  # PMC11613325
    'pulmonary tuberculosis': 'Tuberculosis, Pulmonary',  # PMC12305759
    'student': 'Students',  # PMC13329900
    'analgesia, obstetric': 'Analgesia, Obstetrical',  # PMC11005019, PMC11082932
    'breastfeeding': 'Breast Feeding',  # PMC11005019, PMC11082932
    'cognitive therapy': 'Cognitive Behavioral Therapy',  # PMC11318083, PMC5865125
    "physician's practice patterns": "Practice Patterns, Physicians'",  # PMC5014877
    "nurse's practice patterns": "Practice Patterns, Nurses'",  # PMC5014877
    "dentist's practice patterns": "Practice Patterns, Dentists'",  # PMC5014877
    'outcome and process assessment (health care)': 'Outcome and Process Assessment, Health Care',  # PMC5014877
    'outcome assessment (health care)': 'Outcome Assessment, Health Care',  # PMC5014877, PMC6367893
    'process assessment (health care)': 'Process Assessment, Health Care',  # PMC5014877
    'power (psychology)': 'Power, Psychological',  # PMC5461870
    'randomized controlled trials': 'Randomized Controlled Trials as Topic',  # PMC9631864
    'controlled clinical trials': 'Controlled Clinical Trials as Topic',  # PMC9631864
    'clinical trials': 'Clinical Trials as Topic',  # PMC9631864
    'multicenter studies': 'Multicenter Studies as Topic',  # PMC9631864
    'evaluation studies': 'Evaluation Studies as Topic',  # PMC9631864
}

# Wong, Wilczynski & Haynes (Medinfo 2004); Booth 2016 Table 3, PMC4855695.
QUALITATIVE_FILTERS = {
    "maximizes sensitivity": 'interview*[tiab] OR psychology[sh:noexp] OR "health services administration"[mh]',
    "maximizes specificity": "qualitative[tiab] OR themes[tiab]",
    "best balance of sensitivity and specificity":
        "interview*[tiab] OR interviews[mh:noexp] OR experience*[tw] OR qualitative[tiab]",
}

# MeSH qualifier abbreviations used by Ovid, including historical qualifiers.
QUALIFIERS = dict(item.split('=', 1) for item in '''
aa=analogs and derivatives
ab=abnormalities
ad=administration and dosage
ae=adverse effects
ag=agonists
ah=anatomy and histology
ai=antagonists and inhibitors
an=analysis
bl=blood
bs=blood supply
cf=cerebrospinal fluid
ch=chemistry
ci=chemically induced
cl=classification
co=complications
cs=chemical synthesis
ct=contraindications
cy=cytology
di=diagnosis
dh=diet therapy
du=diagnostic use
de=drug effects
dt=drug therapy
ec=economics
ed=education
em=embryology
en=enzymology
ep=epidemiology
eh=ethnology
es=ethics
et=etiology
ge=genetics
gd=growth and development
hi=history
im=immunology
in=injuries
ir=innervation
ip=isolation and purification
is=instrumentation
lj=legislation and jurisprudence
me=metabolism
mi=microbiology
mo=mortality
mt=methods
nu=nursing
og=organization and administration
pa=pathology
pc=prevention and control
pd=pharmacology
ph=physiology
pk=pharmacokinetics
po=poisoning
pp=physiopathology
ps=parasitology
px=psychology
py=pathogenicity
ra=radiography
re=radiation effects
rh=rehabilitation
ri=radionuclide imaging
rt=radiotherapy
sc=secondary
sd=supply and distribution
se=secretion
sn=statistics and numerical data
st=standards
su=surgery
td=trends
th=therapy
tm=transmission
to=toxicity
tr=transplantation
tu=therapeutic use
ul=ultrastructure
ur=urine
us=ultrasonography
ut=utilization
ve=veterinary
vi=virology
'''.strip().split('\n'))
FIELDS = {'ti': 'ti', 'ab': 'ab', 'tw': 'tiab', 'kw': 'ot', 'kf': 'ot', 'ot': 'ot',
          'pt': 'pt', 'sh': 'mh:noexp', 'hw': 'mh', 'rn': 'nm', 'nm': 'nm',
          'jn': 'ta', 'jw': 'ta', 'au': 'au', 'mp': 'tw', 'af': 'all', 'fs': 'sh'}
MEDLINE_CODES = {'medall', 'mesz', 'prmz', 'ppez', 'medl', 'medf', 'medc', 'medp',
                 'med', 'prem', 'premz', 'medline', 'medpall', 'mesx'}
NON_MEDLINE_CODES = {'oemezd', 'emez', 'emczd', 'psyh', 'psyc', 'embase', 'cctr', 'cinh'}
TOKEN = re.compile(r'"[^"\n]*"|\([ ]*|\)|\.[a-z]+(?:\s*,\s*[a-z]+)*\.|\b(?:and|or|not|adj\s*\d*)\b|[^\s()]+', re.I)


DATE_FIELDS = {'ed', 'yr', 'dt', 'ez', 'da', 'ep', 'dp'}
DATE_NOTE = 'Date restriction removed; entry-date cutoff applied separately'
UNIT_FAILURES_EXIT = 3


class PreviousQueries(dict):
    """Retain null-step fidelity alongside reference queries."""

    def __init__(self):
        super().__init__()
        self.fidelities = {}


def date_condition(text):
    text = text.strip().strip('()').strip()
    return bool(re.fullmatch(r'(?:ed|yr|dt|ez|da|ep|dp)\s*=\s*.+', text, re.I)
                or re.fullmatch(r'last\s+\d+\s+years?', text, re.I))


def parse_expression(text: str):
    """Return a term/operator tree; Boolean operators associate left to right."""
    # Separate suffixes from words without interpreting periods inside a term.
    text = re.sub(r'(\.[a-z]+(?:\s*,\s*[a-z]+)*\.)(?=\s|$|\))', r' \1 ', text, flags=re.I)
    text = re.sub(r'"[^"\n]*"|/(?=(?:and|or|not)\b)',
                  lambda match: match[0] if match[0].startswith('"') else '/ ', text, flags=re.I)
    tokens = TOKEN.findall(text)
    position = 0

    def atom():
        nonlocal position
        if position >= len(tokens):
            raise ValueError('missing operand')
        # A slash terminates a heading atom even when its name contains Boolean words.
        for stop in range(position + 1, len(tokens) + 1):
            if '/' not in tokens[stop - 1]:
                continue
            candidate = ' '.join(tokens[position:stop])
            while candidate.endswith(',') and stop < len(tokens) and re.fullmatch(r'[a-z]{2},?', tokens[stop], re.I):
                candidate += ' ' + tokens[stop]
                stop += 1
            match = re.fullmatch(r'(?:exp\s+)?\*?(.+?)/([a-z]{2}(?:\s*,\s*[a-z]{2})*)?',
                                 candidate, re.I)
            if match:
                name = match[1]
                alias = re.sub(r'\s*([()])\s*', r'\1', name).lower()
                aliases = {re.sub(r'\s*([()])\s*', r'\1', key): key
                           for key in MESH_ALIASES if '(' in key}
                if alias in aliases:
                    candidate = candidate.replace(name, aliases[alias])
                if ((not re.search(r'[.()"*$?#/\[\]]', name)
                     and not any(re.fullmatch(r'(?:#?S?|#)\d+(?:[-–]\d+)?', word, re.I)
                                 for word in name.split())
                     and re.search(r'\b(?:and|or|not)\b', name, re.I))
                        or alias in aliases):
                    position = stop
                    return ('term', candidate)
            break
        if tokens[position].strip() == '(':
            position += 1
            node = boolean()
            if position >= len(tokens) or tokens[position] != ')':
                raise ValueError('unbalanced parentheses')
            position += 1
        else:
            words = []
            while position < len(tokens):
                token = tokens[position]
                if token in ('(', ')') or re.fullmatch(r'and|or|not|adj\s*\d*|\.[a-z,\s]+\.', token, re.I):
                    break
                words.append(token)
                position += 1
            if not words:
                raise ValueError('missing operand')
            node = ('term', ' '.join(words))
        if position < len(tokens) and re.fullmatch(r'\.[a-z,\s]+\.', tokens[position], re.I):
            node = ('field', tokens[position].strip('.').replace(' ', '').lower(), node)
            position += 1
        return node

    def proximity():
        nonlocal position
        node = atom()
        while position < len(tokens) and re.fullmatch(r'adj\s*\d*', tokens[position], re.I):
            op = re.sub(r'\s+', '', tokens[position].lower())
            position += 1
            node = (op, node, atom())
        return node

    def boolean():
        nonlocal position
        node = proximity()
        while position < len(tokens) and tokens[position].lower() in ('and', 'or', 'not'):
            op = re.sub(r'\s+', '', tokens[position].lower())
            position += 1
            node = (op, node, proximity())
        return node

    result = boolean()
    if position != len(tokens):
        raise ValueError('unhandled syntax or unbalanced parentheses')
    return result


def combine_fidelity(*values):
    values = set(values) - {'exact', 'identity'}
    if not values:
        return 'exact'
    if len(values) > 1:
        return 'approximate'
    return values.pop()


def result(query, fidelity='exact', notes=None):
    return query, fidelity, notes or []


def join(op, left, right):
    a, af, an = left
    b, bf, bn = right
    notes = an + bn
    if op == 'not':
        bf = {'broader': 'narrower', 'narrower': 'broader'}.get(bf, bf)
    if a is None or b is None:
        date_removed = (a is None and af == 'date_limit') or (b is None and bf == 'date_limit')
        notes += [f'Date restriction removed through {op.upper()}' if date_removed
                  else f'Null operand propagated through {op.upper()}']
        if a is None and b is None and af == bf == 'date_limit':
            return result(None, 'date_limit', notes)
        if date_removed and (a is not None or (b is not None and op != 'not')):
            return result(a or b, 'broader', notes)
        if a is None and (b is None or op == 'not'):
            return result(None, 'untranslatable', notes)
        return result(a or b, combine_fidelity(af if a else 'exact', bf if b else 'exact',
                                               'narrower' if op == 'or' else 'broader'), notes)
    return result(f'({a} {op.upper()} {b})', combine_fidelity(af, bf), notes)


def field_names(suffix):
    parts = suffix.split(',')
    if any(p not in FIELDS for p in parts):
        raise ValueError(f'unsupported field suffix .{suffix}.')
    if 'ti' in parts and 'ab' in parts:
        parts = [p for p in parts if p not in ('ti', 'ab')] + ['tw']
    return list(dict.fromkeys(FIELDS[p] for p in parts))


def wildcard_words(text):
    """Expand Ovid optional and required characters before forming phrases."""
    words, notes = [], []
    for word in text.split():
        count = 27 ** word.count('?') * 26 ** word.count('#')
        if count > 729:
            stem = re.split(r'[?#]', word, maxsplit=1)[0]
            if len(stem) < 4:
                raise ValueError('Wildcard expansion exceeds 729 variants; stem shorter than 4 characters')
            variants = [stem + '*']
            notes.append('Wildcard expansion exceeds 729 variants; truncated at first wildcard')
        else:
            choices = [('', *'abcdefghijklmnopqrstuvwxyz') if char == '?'
                       else tuple('abcdefghijklmnopqrstuvwxyz') if char == '#' else (char,)
                       for char in word]
            variants = list(dict.fromkeys(''.join(chars) for chars in itertools.product(*choices)))
        if re.search(r'[?#]', word) and any(re.search(r'(?<!\w)\w{0,3}\*', v) for v in variants):
            raise ValueError('Wildcard expansion would emit a truncation stem shorter than 4 characters')
        words.append(variants)
    return words, notes


def phrase_variants(words):
    return (' '.join(parts) for parts in itertools.product(*words))


def term(text, suffix):
    notes, fidelity = [], 'exact'
    if re.search(r'\$\d+', text):
        text = re.sub(r'\$\d+', '*', text)
        notes.append('Limited truncation $N replaced by unlimited truncation')
        fidelity = 'broader'
    text = text.replace('$', '*').strip().strip('"')
    if not text or re.search(r'[\[\]{}=<>;:/\\]', text) or '"' in text:
        raise ValueError('unsupported term syntax')
    tags = field_names(suffix)
    if 'fs' in suffix.split(','):
        text = QUALIFIERS.get(text.lower(), text)
    words, wildcard_notes = wildcard_words(text)
    notes.extend(wildcard_notes)
    if wildcard_notes:
        fidelity = 'broader'
    if any(re.search(r'(?<!\w)\w{1,3}\*', variant) for variants in words for variant in variants):
        notes.append('Truncated root shorter than 4 characters: PubMed may ignore it')
    if 'mp' in suffix.split(',') or 'af' in suffix.split(','):
        fidelity = combine_fidelity(fidelity, 'approximate')
        notes.append(f'Ovid .{suffix}. approximated by PubMed field mapping')
    queries = [f'"{variant}"[{tag}]' for variant in phrase_variants(words) for tag in tags]
    return result(queries[0] if len(queries) == 1 else '(' + ' OR '.join(queries) + ')', fidelity, notes)


def heading(text):
    match = re.fullmatch(r'(exp\s+)?(\*)?(.+?)/\s*([a-z]{2}(?:\s*,\s*[a-z]{2})*)?', text, re.I)
    if not match:
        return None
    explode, major, name, qualifiers = match.groups()
    name = name.strip().strip('"')
    canonical = PUBLICATION_TYPE_HEADINGS.get(re.sub(r'[-\s]', '', name).lower())
    if canonical:
        return result(f'"{canonical}"[pt]')
    notes = []
    mapped = MESH_ALIASES.get(name.lower())
    if mapped:
        notes.append(f'MeSH name mapped: {name} -> {mapped}')
        name = mapped
    tag = ('majr' if major else 'mh') + ('' if explode else ':noexp')
    if not qualifiers:
        return result(f'"{name}"[{tag}]', notes=notes)
    codes = re.split(r'\s*,\s*', qualifiers.lower())
    if any(code not in QUALIFIERS for code in codes):
        return result(f'"{name}"[{tag}]', 'broader', notes + [f'Unknown qualifier dropped: {qualifiers}'])
    queries = [f'"{name}/{QUALIFIERS[code]}"[{tag}]' for code in codes]
    return result(queries[0] if len(queries) == 1 else '(' + ' OR '.join(queries) + ')', notes=notes)


def alternatives(node):
    if node[0] == 'term' and not re.fullmatch(r'(?:#S|#|S)?\d+', node[1], re.I):
        words, _ = wildcard_words(node[1].strip('"'))
        return list(itertools.islice(phrase_variants(words), 201))
    if node[0] == 'or':
        a, b = alternatives(node[1]), alternatives(node[2])
        if a is not None and b is not None:
            return a + b
    return None


def render(node, previous, suffix='mp'):
    op = node[0]
    if op == 'field':
        if set(node[1].split(',')) <= DATE_FIELDS:
            return result(None, 'date_limit', [DATE_NOTE])
        return render(node[2], previous, node[1])
    if op == 'term':
        text = node[1]
        if date_condition(text):
            return result(None, 'date_limit', [DATE_NOTE])
        reference = re.fullmatch(r'(?:#S|#|S)?(\d+)', text, re.I)
        if reference:
            number = int(reference[1])
            if number not in previous:
                raise ValueError(f'unknown or forward step reference {number}')
            if previous[number] is None:
                if getattr(previous, 'fidelities', {}).get(number) == 'date_limit':
                    return result(None, 'date_limit', [DATE_NOTE])
                return result(None, 'untranslatable', [f'Null reference #S{number}'])
            return result(f'#S{number}', 'identity')
        return heading(text) or term(text, suffix)
    if op in ('and', 'or', 'not'):
        return join(op, render(node[1], previous, suffix), render(node[2], previous, suffix))
    if op.startswith('adj'):
        left, right = alternatives(node[1]), alternatives(node[2])
        tags = field_names(suffix)
        distance = int(op[3:] or '1') - 1
        if distance < 0:
            raise ValueError('invalid adj distance')
        reason = None
        if left is None or right is None:
            reason = 'complex proximity operands'
        elif len(left) * len(right) > 200:
            reason = 'proximity cartesian product exceeds 200 pairs'
        elif any(re.search(r'[$*?#]', word) for word in left + right):
            reason = 'truncated proximity operand: PubMed drops proximity'
        elif any(tag not in ('ti', 'tiab') for tag in tags):
            reason = 'unsupported PubMed proximity field (including ab)'
        if reason:
            q, f, notes = join('and', render(node[1], previous, suffix), render(node[2], previous, suffix))
            return result(q, 'broader' if q else 'untranslatable', notes + [reason + '; used AND fallback'])
        phrases = [f'"{a} {b}"[{tag}' + (f':~{distance}' if distance else '') + ']'
                   for a, b in itertools.product(left, right) for tag in tags]
        return result(phrases[0] if len(phrases) == 1 else '(' + ' OR '.join(phrases) + ')')
    raise ValueError(f'unsupported operator {op}')


def normalize_unicode_dashes(text):
    """Replace Unicode dash variants with ASCII hyphens."""
    return re.sub(r'[\u2010-\u2015\u2212]', '-', text)


def ovid(text, previous):
    normalized, count = re.subn(r'\.(ti/ab|ab/ti)\.?(?=\s|$|\))',
                                lambda m: '.' + m[1].replace('/', ',') + '.', text, flags=re.I)
    if count:
        q, f, notes = ovid(normalized, previous)
        return result(q, f, notes + ['Normalized slash-separated title/abstract suffix'])
    suffix = re.search(r'\.([a-z]+(?:\s*,\s*[a-z]+)*)\s*$', text, re.I)
    if suffix and set(re.split(r'\s*,\s*', suffix[1].lower())) <= FIELDS.keys() | DATE_FIELDS:
        q, f, notes = ovid(text.rstrip() + '.', previous)
        return result(q, f, notes + ['Field suffix missing its closing period'])
    text = normalize_unicode_dashes(text)
    segment_annotation = re.fullmatch(r'(.+?\s+use\s+\w+)\s+\[([^]]+)\]', text, re.I)
    if segment_annotation:
        q, f, notes = ovid(segment_annotation[1], previous)
        return result(q, f, notes + ['Dropped use segment annotation: ' + segment_annotation[2]])
    if re.search(r'\.(?:dq|de)\.', text, re.I):
        return result(None, 'not_medline', ['Emtree-only .dq./.de. field'])
    use = re.fullmatch(r'(.+?)\s+use\s+(\w+)', text, re.I)
    if use:
        code = use[2].lower()
        if code in NON_MEDLINE_CODES:
            return result(None, 'not_medline', [f'Non-MEDLINE use segment: {code}'])
        if code not in MEDLINE_CODES:
            raise ValueError(f'unknown use segment: {code}')
        q, f, n = ovid(use[1], previous)
        return result(q, 'identity' if q and f in ('exact', 'identity') else f, n + [f'MEDLINE use segment: {code}'])
    remove = re.fullmatch(r'remove duplicates from\s+(\d+)', text, re.I)
    if remove:
        return render(('term', remove[1]), previous)
    limit = re.fullmatch(r'limit\s+(\d+)\s+to\s+(.+)', text, re.I)
    if limit:
        base = render(('term', limit[1]), previous)
        if base[0] is None:
            return base
        original_condition = limit[2].strip().strip('()')
        condition = limit[2].strip()
        while ((re.fullmatch(r'"[^"]*"', condition) is not None)
               or (condition.startswith('(') and condition.endswith(')'))):
            condition = condition[1:-1].strip()
        qualitative = re.fullmatch(r'qualitative\s*\(?(.+?)\)?', condition, re.I)
        if qualitative and qualitative[1].lower() in QUALITATIVE_FILTERS:
            query = QUALITATIVE_FILTERS[qualitative[1].lower()]
            return result(f'({base[0]} AND ({query}))', 'approximate',
                          base[2] + ['Qualitative filter: Wong, Wilczynski & Haynes 2004; '
                                     'NLM Health Services Research Queries; Booth 2016 Table 3 (PMC4855695)'])
        conditions = re.split(r'\s+and\s+', condition, flags=re.I)
        remaining = [part for part in conditions if not date_condition(part)]
        if len(remaining) != len(conditions):
            if not remaining:
                return result(base[0], 'broader', base[2] + [DATE_NOTE])
            value = ovid(f'limit {limit[1]} to {remaining[0]}', previous)
            for part in remaining[1:]:
                value = join('and', value, ovid(f'limit {limit[1]} to {part}', previous))
            return result(value[0], 'broader', value[2] + [DATE_NOTE])
        known = {'english language': 'english[la]', 'humans': 'humans[mh]', 'human': 'humans[mh]',
                 'humans only (removes records about animals)': 'humans[mh]'}
        query = known.get(condition.lower())
        if not query and all(x.strip().lower() in ('randomized controlled trial', 'controlled clinical trial',
                                                   'clinical trial', 'review', 'meta analysis')
                             for x in re.split(r'\s+or\s+', condition, flags=re.I)):
            query = '(' + ' OR '.join(f'"{x.strip()}"[pt]' for x in re.split(r'\s+or\s+', condition, flags=re.I)) + ')'
        if query:
            return join('and', base, result(query))
        return result(base[0], 'broader', [f'Unsupported limit dropped: {original_condition}'])
    text = re.sub(r'\b(\d+(?:\s*-\s*\d+)?(?:\s*,\s*\d+(?:\s*-\s*\d+)?)*)\s*/\s*(or|and)\b',
                  lambda m: m[2] + '/' + m[1], text, flags=re.I)

    def expand_combination(match):
        refs = []
        for part in match[2].split(','):
            bounds = part.strip().split('-')
            if len(bounds) == 1:
                refs.append(int(bounds[0]))
            elif len(bounds) == 2 and int(bounds[0]) <= int(bounds[1]):
                refs.extend(range(int(bounds[0]), int(bounds[1]) + 1))
            else:
                raise ValueError('invalid combination range')
        return '(' + f' {match[1]} '.join(map(str, refs)) + ')'

    text = re.sub(r'\b(or|and)/\s*(\d+(?:\s*-\s*\d+)?(?:\s*,\s*\d+(?:\s*-\s*\d+)?)*)',
                  expand_combination, text, flags=re.I)
    if date_condition(text) and not re.search(r'\s+(?:and|or|not)\s+', text, re.I):
        return result(None, 'date_limit', [DATE_NOTE])
    annotation = re.search(r'\s+\[([^]]+)\]$', text)
    if (annotation and not c.is_pubmed_field('[' + annotation[1] + ']')
            and re.search(r'/[a-z]{2}(?:,\s*[a-z]{2})*$', text[:annotation.start()], re.I)):
        q, f, notes = ovid(text[:annotation.start()], previous)
        return result(q, f, notes + ['Dropped printed qualifier annotation: ' + annotation[1]])
    node = parse_expression(text)
    q, f, notes = render(node, previous)
    if q and not notes and re.fullmatch(r'[\d\s()#S]+(?:(?:and|or|not)[\d\s()#S]+)*', text, re.I):
        f = 'identity'
    return result(q, f, notes)


balanced = c.balanced


PUBMED_DATE_TAG = r'\[(?:dp|pdat|edat|crdt|mhda|dcom|lr|Date\s*-\s*Publication)\]'
PUBMED_DATE_VALUE = r'(?:"+(?:[\dx]{4}(?:/[\dx]{1,2}){0,2})?"+|\d{4}(?:/\d{1,2}){0,2})'
PUBMED_DATE_RANGE = re.compile(
    rf'{PUBMED_DATE_VALUE}\s*(?:{PUBMED_DATE_TAG})?\s*:\s*'
    rf'{PUBMED_DATE_VALUE}\s*{PUBMED_DATE_TAG}', re.I)


def remove_pubmed_dates(text):
    """Remove date ranges only when they are complete AND operands."""
    stripped = text.strip()
    if PUBMED_DATE_RANGE.fullmatch(stripped.strip('()').strip()):
        return None, True
    if stripped.startswith('(') and stripped.endswith(')') and balanced(stripped[1:-1]):
        inner, removed = remove_pubmed_dates(stripped[1:-1])
        return (f'({inner})' if inner else None, True) if removed else (text, False)
    if PUBMED_DATE_RANGE.fullmatch(stripped):
        return None, True
    depth, start, parts, operators = 0, 0, [], []
    for token in re.finditer(r'"[^"]*"|\[[^]]*\]|[()]|\b(?:AND|OR|NOT)\b', stripped, re.I):
        value = token[0].upper()
        if value == '(':
            depth += 1
        elif value == ')':
            depth -= 1
        elif depth == 0 and value in ('AND', 'OR', 'NOT'):
            parts.append(stripped[start:token.start()].strip())
            operators.append(value)
            start = token.end()
    if not operators or any(op != 'AND' for op in operators):
        return text, False
    parts.append(stripped[start:].strip())
    if not all(parts):
        return text, False
    values = [remove_pubmed_dates(part) for part in parts]
    if not any(removed for _, removed in values):
        return text, False
    return ' AND '.join(query for query, _ in values if query) or None, True


def pubmed(text, previous):
    text = re.sub(r'^Search:\s*', '', text, flags=re.I)
    combination = (re.fullmatch(r'(?:#?\d+|\b(?:and|or|not)\b|[()\s])+', text, re.I)
                   and (numbers := re.findall(r'\d+', text))
                   and all(int(number) in previous for number in numbers))
    text = distribute_group_fields(text)
    notes = []
    text = re.sub(r'(\[Date\s*)[‐‑‒–—−](\s*Publication\])', r'\1-\2', text, flags=re.I)
    text, removed = remove_pubmed_dates(text)
    if removed:
        notes.append(DATE_NOTE)
    if text is None:
        return result(None, 'date_limit', notes)
    if not balanced(text):
        original = text.rstrip()
        text = original
        while text.endswith(')') and not balanced(text):
            text = text[:-1]
        if balanced(text):
            notes.append(f"Removed {len(original) - len(text)} surplus trailing ')'")
        elif balanced(original + ')'):
            # The mirror case: exactly one closing parenthesis is missing at the very end.
            text = original + ')'
            notes.append("Appended 1 missing trailing ')'")
        else:
            raise ValueError('mixed or unbalanced parentheses/tags/quotes')
        text, retried = remove_pubmed_dates(text)
        if retried:
            removed = True
            if DATE_NOTE not in notes:
                notes.append(DATE_NOTE)
        if text is None:
            return result(None, 'date_limit', notes)
    if re.search(PUBMED_DATE_TAG, text, re.I):
        notes.append('Date restriction kept (could not remove cleanly)')
    if combination:
        query, fidelity, combination_notes = ovid(text, previous)
        if query and notes:
            fidelity = combine_fidelity(fidelity, 'approximate')
        return result(query, fidelity, notes + combination_notes)
    text = re.sub(r'#(\d+)', r'#S\1', text)
    for ref in re.findall(r'#S(\d+)', text):
        if int(ref) not in previous or previous[int(ref)] is None:
            # The shared Boolean parser propagates nulls for pure combinations.
            if re.fullmatch(r'[\s()#S\d]+(?:(?:AND|OR|NOT)[\s()#S\d]+)*', text, re.I):
                return render(parse_expression(text), previous)
            raise ValueError(f'null or forward PubMed reference #S{ref}')
    return result(text, 'broader' if removed else 'approximate' if notes else 'exact', notes)


PUBMED_FIELDS = {'title/abstract': 'tiab', 'title': 'ti', 'all fields': 'all',
                 'mesh terms': 'mh', 'text word': 'tw'}
PUBLICATION_TYPES = {'randomized controlled trial', 'controlled clinical trial',
                     'clinical trial', 'review', 'systematic review', 'meta-analysis',
                     'meta analysis', 'multicenter study', 'case reports', 'practice guideline',
                     'clinical trial, phase i', 'clinical trial, phase ii',
                     'clinical trial, phase iii', 'clinical trial, phase iv'}


def cidg_tags(fields):
    names = [name.strip().lower() for name in fields.split(',')]
    tags = []
    if 'ti' in names and 'ab' in names:
        tags.append('tiab')
        names = [name for name in names if name not in ('ti', 'ab')]
    tags.extend({'mesh': 'mh', 'kw': 'ot'}.get(name, name) for name in names)
    return tags


def distribute_group_fields(text):
    """Apply a printed group field to its untagged terms, innermost first."""
    stack = []
    for token in re.finditer(r'"[^"\n]*"|\[[^]]*\]|[()]', text):
        if token[0] == '(':
            stack.append(token.start())
        elif token[0] == ')' and stack:
            start = stack.pop()
            field = re.match(r'\s*(\[[^]]*\])', text[token.end():])
            if field and c.is_pubmed_field(field[1]):
                cidg_fields = c.CIDG_BRACKET_FIELDS.fullmatch(field[1])
                tags = cidg_tags(cidg_fields[1]) if cidg_fields else [field[1][1:-1]]
                inner = tag_untagged(text[start + 1:token.start()], tags)
                return distribute_group_fields(text[:start] + '(' + inner + ')' +
                                               text[token.end() + field.end():])
    return text


def tag_untagged(text, tags):
    # Preserve plain multi-word runs, splitting at explicit tags and quoted phrases.
    text = re.sub(r'"[^\"]*"|\[[^]]*\]|\b(?:AND|OR|NOT)\b',
                  lambda m: ' ' + m[0] + ' ' if m[0].upper() in {'AND', 'OR', 'NOT'} else m[0],
                  text, flags=re.I)
    chunks = [token for token, _, _ in _tokens(text)]
    output, words = [], []

    def flush():
        value = ' '.join(words).strip()
        words.clear()
        if not value:
            return
        if '[' in value or re.fullmatch(r'(?:#S|#|S)?\d+', value, re.I):
            output.append(value)
        else:
            value = value.strip('"')
            variants = [f'"{value}"[{tag}]' for tag in tags]
            output.append(variants[0] if len(variants) == 1 else '(' + ' OR '.join(variants) + ')')

    for index, chunk in enumerate(chunks):
        if re.fullmatch(r'[()]|AND|OR|NOT', chunk, re.I):
            flush()
            output.append(chunk.upper())
        elif chunk.startswith('['):
            words.append(chunk)
            flush()
        elif '[' in chunk or '"' in chunk:
            flush()
            words.append(chunk)
            if index + 1 == len(chunks) or not chunks[index + 1].startswith('['):
                flush()
        else:
            words.append(chunk)
    flush()
    return ' '.join(output)


def history(text, previous, field=None, filters=None):
    notes = []
    text = distribute_group_fields(text)
    if field:
        if text.endswith(').') and balanced(text[:-1]):
            text = text[:-1]
        tag = PUBMED_FIELDS.get(re.sub(r'\s*/\s*', '/', field.lower()))
        if tag:
            text = tag_untagged(text, [tag])
        else:
            notes.append(f'Unknown history field left unchanged: {field}')
    value = pubmed(text, previous)
    for condition in re.split(r';\s*|\s+AND\s+', filters or '', flags=re.I):
        condition = condition.strip()
        if not condition:
            continue
        if re.search(r'publication date|date from|\b\d{4}\b', condition, re.I):
            value = result(value[0], 'broader' if value[0] else value[1], value[2] + [DATE_NOTE])
            continue
        known = {'english': 'english[la]', 'english language': 'english[la]', 'humans': 'humans[mh]'}
        query = known.get(condition.lower())
        if condition.lower() in PUBLICATION_TYPES:
            query = f'"{condition}"[pt]'
        if query:
            value = join('and', value, result(query))
        else:
            value = result(value[0], 'broader' if value[0] else value[1],
                           value[2] + [f'Unsupported filter dropped: {condition}'])
    return result(value[0], value[1], value[2] + notes)


def cidg(text, previous):
    if re.fullmatch(r'\d+(?:\s*[-‐–]\s*\d+)?(?:\s*,\s*\d+(?:\s*[-‐–]\s*\d+)?)*\s*/\s*(?:OR|AND)', text, re.I):
        return ovid(text, previous)
    text = distribute_group_fields(text)
    if re.fullmatch(r'[\s()#S\d]+(?:(?:AND|OR|NOT)[\s()#S\d]+)*', text, re.I):
        return ovid(text, previous)
    if re.match(r'limit\s+\d+\s+to\s+', text, re.I):
        return ovid(re.sub(r'\bhuman$', 'humans', text, flags=re.I), previous)
    fields = c.CIDG_BRACKET_FIELDS.search(text) or c.CIDG_FIELDS.search(text)
    tags, notes = [], []
    if fields:
        tags = cidg_tags(fields[1])
        text = text[:fields.start()]
    else:
        tags = ['tw']
    if re.search(r'\badj\s*\d*\b', re.sub(r'"[^"\n]*"', '', text), re.I):
        if re.search(r'\s+mp$', text, re.I):
            text = re.sub(r'\s+mp$', '', text, flags=re.I)
        suffix = ','.join({'tiab': 'tw', 'tw': 'mp', 'mh': 'hw'}.get(tag, tag) for tag in tags)
        return render(parse_expression(text), previous, suffix)
    tagged = tag_untagged(text, tags)
    if not fields and len(re.findall(r'\[tw\]', tagged, re.I)) > len(re.findall(r'\[tw\]', text, re.I)):
        notes.append('CIDG default field approximated by [tw]')
    text = tagged
    query, fidelity, ns = pubmed(text, previous)
    return result(query, 'approximate' if notes and query else fidelity, ns + notes)


def ebsco(text, previous):
    if re.fullmatch(r'[\s()S\d]+(?:(?:AND|OR|NOT)[\s()S\d]+)*', text, re.I):
        return render(parse_expression(text), previous)
    notes = []
    text, n = re.subn(r'\b[NW]\d+\b', 'AND', text, flags=re.I)
    if n:
        notes.append('EBSCO Nn/Wn proximity replaced by AND fallback')
    # Prefix fields bind through a parenthesised group, or until the next Boolean operator.
    def convert(node, field='TX'):
        if node[0] in ('and', 'or', 'not'):
            return join(node[0], convert(node[1], field), convert(node[2], field))
        if node[0] != 'term':
            raise ValueError('unsupported EBSCO construct')
        value = node[1]
        match = re.match(r'^(MH|MM|TI|AB|TX)\s+(.+)$', value, re.I)
        if match:
            field, value = match[1].upper(), match[2]
        if field in ('MH', 'MM'):
            if not re.fullmatch(r'"[^"]+"', value):
                raise ValueError('unsupported EBSCO heading')
            name = value.strip('"')
            explode = name.endswith('+')
            return result(f'"{name.rstrip("+")}"[{"majr" if field == "MM" else "mh"}{"" if explode else ":noexp"}]')
        q, f, ns = term(value, {'TI': 'ti', 'AB': 'ab', 'TX': 'mp'}[field])
        return result(q, f, ns)
    prefix = re.fullmatch(r'(TI|AB|TX)\s+\((.*)\)', text, re.I)
    value = convert(parse_expression(prefix[2]), prefix[1].upper()) if prefix else convert(parse_expression(text))
    return result(value[0], 'broader' if n and value[0] else value[1], value[2] + notes)


def non_medline_ancestors(parsed):
    """Identify steps used exclusively by explicitly non-MEDLINE segments."""
    dependencies, medline, other, previous = {}, set(), set(), {}
    for step in parsed:
        text = step['body']
        use = re.fullmatch(r'(.+?)\s+use\s+(\w+)(?:\s+\[[^]]+\])?', text, re.I)
        if use:
            code = use[2].lower()
            if code in MEDLINE_CODES:
                medline.add(step['step'])
            elif code in NON_MEDLINE_CODES:
                other.add(step['step'])
            text = use[1]
        try:
            query = ovid(text, previous)[0] or ''
        except (ValueError, RecursionError):
            query = ''
        dependencies[step['step']] = {int(n) for n in re.findall(r'#S(\d+)', query)}
        previous[step['step']] = 'dependency placeholder'

    def ancestors(roots):
        visited, todo = set(), list(roots)
        while todo:
            number = todo.pop()
            if number not in visited:
                visited.add(number)
                todo.extend(dependencies.get(number, ()))
        return visited

    # Without an explicit MEDLINE segment, don't infer database ownership of
    # shared upstream lines. The use step itself still carries not_medline.
    return ancestors(other) - ancestors(medline) if medline else set()


def translate(strategy, segment=None):
    if segment is None:
        segment = c.segment_strategy(strategy['lines'])[0]
    row = {k: strategy[k] for k in ('pmcid', 'tier', 'strategy_index', 'database', 'dialect')}
    row.update(translator='rules', segment=segment['segment'], steps=[],
               annotations=segment['annotations'], notes=list(segment['notes']))
    previous = PreviousQueries()
    parsed_lines = segment['steps']
    non_medline = non_medline_ancestors(parsed_lines) if strategy['dialect'] == 'ovid' else set()
    for source_step in parsed_lines:
        parsed = dict(source_step)
        body = parsed.pop('body')
        try:
            is_limit = bool(re.fullmatch(r'limit\s+\d+\s+to\s+.+', body, re.I))
            if strategy['dialect'] == 'unknown' and not is_limit:
                raise ValueError('unknown dialect')
            if parsed['step'] in non_medline:
                query, fidelity, notes = result(None, 'not_medline', ['Exclusive non-MEDLINE use segment ancestry'])
            else:
                if is_limit:
                    query, fidelity, notes = ovid(body, previous)
                elif strategy['dialect'] == 'pubmed':
                    query, fidelity, notes = history(body, previous, parsed.get('field'), parsed.get('filters'))
                else:
                    query, fidelity, notes = {'ovid': ovid, 'cidg': cidg, 'ebsco': ebsco}[strategy['dialect']](body, previous)
                if query and 'Removed unmatched closing parenthesis from reference combination' in parsed['notes']:
                    fidelity = combine_fidelity(fidelity, 'approximate')
        except (ValueError, RecursionError) as exc:
            query, fidelity, notes = None, 'untranslatable', [str(exc)]
        parsed.update(query=query, fidelity=fidelity, notes=parsed['notes'] + notes)
        row['steps'].append(parsed)
        previous[parsed['step']] = query
        previous.fidelities[parsed['step']] = fidelity
    valid = [s['step'] for s in row['steps'] if s['query'] is not None]
    row['final_step'] = valid[-1] if valid else None
    if row['steps'] and row['final_step'] != row['steps'][-1]['step']:
        row['notes'].append('Final step is not the last source line; later lines have null queries')
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    c.arguments(parser)
    args = parser.parse_args(argv)
    failures_total = 0
    for tier, work in c.work_dirs(args):
        rows, failures, fidelities, dialects, unsupported = [], [], Counter(), Counter(), Counter()
        strategies = c.read_jsonl(work / 'strategies.jsonl')
        covered = 0
        for strategy in strategies:
            try:
                segments = c.segment_strategy(strategy['lines'])
                covered += 1
            except (ValueError, AssertionError, TypeError) as exc:
                failures.append(dict(pmcid=strategy['pmcid'], strategy_index=strategy['strategy_index'],
                                     segment=0, error=f'Segmentation failed: {exc}', gold_lines=strategy['lines']))
                segments = []
            for segment in segments:
                row = translate(strategy, segment)
                dialects[row['dialect']] += 1
                fidelities.update(s['fidelity'] for s in row['steps'])
                unsupported.update(n for s in row['steps'] if s['fidelity'] == 'untranslatable' for n in s['notes'])
                try:
                    c.check_sources(row, strategy, segments)
                    c.validate_translation(row)
                except ValueError as exc:
                    failures.append(dict(pmcid=row['pmcid'], strategy_index=row['strategy_index'],
                                         segment=row['segment'], error=str(exc), translation=row))
                    print(str(exc), flush=True)
                else:
                    rows.append(row)
            c.write_jsonl(work / 'translations/rules.jsonl', rows)
            c.write_jsonl(work / 'translations/rules-failures.jsonl', failures)
        if not strategies:
            c.write_jsonl(work / 'translations/rules.jsonl', [])
            c.write_jsonl(work / 'translations/rules-failures.jsonl', [])
        failures_total += len(failures)
        print(f'[{tier}] dialects={dict(dialects)} fidelity={dict(fidelities)} failures={len(failures)}')
        print(f'[{tier}] source coverage: {covered}/{len(strategies)} strategies passed')
        print(f'[{tier}] top untranslatable notes={unsupported.most_common(20)}')
    if failures_total:
        # Distinct from a crash (exit 1): output is complete, only listed units failed.
        raise SystemExit(UNIT_FAILURES_EXIT)


if __name__ == '__main__':
    main()
