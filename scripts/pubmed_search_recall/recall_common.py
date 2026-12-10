"""Shared offline search-recall inputs, persistence, and translation validation."""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
from pathlib import Path

from cochrane_bench.paths import resolve_tiers, tier_paths

FIDELITIES = {'exact', 'broader', 'narrower', 'approximate', 'untranslatable', 'identity', 'not_medline', 'date_limit'}
NULL_FIDELITIES = {'untranslatable', 'not_medline', 'date_limit'}
REPLACE_ATTEMPTS = 10


def read_jsonl(path: Path) -> list[dict]:
    # U+2028 can occur inside gold strings; it is not a JSONL separator.
    return [json.loads(line) for line in path.read_text(encoding='utf-8').split('\n') if line.strip()]


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n',
                                         dir=path.parent, delete=False, suffix='.tmp') as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        # Windows briefly locks a just-replaced file (scanners, indexers); retry the rename.
        for attempt in range(REPLACE_ATTEMPTS):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(0.2 * (attempt + 1))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: (r['pmcid'], r.get('strategy_index', -1), r.get('segment', -1)))
    atomic_text(path, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--tier', choices=('cc-by', 'cc-by-nc', 'all'), default='all')
    parser.add_argument('--work-dir', type=Path)


def work_dirs(args):
    for tier in resolve_tiers(args.tier):
        default = tier_paths(tier)['parsed'].parent / 'pubmed_search_recall'
        yield tier, (args.work_dir / tier if args.tier == 'all' else args.work_dir) if args.work_dir else default


PUBMED_TAG = re.compile(
    r'\[(?:mesh|mh|majr|mesh major topic|mesh terms|mesh subheading|sh|tiab|ti|ab|tw|pt|'
    r'publication type|title/abstract|title|abstract|all fields|text word|la|language|'
    r'supplementary concept|subheading|filter|all|ot|pdat|crdt|mhda|dcom|lr|dp|date\s*[-\u2010-\u2015\u2212]\s*publication|edat|nm|sb|au|ta|journal)\b', re.I)

KNOWN_FIELD_TAG = re.compile(PUBMED_TAG.pattern[:-2] + r'(?:\s*:[^]]*)?\s*\]$', re.I)

PUBMED_FIELD_NAMES = {
    'ad', 'affiliation', 'all', 'all fields', 'au', 'author', 'aid', 'article identifier',
    'book', 'book title', 'cois', 'conflict of interest statement', 'dcom', 'completion date',
    'crdt', 'create date', 'edat', 'entry date', 'entrez date', 'dp', 'pdat',
    'publication date', 'date - publication', 'date - completion', 'date - create',
    'date - entrez', 'date - mesh', 'date - modification', 'mhda', 'mesh date',
    'lr', 'modification date', 'ecno', 'enzyme number', 'fau', 'full author name',
    'fir', 'full investigator name', 'filter', 'sb', 'gn', 'gr', 'grant number',
    'ip', 'issue', 'ir', 'investigator', 'isbn', 'is', 'issn', 'journal', 'ta',
    'la', 'language', 'lid', 'location id', 'mesh', 'mh', 'mesh terms',
    'majr', 'mesh major topic', 'mesh subheading', 'sh', 'subheading',
    'nm', 'supplementary concept', 'ot', 'other term', 'owner', 'pagination', 'pg',
    'ps', 'personal name as subject', 'pa', 'pharmacological action', 'pmid', 'uid',
    'pt', 'publication type', 'pubp', 'publisher', 'si', 'secondary source id',
    '1au', 'first author', 'lastau', 'last author', 'jid', 'nlm unique id',
    'pl', 'place of publication', 'pst', 'publication status', 'oab', 'other abstract',
    'epdat', 'electronic publication date', 'date - electronic publication',
    'ppdat', 'print publication date', 'date - print publication',
    'subset', 'status', 'tw', 'text word', 'ti', 'title', 'ab', 'abstract',
    'tiab', 'title/abstract', 'tt', 'transliterated title', 'vi', 'volume',
}


def is_pubmed_field(tag):
    if CIDG_BRACKET_FIELDS.fullmatch(tag):
        return True
    name = re.sub(r'\s*:(?:~\d+|noexp)\s*$', '', tag[1:-1], flags=re.I)
    name = re.sub(r'\s+', ' ', name.strip().lower())
    name = re.sub(r'\s*[-\u2010-\u2015\u2212]\s*', ' - ', name)
    return name in PUBMED_FIELD_NAMES or bool(KNOWN_FIELD_TAG.fullmatch(tag))


def detect_dialect(lines: list[str]) -> str:
    text = '\n'.join(lines + [numbered(line, i)[1] for i, line in enumerate(lines, 1)])
    bodies = [numbered(line, i)[1] for i, line in enumerate(lines, 1)]
    if (any(CIDG_FIELDS.search(body) for body in bodies)
            or (all(NUMBERED.match(line) for line in lines)
                and any(re.fullmatch(r'\d+\s+(?:and|or|not)\s+.+', body, re.I) for body in bodies)
                and not re.search(r'[./$]|\badj\d*\b|\[', '\n'.join(bodies), re.I))):
        return 'cidg'
    pubmed_lines = ovid_lines = 0
    for line, body in zip(lines, bodies):
        pubmed = bool(re.search(r'^\s*#?\d+\.?\s+Search\b', line, re.I))
        for tag in PUBMED_TAG.finditer(body):
            prefix = body[:tag.start()]
            combination = re.search(
                r'(?:\b(?:or|and|not)/\s*|(?:#?\d+\s+(?:or|and|not)\s+)|^(?:or|and|not)\s+)'
                r'[#\d\s,()\-\u2010-\u2015\u2212]+$', prefix, re.I)
            attached = (bool(prefix) and not prefix[-1].isspace()) or bool(
                re.search(r'[\w"*] $', prefix))
            if attached and not combination:
                pubmed = True
        pubmed_lines += pubmed
        ovid_lines += bool(re.search(
            r'\bexp\s|\w/|\.[a-z]+(?:,[a-z]+)*\.|\badj\d*\b|\b(?:or|and)/|\$',
            re.sub(r'\[[^]]*\]', '', line + '\n' + body), re.I))
    if ovid_lines > pubmed_lines:
        return 'ovid'
    if pubmed_lines:
        return 'pubmed'
    if ovid_lines:
        return 'ovid'
    if re.search(r'\b(?:MH|MM)\s+"|(?:^|\n)(?:S\d+\s+)?(?:TI|AB|TX)\s+|\bS\d+\s+(?:OR|AND|NOT)\b|\b[NW]\d+\b', text):
        return 'ebsco'
    return 'unknown'


NUMBERED = re.compile(r'^\s*(?:Search\s+)?(?:#|S)?(?!\d{4}:\d{4})(\d+)(?:[.)]\s*|:\s*|\s+|(?=\())(.+)$', re.I)
CIDG_FIELDS = re.compile(r'\s+((?:ti|ab|MeSH|pt|tw|kw)(?:\s*,\s*(?:ti|ab|MeSH|pt|tw|kw))*)\s*$', re.I)
# The same field list written inside brackets, e.g. `Malaria [Mesh, ti, ab]` or `tuberculosis [ti, ab ]`.
CIDG_BRACKET_FIELDS = re.compile(r'\s*\[\s*((?:ti|ab|MeSH|pt|tw|kw)(?:\s*,\s*(?:ti|ab|MeSH|pt|tw|kw))+)\s*\]\s*$', re.I)


def leading_label(line):
    match = re.match(r'^\s*(\[[^]]+\])\s*(?=(?:#|S)?\d+[.):]?\s)', line)
    return line[match.end():] if match and not is_pubmed_field(match[1]) else line


def implicit_numbering(lines):
    # Bare combinations are operands when no other line has a printed step number.
    combination = re.compile(r'^\s*\(*(?:#|S)?\d+\s+(?:and|or|not)(?=\s|\()', re.I)
    return (any(combination.match(line) or re.match(r'^(?:or|and)/\d', line, re.I) for line in lines)
            and not any(NUMBERED.match(line) and not combination.match(line) for line in lines))


def numbered(line: str, fallback: int) -> tuple[int, str]:
    match = NUMBERED.match(leading_label(line))
    if match:
        return int(match[1]), match[2].strip()
    return fallback, re.sub(r'^\s*Search:\s*', '', line, flags=re.I).strip()


def balanced(text):
    stack, quoted = [], False
    for char in text:
        if char == '"':
            quoted = not quoted
        elif not quoted:
            if char in '([':
                stack.append(char)
            elif char in ')]':
                if not stack or stack.pop() != {')': '(', ']': '['}[char]:
                    return False
    return not stack and not quoted


def split_numbered(line):
    """Split successive printed numbers only after complete query boundaries."""
    label_size = len(line) - len(leading_label(line))
    match = NUMBERED.match(line[label_size:])
    if not match:
        return [line]
    fragments, start, position = [], 0, match.start(2) + label_size
    expected = int(match[1]) + 1
    body_start, scanned, depth, quoted = position, position, 0, False
    while True:
        following = re.search(rf'(?<=\s)#?{expected}[.:]?(?=\s)', line[position:])
        if not following:
            break
        boundary = position + following.start()
        for index in range(scanned, boundary):
            char = line[index]
            if char == '"':
                quoted = not quoted
            elif not quoted:
                # Printed strategies carry stray characters: a broken hit count such as
                # "(8" never closes, and a surplus ")" must not push depth below zero.
                if char == '(' and not re.match(r'\(\d[\d,]*(?:\s|$)', line[index:]):
                    depth += 1
                elif char == ')' and depth > 0:
                    depth -= 1
        scanned = boundary
        prefix = line[body_start:boundary].rstrip()
        completed = bool(prefix) and (prefix[-1] in '/.)"]$*?#' or prefix[-1].isdigit()
                                     or re.search(r'/[a-z]{2}(, *[a-z]{2})*$', prefix, re.I))
        position += following.end()
        if quoted or depth != 0 or not completed:
            continue
        fragments.append(line[start:boundary])
        start = boundary
        body_start = scanned = position
        depth, quoted = 0, False
        expected += 1
    fragments.append(line[start:])
    assert ' '.join(''.join(fragments).split()) == ' '.join(line.split()), 'fragment concatenation mismatch'
    return fragments


def assert_coverage(lines, segments):
    fragments, annotations = {}, {}
    for segment in segments:
        for step in segment['steps']:
            indices = step.get('line_indices', [step['line_index']])
            if len(indices) > 1:
                assert ' '.join(step['source'].split()) == ' '.join(' '.join(lines[i] for i in indices).split()), 'wrapped source mismatch'
                for i in indices:
                    fragments.setdefault(i, []).append(lines[i])
            else:
                fragments.setdefault(indices[0], []).append(step['source'])
        for annotation in segment['annotations']:
            annotations[annotation['line_index']] = annotation['text']
    assert set(fragments).isdisjoint(annotations), 'line is both step and annotation'
    assert set(fragments) | set(annotations) == set(range(len(lines))), 'source coverage mismatch'
    for i, line in enumerate(lines):
        source = ''.join(fragments[i]) if i in fragments else annotations[i]
        assert ' '.join(source.split()) == ' '.join(line.split()), 'fragment concatenation mismatch'


def segment_strategy(lines: list[str]) -> list[dict]:
    """Build the shared structure, retaining coverage even for duplicate searches."""
    segments = []

    def new_segment():
        segment = dict(segment=len(segments), steps=[], annotations=[], notes=[])
        segments.append(segment)
        return segment

    if implicit_numbering(lines):
        segment = new_segment()
        segment['notes'].append('Inferred step numbers from line order for unnumbered combinations')
        for i, step in enumerate(parse_lines(lines, implicit=True)):
            step['line_index'] = i
            segment['steps'].append(step)
    elif not any(NUMBERED.match(leading_label(line)) for line in lines):
        if all(balanced(line) for line in lines):
            for i, line in enumerate(lines):
                segment = new_segment()
                step = parse_lines([line])[0]
                step.update(step=1, line_index=i)
                segment['steps'].append(step)
        elif lines:
            segment = new_segment()
            step = parse_lines([' '.join(lines)])[0]
            step.update(step=1, line_index=0, line_indices=list(range(len(lines))))
            segment['steps'].append(step)
            segment['notes'].append('Joined wrapped query lines into one step')
    else:
        segment, pending = None, []
        numbers = [numbered(line, 1)[0] for line in lines if NUMBERED.match(leading_label(line))]
        descending = len(numbers) > 1 and all(a > b for a, b in zip(numbers, numbers[1:]))
        for i, line in enumerate(lines):
            if not NUMBERED.match(leading_label(line)):
                pending.append(dict(line_index=i, text=line))
                continue
            fragments = split_numbered(line)
            assert ' '.join(''.join(fragments).split()) == ' '.join(line.split()), 'fragment concatenation mismatch'
            for fragment in fragments:
                number = numbered(fragment, 1)[0]
                if segment is None or (not descending and number <= segment['steps'][-1]['step']):
                    restarted = segment is not None
                    segment = new_segment()
                    if restarted:
                        segment['notes'].append(f'Restarted numbering at gold line {i}')
                segment['annotations'].extend(pending)
                pending = []
                segment['steps'].append(dict(step=number, line_index=i, source=fragment))
            if len(fragments) > 1:
                segment['notes'].append(f'Run-on split at gold line {i}: {len(fragments)} fragments')
        if pending:
            segment['annotations'].extend(pending)
        for segment in segments:
            if descending:
                segment['steps'].sort(key=lambda step: step['step'])
                segment['notes'].append('Reordered descending history steps by number')
            parsed = parse_lines([s['source'] for s in segment['steps']])
            for step, values in zip(segment['steps'], parsed):
                step.update(values)
    assert_coverage(lines, segments)
    unique, signatures = [], {}
    for segment in segments:
        signature = tuple((' '.join(s['body'].split()), s.get('field'), s.get('filters')) for s in segment['steps'])
        if signature in signatures:
            first = signatures[signature]
            first['notes'].append(f"Dropped duplicate segment {segment['segment']} ({len(segment['steps'])} steps)")
            first['notes'].extend(segment['notes'])
            first['annotations'].extend(segment['annotations'])
            for i in sorted({s['line_index'] for s in segment['steps']}):
                first['annotations'].append(dict(line_index=i, text=lines[i]))
        else:
            segment['segment'] = len(unique)
            signatures[signature] = segment
            unique.append(segment)
    assert_coverage(lines, unique)
    return unique


def parse_lines(lines: list[str], implicit=False) -> list[dict]:
    bodies = [(i, line.strip()) if implicit else numbered(line, i) for i, line in enumerate(lines, 1)]
    # A numeric Boolean operand is never evidence of a printed count.
    def unreferenced_count(body):
        match = re.search(r'\s+\d[\d,]*$', body)
        return bool(match and not re.search(r'(?<!\w)(?:#|S)?\d+(?!\w)', body[:match.start()]))

    count_style = any(unreferenced_count(body) or re.search(r'(?:/|\.|\]|"|\))\s+\d[\d,]*$', body)
                      or re.search(r'\s\(\d[\d,]*\)$', body) for _, body in bodies)
    parsed = []
    for source, (step, body) in zip(lines, bodies):
        notes = []
        attributes = {}
        if leading_label(source) != source:
            notes.append('Dropped leading bracketed heading annotation')
        body, n = re.subn(r'^Search\s*:?\s+', '', body, flags=re.I)
        if n:
            notes.append('Dropped leading Search label')
        straight = body.translate(str.maketrans({'“': '"', '”': '"', '‘': "'", '’': "'"}))
        if straight != body:
            notes.append('Normalized curly quotes to straight quotes')
            body = straight
        body, n = re.subn(r'\b(AND|OR|NOT)(?=#\d|\()', r'\1 ', body, flags=re.I)
        if n:
            notes.append('Separated glued Boolean operator')
        body, n = re.subn(r'\b(and|or|not)\s+\1\b', r'\1', body, flags=re.I)
        if n:
            notes.append('Collapsed doubled Boolean operator')
        metadata = list(re.finditer(r'\s*(Field|Filters|Limits|Sort by):\s*', body, re.I))
        for index, match in enumerate(metadata):
            end = metadata[index + 1].start() if index + 1 < len(metadata) else len(body)
            value = body[match.end():end].strip().rstrip(';').strip()
            key = match[1].lower()
            if key == 'sort by':
                notes.append('Dropped Sort by metadata')
            elif value:
                attribute = 'field' if key == 'field' else 'filters'
                attributes[attribute] = value
                notes.append('Extracted trailing ' + attribute)
        if metadata:
            body = body[:metadata[0].start()]
        def annotation(match):
            tag = match[0]
            before, after = body[:match.start()], body[match.end():]
            boundary = re.search(
                r'(?:/[a-z]{0,2}(?:,\s*[a-z]{2})*|\.[a-z,]+\.|\]|'
                r'\b(?:or|and)/\d+(?:\s*[-\u2010-\u2015\u2212,]\s*\d+)*|'
                r'\s\(?\d[\d,]*\)?)\s*$', before, re.I)
            boundary = boundary or re.fullmatch(
                r'[\s()#S\d]+(?:(?:AND|OR|NOT)[\s()#S\d]+)+', before, re.I)
            boundary = boundary or (before.rstrip().endswith(')') and balanced(before))
            if (is_pubmed_field(tag) or re.match(r'\[mp=', tag, re.I)
                    or not before or not before[-1].isspace() or not boundary
                    or not re.fullmatch(r'\s*(?:\(\d[\d,]*\)|\d[\d,]*)?\s*', after)):
                return tag
            notes.append('Dropped bracketed annotation: ' + tag)
            return ''
        body = re.sub(r'\[[^]\[]+\]', annotation, body).strip()
        if re.fullmatch(r'[\s()#S\d]+(?:(?:AND|OR|NOT)[\s()#S\d]+)*', body, re.I):
            depth, chars = 0, []
            for char in body:
                if char == '(':
                    depth += 1
                elif char == ')':
                    if not depth:
                        notes.append('Removed unmatched closing parenthesis from reference combination')
                        continue
                    depth -= 1
                chars.append(char)
            body = ''.join(chars)
        body, n = re.subn(r'\s*\[mp=[^\]]*\]', '', body, flags=re.I)
        if n:
            notes.append('Dropped Ovid mp field annotation')
        fragment = re.search(r'\s+(\(\d[\d,]*)\s*$', body)
        if fragment and balanced(body[:fragment.start()]):
            notes.append(f'Dropped stray unbalanced hit-count fragment "{fragment[1]}"')
            body = body[:fragment.start()].strip()
        hits = None
        match = re.search(r'\s+\(\s*=?\s*(\d[\d,]*)\s*\)$', body)
        if not match:
            match = re.search(r'\s+(\d[\d,]*)$', body)
            if match and (not count_style or re.search(r'\b(?:and|or|not)\s*$', body[:match.start()], re.I)
                          or re.fullmatch(r'(?:#|S)?\d+', body[:match.start()].strip(), re.I)
                          or re.search(r'\b(?:from|use|to)\s*$', body[:match.start()], re.I)):
                match = None
        if match:
            hits = int(match[1].replace(',', ''))
            body = body[:match.start()].strip()
        parsed.append(dict(step=step, source=source, body=body, reported_hits=hits, notes=notes, **attributes))
    return parsed


def validate_translation(row: dict) -> None:
    context = f"{row.get('pmcid', '?')}/strategy {row.get('strategy_index', '?')}"

    def fail(message, step='?'):
        raise ValueError(f'{context}/step {step}: {message}')

    required = {'pmcid', 'tier', 'strategy_index', 'segment', 'database', 'translator', 'dialect', 'steps', 'final_step', 'notes'}
    if required - row.keys():
        fail('missing fields: ' + ', '.join(sorted(required - row.keys())))
    for key in ('pmcid', 'tier', 'database', 'dialect', 'translator'):
        if not isinstance(row.get(key), str):
            fail(f'{key} must be a string')
    if type(row.get('strategy_index')) is not int or row['strategy_index'] < 0:
        fail('invalid strategy_index')
    if type(row.get('segment')) is not int or row['segment'] < 0:
        fail('invalid segment')
    if row['translator'] != 'rules' and not re.fullmatch(r'model:[\w.-]+', row['translator']):
        fail('invalid translator')
    if not isinstance(row.get('notes'), list) or not all(isinstance(n, str) for n in row['notes']):
        fail('notes must be strings')
    if not isinstance(row.get('steps'), list):
        fail('steps must be a list')
    seen = {}
    previous = 0
    for step in row['steps']:
        if not isinstance(step, dict):
            fail('step must be an object')
        required_step = {'step', 'source', 'reported_hits', 'query', 'fidelity', 'notes'}
        if required_step - step.keys():
            fail('missing step fields: ' + ', '.join(sorted(required_step - step.keys())), step.get('step'))
        number = step.get('step')
        if type(number) is not int or number <= previous:
            fail('steps must be unique, positive and ascending', number)
        previous = number
        if not isinstance(step.get('source'), str):
            fail('source must be a string', number)
        hits = step.get('reported_hits')
        if hits is not None and (type(hits) is not int or hits < 0):
            fail('invalid reported_hits', number)
        fidelity, query = step.get('fidelity'), step.get('query')
        if fidelity not in FIDELITIES:
            fail('invalid fidelity', number)
        if (query is None) != (fidelity in NULL_FIDELITIES):
            fail('query nullness disagrees with fidelity', number)
        if not isinstance(step.get('notes'), list) or not all(isinstance(n, str) for n in step['notes']):
            fail('notes must be strings', number)
        if query is not None:
            if not isinstance(query, str) or not query.strip():
                fail('query must be nonempty', number)
            if re.search(r'#\d+', query):
                fail('bare history reference', number)
            for ref in re.findall(r'#S(\d+)', query):
                if int(ref) not in seen or seen[int(ref)] is None:
                    fail(f'reference #S{ref} is not an earlier non-null step', number)
        seen[number] = query
    final = row.get('final_step')
    if type(final) is not int or final not in seen or seen[final] is None:
        fail('final_step must identify a non-null step', final)


def check_sources(row: dict, strategy: dict, segments=None) -> None:
    segments = segment_strategy(strategy['lines']) if segments is None else segments
    if type(row.get('segment')) is not int or not 0 <= row['segment'] < len(segments):
        raise ValueError('segment mismatch')
    expected = segments[row['segment']]['steps']
    context = f"{strategy['pmcid']}/strategy {strategy['strategy_index']}"
    if len(row.get('steps', [])) != len(expected):
        raise ValueError(f'{context}/step ?: source coverage mismatch')
    for actual, gold in zip(row['steps'], expected):
        if actual.get('reported_hits') != gold['reported_hits'] or actual.get('step') != gold['step'] or ' '.join(actual.get('source', '').split()) != ' '.join(gold['source'].split()):
            raise ValueError(f"{context}/step {gold['step']}: source mismatch")
