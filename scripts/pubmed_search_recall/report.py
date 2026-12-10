#!/usr/bin/env python
"""Report current translated-search recall and evidence for missed PMIDs."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_common as c
import run_pubmed as runner
import pubmed_query as pq
from cochrane_bench.paths import data_root, tier_paths


def boolean_tree(query):
    """Parse reference-only PubMed Boolean expressions, left to right."""
    if not query or re.sub(r'#S\d+|AND\b|OR\b|NOT\b|[()\s]', '', query, flags=re.I):
        return None
    tokens = re.findall(r'#S\d+|AND|OR|NOT|[()]', query, re.I)
    position = 0

    def atom():
        nonlocal position
        token = tokens[position]
        position += 1
        if token == '(':
            node = expression()
            if tokens[position] != ')':
                raise ValueError('parenthesis')
            position += 1
            return node
        if not token.upper().startswith('#S'):
            raise ValueError('operand')
        return ('ref', int(token[2:]))

    def expression():
        nonlocal position
        node = atom()
        while position < len(tokens) and tokens[position] != ')':
            operator = tokens[position].upper()
            if operator not in ('AND', 'OR', 'NOT'):
                raise ValueError('operator')
            position += 1
            node = (operator, node, atom())
        return node

    try:
        tree = expression()
        return tree if position == len(tokens) else None
    except (ValueError, IndexError):
        return None


def blocking_steps(translation, run, pmid):
    steps = {s['step']: s for s in translation['steps']}
    members = run['membership']
    blocks = []

    def contains(node):
        if node[0] == 'ref':
            return pmid in members.get(str(node[1]), [])
        a, b = contains(node[1]), contains(node[2])
        return (a and b) if node[0] == 'AND' else (a or b) if node[0] == 'OR' else (a and not b)

    def add(number, how):
        s = steps[number]
        block = dict(step=number, source=s['source'], fidelity=s['fidelity'], how=how)
        if block not in blocks:
            blocks.append(block)

    def exclusion(node, owner):
        if node[0] == 'ref':
            add(node[1], 'excluded_by_not')
        else:
            # An inline expression has no printed step of its own.
            add(owner, 'excluded_by_not')

    def walk(node, owner):
        if contains(node):
            return
        op = node[0]
        if op == 'ref':
            number = node[1]
            tree = boolean_tree(steps[number]['query'])
            if tree is None:
                add(number, 'missing')
            else:
                walk(tree, number)
        elif op == 'OR':
            add(owner, 'missing')
        elif op == 'AND':
            walk(node[1], owner)
            walk(node[2], owner)
        elif not contains(node[1]):
            walk(node[1], owner)
        else:
            exclusion(node[2], owner)

    walk(('ref', translation['final_step']), translation['final_step'])
    return blocks


def nonempty(value):
    return any(nonempty(v) for v in value.values()) if isinstance(value, dict) else bool(value)


def line_checks(translations, runs, names):
    aligned = defaultdict(dict)
    for name in names:
        for uid, row in translations[name].items():
            run = runs[name].get(uid, {})
            observations = {s['step']: s for s in run.get('steps', [])} if run.get('status') == 'ok' else {}
            for step in row['steps']:
                aligned[(*uid, step['step'])][name] = (step, observations.get(step['step'], {}))
    output = []
    for key, values in sorted(aligned.items()):
        reasons, flagged = [], set()
        counts = {n: values.get(n, ({}, {}))[1].get('count') for n in names}
        if len(names) == 2 and all(counts[n] is not None for n in names):
            a, b = (counts[n] for n in names)
            if (a == 0) != (b == 0):
                reasons.append('zero_vs_nonzero')
                flagged.update(names)
            elif abs(a - b) > 5 and abs(a - b) > 0.1 * min(a, b):
                reasons.append('translator_count_difference')
                flagged.update(names)
        for name, (step, observed) in values.items():
            count, reported = observed.get('count'), step['reported_hits']
            if count is not None and reported is not None and reported > 0 and not 0.5 <= count / reported <= 2:
                reasons.append(f'{name}:reported_hits_ratio')
                flagged.add(name)
            if nonempty(observed.get('warnings', {})) or nonempty(observed.get('errors', {})):
                reasons.append(f'{name}:pubmed_diagnostics')
                flagged.add(name)
        if reasons:
            output.append(dict(pmcid=key[0], strategy_index=key[1], segment=key[2], step=key[3],
                               source={n: pair[0]['source'] for n, pair in values.items()},
                               queries={n: values.get(n, ({}, {}))[0].get('query') for n in names},
                               counts=counts, reported_hits={n: p[0]['reported_hits'] for n, p in values.items()},
                               fidelities={n: p[0]['fidelity'] for n, p in values.items()},
                               warnings={n: p[1].get('warnings', {}) for n, p in values.items()},
                               errors={n: p[1].get('errors', {}) for n, p in values.items()},
                               flagged_translators=sorted(flagged), reasons=reasons))
    return output


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def study_ids(review, pmid):
    ids = review.get('pmid_to_study_id', {}).get(pmid)
    return ([ids] if isinstance(ids, str) else ids) or [f'pmid:{pmid}']


def classify(pmid, units, translations, other_retrieved, other_units):
    exists, within, blocks, uncertain_steps = False, False, [], []
    for uid, run in units.items():
        exists |= pmid in run['missed_in_pubmed']
        within |= pmid in run['missed_within_cutoff']
        observed = {s['step']: s for s in run['steps']}
        other_observed = {s['step']: s for s in other_units.get(uid, {}).get('steps', [])}
        steps = {s['step']: s for s in translations[uid]['steps']}
        for block in blocking_steps(translations[uid], run, pmid):
            block.update(strategy_index=uid[1], segment=uid[2])
            blocks.append(block)
            pending, collected = [(block['step'], block['how'])], set()
            while pending:
                number, direction = pending.pop()
                if (number, direction) in collected:
                    continue
                collected.add((number, direction))
                query = steps[number]['query']
                nodes = [(pq.parse(query), direction)] if query else []
                while nodes:
                    node, how = nodes.pop()
                    if node[0] == 'ref':
                        pending.append((node[1], how))
                    elif node[0] != 'leaf':
                        for index, child in enumerate(node[1]):
                            child_direction = how
                            if node[0] == 'NOT' and index > 0:
                                child_direction = 'excluded_by_not' if how == 'missing' else 'missing'
                            nodes.append((child, child_direction))
            for number, direction in sorted(collected):
                step = steps[number]
                count = observed.get(number, {}).get('count')
                reported = step['reported_hits']
                other_count = other_observed.get(number, {}).get('count')
                reasons = []
                missing = direction == 'missing'
                fidelities = ('narrower', 'approximate', 'untranslatable') if missing else (
                    'broader', 'approximate', 'untranslatable')
                if step['fidelity'] in fidelities:
                    reasons.append('fidelity:' + step['fidelity'])
                if missing:
                    if count == 0 and reported is not None and reported > 0:
                        reasons.append('zero_count_with_reported_hits')
                    if count == 0 and other_count is not None and other_count > 0:
                        reasons.append('zero_count_with_other_translator_hits')
                    if count is not None and reported is not None and reported > 0 and count / reported < 0.5:
                        reasons.append('reported_hits_ratio_below_0.5')
                else:
                    if count is not None and reported is not None and reported > 0 and count / reported > 2:
                        reasons.append('reported_hits_ratio_above_2')
                    if count is not None and other_count is not None and other_count < count / 2:
                        reasons.append('other_translator_count_below_half')
                for reason in reasons:
                    evidence = dict(step=number, direction=direction, reason=reason)
                    if len(units) > 1:
                        evidence.update(strategy_index=uid[1], segment=uid[2])
                    if evidence not in uncertain_steps:
                        uncertain_steps.append(evidence)
    category = ('not_in_pubmed' if not exists else 'entered_after_cutoff' if not within else
                'retrieved_by_other_translator' if pmid in other_retrieved else
                'translation_uncertain' if uncertain_steps else 'not_retrieved_by_strategy')
    return category, blocks, uncertain_steps


def blocking_summary(missed):
    counts = Counter(
        key
        for miss in missed
        for key in {(b['strategy_index'], b['segment'], b['step'], b['source'], b['how'])
                    for b in miss['blocking_steps']}
    )
    return [dict(strategy_index=key[0], segment=key[1], step=key[2], source=key[3],
                 how=key[4], n_missed=count)
            for key, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def fingerprint(path):
    # Relative to the data root so a committed report carries no machine-specific path.
    try:
        shown = Path(path).resolve().relative_to(data_root().resolve()).as_posix()
    except ValueError:
        shown = Path(path).name
    return dict(path=shown, sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None)


def report(tier, work, names, reports_dir=None):
    if not 1 <= len(names) <= 2 or len(set(names)) != len(names):
        raise ValueError('expected one or two distinct translators')
    for name in names:
        runner.translator_name(name)
    paths = tier_paths(tier)
    reports_dir = reports_dir or paths['reports']
    reviews = c.read_jsonl(work / 'reviews.jsonl')
    strategies = c.read_jsonl(work / 'strategies.jsonl')
    strategy_map = {(s['pmcid'], s['strategy_index']): s for s in strategies}
    review_map = {r['pmcid']: r for r in reviews}
    gold_path = paths['gold'] / 'task2_search_screen.jsonl'
    gold = {r['pmcid']: r for r in c.read_jsonl(gold_path)}
    translations, runs, problems, references = {}, {}, {}, {}
    for name in names:
        translation_path = work / 'translations' / f'{name}.jsonl'
        run_path = work / 'runs' / f'{name}.jsonl'
        translations[name] = {runner.unit_id(r): r for r in runner.optional_rows(translation_path) if r['tier'] == tier}
        raw_runs = runner.optional_rows(run_path)
        compacted = runner.compact(raw_runs)
        runs[name] = {}
        for uid, row in translations[name].items():
            strategy = strategy_map.get((row['pmcid'], row['strategy_index']))
            review = review_map.get(row['pmcid'])
            if strategy is None or review is None:
                continue
            key = runner.run_key(runner.identity(row, name, strategy, review['included_pmids']))
            if key in compacted:
                runs[name][uid] = compacted[key]
        problem_paths = [work / 'translations' / f'{name}{suffix}.jsonl' for suffix in ('-failures', '-problems')]
        if name.startswith('model-'):
            problem_paths.append(work / 'translations/model-prompt-problems.jsonl')
        problems[name] = {runner.unit_id(r): r for p in problem_paths for r in runner.optional_rows(p)}
        references[name] = dict(translation=fingerprint(translation_path), run=fingerprint(run_path),
                                run_rows=len(raw_runs), compacted_run_rows=len(compacted),
                                current_run_rows=len(runs[name]), problems=[fingerprint(p) for p in problem_paths])
    checks = line_checks(translations, runs, names)
    for check in checks:
        check['tier'] = tier
    c.write_jsonl(work / 'line_checks.jsonl', checks)
    output = []
    for review in sorted(reviews, key=lambda r: r['pmcid']):
        if review['tier'] != tier:
            continue
        pmcid = review['pmcid']
        selected = [s for s in strategies if s['pmcid'] == pmcid and s['tier'] == tier]
        expected, structure, unknown = [], [], False
        for strategy in selected:
            try:
                segments = c.segment_strategy(strategy['lines'])
                error = None
                unknown |= (len(segments) > 1 and strategy['dialect'] != 'pubmed'
                            and not any(c.NUMBERED.match(line) for line in strategy['lines']))
            except (ValueError, AssertionError, TypeError) as exc:
                segments, error = [dict(segment=0, steps=[], annotations=[], notes=[])], type(exc).__name__
            for segment in segments:
                expected.append((pmcid, strategy['strategy_index'], segment['segment']))
            structure.append(dict(strategy_index=strategy['strategy_index'], database=strategy['database'],
                                  dialect=strategy['dialect'], cutoff_date=strategy['cutoff_date'],
                                  segmentation_error=error, segments=[dict(segment=s['segment'],
                                  n_steps=len(s['steps']), notes=s['notes']) for s in segments]))
        row = dict(pmcid=pmcid, tier=tier, status=review['status'], reason=review.get('reason'),
                   cutoff_date=selected[0]['cutoff_date'] if selected else None,
                   n_included_pmids=len(set(review['included_pmids'])),
                   included_without_pmid=review['included_without_pmid'], strategies=structure, translators={})
        included = set(review['included_pmids'])
        all_studies = {s for p in included for s in study_ids(review, p)}
        unit_runs = {}
        for name in names:
            missing, ok = [], {}
            for uid in expected:
                translation, run = translations[name].get(uid), runs[name].get(uid)
                issue = None
                if translation is None:
                    issue = 'untranslatable' if uid in problems[name] else 'missing_translation'
                elif run is None:
                    issue = 'missing_run'
                elif run['status'] != 'ok':
                    issue = 'failed'
                if issue:
                    missing.append(dict(strategy_index=uid[1], segment=uid[2], reason=issue,
                                        detail=problems[name].get(uid, {}).get('status')))
                else:
                    ok[uid] = run
            complete = review['status'] == 'selected' and bool(expected) and not missing
            retrieved = set().union(*(set(r['retrieved']) for r in ok.values())) & included
            found = {s for p in retrieved for s in study_ids(review, p)}
            eligible = complete and not unknown
            unit_runs[name] = ok
            row['translators'][name] = dict(complete=complete, status='combination_unknown' if unknown else
                'complete' if complete else 'excluded' if review['status'] != 'selected' else 'incomplete',
                missing_units=missing, retrieved=sorted(retrieved), retrieved_n=len(retrieved) if complete else None,
                pmid_recall=fraction(len(retrieved), len(included)) if eligible else None,
                n_studies=len(all_studies), studies_found=len(found) if eligible else None,
                study_recall=fraction(len(found), len(all_studies)) if eligible else None, missed=[], blocking_summary=[],
                units=[dict(strategy_index=uid[1], segment=uid[2], status=r['status'],
                            final_count=r['final_count'], included=r['included'], retrieved=r['retrieved'],
                            pmid_recall=None if unknown else fraction(len(r['retrieved']), r['included']))
                       for uid, r in ok.items()])
        if review['status'] == 'selected':
            row['status'] = 'combination_unknown' if unknown else ('complete' if all(
                t['complete'] for t in row['translators'].values()) else 'incomplete')
            row['reason'] = 'combination_unknown' if unknown else None
        for name in names:
            result = row['translators'][name]
            if not result['complete'] or unknown:
                continue
            other = set()
            other_units = {}
            if len(names) == 2:
                other_name = next(n for n in names if n != name)
                other_result = row['translators'][other_name]
                other_units = unit_runs[other_name]
                if other_result['complete']:
                    other = set(other_result['retrieved'])
            for pmid in sorted(included - set(result['retrieved'])):
                category, blocks, uncertain_steps = classify(pmid, unit_runs[name], translations[name], other, other_units)
                result['missed'].append(dict(pmid=pmid, study_id=study_ids(review, pmid), category=category,
                    provenance=gold.get(pmcid, {}).get('pmid_provenance', {}).get(pmid, 'embedded'),
                    blocking_steps=blocks, uncertain_steps=uncertain_steps))
            result['blocking_summary'] = blocking_summary(result['missed'])
        output.append(row)
    summary = dict(tier=tier, translators={}, combination_unknown=[r['pmcid'] for r in output if r['status'] == 'combination_unknown'],
                   reference=dict(gold=[fingerprint(paths['gold'] / filename) for filename in
                                        ('task1_protocol.jsonl', 'task2_search_screen.jsonl')],
                                  cutoff_source=fingerprint(paths['reports'] / 'medline_last_search_date.jsonl'),
                                  reviews=fingerprint(work / 'reviews.jsonl'), strategies=fingerprint(work / 'strategies.jsonl'),
                                  translators=references))
    for name in names:
        eligible = [r for r in output if r['translators'][name]['pmid_recall'] is not None]
        values = [r['translators'][name] for r in eligible]
        categories, cross = Counter(), defaultdict(Counter)
        for value in values:
            for miss in value['missed']:
                categories[miss['category']] += 1
                cross[miss['category']]['embedded' if miss['provenance'] == 'embedded' else 'machine-resolved'] += 1
        excluded = Counter(r['reason'] for r in output if r['status'] in ('excluded', 'combination_unknown'))
        reason_counts = Counter(reason for check in checks if name in check['flagged_translators']
                                for reason in check['reasons'] if ':' not in reason or reason.startswith(name + ':'))
        summary['translators'][name] = dict(n_reviews_complete=len(eligible),
            n_reviews_incomplete=sum(r['status'] not in ('excluded', 'combination_unknown') and
                                     not r['translators'][name]['complete'] for r in output),
            n_reviews_excluded=sum(excluded.values()), excluded_by_reason=dict(excluded),
            pmid_micro_recall=fraction(sum(v['retrieved_n'] for v in values), sum(r['n_included_pmids'] for r in eligible)),
            pmid_macro_recall=fraction(sum(v['pmid_recall'] for v in values), len(values)),
            study_micro_recall=fraction(sum(v['studies_found'] for v in values), sum(v['n_studies'] for v in values)),
            study_macro_recall=fraction(sum(v['study_recall'] for v in values), len(values)),
            reviews_100_percent=[r['pmcid'] for r in eligible if r['translators'][name]['pmid_recall'] == 1],
            missed_by_category=dict(categories), missed_by_category_provenance={k: dict(v) for k, v in cross.items()},
            line_checks_by_reason=dict(reason_counts),
            count_errors_by_class=dict(Counter(step['count_error'] for run in runs[name].values()
                for step in run.get('steps', []) if step.get('count_error'))))
    c.write_jsonl(reports_dir / 'pubmed_search_recall.jsonl', output)
    c.atomic_text(reports_dir / 'pubmed_search_recall_summary.json', json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return output, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    c.arguments(parser)
    parser.add_argument('--translators', required=True)
    parser.add_argument('--reports-dir', type=Path)
    args = parser.parse_args(argv)
    names = args.translators.split(',')
    for tier, work in c.work_dirs(args):
        destination = args.reports_dir / tier if args.reports_dir and args.tier == 'all' else args.reports_dir
        report(tier, work, names, destination)


if __name__ == '__main__':
    main()
