#!/usr/bin/env python
"""Select named MEDLINE/PubMed strategies and the review recall population."""
from __future__ import annotations

import argparse
import calendar
import datetime
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_common as c
from cochrane_bench.paths import tier_paths


# Core CCMD searches maintain the register rather than search for the review.
REGISTER_MAINTENANCE_STRATEGIES = {('PMC8094402', 0), ('PMC11075124', 3)}


def cutoff(value):
    if not value:
        return None, None
    if re.fullmatch(r'\d{4}-\d{2}', value):
        year, month = map(int, value.split('-'))
        return f'{value}-{calendar.monthrange(year, month)[1]:02}', 'month_end'
    return datetime.date.fromisoformat(value).isoformat(), 'day'


def select(tier, task1, task2, dates):
    task2 = {r['pmcid']: r for r in task2}
    dates = {r['pmcid']: r for r in dates}
    strategies, reviews = [], []
    for gold in sorted(task1, key=lambda r: r['pmcid']):
        pmcid = gold['pmcid']
        if pmcid not in task2:
            continue
        included = task2[pmcid]
        pmids = sorted(set(included['included_pmids']))
        names = [s['database'] for s in gold['search_strategies']]
        matching, notes = [], []
        for index, strategy in enumerate(gold['search_strategies']):
            if (pmcid, index) in REGISTER_MAINTENANCE_STRATEGIES:
                notes.append(f'strategy {index}: register-maintenance strategy excluded (owner decision 2026-10-01)')
                continue
            if re.search(r'medline|pubmed', strategy['database'], re.I):
                if any(line.strip() for line in strategy['lines']):
                    matching.append((index, strategy))
                else:
                    notes.append(f'strategy {index}: empty MEDLINE-named strategy excluded')
        date, basis = cutoff(dates.get(pmcid, {}).get('medline_last_incorporated_search_date'))
        reason = ('no_medline_named_strategy' if not matching else 'no_cutoff_date' if not date
                  else 'no_included_pmids' if not pmids else None)
        row = dict(pmcid=pmcid, tier=tier, status='excluded' if reason else 'selected',
                   reason=reason, gold_strategy_names=names, n_selected_strategies=0,
                   included_pmids=pmids,
                   pmid_to_study_id={p: included.get('pmid_to_study_id', {})[p] for p in pmids
                                     if p in included.get('pmid_to_study_id', {})},
                   included_without_pmid=len(included.get('included_without_pmid', [])), exclusion_notes=notes)
        if not reason:
            for index, strategy in matching:
                strategies.append(dict(pmcid=pmcid, tier=tier, strategy_index=index,
                                       database=strategy['database'], lines=strategy['lines'],
                                       dialect=c.detect_dialect(strategy['lines']),
                                       cutoff_date=date, cutoff_basis=basis))
            row['n_selected_strategies'] = len(matching)
        reviews.append(row)
    return strategies, reviews


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    c.arguments(parser)
    args = parser.parse_args(argv)
    for tier, work in c.work_dirs(args):
        paths = tier_paths(tier)
        date_path = paths['reports'] / 'medline_last_search_date.jsonl'
        if not date_path.is_file() or date_path.stat().st_size == 0:
            raise SystemExit(f'{date_path} not found or empty -- refusing to write output')
        strategies, reviews = select(tier, c.read_jsonl(paths['gold'] / 'task1_protocol.jsonl'),
                                     c.read_jsonl(paths['gold'] / 'task2_search_screen.jsonl'),
                                     c.read_jsonl(date_path))
        c.write_jsonl(work / 'strategies.jsonl', strategies)
        c.write_jsonl(work / 'reviews.jsonl', reviews)
        print(f'[{tier}] status={dict(Counter(r["status"] for r in reviews))} '
              f'reason={dict(Counter(r["reason"] for r in reviews if r["reason"]))} strategies={len(strategies)}')
        if not strategies:
            print(f'[{tier}] 0 selected')


if __name__ == '__main__':
    main()
