#!/usr/bin/env python
"""Emit independent translation prompts and ingest validated model answers."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_common as c
from pubmed_query import PUBMED_OPERATORS, _tokens
from translate_rules import QUALITATIVE_FILTERS, normalize_unicode_dashes

INCOMPLETE_QUERY_MARKERS = re.compile(r'\w*PLACEHOLDER\w*|__[A-Za-z0-9]+__|\.\.\.|…|\b(?:TODO|TBD)\b', re.I)

GUIDANCE = '''Translate this MEDLINE/PubMed strategy into PubMed syntax, line by line.
Answer only from this text; do not open any other file. Return JSON only, no fences.
Fill query, fidelity, and notes in the fixed skeleton below. Do not change any
step, source, or reported_hits value. Annotations are context, not steps.
Other segments of this strategy exist and are translated separately; references
in this segment only point within this segment.
The right operand of NOT contributes its fidelity inverted: broader becomes
narrower, narrower becomes broader; exact, identity, approximate stay unchanged.

Use exp X/ -> "X"[mh], X/ -> "X"[mh:noexp], exp *X/ -> "X"[majr],
*X/ -> "X"[majr:noexp]. Expand standard MeSH qualifier abbreviations in
X/th or exp X/dt,tu (therapy, drug therapy, therapeutic use); OR multiple
qualifiers. Unknown qualifiers: drop the qualifier and mark broader.
Spell qualifier names with "and", never "&": "Insulin/administration and dosage"[mh].
MeSH qualifiers use full names: "Hip/surgery"[mh:noexp].
Measured on 2026-09-29: the two-letter form "Hip/su" returns 0 hits.
Floating .fs. maps to [sh].
Fields: .ti. [ti], .ab. [ab], .ti,ab./.ab,ti./.tw. [tiab],
.kw./.kf./.ot. [ot], .pt. [pt], .sh. [mh:noexp], .hw. [mh],
.rn./.nm. [nm], .jn./.jw. [ta], .au. [au]. .mp. (also the Ovid default)
maps approximately to [tw]; .af. approximately to [all]. Distribute group
suffixes to every term. Combine ti/ab with keyword fields by OR-ing [tiab]
and [ot] per term. Tag every term to avoid Automatic Term Mapping.
$ and * are unlimited truncation; $N -> * is broader.
Ovid ? matches zero or one character (including at the end of a word);
# matches exactly one character. Expand ? to the removed-character variant
and each of the 26 letters a-z; expand # to each of the 26 letters a-z.
OR the variants with the same field tags, applying trailing truncation to
every variant; fidelity exact unless truncation or field mapping changes it.
For multiple wildcards, expand the product. If a word exceeds 729 variants,
truncate at the first wildcard only if the stem has at least 4 characters
and mark broader; otherwise mark untranslatable with a note. Never emit a
truncation stem shorter than 4 characters from a wildcard.
Inside phrases and proximity operands, form the cartesian product of word
variants; count expanded proximity phrases against the 200-pair cap below.
A truncated non-final word is supported inside a quoted PubMed phrase:
measured on 2026-09-29, "electr* cigar*"[tiab] returned 6,693 hits and
PubMed translated it as the same phrase. Keep such phrases quoted rather
than splitting them into AND, except inside proximity, where the AND
fallback below still applies.
Ovid a adjN b -> "a b"[tiab:~(N-1)] (substitute the actual distance).
Plain adj/adj1 is a phrase. Proximity is supported only in ti, tiab, ad;
for unsupported fields (including ab), use AND and mark broader.
Measured on 2026-09-29: PubMed silently DROPS proximity when a phrase
contains a truncated word, treating "chronic dizz*"[tiab:~2] as a phrase,
which is narrower. Therefore use AND fallback, broader, whenever either
operand is truncated. Expand parenthesised OR operands into a cartesian
OR of proximity phrases only for untruncated operands and at most 200
pairs; otherwise use AND fallback. Join multi-word operands into the phrase.
Ovid Boolean precedence is parentheses then left-to-right; emit explicit
parentheses. Translate or/1-10, and/1,3,5, or/1-3,7 and numeric combinations
to #S<n> references. Never leave bare #<digits> (PubMed history keys).
Pure combinations and remove duplicates from N are identity.
limit N to english language -> #SN AND english[la]; humans -> humans[mh];
publication-type limits -> [pt]; {qualitative_guidance}
Remove every date restriction; a date-only step is date_limit with null query;
a limit/AND that applies a date restriction to an operand keeps the operand,
fidelity broader, note Date restriction removed; entry-date cutoff applied separately.
Keep non-date conditions in mixed limits. Date-limit null operands are dropped
in AND/OR and on the right of NOT, with fidelity broader and the date-removal note.
If a PubMed date restriction cannot be removed cleanly, keep it and note
Date restriction kept (could not remove cleanly).
MEDLINE use segment codes medall, mesz, prmz, ppez (and other known MEDLINE
segments) preserve the operand, identity. Non-MEDLINE segments such as
oemezd, emez, emczd, psyh, psyc are not_medline, query null. Emtree-only
.dq./.de. and Emtree headings in exclusively Embase segments must not be
silently translated as MeSH. If a null step is used in OR, drop it and mark
narrower; in AND, drop it and mark broader; on the right of NOT, drop NOT
and mark broader. No remaining operand -> untranslatable. Record propagation.
Keep PubMed tags as written, rewrite #N to #SN, remove Search:.
If the only imbalance is surplus trailing ')', remove exactly those characters,
mark approximate, and note Removed N surplus trailing ')'. Other mixed/unbalanced
parentheses are untranslatable. EBSCO MH "X+" -> "X"[mh],
MH "X" -> "X"[mh:noexp], MM -> major topic; TI/AB -> [ti]/[ab], TX or no
field -> [tw] approximately. Nn/Wn proximity uses broader AND fallback.
Rewrite S1 references to #S1. Unknown constructs: untranslatable rather
than guessing; broader when in doubt only with an explicit explanatory note.
Apply a parsed field attribute only to untagged terms/phrases: Title/Abstract
-> [tiab], Title -> [ti], All Fields -> [all], MeSH Terms -> [mh], Text Word
-> [tw]. Unknown field: leave unchanged and note. For filters, remove date
restrictions (including empty/placeholder date ranges), mark broader, and use
"Date restriction removed; entry-date cutoff applied separately". English or
English language -> AND english[la]; Humans -> AND humans[mh]; publication
types -> [pt]. Drop other filters, mark broader, and explain.
CIDG trailing ti, ab -> [tiab], MeSH -> [mh], pt -> [pt], tw -> [tw], kw -> [ot];
OR multiple fields per term, retain * truncation and bracketed PubMed tags.
No CIDG field means [tw], approximate. Numeric combinations refer to steps.
Drop Ovid [mp=...] annotations with a note. Every query null iff fidelity is
untranslatable, not_medline, or date_limit. Step numbers must be unique and ascending;
every reference must point to an earlier non-null query. final_step is the
last non-null step; note if not the last line. If no query is translatable,
use final_step null and explain; ingestion will list this as an invalid
answer needing resolution, because the execution schema requires a final query.
Fidelity: exact, broader, narrower, approximate, untranslatable, identity,
not_medline, or date_limit. Include notes for every approximation/unsupported construct.
'''
GUIDANCE = GUIDANCE.replace(
    '{qualitative_guidance}',
    '\n'.join(f'limit N to "qualitative ({label})" -> #SN AND ({query}); fidelity approximate.'
              for label, query in QUALITATIVE_FILTERS.items())
    + '\nOther unsupported limits are dropped with a broader note.')


def reject_incomplete_query(step):
    """Reject query markers absent from the source of the same step."""
    if step['query'] is not None:
        source = step['source'].casefold()
        for match in INCOMPLETE_QUERY_MARKERS.finditer(step['query']):
            if match[0].casefold() not in source:
                raise ValueError(f"step {step['step']}: incomplete query marker {match[0]!r}")


def quote_single_word_fields(query):
    """Quote plain tagged word tokens while preserving all other text and spacing."""
    pieces, end = [], 0
    previous = None
    for token, start, stop in _tokens(query):
        match = re.fullmatch(
            r'([^\s*"\[\]()]+)\[(ti|ab|tiab|tw|ot|title|title/abstract|text word)\]',
            token, re.I)
        if (match and (previous is None or previous in PUBMED_OPERATORS | {'('})
                and not re.fullmatch(r'#(?:S)?\d+', match[1], re.I)):
            pieces.extend((query[end:start], f'"{match[1]}"[{match[2]}]'))
            end = stop
        previous = token
    pieces.append(query[end:])
    return ''.join(pieces)


def prompt(strategy, segment):
    schema = {k: strategy[k] for k in ('pmcid', 'tier', 'strategy_index', 'database', 'dialect')}
    schema.update(translator='model:<label>', segment=segment['segment'],
                  steps=[dict(step=s['step'], source=s['source'], reported_hits=s['reported_hits'],
                              query=None, fidelity='', notes=list(s['notes'])) for s in segment['steps']],
                  final_step=None, notes=list(segment['notes']))
    return (GUIDANCE + '\nFixed JSON skeleton:\n' +
            json.dumps(schema, ensure_ascii=False, indent=2) +
            '\n\nParsed step bodies (translate these; preserve source and existing notes):\n' +
            json.dumps([{k: s[k] for k in ('step', 'body', 'field', 'filters') if k in s} for s in segment['steps']],
                       ensure_ascii=False, indent=2) +
            '\n\nAnnotations (context only, not steps):\n' +
            json.dumps(segment['annotations'], ensure_ascii=False, indent=2) +
            '\n\nFull strategy gold lines (context; translate only the skeleton):\n' +
            json.dumps(strategy['lines'], ensure_ascii=False, indent=2) + '\n')


def prepared_segments(strategies, problems):
    for strategy in strategies:
        try:
            segments = c.segment_strategy(strategy['lines'])
        except (ValueError, AssertionError, TypeError) as exc:
            problems.append(dict(pmcid=strategy['pmcid'], strategy_index=strategy['strategy_index'],
                                 segment=0, status='invalid', error=f'Segmentation failed: {exc}',
                                 gold_lines=strategy['lines']))
            continue
        for segment in segments:
            yield strategy, segment, segments


def emit(work, strategies):
    prepared, problems = [], []
    for strategy, segment, _ in prepared_segments(strategies, problems):
        path = work / 'model_prompts' / f"{strategy['pmcid']}__{strategy['strategy_index']}__{segment['segment']}.txt"
        text = prompt(strategy, segment)
        if path.exists() and path.read_text(encoding='utf-8') != text:
            raise SystemExit(f'{path}: refusing to overwrite a prompt whose content differs')
        prepared.append((path, text))
    for path, text in prepared:
        if not path.exists():
            c.atomic_text(path, text)
    c.write_jsonl(work / 'translations/model-prompt-problems.jsonl', problems)
    print(f'prompts={len(prepared)} segmentation_failures={len(problems)}')
    if problems:
        raise SystemExit(1)


def ingest(work, strategies, label, allow_missing=False):
    rows, problems = [], []
    quoted_steps = 0
    dash_steps = 0
    for strategy, segment, segments in prepared_segments(strategies, problems):
        path = work / 'model_answers' / label / f"{strategy['pmcid']}__{strategy['strategy_index']}__{segment['segment']}.json"
        try:
            text = path.read_text(encoding='utf-8').strip()
            if text.startswith('```'):
                match = re.fullmatch(r'```(?:json)?\s*\n?(.*?)\s*```', text, re.S | re.I)
                if not match:
                    raise ValueError('malformed code fence')
                text = match[1]
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError('answer must be a JSON object')
            for key in ('pmcid', 'strategy_index', 'tier', 'database', 'dialect'):
                if row.get(key) != strategy[key]:
                    raise ValueError(f'{key} mismatch')
            if row.get('segment') != segment['segment']:
                raise ValueError('segment mismatch')
            row['translator'] = f'model:{label}'
            steps = row.get('steps')
            if isinstance(steps, list) and steps and all(isinstance(s, dict) and 'source' not in s for s in steps):
                # An answer may omit the verbatim source lines (echoing long source text can be
                # refused by the model's output filter); restore them from the skeleton by step.
                if [s.get('step') for s in steps] != [s['step'] for s in segment['steps']]:
                    raise ValueError('step numbers differ from the skeleton')
                for step, base in zip(steps, segment['steps']):
                    step['source'], step['reported_hits'] = base['source'], base['reported_hits']
            c.check_sources(row, strategy, segments)
            c.validate_translation(row)
            for step in row['steps']:
                reject_incomplete_query(step)
            changed = 0
            dashes_changed = 0
            for step in row['steps']:
                if step['query'] is not None:
                    query = quote_single_word_fields(step['query'])
                    if query != step['query']:
                        step['query'] = query
                        step['notes'].append('Single-word field terms quoted at ingest')
                        changed += 1
                    query = normalize_unicode_dashes(step['query'])
                    if query != step['query']:
                        step['query'] = query
                        step['notes'].append('Unicode dashes normalised at ingest')
                        dashes_changed += 1
            c.validate_translation(row)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            problem = dict(pmcid=strategy['pmcid'], strategy_index=strategy['strategy_index'],
                           segment=segment['segment'], path=str(path),
                           status='missing' if isinstance(exc, FileNotFoundError) else 'invalid', error=str(exc))
            problems.append(problem)
            print(f"{path}: {problem['status']}: {exc}", flush=True)
        else:
            rows.append(row)
            quoted_steps += changed
            dash_steps += dashes_changed
        c.write_jsonl(work / 'translations' / f'model-{label}.jsonl', rows)
        c.write_jsonl(work / 'translations' / f'model-{label}-problems.jsonl', problems)
    c.write_jsonl(work / 'translations' / f'model-{label}.jsonl', rows)
    c.write_jsonl(work / 'translations' / f'model-{label}-problems.jsonl', problems)
    print(f'valid={len(rows)} missing={sum(p["status"] == "missing" for p in problems)} '
          f'invalid={sum(p["status"] == "invalid" for p in problems)} quoted_steps={quoted_steps} '
          f'dash_steps={dash_steps}')
    return bool(problems) and not allow_missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    c.arguments(commands.add_parser('emit'))
    ingest_parser = commands.add_parser('ingest')
    c.arguments(ingest_parser)
    ingest_parser.add_argument('--label', required=True)
    ingest_parser.add_argument('--allow-missing', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'ingest' and (not re.fullmatch(r'[A-Za-z0-9_.-]+', args.label) or args.label in ('.', '..')):
        parser.error('label must be a single safe path component')
    failed = False
    for tier, work in c.work_dirs(args):
        strategies = [s for s in c.read_jsonl(work / 'strategies.jsonl') if s['tier'] == tier]
        if args.command == 'emit':
            emit(work, strategies)
        else:
            failed |= ingest(work, strategies, args.label, args.allow_missing)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
