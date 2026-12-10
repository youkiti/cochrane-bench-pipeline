#!/usr/bin/env python
"""Independent regex extractor for the latest MEDLINE/PubMed search date, plus
a checker that compares it against the Sonnet read-through.

Ported (algorithm unchanged) from the one-off scratch script
``medline_dates.py``'s ``regex_extract``/``latest``/``same_date``/``main`` --
kept only as a local, gitignored backup under
``data/audit/medline_search_dates/session_2026-09-14/`` on the owner's
machine, not a file in this repo (see ``common.py``'s module docstring for
the same note). This is a deliberately frozen INDEPENDENT check on the
Sonnet reads -- it has known recall gaps (e.g. it misses a date given in a
sentence that never names MEDLINE/PubMed) that are intentional, not bugs to
fix here.

Usage (from the repo root, worktree or main checkout, with ``PYTHONPATH=src``
and ``COCHRANE_BENCH_DATA_ROOT`` set as needed -- see README.md)::

    python scripts/medline_search_dates/regex_compare.py --tier cc-by
    python scripts/medline_search_dates/regex_compare.py --tier cc-by PMC1234567 PMC7654321

Writes ``<work-dir>/regex/<PMCID>.json`` for every review processed, and
``<work-dir>/compare_<tier>.jsonl`` summarizing agreement with the Sonnet read
for that tier (rows found under ``<sonnet-dir>/<tier>/<PMCID>.json``).
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from cochrane_bench.paths import VALID_TIERS, data_root  # noqa: E402

MEDLINE_RE = re.compile(r"MEDLINE|PubMed", re.I)
DATE_NOTE_RE = re.compile(
    r"(?:search(?:es)?\s+(?:run|date|conducted|performed)|date\s+(?:last\s+)?(?:searched|of\s+search|run))",
    re.I,
)


def regex_extract(srcs: dict[str, list[str]]) -> list[dict]:
    cands = []
    for name, lines in srcs.items():
        for i, line in enumerate(lines):
            # Rule A: a sentence naming MEDLINE/PubMed and a date. A line ending in ':'
            # is joined with the list that follows it ("We searched ... on <date>:").
            ctx = line
            if line.endswith(":"):
                ctx = " ".join(lines[i:i + 15])
            for sent in re.split(r"(?<=[.;])\s+(?=[A-Z])", ctx):
                if MEDLINE_RE.search(sent) and len(sent) < 1500:
                    for d, p in c.parse_dates(sent):
                        cands.append({"date": d, "precision": p, "rule": "sentence", "source_file": name, "context": sent[:300]})
            # Rule B: a short MEDLINE heading followed by a "date searched" note.
            if MEDLINE_RE.search(line) and len(line) < 200:
                for nxt in lines[i + 1:i + 6]:
                    if DATE_NOTE_RE.search(nxt):
                        for d, p in c.parse_dates(nxt):
                            cands.append({"date": d, "precision": p, "rule": "heading_note", "source_file": name, "context": f"{line} || {nxt}"[:300]})
                        break
    return cands


def latest(cands: list[dict]) -> dict | None:
    # "2022-06" sorts as "2022-06-00" so a day-precision date in the same month wins.
    return max(cands, key=lambda cand: (cand["date"] + ("-00" if cand["precision"] == 2 else ""), cand["precision"])) if cands else None


def same_date(a: str | None, b: str | None) -> str:
    if not a or not b:
        return "missing"
    if a == b:
        return "exact"
    return "prefix" if a.startswith(b) or b.startswith(a) else "differ"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", required=True, choices=VALID_TIERS)
    ap.add_argument("pmcids", nargs="*", help="PMCIDs to process; default: every <sonnet-dir>/<tier>/PMC*.json")
    ap.add_argument("--sonnet-dir", type=Path, default=data_root() / "data" / "audit" / "medline_search_dates" / "sonnet")
    ap.add_argument("--work-dir", type=Path, default=data_root() / "data" / "audit" / "medline_search_dates")
    args = ap.parse_args(argv)

    tier = args.tier
    sonnet_tier_dir = args.sonnet_dir / tier
    if not args.pmcids:
        # No explicit PMCIDs given -- the review list comes from the Sonnet
        # dir itself, so an empty/missing dir would otherwise silently
        # produce a zero-row compare_<tier>.jsonl (see common.require_pmc_inputs).
        c.require_pmc_inputs(args.sonnet_dir, [tier])
    ids = args.pmcids or sorted(p.stem for p in sonnet_tier_dir.glob("PMC*.json"))
    (args.work_dir / "regex").mkdir(parents=True, exist_ok=True)
    rows = []
    for pmcid in ids:
        srcs = c.review_sources(tier, pmcid)
        cands = regex_extract(srcs)
        best = latest(cands)
        (args.work_dir / "regex" / f"{pmcid}.json").write_text(
            json.dumps({"pmcid": pmcid, "latest": best, "candidates": cands}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        row = {"pmcid": pmcid, "regex_date": best and best["date"], "regex_context": best and best["context"]}
        sp = sonnet_tier_dir / f"{pmcid}.json"
        if sp.exists():
            s = json.loads(sp.read_text(encoding="utf-8"))
            quote = c.norm(html.unescape(s.get("quote") or ""))
            joined = {k: c.norm(" ".join(v)) for k, v in srcs.items()}
            row.update(
                sonnet_status=s.get("status"), sonnet_date=s.get("medline_last_search_date"), sonnet_quote=s.get("quote"),
                quote_found=bool(quote) and any(quote in t for t in joined.values()),
                quote_has_date=bool(quote) and any(d.startswith(s.get("medline_last_search_date") or "\0") or (s.get("medline_last_search_date") or "\0").startswith(d) for d, _ in c.parse_dates(quote)),
                sonnet_date_among_regex=any(same_date(cand["date"], s.get("medline_last_search_date")) != "differ" for cand in cands) if s.get("medline_last_search_date") else None,
                agreement=same_date(s.get("medline_last_search_date"), best and best["date"]),
            )
            if s.get("status") != "found" and not best:
                row["agreement"] = "both_none"
        rows.append(row)
        print(pmcid, row.get("agreement"), row.get("sonnet_date"), row["regex_date"], "quote_ok" if row.get("quote_found") else "QUOTE_MISSING", flush=True)
    with open(args.work_dir / f"compare_{tier}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    agree = sum(r.get("agreement") in ("exact", "both_none") for r in rows)
    print(f"[{tier}] reviews={len(rows)} agree={agree} disagree_or_partial={len(rows) - agree} "
          f"quote_missing={sum(r.get('quote_found') is False and bool(r.get('sonnet_quote')) for r in rows)}")


if __name__ == "__main__":
    main()
