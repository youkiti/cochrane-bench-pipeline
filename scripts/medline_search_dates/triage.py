#!/usr/bin/env python
"""Triage disagreements between the Sonnet read and the regex check into
buckets so only the hard ones need human eyes.

Ported (algorithm unchanged) from the one-off scratch script
``triage_nc.py`` -- kept only as a local, gitignored backup under
``data/audit/medline_search_dates/session_2026-09-14/`` on the owner's
machine, not a file in this repo (see ``common.py``'s module docstring for
the same note) -- which hard-coded ``cc-by-nc``; here ``--tier`` selects
either tier.

Usage (from the repo root, with ``PYTHONPATH=src`` and
``COCHRANE_BENCH_DATA_ROOT`` set as needed -- see README.md; run
``regex_compare.py --tier <tier>`` first, this reads its output)::

    python scripts/medline_search_dates/triage.py --tier cc-by-nc

Writes ``<work-dir>/triage_<tier>.txt`` and prints bucket sizes.
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from cochrane_bench.paths import VALID_TIERS, data_root  # noqa: E402


def to_date(s):
    if not s:
        return None
    parts = [int(x) for x in s.split("-")]
    return dt.date(parts[0], parts[1] if len(parts) > 1 else 6, parts[2] if len(parts) > 2 else 15)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", required=True, choices=VALID_TIERS)
    ap.add_argument("--sonnet-dir", type=Path, default=data_root() / "data" / "audit" / "medline_search_dates" / "sonnet")
    ap.add_argument("--work-dir", type=Path, default=data_root() / "data" / "audit" / "medline_search_dates")
    args = ap.parse_args(argv)

    tier = args.tier
    work_dir = args.work_dir
    sonnet_tier_dir = args.sonnet_dir / tier
    compare_path = work_dir / f"compare_{tier}.jsonl"
    c.require_nonempty_file(compare_path, f"Run regex_compare.py --tier {tier} first.")
    rows = [json.loads(l) for l in open(compare_path, encoding="utf-8")]

    buckets = {
        "A_regex_none_medline_nearby": [], "A_regex_none_NO_medline_nearby": [], "B_close_same_event": [],
        "C_far": [], "D_quote_missing": [], "E_both_none": [],
    }
    detail = []
    for r in rows:
        if r.get("agreement") == "exact" and r.get("quote_found") is not False:
            continue
        p = r["pmcid"]
        s = json.loads((sonnet_tier_dir / f"{p}.json").read_text(encoding="utf-8"))
        rx = json.loads((work_dir / "regex" / f"{p}.json").read_text(encoding="utf-8"))
        srcs = c.review_sources(tier, p)
        q = c.norm(html.unescape(s.get("quote") or ""))
        window = ""
        for name, lines in srcs.items():
            t = c.norm(" ".join(lines))
            i = t.find(q) if q else -1
            if i >= 0:
                window = t[max(0, i - 1500): i + len(q) + 800]
                break
        if r.get("agreement") == "both_none":
            b = "E_both_none"
        elif r.get("quote_found") is False and s.get("quote"):
            b = "D_quote_missing"
        elif r.get("agreement") == "missing" and r.get("regex_date") is None:
            b = "A_regex_none_medline_nearby" if re.search(r"MEDLINE|PubMed", window, re.I) else "A_regex_none_NO_medline_nearby"
        else:
            a, cc = to_date(s.get("medline_last_search_date")), to_date(r.get("regex_date"))
            b = "B_close_same_event" if a and cc and abs((a - cc).days) <= 7 and r.get("sonnet_date_among_regex") else "C_far"
        buckets[b].append(p)
        if b in ("B_close_same_event",):
            continue
        lines = [f"{'=' * 90}", f"{p} [{b}] sonnet={s['status']} {s.get('medline_last_search_date')} {s.get('date_kind')} | regex={r.get('regex_date')}",
                 f"  QUOTE ({s.get('source_file')}): {(s.get('quote') or '')[:300]}",
                 f"  NOTES: {(s.get('notes') or '')[:900]}",
                 f"  ALL: {[(x.get('date'), (x.get('quote') or '')[:90]) for x in s.get('all_medline_dates') or []]}"]
        if b == "D_quote_missing":
            for name, ls in srcs.items():
                t = c.norm(" ".join(ls))
                sm = difflib.SequenceMatcher(None, t, q, autojunk=False)
                blk = max(sm.get_matching_blocks(), key=lambda x: x.size)
                if blk.size > 15:
                    st = max(0, blk.a - blk.b)
                    lines.append(f"  NEAREST {name}: {t[st:st + len(q) + 60]!r}")
        if b.startswith("A_"):
            lines.append(f"  WINDOW-TAIL: ...{window[-1100:]}")
        uniq = {}
        for cand in rx["candidates"]:
            uniq.setdefault(cand["date"], cand)
        for d in sorted(uniq, reverse=True)[:5]:
            lines.append(f"  RX {d} [{uniq[d]['rule']}] {uniq[d]['source_file'].split('/')[0]}: {uniq[d]['context'][:230]}")
        detail.append("\n".join(lines))

    (work_dir / f"triage_{tier}.txt").write_text("\n".join(detail), encoding="utf-8")
    for k, v in buckets.items():
        print(f"{k}: {len(v)} {v}")


if __name__ == "__main__":
    main()
