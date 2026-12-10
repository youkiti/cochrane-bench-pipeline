#!/usr/bin/env python
"""Sweeps needed to apply the owner's 2nd round of decisions across BOTH tiers:
1. unincorporated update searches (need medline_last_incorporated_search_date)
2. register / living-database sourced dates (date_kind -> register_search)
3. Sonnet rows that counted an errata / related-SR / unpublished-publication check
4. candidate register search dates for the P&C register-only reviews

Ported (algorithm unchanged) from the one-off scratch script ``sweep.py`` --
kept only as a local, gitignored backup under
``data/audit/medline_search_dates/session_2026-09-14/`` on the owner's
machine, not a file in this repo (see ``common.py``'s module docstring for
the same note).

Usage (from the repo root, with ``PYTHONPATH=src`` and
``COCHRANE_BENCH_DATA_ROOT`` set as needed -- see README.md)::

    python scripts/medline_search_dates/sweep.py
    python scripts/medline_search_dates/sweep.py --tier cc-by

Writes ``<work-dir>/sweep.txt`` and prints a per-bucket count.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from cochrane_bench.paths import data_root, resolve_tiers  # noqa: E402

UNINC = re.compile(r"not (?:yet )?(?:been )?(?:fully )?incorporated|awaiting classification|will (?:be )?(?:assess|incorporat)\w*[^.]{0,60}(?:next|future) update|yet to be (?:assessed|incorporated)|not (?:yet )?(?:been )?(?:fully )?(?:assessed|screened|included)[^.]{0,40}(?:update|search)", re.I)
SEARCHY = re.compile(r"search|updat|re-?ran|rerun|top-?up", re.I)
REG_KW = re.compile(r"Study Register|Specialised Register|Specialized Register|Trials Register|Living Evidence|living search database|Bern|L·OVE|L\.OVE|COAP|CCSR|register", re.I)
SUPP_KW = re.compile(r"errat|retract|Retraction Watch|systematic reviews|similar articles|alert|top-?up|unpublished|informal|linked to", re.I)
PC = {"PMC10061553", "PMC11005019", "PMC11082932", "PMC5449575", "PMC6388086", "PMC6953206"}
MON = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default="all", help="cc-by | cc-by-nc | all (default: all)")
    ap.add_argument("--sonnet-dir", type=Path, default=data_root() / "data" / "audit" / "medline_search_dates" / "sonnet")
    ap.add_argument("--work-dir", type=Path, default=data_root() / "data" / "audit" / "medline_search_dates")
    args = ap.parse_args(argv)

    tiers = resolve_tiers(args.tier)
    c.require_pmc_inputs(args.sonnet_dir, tiers)

    report = []
    for tier in tiers:
        for f in sorted((args.sonnet_dir / tier).glob("PMC*.json")):
            s = json.loads(f.read_text(encoding="utf-8"))
            p = s["pmcid"]
            srcs = c.review_sources(tier, p)
            text = " ".join(" ".join(v) for v in srcs.values())
            sents = re.split(r"(?<=[.;])\s+(?=[A-Z])", text)
            hits = [x for x in sents if UNINC.search(x) and SEARCHY.search(x) and len(x) < 600]
            # keep only sentences that also mention a date or update search wording
            hits = [x for x in hits if re.search(rf"{MON}|(?:19|20)\d\d|update|re-?ran|rerun|top-?up", x, re.I)]
            if hits:
                report.append(f"[UNINC] {tier} {p} answer={s.get('medline_last_search_date')}\n" + "\n".join(f"    - {h[:400]}" for h in dict.fromkeys(hits)))
            blob = f"{s.get('quote') or ''} || {s.get('notes') or ''}"
            if REG_KW.search(blob) and s.get("medline_last_search_date"):
                report.append(f"[REG] {tier} {p} {s.get('medline_last_search_date')} {s.get('date_kind')} | Q: {(s.get('quote') or '')[:200]} | N: {(s.get('notes') or '')[:350]}")
            if SUPP_KW.search(s.get("notes") or ""):
                report.append(f"[SUPP] {tier} {p} {s.get('medline_last_search_date')} | N: {(s.get('notes') or '')[:500]}")
            if p in PC:
                ds = [x for x in sents if re.search(r"Register|Information Specialist", x) and re.search(rf"\d{{1,2}} {MON} (?:19|20)\d\d", x) and len(x) < 500]
                report.append(f"[PC] {tier} {p}\n" + "\n".join(f"    - {x[:450]}" for x in dict.fromkeys(ds)))

    (args.work_dir / "sweep.txt").write_text("\n".join(report), encoding="utf-8")
    print(Counter(r.split("]")[0] + "]" for r in report))


if __name__ == "__main__":
    main()
