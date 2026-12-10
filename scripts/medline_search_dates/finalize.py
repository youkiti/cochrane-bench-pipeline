#!/usr/bin/env python
"""Final MEDLINE/PubMed last-search-date table for both tiers.

Applies the owner's decisions (2026-09-14, two rounds) and Claude's adjudication on top of
the Sonnet read-through, then re-verifies every quote against the review's own text.
Fields added on top of the Sonnet JSON:
  medline_last_incorporated_search_date / incorporated_quote  (owner decision round 2)
  needs_review  (internally contradictory review text, or unresolved)
  adjudication  (why the value differs from Sonnet's, or 'sonnet accepted')

Ported (OVERRIDES table and row logic unchanged) from the one-off scratch
script ``finalize_all.py`` -- kept only as a local, gitignored backup under
``data/audit/medline_search_dates/session_2026-09-14/`` on the owner's
machine, not a file in this repo (see ``common.py``'s module docstring for
the same note). This is the authoritative final builder for the pipeline
described in ``scripts/medline_search_dates/README.md``. Restructured only so
the CLI takes ``--tier``/``--sonnet-dir``/``--out-dir`` instead of hard-coded
paths, and so the per-review override/verify logic (``apply_row``) is a
standalone, independently testable function.

Usage (from the repo root, with ``PYTHONPATH=src`` and
``COCHRANE_BENCH_DATA_ROOT`` set as needed -- see README.md)::

    python scripts/medline_search_dates/finalize.py --tier all

Writes ``<out-dir>/<tier>/medline_last_search_date.jsonl`` for each tier and
prints a per-tier summary plus a list of any row whose quote failed
re-verification (``UNVERIFIED: none`` when every quote checks out).
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from cochrane_bench.corrections_data import load_list
from cochrane_bench.paths import data_root, resolve_tiers  # noqa: E402


def overrides(tier) -> dict[str, dict]:
    return {entry["pmcid"]: entry["value"]
            for entry in load_list("medline_search_date_overrides", tier=tier)}

_ROW_FIELDS = (
    "status", "medline_last_search_date", "date_kind", "database_label", "quote", "source_file", "quote_verified",
    "medline_last_incorporated_search_date", "incorporated_quote", "incorporated_quote_verified",
    "needs_review", "adjudication", "notes",
)


def quote_for(s: dict, date: str | None) -> str | None:
    for a in s.get("all_medline_dates") or []:
        if a.get("date") == date and a.get("quote"):
            return a["quote"]
    return None


def verified(srcs: dict[str, list[str]], q: str | None) -> bool:
    q = c.norm(html.unescape(q or ""))
    return bool(q) and any(q in c.norm(" ".join(v)) for v in srcs.values())


def apply_row(sonnet_row: dict, override: dict, srcs: dict[str, list[str]]) -> dict:
    """Apply one review's owner override on top of its Sonnet JSON and
    re-verify both quotes against ``srcs`` (that review's own text, from
    :func:`common.review_sources`). Pure aside from that lookup: same input
    always yields the same output. This is the per-review body of the
    original scratch builder's main loop (see this module's docstring),
    factored out so it can be exercised directly by tests without touching
    any file.
    """
    s = dict(sonnet_row)
    old_date = s.get("medline_last_search_date")
    s.update(override)
    if override.get("medline_last_search_date") and override["medline_last_search_date"] != old_date and "quote" not in override:
        s["quote"] = quote_for(s, override["medline_last_search_date"])
    if "medline_last_incorporated_search_date" not in override:
        s["medline_last_incorporated_search_date"] = s.get("medline_last_search_date")
        s["incorporated_quote"] = s.get("quote")
    elif "incorporated_quote" not in override:
        s["incorporated_quote"] = quote_for(s, s["medline_last_incorporated_search_date"])
    s.setdefault("adjudication", "sonnet accepted")
    s.setdefault("needs_review", False)
    s["quote_verified"] = verified(srcs, s.get("quote")) if s.get("medline_last_search_date") else None
    s["incorporated_quote_verified"] = verified(srcs, s.get("incorporated_quote")) if s.get("medline_last_incorporated_search_date") else None
    return s


def build_tier(tier: str, sonnet_dir: Path, root: Path | None = None) -> tuple[list[dict], list[str]]:
    """Build the final rows for one tier and return ``(rows, unverified_report_lines)``."""
    rows = []
    report = []
    review_overrides = overrides(tier)
    for f in sorted((sonnet_dir / tier).glob("PMC*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        p = s["pmcid"]
        override = review_overrides.get(p, {})
        srcs = c.review_sources(tier, p, root)
        s = apply_row(s, override, srcs)
        for k in ("quote_verified", "incorporated_quote_verified"):
            if s[k] is False:
                report.append(f"{tier} {p} {k}=False date={s.get('medline_last_search_date')}/{s.get('medline_last_incorporated_search_date')}")
        rows.append({"pmcid": p, "tier": tier, **{k: s.get(k) for k in _ROW_FIELDS}})
    return rows, report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default="all", help="cc-by | cc-by-nc | all (default: all)")
    ap.add_argument("--sonnet-dir", type=Path, default=data_root() / "data" / "audit" / "medline_search_dates" / "sonnet")
    # Matches how tier_paths()["reports"] resolves a tier's reports dir
    # (<data-root>/reports/<tier>) -- see paths.py and the report/build-gold
    # CLI commands (eval/quality.py's write_quality_reports).
    ap.add_argument("--out-dir", type=Path, default=data_root() / "reports")
    args = ap.parse_args(argv)

    tiers = resolve_tiers(args.tier)
    c.require_pmc_inputs(args.sonnet_dir, tiers)

    report = []
    for tier in tiers:
        rows, tier_report = build_tier(tier, args.sonnet_dir)
        report.extend(tier_report)
        out_path = args.out_dir / tier / "medline_last_search_date.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        dates = [r["medline_last_search_date"] or "" for r in rows]
        print(f"[{tier}] rows={len(rows)} status={dict(Counter(r['status'] for r in rows))} "
              f"date_kind={dict(Counter(r['date_kind'] for r in rows))} day={sum(len(d) == 10 for d in dates)} "
              f"month={sum(len(d) == 7 for d in dates)} year={sum(len(d) == 4 for d in dates)} "
              f"incorporated_differs={sum(r['medline_last_incorporated_search_date'] != r['medline_last_search_date'] for r in rows)} "
              f"needs_review={sum(r['needs_review'] for r in rows)} overridden={sum(r['adjudication'] != 'sonnet accepted' for r in rows)}")
    print("UNVERIFIED:", report or "none")


if __name__ == "__main__":
    main()
