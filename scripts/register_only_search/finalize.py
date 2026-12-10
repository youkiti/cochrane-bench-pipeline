#!/usr/bin/env python
"""Combine two verified readers and owner overrides outside Task 1 gold."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import register_common as c  # noqa: E402
from cochrane_bench.corrections_data import load_list
from cochrane_bench.paths import data_root, resolve_tiers  # noqa: E402

def overrides(tier) -> dict[str, dict]:
    return {entry["pmcid"]: entry["value"] for entry in load_list("register_only_overrides", tier=tier)}


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def read_answer(path: Path, pmcid: str, source: str) -> dict | None:
    try:
        row = json.loads(path.read_text(encoding="utf-8"),
                         object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (FileNotFoundError, UnicodeError, ValueError):
        return None
    fields = {"pmcid", "register_only", "registers", "other_sources", "quote", "note"}
    if not isinstance(row, dict) or set(row) != fields:
        return None
    if row["pmcid"] != pmcid or type(row["register_only"]) is not bool:
        return None
    if not all(isinstance(row[key], str) for key in ("quote", "note")):
        return None
    if not all(isinstance(row[key], list) and all(isinstance(s, str) for s in row[key])
               for key in ("registers", "other_sources")):
        return None
    return row if c.verified(row["quote"], source) else None


def build_tier(tier: str, work_dir: Path, reader_a: str, reader_b: str) -> list[dict]:
    rows = []
    review_overrides = overrides(tier)
    for gold in c.gold_rows(tier):
        pmcid = gold["pmcid"]
        row = dict(pmcid=pmcid, tier=tier, register_only=False, status="not_candidate",
                   basis="gold has a MEDLINE/PubMed strategy", registers=[], other_sources=[],
                   quote="", readers={reader_a: None, reader_b: None})
        source = None
        if c.is_candidate(gold):
            source = c.source_text(tier, pmcid)
            a, b = [read_answer(work_dir / tier / label / f"{pmcid}.json", pmcid, source)
                    for label in (reader_a, reader_b)]
            row["readers"] = {label: answer["register_only"] if answer else None
                              for label, answer in ((reader_a, a), (reader_b, b))}
            if a is not None and b is not None and a["register_only"] == b["register_only"]:
                row.update(register_only=a["register_only"], status="agreed",
                           basis="two readers agree with verified quotes",
                           **{key: a[key] for key in ("quote", "registers", "other_sources")})
            else:
                row.update(register_only=None, status="needs_owner",
                           basis="readers disagree or a reader answer is missing, malformed, or unverified")
        if pmcid in review_overrides:
            override = review_overrides[pmcid]
            if type(override.get("register_only")) is not bool or not isinstance(override.get("adjudication"), str):
                raise SystemExit(f"{pmcid}: invalid override")
            if "quote" in override:
                quote = override["quote"]
                if source is None:
                    source = c.source_text(tier, pmcid)
                if not isinstance(quote, str) or not c.verified(quote, source):
                    raise SystemExit(f"{pmcid}: override quote does not verify")
                row["quote"] = quote
            row.update(register_only=override["register_only"], status="adjudicated",
                       basis=override["adjudication"])
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier", choices=("cc-by", "cc-by-nc", "all"), default="all")
    ap.add_argument("--reader-a", required=True)
    ap.add_argument("--reader-b", required=True)
    ap.add_argument("--work-dir", type=Path, default=data_root() / "data/audit/register_only_search")
    ap.add_argument("--out-dir", type=Path, default=data_root() / "reports")
    args = ap.parse_args(argv)
    for label in (args.reader_a, args.reader_b):
        if not label or label in (".", "..") or "/" in label or "\\" in label or ":" in label:
            ap.error("reader labels must be single directory names")
    if args.reader_a == args.reader_b:
        ap.error("two distinct reader labels are required")
    prepared = [(tier, build_tier(tier, args.work_dir, args.reader_a, args.reader_b))
                for tier in resolve_tiers(args.tier)]
    for tier, rows in prepared:
        c.write_jsonl(args.out_dir / tier / "register_only_search.jsonl", rows)
        print(f"[{tier}] status={dict(Counter(r['status'] for r in rows))} "
              f"value={dict(Counter(r['register_only'] for r in rows))}")
        print(f"[{tier}] needs_owner: {[r['pmcid'] for r in rows if r['status'] == 'needs_owner']}")


if __name__ == "__main__":
    main()
