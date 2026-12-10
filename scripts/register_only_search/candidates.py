#!/usr/bin/env python
"""Emit register-only search reader prompts for Task 1 gold candidates."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import register_common as c  # noqa: E402
from cochrane_bench.paths import data_root, resolve_tiers  # noqa: E402


def reader_prompt(pmcid: str, source: str) -> str:
    return f"""Determine whether {pmcid} has a register-only search.

{c.DEFINITION}

Answer only from the source text below. Do not read other files.
Return one JSON object, no code fences, with exactly these fields:
{{"pmcid": "{pmcid}", "register_only": bool, "registers": [str], "other_sources": [str], "quote": str, "note": str}}
Use JSON true/false for register_only. List the study registers in registers
and any accompanying sources in other_sources. Copy quote verbatim from the
source text: the sentence(s) stating what was searched. Explain the decision
in note, including any printed MEDLINE/PubMed strategy.

SOURCE TEXT
{source}
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier", choices=("cc-by", "cc-by-nc", "all"), default="all")
    ap.add_argument("--work-dir", type=Path, default=data_root() / "data/audit/register_only_search")
    args = ap.parse_args(argv)
    prepared = []
    for tier in resolve_tiers(args.tier):
        rows, prompts = [], []
        for gold in c.gold_rows(tier):
            if not c.is_candidate(gold):
                continue
            pmcid = gold["pmcid"]
            prompt = reader_prompt(pmcid, c.source_text(tier, pmcid))
            path = args.work_dir / tier / "prompts" / f"{pmcid}.txt"
            if path.exists() and path.read_text(encoding="utf-8") != prompt:
                raise SystemExit(f"{path}: refusing to overwrite a prompt whose content differs")
            prompts.append((path, prompt))
            rows.append({"pmcid": pmcid, "gold_strategy_names": c.strategy_names(gold)})
        prepared.append((tier, rows, prompts))
    for tier, rows, prompts in prepared:
        for path, prompt in prompts:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with path.open("x", encoding="utf-8") as stream:
                    stream.write(prompt)
        c.write_jsonl(args.work_dir / tier / "candidates.jsonl", rows)
        print(f"[{tier}] candidates={len(rows)}")


if __name__ == "__main__":
    main()
