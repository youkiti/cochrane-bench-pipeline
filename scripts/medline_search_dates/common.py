"""Shared text/date helpers for the MEDLINE/PubMed last-search-date audit
pipeline (see ``scripts/medline_search_dates/README.md``).

Ported verbatim (algorithm unchanged) from the one-off scratch script
``medline_dates.py`` -- kept only as a local, gitignored backup under
``data/audit/medline_search_dates/session_2026-09-14/`` on the owner's
machine, not a file in this repo. The only change from that script is where
source text comes from: instead of a hard-coded ``C:\\Users\\...\\Cochrane-bench``
repo path, review sources are resolved via
:func:`cochrane_bench.paths.tier_paths`, so this runs against whatever
``COCHRANE_BENCH_DATA_ROOT`` (or the default project root) points at.
"""
from __future__ import annotations

import datetime as dt
import html
import re
import unicodedata
from pathlib import Path

from cochrane_bench.paths import tier_paths

MONTHS = {
    m: i
    for i, ms in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
    for m in [ms]
}
MON = (
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
YEAR = r"((?:19|20)\d\d)"
DATE_PATTERNS = [
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{MON},?\s+{YEAR}\b", re.I), "dmy"),
    (re.compile(rf"\b{MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+{YEAR}\b", re.I), "mdy"),
    (re.compile(rf"\b{MON}\s+Week\s+\d\s+{YEAR}\b", re.I), "my"),
    (re.compile(rf"\b{MON},?\s+{YEAR}\b", re.I), "my"),
    (re.compile(r"\b((?:19|20)\d\d)-(\d\d)-(\d\d)\b"), "iso"),
    (re.compile(r"\b((?:19|20)\d\d)(\d\d)(\d\d)\b"), "iso"),  # Ovid <20230312>
]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace("\u2028", " ")
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    s = re.sub(r"[\u2018\u2019\u201a\u2032]", "'", s)
    s = re.sub(r"[\u201c\u201d\u201e\u2033]", '"', s)
    s = re.sub(r"\s+", " ", s).strip()
    # Tag stripping leaves layout-dependent spaces inside brackets / before punctuation.
    return re.sub(r"([(\[]) | (?=[)\],;:.])", r"\1", s)


def text_lines(raw: str) -> list[str]:
    raw = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<break\s*/>|<br\s*/?>|</(p|title|td|th|tr|li|sec|h\d|div|caption|label)>", "\n", raw)
    raw = re.sub(r"<[^>]+>", "", raw)
    raw = html.unescape(raw).replace("\u2028", "\n")
    return [norm(l) for l in raw.split("\n") if norm(l)]


def parse_dates(text: str) -> list[tuple[str, int]]:
    """Return (ISO-ish date, precision) pairs; precision 3=day, 2=month."""
    found, taken = [], []
    for rx, kind in DATE_PATTERNS:
        for m in rx.finditer(text):
            if any(a <= m.start() < b for a, b in taken):
                continue
            g = m.groups()
            try:
                if kind == "dmy":
                    d = dt.date(int(g[2]), MONTHS[g[1][:3].lower()], int(g[0]))
                    found.append((d.isoformat(), 3))
                elif kind == "mdy":
                    d = dt.date(int(g[2]), MONTHS[g[0][:3].lower()], int(g[1]))
                    found.append((d.isoformat(), 3))
                elif kind == "my":
                    found.append((f"{int(g[1]):04d}-{MONTHS[g[0][:3].lower()]:02d}", 2))
                else:
                    d = dt.date(int(g[0]), int(g[1]), int(g[2]))
                    found.append((d.isoformat(), 3))
            except (ValueError, KeyError):
                continue
            taken.append((m.start(), m.end()))
    return found


def require_pmc_inputs(sonnet_dir: Path, tiers: list[str]) -> None:
    """Raise ``SystemExit`` naming every ``<sonnet_dir>/<tier>`` that has no
    ``PMC*.json`` files, so a caller can fail loudly before opening any
    output file instead of silently building an empty/truncated result from
    missing Sonnet input (the gitignored per-review JSON read-throughs --
    see this module's docstring). Checks every requested tier up front, not
    just the first miss, so a ``--tier all`` run can never write one tier's
    output while the other tier's input turns out to be missing too.
    ``Path.glob`` on a directory that doesn't exist at all returns an empty
    iterator rather than raising, so this also covers a missing directory,
    not just an empty one.
    """
    missing = [str(sonnet_dir / t) for t in tiers if not any((sonnet_dir / t).glob("PMC*.json"))]
    if missing:
        raise SystemExit(
            "no Sonnet input files (PMC*.json) found in: " + "; ".join(missing)
            + " -- refusing to write output. Check --sonnet-dir."
        )


def require_nonempty_file(path: Path, hint: str) -> None:
    """Raise ``SystemExit`` if ``path`` doesn't exist or is empty, so a
    caller can fail loudly before opening any output file instead of
    silently building an empty/truncated result from a missing or empty
    upstream file. ``hint`` names what produces ``path``."""
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"{path} not found or empty -- refusing to write output. {hint}")


def review_sources(tier: str, pmcid: str, root: Path | None = None) -> dict[str, list[str]]:
    """Every text source (main XML + supplementary HTML) for one review,
    keyed by a short relative label, each already run through :func:`text_lines`."""
    paths = tier_paths(tier, root)
    srcs = {
        f"pmc_xml/{pmcid}.xml": text_lines(
            (paths["raw"] / f"{pmcid}.xml").read_text(encoding="utf-8", errors="replace")
        )
    }
    supp = paths["pmc_supplementary"] / pmcid
    for h in sorted(supp.glob("*.htm*")) if supp.is_dir() else []:
        srcs[f"pmc_supplementary/{pmcid}/{h.name}"] = text_lines(
            h.read_text(encoding="utf-8", errors="replace")
        )
    return srcs
