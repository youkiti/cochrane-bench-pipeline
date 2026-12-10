"""Baseline harness for the numeric extraction tasks (issue #123).

Three offline stages around an out-of-process LLM run:

    python numeric_baseline.py emit    --data-root <repo> --tier cc-by --system <name>
    python numeric_baseline.py collect --data-root <repo> --tier cc-by --system <name> \
        --workflow-output <json>
    python numeric_baseline.py score   --data-root <repo> --tier cc-by --system <name> \
        --report <path> [--reference <final.jsonl>]
    python numeric_baseline.py coverage --data-root <repo> --tier cc-by --system <name> \
        --report <path>

The script imports ``cochrane_bench``, so run it with ``PYTHONPATH=src`` (or an
installed package).

``emit`` reads ``data/processed/<tier>/numeric_tasks/**.json`` and writes, per
study, a model-facing directory holding ``prompt.txt``, ``task.json`` (items
only, never gold), one plain-text rendering per report XML and local figure images, plus
``manifest.jsonl``, which freezes each task's item-number -> ``row_id`` mapping.
``collect`` splits a Workflow result file into ``responses/<task_id>.json``.
``score`` compares each field of each response with gold; with ``--reference`` it
adds a block that judges the same predictions against the per-field labels of a
reference check (see ``reference_check.py``).

The executor is an agent with file access, so every prompt tells it to read only
its own directory; a run made this way is an agentic run, not a controlled
single-call benchmark. The model-facing item number is the 1-based position in
the task's ``items``; ``row_id`` stays out of the prompt (a 64-hex hash).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import sys
import textwrap
from collections import defaultdict
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, DecimalException
from pathlib import Path
from urllib.parse import urlsplit

from lxml import etree

from cochrane_bench.data_io.revman_analysis_data import COUNT_FIELDS
from cochrane_bench.text_utils import normalize_whitespace
from cochrane_bench.corrections_data import load_list
from cochrane_bench.paths import tier_paths
from cochrane_bench.schemas import NumericReport
from cochrane_bench.tasks.numeric_fulltexts import (
    IMAGE_EXTENSIONS, file_matches, graphic_hrefs, match_image, report_file_path,
)
from cochrane_bench.tasks.numeric_gold import read_numeric_links
from cochrane_bench.tasks.numeric_report_links import url_md5, valid_media_url

WRAP = 1500  # the Read tool cuts lines near 2,000 characters
MAX_SPAN = 200
ITEM_CONTEXT = (
    "study", "analysis_group_name", "analysis_name", "outcome", "subgroup",
    "experimental_group_label", "control_group_label",
    "experimental_intervention", "control_intervention",
    "test_name", "subgroup_by", "subgroup_item",
    "data_type", "effect_measure",
)
TABLE_CONTAINERS = {"table-wrap", "array"}
SKIP_SUBTREES = {"ref-list", "fig", "supplementary-material"} | TABLE_CONTAINERS
DASHES = "‐‑‒–—−"
THOUSANDS_RE = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")
PLAIN_NUMBER_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)$")
MIDDLE_DOT_RE = re.compile(r"(?<=\d)·(?=\d)")
TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
SYSTEM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Owner-maintained per-review list (2026-11-04): sentences copied verbatim from
# the review's Methods; every entry is checked against its raw XML when used.
# The cc-by-nc entries were quoted by two independent readers (Opus, gpt-6-astra)
# from the Methods section; quotes both gave are kept, and the owner chose which
# one-sided quotes to keep (2026-11-04).
def review_timing_rules(tier) -> dict[str, tuple[str, ...]]:
    return {entry["pmcid"]: tuple(entry["value"]) for entry in load_list("numeric_timing_rules", tier=tier)}


def is_roundable(field: str) -> bool:
    """Counts must match exactly; only measured quantities get the rounding tolerance."""
    return field not in COUNT_FIELDS

PROMPT = """\
You are extracting numerical results from the report(s) of one clinical study, the way a systematic reviewer fills a meta-analysis data sheet.

Input directory: {dir}
- task.json : the study name, the report file names, and {n_items} item(s). Each item describes one analysis (comparison, outcome, subgroup/time point, the label of the experimental group and of the control group) and lists the "fields" to fill. An item may carry a "review_note": the review authors' own note about that row (for example the time point, or which arms were combined); use it to pick the right numbers. The file may carry a "review_context" with the review's own text: "timing_rules" (which time point the review used when a study reports several) and "outcome_definitions" (the review's outcome definitions, which may state the time point per outcome); use it to pick the time point.
- {reports} : the study's report(s) as plain text. Tables appear between [TABLE] and [END TABLE], one row per line, cells separated by " | "; a cell that spans several rows or columns is repeated in each.

Figure images listed in task.json "figures" are in this same directory. A [FIGURE] or
[TABLE] line names each attached image with [IMAGE: ...]. You must open those image files
with the Read tool and read them. Participant flow diagrams give the number analysed per
group; tables published as images hold the results. Numbers read from a figure count.

Rules:
1. Read ONLY the files in that directory, with the Read tool (read long files in several chunks until the end; tables matter most). Do not open, list or search any other file or directory, do not run scripts, and do not use the web. Answer only from these report texts and attached figure images.
2. For every item, give each listed field as the number for that analysis:
   - experimental_cases / control_cases: number of participants with the event in that group
   - experimental_n / control_n: number of participants analysed in that group for this outcome
   - experimental_mean, experimental_sd, control_mean, control_sd: mean and standard deviation of the outcome in that group
   - giv_mean, giv_se: the effect estimate and its standard error on the scale of the item's effect measure (log scale for ratios)
   - tp, fp, fn, tn: the 2x2 table of the index test against the reference standard
3. Match the experimental and control groups to the study's arms using the item's group labels and comparison name, and match the outcome, time point and subgroup using the analysis name and subgroup, the review_note and the review_context.
4. You may do simple arithmetic a reviewer would do (events from a percentage and N, SD from SE or a confidence interval, summing arms that the comparison combines). If the report does not allow a field to be determined, give null for it. Do not guess.
5. Give each value as a plain number string (e.g. "21", "6.4"), with no units, percent signs or text.

Return one answer per item, using the item's "item" number, with "values" holding only that item's fields, and "source" a short note of where the numbers came from (e.g. "Table 2, 6-month row").
"""


def _local(el) -> str:
    return etree.QName(el).localname if isinstance(el.tag, str) else ""


def _text(el, skip=frozenset()) -> str:
    """Whitespace-normalised text of ``el``; subtrees named in ``skip`` are left out."""
    parts: list[str] = []

    def walk(node):
        if node.text:
            parts.append(node.text)
        for child in node:
            if isinstance(child.tag, str) and _local(child) not in skip:
                walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(el)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _wrap(line: str) -> list[str]:
    return textwrap.wrap(line, WRAP, break_long_words=False, break_on_hyphens=False)


def _has_ancestor(el, names) -> bool:
    return any(_local(a) in names for a in el.iterancestors())


def _span(cell, name: str) -> int:
    try:
        return max(1, min(int(cell.get(name, "1")), MAX_SPAN))
    except ValueError:
        return 1


def _is_nested_row(tr, container) -> bool:
    """Is ``tr`` inside a cell of a table that sits inside ``container``?"""
    for ancestor in tr.iterancestors():
        if ancestor is container:
            return False
        if _local(ancestor) in ("td", "th"):
            return True
    return False


def expand_rows(container) -> list[list[str]]:
    """Rows of a table with rowspan/colspan cells repeated into every slot they cover.

    A rowspan covers exactly the following rows, whatever their length. Spans do not
    carry over from one ``thead``/``tbody``/``table`` to the next, and the rows of a
    table nested in a cell are not part of the outer table's rows.
    """
    rows: list[list[str]] = []
    pending: dict[int, tuple[int, str]] = {}  # column -> (rows still covered, text)
    group = None
    consumed: set[int] = set()

    def fill(row: list[str]) -> None:
        while len(row) in pending:
            column = len(row)
            left, text = pending[column]
            if left > 1:
                pending[column] = (left - 1, text)
            else:
                del pending[column]
            consumed.add(column)
            row.append(text)

    for tr in container.iter():
        if _local(tr) != "tr" or _is_nested_row(tr, container):
            continue
        parent = tr.getparent()
        if parent is not group:
            pending.clear()
            group = parent
        consumed.clear()
        row: list[str] = []
        fill(row)
        for cell in tr:
            if _local(cell) not in ("td", "th"):
                continue
            text = _text(cell)
            rowspan = _span(cell, "rowspan")
            for _ in range(_span(cell, "colspan")):
                if rowspan > 1:
                    pending[len(row)] = (rowspan - 1, text)
                    consumed.add(len(row))
                row.append(text)
                fill(row)
        # A span in a column this row never reached still covers this row.
        for column in [c for c in pending if c not in consumed]:
            left, text = pending[column]
            if left > 1:
                pending[column] = (left - 1, text)
            else:
                del pending[column]
        rows.append(row)
    return rows


def render_jats(xml_path: Path, *, report: NumericReport | None = None,
                with_images: bool = False):
    """Return text/table count, with only report-advertised, MD5-verified images.

    Without report metadata, graphic hrefs are missing and no image tags are emitted.
    """
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True,
                             recover=True, huge_tree=True)
    root = etree.parse(str(xml_path), parser).getroot()
    out: list[str] = []
    tables = 0
    images = {}
    missing = set()
    pmcid_match = re.match(r"PMC\d+", xml_path.name)
    pmcid = pmcid_match.group() if pmcid_match else xml_path.parent.name
    media = {Path(urlsplit(url).path).name: url for url in report.media_urls
             if valid_media_url(url, report.pmcid)} if report is not None else {}

    def image_tags(element):
        tags = []
        for href in graphic_hrefs(element):
            name = match_image(href, media)
            if (name is None or Path(name).suffix.lower() not in IMAGE_EXTENSIONS
                    or not file_matches(xml_path.parent / name, url_md5(media[name]))):
                missing.add(href)
                continue
            target_name = f"fig_{pmcid}_{name}"
            images[target_name] = xml_path.parent / name
            tags.append(f" [IMAGE: {target_name}]")
        return "".join(tags)

    for el in root.iter():
        tag = _local(el)
        if not tag or _has_ancestor(el, {"ref-list"}):
            continue
        if tag in TABLE_CONTAINERS:
            if _has_ancestor(el, TABLE_CONTAINERS):
                continue
            label = el.find("label")
            cap = el.find("caption")
            head = " ".join(t for t in (
                _text(label) if label is not None else "",
                _text(cap) if cap is not None else "") if t)
            rows = expand_rows(el)
            if not rows:
                out += ["", f"[TABLE] {head} (published as an image; cells not available){image_tags(el)}"]
                continue
            tables += 1
            out += ["", f"[TABLE] {head}".rstrip()]
            for row in rows:
                out += _wrap(" | ".join(row))
            foot = el.find("table-wrap-foot")
            if foot is not None and _text(foot):
                out += _wrap("[TABLE NOTE] " + _text(foot))
            out.append("[END TABLE]")
        elif tag == "fig":
            cap = _text(el)
            tags = image_tags(el)
            if cap or tags:
                lines = _wrap("[FIGURE] " + cap)
                lines[-1] += tags
                out += lines
        elif tag in ("article-title", "title") and not _has_ancestor(el, SKIP_SUBTREES):
            out += [""] + _wrap("## " + _text(el))
        elif tag == "p" and not _has_ancestor(el, SKIP_SUBTREES | {"p"}):
            body = _text(el, skip=TABLE_CONTAINERS | {"fig"})
            if body:
                out += _wrap(body)
    result = ("\n".join(out).strip() + "\n", tables)
    return (*result, images, len(missing)) if with_images else result


def task_id_for(task_path: Path) -> str:
    """ASCII id unique per task file: review PMCID + a hash of the file stem."""
    digest = hashlib.sha256(task_path.stem.encode("utf-8")).hexdigest()[:12]
    return f"{task_path.parent.name}_{digest}"


def base_dir(data_root: Path, tier: str, system: str) -> Path:
    if not SYSTEM_RE.match(system):
        raise SystemExit(f"unsafe system name: {system!r}")
    return data_root / "data" / "baseline" / tier / system / "numeric"


def load_tasks(data_root: Path, tier: str) -> dict[str, dict]:
    root = data_root / "data" / "processed" / tier / "numeric_tasks"
    tasks: dict[str, dict] = {}
    for path in sorted(root.glob("*/*.json")):
        task_id = task_id_for(path)
        if task_id in tasks:
            raise SystemExit(f"task id collision: {task_id}")
        tasks[task_id] = json.loads(path.read_text(encoding="utf-8"))
    return tasks


def load_reports(data_root: Path, tier: str) -> dict[tuple[str, Path], NumericReport]:
    """Index report metadata by PMCID and the exact versioned local XML path."""
    destination = tier_paths(tier, root=data_root)["included_fulltext"]
    reports = {}
    for link in read_numeric_links(tier, root=data_root):
        for report in link.reports:
            try:
                path = report_file_path(destination, report, "xml")
            except ValueError:
                continue  # Invalid report URLs cannot supply image evidence.
            if path is not None:
                reports[(report.pmcid, path)] = report
    return reports


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()]


def review_context(data_root: Path, tier: str, pmcid: str, cache: dict) -> dict:
    """Review text for choosing outcomes and time points, with verified timing rules."""
    protocol_path = data_root / "data" / "processed" / tier / "gold" / "task1_protocol.jsonl"
    if protocol_path not in cache:
        cache[protocol_path] = {row["pmcid"]: row for row in read_jsonl(protocol_path)} \
            if protocol_path.exists() else {}
    context = {}
    rules = review_timing_rules(tier).get(pmcid, ())
    if rules:
        xml_path = data_root / "data" / "raw" / tier / "pmc_xml" / f"{pmcid}.xml"
        if xml_path not in cache:
            if not xml_path.exists():
                raise ValueError(f"{pmcid}: missing raw XML for timing rule {rules[0][:80]!r}")
            parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
            root = etree.parse(str(xml_path), parser).getroot()
            cache[xml_path] = re.sub(r"\s+", " ", " ".join(root.itertext()))
        for sentence in rules:
            if sentence not in cache[xml_path]:
                raise ValueError(f"{pmcid}: timing rule not in raw XML: {sentence[:80]!r}")
        context["timing_rules"] = list(rules)
    row = cache[protocol_path].get(pmcid, {})
    outcomes = row.get("eligibility", {}).get("types_of_outcomes", "")
    if outcomes:
        context["outcome_definitions"] = outcomes
    return context


def clean_note(note: str) -> str:
    """HTML tags removed, entities decoded, whitespace collapsed."""
    return normalize_whitespace(html.unescape(TAG_RE.sub(" ", note)))


def model_item(number: int, item: dict) -> dict:
    row = {"item": number}
    row.update({k: item[k] for k in ITEM_CONTEXT if item.get(k)})
    note = clean_note(item.get("footnotes") or "")
    if note:
        row["review_note"] = note
    row["fields"] = item["fields"]
    return row


def cmd_emit(args) -> int:
    data_root = Path(args.data_root)
    out_root = base_dir(data_root, args.tier, args.system)
    responses = out_root / "responses"
    if responses.exists() and any(responses.iterdir()):
        raise SystemExit(f"responses already exist under {responses.as_posix()}; "
                         "emit would change the inputs they were produced from")
    responses.mkdir(parents=True, exist_ok=True)
    manifest = []
    skipped = []
    context_cache = {}
    reports = load_reports(data_root, args.tier)
    without_timing_rules = set()
    n_images = n_missing_images = 0
    for task_id, task in load_tasks(data_root, args.tier).items():
        in_dir = out_root / "inputs" / task_id
        in_dir.mkdir(parents=True, exist_ok=True)
        docs = []
        figures = {}
        for doc in task["documents"]:
            if not doc.get("xml_path"):
                continue
            text, n_tables, images, missing = render_jats(
                data_root / doc["xml_path"], with_images=True,
                report=reports.get((doc["pmcid"], data_root / doc["xml_path"])))
            n_missing_images += missing
            for image_name, source in images.items():
                shutil.copyfile(source, in_dir / image_name)
                figures[image_name] = {"file": image_name,
                                       "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}

            name = f"report_{doc['pmcid']}.txt"
            (in_dir / name).write_text(text, encoding="utf-8", newline="\n")
            docs.append({"file": name, "pmid": doc["pmid"], "pmcid": doc["pmcid"],
                         "chars": len(text), "tables": n_tables,
                         "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()})
        if not docs:
            skipped.append(task_id)
            continue
        items = [model_item(n, item) for n, item in enumerate(task["items"], start=1)]
        context = review_context(data_root, args.tier, task["pmcid"], context_cache)
        if "timing_rules" not in context:
            without_timing_rules.add(task["pmcid"])
        model_task = {"study": task["study_id"], "reports": [d["file"] for d in docs]}
        model_task["figures"] = list(figures)
        n_images += len(figures)
        if context:
            model_task["review_context"] = context
        model_task["items"] = items
        (in_dir / "task.json").write_text(
            json.dumps(model_task, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        (in_dir / "prompt.txt").write_text(
            PROMPT.format(dir=in_dir.as_posix(), n_items=len(items),
                          reports=", ".join(d["file"] for d in docs)),
            encoding="utf-8", newline="\n")
        manifest.append({"task_id": task_id, "review": task["pmcid"], "study": task["study_id"],
                         "dir": in_dir.as_posix(), "n_items": len(items),
                         "row_ids": [item["row_id"] for item in task["items"]],
                         "documents": docs, "figures": list(figures.values())})
    with (out_root / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in manifest:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"emit {args.tier}: tasks={len(manifest)} items={sum(r['n_items'] for r in manifest)} "
          f"documents={sum(len(r['documents']) for r in manifest)} "
          f"skipped_no_xml={len(skipped)} -> {out_root.as_posix()}")
    print(f"emit {args.tier}: images_attached={n_images} images_missing={n_missing_images}")
    print(f"emit {args.tier}: reviews without timing_rules={len(without_timing_rules)} "
          f"{sorted(without_timing_rules)}")
    return 0


def cmd_collect(args) -> int:
    out_root = base_dir(Path(args.data_root), args.tier, args.system)
    known = {row["task_id"] for row in read_jsonl(out_root / "manifest.jsonl")}
    payload = json.loads(Path(args.workflow_output).read_text(encoding="utf-8-sig"))
    results = payload.get("result", payload)["results"]
    seen: set = set()
    for result in results:
        task_id = (result or {}).get("task_id")
        if task_id in seen:
            raise SystemExit(f"duplicate task_id in the workflow output: {task_id}")
        seen.add(task_id)
    responses = out_root / "responses"
    responses.mkdir(parents=True, exist_ok=True)
    if any(responses.iterdir()):
        if not args.replace:
            raise SystemExit(f"responses already exist under {responses.as_posix()}; "
                             "pass --replace to overwrite them")
        for old in responses.glob("*.json"):
            old.unlink()
    written, empty, unknown = 0, [], []
    for result in results:
        task_id = (result or {}).get("task_id")
        if task_id not in known:
            unknown.append(task_id)
        elif not result.get("answers"):
            empty.append(task_id)
        else:
            (out_root / "responses" / f"{task_id}.json").write_text(
                json.dumps({"task_id": task_id, "answers": result["answers"]},
                           ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
            written += 1
    print(f"collect {args.tier}/{args.system}: manifest={len(known)} written={written} "
          f"empty={len(empty)} {empty} unknown={len(unknown)} {unknown}")
    return 0 if written == len(known) else 1


def to_decimal(value) -> Decimal | None:
    """Parse a model or gold cell; None when blank or not a plain number."""
    if value is None or isinstance(value, bool):
        return None
    text = MIDDLE_DOT_RE.sub(".", str(value).strip())
    for dash in DASHES:
        text = text.replace(dash, "-")
    if THOUSANDS_RE.match(text):
        text = text.replace(",", "")
    if not PLAIN_NUMBER_RE.match(text):
        return None
    try:
        number = Decimal(text)
    except DecimalException:
        return None
    return number if number.is_finite() else None


def rounds_to(pred: Decimal, gold: Decimal) -> bool:
    """True when ``pred``, rounded to gold's decimal places, equals gold.

    Gold strings are RevMan CSV float text, so ``'292.0'`` may be an integer the review
    wrote as 292; the tolerance then treats 291.96 as a match, and the rule is kept.
    """
    quantum = Decimal(1).scaleb(min(gold.as_tuple().exponent, 0))
    try:
        return any(pred.quantize(quantum, rounding=mode) == gold
                   for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN))
    except DecimalException:
        return False


def item_number(raw, n_items: int) -> int | None:
    """An int, or a string of digits, between 1 and ``n_items``; otherwise None."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        number = raw
    elif isinstance(raw, str) and re.fullmatch(r"[0-9]+", raw.strip()):
        number = int(raw.strip())
    else:
        return None
    return number if 1 <= number <= n_items else None


def read_answers(path: Path, n_items: int) -> dict[int, dict] | None:
    """Item number -> values; None when the file is not a usable response.

    A response with an item number that is not a whole number in 1..``n_items``, or
    that repeats one, is unusable as a whole rather than silently repaired.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        answers = payload["answers"]
        if not isinstance(answers, list):
            return None
    except (ValueError, KeyError, TypeError):
        return None
    out: dict[int, dict] = {}
    for answer in answers:
        if not isinstance(answer, dict):
            return None
        number = item_number(answer.get("item"), n_items)
        if number is None or number in out:
            return None
        values = answer.get("values")
        out[number] = values if isinstance(values, dict) else {}
    return out


def answer_state(raw) -> tuple[bool, Decimal | None]:
    """(answered, parsed number). A non-null value that is not a number is answered."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return False, None
    return True, to_decimal(raw)


def matches(field: str, pred: Decimal | None, target: Decimal) -> bool:
    """Exact match, or for measured fields a match after rounding to the target's decimals."""
    if pred is None:
        return False
    return pred == target or (is_roundable(field) and rounds_to(pred, target))


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


class Tally:
    def __init__(self) -> None:
        self.fields = self.answered = self.exact = self.rounded = 0
        self.rows = self.rows_exact = self.rows_rounded = 0

    def add_field(self, answered: bool, exact: bool, rounded: bool) -> None:
        self.fields += 1
        self.answered += answered
        self.exact += exact
        self.rounded += rounded

    def field_dict(self) -> dict:
        return {
            "n_fields": self.fields, "n_answered": self.answered,
            "n_exact": self.exact, "n_rounded": self.rounded,
            "field_accuracy_exact": _rate(self.exact, self.fields),
            "field_accuracy_rounded": _rate(self.rounded, self.fields),
            "answered_rate": _rate(self.answered, self.fields),
            "precision_exact_when_answered": _rate(self.exact, self.answered),
            "precision_rounded_when_answered": _rate(self.rounded, self.answered),
        }

    def as_dict(self) -> dict:
        return {**self.field_dict(),
                "n_rows": self.rows, "n_rows_exact": self.rows_exact,
                "n_rows_rounded": self.rows_rounded,
                "row_accuracy_exact": _rate(self.rows_exact, self.rows),
                "row_accuracy_rounded": _rate(self.rows_rounded, self.rows)}


REFERENCE_LABELS = ("reported", "derivable", "different_value", "not_in_documents")
SETTLED_STATUSES = ("agreed", "single_valid", "adjudicated")


def ambiguous_items(task: dict) -> set[int]:
    """1-based numbers of items the model cannot tell apart from an item with other gold.

    Items that look the same but have different gold are not scored: positional matching
    would grade the order, not the numbers. Identical-looking items with identical gold
    are fine, since any order of correct answers scores the same.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for number, item in enumerate(task["items"], start=1):
        groups[json.dumps(model_item(0, item), sort_keys=True)].append(number)
    out: set[int] = set()
    for numbers in groups.values():
        golds = [task["gold"][task["items"][n - 1]["row_id"]] for n in numbers]
        if any(g != golds[0] for g in golds):
            out.update(numbers)
    return out


def load_reference(path: Path) -> dict[tuple, tuple]:
    """(task_id, item, field) -> (label, document value, row_id, gold) for settled rows."""
    out: dict[tuple, tuple] = {}
    for row in read_jsonl(path):
        if row.get("status") not in SETTLED_STATUSES or row.get("label") not in REFERENCE_LABELS:
            continue
        value = to_decimal(row.get("document_value"))
        if row["label"] == "different_value" and value is None:
            continue
        out[(row["task_id"], row["item"], row["field"])] = (
            row["label"], value, row.get("row_id"), row.get("gold"))
    return out


class RefScore:
    """Scores predictions against the settled per-field labels of a reference check."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.labels = load_reference(path)
        self.by_label = {label: [0, 0] for label in REFERENCE_LABELS}  # fields, correct
        self.absent_unanswered = self.absent_answered = 0
        self.present_correct = self.present_wrong = self.present_unanswered = 0
        self.different_equal_gold = 0
        self.without_label = 0
        self.rows = [0, 0, 0]  # rows judged, rows correct, rows excluded
        self.tasks: dict[str, list[int]] = {}
        self._row_labelled = True
        self._row_correct = True

    def add_field(self, task_id: str, key: tuple, answered: bool, pred: Decimal | None,
                  field: str, gold: Decimal, row_id: str, gold_text: str) -> None:
        entry = self.labels.get(key)
        if entry is None:
            self.without_label += 1
            self._row_labelled = False
            return
        label, document_value, ref_row_id, ref_gold = entry
        if ref_row_id != row_id or ref_gold != gold_text:
            raise SystemExit(f"reference was built from a different version of this task: "
                             f"task_id={key[0]} item={key[1]} field={key[2]}")
        if label == "not_in_documents":
            correct = not answered
            self.absent_unanswered += correct
            self.absent_answered += not correct
        elif label == "different_value":
            correct = matches(field, pred, document_value)
            self.different_equal_gold += matches(field, pred, gold)
        else:
            correct = matches(field, pred, gold)
            if label in ("reported", "derivable"):
                self.present_correct += correct
                self.present_unanswered += not answered
                self.present_wrong += answered and not correct
        self.by_label[label][0] += 1
        self.by_label[label][1] += correct
        counts = self.tasks.setdefault(task_id, [0, 0])
        counts[0] += 1
        counts[1] += correct
        self._row_correct &= correct

    def close_row(self) -> None:
        if self._row_labelled:
            self.rows[0] += 1
            self.rows[1] += self._row_correct
        else:
            self.rows[2] += 1
        self._row_labelled = True
        self._row_correct = True

    def as_dict(self) -> dict:
        n_fields = sum(v[0] for v in self.by_label.values())
        n_correct = sum(v[1] for v in self.by_label.values())
        per_task = [c / n for n, c in self.tasks.values() if n]
        by_label = {label: {"n_fields": n, "n_correct": c}
                    for label, (n, c) in self.by_label.items()}
        by_label["different_value"]["n_prediction_equals_gold"] = self.different_equal_gold
        return {
            "reference_file": self.path.name, "reference_sha256": self.sha256,
            "rule": "reported/derivable: equals gold; not_in_documents: unanswered; "
                    "different_value: equals the reference document value; fields without a "
                    "settled label are not scored",
            "n_fields": n_fields, "n_correct": n_correct,
            "field_accuracy": _rate(n_correct, n_fields),
            "n_fields_without_label": self.without_label,
            "by_label": by_label,
            "not_in_documents_split": {"unanswered_correct": self.absent_unanswered,
                                       "answered_wrong": self.absent_answered},
            "reported_and_derivable_split": {"correct": self.present_correct,
                                             "wrong_value": self.present_wrong,
                                             "unanswered": self.present_unanswered},
            "rows": {"n_rows": self.rows[0], "n_rows_correct": self.rows[1],
                     "row_accuracy": _rate(self.rows[1], self.rows[0]),
                     "n_rows_excluded_unlabelled_field": self.rows[2]},
            "study_macro_field_accuracy": (sum(per_task) / len(per_task) if per_task else None),
        }


def cmd_score(args) -> int:
    data_root = Path(args.data_root)
    out_root = base_dir(data_root, args.tier, args.system)
    gold_path = data_root / "data" / "processed" / args.tier / "gold" / "task3_numeric.jsonl"
    gold_rows = {row["row_id"]: row for row in read_jsonl(gold_path)}
    tasks = load_tasks(data_root, args.tier)

    overall = Tally()
    by_type: dict[str, Tally] = defaultdict(Tally)
    by_prov: dict[str, Tally] = defaultdict(Tally)
    by_field: dict[str, Tally] = defaultdict(Tally)
    per_task = []
    missing, unparseable = [], []
    gold_unusable = ambiguous = unparseable_values = 0
    reference = RefScore(Path(args.reference)) if args.reference else None
    manifest = read_jsonl(out_root / "manifest.jsonl")
    for entry in manifest:
        task_id = entry["task_id"]
        task = tasks.get(task_id)
        if task is None or [i["row_id"] for i in task["items"]] != entry["row_ids"]:
            raise SystemExit(f"numeric task changed since emit: {task_id}")
        resp_path = out_root / "responses" / f"{task_id}.json"
        answers: dict[int, dict] = {}
        if not resp_path.exists():
            missing.append(task_id)
        else:
            parsed = read_answers(resp_path, len(task["items"]))
            if parsed is None:
                unparseable.append(task_id)
            else:
                answers = parsed
        indistinct = ambiguous_items(task)
        task_tally = Tally()
        task_ambiguous = 0
        for number, item in enumerate(task["items"], start=1):
            row_id = item["row_id"]
            gold = task["gold"][row_id]
            meta = gold_rows[row_id]
            if gold != meta["values"]:
                raise SystemExit(f"task gold differs from task3_numeric.jsonl: {row_id}")
            if number in indistinct:
                task_ambiguous += 1
                continue
            pred = answers.get(number, {})
            groups = [overall, task_tally, by_type[item["data_type"]], by_prov[meta["provenance"]]]
            row_exact = row_rounded = True
            scored = 0
            for field in item["fields"]:
                gold_value = to_decimal(gold.get(field))
                if gold_value is None:
                    gold_unusable += 1
                    continue
                scored += 1
                answered, pred_value = answer_state(pred.get(field))
                unparseable_values += answered and pred_value is None
                exact = pred_value is not None and pred_value == gold_value
                rounded = matches(field, pred_value, gold_value)
                row_exact &= exact
                row_rounded &= rounded
                for tally in groups + [by_field[field]]:
                    tally.add_field(answered, exact, rounded)
                if reference is not None:
                    reference.add_field(task_id, (task_id, number, field), answered,
                                        pred_value, field, gold_value, row_id, gold.get(field))
            if scored:
                for tally in groups:
                    tally.rows += 1
                    tally.rows_exact += row_exact
                    tally.rows_rounded += row_rounded
                if reference is not None:
                    reference.close_row()
        ambiguous += task_ambiguous
        per_task.append({"task_id": task_id, "review": task["pmcid"], "study": task["study_id"],
                         "n_items": len(task["items"]), "n_items_ambiguous": task_ambiguous,
                         **task_tally.as_dict()})

    scored_tasks = [t for t in per_task if t["n_fields"]]
    macro = {key: (sum(t[key] for t in scored_tasks) / len(scored_tasks) if scored_tasks else None)
             for key in ("field_accuracy_exact", "field_accuracy_rounded",
                         "row_accuracy_exact", "row_accuracy_rounded")}
    report = {
        "task": "numeric_extraction", "tier": args.tier, "system": args.system,
        "run_kind": "agentic",
        "gold_file": "task3_numeric.jsonl",
        "gold_sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
        "n_tasks": len(per_task), "n_tasks_scored": len(scored_tasks),
        "n_items": sum(t["n_items"] for t in per_task),
        "n_items_ambiguous_not_scored": ambiguous,
        "missing_responses": missing, "unparseable_responses": unparseable,
        "gold_fields_not_numeric": gold_unusable,
        "n_unparseable_values": unparseable_values,
        "micro": overall.as_dict(), "study_macro": macro,
        "by_data_type": {k: v.as_dict() for k, v in sorted(by_type.items())},
        "by_provenance": {k: v.as_dict() for k, v in sorted(by_prov.items())},
        "by_field": {k: v.field_dict() for k, v in sorted(by_field.items())},
        "per_task": per_task,
    }
    if reference is not None:
        report["reference_adjusted"] = reference.as_dict()
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8", newline="\n")
    micro = report["micro"]
    print(f"score {args.tier}/{args.system}: tasks={len(per_task)} missing={len(missing)} "
          f"unparseable={len(unparseable)} ambiguous_items={ambiguous} "
          f"fields={micro['n_fields']} answered={micro['n_answered']} "
          f"exact={micro['n_exact']} rounded={micro['n_rounded']} "
          f"rows={micro['n_rows']} rows_exact={micro['n_rows_exact']} "
          f"rows_rounded={micro['n_rows_rounded']}")
    return 0


NUMBER_TOKEN_RE = re.compile(
    r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)|\d+\.\d+|\d+|\.\d+")


def text_numbers(text: str) -> set[Decimal]:
    """Unsigned numbers printed in a report text (thousands separators removed).

    ``1,234`` and ``12,345.6`` are one number each; ``1998,2001`` is two. A bare
    ``150,150`` cannot be told from ``150150``, so both readings are returned.
    """
    out = set()
    for token in NUMBER_TOKEN_RE.findall(MIDDLE_DOT_RE.sub(".", text)):
        readings = [token.replace(",", "")]
        parts = token.split(",")
        if len(parts) == 2 and len(parts[0]) == 3 and "." not in parts[1]:
            readings += parts
        for reading in readings:
            number = to_decimal(reading)
            if number is not None:
                out.add(number)
    return out


def gold_in_text(field: str, gold: Decimal, numbers: set[Decimal]) -> bool:
    """Is gold's magnitude printed in the text (after rounding, for measured fields)?"""
    target = abs(gold)
    if target in numbers:
        return True
    return is_roundable(field) and any(rounds_to(n, target) for n in numbers)


def cmd_coverage(args) -> int:
    """Cross-tabulate each scored field: model outcome x gold value printed in the reports.

    "Printed" ignores sign and position, so it is an upper bound on what can be
    copied (a small integer is nearly always printed somewhere); "not printed"
    is the firm side: that value cannot be copied from the text, only derived.
    """
    data_root = Path(args.data_root)
    out_root = base_dir(data_root, args.tier, args.system)
    gold_path = data_root / "data" / "processed" / args.tier / "gold" / "task3_numeric.jsonl"
    tasks = load_tasks(data_root, args.tier)
    outcomes = ("correct", "wrong", "unanswered")
    cells = lambda: {o: {"printed": 0, "not_printed": 0} for o in outcomes}  # noqa: E731
    total = cells()
    by_type: dict[str, dict] = defaultdict(cells)
    by_field: dict[str, dict] = defaultdict(cells)
    rows = {"n_rows": 0, "all_fields_printed": 0, "all_printed_and_row_correct": 0,
            "all_printed_and_row_unanswered": 0}
    per_task = []
    for entry in read_jsonl(out_root / "manifest.jsonl"):
        task_id = entry["task_id"]
        task = tasks.get(task_id)
        if task is None or [i["row_id"] for i in task["items"]] != entry["row_ids"]:
            raise SystemExit(f"numeric task changed since emit: {task_id}")
        numbers: set[Decimal] = set()
        for doc in entry["documents"]:
            numbers |= text_numbers(
                (out_root / "inputs" / task_id / doc["file"]).read_text(encoding="utf-8"))
        resp_path = out_root / "responses" / f"{task_id}.json"
        answers = {}
        if resp_path.exists():
            answers = read_answers(resp_path, len(task["items"])) or {}
        indistinct = ambiguous_items(task)
        task_cells = cells()
        for number, item in enumerate(task["items"], start=1):
            if number in indistinct:
                continue
            gold = task["gold"][item["row_id"]]
            pred = answers.get(number, {})
            row_printed = row_correct = row_unanswered = True
            scored = 0
            for field in item["fields"]:
                gold_value = to_decimal(gold.get(field))
                if gold_value is None:
                    continue
                scored += 1
                answered, pred_value = answer_state(pred.get(field))
                outcome = ("unanswered" if not answered
                           else "correct" if matches(field, pred_value, gold_value) else "wrong")
                printed = gold_in_text(field, gold_value, numbers)
                key = "printed" if printed else "not_printed"
                for table in (total, task_cells, by_type[item["data_type"]], by_field[field]):
                    table[outcome][key] += 1
                row_printed &= printed
                row_correct &= outcome == "correct"
                row_unanswered &= outcome == "unanswered"
            if scored:
                rows["n_rows"] += 1
                rows["all_fields_printed"] += row_printed
                rows["all_printed_and_row_correct"] += row_printed and row_correct
                rows["all_printed_and_row_unanswered"] += row_printed and row_unanswered
        per_task.append({"task_id": task_id, "study": task["study_id"],
                         "n_documents": len(entry["documents"]),
                         "documents_with_table_cells": sum(d["tables"] > 0
                                                           for d in entry["documents"]),
                         "cells": task_cells})
    n_fields = sum(v for o in total.values() for v in o.values())
    report = {
        "task": "numeric_extraction_text_coverage", "tier": args.tier, "system": args.system,
        "gold_file": "task3_numeric.jsonl",
        "gold_sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
        "definition": "printed = the gold value's magnitude occurs as a number anywhere in "
                      "the task's report texts (rounded to gold's decimals for mean/SD fields)",
        "n_fields": n_fields,
        "n_fields_not_printed": sum(o["not_printed"] for o in total.values()),
        "fields": total, "rows": rows,
        "by_data_type": dict(sorted(by_type.items())),
        "by_field": dict(sorted(by_field.items())),
        "per_task": per_task,
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8", newline="\n")
    print(f"coverage {args.tier}/{args.system}: fields={n_fields} {json.dumps(total)} "
          f"rows={json.dumps(rows)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("emit", "collect", "score", "coverage"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--data-root", required=True)
        cmd.add_argument("--tier", required=True, choices=("cc-by", "cc-by-nc"))
        cmd.add_argument("--system", required=True)
        if name == "collect":
            cmd.add_argument("--workflow-output", required=True)
            cmd.add_argument("--replace", action="store_true")
        if name in ("score", "coverage"):
            cmd.add_argument("--report", required=True)
        if name == "score":
            cmd.add_argument("--reference", default=None)
    args = parser.parse_args()
    return {"emit": cmd_emit, "collect": cmd_collect, "score": cmd_score,
            "coverage": cmd_coverage}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
