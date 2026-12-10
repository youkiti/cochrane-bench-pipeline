"""Reference check for the numeric extraction baseline.

Gold for a numeric task is the number the review authors entered, but a model only
sees the study's open-access reports, which often do not contain that number. This
script asks two independent out-of-process readers, per gold value, what the reports
actually say, and combines their verified answers into a per-field reference label
that ``numeric_baseline.py score --reference`` uses.

    python reference_check.py freeze    --data-root <repo> --tier cc-by
    python reference_check.py ingest    --data-root <repo> --tier cc-by --reader <name>
    python reference_check.py summarize --data-root <repo> --tier cc-by \
        --reader-a <name> --reader-b <name> --report <path>

Working directory: ``data/interim/<tier>/numeric_reference_check/`` with
``frozen.jsonl``, ``inputs/<task_id>/`` (report texts/images, ``check.json``, ``prompt.txt``),
``responses/<reader>/<task_id>.json`` (written by the readers), ``judgments/<reader>.jsonl``,
``reask/<reader>.jsonl``, ``final.jsonl`` and ``owner_review.jsonl``.

Four labels, one per gold value: ``reported``, ``derivable``, ``different_value`` and
``not_in_documents``. A judgment other than ``not_in_documents`` must carry one
contiguous quote from the named report text or figure image. Text quotes are checked
against the report; image quotes require reader agreement or owner adjudication.
The ``--report`` file holds counts only: it never contains report text or quotes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numeric_baseline as nb  # noqa: E402
from cochrane_bench.text_utils import normalize_dashes, normalize_whitespace  # noqa: E402

LABELS = nb.REFERENCE_LABELS
SEVERITY = ("different_value", "not_in_documents", "derivable", "reported")
DEPENDENT_ARTIFACTS = ("responses", "judgments", "reask", "final.jsonl", "owner_review.jsonl",
                       "adjudications.jsonl")
STATUSES = ("agreed", "split", "incomplete", "single_valid", "adjudicated")
FENCE_RE = re.compile(r"^```[A-Za-z0-9]*[ \t]*\n(.*)\n```[ \t]*$", re.S)

CHECK_PROMPT = """\
You are checking, for each number a systematic review entered in its meta-analysis data \
sheet, whether the reports of the included study actually state that number.

Input directory: {dir}
- check.json : the study name, the report file names, and {n_items} item(s). Each item \
describes one analysis (comparison, outcome, subgroup/time point, the label of the \
experimental group and of the control group) and lists the "fields" to judge. An item may \
carry a "review_note": the review authors' own note about that row (for example the time \
point, or which arms were combined). The file may carry a "review_context" with the review's \
own text: "timing_rules" (which time point the review used when a study reports several) and \
"outcome_definitions" (the review's outcome definitions, which may state the time point per \
outcome); use it to pick the time point. "gold" holds the number the review entered for each \
field.
- {reports} : the study's report(s) as plain text. Tables appear between [TABLE] and \
[END TABLE], one row per line, cells separated by " | "; a cell that spans several rows or \
columns is repeated in each.

Figure images listed in check.json "figures" are in this same directory. A [FIGURE] or
[TABLE] line names each attached image with [IMAGE: ...]. You must open those image files
with the Read tool and read them. Participant flow diagrams give the number analysed per
group; tables published as images hold the results. A number printed only in a figure
image counts as stated ("reported"). For a figure judgment, "report_file" is the image
file name and "quote" is the text printed in the figure containing the number (for example
the box text of a flow diagram), copied as printed, at most 300 characters.

Rules:
1. Read ONLY the files in that directory (read long files in several \
chunks until the end; tables matter most). Do not open, list or search any other file or \
directory, do not run scripts, and do not use the web. Answer only from these report texts and attached figure images.
2. For every item and every field listed in the item's "fields", give one "label":
   - "reported": the reports state this number for this analysis (same outcome, groups and \
time point, as the item and its review_note describe them). "document_value" is that number.
   - "derivable": the reports do not print the number, but it follows by simple arithmetic \
a reviewer would do from numbers the reports state for this analysis (events from a \
percentage and N, SD from SE or a confidence interval, summing arms). "document_value" is \
the derived number.
   - "different_value": the reports state a number for this same analysis and it differs \
from the gold number. "document_value" is the number the reports state.
   - "not_in_documents": the reports give no number for this analysis for this field (for \
example the report is a protocol, a different sub-study, or reports the outcome only for \
another time point or population). "document_value" is null.
3. The gold number alone is never evidence: the label describes what the reports say.
4. For every label except "not_in_documents", also give "report_file" (one of the listed \
files) and "quote": ONE contiguous passage copied character for character from that file, at \
most 300 characters, that contains the number(s) used (a table row line, or a sentence). \
Never stitch two passages together and never retype a table row from memory. For \
"not_in_documents", "report_file" and "quote" are null.
5. Give each "document_value" as a plain number string (e.g. "21", "6.4"), with no units, \
percent signs or text.
6. Give each item a short "reason" (one or two sentences).

Return only this JSON, with no code fences and no other text:
{{"answers": [{{"item": 1, "reason": "...", "fields": {{"experimental_cases": \
{{"label": "reported", "document_value": "21", "report_file": "report_PMC1.txt", \
"quote": "..."}}, "control_cases": {{"label": "not_in_documents", "document_value": null, \
"report_file": null, "quote": null}}}}}}]}}
"""


def work_dir(data_root: Path, tier: str) -> Path:
    return data_root / "data" / "interim" / tier / "numeric_reference_check"


def check_reader(name: str) -> str:
    if not nb.SYSTEM_RE.match(name):
        raise SystemExit(f"unsafe reader name: {name!r}")
    return name


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def normalized(text: str) -> str:
    return normalize_whitespace(normalize_dashes(text)).casefold()


def quote_in_text(quote: str, text_norm: str) -> bool:
    """Does the quote occur in the (already normalized) report text?"""
    needle = normalized(quote)
    return bool(needle) and needle in text_norm


NUMBER_WORDS = {"no": 0, "none": 0, "zero": 0, "neither": 0, "nil": 0, "one": 1, "two": 2,
                "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
                "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
                "eighteen": 18, "nineteen": 19, "twenty": 20}
NUMBER_WORD_RE = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.IGNORECASE)


def quote_numbers(quote: str) -> set:
    """Numbers printed in a quote as digits, plus 0-20 named by whole words (closed table)."""
    out = set(nb.text_numbers(quote))
    for word in NUMBER_WORD_RE.findall(quote):
        out.add(Decimal(NUMBER_WORDS[word.lower()]))
    return out


def strip_fence(raw: str) -> str:
    """Remove a code fence that wraps the whole response."""
    match = FENCE_RE.match(raw.strip())
    return match.group(1) if match else raw


def cmd_freeze(args) -> int:
    data_root = Path(args.data_root)
    work = work_dir(data_root, args.tier)
    frozen_path = work / "frozen.jsonl"
    if frozen_path.exists() and not args.force:
        raise SystemExit(f"{frozen_path.as_posix()} exists; pass --force to freeze again")
    dependent = [name for name in DEPENDENT_ARTIFACTS if (work / name).exists()]
    if frozen_path.exists() and dependent:
        raise SystemExit(f"cannot freeze again: {dependent} were built from the previous "
                         f"freeze; move the whole work directory {work.as_posix()} aside first")
    if args.force and (work / "inputs").exists():
        shutil.rmtree(work / "inputs")
    rows = []
    n_items = 0
    context_cache = {}
    reports = nb.load_reports(data_root, args.tier)
    without_timing_rules = set()
    n_images = n_missing_images = 0
    for task_id, task in nb.load_tasks(data_root, args.tier).items():
        in_dir = work / "inputs" / task_id
        files = []
        for doc in task["documents"]:
            if not doc.get("xml_path"):
                continue
            name = f"report_{doc['pmcid']}.txt"
            if any(f["file"] == name for f in files):
                continue
            text, _, images, missing = nb.render_jats(
                data_root / doc["xml_path"], with_images=True,
                report=reports.get((doc["pmcid"], data_root / doc["xml_path"])))
            n_missing_images += missing
            data = text.encode("utf-8")
            in_dir.mkdir(parents=True, exist_ok=True)
            (in_dir / name).write_bytes(data)
            files.append({"file": name, "pmid": doc["pmid"], "pmcid": doc["pmcid"],
                          "sha256": hashlib.sha256(data).hexdigest(), "kind": "text"})
            for image_name, source in images.items():
                if any(f["file"] == image_name for f in files):
                    continue
                shutil.copyfile(source, in_dir / image_name)
                files.append({"file": image_name, "kind": "image",
                              "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
                n_images += 1
        if not files:
            continue
        frozen_items = []
        check_items = []
        for number, item in enumerate(task["items"], start=1):
            gold = task["gold"][item["row_id"]]
            fields = [f for f in item["fields"] if nb.to_decimal(gold.get(f)) is not None]
            if not fields:
                continue
            values = {f: gold[f] for f in fields}
            shown = nb.model_item(number, {**item, "fields": fields})
            check_items.append({**shown, "gold": values})
            frozen_items.append({"item": number, "row_id": item["row_id"],
                                 "data_type": item["data_type"], "fields": fields,
                                 "values": values})
        if not frozen_items:
            continue
        names = [f["file"] for f in files if f["kind"] == "text"]
        figures = [f["file"] for f in files if f["kind"] == "image"]
        context = nb.review_context(data_root, args.tier, task["pmcid"], context_cache)
        if "timing_rules" not in context:
            without_timing_rules.add(task["pmcid"])
        check = {"study": task["study_id"], "reports": names, "figures": figures}
        if context:
            check["review_context"] = context
        check["items"] = check_items
        write_text(in_dir / "check.json", json.dumps(check, ensure_ascii=False, indent=1))
        prompt = CHECK_PROMPT.format(dir=in_dir.as_posix(), n_items=len(check_items),
                                     reports=", ".join(names))
        write_text(in_dir / "prompt.txt", prompt)
        rows.append({"task_id": task_id, "review": task["pmcid"], "study": task["study_id"],
                     "n_items": len(task["items"]),
                     "row_ids": [i["row_id"] for i in task["items"]],
                     "items": frozen_items, "files": files})
        n_items += len(frozen_items)
    write_jsonl(frozen_path, rows)
    n_fields = sum(len(i["fields"]) for r in rows for i in r["items"])
    print(f"freeze {args.tier}: tasks={len(rows)} items={n_items} fields={n_fields} "
          f"-> {work.as_posix()}")
    print(f"freeze {args.tier}: images_attached={n_images} images_missing={n_missing_images}")
    print(f"freeze {args.tier}: reviews without timing_rules={len(without_timing_rules)} "
          f"{sorted(without_timing_rules)}")
    return 0


def read_frozen(work: Path) -> list[dict]:
    path = work / "frozen.jsonl"
    if not path.exists():
        raise SystemExit(f"{path.as_posix()} not found; run freeze first")
    return nb.read_jsonl(path)


def parse_response(path: Path, n_items: int) -> dict[int, dict] | None:
    """Item number -> answer; None when the file is not a usable response."""
    try:
        data = json.loads(strip_fence(path.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError):
        return None
    answers = data.get("answers") if isinstance(data, dict) else None
    if not isinstance(answers, list):
        return None
    out: dict[int, dict] = {}
    for answer in answers:
        if not isinstance(answer, dict):
            return None
        number = nb.item_number(answer.get("item"), n_items)
        if number is None or number in out:
            return None
        out[number] = answer
    return out


def judge_field(field: str, gold_text: str, answer: dict | None, files: set[str],
                texts: dict[str, str]) -> dict:
    """One judgment row for a field (without task and item keys); ``problem`` set if invalid."""
    row = {"field": field, "label": None, "label_as_given": None, "document_value": None,
           "report_file": None, "quote": None, "reason": None, "quote_ok": None,
           "problem": None, "source": "text"}
    if answer is None:
        row["problem"] = "missing_item"
        return row
    reason = answer.get("reason")
    row["reason"] = reason if isinstance(reason, str) else None
    fields = answer.get("fields")
    entry = fields.get(field) if isinstance(fields, dict) else None
    if not isinstance(entry, dict):
        row["problem"] = "missing_field"
        return row
    label = entry.get("label")
    row["label"] = label if isinstance(label, str) else None
    row["label_as_given"] = row["label"]
    if label not in LABELS:
        row["problem"] = "bad_label"
        return row
    if label == "not_in_documents":
        return row
    value = entry.get("document_value")
    row["document_value"] = None if value is None else str(value)
    report_file = entry.get("report_file")
    quote = entry.get("quote")
    row["report_file"] = report_file if isinstance(report_file, str) else None
    row["quote"] = quote if isinstance(quote, str) else None
    if row["report_file"] not in files:
        row["problem"] = "bad_file"
        return row
    row["source"] = "text" if row["report_file"] in texts else "figure"
    if row["source"] == "text":
        row["quote_ok"] = bool(row["quote"]) and quote_in_text(row["quote"], texts[row["report_file"]])
        if not row["quote_ok"]:
            row["problem"] = "quote_not_found"
            return row
    elif not (row["quote"] or "").strip():
        # A figure quote cannot be checked against text, so it must at least exist.
        row["problem"] = "quote_not_found"
        return row
    document = nb.to_decimal(value)
    if document is None:
        row["problem"] = "value_not_numeric"
        return row
    if label in ("reported", "different_value"):
        if abs(document) not in quote_numbers(row["quote"] or ""):
            if label == "different_value":
                row["problem"] = "value_not_in_quote"
                return row
            # The quote supports the number without printing it: treat as derived.
            label = row["label"] = "derivable"
    gold = nb.to_decimal(gold_text)
    if label in ("reported", "derivable"):
        if not nb.matches(field, document, gold):
            row["problem"] = "value_differs_from_gold"
    elif nb.matches(field, document, gold):
        row["problem"] = "value_equals_gold"
    return row


def cmd_ingest(args) -> int:
    reader = check_reader(args.reader)
    work = work_dir(Path(args.data_root), args.tier)
    frozen = read_frozen(work)
    frozen_sha = hashlib.sha256((work / "frozen.jsonl").read_bytes()).hexdigest()
    judgments: list[dict] = []
    missing, unparseable = [], []
    for task in frozen:
        task_id = task["task_id"]
        files = {f["file"] for f in task["files"]}
        texts = {}
        for entry in task["files"]:
            data = (work / "inputs" / task_id / entry["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise SystemExit(f"report file changed since freeze: {task_id}/{entry['file']}")
            if entry.get("kind", "text") == "text":
                texts[entry["file"]] = normalized(data.decode("utf-8"))
        path = work / "responses" / reader / f"{task_id}.json"
        if not path.exists():
            missing.append(task_id)
            continue
        answers = parse_response(path, task["n_items"])
        if answers is None:
            unparseable.append(task_id)
            continue
        for item in task["items"]:
            for field in item["fields"]:
                row = judge_field(field, item["values"][field], answers.get(item["item"]),
                                  files, texts)
                judgments.append({"task_id": task_id, "item": item["item"], **row,
                                  "frozen_sha256": frozen_sha})
    write_jsonl(work / "judgments" / f"{reader}.jsonl", judgments)
    invalid = [j for j in judgments if j["problem"]]
    write_jsonl(work / "reask" / f"{reader}.jsonl",
                [{"task_id": j["task_id"], "item": j["item"], "field": j["field"],
                  "problem": j["problem"]} for j in invalid])
    expected = sum(len(i["fields"]) for t in frozen for i in t["items"])
    by_problem = dict(sorted(Counter(j["problem"] for j in invalid).items()))
    print(f"ingest {args.tier}/{reader}: tasks expected={len(frozen)} "
          f"present={len(frozen) - len(missing) - len(unparseable)} "
          f"unparseable={len(unparseable)} {unparseable} missing={len(missing)}; "
          f"fields expected={expected} valid={len(judgments) - len(invalid)} "
          f"invalid={len(invalid)} {json.dumps(by_problem)}")
    return 1 if missing or unparseable else 0


def read_judgments(work: Path, reader: str) -> dict[tuple, dict]:
    path = work / "judgments" / f"{check_reader(reader)}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path.as_posix()} not found; run ingest first")
    current = hashlib.sha256((work / "frozen.jsonl").read_bytes()).hexdigest()
    rows = nb.read_jsonl(path)
    if any(j.get("frozen_sha256") != current for j in rows):
        raise SystemExit(f"{path.as_posix()} was not ingested from the current frozen.jsonl; "
                         "ingest the reader again")
    return {(j["task_id"], j["item"], j["field"]): j for j in rows}


def read_adjudications(path: Path, universe: set[tuple]) -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    for row in nb.read_jsonl(path):
        key = (row.get("task_id"), row.get("item"), row.get("field"))
        if key not in universe:
            raise SystemExit(f"adjudication names an unknown field: {key}")
        if row.get("label") not in LABELS:
            raise SystemExit(f"adjudication has an invalid label: {key}")
        if row["label"] == "different_value" and nb.to_decimal(row.get("document_value")) is None:
            raise SystemExit(f"adjudication needs a numeric document_value: {key}")
        out[key] = row
    return out


def same_document_value(a: dict, b: dict) -> bool:
    x = nb.to_decimal(a.get("document_value"))
    y = nb.to_decimal(b.get("document_value"))
    return x is not None and x == y


def valid(judgment: dict | None) -> bool:
    return judgment is not None and judgment.get("problem") is None


def kappa(pairs: list[tuple[str, str]]) -> tuple[float | None, float | None]:
    """(raw agreement, Cohen's kappa) over label pairs."""
    n = len(pairs)
    if not n:
        return None, None
    agree = sum(a == b for a, b in pairs) / n
    expected = sum((sum(a == k for a, _ in pairs) / n) * (sum(b == k for _, b in pairs) / n)
                   for k in LABELS)
    if expected >= 1:
        return agree, None
    return agree, (agree - expected) / (1 - expected)


def judgment_view(judgment: dict | None) -> dict | None:
    if judgment is None:
        return None
    return {k: judgment.get(k) for k in
            ("label", "document_value", "report_file", "quote", "quote_ok", "problem", "source")}


def cmd_summarize(args) -> int:
    data_root = Path(args.data_root)
    work = work_dir(data_root, args.tier)
    frozen = read_frozen(work)
    reads = {name: read_judgments(work, name) for name in (args.reader_a, args.reader_b)}
    ja, jb = reads[args.reader_a], reads[args.reader_b]
    universe = {(t["task_id"], i["item"], f)
                for t in frozen for i in t["items"] for f in i["fields"]}
    adj_path = Path(args.adjudications) if args.adjudications else work / "adjudications.jsonl"
    adjudications = read_adjudications(adj_path, universe) if adj_path.exists() else {}

    final: list[dict] = []
    n_reported_vs_derivable = 0
    n_figure_sourced = 0
    single_valid_by_other_label = Counter()
    pairs: list[tuple[str, str]] = []
    by_item: dict[tuple, list[dict]] = {}
    for task in frozen:
        for item in task["items"]:
            for field in item["fields"]:
                key = (task["task_id"], item["item"], field)
                a, b = ja.get(key), jb.get(key)
                n_figure_sourced += any(valid(j) and j.get("source") == "figure" for j in (a, b))
                label = document_value = None
                if valid(a) and valid(b):
                    pairs.append((a.get("label_as_given", a["label"]),
                                  b.get("label_as_given", b["label"])))
                    same = a["label"] == b["label"]
                    if same and a["label"] == "different_value":
                        same = same_document_value(a, b)
                    status = "agreed" if same else "split"
                    if same:
                        label, document_value = a["label"], a["document_value"]
                    elif {a["label"], b["label"]} == {"reported", "derivable"}:
                        # Scoring treats the two labels alike, so the owner need not settle them.
                        derived = a if a["label"] == "derivable" else b
                        status = "agreed"
                        label, document_value = "derivable", derived["document_value"]
                        n_reported_vs_derivable += 1
                else:
                    status = "incomplete"
                if status in ("split", "incomplete"):
                    candidates = [(j, other) for j, other in ((a, b), (b, a))
                                  if valid(j) and j["label"] in ("reported", "derivable")]
                    if len(candidates) == 1 and candidates[0][0].get("source") != "figure":
                        chosen, other = candidates[0]
                        status = "single_valid"
                        label, document_value = chosen["label"], chosen["document_value"]
                if key in adjudications:
                    status = "adjudicated"
                    label = adjudications[key]["label"]
                    document_value = adjudications[key].get("document_value")
                if status == "single_valid":
                    single_valid_by_other_label[other["label"] if valid(other) else "invalid"] += 1
                row = {"task_id": task["task_id"], "item": item["item"], "field": field,
                       "row_id": item["row_id"], "gold": item["values"][field],
                       "data_type": item["data_type"], "status": status, "label": label,
                       "document_value": document_value,
                       "label_a": a["label"] if valid(a) else None,
                       "label_b": b["label"] if valid(b) else None}
                final.append(row)
                by_item.setdefault((task["task_id"], item["item"]), []).append(row)
    write_jsonl(work / "final.jsonl", final)

    units = build_units(work, frozen, by_item, ja, jb, args)
    write_jsonl(work / "owner_review.jsonl", units)

    agreement, cohen = kappa(pairs)
    confusion = {a: {b: 0 for b in LABELS} for a in LABELS}
    for a, b in pairs:
        confusion[a][b] += 1
    report = {
        "task": "numeric_reference_check", "tier": args.tier,
        "reader_a": args.reader_a, "reader_b": args.reader_b,
        "frozen_sha256": hashlib.sha256((work / "frozen.jsonl").read_bytes()).hexdigest(),
        "n_fields": len(final),
        "n_fields_figure_sourced": n_figure_sourced,
        "by_status": {s: sum(r["status"] == s for r in final) for s in STATUSES},
        "single_valid_by_other_label": dict(sorted(single_valid_by_other_label.items())),
        "by_final_label": {k: sum(r["label"] == k for r in final) for k in LABELS},
        "n_fields_without_final_label": sum(r["label"] is None for r in final),
        "label_confusion_a_by_b": confusion,
        "n_fields_both_valid": len(pairs),
        "n_agreed_reported_vs_derivable": n_reported_vs_derivable,
        "raw_agreement": agreement, "cohen_kappa": cohen,
        "by_data_type": dict(sorted(Counter(r["data_type"] for r in final).items())),
        "by_field": dict(sorted(Counter(r["field"] for r in final).items())),
        "n_review_units": len(units),
        "review_units_by_why": dict(sorted(Counter(u["why"] for u in units).items())),
    }
    write_text(Path(args.report), json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"summarize {args.tier}: fields={report['n_fields']} {json.dumps(report['by_status'])} "
          f"kappa={cohen} review_units={len(units)}")
    return 0


def severity_label(rows: list[dict]) -> str:
    labels = {r["label"] for r in rows}
    return next(k for k in SEVERITY if k in labels)


def build_units(work, frozen, by_item, ja, jb, args) -> list[dict]:
    tasks = {t["task_id"]: t for t in frozen}
    checks: dict[str, dict] = {}

    def unit(key: tuple, rows: list[dict], why: str) -> dict:
        task_id, number = key
        if task_id not in checks:
            path = work / "inputs" / task_id / "check.json"
            checks[task_id] = json.loads(path.read_text(encoding="utf-8"))
        shown = next(i for i in checks[task_id]["items"] if i["item"] == number)
        fields = []
        reasons = {}
        for row in rows:
            k = (task_id, number, row["field"])
            fields.append({"field": row["field"], "gold": row["gold"], "status": row["status"],
                           "label": row["label"], "document_value": row["document_value"],
                           "reader_a": judgment_view(ja.get(k)),
                           "reader_b": judgment_view(jb.get(k))})
            for side, source in (("reader_a", ja), ("reader_b", jb)):
                reason = (source.get(k) or {}).get("reason")
                if reason and side not in reasons:
                    reasons[side] = reason
        return {"task_id": task_id, "item": number, "study": tasks[task_id]["study"],
                "model_item": shown, "gold": shown["gold"], "fields": fields,
                "reasons": reasons, "why": why}

    units = []
    samples: dict[tuple[str, ...], list[tuple[str, tuple, list[dict]]]] = {}
    for key in sorted(by_item):
        rows = by_item[key]
        open_rows = [r for r in rows if r["status"] in ("split", "incomplete")]
        if open_rows:
            why = "split" if any(r["status"] == "split" for r in open_rows) else "incomplete"
            units.append(unit(key, rows, why))
        elif all(r["status"] == "agreed" for r in rows):
            digest = hashlib.sha256(f"{key[0]}:{key[1]}".encode("utf-8")).hexdigest()
            pool = (severity_label(rows),)
            if args.sample_by == "label_and_data_type":
                pool += (rows[0]["data_type"],)
            samples.setdefault(pool, []).append((digest, key, rows))
    for label in LABELS:
        for pool in sorted(k for k in samples if k[0] == label):
            for _, key, rows in sorted(samples[pool], key=lambda s: s[0])[:args.sample_per_label]:
                units.append(unit(key, rows, ":".join(("sample", *pool))))
    return units


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "ingest", "summarize"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--data-root", required=True)
        cmd.add_argument("--tier", required=True, choices=("cc-by", "cc-by-nc"))
        if name == "freeze":
            cmd.add_argument("--force", action="store_true")
        if name == "ingest":
            cmd.add_argument("--reader", required=True)
        if name == "summarize":
            cmd.add_argument("--reader-a", required=True)
            cmd.add_argument("--reader-b", required=True)
            cmd.add_argument("--report", required=True)
            cmd.add_argument("--sample-per-label", type=int, default=15)
            cmd.add_argument("--sample-by", choices=("label", "label_and_data_type"), default="label")
            cmd.add_argument("--adjudications", default=None)
    args = parser.parse_args()
    return {"freeze": cmd_freeze, "ingest": cmd_ingest,
            "summarize": cmd_summarize}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
