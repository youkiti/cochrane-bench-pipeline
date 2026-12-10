"""Paired record and included-study comparisons on the same OA population."""

from pathlib import Path
import json

from cochrane_bench.corpus.manifest import read_jsonl, write_jsonl_atomic
from cochrane_bench.eval.scoring import score_file, _check_no_duplicate_pmcids
from cochrane_bench.schemas import ScreeningDataset, Task2Gold


def _table():
    return dict(both_correct=0, abstract_only_correct=0, fulltext_only_correct=0, both_wrong=0,
                missing_abstract=0, missing_fulltext=0)


def _add(table, abstract, fulltext):
    if abstract is None:
        table["missing_abstract"] += 1
    if fulltext is None:
        table["missing_fulltext"] += 1
    if abstract is None or fulltext is None:
        return
    key = ("both_correct" if abstract and fulltext else "abstract_only_correct" if abstract
           else "fulltext_only_correct" if fulltext else "both_wrong")
    table[key] += 1


def compare_screening_fulltext(abstract_pred_path, fulltext_pred_path, gold_oa_path, out_path) -> dict:
    gold_oa_path, out_path = Path(gold_oa_path), Path(out_path)
    sources = []
    for kind, path in (("gold", gold_oa_path), ("abstract", Path(abstract_pred_path)),
                       ("fulltext", Path(fulltext_pred_path))):
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = read_jsonl(path, ScreeningDataset)
        _check_no_duplicate_pmcids(rows, kind, path)
        sources.append({r.pmcid: r for r in rows})
    golds, abstracts, fulltexts = sources
    restricted = []
    for pmcid, row in abstracts.items():
        if pmcid in golds:
            pmids = {r.pmid for r in golds[pmcid].records}
            restricted.append(row.model_copy(update={"records": [r for r in row.records if r.pmid in pmids]}))
    restricted_path = out_path.with_name(out_path.stem + ".abstract_restricted.jsonl")
    write_jsonl_atomic(restricted_path, sorted(restricted, key=lambda r: r.pmcid))
    scores = {}
    for name, path in (("abstract", restricted_path), ("fulltext", Path(fulltext_pred_path))):
        result = score_file("task2_fulltext", path, gold_oa_path)
        result.pop("per_review", None)
        scores[name] = result
    mapping_path = gold_oa_path.parent / "task2_search_screen.jsonl"
    if not mapping_path.is_file():
        raise FileNotFoundError(mapping_path)
    mappings = {r.pmcid: r.pmid_to_study_id for r in read_jsonl(mapping_path, Task2Gold)}
    paired = {name: _table() for name in ("overall", "included", "excluded")}
    studies_table = _table()
    for pmcid, gold in golds.items():
        a = {r.pmid: r.label for r in abstracts[pmcid].records} if pmcid in abstracts else {}
        f = {r.pmid: r.label for r in fulltexts[pmcid].records} if pmcid in fulltexts else {}
        studies = {}
        for record in gold.records:
            ac = a[record.pmid] == record.label if record.pmid in a else None
            fc = f[record.pmid] == record.label if record.pmid in f else None
            _add(paired["overall"], ac, fc)
            _add(paired[record.label], ac, fc)
            if record.label != "included":
                continue
            study_ids = mappings.get(pmcid, {}).get(record.pmid, [])
            # Exact identity rule from metrics.score_task2_study_level:
            # studies = {("study", sid) for sid in study_ids} if study_ids else {("pmid", record.pmid)}
            keys = {("study", sid) for sid in study_ids} if study_ids else {("pmid", record.pmid)}
            for key in keys:
                studies.setdefault(key, []).append(record.pmid)
        for pmids in studies.values():
            def found(pred):
                if any(pred.get(p) == "included" for p in pmids):
                    return True
                if any(p not in pred for p in pmids):
                    return None
                return False
            _add(studies_table, found(a), found(f))
    report = {"scores": scores, "paired_records": paired, "paired_included_studies": studies_table}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
