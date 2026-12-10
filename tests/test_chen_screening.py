import csv
import json

import pytest

from cochrane_bench.corpus.manifest import write_jsonl_atomic
from cochrane_bench.data_io import chen_screening as cs
from cochrane_bench.schemas import ExternalScreeningRecord


def _write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def test_cochrane_id_from_text():
    url = "https://www.cochranelibrary.com/cdsr/doi/10.1002/14651858.CD001561.pub3/full"
    assert cs.cochrane_id_from_text(url) == "CD001561"
    assert cs.cochrane_id_from_text("no id here") is None


def test_cochrane_id_from_text_methodology_review():
    # Methodology Reviews use "MR..." rather than "CD..." -- must not be dropped.
    url = "https://www.cochranelibrary.com/cdsr/doi/10.1002/14651858.MR000001.pub2/full"
    assert cs.cochrane_id_from_text(url) == "MR000001"
    assert cs.cochrane_id_from_text("CD011218_data_cleaned.csv") == "CD011218"


def test_map_main_label_three_way():
    assert cs._map_main_label("1.0") == "included"
    assert cs._map_main_label("1") == "included"
    assert cs._map_main_label("0.5") == "excluded_fulltext"
    assert cs._map_main_label("0.0") == "excluded_title_abstract"


def test_iter_main_split_parses_rows(tmp_path):
    header = [
        "",
        "Review_URL",
        "Review_Title",
        "Background",
        "Objective",
        "Selection_criteria",
        "Title",
        "Abstract_clean",
        "label",
    ]
    rows = [
        [
            "0",
            "https://www.cochranelibrary.com/cdsr/doi/10.1002/14651858.CD001561.pub3/full",
            "Multiple risk factor interventions",
            "bg text",
            "obj text",
            "sel text",
            "Some trial",
            "abs text",
            "1.0",
        ],
        [
            "1",
            "https://www.cochranelibrary.com/cdsr/doi/10.1002/14651858.CD001561.pub3/full",
            "Multiple risk factor interventions",
            "bg text",
            "obj text",
            "sel text",
            "Irrelevant paper",
            "abs text 2",
            "0.0",
        ],
    ]
    csv_path = tmp_path / "val_set.csv"
    _write_csv(csv_path, header, rows)

    records = list(cs.iter_main_split(csv_path, "val"))
    assert len(records) == 2
    assert records[0].cochrane_id == "CD001561"
    assert records[0].split == "val"
    assert records[0].label == "included"
    assert records[0].title == "Some trial"
    assert records[1].label == "excluded_title_abstract"


def test_iter_main_split_skips_row_without_cochrane_id(tmp_path):
    header = [
        "",
        "Review_URL",
        "Review_Title",
        "Background",
        "Objective",
        "Selection_criteria",
        "Title",
        "Abstract_clean",
        "label",
    ]
    rows = [["0", "https://example.com/no-cd-here", "T", "", "", "", "Title", "Abs", "1.0"]]
    csv_path = tmp_path / "val_set.csv"
    _write_csv(csv_path, header, rows)

    assert list(cs.iter_main_split(csv_path, "val")) == []


def test_iter_manual_search_parses_tagged_fields(tmp_path):
    header = ["", "Publication Year", "Author", "Review_data", "Title_Abstract", "included"]
    review_data = (
        "[RTI] Seat belt review [BG] background text [OBJ] objective text "
        "[SEL] selection text"
    )
    row_included = [
        "0",
        "2021",
        "Zhang, K.",
        review_data,
        "[TIT] A relevant trial [ABS] abstract text here",
        "True",
    ]
    row_excluded = [
        "1",
        "2020",
        "Someone",
        review_data,
        "[TIT] An unrelated paper [ABS] other abstract",
        "False",
    ]
    csv_path = tmp_path / "CD011218_data_cleaned.csv"
    _write_csv(csv_path, header, [row_included, row_excluded])

    records = list(cs.iter_manual_search(csv_path))
    assert len(records) == 2
    assert records[0].cochrane_id == "CD011218"
    assert records[0].split == "manual_search"
    assert records[0].review_title == "Seat belt review"
    assert records[0].background == "background text"
    assert records[0].title == "A relevant trial"
    assert records[0].abstract == "abstract text here"
    assert records[0].label == "included"
    assert records[0].pub_year == 2021
    assert records[1].label == "excluded"


def test_convert_all_end_to_end(tmp_path):
    """convert_all extracts the nested zips and writes JSONL, skipping
    already-converted splits unless force=True."""
    import zipfile

    chen_dir = tmp_path / "chen"
    chen_dir.mkdir()

    header = [
        "",
        "Review_URL",
        "Review_Title",
        "Background",
        "Objective",
        "Selection_criteria",
        "Title",
        "Abstract_clean",
        "label",
    ]
    main_csv = tmp_path / "20240827_val_set.csv"
    _write_csv(
        main_csv,
        header,
        [["0", "https://x/CD000001", "R", "b", "o", "s", "T", "A", "1.0"]],
    )
    manual_header = ["", "Publication Year", "Author", "Review_data", "Title_Abstract", "included"]
    manual_csv = tmp_path / "CD000002_data_cleaned.csv"
    _write_csv(
        manual_csv,
        manual_header,
        [["0", "2022", "A", "[RTI] R [BG] b [OBJ] o [SEL] s", "[TIT] T [ABS] A", "True"]],
    )

    inner_main_zip = tmp_path / "inner_main.zip"
    with zipfile.ZipFile(inner_main_zip, "w") as zf:
        zf.write(main_csv, arcname="20240827_val_set.csv")
    inner_manual_zip = tmp_path / "inner_manual.zip"
    with zipfile.ZipFile(inner_manual_zip, "w") as zf:
        zf.write(manual_csv, arcname="CD000002_data_cleaned.csv")

    outer_zip = chen_dir / cs.RAW_ZIP_NAME
    with zipfile.ZipFile(outer_zip, "w") as zf:
        zf.write(inner_main_zip, arcname=cs._INNER_MAIN_ZIP)
        zf.write(inner_manual_zip, arcname=cs._INNER_MANUAL_ZIP)

    counts = cs.convert_all(chen_dir, splits=["val"], include_manual_search=True)
    assert counts == {"val": 1, "manual_search": 1}
    assert (chen_dir / "processed" / "val.jsonl").exists()
    assert (chen_dir / "processed" / "manual_search.jsonl").exists()

    # re-run without force -> skipped (no new work reported)
    counts2 = cs.convert_all(chen_dir, splits=["val"], include_manual_search=True)
    assert counts2 == {}


# ---------------------------------------------------------------------------
# candidate_id
# ---------------------------------------------------------------------------
def test_iter_main_split_candidate_id_format_and_uniqueness(tmp_path):
    header = [
        "",
        "Review_URL",
        "Review_Title",
        "Background",
        "Objective",
        "Selection_criteria",
        "Title",
        "Abstract_clean",
        "label",
    ]
    rows = [
        ["0", "https://x/10.1002/14651858.CD001561.pub3", "R", "b", "o", "s", "T0", "A0", "1.0"],
        ["1", "https://x/10.1002/14651858.CD001561.pub3", "R", "b", "o", "s", "T1", "A1", "0.0"],
    ]
    csv_path = tmp_path / "20240827_random_test_set.csv"
    _write_csv(csv_path, header, rows)

    records = list(cs.iter_main_split(csv_path, "random_test"))
    assert len(records) == 2
    assert records[0].candidate_id == (
        f"chen:{cs.CHEN_DATASET_VERSION}:20240827_random_test_set.csv:0"
    )
    assert records[1].candidate_id == (
        f"chen:{cs.CHEN_DATASET_VERSION}:20240827_random_test_set.csv:1"
    )
    assert len({r.candidate_id for r in records}) == 2


def test_iter_manual_search_candidate_id_format_and_uniqueness(tmp_path):
    header = ["", "Publication Year", "Author", "Review_data", "Title_Abstract", "included"]
    review_data = "[RTI] R [BG] b [OBJ] o [SEL] s"
    rows = [
        ["0", "2021", "A", review_data, "[TIT] T0 [ABS] A0", "True"],
        ["1", "2020", "B", review_data, "[TIT] T1 [ABS] A1", "False"],
    ]
    csv_path = tmp_path / "CD011218_data_cleaned.csv"
    _write_csv(csv_path, header, rows)

    records = list(cs.iter_manual_search(csv_path))
    assert len(records) == 2
    assert records[0].candidate_id == (
        f"chen:{cs.CHEN_DATASET_VERSION}:CD011218_data_cleaned.csv:0"
    )
    assert records[1].candidate_id == (
        f"chen:{cs.CHEN_DATASET_VERSION}:CD011218_data_cleaned.csv:1"
    )
    assert len({r.candidate_id for r in records}) == 2


def test_iter_main_split_missing_raw_index_raises(tmp_path):
    header = [
        "",
        "Review_URL",
        "Review_Title",
        "Background",
        "Objective",
        "Selection_criteria",
        "Title",
        "Abstract_clean",
        "label",
    ]
    rows = [["", "https://x/10.1002/14651858.CD001561.pub3", "R", "b", "o", "s", "T", "A", "1.0"]]
    csv_path = tmp_path / "20240827_val_set.csv"
    _write_csv(csv_path, header, rows)

    with pytest.raises(ValueError):
        list(cs.iter_main_split(csv_path, "val"))


def test_iter_manual_search_missing_raw_index_raises(tmp_path):
    header = ["", "Publication Year", "Author", "Review_data", "Title_Abstract", "included"]
    rows = [["", "2021", "A", "[RTI] R [BG] b [OBJ] o [SEL] s", "[TIT] T [ABS] A", "True"]]
    csv_path = tmp_path / "CD011218_data_cleaned.csv"
    _write_csv(csv_path, header, rows)

    with pytest.raises(ValueError):
        list(cs.iter_manual_search(csv_path))


def test_convert_all_duplicate_raw_index_raises(tmp_path):
    """A hand-corrupted CSV with a duplicate "" index value must raise a
    ValueError naming the duplicate during convert_all's write loop, not
    silently produce a JSONL with a duplicate candidate_id."""
    import zipfile

    chen_dir = tmp_path / "chen"
    chen_dir.mkdir()

    header = [
        "",
        "Review_URL",
        "Review_Title",
        "Background",
        "Objective",
        "Selection_criteria",
        "Title",
        "Abstract_clean",
        "label",
    ]
    main_csv = tmp_path / "20240827_val_set.csv"
    _write_csv(
        main_csv,
        header,
        [
            ["0", "https://x/CD000001", "R", "b", "o", "s", "T0", "A0", "1.0"],
            ["0", "https://x/CD000001", "R", "b", "o", "s", "T1", "A1", "0.0"],
        ],
    )
    # ensure_extracted always extracts both inner zips regardless of
    # include_manual_search, so a valid (non-duplicated) manual_search CSV
    # must still be present in the fixture.
    manual_header = ["", "Publication Year", "Author", "Review_data", "Title_Abstract", "included"]
    manual_csv = tmp_path / "CD000002_data_cleaned.csv"
    _write_csv(
        manual_csv,
        manual_header,
        [["0", "2022", "A", "[RTI] R [BG] b [OBJ] o [SEL] s", "[TIT] T [ABS] A", "True"]],
    )

    inner_main_zip = tmp_path / "inner_main.zip"
    with zipfile.ZipFile(inner_main_zip, "w") as zf:
        zf.write(main_csv, arcname="20240827_val_set.csv")
    inner_manual_zip = tmp_path / "inner_manual.zip"
    with zipfile.ZipFile(inner_manual_zip, "w") as zf:
        zf.write(manual_csv, arcname="CD000002_data_cleaned.csv")

    outer_zip = chen_dir / cs.RAW_ZIP_NAME
    with zipfile.ZipFile(outer_zip, "w") as zf:
        zf.write(inner_main_zip, arcname=cs._INNER_MAIN_ZIP)
        zf.write(inner_manual_zip, arcname=cs._INNER_MANUAL_ZIP)

    with pytest.raises(ValueError):
        cs.convert_all(chen_dir, splits=["val"], include_manual_search=False)


# ---------------------------------------------------------------------------
# build_fulltext_pool
# ---------------------------------------------------------------------------
def _write_external_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")


def _rec(candidate_id, label, split="val"):
    return ExternalScreeningRecord(
        candidate_id=candidate_id,
        split=split,
        cochrane_id="CD000001",
        title="T",
        abstract="A",
        label=label,
    )


def test_build_fulltext_pool_allowlist_filter(tmp_path):
    processed_dir = tmp_path / "processed"
    valid_records = [
        _rec("c1", "included"),
        _rec("c2", "excluded_fulltext"),
        _rec("c3", "excluded_title_abstract"),
    ]
    # ExternalScreeningRecord's label is a Literal that rejects an arbitrary
    # bogus value at construction time -- write raw JSON directly for that one
    # row to simulate a malformed upstream file without fighting Pydantic
    # validation on construction.
    in_path = processed_dir / "val.jsonl"
    in_path.parent.mkdir(parents=True, exist_ok=True)
    with in_path.open("w", encoding="utf-8") as fh:
        for rec in valid_records:
            fh.write(rec.model_dump_json() + "\n")
        bogus = json.loads(valid_records[0].model_dump_json())
        bogus["candidate_id"] = "c4"
        bogus["label"] = "bogus_label_value"
        fh.write(json.dumps(bogus) + "\n")

    n = cs.build_fulltext_pool(processed_dir, "val")
    assert n == 2
    out_path = processed_dir / "val_fulltext.jsonl"
    assert out_path.exists()
    kept_ids = {
        json.loads(line)["candidate_id"] for line in out_path.read_text(encoding="utf-8").splitlines()
    }
    assert kept_ids == {"c1", "c2"}


def test_build_fulltext_pool_manual_search_raises(tmp_path):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True)
    with pytest.raises(ValueError):
        cs.build_fulltext_pool(processed_dir, "manual_search")


def test_build_fulltext_pool_resume_guard(tmp_path):
    processed_dir = tmp_path / "processed"
    _write_external_jsonl(processed_dir / "val.jsonl", [_rec("c1", "included")])
    out_path = processed_dir / "val_fulltext.jsonl"

    n1 = cs.build_fulltext_pool(processed_dir, "val")
    assert n1 == 1
    assert out_path.exists()

    # add a new row to the input; without force, output must not change.
    _write_external_jsonl(
        processed_dir / "val.jsonl",
        [_rec("c1", "included"), _rec("c2", "excluded_fulltext")],
    )
    n2 = cs.build_fulltext_pool(processed_dir, "val", force=False)
    assert n2 == 0
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1

    n3 = cs.build_fulltext_pool(processed_dir, "val", force=True)
    assert n3 == 2
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


# ---------------------------------------------------------------------------
# write_jsonl_atomic
# ---------------------------------------------------------------------------
def test_write_jsonl_atomic_full_success(tmp_path):
    path = tmp_path / "out.jsonl"
    write_jsonl_atomic(path, [_rec("c1", "included"), _rec("c2", "excluded_fulltext")])
    assert path.exists()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    # no leftover tmp artifact
    assert not list(tmp_path.glob("*.tmp"))


def test_write_jsonl_atomic_failure_leaves_target_untouched(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text('{"pre-existing": true}\n', encoding="utf-8")

    def _boom():
        yield _rec("c1", "included")
        raise RuntimeError("simulated mid-write failure")

    with pytest.raises(RuntimeError):
        write_jsonl_atomic(path, _boom())

    # target untouched -- still the pre-existing content, not truncated/partial.
    assert path.read_text(encoding="utf-8") == '{"pre-existing": true}\n'

    # a .tmp artifact may be left behind, but a resume-guard checking `path`
    # (not `path.with_suffix(path.suffix + ".tmp")`) must not be fooled by it.
    assert path.exists()
    tmp_candidates = list(tmp_path.glob("*.tmp"))
    assert len(tmp_candidates) == 1
    assert tmp_candidates[0] != path


def test_write_jsonl_atomic_failure_no_preexisting_target(tmp_path):
    """When the target never existed, a failed write must not create it (a
    resume-guard's `.exists()` check must still see it as not-yet-built)."""
    path = tmp_path / "out.jsonl"

    def _boom():
        yield _rec("c1", "included")
        raise RuntimeError("simulated mid-write failure")

    with pytest.raises(RuntimeError):
        write_jsonl_atomic(path, _boom())

    assert not path.exists()
