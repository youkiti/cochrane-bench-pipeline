"""Tests for `tasks/task2_label_conflicts.py` -- resolving a Task 2 gold PMID
that lands in BOTH `included_pmids` and `excluded_pmids` for the same review
(owner decision, 2026-09-22; see `corpus/policy.py`'s module docstring and
`schemas.Task2LabelConflict`). Pure logic, offline.
"""

from __future__ import annotations

import pytest

from cochrane_bench.hashing import record_sha256
from cochrane_bench.schemas import ExcludedStudyReason, Task2Gold, Task2LabelConflict
from cochrane_bench.tasks.task2_label_conflicts import resolve_task2_label_conflicts


def _gold(**kwargs) -> Task2Gold:
    kwargs.setdefault("pmcid", "PMC1")
    kwargs.setdefault("tier", "cc-by")
    return Task2Gold(**kwargs)


def test_default_resolution_is_duplicate_reference_included():
    gold = _gold(
        included_pmids=["11"],
        excluded_pmids=["11", "22"],
        excluded_reasons=[
            ExcludedStudyReason(study_id="StudyB", pmids=["11"], reason="Duplicate"),
            ExcludedStudyReason(study_id="StudyC", pmids=["22"], reason="Wrong population"),
        ],
        pmid_to_study_id={"11": ["studya", "studyb"], "22": ["studyc"]},
    )
    resolved = resolve_task2_label_conflicts(gold, {})

    assert resolved.included_pmids == ["11"]
    assert resolved.excluded_pmids == ["22"]

    # The excluded-side reason ROW survives even though its pmids list is
    # now empty -- it is still real Task 2(b) gold about that study.
    by_study_id = {r.study_id: r for r in resolved.excluded_reasons}
    assert set(by_study_id) == {"StudyB", "StudyC"}
    assert by_study_id["StudyB"].pmids == []
    assert by_study_id["StudyB"].reason == "Duplicate"
    assert by_study_id["StudyC"].pmids == ["22"]

    assert len(resolved.label_conflicts) == 1
    conflict = resolved.label_conflicts[0]
    assert conflict.pmid == "11"
    assert conflict.resolved_label == "included"
    assert conflict.kind == "duplicate_reference"
    assert conflict.excluded_study_ids == ["StudyB"]
    # "studyb" (case-insensitive) is removed from the pmid_to_study_id value
    # set, leaving only "studya".
    assert conflict.included_study_ids == ["studya"]
    assert conflict.excluded_reason == "Duplicate"
    assert conflict.note == ""


def test_misattribution_override_resolves_to_excluded():
    gold = _gold(
        included_pmids=["11", "44"],
        excluded_pmids=["44", "22"],
        excluded_reasons=[
            ExcludedStudyReason(study_id="Chan 2014", pmids=["44"], reason="Wrong study"),
        ],
        pmid_to_study_id={"44": ["romio study 2012"]},
    )
    misattributions = {"44": ("excluded", "owner-confirmed: PMID belongs to Chan 2014")}
    resolved = resolve_task2_label_conflicts(gold, misattributions)

    assert resolved.included_pmids == ["11"]
    assert resolved.excluded_pmids == ["44", "22"]
    # excluded_reasons untouched on the "excluded" resolution path.
    assert resolved.excluded_reasons[0].pmids == ["44"]

    assert len(resolved.label_conflicts) == 1
    conflict = resolved.label_conflicts[0]
    assert conflict.pmid == "44"
    assert conflict.resolved_label == "excluded"
    assert conflict.kind == "misattributed_pmid"
    assert conflict.note == "owner-confirmed: PMID belongs to Chan 2014"
    assert conflict.excluded_study_ids == ["Chan 2014"]
    assert conflict.included_study_ids == ["romio study 2012"]


def test_no_conflict_gold_is_byte_identical():
    gold = _gold(
        included_pmids=["11"],
        excluded_pmids=["22"],
        excluded_reasons=[
            ExcludedStudyReason(study_id="StudyC", pmids=["22"], reason="Wrong population"),
        ],
    )
    resolved = resolve_task2_label_conflicts(gold, {})
    assert resolved.model_dump(mode="json") == gold.model_dump(mode="json")


def test_stale_misattribution_entry_raises():
    gold = _gold(included_pmids=["11"], excluded_pmids=["22"])
    with pytest.raises(ValueError) as exc_info:
        resolve_task2_label_conflicts(gold, {"99": ("excluded", "stale note")})
    message = str(exc_info.value)
    assert "PMC1" in message
    assert "99" in message


def test_stale_misattribution_entry_raises_even_when_both_is_empty():
    # No conflict at all on this review -- a fully-stale
    # TASK2_PMID_MISATTRIBUTIONS entry must still be caught, not silently
    # ignored because `both` is empty.
    gold = _gold(included_pmids=["11"], excluded_pmids=[])
    with pytest.raises(ValueError):
        resolve_task2_label_conflicts(gold, {"11": ("excluded", "stale note")})


def test_pmid_to_study_id_is_never_modified():
    original_map = {"11": ["studya", "studyb"], "22": ["studyc"]}
    gold = _gold(
        included_pmids=["11"],
        excluded_pmids=["11", "22"],
        excluded_reasons=[
            ExcludedStudyReason(study_id="StudyB", pmids=["11"], reason="Duplicate"),
        ],
        pmid_to_study_id=dict(original_map),
    )
    resolved = resolve_task2_label_conflicts(gold, {})
    assert resolved.pmid_to_study_id == original_map


def test_input_gold_is_not_mutated():
    gold = _gold(
        included_pmids=["11"],
        excluded_pmids=["11", "22"],
        excluded_reasons=[
            ExcludedStudyReason(study_id="StudyB", pmids=["11"], reason="Duplicate"),
        ],
    )
    resolve_task2_label_conflicts(gold, {})
    assert gold.excluded_pmids == ["11", "22"]
    assert gold.excluded_reasons[0].pmids == ["11"]
    assert gold.label_conflicts == []


def test_empty_label_conflicts_omitted_from_serialized_json():
    """Commander review fix (2026-09-22): a review with no conflict must not
    grow a `"label_conflicts": []` key -- that would change every Task 2
    gold row's serialized JSON (and therefore its gold-review hash, see
    `eval/audit_worklist.py`'s `record_sha256(row.model_dump(mode="json"))`)
    even though nothing about that review's gold actually changed."""
    gold = _gold(included_pmids=["11"], excluded_pmids=["22"])
    assert "label_conflicts" not in gold.model_dump(mode="json")
    assert "label_conflicts" not in gold.model_dump()
    assert "label_conflicts" not in gold.model_dump_json()


def test_no_conflict_gold_hash_matches_pre_field_shape():
    """Direct confirmation that the hash `eval/audit_worklist.py` computes
    is unchanged by adding `label_conflicts` to the schema, for a review
    with no conflict: the SAME dict with the `label_conflicts` key removed
    entirely (the pre-this-feature shape) must hash identically."""
    gold = _gold(included_pmids=["11"], excluded_pmids=["22"])
    dumped = gold.model_dump(mode="json")
    assert "label_conflicts" not in dumped

    pre_feature_shape = dict(dumped)
    pre_feature_shape.pop("label_conflicts", None)  # no-op: already absent
    assert record_sha256(dumped) == record_sha256(pre_feature_shape)


def test_conflict_gold_serializes_label_conflicts():
    gold = _gold(
        included_pmids=["11"],
        excluded_pmids=[],
        label_conflicts=[
            Task2LabelConflict(
                pmid="11",
                resolved_label="included",
                kind="duplicate_reference",
                included_study_ids=["studya"],
                excluded_study_ids=["studyb"],
                excluded_reason="Duplicate",
            ),
        ],
    )
    dumped = gold.model_dump(mode="json")
    assert "label_conflicts" in dumped
    assert dumped["label_conflicts"] == [
        {
            "pmid": "11",
            "resolved_label": "included",
            "kind": "duplicate_reference",
            "included_study_ids": ["studya"],
            "excluded_study_ids": ["studyb"],
            "excluded_reason": "Duplicate",
            "note": "",
        }
    ]


def test_roundtrip_from_json_with_no_label_conflicts_key():
    """A gold row serialized while empty (no `label_conflicts` key at all)
    reads back in with `label_conflicts == []`, via the field's own
    `default_factory=list` -- exactly like any other field JSON never had
    until it was added."""
    gold = _gold(included_pmids=["11"], excluded_pmids=["22"])
    json_str = gold.model_dump_json()
    assert "label_conflicts" not in json_str
    roundtripped = Task2Gold.model_validate_json(json_str)
    assert roundtripped.label_conflicts == []


def test_label_conflicts_sorted_by_pmid():
    # Lexical, not numeric, sort -- "300" < "40" as strings -- so this also
    # pins down which ordering rule applies, not just that ordering is
    # deterministic.
    gold = _gold(
        included_pmids=["40", "300"],
        excluded_pmids=["40", "300"],
    )
    resolved = resolve_task2_label_conflicts(gold, {})
    assert [c.pmid for c in resolved.label_conflicts] == ["300", "40"]
