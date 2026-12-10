"""Canonical record hashing, shared across `release/` (Zenodo bundle
export/verify, issue #14) and `eval/` (gold-review verdict provenance,
issue #17's follow-on completeness/provenance work).

Lives here rather than in `release/export.py` (where it originated) because
`eval/` importing from `release/` would be a layering violation --
`release/` is downstream of `eval/`+`tasks/`, not the other way around. Pure,
offline, no dependency on anything else in this package.
"""

from __future__ import annotations

import hashlib
import json


def canonical_record_json(record: dict) -> str:
    """Canonical JSON serialization for record hashing.

    Any two callers that need to agree on a record's hash (e.g.
    `release.export.export_release`/`verify_release`, or a gold-review
    verdict's `gold_hash` and a freshly-loaded gold row) must reproduce this
    EXACTLY (same key order, same separators, same ASCII handling) --
    hence this is the single named function every caller uses, rather than
    each inlining its own ``json.dumps(...)`` that could silently drift
    apart. ``sort_keys=True`` makes the hash independent of a Pydantic
    model's field-declaration order (or dict insertion order generally);
    ``separators=(",", ":")`` removes incidental whitespace; ``ensure_ascii=
    False`` keeps non-ASCII review text (Cochrane content is not
    English-only) from being escaped, which would otherwise make the hash
    depend on an arbitrary escaping convention rather than the content
    itself.
    """
    return json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def record_sha256(record: dict) -> str:
    """sha256 hex digest of :func:`canonical_record_json`'s UTF-8 bytes."""
    return hashlib.sha256(canonical_record_json(record).encode("utf-8")).hexdigest()
