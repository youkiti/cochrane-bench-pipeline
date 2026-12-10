"""JSONL read/write helpers for corpus manifests and gold files.

All long-running loops flush to disk one record at a time (an inherited
convention) so that a crash mid-run loses at most one item and ``--resume`` can
skip completed work.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Iterator, Type, TypeVar

from pydantic import BaseModel

from cochrane_bench.schemas import CorpusManifestEntry

T = TypeVar("T", bound=BaseModel)


def append_jsonl(path: Path, model: BaseModel) -> None:
    """Append one model as a JSON line, creating parent dirs as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(model.model_dump_json() + "\n")


def write_jsonl(path: Path, models: Iterable[BaseModel]) -> None:
    """(Re)write a whole JSONL file from an iterable of models."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for model in models:
            fh.write(model.model_dump_json() + "\n")


def write_jsonl_atomic(path: Path, models: Iterable[BaseModel]) -> None:
    """Crash-safe variant of :func:`write_jsonl` for large writes (e.g. the
    Chen ``dev`` split at ~1.3GB): writes to a temp file in the *same*
    directory as ``path`` (required for ``os.replace`` to be atomic across
    filesystems) and only ``os.replace``s it into place once the write
    completes. If ``models`` raises partway through, the temp file is left
    behind (harmless -- ``path`` itself was never touched) instead of leaving
    a truncated/corrupt ``path`` that a resume-guard would mistake for
    complete output. Kept separate from :func:`write_jsonl` -- that function
    is used by many other, much smaller, call sites where this risk doesn't
    apply."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for model in models:
            fh.write(model.model_dump_json() + "\n")
    os.replace(tmp_path, path)


def read_jsonl(path: Path, model_cls: Type[T]) -> list[T]:
    """Read a JSONL file into a list of models (empty list if missing)."""
    if not path.exists():
        return []
    out: list[T] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(model_cls.model_validate_json(line))
    return out


def iter_manifest(path: Path) -> Iterator[CorpusManifestEntry]:
    """Stream a corpus manifest one entry at a time."""
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield CorpusManifestEntry.model_validate_json(line)


def read_manifest(path: Path) -> list[CorpusManifestEntry]:
    return list(iter_manifest(path))


def manifest_pmcids(path: Path) -> set[str]:
    """PMCIDs already present in a manifest (for --resume dedup)."""
    return {entry.pmcid for entry in iter_manifest(path)}


def iter_jsonl_fields(path: Path, fields: list[str]) -> Iterator[dict]:
    """Stream only the named fields out of a JSONL file (json.loads per line,
    no Pydantic model construction) -- for scoring a huge file (the Chen `dev`
    split is ~467k rows / ~1.3GB) without materializing full records."""
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                data = json.loads(line)
                yield {k: data.get(k) for k in fields}
