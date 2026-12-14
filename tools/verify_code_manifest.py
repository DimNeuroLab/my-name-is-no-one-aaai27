#!/usr/bin/env python3
"""Verify that CODE_MANIFEST.tsv completely and exactly covers the package.

CODE_MANIFEST.tsv itself is excluded to avoid a recursive hash. Every other
regular file must occur exactly once with its current byte size and SHA-256.
"""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


LOCAL_PARTS = {".git", ".venv", "__pycache__", ".ipynb_checkpoints", ".pytest_cache"}
LOCAL_DIRS = (
    "core_benchmark/analysis/data/", "core_benchmark/analysis/plots/", "core_benchmark/plots/",
    "controls/shared_order/recomputed/",
    "gemma4/route_audit/recomputed/",
)


def _is_local_output(rel: Path) -> bool:
    """Files created by installing or rerunning analyses, not part of the package."""
    if rel.name == ".DS_Store" or LOCAL_PARTS.intersection(rel.parts):
        return True
    if rel.parts[0].startswith("_reproduced"):
        return True
    return rel.as_posix().startswith(LOCAL_DIRS)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    manifest = root / "CODE_MANIFEST.tsv"
    rows: dict[str, tuple[int, str]] = {}
    duplicates: list[str] = []
    with manifest.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        expected = {"path", "size_bytes", "sha256"}
        if set(reader.fieldnames or []) != expected:
            print(f"FAIL: unexpected manifest columns: {reader.fieldnames}", file=sys.stderr)
            return 1
        for row in reader:
            rel = row["path"]
            if rel in rows:
                duplicates.append(rel)
            rows[rel] = (int(row["size_bytes"]), row["sha256"])

    actual = {
        p.relative_to(root).as_posix(): p
        for p in root.rglob("*")
        if p.is_file() and p.name != "CODE_MANIFEST.tsv"
        and not _is_local_output(p.relative_to(root))
    }
    problems: list[str] = []
    if duplicates:
        problems.append("duplicate entries: " + ", ".join(sorted(set(duplicates))))
    missing = sorted(set(actual) - set(rows))
    stale = sorted(set(rows) - set(actual))
    if missing:
        problems.append("files missing from manifest: " + ", ".join(missing))
    if stale:
        problems.append("manifest paths absent from package: " + ", ".join(stale))

    for rel in sorted(set(actual) & set(rows)):
        path = actual[rel]
        expected_size, expected_hash = rows[rel]
        size = path.stat().st_size
        digest = sha256(path)
        if size != expected_size:
            problems.append(f"size mismatch {rel}: {size} != {expected_size}")
        if digest != expected_hash:
            problems.append(f"SHA-256 mismatch {rel}: {digest} != {expected_hash}")

    if problems:
        print("FAIL: CODE_MANIFEST.tsv verification", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print(f"PASS: manifest covers all {len(actual)} package files (excluding CODE_MANIFEST.tsv)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
