"""Safe I/O and persistent Google Drive synchronization helpers."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import yaml


def ensure_dir(path: Path | str) -> Path:
    """Ensure directory exists and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(data: Any, output_path: Path | str, indent: int = 2) -> Path:
    """Atomically write JSON data to disk."""
    out = Path(output_path)
    ensure_dir(out.parent)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, default=str)
    tmp.replace(out)
    return out


def write_yaml(data: Any, output_path: Path | str) -> Path:
    """Atomically write YAML data to disk preserving key order."""
    out = Path(output_path)
    ensure_dir(out.parent)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
    tmp.replace(out)
    return out


def write_csv(
    rows: Iterable[Dict[str, Any]],
    output_path: Path | str,
    fieldnames: Optional[Sequence[str]] = None,
) -> Path:
    """Write a sequence of dictionaries to CSV."""
    out = Path(output_path)
    ensure_dir(out.parent)
    row_list: List[Dict[str, Any]] = list(rows)
    if fieldnames is None:
        if row_list:
            fieldnames = list(row_list[0].keys())
        else:
            fieldnames = []

    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(row_list)
    tmp.replace(out)
    return out


def safe_copy_file(src: Path | str, dst: Path | str) -> Path:
    """Copy a file safely using a temporary file before atomic rename."""
    src_path = Path(src)
    dst_path = Path(dst)
    ensure_dir(dst_path.parent)
    if src_path.resolve() == dst_path.resolve():
        return dst_path
    tmp = dst_path.with_suffix(dst_path.suffix + ".tmp")
    shutil.copy2(src_path, tmp)
    tmp.replace(dst_path)
    return dst_path


def sync_directory(
    src_dir: Path | str,
    dst_dir: Path | str,
    exclude_patterns: Optional[Sequence[str]] = None,
) -> int:
    """Synchronize files from ephemeral storage (e.g., Colab /content) to persistent Drive.

    Copies only new or modified files based on size and modification timestamp.
    Returns the number of files copied.
    """
    src = Path(src_dir)
    dst = Path(dst_dir)
    if not src.exists():
        return 0
    if src.resolve() == dst.resolve():
        return 0

    ensure_dir(dst)
    excludes = tuple(exclude_patterns or (".tmp", "__pycache__"))
    copied = 0

    for item in src.rglob("*"):
        if item.is_dir():
            continue
        rel = item.relative_to(src)
        if any(part.endswith(pat) or part == pat for part in rel.parts for pat in excludes):
            continue
        target = dst / rel
        needs_copy = not target.exists()
        if not needs_copy:
            src_stat = item.stat()
            dst_stat = target.stat()
            if src_stat.st_size != dst_stat.st_size or src_stat.st_mtime > dst_stat.st_mtime + 1.0:
                needs_copy = True
        if needs_copy:
            safe_copy_file(item, target)
            copied += 1

    return copied
