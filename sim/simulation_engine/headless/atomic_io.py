"""Crash-consistent local storage helpers for Simulation worker attempts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, BinaryIO, Iterator


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def json_fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(directory: Path) -> None:
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _atomic_writer(path: str | Path, *, scratch_dir: Path | None = None) -> Iterator[BinaryIO]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            "wb",
            dir=scratch_dir or target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        temporary = None
        _fsync_directory(target.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_write_bytes(path: str | Path, content: bytes) -> Path:
    with _atomic_writer(path) as handle:
        handle.write(content)
    return Path(path)


def atomic_copy_file(source: str | Path, destination: str | Path, *, scratch_dir: Path | None = None) -> Path:
    """Stream a file into a durable replacement on the destination filesystem."""
    with Path(source).open("rb") as reader, _atomic_writer(destination, scratch_dir=scratch_dir) as writer:
        shutil.copyfileobj(reader, writer, length=1024 * 1024)
    return Path(destination)


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    content = (
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    return atomic_write_bytes(path, content)


def read_json_object(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON file must contain an object: {path}")
    return payload


def append_jsonl(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = canonical_json_bytes(payload)
    with target.open("ab") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def contained_path(root: str | Path, candidate: str | Path) -> Path:
    resolved_root = Path(root).resolve()
    resolved = Path(candidate).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Path escapes the allowed root: {candidate}") from exc
    return resolved


__all__ = [
    "append_jsonl",
    "atomic_copy_file",
    "atomic_write_bytes",
    "atomic_write_json",
    "canonical_json_bytes",
    "contained_path",
    "json_fingerprint",
    "read_json_object",
    "sha256_path",
]
