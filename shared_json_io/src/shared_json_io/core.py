"""Atomic JSON/gzip storage without persistent decompressed working copies.

Hot control files may use :func:`atomic_write_json`. Immutable or otherwise
large payloads should use :func:`atomic_write_json_gzip`. Reads deserialize
directly from the selected file and close it before returning the value.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import zlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable

from filelock import FileLock


Validator = Callable[[Any], Any]
_COPY_CHUNK = 1024 * 1024


class JsonIOError(RuntimeError):
    """Base class for shared JSON persistence failures."""


class JsonNotFoundError(JsonIOError, FileNotFoundError):
    """Raised when neither the requested path nor its legacy sibling exists."""


class JsonConflictError(JsonIOError):
    """Raised when both plain and compressed siblings exist."""


class JsonValidationError(JsonIOError, ValueError):
    """Raised when JSON decoding or domain/type validation fails."""


class JsonChecksumError(JsonValidationError):
    """Raised when stored content does not match the expected digest."""


class CompressionError(JsonIOError):
    """Raised when an atomic compression or persistence operation fails."""


@dataclass(frozen=True, slots=True)
class StoredJson:
    """Metadata for committed content.

    ``sha256`` hashes physical bytes. ``uncompressed_sha256`` hashes the bytes
    supplied to the JSON decoder. They are equal for plain JSON.
    """

    path: Path
    sha256: str
    size: int
    uncompressed_sha256: str
    uncompressed_size: int


class _DigestingReader(io.RawIOBase):
    def __init__(self, raw: Any) -> None:
        self.raw = raw
        self.digest = hashlib.sha256()
        self.byte_count = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        data = self.raw.read(size)
        if data:
            self.digest.update(data)
            self.byte_count += len(data)
        return data

    def readinto(self, target: Any) -> int:
        data = self.read(len(target))
        target[: len(data)] = data
        return len(data)


class _DigestingWriter(io.RawIOBase):
    def __init__(self, raw: Any) -> None:
        self.raw = raw
        self.digest = hashlib.sha256()
        self.byte_count = 0

    def writable(self) -> bool:
        return True

    def write(self, data: bytes | bytearray | memoryview) -> int:
        value = bytes(data)
        written = self.raw.write(value)
        if written:
            self.digest.update(value[:written])
            self.byte_count += written
        return written

    def flush(self) -> None:
        if getattr(self.raw, "closed", False):
            return
        try:
            self.raw.flush()
        except ValueError:
            # A wrapper may outlive the gzip/file object it observed.  Flush on
            # finalization must not mask an already completed durable write.
            return


def _plain_and_gzip(path: Path) -> tuple[Path, Path]:
    if path.name.endswith(".json.gz"):
        return Path(str(path)[:-3]), path
    if path.suffix == ".json":
        return path, Path(str(path) + ".gz")
    if path.suffix == ".gz":
        return Path(str(path)[:-3]), path
    return path, Path(str(path) + ".gz")


def resolve_json_path(path: str | Path) -> Path:
    """Resolve a logical JSON path to its sole physical representation."""

    requested = Path(path)
    plain, compressed = _plain_and_gzip(requested)
    plain_exists = plain.is_file()
    compressed_exists = compressed.is_file()
    if plain_exists and compressed_exists:
        raise JsonConflictError(
            f"Both plain and compressed JSON exist: {plain} and {compressed}"
        )
    if requested.is_file():
        return requested
    if compressed_exists:
        return compressed
    if plain_exists:
        return plain
    raise JsonNotFoundError(f"JSON file does not exist: {requested}")


def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_COPY_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_uncompressed_path(path: str | Path) -> str:
    """Hash decoded bytes for gzip content, or ordinary bytes otherwise."""

    source = Path(path)
    digest = hashlib.sha256()
    opener = gzip.open if source.name.endswith(".gz") else Path.open
    if opener is gzip.open:
        handle_context = gzip.open(source, "rb")
    else:
        handle_context = source.open("rb")
    with handle_context as handle:
        for chunk in iter(lambda: handle.read(_COPY_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _temporary_path(destination: Path) -> tuple[Any, Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(
        "w+b",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    )
    return handle, Path(handle.name)


def _commit_temporary(temporary: Path, destination: Path) -> None:
    os.replace(temporary, destination)
    _fsync_directory(destination.parent)


def _validate_payload(
    payload: Any,
    *,
    source: Path,
    validator: Validator | None,
    expected_type: type[Any] | tuple[type[Any], ...] | None,
) -> None:
    if expected_type is not None:
        if not isinstance(expected_type, type) and not (
            isinstance(expected_type, tuple)
            and all(isinstance(item, type) for item in expected_type)
        ):
            raise TypeError("expected_type must be a type or tuple of types")
        if not isinstance(payload, expected_type):
            raise JsonValidationError(
                f"JSON value in {source} has type {type(payload).__name__}; "
                f"expected {expected_type}"
            )
    if validator is None:
        return
    try:
        result = validator(payload)
    except Exception as exc:
        raise JsonValidationError(f"JSON validation failed for {source}: {exc}") from exc
    if result is False:
        raise JsonValidationError(f"JSON validator rejected {source}")


@dataclass(frozen=True, slots=True)
class _Loaded:
    value: Any
    physical_sha256: str
    uncompressed_sha256: str
    uncompressed_size: int


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON number is not allowed: {token}")


def _load_physical(
    physical: Path,
    *,
    validator: Validator | None,
    expected_type: type[Any] | tuple[type[Any], ...] | None,
) -> _Loaded:
    try:
        with physical.open("rb") as source:
            physical_reader = _DigestingReader(source)
            if physical.name.endswith(".gz"):
                with gzip.GzipFile(fileobj=physical_reader, mode="rb") as inflater:
                    plain_reader = _DigestingReader(inflater)
                    with io.TextIOWrapper(plain_reader, encoding="utf-8") as text:
                        value = json.load(text, parse_constant=_reject_nonfinite)
                    uncompressed_sha = plain_reader.digest.hexdigest()
                    uncompressed_size = plain_reader.byte_count
            else:
                plain_reader = physical_reader
                with io.TextIOWrapper(plain_reader, encoding="utf-8") as text:
                    value = json.load(text, parse_constant=_reject_nonfinite)
                uncompressed_sha = plain_reader.digest.hexdigest()
                uncompressed_size = plain_reader.byte_count
    except (
        json.JSONDecodeError,
        UnicodeDecodeError,
        gzip.BadGzipFile,
        zlib.error,
        EOFError,
        ValueError,
    ) as exc:
        raise JsonValidationError(f"Invalid JSON content in {physical}: {exc}") from exc
    except OSError as exc:
        raise JsonIOError(f"Could not read JSON file {physical}: {exc}") from exc
    _validate_payload(
        value,
        source=physical,
        validator=validator,
        expected_type=expected_type,
    )
    return _Loaded(
        value=value,
        physical_sha256=physical_reader.digest.hexdigest(),
        uncompressed_sha256=uncompressed_sha,
        uncompressed_size=uncompressed_size,
    )


def _verify_expected_checksum(
    *, requested: Path, physical: Path, loaded: _Loaded, expected_sha256: str | None
) -> None:
    if expected_sha256 is None:
        return
    expected = str(expected_sha256).strip().lower()
    if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
        raise ValueError("expected_sha256 must be a SHA-256 hex digest")
    actual = (
        loaded.uncompressed_sha256
        if requested.suffix == ".json" and physical.name.endswith(".gz")
        else loaded.physical_sha256
    )
    if actual != expected:
        raise JsonChecksumError(
            f"Checksum mismatch for {physical}: expected {expected}, got {actual}"
        )


def load_json(
    path: str | Path,
    *,
    validator: Validator | None = None,
    expected_sha256: str | None = None,
    expected_type: type[Any] | tuple[type[Any], ...] | None = None,
    migrate_legacy: bool = False,
    compresslevel: int = 6,
) -> Any:
    """Load once, close the file, then optionally migrate validated plaintext."""

    requested = Path(path)
    physical = resolve_json_path(requested)
    if migrate_legacy and not physical.name.endswith(".gz"):
        with FileLock(str(physical) + ".compression.lock"):
            physical = resolve_json_path(requested)
            loaded = _load_physical(
                physical, validator=validator, expected_type=expected_type
            )
            _verify_expected_checksum(
                requested=requested,
                physical=physical,
                loaded=loaded,
                expected_sha256=expected_sha256,
            )
            if not physical.name.endswith(".gz"):
                _compress_validated_plain(
                    physical,
                    expected_plain_sha256=loaded.uncompressed_sha256,
                    compresslevel=compresslevel,
                )
            return loaded.value
    loaded = _load_physical(
        physical, validator=validator, expected_type=expected_type
    )
    _verify_expected_checksum(
        requested=requested,
        physical=physical,
        loaded=loaded,
        expected_sha256=expected_sha256,
    )
    return loaded.value


def _json_destination(path: str | Path, *, compressed: bool) -> Path:
    destination = Path(path)
    if compressed and not destination.name.endswith(".gz"):
        destination = Path(str(destination) + ".gz")
    return destination


def atomic_write_json(path: str | Path, payload: Any) -> StoredJson:
    """Atomically write a hot, uncompressed JSON control file."""

    destination = Path(path)
    if destination.name.endswith(".gz"):
        raise ValueError("atomic_write_json requires a non-gzip destination")
    handle, temporary = _temporary_path(destination)
    writer: _DigestingWriter | None = None
    try:
        writer = _DigestingWriter(handle)
        text = io.TextIOWrapper(writer, encoding="utf-8", write_through=True)
        json.dump(
            payload,
            text,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        text.write("\n")
        text.flush()
        text.detach()
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        _commit_temporary(temporary, destination)
        temporary = Path()
    except (OSError, TypeError, ValueError) as exc:
        raise CompressionError(f"Could not write JSON file {destination}: {exc}") from exc
    finally:
        if not handle.closed:
            handle.close()
        if temporary and temporary.exists() and temporary.is_file():
            temporary.unlink(missing_ok=True)
    assert writer is not None
    size = destination.stat().st_size
    checksum = writer.digest.hexdigest()
    return StoredJson(destination, checksum, size, checksum, size)


def atomic_write_json_gzip(
    path: str | Path,
    payload: Any,
    *,
    compresslevel: int = 6,
) -> StoredJson:
    """Serialize JSON directly through deterministic gzip into an atomic temp."""

    destination = _json_destination(path, compressed=True)
    handle, temporary = _temporary_path(destination)
    compressed_writer: _DigestingWriter | None = None
    plain_writer: _DigestingWriter | None = None
    try:
        compressed_writer = _DigestingWriter(handle)
        with gzip.GzipFile(
            filename="",
            mode="wb",
            compresslevel=compresslevel,
            fileobj=compressed_writer,
            mtime=0,
        ) as zipper:
            plain_writer = _DigestingWriter(zipper)
            text = io.TextIOWrapper(plain_writer, encoding="utf-8", write_through=True)
            json.dump(
                payload,
                text,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            text.write("\n")
            text.flush()
            text.detach()
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        _commit_temporary(temporary, destination)
        temporary = Path()
    except (OSError, TypeError, ValueError) as exc:
        raise CompressionError(f"Could not write gzip JSON file {destination}: {exc}") from exc
    finally:
        if not handle.closed:
            handle.close()
        if temporary and temporary.exists() and temporary.is_file():
            temporary.unlink(missing_ok=True)
    assert compressed_writer is not None and plain_writer is not None
    return StoredJson(
        path=destination,
        sha256=compressed_writer.digest.hexdigest(),
        size=destination.stat().st_size,
        uncompressed_sha256=plain_writer.digest.hexdigest(),
        uncompressed_size=plain_writer.byte_count,
    )


def atomic_write_gzip_from_file(
    source: str | Path,
    destination: str | Path | None = None,
    *,
    compresslevel: int = 6,
    remove_source: bool = False,
) -> StoredJson:
    """Stream a source file into deterministic gzip and atomically commit it."""

    source_path = Path(source)
    destination_path = _json_destination(destination or source_path, compressed=True)
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("Source and destination must differ")
    handle, temporary = _temporary_path(destination_path)
    plain_digest = hashlib.sha256()
    plain_size = 0
    compressed_writer: _DigestingWriter | None = None
    try:
        with source_path.open("rb") as reader:
            compressed_writer = _DigestingWriter(handle)
            with gzip.GzipFile(
                filename="",
                mode="wb",
                compresslevel=compresslevel,
                fileobj=compressed_writer,
                mtime=0,
            ) as zipper:
                for chunk in iter(lambda: reader.read(_COPY_CHUNK), b""):
                    plain_digest.update(chunk)
                    plain_size += len(chunk)
                    zipper.write(chunk)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        _commit_temporary(temporary, destination_path)
        temporary = Path()
        if remove_source:
            try:
                source_path.unlink()
                _fsync_directory(source_path.parent)
            except OSError:
                destination_path.unlink(missing_ok=True)
                _fsync_directory(destination_path.parent)
                raise
    except OSError as exc:
        raise CompressionError(
            f"Could not compress {source_path} to {destination_path}: {exc}"
        ) from exc
    finally:
        if not handle.closed:
            handle.close()
        if temporary and temporary.exists() and temporary.is_file():
            temporary.unlink(missing_ok=True)
    assert compressed_writer is not None
    return StoredJson(
        path=destination_path,
        sha256=compressed_writer.digest.hexdigest(),
        size=destination_path.stat().st_size,
        uncompressed_sha256=plain_digest.hexdigest(),
        uncompressed_size=plain_size,
    )


def atomic_write_gzip_bytes(
    destination: str | Path,
    content: bytes | bytearray | memoryview,
    *,
    compresslevel: int = 6,
) -> StoredJson:
    """Stream in-memory bytes through deterministic gzip without plaintext I/O."""

    destination_path = _json_destination(destination, compressed=True)
    handle, temporary = _temporary_path(destination_path)
    value = memoryview(content)
    plain_digest = hashlib.sha256()
    compressed_writer: _DigestingWriter | None = None
    try:
        compressed_writer = _DigestingWriter(handle)
        with gzip.GzipFile(
            filename="",
            mode="wb",
            compresslevel=compresslevel,
            fileobj=compressed_writer,
            mtime=0,
        ) as zipper:
            for offset in range(0, len(value), _COPY_CHUNK):
                chunk = value[offset : offset + _COPY_CHUNK]
                plain_digest.update(chunk)
                zipper.write(chunk)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        _commit_temporary(temporary, destination_path)
        temporary = Path()
    except OSError as exc:
        raise CompressionError(f"Could not write gzip file {destination_path}: {exc}") from exc
    finally:
        if not handle.closed:
            handle.close()
        if temporary and temporary.exists() and temporary.is_file():
            temporary.unlink(missing_ok=True)
    assert compressed_writer is not None
    return StoredJson(
        path=destination_path,
        sha256=compressed_writer.digest.hexdigest(),
        size=destination_path.stat().st_size,
        uncompressed_sha256=plain_digest.hexdigest(),
        uncompressed_size=len(value),
    )


def _compress_validated_plain(
    plain: Path,
    *,
    expected_plain_sha256: str,
    compresslevel: int,
) -> StoredJson:
    before = plain.stat()
    stored = atomic_write_gzip_from_file(
        plain, Path(str(plain) + ".gz"), compresslevel=compresslevel
    )
    after = plain.stat()
    identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if identity(before) != identity(after) or stored.uncompressed_sha256 != expected_plain_sha256:
        stored.path.unlink(missing_ok=True)
        raise JsonConflictError(f"Legacy JSON changed during migration: {plain}")
    try:
        plain.unlink()
        _fsync_directory(plain.parent)
    except OSError as exc:
        stored.path.unlink(missing_ok=True)
        _fsync_directory(stored.path.parent)
        raise CompressionError(f"Could not remove migrated JSON file {plain}: {exc}") from exc
    return stored


def compress_legacy_json(
    path: str | Path,
    *,
    validator: Validator | None = None,
    expected_sha256: str | None = None,
    expected_type: type[Any] | tuple[type[Any], ...] | None = None,
    compresslevel: int = 6,
) -> StoredJson:
    """Validate a plain JSON file, then atomically replace it with ``.gz``."""

    requested = Path(path)
    plain, compressed = _plain_and_gzip(requested)
    with FileLock(str(plain) + ".compression.lock"):
        physical = resolve_json_path(requested)
        loaded = _load_physical(
            physical, validator=validator, expected_type=expected_type
        )
        _verify_expected_checksum(
            requested=requested,
            physical=physical,
            loaded=loaded,
            expected_sha256=expected_sha256,
        )
        if physical.name.endswith(".gz"):
            return StoredJson(
                physical,
                loaded.physical_sha256,
                physical.stat().st_size,
                loaded.uncompressed_sha256,
                loaded.uncompressed_size,
            )
        if compressed.exists():
            raise JsonConflictError(f"Compressed sibling appeared during migration: {compressed}")
        return _compress_validated_plain(
            physical,
            expected_plain_sha256=loaded.uncompressed_sha256,
            compresslevel=compresslevel,
        )


def archive_jsonl(path: str | Path, *, compresslevel: int = 6) -> StoredJson:
    """Compress a closed JSONL log and remove source only after commit."""

    source = Path(path)
    if source.name.endswith(".gz"):
        raise ValueError("archive_jsonl expects an uncompressed source")
    with FileLock(str(source) + ".compression.lock"):
        if not source.is_file():
            raise JsonNotFoundError(f"JSONL file does not exist: {source}")
        return atomic_write_gzip_from_file(
            source,
            Path(str(source) + ".gz"),
            compresslevel=compresslevel,
            remove_source=True,
        )


def open_json(path: str | Path, **kwargs: Any) -> Any:
    """Compatibility name for one-shot in-memory JSON loading."""

    return load_json(path, **kwargs)


def close_json(path: str | Path, **kwargs: Any) -> Path:
    """Compatibility name for validated plain-to-gzip migration."""

    return compress_legacy_json(path, **kwargs).path
