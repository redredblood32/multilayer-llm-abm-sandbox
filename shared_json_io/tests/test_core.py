from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from shared_json_io import (
    CompressionError,
    JsonChecksumError,
    JsonConflictError,
    JsonValidationError,
    archive_jsonl,
    atomic_write_json,
    atomic_write_json_gzip,
    load_json,
    resolve_json_path,
)


def test_deterministic_gzip_round_trip_without_plaintext(tmp_path: Path) -> None:
    logical = tmp_path / "diagnostics.json"
    payload = {"unicode": "naïve 東京", "items": [1, 2, 3]}

    first = atomic_write_json_gzip(logical, payload)
    first_bytes = first.path.read_bytes()
    second = atomic_write_json_gzip(logical, payload)

    assert first.path == logical.with_suffix(".json.gz")
    assert not logical.exists()
    assert first_bytes == second.path.read_bytes()
    assert load_json(logical, expected_type=dict) == payload


def test_legacy_migration_occurs_only_after_validation(tmp_path: Path) -> None:
    logical = tmp_path / "handoff.json"
    original = b'{"schema_version":"handoff.v1","value":7}\n'
    logical.write_bytes(original)
    digest = hashlib.sha256(original).hexdigest()

    value = load_json(
        logical,
        expected_sha256=digest,
        expected_type=dict,
        validator=lambda item: item["schema_version"] == "handoff.v1",
        migrate_legacy=True,
    )

    assert value["value"] == 7
    assert not logical.exists()
    assert Path(str(logical) + ".gz").is_file()
    # A legacy logical path continues to validate the decoded-byte checksum.
    assert load_json(logical, expected_sha256=digest) == value


def test_failed_validation_leaves_legacy_file_unchanged(tmp_path: Path) -> None:
    logical = tmp_path / "legacy.json"
    logical.write_text('{"schema_version":"wrong"}\n', encoding="utf-8")

    with pytest.raises(JsonValidationError):
        load_json(
            logical,
            validator=lambda item: item["schema_version"] == "expected",
            migrate_legacy=True,
        )

    assert logical.is_file()
    assert not Path(str(logical) + ".gz").exists()


def test_nonfinite_json_is_rejected_without_migration(tmp_path: Path) -> None:
    logical = tmp_path / "invalid-number.json"
    logical.write_text('{"value":NaN}\n', encoding="utf-8")

    with pytest.raises(JsonValidationError, match="Non-finite"):
        load_json(logical, migrate_legacy=True)

    assert logical.is_file()
    assert not Path(str(logical) + ".gz").exists()


def test_conflicting_siblings_and_corruption_fail_closed(tmp_path: Path) -> None:
    logical = tmp_path / "state.json"
    atomic_write_json(logical, {"state": "plain"})
    compressed = Path(str(logical) + ".gz")
    with gzip.open(compressed, "wt", encoding="utf-8") as handle:
        json.dump({"state": "compressed"}, handle)

    with pytest.raises(JsonConflictError):
        resolve_json_path(logical)

    logical.unlink()
    compressed.write_bytes(b"not-a-gzip-stream")
    with pytest.raises(JsonValidationError):
        load_json(logical)


def test_new_gzip_reference_checks_physical_digest(tmp_path: Path) -> None:
    stored = atomic_write_json_gzip(tmp_path / "result.json.gz", {"ok": True})
    assert load_json(stored.path, expected_sha256=stored.sha256) == {"ok": True}
    with pytest.raises(JsonChecksumError):
        load_json(stored.path, expected_sha256="0" * 64)


def test_archive_jsonl_commits_before_removing_source(tmp_path: Path) -> None:
    source = tmp_path / "progress.jsonl"
    content = b'{"step":1}\n{"step":2}\n'
    source.write_bytes(content)

    stored = archive_jsonl(source)

    assert not source.exists()
    assert gzip.decompress(stored.path.read_bytes()) == content


def test_failed_replace_preserves_existing_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shared_json_io.core as core

    destination = tmp_path / "control.json"
    destination.write_bytes(b'{"old":true}\n')

    def reject_replace(_source: object, _destination: object) -> None:
        raise OSError("injected replace failure")

    monkeypatch.setattr(core.os, "replace", reject_replace)
    with pytest.raises(CompressionError):
        atomic_write_json(destination, {"new": True})

    assert destination.read_bytes() == b'{"old":true}\n'
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("requested_name", ["invalid.json", "invalid.json.gz"])
def test_invalid_deflate_gzip_is_a_typed_content_error(tmp_path: Path, requested_name: str) -> None:
    import zlib

    # Valid gzip header, followed by a reserved DEFLATE block type (BTYPE=3).
    # This raises zlib.error, unlike an invalid gzip magic header or truncation.
    damaged = bytes.fromhex("1f8b08000000000002ff") + b"\x07" + b"\x00" * 8
    with pytest.raises(zlib.error, match="invalid block type"):
        gzip.decompress(damaged)
    physical = tmp_path / "invalid.json.gz"
    physical.write_bytes(damaged)
    with pytest.raises(JsonValidationError, match="Invalid JSON content") as caught:
        load_json(tmp_path / requested_name, expected_type=dict, migrate_legacy=True)
    assert isinstance(caught.value.__cause__, zlib.error)
    assert physical.read_bytes() == damaged
    assert not (tmp_path / "invalid.json").exists()
