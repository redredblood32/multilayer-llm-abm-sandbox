"""Schema version 2 checkpoints: numbering, idempotency, locking, compatibility."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
from pathlib import Path
import threading
from uuid import uuid4

import pytest

from simulation_artifacts import (
    ARTIFACT_CHECKPOINT_SCHEMA_VERSION,
    AUTHORING_ENVELOPE_SCHEMA,
    ArtifactConflictError,
    ArtifactIntegrityError,
    ArtifactRepository,
    ArtifactValidationError,
    format_checkpoint_name,
)
from simulation_artifacts.validation import payload_checksum, validate_artifact_payload

from test_repository import _project_repository, _save, _snapshot


def _fingerprint(text: str = "capture") -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _envelope(drafts=None, context=None) -> dict:
    return {
        "schema": AUTHORING_ENVELOPE_SCHEMA,
        "drafts": {} if drafts is None else drafts,
        "editing_context": {"route": "Execution"} if context is None else context,
    }


def _checkpoint(repository, project_id, *, request_id=None, fingerprint=None,
                drafts=None, origin="Execution"):
    drafts = {"execution": {"draft_stages": [{"raw": "unfinished"}]}} if drafts is None else drafts
    return repository.save_checkpoint(
        _snapshot(),
        project_id=project_id,
        request_id=request_id or str(uuid4()),
        authoring=_envelope(drafts),
        origin_page=origin,
        capture_fingerprint=fingerprint or _fingerprint(str(uuid4())),
        includes_drafts=any(bool(v) for v in drafts.values()),
    )


def test_v1_save_still_writes_and_loads_version_one(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime")
    record = _save(repository, project_id, _snapshot())
    assert record.schema_version == 1
    assert record.path.name.startswith("simulation_design_artifact_v1_")
    loaded = repository.load(record.artifact_id)
    assert "checkpoint" not in loaded.payload and "authoring" not in loaded.payload
    assert loaded.authoring is None and loaded.checkpoint is None
    assert loaded.record.checkpoint_sequence is None
    catalog = json.loads(repository.catalog_path.read_text())
    # A v1-only workflow never writes checkpoint catalog fields.
    assert set(catalog["projects"][project_id]) == {"name", "created_at", "updated_at"}
    assert set(catalog["artifacts"][record.artifact_id]) == {
        "project_id", "name", "registered_at", "path", "display_metadata"}


def test_checkpoint_round_trip_keeps_applied_and_authoring_separate(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime")
    drafts = {"element_design": {"raw_text": "{not json", "hidden": True}}
    record, sequence, replayed = _checkpoint(repository, project_id, drafts=drafts)
    assert (sequence, replayed) == (1, False)
    assert record.schema_version == ARTIFACT_CHECKPOINT_SCHEMA_VERSION
    assert record.path.name.startswith("simulation_design_artifact_v2_")
    assert record.name.startswith("Checkpoint 001 · Execution · ")
    assert record.checkpoint_sequence == 1 and record.includes_drafts
    loaded = repository.load(record.artifact_id)
    assert loaded.schema_version == 2
    assert loaded.authoring["drafts"] == drafts
    assert loaded.checkpoint["sequence"] == 1
    assert loaded.snapshot.status == "draft"
    assert loaded.snapshot.sections() == _snapshot().sections()
    # A consumer can edit the raw document without editing the parsed stores.
    loaded.payload["topology"].clear()
    loaded.payload["authoring"]["drafts"].clear()
    loaded.payload["checkpoint"]["sequence"] = 999
    assert loaded.snapshot.topology == _snapshot().topology
    assert loaded.authoring["drafts"] == drafts
    assert loaded.checkpoint["sequence"] == 1
    assert repository.load(record.artifact_id).payload["authoring"]["drafts"] == drafts
    listed = repository.discover(project_id).records
    assert [item.checkpoint_sequence for item in listed] == [1]
    cache: dict = {}
    assert repository.discover_cached(project_id, cache=cache).records[0].checkpoint_sequence == 1


def test_display_name_uses_brisbane_time_and_pads_numbers() -> None:
    assert format_checkpoint_name(7, "Execution", "2026-10-28T05:10:00.123456Z") == (
        "Checkpoint 007 · Execution · 28 Oct 2026, 15:10"
    )
    assert format_checkpoint_name(1234, "Run", "2026-01-01T14:00:00Z") == (
        "Checkpoint 1234 · Run · 2 Jan 2026, 00:00"
    )
    long_name = format_checkpoint_name(3, "x" * 200, "2026-10-28T05:10:00Z")
    assert len(long_name) <= 100 and long_name.endswith("· 28 Oct 2026, 15:10")


def test_numbering_survives_delete_and_rename(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime")
    first, _, _ = _checkpoint(repository, project_id)
    second, _, _ = _checkpoint(repository, project_id)
    renamed = repository.rename_artifact(first.artifact_id, "My named checkpoint")
    assert renamed.checkpoint_sequence == 1
    assert renamed.checkpoint_request_id == first.checkpoint_request_id
    repository.delete_artifact(second.artifact_id)
    third, sequence, _ = _checkpoint(repository, project_id)
    assert sequence == 3 and third.name.startswith("Checkpoint 003")
    assert repository.list_projects()[0].checkpoint_high_water == 3
    repository.delete_artifact(first.artifact_id)
    repository.delete_artifact(third.artifact_id)
    _, sequence, _ = _checkpoint(repository, project_id)
    assert sequence == 4


def test_custom_title_collision_consumes_the_next_number(tmp_path: Path, monkeypatch) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime")
    fixed = "2026-10-28T05:10:00.000000Z"
    monkeypatch.setattr(ArtifactRepository, "_utc_now", staticmethod(lambda microseconds=False: fixed))
    custom = _save(repository, project_id, _snapshot(), name="placeholder")
    repository.rename_artifact(custom.artifact_id, "Checkpoint 001 · Execution · 28 Oct 2026, 15:10")
    record, sequence, _ = _checkpoint(repository, project_id)
    assert sequence == 2 and record.name == "Checkpoint 002 · Execution · 28 Oct 2026, 15:10"
    assert repository.list_projects()[0].checkpoint_high_water == 2


def test_duplicate_request_replays_and_conflicting_capture_is_rejected(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime")
    request_id, fingerprint = str(uuid4()), _fingerprint("one")
    first, sequence, replayed = _checkpoint(
        repository, project_id, request_id=request_id, fingerprint=fingerprint)
    again, again_sequence, again_replayed = _checkpoint(
        repository, project_id, request_id=request_id, fingerprint=fingerprint)
    assert (sequence, replayed, again_sequence, again_replayed) == (1, False, 1, True)
    assert again.artifact_id == first.artifact_id
    assert len(repository.discover(project_id).records) == 1
    with pytest.raises(ArtifactConflictError):
        _checkpoint(repository, project_id, request_id=request_id, fingerprint=_fingerprint("two"))
    assert repository.list_projects()[0].checkpoint_high_water == 1
    # A later deliberate click is a new request even when nothing changed.
    _, sequence, replayed = _checkpoint(repository, project_id, fingerprint=fingerprint)
    assert (sequence, replayed) == (2, False)


def test_request_from_another_project_is_a_conflict(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime")
    other = repository.create_project("Other").project_id
    request_id, fingerprint = str(uuid4()), _fingerprint()
    _checkpoint(repository, project_id, request_id=request_id, fingerprint=fingerprint)
    with pytest.raises(ArtifactConflictError):
        _checkpoint(repository, other, request_id=request_id, fingerprint=fingerprint)


def test_catalog_failure_leaves_no_file_and_no_high_water(tmp_path: Path, monkeypatch) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime")
    _checkpoint(repository, project_id)

    def fail(_catalog) -> None:
        raise OSError("injected catalog failure")

    monkeypatch.setattr(repository, "_write_catalog", fail)
    with pytest.raises(OSError, match="injected"):
        _checkpoint(repository, project_id)
    monkeypatch.undo()
    assert len(list(repository.runtime_root.rglob("simulation_design_artifact_v2_*.json"))) == 1
    assert repository.list_projects()[0].checkpoint_high_water == 1
    _, sequence, _ = _checkpoint(repository, project_id)
    assert sequence == 2


@pytest.mark.parametrize("mutate, error", [
    (lambda p: p["checkpoint"].update(sequence=0), ArtifactValidationError),
    (lambda p: p["checkpoint"].update(request_id="not-a-uuid"), ArtifactValidationError),
    (lambda p: p["authoring"].update(schema="other"), ArtifactValidationError),
    (lambda p: p["authoring"]["drafts"].update(bad=[1]), ArtifactValidationError),
    (lambda p: p["authoring"]["drafts"].update(llm={"api_key": "x"}), ArtifactValidationError),
    (lambda p: p["checkpoint"].update(includes_drafts=False), ArtifactValidationError),
    (lambda p: p.pop("authoring"), ArtifactValidationError),
    (lambda p: p["meta"].update(schema_version=1), ArtifactValidationError),
])
def test_malformed_v2_payloads_are_rejected(tmp_path: Path, mutate, error) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime")
    record, _, _ = _checkpoint(repository, project_id)
    payload = json.loads(record.path.read_text())
    mutate(payload)
    payload["meta"]["checksum"] = payload_checksum(payload)
    with pytest.raises(error):
        validate_artifact_payload(payload)


def test_tampered_v2_authoring_fails_integrity_on_load(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime")
    record, _, _ = _checkpoint(repository, project_id)
    payload = json.loads(record.path.read_text())
    payload["authoring"]["drafts"]["execution"]["draft_stages"] = []
    record.path.write_text(json.dumps(payload))
    with pytest.raises(ArtifactIntegrityError):
        repository.load(record.artifact_id)
    assert repository.discover(project_id).issues


def test_legacy_catalog_without_checkpoint_fields_is_accepted(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime")
    legacy = _save(repository, project_id, _snapshot())
    catalog = json.loads(repository.catalog_path.read_text())
    assert "checkpoint_high_water" not in catalog["projects"][project_id]
    fresh = ArtifactRepository(repository.runtime_root)
    # The existing v1 artifact never counts toward checkpoint numbering.
    _, sequence, _ = _checkpoint(fresh, project_id)
    assert sequence == 1
    assert fresh.load(legacy.artifact_id).record.schema_version == 1


def test_catalog_rejects_sequence_above_high_water(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime")
    record, _, _ = _checkpoint(repository, project_id)
    catalog = json.loads(repository.catalog_path.read_text())
    catalog["artifacts"][record.artifact_id]["checkpoint_sequence"] = 9
    repository.catalog_path.write_text(json.dumps(catalog))
    with pytest.raises(ArtifactValidationError):
        repository.list_projects()


def test_concurrent_instances_in_threads_lose_nothing(tmp_path: Path) -> None:
    root = tmp_path / "runtime"
    _, project_id = _project_repository(root)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            local = ArtifactRepository(root)
            for _ in range(4):
                _checkpoint(local, project_id)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    records = ArtifactRepository(root).discover(project_id).records
    assert sorted(item.checkpoint_sequence for item in records) == list(range(1, 25))
    assert ArtifactRepository(root).list_projects()[0].checkpoint_high_water == 24


def _process_worker(root: str, project_id: str, count: int) -> None:
    repository = ArtifactRepository(root)
    for _ in range(count):
        _checkpoint(repository, project_id)
    # Interleave an ordinary catalog writer to prove it cannot clobber numbering.
    repository.create_project(f"Side {uuid4()}")


def test_concurrent_processes_lose_no_sequence_or_registration(tmp_path: Path) -> None:
    root = tmp_path / "runtime"
    _, project_id = _project_repository(root)
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_process_worker, args=(str(root), project_id, 3))
        for _ in range(4)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(60)
        assert process.exitcode == 0
    repository = ArtifactRepository(root)
    records = repository.discover(project_id).records
    assert sorted(item.checkpoint_sequence for item in records) == list(range(1, 13))
    assert len(repository.list_projects()) == 5
    assert {item.checkpoint_high_water for item in repository.list_projects()
            if item.project_id == project_id} == {12}
