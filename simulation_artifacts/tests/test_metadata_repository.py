"""Metadata-only browse/maintenance and the deletion publication boundary."""
from copy import deepcopy
import json
import os
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from simulation_artifacts import (
    ArtifactCleanupError, ArtifactConflictError, ArtifactPathError,
    ArtifactValidationError, ArtifactRepository,
)
from simulation_artifacts import repository as repository_module
from simulation_artifacts.validation import payload_checksum
from test_checkpoint_repository import _checkpoint, _fingerprint
from test_repository import _project_repository, _save, _snapshot


def _rewrite(repository, mutate):
    catalog = json.loads(repository.catalog_path.read_text())
    mutate(catalog)
    repository.catalog_path.write_text(json.dumps(catalog))


def _forbid_payload_io(monkeypatch, repository):
    stat, opened = Path.stat, Path.open
    def metadata_stat(path, *args, **kwargs):
        assert path == repository.catalog_path, f"noncatalogue stat: {path}"
        return stat(path, *args, **kwargs)
    def metadata_open(path, *args, **kwargs):
        assert path == repository.catalog_path, f"noncatalogue open: {path}"
        return opened(path, *args, **kwargs)
    monkeypatch.setattr(Path, "stat", metadata_stat)
    monkeypatch.setattr(Path, "open", metadata_open)
    monkeypatch.setattr(Path, "resolve", lambda *_a, **_k: pytest.fail("listing resolved a path"))
    monkeypatch.setattr(repository, "_contained_existing_file", lambda *_a: pytest.fail("listing checked payload containment"))
    monkeypatch.setattr(repository, "_read_payload", lambda *_a: pytest.fail("listing read payload"))
    monkeypatch.setattr(repository_module, "validate_artifact_payload", lambda *_a: pytest.fail("listing validated payload"))


def test_cold_warm_and_forced_listing_never_touch_payload_paths(tmp_path, monkeypatch):
    repository, project = _project_repository(tmp_path / "runtime")
    first = _save(repository, project, _snapshot())
    second, _, _ = _checkpoint(repository, project)
    first.path.write_text("corrupt")
    second.path.unlink()
    _forbid_payload_io(monkeypatch, repository)
    cache = {}
    with patch.object(repository, "_read_catalog", wraps=repository._read_catalog) as reads:
        cold = repository.list_metadata(project, cache=cache)
        assert {r.artifact_id for r in cold.records} == {first.artifact_id, second.artifact_id}
        assert cold.records[0].schema_version is not None and not cold.issues
        assert repository.list_metadata(project, cache=cache) == cold
        assert reads.call_count == 1
        assert repository.list_metadata(project, cache=cache, force_refresh=True) == cold
        assert reads.call_count == 2
        assert repository.list_metadata(project) == cold
        assert reads.call_count == 3
    assert set(cache) == {"identity", "signature", "result"}


def test_catalogue_freshness_invalidates_cache_not_payload_changes(tmp_path):
    repository, project = _project_repository(tmp_path / "runtime")
    first = _save(repository, project, _snapshot())
    cache = {}
    repository.list_metadata(project, cache=cache)
    first.path.unlink()
    with patch.object(repository, "_read_catalog", wraps=repository._read_catalog) as reads:
        assert len(repository.list_metadata(project, cache=cache).records) == 1
        assert reads.call_count == 0
        repository.rename_artifact_metadata(first.artifact_id, "New name")
        assert repository.list_metadata(project, cache=cache).records[0].name == "New name"
        second = _save(repository, project, _snapshot(), name="Second")
        assert len(repository.list_metadata(project, cache=cache).records) == 2
        repository.delete_artifact(first.artifact_id)
        assert [r.artifact_id for r in repository.list_metadata(project, cache=cache).records] == [second.artifact_id]


def test_cache_namespaces_old_contract_and_repository_project_switches(tmp_path):
    one, project = _project_repository(tmp_path / "one")
    first = _save(one, project, _snapshot())
    cache = {"identity": (str(one.runtime_root), project), "entries": {"old": "old strict result"}}
    assert one.list_metadata(project, cache=cache).records[0].artifact_id == first.artifact_id
    other = one.create_project("Other")
    assert not one.list_metadata(other.project_id, cache=cache).records
    two, second_project = _project_repository(tmp_path / "two")
    record = _save(two, second_project, _snapshot())
    assert two.list_metadata(second_project, cache=cache).records[0].artifact_id == record.artifact_id
    assert "entries" not in cache and len(cache) == 3


def test_unstable_and_transient_catalogue_reads_do_not_populate_cache(tmp_path, monkeypatch):
    repository, project = _project_repository(tmp_path / "runtime")
    _save(repository, project, _snapshot())
    original_read = repository._read_catalog
    def changing():
        catalog = original_read()
        repository.catalog_path.write_text(repository.catalog_path.read_text() + "\n")
        return catalog
    cache = {}
    monkeypatch.setattr(repository, "_read_catalog", changing)
    with pytest.raises(ArtifactConflictError, match="changed"):
        repository.list_metadata(project, cache=cache)
    assert cache == {}
    monkeypatch.setattr(repository, "_read_catalog", lambda: (_ for _ in ()).throw(OSError("transient")))
    with pytest.raises(OSError):
        repository.list_metadata(project, cache=cache)
    assert cache == {}
    monkeypatch.setattr(repository, "_read_catalog", original_read)
    assert len(repository.list_metadata(project, cache=cache).records) == 1


@pytest.mark.parametrize("notes", [None, {}, {"version": 999}, {"created_at": "bad"}])
def test_bad_or_legacy_notes_remain_visible_with_independent_issue(tmp_path, notes):
    repository, project = _project_repository(tmp_path / "runtime")
    first, sequence, _ = _checkpoint(repository, project)
    healthy = _save(repository, project, _snapshot())
    def corrupt(catalog):
        entry = catalog["artifacts"][first.artifact_id]
        if notes is None:
            entry.pop("display_metadata")
        else:
            entry["display_metadata"] = notes
    _rewrite(repository, corrupt)
    result = repository.list_metadata(project)
    by_id = {r.artifact_id: r for r in result.records}
    assert set(by_id) == {first.artifact_id, healthy.artifact_id}
    unknown = by_id[first.artifact_id]
    assert unknown.schema_version is unknown.status is unknown.created_at is unknown.includes_drafts is None
    assert unknown.checkpoint_sequence == sequence
    assert unknown.checkpoint_request_id == first.checkpoint_request_id
    assert by_id[healthy.artifact_id].schema_version == 1
    assert len(result.issues) == 1 and result.issues[0].path == first.path
    assert repository.load(first.artifact_id).record.artifact_id == first.artifact_id


def test_metadata_rename_requires_no_payload_stat_or_open_and_preserves_old_api(tmp_path, monkeypatch):
    repository, project = _project_repository(tmp_path / "runtime")
    first = _save(repository, project, _snapshot())
    before = first.path.read_bytes()
    original_stat, original_resolve = Path.stat, Path.resolve
    def stat(path, *args, **kwargs):
        assert path != first.path, "metadata rename statted snapshot"
        return original_stat(path, *args, **kwargs)
    def resolve(path, *args, **kwargs):
        assert path != first.path, "metadata rename resolved snapshot"
        return original_resolve(path, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(Path, "stat", stat)
        m.setattr(Path, "resolve", resolve)
        m.setattr(repository, "_read_payload", lambda *_a: pytest.fail("rename opened payload"))
        renamed = repository.rename_artifact_metadata(first.artifact_id, "Metadata rename", expected_project_id=project)
    assert renamed.name == "Metadata rename" and first.path.read_bytes() == before
    legacy = repository.rename_artifact(first.artifact_id, "Validated rename")
    assert legacy.checksum == first.checksum and legacy.name == "Validated rename"
    other = repository.create_project("Other")
    with pytest.raises(ArtifactConflictError, match="different project"):
        repository.rename_artifact_metadata(first.artifact_id, "Stale", expected_project_id=other.project_id)
    with pytest.raises(ArtifactConflictError, match="different project"):
        repository.delete_artifact(first.artifact_id, expected_project_id=other.project_id)


def test_repair_project_scope_backup_and_repeatability_without_snapshot_changes(tmp_path):
    repository, project = _project_repository(tmp_path / "runtime")
    first, _, _ = _checkpoint(repository, project)
    corrupt = _save(repository, project, _snapshot(), name="Corrupt")
    corrupt.path.write_text("corrupt")
    other = repository.create_project("Other")
    untouched = _save(repository, other.project_id, _snapshot())
    def remove(catalog):
        for entry in catalog["artifacts"].values():
            entry.pop("display_metadata")
    _rewrite(repository, remove)
    original = json.loads(repository.catalog_path.read_text())
    before_files = {r.path: r.path.read_bytes() for r in (first, corrupt, untouched)}
    result = repository.repair_metadata(project)
    assert result.updated_count == 1 and len(result.issues) == 1
    assert json.loads(result.backup_path.read_text()) == original
    assert result.issues[0].path == corrupt.path
    catalog = json.loads(repository.catalog_path.read_text())
    assert "display_metadata" not in catalog["artifacts"][untouched.artifact_id]
    assert "display_metadata" not in catalog["artifacts"][corrupt.artifact_id]
    assert catalog["projects"] == original["projects"]
    for path, contents in before_files.items():
        assert path.read_bytes() == contents
    before_catalog = repository.catalog_path.read_bytes()
    repeated = repository.repair_metadata(project)
    assert repeated.updated_count == 0 and repeated.backup_path is None
    assert len(list(result.backup_path.parent.iterdir())) == 1
    assert repository.catalog_path.read_bytes() == before_catalog


def test_repair_replaces_invalid_notes_even_if_python_values_compare_equal(tmp_path):
    repository, project = _project_repository(tmp_path / "runtime")
    record, _, _ = _checkpoint(repository, project)
    _rewrite(repository, lambda c: c["artifacts"][record.artifact_id]["display_metadata"].update(includes_drafts=1))
    assert repository.list_metadata(project).issues
    assert repository.repair_metadata(project).updated_count == 1
    assert not repository.list_metadata(project).issues


@pytest.mark.parametrize("failure", ["backup", "publish"])
def test_repair_failure_preserves_catalogue_and_snapshots(tmp_path, monkeypatch, failure):
    repository, project = _project_repository(tmp_path / "runtime")
    record = _save(repository, project, _snapshot())
    _rewrite(repository, lambda c: c["artifacts"][record.artifact_id].pop("display_metadata"))
    before = repository.catalog_path.read_bytes(), record.path.read_bytes()
    method = "_write_new_json" if failure == "backup" else "_write_catalog"
    monkeypatch.setattr(repository, method, lambda *_a: (_ for _ in ()).throw(OSError("injected")))
    with pytest.raises(OSError, match="injected"):
        repository.repair_metadata(project)
    assert (repository.catalog_path.read_bytes(), record.path.read_bytes()) == before


def test_compatibility_export_strips_only_notes_from_latest_catalogue(tmp_path):
    repository, project = _project_repository(tmp_path / "runtime")
    record, _, _ = _checkpoint(repository, project)
    repository.rename_artifact_metadata(record.artifact_id, "Latest rename")
    _checkpoint(repository, project)
    original = json.loads(repository.catalog_path.read_text())
    before = repository.catalog_path.read_bytes()
    destination = repository.export_compatibility(tmp_path / "compatibility.json")
    expected = deepcopy(original)
    for entry in expected["artifacts"].values():
        entry.pop("display_metadata")
    assert json.loads(destination.read_text()) == expected
    assert repository.catalog_path.read_bytes() == before
    with pytest.raises(FileExistsError):
        repository.export_compatibility(destination)
    for unsafe in (repository.catalog_path, record.path, record.path.with_name("missing.json")):
        with pytest.raises(ArtifactPathError):
            repository.export_compatibility(unsafe)


@pytest.mark.parametrize("whole_project", [False, True])
def test_postcommit_cleanup_failure_never_resurrects_registration(tmp_path, monkeypatch, whole_project):
    repository, project = _project_repository(tmp_path / "runtime")
    first = _save(repository, project, _snapshot())
    original_unlink = Path.unlink
    def fail_cleanup(path, *args, **kwargs):
        if str(path).endswith(".deleting"):
            raise OSError("injected cleanup failure")
        return original_unlink(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", fail_cleanup)
    with pytest.raises(ArtifactCleanupError) as caught:
        repository.delete_project(project) if whole_project else repository.delete_artifact(first.artifact_id)
    assert caught.value.committed is True
    assert caught.value.cleanup_paths and caught.value.cleanup_paths[0].is_file()
    assert not first.path.exists()
    catalog = json.loads(repository.catalog_path.read_text())
    assert first.artifact_id not in catalog["artifacts"]
    assert (project not in catalog["projects"]) == whole_project


@pytest.mark.parametrize("whole_project", [False, True])
def test_delete_corrupt_payload_uses_registration_ownership_without_reading(tmp_path, monkeypatch, whole_project):
    repository, project = _project_repository(tmp_path / "runtime")
    record = _save(repository, project, _snapshot())
    record.path.write_text("corrupt")
    monkeypatch.setattr(repository, "_read_payload", lambda *_a: pytest.fail("Delete opened payload"))
    repository.delete_project(project) if whole_project else repository.delete_artifact(record.artifact_id)
    assert not record.path.exists()


@pytest.mark.parametrize("kind", ["project_id", "artifact_id", "path", "sequence", "request"])
def test_ambiguous_catalogue_registrations_are_rejected_without_payload_reads(tmp_path, monkeypatch, kind):
    repository, project = _project_repository(tmp_path / "runtime")
    first, _, _ = _checkpoint(repository, project)
    second, _, _ = _checkpoint(repository, project)
    def ambiguous(catalog):
        if kind == "project_id":
            catalog["projects"]["{" + project + "}"] = deepcopy(catalog["projects"][project])
        elif kind == "artifact_id":
            catalog["artifacts"]["{" + first.artifact_id + "}"] = deepcopy(catalog["artifacts"][first.artifact_id])
        elif kind == "path":
            catalog["artifacts"][second.artifact_id]["path"] = catalog["artifacts"][first.artifact_id]["path"]
        elif kind == "sequence":
            catalog["artifacts"][second.artifact_id]["checkpoint_sequence"] = first.checkpoint_sequence
        else:
            other = str(uuid4())
            catalog["projects"][other] = {**catalog["projects"][project], "name": "Other"}
            catalog["artifacts"][second.artifact_id]["project_id"] = other
            catalog["artifacts"][second.artifact_id]["request_id"] = first.checkpoint_request_id
    _rewrite(repository, ambiguous)
    _forbid_payload_io(monkeypatch, repository)
    # UUID ordering may expose the aliased registration's filename/identity
    # mismatch before the duplicate-path relationship. Both reject the unsafe
    # catalogue without touching snapshots.
    expected = (ArtifactConflictError, ArtifactValidationError) if kind == "path" else ArtifactConflictError
    with pytest.raises(expected):
        repository.list_metadata(project)


def test_filename_identity_mismatch_cannot_delete_another_registered_file(tmp_path):
    repository, project = _project_repository(tmp_path / "runtime")
    first = _save(repository, project, _snapshot())
    original = first.path.read_bytes()
    other_id = str(uuid4())
    def alias(catalog):
        catalog["artifacts"][other_id] = catalog["artifacts"].pop(first.artifact_id)
    _rewrite(repository, alias)
    with pytest.raises(ArtifactValidationError, match="path does not match"):
        repository.delete_artifact(other_id)
    assert first.path.read_bytes() == original


@pytest.mark.parametrize("whole_project", [False, True])
def test_missing_leaf_under_escaping_symlink_cannot_bypass_delete_containment(tmp_path, whole_project):
    repository, project = _project_repository(tmp_path / "runtime")
    record = _save(repository, project, _snapshot())
    record.path.unlink()
    record.path.parent.rmdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    record.path.parent.symlink_to(outside, target_is_directory=True)
    before = repository.catalog_path.read_bytes()
    with pytest.raises(ArtifactPathError, match="escapes"):
        repository.delete_project(project) if whole_project else repository.delete_artifact(record.artifact_id)
    assert repository.catalog_path.read_bytes() == before


@pytest.mark.parametrize("publish_fails", [False, True])
def test_export_temporary_cleanup_preserves_publication_result_or_primary_error(tmp_path, monkeypatch, publish_fails):
    repository, project = _project_repository(tmp_path / "runtime")
    _save(repository, project, _snapshot())
    original_unlink = Path.unlink
    def fail_temp_cleanup(path, *args, **kwargs):
        if path.name.startswith(".compatibility.json.") and path.suffix == ".tmp":
            raise OSError("cleanup error")
        return original_unlink(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", fail_temp_cleanup)
    target = tmp_path / "compatibility.json"
    if publish_fails:
        monkeypatch.setattr(os, "link", lambda *_a: (_ for _ in ()).throw(OSError("primary publication error")))
        with pytest.raises(OSError, match="primary publication error") as error:
            repository.export_compatibility(target)
        assert any("cleanup failed" in note for note in error.value.__notes__)
        assert not target.exists()
    else:
        assert repository.export_compatibility(target) == target
        assert target.is_file()
    assert list(tmp_path.glob(".compatibility.json.*.tmp"))


@pytest.mark.parametrize("operation", ["load", "rename", "replay", "repair"])
def test_strict_operations_validate_payload_identity(tmp_path, operation):
    repository, project = _project_repository(tmp_path / "runtime")
    fingerprint = _fingerprint("capture")
    record, _, _ = _checkpoint(repository, project, fingerprint=fingerprint)
    payload = json.loads(record.path.read_text())
    payload["meta"]["artifact_id"] = str(uuid4())
    payload["meta"]["checksum"] = payload_checksum(payload)
    record.path.write_text(json.dumps(payload))
    if operation == "repair":
        assert "identity" in repository.repair_metadata(project).issues[0].reason
        return
    with pytest.raises(ArtifactValidationError, match="identity"):
        if operation == "load":
            repository.load(record.artifact_id)
        elif operation == "rename":
            repository.rename_artifact(record.artifact_id, "Rejected")
        else:
            _checkpoint(repository, project, request_id=record.checkpoint_request_id, fingerprint=fingerprint)
