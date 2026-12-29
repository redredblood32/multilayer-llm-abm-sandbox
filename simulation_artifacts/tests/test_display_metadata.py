"""Catalogue display contracts; no payload I/O for shape validation."""
from copy import deepcopy
import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from simulation_artifacts import (
    ArtifactListingRecord, ArtifactMetadataCatalog, ArtifactValidationError,
    DISPLAY_METADATA_SCHEMA, validate_display_metadata,
)
from simulation_artifacts import repository as repository_module
from simulation_artifacts.validation import (
    DISPLAY_METADATA_FORMAT_CHECKER, display_metadata_from_validated_payload,
)
from test_checkpoint_repository import _checkpoint
from test_repository import _project_repository, _save, _snapshot


def _notes(version=1):
    result = {
        "version": 1, "schema_version": version,
        "created_at": "2026-10-28T05:10:00Z", "source_run_id": "bushfire-design",
        "status": "draft", "checksum": "a" * 64,
    }
    if version == 2:
        result.update(origin_page="Spawn & Colour", includes_drafts=True)
    return result


def test_documented_registration_and_manifest_examples_pass_format_checked_schemas():
    fixture = Path(__file__).with_name("fixtures") / "metadata.json"
    catalogue, registration_schema, manifest, manifest_schema = json.loads(
        fixture.read_text(encoding="utf-8")
    )
    registration = next(iter(catalogue["artifacts"].values()))
    for example, schema in ((registration, registration_schema), (manifest, manifest_schema)):
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema, format_checker=DISPLAY_METADATA_FORMAT_CHECKER).validate(example)
    Draft202012Validator.check_schema(DISPLAY_METADATA_SCHEMA)
    assert validate_display_metadata(registration["display_metadata"]) == registration["display_metadata"]
    # Format checking is active, not documentation-only annotation.
    registration["registered_at"] = "yesterday"
    assert not Draft202012Validator(registration_schema, format_checker=DISPLAY_METADATA_FORMAT_CHECKER).is_valid(registration)


@pytest.mark.parametrize("version", [1, 2])
def test_notes_validate_detach_and_require_no_payload_io(version, monkeypatch):
    monkeypatch.setattr(Path, "open", lambda *_a, **_k: pytest.fail("metadata validation opened a file"))
    value = _notes(version)
    validated = validate_display_metadata(value)
    assert validated == value and validated is not value


@pytest.mark.parametrize("patch", [
    {"version": 2}, {"version": True}, {"version": 1.0},
    {"schema_version": 3}, {"schema_version": True}, {"schema_version": 2.0},
    {"created_at": "yesterday"}, {"created_at": "2026-02-30T00:00:00Z"},
    {"created_at": "2026-10-28"}, {"created_at": "2026-10-28T05:10:00+10:00"},
    {"created_at": "2026-10-28T05:10:00"},
    {"created_at": "2026-10-28 05:10:00Z"},
    {"created_at": "2016-12-31T23:59:60Z"},
    {"checksum": "a" * 63}, {"checksum": "A" * 64}, {"checksum": "a" * 64 + "\n"},
    {"source_run_id": "../escape"}, {"source_run_id": "flood\n"},
    {"status": "unknown"}, {"origin_page": "  "}, {"origin_page": ""},
    {"includes_drafts": "false"}, {"includes_drafts": 0}, {"extra": "unsupported"},
])
def test_invalid_new_notes_rejected(patch):
    value = {**_notes(2), **patch}
    with pytest.raises(ArtifactValidationError):
        validate_display_metadata(value)


def test_lowercase_rfc3339_utc_timestamp_is_supported():
    notes = {**_notes(), "created_at": "2026-10-28t05:10:00z"}
    assert validate_display_metadata(notes) == notes


@pytest.mark.parametrize("version", [1, 2])
def test_required_fields_and_v1_v2_checkpoint_rules(version):
    value = _notes(version)
    for key in value:
        incomplete = deepcopy(value)
        incomplete.pop(key)
        with pytest.raises(ArtifactValidationError):
            validate_display_metadata(incomplete)
    if version == 1:
        for key, extra in (("origin_page", "Execution"), ("includes_drafts", False)):
            with pytest.raises(ArtifactValidationError):
                validate_display_metadata({**value, key: extra})


def test_listing_unknown_details_are_not_validated_artifact_defaults():
    listed = ArtifactListingRecord("artifact", "project", "Name", Path("snapshot.json"), "registered")
    assert listed.schema_version is listed.created_at is listed.status is None
    assert listed.source_run_id is listed.checksum is None
    assert listed.checkpoint_origin_page is listed.includes_drafts is None
    assert ArtifactMetadataCatalog((listed,), ()).records == (listed,)


@pytest.mark.parametrize("version", [1, 2])
def test_save_publishes_projection_from_validated_payload_before_commit(tmp_path, monkeypatch, version):
    repository, project_id = _project_repository(tmp_path / "runtime")
    original_record = repository._record
    committed = False
    write_catalog = repository._write_catalog

    def record_before_commit(*args, **kwargs):
        assert not committed, "receipt must be constructed before publication"
        return original_record(*args, **kwargs)

    def publish(catalog):
        nonlocal committed
        for registration in catalog["artifacts"].values():
            validate_display_metadata(registration["display_metadata"])
        write_catalog(catalog)
        committed = True

    monkeypatch.setattr(repository, "_record", record_before_commit)
    monkeypatch.setattr(repository, "_write_catalog", publish)
    # Save already owns a validated in-memory payload, and must not reopen it.
    monkeypatch.setattr(repository, "_read_payload", lambda *_a: pytest.fail("Save reopened payload"))
    record = _save(repository, project_id, _snapshot()) if version == 1 else _checkpoint(repository, project_id)[0]
    catalog = json.loads(repository.catalog_path.read_text())
    payload = json.loads(record.path.read_text())
    notes = catalog["artifacts"][record.artifact_id]["display_metadata"]
    assert notes == display_metadata_from_validated_payload(payload)
    assert set(notes) == set(_notes(version))
    assert notes["checksum"] == record.checksum
    assert committed


@pytest.mark.parametrize("notes", [None, {}, {"version": 999}, "broken", [1, 2]])
def test_malformed_notes_preserved_through_base_validation_and_unrelated_mutations(tmp_path, notes):
    repository, project_id = _project_repository(tmp_path / "runtime")
    record = _save(repository, project_id, _snapshot())
    catalog = json.loads(repository.catalog_path.read_text())
    catalog["artifacts"][record.artifact_id]["display_metadata"] = notes
    repository.catalog_path.write_text(json.dumps(catalog))
    assert repository.list_projects()[0].project_id == project_id
    assert repository.load(record.artifact_id).record.artifact_id == record.artifact_id
    repository.rename_project(project_id, "Renamed project")
    _save(repository, project_id, _snapshot(), name="Second")
    other = repository.create_project("Other")
    repository.delete_project(other.project_id)
    persisted = json.loads(repository.catalog_path.read_text())
    assert persisted["artifacts"][record.artifact_id]["display_metadata"] == notes


def test_legacy_registration_stays_without_notes_on_unrelated_mutation(tmp_path):
    repository, project_id = _project_repository(tmp_path / "runtime")
    record = _save(repository, project_id, _snapshot())
    catalog = json.loads(repository.catalog_path.read_text())
    catalog["artifacts"][record.artifact_id].pop("display_metadata")
    repository.catalog_path.write_text(json.dumps(catalog))
    repository.rename_project(project_id, "Still legacy")
    assert "display_metadata" not in json.loads(repository.catalog_path.read_text())["artifacts"][record.artifact_id]


@pytest.mark.parametrize("version", [1, 2])
def test_invalid_extracted_notes_fail_before_any_payload_or_registration_write(tmp_path, monkeypatch, version):
    repository, project_id = _project_repository(tmp_path / "runtime")
    before = repository.catalog_path.read_bytes()
    def invalid(_payload):
        return validate_display_metadata({**_notes(version), "version": 999})
    monkeypatch.setattr(repository_module, "display_metadata_from_validated_payload", invalid)
    with pytest.raises(ArtifactValidationError):
        _save(repository, project_id, _snapshot()) if version == 1 else _checkpoint(repository, project_id)
    assert repository.catalog_path.read_bytes() == before
    assert not list(repository.runtime_root.glob("*/artifacts/*"))
