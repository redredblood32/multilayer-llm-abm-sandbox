from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from simulation_artifacts import (
    ArtifactConflictError,
    ArtifactCorruptError,
    ArtifactIntegrityError,
    ArtifactPathError,
    ArtifactRepository,
    ArtifactSnapshot,
    ArtifactUnsupportedVersionError,
    ArtifactValidationError,
)
from simulation_artifacts.validation import payload_checksum, validate_artifact_payload


def _snapshot(
    *,
    run_id: str = "run_test",
    status: str = "draft",
    simulation_type: str = "Bushfires",
) -> ArtifactSnapshot:
    ready = status == "ready"
    descriptor = (
        {
            "provider": "ollama",
            "model": "hermes-4:405b",
            "timeout": 120,
            "request_kwargs": {"max_tokens": 512},
            "concurrent_requests": 1,
            "api_key_status": "available",
        }
        if ready
        else None
    )
    return ArtifactSnapshot(
        source_run_id=run_id,
        status=status,
        topology={
            "layers": [
                {
                    "layer_id": 0,
                    "nodes": [],
                    "edges": [],
                    "node_form": {},
                    "cluster_membership": {},
                    "cluster_form": {},
                    "layer_kind": "manual",
                    "layer_key": "layer-0",
                    "layer_label": "Layer 1",
                    "edge_metadata": {},
                    "layer_meta": {},
                }
            ],
            "agent_descriptors": {},
            "generator_descriptors": {},
            "element_import_context": {},
            "collapsed_by_layer": {},
            "cluster_hub_positions_by_layer": {},
            "network_locked": ready,
        },
        abm={
            "grid_size_selection": [100, 10],
            "simulation_type_selection": simulation_type,
            "grid_lock": ready,
            "locked_grid_size": 100 if ready else None,
            "locked_subgrid_size": 10 if ready else None,
            "locked_simulation_type": simulation_type if ready else None,
            "decision_points": [],
            "dp_colors": {},
            "dp_is_saved": {},
            "abm_design_locked": ready,
            "abm_authoring_mode": "manual",
            "locked_abm_payload": {} if ready else None,
            "spawn_state": {
                "schema_version": 2,
                "locked": ready,
                "seed": 42,
                "layer_drafts": {},
                "saved_layer_configs": {},
                "initial_positions": {},
                "required_cell_capacity": 1 if ready else None,
                "shape_cells_by_layer": {},
                "shape_agent_ids_by_layer": {},
                "selected_layer_id": None,
                "preview_scope": "selected",
            },
            "spread_state": {
                "spread_abm_crawl_colors_ordered": [],
                "spread_abm_crawl_colors_widget": [],
                "spread_abm_grid_cache": [],
                "spread_abm_seed_state": {},
                "spread_abm_selected_subgrid": None,
                "spread_abm_selected_state": None,
                "spread_abm_preview_decision_point": None,
                "spread_abm_seed_value": None,
                "spread_abm_gif_fps": None,
                "spread_abm_gif_dpi": None,
                "spread_abm_module_params": {},
                "spread_abm_transition_delays": {},
                "spread_abm_transition_probabilities": {},
                "spread_abm_transition_thresholds": {},
            },
        },
        lifecycle={
            "lifecycle_locked": ready,
            "lifecycle_locked_payload": {} if ready else None,
            "lifecycle_rule_rows": [],
            "lifecycle_rule_source_signature": [],
        },
        exposure={
            "exposure_locked": ready,
            "exposure_policy_selections": {},
            "exposure_locked_payload": {} if ready else None,
            "exposure_source_signature": "ready-signature" if ready else None,
        },
        llm_configuration={
            "schema_version": "simulation_engine_llm_configuration.v1",
            "generator": descriptor,
            "agent": {
                "task_planner": descriptor,
                "decomposition": descriptor,
                "responder": descriptor,
                "summary": descriptor,
                "tool_planner": descriptor,
                "tool_execution": descriptor,
            },
            "all_locked": ready,
        },
        simulation_loop={
            "sim_loop_locked": ready,
            "sim_loop_ordered_tags": [],
            "locked_execution_plan": [] if ready else None,
            "conditional_execution_rows": [],
            "locked_conditional_execution": {"flows": []},
            "locked_decision_point_hooks": {},
        },
        ui_context={"active_layer_idx": None},
    )


def _project_repository(runtime_root: Path) -> tuple[ArtifactRepository, str]:
    repository = ArtifactRepository(runtime_root)
    project = repository.create_project("Test Project")
    return repository, project.project_id


def _save(
    repository: ArtifactRepository,
    project_id: str,
    snapshot: ArtifactSnapshot,
    *,
    name: str = "Test Artifact",
):
    return repository.save(snapshot, project_id=project_id, name=name)


def test_package_has_no_engine_or_streamlit_import_dependency() -> None:
    script = (
        "import sys; import simulation_artifacts; "
        "assert 'streamlit' not in sys.modules; "
        "assert not any(n == 'simulation_engine' or "
        "n.startswith('simulation_engine.') for n in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_save_discover_and_load_round_trip(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    first = _save(repository, project_id, _snapshot(), name="First")
    second = _save(
        repository, project_id, _snapshot(status="ready"), name="Second"
    )

    assert first.path != second.path
    assert first.artifact_id != second.artifact_id
    catalog = repository.discover(project_id)
    assert {record.artifact_id for record in catalog.records} == {
        first.artifact_id,
        second.artifact_id,
    }
    assert catalog.issues == ()
    assert list(catalog.records) == sorted(
        catalog.records,
        key=lambda item: (item.created_at, item.artifact_id),
        reverse=True,
    )

    loaded = repository.load(second.artifact_id)
    assert loaded.record == second
    assert loaded.snapshot == _snapshot(status="ready")
    assert loaded.payload["meta"]["schema_version"] == 1
    assert not list(repository.runtime_root.rglob("*.tmp"))


@pytest.mark.parametrize("llm_version", ["v1", "v2"])
def test_locked_execution_without_models_round_trips_as_draft(tmp_path, llm_version):
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    snapshot = replace(_snapshot(status="ready"), status="draft")
    snapshot.llm_configuration.update(deepcopy(_snapshot().llm_configuration))
    if llm_version == "v2":
        snapshot.llm_configuration.update(
            schema_version="simulation_engine_llm_configuration.v2",
            generator={role: None for role in ("planner", "responder", "tool")},
        )

    record = _save(repository, project_id, snapshot)

    assert record.status == "draft"
    assert repository.load(record.artifact_id).snapshot == snapshot
    assert repository.discover(project_id).issues == ()


@pytest.mark.parametrize("missing_role", [None, "planner", "responder", "tool"])
def test_partial_v2_generator_roles_with_complete_agents_round_trip(tmp_path, missing_role):
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    snapshot = replace(_snapshot(status="ready"), status="draft")
    descriptor = snapshot.llm_configuration["generator"]
    snapshot.llm_configuration.update(
        schema_version="simulation_engine_llm_configuration.v2",
        generator={
            role: deepcopy(descriptor) if missing_role is not None and role != missing_role else None
            for role in ("planner", "responder", "tool")
        },
        all_locked=False,
    )

    record = _save(repository, project_id, snapshot)

    assert repository.load(record.artifact_id).snapshot == snapshot


@pytest.mark.parametrize("llm_version", ["v1", "v2"])
def test_ready_artifact_still_rejects_incomplete_models(tmp_path, llm_version):
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    snapshot = _snapshot(status="ready")
    snapshot.llm_configuration.update(deepcopy(_snapshot().llm_configuration))
    if llm_version == "v2":
        snapshot.llm_configuration.update(
            schema_version="simulation_engine_llm_configuration.v2",
            generator={role: None for role in ("planner", "responder", "tool")},
        )

    with pytest.raises(ArtifactValidationError, match="Ready artifact has unlocked stages: LLM"):
        _save(repository, project_id, snapshot)
    assert repository.discover(project_id).records == ()
    assert not list(repository.runtime_root.rglob("simulation_design_artifact_v1_*.json"))


def test_complete_v2_configuration_round_trips_as_ready(tmp_path):
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    snapshot = _snapshot(status="ready")
    descriptor = snapshot.llm_configuration["generator"]
    snapshot.llm_configuration.update(
        schema_version="simulation_engine_llm_configuration.v2",
        generator={role: deepcopy(descriptor) for role in ("planner", "responder", "tool")},
    )

    record = _save(repository, project_id, snapshot)

    assert record.status == "ready"
    assert repository.load(record.artifact_id).snapshot == snapshot


def test_v2_generator_container_is_not_accepted_as_a_single_descriptor(tmp_path):
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    snapshot = _snapshot(status="ready")
    snapshot.llm_configuration["schema_version"] = "simulation_engine_llm_configuration.v2"

    with pytest.raises(ArtifactValidationError, match="LLM v2 Generator roles are invalid"):
        _save(repository, project_id, snapshot)
    assert repository.discover(project_id).records == ()


@pytest.mark.parametrize("llm_version", ["v1", "v2"])
@pytest.mark.parametrize("complete", [False, True])
def test_model_completion_flag_must_match_role_descriptors(tmp_path, llm_version, complete):
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    snapshot = _snapshot(status="ready" if complete else "draft")
    if llm_version == "v2":
        descriptor = snapshot.llm_configuration["generator"]
        snapshot.llm_configuration.update(
            schema_version="simulation_engine_llm_configuration.v2",
            generator={role: deepcopy(descriptor) for role in ("planner", "responder", "tool")},
        )
    snapshot.llm_configuration["all_locked"] = not complete

    with pytest.raises(ArtifactValidationError, match="LLM all_locked must match"):
        _save(repository, project_id, snapshot)
    assert repository.discover(project_id).records == ()


@pytest.mark.parametrize("name", ["", " \t\n", "x" * 101, None])
def test_invalid_names_have_a_specific_validation_type(name):
    from simulation_artifacts import ArtifactNameValidationError

    with pytest.raises(ArtifactNameValidationError) as error:
        ArtifactRepository._name(name, label="Artifact name")
    assert isinstance(error.value, ArtifactValidationError)


def test_project_crud_scopes_artifacts_and_enforces_unique_names(
    tmp_path: Path,
) -> None:
    repository, first_project_id = _project_repository(tmp_path / "runtime_data")
    second = repository.create_project("Second Project")
    first_artifact = _save(
        repository,
        first_project_id,
        _snapshot(run_id="run_first"),
        name="Baseline",
    )
    second_artifact = _save(
        repository,
        second.project_id,
        _snapshot(run_id="run_second"),
        name="Baseline",
    )

    assert [item.artifact_id for item in repository.discover(first_project_id).records] == [
        first_artifact.artifact_id
    ]
    assert [item.artifact_id for item in repository.discover(second.project_id).records] == [
        second_artifact.artifact_id
    ]
    with pytest.raises(ArtifactConflictError, match="Project name already exists"):
        repository.create_project(" second   project ")
    with pytest.raises(ArtifactConflictError, match="Artifact name already exists"):
        _save(
            repository,
            first_project_id,
            _snapshot(run_id="run_duplicate"),
            name=" baseline ",
        )

    renamed = repository.rename_project(second.project_id, "Renamed Project")
    assert renamed.name == "Renamed Project"
    assert renamed.artifact_count == 1


def test_artifact_rename_changes_only_catalog_metadata(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    record = _save(repository, project_id, _snapshot(), name="Before")
    before = record.path.read_bytes()

    renamed = repository.rename_artifact(record.artifact_id, "After")

    assert renamed.name == "After"
    assert renamed.path == record.path
    assert renamed.checksum == record.checksum
    assert record.path.read_bytes() == before
    assert repository.load(record.artifact_id).record.name == "After"


def test_artifact_and_project_deletion_are_permanent(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    first = _save(repository, project_id, _snapshot(), name="First")
    second = _save(
        repository,
        project_id,
        _snapshot(run_id="run_second"),
        name="Second",
    )

    repository.delete_artifact(first.artifact_id)
    assert not first.path.exists()
    assert [item.artifact_id for item in repository.discover(project_id).records] == [
        second.artifact_id
    ]

    repository.delete_project(project_id)
    assert not second.path.exists()
    assert repository.list_projects() == ()


def test_project_delete_cleans_registration_for_an_already_missing_file(
    tmp_path: Path,
) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    record = _save(repository, project_id, _snapshot())
    record.path.unlink()
    assert len(repository.discover(project_id).issues) == 1

    repository.delete_project(project_id)

    assert repository.list_projects() == ()


def test_delete_rolls_back_file_when_catalog_commit_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    record = _save(repository, project_id, _snapshot())
    original_write = repository._write_catalog
    calls = 0

    def fail_once(catalog):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("injected catalog failure")
        return original_write(catalog)

    monkeypatch.setattr(repository, "_write_catalog", fail_once)
    with pytest.raises(OSError, match="injected catalog failure"):
        repository.delete_artifact(record.artifact_id)

    assert record.path.is_file()
    assert repository.load(record.artifact_id).record == record
    assert not list(repository.runtime_root.rglob("*.deleting"))


def test_project_delete_rolls_back_all_files_when_staging_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    first = _save(repository, project_id, _snapshot(), name="First")
    second = _save(
        repository,
        project_id,
        _snapshot(run_id="run_second"),
        name="Second",
    )
    original_replace = os.replace
    staged_count = 0

    def fail_second_stage(source, target):
        nonlocal staged_count
        if str(target).endswith(".deleting"):
            staged_count += 1
            if staged_count == 2:
                raise OSError("injected staging failure")
        return original_replace(source, target)

    monkeypatch.setattr("simulation_artifacts.repository.os.replace", fail_second_stage)
    with pytest.raises(OSError, match="injected staging failure"):
        repository.delete_project(project_id)

    assert first.path.is_file()
    assert second.path.is_file()
    assert repository.list_projects()[0].artifact_count == 2
    assert not list(repository.runtime_root.rglob("*.deleting"))


def test_unregistered_legacy_artifacts_are_ignored(tmp_path: Path) -> None:
    runtime_root = tmp_path / "runtime_data"
    repository, project_id = _project_repository(runtime_root)
    legacy_dir = runtime_root / "legacy_run" / "artifacts"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "legacy.json").write_text("{broken", encoding="utf-8")

    catalog = repository.discover(project_id)

    assert catalog.records == ()
    assert catalog.issues == ()


@pytest.mark.parametrize("status", ["draft", "ready"])
def test_crime_simulation_type_round_trips(
    tmp_path: Path,
    status: str,
) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    snapshot = _snapshot(status=status, simulation_type="Crime")

    record = _save(repository, project_id, snapshot)
    loaded = repository.load(record.artifact_id)

    assert loaded.snapshot == snapshot
    assert loaded.snapshot.abm["simulation_type_selection"] == "Crime"
    assert loaded.snapshot.abm["locked_simulation_type"] == (
        "Crime" if status == "ready" else None
    )


def test_unknown_simulation_type_is_rejected(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")

    with pytest.raises(ArtifactValidationError, match="simulation_type_selection"):
        _save(repository, project_id, _snapshot(simulation_type="Unknown"))


def test_unknown_locked_simulation_type_is_rejected(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    snapshot = _snapshot(status="ready")
    snapshot.abm["locked_simulation_type"] = "Unknown"

    with pytest.raises(ArtifactValidationError, match="locked_simulation_type"):
        _save(repository, project_id, snapshot)


def test_tampered_checksum_is_rejected(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    record = _save(repository, project_id, _snapshot())
    payload = json.loads(record.path.read_text(encoding="utf-8"))
    payload["topology"]["network_locked"] = True
    record.path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError):
        repository.load(record.artifact_id)
    catalog = repository.discover(project_id)
    assert catalog.records == ()
    assert "checksum" in catalog.issues[0].reason.casefold()


@pytest.mark.parametrize("prototype_version", [8, 9])
def test_prototype_versions_are_rejected(prototype_version: int) -> None:
    payload = {
        "meta": {
            "kind": "simulation_design_artifact",
            "schema_version": prototype_version,
        }
    }
    with pytest.raises(ArtifactUnsupportedVersionError):
        validate_artifact_payload(payload)


def test_corrupt_file_is_isolated_during_discovery(tmp_path: Path) -> None:
    runtime_root = tmp_path / "runtime_data"
    repository, project_id = _project_repository(runtime_root)
    valid = _save(
        repository,
        project_id,
        _snapshot(run_id="run_valid"),
        name="Valid",
    )
    broken = _save(
        repository,
        project_id,
        _snapshot(run_id="run_broken"),
        name="Broken",
    ).path
    broken.write_text("{broken", encoding="utf-8")

    catalog = repository.discover(project_id)
    assert [record.artifact_id for record in catalog.records] == [valid.artifact_id]
    assert len(catalog.issues) == 1
    assert catalog.issues[0].path == broken


def test_unsafe_run_id_is_rejected(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    with pytest.raises(ArtifactPathError):
        _save(repository, project_id, _snapshot(run_id="../escape"))
    assert not (tmp_path / "escape").exists()


def test_exact_v1_sections_reject_unknown_durable_fields(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    record = _save(repository, project_id, _snapshot())
    payload = json.loads(record.path.read_text(encoding="utf-8"))
    payload["topology"]["prototype_setting"] = True
    payload["meta"]["checksum"] = payload_checksum(payload)

    with pytest.raises(ArtifactValidationError, match="prototype_setting"):
        validate_artifact_payload(payload)


def test_atomic_write_failure_leaves_no_target_or_temporary_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")

    def fail_replace(_source: str, _target: Path) -> None:
        raise OSError("injected atomic replace failure")

    monkeypatch.setattr("simulation_artifacts.repository.os.replace", fail_replace)
    with pytest.raises(OSError, match="injected atomic replace failure"):
        _save(repository, project_id, _snapshot())

    artifact_dir = repository.runtime_root / "run_test" / "artifacts"
    assert artifact_dir.is_dir()
    assert list(artifact_dir.iterdir()) == []


def test_save_catalog_failure_removes_unregistered_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")

    def fail_catalog_commit(_catalog) -> None:
        raise OSError("injected catalog commit failure")

    monkeypatch.setattr(repository, "_write_catalog", fail_catalog_commit)
    with pytest.raises(OSError, match="injected catalog commit failure"):
        _save(repository, project_id, _snapshot())

    artifact_dir = repository.runtime_root / "run_test" / "artifacts"
    assert artifact_dir.is_dir()
    assert list(artifact_dir.iterdir()) == []
    assert repository.discover(project_id).records == ()
    assert not list(repository.runtime_root.rglob("*.tmp"))


def test_save_cleanup_failure_preserves_catalog_error_and_ignores_orphan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")

    def fail_catalog_commit(_catalog) -> None:
        raise OSError("primary catalog failure")

    def fail_cleanup(_path, *, missing_ok=False) -> None:
        del missing_ok
        raise OSError("secondary cleanup failure")

    monkeypatch.setattr(repository, "_write_catalog", fail_catalog_commit)
    monkeypatch.setattr(Path, "unlink", fail_cleanup)

    with pytest.raises(OSError, match="primary catalog failure") as captured:
        _save(repository, project_id, _snapshot())

    assert any(
        "secondary cleanup failure" in note
        for note in getattr(captured.value, "__notes__", [])
    )
    assert repository.discover(project_id).records == ()
    orphan_files = list(repository.runtime_root.rglob("simulation_design_artifact_v1_*.json"))
    assert len(orphan_files) == 1


def test_discovery_rejects_containment_escape_through_symlink(tmp_path: Path) -> None:
    runtime_root = tmp_path / "runtime_data"
    repository, project_id = _project_repository(runtime_root)
    registered = _save(repository, project_id, _snapshot(run_id="run_link"))
    external_repository, external_project_id = _project_repository(
        tmp_path / "external_runtime"
    )
    external = _save(
        external_repository,
        external_project_id,
        _snapshot(run_id="run_external"),
    )
    registered.path.unlink()
    link = registered.path
    try:
        link.symlink_to(external.path)
    except OSError:
        pytest.skip("Symbolic links are unavailable on this platform")

    catalog = repository.discover(project_id)
    assert catalog.records == ()
    assert len(catalog.issues) == 1
    assert "Symbolic-link" in catalog.issues[0].reason


def test_repository_rejects_credentials_in_any_snapshot_section(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    snapshot = _snapshot()
    snapshot.topology["agent_descriptors"]["agent-1"] = {
        "provider_password": "must-not-persist"
    }

    with pytest.raises(ArtifactValidationError, match="credential field"):
        _save(repository, project_id, snapshot)
    assert repository.discover(project_id).records == ()


def test_load_retries_transient_os_read_failures(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    record = _save(repository, project_id, _snapshot())
    original_read_payload = ArtifactRepository._read_payload
    remaining_failures = [2]

    def flaky_read_payload(path: Path):
        if remaining_failures[0] > 0:
            remaining_failures[0] -= 1
            raise ArtifactCorruptError(
                "Artifact file is not valid UTF-8 JSON."
            ) from OSError("transient file-provider error")
        return original_read_payload(path)

    with (
        patch.object(
            ArtifactRepository, "_read_payload", staticmethod(flaky_read_payload)
        ),
        patch("simulation_artifacts.repository.time.sleep") as sleep,
    ):
        loaded = repository.load(record.artifact_id)

    assert loaded.record.artifact_id == record.artifact_id
    assert remaining_failures[0] == 0
    assert sleep.call_count == 2


def test_load_does_not_retry_genuine_json_corruption(tmp_path: Path) -> None:
    repository, project_id = _project_repository(tmp_path / "runtime_data")
    record = _save(repository, project_id, _snapshot())
    record.path.write_text("{broken", encoding="utf-8")
    original_read_payload = ArtifactRepository._read_payload
    calls = [0]

    def counting_read_payload(path: Path):
        calls[0] += 1
        return original_read_payload(path)

    with (
        patch.object(
            ArtifactRepository, "_read_payload", staticmethod(counting_read_payload)
        ),
        patch("simulation_artifacts.repository.time.sleep") as sleep,
    ):
        with pytest.raises(ArtifactCorruptError):
            repository.load(record.artifact_id)

    assert calls[0] == 1
    sleep.assert_not_called()
