from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest


PRESIM_ROOT = Path(__file__).resolve().parents[1]
if str(PRESIM_ROOT) not in sys.path:
    sys.path.insert(0, str(PRESIM_ROOT))

from pre_simulation.pathway_builder.checkpoints.models import (  # noqa: E402
    AtomicJsonFile,
    MemoryPathwayProjectStore,
    ProjectStatus,
)
from pre_simulation.pathway_builder.checkpoints.runtime import (  # noqa: E402
    ArtifactWrite,
    CHAT_PROFILE_MANIFEST_ARTIFACT_KEY,
    MemoryPathwayRunRepository,
    build_chat_profile_artifact_writes,
)


def _chat_row(
    agent_id: int,
    agent_type: str | None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "id": agent_id,
        "vars_and_values": json.dumps({"role": f"role-{agent_id}"}),
        "pathways": json.dumps(
            [
                {
                    "kind": "edge",
                    "source_var": "role",
                    "target_var": "decision",
                    "mechanism": f"mechanism-{agent_id}",
                }
            ]
        ),
    }
    if agent_type is not None:
        row["agent_type"] = agent_type
    return row


def _without_manifest_agent_types(
    writes: tuple[ArtifactWrite, ...],
) -> tuple[ArtifactWrite, ...]:
    rewritten = []
    for write in writes:
        if write.key != CHAT_PROFILE_MANIFEST_ARTIFACT_KEY:
            rewritten.append(write)
            continue
        data = copy.deepcopy(write.data)
        for entry in data["profiles"]:
            entry.pop("agent_type", None)
        rewritten.append(
            ArtifactWrite(
                key=write.key,
                relative_path=write.relative_path,
                artifact_type=write.artifact_type,
                data=data,
            )
        )
    return tuple(rewritten)


def _complete_run(
    repository: MemoryPathwayRunRepository,
    project_id: str,
    *,
    rows: list[dict[str, object]],
    controller: dict[str, object] | None = None,
    legacy_manifest: bool = False,
) -> str:
    started = repository.start_run(
        project_id,
        frozen_input={"mode": "pathway_order_batch_aggregate"},
        controller=controller or {},
        cursor={},
    )
    run_id = started.checkpoint.run_id
    paths = repository.store.run_paths(project_id, run_id)
    AtomicJsonFile(paths.bundle_json).write(
        {
            "schema_version": "memory_pathway_bundle.v1",
            "chat_rows": rows,
        }
    )
    bundle_reference = repository.register_plain_file(
        project_id,
        run_id,
        relative_path=paths.relative(paths.bundle_json),
        artifact_type="json",
    )
    writes = build_chat_profile_artifact_writes(rows)
    if legacy_manifest:
        writes = _without_manifest_agent_types(writes)
    repository.commit(
        project_id,
        phase="complete",
        cursor={},
        controller=controller or {},
        artifact_writes=writes,
        artifact_references={"output.bundle_json": bundle_reference},
        status=ProjectStatus.COMPLETED.value,
    )
    return run_id


def test_chat_runs_hide_internal_children_and_stay_project_scoped(
    tmp_path: Path,
) -> None:
    store = MemoryPathwayProjectStore(tmp_path)
    first_project = store.create_project("First")
    second_project = store.create_project("Second")
    repository = MemoryPathwayRunRepository(store)

    _complete_run(
        repository,
        first_project.project_id,
        rows=[_chat_row(0, "Employer")],
        controller={
            "pathway_order_id": "O1",
            "pathway_order_agent_type": "Employer",
        },
    )
    _complete_run(
        repository,
        first_project.project_id,
        rows=[_chat_row(1, "Employee")],
        controller={
            "pathway_order_id": "O2",
            "pathway_order_agent_type": "Employee",
        },
    )
    first_aggregate = _complete_run(
        repository,
        first_project.project_id,
        rows=[
            _chat_row(0, "Employer"),
            _chat_row(1, "Employee"),
        ],
        controller={"pathway_batch_run_id": "batch-1"},
    )
    second_aggregate = _complete_run(
        repository,
        second_project.project_id,
        rows=[_chat_row(0, "Citizen")],
        controller={"pathway_batch_run_id": "batch-2"},
    )

    assert len(repository.list_completed_runs(first_project.project_id)) == 3
    assert [
        summary.run_id
        for summary in repository.list_completed_chat_runs(
            first_project.project_id
        )
    ] == [first_aggregate]
    assert [
        summary.run_id
        for summary in repository.list_completed_chat_runs(
            second_project.project_id
        )
    ] == [second_aggregate]


def test_chat_runs_keep_historical_aggregate_and_standalone_runs(
    tmp_path: Path,
) -> None:
    store = MemoryPathwayProjectStore(tmp_path)
    project = store.create_project("History")
    repository = MemoryPathwayRunRepository(store)

    aggregate = _complete_run(
        repository,
        project.project_id,
        rows=[_chat_row(0, "Employer")],
        controller={"pathway_batch_run_id": "batch-1"},
    )
    standalone = _complete_run(
        repository,
        project.project_id,
        rows=[_chat_row(1, "Citizen")],
        controller={},
    )

    chat_runs = repository.list_completed_chat_runs(project.project_id)
    assert {summary.run_id for summary in chat_runs} == {
        aggregate,
        standalone,
    }
    assert chat_runs == sorted(
        chat_runs,
        key=lambda summary: (summary.completed_at, summary.run_id),
        reverse=True,
    )


def test_chat_runs_exclude_incomplete_and_corrupt_runs(
    tmp_path: Path,
) -> None:
    store = MemoryPathwayProjectStore(tmp_path)
    project = store.create_project("Invalid history")
    repository = MemoryPathwayRunRepository(store)

    corrupt_run = _complete_run(
        repository,
        project.project_id,
        rows=[_chat_row(0, "Employer")],
    )
    corrupt_paths = store.run_paths(project.project_id, corrupt_run)
    manifest = AtomicJsonFile(corrupt_paths.chat_profile_manifest).read()
    manifest["data"]["profiles"][0]["agent_type"] = "Tampered"
    AtomicJsonFile(corrupt_paths.chat_profile_manifest).write(manifest)

    repository.start_run(
        project.project_id,
        frozen_input={"mode": "batch"},
        controller={},
        cursor={},
    )
    repository.interrupt(project.project_id, "test interruption")
    repository.start_run(
        project.project_id,
        frozen_input={"mode": "batch"},
        controller={},
        cursor={},
    )
    repository.fail(project.project_id, "test failure")

    uncached_repository = MemoryPathwayRunRepository(store)
    assert uncached_repository.list_completed_chat_runs(project.project_id) == []


def test_agent_types_are_stored_and_labels_keep_raw_agent_ids(
    tmp_path: Path,
) -> None:
    store = MemoryPathwayProjectStore(tmp_path)
    project = store.create_project("Typed")
    repository = MemoryPathwayRunRepository(store)
    run_id = _complete_run(
        repository,
        project.project_id,
        rows=[
            _chat_row(0, "Employer"),
            _chat_row(25, "Employee"),
        ],
    )

    completed = repository.load_completed_run(project.project_id, run_id)
    assert completed.chat_manifest is not None
    assert [
        entry["agent_type"]
        for entry in completed.chat_manifest["profiles"]
    ] == ["Employer", "Employee"]

    summaries = repository.list_completed_chat_profiles(
        project.project_id,
        run_id,
    )
    assert [summary.agent_id for summary in summaries] == ["0", "25"]
    assert [summary.label for summary in summaries] == [
        "Employer · Agent 0",
        "Employee · Agent 25",
    ]


def test_existing_manifest_types_fall_back_to_checksum_verified_bundle(
    tmp_path: Path,
) -> None:
    store = MemoryPathwayProjectStore(tmp_path)
    project = store.create_project("Legacy")
    repository = MemoryPathwayRunRepository(store)
    run_id = _complete_run(
        repository,
        project.project_id,
        rows=[_chat_row(7, "Citizen")],
        legacy_manifest=True,
    )

    completed = repository.load_completed_run(project.project_id, run_id)
    assert completed.chat_manifest is not None
    assert "agent_type" not in completed.chat_manifest["profiles"][0]
    assert repository.list_completed_chat_profiles(
        project.project_id,
        run_id,
    )[0].label == "Citizen · Agent 7"

    paths = store.run_paths(project.project_id, run_id)
    bundle = AtomicJsonFile(paths.bundle_json).read()
    bundle["chat_rows"][0]["agent_type"] = "Tampered"
    AtomicJsonFile(paths.bundle_json).write(bundle)

    uncached_repository = MemoryPathwayRunRepository(store)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        uncached_repository.list_completed_chat_profiles(
            project.project_id,
            run_id,
        )


def test_missing_legacy_agent_type_has_explicit_label(
    tmp_path: Path,
) -> None:
    store = MemoryPathwayProjectStore(tmp_path)
    project = store.create_project("Untyped legacy")
    repository = MemoryPathwayRunRepository(store)
    run_id = _complete_run(
        repository,
        project.project_id,
        rows=[_chat_row(3, None)],
        legacy_manifest=True,
    )

    summary = repository.list_completed_chat_profiles(
        project.project_id,
        run_id,
    )[0]
    assert summary.agent_id == "3"
    assert summary.agent_type is None
    assert summary.label == "Agent type unavailable · Agent 3"
