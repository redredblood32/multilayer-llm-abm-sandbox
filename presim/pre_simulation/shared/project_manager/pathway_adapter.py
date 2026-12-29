"""Adapter exposing one unified project's Pathway folder to the legacy repository."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pre_simulation.pathway_builder.checkpoints.models import (
    MemoryPathwayProjectStore,
    ProjectRecord as PathwayProjectRecord,
    ProjectStatus,
)

from .models import PreSimulationProjectStore, utc_now_iso


class UnifiedPathwayProjectStore(MemoryPathwayProjectStore):
    """Keep the mature Pathway checkpoint API inside one unified project.

    The adapter deliberately subclasses the existing store because the Pathway
    scheduler uses that type as its boundary.  Project CRUD remains owned by
    :class:`PreSimulationProjectStore`; this class only projects the active
    project into the Pathway repository's expected record shape.
    """

    order_batch_dirname = "order_batches"

    def __init__(
        self,
        project_store: PreSimulationProjectStore,
        project_id: str,
    ) -> None:
        self.project_store = project_store
        self.bound_project_id = str(project_id)
        self.root_dir = project_store.root_dir
        self.trash_dir = project_store.trash_dir
        project_store.load_project(self.bound_project_id)
        project_store.builder_paths(
            self.bound_project_id, "pathway_builder"
        ).runs_dir.mkdir(parents=True, exist_ok=True)

    def _require_bound(self, project_id: Any) -> str:
        clean = str(project_id or "").strip()
        if clean != self.bound_project_id:
            raise ValueError(
                f"Pathway store is bound to project {self.bound_project_id}"
            )
        return clean

    def project_dir(self, project_id: str, *, trashed: bool = False) -> Path:
        if trashed:
            raise ValueError("Unified Pathway projects are trashed by the shared manager")
        self._require_bound(project_id)
        return self.project_store.builder_paths(
            self.bound_project_id, "pathway_builder"
        ).builder_dir

    def list_projects(self, *, trashed: bool = False) -> list[PathwayProjectRecord]:
        if trashed:
            return []
        return [self.load_project(self.bound_project_id)]

    def create_project(self, name: str) -> PathwayProjectRecord:
        del name
        raise RuntimeError("Create projects through the shared Project Manager")

    def load_project(
        self, project_id: str, *, trashed: bool = False
    ) -> PathwayProjectRecord:
        if trashed:
            raise FileNotFoundError("Unified project is not in the Pathway trash")
        self._require_bound(project_id)
        shared = self.project_store.load_project(project_id)
        state = self.project_store.read_subsystem(project_id, "pathway_builder")
        raw_status = str(state.get("status") or "pending")
        status_map = {
            "pending": ProjectStatus.DRAFT,
            "running": ProjectStatus.RUNNING,
            "interrupted": ProjectStatus.INTERRUPTED,
            "failed": ProjectStatus.FAILED,
            "cancelled": ProjectStatus.INTERRUPTED,
            "completed": ProjectStatus.COMPLETED,
        }
        checkpoint = self.project_store.read_checkpoint(
            project_id, "pathway_builder"
        )
        return PathwayProjectRecord(
            project_id=shared.project_id,
            name=shared.name,
            created_at=shared.created_at,
            updated_at=str(state.get("updated_at") or shared.updated_at),
            status=status_map.get(raw_status, ProjectStatus.DRAFT),
            current_run_id=(
                str(state["current_run_id"])
                if state.get("current_run_id")
                else None
            ),
            has_checkpoint=bool(
                state.get("current_run_id") and checkpoint is not None
            ),
            checkpoint_sequence=(
                int(state["checkpoint_sequence"])
                if state.get("checkpoint_sequence") is not None
                else None
            ),
            checkpoint_phase=(
                str(state["checkpoint_phase"])
                if state.get("checkpoint_phase")
                else None
            ),
            trashed=False,
        )

    def write_project(
        self,
        project: PathwayProjectRecord,
        *,
        trashed: bool | None = None,
    ) -> None:
        if trashed:
            raise ValueError("Use the shared Project Manager for trash operations")
        self._require_bound(project.project_id)
        status = project.status.value
        self.project_store.write_subsystem(
            project.project_id,
            "pathway_builder",
            {
                "current_run_id": project.current_run_id,
                "status": status,
                "phase": project.checkpoint_phase or status,
                "checkpoint_sequence": project.checkpoint_sequence,
                "checkpoint_phase": project.checkpoint_phase,
                "has_checkpoint": project.has_checkpoint,
                "updated_at": project.updated_at or utc_now_iso(),
            },
        )
        if project.has_checkpoint:
            checkpoint = self.project_store.read_checkpoint(
                project.project_id, "pathway_builder"
            )
            self.project_store.write_checkpoint(
                project.project_id,
                "pathway_builder",
                status=status,
                phase=project.checkpoint_phase or status,
                resumable=status
                in {
                    ProjectStatus.RUNNING.value,
                    ProjectStatus.INTERRUPTED.value,
                    ProjectStatus.FAILED.value,
                },
                publication_fingerprint=(
                    checkpoint.publication_fingerprint if checkpoint else None
                ),
            )

    def rename_project(self, project_id: str, name: str) -> PathwayProjectRecord:
        self.project_store.rename_project(project_id, name)
        return self.load_project(project_id)

    def trash_project(self, project_id: str) -> PathwayProjectRecord:
        self.project_store.trash_project(project_id)
        raise RuntimeError("Project moved to trash by the shared Project Manager")

    def restore_project(self, project_id: str) -> PathwayProjectRecord:
        self.project_store.restore_project(project_id)
        return self.load_project(project_id)

    def purge_project(self, project_id: str) -> None:
        self.project_store.purge_project(project_id)


__all__ = ["UnifiedPathwayProjectStore"]
