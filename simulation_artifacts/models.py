from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


ARTIFACT_KIND = "simulation_design_artifact"
ARTIFACT_SCHEMA_VERSION = 1
DISPLAY_METADATA_VERSION = 1
# Version 2 is written only by the authoring-checkpoint operation; it keeps
# every version-1 section unchanged and adds ``checkpoint`` + ``authoring``.
ARTIFACT_CHECKPOINT_SCHEMA_VERSION = 2
SUPPORTED_ARTIFACT_SCHEMA_VERSIONS = (
    ARTIFACT_SCHEMA_VERSION,
    ARTIFACT_CHECKPOINT_SCHEMA_VERSION,
)
AUTHORING_ENVELOPE_SCHEMA = "preview_authoring_envelope.v1"
ARTIFACT_STATUSES = frozenset({"draft", "ready"})


@dataclass(frozen=True, slots=True)
class ArtifactSnapshot:
    """JSON-safe, authoritative Simulation Design state."""

    source_run_id: str
    status: str
    topology: dict[str, Any]
    abm: dict[str, Any]
    lifecycle: dict[str, Any]
    exposure: dict[str, Any]
    llm_configuration: dict[str, Any]
    simulation_loop: dict[str, Any]
    ui_context: dict[str, Any]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ArtifactSnapshot":
        meta = value["meta"]
        return cls(
            source_run_id=str(meta["source_run_id"]),
            status=str(meta["status"]),
            topology=deepcopy(dict(value["topology"])),
            abm=deepcopy(dict(value["abm"])),
            lifecycle=deepcopy(dict(value["lifecycle"])),
            exposure=deepcopy(dict(value["exposure"])),
            llm_configuration=deepcopy(dict(value["llm_configuration"])),
            simulation_loop=deepcopy(dict(value["simulation_loop"])),
            ui_context=deepcopy(dict(value["ui_context"])),
        )

    def sections(self) -> dict[str, dict[str, Any]]:
        return {
            "topology": deepcopy(self.topology),
            "abm": deepcopy(self.abm),
            "lifecycle": deepcopy(self.lifecycle),
            "exposure": deepcopy(self.exposure),
            "llm_configuration": deepcopy(self.llm_configuration),
            "simulation_loop": deepcopy(self.simulation_loop),
            "ui_context": deepcopy(self.ui_context),
        }


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    artifact_id: str
    project_id: str
    name: str
    source_run_id: str
    created_at: str
    status: str
    schema_version: int
    checksum: str
    path: Path
    # Checkpoint metadata (schema version 2 only); None for every v1 artifact.
    checkpoint_sequence: int | None = None
    checkpoint_request_id: str | None = None
    checkpoint_origin_page: str | None = None
    includes_drafts: bool = False


@dataclass(frozen=True, slots=True)
class ArtifactIssue:
    path: Path
    reason: str


@dataclass(frozen=True, slots=True)
class ArtifactCatalog:
    records: tuple[ArtifactRecord, ...]
    issues: tuple[ArtifactIssue, ...]


@dataclass(frozen=True, slots=True)
class ArtifactListingRecord:
    """Catalogue projection only; never evidence of payload integrity/readiness.

    Registration identity, name, path, sequence and request remain authoritative.
    Missing or invalid display notes leave payload-derived details unknown.
    """

    artifact_id: str
    project_id: str
    name: str
    path: Path
    registered_at: str
    checkpoint_sequence: int | None = None
    checkpoint_request_id: str | None = None
    source_run_id: str | None = None
    created_at: str | None = None
    status: str | None = None
    schema_version: int | None = None
    checksum: str | None = None
    checkpoint_origin_page: str | None = None
    includes_drafts: bool | None = None


@dataclass(frozen=True, slots=True)
class ArtifactMetadataCatalog:
    """Metadata listings plus independent, potentially repairable issues."""

    records: tuple[ArtifactListingRecord, ...]
    issues: tuple[ArtifactIssue, ...]


@dataclass(frozen=True, slots=True)
class ArtifactMetadataRepairResult:
    updated_count: int
    issues: tuple[ArtifactIssue, ...]
    backup_path: Path | None = None


@dataclass(frozen=True, slots=True)
class LoadedArtifact:
    record: ArtifactRecord
    snapshot: ArtifactSnapshot
    payload: dict[str, Any]
    # Schema version 2 only: detached copies of the authoring envelope and
    # checkpoint section. Version-1 artifacts carry None for both.
    authoring: dict[str, Any] | None = None
    checkpoint: dict[str, Any] | None = None

    @property
    def schema_version(self) -> int:
        return int(self.record.schema_version)


@dataclass(frozen=True, slots=True)
class ArtifactProjectRecord:
    project_id: str
    name: str
    created_at: str
    updated_at: str
    artifact_count: int
    checkpoint_high_water: int = 0
