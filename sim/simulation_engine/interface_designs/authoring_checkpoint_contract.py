"""Frozen shared contract for Preview "Update checkpoint" (coordinator-owned).

Backend owns ``authoring_checkpoint_service`` / ``authoring_checkpoint_adapters``
and the ``simulation_artifacts`` package; the UI owns ``checkpoint_action_view``
and the editor integrations. Both code against this module only. Nothing here
imports Streamlit: the transport objects are detached JSON-shaped values with
no Streamlit objects, callbacks or credentials.

Service entry points (implemented in ``authoring_checkpoint_service``)::

    capture_checkpoint(state, origin) -> CheckpointCapture
    save_checkpoint(capture, *, project_id, request_id) -> CheckpointReceipt
    prepare_checkpoint_restore(loaded) -> PreparedCheckpointRestore

The UI submits one request identity per deliberate click. It never assembles
artifact sections or allocates checkpoint numbers itself.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any


# Envelope identifiers stored inside a schema-version-2 artifact.
AUTHORING_ENVELOPE_SCHEMA = "preview_authoring_envelope.v1"
CHECKPOINT_DISPLAY_TIMEZONE = "Australia/Brisbane"
CHECKPOINT_TOOLTIP = "Create a new checkpoint of the whole project, including unfinished edits."
CHECKPOINT_BUTTON_LABEL = "Update checkpoint"

# Origin pages, in display spelling (names and toasts use these verbatim).
ORIGIN_LAYER_VIEW = "Layer view"
ORIGIN_PARAMETERS = "Parameters"
ORIGIN_SPAWN_COLOUR = "Spawn & Colour"
ORIGIN_LIFECYCLE_EXPOSURE = "Lifecycle & Exposure"
ORIGIN_EXECUTION = "Execution"
ORIGIN_LLM_MODELS = "LLM Models"
ORIGIN_RUN = "Run"
ORIGIN_DESIGN_WINDOW = "Design window"
ORIGIN_PAGES = (
    ORIGIN_LAYER_VIEW, ORIGIN_PARAMETERS, ORIGIN_SPAWN_COLOUR,
    ORIGIN_LIFECYCLE_EXPOSURE, ORIGIN_EXECUTION, ORIGIN_LLM_MODELS,
    ORIGIN_RUN, ORIGIN_DESIGN_WINDOW,
)

# Draft owner identifiers: one adapter per owner (explicit allowlist).
OWNER_LAYER_VIEW = "layer_view"
OWNER_ELEMENT_DESIGN = "element_design"        # Agent / Generator / Cluster Design
OWNER_PARAMETERS = "parameters"
OWNER_SPAWN_COLOUR = "spawn_colour"
OWNER_LIFECYCLE = "lifecycle"
OWNER_EXPOSURE = "exposure"
OWNER_EXECUTION = "execution"
OWNER_LLM_MODELS = "llm_models"
DRAFT_OWNERS = (
    OWNER_LAYER_VIEW, OWNER_ELEMENT_DESIGN, OWNER_PARAMETERS, OWNER_SPAWN_COLOUR,
    OWNER_LIFECYCLE, OWNER_EXPOSURE, OWNER_EXECUTION, OWNER_LLM_MODELS,
)

# UI-only session keys (never captured, cleared on project/generation change).
CHECKPOINT_REQUEST_KEY = "_authoring_checkpoint_request"
CHECKPOINT_FEEDBACK_KEY = "_authoring_checkpoint_feedback"
CHECKPOINT_UI_KEY_PREFIX = "_authoring_checkpoint_"


class CheckpointError(RuntimeError):
    """Base error for the checkpoint service."""


class DraftSyncError(CheckpointError):
    """A registered input-synchronisation hook could not read current input.

    The operation must then not report a successful "current state" checkpoint.
    """


class CheckpointBlockedError(CheckpointError):
    """Run active, ownership unverifiable, no topology layer, or stale project."""


class CheckpointCommittedRefreshError(CheckpointError):
    """The checkpoint committed durably but the UI bookkeeping/refresh failed.

    ``receipt`` identifies the committed artifact so the UI can say "saved"
    and must not invite a duplicate save.
    """

    def __init__(self, message: str, receipt: "CheckpointReceipt") -> None:
        super().__init__(message)
        self.receipt = receipt


@dataclass(frozen=True, slots=True)
class CheckpointOrigin:
    page: str                         # one of ORIGIN_PAGES
    design_section: str | None = None  # Design-window section id when page == Design window


@dataclass(frozen=True, slots=True)
class CheckpointCapture:
    """One frozen capture; an uncertain retry reuses exactly this object.

    ``snapshot`` is the applied configuration (an ``ArtifactSnapshot`` built by
    the existing serializer; Draft/Ready describes only it). ``drafts`` maps a
    DRAFT_OWNERS id to that owner's detached JSON object. ``editing_context`` is
    route/selection/window/hierarchy/view state. ``fingerprint`` is a SHA-256 of
    the canonical JSON of (snapshot sections, drafts, editing_context, origin).
    """

    snapshot: Any
    drafts: Mapping[str, Mapping[str, Any]]
    editing_context: Mapping[str, Any]
    origin: CheckpointOrigin
    project_id: str
    generation: tuple[Any, ...]
    captured_at: str                  # UTC ISO-8601 with trailing "Z"
    fingerprint: str

    @property
    def includes_drafts(self) -> bool:
        return any(bool(value) for value in self.drafts.values())


@dataclass(frozen=True, slots=True)
class CheckpointReceipt:
    artifact_id: str
    project_id: str
    request_id: str
    sequence: int
    name: str                         # "Checkpoint 007 · Execution · 28 Oct 2026, 15:10"
    origin_page: str
    created_at: str                   # UTC
    includes_drafts: bool
    replayed: bool = False            # True when an earlier commit of this request was returned


@dataclass(frozen=True, slots=True)
class PreparedCheckpointRestore:
    """Fully validated restore plan; built before the workspace is touched.

    For a version-1 artifact ``drafts`` and ``editing_context`` are empty and
    restoration clears the replaced workspace's drafts.
    """

    loaded: Any                       # simulation_artifacts.LoadedArtifact
    schema_version: int
    drafts: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    editing_context: Mapping[str, Any] = field(default_factory=dict)
    # Session-state patch produced by the owner adapters for drafts/context,
    # applied inside the existing restore transaction after applied state.
    draft_state_patch: Mapping[str, Any] = field(default_factory=dict)
    dropped_owners: tuple[str, ...] = ()   # owners whose identities no longer resolve


@dataclass(frozen=True, slots=True)
class CheckpointBindings:
    """Interface-owned callables the service needs; bound once by the coordinator.

    The interface module is a Streamlit script, so the service never imports it.
    ``serialize_applied()`` returns the existing ``ArtifactSnapshot`` (applied
    configuration, unchanged serializer). ``blocked_reason(project_id)`` returns
    None when saving is allowed, else short user copy (run active, ownership
    unverifiable, no topology layer). ``generation(state)`` returns the current
    (project_id, active_run_id) generation tuple.
    """

    repository: Any                                   # simulation_artifacts.ArtifactRepository
    serialize_applied: Callable[[], Any]
    blocked_reason: Callable[[str], str | None]
    generation: Callable[[Mapping[str, Any]], tuple[Any, ...]]


_BINDINGS: list[CheckpointBindings] = []


def bind_checkpoint_interface(bindings: CheckpointBindings) -> None:
    _BINDINGS[:] = [bindings]


def checkpoint_bindings() -> CheckpointBindings:
    if not _BINDINGS:
        raise CheckpointError("Checkpoint service is not bound to the interface.")
    return _BINDINGS[0]


# --- Input synchronisation hooks (UI registers; service runs before capture) --
DraftSyncHook = Callable[[MutableMapping[str, Any]], None]
_SYNC_HOOKS: dict[str, DraftSyncHook] = {}


def register_draft_sync_hook(name: str, hook: DraftSyncHook) -> None:
    """Register an idempotent hook that copies latest widget values into drafts.

    Hooks must never Apply, Save settings, Lock, compile or commit structure.
    Re-registering a name replaces the previous hook.
    """
    _SYNC_HOOKS[str(name)] = hook


def run_draft_sync_hooks(state: MutableMapping[str, Any]) -> None:
    for name, hook in list(_SYNC_HOOKS.items()):
        try:
            hook(state)
        except Exception as exc:  # pragma: no cover - surfaced to the UI
            raise DraftSyncError(f"Input synchronisation failed for {name}.") from exc


def registered_sync_hooks() -> tuple[str, ...]:
    return tuple(_SYNC_HOOKS)
