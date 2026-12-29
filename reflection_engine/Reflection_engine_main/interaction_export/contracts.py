"""Versioned contracts, typed identities, enums and table schemas for interaction_export."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import re
from typing import Any

SCHEMA_VERSION = "interaction_export.v1"
WORKBOOK_NAME = "interactions.xlsx"
DEFAULT_CSV_FIELD_LIMIT = 64 * 1024 * 1024
MAX_ISSUE_DETAIL_LEN = 400
MAX_SOURCE_REF_LEN = 240

# Absolute filesystem path pattern used to strip machine-specific paths from diagnostics.
_ABS_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._@+\-]+){2,}|[A-Za-z]:\\(?:[^\\\s]+\\)+[^\\\s]*")
_SECRET_RE = re.compile(
    r"(?i)(?:api[_-]?key|authorization|access[_-]?token|secret|password|bearer)\s*[:=]\s*\S+"
)


class InteractionExportError(ValueError):
    """Base error for interaction dataset validation and export."""


class CompanionValidationError(InteractionExportError):
    """Raised when an optional companion trace or manifest is invalid or mismatched."""


class SourceStabilityError(InteractionExportError):
    """Raised when an immutable input file changes during export."""


class ExportCancelledError(RuntimeError):
    """Raised when a caller cancels extraction or workbook writing."""


class CoverageStatus(str, Enum):
    COMPLETE = "complete"
    UNVERIFIED = "unverified"
    PARTIAL = "partial"
    DISABLED = "disabled"
    UNAVAILABLE = "unavailable"
    REFUSED = "refused"


class ActorKind(str, Enum):
    AGENT = "agent"
    GENERATOR = "generator"
    UNKNOWN = "unknown"


class ActionKind(str, Enum):
    COMMUNICATION = "communication"
    LIFECYCLE = "lifecycle"
    UNKNOWN = "unknown"


class DeliveryMode(str, Enum):
    BROADCAST = "broadcast"
    DIRECT = "direct"
    NONE = "none"
    UNKNOWN = "unknown"


class MatchMethod(str, Enum):
    NATIVE_ID = "native_id"
    UNIQUE_COMPOSITE = "unique_composite"
    OWNER_EVENT = "owner_event"
    AMBIGUOUS = "ambiguous"
    UNMATCHED = "unmatched"
    UNAVAILABLE = "unavailable"
    UNRESOLVED = "unresolved"


class IssueSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class SelectionMode(str, Enum):
    AUTO = "auto"
    MANUAL = "manual"
    SEALED_ONLY = "sealed_only"


class DiscoveryOutcome(str, Enum):
    NONE = "none"
    VERIFIED = "verified"
    NEEDS_REVIEW = "needs_review"
    AMBIGUOUS = "ambiguous"
    REFUSED = "refused"


@dataclass(frozen=True)
class TypedId:
    """Canonical typed scalar identity preserving int 1 vs str '1'."""

    id_type: str
    id_json: str
    raw_value: Any

    @property
    def pair(self) -> tuple[str, str]:
        return (self.id_type, self.id_json)


@dataclass(frozen=True)
class CompanionSpec:
    """Explicit or verified-auto selection of a generator behaviour trace and metadata."""

    csv_path: str | None = None
    manifest_path: str | None = None
    run_summary_path: str | None = None
    run_summary: Mapping[str, Any] | None = None
    expected_sha256: str | None = None
    expected_size: int | None = None
    expected_stat: tuple[int, int, int, int] | None = None
    manifest_stat: tuple[int, int, int, int] | None = None
    lineage: str | None = None
    selection_mode: str | None = None
    match_basis: str | None = None


@dataclass(frozen=True)
class DiscoveryCandidate:
    """One bounded candidate inspected during Auto discovery (never raw private paths in UI)."""

    basename: str
    path: str
    manifest_path: str | None = None
    attempt_id: str | None = None
    project_id: str | None = None
    verified: bool = False
    match_basis: str = "unverified_path_only"
    expected_sha256: str | None = None
    expected_size: int | None = None
    reason: str | None = None


@dataclass(frozen=True)
class DiscoveryResult:
    """Outcome of resolving Auto, Manual or Sealed-only companion selection."""

    mode: SelectionMode
    outcome: DiscoveryOutcome
    selected_spec: CompanionSpec | None
    selected_basename: str | None
    match_basis: str
    reason: str
    candidates: tuple[DiscoveryCandidate, ...] = ()
    can_export: bool = True
    error: str | None = None


@dataclass(frozen=True)
class CompanionDiagnostics:
    """Validated subset of run_summary.generator_behaviour diagnostics."""

    schema: str | None
    status: str
    coverage: str
    rows: int | None
    bytes: int | None
    dropped_activations: int
    problems: tuple[str, ...] = ()
    source: str = "run_summary"


@dataclass(frozen=True)
class Coverage:
    """One row of the Coverage table."""

    component: str
    status: CoverageStatus
    row_count: int | None = None
    source_hash: str | None = None
    source_version: str | None = None
    bounds_json: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class Issue:
    """One bounded diagnostic row in the Issues table."""

    issue_key: str
    severity: IssueSeverity
    code: str
    component: str
    source_ref: str | None = None
    affected_count: int | None = 1
    detail: str | None = None


@dataclass(frozen=True)
class PreviewTable:
    """Pre-export table availability summary for UI and callers."""

    name: str
    status: CoverageStatus
    note: str


@dataclass(frozen=True)
class ExportPreview:
    """Pre-save inspection of inputs, buildable tables and limitations."""

    simulation_run_id: str
    schema_version: str
    scope: dict[str, Any]
    inputs_found: tuple[str, ...]
    tables: tuple[PreviewTable, ...]
    limitations: tuple[str, ...]
    companion_status: CoverageStatus
    companion_error: str | None = None
    can_export: bool = True
    selection_mode: str = "manual"
    discovery_outcome: str | None = None
    selected_basename: str | None = None
    match_basis: str | None = None
    discovery_reason: str | None = None
    candidates: tuple[DiscoveryCandidate, ...] = ()
    resolved_companion: CompanionSpec | None = None
    preview_token: str | None = None


@dataclass(frozen=True)
class SourceBundle:
    """Immutable read-only handle over import, measurement and optional companion sources."""

    simulation_run_id: str
    source_revision: str
    scope: dict[str, Any]
    source_kind: str  # "indexed_import" | "in_memory"
    import_hash: str | None
    import_version: str | None
    measurement_hash: str | None
    measurement_version: str | None
    present_context_tables: frozenset[str]
    has_memory_view: bool
    has_evidence_tables: bool
    companion_status: CoverageStatus
    companion_csv_path: Any  # Path | None
    companion_hash: str | None
    companion_size: int | None
    companion_lineage: str | None
    companion_diagnostics: CompanionDiagnostics | None
    companion_reason: str | None
    # Streaming callbacks backed by the open readers in sources.py.
    iter_agents: Any
    iter_decisions: Any
    iter_tasks: Any
    iter_memory_view: Any
    iter_context_table: Any
    iter_evidence_catalog: Any
    iter_chain_steps: Any
    verify_stable: Any
    scoped_agent_pairs: frozenset[tuple[str, str]] | None = None
    companion_selection_mode: str | None = None
    companion_match_basis: str | None = None


def canonical_json(value: Any) -> str:
    """Serialize finite JSON deterministically, matching Reflection's canonical convention."""
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise InteractionExportError(f"Non-canonical or non-finite JSON value: {exc}") from exc


def canonical_sha256(value: Any) -> str:
    """Return the hex SHA-256 digest of a canonical JSON payload."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def make_key(prefix: str, simulation_run_id: str, *parts: Any) -> str:
    """Build a deterministic run-namespaced stable key from canonical typed tuples."""
    digest = canonical_sha256([SCHEMA_VERSION, prefix, simulation_run_id, *parts])
    return f"{prefix}_{digest[:32]}"


def encode_typed_id(value: Any) -> TypedId:
    """Encode a scalar actor/tool identity preserving Python type distinctions."""
    if value is None or isinstance(value, (bool, dict, list, tuple)):
        raise InteractionExportError(f"Unsupported identity value of type {type(value).__name__}.")
    if isinstance(value, float) and not math.isfinite(value):
        raise InteractionExportError("Non-finite float identity is not permitted.")
    if isinstance(value, str):
        id_type = "str"
    elif isinstance(value, int):
        id_type = "int"
    elif isinstance(value, float):
        id_type = "float"
    else:
        raise InteractionExportError(f"Unsupported identity type {type(value).__name__}.")
    return TypedId(id_type=id_type, id_json=canonical_json(value), raw_value=value)


def decode_typed_csv_id(raw_value: str, raw_type: str | None) -> TypedId:
    """Reconstruct a typed scalar identity from CSV text plus generator_id_type."""
    declared = (raw_type or "str").strip()
    if declared == "str":
        return TypedId("str", canonical_json(raw_value), raw_value)
    if declared == "int":
        try:
            parsed = int(raw_value)
        except ValueError as exc:
            raise InteractionExportError(f"Invalid int identity {raw_value!r} in trace.") from exc
        return TypedId("int", canonical_json(parsed), parsed)
    if declared == "float":
        try:
            parsed_f = float(raw_value)
        except ValueError as exc:
            raise InteractionExportError(f"Invalid float identity {raw_value!r} in trace.") from exc
        if not math.isfinite(parsed_f):
            raise InteractionExportError("Non-finite float identity in trace.")
        return TypedId("float", canonical_json(parsed_f), parsed_f)
    # Preserve unknown declared types without silently coercing them to str.
    return TypedId(declared, canonical_json(raw_value), raw_value)


def json_pointer_escape(token: str) -> str:
    """Escape a single RFC 6901 JSON Pointer reference token."""
    return str(token).replace("~", "~0").replace("/", "~1")


def json_value_type(value: Any) -> str:
    """Return the JSON type name for a decoded Python value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InteractionExportError("Non-finite float in structured JSON value.")
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def normalize_content_list(content: Any) -> list[Any]:
    """Normalize docking/tool payload content to the producer's canonical list form."""
    if content is None:
        return []
    if isinstance(content, list):
        return content
    return [content]


def payload_digest(content: Any) -> str:
    """Compute a stable content digest without copying large payloads into every table."""
    return "sha256:" + canonical_sha256(normalize_content_list(content))[:32]


def sanitize_detail(text: str | None, *, max_len: int = MAX_ISSUE_DETAIL_LEN) -> str | None:
    """Bound diagnostic text and redact machine-specific paths or secret-like tokens."""
    if text is None:
        return None
    cleaned = str(text).replace("\r", " ").replace("\n", " ").strip()
    cleaned = _SECRET_RE.sub("[redacted]", cleaned)
    cleaned = _ABS_PATH_RE.sub("<path>", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def sanitize_source_ref(ref: str | None) -> str | None:
    return sanitize_detail(ref, max_len=MAX_SOURCE_REF_LEN)


# ---------------------------------------------------------------------------
# Workbook sheet order, grains, joins and column definitions for Guide sheets
# ---------------------------------------------------------------------------

CORE_SHEETS: tuple[str, ...] = (
    "Coverage",
    "Actors",
    "Activations",
    "Stages",
    "Tracker",
    "Tools",
    "Dispatch",
    "Docking",
    "Inputs",
    "Citations",
    "Relationships",
    "Context counts",
    "Issues",
)

SHEET_GRAINS: dict[str, str] = {
    "Coverage": "One row per source or output component recording availability status, row count, provenance hash and bounds.",
    "Actors": "One row per typed endpoint in the simulation run, including explicitly unresolved endpoints.",
    "Activations": "One row per recorded generator activation, including no-action, zero-tool and aborted activations.",
    "Stages": "One row per observed generator model stage record, preserving attempt and ledger request identifiers.",
    "Tracker": "One row per recorded tracker state field per activation snapshot, with JSON Pointer path and raw JSON type.",
    "Tools": "One row per observed logical tool across agents and generators, including lifecycle tools with zero recipients.",
    "Dispatch": "One row per recorded recipient dispatch result or pre-docking rejection from a tool source.",
    "Docking": "One row per producer docking protocol result, including unresolved origins and agent-to-generator landings.",
    "Inputs": "One row per inbound memory view entry in one receiving decision context and local alias, independent of task count.",
    "Citations": "One row per explicit evidence-chain citation of an inbound memory alias in one task and chain position.",
    "Relationships": "One row per directed sender-receiver pair by decision point and tick over recorded docking results, with unavailable metrics masked.",
    "Context counts": "One row per receiving decision context with distinct inbound event counts separated into peer, generator-directed, generator-broadcast and unknown.",
    "Issues": "One row per bounded diagnostic with severity, code, component, source reference and affected count.",
}

SHEET_JOINS: dict[str, tuple[str, ...]] = {
    "Coverage": ("simulation_run_id", "component"),
    "Actors": ("simulation_run_id", "actor_key"),
    "Activations": ("simulation_run_id", "activation_key", "generator_key"),
    "Stages": ("simulation_run_id", "stage_key", "activation_key"),
    "Tracker": ("simulation_run_id", "activation_key", "snapshot_key", "field_path"),
    "Tools": ("simulation_run_id", "tool_key", "actor_key"),
    "Dispatch": ("simulation_run_id", "dispatch_key", "tool_key"),
    "Docking": ("simulation_run_id", "docking_id", "dispatch_key"),
    "Inputs": ("simulation_run_id", "input_key", "docking_id", "context_id"),
    "Citations": ("simulation_run_id", "context_id", "task_id", "chain_position", "input_key"),
    "Relationships": ("simulation_run_id", "sender_key", "receiver_key", "dp", "tick"),
    "Context counts": ("simulation_run_id", "context_id", "receiver_key"),
    "Issues": ("simulation_run_id", "issue_key"),
}

COLUMN_DEFINITIONS: dict[str, str] = {
    "simulation_run_id": "Simulation run owning this export; shared across all worksheets. Never join across runs on local IDs alone.",
    "schema_version": "Interaction export contract version (interaction_export.v1).",
    "component": "Source stream or exported table name described by this coverage record.",
    "status": "Availability status: complete, unverified, partial, disabled, unavailable or refused.",
    "row_count": "Observed row count when the component is available; blank when unavailable, disabled or refused (never zero-filled).",
    "source_hash": "SHA-256 content hash of the immutable source artifact, when available.",
    "source_version": "Declared schema or format version of the source artifact.",
    "bounds_json": "JSON object describing coverage boundaries, scope limits or dropped counts.",
    "reason": "Native status reason, decision rationale or coverage explanation.",
    "actor_key": "Run-namespaced canonical key identifying one typed actor.",
    "kind": "Authoritative actor classification: agent, generator or unknown.",
    "id_type": "Original Python/JSON scalar type of the actor identifier (e.g. str, int, anonymous).",
    "id_json": "Canonical JSON encoding of the original actor identifier, keeping 1 distinct from \"1\".",
    "role": "Authoritative role or agent_type when supplied by the source.",
    "layer_json": "Canonical JSON layer metadata when supplied by the source.",
    "identity_source": "Provenance of the actor classification (agent_inventory, generator_trace, producer_metadata or observed_unclassified).",
    "activation_key": "Run-namespaced canonical key for one generator activation.",
    "generator_key": "Actor key of the executing generator.",
    "local_id": "Generator-local activation counter preserved as text.",
    "lineage": "Attempt or stable source binding lineage for this activation.",
    "dp": "Simulation decision point coordinate of this record.",
    "tick": "Simulation tick coordinate of this record.",
    "step_id": "Recorded execution step identifier.",
    "execution_scope": "Recorded execution scope (e.g. flat, structure, conditional, structure_conditional).",
    "flow_id": "Conditional flow identifier when recorded.",
    "stage_index": "Conditional stage index when recorded.",
    "structure_id": "Executing structure lane identifier when recorded.",
    "visit_key": "Structure visit key when recorded.",
    "parent_key": "Actor key of the recorded parent element, if any. Not a causal reply proof.",
    "decision_status": "Decoded generator decision status (e.g. action_required, no_action); blank if absent or unparseable.",
    "objective": "Decoded generator decision objective text.",
    "final_status": "Final activation status from final_docking metadata (e.g. completed, aborted).",
    "built_count": "Number of tools successfully built in this activation.",
    "dispatched_count": "Number of recorded successful recipient dispatches in this activation.",
    "tracker_ref": "Canonical reference digest for the raw tracker_values payload.",
    "stage_key": "Run-namespaced canonical key for one observed generator model stage row.",
    "phase": "Recorded generator stage phase (decision, tool_planning, tool_builder, section_status or unknown).",
    "plan_index": "One-based planned tool index when present.",
    "tool_task_id": "Recorded tool task identifier (e.g. GT1).",
    "invocation_id": "Continuation ledger invocation identifier when present.",
    "request_id": "Continuation ledger request identifier when present.",
    "accepted_attempt": "Accepted retry attempt number; blank for exhausted/failed stages.",
    "content_episode": "Content-recovery episode index when recorded.",
    "llm_role": "Model role label recorded for this stage.",
    "parse_status": "Validation status of the stage record (ok, repaired, failed, malformed, unknown_phase).",
    "source_ref": "Compact non-path source reference locating the originating record.",
    "snapshot_key": "Tracker channel or snapshot identifier (e.g. snapshot, trend).",
    "field_path": "RFC 6901 escaped JSON Pointer path of the tracker field.",
    "value_type": "JSON type of the recorded value (integer, number, string, boolean, array, object, null).",
    "value_json": "Canonical JSON representation of the recorded tracker value.",
    "encoding": "Source representation of the tracker field (fields, summary JSON, trend).",
    "updated": "Whether the tracker channel reported an update (1/0); blank if absent.",
    "tool_key": "Run-namespaced canonical key for one logical tool.",
    "actor_key": "Actor key of the tool author.",
    "context_id": "Agent decision_context_id for agent-authored tools; blank for generator tools.",
    "active_step": "Producer-recorded active_step for agent tools.",
    "local_tool_id": "Producer-local tool identifier within the context or activation.",
    "source_task_id": "Explicit originating task ID when supplied directly on the tool record.",
    "action_kind": "Logical action kind: communication, lifecycle or unknown.",
    "mode": "Requested delivery mode: broadcast, direct, none (lifecycle) or unknown.",
    "requested_target_json": "Canonical JSON of the requested recipient target (e.g. \"ALL\" or a typed ID).",
    "payload_ref": "Canonical content digest referencing the normalized tool payload.",
    "execution_status": "Recorded execution or build status for this tool.",
    "dispatch_key": "Run-namespaced canonical key for one recipient dispatch result or rejection.",
    "sender_key": "Actor key of the sending actor.",
    "receiver_key": "Actor key of the target/receiving actor; blank if broadcast had no recipients.",
    "producer_result_id": "Native producer result identifier (e.g. tool_call_id) when present.",
    "result_ordinal": "One-based result ordinal within the capture or tool dispatch list.",
    "allowed": "Whether routing/dispatch allowed the recipient result (1 = allowed, 0 = rejected).",
    "attempt_ref": "Optional attempt reference when supplied by the source.",
    "docking_id": "Producer docking protocol identifier.",
    "capture_sequence": "Producer docking capture batch sequence number.",
    "source_context_id": "Sender decision_context_id recorded on the docking row, if any.",
    "delivery_status": "Recorded docking outcome: landed or rejected.",
    "sender_memory_event_id": "Sender-side memory event ID recorded on the docking row, if any.",
    "receiver_memory_event_id": "Receiver-side memory event ID recorded on the docking row; blank for generator receivers.",
    "match_method": "Reconciliation provenance: native_id, unique_composite, owner_event, ambiguous, unmatched, unavailable or unresolved.",
    "narrative": "Producer narrative tag attached to the docking payload.",
    "input_key": "Run-namespaced canonical key for one decision-context memory view entry.",
    "input_dp": "Decision point of the receiving agent's decision input (distinct from send dp).",
    "input_tick": "Tick of the receiving agent's decision input (distinct from send tick).",
    "memory_event_id": "Receiver-scoped memory event identifier (never converted numerically to an alias).",
    "alias": "Local memory alias inside the receiving decision context (e.g. M10).",
    "expansion_ordinal": "Recorded memory expansion ordinal when present.",
    "task_id": "Task identifier within the receiving decision context.",
    "chain_position": "One-based position of this citation in the task's evidence chain.",
    "evidence_ref_id": "Validated Reflection evidence_catalog_table reference ID when available.",
    "reasoning_stage": "Validated Reflection chain_step_table reasoning stage when available.",
    "choice_key": "Recorded task answer key.",
    "docking_results": "Total recorded docking result rows for this directed sender-receiver-DP-tick tuple.",
    "landed": "Count of docking results with delivery_status = landed.",
    "rejected": "Count of docking results with delivery_status = rejected.",
    "linked_tools": "Distinct linked logical tools; blank when tool provenance is unavailable for the sender.",
    "observed_in_inputs": "Distinct deliveries observed in at least one receiving agent input; blank for non-agent receivers or unavailable input coverage.",
    "observed_cited": "Distinct deliveries cited at least once in a task chain; blank for non-agent receivers or unavailable citation coverage.",
    "input_coverage": "Coverage status governing observed_in_inputs for this row.",
    "citation_coverage": "Coverage status governing observed_cited for this row.",
    "peer_count": "Distinct inbound landed message events from known peer agents at or before this decision.",
    "generator_directed_count": "Distinct inbound landed events from generators sent in direct mode at or before this decision.",
    "generator_broadcast_count": "Distinct inbound landed events from generators sent in broadcast mode at or before this decision.",
    "unknown_count": "Distinct inbound landed events whose sender classification or generator delivery mode could not be established.",
    "total_distinct_events": "Total distinct inbound landed message events at or before this decision; blank when memory_view is unavailable.",
    "coverage_status": "Coverage status for this context's inbound event classification.",
    "issue_key": "Run-namespaced canonical key for this diagnostic issue.",
    "severity": "Diagnostic severity: info, warning or error.",
    "code": "Stable machine-readable diagnostic code.",
    "affected_count": "Number of source records or items affected by this diagnostic.",
    "detail": "Bounded, path-redacted human-readable diagnostic explanation.",
}
