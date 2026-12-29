from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import UUID

from jsonschema import Draft202012Validator, FormatChecker

from .models import (
    ARTIFACT_CHECKPOINT_SCHEMA_VERSION,
    ARTIFACT_KIND,
    ARTIFACT_SCHEMA_VERSION,
    ARTIFACT_STATUSES,
    AUTHORING_ENVELOPE_SCHEMA,
    DISPLAY_METADATA_VERSION,
    SUPPORTED_ARTIFACT_SCHEMA_VERSIONS,
)


_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CREDENTIAL_KEY_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "password",
    "secret",
)


class ArtifactError(RuntimeError):
    """Base error for the standalone artifact API."""


class ArtifactValidationError(ArtifactError):
    """Raised when an artifact or snapshot violates the v1 contract."""


class ArtifactNameValidationError(ArtifactValidationError):
    """Raised when a project or artifact display name is invalid."""


class ArtifactUnsupportedVersionError(ArtifactValidationError):
    """Raised for every prototype or unsupported (non-v1/v2) artifact."""


class ArtifactIntegrityError(ArtifactValidationError):
    """Raised when the stored content checksum does not match its payload."""


class ArtifactCorruptError(ArtifactValidationError):
    """Raised when an artifact cannot be decoded as a JSON object."""


class ArtifactPathError(ArtifactError):
    """Raised when a run or artifact path escapes the configured repository."""


class ArtifactNotFoundError(ArtifactError):
    """Raised when an artifact identity is not present in the catalog."""


class ArtifactProjectNotFoundError(ArtifactError):
    """Raised when a project identity is not present in the catalog."""


class ArtifactConflictError(ArtifactError):
    """Raised when a project or artifact name is already in use."""


class ArtifactCleanupError(ArtifactError):
    """Deletion committed; identifiable staged files still need cleanup."""

    committed = True

    def __init__(self, cleanup_paths: tuple[Path, ...]) -> None:
        self.cleanup_paths = cleanup_paths
        super().__init__(
            "Deletion committed, but staged artifact cleanup failed: "
            + ", ".join(str(path) for path in cleanup_paths)
        )


DISPLAY_METADATA_FORMAT_CHECKER = FormatChecker()


@DISPLAY_METADATA_FORMAT_CHECKER.checks("date-time")
def _supported_rfc3339_timestamp(value: Any) -> bool:
    # jsonschema's date-time checker depends on an optional package absent in
    # some supported environments. Register our supported syntax explicitly.
    if not isinstance(value, str):
        return True  # The schema's type check owns non-string values.
    if not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:[0-9]{2}"
        r"(?:\.[0-9]+)?(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
        value,
    ):
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00").replace("z", "+00:00"))
    except ValueError:
        return False
    return True


DISPLAY_METADATA_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "version", "schema_version", "created_at", "source_run_id", "status", "checksum"
    ],
    "properties": {
        "version": {"type": "integer", "const": DISPLAY_METADATA_VERSION},
        "schema_version": {"type": "integer", "enum": [1, 2]},
        "created_at": {"type": "string", "format": "date-time"},
        "source_run_id": {"type": "string", "pattern": _SAFE_RUN_ID.pattern},
        "status": {"type": "string", "enum": sorted(ARTIFACT_STATUSES)},
        "checksum": {"type": "string", "pattern": _SHA256.pattern},
        "origin_page": {"type": "string", "minLength": 1},
        "includes_drafts": {"type": "boolean"},
    },
    "allOf": [{
        "if": {"properties": {"schema_version": {"const": 2}}},
        "then": {"required": ["origin_page", "includes_drafts"]},
        "else": {"not": {"anyOf": [
            {"required": ["origin_page"]}, {"required": ["includes_drafts"]}
        ]}},
    }],
}
_DISPLAY_METADATA_VALIDATOR = Draft202012Validator(
    DISPLAY_METADATA_SCHEMA, format_checker=DISPLAY_METADATA_FORMAT_CHECKER
)


def validate_display_metadata(value: Any) -> dict[str, Any]:
    """Strictly validate new display notes without inspecting any payload path.

    Catalogue base validation deliberately does not invoke this: malformed
    legacy notes remain registered and can be surfaced/repaired independently.
    """

    errors = sorted(
        _DISPLAY_METADATA_VALIDATOR.iter_errors(value),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "notes"
        raise ArtifactValidationError(
            f"Invalid artifact display metadata {location}: {error.message}"
        )
    if type(value["version"]) is not int or type(value["schema_version"]) is not int:
        raise ArtifactValidationError("Artifact display metadata versions must be integers.")
    if not _SAFE_RUN_ID.fullmatch(value["source_run_id"]):
        raise ArtifactValidationError("Artifact display metadata source_run_id is invalid.")
    if not _SHA256.fullmatch(value["checksum"]):
        raise ArtifactValidationError("Artifact display metadata checksum must be SHA-256.")
    try:
        created_at = datetime.fromisoformat(
            value["created_at"].replace("Z", "+00:00").replace("z", "+00:00")
        )
    except ValueError as exc:
        raise ArtifactValidationError(
            "Artifact display metadata created_at must be a supported UTC timestamp."
        ) from exc
    if created_at.utcoffset() != timezone.utc.utcoffset(None):
        raise ArtifactValidationError("Artifact display metadata created_at must be UTC.")
    if "origin_page" in value and not value["origin_page"].strip():
        raise ArtifactValidationError("Artifact display metadata origin_page must be non-empty.")
    return deepcopy(dict(value))


def display_metadata_from_validated_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Project already-validated Save/repair data, with no payload I/O/revalidation."""

    meta = payload["meta"]
    notes = {"version": DISPLAY_METADATA_VERSION, **{
        key: meta[key]
        for key in ("schema_version", "created_at", "source_run_id", "status", "checksum")
    }}
    if meta["schema_version"] == ARTIFACT_CHECKPOINT_SCHEMA_VERSION:
        notes.update({
            key: payload["checkpoint"][key]
            for key in ("origin_page", "includes_drafts")
        })
    return validate_display_metadata(notes)


_NULLABLE_OBJECT = {"type": ["object", "null"]}
_NULLABLE_INTEGER = {"type": ["integer", "null"]}
_NULLABLE_NUMBER = {"type": ["number", "null"]}
_NULLABLE_STRING = {"type": ["string", "null"]}

_LAYER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "layer_id",
        "nodes",
        "edges",
        "node_form",
        "cluster_membership",
        "cluster_form",
        "layer_kind",
        "layer_key",
        "layer_label",
        "edge_metadata",
        "layer_meta",
    ],
    "properties": {
        "layer_id": {"type": "integer", "minimum": 0},
        "nodes": {"type": "array", "items": {"type": "object"}},
        "edges": {"type": "array", "items": {"type": "object"}},
        "node_form": {"type": "object"},
        "cluster_membership": {
            "type": "object",
            "additionalProperties": {
                "type": "array",
                "items": {"type": "string"},
                "uniqueItems": True,
            },
        },
        "cluster_form": {"type": "object"},
        "layer_kind": {"type": "string", "minLength": 1},
        "layer_key": {"type": "string"},
        "layer_label": {"type": "string"},
        "edge_metadata": {"type": "object"},
        "layer_meta": {"type": "object"},
    },
}

_SPAWN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "locked",
        "seed",
        "layer_drafts",
        "saved_layer_configs",
        "initial_positions",
        "required_cell_capacity",
        "shape_cells_by_layer",
        "shape_agent_ids_by_layer",
        "selected_layer_id",
        "preview_scope",
    ],
    "properties": {
        "schema_version": {"type": "integer", "const": 2},
        "locked": {"type": "boolean"},
        "seed": {"type": "integer"},
        "layer_drafts": {"type": "object"},
        "saved_layer_configs": {"type": "object"},
        "initial_positions": {"type": "object"},
        "required_cell_capacity": _NULLABLE_INTEGER,
        "shape_cells_by_layer": {"type": "object"},
        "shape_agent_ids_by_layer": {"type": "object"},
        "selected_layer_id": _NULLABLE_INTEGER,
        "preview_scope": {"type": "string", "minLength": 1},
    },
}

_SPREAD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "spread_abm_crawl_colors_ordered",
        "spread_abm_crawl_colors_widget",
        "spread_abm_grid_cache",
        "spread_abm_seed_state",
        "spread_abm_selected_subgrid",
        "spread_abm_selected_state",
        "spread_abm_preview_decision_point",
        "spread_abm_seed_value",
        "spread_abm_gif_fps",
        "spread_abm_gif_dpi",
        "spread_abm_module_params",
        "spread_abm_transition_delays",
        "spread_abm_transition_probabilities",
        "spread_abm_transition_thresholds",
    ],
    "properties": {
        "spread_abm_crawl_colors_ordered": {"type": "array"},
        "spread_abm_crawl_colors_widget": {"type": "array"},
        "spread_abm_grid_cache": {"type": "array"},
        "spread_abm_seed_state": {"type": "object"},
        "spread_abm_selected_subgrid": {},
        "spread_abm_selected_state": {},
        "spread_abm_preview_decision_point": {},
        "spread_abm_seed_value": _NULLABLE_INTEGER,
        "spread_abm_gif_fps": _NULLABLE_NUMBER,
        "spread_abm_gif_dpi": _NULLABLE_INTEGER,
        "spread_abm_module_params": {"type": "object"},
        "spread_abm_transition_delays": {"type": "object"},
        "spread_abm_transition_probabilities": {"type": "object"},
        "spread_abm_transition_thresholds": {"type": "object"},
    },
}

_LLM_AGENT_ROLES = (
    "task_planner",
    "decomposition",
    "responder",
    "summary",
    "tool_planner",
    "tool_execution",
)

# v2 splits the Generator into one descriptor per internal pipeline stage.
_LLM_GENERATOR_ROLES = (
    "planner",
    "responder",
    "tool",
)

_LLM_DESCRIPTOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "provider",
        "model",
        "timeout",
        "request_kwargs",
        "concurrent_requests",
        "api_key_status",
    ],
    "properties": {
        "provider": {"enum": ["ollama", "openai", "openrouter"]},
        "model": {"type": "string", "minLength": 1},
        "timeout": {"type": "integer", "minimum": 10, "maximum": 600},
        "request_kwargs": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "temperature": {"type": "number"},
                "max_tokens": {"type": "integer", "minimum": 1},
                "top_p": {"type": "number"},
                "top_k": {"type": "integer", "minimum": 0},
                "min_p": {"type": "number", "minimum": 0, "maximum": 1},
                "repetition_penalty": {"type": "number", "exclusiveMinimum": 0},
                "presence_penalty": {"type": "number"},
                "frequency_penalty": {"type": "number"},
                "seed": {"type": "integer", "minimum": 1},
                "stop": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "string", "minLength": 1},
                },
                "reasoning_effort": {"type": "string", "minLength": 1},
                "reasoning_max_tokens": {"type": "integer", "minimum": 1},
                "final_answer_boundary": {"const": "hermes_final_answer.v1"},
            },
        },
        "concurrent_requests": {"const": 1},
        "api_key_status": {"const": "available"},
    },
}
_NULLABLE_LLM_DESCRIPTOR = {
    "anyOf": [_LLM_DESCRIPTOR_SCHEMA, {"type": "null"}]
}
_NULLABLE_LLM_GENERATOR_ROLE_MAP = {
    "anyOf": [
        # v1 stored one descriptor (or null); v2 stores one per stage role.
        _LLM_DESCRIPTOR_SCHEMA,
        {"type": "null"},
        {
            "type": "object",
            "additionalProperties": False,
            "required": list(_LLM_GENERATOR_ROLES),
            "properties": {
                role: _NULLABLE_LLM_DESCRIPTOR
                for role in _LLM_GENERATOR_ROLES
            },
        },
    ]
}

ARTIFACT_V1_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "meta",
        "topology",
        "abm",
        "lifecycle",
        "exposure",
        "llm_configuration",
        "simulation_loop",
        "ui_context",
    ],
    "properties": {
        "meta": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "kind",
                "schema_version",
                "artifact_id",
                "created_at",
                "status",
                "source_run_id",
                "checksum",
            ],
            "properties": {
                "kind": {"const": ARTIFACT_KIND},
                "schema_version": {
                    "type": "integer",
                    "const": ARTIFACT_SCHEMA_VERSION,
                },
                "artifact_id": {"type": "string", "minLength": 1},
                "created_at": {
                    "type": "string",
                    "pattern": (
                        "^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:"
                        "[0-9]{2}:[0-9]{2}(?:\\.[0-9]{1,6})?Z$"
                    ),
                },
                "status": {"enum": sorted(ARTIFACT_STATUSES)},
                "source_run_id": {"type": "string", "minLength": 1},
                "checksum": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{64}$",
                },
            },
        },
        "topology": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "layers",
                "agent_descriptors",
                "generator_descriptors",
                "element_import_context",
                "collapsed_by_layer",
                "cluster_hub_positions_by_layer",
                "network_locked",
            ],
            "properties": {
                "layers": {
                    "type": "array",
                    "minItems": 1,
                    "items": _LAYER_SCHEMA,
                },
                "agent_descriptors": {
                    "type": "object",
                    "additionalProperties": {"type": "object"},
                },
                "generator_descriptors": {
                    "type": "object",
                    "additionalProperties": {"type": "object"},
                },
                "element_import_context": {"type": "object"},
                "collapsed_by_layer": {"type": "object"},
                "cluster_hub_positions_by_layer": {"type": "object"},
                "network_locked": {"type": "boolean"},
            },
        },
        "abm": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "grid_size_selection",
                "simulation_type_selection",
                "grid_lock",
                "locked_grid_size",
                "locked_subgrid_size",
                "locked_simulation_type",
                "decision_points",
                "dp_colors",
                "dp_is_saved",
                "abm_design_locked",
                "abm_authoring_mode",
                "locked_abm_payload",
                "spawn_state",
                "spread_state",
            ],
            "properties": {
                "grid_size_selection": {
                    "type": "array",
                    "prefixItems": [
                        {"type": "integer", "minimum": 1},
                        {"type": "integer", "minimum": 1},
                    ],
                    "minItems": 2,
                    "maxItems": 2,
                },
                "simulation_type_selection": {
                    "enum": ["Bushfires", "Flooding", "Crime"]
                },
                "grid_lock": {"type": "boolean"},
                "locked_grid_size": _NULLABLE_INTEGER,
                "locked_subgrid_size": _NULLABLE_INTEGER,
                "locked_simulation_type": {
                    "enum": ["Bushfires", "Flooding", "Crime", None]
                },
                "decision_points": {
                    "type": "array",
                    "items": {"type": "object"},
                },
                "dp_colors": {"type": "object"},
                "dp_is_saved": {"type": "object"},
                "abm_design_locked": {"type": "boolean"},
                "abm_authoring_mode": {"type": "string", "minLength": 1},
                "locked_abm_payload": _NULLABLE_OBJECT,
                "spawn_state": _SPAWN_SCHEMA,
                "spread_state": _SPREAD_SCHEMA,
            },
        },
        "lifecycle": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "lifecycle_locked",
                "lifecycle_locked_payload",
                "lifecycle_rule_rows",
                "lifecycle_rule_source_signature",
            ],
            "properties": {
                "lifecycle_locked": {"type": "boolean"},
                "lifecycle_locked_payload": _NULLABLE_OBJECT,
                "lifecycle_rule_rows": {
                    "type": "array",
                    "items": {"type": "object"},
                },
                "lifecycle_rule_source_signature": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
        },
        "exposure": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "exposure_locked",
                "exposure_policy_selections",
                "exposure_locked_payload",
                "exposure_source_signature",
            ],
            "properties": {
                "exposure_locked": {"type": "boolean"},
                "exposure_policy_selections": {"type": "object"},
                "exposure_locked_payload": _NULLABLE_OBJECT,
                "exposure_source_signature": _NULLABLE_STRING,
            },
        },
        "llm_configuration": {
            "type": "object",
            "additionalProperties": False,
            "required": ["schema_version", "generator", "agent", "all_locked"],
            "properties": {
                "schema_version": {
                    "enum": [
                        "simulation_engine_llm_configuration.v1",
                        "simulation_engine_llm_configuration.v2",
                    ]
                },
                "pathway_embeddings": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["embedding_provider", "model_name", "truncate_dim", "effective_dimensions"],
                    "properties": {
                        "embedding_provider": {"const": "openrouter"},
                        "model_name": {"enum": ["qwen/qwen3-embedding-8b", "openai/text-embedding-3-large"]},
                        "truncate_dim": {"type": "integer", "minimum": 0, "maximum": 4096},
                        "effective_dimensions": {"type": "integer", "minimum": 1, "maximum": 4096},
                    },
                },
                "generator": _NULLABLE_LLM_GENERATOR_ROLE_MAP,
                "agent": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(_LLM_AGENT_ROLES),
                    "properties": {
                        role: _NULLABLE_LLM_DESCRIPTOR
                        for role in _LLM_AGENT_ROLES
                    },
                },
                "all_locked": {"type": "boolean"},
            },
        },
        "simulation_loop": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "sim_loop_locked",
                "sim_loop_ordered_tags",
                "locked_execution_plan",
                "conditional_execution_rows",
                "locked_conditional_execution",
                "locked_decision_point_hooks",
            ],
            "properties": {
                "sim_loop_locked": {"type": "boolean"},
                "sim_loop_ordered_tags": {"type": "array"},
                "locked_execution_plan": {
                    "type": ["array", "null"]
                },
                "conditional_execution_rows": {
                    "type": "array",
                    "items": {"type": "object"},
                },
                "locked_conditional_execution": {"type": "object"},
                "locked_decision_point_hooks": {"type": "object"},
                # Optional parallel-structure fields.
                # Flat designs omit them, so flat artifacts are unchanged; a
                # revision without these properties rejects structured
                # artifacts instead of silently running them flat.
                "structure_design": {"type": "object"},
                "locked_structures": {"type": "object"},
                "locked_structure_execution": {"type": ["object", "null"]},
            },
        },
        "ui_context": {
            "type": "object",
            "additionalProperties": False,
            "required": ["active_layer_idx"],
            "properties": {
                "active_layer_idx": _NULLABLE_INTEGER,
            },
        },
    },
}

_VALIDATOR = Draft202012Validator(ARTIFACT_V1_SCHEMA)

_UUID_PATTERN = (
    "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    "[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def _v2_schema() -> dict[str, Any]:
    """Version 2: every v1 section unchanged plus checkpoint + authoring.

    Draft contents are deliberately opaque JSON objects: the package checks
    only their storage structure, never whether they are applicable.
    """

    schema = deepcopy(ARTIFACT_V1_SCHEMA)
    schema["properties"]["meta"]["properties"]["schema_version"] = {
        "type": "integer",
        "const": ARTIFACT_CHECKPOINT_SCHEMA_VERSION,
    }
    schema["required"] = [*schema["required"], "checkpoint", "authoring"]
    schema["properties"]["checkpoint"] = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "sequence",
            "origin_page",
            "request_id",
            "capture_fingerprint",
            "includes_drafts",
        ],
        "properties": {
            "sequence": {"type": "integer", "minimum": 1},
            "origin_page": {"type": "string", "minLength": 1, "maxLength": 100},
            "request_id": {"type": "string", "pattern": _UUID_PATTERN},
            "capture_fingerprint": {
                "type": "string",
                "pattern": "^[0-9a-f]{64}$",
            },
            "includes_drafts": {"type": "boolean"},
        },
    }
    schema["properties"]["authoring"] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["schema", "drafts", "editing_context"],
        "properties": {
            "schema": {"const": AUTHORING_ENVELOPE_SCHEMA},
            "drafts": {
                "type": "object",
                "propertyNames": {"minLength": 1, "maxLength": 64},
                "additionalProperties": {"type": "object"},
            },
            "editing_context": {"type": "object"},
        },
    }
    return schema


ARTIFACT_V2_SCHEMA: dict[str, Any] = _v2_schema()
_VALIDATORS = {
    ARTIFACT_SCHEMA_VERSION: _VALIDATOR,
    ARTIFACT_CHECKPOINT_SCHEMA_VERSION: Draft202012Validator(ARTIFACT_V2_SCHEMA),
}


def canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError(
            f"Artifact content is not JSON-safe: {exc}"
        ) from exc


def payload_checksum(payload: Mapping[str, Any]) -> str:
    unsigned = dict(payload)
    meta = dict(unsigned.get("meta", {}) or {})
    meta.pop("checksum", None)
    unsigned["meta"] = meta
    return hashlib.sha256(canonical_json(unsigned).encode("utf-8")).hexdigest()


def validate_run_id(value: Any) -> str:
    run_id = str(value or "").strip()
    if not _SAFE_RUN_ID.fullmatch(run_id):
        raise ArtifactPathError(
            "Artifact source_run_id must use only letters, numbers, '.', '-', or '_'."
        )
    return run_id


def _prototype_version(payload: Any) -> Any:
    if not isinstance(payload, Mapping):
        return None
    meta = payload.get("meta")
    if not isinstance(meta, Mapping):
        return None
    return meta.get("schema_version")


def validate_artifact_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ArtifactCorruptError("Artifact payload must be a JSON object.")
    version = _prototype_version(payload)
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version not in SUPPORTED_ARTIFACT_SCHEMA_VERSIONS
    ):
        raise ArtifactUnsupportedVersionError(
            f"Unsupported artifact schema_version: {version!r}; expected 1 or 2."
        )
    validator = _VALIDATORS[version]
    errors = sorted(validator.iter_errors(payload), key=lambda error: list(error.path))
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "payload"
        raise ArtifactValidationError(f"Invalid artifact {location}: {error.message}")

    meta = payload["meta"]
    try:
        UUID(str(meta["artifact_id"]))
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError("Artifact meta.artifact_id must be a UUID.") from exc
    validate_run_id(meta["source_run_id"])
    try:
        created_at = datetime.fromisoformat(
            str(meta["created_at"]).replace("Z", "+00:00")
        )
    except ValueError as exc:
        raise ArtifactValidationError(
            "Artifact meta.created_at must be a UTC ISO-8601 timestamp."
        ) from exc
    if created_at.tzinfo is None or created_at.utcoffset() != timezone.utc.utcoffset(None):
        raise ArtifactValidationError(
            "Artifact meta.created_at must be a UTC ISO-8601 timestamp."
        )
    checksum = str(meta["checksum"])
    if not _SHA256.fullmatch(checksum):
        raise ArtifactValidationError("Artifact meta.checksum must be SHA-256.")
    expected = payload_checksum(payload)
    if checksum != expected:
        raise ArtifactIntegrityError("Artifact checksum does not match its content.")
    _reject_credential_fields(payload)
    _validate_semantics(payload)
    if version == ARTIFACT_CHECKPOINT_SCHEMA_VERSION:
        _validate_checkpoint_semantics(payload)
    canonical_json(payload)
    return payload


def _validate_checkpoint_semantics(payload: Mapping[str, Any]) -> None:
    checkpoint = payload["checkpoint"]
    try:
        UUID(str(checkpoint["request_id"]))
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError(
            "Artifact checkpoint.request_id must be a UUID."
        ) from exc
    drafts = payload["authoring"]["drafts"]
    has_drafts = any(bool(value) for value in drafts.values())
    if bool(checkpoint["includes_drafts"]) != has_drafts:
        raise ArtifactValidationError(
            "Artifact checkpoint.includes_drafts must match the stored drafts."
        )


def validate_authoring_envelope(value: Any) -> dict[str, Any]:
    """Validate a detached authoring envelope before it is written."""

    schema = ARTIFACT_V2_SCHEMA["properties"]["authoring"]
    errors = sorted(
        Draft202012Validator(schema).iter_errors(value),
        key=lambda error: list(error.path),
    )
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "authoring"
        raise ArtifactValidationError(f"Invalid authoring envelope {location}: {error.message}")
    _reject_credential_fields(value, location="authoring")
    canonical_json(value)
    return value


def _reject_credential_fields(value: Any, *, location: str = "payload") -> None:
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key)
            normalized = key.casefold().replace("-", "_")
            if normalized != "api_key_status" and any(
                part in normalized for part in _CREDENTIAL_KEY_PARTS
            ):
                raise ArtifactValidationError(
                    f"Artifact contains forbidden credential field at "
                    f"{location}.{key}."
                )
            _reject_credential_fields(item, location=f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_credential_fields(item, location=f"{location}[{index}]")


def _validate_semantics(payload: Mapping[str, Any]) -> None:
    meta = payload["meta"]
    topology = payload["topology"]
    abm = payload["abm"]
    lifecycle = payload["lifecycle"]
    exposure = payload["exposure"]
    llm = payload["llm_configuration"]
    simulation_loop = payload["simulation_loop"]

    if bool(abm["grid_lock"]):
        grid_size = abm["locked_grid_size"]
        subgrid_size = abm["locked_subgrid_size"]
        if (
            not isinstance(grid_size, int)
            or isinstance(grid_size, bool)
            or not isinstance(subgrid_size, int)
            or isinstance(subgrid_size, bool)
            or grid_size <= 0
            or subgrid_size <= 0
            or grid_size % subgrid_size
        ):
            raise ArtifactValidationError(
                "Locked artifact grid geometry is incomplete or invalid."
            )
        if abm["locked_simulation_type"] is None:
            raise ArtifactValidationError(
                "Locked artifact grid requires locked_simulation_type."
            )

    if bool(abm["abm_design_locked"]):
        if not bool(abm["spawn_state"]["locked"]):
            raise ArtifactValidationError(
                "Locked ABM requires a locked Spawn Design."
            )
        if not isinstance(abm["locked_abm_payload"], Mapping):
            raise ArtifactValidationError(
                "Locked ABM requires locked_abm_payload."
            )

    if "pathway_embeddings" in llm:
        embedding = llm["pathway_embeddings"]
        native_width = {"qwen/qwen3-embedding-8b": 4096, "openai/text-embedding-3-large": 3072}[embedding["model_name"]]
        requested = embedding["truncate_dim"]
        if requested > native_width or embedding["effective_dimensions"] != (requested or native_width):
            raise ArtifactValidationError("Pathway embedding dimensions do not match the selected model.")

    generator = llm["generator"]
    if llm["schema_version"] == "simulation_engine_llm_configuration.v2":
        if not isinstance(generator, Mapping) or set(generator) != set(_LLM_GENERATOR_ROLES):
            raise ArtifactValidationError("LLM v2 Generator roles are invalid.")
        generator_descriptors = list(generator.values())
    else:
        generator_descriptors = [generator]
    descriptors = [*generator_descriptors, *llm["agent"].values()]
    descriptors_complete = all(isinstance(item, Mapping) for item in descriptors)
    if bool(llm["all_locked"]) != descriptors_complete:
        raise ArtifactValidationError(
            "LLM all_locked must match the stored role descriptors."
        )

    # Execution authoring can finish before model configuration. Such a
    # checkpoint remains a draft; runnable artifacts still need every lock.
    if meta["status"] == "ready":
        ready_locks = {
            "topology": topology["network_locked"],
            "grid": abm["grid_lock"],
            "ABM": abm["abm_design_locked"],
            "lifecycle": lifecycle["lifecycle_locked"],
            "Exposure": exposure["exposure_locked"],
            "LLM": llm["all_locked"],
            "Simulation Loop": simulation_loop["sim_loop_locked"],
        }
        missing = [name for name, locked in ready_locks.items() if not bool(locked)]
        if missing:
            raise ArtifactValidationError(
                "Ready artifact has unlocked stages: " + ", ".join(missing)
            )
        if not isinstance(lifecycle["lifecycle_locked_payload"], Mapping):
            raise ArtifactValidationError(
                "Ready artifact requires lifecycle_locked_payload."
            )
        if not isinstance(exposure["exposure_locked_payload"], Mapping):
            raise ArtifactValidationError(
                "Ready artifact requires exposure_locked_payload."
            )
        if simulation_loop["locked_execution_plan"] is None:
            raise ArtifactValidationError(
                "Ready artifact requires locked_execution_plan."
            )


def validate_snapshot_sections(sections: Mapping[str, Any]) -> None:
    required = {
        "topology",
        "abm",
        "lifecycle",
        "exposure",
        "llm_configuration",
        "simulation_loop",
        "ui_context",
    }
    missing = sorted(required - set(sections))
    if missing:
        raise ArtifactValidationError(
            f"Artifact snapshot is missing sections: {', '.join(missing)}"
        )
    for name in sorted(required):
        if not isinstance(sections[name], Mapping):
            raise ArtifactValidationError(
                f"Artifact snapshot section {name!r} must be an object."
            )
    canonical_json(dict(sections))
