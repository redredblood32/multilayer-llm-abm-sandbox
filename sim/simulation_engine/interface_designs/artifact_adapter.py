"""Simulation Engine boundary for the standalone artifact persistence API.

This module may know about Simulation Engine session keys, but the standalone
``simulation_artifacts`` package deliberately does not import this module or
any other Simulation Engine code.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Mapping, MutableMapping

from simulation_artifacts import (
    ArtifactConflictError,
    ArtifactCorruptError,
    ArtifactError,
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    ArtifactNameValidationError,
    ArtifactPathError,
    ArtifactProjectNotFoundError,
    ArtifactRecord,
    ArtifactRepository,
    ArtifactSnapshot,
    ArtifactUnsupportedVersionError,
    ArtifactValidationError,
    LoadedArtifact,
)


_SECRET_KEY_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "password",
    "secret",
)

_MANAGED_EXACT_KEYS = {
    "preview_execution_order_occurrence",
    "_native_execution_pending",
    "abm_authoring_mode",
    "abm_design_locked",
    "abm_lock_error",
    "active_layer_idx",
    "active_run_id",
    "artifact_restore_notice",
    "agent_descriptors",
    "canvas_layout",
    "cluster_hub_positions_by_layer",
    "collapsed_by_layer",
    "contract_editor_active_element_id",
    "cross_layer_mount_guard",
    "decision_points",
    "dp_colors",
    "dp_is_saved",
    "element_import_context",
    "element_settings_selected_element_id",
    "element_settings_selected_layer_idx",
    "exposure_compilation",
    "exposure_lock_error",
    "exposure_locked",
    "exposure_locked_payload",
    "exposure_policy_selections",
    "exposure_selected_owner_type",
    "exposure_source_signature",
    "flow_state",
    "generator_descriptors",
    "grid_lock",
    "grid_subgrid_size",
    "is_network_locked",
    "last_loaded_artifact_id",
    "last_saved_artifact_path",
    "layer_",
    "layer_mount_guard",
    "lifecycle_lock_error",
    "lifecycle_locked",
    "lifecycle_locked_payload",
    "lifecycle_rule_rows",
    "lifecycle_rule_source_signature",
    "llm_locked",
    "loaded_project_network_source",
    "locked_abm_payload",
    "locked_grid_size",
    "locked_simulation_type",
    "locked_subgrid_size",
    "new_cluster_agent_count",
    "new_cluster_radius",
    "network_lock_error",
    "pending_layer_select",
    "provider_locked",
    "restored_artifact_source_run_id",
    "signaling_payload_batch",
    "sim_engine_llm_configuration",
    "simulation_last_run_at",
    "simulation_last_run_error",
    "simulation_last_run_report",
    "simulation_last_run_status",
    "simulation_last_step_0_plan",
    "simulation_type",
    "spawn_anchor_by_layer",
    "spawn_count_by_layer",
}

_MANAGED_PREFIXES = (
    "abm_spawn_",
    "agent_prompt_editor_",
    "apply_color_",
    "color_select_",
    "conditional_execution_",
    "contract_editor_",
    "element_settings_",
    "exposure_fields__",
    "interface_plotly_topology",
    "lifecycle_rule_editor__",
    "llm_",
    "locked_",
    "model_selectbox_",
    "ollama_",
    "param_",
    "provider_locked_",
    "provider_selectbox_",
    "reasoning_",
    "save_button_",
    "sim_loop_",
    "sim_structure_",
    "spread_abm_",
    "subgrid_",
    "timeout_",
    "topology_plotly_editor_",
)


def sanitize_artifact_value(value: Any) -> Any:
    """Return a detached JSON-shaped value with credential fields removed."""

    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            normalized = key.casefold().replace("-", "_")
            if normalized != "api_key_status" and any(
                part in normalized for part in _SECRET_KEY_PARTS
            ):
                continue
            sanitized[key] = sanitize_artifact_value(item)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [sanitize_artifact_value(item) for item in value]
    if isinstance(value, set):
        normalized = [sanitize_artifact_value(item) for item in value]
        return sorted(normalized, key=repr)
    return deepcopy(value)


def build_artifact_snapshot(
    *,
    source_run_id: str,
    ready: bool,
    topology: Mapping[str, Any],
    abm: Mapping[str, Any],
    lifecycle: Mapping[str, Any],
    exposure: Mapping[str, Any],
    llm_configuration: Mapping[str, Any],
    simulation_loop: Mapping[str, Any],
    ui_context: Mapping[str, Any],
) -> ArtifactSnapshot:
    """Build the transport model without leaking Streamlit into the API package."""

    return ArtifactSnapshot(
        source_run_id=str(source_run_id),
        status="ready" if ready else "draft",
        topology=sanitize_artifact_value(topology),
        abm=sanitize_artifact_value(abm),
        lifecycle=sanitize_artifact_value(lifecycle),
        exposure=sanitize_artifact_value(exposure),
        llm_configuration=sanitize_artifact_value(llm_configuration),
        simulation_loop=sanitize_artifact_value(simulation_loop),
        ui_context=sanitize_artifact_value(ui_context),
    )


def is_artifact_managed_session_key(key: Any) -> bool:
    text = str(key)
    return text in _MANAGED_EXACT_KEYS or any(
        text.startswith(prefix) for prefix in _MANAGED_PREFIXES
    )


def clear_project_workspace(session_state: MutableMapping[str, Any]) -> None:
    """Discard project-owned design and observation state before widgets render.

    Credentials and unrelated application state survive. The application bootstrap
    supplies fresh defaults after this reset; saved artifacts are never touched.
    """
    project_keys = {
        "artifact_catalog_selector", "artifact_restore_failure",
        "pending_simulation_artifact_load", "project_network_selector",
        "simulation_artifact_name_reset", "simulation_project_full_rerun_pending",
        "_simulation_artifact_summary_cache",
        "_simulation_project_panel_refresh_requested",
        "_configuration_upstream_rendered_signature",
        "_cluster_prompt_editor_draft",
        "authoring_checkpoint_retained_envelope",
    }
    project_prefixes = (
        "_simulation_workspace_",
        "preview_static_chart_",
        "simulation_headless_", "simulation_response_preview:",
        "simulation_artifact_name_", "_simulation_configuration_",
        "topology_sequence_", "topology_toolbox_", "element_identity_",
        "abm_", "lifecycle_", "exposure_", "add_dp_button_", "remove_button_",
        "cluster_prompt_", "cluster_abm_snapshot_access_",
        "_authoring_checkpoint_",
        # Execution workspace UI (selected occurrence, queued structure edit).
        "preview_execution_",
    )
    for key in list(session_state):
        text = str(key)
        if (
            is_artifact_managed_session_key(text)
            or text in project_keys
            or text.startswith(project_prefixes)
        ):
            session_state.pop(key, None)


def _capture_session_rollback(session_state: MutableMapping[str, Any]) -> Callable[[], None]:
    from streamlit.runtime.state import SessionStateProxy, get_session_state

    if isinstance(session_state, SessionStateProxy):
        # Streamlit stores widget bindings separately from user-assigned
        # values. Restoring buttons or uploaders through the public mapping
        # makes them unmountable. Preserve their original storage and IDs.
        safe = get_session_state()
        with safe._lock:
            native = safe._state
            stores = (native._old_state, native._new_session_state, native._new_widget_state.states)
            snapshots = [store.copy() for store in stores]
            bindings = deepcopy(native._key_id_mapper)

        def restore_widgets_and_values() -> None:
            with safe._lock:
                for store, snapshot in zip(stores, snapshots):
                    store.clear()
                    store.update(snapshot)
                native._key_id_mapper.clear()
                native._key_id_mapper.update(bindings)

        return restore_widgets_and_values

    previous = dict(session_state)

    def restore_mapping() -> None:
        session_state.clear()
        session_state.update(previous)

    return restore_mapping


def replace_session_state_transactionally(
    session_state: MutableMapping[str, Any],
    patch: Mapping[str, Any],
    *,
    finalize: Callable[[], None],
    before_patch: Callable[[], None] | None = None,
) -> None:
    """Apply a full design replacement and restore the previous state on failure.

    ``before_patch`` runs first inside the rollback scope (checkpoint restore
    clears the replaced workspace's drafts there).
    """

    rollback = _capture_session_rollback(session_state)
    try:
        if before_patch is not None:
            before_patch()
        for key in list(session_state.keys()):
            if is_artifact_managed_session_key(key) or str(key).startswith("preview_static_chart_"):
                session_state.pop(key, None)
        for key, value in patch.items():
            session_state[str(key)] = value
        finalize()
    except Exception:
        rollback()
        raise


__all__ = [
    "ArtifactConflictError",
    "ArtifactCorruptError",
    "ArtifactError",
    "ArtifactIntegrityError",
    "ArtifactNotFoundError",
    "ArtifactNameValidationError",
    "ArtifactPathError",
    "ArtifactProjectNotFoundError",
    "ArtifactRecord",
    "ArtifactRepository",
    "ArtifactSnapshot",
    "ArtifactUnsupportedVersionError",
    "ArtifactValidationError",
    "LoadedArtifact",
    "build_artifact_snapshot",
    "clear_project_workspace",
    "is_artifact_managed_session_key",
    "replace_session_state_transactionally",
    "sanitize_artifact_value",
]
