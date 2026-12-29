"""Atomic session-state replacement for project-owned unified networks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, MutableMapping


LOADED_PROJECT_NETWORK_STATE_KEY = "loaded_project_network_source"

_DYNAMIC_STATE_PREFIXES = (
    "interface_plotly_topology",
    "topology_plotly_editor_",
    "abm_spawn_",
    "element_settings_card_",
    "element_settings_view_",
    "element_settings_cluster_profile_",
    "element_settings_feedback_",
)
_REPLACEMENT_KEYS = {
    "active_layer_idx",
    "active_run_id",
    "canvas_layout",
    "cluster_hub_positions_by_layer",
    "collapsed_by_layer",
    "contract_editor_active_element_id",
    "cross_layer_mount_guard",
    "element_import_context",
    "element_settings_selected_element_id",
    "element_settings_selected_layer_idx",
    "flow_state",
    "generator_descriptors",
    "is_network_locked",
    "last_saved_artifact_path",
    "layer_",
    "layer_mount_guard",
    LOADED_PROJECT_NETWORK_STATE_KEY,
    "pending_layer_select",
    "preview_element_hierarchy_expanded",
    "restored_artifact_source_run_id",
    "signaling_payload_batch",
    "simulation_last_run_at",
    "simulation_last_run_error",
    "simulation_last_run_report",
    "simulation_last_run_status",
    "simulation_last_step_0_plan",
    "spawn_anchor_by_layer",
    "spawn_count_by_layer",
    "agent_descriptors",
}


@dataclass(frozen=True, slots=True)
class ProjectNetworkImportResult:
    """Summary of a committed unified-network session replacement."""

    isolated_count: int
    cross_count: int
    total_nodes: int
    total_edges: int


def replace_project_network_session(
    session_state: MutableMapping[str, Any],
    *,
    payload: dict[str, Any],
    source_metadata: dict[str, Any],
    resolver: Callable[[dict[str, Any], list[Any]], dict[str, Any]],
    mount_first_layer: Callable[[Any], None],
    manual_layout_factory: Callable[[], Any],
    new_run_id: Callable[[], str],
    finalize: Callable[[], None] | None = None,
) -> ProjectNetworkImportResult:
    """Resolve a unified network in isolation and commit it as one transaction."""

    dynamic_keys = {
        str(key)
        for key in list(session_state.keys())
        if any(str(key).startswith(prefix) for prefix in _DYNAMIC_STATE_PREFIXES)
    }
    managed_keys = set(_REPLACEMENT_KEYS) | dynamic_keys
    snapshot = {
        key: (True, session_state[key])
        for key in managed_keys
        if key in session_state
    }
    # Finalization may update derived topology/draft receipts beyond the native
    # replacement keys. Keep references to the full prior state, but restore
    # only changed keys on failure so mounted, unchanged widget keys are untouched.
    previous = dict(session_state) if finalize is not None else None

    try:
        # The existing resolver writes descriptors and import context as side
        # effects.  Give it detached stores so the current topology remains
        # untouched until every isolated and cross-layer object is valid.
        session_state["agent_descriptors"] = {}
        session_state["generator_descriptors"] = {}
        session_state["element_import_context"] = {}
        result = resolver(payload, [])
        running_layers = result.get("running_layers")
        if not isinstance(running_layers, list) or not running_layers:
            raise ValueError(
                "Unified project network did not produce any importable layers"
            )

        for key in list(session_state.keys()):
            if any(str(key).startswith(prefix) for prefix in _DYNAMIC_STATE_PREFIXES):
                session_state.pop(key, None)

        session_state["layer_"] = running_layers
        session_state["active_layer_idx"] = 0
        session_state["pending_layer_select"] = 0
        session_state["element_settings_selected_layer_idx"] = None
        session_state["element_settings_selected_element_id"] = None
        session_state["contract_editor_active_element_id"] = None
        # The imported network starts with every layer heading closed;
        # _REPLACEMENT_KEYS restores the previous branches on failure.
        session_state.pop("preview_element_hierarchy_expanded", None)
        session_state["cross_layer_mount_guard"] = None
        session_state["layer_mount_guard"] = None
        session_state["canvas_layout"] = manual_layout_factory()
        session_state["collapsed_by_layer"] = {}
        session_state["cluster_hub_positions_by_layer"] = {}
        session_state["spawn_anchor_by_layer"] = {}
        session_state["spawn_count_by_layer"] = {}
        session_state["signaling_payload_batch"] = []
        session_state["is_network_locked"] = False
        session_state["active_run_id"] = new_run_id()
        session_state["simulation_last_step_0_plan"] = None
        session_state["simulation_last_run_report"] = None
        session_state["simulation_last_run_error"] = None
        session_state["simulation_last_run_status"] = None
        session_state["simulation_last_run_at"] = None
        session_state["restored_artifact_source_run_id"] = None
        session_state["last_saved_artifact_path"] = None
        session_state[LOADED_PROJECT_NETWORK_STATE_KEY] = dict(source_metadata)
        mount_first_layer(running_layers[0])
        if finalize is not None:
            finalize()
        receipt = ProjectNetworkImportResult(
            isolated_count=int(result.get("isolated_count", 0) or 0),
            cross_count=int(result.get("cross_count", 0) or 0),
            total_nodes=int(result.get("total_nodes", 0) or 0),
            total_edges=int(result.get("total_edges", 0) or 0),
        )
    except Exception:
        if previous is not None:
            for key in list(session_state):
                if key not in previous:
                    session_state.pop(key, None)
            for key, value in previous.items():
                current = session_state.get(key)
                unchanged = key in session_state and (
                    current is value or (
                        type(value) in (str, int, float, bool, type(None))
                        and type(current) is type(value) and current == value
                    )
                )
                if not unchanged:
                    session_state[key] = value
            raise
        rollback_keys = set(_REPLACEMENT_KEYS) | dynamic_keys | {
            str(key)
            for key in list(session_state.keys())
            if any(str(key).startswith(prefix) for prefix in _DYNAMIC_STATE_PREFIXES)
        }
        for key in rollback_keys:
            if key not in snapshot:
                session_state.pop(key, None)
        for key, (_, value) in snapshot.items():
            session_state[key] = value
        raise

    return receipt


__all__ = [
    "LOADED_PROJECT_NETWORK_STATE_KEY",
    "ProjectNetworkImportResult",
    "replace_project_network_session",
]
