"""Streamlit authoring UI for static Agent exposure design."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
from typing import Any

import streamlit as st

from simulation_engine.interface_designs.configuration_fragment_routing import (
    configuration_action_triggered,
    configuration_event_kwargs,
    request_configuration_refresh,
)

from simulation_engine.interface_designs.lock_flow import (
    runtime_policy_unlock_is_blocked,
    require_runtime_authoring,
)
from simulation_engine.interface_designs.ui_feedback import (
    metrics_line,
    render_empty_state,
    render_issue,
    render_locked_summary,
    render_prerequisite,
)
from simulation_engine.runtime.exposure_backend import (
    AudienceRef,
    ExposureCompilation,
    ExposureValidationError,
    build_exposure_source_signature,
    common_profile_fields,
    compile_exposure_design,
    discover_exposure_audiences,
    exposure_source_signature_matches,
    normalize_exposure_policies,
)


_STATE_DEFAULTS: dict[str, Any] = {
    "exposure_locked": False,
    "exposure_policy_selections": {},
    "exposure_locked_payload": None,
    "exposure_compilation": None,
    "exposure_source_signature": None,
    "exposure_lock_error": None,
    "exposure_selected_owner_type": None,
}


def ensure_exposure_design_state() -> None:
    """Initialize Exposure Design session keys without replacing existing state."""

    for key, default in _STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = deepcopy(default)


def _source_inputs() -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    agents = st.session_state.get("agent_descriptors", {})
    generators = st.session_state.get("generator_descriptors", {})
    signaling = st.session_state.get("signaling_payload_batch", [])
    if not isinstance(agents, dict):
        agents = {}
    if not isinstance(generators, dict):
        generators = {}
    if not isinstance(signaling, list):
        signaling = []
    return agents, generators, signaling


def _agent_types(agent_descriptors: Mapping[Any, Any]) -> list[str]:
    values: set[str] = set()
    for descriptor in agent_descriptors.values():
        if not isinstance(descriptor, Mapping):
            continue
        value = str(descriptor.get("agent_type", "") or "").strip()
        if value:
            values.add(value)
    return sorted(values, key=lambda value: (value.casefold(), value))


def _current_source_signature() -> str:
    agents, generators, signaling = _source_inputs()
    return build_exposure_source_signature(
        agent_descriptors=agents,
        generator_descriptors=generators,
        signaling_payload_batch=signaling,
    )


def _exposure_source_blocker_guidance(error: Any) -> str:
    text = str(error or "").casefold()
    if "agent_type" in text or "agent type" in text:
        return (
            "Unlock ABM and Network Design, assign an Agent Type to every "
            "affected agent, then relock them."
        )
    if "profile" in text:
        return (
            "Unlock ABM and Network Design, correct the affected agent "
            "profiles, then relock them."
        )
    return (
        "Unlock ABM and Network Design, correct the affected source data, "
        "then relock them."
    )


def _exposure_lock_error_guidance(error: Any) -> str:
    text = str(error or "").casefold()
    if text.startswith("‘narrative’ is reserved"):
        return str(error)
    if "changed" in text or "signature" in text:
        return "Review the updated source data, then lock Exposure Design again."
    return "Review the exposure selections and source data, then try again."


def _locked_exposure_summary(payload: Any) -> str:
    policies = (
        list(payload.get("policies", []) or [])
        if isinstance(payload, dict)
        else []
    )
    audience_keys: set[str] = set()
    field_selections = 0
    for policy in policies:
        if not isinstance(policy, dict):
            continue
        viewer = policy.get("viewer", {})
        if isinstance(viewer, dict):
            try:
                audience_keys.add(
                    AudienceRef(
                        kind=str(viewer.get("kind") or "").strip().lower(),
                        ref=viewer.get("ref"),
                    ).key
                )
            except ExposureValidationError:
                pass
        field_selections += len(list(policy.get("fields", []) or []))
    return metrics_line(
        f"{len(policies)} policies",
        f"{len(audience_keys)} audiences",
        f"{field_selections} field selections",
    )


def reset_exposure_design_state(*, preserve_selections: bool = False) -> None:
    """Clear the Exposure lock and compiled runtime payload."""

    selections = (
        deepcopy(st.session_state.get("exposure_policy_selections", {}))
        if preserve_selections
        else {}
    )
    st.session_state.exposure_locked = False
    st.session_state.exposure_policy_selections = selections
    st.session_state.exposure_locked_payload = None
    st.session_state.exposure_compilation = None
    st.session_state.exposure_source_signature = None
    st.session_state.exposure_lock_error = None
    if not preserve_selections:
        st.session_state.exposure_selected_owner_type = None


def _compiled_state(compilation: ExposureCompilation) -> dict[str, Any]:
    return {
        "locked_payload": deepcopy(compilation.locked_payload),
        "exposure_entries": compilation.serialized_exposure_entries(),
        "signaling_payload_batch": deepcopy(
            compilation.signaling_payload_batch
        ),
    }


def _normalized_selections(raw: Any) -> dict[str, dict[str, list[str]]]:
    if not isinstance(raw, Mapping):
        return {}
    normalized: dict[str, dict[str, list[str]]] = {}
    for raw_owner, raw_audiences in raw.items():
        owner = str(raw_owner).strip()
        if not owner or not isinstance(raw_audiences, Mapping):
            continue
        audience_rows: dict[str, list[str]] = {}
        for raw_audience, raw_fields in raw_audiences.items():
            audience = str(raw_audience).strip()
            if not audience or not isinstance(raw_fields, (list, tuple)):
                continue
            fields = sorted(
                {
                    str(field).strip()
                    for field in raw_fields
                    if str(field).strip()
                },
                key=lambda value: (value.casefold(), value),
            )
            audience_rows[audience] = fields
        normalized[owner] = audience_rows
    return normalized


def _synchronize_selection_catalog() -> dict[str, dict[str, list[str]]]:
    agents, generators, signaling = _source_inputs()
    selections = _normalized_selections(
        st.session_state.get("exposure_policy_selections", {})
    )
    synchronized: dict[str, dict[str, list[str]]] = {}
    for owner_type in _agent_types(agents):
        available_fields = set(common_profile_fields(agents, owner_type))
        audiences = discover_exposure_audiences(
            agents,
            generators,
            signaling,
            owner_type,
        )
        existing = selections.get(owner_type, {})
        legacy_counts: dict[str, int] = {}
        for audience in audiences:
            legacy_counts[audience.legacy_key] = (
                legacy_counts.get(audience.legacy_key, 0) + 1
            )
        synchronized_rows: dict[str, list[str]] = {}
        for audience in audiences:
            raw_fields = existing.get(audience.key)
            if raw_fields is None and audience.legacy_key in existing:
                if legacy_counts[audience.legacy_key] > 1:
                    raise ExposureValidationError(
                        f"Legacy exposure selection {audience.legacy_key!r} is "
                        "ambiguous; reselect the typed Generator audience."
                    )
                raw_fields = existing[audience.legacy_key]
            synchronized_rows[audience.key] = [
                field
                for field in (raw_fields or [])
                if field in available_fields
            ]
        synchronized[owner_type] = synchronized_rows
    st.session_state.exposure_policy_selections = synchronized
    return synchronized


def _policies_from_selections() -> list[dict[str, Any]]:
    agents, generators, signaling = _source_inputs()
    selections = _synchronize_selection_catalog()
    policies: list[dict[str, Any]] = []
    for owner_type in _agent_types(agents):
        audiences = discover_exposure_audiences(
            agents,
            generators,
            signaling,
            owner_type,
        )
        for audience in audiences:
            policies.append(
                {
                    "owner_agent_type": owner_type,
                    "viewer": audience.to_dict(),
                    "fields": list(
                        selections.get(owner_type, {}).get(audience.key, [])
                    ),
                }
            )
    return policies


def lock_exposure_design() -> dict[str, Any]:
    """Validate and compile the current UI selection into static exposure state."""

    require_runtime_authoring(st.session_state, locking=True, own_lock="exposure_locked")
    ensure_exposure_design_state()
    agents, generators, signaling = _source_inputs()
    compilation = compile_exposure_design(
        agent_descriptors=agents,
        generator_descriptors=generators,
        signaling_payload_batch=signaling,
        policies=_policies_from_selections(),
    )
    signature = build_exposure_source_signature(
        agent_descriptors=agents,
        generator_descriptors=generators,
        signaling_payload_batch=signaling,
    )
    st.session_state.exposure_locked = True
    st.session_state.exposure_locked_payload = deepcopy(
        compilation.locked_payload
    )
    st.session_state.exposure_compilation = _compiled_state(compilation)
    st.session_state.exposure_source_signature = signature
    st.session_state.exposure_lock_error = None
    return deepcopy(compilation.locked_payload)


def _exposure_unlock_is_blocked() -> bool:
    return runtime_policy_unlock_is_blocked(st.session_state)


def unlock_exposure_design() -> None:
    """Unlock Exposure Design while preserving the user's field selections."""

    require_runtime_authoring(st.session_state)
    if not st.session_state.get("exposure_locked"):
        return
    reset_exposure_design_state(preserve_selections=True)


def export_exposure_design_state() -> dict[str, Any]:
    """Return the JSON-safe Exposure Design portion of a design artifact."""

    ensure_exposure_design_state()
    return {
        "exposure_locked": bool(
            st.session_state.get("exposure_locked", False)
        ),
        "exposure_policy_selections": deepcopy(
            _normalized_selections(
                st.session_state.get("exposure_policy_selections", {})
            )
        ),
        "exposure_locked_payload": deepcopy(
            st.session_state.get("exposure_locked_payload")
        ),
        "exposure_source_signature": st.session_state.get(
            "exposure_source_signature"
        ),
    }


def get_locked_exposure_compilation() -> dict[str, Any]:
    """Return the current compiled state or fail if its static inputs changed."""

    ensure_exposure_design_state()
    if not st.session_state.get("exposure_locked", False):
        raise ExposureValidationError("Exposure Design must be locked.")
    if _invalidate_stale_lock():
        raise ExposureValidationError(
            str(
                st.session_state.get("exposure_lock_error")
                or "Exposure Design inputs changed; relock Exposure Design."
            )
        )
    compilation = st.session_state.get("exposure_compilation")
    if not isinstance(compilation, Mapping):
        raise ExposureValidationError(
            "Locked Exposure Design is missing its compiled payload."
        )
    required = {
        "locked_payload",
        "exposure_entries",
        "signaling_payload_batch",
    }
    if not required.issubset(compilation):
        raise ExposureValidationError(
            "Locked Exposure Design compilation is incomplete."
        )
    # Cached compilations may predate current policy validation. Check both
    # mirrors before returning any execution payload, without mutating them.
    for locked_payload in (
        compilation["locked_payload"],
        st.session_state.get("exposure_locked_payload"),
    ):
        if not isinstance(locked_payload, Mapping):
            raise ExposureValidationError(
                "Locked Exposure Design is missing its locked payload."
            )
        normalize_exposure_policies(locked_payload.get("policies", []))
    return deepcopy(dict(compilation))


def restore_exposure_design_state(raw_state: Any) -> None:
    """Restore a prevalidated artifact Exposure Design into session state."""

    agents, generators, signaling = _source_inputs()
    prepared = prepare_exposure_design_restoration(
        raw_state,
        agent_descriptors=agents,
        generator_descriptors=generators,
        signaling_payload_batch=signaling,
    )
    apply_prepared_exposure_design(prepared)


def prepare_exposure_design_restoration(
    raw_state: Any,
    *,
    agent_descriptors: Mapping[Any, Any],
    generator_descriptors: Mapping[Any, Any],
    signaling_payload_batch: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate and compile artifact Exposure state without touching Streamlit."""

    if not isinstance(raw_state, Mapping):
        raise ExposureValidationError(
            "Artifact is missing a valid exposure section."
        )
    prepared = {
        "exposure_locked": False,
        "exposure_policy_selections": _normalized_selections(
            raw_state.get("exposure_policy_selections", {})
        ),
        "exposure_locked_payload": None,
        "exposure_compilation": None,
        "exposure_source_signature": None,
        "exposure_lock_error": None,
        "exposure_selected_owner_type": None,
    }
    if not bool(raw_state.get("exposure_locked", False)):
        return prepared

    locked_payload = raw_state.get("exposure_locked_payload")
    if not isinstance(locked_payload, Mapping):
        raise ExposureValidationError(
            "Locked artifact Exposure Design is missing its locked payload."
        )
    policies = normalize_exposure_policies(locked_payload.get("policies", []))
    compilation = compile_exposure_design(
        agent_descriptors=agent_descriptors,
        generator_descriptors=generator_descriptors,
        signaling_payload_batch=signaling_payload_batch,
        policies=policies,
    )
    if compilation.locked_payload != dict(locked_payload):
        raise ExposureValidationError(
            "Artifact Exposure Design payload is not canonical."
        )
    current_signature = build_exposure_source_signature(
        agent_descriptors=agent_descriptors,
        generator_descriptors=generator_descriptors,
        signaling_payload_batch=signaling_payload_batch,
    )
    artifact_signature = raw_state.get("exposure_source_signature")
    if not exposure_source_signature_matches(
        artifact_signature,
        agent_descriptors=agent_descriptors,
        generator_descriptors=generator_descriptors,
        signaling_payload_batch=signaling_payload_batch,
    ):
        raise ExposureValidationError(
            "Artifact Exposure Design does not match its topology, Agent "
            "profiles, or Generator identifiers."
        )

    selections: dict[str, dict[str, list[str]]] = {}
    for policy in policies:
        selections.setdefault(policy.owner_agent_type, {})[
            policy.viewer.key
        ] = list(policy.fields)
    prepared.update(
        {
            "exposure_locked": True,
            "exposure_policy_selections": selections,
            "exposure_locked_payload": deepcopy(compilation.locked_payload),
            "exposure_compilation": _compiled_state(compilation),
            "exposure_source_signature": current_signature,
        }
    )
    return prepared


def apply_prepared_exposure_design(prepared: Mapping[str, Any]) -> None:
    """Commit an Exposure patch returned by prepare_exposure_design_restoration."""

    expected = set(_STATE_DEFAULTS)
    if not isinstance(prepared, Mapping) or set(prepared) != expected:
        raise ExposureValidationError("Prepared Exposure restoration is invalid.")
    for key in _STATE_DEFAULTS:
        st.session_state[key] = deepcopy(prepared[key])


def _invalidate_stale_lock() -> bool:
    if not st.session_state.get("exposure_locked", False):
        return False
    try:
        current = _current_source_signature()
    except ExposureValidationError as exc:
        reset_exposure_design_state(preserve_selections=True)
        st.session_state.exposure_lock_error = str(exc)
        return True
    locked_signature = st.session_state.get("exposure_source_signature")
    agents, generators, signaling = _source_inputs()
    if exposure_source_signature_matches(
        locked_signature,
        agent_descriptors=agents,
        generator_descriptors=generators,
        signaling_payload_batch=signaling,
    ):
        if locked_signature != current:
            st.session_state.exposure_source_signature = current
        return False
    reset_exposure_design_state(preserve_selections=True)
    st.session_state.exposure_lock_error = (
        "Exposure Design was unlocked because its Agent profiles, Generator "
        "identifiers, or network signaling inputs changed."
    )
    return True


def _audience_label(
    audience: AudienceRef,
    *,
    disambiguate_generator_type: bool = False,
) -> str:
    if audience.kind == "agent_type":
        return f"Agent type: {audience.ref}"
    label = f"Generator: {audience.ref}"
    if disambiguate_generator_type:
        type_name = {
            int: "integer",
            str: "string",
            float: "number",
        }.get(type(audience.ref), type(audience.ref).__name__)
        label += f" ({type_name})"
    return label


def _widget_key(owner_type: str, audience_key: str) -> str:
    digest = hashlib.sha256(
        f"{owner_type}\0{audience_key}".encode("utf-8")
    ).hexdigest()[:16]
    return f"exposure_fields__{digest}"


@st.fragment
def render_exposure_design_section(
    *,
    configuration_fragment_key: str | None = None,
    show_audience_summary: bool = True,
) -> None:
    """Render the complete static Exposure Design editor and lock controls.

    ``show_audience_summary=False`` hides only the configured/total audience
    counter for hosts that do not repeat that summary. The section intro,
    field help, errors, prerequisites and locked summaries always render;
    the default keeps the standalone output unchanged.
    """

    ensure_exposure_design_state()
    st.divider()
    st.header(
        "Exposure Design",
        help=(
            "Choose which shared profile fields each connected audience can see. "
            "Agent narrative remains visible."
        ),
    )

    if st.session_state.get("simulation_headless_project_active"):
        st.caption("Read only: a simulation is active or its status is unavailable.")
        return

    if not st.session_state.get("abm_design_locked", False) and not st.session_state.get("exposure_locked"):
        render_prerequisite("ABM Design", "Lock ABM Design to continue.")
        return
    if not st.session_state.get("is_network_locked", False) and not st.session_state.get("exposure_locked"):
        render_prerequisite(
            "Network Design",
            "Lock Network Design to continue.",
        )
        return

    if st.session_state.get("exposure_locked") and not (
        st.session_state.get("is_network_locked") and st.session_state.get("abm_design_locked")
    ):
        # An incomplete restored workspace can inspect/release its frozen policy
        # without compiling against missing source descriptors.
        render_locked_summary(_locked_exposure_summary(st.session_state.get("exposure_locked_payload")))
        if configuration_action_triggered(
            st.button("Unlock Exposure Design", key="unlock_exposure_design_btn",
                      **configuration_event_kwargs(configuration_fragment_key, "unlock_exposure_design_btn")),
            "unlock_exposure_design_btn",
        ):
            try:
                unlock_exposure_design()
                request_configuration_refresh(configuration_fragment_key)
            except ValueError as exc:
                st.session_state.exposure_lock_error = str(exc)
        return

    invalidated = _invalidate_stale_lock()
    if invalidated and configuration_fragment_key is not None:
        request_configuration_refresh(configuration_fragment_key)
    agents, generators, signaling = _source_inputs()
    try:
        _current_source_signature()
    except ExposureValidationError as exc:
        st.session_state.exposure_lock_error = str(exc)
        render_issue(
            "warning",
            "Exposure Design needs updated source data",
            _exposure_source_blocker_guidance(exc),
        )
        return
    if invalidated and st.session_state.get("exposure_lock_error"):
        render_issue(
            "warning",
            "Exposure Design needs updated source data",
            _exposure_lock_error_guidance(
                st.session_state.exposure_lock_error
            ),
        )

    owner_types = _agent_types(agents)
    if not owner_types:
        render_empty_state(
            "No typed agents are available · assign an Agent Type to continue."
        )
        return

    locked = bool(st.session_state.get("exposure_locked", False))
    if locked:
        selections = {}
        for policy in (st.session_state.get("exposure_locked_payload") or {}).get("policies", []):
            viewer = policy["viewer"]
            audience_key = AudienceRef(kind=viewer["kind"], ref=viewer["ref"]).key
            selections.setdefault(policy["owner_agent_type"], {})[audience_key] = list(policy.get("fields", []))
    else:
        try:
            selections = _synchronize_selection_catalog()
        except ExposureValidationError as exc:
            st.session_state.exposure_lock_error = str(exc)
            render_issue(
                "warning", "Exposure selections need review",
                "Clear or reselect the typed Generator audiences, then lock Exposure Design again.",
            )
            return
    current_owner = st.session_state.get("exposure_selected_owner_type")
    if current_owner not in owner_types:
        current_owner = owner_types[0]
    selected_owner = st.selectbox(
        "Owner Agent type",
        options=owner_types,
        index=owner_types.index(current_owner),
        key="exposure_owner_type_selector",
    )
    st.session_state.exposure_selected_owner_type = selected_owner

    shared_fields = list(common_profile_fields(agents, selected_owner))
    audiences = discover_exposure_audiences(
        agents,
        generators,
        signaling,
        selected_owner,
    )
    if not shared_fields:
        st.caption(
            f"No profile fields are shared by every {selected_owner} agent · "
            "connected audiences receive narrative only."
        )
    if not audiences:
        render_empty_state(
            f"No connected audiences for {selected_owner}."
        )
    generator_display_counts: dict[str, int] = {}
    for audience in audiences:
        if audience.kind == "generator_id":
            display = str(audience.ref)
            generator_display_counts[display] = (
                generator_display_counts.get(display, 0) + 1
            )
    for audience, connection_count in audiences.items():
        audience_key = audience.key
        selected_fields = selections.setdefault(selected_owner, {}).setdefault(
            audience_key,
            [],
        )
        if locked:
            # A stable widget key may still hold pre-lock draft values. Send
            # the actual frozen fields to the client, including an empty list.
            st.session_state[_widget_key(selected_owner, audience_key)] = list(selected_fields)
        next_fields = st.multiselect(
            _audience_label(
                audience,
                disambiguate_generator_type=(
                    audience.kind == "generator_id"
                    and generator_display_counts.get(str(audience.ref), 0) > 1
                ),
            ),
            options=shared_fields,
            default=None if locked or _widget_key(selected_owner, audience_key) in st.session_state else [
                field for field in selected_fields if field in shared_fields
            ],
            disabled=locked,
            key=_widget_key(selected_owner, audience_key),
            help=(
                f"Applies to {connection_count} directed connection(s) into "
                f"Agents of type {selected_owner!r}. Empty means narrative only."
            ),
        )
        if not locked:
            selections[selected_owner][audience_key] = list(next_fields)
    if not locked:
        st.session_state.exposure_policy_selections = selections

    configured_count = sum(
        1
        for owner_rows in selections.values()
        for fields in owner_rows.values()
        if fields
    )
    total_count = sum(len(owner_rows) for owner_rows in selections.values())
    if show_audience_summary:
        st.caption(
            metrics_line(
                f"{configured_count}/{total_count} audiences expose profile fields",
                "remaining audiences receive narrative only",
            )
        )

    if locked:
        locked_payload = st.session_state.get(
            "exposure_locked_payload",
            {"schema_version": "exposure.v1", "policies": []},
        )
        render_locked_summary(_locked_exposure_summary(locked_payload))
        unlock_blocked = _exposure_unlock_is_blocked()
        if configuration_action_triggered(
            st.button(
                'Unlock Exposure Design',
                width='stretch',
                key='unlock_exposure_design_btn',
                **configuration_event_kwargs(
                    configuration_fragment_key, 'unlock_exposure_design_btn',
                ),
                disabled=unlock_blocked,
                help="A simulation is active or its status is unavailable." if unlock_blocked else None,
            ),
            'unlock_exposure_design_btn',
            allowed=not unlock_blocked,
        ):
            try:
                unlock_exposure_design()
                request_configuration_refresh(configuration_fragment_key)
            except ValueError as exc:
                st.session_state.exposure_lock_error = str(exc)
        return


    if configuration_action_triggered(
        st.button(
            'Lock Exposure Design',
            width='stretch',
            key='lock_exposure_design_btn',
            **configuration_event_kwargs(
                configuration_fragment_key, 'lock_exposure_design_btn',
            ),
        ),
        'lock_exposure_design_btn',
    ):
        try:
            lock_exposure_design()
            request_configuration_refresh(configuration_fragment_key)
        except (ExposureValidationError, TypeError, ValueError) as exc:
            st.session_state.exposure_lock_error = str(exc)
            if str(exc).startswith("‘narrative’ is reserved"):
                st.toast(_exposure_lock_error_guidance(exc), icon="⚠️")

    if (
        st.session_state.get("exposure_lock_error")
        and not invalidated
    ):
        render_issue(
            "error",
            "Exposure Design could not be locked",
            _exposure_lock_error_guidance(
                st.session_state.exposure_lock_error
            ),
        )


__all__ = [
    "apply_prepared_exposure_design",
    "ensure_exposure_design_state",
    "export_exposure_design_state",
    "get_locked_exposure_compilation",
    "lock_exposure_design",
    "prepare_exposure_design_restoration",
    "render_exposure_design_section",
    "reset_exposure_design_state",
    "restore_exposure_design_state",
    "unlock_exposure_design",
]
