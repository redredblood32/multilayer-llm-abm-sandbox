"""Presentation adapters for ABM manual and seed authoring.

These adapters re-render the manual decision-point controls and the spread
seed controls for the isolated authoring workspace. They are presentation-only:
every mutation is delegated to the canonical helpers in
:mod:`simulation_engine.interface_designs.abm_grid_design_section` and
:mod:`simulation_engine.spread_modules.integration_helpers`, and the native
Session State keys (``decision_points``, ``dp_colors``, ``dp_is_saved``,
``subgrid_multiselect_{id}``, ``color_select_{id}``, ``spread_abm_seed_state``)
remain the single source of truth. No extra seeded-state model is introduced;
the seed canvas integration writes the native seed state later.

The middle canvas owns subgrid selection and grid display, so the manual
adapter renders no Subgrids multiselect and no preview PNG: the canvas stages
its selection in the canonical ``subgrid_multiselect_{id}`` key, which the
adapter only normalizes and consumes.

Callbacks recheck the authoritative state at consumption time — current ABM
and upstream locks, the run lock, the decision-point identity, and the active
geometry — so a stale callback queued before a lock, a project replacement, or
a geometry change cannot alter the new state, and only scalar identifiers
(not mutable models) are passed through widget callbacks.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from simulation_engine.contracts.abm_colors import ABM_COLOR_ORDER
from simulation_engine.interface_designs import abm_grid_design_section as grid_design
from simulation_engine.interface_designs.lock_flow import abm_progress_is_locked
from simulation_engine.spread_modules.integration_helpers import (
    seed_state_from_seed_ids,
    seed_subgrid_ids_from_seed_state,
    total_subgrids_for_geometry,
)

MANUAL_SELECTION_STATE_KEY = "preview_abm_dp_id"
SEED_STATE_KEY = "spread_abm_seed_state"


def _current_total_subgrids(session_state: Any) -> int | None:
    """Return the active geometry's subgrid count, or ``None`` when unusable.

    Mirrors the workspace's geometry resolution: the locked pair wins while
    the grid is locked, otherwise the Parameters selection is used. Invalid
    geometries (non-positive or non-divisible pairs) report ``None``.
    """

    if session_state.get("grid_lock"):
        pair = (
            session_state.get("locked_grid_size"),
            session_state.get("locked_subgrid_size"),
        )
    else:
        pair = session_state.get("grid_subgrid_size") or (None, None)
    try:
        grid_size, subgrid_size = int(pair[0]), int(pair[1])
    except (TypeError, ValueError, IndexError):
        return None
    if grid_size <= 0 or subgrid_size <= 0 or grid_size % subgrid_size:
        return None
    return total_subgrids_for_geometry(grid_size, subgrid_size)


def _authoring_context(state):
    """Callback identity: replacement, exact geometry, mode and DP membership."""
    return (state.get('active_simulation_project_id'), state.get('active_run_id'),
            state.get('grid_lock'), state.get('locked_grid_size'), state.get('locked_subgrid_size'),
            state.get('abm_authoring_mode'), tuple(_current_dp_ids(state)))


def _authoring_consumption_blocked(
    render_disabled: bool,
    *,
    dp_id: str | None = None,
    total_subgrids: int | None = None,
    context=None,
) -> bool:
    """Return whether authoring is locked or stale at callback consumption time.

    The render-time ``disabled`` flag is recombined with the current
    authoritative state so a callback queued before a lock, a run start, an
    upstream unlock, a project replacement, or a geometry change cannot mutate
    the new state: the ABM design lock, the headless run lock, the network and
    upstream progress locks, the decision-point identity, and the active
    geometry are all rechecked against Session State as it exists now.
    """

    state = st.session_state
    if context is not None and context != _authoring_context(state):
        return True
    if not state.get('grid_lock') or not state.get('abm_spawn_design_locked'):
        return True
    if bool(render_disabled):
        return True
    if bool(state.get("abm_design_locked", False)):
        return True
    if bool(state.get("simulation_headless_project_active", False)):
        return True
    if not bool(state.get("is_network_locked", False)):
        return True
    if not (
        bool(state.get("llm_locked", False)) or abm_progress_is_locked(state)
    ):
        return True
    if (
        total_subgrids is not None
        and total_subgrids != _current_total_subgrids(state)
    ):
        return True
    if dp_id is not None and dp_id not in _current_dp_ids(state):
        return True
    return False


def _current_dp_ids(session_state: Any) -> list[str]:
    """Return the ordered decision-point IDs currently in Session State."""

    decision_points = list(session_state.get("decision_points", []) or [])
    return [str(dp["id"]) for dp in decision_points if "id" in dp]


def clear_manual_selection(session_state: Any, dp_id: str) -> bool:
    """Clear one decision point's staged subgrid selection in place.

    Guards on the current state: unknown decision points are ignored and the
    native selection widget key is left untouched for other points.

    Returns whether the decision point existed.
    """

    if dp_id not in _current_dp_ids(session_state):
        return False
    selection_key = f"subgrid_multiselect_{dp_id}"
    session_state[selection_key] = []
    return True


def save_manual_dp(session_state: Any, dp_id: str) -> bool:
    """Mark one current decision point saved, guarding removed points.

    Returns whether the save was applied.
    """

    saved_flags = session_state.get("dp_is_saved")
    if dp_id not in _current_dp_ids(session_state) or not isinstance(
        saved_flags, dict
    ):
        return False
    saved_flags[dp_id] = True
    return True


def clear_all_seeds(session_state: Any, *, total_subgrids: int) -> None:
    """Reset the canonical native seed state to no active seeds.

    Uses the native ``seed_state_from_seed_ids`` helper; there is no separate
    seeded-state model. The seed canvas integration writes this same native
    state key later.
    """

    session_state[SEED_STATE_KEY] = seed_state_from_seed_ids(
        total_subgrids,
        [],
    )


def _apply_manual_color(
    *,
    dp_id: str,
    selection_key: str,
    color_key: str,
    total_subgrids: int,
    disabled: bool,
    context=None,
) -> None:
    """Apply one staged bulk color via the native commit helper."""

    if _authoring_consumption_blocked(
        disabled, dp_id=dp_id, total_subgrids=total_subgrids, context=context
    ):
        return
    if not grid_design._valid_manual_subgrid_selection(
        st.session_state.get(selection_key, []),
        total_subgrids=total_subgrids,
    ):
        return
    grid_design._commit_manual_subgrid_color_selection(
        st.session_state,
        dp_id=dp_id,
        selection_key=selection_key,
        color_key=color_key,
        total_subgrids=total_subgrids,
    )


def _clear_selection(
    *, dp_id: str, total_subgrids: int, disabled: bool, context=None
) -> None:
    """Clear the staged selection for one decision point."""

    if _authoring_consumption_blocked(
        disabled, dp_id=dp_id, total_subgrids=total_subgrids, context=context
    ):
        return
    clear_manual_selection(st.session_state, dp_id)


def _save_dp(*, dp_id: str, total_subgrids: int, disabled: bool, context=None) -> None:
    """Mark one decision point saved via the guarded native behavior."""

    if _authoring_consumption_blocked(
        disabled, dp_id=dp_id, total_subgrids=total_subgrids, context=context
    ):
        return
    save_manual_dp(st.session_state, dp_id)


def _add_dp(*, disabled: bool, context=None) -> None:
    """Append a new decision point and select it for the next render.

    The native add constraints still apply; after the append succeeds the
    manual selection key moves to the new point so the radio and the canvas
    show its inherited colors immediately, while earlier points stay
    selectable for review.
    """

    if _authoring_consumption_blocked(disabled, context=context):
        return
    # Native eligibility recheck at consumption: add stays gated on the last
    # current decision point's saved flag.
    dp_ids = _current_dp_ids(st.session_state)
    saved_flags = st.session_state.get("dp_is_saved")
    if not dp_ids or not isinstance(saved_flags, dict):
        return
    if not saved_flags.get(dp_ids[-1], False):
        return
    grid_design.add_new_tab()
    st.session_state[MANUAL_SELECTION_STATE_KEY] = str(
        st.session_state.decision_points[-1]["id"]
    )


def _remove_dp(*, disabled: bool, context=None) -> None:
    """Remove the final decision point using the native remove constraints."""

    if _authoring_consumption_blocked(disabled, context=context):
        return
    # Native constraint recheck at consumption: only the final point of
    # several is removable.
    if len(_current_dp_ids(st.session_state)) <= 1:
        return
    grid_design.remove_last_dp()


def _clear_seeds(*, total_subgrids: int, disabled: bool, context=None) -> None:
    """Clear every seed in the canonical native seed state."""

    if _authoring_consumption_blocked(disabled, total_subgrids=total_subgrids, context=context):
        return
    clear_all_seeds(st.session_state, total_subgrids=total_subgrids)


def render_manual_controls(
    *,
    grid_size: int,
    subgrid_size: int,
    disabled: bool = False,
) -> str | None:
    """Render the manual decision-point controls for the active point only.

    The selected decision point is kept in ``preview_abm_dp_id`` and chosen
    with a keyed radio that stays enabled while locked so saved decision
    points remain inspectable; only the active body renders. The middle
    canvas owns subgrid selection and grid display, so no Subgrids
    multiselect selector and no preview PNG render here: the canonical
    ``subgrid_multiselect_{id}`` and ``color_select_{id}`` keys are preserved
    and normalized from current state before the controls instantiate. Clear
    selection, Color + full-width Apply Color, save, add, and remove all use
    the native helpers and constraints, and every callback rechecks the
    authoritative locks, decision-point identity, and geometry at
    consumption time.

    Returns the selected decision point ID, or ``None`` when no points exist.
    """

    total_subgrids = total_subgrids_for_geometry(
        int(grid_size),
        int(subgrid_size),
    )
    decision_points = list(st.session_state.get("decision_points", []) or [])
    if not decision_points:
        return None

    dp_ids = [str(dp["id"]) for dp in decision_points if "id" in dp]
    if not dp_ids:
        return None
    dp_labels = {
        str(dp["id"]): str(
            dp.get("name")
            or f"Decision point {index + 1}"
        )
        for index, dp in enumerate(decision_points)
        if "id" in dp
    }

    selected_dp_id = st.session_state.get(MANUAL_SELECTION_STATE_KEY)
    if selected_dp_id not in dp_ids:
        selected_dp_id = dp_ids[0]
        st.session_state[MANUAL_SELECTION_STATE_KEY] = selected_dp_id

    # The selector stays enabled while locked: inspection of saved points is
    # read-only and must survive the ABM design lock.
    selected_dp_id = str(
        st.radio(
            "Decision point",
            options=dp_ids,
            format_func=lambda dp_id: dp_labels.get(
                str(dp_id), f"Decision point {dp_ids.index(dp_id) + 1}"
            ),
            key=MANUAL_SELECTION_STATE_KEY,
            label_visibility="collapsed",
        )
    )
    dp_id = selected_dp_id
    selection_key = f"subgrid_multiselect_{dp_id}"
    color_key = f"color_select_{dp_id}"

    # Disposable widget values initialize from canonical state before the
    # controls instantiate, so first paint matches the saved/locked state.
    # The canvas stages its selection in the same native key; it is only
    # normalized and consumed here, never rendered as a widget.
    normalized_selection = grid_design._valid_manual_subgrid_selection(
        st.session_state.get(selection_key, []),
        total_subgrids=total_subgrids,
    )
    if (
        selection_key not in st.session_state
        or st.session_state.get(selection_key) != normalized_selection
    ):
        st.session_state[selection_key] = normalized_selection
    if color_key not in st.session_state:
        st.session_state[color_key] = "white"

    st.selectbox(
        "Color",
        options=ABM_COLOR_ORDER,
        key=color_key,
        disabled=disabled,
        help=(
            "Choose the color to apply to every selected subgrid. White "
            "clears previously assigned colors."
        ),
    )
    st.button(
        "Apply Color",
        key=f"apply_color_{dp_id}",
        on_click=_apply_manual_color,
        kwargs=dict(
            dp_id=dp_id,
            selection_key=selection_key,
            color_key=color_key,
            total_subgrids=total_subgrids,
            disabled=disabled, context=_authoring_context(st.session_state),
        ),
        width="stretch",
        disabled=disabled or not normalized_selection,
        help="Apply the chosen color to all selected subgrids.",
    )
    saved_flags = st.session_state.get("dp_is_saved", {})
    is_saved = bool(saved_flags.get(dp_id, False)) if isinstance(
        saved_flags, dict
    ) else False
    st.caption("Saved" if is_saved else "Unsaved changes")
    st.button(
        "Save DP grid",
        key=f"save_button_{dp_id}",
        on_click=_save_dp,
        kwargs=dict(
            dp_id=dp_id, total_subgrids=total_subgrids, disabled=disabled, context=_authoring_context(st.session_state)
        ),
        width="stretch",
        disabled=disabled,
    )

    # Native constraints: add is enabled based on the last decision point's
    # saved flag; only the final point is removable and only when several exist.
    last_dp_id = dp_ids[-1]
    if isinstance(saved_flags, dict):
        add_disabled = disabled or not bool(
            saved_flags.get(last_dp_id, False)
        )
    else:
        add_disabled = disabled
    st.button(
        "Add new decision point",
        key=f"add_dp_button_{dp_id}",
        on_click=_add_dp,
        kwargs=dict(disabled=disabled, context=_authoring_context(st.session_state)),
        width="stretch",
        disabled=add_disabled,
    )
    if dp_id == last_dp_id and len(dp_ids) > 1:
        st.button(
            "Remove decision point",
            key=f"remove_button_{dp_id}",
            on_click=_remove_dp,
            kwargs=dict(disabled=disabled, context=_authoring_context(st.session_state)),
            width="stretch",
            disabled=disabled,
        )

    return dp_id


def render_seed_controls(
    *,
    total_subgrids: int,
    ordered_crawl_colors: Any,
    disabled: bool = False,
) -> None:
    """Render seed presentation over the canonical native seed state.

    Shows the seed count and the current first hierarchy color at render time
    (reordering is therefore reflected immediately) plus a Clear seeds action
    backed by the native ``seed_state_from_seed_ids`` helper. There is no seed
    slider/state selection here and no extra seeded-state model: the seed
    canvas integration writes ``spread_abm_seed_state`` later.
    """

    normalized_seed_state = seed_state_from_seed_ids(
        total_subgrids,
        seed_subgrid_ids_from_seed_state(
            st.session_state.get(SEED_STATE_KEY, {})
        ),
    )
    if st.session_state.get(SEED_STATE_KEY) != normalized_seed_state:
        st.session_state[SEED_STATE_KEY] = normalized_seed_state

    current_seed_ids = seed_subgrid_ids_from_seed_state(normalized_seed_state)
    ordered_colors = [str(color) for color in list(ordered_crawl_colors or [])]
    first_color = ordered_colors[0] if ordered_colors else None

    st.subheader("Seed Grid")
    caption_parts = [f"Seeds · {len(current_seed_ids)}"]
    if first_color is not None:
        caption_parts.append(f"seeds start in {first_color}")
    st.caption(" · ".join(caption_parts))

    st.button(
        "Clear seeds",
        key="preview_abm_clear_seeds",
        on_click=_clear_seeds,
        kwargs=dict(total_subgrids=total_subgrids, disabled=disabled, context=_authoring_context(st.session_state)),
        width="stretch",
        disabled=disabled,
        help="Remove every seed. Seeds can be redrawn on the canvas.",
    )
    if not current_seed_ids:
        st.caption(
            "No seeds selected · draw seeds on the canvas to set where the "
            "spread begins."
        )
