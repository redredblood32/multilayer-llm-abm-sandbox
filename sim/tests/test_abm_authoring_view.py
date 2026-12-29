"""Pure/mocked rendering tests for the ABM authoring view adapters.

These tests cover the presentation-only adapters in
``interface_designs.abm_authoring_view`` plus the optional delegation hooks on
``_render_spread_color_design`` and ``render_spawn_design_section``. They use a
minimal ``st`` double and patched presentation helpers; no Streamlit runtime,
browser, or matplotlib rendering is exercised.
"""

from __future__ import annotations

import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from simulation_engine.interface_designs import abm_spawn_design as spawn_design
from simulation_engine.interface_designs import abm_authoring_view as view
from simulation_engine.interface_designs import abm_grid_design_section as grid_design
from simulation_engine.interface_designs.abm_spawn_design import (
    SpawnGenerationResult,
    SpawnLayerSpec,
)
from simulation_engine.spread_modules.integration_helpers import (
    default_initial_seed_subgrid_ids,
    seed_state_from_seed_ids,
)


class FakeSessionState(dict):
    """Session State double with Streamlit's attribute-style access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class FakeColumn:
    """Column proxy tagging each widget call with its column index."""

    def __init__(self, st_double, index):
        self._st_double = st_double
        self._index = index

    def __getattr__(self, name):
        attribute = getattr(self._st_double, name)
        if not callable(attribute):
            return attribute

        def tagged(*args, **kwargs):
            result = attribute(*args, **kwargs)
            self._st_double.calls.append(("column", self._index))
            return result

        return tagged


class FakeStreamlit:
    """Minimal ``st`` double covering the widget surface used here."""

    def __init__(self, session_state=None, button_values=None):
        self.session_state = (
            session_state if session_state is not None else FakeSessionState()
        )
        self.button_values = dict(button_values or {})
        self.calls = []

    @contextmanager
    def container(self, *args, **kwargs):
        yield self

    @contextmanager
    def expander(self, *args, **kwargs):
        yield self

    def columns(self, spec, *args, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        self.calls.append(("columns", count))
        return [FakeColumn(self, index) for index in range(count)]

    def radio(self, label, *args, **kwargs):
        options = kwargs.get("options") or (args[1] if len(args) > 1 else None)
        key = kwargs.get("key")
        self.calls.append(
            (
                "radio",
                label,
                key,
                tuple(options or ()),
                bool(kwargs.get("disabled", False)),
            )
        )
        current = self.session_state.get(key)
        if options and current in options:
            return current
        return (options or [None])[0]

    def multiselect(self, label, *args, **kwargs):
        key = kwargs.get("key")
        self.calls.append(("multiselect", label, key))
        return list(self.session_state.get(key, []) or [])

    def selectbox(self, label, *args, **kwargs):
        key = kwargs.get("key")
        self.calls.append(("selectbox", label, key))
        if key is not None and key in self.session_state:
            return self.session_state[key]
        options = kwargs.get("options")
        if options:
            index = kwargs.get("index", 0)
            return options[index if isinstance(index, int) and index < len(options) else 0]
        return None

    def slider(self, label, *args, **kwargs):
        key = kwargs.get("key")
        self.calls.append(("slider", label, key))
        if key is not None and key in self.session_state:
            return self.session_state[key]
        return kwargs.get("value", 0)

    def number_input(self, label, *args, **kwargs):
        key = kwargs.get("key")
        self.calls.append(("number_input", label, key))
        if key is not None and key in self.session_state:
            return self.session_state[key]
        return kwargs.get("value", 0)

    def text_input(self, label, *args, **kwargs):
        key = kwargs.get("key")
        self.calls.append(("text_input", label, key))
        if key is not None and key in self.session_state:
            return self.session_state[key]
        return kwargs.get("value", "")

    def button(self, label, *args, **kwargs):
        key = kwargs.get("key")
        self.calls.append(("button", label, key, kwargs.get("disabled", False)))
        if label in self.button_values:
            return bool(self.button_values[label])
        return bool(self.button_values.get(key, False))

    def text(self, *args, **kwargs):
        self.calls.append(("text", args[0] if args else None))

    def caption(self, *args, **kwargs):
        self.calls.append(("caption", args[0] if args else None))

    def subheader(self, *args, **kwargs):
        self.calls.append(("subheader", args[0] if args else None))

    def divider(self, *args, **kwargs):
        self.calls.append(("divider",))

    def badge(self, *args, **kwargs):
        self.calls.append(("badge",))

    def image(self, *args, **kwargs):
        self.calls.append(("image",))

    def markdown(self, *args, **kwargs):
        self.calls.append(("markdown",))


def _two_point_state() -> FakeSessionState:
    state = FakeSessionState()
    state["decision_points"] = [
        {"id": "dp-1", "name": "Decision point 1"},
        {"id": "dp-2", "name": "Decision point 2"},
    ]
    state["dp_colors"] = {"dp-1": {0: "white"}, "dp-2": {0: "white"}}
    state["dp_is_saved"] = {"dp-1": True, "dp-2": False}
    return state


def _manual_runtime_state(
    *, grid_size: int = 12, subgrid_size: int = 4
) -> FakeSessionState:
    """Authoring-ready state: upstream locks on and the grid geometry locked."""

    state = _two_point_state()
    state["is_network_locked"] = True
    state["llm_locked"] = True
    state["grid_lock"] = True
    state["locked_grid_size"] = grid_size
    state["locked_subgrid_size"] = subgrid_size
    state["abm_spawn_design_locked"] = True
    state["abm_design_locked"] = False
    state["simulation_headless_project_active"] = False
    return state


class ClearAndSaveHelperTests(unittest.TestCase):
    def test_clear_manual_selection_only_targets_current_point(self) -> None:
        state = _two_point_state()
        state["subgrid_multiselect_dp-1"] = [1, 2, 3]
        state["subgrid_multiselect_dp-2"] = [4]

        self.assertTrue(view.clear_manual_selection(state, "dp-1"))
        self.assertEqual(state["subgrid_multiselect_dp-1"], [])
        self.assertEqual(state["subgrid_multiselect_dp-2"], [4])

    def test_clear_manual_selection_ignores_removed_point(self) -> None:
        state = _two_point_state()
        state["subgrid_multiselect_dp-gone"] = [1]

        self.assertFalse(view.clear_manual_selection(state, "dp-gone"))
        self.assertEqual(state["subgrid_multiselect_dp-gone"], [1])

    def test_save_manual_dp_marks_current_point_saved(self) -> None:
        state = _two_point_state()

        self.assertTrue(view.save_manual_dp(state, "dp-2"))
        self.assertEqual(state["dp_is_saved"], {"dp-1": True, "dp-2": True})

    def test_save_manual_dp_ignores_removed_point(self) -> None:
        state = _two_point_state()

        self.assertFalse(view.save_manual_dp(state, "dp-gone"))
        self.assertEqual(state["dp_is_saved"], {"dp-1": True, "dp-2": False})


class SeedClearingTests(unittest.TestCase):
    def test_clear_all_seeds_uses_native_seed_state_helper(self) -> None:
        state = FakeSessionState()
        state["spread_abm_seed_state"] = seed_state_from_seed_ids(
            6, [1, 4]
        )

        view.clear_all_seeds(state, total_subgrids=6)

        self.assertEqual(
            state["spread_abm_seed_state"],
            seed_state_from_seed_ids(6, []),
        )

    def test_clear_seeds_callback_rechecks_lock_at_consumption(self) -> None:
        # Locked geometry (4, 2) provides the current 4-subgrid total.
        state = _manual_runtime_state(grid_size=4, subgrid_size=2)
        state["abm_design_locked"] = True
        state["spread_abm_seed_state"] = seed_state_from_seed_ids(
            4, [1, 3]
        )
        fake_st = FakeStreamlit(session_state=state)

        with patch.object(view, "st", fake_st):
            view._clear_seeds(total_subgrids=4, disabled=False)

        self.assertEqual(
            state["spread_abm_seed_state"],
            seed_state_from_seed_ids(4, [1, 3]),
            "A lock queued before the callback must not clear seeds.",
        )

        state["abm_design_locked"] = False
        with patch.object(view, "st", fake_st):
            view._clear_seeds(total_subgrids=4, disabled=False)

        self.assertEqual(
            state["spread_abm_seed_state"],
            seed_state_from_seed_ids(4, []),
        )

    def test_clear_seeds_callback_rechecks_geometry_at_consumption(self) -> None:
        state = _manual_runtime_state()
        state["spread_abm_seed_state"] = seed_state_from_seed_ids(
            4, [1, 3]
        )
        fake_st = FakeStreamlit(session_state=state)

        with patch.object(view, "st", fake_st):
            view._clear_seeds(total_subgrids=16, disabled=False)

        self.assertEqual(
            state["spread_abm_seed_state"],
            seed_state_from_seed_ids(4, [1, 3]),
            "A callback queued for another geometry must not clear seeds.",
        )


class ManualCallbackConsumptionTests(unittest.TestCase):
    def test_apply_manual_color_delegates_to_native_commit(self) -> None:
        state = _manual_runtime_state()
        state["subgrid_multiselect_dp-1"] = [1]
        fake_st = FakeStreamlit(session_state=state)
        commit = MagicMock()

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "_commit_manual_subgrid_color_selection", commit
        ):
            view._apply_manual_color(
                dp_id="dp-1",
                selection_key="subgrid_multiselect_dp-1",
                color_key="color_select_dp-1",
                total_subgrids=9,
                disabled=False,
            )

        commit.assert_called_once_with(
            state,
            dp_id="dp-1",
            selection_key="subgrid_multiselect_dp-1",
            color_key="color_select_dp-1",
            total_subgrids=9,
        )

    def test_apply_manual_color_rechecks_lock_at_consumption(self) -> None:
        state = _manual_runtime_state()
        state["subgrid_multiselect_dp-1"] = [1]
        state["abm_design_locked"] = True
        fake_st = FakeStreamlit(session_state=state)
        commit = MagicMock()

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "_commit_manual_subgrid_color_selection", commit
        ):
            view._apply_manual_color(
                dp_id="dp-1",
                selection_key="subgrid_multiselect_dp-1",
                color_key="color_select_dp-1",
                total_subgrids=9,
                disabled=False,
            )
            view._apply_manual_color(
                dp_id="dp-1",
                selection_key="subgrid_multiselect_dp-1",
                color_key="color_select_dp-1",
                total_subgrids=9,
                disabled=True,
            )

        commit.assert_not_called()

    def test_stale_callbacks_for_removed_dp_identity_are_ignored(self) -> None:
        state = _manual_runtime_state()
        fake_st = FakeStreamlit(session_state=state)
        commit = MagicMock()

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "_commit_manual_subgrid_color_selection", commit
        ):
            view._apply_manual_color(
                dp_id="dp-gone",
                selection_key="subgrid_multiselect_dp-gone",
                color_key="color_select_dp-gone",
                total_subgrids=9,
                disabled=False,
            )
            view._save_dp(
                dp_id="dp-gone", total_subgrids=9, disabled=False
            )
            view._clear_selection(
                dp_id="dp-gone", total_subgrids=9, disabled=False
            )

        commit.assert_not_called()
        self.assertEqual(state["dp_is_saved"], {"dp-1": True, "dp-2": False})

    def test_stale_callbacks_for_replaced_geometry_are_ignored(self) -> None:
        # The project was re-locked to 12 x 4 (9 subgrids) after the widgets
        # rendered for a 16-subgrid geometry.
        state = _manual_runtime_state()
        state["subgrid_multiselect_dp-1"] = [1]
        fake_st = FakeStreamlit(session_state=state)
        commit = MagicMock()

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "_commit_manual_subgrid_color_selection", commit
        ):
            view._apply_manual_color(
                dp_id="dp-1",
                selection_key="subgrid_multiselect_dp-1",
                color_key="color_select_dp-1",
                total_subgrids=16,
                disabled=False,
            )
            view._save_dp(dp_id="dp-1", total_subgrids=16, disabled=False)
            view._clear_selection(
                dp_id="dp-1", total_subgrids=16, disabled=False
            )

        commit.assert_not_called()
        self.assertEqual(state["dp_is_saved"], {"dp-1": True, "dp-2": False})
        self.assertEqual(state["subgrid_multiselect_dp-1"], [1])

    def test_stale_callbacks_for_run_and_upstream_locks_are_ignored(self) -> None:
        state = _manual_runtime_state()
        state["subgrid_multiselect_dp-1"] = [1]
        fake_st = FakeStreamlit(session_state=state)
        commit = MagicMock()

        def attempt():
            view._apply_manual_color(
                dp_id="dp-1",
                selection_key="subgrid_multiselect_dp-1",
                color_key="color_select_dp-1",
                total_subgrids=9,
                disabled=False,
            )

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "_commit_manual_subgrid_color_selection", commit
        ):
            state["simulation_headless_project_active"] = True
            attempt()
            self.assertEqual(
                commit.call_count,
                0,
                "A run starting before the callback must block authoring.",
            )
            state["simulation_headless_project_active"] = False
            state["is_network_locked"] = False
            attempt()
            self.assertEqual(commit.call_count, 0)
            state["is_network_locked"] = True
            state["llm_locked"] = False
            state["grid_lock"] = False
            state["abm_spawn_design_locked"] = False
            attempt()
            self.assertEqual(
                commit.call_count, 0, "Unlocked upstream must block authoring."
            )
            state["grid_lock"] = True
            attempt()
            self.assertEqual(commit.call_count, 0, "Spawn must still be locked.")
            state["abm_spawn_design_locked"] = True
            attempt()
            self.assertEqual(
                commit.call_count, 1, "Current progress locks admit the callback."
            )

    def test_apply_manual_color_ignores_stale_empty_selection(self) -> None:
        state = _manual_runtime_state()
        fake_st = FakeStreamlit(session_state=state)
        commit = MagicMock()

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "_commit_manual_subgrid_color_selection", commit
        ):
            view._apply_manual_color(
                dp_id="dp-1",
                selection_key="subgrid_multiselect_dp-1",
                color_key="color_select_dp-1",
                total_subgrids=9,
                disabled=False,
            )

        commit.assert_not_called()

    def test_add_and_remove_callbacks_recheck_lock_at_consumption(self) -> None:
        state = _manual_runtime_state()
        state["dp_is_saved"] = {"dp-1": True, "dp-2": True}
        fake_st = FakeStreamlit(session_state=state)
        add_new_tab = MagicMock()
        remove_last_dp = MagicMock()

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "add_new_tab", add_new_tab
        ), patch.object(grid_design, "remove_last_dp", remove_last_dp):
            view._add_dp(disabled=False)
            view._remove_dp(disabled=False)
            view._add_dp(disabled=True)
            view._remove_dp(disabled=True)
            state["abm_design_locked"] = True
            view._add_dp(disabled=False)
            view._remove_dp(disabled=False)

        add_new_tab.assert_called_once_with()
        remove_last_dp.assert_called_once_with()

    def test_add_callback_rechecks_native_last_saved_eligibility(self) -> None:
        state = _manual_runtime_state()
        fake_st = FakeStreamlit(session_state=state)
        add_new_tab = MagicMock()

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "add_new_tab", add_new_tab
        ):
            view._add_dp(disabled=False)
            self.assertEqual(
                add_new_tab.call_count,
                0,
                "Add must stay gated on the last point's saved flag.",
            )
            state["dp_is_saved"]["dp-2"] = True
            view._add_dp(disabled=False)

        add_new_tab.assert_called_once_with()

    def test_add_callback_selects_the_new_decision_point(self) -> None:
        state = _manual_runtime_state()
        state["dp_is_saved"] = {"dp-1": True, "dp-2": True}
        state["preview_abm_dp_id"] = "dp-1"
        state["dp_colors"]["dp-2"] = {0: "red", 3: "blue"}
        fake_st = FakeStreamlit(session_state=state)

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "st", fake_st
        ):
            view._add_dp(disabled=False)

        self.assertEqual(len(state["decision_points"]), 3)
        new_id = str(state["decision_points"][-1]["id"])
        self.assertEqual(state["preview_abm_dp_id"], new_id)
        self.assertEqual(
            state["dp_colors"][new_id],
            {0: "red", 3: "blue"},
            "The new point must inherit the final point's colors.",
        )
        self.assertFalse(state["dp_is_saved"][new_id])

        # The next render reports the new point as selected and unsaved.
        with patch.object(view, "st", fake_st):
            selected_id = view.render_manual_controls(
                grid_size=12, subgrid_size=4
            )
        self.assertEqual(selected_id, new_id)
        self.assertIn(("caption", "Unsaved changes"), fake_st.calls)

    def test_add_callback_leaves_selection_untouched_when_blocked(self) -> None:
        state = _manual_runtime_state()
        state["preview_abm_dp_id"] = "dp-1"
        fake_st = FakeStreamlit(session_state=state)

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "st", fake_st
        ):
            view._add_dp(disabled=False)
            self.assertEqual(
                state["preview_abm_dp_id"],
                "dp-1",
                "An unsaved final point must block add and keep the selection.",
            )
            self.assertEqual(len(state["decision_points"]), 2)
            state["dp_is_saved"]["dp-2"] = True
            state["abm_design_locked"] = True
            view._add_dp(disabled=False)
            self.assertEqual(
                state["preview_abm_dp_id"],
                "dp-1",
                "A lock queued before the callback must keep the selection.",
            )
            self.assertEqual(len(state["decision_points"]), 2)

    def test_remove_callback_rechecks_final_point_identity(self) -> None:
        state = _manual_runtime_state()
        state["decision_points"] = [{"id": "dp-only", "name": "Only point"}]
        fake_st = FakeStreamlit(session_state=state)
        remove_last_dp = MagicMock()

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "remove_last_dp", remove_last_dp
        ):
            view._remove_dp(disabled=False)
            self.assertEqual(
                remove_last_dp.call_count,
                0,
                "The final point of one must stay non-removable.",
            )
            state["decision_points"] = [
                {"id": "dp-1", "name": "Decision point 1"},
                {"id": "dp-only", "name": "Decision point 2"},
            ]
            view._remove_dp(disabled=False)

        remove_last_dp.assert_called_once_with()


class RenderManualControlsTests(unittest.TestCase):
    def test_renders_only_the_active_point_and_returns_it(self) -> None:
        state = _two_point_state()
        state["preview_abm_dp_id"] = "dp-2"
        state["subgrid_multiselect_dp-2"] = [2]
        fake_st = FakeStreamlit(session_state=state)

        with patch.object(view, "st", fake_st), patch.object(
            grid_design, "_render_cached_abm_grid"
        ) as render_grid:
            selected_id = view.render_manual_controls(
                grid_size=12,
                subgrid_size=4,
            )

        self.assertEqual(selected_id, "dp-2")
        radios = [call for call in fake_st.calls if call[0] == "radio"]
        self.assertEqual(len(radios), 1)
        self.assertEqual(radios[0][2], "preview_abm_dp_id")
        self.assertEqual(radios[0][3], ("dp-1", "dp-2"))
        multiselects = [
            call for call in fake_st.calls if call[0] == "multiselect"
        ]
        self.assertEqual(
            multiselects,
            [],
            "The middle canvas owns selection; no Subgrids multiselect.",
        )
        self.assertNotIn(
            ("text", "Toolbox"),
            fake_st.calls,
            "Redundant Toolbox text must not render.",
        )
        apply_buttons = [
            call
            for call in fake_st.calls
            if call[0] == "button" and call[1] == "Apply Color"
        ]
        self.assertEqual(len(apply_buttons), 1)
        self.assertFalse(apply_buttons[0][3], "Canonical selection is non-empty.")
        save_buttons = [
            call
            for call in fake_st.calls
            if call[0] == "button" and "save" in str(call[1]).lower()
        ]
        self.assertEqual(
            [call[1] for call in save_buttons],
            ["Save DP grid"],
        )
        add_buttons = [
            call
            for call in fake_st.calls
            if call[0] == "button" and call[1] == "Add new decision point"
        ]
        self.assertEqual(
            add_buttons,
            [("button", "Add new decision point", "add_dp_button_dp-2", True)],
            "Add stays disabled while the last point is unsaved.",
        )
        captions = [call[1] for call in fake_st.calls if call[0] == "caption"]
        self.assertIn("Unsaved changes", captions)
        render_grid.assert_not_called()

    def test_canvas_selection_key_stays_canonical_and_normalized(self) -> None:
        state = _two_point_state()
        state["preview_abm_dp_id"] = "dp-2"
        state["subgrid_multiselect_dp-2"] = [99, 2]
        fake_st = FakeStreamlit(session_state=state)

        with patch.object(view, "st", fake_st):
            view.render_manual_controls(grid_size=12, subgrid_size=4)

        self.assertEqual(
            state["subgrid_multiselect_dp-2"],
            [2],
            "Out-of-range canvas selections normalize inside the native key.",
        )
        apply_buttons = [
            call
            for call in fake_st.calls
            if call[0] == "button" and call[1] == "Apply Color"
        ]
        self.assertFalse(apply_buttons[0][3])

    def test_apply_disabled_without_canonical_selection(self) -> None:
        state = _two_point_state()
        state["preview_abm_dp_id"] = "dp-2"
        fake_st = FakeStreamlit(session_state=state)

        with patch.object(view, "st", fake_st):
            view.render_manual_controls(grid_size=12, subgrid_size=4)

        apply_buttons = [
            call
            for call in fake_st.calls
            if call[0] == "button" and call[1] == "Apply Color"
        ]
        self.assertEqual(len(apply_buttons), 1)
        self.assertTrue(
            apply_buttons[0][3],
            "Apply must stay disabled while no subgrids are staged.",
        )

    def test_locked_mode_keeps_radio_enabled_for_inspection(self) -> None:
        state = _two_point_state()
        state["preview_abm_dp_id"] = "dp-2"
        state["subgrid_multiselect_dp-2"] = [2]
        fake_st = FakeStreamlit(session_state=state)

        with patch.object(view, "st", fake_st):
            selected_id = view.render_manual_controls(
                grid_size=12,
                subgrid_size=4,
                disabled=True,
            )

        self.assertEqual(selected_id, "dp-2")
        radios = [call for call in fake_st.calls if call[0] == "radio"]
        self.assertEqual(
            len(radios),
            1,
        )
        self.assertFalse(
            radios[0][4],
            "The radio must stay enabled to inspect points while locked.",
        )
        buttons = [call for call in fake_st.calls if call[0] == "button"]
        self.assertTrue(buttons)
        self.assertTrue(
            all(call[3] for call in buttons),
            "Every body control stays disabled while locked.",
        )

    def test_no_points_returns_none(self) -> None:
        state = FakeSessionState()
        state["decision_points"] = []
        fake_st = FakeStreamlit(session_state=state)

        with patch.object(view, "st", fake_st):
            self.assertIsNone(
                view.render_manual_controls(grid_size=12, subgrid_size=4)
            )


class RenderSeedControlsTests(unittest.TestCase):
    def test_reports_seed_count_and_first_hierarchy_color_only(self) -> None:
        state = FakeSessionState()
        state["spread_abm_seed_state"] = seed_state_from_seed_ids(
            9, [1, 4]
        )
        fake_st = FakeStreamlit(session_state=state)

        with patch.object(view, "st", fake_st):
            view.render_seed_controls(
                total_subgrids=9,
                ordered_crawl_colors=["orange", "yellow"],
            )

        captions = [call[1] for call in fake_st.calls if call[0] == "caption"]
        self.assertTrue(
            any("Seeds · 2" in caption for caption in captions if caption)
        )
        self.assertTrue(
            any("orange" in caption for caption in captions if caption),
            "Reordering must be reflected via the first color at render.",
        )
        widget_kinds = {call[0] for call in fake_st.calls}
        self.assertNotIn("slider", widget_kinds)
        self.assertNotIn("selectbox", widget_kinds)
        clear_buttons = [
            call
            for call in fake_st.calls
            if call[0] == "button" and call[1] == "Clear seeds"
        ]
        self.assertEqual(len(clear_buttons), 1)
        self.assertFalse(clear_buttons[0][3])


def _spread_state(grid_size: int, subgrid_size: int) -> FakeSessionState:
    total_subgrids = (grid_size // subgrid_size) ** 2
    state = FakeSessionState()
    state["abm_authoring_mode"] = "spread:spread_module"
    state["spread_abm_grid_cache"] = (grid_size, subgrid_size)
    state["spread_abm_crawl_colors_widget"] = ["yellow", "red"]
    state["spread_abm_seed_state"] = seed_state_from_seed_ids(
        total_subgrids,
        default_initial_seed_subgrid_ids(total_subgrids),
    )
    return state


def _transition_column_placement(fake_st: FakeStreamlit) -> dict:
    """Map each transition slider key to the column index that hosted it."""

    placement = {}
    pending_key = None
    for call in fake_st.calls:
        if call[0] == "slider":
            pending_key = call[2]
        elif call[0] == "column" and pending_key is not None:
            if str(pending_key).startswith("spread_abm_transition_"):
                placement[pending_key] = call[1]
            pending_key = None
    return placement


def _render_spread(fake_st: FakeStreamlit, **kwargs) -> None:
    grid_size, subgrid_size = 20, 5
    with patch.object(grid_design, "st", fake_st), patch.object(
        grid_design, "_render_spread_result_fragment"
    ), patch.object(grid_design, "_render_cached_abm_grid"):
        grid_design._render_spread_color_design(
            grid_size=grid_size,
            subgrid_size=subgrid_size,
            total_subgrids=(grid_size // subgrid_size) ** 2,
            abm_design_locked=False,
            spawn_position_rows=(),
            spawn_layer_specs=(),
            **kwargs,
        )


class RenderSpreadColorDesignDelegationTests(unittest.TestCase):
    grid_size = 20
    subgrid_size = 5

    def test_seed_editor_and_result_renderer_replace_native_blocks(self) -> None:
        state = _spread_state(self.grid_size, self.subgrid_size)
        fake_st = FakeStreamlit(session_state=state)
        seed_editor = MagicMock()
        result_renderer = MagicMock()

        with patch.object(grid_design, "st", fake_st), patch.object(
            grid_design, "_render_spread_result_fragment"
        ) as result_fragment, patch.object(
            grid_design, "_render_cached_abm_grid"
        ) as render_grid:
            grid_design._render_spread_color_design(
                grid_size=self.grid_size,
                subgrid_size=self.subgrid_size,
                total_subgrids=(self.grid_size // self.subgrid_size) ** 2,
                abm_design_locked=False,
                spawn_position_rows=(),
                spawn_layer_specs=(),
                seed_editor=seed_editor,
                result_renderer=result_renderer,
            )

        seed_editor.assert_called_once_with(
            total_subgrids=(self.grid_size // self.subgrid_size) ** 2,
            ordered_crawl_colors=["yellow", "red"],
            disabled=False,
        )
        result_renderer.assert_called_once_with()
        result_fragment.assert_not_called()
        seed_sliders = [
            call
            for call in fake_st.calls
            if call[0] == "slider" and call[1] == "Subgrid"
        ]
        self.assertEqual(
            seed_sliders,
            [],
            "The native seed slider/state block must be replaced.",
        )
        render_grid.assert_not_called()

    def test_default_preserves_seed_widgets_and_result_fragment(self) -> None:
        state = _spread_state(self.grid_size, self.subgrid_size)
        fake_st = FakeStreamlit(session_state=state)

        with patch.object(grid_design, "st", fake_st), patch.object(
            grid_design, "_render_spread_result_fragment"
        ) as result_fragment, patch.object(
            grid_design, "_render_cached_abm_grid"
        ) as render_grid:
            grid_design._render_spread_color_design(
                grid_size=self.grid_size,
                subgrid_size=self.subgrid_size,
                total_subgrids=(self.grid_size // self.subgrid_size) ** 2,
                abm_design_locked=False,
                spawn_position_rows=(),
                spawn_layer_specs=(),
            )

        seed_sliders = [
            call
            for call in fake_st.calls
            if call[0] == "slider" and call[1] == "Subgrid"
        ]
        self.assertEqual(
            len(seed_sliders),
            1,
            "The Original seed slider must render by default.",
        )
        render_grid.assert_called_once()
        result_fragment.assert_called_once_with()

    def test_compact_stacks_transition_columns(self) -> None:
        state = _spread_state(self.grid_size, self.subgrid_size)
        fake_st = FakeStreamlit(session_state=state)

        _render_spread(fake_st, compact=True)

        column_calls = [
            call[1] for call in fake_st.calls if call[0] == "columns"
        ]
        self.assertIn(1, column_calls)
        self.assertNotIn(3, column_calls)

    def test_compact_places_every_transition_widget_in_column_zero(self) -> None:
        state = _spread_state(self.grid_size, self.subgrid_size)
        fake_st = FakeStreamlit(session_state=state)

        _render_spread(fake_st, compact=True)

        placement = _transition_column_placement(fake_st)
        self.assertEqual(
            len(placement),
            6,
            "Delay, probability, and threshold must all render.",
        )
        self.assertEqual(
            set(placement.values()),
            {0},
            "Compact stacking must reuse column 0 for every transition widget.",
        )

    def test_default_lays_transition_widgets_side_by_side(self) -> None:
        state = _spread_state(self.grid_size, self.subgrid_size)
        fake_st = FakeStreamlit(session_state=state)

        _render_spread(fake_st)

        column_calls = [
            call[1] for call in fake_st.calls if call[0] == "columns"
        ]
        self.assertIn(3, column_calls)
        placement = _transition_column_placement(fake_st)
        self.assertEqual(
            sorted(placement.values()),
            [0, 0, 1, 1, 2, 2],
            "The Original default keeps the transition columns indexed.",
        )


def _single_layer_spec() -> SpawnLayerSpec:
    return SpawnLayerSpec(
        layer_id=1,
        layer_key="1",
        layer_label="Layer one",
        agent_ids=("agent-1", "agent-2"),
        agent_types=("worker", "worker"),
    )


def _generation() -> SpawnGenerationResult:
    return SpawnGenerationResult(
        positions={"agent-1": [0, 0], "agent-2": [1, 0]},
        positions_by_layer={1: {"agent-1": [0, 0], "agent-2": [1, 0]}},
        occupancy={(0, 0): ("agent-1",), (1, 0): ("agent-2",)},
        required_cell_capacity=1,
        shape_cells_by_layer={},
        shape_agent_ids_by_layer={},
    )


def _allow_routing() -> MagicMock:
    return MagicMock(
        side_effect=lambda clicked, key, allowed=True: bool(clicked and allowed)
    )


class RenderSpawnDesignDelegationTests(unittest.TestCase):
    def test_generation_provider_and_preview_renderer_delegation(self) -> None:
        spec = _single_layer_spec()
        state = FakeSessionState()
        fake_st = FakeStreamlit(session_state=state)
        provider = MagicMock(return_value=_generation())
        preview_renderer = MagicMock()

        with patch.object(spawn_design, "st", fake_st), patch.object(
            spawn_design, "collect_spawn_layers", return_value=[spec]
        ), patch.object(
            spawn_design, "configuration_action_triggered", _allow_routing()
        ):
            result = spawn_design.render_spawn_design_section(
                layers=[],
                agent_descriptors={},
                grid_size=4,
                subgrid_size=2,
                cell_capacity=1,
                allow_unlock=True,
                layout="stacked",
                preview_renderer=preview_renderer,
                generation_provider=provider,
            )

        self.assertFalse(result.locked)
        provider.assert_called_once_with(
            layer_specs=[spec],
            configs=state["abm_spawn_layer_drafts"],
            grid_size=4,
            subgrid_size=2,
            cell_capacity=1,
        )
        preview_renderer.assert_called_once_with(
            generation=_generation_returned(provider),
            layer_specs=[spec],
            grid_size=4,
            subgrid_size=2,
            visible_layer_ids=[1],
            title="Layer 1 Spawn",
        )
        self.assertNotIn(
            "image",
            {call[0] for call in fake_st.calls},
            "The matplotlib PNG path must be replaced by the renderer.",
        )

    def test_lock_path_always_recomputes_native_generation(self) -> None:
        spec = _single_layer_spec()
        state = FakeSessionState()
        state["abm_spawn_saved_layer_configs"] = {"1": spawn_design.default_spawn_config()}
        fake_st = FakeStreamlit(
            session_state=state, button_values={"Lock Spawn Design": True}
        )
        provider = MagicMock(return_value=_generation())
        preview_renderer = MagicMock()
        native_generation = MagicMock(return_value=_generation())

        with patch.object(spawn_design, "st", fake_st), patch.object(
            spawn_design, "collect_spawn_layers", return_value=[spec]
        ), patch.object(
            spawn_design, "configuration_action_triggered", _allow_routing()
        ), patch.object(
            spawn_design, "_generation_for_state", native_generation
        ):
            result = spawn_design.render_spawn_design_section(
                layers=[],
                agent_descriptors={},
                grid_size=4,
                subgrid_size=2,
                cell_capacity=1,
                allow_unlock=True,
                layout="stacked",
                preview_renderer=preview_renderer,
                generation_provider=provider,
            )

        self.assertTrue(result.locked)
        self.assertTrue(result.just_locked)
        native_generation.assert_called_once_with(
            layer_specs=[spec],
            configs=state["abm_spawn_saved_layer_configs"],
            grid_size=4,
            subgrid_size=2,
            cell_capacity=1,
        )
        provider.assert_called_once_with(
            layer_specs=[spec],
            configs=state["abm_spawn_layer_drafts"],
            grid_size=4,
            subgrid_size=2,
            cell_capacity=1,
        )

    def test_default_preserves_native_generation_and_png(self) -> None:
        spec = _single_layer_spec()
        state = FakeSessionState()
        fake_st = FakeStreamlit(session_state=state)
        preview_figure = MagicMock()

        with patch.object(spawn_design, "st", fake_st), patch.object(
            spawn_design, "collect_spawn_layers", return_value=[spec]
        ), patch.object(
            spawn_design, "configuration_action_triggered", _allow_routing()
        ), patch.object(
            spawn_design,
            "render_spawn_preview",
            return_value=preview_figure,
        ) as render_preview, patch.object(
            spawn_design.plt, "close"
        ):
            spawn_design.render_spawn_design_section(
                layers=[],
                agent_descriptors={},
                grid_size=4,
                subgrid_size=2,
                cell_capacity=1,
                allow_unlock=True,
                layout="stacked",
            )

        render_preview.assert_called_once()
        self.assertEqual(
            render_preview.call_args.kwargs["grid_size"], 4
        )
        self.assertIn(
            "image",
            {call[0] for call in fake_st.calls},
            "The Original default must construct and show the PNG preview.",
        )


def _generation_returned(provider: MagicMock) -> SpawnGenerationResult:
    return provider.return_value


class GridGeometryValidationTests(unittest.TestCase):
    """``validate_geometry`` gates the lock on exact divisibility only."""

    def _render_lock(self, pair, fake_st, **kwargs):
        spawn_reset = MagicMock()
        manual_reset = MagicMock()
        spread_reset = MagicMock()
        issue = MagicMock()
        with patch.object(grid_design, "st", fake_st), patch.object(
            grid_design, "render_issue", issue
        ), patch.object(grid_design, "request_configuration_refresh"), patch.object(
            grid_design, "_reset_manual_abm_state", manual_reset
        ), patch.object(
            grid_design, "_reset_spread_abm_state", spread_reset
        ), patch.object(
            spawn_design, "reset_spawn_design_state", spawn_reset
        ):
            grid_design._render_grid_lock_controls(
                pair, "Bushfires", **kwargs
            )
        return issue, spawn_reset, manual_reset, spread_reset

    def test_validate_geometry_refuses_indivisible_lock_with_guidance(self) -> None:
        state = FakeSessionState()
        state["grid_lock"] = False
        fake_st = FakeStreamlit(
            session_state=state, button_values={"Lock grid size": True}
        )

        issue, spawn_reset, manual_reset, spread_reset = self._render_lock(
            (10, 4), fake_st, validate_geometry=True
        )

        self.assertFalse(state["grid_lock"], "10 x 4 must leave the existing unlocked state unchanged.")
        self.assertNotIn("locked_grid_size", state)
        issue.assert_called_once()
        guidance = issue.call_args.args[2]
        self.assertIn("10 x 4", guidance)
        self.assertIn("divides the grid side exactly", guidance)
        spawn_reset.assert_not_called()
        manual_reset.assert_not_called()
        spread_reset.assert_not_called()

    def test_validate_geometry_allows_divisible_lock(self) -> None:
        state = FakeSessionState()
        state["grid_lock"] = False
        fake_st = FakeStreamlit(
            session_state=state, button_values={"Lock grid size": True}
        )

        issue, spawn_reset, manual_reset, spread_reset = self._render_lock(
            (12, 4), fake_st, validate_geometry=True
        )

        self.assertIs(state["grid_lock"], True)
        self.assertEqual(state["locked_grid_size"], 12)
        self.assertEqual(state["locked_subgrid_size"], 4)
        issue.assert_not_called()
        spawn_reset.assert_called_once_with(state)
        manual_reset.assert_called_once_with()
        spread_reset.assert_called_once_with()

    def test_original_default_keeps_legacy_indivisible_lock(self) -> None:
        state = FakeSessionState()
        state["grid_lock"] = False
        fake_st = FakeStreamlit(
            session_state=state, button_values={"Lock grid size": True}
        )

        issue, *_ = self._render_lock((10, 4), fake_st)

        self.assertIs(
            state["grid_lock"],
            True,
            "The Original default must keep locking 10 x 4 unchanged.",
        )
        self.assertEqual(state["locked_grid_size"], 10)
        self.assertEqual(state["locked_subgrid_size"], 4)
        issue.assert_not_called()


class ParametersCardGeometryForwardingTests(unittest.TestCase):
    def test_forwards_validate_geometry_to_grid_lock_controls(self) -> None:
        for flag in (True, False):
            state = FakeSessionState()
            state["grid_lock"] = False
            state["abm_design_locked"] = False
            state["abm_authoring_mode"] = "manual"
            state["grid_subgrid_size"] = (12, 4)
            fake_st = FakeStreamlit(session_state=state)
            lock_controls = MagicMock()

            with patch.object(grid_design, "st", fake_st), patch.object(
                grid_design, "_render_grid_lock_controls", lock_controls
            ):
                grid_design._render_abm_parameters_card(validate_geometry=flag)

            lock_controls.assert_called_once_with(
                (12, 4),
                "Bushfires",
                configuration_fragment_key=None,
                validate_geometry=flag,
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


class CallbackGenerationTests(unittest.TestCase):
    def test_old_context_cannot_remove_a_new_final_point_or_clear_replacement_seeds(self):
        state=_manual_runtime_state()
        fake=FakeStreamlit(session_state=state)
        with patch.object(view,'st',fake), patch.object(grid_design,'remove_last_dp') as remove:
            context=view._authoring_context(state)
            state['decision_points'].append({'id':'new-final','name':'New final'})
            view._remove_dp(disabled=False,context=context)
            remove.assert_not_called()
            context=view._authoring_context(state)
            state['active_simulation_project_id']='replacement'
            state['spread_abm_seed_state']={1:True}
            view._clear_seeds(total_subgrids=9,disabled=False,context=context)
            self.assertEqual(state['spread_abm_seed_state'],{1:True})

    def test_same_tile_count_different_geometry_is_stale(self):
        state=_manual_runtime_state()
        fake=FakeStreamlit(session_state=state)
        with patch.object(view,'st',fake):
            context=view._authoring_context(state)
            state['locked_grid_size']=18
            state['locked_subgrid_size']=6
            self.assertTrue(view._authoring_consumption_blocked(False,context=context))
