from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
import random
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs import cluster_profile_csv as cpc
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.interface_designs.cluster_profile_csv import (
    ClusterProfileCsvError,
    ClusterProfileImportReceipt,
    assign_cluster_profiles,
    build_cluster_profile_import_receipt,
    example_cluster_profile_csv,
    parse_cluster_profile_csv,
    profile_column_types,
)
from simulation_engine.shared.pre_simulation_project_reader import PROJECT_ROOT_ENV


INTERFACE_PATH = (
    Path(__file__).resolve().parents[1]
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)
IMPORT_EVENTS_KEY = "element_settings_cluster_profile_import_events"
IMPORT_RECEIPTS_KEY = "element_settings_cluster_profile_import_receipts"
FEEDBACK_QUEUE_KEY = "element_settings_feedback_queue"
TOPOLOGY_STATE_KEY = "interface_plotly_topology_state"
VALID_CSV = (
    "age,income,employment_status,risk_tolerance,is_manager\n"
    "34,72000,full_time,0.65,false\n"
    "51,95000,full_time,0.35,true\n"
    "26,41000,part_time,0.80,false\n"
)


def _csv(content: str) -> bytes:
    return content.encode("utf-8")


class ParseClusterProfileCsvTests(unittest.TestCase):
    def test_example_file_parses_with_typed_values(self) -> None:
        profiles = parse_cluster_profile_csv(
            _csv(example_cluster_profile_csv())
        )
        self.assertEqual(len(profiles), 3)
        self.assertEqual(
            profiles[0],
            {
                "age": 34,
                "income": 72000,
                "employment_status": "full_time",
                "risk_tolerance": 0.65,
                "is_manager": False,
            },
        )
        self.assertIsInstance(profiles[0]["age"], int)
        self.assertIsInstance(profiles[0]["risk_tolerance"], float)
        self.assertIsInstance(profiles[0]["is_manager"], bool)
        self.assertIs(profiles[2]["is_manager"], False)
        self.assertEqual(profiles[1]["is_manager"], True)

    def test_utf8_bom_is_accepted(self) -> None:
        content = "age,name\n34,Ana\n".encode("utf-8-sig")
        profiles = parse_cluster_profile_csv(content)
        self.assertEqual(profiles, [{"age": 34, "name": "Ana"}])

    def test_quoted_commas_escaped_quotes_and_multiline_text(self) -> None:
        content = (
            "label,notes\n"
            '"said ""hi""","one cell"\n'
            '"multi","line one\nline two"\n'
        )
        profiles = parse_cluster_profile_csv(_csv(content))
        self.assertEqual(profiles[0]["label"], 'said "hi"')
        self.assertEqual(profiles[1]["notes"], "line one\nline two")

    def test_unicode_headers_and_values(self) -> None:
        content = "ålder,größe\n34,größ\n"
        profiles = parse_cluster_profile_csv(_csv(content))
        self.assertEqual(profiles, [{"ålder": 34, "größe": "größ"}])

    def test_json_string_forces_text_interpretation(self) -> None:
        # The CSV layer unquotes ordinary quoted cells, so forcing text
        # requires a quoted JSON string: ""34"" in the raw file.
        profiles = parse_cluster_profile_csv(
            _csv('code,label\n"""34""","x"\n')
        )
        self.assertEqual(profiles[0]["code"], "34")
        self.assertIsInstance(profiles[0]["code"], str)

    def test_leading_zero_values_stay_text(self) -> None:
        profiles = parse_cluster_profile_csv(_csv("code\n00123\n"))
        self.assertEqual(profiles[0]["code"], "00123")
        self.assertIsInstance(profiles[0]["code"], str)

    def test_empty_and_whitespace_cells_become_null(self) -> None:
        content = "a,b,c\n1,,   \n"
        profiles = parse_cluster_profile_csv(_csv(content))
        self.assertEqual(profiles[0], {"a": 1, "b": None, "c": None})

    def test_null_keyword_is_case_insensitive(self) -> None:
        profiles = parse_cluster_profile_csv(_csv("a,b\nNULL,null\n"))
        self.assertEqual(profiles[0], {"a": None, "b": None})

    def test_boolean_keywords_are_case_insensitive(self) -> None:
        profiles = parse_cluster_profile_csv(_csv("a,b,c\nTRUE,False,tRuE\n"))
        self.assertEqual(
            profiles[0], {"a": True, "b": False, "c": True}
        )

    def test_scientific_notation_number(self) -> None:
        profiles = parse_cluster_profile_csv(_csv("v\n1e3\n"))
        self.assertEqual(profiles[0]["v"], 1000.0)

    def test_json_arrays_and_objects_decode(self) -> None:
        content = 'tags,meta\n"[1, 2]","{""k"": ""v""}"\n'
        profiles = parse_cluster_profile_csv(_csv(content))
        self.assertEqual(profiles[0]["tags"], [1, 2])
        self.assertEqual(profiles[0]["meta"], {"k": "v"})

    def test_na_style_text_is_not_missing_data(self) -> None:
        profiles = parse_cluster_profile_csv(_csv("a\nNA\n"))
        self.assertEqual(profiles[0]["a"], "NA")

    def test_header_whitespace_is_normalized(self) -> None:
        profiles = parse_cluster_profile_csv(_csv("  first   name ,age\nA,1\n"))
        self.assertEqual(profiles[0], {"first name": "A", "age": 1})

    def test_physically_blank_lines_are_ignored(self) -> None:
        content = "a,b\n\n1,x\n\n\n2,y\n"
        profiles = parse_cluster_profile_csv(_csv(content))
        self.assertEqual(
            profiles, [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
        )

    def test_empty_file_is_rejected(self) -> None:
        with self.assertRaises(ClusterProfileCsvError):
            parse_cluster_profile_csv(b"")

    def test_header_only_file_is_rejected(self) -> None:
        with self.assertRaises(ClusterProfileCsvError):
            parse_cluster_profile_csv(_csv("a,b,c\n"))

    def test_duplicate_headers_after_normalization_are_rejected(self) -> None:
        with self.assertRaises(ClusterProfileCsvError) as ctx:
            parse_cluster_profile_csv(_csv("Age, age ,AGE\n1,2,3\n"))
        self.assertIn("Duplicate column name", str(ctx.exception))

    def test_duplicate_headers_case_folded_are_rejected(self) -> None:
        with self.assertRaises(ClusterProfileCsvError):
            parse_cluster_profile_csv(_csv("risk,RISK\n0.1,0.2\n"))

    def test_blank_header_is_rejected(self) -> None:
        with self.assertRaises(ClusterProfileCsvError) as ctx:
            parse_cluster_profile_csv(_csv("a,,b\n1,2,3\n"))
        self.assertIn("cannot be blank", str(ctx.exception))

    def test_ragged_short_row_is_rejected_with_line(self) -> None:
        with self.assertRaises(ClusterProfileCsvError) as ctx:
            parse_cluster_profile_csv(_csv("a,b,c\n1,2,3\n4,5\n"))
        self.assertEqual(ctx.exception.line, 3)
        self.assertIn("3 columns", str(ctx.exception))

    def test_ragged_long_row_is_rejected(self) -> None:
        with self.assertRaises(ClusterProfileCsvError):
            parse_cluster_profile_csv(_csv("a,b\n1,2,3\n"))

    def test_invalid_encoding_is_rejected(self) -> None:
        with self.assertRaises(ClusterProfileCsvError) as ctx:
            parse_cluster_profile_csv(b"a,b\n\xff\xfe,2\n")
        self.assertIn("UTF-8", str(ctx.exception))

    def test_malformed_csv_is_rejected(self) -> None:
        with self.assertRaises(ClusterProfileCsvError):
            parse_cluster_profile_csv(_csv('a,b\n"unterminated,2\n'))

    def test_non_finite_numbers_are_rejected(self) -> None:
        for cell in ("NaN", "Infinity", "-Infinity", "1e400", "-1e999"):
            with self.subTest(cell=cell):
                with self.assertRaises(ClusterProfileCsvError):
                    parse_cluster_profile_csv(_csv(f"v\n{cell}\n"))

    def test_lowercase_nan_is_ordinary_text(self) -> None:
        profiles = parse_cluster_profile_csv(_csv("v\nnan\n"))
        self.assertEqual(profiles[0]["v"], "nan")

    def test_column_types_surface_mixed_columns(self) -> None:
        content = "a,b\n1,x\n0.5,y\ntext,z\n"
        profiles = parse_cluster_profile_csv(_csv(content))
        types = profile_column_types(profiles)
        self.assertEqual(types["a"], ("Integer", "Decimal", "Text"))
        self.assertEqual(types["b"], ("Text",))


class AssignClusterProfilesTests(unittest.TestCase):
    def test_more_rows_than_children_uses_distinct_rows(self) -> None:
        profiles = [{"v": i} for i in range(8)]
        child_ids = [f"agent-{i}" for i in range(5)]
        assignments = assign_cluster_profiles(
            profiles, child_ids, rng=random.Random(7)
        )
        self.assertEqual(len(assignments), 5)
        self.assertEqual(
            sorted(a.child_id for a in assignments),
            sorted(child_ids),
        )
        source_rows = [a.source_row for a in assignments]
        self.assertEqual(len(set(source_rows)), 5)
        self.assertEqual(
            [a.profile["v"] for a in assignments],
            [profiles[row - 1]["v"] for row in source_rows],
        )

    def test_fewer_rows_uses_every_row_before_repeats(self) -> None:
        profiles = [{"v": i} for i in range(3)]
        child_ids = [f"agent-{i}" for i in range(5)]
        assignments = assign_cluster_profiles(
            profiles, child_ids, rng=random.Random(3)
        )
        source_rows = [a.source_row for a in assignments]
        self.assertEqual(len(source_rows), 5)
        self.assertEqual(set(source_rows), {1, 2, 3})
        self.assertEqual(len(set(source_rows)), 3)

    def test_equal_rows_and_children_uses_every_row_once(self) -> None:
        profiles = [{"v": i} for i in range(4)]
        child_ids = [f"agent-{i}" for i in range(4)]
        assignments = assign_cluster_profiles(
            profiles, child_ids, rng=random.Random(11)
        )
        self.assertEqual(
            sorted(a.source_row for a in assignments), [1, 2, 3, 4]
        )

    def test_assignments_pair_with_sorted_child_ids(self) -> None:
        profiles = [{"v": 1}, {"v": 2}]
        assignments = assign_cluster_profiles(
            profiles, ["agent-b", "agent-a"], rng=random.Random(1)
        )
        self.assertEqual(
            [a.child_id for a in assignments], ["agent-a", "agent-b"]
        )

    def test_repeated_profiles_have_independent_nested_objects(self) -> None:
        profiles = [{"tags": {"nested": ["x"]}}]
        assignments = assign_cluster_profiles(
            profiles,
            ["agent-1", "agent-2"],
            rng=random.Random(0),
        )
        first, second = assignments
        first.profile["tags"]["nested"].append("y")
        self.assertEqual(second.profile["tags"]["nested"], ["x"])
        self.assertIsNot(first.profile, profiles[0])

    def test_identical_rows_are_separate_records(self) -> None:
        profiles = [{"v": 1}, {"v": 1}, {"v": 1}]
        assignments = assign_cluster_profiles(
            profiles,
            ["agent-1", "agent-2", "agent-3"],
            rng=random.Random(2),
        )
        self.assertEqual(
            sorted(a.source_row for a in assignments), [1, 2, 3]
        )

    def test_seed_makes_assignment_deterministic(self) -> None:
        profiles = [{"v": i} for i in range(6)]
        child_ids = [f"agent-{i}" for i in range(4)]
        first = assign_cluster_profiles(
            profiles, child_ids, rng=random.Random(42)
        )
        second = assign_cluster_profiles(
            profiles, child_ids, rng=random.Random(42)
        )
        self.assertEqual(first, second)

    def test_empty_child_ids_rejected(self) -> None:
        with self.assertRaises(ValueError):
            assign_cluster_profiles([{"v": 1}], [], rng=random.Random(0))

    def test_empty_profiles_rejected(self) -> None:
        with self.assertRaises(ValueError):
            assign_cluster_profiles([], ["agent-1"], rng=random.Random(0))

    def test_global_random_module_not_consumed(self) -> None:
        state = random.getstate()
        assign_cluster_profiles(
            [{"v": 1}],
            ["agent-1", "agent-2", "agent-3"],
            rng=random.Random(5),
        )
        self.assertEqual(random.getstate(), state)


class ReceiptTests(unittest.TestCase):
    def test_receipt_summarizes_counts(self) -> None:
        profiles = [{"v": 1}, {"v": 2}, {"v": 3}]
        assignments = assign_cluster_profiles(
            profiles,
            [f"agent-{i}" for i in range(5)],
            rng=random.Random(9),
        )
        receipt = build_cluster_profile_import_receipt(
            event_id="evt-1",
            filename="profiles.csv",
            profiles=profiles,
            assignments=assignments,
        )
        self.assertEqual(receipt.source_row_count, 3)
        self.assertEqual(receipt.child_count, 5)
        self.assertEqual(receipt.distinct_rows_used, 3)
        self.assertEqual(receipt.repeated_assignments, 2)
        self.assertIn(
            "Profiles imported for 5 child agents from 3 CSV rows.",
            receipt.summary_text,
        )
        self.assertIn(
            "2 additional assignments reused source rows.",
            receipt.summary_text,
        )

    def test_receipt_without_repeats_omits_reuse_sentence(self) -> None:
        profiles = [{"v": 1}, {"v": 2}]
        assignments = assign_cluster_profiles(
            profiles, ["agent-1", "agent-2"], rng=random.Random(4)
        )
        receipt = build_cluster_profile_import_receipt(
            event_id="evt-2",
            filename="p.csv",
            profiles=profiles,
            assignments=assignments,
        )
        self.assertEqual(receipt.repeated_assignments, 0)
        self.assertTrue(receipt.summary_text.endswith("2 CSV rows."))


def _ss_get(app: AppTest, key: str, default: Any = None) -> Any:
    return app.session_state[key] if key in app.session_state else default


def _ss_pop(app: AppTest, key: str) -> None:
    if key in app.session_state:
        del app.session_state[key]


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


class ClusterProfileImportAppTests(unittest.TestCase):
    """End-to-end upload-event behaviour through the real interface app."""

    def _fresh_app(self) -> AppTest:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        temp_root = Path(temp_dir.name)
        patcher = patch.dict(
            os.environ,
            {
                PROJECT_ROOT_ENV: str(temp_root / "projects"),
                "SIMULATION_ARTIFACT_RUNTIME_ROOT": str(temp_root / "artifacts"),
                "MPLCONFIGDIR": str(temp_root / "matplotlib"),
            },
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        app = AppTest.from_file(str(INTERFACE_PATH), default_timeout=60)
        app.session_state["_simulation_dashboard_layout_override"] = "Original"
        return app.run(timeout=60)

    def _build_cluster(self, child_count: int = 5) -> tuple[AppTest, str]:
        app = self._fresh_app()
        _button(app, "Add Layer").click().run(timeout=60)
        app.number_input(
            key="interface_plotly_topology_cluster_agent_count"
        ).set_value(child_count).run(timeout=60)
        _button(app, "Add Agent Cluster").click().run(timeout=60)
        state = app.session_state[TOPOLOGY_STATE_KEY]
        cluster_id = next(
            str(node.id)
            for node in state.layer_[0].nodes
            if pte.node_kind(node) == pte.NODE_CLUSTER
        )
        return app, cluster_id

    @staticmethod
    def _child_ids(app: AppTest, cluster_id: str) -> list[str]:
        state = app.session_state[TOPOLOGY_STATE_KEY]
        return sorted(
            child.id
            for child in pte.child_agents_for_cluster(state, cluster_id)
        )

    def _select_element(self, app: AppTest, element_id: str) -> None:
        # Select through the real picker widget: after an import-triggered
        # rerun, AppTest drops between-run session-state writes, but widget
        # interactions still drive the app's own selection synchronization.
        picker = app.selectbox(key="element_settings_element_picker")
        if element_id.startswith("cluster-"):
            wanted = next(
                option
                for option in picker.options
                if "/ Cluster /" in str(option)
            )
        else:
            label = f"Agent {element_id.removeprefix('agent-')}"
            wanted = next(
                option
                for option in picker.options
                if "/ Agent /" in str(option) and label in str(option)
            )
        picker.select(wanted).run(timeout=60)
        # Design mounts the cluster uploader (which creates its run ID)
        # and the child card registry. Runtime is the initial view.
        view = app.selectbox(key=f"element_settings_view_{element_id}")
        if view.value != "design":
            view.select("design").run(timeout=60)

    @staticmethod
    def _enqueue_import(
        app: AppTest,
        cluster_id: str,
        content: str,
        *,
        event_id: str = "test-event",
    ) -> None:
        assert app.session_state["active_run_id"], "Open Design before uploading"
        events = _ss_get(app, IMPORT_EVENTS_KEY) or {}
        events[f"{event_id}"] = {
            "event_id": event_id,
            "cluster_id": str(cluster_id),
            "filename": "profiles.csv",
            "content": content.encode("utf-8"),
            "run_id": app.session_state["active_run_id"],
        }
        app.session_state[IMPORT_EVENTS_KEY] = events

    @staticmethod
    def _profiles_by_store(app: AppTest, child_ids: list[str]) -> dict[str, Any]:
        state = app.session_state[TOPOLOGY_STATE_KEY]
        legacy_layer = app.session_state["layer_"][0]
        canonical_layer = state.layer_[0]
        return {
            "canonical_descriptors": {
                child: deepcopy(
                    (state.agent_descriptors.get(child, {}) or {}).get("profile")
                )
                for child in child_ids
            },
            "canonical_forms": {
                child: deepcopy(
                    (canonical_layer.node_form.get(child, {}) or {}).get("profile")
                )
                for child in child_ids
            },
            "legacy_descriptors": {
                child: deepcopy(
                    (app.session_state["agent_descriptors"].get(child, {}) or {}).get(
                        "profile"
                    )
                )
                for child in child_ids
            },
            "legacy_forms": {
                child: deepcopy(
                    (legacy_layer.node_form.get(child, {}) or {}).get("profile")
                )
                for child in child_ids
            },
        }

    @contextmanager
    def _capture_receipts(
        self,
    ) -> Iterator[list[ClusterProfileImportReceipt]]:
        """Record every receipt the app builds during an AppTest run.

        AppTest may drop session-state keys first written during runs that
        end with a fragment-raised st.rerun(), so successful imports are
        asserted through this capture rather than the session-state store.
        """

        captured: list[ClusterProfileImportReceipt] = []
        original = cpc.build_cluster_profile_import_receipt

        def recording_build(*, event_id, filename, profiles, assignments):
            receipt = original(
                event_id=event_id,
                filename=filename,
                profiles=profiles,
                assignments=assignments,
            )
            captured.append(receipt)
            return receipt

        with patch.object(
            cpc, "build_cluster_profile_import_receipt", recording_build
        ):
            yield captured

    def _select_cluster_and_import(
        self,
        app: AppTest,
        cluster_id: str,
        content: str = VALID_CSV,
        *,
        event_id: str = "test-event",
    ) -> ClusterProfileImportReceipt:
        self._select_element(app, cluster_id)
        self._enqueue_import(app, cluster_id, content, event_id=event_id)
        with self._capture_receipts() as captured:
            app.run(timeout=60)
        self.assertEqual(len(captured), 1, "expected exactly one import receipt")
        self.assertEqual(list(app.exception), [])
        self.assertEqual(_ss_get(app, IMPORT_RECEIPTS_KEY)[cluster_id], captured[0])
        self.assertEqual([toast.value for toast in app.toast], [captured[0].summary_text])
        return captured[0]

    def test_valid_import_updates_every_representation(self) -> None:
        app, cluster_id = self._build_cluster(child_count=5)
        child_ids = self._child_ids(app, cluster_id)

        receipt = self._select_cluster_and_import(app, cluster_id)

        stores = self._profiles_by_store(app, child_ids)
        assigned = {
            assignment.child_id: assignment.profile
            for assignment in receipt.assignments
        }
        self.assertEqual(sorted(assigned), child_ids)
        for store_name, store in stores.items():
            self.assertEqual(
                store,
                assigned,
                f"{store_name} disagrees with the assigned profiles",
            )
        self.assertEqual(receipt.source_row_count, 3)
        self.assertEqual(receipt.child_count, 5)
        self.assertEqual(receipt.distinct_rows_used, 3)
        self.assertEqual(receipt.repeated_assignments, 2)
        for profile in assigned.values():
            self.assertEqual(
                sorted(profile),
                [
                    "age",
                    "employment_status",
                    "income",
                    "is_manager",
                    "risk_tolerance",
                ],
            )
        self.assertIsInstance(assigned[child_ids[0]]["age"], int)
        self.assertIsInstance(assigned[child_ids[0]]["risk_tolerance"], float)
        self.assertIsInstance(assigned[child_ids[0]]["is_manager"], bool)
        # Import succeeds without any authored child prompts.
        self.assertFalse(
            any(
                (app.session_state["agent_descriptors"].get(child, {}) or {}).get(
                    "agent_prompt_design"
                )
                for child in child_ids
            )
        )
        # The pending event was consumed exactly once and the success toast
        # queue never repeats on later reruns.
        self.assertEqual(_ss_get(app, IMPORT_EVENTS_KEY), {})
        self.assertNotIn(FEEDBACK_QUEUE_KEY, app.session_state)
        app.run(timeout=60)
        self.assertNotIn(FEEDBACK_QUEUE_KEY, app.session_state)
        self.assertEqual(list(app.exception), [])

    def test_invalid_csv_changes_no_profiles_or_drafts(self) -> None:
        app, cluster_id = self._build_cluster()
        child_ids = self._child_ids(app, cluster_id)
        self._select_element(app, cluster_id)
        app.run(timeout=60)
        before = self._profiles_by_store(app, child_ids)
        registry_before = deepcopy(
            _ss_get(app, esc.CARD_STATE_REGISTRY_KEY)
        )
        revision_before = app.session_state[TOPOLOGY_STATE_KEY].render_revision

        self._enqueue_import(app, cluster_id, "a,b\n1\n")
        with self._capture_receipts() as captured:
            app.run(timeout=60)

        self.assertEqual(captured, [])
        self.assertEqual(
            self._profiles_by_store(app, child_ids), before
        )
        self.assertEqual(
            _ss_get(app, esc.CARD_STATE_REGISTRY_KEY), registry_before
        )
        self.assertEqual(
            app.session_state[TOPOLOGY_STATE_KEY].render_revision, revision_before
        )
        self.assertNotIn(FEEDBACK_QUEUE_KEY, app.session_state)
        self.assertEqual(_ss_get(app, IMPORT_EVENTS_KEY), {})
        self.assertEqual(list(app.exception), [])

    def test_injected_rebase_failure_rolls_back_profiles_and_drafts(self) -> None:
        app, cluster_id = self._build_cluster()
        child_ids = self._child_ids(app, cluster_id)
        self._select_element(app, cluster_id)
        app.run(timeout=60)
        before = self._profiles_by_store(app, child_ids)
        registry_before = deepcopy(
            _ss_get(app, esc.CARD_STATE_REGISTRY_KEY)
        )
        revision_before = app.session_state[TOPOLOGY_STATE_KEY].render_revision

        self._enqueue_import(app, cluster_id, VALID_CSV)
        with self._capture_receipts() as captured, patch.object(
            esc,
            "rebase_agent_profile_state",
            side_effect=RuntimeError("injected rebase failure"),
        ):
            app.run(timeout=60)

        self.assertEqual(captured, [])
        self.assertEqual(self._profiles_by_store(app, child_ids), before)
        self.assertEqual(
            _ss_get(app, esc.CARD_STATE_REGISTRY_KEY), registry_before
        )
        self.assertEqual(
            app.session_state[TOPOLOGY_STATE_KEY].render_revision, revision_before
        )
        self.assertNotIn(FEEDBACK_QUEUE_KEY, app.session_state)
        self.assertEqual(list(app.exception), [])

    def test_locked_network_target_cannot_be_mutated(self) -> None:
        app, cluster_id = self._build_cluster()
        child_ids = self._child_ids(app, cluster_id)
        self._select_element(app, cluster_id)
        app.run(timeout=60)
        before = self._profiles_by_store(app, child_ids)

        # The active-simulation guard shares this check's shape; the app
        # recomputes simulation_headless_project_active from its real worker
        # each run, so it cannot be simulated meaningfully in AppTest.
        app.session_state["is_network_locked"] = True
        self._enqueue_import(app, cluster_id, VALID_CSV, event_id="locked-event")
        with self._capture_receipts() as captured:
            app.run(timeout=60)
        self.assertEqual(captured, [])
        self.assertEqual(self._profiles_by_store(app, child_ids), before)
        self.assertEqual(list(app.exception), [])

    def test_deleted_and_non_cluster_targets_are_rejected(self) -> None:
        app, cluster_id = self._build_cluster()
        child_ids = self._child_ids(app, cluster_id)
        self._select_element(app, cluster_id)
        app.run(timeout=60)
        before = self._profiles_by_store(app, child_ids)

        # Deleted cluster: the head no longer exists in canonical state.
        self._enqueue_import(
            app, "cluster-deleted", VALID_CSV, event_id="gone-event"
        )
        with self._capture_receipts() as captured:
            app.run(timeout=60)
        self.assertEqual(captured, [])

        # Non-cluster target: an Agent id cannot receive cluster imports.
        self._enqueue_import(
            app, child_ids[0], VALID_CSV, event_id="agent-event"
        )
        with self._capture_receipts() as captured:
            app.run(timeout=60)
        self.assertEqual(captured, [])
        self.assertEqual(self._profiles_by_store(app, child_ids), before)
        self.assertNotIn(FEEDBACK_QUEUE_KEY, app.session_state)
        self.assertEqual(list(app.exception), [])

    def test_navigation_and_reruns_never_reimport(self) -> None:
        app, cluster_id = self._build_cluster(child_count=5)
        child_ids = self._child_ids(app, cluster_id)
        receipt = self._select_cluster_and_import(app, cluster_id)
        profiles_after_import = self._profiles_by_store(app, child_ids)
        revision = app.session_state[TOPOLOGY_STATE_KEY].render_revision

        with self._capture_receipts() as captured:
            app.run(timeout=60)
            app.run(timeout=60)
            self._select_element(app, child_ids[0])
            self._select_element(app, cluster_id)
            app.selectbox(
                key=f"element_settings_view_{cluster_id}"
            ).select("runtime_settings").run(timeout=60)
            app.selectbox(
                key=f"element_settings_view_{cluster_id}"
            ).select("design").run(timeout=60)

        self.assertEqual(captured, [])
        self.assertEqual(
            self._profiles_by_store(app, child_ids), profiles_after_import
        )
        self.assertEqual(
            app.session_state[TOPOLOGY_STATE_KEY].render_revision, revision
        )
        self.assertNotIn(FEEDBACK_QUEUE_KEY, app.session_state)
        self.assertEqual(list(app.exception), [])
        self.assertEqual(receipt.event_id, "test-event")

    def test_dirty_child_panel_receives_import_and_keeps_unrelated_drafts(self) -> None:
        app, cluster_id = self._build_cluster(child_count=5)
        child_ids = self._child_ids(app, cluster_id)
        target_child = child_ids[0]

        self._select_element(app, target_child)
        app.run(timeout=60)
        registry = app.session_state[esc.CARD_STATE_REGISTRY_KEY]
        child_state = registry[target_child]
        child_state["responder_instructions"] = "Unsaved behaviour draft."
        child_state["profile_rows"] = [
            {
                "row_id": "profile-1",
                "name": "legacy_variable",
                "value_type": "text",
                "value": "unsaved profile edit",
            }
        ]
        child_state["advanced_profile_json"] = '{"legacy_variable": "old"}'
        child_state["profile_advanced_active"] = True
        child_state["dirty"] = True

        receipt = self._select_cluster_and_import(app, cluster_id)

        child_state = app.session_state[esc.CARD_STATE_REGISTRY_KEY][target_child]
        imported_profile = dict(
            next(
                a.profile
                for a in receipt.assignments
                if a.child_id == target_child
            )
        )
        self.assertEqual(
            esc.profile_from_cards(child_state["profile_rows"]),
            imported_profile,
        )
        self.assertEqual(
            child_state["responder_instructions"], "Unsaved behaviour draft."
        )
        self.assertTrue(child_state["dirty"])
        self.assertEqual(
            child_state["advanced_profile_json"],
            json.dumps(imported_profile, ensure_ascii=False, indent=2),
        )

        # First navigation after import still shows the imported values.
        self._select_element(app, target_child)
        child_state = app.session_state[esc.CARD_STATE_REGISTRY_KEY][target_child]
        self.assertEqual(
            esc.profile_from_cards(child_state["profile_rows"]),
            imported_profile,
        )
        self.assertEqual(
            child_state["responder_instructions"], "Unsaved behaviour draft."
        )
        self.assertEqual(list(app.exception), [])

    def test_clean_child_panel_initializes_from_imported_profile(self) -> None:
        app, cluster_id = self._build_cluster(child_count=5)
        child_ids = self._child_ids(app, cluster_id)

        receipt = self._select_cluster_and_import(app, cluster_id)
        self.assertNotIn(
            child_ids[0], _ss_get(app, esc.CARD_STATE_REGISTRY_KEY) or {}
        )

        self._select_element(app, child_ids[0])
        child_state = app.session_state[esc.CARD_STATE_REGISTRY_KEY][child_ids[0]]
        imported_profile = dict(
            next(
                a.profile
                for a in receipt.assignments
                if a.child_id == child_ids[0]
            )
        )
        self.assertFalse(child_state["dirty"])
        self.assertEqual(
            esc.profile_from_cards(child_state["profile_rows"]),
            imported_profile,
        )
        self.assertEqual(list(app.exception), [])

    def test_manual_child_edits_survive_returning_to_cluster(self) -> None:
        app, cluster_id = self._build_cluster(child_count=5)
        child_ids = self._child_ids(app, cluster_id)

        self._select_cluster_and_import(app, cluster_id)
        self._select_element(app, child_ids[0])
        child_state = app.session_state[esc.CARD_STATE_REGISTRY_KEY][child_ids[0]]
        manual_value = (
            999
            if isinstance(child_state["profile_rows"][0]["value"], int)
            else "manual"
        )
        child_state["profile_rows"][0]["value"] = manual_value
        child_state["dirty"] = True

        self._select_element(app, cluster_id)
        self._select_element(app, child_ids[0])

        child_state = app.session_state[esc.CARD_STATE_REGISTRY_KEY][child_ids[0]]
        self.assertEqual(child_state["profile_rows"][0]["value"], manual_value)
        self.assertTrue(child_state["dirty"])
        self.assertEqual(list(app.exception), [])

    def test_removing_attachment_state_does_not_undo_import(self) -> None:
        app, cluster_id = self._build_cluster(child_count=5)
        child_ids = self._child_ids(app, cluster_id)
        self._select_cluster_and_import(app, cluster_id)
        profiles_after_import = self._profiles_by_store(app, child_ids)

        _ss_pop(app, f"element_settings_cluster_profile_uploader_{app.session_state['active_run_id']}_{cluster_id}")
        with self._capture_receipts() as captured:
            app.run(timeout=60)

        self.assertEqual(captured, [])
        self.assertEqual(
            self._profiles_by_store(app, child_ids), profiles_after_import
        )
        self.assertEqual(list(app.exception), [])

    def test_reattaching_creates_one_new_intentional_import(self) -> None:
        app, cluster_id = self._build_cluster(child_count=5)
        child_ids = self._child_ids(app, cluster_id)
        first = self._select_cluster_and_import(app, cluster_id, event_id="first")
        self.assertEqual(
            sorted(a.child_id for a in first.assignments), child_ids
        )

        second = self._select_cluster_and_import(
            app, cluster_id, event_id="second"
        )

        self.assertNotEqual(first.event_id, second.event_id)
        self.assertEqual(
            sorted(a.child_id for a in second.assignments), child_ids
        )
        self.assertEqual(list(app.exception), [])

    def test_settings_save_after_import_keeps_imported_profile(self) -> None:
        app, cluster_id = self._build_cluster(child_count=5)
        child_ids = self._child_ids(app, cluster_id)
        self._select_cluster_and_import(app, cluster_id)
        imported = self._profiles_by_store(app, child_ids)

        self._select_element(app, child_ids[0])
        role_input = next(
            field
            for field in app.text_input
            if field.label == "Agent role"
        )
        role_input.set_value("worker").run(timeout=60)
        _button(app, "Save identity").click().run(timeout=60)
        app.selectbox(
            key=f"element_settings_view_{child_ids[0]}"
        ).select("runtime_settings").run(timeout=60)
        _button(app, "Save agent settings").click().run(timeout=60)

        after = self._profiles_by_store(app, child_ids)
        self.assertEqual(after, imported)
        self.assertEqual(
            app.session_state["agent_descriptors"][child_ids[0]].get("agent_type"),
            "worker",
        )
        self.assertEqual(list(app.exception), [])

    def test_artifact_payload_retains_assigned_profiles_without_csv(self) -> None:
        from simulation_engine.interface_designs.artifact_adapter import (
            sanitize_artifact_value,
        )

        app, cluster_id = self._build_cluster(child_count=5)
        child_ids = self._child_ids(app, cluster_id)
        receipt = self._select_cluster_and_import(app, cluster_id)
        assigned = {
            assignment.child_id: dict(assignment.profile)
            for assignment in receipt.assignments
        }

        descriptors = sanitize_artifact_value(
            app.session_state["agent_descriptors"]
        )
        self.assertEqual(
            {child: descriptors[child]["profile"] for child in child_ids},
            assigned,
        )


if __name__ == "__main__":
    unittest.main()
