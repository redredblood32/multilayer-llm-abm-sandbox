from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

from simulation_engine.contracts.agent_grounding_contract import (
    normalize_agent_pathways,
)
from simulation_engine.interface_designs import artifact_adapter
from simulation_engine.interface_designs import contract_builder_helpers as cbh
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.sub_agents.agent_prompt_design import (
    AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
)


AGENT_CARD_APP = """
import streamlit as st

from simulation_engine.interface_designs import element_settings_card_editor as esc


esc.render_agent_contract_cards(
    st.session_state,
    "agent-1",
    profile={},
    pathways=[],
    prompt_design=None,
    self_termination_access=False,
)
"""


LABEL_CARD_APP = """
import streamlit as st

from simulation_engine.interface_designs import element_settings_card_editor as esc


esc.render_agent_contract_cards(
    st.session_state,
    "agent-1",
    profile={
        "Productivity expectation": "Patient",
        "Work performance": "High",
    },
    pathways=[
        {
            "kind": "edge",
            "source_var": "Productivity expectation",
            "target_var": "Work performance",
            "mechanism": "Expectation influences performance.",
            "group_size": 2,
        },
        {
            "kind": "pathway",
            "variables": ["One", "Two", "Three", "Four", "Five"],
            "entries": [
                {"mechanism": "One influences Two."},
                {"mechanism": "Two influences Three."},
                {"mechanism": "Three influences Four."},
                {"mechanism": "Four influences Five."},
            ],
            "group_size": 5,
        },
    ],
    prompt_design=None,
    self_termination_access=False,
)
"""


CLUSTER_CARD_APP = """
import streamlit as st

from simulation_engine.interface_designs import element_settings_card_editor as esc


esc.render_cluster_contract_cards(
    st.session_state,
    "cluster-1",
    draft={"values": {}, "saved_pages": []},
    self_termination_access=False,
    saved_pages=set(),
    invalid_pages=set(),
    child_grounding=[],
    ready_to_publish=False,
)
"""


GENERATOR_CARD_APP = """
import streamlit as st

from simulation_engine.interface_designs import contract_builder_helpers as cbh
from simulation_engine.interface_designs import element_settings_card_editor as esc


result = esc.render_generator_contract_cards(
    st.session_state,
    "generator-1",
    draft=cbh.default_editor_draft(cbh.CONTRACT_KIND_GENERATOR),
)
st.session_state["generator_result"] = result
"""


class ElementSettingsCardAdapterTests(unittest.TestCase):
    def test_profile_selector_labels_use_names_with_numbered_fallback(self) -> None:
        named = {"row_id": "profile-22", "name": "  Productivity expectation  "}
        unnamed = {"row_id": "profile-23", "name": "   "}

        self.assertEqual(
            esc._profile_selector_label(named, 22),
            "Productivity expectation",
        )
        self.assertEqual(esc._profile_selector_label(unnamed, 23), "Variable 23")

    def test_pathway_selector_labels_use_ordered_variable_names(self) -> None:
        edge = {
            "kind": "edge",
            "source_var": "Productivity expectation",
            "target_var": "Work performance",
        }
        chain = {
            "kind": "pathway",
            "variables": ["Training", "Confidence", "Productivity expectation"],
        }
        four_variable_chain = {
            "kind": "pathway",
            "variables": ["One", "Two", "Three", "Four"],
        }

        self.assertEqual(
            esc._pathway_selector_label(edge, 1),
            "Productivity expectation + Work performance",
        )
        self.assertEqual(
            esc._pathway_selector_label(chain, 2),
            "Training + Confidence + Productivity expectation",
        )
        self.assertEqual(
            esc._pathway_selector_label(four_variable_chain, 3),
            "One + Two + Three + Four",
        )

    def test_long_pathway_selector_label_shows_first_two_then_more(self) -> None:
        chain = {
            "kind": "pathway",
            "variables": ["One", "Two", "Three", "Four", "Five"],
        }

        self.assertEqual(
            esc._pathway_selector_label(chain, 1),
            "One + Two.. more",
        )

    def test_pathway_selector_label_has_safe_fallbacks(self) -> None:
        empty = {"kind": "pathway", "variables": []}
        incomplete = {
            "kind": "edge",
            "source_var": "Risk",
            "target_var": "   ",
        }

        self.assertEqual(
            esc._pathway_selector_label(empty, 3),
            "Relationship 3",
        )
        self.assertEqual(esc._pathway_selector_label(incomplete, 4), "Risk")

    def test_typed_profile_round_trip_is_deep_equal(self) -> None:
        canonical = {
            "name": "Alex",
            "age": 31,
            "weight": 72.5,
            "active": True,
            "missing": None,
            "preferences": {"channels": ["email", "sms"]},
        }

        cards = esc.profile_to_cards(canonical)

        self.assertEqual(esc.profile_from_cards(cards), canonical)
        self.assertEqual(
            [row["value_type"] for row in cards],
            ["text", "integer", "decimal", "boolean", "null", "json"],
        )

    def test_pathway_round_trip_preserves_order_kind_and_metadata(self) -> None:
        imported = [
            {
                "kind": "edge",
                "source_var": "risk",
                "target_var": "action",
                "mechanism": "Risk changes action.",
                "group_size": 2,
                "source": "imported",
            },
            {
                "kind": "pathway",
                "variables": ["risk", "trust", "action"],
                "entries": [
                    {"mechanism": "Risk changes trust.", "confidence": 0.7},
                    {"mechanism": "Trust changes action."},
                ],
                "group_size": 3,
                "label": "decision chain",
            },
        ]
        canonical = normalize_agent_pathways(imported)

        after = esc.pathways_from_cards(esc.pathways_to_cards(canonical))

        self.assertEqual(after, canonical)

    def test_authored_item_round_trip_preserves_ids_ordinals_and_outcomes(self) -> None:
        canonical = [
            {
                "item_id": "A3",
                "kind": "question",
                "text": "Which response will you choose?",
                "authored_subitem_ordinal": 7,
                "outcome_contract": {
                    "mode": "catalogue",
                    "options": [
                        {"key": "ACT_NOW", "label": "Act now"},
                        {"key": "WAIT", "label": "Wait"},
                    ],
                },
            },
            {
                "item_id": "A9",
                "kind": "task",
                "text": "Explain the choice.",
                "authored_subitem_ordinal": 8,
                "outcome_contract": {
                    "mode": "open_response",
                    "options": [
                        {"key": "OPEN_RESPONSE", "label": "Open response"}
                    ],
                },
            },
        ]

        after = esc.authored_items_from_cards(
            esc.authored_items_to_cards(canonical)
        )

        self.assertEqual(after, canonical)

    def test_outcome_key_text_normalization_covers_authoring_inputs(self) -> None:
        cases = {
            "agree with them": "AGREE_WITH_THEM",
            "Do_not_agree_with_them": "DO_NOT_AGREE_WITH_THEM",
            "  yes / maybe  ": "YES_MAYBE",
            "many___separators": "MANY_SEPARATORS",
            "123 choice": "OPTION_123_CHOICE",
            "": "",
            "---": "",
            "x" * 70: "X" * 64,
        }

        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(esc._normalize_outcome_key_text(raw), expected)

    def test_authored_item_save_boundary_normalizes_reported_keys(self) -> None:
        rows = esc.authored_items_to_cards(
            [
                {
                    "item_id": "A1",
                    "kind": "question",
                    "text": "What is your opinion on One Nation?",
                    "authored_subitem_ordinal": 1,
                    "outcome_contract": {
                        "mode": "catalogue",
                        "options": [
                            {"key": "agree_with_them", "label": "Agree with them"},
                            {
                                "key": "Do_not_agree_with_them",
                                "label": "Do not agree with them",
                            },
                        ],
                    },
                },
                {
                    "item_id": "A2",
                    "kind": "question",
                    "text": "Do you feel like God exists?",
                    "authored_subitem_ordinal": 2,
                    "outcome_contract": {
                        "mode": "catalogue",
                        "options": [
                            {"key": "Yes", "label": "Yes"},
                            {"key": "No", "label": "No"},
                        ],
                    },
                },
            ]
        )
        expected_keys = [
            "AGREE_WITH_THEM",
            "DO_NOT_AGREE_WITH_THEM",
            "YES",
            "NO",
        ]
        self.assertEqual(
            [
                option["key"]
                for row in rows
                for option in row["options"]
            ],
            expected_keys,
        )

        rows[0]["options"][0]["key"] = "agree_with_them"
        rows[0]["options"][1]["key"] = "Do_not_agree_with_them"
        rows[1]["options"][0]["key"] = "Yes"
        rows[1]["options"][1]["key"] = "No"

        normalized = esc.authored_items_from_cards(rows)

        self.assertEqual(
            [
                option["key"]
                for item in normalized
                for option in item["outcome_contract"]["options"]
            ],
            expected_keys,
        )

    def test_normalized_duplicates_and_reserved_keys_remain_invalid(self) -> None:
        duplicate_rows = [
            {
                "item_id": "A1",
                "kind": "question",
                "text": "Choose.",
                "authored_subitem_ordinal": 1,
                "outcome_mode": "catalogue",
                "options": [
                    {"key": "yes", "label": "Yes"},
                    {"key": "YES", "label": "Affirmative"},
                ],
            }
        ]
        reserved_rows = deepcopy(duplicate_rows)
        reserved_rows[0]["options"] = [{"key": "l1", "label": "Evidence"}]

        with self.assertRaisesRegex(ValueError, "keys and labels must be unique"):
            esc.authored_items_from_cards(duplicate_rows)
        with self.assertRaisesRegex(ValueError, "collides with evidence vocabulary"):
            esc.authored_items_from_cards(reserved_rows)

    def test_agent_candidate_matches_current_canonical_contract(self) -> None:
        profile = {"role": "inspector", "priority": 3}
        pathways = [
            {
                "kind": "edge",
                "source_var": "priority",
                "target_var": "role",
                "mechanism": "Priority frames the inspection role.",
                "group_size": 2,
            }
        ]
        prompt_design = {
            "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
            "task_planner_instructions": "Select A1 when an inspection is due.",
            "responder_instructions": "Use only visible evidence.",
            "authored_task": "Complete the due inspection.",
            "authored_items": [
                {
                    "item_id": "A1",
                    "kind": "task",
                    "text": "Complete the due inspection.",
                    "authored_subitem_ordinal": 1,
                    "outcome_contract": {
                        "mode": "open_response",
                        "options": [
                            {
                                "key": "OPEN_RESPONSE",
                                "label": "Open response",
                            }
                        ],
                    },
                }
            ],
        }
        session: dict[str, object] = {}
        state = esc.ensure_agent_state(
            session,
            "agent-1",
            profile=profile,
            pathways=pathways,
            prompt_design=prompt_design,
            self_termination_access=False,
        )

        candidate = esc.agent_candidate_from_state(
            state,
            self_termination_access=False,
        )

        self.assertEqual(candidate["profile"], profile)
        self.assertEqual(candidate["pathways"], pathways)
        self.assertEqual(candidate["prompt_design"], prompt_design)

    def test_design_section_ids_are_stable_and_use_dependency_order(self) -> None:
        session: dict[str, object] = {}
        agent_state = esc.ensure_agent_state(
            session,
            "agent-1",
            profile={"active": False},
            pathways=None,
            prompt_design=None,
            self_termination_access=False,
        )

        self.assertEqual(agent_state["expanded_section"], esc.AGENT_SECTION_PROFILE)
        self.assertEqual(
            [
                esc.AGENT_SECTION_PROFILE,
                esc.AGENT_SECTION_PATHWAYS,
                esc.AGENT_SECTION_TASKS,
                esc.AGENT_SECTION_BEHAVIOUR,
                esc.AGENT_SECTION_TASK_PLANNER,
            ],
            ["profile", "relationships", "tasks", "behaviour", "task_selection"],
        )
        self.assertEqual(
            [field_name for field_name, _ in esc.GENERATOR_CARD_FIELDS],
            [
                "role_operational_scope",
                "tool_planning_policy",
                "content_requirements",
                "tracking",
            ],
        )

    def test_generator_cards_compile_to_byte_equal_markdown(self) -> None:
        canonical = cbh.normalize_editor_draft(
            {
                "schema_version": 3,
                "contract_kind": "generator",
                "narrative": "Regional inspectorate",
                "behaviour_domain_context": "",
                "role_operational_scope": (
                    "Treat verified reports as strongest.\n\n"
                    "Notify affected reachable parties."
                ),
                "tool_planning_policy": "Act only on verified severe incidents.",
                "broadcast_policy": "identical_all_only",
                "content_requirements": "Include event, evidence, and uncertainty.",
                "tracking": {
                    "trend": {
                        "enabled": True,
                        "directive": "Track crime_rate.",
                    },
                    "snapshot": {
                        "enabled": False,
                        "directive": "must be cleared",
                    },
                },
            },
            contract_kind=cbh.CONTRACT_KIND_GENERATOR,
            narrative="Regional inspectorate",
        )

        after = esc.generator_draft_from_cards(
            esc.generator_draft_to_cards(canonical),
            narrative=canonical["narrative"],
        )

        self.assertEqual(after, canonical)
        self.assertEqual(
            cbh.compile_contract_markdown(cbh.CONTRACT_KIND_GENERATOR, after),
            cbh.compile_contract_markdown(cbh.CONTRACT_KIND_GENERATOR, canonical),
        )
        self.assertEqual(
            after["tracking"],
            {
                "trend": {
                    "enabled": True,
                    "directive": "Track crime_rate.",
                },
                "snapshot": {"enabled": False, "directive": ""},
            },
        )

    def test_dirty_buffer_survives_rerun_but_clean_buffer_rehydrates(self) -> None:
        session: dict[str, object] = {}
        original = esc.ensure_agent_state(
            session,
            "agent-1",
            profile={"cohort": "one"},
            pathways=None,
            prompt_design=None,
            self_termination_access=False,
        )
        original["task_planner_instructions"] = "unsaved routing"
        original["dirty"] = True

        rerun = esc.ensure_agent_state(
            session,
            "agent-1",
            profile={"cohort": "two"},
            pathways=None,
            prompt_design=None,
            self_termination_access=False,
        )
        self.assertIs(rerun, original)
        self.assertEqual(rerun["task_planner_instructions"], "unsaved routing")
        self.assertEqual(
            esc.profile_from_cards(rerun["profile_rows"]), {"cohort": "one"}
        )

        rerun["dirty"] = False
        rehydrated = esc.ensure_agent_state(
            session,
            "agent-1",
            profile={"cohort": "two"},
            pathways=None,
            prompt_design=None,
            self_termination_access=False,
        )
        self.assertEqual(
            esc.profile_from_cards(rehydrated["profile_rows"]),
            {"cohort": "two"},
        )

    def test_cluster_publish_rebases_prompt_without_losing_dirty_grounding(self) -> None:
        session: dict[str, object] = {}
        old_prompt = {
            "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
            "task_planner_instructions": "Old routing.",
            "responder_instructions": "Old behaviour.",
            "authored_task": "Old task.",
            "authored_items": [],
        }
        state = esc.ensure_agent_state(
            session,
            "agent-1",
            profile={"cohort": "original"},
            pathways=None,
            prompt_design=old_prompt,
            self_termination_access=False,
        )
        state["profile_rows"][0]["value"] = "unsaved"
        state["pathway_rows"] = [
            {
                "row_id": "pathway-1",
                "kind": "edge",
                "source_var": "cohort",
                "target_var": "choice",
                "mechanisms": ["Unsaved influence."],
                "mechanism_storage": "edge",
                "payload": {},
            }
        ]
        state["dirty"] = True
        profile_rows_before = deepcopy(state["profile_rows"])
        pathway_rows_before = deepcopy(state["pathway_rows"])
        new_prompt = {
            "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
            "task_planner_instructions": "Published routing.",
            "responder_instructions": "Published behaviour.",
            "authored_task": "Published task.",
            "authored_items": [
                {
                    "item_id": "A1",
                    "kind": "task",
                    "text": "Published task.",
                    "authored_subitem_ordinal": 1,
                    "outcome_contract": {
                        "mode": "open_response",
                        "options": [
                            {"key": "OPEN_RESPONSE", "label": "Open response"}
                        ],
                    },
                }
            ],
        }

        esc.rebase_cluster_child_prompt_state(
            session,
            "agent-1",
            profile={"cohort": "original"},
            pathways=None,
            prompt_design=new_prompt,
            self_termination_access=False,
        )

        self.assertEqual(state["profile_rows"], profile_rows_before)
        self.assertEqual(state["pathway_rows"], pathway_rows_before)
        self.assertEqual(state["task_planner_instructions"], "Published routing.")
        self.assertEqual(state["responder_instructions"], "Published behaviour.")
        self.assertEqual(state["authored_task"], "Published task.")
        self.assertEqual(len(state["authored_item_rows"]), 1)
        self.assertTrue(state["dirty"])
        self.assertIn("unsaved profile", state["pending_toast"].lower())

    def test_cluster_publish_rehydrates_clean_child_buffer(self) -> None:
        session: dict[str, object] = {}
        state = esc.ensure_agent_state(
            session,
            "agent-1",
            profile={"cohort": "one"},
            pathways=None,
            prompt_design=None,
            self_termination_access=False,
        )
        previous_version = state["version"]

        esc.rebase_cluster_child_prompt_state(
            session,
            "agent-1",
            profile={"cohort": "one"},
            pathways=None,
            prompt_design={
                "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
                "task_planner_instructions": "Published routing.",
                "responder_instructions": "Published behaviour.",
                "authored_task": "Published task.",
                "authored_items": [],
            },
            self_termination_access=False,
        )

        rebound = session[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertIsNot(rebound, state)
        self.assertFalse(rebound["dirty"])
        self.assertEqual(rebound["version"], previous_version + 1)
        self.assertEqual(rebound["task_planner_instructions"], "Published routing.")

    def test_profile_import_rebases_without_existing_card_state(self) -> None:
        session: dict[str, object] = {}

        esc.rebase_agent_profile_state(
            session,
            "agent-1",
            profile={"age": 34},
            pathways=None,
            prompt_design=None,
            self_termination_access=False,
        )

        self.assertNotIn("agent-1", session[esc.CARD_STATE_REGISTRY_KEY])

    def test_profile_import_recreates_clean_child_buffer(self) -> None:
        session: dict[str, object] = {}
        state = esc.ensure_agent_state(
            session,
            "agent-1",
            profile={"cohort": "one"},
            pathways=None,
            prompt_design=None,
            self_termination_access=False,
        )
        previous_version = state["version"]

        esc.rebase_agent_profile_state(
            session,
            "agent-1",
            profile={"age": 34, "income": 72000},
            pathways=None,
            prompt_design=None,
            self_termination_access=False,
        )

        rebound = session[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertIsNot(rebound, state)
        self.assertFalse(rebound["dirty"])
        self.assertEqual(rebound["version"], previous_version + 1)
        self.assertEqual(esc.profile_from_cards(rebound["profile_rows"]), {
            "age": 34,
            "income": 72000,
        })

    def test_profile_import_replaces_dirty_profile_and_keeps_unrelated_drafts(self) -> None:
        session: dict[str, object] = {}
        prompt = {
            "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
            "task_planner_instructions": "Routing.",
            "responder_instructions": "Behaviour.",
            "authored_task": "Task.",
            "authored_items": [],
        }
        state = esc.ensure_agent_state(
            session,
            "agent-1",
            profile={"legacy_variable": "old"},
            pathways=[
                {
                    "kind": "edge",
                    "source_var": "legacy_variable",
                    "target_var": "outcome",
                    "mechanism": "Legacy influence.",
                    "group_size": 2,
                }
            ],
            prompt_design=prompt,
            self_termination_access=False,
        )
        state["profile_rows"].append(
            {
                "row_id": "profile-2",
                "name": "unsaved_extra",
                "value_type": "text",
                "value": "draft",
            }
        )
        state["advanced_profile_json"] = '{"legacy_variable": "old"}'
        state["profile_advanced_active"] = True
        state["responder_instructions"] = "Unsaved behaviour draft."
        state["termination_condition"] = "Unsaved stopping draft."
        state["pathway_rows"][0]["mechanisms"] = ["Unsaved influence draft."]
        state["authored_item_rows"] = [
            {
                "row_id": "authored-1",
                "item_id": "A1",
                "kind": "question",
                "text": "Unsaved question draft.",
                "authored_subitem_ordinal": 1,
                "outcome_mode": "open_response",
                "options": [{"key": "OPEN_RESPONSE", "label": "Open response"}],
            }
        ]
        state["dirty"] = True
        state["validation_error"] = "stale validation"
        state["expanded_section"] = esc.AGENT_SECTION_BEHAVIOUR
        previous_version = state["version"]

        esc.rebase_agent_profile_state(
            session,
            "agent-1",
            profile={"age": 34, "is_manager": True},
            pathways=[
                {
                    "kind": "edge",
                    "source_var": "legacy_variable",
                    "target_var": "outcome",
                    "mechanism": "Legacy influence.",
                    "group_size": 2,
                }
            ],
            prompt_design=prompt,
            self_termination_access=False,
        )

        self.assertEqual(state["profile_rows"][0]["name"], "age")
        self.assertEqual(state["profile_rows"][0]["value"], 34)
        self.assertEqual(state["profile_rows"][1]["name"], "is_manager")
        self.assertEqual(state["profile_rows"][1]["value"], True)
        self.assertEqual(len(state["profile_rows"]), 2)
        self.assertEqual(
            state["advanced_profile_json"],
            '{\n  "age": 34,\n  "is_manager": true\n}',
        )
        self.assertEqual(
            state["responder_instructions"], "Unsaved behaviour draft."
        )
        self.assertEqual(
            state["termination_condition"], "Unsaved stopping draft."
        )
        self.assertEqual(
            state["pathway_rows"][0]["mechanisms"],
            ["Unsaved influence draft."],
        )
        self.assertEqual(
            state["authored_item_rows"][0]["text"], "Unsaved question draft."
        )
        self.assertEqual(state["expanded_section"], esc.AGENT_SECTION_BEHAVIOUR)
        self.assertEqual(state["validation_error"], "")
        self.assertEqual(state["version"], previous_version + 1)
        self.assertTrue(state["dirty"])

    def test_profile_import_clears_dirty_when_profile_was_only_difference(self) -> None:
        session: dict[str, object] = {}
        prompt = {
            "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
            "task_planner_instructions": "Routing.",
            "responder_instructions": "Behaviour.",
            "authored_task": "Task.",
            "authored_items": [],
        }
        state = esc.ensure_agent_state(
            session,
            "agent-1",
            profile={"legacy_variable": "old"},
            pathways=None,
            prompt_design=prompt,
            self_termination_access=False,
        )
        state["profile_rows"][0]["value"] = "unsaved edit"
        state["dirty"] = True
        fingerprint = esc.canonical_fingerprint(
            {
                "profile": {"age": 34},
                "pathways": None,
                "prompt_design": prompt,
                "self_termination_access": False,
            }
        )

        esc.rebase_agent_profile_state(
            session,
            "agent-1",
            profile={"age": 34},
            pathways=None,
            prompt_design=prompt,
            self_termination_access=False,
        )

        self.assertFalse(state["dirty"])
        self.assertEqual(state["source_fingerprint"], fingerprint)
        self.assertEqual(
            esc.profile_from_cards(state["profile_rows"]), {"age": 34}
        )

    def test_profile_import_keeps_incomplete_unrelated_drafts_dirty(self) -> None:
        session: dict[str, object] = {}
        prompt = {
            "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
            "task_planner_instructions": "Routing.",
            "responder_instructions": "Behaviour.",
            "authored_task": "Task.",
            "authored_items": [],
        }
        state = esc.ensure_agent_state(
            session,
            "agent-1",
            profile={"legacy_variable": "old"},
            pathways=None,
            prompt_design=prompt,
            self_termination_access=False,
        )
        state["task_planner_instructions"] = ""
        state["dirty"] = True

        esc.rebase_agent_profile_state(
            session,
            "agent-1",
            profile={"age": 34},
            pathways=None,
            prompt_design=prompt,
            self_termination_access=False,
        )

        self.assertTrue(state["dirty"])
        self.assertEqual(state["task_planner_instructions"], "")


    def test_deleted_elements_clear_card_only_state(self) -> None:
        session: dict[str, object] = {}
        esc.ensure_agent_state(
            session,
            "agent-keep",
            profile={"x": 1},
            pathways=None,
            prompt_design=None,
            self_termination_access=False,
        )
        esc.ensure_agent_state(
            session,
            "agent-delete",
            profile={"x": 2},
            pathways=None,
            prompt_design=None,
            self_termination_access=False,
        )

        esc.clear_orphaned_card_state(session, {"agent-keep"})

        registry = session[esc.CARD_STATE_REGISTRY_KEY]
        self.assertEqual(set(registry), {"agent-keep"})
        self.assertTrue(
            artifact_adapter.is_artifact_managed_session_key(
                esc.CARD_STATE_REGISTRY_KEY
            )
        )

    def test_layout_contract_remains_in_place(self) -> None:
        interface_path = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "interface_v0.0004_1.py"
        )
        source = interface_path.read_text(encoding="utf-8")

        self.assertIn("ELEMENT_SETTINGS_PANEL_HEIGHT = 937", source)
        self.assertIn("[3, 6, 5]", source)
        self.assertIn('key="topology_element_settings_card"', source)
        for kind in ("agent", "cluster", "generator"):
            self.assertIn(f'key=f"element_settings_panel_{kind}_', source)
        self.assertNotIn("element_settings_dialog", source)
        self.assertIn("esc.clear_orphaned_card_state", source)
        self.assertIn("@st.fragment\ndef _render_contract_editor_body", source)

        card_source = (
            Path(__file__).resolve().parents[1]
            / "simulation_engine"
            / "interface_designs"
            / "element_settings_card_editor.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn('st.checkbox("Value"', card_source)
        self.assertNotIn('"Edit Card"', card_source)
        self.assertIn('"Boolean value"', card_source)
        self.assertIn('"Save agent design"', card_source)
        self.assertNotIn("st.rerun(", card_source)
        self.assertIn("on_click=_card_collection_action", card_source)


class ElementSettingsCardToastAppTests(unittest.TestCase):
    @staticmethod
    def _button(app: AppTest, label: str):
        return next(button for button in app.button if button.label == label)

    def _assert_one_shot_toast(
        self,
        app: AppTest,
        expected: str,
        *,
        verify_next_rerun: bool = True,
    ) -> AppTest:
        self.assertEqual([toast.value for toast in app.toast], [expected])
        if verify_next_rerun:
            app.run()
            self.assertEqual(list(app.toast), [])
        return app

    def _open_agent_section(self, app: AppTest, section: str) -> AppTest:
        registry = app.session_state[esc.CARD_STATE_REGISTRY_KEY]
        registry["agent-1"]["expanded_section"] = section
        return app.run()

    def test_generator_tracking_checkboxes_open_and_clear_directives(self) -> None:
        app = AppTest.from_string(GENERATOR_CARD_APP).run()
        registry = app.session_state[esc.CARD_STATE_REGISTRY_KEY]
        registry["generator-1"]["expanded_section"] = "tracking"
        app.run()

        trend_checkbox = next(
            widget for widget in app.checkbox
            if widget.label == "Allow trend tracking"
        )
        trend_checkbox.set_value(True).run()
        directive = next(
            widget for widget in app.text_area
            if widget.label == "Trend tracking directive"
        )
        directive.set_value("Track crime_rate.").run()

        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["generator-1"]
        tracking_card = next(
            card for card in state["cards"] if card["field"] == "tracking"
        )
        self.assertEqual(
            tracking_card["value"]["trend"],
            {"enabled": True, "directive": "Track crime_rate."},
        )

        trend_checkbox = next(
            widget for widget in app.checkbox
            if widget.label == "Allow trend tracking"
        )
        trend_checkbox.set_value(False).run()

        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["generator-1"]
        tracking_card = next(
            card for card in state["cards"] if card["field"] == "tracking"
        )
        self.assertEqual(
            tracking_card["value"]["trend"],
            {"enabled": False, "directive": ""},
        )
        self.assertNotIn(
            "Trend tracking directive",
            [widget.label for widget in app.text_area],
        )

        trend_checkbox = next(
            widget for widget in app.checkbox
            if widget.label == "Allow trend tracking"
        )
        trend_checkbox.set_value(True).run()
        directive = next(
            widget for widget in app.text_area
            if widget.label == "Trend tracking directive"
        )
        self.assertEqual(directive.value, "")

    def test_profile_selector_renders_and_refreshes_user_facing_names(self) -> None:
        app = AppTest.from_string(LABEL_CARD_APP).run()
        selector = next(
            widget for widget in app.selectbox if widget.label == "Edit variable"
        )

        self.assertEqual(selector.value, "profile-1")
        self.assertEqual(
            list(selector.options),
            ["Productivity expectation", "Work performance"],
        )

        variable_name = next(
            widget for widget in app.text_input if widget.label == "Variable name"
        )
        variable_name.set_value("Renamed productivity").run()
        selector = next(
            widget for widget in app.selectbox if widget.label == "Edit variable"
        )

        self.assertEqual(selector.value, "profile-1")
        self.assertEqual(
            list(selector.options),
            ["Renamed productivity", "Work performance"],
        )

    def test_profile_edit_persists_when_switching_rows_without_intermediate_run(self) -> None:
        app = AppTest.from_string(LABEL_CARD_APP).run()
        value = next(
            widget for widget in app.text_input if widget.label == "Value"
        )
        selector = next(
            widget for widget in app.selectbox if widget.label == "Edit variable"
        )

        value.set_value("Updated patient value")
        selector.select("profile-2").run()

        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        first = next(
            row for row in state["profile_rows"] if row["row_id"] == "profile-1"
        )
        self.assertEqual(first["value"], "Updated patient value")

    def test_profile_edit_persists_when_switching_sections(self) -> None:
        app = AppTest.from_string(LABEL_CARD_APP).run()
        value = next(
            widget for widget in app.text_input if widget.label == "Value"
        )

        value.set_value("Committed before navigation")
        self._button(app, "Edit variable relationships").click().run()

        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        first = next(
            row for row in state["profile_rows"] if row["row_id"] == "profile-1"
        )
        self.assertEqual(first["value"], "Committed before navigation")

    def test_profile_value_callbacks_cover_every_data_type(self) -> None:
        cases = [
            ("text", "Value", "updated text"),
            ("integer", "Integer value", 7),
            ("decimal", "Decimal value", 2.5),
            ("boolean", "Boolean value", False),
            ("json", "JSON value", '{"level": 3}'),
        ]
        for value_type, label, expected in cases:
            with self.subTest(value_type=value_type):
                app = AppTest.from_string(LABEL_CARD_APP).run()
                type_selector = next(
                    widget
                    for widget in app.selectbox
                    if widget.label == "Data type"
                )
                type_selector.select(value_type).run()
                widgets = (
                    app.text_area
                    if value_type == "json"
                    else app.selectbox
                    if value_type == "boolean"
                    else app.number_input
                    if value_type in {"integer", "decimal"}
                    else app.text_input
                )
                value_widget = next(
                    widget for widget in widgets if widget.label == label
                )
                row_selector = next(
                    widget
                    for widget in app.selectbox
                    if widget.label == "Edit variable"
                )
                if value_type == "boolean":
                    value_widget.select(expected)
                else:
                    value_widget.set_value(expected)
                row_selector.select("profile-2").run()

                state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
                first = next(
                    row
                    for row in state["profile_rows"]
                    if row["row_id"] == "profile-1"
                )
                self.assertEqual(first["value_type"], value_type)
                self.assertEqual(first["value"], expected)

        app = AppTest.from_string(LABEL_CARD_APP).run()
        type_selector = next(
            widget for widget in app.selectbox if widget.label == "Data type"
        )
        type_selector.select("null").run()
        row_selector = next(
            widget for widget in app.selectbox if widget.label == "Edit variable"
        )
        row_selector.select("profile-2").run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        first = next(
            row for row in state["profile_rows"] if row["row_id"] == "profile-1"
        )
        self.assertEqual(first["value_type"], "null")
        self.assertIsNone(first["value"])

    def test_pathway_selector_renders_variable_names_without_changing_ids(self) -> None:
        app = AppTest.from_string(LABEL_CARD_APP).run()
        app = self._open_agent_section(app, esc.AGENT_SECTION_PATHWAYS)
        selector = next(
            widget for widget in app.selectbox if widget.label == "Edit relationship"
        )

        self.assertEqual(selector.value, "pathway-1")
        self.assertEqual(
            list(selector.options),
            [
                "Productivity expectation + Work performance",
                "One + Two.. more",
            ],
        )

        source_variable = next(
            widget for widget in app.text_input if widget.label == "Source variable"
        )
        source_variable.set_value("Updated productivity").run()
        selector = next(
            widget for widget in app.selectbox if widget.label == "Edit relationship"
        )

        self.assertEqual(selector.value, "pathway-1")
        self.assertEqual(
            list(selector.options),
            ["Updated productivity + Work performance", "One + Two.. more"],
        )

    def test_pathway_edge_edits_persist_when_switching_rows(self) -> None:
        app = AppTest.from_string(LABEL_CARD_APP).run()
        app = self._open_agent_section(app, esc.AGENT_SECTION_PATHWAYS)
        source = next(
            widget for widget in app.text_input if widget.label == "Source variable"
        )
        target = next(
            widget for widget in app.text_input if widget.label == "Target variable"
        )
        mechanisms = next(
            widget
            for widget in app.text_area
            if widget.label == "How the variables influence each other"
        )
        selector = next(
            widget
            for widget in app.selectbox
            if widget.label == "Edit relationship"
        )

        source.set_value("Updated source")
        target.set_value("Updated target")
        mechanisms.set_value("Updated mechanism")
        selector.select("pathway-2").run()

        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        first = next(
            row for row in state["pathway_rows"] if row["row_id"] == "pathway-1"
        )
        self.assertEqual(first["source_var"], "Updated source")
        self.assertEqual(first["target_var"], "Updated target")
        self.assertEqual(first["mechanisms"], ["Updated mechanism"])

    def test_pathway_chain_edits_persist_and_parse_when_switching_rows(self) -> None:
        app = AppTest.from_string(LABEL_CARD_APP).run()
        app = self._open_agent_section(app, esc.AGENT_SECTION_PATHWAYS)
        selector = next(
            widget
            for widget in app.selectbox
            if widget.label == "Edit relationship"
        )
        selector.select("pathway-2").run()
        variables = next(
            widget
            for widget in app.text_input
            if widget.label == "Variables in chain order"
        )
        mechanisms = next(
            widget
            for widget in app.text_area
            if widget.label == "How the variables influence each other"
        )
        selector = next(
            widget
            for widget in app.selectbox
            if widget.label == "Edit relationship"
        )

        variables.set_value("Alpha, Beta, Gamma")
        mechanisms.set_value("Alpha changes Beta.\n\nBeta changes Gamma.")
        selector.select("pathway-1").run()

        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        second = next(
            row for row in state["pathway_rows"] if row["row_id"] == "pathway-2"
        )
        self.assertEqual(second["variables"], ["Alpha", "Beta", "Gamma"])
        self.assertEqual(
            second["mechanisms"],
            ["Alpha changes Beta.", "Beta changes Gamma."],
        )

    def test_pathway_type_and_edits_persist_during_move_and_navigation(self) -> None:
        app = AppTest.from_string(LABEL_CARD_APP).run()
        app = self._open_agent_section(app, esc.AGENT_SECTION_PATHWAYS)
        relationship_type = next(
            widget
            for widget in app.selectbox
            if widget.label == "Relationship type"
        )
        selector = next(
            widget
            for widget in app.selectbox
            if widget.label == "Edit relationship"
        )
        relationship_type.select("pathway")
        selector.select("pathway-2").run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        first = next(
            row for row in state["pathway_rows"] if row["row_id"] == "pathway-1"
        )
        self.assertEqual(first["kind"], "pathway")

        app = AppTest.from_string(LABEL_CARD_APP).run()
        app = self._open_agent_section(app, esc.AGENT_SECTION_PATHWAYS)
        source = next(
            widget for widget in app.text_input if widget.label == "Source variable"
        )
        source.set_value("Committed before move")
        self._button(app, "Move later").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        first = next(
            row for row in state["pathway_rows"] if row["row_id"] == "pathway-1"
        )
        self.assertEqual(first["source_var"], "Committed before move")
        self.assertEqual(state["pathway_rows"][1]["row_id"], "pathway-1")

        app = AppTest.from_string(LABEL_CARD_APP).run()
        app = self._open_agent_section(app, esc.AGENT_SECTION_PATHWAYS)
        source = next(
            widget for widget in app.text_input if widget.label == "Source variable"
        )
        source.set_value("Committed before navigation")
        self._button(app, "Edit tasks and outcomes").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        first = next(
            row for row in state["pathway_rows"] if row["row_id"] == "pathway-1"
        )
        self.assertEqual(first["source_var"], "Committed before navigation")

    def test_new_profile_and_pathway_rows_are_selected_immediately(self) -> None:
        app = AppTest.from_string(AGENT_CARD_APP).run()
        self._button(app, "Add variable").click().run()
        self._button(app, "Add variable").click().run()
        profile_selector = next(
            widget for widget in app.selectbox if widget.label == "Edit variable"
        )
        self.assertEqual(profile_selector.value, "profile-2")

        app = self._open_agent_section(app, esc.AGENT_SECTION_PATHWAYS)
        self._button(app, "Add direct relationship").click().run()
        self._button(app, "Add relationship chain").click().run()
        pathway_selector = next(
            widget
            for widget in app.selectbox
            if widget.label == "Edit relationship"
        )
        self.assertEqual(pathway_selector.value, "pathway-2")

    def test_profile_add_and_remove_toasts_are_one_shot(self) -> None:
        app = AppTest.from_string(AGENT_CARD_APP).run()

        self._button(app, "Add variable").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertEqual(len(state["profile_rows"]), 1)
        self._assert_one_shot_toast(app, "Profile variable added")

        self._button(app, "Delete variable").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertEqual(state["profile_rows"], [])
        self._assert_one_shot_toast(
            app,
            "Profile variable removed",
            verify_next_rerun=False,
        )

    def test_relationship_add_and_remove_toasts_are_one_shot(self) -> None:
        app = AppTest.from_string(AGENT_CARD_APP).run()
        app = self._open_agent_section(app, esc.AGENT_SECTION_PATHWAYS)

        self._button(app, "Add direct relationship").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertEqual([row["kind"] for row in state["pathway_rows"]], ["edge"])
        self._assert_one_shot_toast(app, "Direct relationship added")

        self._button(app, "Add relationship chain").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertEqual(
            [row["kind"] for row in state["pathway_rows"]],
            ["edge", "pathway"],
        )
        self._assert_one_shot_toast(app, "Relationship chain added")

        self._button(app, "Delete relationship").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertEqual([row["kind"] for row in state["pathway_rows"]], ["edge"])
        self._assert_one_shot_toast(app, "Relationship removed")

    def test_agent_task_and_allowed_response_toasts_are_one_shot(self) -> None:
        app = AppTest.from_string(AGENT_CARD_APP).run()
        app = self._open_agent_section(app, esc.AGENT_SECTION_TASKS)

        self._button(app, "Add task or question").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertEqual(len(state["authored_item_rows"]), 1)
        self._assert_one_shot_toast(app, "Task or question added")

        response_format = next(
            selectbox
            for selectbox in app.selectbox
            if selectbox.label == "Response format"
        )
        response_format.select("catalogue").run()
        delete_response = self._button(app, "Delete allowed response")
        self.assertTrue(delete_response.disabled)
        app.run()
        self.assertEqual(list(app.toast), [])

        self._button(app, "Add allowed response").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertEqual(len(state["authored_item_rows"][0]["options"]), 2)
        self._assert_one_shot_toast(app, "Allowed response added")

        self._button(app, "Delete allowed response").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertEqual(len(state["authored_item_rows"][0]["options"]), 1)
        self._assert_one_shot_toast(app, "Allowed response removed")

        self._button(app, "Delete task or question").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertEqual(state["authored_item_rows"], [])
        self._assert_one_shot_toast(
            app,
            "Task or question removed",
            verify_next_rerun=False,
        )

    def test_guided_outcome_key_is_normalized_and_redisplayed(self) -> None:
        app = AppTest.from_string(AGENT_CARD_APP).run()
        app = self._open_agent_section(app, esc.AGENT_SECTION_TASKS)
        self._button(app, "Add task or question").click().run()
        response_format = next(
            selectbox
            for selectbox in app.selectbox
            if selectbox.label == "Response format"
        )
        response_format.select("catalogue").run()

        saved_value = next(
            widget for widget in app.text_input if widget.label == "Saved value"
        )
        saved_value.set_value("agree with them").run()

        saved_value = next(
            widget for widget in app.text_input if widget.label == "Saved value"
        )
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertEqual(saved_value.value, "AGREE_WITH_THEM")
        self.assertEqual(
            state["authored_item_rows"][0]["options"][0]["key"],
            "AGREE_WITH_THEM",
        )

    def test_advanced_json_normalizes_keys_and_redisplays_canonical_json(self) -> None:
        app = AppTest.from_string(AGENT_CARD_APP).run()
        app = self._open_agent_section(app, esc.AGENT_SECTION_TASKS)
        payload = [
            {
                "item_id": "A1",
                "kind": "question",
                "text": "Choose an answer.",
                "authored_subitem_ordinal": 1,
                "outcome_contract": {
                    "mode": "catalogue",
                    "options": [
                        {"key": "agree with them", "label": "Agree with them"},
                        {"key": "No", "label": "No"},
                    ],
                },
            }
        ]
        advanced = next(
            toggle for toggle in app.toggle if toggle.label == "Advanced JSON editor"
        )
        advanced.set_value(True).run()
        json_editor = next(
            area for area in app.text_area if area.label == "Tasks and outcomes JSON"
        )
        json_editor.set_value(json.dumps(payload)).run()
        self._button(app, "Apply validated JSON").click().run()

        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["agent-1"]
        self.assertEqual(
            [
                option["key"]
                for option in state["authored_item_rows"][0]["options"]
            ],
            ["AGREE_WITH_THEM", "NO"],
        )
        advanced = next(
            toggle for toggle in app.toggle if toggle.label == "Advanced JSON editor"
        )
        advanced.set_value(True).run()
        json_editor = next(
            area for area in app.text_area if area.label == "Tasks and outcomes JSON"
        )
        self.assertIn('"key": "AGREE_WITH_THEM"', json_editor.value)
        self.assertIn('"key": "NO"', json_editor.value)
        self.assertNotIn('"key": "agree with them"', json_editor.value)

    def test_cluster_uses_shared_task_mutation_toasts(self) -> None:
        app = AppTest.from_string(CLUSTER_CARD_APP).run()

        self._button(app, "Add task or question").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["cluster-1"]
        self.assertEqual(len(state["authored_item_rows"]), 1)
        self._assert_one_shot_toast(app, "Task or question added")

        response_format = next(
            selectbox
            for selectbox in app.selectbox
            if selectbox.label == "Response format"
        )
        response_format.select("catalogue").run()
        self._button(app, "Add allowed response").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["cluster-1"]
        self.assertEqual(len(state["authored_item_rows"][0]["options"]), 2)
        self._assert_one_shot_toast(app, "Allowed response added")

        self._button(app, "Delete allowed response").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["cluster-1"]
        self.assertEqual(len(state["authored_item_rows"][0]["options"]), 1)
        self._assert_one_shot_toast(app, "Allowed response removed")

        self._button(app, "Delete task or question").click().run()
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]["cluster-1"]
        self.assertEqual(state["authored_item_rows"], [])
        self._assert_one_shot_toast(
            app,
            "Task or question removed",
            verify_next_rerun=False,
        )


if __name__ == "__main__":
    unittest.main()
