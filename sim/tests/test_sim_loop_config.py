from __future__ import annotations

import re
import unittest
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from simulation_artifacts import (
    ARTIFACT_SCHEMA_VERSION,
)
from simulation_artifacts.validation import (
    ArtifactUnsupportedVersionError,
    validate_artifact_payload,
)
from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopAgentContent,
    SimLoopBlockContent,
    SimLoopContent,
    _build_sim_loop_canvas_html,
    _normalize_conditional_execution_rows,
    _sim_loop_flow_routes,
    build_execution_plan_from_tags,
    build_sim_loop_content,
    conditional_execution_config_from_rows,
    conditional_execution_rows_from_config,
)
from simulation_engine.runtime.conditional_execution_scheduler import (
    ConditionalMatchAccessors,
    ConditionalExecutionScheduler,
)


def _node(node_id: str, kind: str) -> SimpleNamespace:
    return SimpleNamespace(id=node_id, data={"kind": kind})


def _is_agent(node_id: str, *, node_data: object = None) -> bool:
    return str(node_id).startswith("agent-")


def _is_generator(node_id: str, *, node_data: object = None) -> bool:
    return str(node_id).startswith("generator-")


class SimLoopContentTests(unittest.TestCase):
    def test_real_content_filters_inactive_elements_and_normalizes_membership(
        self,
    ) -> None:
        layers = [
            SimpleNamespace(
                layer_id=1,
                nodes=[
                    _node("agent-1", "agent"),
                    _node("agent-2", "agent"),
                    _node("agent-10", "agent"),
                    _node("generator-2", "generator"),
                ],
                membership={"cluster-2": {"agent-1", "agent-10"}},
            ),
            SimpleNamespace(
                layer_id=2,
                layer_kind="isolated_import",
                nodes=[
                    _node("agent-1", "agent"),
                    _node("agent-3", "agent"),
                    _node("generator-1", "generator"),
                ],
                membership={},
            ),
            SimpleNamespace(
                layer_id=3,
                layer_kind="cross_layer_synthetic",
                nodes=[
                    _node("agent-1", "agent"),
                    _node("agent-2", "agent"),
                    _node("generator-2", "generator"),
                ],
                membership={},
            ),
        ]
        content = build_sim_loop_content(
            layers=layers,
            agent_descriptors={
                "agent-1": {"agent_type": "citizen"},
                "agent-2": {"agent_type": "analyst"},
                "agent-3": {"element_active": False},
                "agent-10": None,
            },
            generator_descriptors={
                "generator-1": {"element_active": False},
                "generator-2": {},
            },
            lifecycle_colors=["White", "Red", "blue", "RED"],
            resolve_cluster_membership_fn=lambda layer: layer.membership,
            is_agent_identifier_fn=_is_agent,
            is_generator_identifier_fn=_is_generator,
        )

        self.assertEqual(
            content.execution_options,
            ("agent-2", "cluster-2", "generator-2"),
        )
        self.assertEqual(
            content.blocks,
            (
                SimLoopBlockContent("agent-2", "agent", ("agent-2",)),
                SimLoopBlockContent(
                    "cluster-2",
                    "cluster",
                    ("agent-1", "agent-10"),
                ),
                SimLoopBlockContent("generator-2", "generator", ()),
            ),
        )
        agent_by_id = {agent.agent_id: agent for agent in content.agents}
        self.assertEqual(agent_by_id["agent-1"].layer_ids, (1, 2))
        self.assertEqual(agent_by_id["agent-1"].agent_type, "citizen")
        self.assertIsNone(agent_by_id["agent-10"].agent_type)
        self.assertNotIn("agent-3", agent_by_id)
        self.assertEqual(content.lifecycle_colors, ("blue", "red"))
        self.assertNotIn(
            3,
            {
                layer_id
                for agent in content.agents
                for layer_id in agent.layer_ids
            },
        )

    def test_real_manual_third_layer_remains_in_condition_content(self) -> None:
        layer = SimpleNamespace(
            layer_id=3,
            layer_kind="manual",
            nodes=[_node("agent-3", "agent")],
            membership={},
        )

        content = build_sim_loop_content(
            layers=[layer],
            agent_descriptors={"agent-3": {"agent_type": "citizen"}},
            generator_descriptors={},
            lifecycle_colors=[],
            resolve_cluster_membership_fn=lambda current: current.membership,
            is_agent_identifier_fn=_is_agent,
            is_generator_identifier_fn=_is_generator,
        )

        self.assertEqual(content.agents[0].layer_ids, (3,))
        self.assertEqual(content.execution_options, ("agent-3",))

    def test_execution_plan_preserves_duplicate_tags_and_payload_shape(self) -> None:
        content = SimLoopContent(
            blocks=(
                SimLoopBlockContent(
                    "cluster-1",
                    "cluster",
                    ("agent-1", "agent-2"),
                ),
                SimLoopBlockContent("generator-1", "generator"),
            ),
            agents=(),
            lifecycle_colors=(),
            execution_options=("cluster-1", "generator-1"),
        )
        plan = build_execution_plan_from_tags(
            ["cluster-1", "generator-1", "cluster-1"],
            content,
        )

        self.assertEqual(len(plan), 3)
        self.assertEqual(
            [step["element_type"] for step in plan],
            ["Agent", "Generator", "Agent"],
        )
        self.assertEqual(set(plan[0]["element_ids"]), {"agent-1", "agent-2"})
        self.assertEqual(plan[1]["element_ids"], ["generator-1"])
        self.assertEqual(set(plan[2]["element_ids"]), {"agent-1", "agent-2"})
        self.assertTrue(all(step["action"] == "dock_and_send" for step in plan))


class SimLoopConditionalContractTests(unittest.TestCase):
    def test_artifact_schema_one_is_authoritative_and_prototypes_are_rejected(
        self,
    ) -> None:
        self.assertEqual(ARTIFACT_SCHEMA_VERSION, 1)
        for prototype_version in (8, 9):
            with self.assertRaisesRegex(
                ArtifactUnsupportedVersionError,
                f"Unsupported artifact schema_version: {prototype_version}",
            ):
                validate_artifact_payload(
                    {
                        "meta": {
                            "kind": "simulation_design_artifact",
                            "schema_version": prototype_version,
                        }
                    }
                )

    def test_rows_round_trip_preserves_custom_ids_and_stage_zero(self) -> None:
        rows = [
            {
                "flow_id": "research_path",
                "stage_index": 0,
                "layer_id": 2,
                "trigger_color": "red",
                "agent_type": "citizen",
                "agent_ids": ["agent-10", "agent-2", "agent-2"],
                "action": "dock_and_send",
            },
            {
                "flow_id": "research_path",
                "stage_index": 1,
                "generator_id": "generator-2",
                "action": "dock_and_send",
            },
            {
                "flow_id": "flow_7",
                "stage_index": 0,
                "generator_id": "generator-1",
                "action": "dock_and_send",
            },
            {
                "flow_id": "flow_7",
                "stage_index": 1,
                "generator_id": "generator-2",
                "action": "dock_and_send",
            },
        ]

        config = conditional_execution_config_from_rows(rows)
        restored = conditional_execution_rows_from_config(config)

        self.assertEqual(restored, _normalize_conditional_execution_rows(rows))
        self.assertEqual(
            [row["stage_index"] for row in restored],
            [0, 1, 0, 1],
        )
        scheduler = ConditionalExecutionScheduler(config)
        self.assertTrue(scheduler.enabled)
        self.assertEqual(
            [flow.flow_id for flow in scheduler.flows],
            ["flow_7", "research_path"],
        )
        generator_flow = next(
            flow for flow in scheduler.flows if flow.flow_id == "flow_7"
        )
        self.assertTrue(
            all(stage.is_generator_stage for stage in generator_flow.stages)
        )
        research_flow = next(
            flow for flow in scheduler.flows if flow.flow_id == "research_path"
        )
        self.assertEqual(
            research_flow.stages[0].agent_ids,
            ("agent-2", "agent-10"),
        )

    def test_scheduler_enforces_specific_agent_ids_for_source_and_receiver(
        self,
    ) -> None:
        class DummyAgent:
            element_type = "agent"
            agent_type = "citizen"

            def dock_and_send(self) -> None:
                return None

        elements = {
            "agent-1": DummyAgent(),
            "agent-2": DummyAgent(),
            "agent-3": DummyAgent(),
        }
        scheduler = ConditionalExecutionScheduler(
            {
                "flows": [
                    {
                        "flow_id": "flow_0",
                        "stages": [
                            {
                                "agent_type": "citizen",
                                "agent_ids": ["agent-1"],
                                "action": "dock_and_send",
                            },
                            {
                                "agent_type": "citizen",
                                "agent_ids": ["agent-2"],
                                "action": "dock_and_send",
                            },
                        ],
                    }
                ]
            }
        )
        accessors = ConditionalMatchAccessors(
            get_element=lambda element_id: elements.get(str(element_id)),
            is_active=lambda _element_id: True,
            is_terminal=lambda _element_id: False,
            get_agent_color=lambda _element_id: "white",
            element_in_layer=lambda _element_id, _layer_id: True,
        )
        action_result = {
            "results": [
                {
                    "allowed": True,
                    "payload": {"receiver_id": "agent-2"},
                },
                {
                    "allowed": True,
                    "payload": {"receiver_id": "agent-3"},
                },
            ]
        }

        accepted = scheduler.root_requests_after_execution(
            element_id="agent-1",
            action="dock_and_send",
            action_result=action_result,
            accessors=accessors,
        )
        rejected = scheduler.root_requests_after_execution(
            element_id="agent-3",
            action="dock_and_send",
            action_result=action_result,
            accessors=accessors,
        )

        self.assertEqual(
            [request["element_id"] for request in accepted["requests"]],
            ["agent-2"],
        )
        self.assertEqual(accepted["skips"][0]["reason"], "agent_id_mismatch")
        self.assertEqual(rejected["requests"], [])
        self.assertEqual(rejected["skips"][0]["reason"], "agent_id_mismatch")

    def test_canvas_uses_first_stage_as_source_next_stage_as_target_and_escapes(
        self,
    ) -> None:
        content = SimLoopContent(
            blocks=(
                SimLoopBlockContent(
                    "cluster-1",
                    "cluster",
                    ("agent-1", "agent-2"),
                ),
                SimLoopBlockContent("generator-1", "generator"),
                SimLoopBlockContent("generator-2", "generator"),
            ),
            agents=(
                SimLoopAgentContent("agent-1", (1,), "citizen"),
                SimLoopAgentContent("agent-2", (2,), "<analyst>"),
            ),
            lifecycle_colors=("red",),
            execution_options=("cluster-1", "generator-1", "generator-2"),
        )
        flows = [
            {
                "flow_id": "flow_0",
                "stages": [
                    {
                        "layer_id": 1,
                        "agent_type": "citizen",
                        "trigger_color": "red",
                        "action": "dock_and_send",
                    },
                    {
                        "generator_id": "generator-2",
                        "action": "dock_and_send",
                    },
                ],
            },
            {
                "flow_id": "flow_1",
                "stages": [
                    {
                        "generator_id": "generator-1",
                        "action": "dock_and_send",
                    },
                    {
                        "generator_id": "generator-2",
                        "action": "dock_and_send",
                    },
                ],
            },
        ]

        routes = _sim_loop_flow_routes(
            ["cluster-1", "generator-1", "generator-2"],
            flows,
            content,
        )
        self.assertEqual(
            routes["flow_0"].source_matches[0]["element_ids"],
            ["agent-1"],
        )
        self.assertEqual(
            routes["flow_0"].target_matches[2]["element_ids"],
            ["generator-2"],
        )
        self.assertEqual(
            routes["flow_1"].source_matches[1]["element_ids"],
            ["generator-1"],
        )
        self.assertEqual(
            routes["flow_1"].target_matches[2]["element_ids"],
            ["generator-2"],
        )

        html = _build_sim_loop_canvas_html(
            ["cluster-1", "generator-1", "generator-2"],
            flows,
            content,
        )
        self.assertIn("Lifecycle: red", html)
        self.assertIn("agent-1", html)
        self.assertNotIn("<analyst>", html)
        self.assertIn("&lt;analyst&gt;", html)
        self.assertNotIn("agent-20", html)
        self.assertEqual(
            html.count('class="slm-route-path slm-route-incoming"'),
            2,
        )
        self.assertEqual(
            html.count('class="slm-route-path slm-route-outgoing"'),
            2,
        )
        self.assertEqual(html.count("marker-end="), 2)
        self.assertEqual(html.count("marker-start="), 2)
        self.assertRegex(
            html,
            r"generator-2</span>.*Flow 01.*Flow 02",
        )

    def test_all_source_target_type_combinations_match_immediate_stage(self) -> None:
        content = SimLoopContent(
            blocks=(
                SimLoopBlockContent("cluster-1", "cluster", ("agent-1",)),
                SimLoopBlockContent("cluster-2", "cluster", ("agent-2",)),
                SimLoopBlockContent("generator-1", "generator"),
                SimLoopBlockContent("generator-2", "generator"),
            ),
            agents=(
                SimLoopAgentContent("agent-1", (1,), "citizen"),
                SimLoopAgentContent("agent-2", (2,), "analyst"),
            ),
            lifecycle_colors=("blue",),
            execution_options=(
                "cluster-1",
                "cluster-2",
                "generator-1",
                "generator-2",
            ),
        )
        agent_source = {
            "layer_id": 1,
            "agent_type": "citizen",
            "action": "dock_and_send",
        }
        agent_target = {
            "layer_id": 2,
            "agent_type": "analyst",
            "trigger_color": "blue",
            "action": "dock_and_send",
        }
        generator_source = {
            "generator_id": "generator-1",
            "action": "dock_and_send",
        }
        generator_target = {
            "generator_id": "generator-2",
            "action": "dock_and_send",
        }
        flows = [
            {"flow_id": "flow_0", "stages": [agent_source, agent_target]},
            {"flow_id": "flow_1", "stages": [agent_source, generator_target]},
            {"flow_id": "flow_2", "stages": [generator_source, agent_target]},
            {"flow_id": "flow_3", "stages": [generator_source, generator_target]},
        ]

        routes = _sim_loop_flow_routes(
            list(content.execution_options),
            flows,
            content,
        )

        self.assertEqual(set(routes["flow_0"].source_matches), {0})
        self.assertEqual(set(routes["flow_0"].target_matches), {1})
        self.assertEqual(set(routes["flow_1"].source_matches), {0})
        self.assertEqual(set(routes["flow_1"].target_matches), {3})
        self.assertEqual(set(routes["flow_2"].source_matches), {2})
        self.assertEqual(set(routes["flow_2"].target_matches), {1})
        self.assertEqual(set(routes["flow_3"].source_matches), {2})
        self.assertEqual(set(routes["flow_3"].target_matches), {3})

    def test_targets_cover_duplicates_ignore_runtime_color_and_stop_at_stage_two(
        self,
    ) -> None:
        content = SimLoopContent(
            blocks=(
                SimLoopBlockContent("cluster-1", "cluster", ("agent-1",)),
                SimLoopBlockContent(
                    "cluster-2",
                    "cluster",
                    ("agent-2", "agent-3"),
                ),
                SimLoopBlockContent("generator-1", "generator"),
            ),
            agents=(
                SimLoopAgentContent("agent-1", (1,), "citizen"),
                SimLoopAgentContent("agent-2", (2,), "analyst"),
                SimLoopAgentContent("agent-3", (2,), "analyst"),
            ),
            lifecycle_colors=("yellow",),
            execution_options=("cluster-1", "cluster-2", "generator-1"),
        )
        flow = {
            "flow_id": "flow_0",
            "stages": [
                {"layer_id": 1, "action": "dock_and_send"},
                {
                    "layer_id": 2,
                    "agent_type": "analyst",
                    "trigger_color": "yellow",
                    "action": "dock_and_send",
                },
                {
                    "generator_id": "generator-1",
                    "action": "dock_and_send",
                },
            ],
        }
        order = ["cluster-1", "cluster-2", "cluster-2", "generator-1"]

        route = _sim_loop_flow_routes(order, [flow], content)["flow_0"]
        self.assertEqual(set(route.source_matches), {0})
        self.assertEqual(set(route.target_matches), {1, 2})
        self.assertNotIn(3, route.target_matches)
        self.assertEqual(
            route.target_matches[1]["element_ids"],
            ["agent-2", "agent-3"],
        )

        targeted_flow = {
            "flow_id": "flow_1",
            "stages": [
                {"layer_id": 1, "action": "dock_and_send"},
                {
                    "layer_id": 2,
                    "agent_type": "analyst",
                    "agent_ids": ["agent-2"],
                    "trigger_color": "yellow",
                    "action": "dock_and_send",
                },
            ],
        }
        targeted_route = _sim_loop_flow_routes(
            order,
            [targeted_flow],
            content,
        )["flow_1"]
        self.assertEqual(
            targeted_route.target_matches[1]["element_ids"],
            ["agent-2"],
        )
        self.assertEqual(
            targeted_route.target_matches[2]["element_ids"],
            ["agent-2"],
        )

        html = _build_sim_loop_canvas_html(order, [flow], content)
        self.assertEqual(
            html.count('class="slm-route-path slm-route-outgoing"'),
            2,
        )
        self.assertIn("grid-row:1/6", html)

    def test_same_block_offsets_routes_and_missing_target_is_partial(self) -> None:
        content = SimLoopContent(
            blocks=(
                SimLoopBlockContent(
                    "cluster-1",
                    "cluster",
                    ("agent-1", "agent-2"),
                ),
            ),
            agents=(
                SimLoopAgentContent("agent-1", (1,), "citizen"),
                SimLoopAgentContent("agent-2", (2,), "analyst"),
            ),
            lifecycle_colors=(),
            execution_options=("cluster-1",),
        )
        same_block_flow = {
            "flow_id": "flow_0",
            "stages": [
                {"layer_id": 1, "action": "dock_and_send"},
                {"layer_id": 2, "action": "dock_and_send"},
            ],
        }
        html = _build_sim_loop_canvas_html(
            ["cluster-1"],
            [same_block_flow],
            content,
        )
        incoming_origin = re.search(
            r'slm-route-origin-incoming" cx="[0-9.]+" cy="([0-9.]+)"',
            html,
        )
        outgoing_origin = re.search(
            r'slm-route-origin-outgoing" cx="[0-9.]+" cy="([0-9.]+)"',
            html,
        )
        self.assertIsNotNone(incoming_origin)
        self.assertIsNotNone(outgoing_origin)
        self.assertNotEqual(
            incoming_origin.group(1),
            outgoing_origin.group(1),
        )

        same_row_flow = {
            "flow_id": "flow_0",
            "stages": [
                {"layer_id": 1, "action": "dock_and_send"},
                {"layer_id": 1, "action": "dock_and_send"},
            ],
        }
        same_row_html = _build_sim_loop_canvas_html(
            ["cluster-1"],
            [same_row_flow],
            content,
        )
        self.assertEqual(
            same_row_html.count('class="slm-flow-badge"'),
            1,
        )

        missing_target_flow = {
            "flow_id": "flow_1",
            "stages": [
                {"layer_id": 1, "action": "dock_and_send"},
                {
                    "generator_id": "generator-missing",
                    "action": "dock_and_send",
                },
            ],
        }
        partial_html = _build_sim_loop_canvas_html(
            ["cluster-1"],
            [missing_target_flow],
            content,
        )
        self.assertIn(
            "Next stage has no matching execution block.",
            partial_html,
        )
        self.assertEqual(
            partial_html.count('class="slm-route-path slm-route-incoming"'),
            1,
        )
        self.assertNotIn(
            'class="slm-route-path slm-route-outgoing"',
            partial_html,
        )
        self.assertNotIn(
            '<aside class="slm-conditional slm-flow-card '
            'slm-flow-card-unmatched"',
            partial_html,
        )

    def test_missing_source_has_no_routes_or_target_badges(self) -> None:
        content = SimLoopContent(
            blocks=(
                SimLoopBlockContent("cluster-1", "cluster", ("agent-1",)),
            ),
            agents=(SimLoopAgentContent("agent-1", (1,), "citizen"),),
            lifecycle_colors=(),
            execution_options=("cluster-1",),
        )
        flow = {
            "flow_id": "flow_0",
            "stages": [
                {
                    "generator_id": "generator-missing",
                    "action": "dock_and_send",
                },
                {"layer_id": 1, "action": "dock_and_send"},
            ],
        }

        html = _build_sim_loop_canvas_html(["cluster-1"], [flow], content)

        self.assertIn(
            '<aside class="slm-conditional slm-flow-card '
            'slm-flow-card-unmatched"',
            html,
        )
        self.assertNotIn('class="slm-route-path', html)
        self.assertNotIn('class="slm-flow-badge"', html)

    def test_overlapping_source_target_intervals_allocate_separate_lanes(
        self,
    ) -> None:
        content = SimLoopContent(
            blocks=tuple(
                SimLoopBlockContent(
                    f"cluster-{index}",
                    "cluster",
                    (f"agent-{index}",),
                )
                for index in range(1, 5)
            ),
            agents=tuple(
                SimLoopAgentContent(
                    f"agent-{index}",
                    (index,),
                    f"type-{index}",
                )
                for index in range(1, 5)
            ),
            lifecycle_colors=(),
            execution_options=tuple(
                f"cluster-{index}" for index in range(1, 5)
            ),
        )
        flows = [
            {
                "flow_id": "flow_0",
                "stages": [
                    {"layer_id": 1, "action": "dock_and_send"},
                    {"layer_id": 3, "action": "dock_and_send"},
                ],
            },
            {
                "flow_id": "flow_1",
                "stages": [
                    {"layer_id": 2, "action": "dock_and_send"},
                    {"layer_id": 4, "action": "dock_and_send"},
                ],
            },
        ]

        html = _build_sim_loop_canvas_html(
            list(content.execution_options),
            flows,
            content,
        )

        self.assertIn("grid-column:3;grid-row:1/6", html)
        self.assertIn("grid-column:5;grid-row:3/8", html)
        self.assertEqual(
            html.count('class="slm-route-path slm-route-incoming"'),
            2,
        )
        self.assertEqual(
            html.count('class="slm-route-path slm-route-outgoing"'),
            2,
        )


class SimLoopStreamlitTests(unittest.TestCase):
    SOURCE = """
import streamlit as st
st.session_state.setdefault("is_network_locked", True)
st.session_state.setdefault("abm_design_locked", True)
from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopAgentContent, SimLoopBlockContent, SimLoopContent,
    render_sim_loop_config,
)

content = SimLoopContent(
    blocks=(
        SimLoopBlockContent(
            "cluster-1",
            "cluster",
            ("agent-1", "agent-2", "agent-3"),
        ),
        SimLoopBlockContent("generator-1", "generator"),
        SimLoopBlockContent("generator-2", "generator"),
    ),
    agents=(
        SimLoopAgentContent("agent-1", (1,), "citizen"),
        SimLoopAgentContent("agent-2", (2,), "analyst"),
        SimLoopAgentContent("agent-3", (1, 2), "citizen"),
    ),
    lifecycle_colors=("red", "blue"),
    execution_options=("cluster-1", "generator-1", "generator-2"),
)
render_sim_loop_config(
    content,
    llm_locked=True,
    provider_locked=True,
)
"""

    def test_specific_agent_options_follow_type_and_layer_and_freeze_on_add(
        self,
    ) -> None:
        app = AppTest.from_string(self.SOURCE, default_timeout=20).run(
            timeout=20
        )
        self.assertEqual(list(app.exception), [])
        self.assertEqual(
            list(app.selectbox(key="sim_loop_agent_layer").options),
            ["Any layer", "Layer 1", "Layer 2"],
        )
        self.assertEqual(
            [
                widget
                for widget in app.multiselect
                if widget.key == "sim_loop_agent_ids"
            ],
            [],
        )

        app.selectbox(key="sim_loop_agent_type").select("citizen").run(
            timeout=20
        )
        agent_picker = app.multiselect(key="sim_loop_agent_ids")
        self.assertEqual(
            list(agent_picker.options),
            ["agent-1", "agent-3"],
        )
        agent_picker.set_value(["agent-1"]).run(timeout=20)

        app.selectbox(key="sim_loop_agent_layer").select(2).run(timeout=20)
        agent_picker = app.multiselect(key="sim_loop_agent_ids")
        self.assertEqual(list(agent_picker.options), ["agent-3"])
        self.assertEqual(app.session_state["sim_loop_agent_ids"], [])
        agent_picker.set_value(["agent-3"]).run(timeout=20)
        app.button(key="sim_loop_commit_agent_condition_btn").click().run(
            timeout=20
        )
        self.assertEqual(
            app.session_state["sim_loop_draft_stages"],
            [
                {
                    "action": "dock_and_send",
                    "layer_id": 2,
                    "agent_type": "citizen",
                    "agent_ids": ["agent-3"],
                }
            ],
        )

        app.selectbox(key="sim_loop_agent_type").select(None).run(timeout=20)
        self.assertEqual(app.session_state["sim_loop_agent_ids"], [])
        self.assertEqual(
            [
                widget
                for widget in app.multiselect
                if widget.key == "sim_loop_agent_ids"
            ],
            [],
        )
        self.assertEqual(
            app.session_state["sim_loop_draft_stages"][0]["agent_ids"],
            ["agent-3"],
        )

    def test_real_authoring_generator_flow_lock_and_retaining_unlock(self) -> None:
        app = AppTest.from_string(self.SOURCE, default_timeout=20).run(timeout=20)
        self.assertEqual(list(app.exception), [])
        self.assertEqual(app.session_state["conditional_execution_rows"], [])

        app.button(key="sim_loop_add_tag_btn").click().run(timeout=20)
        app.selectbox(key="sim_loop_tag_picker").select("generator-1").run(
            timeout=20
        )
        app.button(key="sim_loop_add_tag_btn").click().run(timeout=20)
        self.assertEqual(
            app.session_state["sim_loop_ordered_tags"],
            ["cluster-1", "generator-1"],
        )

        app.button(key="sim_loop_commit_generator_stage_btn").click().run(
            timeout=20
        )
        app.selectbox(key="sim_loop_generator_picker").select("generator-2").run(
            timeout=20
        )
        app.button(key="sim_loop_commit_generator_stage_btn").click().run(
            timeout=20
        )
        app.button(key="sim_loop_add_flow_btn").click().run(timeout=20)
        self.assertEqual(
            [
                row["generator_id"]
                for row in app.session_state["conditional_execution_rows"]
            ],
            ["generator-1", "generator-2"],
        )

        app.button(key="lock_sim_loop_btn").click().run(timeout=20)
        self.assertTrue(app.session_state["sim_loop_locked"])
        self.assertEqual(
            app.session_state["locked_conditional_execution"]["flows"][0][
                "flow_id"
            ],
            "flow_0",
        )
        app.button(key="unlock_sim_loop_btn").click().run(timeout=20)
        self.assertFalse(app.session_state["sim_loop_locked"])
        self.assertEqual(app.session_state["sim_loop_ordered_tags"], ["cluster-1", "generator-1"])
        self.assertEqual(len(app.session_state["conditional_execution_rows"]), 2)
        self.assertEqual(
            app.session_state["locked_conditional_execution"],
            {"flows": []},
        )

    def test_targeted_flow_removal(self) -> None:
        app = AppTest.from_string(self.SOURCE, default_timeout=20)
        app.session_state["conditional_execution_rows"] = [
            {
                "flow_id": "flow_0",
                "stage_index": 0,
                "generator_id": "generator-1",
                "action": "dock_and_send",
            },
            {
                "flow_id": "flow_0",
                "stage_index": 1,
                "generator_id": "generator-2",
                "action": "dock_and_send",
            },
            {
                "flow_id": "flow_4",
                "stage_index": 0,
                "layer_id": 1,
                "action": "dock_and_send",
            },
            {
                "flow_id": "flow_4",
                "stage_index": 1,
                "generator_id": "generator-1",
                "action": "dock_and_send",
            },
        ]
        app.run(timeout=20)
        app.multiselect(key="sim_loop_flows_to_remove").set_value(
            ["flow_0"]
        ).run(timeout=20)
        app.button(key="sim_loop_clear_flows_btn").click().run(timeout=20)

        self.assertEqual(list(app.exception), [])
        self.assertEqual(
            {
                row["flow_id"]
                for row in app.session_state["conditional_execution_rows"]
            },
            {"flow_4"},
        )

    def test_canvas_toolbar_persists_and_locked_loop_can_unlock(self) -> None:
        app = AppTest.from_string(self.SOURCE, default_timeout=20).run(timeout=20)
        app.slider(key="sim_loop_canvas_zoom").set_value(130).run(timeout=20)
        app.button(key="sim_loop_toggle_fullscreen_btn").click().run(timeout=20)
        self.assertEqual(app.session_state["sim_loop_canvas_zoom"], 130)
        self.assertTrue(app.session_state["sim_loop_canvas_fullscreen"])
        self.assertEqual(
            app.button(key="sim_loop_toggle_fullscreen_btn").label,
            "Exit full screen",
        )
        app.button(key="sim_loop_toggle_fullscreen_btn").click().run(timeout=20)
        self.assertFalse(app.session_state["sim_loop_canvas_fullscreen"])

        locked = AppTest.from_string(self.SOURCE, default_timeout=20)
        locked.session_state["sim_loop_locked"] = True
        locked.session_state["sim_loop_ordered_tags"] = ["cluster-1"]
        locked.session_state["locked_execution_plan"] = [
            {
                "step_id": "cluster_cycle_0_cluster-1",
                "type": "element_cycle",
                "element_ids": ["agent-1", "agent-2"],
                "element_type": "Agent",
                "action": "dock_and_send",
            }
        ]
        locked.session_state["locked_conditional_execution"] = {"flows": []}
        locked.run(timeout=20)
        self.assertFalse(locked.button(key="unlock_sim_loop_btn").disabled)
        locked.button(key="unlock_sim_loop_btn").click().run(timeout=20)
        self.assertFalse(locked.session_state["sim_loop_locked"])

    def test_locked_loop_cannot_unlock_while_simulation_is_active(self) -> None:
        app = AppTest.from_string(self.SOURCE, default_timeout=20)
        app.session_state["sim_loop_locked"] = True
        app.session_state["sim_loop_ordered_tags"] = ["cluster-1"]
        app.session_state["locked_execution_plan"] = [
            {
                "step_id": "cluster_cycle_0_cluster-1",
                "type": "element_cycle",
                "element_ids": ["agent-1", "agent-2"],
                "element_type": "Agent",
                "action": "dock_and_send",
            }
        ]
        app.session_state["locked_conditional_execution"] = {"flows": []}
        app.session_state["simulation_headless_project_active"] = True

        app.run(timeout=20)

        self.assertTrue(app.button(key="unlock_sim_loop_btn").disabled)
        self.assertTrue(app.session_state["sim_loop_locked"])
        self.assertEqual(
            app.session_state["locked_execution_plan"][0]["step_id"],
            "cluster_cycle_0_cluster-1",
        )


if __name__ == "__main__":
    unittest.main()
