"""The generator max_tool_tasks setting persists, freezes and imports.

Covers the shared validator, descriptor normalization, the publish
transaction, Step 0 freezing, isolated-layer export/import, and frozen-run
isolation from later draft edits.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from pathlib import Path

import pytest

from simulation_engine.interface_designs import contract_builder_helpers as cbh
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.sub_agents.generator_settings import (
    DEFAULT_GENERATOR_MAX_TOOL_TASKS,
    validate_generator_task_limit,
)


INTERFACE_PATH = (
    Path(__file__).resolve().parents[1]
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)


def _source_of(name: str) -> str:
    """Extract one function's source from the dotted interface module."""
    module = ast.parse(INTERFACE_PATH.read_text(encoding="utf-8"))
    node = next(
        item
        for item in module.body
        if isinstance(item, ast.FunctionDef) and item.name == name
    )
    return ast.get_source_segment(
        INTERFACE_PATH.read_text(encoding="utf-8"),
        node,
    ) or ""


def _legacy_draft() -> dict:
    draft = cbh.default_editor_draft(cbh.CONTRACT_KIND_GENERATOR, narrative="N")
    draft.update(
        role_operational_scope="Notify affected reachable parties.",
        tool_planning_policy="Act on a visible hazard.",
        content_requirements="Include hazard and area.",
    )
    return draft


def test_shared_validator_boundary() -> None:
    assert DEFAULT_GENERATOR_MAX_TOOL_TASKS == 50
    assert validate_generator_task_limit(50, generator_id="g") == 50
    assert validate_generator_task_limit(9007199254740993, generator_id="g") == (
        9007199254740993
    )
    for bad in (None, True, False, 1.5, 0, -1, "100"):
        with pytest.raises(ValueError):
            validate_generator_task_limit(bad, generator_id="g")
    # The error identifies the generator and the requirement.
    with pytest.raises(ValueError) as info:
        validate_generator_task_limit(0, generator_id="generator-9")
    assert "generator-9" in str(info.value)
    assert "max_tool_tasks must be a whole number of 1 or greater" in str(info.value)


def test_descriptor_defaults_and_normalization() -> None:
    defaults = pte.default_generator_settings("generator-1")
    assert defaults["max_tool_tasks"] == 50

    # A legacy descriptor missing the field resolves to the default.
    legacy = pte._normalized_generator_settings(
        {"id": "generator-1", "contract": "c"}, element_id="generator-1"
    )
    assert legacy["max_tool_tasks"] == 50

    # A configured value survives normalization exactly.
    configured = pte._normalized_generator_settings(
        {"id": "generator-1", "max_tool_tasks": 150}, element_id="generator-1"
    )
    assert configured["max_tool_tasks"] == 150

    # Invalid typed values are rejected with the generator identified.
    for bad in (None, True, 1.5, "100", 0, -3):
        with pytest.raises(ValueError) as info:
            pte._normalized_generator_settings(
                {"id": "generator-1", "max_tool_tasks": bad},
                element_id="generator-1",
            )
        assert "generator-1" in str(info.value)


def test_publish_transaction_copies_validated_integer_into_both_forms() -> None:
    namespace = {
        "Any": object,
        "cbh": cbh,
        "pte": pte,
        "deepcopy": deepcopy,
        "validate_generator_task_limit": validate_generator_task_limit,
        "DEFAULT_GENERATOR_MAX_TOOL_TASKS": DEFAULT_GENERATOR_MAX_TOOL_TASKS,
        "_commit_topology_state_transaction": lambda mutate: (
            mutate(state),
            state,
        ),
    }
    exec(_source_of("_publish_generator_contract_transaction"), namespace)

    state = pte.TopologyEditorState()
    pte.add_layer(state)
    node = pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=1)
    draft = _legacy_draft()
    draft["max_tool_tasks"] = 150

    namespace["_publish_generator_contract_transaction"](
        node.id,
        contract_text="contract",
        draft=draft,
    )

    form = pte.get_layer(state, pte.node_layer_id(node)).node_form[node.id]
    descriptor = state.generator_descriptors[node.id]
    # Both stored representations carry the exact validated integer.
    assert form["max_tool_tasks"] == 150
    assert descriptor["max_tool_tasks"] == 150
    assert form[cbh.BUILDER_STATE_KEY]["max_tool_tasks"] == 150
    assert descriptor[cbh.BUILDER_STATE_KEY]["max_tool_tasks"] == 150
    # A legacy draft without the field publishes the default.
    draft.pop("max_tool_tasks")
    namespace["_publish_generator_contract_transaction"](
        node.id,
        contract_text="contract",
        draft=deepcopy(draft),
    )
    form = pte.get_layer(state, pte.node_layer_id(node)).node_form[node.id]
    assert form["max_tool_tasks"] == 50
    # An invalid draft is refused before any descriptor is written.
    before = deepcopy(form)
    draft["max_tool_tasks"] = "100"
    with pytest.raises(ValueError):
        namespace["_publish_generator_contract_transaction"](
            node.id,
            contract_text="contract",
            draft=deepcopy(draft),
        )
    assert pte.get_layer(state, pte.node_layer_id(node)).node_form[node.id] == before


def test_generator_form_defaults_and_descriptor_normalizer_carry_the_limit() -> None:
    namespace = {
        "Any": object,
        "cbh": cbh,
        "normalize_generator_abm_access": pte.normalize_generator_abm_access,
        "validate_generator_task_limit": validate_generator_task_limit,
        "DEFAULT_GENERATOR_MAX_TOOL_TASKS": DEFAULT_GENERATOR_MAX_TOOL_TASKS,
    }
    exec(_source_of("generator_form_defaults"), namespace)
    exec(_source_of("normalize_generator_descriptor"), namespace)

    defaults = namespace["generator_form_defaults"](
        {"id": "generator-1", "narrative": "kept"}
    )
    assert defaults["max_tool_tasks"] == 50
    assert defaults["narrative"] == "kept"

    carried = namespace["generator_form_defaults"](
        {"id": "generator-1", "max_tool_tasks": 100}
    )
    assert carried["max_tool_tasks"] == 100

    normalized = namespace["normalize_generator_descriptor"](
        {"id": "generator-2", "max_tool_tasks": 150}, generator_id="generator-2"
    )
    assert normalized["max_tool_tasks"] == 150
    for bad in (None, True, 1.5, "100", 0, -3):
        with pytest.raises(ValueError):
            namespace["normalize_generator_descriptor"](
                {"id": "generator-2", "max_tool_tasks": bad},
                generator_id="generator-2",
            )


def test_export_import_round_trip_preserves_both_values(monkeypatch) -> None:
    # Import the dotted interface module through importlib (its filename is
    # not a valid module name).
    import importlib.util
    import streamlit as st

    spec = importlib.util.spec_from_file_location(
        "interface_v0_0004_1_under_test", INTERFACE_PATH
    )
    interface = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(interface)

    state = pte.TopologyEditorState()
    pte.add_layer(state)
    first = pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=1)
    second = pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=1)
    # Save through the production settings transaction (writes both the
    # descriptor and the node form) like the editor's save path does.
    pte.save_node_settings(
        state,
        first.id,
        label=pte.node_label(pte.get_node(state, first.id)),
        settings={"max_tool_tasks": 150},
    )
    # second keeps the default 50.

    payload = pte.to_unified_network_json(state)
    exported = payload["isolated_layers"][0]["network"]["standalone_nodes"]
    by_id = {node["element_id"]: node for node in exported}
    assert by_id[first.id]["max_tool_tasks"] == 150
    assert by_id[second.id]["max_tool_tasks"] == 50

    # Import into a fresh target layer through the production importer.
    monkeypatch.setattr(
        st,
        "session_state",
        type(
            "_SessionState",
            (),
            {
                "agent_descriptors": {},
                "generator_descriptors": {},
                "element_import_context": {},
            },
        )(),
        raising=False,
    )
    pte.add_layer(state)
    target_layer = state.layer_[1]
    upload = {
        "meta": {"kind": "isolated_layer_network", "layer_key": "l1"},
        "network": {
            "clusters": [],
            "standalone_nodes": deepcopy(exported),
            "edges": [],
        },
    }
    nodes, _edges = interface.resolve_uploaded_network_json(upload, target_layer)
    imported_ids = {node.id for node in nodes}
    assert imported_ids == {first.id, second.id}
    imported = st.session_state.generator_descriptors
    assert imported[first.id]["max_tool_tasks"] == 150
    assert imported[second.id]["max_tool_tasks"] == 50

    # A later invalid row must not install any earlier rows.
    imported.clear()
    st.session_state.element_import_context.clear()
    for bad in (None, True, 1.5, "100", 0, -3):
        bad_upload = deepcopy(upload)
        bad_upload["network"]["standalone_nodes"][1]["max_tool_tasks"] = bad
        with pytest.raises(ValueError, match=second.id):
            interface.resolve_uploaded_network_json(bad_upload, target_layer)
        assert imported == {}
        assert st.session_state.element_import_context == {}


def test_artifact_reopen_and_step_0_use_published_limit():
    from tests.structure_production_harness import Harness, agent, environment, generator, layer

    first, second = "feedback", "government"
    imported = [agent("resident", "resident"), generator(first), generator(second)]
    draft = _legacy_draft()
    contract = cbh.compile_contract_markdown(cbh.CONTRACT_KIND_GENERATOR, draft)
    imported[1].update(contract=contract, max_tool_tasks=150)
    with environment([layer("source", imported)]) as root:
        h = Harness(root).start()
        h.import_network()
        h.reopen(h.save("Generator limits"))
        assert h.state["generator_descriptors"][first]["max_tool_tasks"] == 150

        def reopen_editor(g):
            descriptor = h.state["generator_descriptors"][first]
            form = g["generator_form_defaults"](descriptor)
            for stored in (None, _legacy_draft()):
                form[cbh.BUILDER_STATE_KEY] = stored
                if stored:
                    del stored["max_tool_tasks"]
                loaded = g["_load_contract_editor_state"](first, form)["draft"]
                assert loaded["max_tool_tasks"] == 150
                # A restored buffer without max_tool_tasks retains its other pending edits.
                old = dict(loaded, content_requirements="Pending instructions")
                del old["max_tool_tasks"]
                h.state[g["_contract_editor_buffer_key"](first)] = old
                buffered = g["_get_contract_editor_buffered_draft"](
                    first, cbh.CONTRACT_KIND_GENERATOR, loaded
                )
                assert buffered["max_tool_tasks"] == 150
                assert buffered["content_requirements"] == "Pending instructions"
        h.call("reopen_editor", reopen_editor)
        h.lock_native()
        plan = h.step_0()
        assert {row["id"]: row["max_tool_tasks"] for row in plan["elements"]
                if row["type"] == "generator"} == {first: 150, second: 50}


def test_engine_materialization_rejects_invalid_frozen_limits() -> None:
    from simulation_engine.sub_agents import generator_main as gm

    for bad in (None, True, 1.5, "100", 0, -3):
        with pytest.raises(ValueError):
            gm.Generator("generator-1", max_tool_tasks=bad)
