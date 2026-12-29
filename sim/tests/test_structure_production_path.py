"""Structure authoring and validation through the production interface.

Each test runs the real ``interface_v0.0004_1.py`` in AppTest (see
``structure_production_harness``): a published fixture network is imported
through the real import function, the native locks use their real buttons,
structure edits use the workspace's own queued actions, and artifacts go
through the real serializer, repository and deferred restore. Step 0 comes
from the real ``build_step_0_plan`` and is loaded by the normal processor
entry point with a scripted provider. Nothing contacts a provider.

Fixture network (each imported layer's Agents form one cluster tag):

* layer-a: Agent E3 (type t3) in ``cluster-import__layer-a``; Generators E4-E7;
  routes E3 -> E5 and E3 -> E6.
* layer-b: Agent A3 (type resident) in ``cluster-import__layer-b``.
* layer-c: Agent A4 (type resident) in ``cluster-import__layer-c``.
"""
from __future__ import annotations

from copy import deepcopy
import dataclasses
import json
from pathlib import Path
import socket
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from structure_production_harness import Harness, agent, backend_load, environment, generator, layer  # noqa: E402

from simulation_engine.interface_designs import execution_canvas_view as canvas
from simulation_engine.interface_designs import execution_structures as xs

CA, CB, CC = "cluster-import__layer-a", "cluster-import__layer-b", "cluster-import__layer-c"
LAYERS = [
    layer("layer-a", [agent("E3", "t3"), generator("E4"), generator("E5"), generator("E6"), generator("E7")],
          [("E3", "E5"), ("E3", "E6")]),
    layer("layer-b", [agent("A3", "resident")]),
    layer("layer-c", [agent("A4", "resident")]),
]


@pytest.fixture(scope="module")
def workspace():
    with environment(LAYERS) as root:
        h = Harness(root).start()
        h.import_network()
        h.lock_native()
        h.project = h.view["active_simulation_project_id"]
        h.base = h.save("base")
        yield h


@pytest.fixture
def h(workspace):
    """The locked native workspace, restored from its saved base design."""
    if workspace.view["active_simulation_project_id"] != workspace.project:
        workspace.call("back", lambda g: g["_queue_simulation_project_switch"](workspace.project))
    workspace.reopen(workspace.base)
    assert not xs.has_design(workspace.view)
    return workspace


# --- helpers ------------------------------------------------------------------------------------


def pick(h, token):
    """Tag picker + Add, applied by the workspace."""
    h.state["sim_loop_tag_picker"] = token
    error = h.workspace_action("act_add_tag")
    assert not error, error


def act(h, name, *args):
    error = h.workspace_action(name, *args)
    assert not error, error


def owner_flows(plan):
    flows = {xs.OUTSIDE: plan["run_config"]["conditional_execution"]["flows"]}
    for sid, definition in (plan.get("structures") or {}).items():
        flows[sid] = definition["conditional_execution"]["flows"]
    return flows


def editable_rows(h):
    """Every scope's editable rows, read by switching to it as the scope selector does."""
    rows = {}
    for scope in xs.scope_ids(h.view):
        act(h, "act_switch", scope)
        rows[scope] = deepcopy(list(h.view["conditional_execution_rows"]))
    return rows


def snapshot(h):
    view = h.view
    return json.dumps({
        "design": view.get(xs.DESIGN_KEY),
        "rows": list(view.get("conditional_execution_rows") or []),
        "order": list(view.get("sim_loop_ordered_tags") or []),
        "locked": bool(view.get("sim_loop_locked")),
    }, sort_keys=True, default=str)


def candidates(h, scope, flow_id, stage_index):
    """Element IDs the canvas links into one stage card."""
    def read(state, content):
        plan = xs.plan_input(state, content, locked=bool(state.get("sim_loop_locked")))
        model = canvas.compute_structured_model(content, plan, signature="c" * 64)
        found = set()
        for route in model["routes"]:
            target = route.get("target") or ()
            if route["kind"] == "match" and tuple(target[:3]) == ("flow", flow_id, stage_index) and target[3] == scope:
                found.update(route["element_ids"])
        return sorted(found)
    return h.edit("candidates", read)


def save_reopen(h, name):
    artifact_id = h.save(name)
    h.reopen(artifact_id)
    return artifact_id


class NoNetwork:
    """Counts outbound connections; a provider call would need one."""

    def __enter__(self):
        self.calls = []
        self._connect, self._create = socket.socket.connect, socket.create_connection
        owner = self

        def connect(sock, address, *a, **k):
            owner.calls.append(address)
            raise OSError("network disabled in structure tests")

        socket.socket.connect = connect
        socket.create_connection = lambda address, *a, **k: connect(None, address)
        return self

    def __exit__(self, *exc):
        socket.socket.connect, socket.create_connection = self._connect, self._create


# --- 1. conditional flows stay with their owner after save and reopen ------------------------------


def _s1_local_flow(h):
    pick(h, "E6")                       # Outside order
    act(h, "act_create", 0)             # S1 after E6, now the editing scope
    pick(h, CA)                         # E3 joins S1 and is scheduled there
    pick(h, "E4")
    assert not h.commit_agent_stage(agent_type="t3")
    assert not h.commit_generator_stage("E4")
    assert not h.add_flow()


def test_s1_local_flow_is_not_copied_to_outside_after_reopen(h):
    _s1_local_flow(h)
    assert xs.active_scope(h.view) == "S1"           # S1 selected through lock and save
    assert not h.lock() and h.view["sim_loop_locked"]
    before = h.step_0()
    expected = owner_flows(before)
    assert expected[xs.OUTSIDE] == [] and len(expected["S1"]) == 1
    save_reopen(h, "s1-local")
    after = h.step_0()
    assert owner_flows(after) == expected
    assert after["run_config"]["conditional_execution"] == before["run_config"]["conditional_execution"]
    backend_load(after, h.root / "load_s1_local")
    assert not h.unlock()
    rows = editable_rows(h)
    assert rows[xs.OUTSIDE] == []
    assert [row["flow_id"] for row in rows["S1"]] == ["flow_0", "flow_0"]
    assert rows["S1"][1]["generator_id"] == "E4"


def test_locked_step0_dialog_and_inspection_use_frozen_production_design(h):
    from simulation_engine.interface_designs import dashboard_workflow_view as workflow

    _s1_local_flow(h)
    assert not h.lock()
    expected = h.step_0()
    h.call("visit_execution", lambda g: workflow.route(g["st"].session_state, workflow.STAGES[4]))
    scope = h.app.selectbox(key=canvas.LOCKED_SCOPE_KEY)
    scope.select(xs.OUTSIDE).run()
    h._check()
    assert any("Max concurrent LLM calls: 2" in c.value for c in h.app.caption)
    h.app.selectbox(key=canvas.LOCKED_SCOPE_KEY).select("S1").run()
    h._check()
    assert any("S1 order" in m.value for m in h.app.markdown)
    assert not any("Members:" in m.value or "E3, E4" in m.value for m in h.app.markdown)
    assert any("Initially active" in c.value for c in h.app.caption)
    assert any("E3" in t.value for t in h.app.text) and any("E4" in t.value for t in h.app.text)
    assert h.step_0() == expected
    h.click(key="preview_execution_step0")
    assert any(json.loads(j.value) == json.loads(json.dumps(expected)) for j in h.app.json), (
        [j.value[:100] for j in h.app.json], [e.value for e in h.app.error])
    assert any(b.label == "Download JSON" for b in h.app.get("download_button"))


def test_outside_flow_is_not_copied_into_an_empty_active_structure(h):
    pick(h, "E6")
    act(h, "act_create", 0)
    pick(h, CA)
    act(h, "act_switch", xs.OUTSIDE)
    assert not h.commit_generator_stage("E6")
    assert not h.commit_generator_stage("E7")
    assert not h.add_flow()
    act(h, "act_switch", "S1")                       # S1 has no local flows and stays selected
    assert not h.lock()
    before = owner_flows(h.step_0())
    assert len(before[xs.OUTSIDE]) == 1 and before["S1"] == []
    save_reopen(h, "outside-flow")
    assert owner_flows(h.step_0()) == before
    assert list(h.view["conditional_execution_rows"]) == [] or xs.active_scope(h.view) != "S1"
    assert not h.unlock()
    rows = editable_rows(h)
    assert rows["S1"] == []
    assert [row.get("generator_id") for row in rows[xs.OUTSIDE]] == ["E6", "E7"]


def test_legacy_flat_artifact_still_rebuilds_its_frozen_flows_from_rows(h):
    pick(h, "E6")
    assert not h.commit_generator_stage("E6")
    assert not h.commit_generator_stage("E7")
    assert not h.add_flow()
    assert not h.lock() and h.view["sim_loop_locked"]
    flows = owner_flows(h.step_0())[xs.OUTSIDE]

    def legacy(g):
        import streamlit as st
        snapshot_ = g["_serialize_simulation_design_artifact"]()
        section = dict(snapshot_.simulation_loop)
        assert "structure_design" not in section
        section["locked_conditional_execution"] = {"flows": []}   # older artifacts froze rows only
        legacy_snapshot = dataclasses.replace(snapshot_, simulation_loop=section)
        return g["ARTIFACT_REPOSITORY"].save(
            legacy_snapshot, project_id=st.session_state[g["ACTIVE_SIMULATION_PROJECT_KEY"]], name="legacy-flat",
        ).artifact_id

    h.reopen(h.call("legacy", legacy))
    plan = h.step_0()
    assert "structures" not in plan
    assert owner_flows(plan)[xs.OUTSIDE] == flows


# --- 2. prohibited peer routes are rejected before the UI locks -------------------------------------


def _peer_design(h, s2_member):
    pick(h, "E6")
    act(h, "act_create", 0)
    pick(h, CA)                                       # E3 in S1
    section_id = xs.section_of(h.view, "S1")["section_id"]
    act(h, "act_add_peer", section_id)                # S2, now the editing scope
    pick(h, s2_member)


def test_direct_route_between_peers_blocks_the_lock_and_keeps_the_design(h):
    _peer_design(h, "E5")                             # route E3 -> E5 joins peers S1 and S2
    before = snapshot(h)
    with NoNetwork() as network:
        error = h.lock()
    assert error and "'E3'" in error and "'E5'" in error and "peer" in error
    assert not h.view["sim_loop_locked"]
    assert "locked_structures" not in h.view or not h.view["locked_structures"]
    assert snapshot(h) == before
    assert network.calls == []
    assert any("'E5'" in issue for issue in h.edit("issues", lambda s, c: xs.design_issues(s, c)))


def test_route_to_outside_locks_exports_and_loads(h):
    _peer_design(h, "E7")                             # E5 stays Outside: E3 -> E5 is allowed
    with NoNetwork() as network:
        assert not h.lock()
        assert h.view["sim_loop_locked"]
        plan = h.step_0()
        engine, provider = backend_load(plan, h.root / "load_outside_route")
    assert network.calls == [] and provider.events == []
    assert sorted(plan["structures"]) == ["S1", "S2"]
    assert {"E3": ["E5", "E6"]}.items() <= {
        task["element_id"]: [c["element_id"] for c in task["element_connections"]]
        for task in plan["network"]["signaling_payload_batch"]
    }.items()
    assert sorted(engine.structure_plan.structures) == ["S1", "S2"]


def test_lock_validation_uses_the_network_step_0_exports(h):
    """The network-lock batch and the exposure batch Step 0 exports carry the same routes."""
    def routes(batch):
        return sorted((task["element_id"], c["element_id"]) for task in batch for c in task["element_connections"])
    exported = h.view["exposure_compilation"]["signaling_payload_batch"]
    assert routes(h.view["signaling_payload_batch"]) == routes(exported) == [("E3", "E5"), ("E3", "E6")]


# --- 3. structure state is cleared at project and prerequisite boundaries ---------------------------


def _s1_selected(h):
    pick(h, "E6")
    act(h, "act_create", 0)
    pick(h, CA)
    h.commit_agent_stage(agent_type="t3")             # a local draft stage
    assert xs.active_scope(h.view) == "S1"


def _assert_clean(h):
    view = h.view
    stale = [key for key, value in view.items() if str(key).startswith(("sim_structure_", "locked_structure"))
             and value not in (None, {}, [])]
    assert stale == []
    assert xs.active_scope(h.view) == xs.OUTSIDE and not xs.has_design(h.view)
    assert list(h.view["sim_loop_ordered_tags"]) == [] if "sim_loop_ordered_tags" in h.view else True
    assert not (h.view["sim_loop_draft_stages"] if "sim_loop_draft_stages" in h.view else [])
    fields = h.edit("draft", lambda s, c: xs.draft_step_0_fields(s, c))
    assert "structures" not in fields and "E3" not in json.dumps(fields)


def _new_project(h, name):
    return h.call("create_" + name, lambda g: g["ARTIFACT_REPOSITORY"].create_project(name).project_id)


def _switch(h, project_id):
    h.call("switch", lambda g: g["_queue_simulation_project_switch"](project_id))
    h.app.run()
    assert h.view["active_simulation_project_id"] == project_id


def test_switching_to_a_fresh_project_starts_in_outside(h):
    _s1_selected(h)
    _switch(h, _new_project(h, "Fresh B"))
    _assert_clean(h)


def test_switching_to_an_existing_project_restores_only_its_own_structures(h):
    # B's own design: S1 owns Generator E4 and has no Agents.
    pick(h, "E6")
    act(h, "act_create", 0)
    pick(h, "E4")
    project_b = _new_project(h, "Existing B")
    design_b = h.call("save_b", lambda g: g["ARTIFACT_REPOSITORY"].save(
        g["_serialize_simulation_design_artifact"](), project_id=project_b, name="b-design").artifact_id)
    h.reopen(h.base)
    _s1_selected(h)                                   # A: S1 owns E3 and has a draft
    _switch(h, project_b)
    _assert_clean(h)
    h.reopen(design_b)
    assert xs.structure_ids(h.view) == ["S1"]
    assert xs.members(h.view, "S1") == ["E4"]
    assert not h.view["sim_loop_draft_stages"]
    assert "E3" not in json.dumps(h.edit("draft", lambda s, c: xs.draft_step_0_fields(s, c)))


def test_upstream_reset_clears_a_locked_structured_design(h):
    _s1_selected(h)
    h.state["sim_loop_draft_stages"] = []
    assert not h.lock() and h.view["sim_loop_locked"]
    assert h.view["locked_structures"]
    # Grid/ABM invalidation runs the native downstream reset (the ABM unlock callback).
    h.call("abm_reset", lambda g: __import__(
        "simulation_engine.interface_designs.abm_grid_design_section", fromlist=["x"])._on_unlock_abm_design())
    assert not h.view["sim_loop_locked"]
    _assert_clean(h)
    assert xs.extend_step_0_plan({"run_config": {}}, h.view) == {"run_config": {}}


def test_scope_switch_still_keeps_each_scopes_draft(h):
    _s1_selected(h)
    section_id = xs.section_of(h.view, "S1")["section_id"]
    act(h, "act_add_peer", section_id)                # S2
    act(h, "act_switch", "S1")
    assert [stage.get("agent_type") for stage in h.view["sim_loop_draft_stages"]] == ["t3"]
    act(h, "act_switch", "S2")
    assert h.view["sim_loop_draft_stages"] == []
    act(h, "act_switch", "S1")
    assert [stage.get("agent_type") for stage in h.view["sim_loop_draft_stages"]] == ["t3"]


# --- 4. a stage keeps its authored target owner -------------------------------------------------------


def _s1_flow_to_outside_residents(h, *, explicit=(), schedule_a4=True):
    pick(h, "E6")
    if schedule_a4:
        pick(h, CC)                                   # A4 runs in the Outside order
    act(h, "act_create", len(xs.scope_order(h.view, xs.OUTSIDE)) - 1)
    pick(h, CA)
    assert not h.commit_agent_stage(agent_type="t3")
    assert not h.commit_agent_stage(agent_type="resident", agent_ids=explicit, target=xs.OUTSIDE)
    assert not h.add_flow()


def _s1_stage(h, flow_id="flow_0", index=1):
    rows = [row for row in xs.scope_rows(h.view, "S1") if row["flow_id"] == flow_id]
    return rows[index]


def _owner_label(h, index=1):
    return h.edit("owner", lambda s, c: xs.stage_owner_label(
        s, c, "S1", [r for r in xs.scope_rows(s, "S1") if r["flow_id"] == "flow_0"][index]))


def _exported_stage(plan, index=1):
    return plan["structures"]["S1"]["conditional_execution"]["flows"][0]["stages"][index]


def test_moving_a_matching_agent_keeps_the_outside_restriction(h):
    _s1_flow_to_outside_residents(h)
    assert "agent_ids" not in _s1_stage(h)            # both residents Outside: the predicate is exact
    assert candidates(h, "S1", "flow_0", 1) == ["A4"]
    act(h, "act_assign", "S1", CB)                    # A3 moves into S1; A4 stays Outside
    pick(h, CB)                                       # and A3 runs in S1's own order
    assert _s1_stage(h).get("agent_ids") == ["A4"]
    assert candidates(h, "S1", "flow_0", 1) == ["A4"]
    assert _owner_label(h) == xs.OUTSIDE
    local = _s1_stage(h, index=0)
    assert local.get("agent_type") == "t3" and "agent_ids" not in local     # local-target control
    assert not h.lock()
    plan = h.step_0()
    assert _exported_stage(plan)["agent_ids"] == ["A4"] and _exported_stage(plan)["agent_type"] == "resident"
    assert "agent_ids" not in _exported_stage(plan, 0)
    engine, provider = backend_load(plan, h.root / "load_owner")
    assert provider.events == []
    save_reopen(h, "owner")
    assert h.step_0()["structures"]["S1"]["conditional_execution"] == plan["structures"]["S1"]["conditional_execution"]
    assert candidates(h, "S1", "flow_0", 1) == ["A4"]
    assert not h.unlock()
    act(h, "act_switch", "S1")
    assert _s1_stage(h).get("agent_ids") == ["A4"]
    assert candidates(h, "S1", "flow_0", 1) == ["A4"]
    # The authored owner and predicate were saved with the stage.
    entry = h.view[xs.DESIGN_KEY][xs.STAGE_TARGETS_KEY]["S1"]["flow_0"][1]
    assert entry["target"] == xs.OUTSIDE and entry["authored"]["agent_type"] == "resident"
    assert "agent_ids" not in entry["authored"]


def test_moving_the_last_eligible_agent_is_refused_atomically(h):
    _s1_flow_to_outside_residents(h, schedule_a4=False)
    act(h, "act_assign", "S1", CB)
    assert _s1_stage(h).get("agent_ids") == ["A4"]
    before = snapshot(h)
    error = h.workspace_action("act_assign", "S1", CC)
    assert error and "S1 Flow 01 stage 2" in error and "Outside" in error
    assert snapshot(h) == before
    assert xs.members(h.view, "S1") == ["E3", "A3"]
    # Returning A3 recompiles against Outside again: both residents, so no ID list.
    assert not h.workspace_action("act_release", "S1", CB)
    assert "agent_ids" not in _s1_stage(h)
    assert xs.members(h.view, "S1") == ["E3"]


def test_explicit_agent_selection_is_preserved(h):
    _s1_flow_to_outside_residents(h, explicit=("A4",))
    assert _s1_stage(h).get("agent_ids") == ["A4"]
    act(h, "act_assign", "S1", CB)
    assert _s1_stage(h).get("agent_ids") == ["A4"]
    assert not h.lock()
    assert _exported_stage(h.step_0())["agent_ids"] == ["A4"]


def _strip_owner_metadata(h, name):
    """Save and reopen as an artifact written before stage owners were recorded."""
    def save(g):
        import streamlit as st
        snapshot_ = g["_serialize_simulation_design_artifact"]()
        section = deepcopy(dict(snapshot_.simulation_loop))
        section["structure_design"].pop("stage_targets", None)
        for bucket in section["structure_design"].get("scope_state", {}).values():
            for stage in bucket.get("sim_loop_draft_stages", []) or []:
                stage.pop("authored_stage", None)
        assert "stage_targets" not in json.dumps(section) and "authored_stage" not in json.dumps(section)
        return g["ARTIFACT_REPOSITORY"].save(
            dataclasses.replace(snapshot_, simulation_loop=section),
            project_id=st.session_state[g["ACTIVE_SIMULATION_PROJECT_KEY"]], name=name,
        ).artifact_id
    h.reopen(h.call(name, save))


def test_artifact_without_owner_metadata_infers_a_single_owner(h):
    _s1_flow_to_outside_residents(h)
    _strip_owner_metadata(h, "legacy-owner")
    assert "agent_ids" not in _s1_stage(h)
    act(h, "act_switch", "S1")
    act(h, "act_assign", "S1", CB)                    # every candidate was Outside: the owner is Outside
    assert _s1_stage(h).get("agent_ids") == ["A4"]


def test_ambiguous_legacy_stage_keeps_its_execution_and_blocks_owner_changes(h):
    """A legacy stage whose candidates already span S1 and Outside has no single owner.

    It keeps executing exactly as saved; a membership edit that would change
    which owner its candidates belong to is refused with the flow and stage.
    """
    pick(h, "E6")
    act(h, "act_create", 0)
    pick(h, CA)
    act(h, "act_assign", "S1", CB)                     # A3 in S1, A4 Outside
    assert not h.commit_agent_stage(agent_type="t3")
    assert not h.commit_agent_stage(agent_type="resident", target="S1")
    assert not h.add_flow()
    assert _s1_stage(h).get("agent_ids") == ["A3"]

    def widen(state, content):
        # A bare predicate spans S1 and Outside.
        rows = xs.scope_rows(state, "S1")
        rows[1].pop("agent_ids", None)
        xs.set_scope_rows(state, "S1", rows)
    h.edit("widen", widen)
    _strip_owner_metadata(h, "legacy-ambiguous")
    act(h, "act_switch", "S1")
    assert _owner_label(h) == "Outside + S1"
    before = snapshot(h)
    error = h.workspace_action("act_release", "S1", CB)
    assert error and "S1 Flow 01 stage 2" in error
    assert snapshot(h) == before
    assert not h.lock()
    stage = _exported_stage(h.step_0())
    assert "agent_ids" not in stage and stage["agent_type"] == "resident"

@pytest.mark.parametrize("edit", ["move", "remove"])
def test_add_flow_refuses_an_outside_stage_promoted_to_first(h, edit):
    act(h, "act_create", -1)
    pick(h, "E4")
    assert not h.commit_generator_stage("E4")
    assert not h.commit_generator_stage("E6", target=xs.OUTSIDE)
    assert not h.commit_generator_stage("E7", target=xs.OUTSIDE)
    from simulation_engine.interface_designs import sim_loop_config as loop
    if edit == "move":
        h.call("move", lambda g: loop._on_sim_loop_move_stage(1, -1))
    else:
        h.call("remove", lambda g: loop._on_sim_loop_remove_stage(0))
    assert "stage 1 must start in S1" in h.add_flow()
    assert xs.scope_rows(h.view, "S1") == []
    assert h.view["sim_loop_draft_stages"][0]["generator_id"] == "E6"


def test_lock_refuses_legacy_local_flow_starting_with_outside_generator(h):
    act(h, "act_create", -1)
    pick(h, "E4")
    h.edit("saved rows", lambda s, c: xs.set_scope_rows(s, "S1", [
        {"flow_id": "flow_0", "stage_index": index, "generator_id": element}
        for index, element in enumerate(["E6", "E4"])
    ]))
    error = h.lock()
    assert "S1 Flow 01 stage 1" in error and "E6" in error
    assert not h.view["sim_loop_locked"]


def test_explicit_outside_agent_cannot_be_transferred_into_its_originating_scope(h):
    _s1_flow_to_outside_residents(h, explicit=("A3",))
    original = snapshot(h)
    error = h.workspace_action("act_assign", "S1", CB)
    assert "stage 2" in error and "A3" in error and "Outside" in error
    assert snapshot(h) == original


@pytest.mark.parametrize("checkpoint", [False, True], ids=["artifact", "checkpoint"])
def test_active_scope_draft_reopens_with_its_target_and_occurrence(h, checkpoint):
    from simulation_engine.interface_designs import dashboard_preview as shell
    from simulation_engine.interface_designs import dashboard_workflow_view as workflow
    from simulation_engine.interface_designs import checkpoint_action_view as checkpoint_actions
    act(h, "act_create", -1)
    pick(h, "E4")
    pick(h, "E4")
    assert not h.commit_generator_stage("E4")
    def mount():
        h.state[shell.VIEW_KEY] = workflow.MAIN_ROUTES[1]
        h.state[workflow.STAGE_KEY] = workflow.STAGES[4]
        h.app.run()
        h._check()
    mount()
    h.app.selectbox(key=xs.STAGE_TARGET_KEY).select(xs.OUTSIDE).run()
    h.app.selectbox(key=xs.ORDER_OCCURRENCE_KEY).select_index(1).run()
    if checkpoint:
        h.click(key=checkpoint_actions.BUTTON_KEYS[checkpoint_actions.SURFACE_PAGE])
        def latest(g):
            records = g["ARTIFACT_REPOSITORY"].discover(h.project).records
            return max((r for r in records if r.schema_version == 2), key=lambda r: r.checkpoint_sequence).artifact_id
        h.reopen(h.call("latest checkpoint", latest))
    else:
        save_reopen(h, "unfinished-local-draft")
    mount()
    assert h.app.selectbox(key=xs.STAGE_TARGET_KEY).value == xs.OUTSIDE
    assert h.app.selectbox(key=xs.ORDER_OCCURRENCE_KEY).value == 1
    state = h.view
    assert xs.active_scope(state) == "S1"
    assert state[xs.STAGE_TARGET_KEY] == xs.OUTSIDE and state[xs.ORDER_OCCURRENCE_KEY] == 1
    assert state["sim_loop_draft_stages"][0]["generator_id"] == "E4"
