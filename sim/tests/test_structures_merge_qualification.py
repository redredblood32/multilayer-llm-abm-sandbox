"""Saved production designs and observed snapshot consumption."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import dataclasses
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).parent))

from structure_production_harness import Harness, agent, environment, generator, layer
from structures_phase1_fixture import route, walkthrough_plan
from test_structure_workspace_ui import _add_tag, _click, author_walkthrough
from test_structures_phase1_continue import headless_run
from simulation_engine.interface_designs import dashboard_preview as shell
from simulation_engine.interface_designs import dashboard_workflow_view as workflow


def evidence():
    value = os.environ.get("STRUCTURE_EVIDENCE_DIR")
    return Path(value) if value else None


def save_json(name, value):
    target = evidence()
    if target:
        target.mkdir(parents=True, exist_ok=True)
        (target / name).write_text(json.dumps(value, indent=2, default=str, sort_keys=True))


def test_production_flat_and_two_group_artifacts_feed_fresh_workers(tmp_path):
    nodes = [generator(f"E{i}") for i in range(1, 9)] + [agent("A0", "resident")]
    network = [layer("walkthrough", nodes, [("E3", "E4"), ("E5", "E6"), ("E6", "E1")])]
    with environment(network) as root:
        h = Harness(root).start()
        h.import_network()
        h.lock_native()
        h.state[shell.VIEW_KEY] = workflow.MAIN_ROUTES[1]
        h.state[workflow.STAGE_KEY] = workflow.STAGES[4]
        h.app.run()
        native = h.save("merge-native-prerequisites")
        _add_tag(h.app, "E1")
        _add_tag(h.app, "E2")
        _click(h.app, "lock_sim_loop_btn")
        flat_id = h.save("merge-flat-control")
        h.reopen(flat_id)
        flat = h.step_0()
        assert "structures" not in flat
        assert [step["type"] for step in flat["run_config"]["execution_plan"]] == ["element_cycle"] * 2
        flat_snapshot = h.call("flat_snapshot", lambda g: dataclasses.asdict(g["ARTIFACT_REPOSITORY"].load(flat_id).snapshot))
        h.reopen(native)
        h.state[shell.VIEW_KEY] = workflow.MAIN_ROUTES[1]
        h.state[workflow.STAGE_KEY] = workflow.STAGES[4]
        h.app.run()
        author_walkthrough(h.app)
        _click(h.app, "lock_sim_loop_btn")
        assert h.state["sim_loop_locked"]
        before = h.step_0()
        structured_id = h.save("merge-two-groups")
        h.reopen(structured_id)
        structured = h.step_0()
        before["run_config"]["run_id"] = structured["run_config"]["run_id"]
        assert structured == before
        assert list(structured["structures"]) == ["S1", "S2", "S3", "S4"]
        assert [step["type"] for step in structured["run_config"]["execution_plan"]] == [
            "element_cycle", "element_cycle", "structure_section", "network_snapshot", "structure_section"]
        structured_snapshot = h.call("structured_snapshot", lambda g: dataclasses.asdict(g["ARTIFACT_REPOSITORY"].load(structured_id).snapshot))
        if evidence():
            shutil.copytree(root / "artifacts", evidence() / "rollback-artifacts", dirs_exist_ok=True)
        save_json("artifact-identities.json", {"flat": flat_id, "structured": structured_id})
        save_json("flat-snapshot.json", flat_snapshot)
        save_json("structured-snapshot.json", structured_snapshot)
        save_json("flat-step0.json", flat)
        save_json("structured-step0.json", structured)

    # The complete reopened exports are handed directly to the normal headless API.
    flat_run = headless_run(tmp_path / "flat", flat, "none", provider="ollama")
    structured_run = headless_run(tmp_path / "structured", structured, "none", provider="ollama")
    assert not flat_run["final"]["capacity"]["enabled"]
    final = structured_run["final"]
    assert final["status"] == "success"
    assert final["capacity"]["max_running_engine_operations"] == 1
    assert final["capacity"]["peak_in_flight"] <= final["capacity"]["effective_provider_limits"]["ollama"] <= 4
    landings = Counter((e["sender"], e["receiver"]) for e in structured_run["events"] if e["kind"] == "landing")
    assert landings == Counter({("E3", "E4"): 1, ("E5", "E6"): 1, ("E6", "E1"): 1})
    owners = {e["element_id"]: e["element_owner"] for e in final["trace"] if e["event"] == "element_action"}
    assert owners["'E1'"] == "Outside" and owners["'E3'"] == "S1" and owners["'E5'"] == "S2"
    save_json("production-artifact-worker-evidence.json", {"flat": flat_run, "structured": structured_run})


def prompt_object(text):
    decoder = json.JSONDecoder()
    for i, char in enumerate(text or ""):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[i:])
        except ValueError:
            continue
        if isinstance(value, dict) and "network_snapshot" in value and "ABM_snapshot" in value:
            return value
    raise AssertionError("No actual Generator request context found")


def test_actual_snapshot_push_refresh_and_next_requests(tmp_path, monkeypatch):
    plan = walkthrough_plan(max_in_flight=2)
    plan["abm"].update(grid_size=4, subgrid_size=2, default_color="merge-probe-blue")
    for element in plan["elements"]:
        element["abm_snapshot_access"] = "all" if element["id"] == "E3" else "none"
        plan["abm"]["access_level"][element["id"]] = "abm" if element["id"] == "E3" else "none"
    plan["network"]["signaling_payload_batch"] += [route("E7", "E2"), route("E8", "E1")]
    monkeypatch.setenv("STRUCTURES_FIXTURE_OBSERVE", "1")
    run = headless_run(tmp_path, plan, "observe_snapshots", provider="openrouter")
    rows = run["events"]
    push_index = next(i for i, row in enumerate(rows) if row["kind"] == "abm_observation" and row["step_id"].endswith("/s1_snapshot"))
    pushed = rows[push_index]["snapshots"]["E3"]
    assert pushed["access_scope"] == "full"
    assert "merge-probe-blue" in json.dumps(pushed)
    next_request = next(row for row in rows[push_index + 1:] if row["kind"] == "request" and row["element"] == "E3")
    assert prompt_object(next_request["prompt"])["ABM_snapshot"] == pushed
    e5_request = next(row for row in rows if row["kind"] == "request" and row["element"] == "E5")
    assert prompt_object(e5_request["prompt"])["ABM_snapshot"] is None
    joined = next(i for i, row in enumerate(rows) if row["kind"] == "engine_trace" and row["event"] == "section_exit" and row["step_id"] == "parallel_structures")
    refresh_index = next(i for i, row in enumerate(rows) if row["kind"] == "network_refresh" and row["step_id"] == "outside_setup")
    entered = next(i for i, row in enumerate(rows) if row["kind"] == "engine_trace" and row["event"] == "section_enter" and row["step_id"] == "second_group")
    assert joined < refresh_index < entered
    refresh = rows[refresh_index]
    assert refresh["version_after"] == refresh["version_before"] + 1
    for recipient, expected_neighbor in [("E7", "E2"), ("E8", "E1")]:
        actual = refresh["snapshots"][recipient]
        assert [item["id"] for item in actual["connected_elements"]] == [expected_neighbor]
        request = next(row for row in rows[entered:] if row["kind"] == "request" and row["element"] == recipient)
        assert request["network_version"] == refresh["version_after"]
        assert prompt_object(request["prompt"])["network_snapshot"] == actual
    # S2's conditional Outside call finishes while S1 is still awaiting its reply.
    e1_returns = [i for i,row in enumerate(rows) if row["kind"] == "returned" and row["element"] == "E1" and row["role"] == "planner"]
    e3_return = next(i for i,row in enumerate(rows) if row["kind"] == "returned" and row["element"] == "E3" and row["role"] == "planner")
    assert len(e1_returns) == 2 and e1_returns[1] < e3_return < joined
    assert run["final"]["capacity"]["max_running_engine_operations"] == 1
    save_json("snapshot-request-observations.json", run)
