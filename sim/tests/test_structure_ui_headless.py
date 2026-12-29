"""The two-group example authored and locked in the production workspace
runs through the normal headless worker (scripted provider boundary only)."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from structure_production_harness import Harness, agent, environment, generator, layer
from test_structures_phase1_continue import headless_run  # noqa: E402
from test_structure_workspace_ui import _click, author_walkthrough  # noqa: E402

from simulation_engine.interface_designs import dashboard_preview as shell
from simulation_engine.interface_designs import dashboard_workflow_view as workflow

EVIDENCE = Path(os.environ.get("STRUCTURE_EVIDENCE_DIR", "")) if os.environ.get("STRUCTURE_EVIDENCE_DIR") else None


def ui_export() -> dict:
    generators = [generator(f"E{i}") for i in range(1, 9)]
    layers = [layer("walkthrough", [*generators, agent("A0", "resident")],
                    [("E3", "E4"), ("E5", "E6"), ("E6", "E1")])]
    with environment(layers) as root:
        h = Harness(root).start()
        h.import_network()
        h.lock_native()
        h.state[shell.VIEW_KEY] = workflow.MAIN_ROUTES[1]
        h.state[workflow.STAGE_KEY] = workflow.STAGES[4]
        h.app.run()
        author_walkthrough(h.app)
        _click(h.app, "lock_sim_loop_btn")
        assert h.state["sim_loop_locked"]
        before = h.step_0()
        h.reopen(h.save("walkthrough"))
        restored = h.step_0()
        # Reopening allocates a fresh run ID for the same saved design.
        before["run_config"]["run_id"] = restored["run_config"]["run_id"]
        assert restored == before
        assert restored["elements"] and restored["abm"] and restored["llm"]
        assert restored["network"]["signaling_payload_batch"]
        return restored


def test_ui_authored_walkthrough_runs_in_the_headless_worker(tmp_path):
    plan = ui_export()
    if EVIDENCE:
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        (EVIDENCE / "ui_export_step0.json").write_text(json.dumps(plan, indent=2, sort_keys=True))
    run = headless_run(tmp_path, plan, "none", provider="ollama")
    trace = run["final"]["trace"]
    if EVIDENCE:
        (EVIDENCE / "ui_export_trace.json").write_text(json.dumps(trace, indent=2, default=str))
    landings = [(e["sender"], e["receiver"]) for e in run["events"] if e["kind"] == "landing"]
    # Each conditional delivery happens once per trigger.
    assert Counter(landings) == Counter({("E3", "E4"): 1, ("E5", "E6"): 1, ("E6", "E1"): 1})
    outer = plan["run_config"]["execution_plan"]
    assert [step["type"] for step in outer] == [
        "element_cycle", "element_cycle", "structure_section", "network_snapshot", "structure_section"]
    events = [(e["event"], e.get("step_id") or e.get("structure_id")) for e in trace]
    first, second = outer[2]["step_id"], outer[4]["step_id"]
    # Outside setup sits between the first join and the second entry; the
    # worker traces no event for an outer network_snapshot, so its place is
    # proven by the plan order plus this join ordering.
    assert events.index(("section_exit", first)) < events.index(("section_enter", second))
    # E1's conditional delivery comes once, inside S2's E5 cycle, then S2 pushes E6.
    e1 = [i for i, e in enumerate(trace) if e["event"] == "element_action" and e["element_id"] == "'E1'"]
    assert len(e1) == 2 and trace[e1[1]]["step_id"].endswith("S2/generator_cycle_0_E5:conditional")
    push_e6 = next(i for i, e in enumerate(trace) if e["event"] == "snapshot_push" and e["step_id"].endswith("S2/push_E6"))
    assert e1[1] < push_e6 < events.index(("section_exit", first))
    owners = {e["element_id"]: e["element_owner"] for e in trace if e["event"] == "element_action"}
    assert owners["'E1'"] == "Outside" and owners["'E5'"] == "S2" and owners["'E3'"] == "S1"
