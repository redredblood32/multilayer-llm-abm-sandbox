"""The live DP progress card counts structure sections.

Real processor and scripted provider (``structures_phase1_fixture``); the
worker log lines are replayed through the same reducer the headless worker
uses, so these tests check what the Run page card would show.
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from structures_phase1_fixture import ScriptedProvider, generator, make_engine  # noqa: E402
from simulation_engine.headless.models import (  # noqa: E402
    SimulationProgressElement,
    SimulationProgressSnapshot,
    SimulationRunState,
)
from simulation_engine.headless.progress import (  # noqa: E402
    _restored_keys,
    build_progress_context,
    initial_progress_snapshot,
    parse_terminal_progress_line,
    reduce_progress_event,
)
from simulation_engine.headless.run_store import utc_now_iso  # noqa: E402
from simulation_engine.shared.terminal_logger import TerminalLogger  # noqa: E402

FLAT_KEY = re.compile(r"^tick-\d+:step-\d+:[0-9a-f]{20}$")
STRUCTURE_KEY = re.compile(r"^tick-\d+:step-\d+:[A-Za-z0-9_.-]+:local-\d+:[0-9a-f]{20}$")


def section_plan(n: int, *, structures: int = 3, max_in_flight: int = 3) -> dict:
    """Two Outside Generator cycles, then one section of ``structures`` x ``n`` members."""
    structure_defs = {}
    members: list[str] = []
    for index in range(1, structures + 1):
        ids = [f"S{index}C{member}" for member in range(1, n + 1)]
        members += ids
        structure_defs[f"S{index}"] = {"element_ids": ids, "execution_plan": [
            {"step_id": "citizens", "type": "element_cycle", "element_ids": ids,
             "action": "dock_and_send"}]}
    ids = ["G1", "G2"] + members
    return {
        "elements": [generator(element_id) for element_id in ids],
        "abm": {"access_level": {element_id: "none" for element_id in ids}},
        "network": {}, "lifecycle": {"rules": []},
        "structures": structure_defs,
        "run_config": {
            "run_id": "progress-structures", "seed": 3,
            "decision_points": 1, "ticks_per_decision_point": 1,
            "execution_plan": [
                {"step_id": "g1", "type": "element_cycle", "element_ids": ["G1"], "action": "dock_and_send"},
                {"step_id": "g2", "type": "element_cycle", "element_ids": ["G2"], "action": "dock_and_send"},
                {"step_id": "citizens_section", "type": "structure_section",
                 "structure_ids": list(structure_defs)},
            ],
            "reflection_ingestion": {"enabled": False},
            "structure_execution": {"max_in_flight_llm_calls": max_in_flight},
        },
    }


def flat_plan() -> dict:
    ids = ["G1", "G2", "G3"]
    return {
        "elements": [generator(element_id) for element_id in ids],
        "abm": {"access_level": {element_id: "none" for element_id in ids}},
        "network": {}, "lifecycle": {"rules": []},
        "run_config": {
            "run_id": "progress-flat", "seed": 3,
            "decision_points": 1, "ticks_per_decision_point": 2,
            "execution_plan": [
                {"step_id": "g1", "type": "element_cycle", "element_ids": ["G1"], "action": "dock_and_send"},
                {"step_id": "rest", "type": "element_cycle", "element_type": "Generator",
                 "action": "dock_and_send"},
            ],
            "reflection_ingestion": {"enabled": False},
        },
    }


def run_logged(plan: dict, tmp_path: Path, provider: ScriptedProvider, mutate=None):
    engine = make_engine(plan, tmp_path, provider)
    stream = io.StringIO()
    engine._term = TerminalLogger("debug", stream=stream)
    engine.initialize()
    if mutate is not None:
        mutate(engine)
    report = engine.run()
    return engine, report, stream.getvalue().splitlines()


def replay(plan: dict, lines: list[str]) -> list[tuple[dict, SimulationProgressSnapshot]]:
    context = build_progress_context(plan)
    now = utc_now_iso()
    state = SimulationRunState(
        attempt_id="simulation_attempt_t002", project_id="project-t002", run_id="run-t002",
        worker_instance_id="worker-t002", input_fingerprint="f" * 64, revision=0,
        status="running", phase="running", committed_sequence=0, created_at=now, updated_at=now,
    )
    snapshot = initial_progress_snapshot(state, context)
    history = []
    for offset, line in enumerate(lines, start=1):
        event = parse_terminal_progress_line(line, source_log_offset=offset)
        if event is None:
            continue
        snapshot = reduce_progress_event(snapshot, context, event)
        history.append((event, snapshot))
    return history


def _roster(history):
    return [event for event, _ in history if event["event"] == "dp_roster"]


def _structure_line(event) -> bool:
    return "/" in event["fields"].get("step_id", "")


# Section progress totals


def test_section_units_join_the_total_and_reach_100_only_at_the_join(tmp_path):
    n = 4
    plan = section_plan(n)
    _engine, report, lines = run_logged(plan, tmp_path, ScriptedProvider(delay=0.05))
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    history = replay(plan, lines)

    assert _roster(history)[0]["fields"]["work_total"] == str(2 + 3 * n)
    completes = [index for index, (event, _) in enumerate(history)
                 if event["event"] == "element_complete" and _structure_line(event)]
    assert len(completes) == 3 * n
    for index in completes:
        event = history[index][0]
        assert STRUCTURE_KEY.match(event["fields"]["work_unit_id"]), event
    starts = [event for event, _ in history
              if event["event"] == "element_processing_start" and _structure_line(event)]
    assert {event["fields"]["structure_id"] for event in starts} == {"S1", "S2", "S3"}
    assert all(STRUCTURE_KEY.match(event["fields"]["work_unit_id"]) for event in starts)

    last = completes[-1]
    before = [snapshot.decision_point_progress_percent for _, snapshot in history[:last]]
    assert all(percent is None or percent < 100 for percent in before), before
    assert history[last][1].decision_point_progress_percent == 100
    final = history[-1][1]
    assert final.dp_work_completed == final.dp_work_total == 2 + 3 * n

    # Parallel structures leave several elements running at once,
    # each labelled with its structure.
    busiest = max((snapshot for _, snapshot in history), key=lambda s: len(s.active_elements))
    assert len(busiest.active_elements) >= 2
    assert {element.structure_id for element in busiest.active_elements} <= {"S1", "S2", "S3"}
    assert all(element.structure_id for element in busiest.active_elements)


def test_exits_and_inactive_structures_keep_the_total_reachable(tmp_path):
    n = 3
    plan = section_plan(n)

    def mutate(engine):
        engine.elements["S1C2"].element_active = False          # exited before the DP
        build = engine._build_decision_point_progress_roster

        def build_then_exit(dp):
            counts = build(dp)
            engine.elements["S2C3"].element_active = False      # exits after the roster froze
            engine.structures["S3"].state["active"] = False     # whole structure sits out
            return counts

        engine._build_decision_point_progress_roster = build_then_exit

    _engine, report, lines = run_logged(plan, tmp_path, ScriptedProvider(), mutate)
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    history = replay(plan, lines)

    assert _roster(history)[0]["fields"]["work_total"] == str(2 + 3 * n - 1)   # S1C2 not counted
    final = history[-1][1]
    assert final.dp_work_total == 2 + 3 * n - 1 - 1 - n                       # S2C3 and S3 excluded
    assert final.dp_work_completed == final.dp_work_total
    assert final.decision_point_progress_percent == 100

    # An exited member inside a structure is an INFO skip, not a WARN error.
    assert not [line for line in lines if "element_inactive" in line and "WARN" in line]
    skips = {event["fields"]["element_id"]: event["fields"] for event, _ in history
             if event["event"] == "element_skipped"}
    assert skips["S1C2"]["reason"] == "element_inactive" and "work_unit_id" not in skips["S1C2"]
    assert skips["S2C3"]["reason"] == "element_inactive" and STRUCTURE_KEY.match(skips["S2C3"]["work_unit_id"])
    assert {skips[f"S3C{m}"]["reason"] for m in range(1, n + 1)} == {"structure_inactive"}
    assert not report["run_summary"]["execution_failures"]


def test_flat_plan_roster_keys_and_lines_are_unchanged(tmp_path):
    plan = flat_plan()
    engine, report, lines = run_logged(plan, tmp_path, ScriptedProvider())
    assert report["status"] == "success"
    assert "structure_cycles" not in engine._progress_dp_work_units
    history = replay(plan, lines)
    roster = _roster(history)[0]["fields"]
    assert roster["work_total"] == "8"                         # (G1 + G1, G2, G3) x 2 ticks
    unit_lines = [event for event, _ in history if "work_unit_id" in event["fields"]]
    assert unit_lines and all(FLAT_KEY.match(e["fields"]["work_unit_id"]) for e in unit_lines)
    assert not any("structure_id" in event["fields"] for event, _ in history)
    assert engine._progress_work_unit_id(tick=1, step_index=1, element_id="G1") in {
        e["fields"]["work_unit_id"] for e in unit_lines}
    final = history[-1][1]
    assert final.dp_work_completed == final.dp_work_total == 8


def test_percent_reaches_100_only_when_every_unit_is_done():
    base = _snapshot(())
    from dataclasses import replace
    assert replace(base, dp_work_completed=301, dp_work_total=302).decision_point_progress_percent == 99
    assert replace(base, dp_work_completed=302, dp_work_total=302).decision_point_progress_percent == 100
    assert replace(base, dp_work_completed=2, dp_work_total=3).decision_point_progress_percent == 67


# Active elements on the progress card


def _snapshot(active) -> SimulationProgressSnapshot:
    return SimulationProgressSnapshot(
        attempt_id="simulation_attempt_card", worker_instance_id="worker-card",
        input_fingerprint="fingerprint", revision=3, phase="running",
        active_minor_key="running.process_dp", completed_minor_keys=("running.prepare_dp",),
        decision_point=1, decision_points_total=6, ticks_per_decision_point=1,
        agent_position=0, agent_total=0, generator_position=0, generator_total=0,
        active_elements=tuple(active), source_log_offset=50, updated_at="2026-11-16T00:00:00Z",
        active_agents_at_dp=60, agents_total=60, active_generators_at_dp=2,
        dp_work_completed=12, dp_work_total=62,
    )


def test_card_lists_every_running_structure_element():
    from test_simulation_run_state import _load_progress_view_builder

    build_view = _load_progress_view_builder()
    three = _snapshot((
        SimulationProgressElement("Agent", "Citizen", "agent-91", structure_id="S4"),
        SimulationProgressElement("Agent", "Citizen", "agent-18", structure_id="S1"),
        SimulationProgressElement("Agent", "Citizen__copy__5", "agent-69", structure_id="S2"),
    ))
    assert build_view("running", three).detail_lines[3] == (
        "Current elements: S4 Citizen : agent-91 · S1 Citizen : agent-18"
        " · S2 Citizen__copy__5 : agent-69"
    )
    one = _snapshot((SimulationProgressElement("Agent", "Citizen", "agent-18", structure_id="S1"),))
    assert build_view("running", one).detail_lines[3] == (
        "Current element being processed: Citizen : agent-18"
    )


def test_progress_element_structure_id_round_trips_and_stays_optional():
    element = SimulationProgressElement("Agent", "Citizen", "agent-18", structure_id="S1")
    assert SimulationProgressElement.from_dict(element.to_dict()) == element
    flat = SimulationProgressElement("Agent", "Citizen", "agent-18")
    assert flat.to_dict() == {"element_type": "Agent", "element_name": "Citizen", "element_id": "agent-18"}
    assert SimulationProgressElement.from_dict(flat.to_dict()) == flat


# ------------------------------------------------------------------ resume


def _attempt_files(root: Path) -> list[Path]:
    """Run directories of each attempt, oldest first."""
    return sorted((log.parent for log in (root / "runtime").rglob("worker.log")),
                  key=lambda path: json.loads((path / "state.json").read_text())["created_at"])


def _resumed_roster(run_dir: Path) -> dict:
    lines = (run_dir / "worker.log").read_text().splitlines()
    rosters = [event for offset, line in enumerate(lines, start=1)
               if (event := parse_terminal_progress_line(line, source_log_offset=offset))
               and event["event"] == "dp_roster"]
    assert len(rosters) == 1, rosters
    return rosters[0]["fields"]


def test_continue_after_a_finished_section_restores_its_units(tmp_path):
    from test_structures_phase1_continue import headless_run
    from test_structures_phase1_review import _six_wide_then_serial

    resumed = headless_run(tmp_path, _six_wide_then_serial(), "after_section")
    assert {e["reason"] for e in resumed["events"] if e["kind"] == "kill"} == {"serial_step_after_section"}
    first, second = _attempt_files(tmp_path)
    fields = _resumed_roster(second)
    assert fields["work_total"] == "7"                                         # 6 structures + O1
    completed = _restored_keys(fields, "completed_keys")
    assert len(completed) == 6 and all(STRUCTURE_KEY.match(key) for key in completed)
    assert _restored_keys(fields, "excluded_keys") == set()
    progress = json.loads((second / "progress" / "current.json").read_text())
    assert progress["dp_work_completed"] == progress["dp_work_total"] == 7


def test_continue_mid_section_replays_its_units_from_zero(tmp_path):
    from structures_phase1_fixture import walkthrough_plan
    from test_structures_phase1_continue import _continuable, headless_run

    resumed = headless_run(tmp_path, _continuable(walkthrough_plan(max_in_flight=2)), "before_join")
    assert {e["reason"] for e in resumed["events"] if e["kind"] == "kill"} == {"before_section_join"}
    first, second = _attempt_files(tmp_path)
    fields = _resumed_roster(second)
    # E1, E2 + S1 (E3) + S2 (E5) + S3 (E7) + S4 (E8); conditional stages are not units.
    assert fields["work_total"] == "6"
    completed = _restored_keys(fields, "completed_keys")
    # Only the two committed Outside units: the interrupted section replays
    # from its entry boundary, so its units tick off again as it replays.
    assert len(completed) == 2 and all(FLAT_KEY.match(key) for key in completed)
    progress = json.loads((second / "progress" / "current.json").read_text())
    assert progress["dp_work_completed"] == progress["dp_work_total"] == 6
