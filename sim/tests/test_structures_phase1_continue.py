"""Continue recovery for parallel structures through the headless entry point.

Every scenario starts a real detached worker with ``api.start_simulation_run``,
lets it SIGKILL itself at an interrupt point, resumes with
``api.continue_simulation_run`` and compares the result with an uninterrupted
baseline run of the same plan.
"""
from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from structures_phase1_fixture import walkthrough_plan, wide_plan  # noqa: E402
from structures_phase1_worker import (  # noqa: E402
    FIXTURE_ENV,
    KILL_SCENARIOS,
    PAUSE_SCENARIOS,
    PEAK_ENV,
    PROVIDER_ENV,
    SCENARIO_ENV,
    launch,
    read_events,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT = "structures-project"


def _continuable(plan):
    plan["run_config"]["continuation_enabled"] = True
    return plan


def _wait_exit(process: subprocess.Popen, timeout: float, log) -> None:
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
        raise AssertionError(f"worker {process.pid} did not exit within {timeout}s\n{log()}")


def headless_run(root: Path, plan: dict, scenario: str, *, provider: str = "openrouter",
                 peak: int = 0, expect: str = "completed", exit_timeout: float = 90) -> dict:
    """Start (and, after a SIGKILL or a pause, Continue) one run; return its evidence."""
    from simulation_engine.headless import api
    from simulation_engine.headless.run_store import SimulationRunStore

    fixture = root / "fixture"
    fixture.mkdir(parents=True)
    runtime_root = root / "runtime"
    processes = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SIMULATION_CONTINUATION_STORE_ROOT", str(root / "durable"))
        patch.setenv(FIXTURE_ENV, str(fixture))
        patch.setenv(SCENARIO_ENV, scenario)
        patch.setenv(PROVIDER_ENV, provider)
        patch.setenv(PEAK_ENV, str(peak))
        patch.setattr(api, "launch_simulation_worker",
                      lambda **kwargs: processes.append(launch(**kwargs)) or processes[-1])
        attempts = [api.start_simulation_run(runtime_root, REPO_ROOT, PROJECT, plan)]
        log = lambda: SimulationRunStore(api._run_dir(runtime_root, PROJECT, attempts[-1])).worker_log_path.read_text()
        _wait_exit(processes[0], exit_timeout, log)
        stopped = None
        if scenario in KILL_SCENARIOS | PAUSE_SCENARIOS:
            if scenario in KILL_SCENARIOS:
                assert processes[0].returncode == (137 if sys.platform == "win32" else -9), log()
            else:
                first_store = SimulationRunStore(api._run_dir(runtime_root, PROJECT, attempts[0]))
                assert first_store.read_state().status == "paused", log()
                stopped = {"ledger": _ledger(next((root / "durable").rglob("continuation.db"))),
                           "log": log()}
            attempts.append(api.continue_simulation_run(runtime_root, REPO_ROOT, PROJECT, attempts[0]))
            assert len(processes) == 2
            _wait_exit(processes[1], 90, log)
        store = SimulationRunStore(api._run_dir(runtime_root, PROJECT, attempts[-1]))
        deadline = time.monotonic() + 30
        while not store.read_state().is_terminal and time.monotonic() < deadline:
            time.sleep(0.05)
        state = store.read_state()
        assert state.status == expect, log()
        if expect != "completed":
            return {"state": state, "log": log(), "events": read_events(fixture),
                    "pids": [process.pid for process in processes],
                    "exits": {process.pid: json.loads((fixture / f"exit_{process.pid}.json").read_text())
                              for process in processes if (fixture / f"exit_{process.pid}.json").exists()}}
        report = api.load_completed_simulation_report(runtime_root, PROJECT, attempts[-1])
    events = read_events(fixture)
    pids = [process.pid for process in processes]
    finals = {pid: json.loads((fixture / f"final_{pid}.json").read_text())
              for pid in pids if (fixture / f"final_{pid}.json").exists()}
    databases = sorted((root / "durable").rglob("continuation.db"))
    if not databases and not plan["run_config"].get("continuation_enabled", False):
        return {"report": report, "events": events, "pids": pids, "final": finals[pids[-1]]}
    assert len(databases) == 1, databases
    return {"report": report, "events": events, "pids": pids, "final": finals[pids[-1]],
            "ledger": _ledger(databases[0]), "stopped": stopped}


def _ledger(path: Path) -> dict:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT i.scope, r.request_id, "
            "(SELECT COUNT(*) FROM transport_attempts a WHERE a.request_id = r.request_id), "
            "(SELECT COUNT(*) FROM responses s WHERE s.request_id = r.request_id), "
            "(SELECT status FROM stages g WHERE g.invocation_id = i.invocation_id) "
            "FROM invocations i JOIN requests r USING(invocation_id)").fetchall()
        per_invocation = Counter(row[0] for row in connection.execute(
            "SELECT invocation_id FROM requests").fetchall())
    finally:
        connection.close()
    requests = []
    for scope, request_id, attempts, responses, stage in rows:
        scope = json.loads(scope)
        requests.append({"element": scope["element_id_encoded"], "role": scope["role"],
                         "ancestry": scope.get("ancestry", []), "request_id": request_id,
                         "attempts": attempts, "responses": responses, "stage": stage})
    return {"requests": requests, "requests_per_invocation": set(per_invocation.values())}


def _dispatches(events, pid=None):
    return Counter((e["element"], e["role"]) for e in events
                   if e["kind"] == "dispatch" and (pid is None or e["pid"] == pid))


def _peak(events, pid):
    level = peak = 0
    for event in events:
        if event["pid"] != pid or event["kind"] not in {"dispatch", "returned"}:
            continue
        level += 1 if event["kind"] == "dispatch" else -1
        peak = max(peak, level)
    return peak


def _in_flight_at_kill(events, pid):
    open_calls = Counter()
    for event in events:
        if event["pid"] == pid and event["kind"] in {"dispatch", "returned"}:
            open_calls[(event["element"], event["role"])] += 1 if event["kind"] == "dispatch" else -1
    return {key for key, count in open_calls.items() if count > 0}


def _assert_exactly_once(resumed, baseline, *, redispatched):
    """Final world equals the baseline; only calls cut off by the kill were sent twice."""
    assert resumed["final"]["inbound_sequence"] == baseline["final"]["inbound_sequence"]
    assert resumed["final"]["structures"] == baseline["final"]["structures"]
    assert resumed["report"]["decision_points"] == baseline["report"]["decision_points"]
    expected = _dispatches(baseline["events"]) + Counter(redispatched)
    assert _dispatches(resumed["events"]) == expected
    capacity = resumed["final"]["capacity"]
    assert capacity["admitted_calls"] == sum(_dispatches(resumed["events"]).values())
    ledger = resumed["ledger"]
    assert ledger["requests_per_invocation"] == {1}            # a resumed call reuses its request
    for request in ledger["requests"]:
        assert request["responses"] == 1 and request["stage"] == "accepted", request
        cut_off = (request["element"], request["role"]) in redispatched
        assert request["attempts"] == (2 if cut_off else 1), request
    assert len(ledger["requests"]) == len(baseline["ledger"]["requests"])


@pytest.fixture(scope="module")
def walkthrough_baseline(tmp_path_factory):
    plan = _continuable(walkthrough_plan(max_in_flight=2))
    return headless_run(tmp_path_factory.mktemp("baseline"), plan, "none")


def test_cp9_baseline_has_one_e1_branch_delivery(walkthrough_baseline):
    landings = [e for e in walkthrough_baseline["events"] if e["kind"] == "landing"]
    assert Counter((e["sender"], e["receiver"]) for e in landings) == Counter(
        {("E3", "E4"): 1, ("E5", "E6"): 1, ("E6", "E1"): 1})
    assert walkthrough_baseline["final"]["inbound_sequence"]["E1"] == 1


def test_cp9_kill_after_s2_docks_to_outside_e1_while_s1_awaits_a(tmp_path, walkthrough_baseline):
    resumed = headless_run(tmp_path, _continuable(walkthrough_plan(max_in_flight=2)), "dock_e1")
    killed_pid, continued_pid = resumed["pids"]
    killed_events = [e for e in resumed["events"] if e["pid"] == killed_pid]
    assert killed_events[-1] == {"kind": "kill", "reason": "after_outside_e1_landing", "pid": killed_pid}
    assert _in_flight_at_kill(resumed["events"], killed_pid) == {("E3", "planner")}   # A still open
    # S2's branch up to the E6 -> Outside E1 docking ran before the kill ...
    killed = _dispatches(resumed["events"], killed_pid)
    assert {("E5", "planner"), ("E6", "tool")} <= set(killed)
    assert killed[("E1", "planner")] == 1                  # Outside step only; branch call not yet sent
    # ... none of it is sent again; S1 re-sends its own open call A, and E1's
    # branch activation (which follows the landing) is sent for the first time.
    continued = _dispatches(resumed["events"], continued_pid)
    assert not any(element in {"E5", "E6"} for element, _ in continued)
    assert continued[("E3", "planner")] == 1 and continued[("E1", "planner")] == 1
    assert resumed["final"]["inbound_sequence"]["E1"] == 1                   # one E1 delivery
    _assert_exactly_once(resumed, walkthrough_baseline, redispatched={("E3", "planner"): 1})


def test_cp9_kill_after_reply_saved_before_applied(tmp_path, walkthrough_baseline):
    resumed = headless_run(tmp_path, _continuable(walkthrough_plan(max_in_flight=2)), "saved_not_applied")
    killed_pid, continued_pid = resumed["pids"]
    assert resumed["events"][[e["pid"] for e in resumed["events"]].index(continued_pid) - 1]["reason"] \
        == "response_saved_not_applied"
    assert _dispatches(resumed["events"], killed_pid)[("E5", "responder")] == 1
    assert _dispatches(resumed["events"], continued_pid)[("E5", "responder")] == 0   # saved reply reused
    cut_off = {key: 1 for key in _in_flight_at_kill(resumed["events"], killed_pid)}
    _assert_exactly_once(resumed, walkthrough_baseline, redispatched=cut_off)


def test_cp9_kill_just_before_the_join(tmp_path, walkthrough_baseline):
    resumed = headless_run(tmp_path, _continuable(walkthrough_plan(max_in_flight=2)), "before_join")
    killed_pid, continued_pid = resumed["pids"]
    assert {e["reason"] for e in resumed["events"] if e["kind"] == "kill"} == {"before_section_join"}
    assert _in_flight_at_kill(resumed["events"], killed_pid) == set()
    # Every call of the first group is replayed from the ledger; only the
    # second group (E7, E8) reaches the provider after Continue.
    assert {element for element, _ in _dispatches(resumed["events"], continued_pid)} == {"E7", "E8"}
    _assert_exactly_once(resumed, walkthrough_baseline, redispatched={})


def test_cp9_ollama_recovery_stays_within_four(tmp_path_factory):
    plan = lambda: _continuable(wide_plan(6, max_in_flight=6))
    baseline = headless_run(tmp_path_factory.mktemp("ollama-baseline"), plan(), "none", provider="ollama")
    resumed = headless_run(tmp_path_factory.mktemp("ollama-resumed"), plan(), "ollama_capacity", provider="ollama")
    killed_pid, continued_pid = resumed["pids"]
    cut_off = _in_flight_at_kill(resumed["events"], killed_pid)
    assert len(cut_off) == 4 and _peak(resumed["events"], killed_pid) == 4
    assert _peak(resumed["events"], continued_pid) == 4                     # recovered work stays <= 4
    diagnostics = resumed["final"]["capacity"]
    assert diagnostics["peak_in_flight"] == 4
    assert diagnostics["effective_provider_limits"]["ollama"] == 4
    assert diagnostics["peak_in_flight_by_provider"] == {"ollama": 4}
    _assert_exactly_once(resumed, baseline, redispatched={key: 1 for key in cut_off})


def test_saved_replies_and_resend_recover_peak_from_first_attempt(tmp_path):
    run = headless_run(tmp_path, _continuable(wide_plan(4, max_in_flight=4)), "first_peak_then_one")
    killed, resumed = run["pids"]
    assert _dispatches(run["events"], killed) == {(f"W{i}", "planner"): 1 for i in range(1, 5)}
    assert _dispatches(run["events"], resumed) == {("W4", "planner"): 1}
    assert [_peak(run["events"], pid) for pid in (killed, resumed)] == [4, 1]
    capacity = run["report"]["run_summary"]["structure_execution"]
    assert capacity["admitted_calls"] == 5
    assert capacity["peak_in_flight"] == capacity["peak_in_flight_by_provider"]["openrouter"] == 4
