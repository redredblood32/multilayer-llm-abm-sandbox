"""The subprocess uses the production headless worker and processor. Only the
provider boundary is scripted.

The test process launches this file through ``api.start_simulation_run`` and
``api.continue_simulation_run`` (``launch`` replaces the production launcher).
Instrumentation goes to ``$STRUCTURES_FIXTURE_DIR``:

* ``events.jsonl`` - one line per provider dispatch/return and per content
  landing, tagged with the worker pid;
* ``final_<pid>.json`` - inbox sequence of every Generator and structure state
  after a completed run;
* ``killed`` - written just before the first worker SIGKILLs itself, so the
  continued worker runs without kill triggers or holds.

Scenarios (``$STRUCTURES_FIXTURE_SCENARIO``):

* ``none`` - uninterrupted baseline;
* ``dock_e1`` - S1's E3 planner (A) is held open while S2 runs E5 -> E6 ->
  Outside E1; the worker dies right after E1's landing;
* ``saved_not_applied`` - dies right after E5's responder reply is committed
  to the store, before the ledger returns it to the Generator;
* ``before_join`` - dies just before the first section's join (section_exit);
* ``ollama_capacity`` - six held Ollama calls at limit 6; dies once four are
  in flight; the continued worker again holds calls until four are in flight;
* ``hold_peak`` - no kill; every W planner call is held until
  ``$STRUCTURES_FIXTURE_PEAK`` calls are in flight together;
* ``after_section`` - six W planners held until all six are in flight, then
  released one lane after another (deterministic completion order); the section
  joins and the worker dies as Outside O1 starts its serial step;
  ``six_then_serial`` is the same run without the kill;
* ``sigterm`` - S1's E3 planner is held; once it is open the worker sends
  itself SIGTERM, then the provider is released;
* ``pause_queued`` - limit 1: W1's planner holds the only slot while W2's
  planner is queued; the worker requests a pause, then frees W1.
  The continued worker runs without holds.

After the production worker returns, ``exit_<pid>.json`` lists the structure
lane threads still alive.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

FIXTURE_ENV = "STRUCTURES_FIXTURE_DIR"
SCENARIO_ENV = "STRUCTURES_FIXTURE_SCENARIO"
PROVIDER_ENV = "STRUCTURES_FIXTURE_PROVIDER"
PEAK_ENV = "STRUCTURES_FIXTURE_PEAK"
T001_KILL_SCENARIOS = {"reflection_mid_drain", "reflection_after_temp_write",
                       "reflection_after_replace", "reflection_after_commit"}
KILL_SCENARIOS = {"dock_e1", "saved_not_applied", "before_join", "ollama_capacity", "after_section",
                  "reflection_before_join", "first_peak_then_one"} | T001_KILL_SCENARIOS
PAUSE_SCENARIOS = {"pause_queued"}
ROUTES = {"E3": "E4", "E5": "E6", "E6": "E1"}


def launch(*, run_dir, repo_root, log_path):
    env = os.environ.copy()
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(map(str, [root / "sim", root / "presim", root, root / "shared_json_io/src", Path(__file__).parent, os.environ.get("PYTHONPATH", "")]))
    with Path(log_path).open("ab", buffering=0) as log:
        return subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--run-dir",
                                 str(run_dir), "simulation_engine.headless.worker"],
                                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def read_events(fixture: Path) -> list[dict]:
    path = fixture / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def main() -> int:
    from structures_phase1_fixture import CountingEncoder, ScriptedProvider, ScriptedTransport
    from simulation_engine.continuation.store import ContinuationStore
    from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime
    from simulation_engine.sub_agents.generator_main import Generator

    fixture = Path(os.environ[FIXTURE_ENV])
    scenario = os.environ.get(SCENARIO_ENV, "none")
    provider_name = os.environ.get(PROVIDER_ENV, "openrouter")
    first = scenario in KILL_SCENARIOS | PAUSE_SCENARIOS and not (fixture / "killed").exists()
    pid = os.getpid()
    write_lock = threading.Lock()
    events = (fixture / "events.jsonl").open("a")

    def emit(**row) -> None:
        row["pid"] = pid
        with write_lock:
            events.write(json.dumps(row, default=str) + "\n")
            events.flush()
            os.fsync(events.fileno())

    def die(reason: str) -> None:
        emit(kind="kill", reason=reason)
        (fixture / "killed").write_text(reason)
        os.kill(pid, 137 if os.name == "nt" else signal.SIGKILL)

    observe = os.environ.get("STRUCTURES_FIXTURE_OBSERVE") == "1"

    class Provider(ScriptedProvider):
        def call(self, element_id, role, prompt=None):
            if observe:
                emit(kind="request", element=element_id, role=role, prompt=prompt,
                     network_version=engine_ref["engine"].network_obj.snapshot_version)
            with self.cond:
                emit(kind="dispatch", element=element_id, role=role, in_flight=self.in_flight + 1)
            try:
                return super().call(element_id, role, prompt)
            finally:
                emit(kind="returned", element=element_id, role=role)

    provider = Provider(ROUTES, hold_timeout=60.0)
    if scenario == "observe_snapshots":
        provider.holds[("E3", "planner")] = lambda p: sum(
            kind == "end" and eid == "E1" and role == "planner"
            for kind, eid, role, _ in p.events) >= 2
    armed = threading.Event()

    if scenario == "dock_e1" and first:
        provider.holds[("E3", "planner")] = lambda _p: False
    if scenario == "saved_not_applied" and first:
        original_call = Provider.call

        def arm_after_e5_responder(self, element_id, role, prompt=None):
            result = original_call(self, element_id, role, prompt)
            if (element_id, role) == ("E5", "responder"):
                armed.set()
            return result

        Provider.call = arm_after_e5_responder
        record_response = ContinuationStore.record_response

        def kill_after_commit(self, *args, **kwargs):
            result = record_response(self, *args, **kwargs)
            if armed.is_set():
                die("response_saved_not_applied")
            return result

        ContinuationStore.record_response = kill_after_commit
    if scenario == "ollama_capacity":
        for index in range(1, 7):
            provider.holds[(f"W{index}", "planner")] = (
                (lambda _p: False) if first else (lambda p: p.peak >= 4))
        if first:
            def watch() -> None:
                while True:
                    with provider.cond:
                        if provider.in_flight >= 4:
                            break
                        provider.cond.wait(0.05)
                time.sleep(0.5)  # a fifth call would have been admitted by now
                die("ollama_four_in_flight")

            threading.Thread(target=watch, daemon=True).start()

    if scenario == "first_peak_then_one" and first:
        for index in range(1, 4):
            provider.holds[(f"W{index}", "planner")] = lambda p: p.peak == 4
        provider.holds[("W4", "planner")] = lambda _: False
    finished = set()
    engine_ref: dict = {}

    if scenario.startswith("reflection_"):
        # Frozen collector clock so raw capture bytes compare across processes.
        from simulation_engine.runtime import reflection_ingestion_collector as collector_module
        collector_module._utc_now = lambda: "2026-11-16T03:57:44Z"

    if scenario in T001_KILL_SCENARIOS and first:
        # Kill around the structure join's single raw-capture write.
        import tempfile
        from simulation_engine.continuation.controller import ContinuationController
        from simulation_engine.runtime.reflection_ingestion_collector import ReflectionIngestionCollector

        write_json = collector_module._atomic_write_json

        def is_raw(path) -> bool:
            return Path(path).name == "reflection_signals_capture.json"

        if scenario == "reflection_mid_drain":
            record = ReflectionIngestionCollector.record_agent_execution

            def record_then_die(self, **kwargs):
                result = record(self, **kwargs)
                die("mid_reflection_drain")
                return result

            ReflectionIngestionCollector.record_agent_execution = record_then_die
        elif scenario == "reflection_after_temp_write":
            def temp_then_die(path, payload, **kwargs):
                if not is_raw(path):
                    return write_json(path, payload, **kwargs)
                path = Path(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                descriptor, _name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                die("after_raw_temp_write")

            collector_module._atomic_write_json = temp_then_die
        elif scenario == "reflection_after_replace":
            def replace_then_die(path, payload, **kwargs):
                write_json(path, payload, **kwargs)
                if is_raw(path):
                    die("after_raw_replace")

            collector_module._atomic_write_json = replace_then_die
        else:
            checkpoint = ContinuationController.checkpoint

            def commit_then_die(self, name):
                checkpoint(self, name)
                if name.startswith("dp:1:") and ":step:" in name and name.endswith(":complete"):
                    die("after_section_checkpoint_commit")

            ContinuationController.checkpoint = commit_then_die

    if scenario.startswith("reflection_"):
        from test_agent_reflection_envelope_v2 import _roles
        from simulation_engine.sub_agents.pathway_retrieval import PathwayRetrievalRegistry
        PathwayRetrievalRegistry._default_encoder = lambda *_: CountingEncoder(delay=0)
        provider.agent_ids = {"A1", "A2"}
        provider.agent_roles = _roles(1)
        provider.agent_roles["decomposition"] = lambda _: {"decomposition": {
            "tier_1": [{"domain": "mobility", "role": "direct_candidate", "queries": []}], "tier_2": []}}

    if scenario in {"sigterm", "sigterm_late"}:
        if scenario == "sigterm_late":
            from simulation_engine.runtime.structures import SectionScheduler
            SectionScheduler.interrupt_grace_seconds = 0.15
            original_run = SectionScheduler.run

            def timed_run(self):
                try:
                    return original_run(self)
                finally:
                    emit(kind="scheduler_return", when=time.monotonic())

            SectionScheduler.run = timed_run
            original_close = ContinuationStore.close

            class ClosedConnection:
                def __getattr__(self, attr):
                    emit(kind="closed_store_access", attr=attr)
                    raise AssertionError("lane accessed closed store")

            def close(self):
                original_close(self)
                self._conn = ClosedConnection()

            ContinuationStore.close = close
        released = threading.Event()
        provider.holds[("E3", "planner")] = lambda _p: released.is_set()

        def interrupt() -> None:
            with provider.cond:
                while not provider.started("E3", "planner"):
                    provider.cond.wait(0.05)
            time.sleep(0.3)
            emit(kind="sigterm", when=time.monotonic())
            if os.name == "nt":
                signal.raise_signal(signal.SIGTERM)
            else:
                os.kill(pid, signal.SIGTERM)
            if scenario == "sigterm_late":
                return
            time.sleep(0.5)
            released.set()
            emit(kind="released")

        threading.Thread(target=interrupt, daemon=True).start()

    if scenario == "pause_queued" and first:
        freed = threading.Event()
        provider.holds[("W1", "planner")] = lambda _p: freed.is_set()

        def pause_while_queued() -> None:
            from simulation_engine.headless.run_store import SimulationRunStore

            while not (provider.started("W1", "planner") and "engine" in engine_ref
                       and engine_ref["engine"].structure_capacity.waited >= 1):
                time.sleep(0.05)
            store = SimulationRunStore(sys.argv[2])
            store.request_pause(attempt_id=store.read_state().attempt_id)
            (fixture / "killed").write_text("paused")
            emit(kind="pause")
            time.sleep(0.3)
            freed.set()
            emit(kind="released")

        threading.Thread(target=pause_while_queued, daemon=True).start()
    if scenario in ("after_section", "six_then_serial"):
        def previous_lane_finished(previous: str) -> bool:
            scheduler = getattr(engine_ref.get("engine"), "_active_section_scheduler", None)
            return scheduler is not None and previous in scheduler.completion_order

        for index in range(1, 7):
            provider.holds[(f"W{index}", "planner")] = (
                lambda p, previous=f"P{index - 1}": p.peak >= 6 and (
                    previous == "P0" or previous_lane_finished(previous)))
        if first and scenario == "after_section":
            dock_and_send = Generator.dock_and_send

            def die_at_serial_step(self, *args, **kwargs):
                if self.id == "O1":
                    die("serial_step_after_section")
                return dock_and_send(self, *args, **kwargs)

            Generator.dock_and_send = die_at_serial_step

    if scenario == "hold_peak":
        # Hold until ``target`` calls are in flight and the remaining calls of
        # the six are queued at the run-wide capacity controller.
        target = int(os.environ[PEAK_ENV])
        for index in range(1, 7):
            provider.holds[(f"W{index}", "planner")] = lambda p: (
                p.peak >= target and engine_ref["engine"].structure_capacity.waited >= 6 - target)

    landing = Generator.content_landing

    def recorded_landing(self, payload):
        result = landing(self, payload)
        sender = getattr(payload, "sender_id", None)
        if sender is None and isinstance(payload, dict):
            sender = payload.get("sender_id")
        emit(kind="landing", receiver=self.id, sender=sender, sequence=result.get("sequence"))
        if scenario == "dock_e1" and first and (sender, self.id) == ("E6", "E1"):
            die("after_outside_e1_landing")
        return result

    Generator.content_landing = recorded_landing

    trace_event = runtime.processor._structure_trace_event

    def traced(self, event, **fields):
        if observe:
            emit(kind="engine_trace", event=event, **fields)
        if (scenario == "before_join" and first and event == "section_exit"
                and fields.get("step_id") == "parallel_structures"):
            die("before_section_join")
        if scenario == "first_peak_then_one" and first and event == "structure_exit":
            finished.add(fields["structure_id"])
            if finished == {"P1", "P2", "P3"}:
                die("three_saved_one_in_flight")
        if (scenario == "reflection_before_join" and first and event == "structure_exit"
                and fields["structure_id"] == "P1"):
            die("before_reflection_join")
        if scenario == "sigterm_late" and released.is_set():
            emit(kind="late_effect", event=event)
        return trace_event(self, event, **fields)

    runtime.processor._structure_trace_event = traced

    def materialize(self) -> None:
        engine_ref["engine"] = self
        def role_callable(role):
            def base(payload, *args, **kwargs):
                # Legacy (continuation off) runs call the role directly;
                # continuation runs dispatch through the recorded transport.
                from simulation_engine.runtime.structures import current_element_id

                prompt = payload.get("prompt") if isinstance(payload, dict) else payload
                return provider.call(current_element_id(), role, prompt if isinstance(prompt, str) else None)
            base.provider_name = provider_name
            base.continuation_transport = ScriptedTransport(provider, role, provider_name)
            return self._continuation_wrap_role(role, base)

        self.generator_llms = {role: role_callable(role) for role in runtime.SIM_ENGINE_GENERATOR_LLM_ROLES}
        self.agent_llms = {role: role_callable(role) for role in runtime.SIM_ENGINE_AGENT_LLM_ROLES}
        self.generator_llm = self.generator_llms["planner"]
        self.llm = self.generator_llm

    runtime.processor.materialize_llm = materialize

    if observe:
        native_push = runtime.processor._step_abm_push
        native_refresh = runtime.processor._step_network_snapshot

        def observed_push(self, step, *args, **kwargs):
            result = native_push(self, step, *args, **kwargs)
            emit(kind="abm_observation", step_id=step["step_id"], result=result,
                 snapshots={str(eid): element.json_task.get("ABM_snapshot")
                            for eid, element in self.elements.items()})
            return result

        def observed_refresh(self, step, *args, **kwargs):
            before = self.network_obj.snapshot_version
            result = native_refresh(self, step, *args, **kwargs)
            emit(kind="network_refresh", step_id=step["step_id"],
                 version_before=before, version_after=self.network_obj.snapshot_version,
                 snapshots={str(eid): element.json_task.get("network_snapshot")
                            for eid, element in self.elements.items()})
            return result

        runtime.processor._step_abm_push = observed_push
        runtime.processor._step_network_snapshot = observed_refresh

    run = runtime.processor.run

    def run_and_dump(self, *args, **kwargs):
        report = run(self, *args, **kwargs)
        final = {
            "status": report.get("status"),
            "inbound_sequence": {str(eid): getattr(el, "_inbound_sequence", None)
                                 for eid, el in self.elements.items()},
            "structures": {sid: structure.export_state() for sid, structure in self.structures.items()},
            "capacity": self.structure_execution_diagnostics(),
            "provider_peak": provider.peak,
            "trace": self.structure_trace,
        }
        (fixture / f"final_{pid}.json").write_text(json.dumps(final, default=str))
        return report

    runtime.processor.run = run_and_dump

    from simulation_engine.headless.worker import main as worker_main
    code = worker_main(["--run-dir", sys.argv[2]])
    lanes = [thread.name for thread in threading.enumerate()
             if thread.name.startswith("structure-") and thread.is_alive()]
    emit(kind="worker_returned", lanes_alive=lanes)
    if scenario == "sigterm_late":
        released.set()
        emit(kind="released")
        for thread in threading.enumerate():
            if thread.name.startswith(("structure-", "simulation-provider-dispatch")):
                thread.join(1)
        emit(kind="late_lanes", lanes=[t.name for t in threading.enumerate() if t.name.startswith("structure-")])
    (fixture / f"exit_{pid}.json").write_text(json.dumps({"lanes_alive": lanes}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
