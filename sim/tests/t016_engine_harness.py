"""Generator behaviour test harness using tests/structures_phase1_fixture.py."""
from __future__ import annotations

import contextlib
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from structures_phase1_fixture import ScriptedProvider, make_engine, walkthrough_plan  # noqa: E402,F401
from simulation_engine.runtime import simulation_engine_v1_active_dev as runtime  # noqa: E402

ROUTES = {"E3": "E4", "E5": "E6", "E6": "E1"}   # elements without a route answer no_action


def plan(run_id: str = "t016") -> dict:
    """Outside E1, E2 -> [S1 || S2] -> network_snapshot -> [S3 || S4].
    S1 runs E3, whose flow E3_to_E4 runs E4; S2 runs E5, whose flow
    E5_to_E6_to_E1 runs E6 and then Outside E1 from inside the S2 lane."""
    return walkthrough_plan(run_id=run_id, max_in_flight=2)


def structure_exited(engine, structure_id: str) -> bool:
    return any(e["event"] == "structure_exit" and e.get("structure_id") == structure_id
               for e in engine.structure_trace)


def south_first(engine, provider) -> None:
    """Hold S1's first Generator call until S2 has left the section, so S2 finishes first."""
    provider.holds[("E3", "planner")] = lambda _p: structure_exited(engine, "S2")


def csv_rows(root: Path):
    paths = [p for p in Path(root).rglob("generator_behaviour.csv")]
    assert len(paths) == 1, paths
    with open(paths[0], newline="", encoding="utf-8") as handle:
        return paths[0], list(csv.DictReader(handle))


@contextlib.contextmanager
def resumable_engine(plan_dict: dict, store_root: Path, output_root: Path, provider, *,
                     session: str, lineage: str = "t016"):
    """Like continuation_engine in the fixture, but every attempt gets its own output
    folder, as a headless Continue does. Use the same lineage for runs you compare:
    invocation and request IDs are derived from it."""
    from simulation_engine.continuation.controller import ContinuationController
    from simulation_engine.continuation.store import ContinuationStore

    store_root.mkdir(parents=True, exist_ok=True)
    with ContinuationStore(store_root / "store.db") as store:
        store.initialize_lineage(lineage, plan_dict["run_config"]["run_id"])
        if store.owner_session():
            store.clear_owner_session(evidence={"reason": "t016_previous_attempt"})
        store.begin_owner_session({"session_id": session})
        store.bind_epoch(store.epoch())
        controller = ContinuationController(
            store, lineage_id=lineage, engine_root=Path(runtime.__file__).parents[1],
            backup_per_barrier=False)
        engine = make_engine(plan_dict, output_root, provider, continuation=controller)
        yield engine, store


def run_with_pause(plan_dict: dict, root: Path, provider, fragment: str):
    """Attempt 1 pauses at the first pause point whose reason contains `fragment`.
    Attempt 2 Continues into a new output folder. Returns (report, attempt1_dir, attempt2_dir).

    Pause reasons: "work_unit_boundary:dp1:tick1:element_<id>" (before an element,
    including elements inside a lane) and "section_entry:<section_key>"."""
    from simulation_engine.continuation.provider import ProviderSuspension

    fired = {"done": False}
    first_out, second_out = root / "attempt1", root / "attempt2"
    with resumable_engine(plan_dict, root / "store", first_out, provider, session="a1") as (engine, store):
        controller = engine.continuation
        original = controller.check_pause_point

        def check(reason):
            if not fired["done"] and fragment in reason:
                fired["done"] = True
                raise ProviderSuspension("paused", {"reason": reason})
            return original(reason)

        controller.check_pause_point = check
        try:
            engine.run()
        except ProviderSuspension:
            pass
        else:
            raise AssertionError(f"pause point {fragment!r} was never reached")
        store.end_owner_session("a1", reason="paused")
    with resumable_engine(plan_dict, root / "store", second_out, provider, session="a2") as (engine, store):
        report = engine.run()
    return report, first_out, second_out


def launch_trace_worker(*, run_dir, repo_root, log_path):
    """Detached production worker with only its provider and fault probes scripted."""
    import os
    import subprocess
    env = os.environ.copy()
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(map(str, [root / "sim", root / "presim", root,
        root / "shared_json_io/src", Path(__file__).parent, env.get("PYTHONPATH", "")]))
    with Path(log_path).open("ab", buffering=0) as log:
        return subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
            "--run-dir", str(run_dir), "simulation_engine.headless.worker"], env=env,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def trace_worker_main():
    import json
    import os
    import signal
    import threading
    from simulation_engine.continuation.controller import ContinuationController
    from simulation_engine.continuation.provider import TransportRetryPolicy
    from simulation_engine.headless import output_store
    from simulation_engine.headless.worker import run_simulation_worker
    from simulation_engine.runtime import generator_behaviour_trace as trace
    from simulation_engine.sub_agents.generator_main import Generator
    from structures_phase1_fixture import install_scripted_llm

    fixture = Path(os.environ["T016_FIXTURE"])
    scenario = os.environ.get("T016_SCENARIO", "none")
    first = not (fixture / "stopped").exists()
    event_lock = threading.Lock()
    def emit(**entry):
        entry["pid"] = os.getpid()
        with event_lock, (fixture / "events.jsonl").open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def die(reason):
        (fixture / "stopped").write_text(reason)
        emit(kind="kill", reason=reason)
        os.kill(os.getpid(), 137 if os.name == "nt" else signal.SIGKILL)

    class Provider(ScriptedProvider):
        def call(self, element_id, role, prompt=None):
            emit(kind="dispatch", element=element_id, role=role)
            if first and scenario in {"pause_flat", "pause_structure"} and (
                    element_id, role) == (("E1", "tool") if scenario == "pause_flat" else ("E3", "tool")):
                (fixture / "ready").write_text("held")
            return super().call(element_id, role, prompt)

        def reply(self, element_id, role):
            if first and scenario == "content" and (element_id, role) == ("E1", "tool"):
                return {}
            return super().reply(element_id, role)

    provider = Provider({**ROUTES, "E1": "E2"}, hold_timeout=40)
    if first and scenario.startswith("pause_"):
        key = ("E1", "tool") if scenario == "pause_flat" else ("E3", "tool")
        provider.holds[key] = lambda _: (fixture / "release").exists()
    if first and scenario == "provider":
        provider.fail_once.add(("E1", "tool"))

    def scripted_materialize(self):
        install_scripted_llm(self, provider)
        self.materialize_llm()
    runtime.processor.materialize_llm = scripted_materialize

    native_init = ContinuationController.__init__
    def controller_init(self, *args, **kwargs):
        kwargs["transport_policy"] = TransportRetryPolicy(
            max_attempts=1, delays_seconds=(0.0,), jitter_seconds=0,
            allowance_deadline_seconds=120)
        native_init(self, *args, **kwargs)
    ContinuationController.__init__ = controller_init

    landing = Generator.content_landing
    def recorded_landing(self, payload):
        result = landing(self, payload)
        emit(kind="landing", receiver=self.id, sender=payload.sender_id)
        return result
    Generator.content_landing = recorded_landing

    native_run = runtime.processor.run
    def run_and_dump(self):
        result = native_run(self)
        (fixture / f"world_{os.getpid()}.json").write_text(json.dumps({
            str(eid): element._inbound_sequence for eid, element in self.elements.items()}))
        return result
    runtime.processor.run = run_and_dump

    if first and scenario == "append_tail":
        append = trace.GeneratorBehaviourWriter._append
        def append_then_die(self, chunks, rows):
            if self.rows >= 6:  # both Outside activations have committed
                self._fh.seek(self.bytes)
                self._fh.write(next(iter(chunks))[:97])
                self._fh.flush()
                os.fsync(self._fh.fileno())
                die("partial_append")
            return append(self, chunks, rows)
        trace.GeneratorBehaviourWriter._append = append_then_die
    if first and scenario == "after_checkpoint":
        checkpoint = ContinuationController.checkpoint
        def checkpoint_then_die(self, name):
            checkpoint(self, name)
            if name.startswith("dp:1:") and ":step:" in name and name.endswith(":complete"):
                die("checkpoint_committed")
        ContinuationController.checkpoint = checkpoint_then_die
    if first and scenario in {"publication", "incomplete", "from_resume"}:
        native_open = trace.GeneratorBehaviourWriter.open
        def opened(self, restored, **kwargs):
            native_open(self, restored, **kwargs)
            if scenario == "incomplete":
                self.note_problem("fixture", "earlier recording failure")
                self.mark_incomplete()
            elif scenario == "from_resume":
                self.coverage = "from_resume"
        trace.GeneratorBehaviourWriter.open = opened
        rename = output_store._rename
        def fail_publication(source, target):
            if source.name.startswith(".simulation-prepared"):
                (fixture / "stopped").write_text("publication")
                raise OSError("scripted publication failure")
            return rename(source, target)
        output_store._rename = fail_publication
    if first and scenario == "withheld":
        def withhold(self, restored, **kwargs):
            self._give_up("withheld", "fixture", "committed prefix unavailable")
        trace.GeneratorBehaviourWriter.open = withhold
        rename = output_store._rename
        def fail_publication(source, target):
            if source.name.startswith(".simulation-prepared"):
                (fixture / "stopped").write_text("publication")
                raise OSError("scripted publication failure")
            return rename(source, target)
        output_store._rename = fail_publication

    # A finalizer must never construct a processor or contact a provider.
    from simulation_engine.headless.run_store import SimulationRunStore
    store = SimulationRunStore(sys.argv[2])
    if store.read_input().get("operation") == "finalize_only":
        def forbidden(*args, **kwargs):
            raise AssertionError("finalization attempted computation")
        runtime.processor = forbidden
    run_simulation_worker(sys.argv[2])
    (fixture / "stopped").write_text(store.read_state().status)


if __name__ == "__main__":
    trace_worker_main()
