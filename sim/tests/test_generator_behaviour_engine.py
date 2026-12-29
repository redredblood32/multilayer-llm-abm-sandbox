import json
import sys
import pytest
from simulation_engine.continuation.provider import ProviderSuspension
import csv
from pathlib import Path
from simulation_engine.runtime import generator_behaviour_trace as trace

IDENTITY = {"run_id": "t016", "decision_point": 1, "tick": 1, "step_id": "cycle",
            "execution_scope": "flat"}


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def traced_activation(generator, tmp_path, *, lane=None):
    """Run one dock_and_send under a binding. Returns (result_or_exception, rows, writer)."""
    writer = trace.GeneratorBehaviourWriter(tmp_path / "generator_behaviour.csv")
    writer.open(None)
    identity = {**IDENTITY, "generator_id": generator.id,
                "generator_id_type": type(generator.id).__name__}
    outcome = None
    try:
        with trace.bind(writer, identity, lane):
            outcome = generator.dock_and_send()
    except BaseException as exc:   # the tests below expect some activations to raise
        outcome = exc
    writer.close()
    return outcome, read_rows(writer.path), writer

sys.path.insert(0, str(Path(__file__).parent))
from test_generator_main import _generator, _network, _Receiver


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    monkeypatch.setattr("simulation_engine.sub_agents.generator_main.DEFAULT_RETRY_INITIAL_DELAY", 0.0)


def generator_script(*, action=False, receivers=(), tracking=False, fail_first=False,
                     repair=False, fail_task=None):
    decision_calls = 0
    def llm(payload):
        nonlocal decision_calls
        system = payload["system_message"]
        if "decision stage" in system:
            decision_calls += 1
            if fail_first and decision_calls == 1:
                return {}
            decision = {"status": "action_required" if action else "no_action",
                        "objective": "Notify." if action else None, "reason": "Observed."}
            if repair:
                decision["reasonn"] = decision.pop("reason")
            return {"decision": decision}
        if "global Tool Planner" in system:
            plan = {"tasks": [{"tool_task_id": f"GT{i}", "receiver_id": receiver,
                               "instruction": "Notify."}
                              for i, receiver in enumerate(receivers, 1)] if action else []}
            if tracking:
                plan["tracking_update"] = {"trend_values": {"risk": 2}, "snapshot": {"summary": "Now"}}
            return {"tool_plan": plan}
        # The task block is indented JSON inside the contract's text prompt.
        decoder = json.JSONDecoder()
        prompt = payload["prompt"]
        context = decoder.raw_decode(prompt[prompt.index('{'):])[0]
        task = context["current_tool_task"]
        if task["tool_task_id"] == fail_task:
            return {}
        return {"tool": {"receiver_id": task["receiver_id"], "content": ["ü warning\nline"]}}
    return llm


def make_generator(llm, *, tracking=False, receiver_ids=("A", "B")):
    contract = {"prompt": "Observe.", "task": "Notify."}
    if tracking:
        contract["tracking_directives"] = {"trend": "Track risk.", "snapshot": "Describe now."}
    generator = _generator("G", llm=llm, network=_network(*receiver_ids), contract=contract)
    generator.latest_elements_from_ABM = {rid: _Receiver(rid, []) for rid in receiver_ids}
    return generator


def test_g1_no_action(tmp_path):
    generator = make_generator(generator_script())
    outcome, rows, writer = traced_activation(generator, tmp_path)
    assert [r["phase"] for r in rows] == ["decision", "final_docking"]
    assert rows[-1]["tools_made"] == rows[-1]["tools_dispatched"] == "[]"
    assert rows[-1]["tracker_values"] == ""


def test_g2_tracker_only(tmp_path):
    generator = make_generator(generator_script(tracking=True), tracking=True)
    outcome, rows, _ = traced_activation(generator, tmp_path)
    assert [r["phase"] for r in rows] == ["decision", "tool_planning", "final_docking"]
    tracking = json.loads(rows[-1]["tracker_values"])
    assert set(tracking) == {"trend", "snapshot"}
    assert tracking["trend"]["latest_observation"] == generator.tracking_tool_box.raw_values_horizon[-1]
    assert tracking["trend"]["content"] == outcome["tracking"]["trend"]["content"]


def test_g3_two_builds(tmp_path):
    generator = make_generator(generator_script(action=True, receivers=("A", "B")))
    outcome, rows, _ = traced_activation(generator, tmp_path)
    assert outcome["tools_allowed"] == 2, outcome
    assert [r["phase"] for r in rows] == ["decision", "tool_planning", "tool_builder", "tool_builder", "final_docking"]
    assert [r["plan_index"] for r in rows[2:4]] == ["1", "2"]
    assert [r["tool_task_id"] for r in rows[2:4]] == ["GT1", "GT2"]


def test_g4_accepted_retry_records_actual_prompt(tmp_path):
    replies, prompts = [], []
    base = generator_script(fail_first=True)
    def llm(payload):
        reply = json.dumps(base(payload), ensure_ascii=False, indent=2).replace("\n", "\r\n")
        replies.append(reply)
        prompts.append(dict(payload))
        return reply
    generator = make_generator(llm)
    _, rows, _ = traced_activation(generator, tmp_path)
    assert rows[0]["accepted_attempt"] == "2"
    assert "previous_error" in rows[0]["input_text"]
    assert json.loads(rows[0]["metadata"])["rejected_attempts"][0]["attempt"] == 1
    assert rows[0]["output_text"] == replies[1]
    assert rows[0]["input_text"] == prompts[1]["prompt"]
    assert rows[0]["system_message"] == prompts[1]["system_message"]


def test_g5_repair_does_not_leak_to_next_stage(tmp_path):
    generator = make_generator(generator_script(tracking=True, repair=True), tracking=True)
    _, rows, _ = traced_activation(generator, tmp_path)
    assert json.loads(rows[0]["metadata"])["repair"]["status"] == "accepted"
    assert rows[1]["metadata"] == ""


def test_g6_failed_gt1_then_broadcast_gt2(tmp_path):
    generator = make_generator(generator_script(action=True, receivers=("A", "ALL"), fail_task="GT1"))
    _, rows, _ = traced_activation(generator, tmp_path)
    assert rows[2]["accepted_attempt"] == ""
    assert json.loads(rows[2]["metadata"])["status"] == "failed"
    assert "previous_error" in rows[2]["input_text"]
    assert json.loads(rows[-1]["metadata"])["failed_builds"][0]["tool_task_id"] == "GT1"
    assert json.loads(rows[-1]["tools_made"])[0]["tool_id"] == 1
    assert len(json.loads(rows[-1]["tools_dispatched"])) == 2


def test_g7_tracker_exception_keeps_aborted_rows(tmp_path, monkeypatch):
    generator = make_generator(generator_script(tracking=True), tracking=True)
    def fail(*args, **kwargs):
        raise RuntimeError("tracker unavailable")
    monkeypatch.setattr(generator, "_apply_tracking_update", fail)
    outcome, rows, _ = traced_activation(generator, tmp_path)
    assert isinstance(outcome, RuntimeError)
    assert json.loads(rows[-1]["metadata"])["status"] == "aborted"


def test_g8_partial_docking_exception(tmp_path, monkeypatch):
    generator = make_generator(generator_script(action=True, receivers=("ALL",)))
    original = generator._dock_one
    def fail(**kwargs):
        if kwargs["target_id"] == "B":
            raise RuntimeError("second delivery failed")
        return original(**kwargs)
    monkeypatch.setattr(generator, "_dock_one", fail)
    outcome, rows, _ = traced_activation(generator, tmp_path)
    assert isinstance(outcome, RuntimeError)
    assert json.loads(rows[-1]["metadata"])["status"] == "aborted"
    assert json.loads(rows[-1]["tools_dispatched"]) == [{"tool_id": 1, "receiver_id": "A", "reason": "broadcast_all"}]


def test_g9_suspension_discards_activation(tmp_path):
    def pause(payload):
        raise ProviderSuspension("paused")
    outcome, rows, writer = traced_activation(make_generator(pause), tmp_path)
    assert isinstance(outcome, ProviderSuspension)
    assert rows == [] and writer.dropped_activations == 0


def test_g10_compatibility_api_never_claims(tmp_path):
    writer = trace.GeneratorBehaviourWriter(tmp_path / trace.FILE_NAME)
    writer.open(None)
    with trace.bind(writer, IDENTITY, None):
        make_generator(generator_script()).tool_generator()
    writer.close()
    assert read_rows(writer.path) == []


def test_g11_capture_never_enters_model_memory(tmp_path):
    base = generator_script(tracking=True)
    observed = []
    def llm(payload):
        if "global Tool Planner" in payload["system_message"]:
            observed.append(payload["prompt"])
            # Existing semantic keys (phase, status) are expected; trace payloads are not.
            assert not ({"input_text", "output_text", "system_message", "generator_behaviour"} & set(generator.internal_memory_stream))
        return base(payload)
    generator = make_generator(llm, tracking=True)
    _, rows, _ = traced_activation(generator, tmp_path)
    assert observed and '"system_message"' not in observed[0]
    assert generator.internal_memory_stream == {}


def test_g12_broadcast_mixed_delivery(tmp_path):
    generator = make_generator(generator_script(action=True, receivers=("ALL",)))
    generator.latest_elements_from_ABM["B"].element_active = False
    _, rows, _ = traced_activation(generator, tmp_path)
    assert json.loads(rows[-1]["tools_dispatched"])[0]["receiver_id"] == "A"
    assert json.loads(rows[-1]["metadata"])["rejections"] == [{"tool_id": 1, "receiver_id": "B", "reason": "receiver_inactive"}]


def test_corrupt_trend_values_keep_actual_updated_flag(tmp_path):
    base = generator_script(tracking=True)
    def llm(payload):
        reply = base(payload)
        if "tool_plan" in reply:
            reply["tool_plan"]["tracking_update"]["trend_values"] = "not numerical"
        return reply
    generator = make_generator(llm, tracking=True)
    result, rows, _ = traced_activation(generator, tmp_path)
    trend = json.loads(rows[-1]["tracker_values"])["trend"]
    assert trend["updated"] and trend["observed_this_activation"] and trend["values_corrupt"]
    assert trend["latest_observation"] == generator.tracking_tool_box.raw_values_horizon[-1]
    assert trend["content"] == result["tracking"]["trend"]["content"]


def test_broadcast_with_no_recipients_records_intended_receiver(tmp_path):
    generator = make_generator(generator_script(action=True, receivers=("ALL",)), receiver_ids=())
    result, rows, _ = traced_activation(generator, tmp_path)
    assert result["tools_allowed"] == 0 and result["tools_rejected"] == 1
    assert json.loads(rows[-1]["tools_dispatched"]) == []
    assert json.loads(rows[-1]["metadata"])["rejections"] == [
        {"tool_id": 1, "receiver_id": "ALL", "reason": "broadcast_has_no_receivers"}]


def test_stage_roles_without_default_llm_and_different_registry_id(tmp_path):
    engine = make_engine(plan(), tmp_path, ScriptedProvider())
    engine.generator_behaviour.open(None)
    generator = make_generator(None)
    generator.stage_llms = {"planner": generator_script()}
    result = engine._call_with_dashboard_llm_wait(
        generator, dp=1, tick=1, step_id="direct", element_id=7,
        llm_role="generator", call=generator.dock_and_send)
    engine.generator_behaviour.close()
    _, rows = csv_rows(tmp_path)
    assert result["tools_total"] == 0
    assert rows[0]["generator_id"] == "7" and rows[0]["generator_id_type"] == "int"


def test_flat_conditional_and_omitted_docking_report(tmp_path):
    from structures_phase1_fixture import route
    frozen = {"elements": [{"id": eid, "type": "generator"} for eid in ("E1", "E2")],
              "network": {"signaling_payload_batch": [route("E1", "E2")]}, "abm": {},
              "run_config": {"run_id": "flat_conditional", "decision_points": 1,
                  "ticks_per_decision_point": 1, "reflection_ingestion": {"enabled": False},
                  "report": {"include_docking_results": False},
                  "execution_plan": [{"step_id": "outer", "type": "element_cycle", "element_ids": ["E1"]}],
                  "conditional_execution": {"flows": [{"flow_id": "flat_flow", "stages": [
                      {"generator_id": "E1", "action": "dock_and_send"},
                      {"generator_id": "E2", "action": "dock_and_send"}]}]}}}
    engine = make_engine(frozen, tmp_path, ScriptedProvider({"E1": "E2"}))
    assert engine.run()["status"] == "success"
    _, rows = csv_rows(tmp_path)
    final = next(r for r in rows if r["generator_id"] == "E2" and r["phase"] == "final_docking")
    assert final["execution_scope"] == "conditional"
    assert final["structure_id"] == final["visit_key"] == ""
    assert final["flow_id"] == "flat_flow" and final["stage_index"] == "1"
    assert json.loads(final["parent_element_id"]) == "E1"
    source = next(r for r in rows if r["generator_id"] == "E1" and r["phase"] == "final_docking")
    assert json.loads(source["tools_dispatched"]) == [{"tool_id": 1, "receiver_id": "E2", "reason": "allowed"}]

from t016_engine_harness import *
from simulation_engine.runtime.structures import StructureSectionFailure

def test_e1_scopes_and_counts(tmp_path):
    provider = ScriptedProvider(ROUTES, delay=0.02)
    engine = make_engine(plan(), tmp_path, provider)
    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    path, rows = csv_rows(tmp_path)
    finals = [r for r in rows if r["phase"] == "final_docking"]
    planner_calls = sum(n for (eid, role), n in provider.calls().items() if role == "planner")
    assert len(finals) == planner_calls
    assert len(rows) == sum(provider.calls().values()) + len(finals)
    scope = {(r["generator_id"], r["execution_scope"], r["structure_id"]) for r in finals}
    assert ("E1", "flat", "") in scope and ("E2", "flat", "") in scope
    assert ("E3", "structure", "S1") in scope and ("E5", "structure", "S2") in scope
    assert ("E4", "structure_conditional", "S1") in scope
    assert ("E1", "structure_conditional", "S2") in scope      # Outside E1 run from the S2 lane
    assert ("E7", "structure", "S3") in scope and ("E8", "structure", "S4") in scope
    e4 = next(r for r in finals if r["generator_id"] == "E4")
    assert e4["flow_id"] == "E3_to_E4" and e4["visit_key"].endswith("/S1")
    assert all(r["generator_id_type"] == "str" for r in rows if r["phase"] != "section_status")
    summary = report["run_summary"]["generator_behaviour"]
    assert summary["status"] == "complete" and summary["rows"] == len(rows)
    assert "/" not in json.dumps(summary)                       # No paths in the report


def test_e2_reverse_completion_keeps_section_order_and_bytes(tmp_path):
    outputs = []
    for name in ("one", "two"):
        provider = ScriptedProvider(ROUTES, delay=0.02)
        engine = make_engine(plan(), tmp_path / name, provider)
        south_first(engine, provider)
        assert engine.run()["status"] == "success"
        assert engine.structure_execution_diagnostics()["sections"][0]["completion_order"] == ["S2", "S1"]
        path, rows = csv_rows(tmp_path / name)
        outputs.append(path.read_bytes())
        lanes = [r["structure_id"] for r in rows if r["structure_id"] in ("S1", "S2")]
        assert lanes == sorted(lanes)          # every S1 row before every S2 row
    assert outputs[0] == outputs[1]


def test_e3_failed_lane_writes_section_status(tmp_path):
    provider = ScriptedProvider(ROUTES)
    engine = make_engine(plan(), tmp_path, provider)
    original_push = engine._step_abm_push

    def failing_push(step, dp, tick, step_index=None):
        if step["step_id"].endswith("/s1_snapshot"):
            raise RuntimeError("snapshot service unavailable")
        return original_push(step=step, dp=dp, tick=tick, step_index=step_index)

    engine._step_abm_push = failing_push
    with pytest.raises(StructureSectionFailure):
        engine.run()
    path, rows = csv_rows(tmp_path)
    status = {r["structure_id"]: json.loads(r["metadata"])["status"]
              for r in rows if r["phase"] == "section_status"}
    assert status["S1"] == "failed" and status["S2"] in ("finished", "aborted")
    # Each lane's status row follows that lane's own activation rows.
    order = [(r["structure_id"], r["phase"]) for r in rows if r["structure_id"] in ("S1", "S2")]
    s1_status = order.index(("S1", "section_status"))
    assert all(sid == "S1" for sid, _ in order[:s1_status + 1])
    assert path.with_name("generator_behaviour.withheld.csv").exists() is False


@pytest.mark.parametrize("fragment", [
    "element_E2",        # flat work-unit boundary: E1 committed, E2 replayed
    "element_E4",        # inside S1's lane: the section is interrupted and replayed from section entry
    "section_entry:",    # just before the first section's entry checkpoint
    "element_E7",        # inside the second section
])
def test_e4_continue_matches_uninterrupted_bytes(tmp_path, fragment):
    base_provider = ScriptedProvider(ROUTES)
    with resumable_engine(plan(), tmp_path / "base" / "store", tmp_path / "base" / "out",
                          base_provider, session="b") as (engine, _store):
        assert engine.run()["status"] == "success"
    baseline_path, _ = csv_rows(tmp_path / "base" / "out")

    provider = ScriptedProvider(ROUTES)
    report, attempt1, attempt2 = run_with_pause(plan(), tmp_path / "paused", provider, fragment)
    assert report["status"] == "success"
    assert sum(provider.calls().values()) == sum(base_provider.calls().values())   # no extra dispatches
    resumed_path, _ = csv_rows(attempt2)
    assert resumed_path.read_bytes() == baseline_path.read_bytes()
    assert report["run_summary"]["generator_behaviour"]["coverage"] == "full"


def test_e5_content_repair_episode_links_to_ledger(tmp_path):
    from simulation_engine.continuation.provider import NeedsAttentionError
    from simulation_engine.continuation.content_recovery import grant_content_repair

    class InvalidBuilder(ScriptedProvider):
        invalid = True
        def reply(self, element_id, role):
            if self.invalid and (element_id, role) == ("E1", "tool"):
                return {}
            return super().reply(element_id, role)

    from structures_phase1_fixture import route
    frozen = plan()
    frozen["network"]["signaling_payload_batch"].append(route("E1", "E2"))
    provider = InvalidBuilder({**ROUTES, "E1": "E2"})
    with resumable_engine(frozen, tmp_path / "store", tmp_path / "first", provider, session="a1") as (engine, store):
        with pytest.raises(NeedsAttentionError) as attention:
            engine.run()
        _, rows = csv_rows(tmp_path / "first")
        assert all(row["generator_id"] != "E1" for row in rows)
        assert grant_content_repair(store, attention.value.detail, actor="test")
        store.end_owner_session("a1", reason="needs_attention")
    provider.invalid = False
    with resumable_engine(frozen, tmp_path / "store", tmp_path / "second", provider, session="a2") as (engine, store):
        assert engine.run()["status"] == "success"
        _, rows = csv_rows(tmp_path / "second")
        accepted = next(row for row in rows if row["generator_id"] == "E1" and row["phase"] == "tool_builder")
        assert accepted["content_episode"] == "1"
        assert accepted["invocation_id"]
        assert store.latest_request_id(accepted["invocation_id"]) == accepted["request_id"]
        assert sum(row["generator_id"] == "E1" and row["execution_scope"] == "flat"
                   and row["phase"] == "tool_builder" for row in rows) == 1


def test_e6_shortened_source_is_withheld_without_failing_run(tmp_path):
    provider = ScriptedProvider(ROUTES)
    with resumable_engine(plan(), tmp_path / "store", tmp_path / "first", provider, session="a1") as (engine, store):
        original = engine.continuation.check_pause_point
        def pause(reason):
            if "element_E7" in reason:
                raise ProviderSuspension("paused", {"reason": reason})
            return original(reason)
        engine.continuation.check_pause_point = pause
        with pytest.raises(ProviderSuspension):
            engine.run()
        store.end_owner_session("a1", reason="paused")
    source, _ = csv_rows(tmp_path / "first")
    source.write_bytes(source.read_bytes()[:-10])
    with resumable_engine(plan(), tmp_path / "store", tmp_path / "second", provider, session="a2") as (engine, store):
        report = engine.run()
    assert report["status"] == "success"
    assert report["run_summary"]["generator_behaviour"]["status"] == "withheld"
    assert not list((tmp_path / "second").rglob(trace.FILE_NAME))


@pytest.mark.parametrize("fault", ["phase", "append", "checkpoint_sync"])
def test_trace_faults_preserve_provider_calls_and_delivery(tmp_path, monkeypatch, fault):
    base_provider = ScriptedProvider(ROUTES)
    base_engine = make_engine(plan(), tmp_path / "base", base_provider)
    baseline = base_engine.run()
    provider = ScriptedProvider(ROUTES)
    frozen = plan()
    if fault == "phase":
        native = trace.ActivationCapture._write
        fired = False
        def phase(self, **kwargs):
            nonlocal fired
            if not fired:
                fired = True
                raise OSError("scripted phase failure")
            return native(self, **kwargs)
        monkeypatch.setattr(trace.ActivationCapture, "_write", phase)
    elif fault == "append":
        native = trace._write_chunk
        fired = False
        def append(file, data):
            nonlocal fired
            if not fired and file.tell() >= len(trace.header_bytes()):
                fired = True
                file.write(data[:5])
                raise OSError("scripted append failure")
            return native(file, data)
        monkeypatch.setattr(trace, "_write_chunk", append)
    with resumable_engine(frozen, tmp_path / "store", tmp_path / "out", provider, session="a1") as (engine, store):
        if fault == "checkpoint_sync":
            native_open = engine.generator_behaviour.open
            def opened(*args, **kwargs):
                native_open(*args, **kwargs)
                file = engine.generator_behaviour._fh
                class SyncFailure:
                    def __getattr__(self, name):
                        return getattr(file, name)
                    def fileno(self):
                        raise OSError("scripted sync failure")
                engine.generator_behaviour._fh = SyncFailure()
            monkeypatch.setattr(engine.generator_behaviour, "open", opened)
        report = engine.run()
    assert report["status"] == "success"
    assert report["run_summary"]["generator_behaviour"]["status"] == "incomplete"
    assert provider.calls() == base_provider.calls()
    assert {eid: el._inbound_sequence for eid, el in engine.elements.items()} == {
        eid: el._inbound_sequence for eid, el in base_engine.elements.items()}
    _, rows = csv_rows(tmp_path / "out")
    assert all(row["run_id"] == "t016" and row["phase"] for row in rows)
    assert not any(path.name.startswith("activation_") for path in (tmp_path / "out").rglob("*"))


def test_inactive_disabled_and_typed_generator_identity(tmp_path):
    frozen = plan()
    frozen["elements"][0]["element_active"] = False
    provider = ScriptedProvider(ROUTES)
    engine = make_engine(frozen, tmp_path / "inactive", provider)
    assert engine.run()["status"] == "success"
    _, rows = csv_rows(tmp_path / "inactive")
    assert all(row["generator_id"] != "E1" for row in rows)
    frozen = plan()
    frozen["run_config"]["generator_behaviour_trace"] = {"enabled": False}
    engine = make_engine(frozen, tmp_path / "disabled", ScriptedProvider(ROUTES))
    assert engine.run()["run_summary"]["generator_behaviour"]["status"] == "disabled"
    assert not list((tmp_path / "disabled").rglob(trace.FILE_NAME))
    identities = set()
    for element_id in (7, "7"):
        frozen = {"elements": [{"id": element_id, "type": "generator"}],
                  "network": {}, "abm": {}, "run_config": {"run_id": "typed", "decision_points": 1,
                  "ticks_per_decision_point": 1, "reflection_ingestion": {"enabled": False},
                  "execution_plan": [{"step_id": "typed", "type": "element_cycle", "element_ids": [element_id]}]}}
        root = tmp_path / type(element_id).__name__
        engine = make_engine(frozen, root, ScriptedProvider())
        assert engine.run()["status"] == "success"
        _, rows = csv_rows(root)
        identities.update((r["generator_id"], r["generator_id_type"]) for r in rows)
    assert identities == {("7", "int"), ("7", "str")}


class HeadlessTraceRun:
    """Disposable project, real detached workers and UI-facing API controls."""
    def __init__(self, root, monkeypatch, scenario):
        from simulation_engine.headless import api
        from structures_phase1_fixture import route
        self.root, self.api = root, api
        self.fixture = root / "fixture"
        self.fixture.mkdir(parents=True)
        self.runtime = root / "runtime"
        self.repo = root / "repo"
        self.repo.mkdir()
        (self.repo / "simulation_engine").symlink_to(Path(runtime.__file__).parents[1], target_is_directory=True)
        self.project = "t016"
        self.processes = []
        monkeypatch.setenv("T016_FIXTURE", str(self.fixture))
        monkeypatch.setenv("T016_SCENARIO", scenario)
        monkeypatch.setenv("SIMULATION_CONTINUATION_STORE_ROOT", str(root / "durable"))
        monkeypatch.setattr(api, "launch_simulation_worker", self.launch)
        # Equivalent independent fixtures deliberately share invocation identity.
        monkeypatch.setattr("simulation_engine.continuation.new_lineage_id", lambda: "simulation_lineage_t016")
        frozen = plan()
        frozen["run_config"]["continuation_enabled"] = True
        frozen["network"]["signaling_payload_batch"].append(route("E1", "E2"))
        self.attempt = api.start_simulation_run(self.runtime, self.repo, self.project, frozen)

    def launch(self, **kwargs):
        process = launch_trace_worker(**kwargs)
        self.processes.append(process)
        return process

    def store(self, attempt=None):
        from simulation_engine.headless.run_store import SimulationRunStore
        return SimulationRunStore(self.api._run_dir(self.runtime, self.project, attempt or self.attempt))

    def wait(self, predicate, timeout=40):
        import time
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            if self.processes[-1].poll() is not None:
                # The caller can wait for state or worker-exit evidence after exit.
                if predicate():
                    return
                pytest.fail(self.store().worker_log_path.read_text())
            time.sleep(0.05)
        pytest.fail(self.store().worker_log_path.read_text())

    def exited(self):
        self.wait(lambda: self.processes[-1].poll() is not None)
        return self.store().read_state()

    def continued(self):
        prior = self.attempt
        self.attempt = self.api.continue_simulation_run(self.runtime, self.repo, self.project, prior)
        assert self.api.continue_simulation_run(self.runtime, self.repo, self.project, prior) == self.attempt
        return self.store()

    def completed(self):
        state = self.exited()
        assert state.status == "completed", (state, self.store().worker_log_path.read_text())
        return self.api.load_completed_simulation_report(self.runtime, self.project, self.attempt)

    def csv(self):
        from simulation_engine.headless.output_store import artifact_root
        return csv_rows(artifact_root(self.store()))[0]

    def events(self):
        path = self.fixture / "events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def world(self):
        return json.loads((self.fixture / f"world_{self.processes[-1].pid}.json").read_text())

    def close(self):
        import os
        import signal
        for process in self.processes:
            if process.poll() is None:
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)


@pytest.fixture
def headless_trace(tmp_path, monkeypatch):
    runs = []
    def create(name, scenario):
        run = HeadlessTraceRun(tmp_path / name, monkeypatch, scenario)
        runs.append(run)
        return run
    yield create
    for run in runs:
        run.close()


@pytest.mark.parametrize("scenario", ["pause_flat", "pause_structure"])
def test_headless_pause_continue_twice_and_read_only_refresh(headless_trace, scenario, monkeypatch):
    from simulation_engine.headless import watcher
    baseline = headless_trace("baseline", "none")
    baseline.completed()
    expected = baseline.csv().read_bytes()
    run = headless_trace("paused", scenario)
    run.wait(lambda: (run.fixture / "ready").exists())
    run.api.request_simulation_pause(run.runtime, run.project, run.attempt)
    (run.fixture / "release").touch()
    assert run.exited().status == "paused", run.store().worker_log_path.read_text()
    source = run.csv()
    before = source.read_bytes()
    for _ in range(3):
        run.api.read_simulation_run_view(run.runtime, run.project, run.attempt)
    assert source.read_bytes() == before
    monkeypatch.setattr(watcher, "_launch", lambda *args: {"fixture": True})
    control = watcher.set_watcher_enabled(run.runtime, run.project, run.attempt, True)
    assert control["hold"]
    watcher.tick(run.runtime, run.project, run.attempt, control["generation"])
    assert len(run.processes) == 1 and source.read_bytes() == before
    run.continued()
    report = run.completed()
    assert run.csv().read_bytes() == expected
    assert source.read_bytes() == before
    assert report["run_summary"]["generator_behaviour"]["coverage"] == "full"
    assert sum(e["kind"] == "dispatch" for e in run.events()) == sum(e["kind"] == "dispatch" for e in baseline.events())
    assert run.world() == baseline.world()


@pytest.mark.parametrize("scenario", ["append_tail", "after_checkpoint"])
def test_headless_worker_death_excludes_uncommitted_tail(headless_trace, scenario):
    baseline = headless_trace("baseline", "none")
    baseline.completed()
    run = headless_trace("killed", scenario)
    run.exited()
    assert run.processes[0].returncode == (137 if sys.platform == "win32" else -9)
    source = run.csv()
    original = source.read_bytes()
    run.continued()
    run.completed()
    assert run.csv().read_bytes() == baseline.csv().read_bytes()
    assert source.read_bytes() == original
    assert sum(e["kind"] == "dispatch" for e in run.events()) == sum(e["kind"] == "dispatch" for e in baseline.events())
    assert run.world() == baseline.world()


@pytest.mark.parametrize("scenario", ["provider", "content"])
@pytest.mark.parametrize("automatic", [False, True])
def test_headless_provider_and_content_recovery(headless_trace, monkeypatch, scenario, automatic):
    from simulation_engine.headless import watcher
    from simulation_engine.continuation.store import ContinuationStore
    run = headless_trace("recovery", scenario)
    assert run.exited().status == ("waiting_provider" if scenario == "provider" else "needs_attention"), run.store().worker_log_path.read_text()
    source = run.csv()
    before = source.read_bytes()
    prior = run.attempt
    if automatic:
        monkeypatch.setattr(watcher, "_launch", lambda *args: {"fixture": True})
        control = watcher.set_watcher_enabled(run.runtime, run.project, prior, True)
        watcher.tick(run.runtime, run.project, prior, control["generation"])
        run.attempt = run.api.read_active_simulation_attempt_id(run.runtime, run.project)
    else:
        if scenario == "provider":
            assert run.api.retry_unresolved_operation(run.runtime, run.project, prior, request_id="retry_t016")
            assert run.api.retry_unresolved_operation(run.runtime, run.project, prior, request_id="retry_t016")
            assert source.read_bytes() == before
        run.continued()
    report = run.completed()
    assert source.read_bytes() == before
    _, rows = csv_rows(run.csv().parent)
    row = next(r for r in rows if r["generator_id"] == "E1" and r["execution_scope"] == "flat" and r["phase"] == "tool_builder")
    assert row["content_episode"] == ("1" if scenario == "content" else "0")
    with ContinuationStore(run.store().read_input()["continuation"]["store_path"], create=False) as db:
        assert db.latest_request_id(row["invocation_id"]) == row["request_id"]
    assert report["run_summary"]["generator_behaviour"]["status"] == "complete"
    assert run.world() == {"E1": 1, "E2": 2, "E3": 0, "E4": 1, "E5": 0, "E6": 1, "E7": 0, "E8": 0}
    assert sum(e["kind"] == "dispatch" for e in run.events()) == (20 if scenario == "provider" else 22)


def test_headless_cancel_paused_and_restart_fresh_lineage(headless_trace, monkeypatch):
    from simulation_engine.headless import watcher
    run = headless_trace("cancel", "pause_flat")
    run.wait(lambda: (run.fixture / "ready").exists())
    run.api.request_simulation_pause(run.runtime, run.project, run.attempt)
    (run.fixture / "release").touch()
    assert run.exited().status == "paused"
    source = run.csv()
    before = source.read_bytes()
    prior = run.attempt
    lineage = run.store().read_input()["continuation"]["lineage_id"]
    monkeypatch.setattr(watcher, "_launch", lambda *args: {"fixture": True})
    control = watcher.set_watcher_enabled(run.runtime, run.project, prior, True)
    run.api.request_simulation_cancel(run.runtime, run.project, prior)
    assert run.store().read_state().status == "cancelled"
    watcher.tick(run.runtime, run.project, prior, control["generation"])
    assert len(run.processes) == 1 and source.read_bytes() == before
    monkeypatch.setattr("simulation_engine.continuation.new_lineage_id", lambda: "simulation_lineage_t016_restart")
    run.attempt = run.api.retry_simulation_run(run.runtime, run.repo, run.project, prior)
    report = run.completed()
    assert run.store().read_input()["continuation"]["lineage_id"] != lineage
    assert source.read_bytes() == before
    assert report["run_summary"]["generator_behaviour"]["coverage"] == "full"
    assert len(csv_rows(run.csv().parent)[1]) == 28


@pytest.mark.parametrize("scenario", ["publication", "withheld", "incomplete", "from_resume"])
def test_headless_retry_finalization_preserves_trace_and_never_computes(headless_trace, scenario):
    from simulation_engine.headless.output_store import artifact_root
    from simulation_engine.contracts.contract import simulation_engine_stage_paths
    run = headless_trace("finalize", scenario)
    assert run.exited().status == "failed"
    events_before = run.events()
    prior = run.attempt
    report_before = json.loads(next(artifact_root(run.store()).rglob("computation_complete.json")).read_text())["report"]
    summary = report_before["run_summary"]["generator_behaviour"]
    assert summary["status"] == (scenario if scenario in {"withheld", "incomplete"} else "complete")
    assert summary["coverage"] == ("from_resume" if scenario == "from_resume" else "full")
    original = run.csv().read_bytes() if scenario != "withheld" else None
    run.attempt = run.api.retry_simulation_finalization(run.runtime, run.repo, run.project, prior)
    assert run.api.retry_simulation_finalization(run.runtime, run.repo, run.project, prior) == run.attempt
    report = run.completed()
    assert report["run_summary"]["generator_behaviour"] == summary
    assert run.events() == events_before
    public = simulation_engine_stage_paths(run.repo, "t016").raw_dir / trace.FILE_NAME
    if original is None:
        assert not public.exists() and not list(artifact_root(run.store()).rglob(trace.FILE_NAME))
    else:
        assert public.read_bytes() == original == run.csv().read_bytes()
