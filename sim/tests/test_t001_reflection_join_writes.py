"""The structure join writes the raw Reflection capture file once.

Rewriting the full file for each buffered capture makes join time grow
with the capture count and file size. These tests check the write count
and verify that batching preserves the published bytes.

Scripted provider only; disposable run directories.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from structures_phase1_fixture import make_engine  # noqa: E402
from test_structures_phase1_review import _agent_section_plan, _retrieval_provider  # noqa: E402

from simulation_engine.runtime import reflection_ingestion_collector as collector_module  # noqa: E402
from simulation_engine.runtime.reflection_ingestion_collector import (  # noqa: E402
    ReflectionIngestionCollector,
)
from simulation_engine.runtime.simulation_engine_v1_active_dev import processor  # noqa: E402

AGENTS = (("A1", "household"), ("A2", "firm"), ("A3", "school"), ("A4", "council"))
FIXED_NOW = "2026-11-16T03:57:44Z"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _plan(*, decision_points: int = 2, **reflection):
    plan = _agent_section_plan(reflection=True, agents=AGENTS, max_in_flight=4)
    plan["run_config"]["decision_points"] = decision_points
    plan["run_config"]["reflection_ingestion"].update(reflection)
    return plan


@contextlib.contextmanager
def _per_record_writes():
    """Write each record separately to provide an unbatched comparison."""
    yield


class _WriteLog:
    """Record every raw-file write and whether it happened inside a join drain."""

    def __init__(self, monkeypatch):
        self.writes: list[dict] = []
        self.in_drain = 0
        self.drains = 0
        original_write = collector_module._atomic_write_json
        original_drain = processor._apply_structure_deferred_effects

        def write(path, payload, **kwargs):
            result = original_write(path, payload, **kwargs)
            if Path(path).name == "reflection_signals_capture.json":
                self.writes.append({"in_drain": self.in_drain, "drain": self.drains,
                                    "sha": _sha(Path(path))})

            return result

        def drain(engine, scheduler):
            self.drains += 1
            self.in_drain += 1
            try:
                return original_drain(engine, scheduler)
            finally:
                self.in_drain -= 1

        monkeypatch.setattr(collector_module, "_atomic_write_json", write)
        monkeypatch.setattr(processor, "_apply_structure_deferred_effects", drain)

    def drain_writes(self, drain: int) -> list[str]:
        return [w["sha"] for w in self.writes if w["in_drain"] and w["drain"] == drain]


def _run(root: Path, monkeypatch, *, legacy: bool = False, **reflection):
    monkeypatch.setattr(collector_module, "_utc_now", lambda: FIXED_NOW)
    if legacy:
        monkeypatch.setattr(ReflectionIngestionCollector, "batch_incremental_writes",
                            lambda self: _per_record_writes())
    log = _WriteLog(monkeypatch)
    provider = _retrieval_provider(agent_ids=[agent_id for agent_id, _ in AGENTS])
    provider.agent_roles["decomposition"] = lambda _payload: {"decomposition": {
        "profile_fields": [{"domain": "mobility", "role": "direct_candidate"}], "queries": []}}
    engine = make_engine(_plan(**reflection), root, provider)
    engine.initialize()
    report = engine.run()
    assert report["status"] == "success", report["run_summary"]["execution_failures"]
    return engine, log


# ------------------------------------------------------------- engine level


def test_join_writes_raw_file_once_with_same_bytes_as_per_record_writes(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        legacy_engine, legacy = _run(tmp_path / "legacy", patch, legacy=True)
        legacy_raw = legacy_engine.reflection_collector.raw_path
        legacy_final = (_sha(legacy_raw), _sha(legacy_engine.reflection_collector.canonical_path))
    engine, batched = _run(tmp_path / "batched", monkeypatch)
    collector = engine.reflection_collector

    assert legacy.drains == batched.drains == 2
    for drain in (1, 2):
        before = legacy.drain_writes(drain)
        after = batched.drain_writes(drain)
        assert len(before) == len(AGENTS)            # one rewrite per capture without batching
        assert after == [before[-1]]                 # one write, same bytes as the last one
    assert (_sha(collector.raw_path), _sha(collector.canonical_path)) == legacy_final


def test_suppressed_join_does_not_write(tmp_path, monkeypatch):
    engine, log = _run(tmp_path, monkeypatch, write_incremental=False)
    assert log.drains == 2
    assert [w for w in log.writes if w["in_drain"]] == []
    assert engine.reflection_collector.raw_path.exists()      # finalize still writes


# ------------------------------------------------------------- collector level


def _collector(tmp_path, **kwargs) -> ReflectionIngestionCollector:
    return ReflectionIngestionCollector(repo_root=tmp_path, run_id="t001-batch", **kwargs)


def _missing_capture(collector: ReflectionIngestionCollector, agent_id: str) -> None:
    begun = collector.begin_agent_execution(agent_id=agent_id, decision_point=1, tick=0,
                                            step_id="cycle")
    collector.record_agent_execution(execution_token=begun["capture_token"], agent_id=agent_id,
                                     action_result={"results": []}, decision_point=1, tick=0,
                                     step_id="cycle")


def _count_saves(monkeypatch) -> list[dict]:
    saves: list[dict] = []
    original = ReflectionIngestionCollector.save_incremental

    def observed(self):
        result = original(self)
        saves.append(result)
        return result

    monkeypatch.setattr(ReflectionIngestionCollector, "save_incremental", observed)
    return saves


def test_batch_writes_once_when_dirty_and_never_when_clean(tmp_path, monkeypatch):
    collector = _collector(tmp_path)
    saves = _count_saves(monkeypatch)
    with collector.batch_incremental_writes():
        pass
    assert saves == []
    with collector.batch_incremental_writes():
        with collector.batch_incremental_writes():       # nested: only the outermost writes
            _missing_capture(collector, "A1")
        _missing_capture(collector, "A2")
        assert saves == []
        assert not collector.raw_path.exists()
    assert [save["saved"] for save in saves] == [True]
    raw = json.loads(collector.raw_path.read_text(encoding="utf-8"))
    assert raw["readiness"]["missing_envelope_count"] == 2
    _missing_capture(collector, "A3")                       # outside a batch: immediate
    assert len(saves) == 2


@pytest.mark.parametrize("guard", ["disabled_incremental", "quarantine_failed"])
def test_batch_respects_existing_write_guards(tmp_path, monkeypatch, guard):
    collector = _collector(tmp_path, write_incremental=guard != "disabled_incremental")
    if guard == "quarantine_failed":
        collector._quarantine_failed = True
    saves = _count_saves(monkeypatch)
    with collector.batch_incremental_writes():
        _missing_capture(collector, "A1")
    assert saves == []
    assert collector._incremental_batch_depth == 0 and not collector._incremental_batch_dirty


def test_explicit_save_inside_batch_still_writes_and_reports(tmp_path):
    collector = _collector(tmp_path)
    with collector.batch_incremental_writes():
        result = collector.save_incremental()
    assert result["saved"] is True and Path(result["path"]).exists()


def test_ordinary_exception_writes_records_applied_so_far(tmp_path, monkeypatch):
    collector = _collector(tmp_path)
    saves = _count_saves(monkeypatch)
    with pytest.raises(RuntimeError, match="boom"):
        with collector.batch_incremental_writes():
            _missing_capture(collector, "A1")
            raise RuntimeError("boom")
    assert len(saves) == 1
    raw = json.loads(collector.raw_path.read_text(encoding="utf-8"))
    assert raw["readiness"]["missing_envelope_count"] == 1
    assert collector._incremental_batch_depth == 0 and not collector._incremental_batch_dirty


def test_pause_or_termination_skips_the_write(tmp_path, monkeypatch):
    collector = _collector(tmp_path)
    saves = _count_saves(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        with collector.batch_incremental_writes():
            _missing_capture(collector, "A1")
            raise KeyboardInterrupt
    assert saves == []
    assert collector._incremental_batch_depth == 0 and not collector._incremental_batch_dirty
    with collector.batch_incremental_writes():            # state is clean for the next join
        pass
    assert saves == []


# ------------------------------------------------------------- step 2: private view


def _finished_collector(tmp_path, monkeypatch) -> ReflectionIngestionCollector:
    engine, _log = _run(tmp_path, monkeypatch)
    return engine.reflection_collector


def _builder_bytes(collector, path: Path) -> bytes:
    collector_module._atomic_write_json(path, collector.build_capture_payload())
    return path.read_bytes()


def _view_bytes(collector, path: Path) -> bytes:
    original = collector_module._atomic_write_json
    collector_module._atomic_write_json(path, {})        # make sure the file is replaced
    payload = collector._capture_payload_view()
    collector_module.check_reflection_capture_schema(payload)
    original(path, payload)
    return path.read_bytes()


def test_private_view_writes_the_same_bytes_as_the_public_builder(tmp_path, monkeypatch):
    collector = _finished_collector(tmp_path / "run", monkeypatch)
    assert collector.canonical_path.exists()               # candidate payload present too
    expected = _builder_bytes(collector, tmp_path / "builder.json")
    assert _view_bytes(collector, tmp_path / "view.json") == expected
    # Legacy checkpoint restore: state comes back through import_continuation_state.
    restored = ReflectionIngestionCollector(repo_root=tmp_path / "restored", run_id=collector.run_id)
    restored.import_continuation_state(collector.export_continuation_state())
    restored.started_at = collector.started_at
    assert _view_bytes(restored, tmp_path / "r_view.json") == _builder_bytes(restored, tmp_path / "r_b.json")
    # save_incremental uses the view; the file matches the builder output.
    restored.write_incremental = True
    assert restored.save_incremental()["saved"] is True
    assert restored.raw_path.read_bytes() == _builder_bytes(restored, tmp_path / "r_b2.json")


def test_view_shares_state_but_public_payloads_stay_detached(tmp_path, monkeypatch):
    collector = _finished_collector(tmp_path, monkeypatch)
    view = collector._capture_payload_view()
    assert view["capture_events"] is collector._capture_events
    assert view["accepted_envelopes"][0] is collector._accepted[0]["envelope"]
    assert view["context_tables"]["harness_trace_table"][0] is collector._accepted[0]["harness_rows"][0]
    before = collector.raw_path.read_bytes()
    public = collector.build_capture_payload()
    public["capture_events"][0]["runtime"]["step_id"] = "edited"
    public["context_tables"]["harness_trace_table"][0]["role"] = "edited"
    public["accepted_envelopes"][0]["run_id"] = "edited"
    assert collector.save_incremental()["saved"] is True
    assert collector.raw_path.read_bytes() == before


def _encode_failure(monkeypatch, collector):
    collector._collector_errors.append({"code": "probe", "message": float("nan")})


def _fsync_failure(monkeypatch, collector):
    def fail(_fd):
        raise OSError("fsync failed")
    monkeypatch.setattr(collector_module.os, "fsync", fail)


def _replace_failure(monkeypatch, collector):
    def fail(_src, _dst):
        raise OSError("replace failed")
    monkeypatch.setattr(collector_module.os, "replace", fail)


@pytest.mark.parametrize("inject", [_encode_failure, _fsync_failure, _replace_failure],
                         ids=["encode", "fsync", "replace"])
def test_write_failure_keeps_previous_file_and_reports(tmp_path, monkeypatch, inject):
    collector = _collector(tmp_path)
    _missing_capture(collector, "A1")                       # writes immediately
    previous = collector.raw_path.read_bytes()
    with monkeypatch.context() as patch:
        inject(patch, collector)
        with collector.batch_incremental_writes():
            _missing_capture(collector, "A2")
    assert collector.raw_path.read_bytes() == previous     # still the last complete file
    json.loads(previous)
    assert [p.name for p in collector.raw_path.parent.iterdir() if p.name.endswith(".tmp")] == []
    assert collector._raw_write_failed is True
    assert collector._collector_errors[-1]["code"] == "raw_write_failed"
    # Readiness on the failing attempt stays withheld.
    if inject is _encode_failure:
        collector._collector_errors.pop(-2)                # drop the poisoned entry
    summary = collector.finalize("success")
    assert summary["canonical_ready"] is False
    assert summary["canonical_withheld_reason"] == "raw_write_failed"
    # After a restart the failure is still visible in the persisted errors.
    restored = ReflectionIngestionCollector(repo_root=tmp_path / "restored", run_id=collector.run_id)
    restored.import_continuation_state(collector.export_continuation_state())
    assert "raw_write_failed" in [error["code"] for error in restored._collector_errors]


# ------------------------------------------------------------- step 3: shared rows


def test_accepted_entry_and_event_share_trace_rows(tmp_path, monkeypatch):
    collector = _finished_collector(tmp_path, monkeypatch)
    accepted_events = [e for e in collector._capture_events if e["envelope_status"] == "accepted"]
    assert accepted_events and any(e["harness_steps"] for e in accepted_events)
    for event in accepted_events:
        entry = collector._accepted[event["accepted_envelope_index"]]
        assert event["harness_steps"] is entry["harness_rows"]
        assert event["tool_calls"] is entry["tool_rows"]
    # Both public fields still serialize.
    raw = json.loads(collector.raw_path.read_text(encoding="utf-8"))
    rows = sum(len(e["harness_steps"]) for e in raw["capture_events"])
    assert rows and rows == len(raw["context_tables"]["harness_trace_table"])


def test_restore_shares_only_equal_rows(tmp_path, monkeypatch):
    collector = _finished_collector(tmp_path / "run", monkeypatch)
    state = collector.export_continuation_state()
    events = [e for e in state["capture_events"] if e["envelope_status"] == "accepted"]
    events[0]["harness_steps"][0]["role"] = "recorded differently"    # a legacy mismatch
    restored = ReflectionIngestionCollector(repo_root=tmp_path / "restored", run_id=collector.run_id)
    restored.import_continuation_state(state)
    restored_events = [e for e in restored._capture_events if e["envelope_status"] == "accepted"]
    first = restored._accepted[restored_events[0]["accepted_envelope_index"]]
    assert restored_events[0]["harness_steps"] is not first["harness_rows"]
    assert restored_events[0]["harness_steps"][0]["role"] == "recorded differently"
    assert first["harness_rows"][0]["role"] != "recorded differently"
    assert restored_events[0]["tool_calls"] is first["tool_rows"]
    for event in restored_events[1:]:
        entry = restored._accepted[event["accepted_envelope_index"]]
        assert event["harness_steps"] is entry["harness_rows"]
    # Export after restore still carries both values unchanged.
    assert restored.export_continuation_state()["capture_events"] == state["capture_events"]


# ------------------------------------------------------------- step 4: callbacks released


def test_join_releases_each_callback_as_it_runs(tmp_path, monkeypatch):
    remaining: list[tuple[str, int]] = []
    schedulers = []
    original_record = processor._record_reflection_ingestion_event
    original_drain = processor._apply_structure_deferred_effects

    draining = []

    def record(engine, **kwargs):
        if draining:                                  # skip the deferring call inside a lane
            for ctx in schedulers[-1].contexts:
                remaining.append((ctx.structure_id, len(ctx.deferred_effects)))
        return original_record(engine, **kwargs)

    def drain(engine, scheduler):
        schedulers.append(scheduler)
        draining.append(True)
        try:
            return original_drain(engine, scheduler)
        finally:
            draining.pop()

    monkeypatch.setattr(processor, "_record_reflection_ingestion_event", record)
    monkeypatch.setattr(processor, "_apply_structure_deferred_effects", drain)
    _run(tmp_path, monkeypatch)
    assert len(schedulers) == 2
    for scheduler in schedulers:
        for ctx in scheduler.contexts:
            assert len(ctx.deferred_effects) == 0 and ctx.deferred_tokens == {}
    # While P1's record runs, its own queue has already been popped.
    p1 = [count for structure_id, count in remaining if structure_id == "P1"]
    assert p1 and p1[0] == 0


# ------------------------------------------------------------- interruption


def _two_dp_reflection_plan():
    from test_structures_phase1_continue import _continuable

    plan = _continuable(_agent_section_plan(reflection=True))
    plan["run_config"]["decision_points"] = 2
    return plan


def _evidence(root: Path, scenario: str) -> dict:
    from test_structures_phase1_continue import headless_run

    result = headless_run(root, _two_dp_reflection_plan(), scenario)
    raws = [p for p in root.rglob("reflection_signals_capture.json") if "stale" not in p.parts]
    canonicals = [p for p in root.rglob("reflection_signals*.json")
                  if p.name != "reflection_signals_capture.json" and "stale" not in p.parts]
    assert len(canonicals) == 1, canonicals
    output = canonicals[0].parents[1]                  # the completed attempt's output
    for raw in raws:                                   # a killed attempt's diagnostic stays readable
        json.loads(raw.read_text(encoding="utf-8"))
    raws = [raw for raw in raws if raw.parents[1] == output]
    assert len(raws) == 1, raws
    kills = [e["reason"] for e in result["events"] if e.get("kind") == "kill"]
    dispatches = sum(e.get("kind") == "dispatch" for e in result["events"])
    return {"raw": raws[0].read_bytes(), "canonical": canonicals[0].read_bytes(),
            "kills": kills, "dispatches": dispatches, "pids": len(result["pids"])}


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory):
    return _evidence(tmp_path_factory.mktemp("uninterrupted"), "reflection_uninterrupted")


@pytest.mark.parametrize("scenario,reason", [
    ("reflection_mid_drain", "mid_reflection_drain"),
    ("reflection_after_temp_write", "after_raw_temp_write"),
    ("reflection_after_replace", "after_raw_replace"),
    ("reflection_after_commit", "after_section_checkpoint_commit"),
])
def test_kill_around_the_join_write_resumes_to_the_same_bytes(tmp_path, uninterrupted, scenario, reason):
    observed = _evidence(tmp_path, scenario)
    assert observed["kills"] == [reason] and observed["pids"] == 2
    assert uninterrupted["kills"] == [] and uninterrupted["pids"] == 1
    assert observed["dispatches"] == uninterrupted["dispatches"]
    assert observed["canonical"] == uninterrupted["canonical"]
    assert observed["raw"] == uninterrupted["raw"]
