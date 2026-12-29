"""Publication receipts, detached public data and atomic failure boundaries."""
import hashlib
import json
from pathlib import Path
from copy import deepcopy

import pytest

from simulation_engine.contracts import reflection_v2_contract as contract
from simulation_engine.headless import atomic_io, runner
from simulation_engine.runtime import reflection_ingestion_collector as cm


@pytest.fixture
def collector(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "_utc_now", lambda: "2026-11-16T03:57:44Z")
    c = cm.ReflectionIngestionCollector(repo_root=tmp_path, run_id="contract-test")
    envelope = json.loads((Path(__file__).parent / "fixtures/t005_valid_envelope.json").read_text())
    envelope["decision"]["tasks"][0]["title"] = "避難 — evacuate"
    coords = dict(agent_id="agent-4", decision_point=3, tick=1, step_id="agent-cycle")
    token = c.begin_agent_execution(**coords)["capture_token"]
    assert c.record_agent_execution(execution_token=token, **coords, action_result={
        "reflection_decision": envelope, "results": [],
    })["accepted"]
    return c


def verify(c, summary, *, separate=False):
    paths = (c.raw_path, c.canonical_path)
    stage = c.raw_path.parents[1]
    return runner._verify_reflection_outputs(
        capture_path=paths[0], reflection_path=paths[1], stage_dir=stage, run_id=c.run_id,
        summary=summary, separate_reflection=separate,
        files={p: runner._manifest_entry(p, stage) for p in paths if p.is_file()},
    )


def test_finalization_order_receipts_and_detachment(collector, monkeypatch):
    c = collector
    write = cm._atomic_write_json
    calls = []
    def observe(path, payload):
        calls.append((path, payload.get("readiness", {}).get("canonical_ready")))
        return write(path, payload)
    monkeypatch.setattr(cm, "_atomic_write_json", observe)
    summary = c.finalize("success")
    assert calls == [(c.raw_path, False), (c.canonical_path, None), (c.raw_path, True)]
    for prefix, path in (("raw", c.raw_path), ("canonical", c.canonical_path)):
        contents = path.read_bytes()
        assert (hashlib.sha256(contents).hexdigest(), len(contents)) == (
            summary[f"{prefix}_sha256"], summary[f"{prefix}_bytes"])
    candidate = c._candidate_payload
    before = contract.canonical_json_sha256(candidate)
    assert candidate == json.loads(c.canonical_path.read_text())
    contract.validate_reflection_signals_payload(candidate)["agents"].clear()
    c.build_capture_payload()["candidate_reflection_payload"]["agents"].clear()
    assert contract.canonical_json_sha256(candidate) == before
    with monkeypatch.context() as patch:
        patch.setattr(runner, "read_json_object", lambda *_: pytest.fail("digest verification decoded JSON"))
        assert verify(c, summary)[0]["status"] == "ready"
    legacy = {k: v for k, v in summary.items() if not k.endswith(("_sha256", "_bytes"))}
    read = runner.reflection_view
    reads = []
    def observe_read(path):
        reads.append(path)
        return read(path)
    monkeypatch.setattr(runner, "reflection_view", observe_read)
    assert verify(c, legacy, separate=True)[0]["status"] == "ready"
    assert reads == [c.raw_path, c.canonical_path]


@pytest.mark.parametrize("which", ["raw", "canonical"])
@pytest.mark.parametrize("damage", ["byte", "missing", "partial_receipt"])
def test_receipt_mismatch_or_missing_file(collector, which, damage):
    c = collector
    summary = c.finalize("success")
    path = getattr(c, which + "_path")
    if damage == "byte":
        with path.open("r+b") as handle:
            handle.write(b" ")  # same size
    elif damage == "missing":
        path.unlink()
    else:
        del summary[which + "_bytes"]
    with pytest.raises(ValueError):
        verify(c, summary)
    status, unpublished = verify(c, summary, separate=True)
    assert status["status"] != "ready"
    assert c.canonical_path.name in [p.split("/")[-1] for p in unpublished]


@pytest.mark.parametrize("stage", ["encode", "fsync", "replace"])
@pytest.mark.parametrize("boundary", ["raw", "canonical", "raw_update", "raw_retry"])
def test_failure_keeps_complete_files_and_restart_revalidates(collector, monkeypatch, boundary, stage):
    c = collector
    checkpoint = c.export_continuation_state()
    previous = c.raw_path.read_bytes()
    write = cm._atomic_write_json
    calls = []
    def fault(*args, **kwargs):
        raise OSError("injected " + stage)
    def inject(path, payload, **kwargs):
        calls.append(path)
        targets = {"raw": {1}, "canonical": {2}, "raw_update": {3}, "raw_retry": {3, 4}}
        with monkeypatch.context() as patch:
            if len(calls) in targets[boundary]:
                target, name = {"encode": (cm.json, "dump"), "fsync": (cm.os, "fsync"),
                                "replace": (cm.os, "replace")}[stage]
                patch.setattr(target, name, fault)
            return write(path, payload, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(cm, "_atomic_write_json", inject)
        summary = c.finalize("success")
    assert not summary["canonical_ready"] and not summary["saved_canonical"]
    assert summary["canonical_sha256"] is None and not c.canonical_path.exists()
    assert not list(c.repo_root.rglob("*.tmp"))
    assert not json.loads(c.raw_path.read_bytes())["readiness"]["canonical_ready"]
    codes = [item["code"] for item in c._collector_errors]
    error = {"raw": "raw_write_failed", "canonical": "canonical_write_failed",
             "raw_update": "raw_postwrite_update_failed", "raw_retry": "raw_final_state_write_failed"}[boundary]
    assert error in codes
    if boundary == "raw":
        assert c.raw_path.read_bytes() == previous
    if summary["saved_raw"]:
        assert atomic_io.sha256_path(c.raw_path) == summary["raw_sha256"]
    else:
        assert summary["raw_sha256"] is None
    # Continue starts from the committed pre-finalization state, not the failed writer.
    restored = cm.ReflectionIngestionCollector(repo_root=c.repo_root / "resume", run_id=c.run_id)
    restored.import_continuation_state(checkpoint)
    assert verify(restored, restored.finalize("success"))[0]["status"] == "ready"


@pytest.mark.parametrize("code", ["duplicate_decision_context_id", "forbidden_reflection_field", "answer_slot_basis_drift"])
def test_invalid_assembly_still_withholds(collector, monkeypatch, code):
    c = collector
    candidate = c._build_candidate_payload_view()
    decisions = candidate["agents"][0]["decisions"]
    decisions.append(deepcopy(decisions[0]))
    if code != "duplicate_decision_context_id":
        decisions[1]["decision_context_basis_sha256"] = "f" * 64
        decisions[1]["decision_context_id"] = "ctx_dp3_tick1_" + "f" * 32
    if code == "forbidden_reflection_field":
        candidate["simulation_context"]["grid_state_table"].append({
            "agent_id": "agent-4", "decision_context_id": decisions[0]["decision_context_id"],
            "decision_point": 3, "tick": 1, "active_step": 1, "cell_state": {"secret": "x"},
        })
    elif code == "answer_slot_basis_drift":
        basis = decisions[1]["tasks"][0]["answer_slot_basis"]
        basis["basis_sha256"] = basis["basis_sha256"][:24] + "a" * 40
    monkeypatch.setattr(c, "_build_candidate_payload_view", lambda: candidate)
    summary = c.finalize("success")
    assert summary["canonical_withheld_reason"] == "invalid_assembled_payload"
    assert code in c._candidate_error and not c.canonical_path.exists()


def test_copy_failure_leaves_previous_target(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "destination"
    source.write_bytes(b"x" * 2**21)
    target.write_bytes(b"previous")
    def fail(reader, writer, length):
        writer.write(reader.read(length))
        raise OSError("copy interrupted")
    monkeypatch.setattr(atomic_io.shutil, "copyfileobj", fail)
    with pytest.raises(OSError):
        atomic_io.atomic_copy_file(source, target)
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob("*.tmp"))
