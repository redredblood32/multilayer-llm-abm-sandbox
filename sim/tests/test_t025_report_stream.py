"""Report byte, cold-recovery and download checks, using only temporary output."""
import ast
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from simulation_engine.headless import api, output_store, report_artifacts, runner
from simulation_engine.headless.atomic_io import json_fingerprint, sha256_path
from simulation_engine.shared.report_json import normalize_report_json, report_json_bytes
from simulation_engine.shared.report_stream import audit_events, audit_value, file_events, scan_file, value_events
from test_simulation_result_recovery import install_processor, modern_store, runtime
from test_simulation_run_state import _interface_function


@dataclass
class Record:
    field: object


def test_writer_matches_all_three_original_files(tmp_path):
    graph = nx.MultiDiGraph()
    graph.add_edge(1, 2, story="🌊", weight=np.float32(1.25))
    shared = [Path("é"), 2**120, -0.0, np.bool_(False)]
    nested = shared
    for _ in range(25):
        nested = [nested]
    report = {"run_id": "fixture", "status": "success", "deep": nested, "record": Record(graph),
              "wide": {n if n % 2 else str(n): shared for n in range(600)},
              "set": set(range(600)) | {"1"}, "string": "🌊\n\\\"" * 9000, (1, 2): shared}
    normalized = normalize_report_json(report)
    plan_hash = json_fingerprint({"plan": 1})
    stage = tmp_path / "stage"
    canonical = stage / "canonical" / "result.json"
    report_artifacts.persist_report(stage, canonical, report, "fixture", plan_hash)
    expected = report_json_bytes(normalized)
    assert canonical.read_bytes() == (stage / "raw/run_report.json").read_bytes() == expected
    header = {"schema_version": "simulation_computation_complete.v1", "run_id": "fixture",
              "input_fingerprint": plan_hash, "report_fingerprint": json_fingerprint(normalized)}
    assert (stage / "raw/computation_complete.json").read_bytes() == report_json_bytes({**header, "report": normalized})
    evidence = report_artifacts.read_evidence(stage, "fixture", plan_hash)
    assert evidence["strict_bytes"] and evidence["report_fingerprint"] == header["report_fingerprint"]


@pytest.mark.parametrize("value", [{1: 4, "1": 5}, np.array([1]), float("nan"), float("inf"), "\ud800"])
def test_writer_matches_error_type(value):
    with pytest.raises((ValueError, TypeError)) as old:
        report_json_bytes(normalize_report_json({"problem": value}))
    with pytest.raises(type(old.value)):
        audit_events(value_events({"problem": value}))


def test_cycles_rejected(tmp_path):
    row = {}
    row["again"] = row
    with pytest.raises(ValueError, match="Cyclic report value"):
        audit_events(value_events(row))


def test_legacy_unsorted_duplicate_and_dotted_keys(tmp_path):
    path = tmp_path / "envelope"
    path.write_bytes(b'{"report":{"old":true},"report.noise":true,"report":{"z":2,"a":[false],"z":-0.0}}')
    target = BytesIO()
    result, _ = scan_file(path, embedded=True, target=target, expected_checksum=sha256_path(path))
    expected = json.loads(path.read_bytes())["report"]
    assert result.fingerprint == json_fingerprint(expected)
    assert target.getvalue() == report_json_bytes(expected)
    assert list(file_events(path, embedded=True))[0] == ("start_map", None)
    assert ("boolean", True) not in list(file_events(path, embedded=True))
    with pytest.raises(ValueError, match="fingerprint"):
        scan_file(path, embedded=True, expected_checksum="0" * 64)


@pytest.mark.parametrize("which", ["raw", "canonical", "envelope"])
@pytest.mark.parametrize("semantic", [False, True])
def test_one_byte_change_before_first_inventory(tmp_path, monkeypatch, which, semantic):
    store, repo, _, plan = modern_store(tmp_path)
    install_processor(monkeypatch)
    root = output_store.artifact_root(store)
    runtime.processor(step_0_plan=plan, dashboard=None, artifact_repo_root=root).run()
    envelope = output_store.evidence_path(store)
    paths = {"raw": envelope.with_name("run_report.json"), "envelope": envelope,
             "canonical": runner.simulation_engine_run_report_path(root, store.read_state().run_id)}
    path = paths[which]
    data = path.read_bytes()
    altered = data.replace(b'"success"', b'"succesz"', 1) if semantic else data.replace(b"  ", b" \t", 1)
    assert sum(a != b for a, b in zip(data, altered)) == 1
    path.write_bytes(altered)
    with pytest.raises((ValueError, RuntimeError)):
        runner.finalize_retained_output(store, repo)
    assert not runner.simulation_engine_run_report_path(repo, store.read_state().run_id).exists()


def test_return_mismatch_or_orphaned_writer_temp(tmp_path, monkeypatch):
    store, repo, _, plan = modern_store(tmp_path)
    install_processor(monkeypatch)
    root = output_store.artifact_root(store)
    report = runtime.processor(step_0_plan=plan, dashboard=None, artifact_repo_root=root).run()
    envelope = output_store.evidence_path(store)
    orphan = envelope.with_name(".run_report.json.abc_1234.tmp")
    orphan.write_bytes(b"partial")
    other = envelope.with_name(".user-file")
    other.write_bytes(b"keep")
    with pytest.raises(ValueError, match="processor return value") as error:
        runner.finalize_retained_output(store, repo, {**report, "status": "secret-value"})
    assert "$.status" in str(error.value) and "secret-value" not in str(error.value)
    manifest = runner.finalize_retained_output(store, repo, report)
    public = runner.simulation_engine_stage_paths(repo, store.read_state().run_id).raw_dir
    assert orphan.is_file() and not (public / orphan.name).exists()
    assert (public / other.name).read_bytes() == b"keep"
    assert f"raw/{orphan.name}" in manifest["unpublished_files"]


@pytest.mark.parametrize(("name", "recoverable"), [("computation_complete.json", False), ("run_report.json", True),
                                                    ("canonical.json", True)])
def test_process_kill_inside_report_write(tmp_path, name, recoverable):
    # Kill immediately after writing the private tempfile, before flush/replace.
    stage = tmp_path / "stage"
    code = """
from contextlib import contextmanager
from pathlib import Path
import os, signal, sys
from simulation_engine.headless import report_artifacts as artifacts
stage = Path(sys.argv[1])
write = artifacts._atomic_writer
@contextmanager
def stop(path, **kwargs):
    with write(path, **kwargs) as out:
        yield out
        if path.name == sys.argv[2]:
            os.kill(os.getpid(), 137 if os.name == "nt" else signal.SIGKILL)
artifacts._atomic_writer = stop
artifacts.persist_report(stage, stage/'canonical.json', {'run_id':'a','status':'success'}, 'a', 'input')
"""
    child = subprocess.run([sys.executable, "-c", code, str(stage), name])
    assert child.returncode == (137 if sys.platform == "win32" else -signal.SIGKILL)
    assert not list(stage.rglob("*.tmp"))
    if recoverable:
        evidence = report_artifacts.read_evidence(stage, "a", "input")
        assert evidence["audit"].projection["status"] == "success"
    else:
        with pytest.raises(FileNotFoundError):
            report_artifacts.read_evidence(stage, "a", "input")


def test_save_button_and_verified_nonclobbering_download(tmp_path, monkeypatch):
    store, repo, root, _ = modern_store(tmp_path)
    install_processor(monkeypatch)
    runner.run_simulation_attempt(store)
    state = store.read_state()
    args = (root, "project-test", state.attempt_id, "canonical_run_report")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    name, expected = api.load_verified_simulation_artifact(*args)
    first = api.save_verified_artifact_to_downloads(*args)
    second = api.save_verified_artifact_to_downloads(*args)
    assert first.name == name and first != second and first.read_bytes() == second.read_bytes() == expected
    captions = []
    view = api.read_simulation_run_view(root, "project-test", state.attempt_id)
    manifest = view.result["output_manifest"]
    for entry in manifest["files"]:
        entry["size"] = 9 * 1024**2
    ns = {"SimulationRunView": type(view), "Path": Path, "ARTIFACT_REPOSITORY": SimpleNamespace(runtime_root=root),
          "st": SimpleNamespace(button=lambda *a, **kw: True, caption=captions.append),
          "save_verified_artifact_to_downloads": api.save_verified_artifact_to_downloads}
    exec(compile(ast.Module(body=[_interface_function("_render_simulation_downloads")], type_ignores=[]),
                 "download", "exec"), ns)
    ns["_render_simulation_downloads"]("project-test", view)
    assert any("Saved to" in caption for caption in captions)
    published = set(first.parent.iterdir())
    artifact = runner.simulation_engine_run_report_path(output_store.artifact_root(store), state.run_id)
    data = artifact.read_bytes()
    artifact.write_bytes(b"x" + data[1:])
    with pytest.raises(ValueError, match="fingerprint"):
        api.save_verified_artifact_to_downloads(*args)
    assert set(first.parent.iterdir()) == published


def test_invalid_values_follow_input_order():
    report = {"z": [object()], "a": [float("nan")]}
    with pytest.raises(TypeError, match=r"\$\.z\[0\]"):
        audit_value(report)


def test_no_receipt_keeps_legacy_semantic_comparison_until_inventory(tmp_path, monkeypatch):
    store, repo, _, plan = modern_store(tmp_path)
    install_processor(monkeypatch)
    root = output_store.artifact_root(store)
    report = runtime.processor(step_0_plan=plan, dashboard=None, artifact_repo_root=root).run()
    envelope = output_store.evidence_path(store)
    report_artifacts.receipt_path(envelope.parent.parent).unlink()
    raw = envelope.with_name("run_report.json")
    raw.write_bytes(raw.read_bytes().replace(b"  ", b" \t", 1))
    output_store.capture_completion(store)
    assert not output_store.read_computation(store)["strict_bytes"]
    runner.finalize_retained_output(store, repo, report)
    raw.write_bytes(raw.read_bytes().replace(b" \t", b"  ", 1))
    with pytest.raises(ValueError, match="fingerprint"):
        output_store.validate_completion(store)
