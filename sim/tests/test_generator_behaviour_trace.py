import collections
import csv
import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from simulation_engine.runtime import generator_behaviour_trace as trace


IDENTITY = {"run_id": "t016", "decision_point": 1, "tick": 1,
            "step_id": "cycle", "execution_scope": "flat", "generator_id": 7,
            "generator_id_type": "int"}


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def writer_at(path):
    writer = trace.GeneratorBehaviourWriter(path)
    writer.open(None)
    return writer


def activation(writer, text="reply", lane=None):
    with trace.bind(writer, IDENTITY, lane):
        capture = trace.claim_activation(1)
    capture.accepted_phase(stage="decision", task=None, attempt=1,
                           payload={"system_message": "system", "prompt": "prompt"},
                           reply=text, accepted={}, repair=None, rejected_attempts=[],
                           recovery=SimpleNamespace(ledger=None), llm_role="planner")
    capture.finish(builds=[], result={}, tracking_box=None, status="completed")


def test_header_and_pure_checkpoint(tmp_path):
    writer = writer_at(tmp_path / trace.FILE_NAME)
    writer.close()
    assert writer.checkpoint_state() == writer.checkpoint_state()
    assert writer.bytes == len(trace.header_bytes())
    assert writer.path.read_bytes() == trace.header_bytes()


def test_verbatim_unicode_multiline_nul_and_surrogate(tmp_path):
    writer = writer_at(tmp_path / trace.FILE_NAME)
    reply = '- a,b\n"q"\r\nü 😀\ud800\x00after'
    activation(writer, reply)
    writer.close()
    expected = reply.replace('\ud800', '\\ud800')
    assert rows(writer.path)[0]["output_text"] == expected
    frame = pd.read_csv(writer.path, dtype=str, keep_default_na=False, engine="python")
    assert frame.iloc[0]["output_text"] == expected


def test_researcher_reader_supports_full_large_prompts(tmp_path):
    writer = writer_at(tmp_path / trace.FILE_NAME)
    reply = "ü\x00," * 100_000
    activation(writer, reply)
    writer.close()
    previous = csv.field_size_limit(2**31 - 1)
    try:
        assert rows(writer.path)[0]["output_text"] == reply
        frame = pd.read_csv(writer.path, dtype=str, keep_default_na=False, engine="python")
        assert frame.iloc[0]["output_text"] == reply
    finally:
        csv.field_size_limit(previous)


def test_running_hash_without_reading_previous_rows(tmp_path, monkeypatch):
    writer = writer_at(tmp_path / trace.FILE_NAME)
    for _ in range(8):
        activation(writer)
        assert writer.checkpoint_state()["sha256"] == hashlib.sha256(writer.path.read_bytes()).hexdigest()
    def forbidden(*args, **kwargs):
        raise AssertionError("checkpoint must not read CSV")
    monkeypatch.setattr(type(writer.path), "read_bytes", forbidden)
    writer.sync_for_checkpoint()
    assert writer.checkpoint_state() == writer.checkpoint_state()
    writer.close()


class BrokenFile:
    def __init__(self, file, *, truncate_fails=False):
        self.file = file
        self.calls = 0
        self.truncate_fails = truncate_fails

    def __getattr__(self, name):
        return getattr(self.file, name)

    def write(self, data):
        self.calls += 1
        if self.calls == 2:
            self.file.write(data[:3])
            raise OSError("injected append failure")
        return self.file.write(data)

    def truncate(self, size):
        if self.truncate_fails:
            raise OSError("injected truncate failure")
        return self.file.truncate(size)


@pytest.mark.parametrize("truncate_fails", [False, True])
def test_append_failure_rolls_back_or_withholds(tmp_path, truncate_fails):
    writer = writer_at(tmp_path / trace.FILE_NAME)
    activation(writer)
    before = writer.checkpoint_state()
    writer._fh = BrokenFile(writer._fh, truncate_fails=truncate_fails)
    writer._append(iter([b"first", b"second"]), 2)
    assert writer.bytes == before["bytes"]
    assert writer.checkpoint_state()["sha256"] == before["sha256"]
    if truncate_fails:
        assert writer.status == "corrupt"
        assert writer.path.with_name("generator_behaviour.corrupt.csv").exists()
        assert not writer.path.exists()
    else:
        assert writer.status == "incomplete"
        assert writer.dropped_activations == 1
        assert writer.path.stat().st_size == before["bytes"]
    writer.close()


@pytest.mark.parametrize("same_path", [False, True])
def test_resume_restores_exact_prefix(tmp_path, same_path):
    writer = writer_at(tmp_path / "one" / trace.FILE_NAME)
    for _ in range(3):
        activation(writer)
    state = writer.checkpoint_state()
    prefix = writer.path.read_bytes()
    activation(writer, "uncommitted tail")
    writer.close()
    resumed = trace.GeneratorBehaviourWriter(writer.path if same_path else tmp_path / "two" / trace.FILE_NAME)
    resumed.open(state)
    assert resumed.status == "complete"
    assert resumed.path.read_bytes() == prefix
    assert resumed.rows == 6
    resumed.close()


@pytest.mark.parametrize("damage", ["missing", "short", "changed"])
def test_resume_refuses_damaged_prefix(tmp_path, damage):
    writer = writer_at(tmp_path / "one" / trace.FILE_NAME)
    activation(writer)
    state = writer.checkpoint_state()
    writer.close()
    if damage == "missing":
        writer.path.unlink()
    elif damage == "short":
        writer.path.write_bytes(writer.path.read_bytes()[:-10])
    else:
        data = writer.path.read_bytes()
        writer.path.write_bytes(b"X" + data[1:])
    resumed = trace.GeneratorBehaviourWriter(tmp_path / "two" / trace.FILE_NAME)
    resumed.open(state)
    assert resumed.status == "withheld"
    assert not resumed.path.exists()
    resumed.close()


def test_coverage_and_carried_status(tmp_path):
    for name, state, pre_feature, coverage, status in [
        ("old", None, True, "from_resume", "complete"),
        ("empty", {"path": None}, False, "full", "complete"),
        ("broken", {"status": "corrupt"}, False, "full", "corrupt"),
    ]:
        writer = trace.GeneratorBehaviourWriter(tmp_path / name / trace.FILE_NAME)
        writer.open(state, pre_feature=pre_feature)
        assert (writer.coverage, writer.status) == (coverage, status)
        writer.close()


def test_final_projection_and_numbering():
    builds = [{"plan_index": 1, "tool_task_id": "GT1", "status": "failed", "error": "bad"},
              {"plan_index": 2, "tool_task_id": "GT2", "status": "built",
               "tool": {"receiver_id": "ALL", "content": ["warning"]}}]
    results = [{"tool_id": 1, "allowed": allowed, "reason": reason,
                "payload": {"receiver_id": receiver, "content": ["warning"]}}
               for receiver, allowed, reason in [("A", True, "broadcast_all"),
                                                 ("B", True, "broadcast_all"),
                                                 ("C", False, "receiver_inactive")]]
    results.append({"tool_id": None, "generation_error": {"stage": "decision", "error": "bad"}})
    projected = trace.project_final(builds=builds, results=results, tracking=None, tracking_box=None)
    assert projected["tools_made"][0]["tool_id"] == 1
    assert projected["tools_made"][0]["plan_index"] == 2
    assert len(projected["tools_dispatched"]) == 2
    assert projected["metadata"]["rejections"][0]["receiver_id"] == "C"
    assert projected["metadata"]["generation_errors"][0]["stage"] == "decision"
    result = [{"tool_id": 1, "allowed": False, "payload": None, "reason": "broadcast_has_no_receivers"}]
    projected = trace.project_final(builds=builds, results=result, tracking=None, tracking_box=None)
    assert projected["metadata"]["rejections"][0]["receiver_id"] == "ALL"
    results[0]["payload"]["content"] = ["changed"]
    projected = trace.project_final(builds=builds, results=results, tracking=None, tracking_box=None)
    assert projected["metadata"]["tool_id_mismatch"] == [1]


def test_tracker_reads_last_observation_only():
    box = SimpleNamespace(raw_values_horizon=[{"values": [1]}, {"values": "could not be gathered"}],
                          CORRUPT_VALUES="could not be gathered")
    cell = trace.tracking_cell({"trend": {"updated": True, "content": {}}}, box)
    assert cell["trend"]["latest_observation"] is box.raw_values_horizon[-1]
    assert cell["trend"]["observed_this_activation"]
    assert cell["trend"]["values_corrupt"]


def test_binding_claim_deferral_and_safe_missing_file(tmp_path):
    assert trace.claim_activation(1) is None
    writer = writer_at(tmp_path / trace.FILE_NAME)
    lane = SimpleNamespace(deferred_effects=collections.deque())
    activation(writer, lane=lane)
    assert writer.rows == 0
    lane.deferred_effects.popleft()()
    assert writer.rows == 2
    activation(writer, lane=lane)
    for path in writer._tmp_dir.iterdir():
        path.unlink()
    lane.deferred_effects.popleft()()
    with trace.bind(writer, IDENTITY, None):
        capture = trace.claim_activation(2)
        assert trace.claim_activation(3) is None
        capture.discard()
    assert writer.dropped_activations == 2
    writer.close()


def test_phase_and_sync_failures_do_not_escape(tmp_path, monkeypatch):
    writer = writer_at(tmp_path / trace.FILE_NAME)
    with trace.bind(writer, IDENTITY, None):
        capture = trace.claim_activation(1)
    monkeypatch.setattr(capture, "_write", lambda **kwargs: (_ for _ in ()).throw(OSError("phase")))
    capture.finish(builds=[], result={}, tracking_box=None, status="completed")
    assert writer.rows == 0 and writer.status == "incomplete"
    monkeypatch.setattr(trace.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("sync")))
    writer.sync_for_checkpoint()
    writer.close()
    assert writer.status == "incomplete"


def test_short_write_rolls_back_and_diagnostic_has_no_path(tmp_path):
    writer = writer_at(tmp_path / trace.FILE_NAME)
    original = writer._fh
    class ShortFile:
        def __getattr__(self, name):
            return getattr(original, name)
        def write(self, data):
            return original.write(data[:3])
    writer._fh = ShortFile()
    writer._append(iter([b"too long"]), 1)
    assert writer.status == "incomplete" and writer.rows == 0
    assert writer.path.read_bytes() == trace.header_bytes()
    writer.note_problem("open", FileNotFoundError(2, "No such file", str(tmp_path / "secret")))
    assert str(tmp_path) not in json.dumps(writer.diagnostics())
    writer.close()


def test_chained_resume_keeps_prior_coverage_and_incomplete_status(tmp_path):
    first = writer_at(tmp_path / "one" / trace.FILE_NAME)
    first.coverage = "from_resume"
    activation(first)
    first.count_dropped()
    first.close()
    second = trace.GeneratorBehaviourWriter(tmp_path / "two" / trace.FILE_NAME)
    second.open(first.checkpoint_state())
    activation(second)
    second.close()
    third = trace.GeneratorBehaviourWriter(tmp_path / "three" / trace.FILE_NAME)
    third.open(second.checkpoint_state())
    assert third.status == "incomplete" and third.coverage == "from_resume"
    assert third.dropped_activations == 1
    assert third.path.read_bytes() == second.path.read_bytes()
    third.close()


def measure_trace_memory(root, counts=(100, 1000, 5000)):
    """Recorder-only fixed-size workload, independent of retained engine state."""
    import builtins
    import gc
    import time
    import tracemalloc
    samples = []
    for count in counts:
        gc.collect()
        writer = writer_at(root / str(count) / trace.FILE_NAME)
        previous_reads = 0
        native_open = builtins.open
        class AuditFile:
            def __init__(self, file):
                self.file = file
            def __getattr__(self, name):
                return getattr(self.file, name)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.file.close()
            def read(self, *args):
                nonlocal previous_reads
                data = self.file.read(*args)
                previous_reads += len(data)
                return data
        def audited_open(path, *args, **kwargs):
            file = native_open(path, *args, **kwargs)
            return AuditFile(file) if Path(path) == writer.path else file
        from pathlib import Path
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(trace, "open", audited_open, raising=False)
            writer._fh = AuditFile(writer._fh)
            tracemalloc.start()
            for _ in range(count):
                activation(writer, "x" * 4096)
                writer.checkpoint_state()
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            writer.close()
        started = time.perf_counter()
        with writer.path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        hash_seconds = time.perf_counter() - started
        assert digest == writer.checkpoint_state()["sha256"]
        samples.append({"activations": count, "rows": writer.rows,
                        "bytes_appended": writer.bytes - len(trace.header_bytes()),
                        "prior_csv_bytes_read": previous_reads,
                        "current_traced_bytes": current, "peak_traced_bytes": peak,
                        "publication_hash_seconds": hash_seconds})
    return samples


def test_fixed_size_memory_is_bounded_and_no_previous_csv_reads(tmp_path):
    # tracemalloc is process-wide; isolate from pytest plugins/background threads.
    import subprocess
    import sys
    from pathlib import Path
    script = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from test_generator_behaviour_trace import measure_trace_memory
print(json.dumps(measure_trace_memory(Path(sys.argv[2]), (100, 1000))))
"""
    result = subprocess.run([sys.executable, "-c", script, str(Path(__file__).parent), str(tmp_path)],
                            check=True, text=True, capture_output=True)
    samples = json.loads(result.stdout)
    assert all(sample["prior_csv_bytes_read"] == 0 for sample in samples)
    assert samples[1]["bytes_appended"] == samples[0]["bytes_appended"] * 10
    assert samples[1]["peak_traced_bytes"] < samples[0]["peak_traced_bytes"] + 256_000
