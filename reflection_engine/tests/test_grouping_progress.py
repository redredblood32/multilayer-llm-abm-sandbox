"""Grouping progress across durable cut points in a path-backed worker."""
import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from types import SimpleNamespace

from reflection_engine.Reflection_engine_main import dataset_measurement
from reflection_engine.Reflection_engine_main.grouping_checkpoints import read_grouping_checkpoints
from reflection_engine.Reflection_engine_main.headless_worker.api import ReflectionHeadlessAPI
from reflection_engine.Reflection_engine_main.headless_worker.runner import run_reflection_attempt
from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
from reflection_engine.Reflection_engine_main.reflection_execution_control import ReflectionCancellationRequested
from reflection_engine.Reflection_engine_main.reflection_progress import initial_snapshot, live_worker_snapshot, reduce_pipeline_event
from reflection_engine.tests.test_reflection_execution_resume import (
    _atomic_batch, _highlevel, _payload, default_reflection_llm_configuration, distinct_label_embeddings,
)


@pytest.mark.parametrize("with_codebook", [False, True])
def test_three_types_retry_cached_batches_commit_gap_and_publication(tmp_path, monkeypatch, with_codebook):
    source = tmp_path / "source.json"
    payload = _payload()
    payload["agents"][-1]["agent_type"] = payload["agents"][0]["agent_type"]
    source.write_text(json.dumps(payload))
    reference = import_local_file(source, tmp_path / "imports")
    context = {"agent_type_count": 3, "answer_count": 12}
    api = ReflectionHeadlessAPI(base_dir=tmp_path / "results")
    monkeypatch.setattr("reflection_engine.Reflection_engine_main.headless_worker.api.launch_reflection_worker",
                        lambda **kw: SimpleNamespace(pid=-1))
    configuration = default_reflection_llm_configuration()
    if with_codebook:
        path = Path(__file__).resolve().parents[1] / "tests/fixtures/labelling_codebook.json"
        configuration["labelling_codebook"] = json.loads(path.read_bytes())
    handle = api.start(run_id="grouping", uploaded_file_hash=reference.raw_sha256,
                       uploaded_file_name=source.name, source_uploaded_json=reference.to_dict(),
                       execution_json=reference.to_dict(), llm_configuration=configuration,
                       progress_context=context, progress_snapshot=initial_snapshot(context))
    original = dataset_measurement.run_dataset_measurement
    events = []
    interrupts = []
    model_calls = []
    embeddings = []

    def highlevel(wire):
        model_calls.append(wire)
        return {} if len(model_calls) == 1 else _highlevel(wire)

    def embed(labels):
        embeddings.append(labels)
        return distinct_label_embeddings(labels)

    def atomic(request):
        response = _atomic_batch(request)
        if with_codebook:
            for item in response["results"]:
                for atom in item["atoms"]:
                    atom.update(signal_kind="appraisal", codebook_key=None)
        return response

    def controlled(ref, **kwargs):
        notify = kwargs["progress_callback"]

        def report(event):
            grouping = event.get("grouping") or {}
            if event["step"] == "consolidate" and not grouping and event["completed"] == 1 and len(interrupts) == 1:
                # The SQLite commit succeeded; the worker snapshot still says zero.
                record = api.execution_store.load(handle.execution_id)
                assert record.counts["consolidation_completed"] == 0
                saved = read_grouping_checkpoints(record, record.progress_snapshot)
                view = live_worker_snapshot(record.progress_snapshot, record.counts, context, checkpoint_progress=saved)
                assert view["detail"] == "1/3 agent types grouped"
                interrupts.append("after type commit")
                raise ReflectionCancellationRequested()
            notify(event)
            events.append(event)
            if grouping.get("activity") == "grouping" and grouping["completed"] and not interrupts:
                interrupts.append("after first batch")
                raise ReflectionCancellationRequested()

        kwargs.update(progress_callback=report, llm_options={
            **kwargs["llm_options"], "atomic_batch_labeler": atomic, "semantic_embedding_callable": embed,
            "hierarchical_llm": highlevel,
        })
        return original(ref, **kwargs)

    monkeypatch.setattr(dataset_measurement, "run_dataset_measurement", controlled)
    for cycle in range(3):
        if cycle:
            handle = api.continue_execution(handle.execution_id)
        store = api.registry.attempt_store(handle.execution_id, handle.attempt_id)
        run_reflection_attempt(store)
        state = store.read_state()
        assert state.status == ("completed" if cycle == 2 else "cancelled"), state.error
    assert interrupts == ["after first batch", "after type commit"]
    grouped = [e for e in events if e["step"] == "consolidate"]
    assert sorted({e["completed"] for e in grouped}) == [0, 1, 2, 3]
    starts = [(e["completed"], e["grouping"]["agent_type"]) for e in grouped
              if e.get("grouping", {}).get("activity") == "preparing"]
    assert len(set(starts)) == 3
    assert {e["grouping"]["level"] for e in grouped if e.get("grouping", {}).get("activity") == "grouping"} == {1, 2}
    assert len(model_calls) == 7  # two passes per type, one invalid response, cached replay costs zero
    assert len(embeddings) == 6
    assert state.progress_snapshot["state"] == "success"
    assert api.run_store.load_measurement_draft(handle.execution_id).measurement["counts"]["detected_agent_type_count"] == 3


def test_grouping_rejects_stale_pass_activity_and_type_events():
    context = {"agent_type_count": 3}
    def batch(agent, count, level=1, done=0):
        return {"phase": "profiles", "step": "consolidate", "completed": count, "total": 3,
                "grouping": {"agent_type_id": agent, "agent_type": agent, "activity": "grouping",
                             "level": level, "completed": done, "total": 5}}
    snapshot = reduce_pipeline_event(None, context, batch("Citizen", 0, 2, 3))
    for late in [batch("Citizen", 0, 1, 5), batch("Citizen", 0, 2, 2), batch("Citizen", 0, 2, 3)]:
        assert reduce_pipeline_event(snapshot, context, late) == snapshot
    second = reduce_pipeline_event(snapshot, context, batch("Second", 1))
    assert second["detail"] == "1/3 agent types grouped · Second · Pass 1 · 0/5 batches complete"
    assert reduce_pipeline_event(second, context, batch("Citizen", 0, 2, 5)) == second


def test_terminal_bundle_is_excluded_from_completed_batch_count(tmp_path):
    source = tmp_path / "invalid-group.json"
    source.write_text(json.dumps(_payload()))
    reference = import_local_file(source, tmp_path / "imports")
    events = []
    from reflection_engine.Reflection_engine_main.reflection_failure import ReflectionFailureError
    with pytest.raises(ReflectionFailureError):
        dataset_measurement.run_dataset_measurement(
            reference, output_dir=tmp_path / "measurement", progress_callback=events.append,
            llm_options={"atomic_batch_labeler": _atomic_batch, "hierarchical_llm": lambda _: {},
                         "semantic_embedding_callable": distinct_label_embeddings},
        )
    batches = [event["grouping"] for event in events if event.get("grouping", {}).get("activity") == "grouping"]
    assert batches and all(batch["completed"] == 0 for batch in batches)


def test_legacy_reader_counts_only_bound_summaries_and_follows_next_pass(tmp_path):
    from reflection_engine.Reflection_engine_main import grouping_checkpoints as reader

    record = SimpleNamespace(run_dir=tmp_path, payload={"source_run_id": "source", "execution_json_sha256": "source-digest",
                                                         "llm_configuration_sha256": "model-digest"})
    db = tmp_path / "dataset_measurement"
    db.mkdir()
    types = [{"agent_type_id": name, "agent_type": name, "normalized_agent_type": name.lower()}
             for name in ("Citizen", "Other")]
    with sqlite3.connect(db / "measurement.sqlite3") as conn:
        conn.execute("CREATE TABLE metadata(name TEXT PRIMARY KEY,payload TEXT)")
        conn.execute("INSERT INTO metadata VALUES ('agent_types', ?)", (json.dumps(types),))
        conn.execute("INSERT INTO metadata VALUES ('binding', ?)",
                     (json.dumps({"source": "source-digest", "model": "model-digest"}),))
    frozen = tmp_path / "measurement_execution" / "frozen_input.json"
    frozen.parent.mkdir()
    frozen.write_text(json.dumps({"llm_configuration": default_reflection_llm_configuration()}))
    policy = reader._policy(frozen, frozen.stat().st_mtime_ns)
    directory = db / "hierarchy" / "source" / "Citizen" / policy
    directory.mkdir(parents=True)
    batch = directory / "BUNDLE-BROAD-L0001-B000000.json"
    summary = {"kind": "bundle", "status": "validated", "input_sha256": "digest", "policy_sha256": policy,
               "manifest": {"bundle_id": batch.stem, "input_sha256": "digest", "level": 1}}
    batch.write_text(json.dumps(summary))
    (directory / "BUNDLE-BROAD-L0001-B000001-raw-C0001-A01.json").write_text(json.dumps(summary))
    invalid = directory / "BUNDLE-BROAD-L0001-B000001.json"
    invalid.write_text(json.dumps({**summary, "status": "terminal_failure"}))
    saved, active = reader.read_grouping_checkpoints(record, {})
    assert saved == 0 and active["completed"] == 1 and active["total"] is None
    embedding = directory / "_semantic_embedding" / "semantic-level-L0002" / ("a" * 64)
    embedding.mkdir(parents=True)
    (embedding / "batch-000000.json").write_text(json.dumps({
        "status": "validated", "kind": "semantic_embedding_batch", "input_sha256": embedding.name, "batch_index": 0,
    }))
    _, active = reader.read_grouping_checkpoints(record, {})
    assert (active["activity"], active["level"], active["completed"]) == ("embedding", 2, 1)
    with sqlite3.connect(db / "measurement.sqlite3") as conn:
        conn.execute("INSERT INTO metadata VALUES ('consolidated:citizen','true')")
    assert reader.read_grouping_checkpoints(record, {}) == (1, None)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_ordinary_upload_reports_validated_subtasks(asynchronous):
    from reflection_engine.Reflection_engine_main import reflection_measurement as core
    events = []
    kwargs = {"llm_options": {"atomic_batch_labeler": _atomic_batch, "hierarchical_llm": _highlevel,
                              "semantic_embedding_callable": distinct_label_embeddings},
              "progress_callback": events.append}
    if asynchronous:
        asyncio.run(core.run_reflection_measurement_async(_payload(), **kwargs))
    else:
        core.run_reflection_measurement(_payload(), **kwargs)
    scoped = [e for e in events if e.get("grouping")]
    assert {e["grouping"]["activity"] for e in scoped} >= {"preparing", "embedding", "grouping"}
    assert set(e["completed"] for e in scoped) == {0, 1, 2, 3}
    assert any(e["grouping"]["level"] == 2 and e["grouping"]["completed"] for e in scoped)
