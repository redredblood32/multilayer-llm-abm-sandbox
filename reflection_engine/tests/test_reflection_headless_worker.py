from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import psutil
import pytest

from reflection_engine.Reflection_engine_main.headless_worker.api import (
    ReflectionHeadlessAPI,
)
from reflection_engine.Reflection_engine_main.headless_worker.models import (
    INPUT_SCHEMA,
    ReflectionAttemptHandle,
    ReflectionWorkerIdentity,
    ReflectionWorkerState,
)
from reflection_engine.Reflection_engine_main.headless_worker.process_manager import (
    LivenessResult,
    current_host_boot_time,
)
from reflection_engine.Reflection_engine_main.headless_worker.run_store import (
    ReflectionAttemptStore,
    ReflectionCancellationRequested,
    ReflectionWorkerStoreError,
    utc_now_iso,
)
from reflection_engine.Reflection_engine_main.reflection_execution_store import (
    ReflectionExecutionBusy,
)
from reflection_engine.Reflection_engine_main.reflection_execution_control import (
    ReflectionCancellationRequested as ControlledCancellation,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    run_reflection_measurement,
)
from reflection_engine.tests.test_reflection_execution_resume import (
    _atomic_batch,
    _create_execution,
    _highlevel,
    _measurement,
    _payload,
)
from reflection_engine.tests.semantic_embedding_test_support import (
    distinct_label_embeddings,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
LANDING = REPO_ROOT / "reflection_engine" / "Reflection_engine_UI" / "reflection_landing.py"


def _attempt_store(tmp_path: Path) -> ReflectionAttemptStore:
    store = ReflectionAttemptStore(tmp_path / "attempt")
    handle = ReflectionAttemptHandle("execution-1", "attempt-1", "worker-1")
    payload = {
        "schema_version": INPUT_SCHEMA,
        **handle.to_dict(),
        "base_dir": str(tmp_path),
    }
    fingerprint = store.create_input(payload)
    now = utc_now_iso()
    store.create_state(
        ReflectionWorkerState(
            execution_id=handle.execution_id,
            attempt_id=handle.attempt_id,
            worker_instance_id=handle.worker_instance_id,
            input_fingerprint=fingerprint,
            revision=0,
            committed_sequence=0,
            status="queued",
            phase="launching",
            created_at=now,
            updated_at=now,
        )
    )
    return store


def test_worker_input_is_immutable_hash_bound_and_credential_free(tmp_path) -> None:
    store = _attempt_store(tmp_path)
    state = store.read_state()
    assert store.read_input(expected_fingerprint=state.input_fingerprint)[
        "execution_id"
    ] == "execution-1"
    with pytest.raises(ReflectionWorkerStoreError, match="immutable"):
        store.create_input({"schema_version": INPUT_SCHEMA})

    secret_store = ReflectionAttemptStore(tmp_path / "secret-attempt")
    with pytest.raises(ReflectionWorkerStoreError, match="Credential"):
        secret_store.create_input(
            {
                "schema_version": INPUT_SCHEMA,
                "execution_id": "execution-2",
                "api_key": "sk-sensitive-value",
            }
        )


def test_progress_reader_ignores_uncommitted_and_truncated_tail(tmp_path) -> None:
    store = _attempt_store(tmp_path)
    store.append_progress(
        {"phase": "preparing", "step": "validate"},
        progress_snapshot={"state": "running", "major_key": "preparing"},
        phase="preparing",
        counts={},
    )
    with store.progress_path.open("ab") as handle:
        handle.write(b'{"schema_version":"reflection_measurement_worker_progress.v1"')
    assert [row["sequence"] for row in store.read_progress()] == [1]


def test_cancellation_wins_before_publication_and_is_closed_after_fence(tmp_path) -> None:
    store = _attempt_store(tmp_path)
    accepted, reason, _ = store.request_cancel()
    assert accepted and reason == "accepted"
    with pytest.raises(ReflectionCancellationRequested):
        store.begin_publication()

    other = ReflectionAttemptStore(tmp_path / "publishing")
    handle = ReflectionAttemptHandle("execution-2", "attempt-2", "worker-2")
    fingerprint = other.create_input(
        {"schema_version": INPUT_SCHEMA, **handle.to_dict(), "base_dir": str(tmp_path)}
    )
    now = utc_now_iso()
    other.create_state(
        ReflectionWorkerState(
            execution_id=handle.execution_id,
            attempt_id=handle.attempt_id,
            worker_instance_id=handle.worker_instance_id,
            input_fingerprint=fingerprint,
            revision=0,
            committed_sequence=0,
            status="running",
            phase="finalizing",
            created_at=now,
            updated_at=now,
        )
    )
    other.begin_publication()
    accepted, reason, _ = other.request_cancel()
    assert not accepted and reason == "publication_started"


def test_consolidation_checkpoint_cancellation_propagates_without_failure_wrapping() -> None:
    commits = 0

    def cancel_after_hierarchy_commit(_record) -> None:
        nonlocal commits
        commits += 1
        raise ControlledCancellation("stop after hierarchy checkpoint")

    with pytest.raises(ControlledCancellation):
        run_reflection_measurement(
            _payload(),
            llm_options={
                "atomic_batch_labeler": _atomic_batch,
                "hierarchical_llm": _highlevel,
                "semantic_embedding_callable": distinct_label_embeddings,
                "hierarchical_checkpoint_callback": cancel_after_hierarchy_commit,
            },
        )
    assert commits == 1


def test_api_refuses_a_second_verified_live_attempt(tmp_path, monkeypatch) -> None:
    payload = _payload()
    runner, store, _run_store, record, configuration = _create_execution(
        tmp_path, payload
    )
    del runner, store
    api = ReflectionHeadlessAPI(base_dir=tmp_path, repo_root=REPO_ROOT)
    process = psutil.Process(os.getpid())
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.headless_worker.api.launch_reflection_worker",
        lambda **_kwargs: SimpleNamespace(pid=os.getpid()),
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.headless_worker.api.reflection_worker_liveness",
        lambda *_args, **_kwargs: LivenessResult("alive", "verified"),
    )
    handle = api.continue_execution(record.run_id)
    assert handle.execution_id == record.run_id
    with pytest.raises(ReflectionExecutionBusy):
        api.start(
            run_id="another-execution",
            uploaded_file_name="capture.json",
            uploaded_file_hash="a" * 64,
            source_uploaded_json=payload,
            execution_json=payload,
            llm_configuration=configuration,
            progress_context={},
            progress_snapshot={},
        )
    # Keep the test's real process identity from ever being treated as owned.
    attempt = api.registry.attempt_store(handle.execution_id, handle.attempt_id)
    assert attempt.read_state().worker_identity == ReflectionWorkerIdentity(
        execution_id=handle.execution_id,
        attempt_id=handle.attempt_id,
        worker_instance_id=handle.worker_instance_id,
        pid=os.getpid(),
        process_create_time=float(process.create_time()),
        host_boot_time=mock.ANY,
    )


def test_corrupt_active_pointer_blocks_parallel_launch(tmp_path) -> None:
    api = ReflectionHeadlessAPI(base_dir=tmp_path, repo_root=REPO_ROOT)
    api.registry.active_path.parent.mkdir(parents=True, exist_ok=True)
    api.registry.active_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ReflectionExecutionBusy, match="refusing a parallel launch"):
        api.read_active()


def test_unknown_liveness_never_finalizes_attempt(tmp_path, monkeypatch) -> None:
    payload = _payload()
    _runner, _store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    api = ReflectionHeadlessAPI(base_dir=tmp_path, repo_root=REPO_ROOT)
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.headless_worker.api.launch_reflection_worker",
        lambda **_kwargs: SimpleNamespace(pid=os.getpid()),
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.headless_worker.api.reflection_worker_liveness",
        lambda *_args, **_kwargs: LivenessResult("unknown", "AccessDenied"),
    )
    handle = api.continue_execution(record.run_id)
    view = api.read_attempt(handle.execution_id, handle.attempt_id)
    assert view.health == "unknown"
    assert not view.state.is_terminal


def test_dead_worker_adopts_valid_published_draft(tmp_path, monkeypatch) -> None:
    payload = _payload()
    measurement = _measurement(payload)
    _runner, execution_store, run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    api = ReflectionHeadlessAPI(base_dir=tmp_path, repo_root=REPO_ROOT)
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.headless_worker.api.launch_reflection_worker",
        lambda **_kwargs: SimpleNamespace(pid=os.getpid()),
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.headless_worker.api.reflection_worker_liveness",
        lambda *_args, **_kwargs: LivenessResult("dead", "process_missing"),
    )
    handle = api.continue_execution(record.run_id)
    run_store.promote_measurement_execution(record.run_id, measurement=measurement)
    view = api.read_attempt(handle.execution_id, handle.attempt_id)
    assert view.state.status == "completed"
    assert execution_store.load(record.run_id).status == "completed"
    assert view.state.result_reference["measurement_sha256"] == measurement[
        "measurement_sha256"
    ]


def test_real_detached_worker_publishes_saved_final_checkpoint(tmp_path) -> None:
    payload = _payload()
    measurement = _measurement(payload)
    _runner, execution_store, run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    execution_store.checkpoint_session(record.run_id).save_final_measurement(
        measurement
    )
    api = ReflectionHeadlessAPI(base_dir=tmp_path, repo_root=REPO_ROOT)
    handle = api.continue_execution(record.run_id)

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        view = api.read_attempt(handle.execution_id, handle.attempt_id)
        if view.state.is_terminal:
            break
        time.sleep(0.05)
    else:
        pytest.fail("detached Reflection worker did not finish")

    assert view.state.status == "completed", view.state.error
    assert execution_store.load(record.run_id).status == "completed"
    assert (
        run_store.load_measurement_draft(record.run_id).measurement[
            "measurement_sha256"
        ]
        == measurement["measurement_sha256"]
    )
    assert api.read_active() is None


def test_existing_draft_repairs_missing_summary_without_model_work(
    tmp_path, monkeypatch
) -> None:
    payload = _payload()
    measurement = _measurement(payload)
    runner, _execution_store, run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.reflection_execution_runner.run_reflection_measurement",
        lambda *_args, **_kwargs: measurement,
    )
    draft = runner.execute(record.run_id)
    summary_path = tmp_path / f"run_{record.run_id}" / f"run_{record.run_id}_summary.json"
    summary_path.unlink()
    repaired = run_store.promote_measurement_execution(
        record.run_id, measurement=measurement
    )
    assert repaired.measurement == draft.measurement
    assert json.loads(summary_path.read_text())["kind"] == "measurement_draft"


def test_landing_is_observer_only_and_has_one_timed_fragment() -> None:
    source = LANDING.read_text(encoding="utf-8")
    assert "execution_runner.execute" not in source
    assert "_execute_saved_reflection" not in source
    assert "headless_api.start(" in source
    assert "headless_api.continue_execution(" in source
    assert "headless_api.request_cancel(" in source
    assert source.count('@st.fragment(run_every="2s")') == 1

