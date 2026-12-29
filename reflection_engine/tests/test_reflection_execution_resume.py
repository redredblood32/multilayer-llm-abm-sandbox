from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import (
    build_fixture,
)
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    default_reflection_llm_configuration,
)
from reflection_engine.Reflection_engine_main.reflection_execution_runner import (
    ReflectionProgressEventError,
    ReflectionExecutionRunner,
    _execution_progress_update,
)
from reflection_engine.Reflection_engine_main.reflection_execution_store import (
    ReflectionExecutionError,
    ReflectionExecutionBusy,
    ReflectionExecutionIncompatible,
    ReflectionExecutionStore,
)
from reflection_engine.Reflection_engine_main.reflection_failure import (
    ReflectionFailure,
    ReflectionFailureError,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    run_reflection_measurement,
)
from reflection_engine.Reflection_engine_main.processing.hierarchical_consolidator import (
    GROUP_FIELDS,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import (
    ReflectionRunStore,
)
from reflection_engine.tests.semantic_embedding_test_support import (
    distinct_label_embeddings,
)


def _payload() -> dict:
    return build_fixture("smoke")


def _atomic_batch(request: dict) -> dict:
    return {
        "results": [
            {
                "item_id": item["item_id"],
                "atoms": [
                    {
                        "text": item["context"]["segment_text"],
                        "source_start": 0,
                        "source_end": len(item["context"]["segment_text"]),
                        "local_label": "durable signal",
                        "semantic_label": "mixed",
                        "atomic_note": "Durable test signal.",
                        "confidence": "high",
                    }
                ],
            }
            for item in request["items"]
        ]
    }


def _highlevel(wire: dict) -> dict:
    refs = [row[0] for row in wire["items"]["rows"]]
    return {
        "groups": {
            "fields": GROUP_FIELDS,
            "rows": [[
                "Durable category",
                "A category used for durable execution tests.",
                refs,
            ]],
        },
    }


def _measurement(payload: dict) -> dict:
    return run_reflection_measurement(
        payload,
        llm_options={
            "atomic_batch_labeler": _atomic_batch,
            "hierarchical_llm": _highlevel,
            "semantic_embedding_callable": distinct_label_embeddings,
        },
    )


def _create_execution(tmp_path, payload: dict):
    store = ReflectionExecutionStore(tmp_path)
    run_store = ReflectionRunStore(tmp_path)
    runner = ReflectionExecutionRunner(
        execution_store=store,
        run_store=run_store,
    )
    configuration = default_reflection_llm_configuration()
    source_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
    record = runner.create(
        run_id="resume-test",
        uploaded_file_name="capture.json",
        uploaded_file_hash=hashlib.sha256(source_bytes).hexdigest(),
        source_uploaded_json=payload,
        execution_json=payload,
        llm_configuration=configuration,
        progress_context={"answer_count": 12, "agent_type_count": 1},
        progress_snapshot={
            "major_key": "preparing",
            "active_minor_key": "preparing.validate",
            "state": "running",
        },
    )
    return runner, store, run_store, record, configuration


def test_runner_persists_final_measurement_before_idempotent_publication(
    tmp_path,
    monkeypatch,
) -> None:
    payload = _payload()
    measurement = _measurement(payload)
    runner, store, run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    calls = 0

    def measured(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return measurement

    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.reflection_execution_runner.run_reflection_measurement",
        measured,
    )
    first = runner.execute(record.run_id)
    second = run_store.promote_measurement_execution(
        record.run_id,
        measurement=measurement,
    )

    assert calls == 1
    assert first.measurement == second.measurement == measurement
    assert store.load(record.run_id).status == "completed"
    assert store.checkpoint_session(record.run_id).load_final_measurement() == measurement


def test_continuation_after_final_checkpoint_performs_no_model_work(
    tmp_path,
    monkeypatch,
) -> None:
    payload = _payload()
    measurement = _measurement(payload)
    runner, store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    store.checkpoint_session(record.run_id).save_final_measurement(measurement)

    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.reflection_execution_runner.run_reflection_measurement",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("measurement must be reused")
        ),
    )
    draft = runner.execute(record.run_id)

    assert draft.measurement == measurement
    assert store.load(record.run_id).status == "completed"


def test_base_exception_releases_owner_and_marks_execution_interrupted(
    tmp_path,
    monkeypatch,
) -> None:
    class PageExit(BaseException):
        pass

    payload = _payload()
    runner, store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.reflection_execution_runner.run_reflection_measurement",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(PageExit()),
    )

    with pytest.raises(PageExit):
        runner.execute(record.run_id)

    paused = store.load(record.run_id)
    assert paused.status == "interrupted"
    assert paused.recoverable is True
    assert store.active_run_id() is None


def test_global_lock_refuses_parallel_execution_and_active_deletion(tmp_path) -> None:
    payload = _payload()
    _runner, store, run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )

    with store.lease(record.run_id):
        with pytest.raises(ReflectionExecutionBusy):
            with store.lease(record.run_id):
                pass
        with pytest.raises(ReflectionExecutionBusy):
            store.delete(record.run_id)
        with pytest.raises(ValueError, match="active Reflection analysis"):
            run_store.delete_run(record.run_id)

    assert store.load(record.run_id).status == "interrupted"


def test_policy_change_blocks_resume_and_checkpoint_errors_are_redacted(
    tmp_path,
    monkeypatch,
) -> None:
    payload = _payload()
    _runner, store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    checkpoint = store.checkpoint_session(record.run_id)
    path = checkpoint.save_work(
        "atomic_attempts",
        "one",
        "a" * 64,
        {
            "authorization": "Bearer secret-token",
            "error": "provider rejected api_key=sk-sensitive-value",
        },
    )
    persisted = json.loads(path.read_text(encoding="utf-8"))
    encoded = json.dumps(persisted)
    assert "authorization" not in encoded.casefold()
    assert "sk-sensitive-value" not in encoded

    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.reflection_execution_store.atomic_checkpoint_policy_sha256",
        lambda: "f" * 64,
    )
    with pytest.raises(ReflectionExecutionIncompatible, match="processing rules"):
        store.load_frozen_input(record.run_id)


def test_error_bearing_scope_checkpoint_is_never_accepted_as_complete(
    tmp_path,
) -> None:
    payload = _payload()
    _runner, store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    checkpoint = store.checkpoint_session(record.run_id)
    with pytest.raises(ReflectionExecutionError, match="only after strict"):
        checkpoint.save_scope(
            "scope::failed",
            "a" * 64,
            {
                "consolidated": {
                    "ok": False,
                    "categories": [],
                    "mappings": [],
                    "error": "response_invalid",
                },
                "attempts": [],
                "error": "response_invalid",
            },
        )

    path = checkpoint.save_work(
        "consolidation_scopes",
        "scope::legacy-failed",
        "b" * 64,
        {
            "consolidated": {
                "ok": False,
                "categories": [],
                "mappings": [],
                "error": "response_invalid",
            },
            "attempts": [],
            "error": "response_invalid",
        },
        status="complete",
    )
    assert path.exists()
    assert checkpoint.load_scope("scope::legacy-failed", "b" * 64) is None


def test_runner_uses_structured_recoverability_and_actual_failure_code(
    tmp_path,
    monkeypatch,
) -> None:
    payload = _payload()
    runner, store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    failure = ReflectionFailure(
        code="consolidation_response_invalid",
        phase="consolidation",
        recoverable=True,
        user_message="Theme grouping paused for Citizen.",
        technical_detail="row_shape",
        agent_type_id="AT-CITIZEN",
        bundle_id="BUNDLE-ONE",
        actual_provider_calls=1,
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.reflection_execution_runner.run_reflection_measurement",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ReflectionFailureError(failure)
        ),
    )

    with pytest.raises(ReflectionFailureError):
        runner.execute(record.run_id)

    paused = store.load(record.run_id)
    assert paused.status == "interrupted"
    assert paused.payload["failure_code"] == "consolidation_response_invalid"
    assert paused.payload["failure_recoverable"] is True
    assert "provider_calls=1" in paused.payload["failure_detail"]


def test_publication_failure_is_recoverable_without_remeasuring(
    tmp_path,
    monkeypatch,
) -> None:
    payload = _payload()
    measurement = _measurement(payload)
    runner, store, run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    store.checkpoint_session(record.run_id).save_final_measurement(measurement)
    monkeypatch.setattr(
        run_store,
        "promote_measurement_execution",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk offline")),
    )

    with pytest.raises(ReflectionFailureError) as raised:
        runner.execute(record.run_id)

    assert raised.value.failure.code == "publication_failed"
    paused = store.load(record.run_id)
    assert paused.status == "interrupted"
    assert paused.payload["failure_code"] == "publication_failed"
    assert store.checkpoint_session(record.run_id).load_final_measurement() == measurement


def test_one_failed_agent_type_pauses_publication_and_reuses_successful_scope(
    tmp_path,
) -> None:
    from reflection_engine.tests.test_reflection_v3_measurement import (
        _atomic_batch as scoped_atomic_batch,
        _synthetic_payload,
    )

    payload = _synthetic_payload()
    _runner, store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    checkpoint = store.checkpoint_session(record.run_id)
    first_types: list[str] = []

    def fail_citizen(wire: dict) -> dict:
        agent_type = str(wire["agent_type"])
        first_types.append(agent_type)
        refs = [row[0] for row in wire["items"]["rows"]]
        if agent_type == "Citizen":
            return {"invalid": True}
        return {
            "groups": {
                "fields": GROUP_FIELDS,
                "rows": [[f"{agent_type} category", "", refs]],
            }
        }

    with pytest.raises(ReflectionFailureError) as raised:
        run_reflection_measurement(
            payload,
            llm_options={
                "atomic_batch_labeler": scoped_atomic_batch,
                "hierarchical_llm": fail_citizen,
                "semantic_embedding_callable": distinct_label_embeddings,
                "_execution_checkpoint": checkpoint,
            },
        )

    assert raised.value.failure.code == "consolidation_response_invalid"
    assert first_types[0] == "Police"
    assert "Citizen" in first_types
    assert "Employer" not in first_types
    progress = store.load(record.run_id)
    assert progress.counts["consolidation_completed"] == 0
    assert progress.counts["consolidation_total"] == 0
    assert len(list(checkpoint.scope_dir.glob("*.json"))) == 1
    assert not list((checkpoint.work_dir / "consolidation_stage").glob("*.json"))

    resumed_types: list[str] = []

    def forbidden_atomic(_request: dict) -> dict:
        raise AssertionError("decomposition must be reused")

    def finish(wire: dict) -> dict:
        agent_type = str(wire["agent_type"])
        resumed_types.append(agent_type)
        refs = [row[0] for row in wire["items"]["rows"]]
        return {
            "groups": {
                "fields": GROUP_FIELDS,
                "rows": [[f"{agent_type} category", "", refs]],
            }
        }

    measurement = run_reflection_measurement(
        payload,
        llm_options={
            "atomic_batch_labeler": forbidden_atomic,
            "hierarchical_llm": finish,
            "semantic_embedding_callable": distinct_label_embeddings,
            "_execution_checkpoint": checkpoint,
        },
    )

    assert "Police" not in resumed_types
    assert {"Citizen", "Employer"}.issubset(set(resumed_types))
    assert measurement["counts"]["detected_agent_type_count"] == 3
    assert len(list(checkpoint.scope_dir.glob("*.json"))) == 3
    assert len(list((checkpoint.work_dir / "consolidation_stage").glob("*.json"))) == 1


def test_partial_atomic_batch_reuses_each_committed_item(tmp_path) -> None:
    class PageExit(BaseException):
        pass

    class InterruptingCheckpoint:
        def __init__(self, delegate) -> None:
            self.delegate = delegate
            self.atomic_items = 0
            self.store = delegate.store
            self.run_id = delegate.run_id
            self.consolidation_dir = delegate.consolidation_dir

        def load_work(self, *args, **kwargs):
            return self.delegate.load_work(*args, **kwargs)

        def save_work(self, stage, *args, **kwargs):
            value = self.delegate.save_work(stage, *args, **kwargs)
            if stage == "atomic_items":
                self.atomic_items += 1
                if self.atomic_items == 2:
                    raise PageExit()
            return value

    payload = _payload()
    _runner, store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    checkpoint = store.checkpoint_session(record.run_id)
    interrupted = InterruptingCheckpoint(checkpoint)
    first_request_ids: list[str] = []

    def first_batch(request: dict) -> dict:
        first_request_ids.extend(item["item_id"] for item in request["items"])
        return _atomic_batch(request)

    with pytest.raises(PageExit):
        run_reflection_measurement(
            payload,
            llm_options={
                "atomic_batch_labeler": first_batch,
                "hierarchical_llm": _highlevel,
                "semantic_embedding_callable": distinct_label_embeddings,
                "_execution_checkpoint": interrupted,
            },
        )

    resumed_requests: list[list[str]] = []

    def resumed_batch(request: dict) -> dict:
        resumed_requests.append([item["item_id"] for item in request["items"]])
        return _atomic_batch(request)

    measurement = run_reflection_measurement(
        payload,
        llm_options={
            "atomic_batch_labeler": resumed_batch,
            "hierarchical_llm": _highlevel,
            "semantic_embedding_callable": distinct_label_embeddings,
            "_execution_checkpoint": checkpoint,
        },
    )

    assert measurement["counts"]["frozen_profile_count"] == 12
    assert len(first_request_ids) == 5
    assert len(resumed_requests[0]) == 3
    assert set(first_request_ids[:2]).isdisjoint(resumed_requests[0])
    assert set(resumed_requests[0]) == set(first_request_ids[2:])


def test_atomic_stage_checkpoint_makes_resume_call_decomposition_zero_times(
    tmp_path,
) -> None:
    class PageExit(BaseException):
        pass

    payload = _payload()
    _runner, store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    checkpoint = store.checkpoint_session(record.run_id)
    initial_calls = 0

    def first_batch(request: dict) -> dict:
        nonlocal initial_calls
        initial_calls += 1
        return _atomic_batch(request)

    def stop_after_decomposition(event: dict) -> None:
        if event.get("phase") == "profiles" and event.get("step") == "decompose":
            raise PageExit()

    with pytest.raises(PageExit):
        run_reflection_measurement(
            payload,
            llm_options={
                "atomic_batch_labeler": first_batch,
                "hierarchical_llm": _highlevel,
                "semantic_embedding_callable": distinct_label_embeddings,
                "_execution_checkpoint": checkpoint,
            },
            progress_callback=stop_after_decomposition,
        )
    assert initial_calls > 0

    resumed_calls = 0

    def forbidden_batch(request: dict) -> dict:
        nonlocal resumed_calls
        resumed_calls += 1
        return _atomic_batch(request)

    result = run_reflection_measurement(
        payload,
        llm_options={
            "atomic_batch_labeler": forbidden_batch,
            "hierarchical_llm": _highlevel,
            "semantic_embedding_callable": distinct_label_embeddings,
            "_execution_checkpoint": checkpoint,
        },
    )

    assert result["counts"]["frozen_profile_count"] == 12
    assert resumed_calls == 0


def test_async_measurement_reuses_atomic_and_completed_scope_checkpoints(
    tmp_path,
) -> None:
    payload = _payload()
    _runner, store, _run_store, record, configuration = _create_execution(
        tmp_path, payload
    )
    checkpoint = store.checkpoint_session(record.run_id)
    first_atomic_calls = 0
    first_scope_calls = 0

    def atomic(request: dict) -> dict:
        nonlocal first_atomic_calls
        first_atomic_calls += 1
        return _atomic_batch(request)

    def consolidate(context: dict) -> dict:
        nonlocal first_scope_calls
        first_scope_calls += 1
        return _highlevel(context)

    first = run_reflection_measurement(
        payload,
        llm_configuration=configuration,
        llm_options={
            "atomic_batch_labeler": atomic,
            "hierarchical_llm": consolidate,
            "semantic_embedding_callable": distinct_label_embeddings,
            "_execution_checkpoint": checkpoint,
        },
    )
    assert first_atomic_calls > 0
    assert first_scope_calls > 0

    resumed_atomic_calls = 0
    resumed_scope_calls = 0

    def resumed_atomic(request: dict) -> dict:
        nonlocal resumed_atomic_calls
        resumed_atomic_calls += 1
        return _atomic_batch(request)

    def resumed_scope(context: dict) -> dict:
        nonlocal resumed_scope_calls
        resumed_scope_calls += 1
        return _highlevel(context)

    resumed = run_reflection_measurement(
        payload,
        llm_configuration=configuration,
        llm_options={
            "atomic_batch_labeler": resumed_atomic,
            "hierarchical_llm": resumed_scope,
            "semantic_embedding_callable": distinct_label_embeddings,
            "_execution_checkpoint": checkpoint,
        },
    )

    assert resumed["measurement_sha256"] == first["measurement_sha256"]
    assert resumed_atomic_calls == 0
    assert resumed_scope_calls == 0


def test_saved_card_summaries_do_not_load_measurements_or_cohorts(
    tmp_path,
    monkeypatch,
) -> None:
    payload = _payload()
    measurement = _measurement(payload)
    runner, _store, run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    monkeypatch.setattr(
        "reflection_engine.Reflection_engine_main.reflection_execution_runner.run_reflection_measurement",
        lambda *_args, **_kwargs: measurement,
    )
    runner.execute(record.run_id)
    monkeypatch.setattr(
        run_store,
        "load_measurement_draft",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("card listing must stay shallow")
        ),
    )
    monkeypatch.setattr(
        run_store,
        "load_run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("card listing must stay shallow")
        ),
    )

    drafts, completed = run_store.list_saved_summaries()

    assert completed == []
    assert [item.run_id for item in drafts] == [record.run_id]
    assert drafts[0].agent_type_total == 4


def test_initial_atomic_write_fault_exposes_no_authoritative_execution(
    tmp_path,
    monkeypatch,
) -> None:
    from reflection_engine.Reflection_engine_main import reflection_execution_store as module

    payload = _payload()
    store = ReflectionExecutionStore(tmp_path)
    original = module.durable_json_replace
    writes = 0

    def fail_second_write(path, value):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("injected storage fault")
        return original(path, value)

    monkeypatch.setattr(module, "durable_json_replace", fail_second_write)
    configuration = default_reflection_llm_configuration()
    with pytest.raises(OSError, match="injected storage fault"):
        store.start(
            run_id="fault-test",
            uploaded_file_name="capture.json",
            uploaded_file_hash="a" * 64,
            source_uploaded_json=payload,
            execution_json=payload,
            llm_configuration=configuration,
            progress_context={},
            progress_snapshot={},
        )

    assert not store.run_dir("fault-test").exists()
    assert list(tmp_path.glob(".run_fault-test.creating-*")) == []


def test_orphaned_running_head_reconciles_to_resumable_interruption(
    tmp_path,
) -> None:
    payload = _payload()
    _runner, store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    store.mark_running(record.run_id)

    listed = store.list()

    assert len(listed) == 1
    assert listed[0].run_id == record.run_id
    assert listed[0].status == "interrupted"
    assert listed[0].recoverable is True


def test_progress_store_commits_once_per_new_completed_work_item(tmp_path) -> None:
    payload = _payload()
    _runner, store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )
    initial_sequence = store.load(record.run_id).payload["checkpoint_sequence"]

    for completed in (1, 1, 2, 2, 3):
        snapshot = {
            "major_key": "profiles",
            "active_minor_key": "profiles.decompose",
            "state": "running",
            "completed": completed,
            "total": 3,
        }
        store.update_progress(
            record.run_id,
            phase="decomposition",
            progress_snapshot=snapshot,
            counts={
                "decomposition_completed": completed,
                "decomposition_total": 3,
            },
        )

    saved = store.load(record.run_id)
    assert saved.payload["checkpoint_sequence"] == initial_sequence + 3
    assert saved.counts["decomposition_completed"] == 3


def test_progress_events_are_structured_and_checkpoint_session_is_not_a_sink(
    tmp_path,
) -> None:
    payload = _payload()
    _runner, store, _run_store, record, _configuration = _create_execution(
        tmp_path, payload
    )

    assert _execution_progress_update(
        {
            "phase": "profiles",
            "step": "decompose",
            "completed": 2,
            "total": 5,
        }
    ) == (
        "decomposition",
        {"decomposition_completed": 2, "decomposition_total": 5},
    )
    with pytest.raises(ReflectionProgressEventError, match="Unsupported"):
        _execution_progress_update({"phase": "unknown", "step": "guess"})
    assert not hasattr(store.checkpoint_session(record.run_id), "update_progress")


def test_landing_caches_uploads_and_keeps_saved_cards_shallow() -> None:
    landing = (
        Path(__file__).resolve().parents[1]
        / "Reflection_engine_UI"
        / "reflection_landing.py"
    ).read_text(encoding="utf-8")
    cached_parser = landing.split(
        "def _cached_parse_reflection_upload", 1
    )[0].rsplit("@st.cache_data", 1)[-1]
    execution_card = landing.split("def _execution_card", 1)[1].split(
        "@st.fragment", 1
    )[0]

    assert "show_spinner=False" in cached_parser
    assert "_cached_parse_reflection_upload(" in landing
    assert "source_json_sha256=parsed_preview.source_json_sha256" in landing
    assert "execution_json_sha256=parsed_preview.execution_json_sha256" in landing
    assert "load_frozen_input" not in execution_card
    assert "headless_api.continue_execution(" in execution_card
    assert "_poll_active_execution_summary" not in landing
    assert "execution_runner.execute" not in landing
    assert landing.count('@st.fragment(run_every="2s")') == 1
