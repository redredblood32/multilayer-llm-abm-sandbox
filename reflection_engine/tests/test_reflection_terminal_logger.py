from __future__ import annotations

import asyncio
from io import StringIO
import re

from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import (
    AsyncRequestLimiter,
)
from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import (
    build_fixture,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    DEFAULT_CONTEXT_CONTROLS,
    run_reflection_measurement,
    run_reflection_measurement_async,
)
from reflection_engine.Reflection_engine_main.processing.hierarchical_consolidator import (
    GROUP_FIELDS,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import (
    ReflectionRunStore,
)
from reflection_engine.Reflection_engine_main.terminal_logger import (
    ENV_LEVEL,
    ReflectionTerminalLogger,
)
from reflection_engine.tests.semantic_embedding_test_support import (
    distinct_label_embeddings,
)


def _sequence(line: str) -> int:
    match = re.search(r"\bseq=(\d+)\b", line)
    assert match is not None
    return int(match.group(1))


def test_fixed_tags_share_one_process_sequence_and_format() -> None:
    stream = StringIO()
    logger = ReflectionTerminalLogger("debug", stream=stream)

    logger.sync.info("sync_event", count=0, enabled=False)
    logger.async_channel.debug("async_event", queued=1)

    lines = stream.getvalue().splitlines()
    assert lines[0].startswith("[REFLECT] INFO  seq=")
    assert "event=sync_event count=0 enabled=False" in lines[0]
    assert lines[1].startswith("[REFLECT-ASYNC] DEBUG seq=")
    assert "event=async_event queued=1" in lines[1]
    assert _sequence(lines[1]) == _sequence(lines[0]) + 1


def test_levels_environment_and_api_precedence(monkeypatch) -> None:
    monkeypatch.setenv(ENV_LEVEL, "errors")
    env_stream = StringIO()
    env_logger = ReflectionTerminalLogger(stream=env_stream)
    env_logger.sync.info("hidden")
    env_logger.sync.warn("visible")
    assert "hidden" not in env_stream.getvalue()
    assert "event=visible" in env_stream.getvalue()

    explicit_stream = StringIO()
    explicit = ReflectionTerminalLogger("debug", stream=explicit_stream)
    explicit.sync.debug("api_wins")
    assert "event=api_wins" in explicit_stream.getvalue()

    standard_stream = StringIO()
    standard = ReflectionTerminalLogger("standard", stream=standard_stream)
    standard.sync.debug("hidden_debug")
    standard.sync.info("visible_info")
    assert "hidden_debug" not in standard_stream.getvalue()
    assert "event=visible_info" in standard_stream.getvalue()

    off_stream = StringIO()
    off = ReflectionTerminalLogger("off", stream=off_stream)
    off.sync.error("hidden_too")
    assert off_stream.getvalue() == ""


def test_values_are_redacted_collapsed_truncated_and_flushed() -> None:
    class TrackingStream(StringIO):
        flushed = 0

        def flush(self) -> None:
            self.flushed += 1
            super().flush()

    stream = TrackingStream()
    logger = ReflectionTerminalLogger("debug", stream=stream)
    logger.sync.error(
        "provider_failed",
        detail="line one\nAuthorization: Bearer secret-value api_key=sk-private-token "
        + "x" * 400,
    )

    output = stream.getvalue()
    assert stream.flushed == 1
    assert "\nAuthorization" not in output
    assert "secret-value" not in output
    assert "sk-private-token" not in output
    assert "[REDACTED]" in output
    assert len(output.split("detail=", 1)[1].rstrip("\n")) <= 302


def test_broken_stream_never_changes_caller_result() -> None:
    class BrokenStream:
        def write(self, _value: str) -> None:
            raise OSError("terminal unavailable")

        def flush(self) -> None:
            raise OSError("terminal unavailable")

    logger = ReflectionTerminalLogger("debug", stream=BrokenStream())
    logger.sync.info("ignored", result="success")
    logger.async_channel.error("ignored_too", error="safe")


def test_async_submission_counters_begin_after_permit_and_include_failures() -> None:
    stream = StringIO()
    logger = ReflectionTerminalLogger("debug", stream=stream)
    limiter = AsyncRequestLimiter(2, terminal_logger=logger)

    async def scenario() -> None:
        async def success(value: int) -> int:
            await asyncio.sleep(0.001 if value == 1 else 0)
            return value

        async def failure() -> None:
            await asyncio.sleep(0)
            raise TimeoutError("provider timeout")

        first, second = await asyncio.gather(
            limiter.invoke(lambda: success(1), request_context={"stage": "atomic"}),
            limiter.invoke(lambda: success(2), request_context={"stage": "atomic"}),
        )
        assert {first[0], second[0]} == {1, 2}
        limiter.record_result(success=True)
        limiter.record_result(success=True)
        try:
            await limiter.invoke(failure, request_context={"stage": "atomic"})
        except Exception as exc:
            from reflection_engine.Reflection_engine_main.llm.provider_recovery import ProviderPaused
            assert isinstance(exc, ProviderPaused)

    asyncio.run(scenario())
    snapshot = limiter.snapshot()
    assert snapshot == {
        "requests_enqueued": 5,
        "requests_submitted": 5,
        "requests_returned": 2,
        "requests_succeeded": 2,
        "request_attempts_failed": 3,
        "retries": 2,
        "queued": 0,
        "active": 0,
        "max_active": 2,
    }
    lines = stream.getvalue().splitlines()
    assert lines
    assert all(line.startswith("[REFLECT-ASYNC]") for line in lines)
    assert sum("event=request_enqueued" in line for line in lines) == 5
    assert sum("event=request_started" in line for line in lines) == 5
    assert "submitted=3" in next(
        line for line in lines if "event=request_transport_failed" in line
    )


def test_retry_adds_provider_submission_without_new_logical_work() -> None:
    limiter = AsyncRequestLimiter(
        1,
        terminal_logger=ReflectionTerminalLogger("off", stream=StringIO()),
    )

    async def scenario() -> None:
        attempts = 0
        def flaky():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise TimeoutError("timeout")
            return "ok"
        value, _metrics = await limiter.invoke(flaky)
        limiter.record_result(success=True)
        assert value == "ok" and attempts == 2

    asyncio.run(scenario())
    snapshot = limiter.snapshot()
    assert snapshot["requests_enqueued"] == 2
    assert snapshot["requests_submitted"] == 2
    assert snapshot["retries"] == 1
    assert snapshot["requests_succeeded"] == 1
    assert snapshot["request_attempts_failed"] == 1


def _atomic_batch_response(request: dict) -> dict:
    return {
        "results": [
            {
                "item_id": item["item_id"],
                "atoms": [
                    {
                        "text": item["context"]["segment_text"],
                        "source_start": 0,
                        "source_end": len(item["context"]["segment_text"]),
                        "local_label": "bounded test signal",
                        "semantic_label": "mixed",
                        "atomic_note": "A bounded operational test label.",
                        "confidence": "high",
                    }
                ],
            }
            for item in request["items"]
        ]
    }


def _highlevel_response(wire: dict) -> dict:
    refs = [row[0] for row in wire["items"]["rows"]]
    return {
        "groups": {
            "fields": GROUP_FIELDS,
            "rows": [[
                "Test context",
                "Context used by the terminal logger test.",
                refs,
            ]],
        },
    }


def test_sync_measurement_never_emits_async_tag() -> None:
    stream = StringIO()
    logger = ReflectionTerminalLogger("debug", stream=stream)
    measurement = run_reflection_measurement(
        build_fixture("smoke"),
        llm_options={
            "atomic_batch_labeler": _atomic_batch_response,
            "hierarchical_llm": _highlevel_response,
            "semantic_embedding_callable": distinct_label_embeddings,
        },
        terminal_logger=logger,
    )

    assert measurement["counts"]["frozen_profile_count"] > 0
    lines = stream.getvalue().splitlines()
    assert lines and all(line.startswith("[REFLECT]") for line in lines)
    assert not any("[REFLECT-ASYNC]" in line for line in lines)
    assert any("event=agent_type_separation_verified" in line for line in lines)


def test_async_measurement_uses_async_tag_for_complete_lifecycle() -> None:
    stream = StringIO()
    logger = ReflectionTerminalLogger("debug", stream=stream)

    async def atomic(request: dict) -> dict:
        await asyncio.sleep(0)
        return _atomic_batch_response(request)

    async def highlevel(context: dict) -> dict:
        await asyncio.sleep(0)
        return _highlevel_response(context)

    measurement = asyncio.run(
        run_reflection_measurement_async(
            build_fixture("smoke"),
            llm_options={
                "atomic_batch_labeler": atomic,
                "hierarchical_llm": highlevel,
                "semantic_embedding_callable": distinct_label_embeddings,
                "async_retry_delays_seconds": [0, 0, 0],
            },
            terminal_logger=logger,
        )
    )

    assert measurement["counts"]["frozen_profile_count"] > 0
    lines = stream.getvalue().splitlines()
    assert lines and all(line.startswith("[REFLECT-ASYNC]") for line in lines)
    completed = next(line for line in lines if "event=run_completed" in line)
    assert "submitted=" in completed
    assert "max_active=" in completed


def test_logging_modes_do_not_change_measurement_output() -> None:
    options = {
        "atomic_batch_labeler": _atomic_batch_response,
        "hierarchical_llm": _highlevel_response,
        "semantic_embedding_callable": distinct_label_embeddings,
    }
    with_debug = run_reflection_measurement(
        build_fixture("smoke"),
        llm_options=options,
        terminal_logger=ReflectionTerminalLogger("debug", stream=StringIO()),
    )
    with_logging_off = run_reflection_measurement(
        build_fixture("smoke"),
        llm_options=options,
        terminal_logger=ReflectionTerminalLogger("off", stream=StringIO()),
    )
    assert with_debug == with_logging_off


def test_v3_store_lifecycle_uses_sync_tag_and_zero_llm_controls(tmp_path) -> None:
    payload = build_fixture("smoke")
    measurement = run_reflection_measurement(
        payload,
        llm_options={
            "atomic_batch_labeler": _atomic_batch_response,
            "hierarchical_llm": _highlevel_response,
            "semantic_embedding_callable": distinct_label_embeddings,
        },
        terminal_logger=ReflectionTerminalLogger("off", stream=StringIO()),
    )
    stream = StringIO()
    logger = ReflectionTerminalLogger("debug", stream=stream)
    store = ReflectionRunStore(tmp_path, terminal_logger=logger)
    draft = store.create_measurement_draft(
        run_id=measurement["run_id"],
        uploaded_file_name="smoke.json",
        uploaded_file_hash="fixture-hash",
        uploaded_json=payload,
        source_uploaded_json=payload,
        measurement=measurement,
    )
    first_state = next(iter(draft.agent_type_states.values()))
    first_configuration = {
        "run_id": measurement["run_id"],
        "agent_type": first_state["agent_type"],
        "context_controls": dict(DEFAULT_CONTEXT_CONTROLS),
        "controlled_highlevel_ids": [],
    }
    draft = store.apply_measurement_controls(
        draft.run_id,
        agent_type=first_state["agent_type"],
        configuration=first_configuration,
        expected_revision=draft.revision,
    )
    draft = store.clear_measurement_controls(
        draft.run_id,
        agent_type_id=first_state["agent_type_id"],
        expected_revision=draft.revision,
    )
    draft = store.apply_measurement_controls(
        draft.run_id,
        agent_type=first_state["agent_type"],
        configuration=first_configuration,
        expected_revision=draft.revision,
    )
    for state in list(draft.agent_type_states.values()):
        if state["agent_type_id"] == first_state["agent_type_id"]:
            continue
        draft = store.apply_measurement_controls(
            draft.run_id,
            agent_type=state["agent_type"],
            configuration={
                "run_id": measurement["run_id"],
                "agent_type": state["agent_type"],
                "context_controls": dict(DEFAULT_CONTEXT_CONTROLS),
                "controlled_highlevel_ids": [],
            },
            expected_revision=draft.revision,
        )
    completed = store.finalize_measurement_draft(
        draft.run_id,
        expected_revision=draft.revision,
    )
    restarted = store.restart_measurement_controls(
        completed.run_id,
        expected_revision=completed.revision,
    )
    restarted = store.apply_measurement_controls(
        restarted.run_id,
        agent_type=first_state["agent_type"],
        configuration=first_configuration,
        expected_revision=restarted.revision,
    )
    restarted = store.reset_measurement_controls(
        restarted.run_id,
        expected_revision=restarted.revision,
    )
    for state in list(restarted.agent_type_states.values()):
        restarted = store.apply_measurement_controls(
            restarted.run_id,
            agent_type=state["agent_type"],
            configuration={
                "run_id": measurement["run_id"],
                "agent_type": state["agent_type"],
                "context_controls": dict(DEFAULT_CONTEXT_CONTROLS),
                "controlled_highlevel_ids": [],
            },
            expected_revision=restarted.revision,
        )
    replacement = store.finalize_measurement_draft(
        restarted.run_id,
        expected_revision=restarted.revision,
    )

    assert completed.result["schema"] == "reflection_descriptive_results"
    assert replacement.result["schema"] == "reflection_descriptive_results"
    lines = stream.getvalue().splitlines()
    assert lines and all(line.startswith("[REFLECT]") for line in lines)
    assert any("event=draft_saved" in line for line in lines)
    assert any(
        "event=apply_replacement_completed" in line and "llm_calls=0" in line
        for line in lines
    )
    assert any(
        "event=controls_cleared" in line and "llm_calls=0" in line
        for line in lines
    )
    assert any(
        "event=controls_restart_started" in line and "llm_calls=0" in line
        for line in lines
    )
    assert any(
        "event=controls_reset" in line and "llm_calls=0" in line
        for line in lines
    )
    assert any(
        "event=controls_replacement_published" in line and "llm_calls=0" in line
        for line in lines
    )
    assert any("event=deterministic_replay" in line for line in lines)
    assert any(
        "event=finalization_completed" in line and "llm_calls=0" in line
        for line in lines
    )
