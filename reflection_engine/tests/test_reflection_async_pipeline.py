from __future__ import annotations

import asyncio
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import (
    build_fixture,
)
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    REFLECTION_LLM_ROLES,
    REFLECTION_LLM_SCHEMA_VERSION,
    default_reflection_llm_descriptor,
    validate_reflection_llm_configuration,
)
from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import (
    AsyncOpenRouterReflectionSession,
    ReflectionProviderHTTPError,
)
from reflection_engine.Reflection_engine_main.reflection_pipeline import (
    run_reflection_pipeline_async,
)
from reflection_engine.Reflection_engine_main.v2_contract import (
    normalize_v2_payload,
)


def _configuration(concurrency: int = 8) -> dict[str, Any]:
    descriptor = default_reflection_llm_descriptor()
    descriptor["concurrent_requests"] = concurrency
    return validate_reflection_llm_configuration(
        {
            "schema": REFLECTION_LLM_SCHEMA_VERSION,
            **{role: deepcopy(descriptor) for role in REFLECTION_LLM_ROLES},
            "all_locked": True,
        }
    )


def _atom(context: dict[str, Any]) -> dict[str, Any]:
    text = context["segment_text"]
    return {
        "atoms": [
            {
                "text": text,
                "source_start": 0,
                "source_end": len(text),
                "local_label": "wildfire evidence",
                "semantic_label": "mixed",
                "atomic_note": "The segment contributes one bounded test signal.",
                "confidence": "high",
            }
        ]
    }


def _highlevel(context: dict[str, Any]) -> dict[str, Any]:
    return {
        "categories": [
            {
                "highlevel_key": "evacuation_condition",
                "highlevel_label": "Evacuation condition",
                "definition": "A condition shaping evacuation behaviour.",
            }
        ],
        "mappings": [
            {
                "signal_id": signal["signal_id"],
                "highlevel_key": "evacuation_condition",
                "confidence": "high",
                "rationale": "The signal contributes to evacuation behaviour.",
            }
            for signal in context["signals"]
        ],
    }


def test_deep_fixture_runs_with_bounded_population_concurrency_and_stage_barrier() -> None:
    payload = build_fixture("deep")
    context = normalize_v2_payload(payload)
    expected_atomic_calls = sum(
        len(unit.chain_steps)
        for unit in context.answer_units
        if unit.status == "ready"
    )
    active = 0
    maximum_active = 0
    active_by_answer: dict[str, int] = defaultdict(int)
    atomic_calls = 0
    highlevel_calls = 0
    completion_order: list[str] = []
    progress_events: list[dict[str, Any]] = []

    async def atomic_labeler(item: dict[str, Any]) -> dict[str, Any]:
        nonlocal active, maximum_active, atomic_calls
        answer_id = item["answer_unit_id"]
        assert active_by_answer[answer_id] == 0
        active_by_answer[answer_id] += 1
        active += 1
        maximum_active = max(maximum_active, active)
        try:
            # Delay the first submitted answer so completion order differs from
            # deterministic reduction order.
            delay = 0.002 if answer_id == context.answer_units[0].answer_unit_id else 0.0001
            await asyncio.sleep(delay)
            atomic_calls += 1
            return _atom(item)
        finally:
            active -= 1
            active_by_answer[answer_id] -= 1

    async def highlevel_consolidator(item: dict[str, Any]) -> dict[str, Any]:
        nonlocal highlevel_calls
        assert atomic_calls == expected_atomic_calls
        assert active == 0
        await asyncio.sleep(0.0001)
        highlevel_calls += 1
        return _highlevel(item)

    def progress(event: dict[str, Any]) -> None:
        progress_events.append(dict(event))
        if event.get("phase") == "atomic":
            completion_order.append(str(event["answer_unit_id"]))

    tables = asyncio.run(
        run_reflection_pipeline_async(
            payload,
            llm_configuration=_configuration(8),
            llm_options={
                "atomic_labeler": atomic_labeler,
                "highlevel_consolidator": highlevel_consolidator,
                "async_retry_delays_seconds": [0, 0, 0],
                "run_clustering": False,
            },
            progress_callback=progress,
        )
    )

    assert expected_atomic_calls == 540
    assert atomic_calls == expected_atomic_calls
    assert highlevel_calls == 9
    assert atomic_calls + highlevel_calls == 549
    assert 1 < maximum_active <= 8
    assert max(active_by_answer.values(), default=0) == 0
    assert len(tables["response_table"]) == 108
    assert all(
        row["vector_status"] == "vectorized"
        for row in tables["response_table"]
    )
    input_order = [
        unit.answer_unit_id
        for unit in context.answer_units
        if unit.status == "ready"
    ]
    assert completion_order != input_order
    assert {
        event["phase"] for event in progress_events
    } >= {"atomic", "high_level", "clustering", "complete"}
    async_events = [
        row
        for row in tables["event_log_table"]
        if row.get("phase") in {"atomic_labeling", "high_level_consolidation"}
    ]
    assert async_events
    assert all(
        {"queue_wait_ms", "request_duration_ms", "active_requests"} <= set(row)
        for row in async_events
    )
    assert max(row["active_requests"] for row in async_events) <= 8


def _scrub_operational_timing(
    tables: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    value = deepcopy(tables)
    for row in value["event_log_table"]:
        for key in (
            "queue_wait_ms",
            "request_duration_ms",
            "active_requests",
        ):
            row.pop(key, None)
    return value


def test_out_of_order_async_completion_has_same_deterministic_tables_as_limit_one() -> None:
    payload = build_fixture("smoke")

    async def atomic_labeler(context: dict[str, Any]) -> dict[str, Any]:
        delay = (
            sum(ord(char) for char in context["answer_unit_id"]) % 5
        ) * 0.0002
        await asyncio.sleep(delay)
        return _atom(context)

    async def highlevel_consolidator(context: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(
            (sum(ord(char) for char in context["comparison_group_id"]) % 3)
            * 0.0002
        )
        return _highlevel(context)

    async def run(limit: int):
        return await run_reflection_pipeline_async(
            payload,
            llm_configuration=_configuration(limit),
            llm_options={
                "atomic_labeler": atomic_labeler,
                "highlevel_consolidator": highlevel_consolidator,
                "async_retry_delays_seconds": [0, 0, 0],
                "run_clustering": False,
            },
        )

    sequential = asyncio.run(run(1))
    concurrent = asyncio.run(run(8))
    assert _scrub_operational_timing(concurrent) == _scrub_operational_timing(
        sequential
    )


def test_terminal_atomic_failure_is_answer_local_under_async_execution() -> None:
    payload = build_fixture("smoke")
    target = normalize_v2_payload(payload).answer_units[0].answer_unit_id

    async def atomic_labeler(context: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0)
        if context["answer_unit_id"] == target:
            return {"atoms": []}
        return _atom(context)

    async def highlevel_consolidator(context: dict[str, Any]) -> dict[str, Any]:
        return _highlevel(context)

    tables = asyncio.run(
        run_reflection_pipeline_async(
            payload,
            llm_configuration=_configuration(4),
            llm_options={
                "atomic_labeler": atomic_labeler,
                "highlevel_consolidator": highlevel_consolidator,
                "async_retry_delays_seconds": [0, 0, 0],
                "run_clustering": False,
            },
        )
    )
    responses = {
        row["answer_unit_id"]: row for row in tables["response_table"]
    }
    assert responses[target]["answer_status"] == "rejected"
    assert sum(
        row["answer_status"] == "rejected"
        for row in tables["response_table"]
    ) == 1
    assert all(
        row["vector_status"] == "vectorized"
        for answer_id, row in responses.items()
        if answer_id != target
    )
    attempts = [
        row
        for row in tables["event_log_table"]
        if row.get("answer_unit_id") == target
        and row.get("phase") == "atomic_labeling"
    ]
    assert [row["attempt_index"] for row in attempts] == [1, 2, 3]
    assert attempts[-1]["status"] == "failed"


def test_retry_after_is_honoured_without_blocking_sibling_answers() -> None:
    payload = build_fixture("smoke")
    target = normalize_v2_payload(payload).answer_units[0].answer_unit_id
    target_calls = 0

    async def atomic_labeler(context: dict[str, Any]) -> dict[str, Any]:
        nonlocal target_calls
        if context["answer_unit_id"] == target:
            target_calls += 1
            if target_calls == 1:
                raise ReflectionProviderHTTPError(
                    "OpenRouter HTTP 429: rate limited",
                    status_code=429,
                    retry_after_seconds=0.01,
                )
        await asyncio.sleep(0)
        return _atom(context)

    tables = asyncio.run(
        run_reflection_pipeline_async(
            payload,
            llm_configuration=_configuration(4),
            llm_options={
                "atomic_labeler": atomic_labeler,
                "highlevel_consolidator": _highlevel,
                "async_retry_delays_seconds": [0, 0, 0],
                "run_clustering": False,
            },
        )
    )
    attempts = [
        row
        for row in tables["event_log_table"]
        if row.get("answer_unit_id") == target
        and row.get("phase") == "atomic_labeling"
    ]
    # Transport retries no longer consume an atomic semantic-repair attempt.
    assert all(row["status"] == "ok" for row in attempts)
    assert target_calls == len(normalize_v2_payload(payload).answer_units[0].chain_steps) + 1
    assert next(
        row
        for row in tables["response_table"]
        if row["answer_unit_id"] == target
    )["vector_status"] == "vectorized"


def test_timeout_and_malformed_json_retries_keep_request_metrics() -> None:
    payload = build_fixture("smoke")
    target = normalize_v2_payload(payload).answer_units[0].answer_unit_id
    target_calls = 0

    async def atomic_labeler(context: dict[str, Any]) -> dict[str, Any]:
        nonlocal target_calls
        if context["answer_unit_id"] == target:
            target_calls += 1
            if target_calls == 1:
                raise asyncio.TimeoutError("provider timed out")
            if target_calls == 2:
                return {"not_atoms": []}
        await asyncio.sleep(0)
        return _atom(context)

    tables = asyncio.run(
        run_reflection_pipeline_async(
            payload,
            llm_configuration=_configuration(4),
            llm_options={
                "atomic_labeler": atomic_labeler,
                "highlevel_consolidator": _highlevel,
                "async_retry_delays_seconds": [0, 0, 0],
                "run_clustering": False,
            },
        )
    )
    attempts = [
        row
        for row in tables["event_log_table"]
        if row.get("answer_unit_id") == target
        and row.get("phase") == "atomic_labeling"
    ]
    assert [row["status"] for row in attempts[:2]] == ["retry", "ok"]
    assert sum(row["status"] == "retry" for row in attempts) == 1
    assert target_calls == len(normalize_v2_payload(payload).answer_units[0].chain_steps) + 2
    assert all(1 <= row["active_requests"] <= 4 for row in attempts)
    assert all(row["request_duration_ms"] >= 0 for row in attempts)
    assert next(
        row
        for row in tables["response_table"]
        if row["answer_unit_id"] == target
    )["vector_status"] == "vectorized"


def test_failed_consolidation_marks_only_its_comparison_group_unavailable() -> None:
    payload = build_fixture("smoke")
    context = normalize_v2_payload(payload)
    target_group = context.answer_units[0].comparison_group_id

    async def highlevel_consolidator(item: dict[str, Any]) -> dict[str, Any]:
        if item["comparison_group_id"] == target_group:
            raise RuntimeError("group provider unavailable")
        return _highlevel(item)

    tables = asyncio.run(
        run_reflection_pipeline_async(
            payload,
            llm_configuration=_configuration(4),
            llm_options={
                "atomic_labeler": _atom,
                "highlevel_consolidator": highlevel_consolidator,
                "async_retry_delays_seconds": [0, 0, 0],
                "run_clustering": False,
            },
        )
    )
    target_responses = [
        row
        for row in tables["response_table"]
        if row["comparison_group_id"] == target_group
    ]
    sibling_responses = [
        row
        for row in tables["response_table"]
        if row["comparison_group_id"] != target_group
    ]
    assert target_responses
    assert all(
        row["vector_status"] == "no_highlevel_mapping"
        for row in target_responses
    )
    assert sibling_responses
    assert all(
        row["vector_status"] == "vectorized"
        for row in sibling_responses
    )
    failed = [
        row
        for row in tables["event_log_table"]
        if row.get("comparison_group_id") == target_group
        and row.get("phase") == "high_level_consolidation"
    ]
    assert [row["attempt_index"] for row in failed] == [1, 2, 3]
    assert failed[-1]["status"] == "failed"


def test_pooled_openrouter_session_reuses_client_and_closes_on_exit(
    tmp_path: Path,
) -> None:
    (tmp_path / "openrouter.json").write_text(
        json.dumps({"apikey": "fixture-only-key"}),
        encoding="utf-8",
    )
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": f"response-{len(requests)}",
                "model": "deepseek/deepseek-v4-pro",
                "choices": [{"message": {"content": "fixture response"}}],
            },
        )

    session = AsyncOpenRouterReflectionSession(
        _configuration(2)["signal_decomposition"],
        config_dir=tmp_path,
        transport=httpx.MockTransport(handler),
    )

    async def exercise() -> None:
        async with session:
            assert await session.generate("one") == "fixture response"
            assert await session.generate("two") == "fixture response"
            assert session._client is not None

    asyncio.run(exercise())
    assert len(requests) == 2
    assert session.closed is True
    assert session._client is None


def test_pooled_openrouter_session_closes_when_run_raises(tmp_path: Path) -> None:
    (tmp_path / "openrouter.json").write_text(
        json.dumps({"apikey": "fixture-only-key"}),
        encoding="utf-8",
    )
    session = AsyncOpenRouterReflectionSession(
        _configuration(2)["signal_decomposition"],
        config_dir=tmp_path,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(500, text="temporary failure")
        ),
    )

    async def exercise() -> None:
        with pytest.raises(ReflectionProviderHTTPError):
            async with session:
                await session.generate("fails")

    asyncio.run(exercise())
    assert session.closed is True
    assert session._client is None
