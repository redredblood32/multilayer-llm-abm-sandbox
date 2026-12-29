from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import Any

import pytest

from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import (
    build_fixture,
)
from reflection_engine.Reflection_engine_main import reflection_measurement as module
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    REFLECTION_LLM_SCHEMA_VERSION,
    default_reflection_llm_descriptor,
    validate_reflection_llm_configuration,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    run_reflection_measurement,
    run_reflection_measurement_async,
)
from reflection_engine.Reflection_engine_main.reflection_failure import (
    ReflectionFailureError,
)
from reflection_engine.Reflection_engine_main.processing.hierarchical_consolidator import (
    GROUP_FIELDS,
)
from reflection_engine.tests.semantic_embedding_test_support import (
    distinct_label_embeddings,
)


def _payload() -> dict[str, Any]:
    payload = build_fixture("smoke")
    for agent, agent_type in zip(
        payload["agents"],
        ("Citizen", "Police", "Employer", "Employer"),
    ):
        agent["agent_type"] = agent_type
    return payload


def _llm_configuration(concurrency: int) -> dict[str, Any]:
    descriptor = default_reflection_llm_descriptor()
    descriptor["concurrent_requests"] = concurrency
    report_descriptor = default_reflection_llm_descriptor()
    report_descriptor["concurrent_requests"] = 1
    return validate_reflection_llm_configuration(
        {
            "schema": REFLECTION_LLM_SCHEMA_VERSION,
            "signal_decomposition": deepcopy(descriptor),
            "consolidation": deepcopy(descriptor),
            "report": report_descriptor,
            "all_locked": True,
        }
    )


def _atomic_response(request: dict[str, Any]) -> dict[str, Any]:
    results = []
    for item in request["items"]:
        text = item["context"]["segment_text"]
        results.append(
            {
                "item_id": item["item_id"],
                "atoms": [
                    {
                        "text": text,
                        "source_start": 0,
                        "source_end": len(text),
                        "local_label": "contextual evidence",
                        "semantic_label": "mixed",
                        "atomic_note": "One exact source signal.",
                        "confidence": "high",
                    }
                ],
            }
        )
    return {"results": results}


def _highlevel_response(wire: dict[str, Any]) -> dict[str, Any]:
    refs = [row[0] for row in wire["items"]["rows"]]
    return {
        "groups": {
            "fields": GROUP_FIELDS,
            "rows": [[
                "Situational context",
                "Context shaping the realised response.",
                refs,
            ]],
        },
    }


def _without_operational_timing(measurement: dict[str, Any]) -> dict[str, Any]:
    value = deepcopy(measurement)
    value.pop("measurement_sha256", None)
    for event in value["tables"]["processing_event_table"]:
        for field in (
            "queue_wait_ms",
            "request_duration_ms",
            "active_requests",
        ):
            event.pop(field, None)
    return value


def test_sync_entrypoint_honors_openrouter_concurrency_and_stage_barrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_requests = 0
    atomic_active = 0
    maximum_active = 0
    highlevel_started = False
    atomic_scopes: list[set[str]] = []
    atomic_batch_sizes: list[int] = []
    highlevel_calls = 0
    progress_events: list[dict[str, Any]] = []
    session_lifecycle: list[str] = []

    @asynccontextmanager
    async def fake_sessions(options: dict[str, Any]):
        assert (
            options["llm_configuration"]["signal_decomposition"][
                "concurrent_requests"
            ]
            == 15
        )
        assert (
            options["llm_configuration"]["consolidation"]["concurrent_requests"]
            == 15
        )
        session_lifecycle.append("enter")
        try:
            yield {"signal_decomposition": None, "consolidation": None}
        finally:
            session_lifecycle.append("exit")

    monkeypatch.setattr(module, "open_reflection_async_sessions", fake_sessions)

    async def atomic_batch_labeler(request: dict[str, Any]) -> dict[str, Any]:
        nonlocal active_requests, atomic_active, maximum_active
        assert not highlevel_started
        scopes = {
            str(item["context"]["cohort_id"])
            for item in request["items"]
        }
        atomic_scopes.append(scopes)
        atomic_batch_sizes.append(len(request["items"]))
        active_requests += 1
        atomic_active += 1
        maximum_active = max(maximum_active, active_requests)
        try:
            await asyncio.sleep(0.003)
            return _atomic_response(request)
        finally:
            active_requests -= 1
            atomic_active -= 1

    async def highlevel_consolidator(
        context: dict[str, Any],
    ) -> dict[str, Any]:
        nonlocal active_requests, maximum_active, highlevel_started, highlevel_calls
        highlevel_started = True
        assert atomic_active == 0
        active_requests += 1
        maximum_active = max(maximum_active, active_requests)
        try:
            await asyncio.sleep(0.003)
            highlevel_calls += 1
            return _highlevel_response(context)
        finally:
            active_requests -= 1

    measurement = run_reflection_measurement(
        _payload(),
        llm_configuration=_llm_configuration(15),
        llm_options={
            "atomic_batch_labeler": atomic_batch_labeler,
            "hierarchical_llm": highlevel_consolidator,
            "semantic_embedding_callable": distinct_label_embeddings,
            "async_retry_delays_seconds": [0, 0, 0],
        },
        progress_callback=lambda event: progress_events.append(dict(event)),
    )

    assert session_lifecycle == ["enter", "exit"]
    assert 1 < maximum_active <= 15
    assert atomic_scopes and all(len(scope_ids) == 1 for scope_ids in atomic_scopes)
    assert atomic_batch_sizes and max(atomic_batch_sizes) <= 5
    assert highlevel_calls == 6
    assert measurement["counts"]["frozen_profile_count"] == 12
    decompose = [
        event
        for event in progress_events
        if (event.get("phase"), event.get("step")) == ("profiles", "decompose")
    ]
    assert [event["completed"] for event in decompose] == [*range(1, 13), 12]


def test_async_measurement_emits_phase_barrier_progress_events() -> None:
    progress_events: list[dict[str, Any]] = []

    async def atomic_batch_labeler(request: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0)
        return _atomic_response(request)

    async def highlevel_consolidator(
        context: dict[str, Any],
    ) -> dict[str, Any]:
        await asyncio.sleep(0)
        return _highlevel_response(context)

    measurement = run_reflection_measurement(
        _payload(),
        llm_configuration=_llm_configuration(4),
        llm_options={
            "atomic_batch_labeler": atomic_batch_labeler,
            "hierarchical_llm": highlevel_consolidator,
            "semantic_embedding_callable": distinct_label_embeddings,
            "async_retry_delays_seconds": [0, 0, 0],
        },
        progress_callback=lambda event: progress_events.append(dict(event)),
    )
    assert measurement["counts"]["frozen_profile_count"] == 12

    decompose = [
        event
        for event in progress_events
        if (event.get("phase"), event.get("step")) == ("profiles", "decompose")
    ]
    consolidate = [
        event
        for event in progress_events
        if (event.get("phase"), event.get("step")) == ("profiles", "consolidate")
    ]
    assert [event["completed"] for event in decompose] == [*range(1, 13), 12]
    assert decompose[-1]["completed"] == decompose[-1]["total"] == 12
    assert consolidate[0]["completed"] == 0
    assert consolidate[0]["total"] == 3
    # Batch milestones repeat the committed type count within each scope.
    completed = [event["completed"] for event in consolidate]
    assert completed == sorted(completed)
    assert sorted(set(completed)) == [0, 1, 2, 3]
    assert any((event.get("grouping") or {}).get("activity") == "embedding" for event in consolidate)
    assert any((event.get("grouping") or {}).get("activity") == "grouping" for event in consolidate)
    assert progress_events.index(decompose[-1]) < progress_events.index(
        consolidate[0]
    )


def test_limit_one_and_fifteen_produce_the_same_semantic_measurement() -> None:
    async def run(limit: int) -> dict[str, Any]:
        async def atomic_batch_labeler(
            request: dict[str, Any],
        ) -> dict[str, Any]:
            await asyncio.sleep(
                (sum(ord(char) for char in request["items"][0]["item_id"]) % 5)
                * 0.0002
            )
            return _atomic_response(request)

        async def highlevel_consolidator(
            context: dict[str, Any],
        ) -> dict[str, Any]:
            await asyncio.sleep(
                (
                    sum(ord(char) for char in context["agent_type"])
                    % 3
                )
                * 0.0002
            )
            return _highlevel_response(context)

        return await run_reflection_measurement_async(
            _payload(),
            llm_configuration=_llm_configuration(limit),
            llm_options={
                "atomic_batch_labeler": atomic_batch_labeler,
                "hierarchical_llm": highlevel_consolidator,
                "semantic_embedding_callable": distinct_label_embeddings,
                "async_retry_delays_seconds": [0, 0, 0],
            },
        )

    sequential = asyncio.run(run(1))
    concurrent = asyncio.run(run(15))
    assert _without_operational_timing(concurrent) == _without_operational_timing(
        sequential
    )


def test_running_loop_requires_async_measurement_api() -> None:
    async def atomic_batch_labeler(request: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0)
        return _atomic_response(request)

    async def highlevel_consolidator(
        context: dict[str, Any],
    ) -> dict[str, Any]:
        await asyncio.sleep(0)
        return _highlevel_response(context)

    async def scenario() -> dict[str, Any]:
        options = {
            "atomic_batch_labeler": atomic_batch_labeler,
            "hierarchical_llm": highlevel_consolidator,
            "semantic_embedding_callable": distinct_label_embeddings,
            "async_retry_delays_seconds": [0, 0, 0],
        }
        with pytest.raises(RuntimeError, match="run_reflection_measurement_async"):
            run_reflection_measurement(
                _payload(),
                llm_configuration=_llm_configuration(4),
                llm_options=options,
            )
        return await run_reflection_measurement_async(
            _payload(),
            llm_configuration=_llm_configuration(4),
            llm_options=options,
        )

    measurement = asyncio.run(scenario())
    assert measurement["counts"]["frozen_profile_count"] == 12


def test_async_failures_remain_observation_and_agent_type_local() -> None:
    target_item_id = ""

    async def partially_failing_atomic(
        request: dict[str, Any],
    ) -> dict[str, Any]:
        nonlocal target_item_id
        await asyncio.sleep(0)
        if not target_item_id:
            target_item_id = str(request["items"][0]["item_id"])
        response = _atomic_response(request)
        response["results"] = [
            result
            for result in response["results"]
            if result["item_id"] != target_item_id
        ]
        return response

    async def successful_highlevel(context: dict[str, Any]) -> dict[str, Any]:
        return _highlevel_response(context)

    atomic_failure = asyncio.run(
        run_reflection_measurement_async(
            _payload(),
            llm_configuration=_llm_configuration(4),
            llm_options={
                "atomic_batch_labeler": partially_failing_atomic,
                "hierarchical_llm": successful_highlevel,
                "semantic_embedding_callable": distinct_label_embeddings,
                "async_retry_delays_seconds": [0, 0, 0],
            },
        )
    )
    failed_profiles = [
        row
        for row in atomic_failure["tables"]["observation_profile_table"]
        if row["profile_status"] == "semantic_failure"
    ]
    assert len(failed_profiles) == 1

    target_group_id = ""

    async def successful_atomic(request: dict[str, Any]) -> dict[str, Any]:
        return _atomic_response(request)

    async def partially_failing_highlevel(
        context: dict[str, Any],
    ) -> dict[str, Any]:
        nonlocal target_group_id
        group_id = str(context["agent_type"])
        if not target_group_id:
            target_group_id = group_id
        if group_id == target_group_id:
            raise RuntimeError("synthetic type-local consolidation failure")
        return _highlevel_response(context)

    with pytest.raises(ReflectionFailureError) as raised:
        asyncio.run(
            run_reflection_measurement_async(
                _payload(),
                llm_configuration=_llm_configuration(4),
                llm_options={
                    "atomic_batch_labeler": successful_atomic,
                    "hierarchical_llm": partially_failing_highlevel,
                    "semantic_embedding_callable": distinct_label_embeddings,
                    "async_retry_delays_seconds": [0, 0, 0],
                },
            )
        )
    assert raised.value.failure.code == "consolidation_provider_unavailable"
    assert raised.value.failure.recoverable is True
    assert raised.value.failure.actual_provider_calls == 1
    assert raised.value.failure.agent_type_id


def test_async_session_context_closes_when_progress_callback_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lifecycle: list[str] = []

    @asynccontextmanager
    async def fake_sessions(_options: dict[str, Any]):
        lifecycle.append("enter")
        try:
            yield {"signal_decomposition": None, "consolidation": None}
        finally:
            lifecycle.append("exit")

    monkeypatch.setattr(module, "open_reflection_async_sessions", fake_sessions)

    async def atomic_batch_labeler(request: dict[str, Any]) -> dict[str, Any]:
        return _atomic_response(request)

    async def highlevel_consolidator(
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return _highlevel_response(context)

    async def failing_progress(event: dict[str, Any]) -> None:
        if (event.get("phase"), event.get("step")) == (
            "profiles",
            "consolidate",
        ):
            raise RuntimeError("synthetic progress failure")

    with pytest.raises(RuntimeError, match="synthetic progress failure"):
        run_reflection_measurement(
            _payload(),
            llm_configuration=_llm_configuration(4),
            llm_options={
                "atomic_batch_labeler": atomic_batch_labeler,
                "hierarchical_llm": highlevel_consolidator,
                "semantic_embedding_callable": distinct_label_embeddings,
                "async_retry_delays_seconds": [0, 0, 0],
            },
            progress_callback=failing_progress,
        )
    assert lifecycle == ["enter", "exit"]
