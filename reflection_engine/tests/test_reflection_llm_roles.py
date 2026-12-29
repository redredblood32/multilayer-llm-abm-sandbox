"""Per-role LLM configuration wiring tests for the v2 reflection schema."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import (
    build_fixture,
)
from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import (
    open_reflection_async_sessions,
    reflection_async_execution_enabled,
    reflection_role_concurrency,
)
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    REFLECTION_LLM_SCHEMA_VERSION,
    default_reflection_llm_descriptor,
    llm_options_for_role,
    llm_options_from_reflection_configuration,
    validate_reflection_llm_configuration,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    run_reflection_measurement_async,
)
from reflection_engine.Reflection_engine_main.processing.hierarchical_consolidator import (
    GROUP_FIELDS,
)
from reflection_engine.tests.semantic_embedding_test_support import (
    distinct_label_embeddings,
)


def _role_bundle(**role_overrides: dict[str, Any]) -> dict[str, Any]:
    descriptors = {
        role: default_reflection_llm_descriptor()
        for role in ("signal_decomposition", "consolidation")
    }
    descriptors.update(role_overrides)
    return validate_reflection_llm_configuration(
        {
            "schema": REFLECTION_LLM_SCHEMA_VERSION,
            **descriptors,
            "all_locked": True,
        }
    )


def _ollama_descriptor() -> dict[str, Any]:
    return {
        "provider": "ollama",
        "model": "qwen3.5:9b",
        "timeout": 120,
        "request_kwargs": {
            "temperature": 0.0,
            "max_tokens": 10000,
            "top_p": 1.0,
            "reasoning_effort": "off",
        },
        "concurrent_requests": 1,
        "api_key_status": "available",
    }


def test_llm_options_for_role_scopes_flat_keys_and_keeps_base() -> None:
    consolidation = default_reflection_llm_descriptor()
    consolidation["concurrent_requests"] = 3
    consolidation["request_kwargs"] = {
        **consolidation["request_kwargs"],
        "max_tokens": 5000,
    }
    bundle = _role_bundle(consolidation=consolidation)

    def injected_labeler(_request: dict[str, Any]) -> dict[str, Any]:
        return {}

    options = {
        **llm_options_from_reflection_configuration(bundle),
        "atomic_batch_labeler": injected_labeler,
        "async_retry_delays_seconds": [0, 0, 0],
        "config_dir": "/tmp/fixture",
    }
    # Orchestrator view: full bundle plus primary-role flat keys.
    assert options["llm_configuration"] == bundle
    assert options["max_tokens"] == 10000
    assert options["concurrent_requests"] == 8

    scoped = llm_options_for_role(options, "consolidation")
    assert scoped["max_tokens"] == 5000
    assert scoped["concurrent_requests"] == 3
    assert scoped["timeout"] == consolidation["timeout"]
    assert scoped["request_kwargs"]["max_tokens"] == 5000
    # Leaf views carry the bare descriptor, never the multi-role bundle.
    assert scoped["llm_configuration"] == consolidation
    assert "schema" not in scoped["llm_configuration"]
    # Base options survive the role scoping.
    assert scoped["atomic_batch_labeler"] is injected_labeler
    assert scoped["async_retry_delays_seconds"] == [0, 0, 0]
    assert scoped["config_dir"] == "/tmp/fixture"

    decomposition_view = llm_options_for_role(options, "signal_decomposition")
    assert decomposition_view["max_tokens"] == 10000
    assert decomposition_view["llm_configuration"] == bundle[
        "signal_decomposition"
    ]

    with pytest.raises(ValueError, match="Unknown reflection LLM role"):
        llm_options_for_role(options, "reflection")
    # Options without a bundle pass through untouched.
    bare = {"atomic_batch_labeler": injected_labeler, "timeout": 90}
    assert llm_options_for_role(bare, "consolidation") == bare


def test_mixed_providers_open_one_session_per_openrouter_role(
    tmp_path: Any,
) -> None:
    (tmp_path / "openrouter.json").write_text(
        json.dumps({"apikey": "fixture-only-key"}), encoding="utf-8"
    )
    (tmp_path / "ollama.json").write_text(
        json.dumps({"host": "http://localhost:11434"}), encoding="utf-8"
    )
    bundle = _role_bundle(consolidation=_ollama_descriptor())
    options = {
        **llm_options_from_reflection_configuration(bundle),
        "config_dir": str(tmp_path),
    }

    assert reflection_async_execution_enabled(options) is True
    assert reflection_role_concurrency(options, "signal_decomposition") == 8
    assert reflection_role_concurrency(options, "consolidation") == 1

    async def exercise() -> dict[str, Any]:
        async with open_reflection_async_sessions(options) as sessions:
            return {
                role: (session is not None)
                for role, session in sessions.items()
            }

    assert asyncio.run(exercise()) == {
        "signal_decomposition": True,
        "consolidation": False,
        "semantic_embedding": True,
    }


def test_injected_callables_skip_only_their_stage_session(
    tmp_path: Any,
) -> None:
    (tmp_path / "openrouter.json").write_text(
        json.dumps({"apikey": "fixture-only-key"}), encoding="utf-8"
    )
    bundle = _role_bundle()
    options = {
        **llm_options_from_reflection_configuration(bundle),
        "config_dir": str(tmp_path),
        "atomic_batch_labeler": lambda request: {},
    }

    async def exercise() -> dict[str, Any]:
        async with open_reflection_async_sessions(options) as sessions:
            return {
                role: (session is not None)
                for role, session in sessions.items()
            }

    # Decomposition is overridden; only consolidation needs the network.
    assert asyncio.run(exercise()) == {
        "signal_decomposition": False,
        "consolidation": True,
        "semantic_embedding": True,
    }

    both_overridden = {
        **options,
        "hierarchical_llm": lambda request: {},
        "semantic_embedding_callable": distinct_label_embeddings,
    }

    async def exercise_none() -> dict[str, Any]:
        async with open_reflection_async_sessions(both_overridden) as sessions:
            return {
                role: (session is not None)
                for role, session in sessions.items()
            }

    assert asyncio.run(exercise_none()) == {
        "signal_decomposition": False,
        "consolidation": False,
        "semantic_embedding": False,
    }


def _payload() -> dict[str, Any]:
    payload = build_fixture("smoke")
    for agent, agent_type in zip(
        payload["agents"],
        ("Citizen", "Police", "Employer", "Employer"),
    ):
        agent["agent_type"] = agent_type
    return payload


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


def test_per_role_concurrency_is_honoured_end_to_end() -> None:
    atomic_active = 0
    maximum_atomic = 0
    consolidation_active = 0
    maximum_consolidation = 0

    async def atomic_batch_labeler(request: dict[str, Any]) -> dict[str, Any]:
        nonlocal atomic_active, maximum_atomic
        atomic_active += 1
        maximum_atomic = max(maximum_atomic, atomic_active)
        try:
            await asyncio.sleep(0.003)
            return _atomic_response(request)
        finally:
            atomic_active -= 1

    async def highlevel_consolidator(
        context: dict[str, Any],
    ) -> dict[str, Any]:
        nonlocal consolidation_active, maximum_consolidation
        consolidation_active += 1
        maximum_consolidation = max(maximum_consolidation, consolidation_active)
        try:
            await asyncio.sleep(0.003)
            return _highlevel_response(context)
        finally:
            consolidation_active -= 1

    decomposition = default_reflection_llm_descriptor()
    decomposition["concurrent_requests"] = 2
    consolidation = default_reflection_llm_descriptor()
    consolidation["concurrent_requests"] = 1
    bundle = _role_bundle(
        signal_decomposition=decomposition,
        consolidation=consolidation,
    )

    measurement = asyncio.run(
        run_reflection_measurement_async(
            _payload(),
            llm_configuration=bundle,
            llm_options={
                "atomic_batch_labeler": atomic_batch_labeler,
                "hierarchical_llm": highlevel_consolidator,
                "semantic_embedding_callable": distinct_label_embeddings,
                "async_retry_delays_seconds": [0, 0, 0],
            },
        )
    )

    assert measurement["counts"]["frozen_profile_count"] == 12
    assert atomic_active == 0
    assert consolidation_active == 0
    # Each stage respects only its own ceiling: the decomposition semaphore
    # admits two batches, consolidation stays fully serialized.
    assert maximum_atomic == 2
    assert maximum_consolidation == 1
