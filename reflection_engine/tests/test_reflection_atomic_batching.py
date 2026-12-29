from __future__ import annotations

import asyncio
from collections import defaultdict
from copy import deepcopy
from typing import Any

import pytest

from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import (
    build_fixture,
)
from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import (
    AsyncRequestLimiter,
)
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    REFLECTION_LLM_ROLES,
    REFLECTION_LLM_SCHEMA_VERSION,
    default_reflection_llm_descriptor,
    validate_reflection_llm_configuration,
)
from reflection_engine.Reflection_engine_main.llm_agents.agent_atomic_labeler import (
    AtomicSignalLabeler,
    _atomic_batch_prompt,
    _atomic_prompt,
    validate_atomic_response,
)
from reflection_engine.Reflection_engine_main.processing import (
    answer_signal_processing as asp,
)
from reflection_engine.Reflection_engine_main.reflection_pipeline import (
    run_reflection_pipeline,
    run_reflection_pipeline_async,
)
from reflection_engine.Reflection_engine_main.v2_contract import normalize_v2_payload


def _configuration(concurrency: int = 4) -> dict[str, Any]:
    descriptor = default_reflection_llm_descriptor()
    descriptor["concurrent_requests"] = concurrency
    return validate_reflection_llm_configuration(
        {
            "schema": REFLECTION_LLM_SCHEMA_VERSION,
            **{role: deepcopy(descriptor) for role in REFLECTION_LLM_ROLES},
            "all_locked": True,
        }
    )


def _result_for_item(item: dict[str, Any]) -> dict[str, Any]:
    text = item["context"]["segment_text"]
    return {
        "item_id": item["item_id"],
        "atoms": [
            {
                "text": text,
                "source_start": 0,
                "source_end": len(text),
                "local_label": "bounded batch signal",
                "semantic_label": "mixed",
                "atomic_note": "The item contributes one independent signal.",
                "confidence": "high",
            }
        ],
    }


def _batch_response(request: dict[str, Any]) -> dict[str, Any]:
    return {
        "results": [
            _result_for_item(item)
            for item in request["items"]
        ]
    }


def _anchor_atom(
    crop_text: str,
    *,
    occurrence: Any = 1,
    local_label: str = "located signal",
    semantic_label: str = "mixed",
    atomic_note: str = "The exact anchor locates one contextual signal.",
    confidence: str = "high",
) -> dict[str, Any]:
    return {
        "crop_text": crop_text,
        "occurrence": occurrence,
        "local_label": local_label,
        "semantic_label": semantic_label,
        "atomic_note": atomic_note,
        "confidence": confidence,
    }


def _anchor_result_for_item(item: dict[str, Any]) -> dict[str, Any]:
    text = item["context"]["segment_text"]
    return {
        "item_id": item["item_id"],
        "atoms": [_anchor_atom(text)],
    }


def _highlevel(context: dict[str, Any]) -> dict[str, Any]:
    return {
        "categories": [
            {
                "highlevel_key": "batch_condition",
                "highlevel_label": "Batch condition",
                "definition": "A condition represented in an atomic batch.",
            }
        ],
        "mappings": [
            {
                "signal_id": signal["signal_id"],
                "highlevel_key": "batch_condition",
                "confidence": "high",
                "rationale": "The signal belongs to the shared test category.",
            }
            for signal in context["signals"]
        ],
    }


def _scrub_timing(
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


def test_anchor_atoms_resolve_literal_unicode_multiline_and_occurrences() -> None:
    text = "C++ is available.\n[road] is closed. 猫 watches 猫."
    atoms = validate_atomic_response(
        {
            "atoms": [
                _anchor_atom(
                    "C++",
                    local_label="language availability",
                    semantic_label="positive",
                ),
                _anchor_atom(
                    "[road]",
                    local_label="road reference",
                    semantic_label="negative",
                ),
                _anchor_atom(
                    "猫",
                    occurrence=2,
                    local_label="second cat reference",
                ),
            ]
        },
        text,
    )

    assert [atom["text"] for atom in atoms] == ["C++", "[road]", "猫"]
    assert [
        (atom["source_start"], atom["source_end"])
        for atom in atoms
    ] == [
        (text.index("C++"), text.index("C++") + len("C++")),
        (text.index("[road]"), text.index("[road]") + len("[road]")),
        (text.rindex("猫"), text.rindex("猫") + len("猫")),
    ]
    assert all(
        {"crop_text", "occurrence"}.isdisjoint(atom)
        for atom in atoms
    )


@pytest.mark.parametrize(
    ("atom", "error"),
    [
        (_anchor_atom("missing"), "not found exactly"),
        (_anchor_atom("cat", occurrence=0), "at least 1"),
        (_anchor_atom("cat", occurrence=-1), "at least 1"),
        (_anchor_atom("cat", occurrence=True), "must be an integer"),
        (_anchor_atom("cat", occurrence=2), "exceeds the 1 exact"),
        (_anchor_atom(" cat"), "surrounding whitespace"),
        (_anchor_atom("cat", atomic_note=""), "atomic_note is required"),
        (
            {
                **_anchor_atom("cat"),
                "text": "cat",
                "source_start": 0,
                "source_end": 3,
            },
            "mixes anchor and legacy",
        ),
    ],
)
def test_invalid_anchor_atoms_are_rejected(
    atom: dict[str, Any],
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        validate_atomic_response({"atoms": [atom]}, "cat")


def test_anchor_response_rejects_mixed_shapes_duplicate_spans_and_overlaps() -> None:
    legacy = {
        "text": "cat",
        "source_start": 0,
        "source_end": 3,
        "local_label": "legacy cat",
        "semantic_label": "mixed",
        "atomic_note": "The legacy atom remains supported.",
        "confidence": "high",
    }
    with pytest.raises(ValueError, match="cannot mix"):
        validate_atomic_response(
            {"atoms": [_anchor_atom("children"), legacy]},
            "cat and children",
        )
    with pytest.raises(ValueError, match="duplicate source spans"):
        validate_atomic_response(
            {"atoms": [_anchor_atom("cat"), _anchor_atom("cat")]},
            "cat",
        )
    with pytest.raises(ValueError, match="cannot overlap"):
        validate_atomic_response(
            {
                "atoms": [
                    _anchor_atom("main road"),
                    _anchor_atom("road"),
                ]
            },
            "main road",
        )


def test_legacy_offset_atoms_keep_the_existing_validated_output() -> None:
    atom = {
        "text": "road",
        "source_start": 0,
        "source_end": 4,
        "local_label": "road state",
        "semantic_label": "negative",
        "atomic_note": "The road state restricts access.",
        "confidence": "high",
    }
    assert validate_atomic_response({"atoms": [atom]}, "road") == [atom]


def test_single_and_async_labeling_reconstruct_anchor_atoms() -> None:
    context = normalize_v2_payload(build_fixture("smoke"))
    unit = context.answer_units[0]
    step = unit.chain_steps[0]
    crop_text = step.rendered_segment_text.split()[0]

    def labeler(_context: dict[str, Any]) -> dict[str, Any]:
        return {"atoms": [_anchor_atom(crop_text)]}

    atomic_labeler = AtomicSignalLabeler(
        llm_options={
            "atomic_labeler": labeler,
            "async_retry_delays_seconds": [0, 0, 0],
        }
    )
    sync_atoms, _sync_attempts = atomic_labeler.label_segment(unit, step)
    async_atoms, _async_attempts = asyncio.run(
        atomic_labeler.label_segment_async(
            unit,
            step,
            limiter=AsyncRequestLimiter(1),
        )
    )

    assert sync_atoms == async_atoms
    assert sync_atoms[0]["text"] == crop_text
    assert sync_atoms[0]["source_start"] == step.rendered_segment_text.index(
        crop_text
    )


def test_single_item_retry_includes_anchor_validation_feedback() -> None:
    context = normalize_v2_payload(build_fixture("smoke"))
    unit = context.answer_units[0]
    step = unit.chain_steps[0]
    crop_text = step.rendered_segment_text.split()[0]
    requests: list[dict[str, Any]] = []

    def labeler(request_context: dict[str, Any]) -> dict[str, Any]:
        requests.append(dict(request_context))
        return {
            "atoms": [
                _anchor_atom(
                    "not present" if len(requests) == 1 else crop_text
                )
            ]
        }

    atoms, attempts = AtomicSignalLabeler(labeler=labeler).label_segment(
        unit,
        step,
    )

    assert atoms[0]["text"] == crop_text
    assert [attempt["ok"] for attempt in attempts] == [False, True]
    assert "validation_feedback" not in requests[0]
    assert "crop_text was not found exactly" in requests[1][
        "validation_feedback"
    ]


def test_prompts_include_anchor_contract_labeling_guide_and_two_examples() -> None:
    single = _atomic_prompt({"segment_text": "A source segment."})
    batch = _atomic_batch_prompt(
        {
            "items": [
                {
                    "item_id": "item-1",
                    "context": {"segment_text": "A source segment."},
                }
            ]
        }
    )

    for prompt in (single, batch):
        assert '"crop_text": "main road is blocked"' in prompt
        assert '"crop_text": "cat"' in prompt
        assert "occurrence is the one-based occurrence" in prompt
        assert "Do not calculate or return character offsets" in prompt
        assert "positive = presence, support" in prompt
        assert "confidence is high when meaning and direction are explicit" in prompt
        assert '"source_start"' not in prompt
        assert '"source_end"' not in prompt


def test_batch_planner_prefers_agents_then_fills_cross_agent_capacity() -> None:
    context = normalize_v2_payload(build_fixture("smoke"))
    units_by_agent: dict[str, list[Any]] = defaultdict(list)
    for unit in context.answer_units:
        units_by_agent[str(unit.agent_id)].append(unit)

    desired_counts = [7, 4, 2]
    expected_ids: list[str] = []
    expected_agents: list[str] = []
    for agent_index, (agent_id, units) in enumerate(units_by_agent.items()):
        remaining = (
            desired_counts[agent_index]
            if agent_index < len(desired_counts)
            else 0
        )
        for unit in units:
            keep = min(remaining, len(unit.chain_steps))
            unit.chain_steps = unit.chain_steps[:keep]
            expected_ids.extend(step.chain_step_id for step in unit.chain_steps)
            expected_agents.extend(agent_id for _step in unit.chain_steps)
            remaining -= keep

    batches = asp._atomic_work_batches(context)
    actual_ids = [
        step.chain_step_id
        for batch in batches
        for _unit, step in batch.items
    ]
    actual_agents = [
        str(unit.agent_id)
        for batch in batches
        for unit, _step in batch.items
    ]

    assert [len(batch.items) for batch in batches] == [5, 5, 3]
    assert actual_ids == expected_ids
    assert actual_agents == expected_agents
    assert actual_agents[5:10] == [
        expected_agents[5],
        expected_agents[6],
        expected_agents[7],
        expected_agents[8],
        expected_agents[9],
    ]
    assert len(set(actual_agents[5:10])) == 2


def test_deep_fixture_uses_108_five_item_provider_requests() -> None:
    request_sizes: list[int] = []

    def batch_labeler(request: dict[str, Any]) -> dict[str, Any]:
        request_sizes.append(len(request["items"]))
        return _batch_response(request)

    tables = run_reflection_pipeline(
        build_fixture("deep"),
        llm_options={
            "atomic_batch_labeler": batch_labeler,
            "highlevel_consolidator": _highlevel,
            "run_clustering": False,
        },
    )

    assert request_sizes == [5] * 108
    atomic_events = [
        row
        for row in tables["event_log_table"]
        if row.get("phase") == "atomic_labeling"
    ]
    assert len(atomic_events) == 540
    assert len({row["atomic_batch_id"] for row in atomic_events}) == 108
    assert {row["atomic_batch_size"] for row in atomic_events} == {5}
    assert all(
        row["vector_status"] == "vectorized"
        for row in tables["response_table"]
    )


def test_partial_batch_retries_only_invalid_item_and_keeps_valid_results() -> None:
    context = normalize_v2_payload(build_fixture("smoke"))
    items = list(asp._atomic_work_batches(context)[0].items)
    target_id = items[2][1].chain_step_id
    request_item_ids: list[list[str]] = []

    def batch_labeler(request: dict[str, Any]) -> dict[str, Any]:
        request_item_ids.append(
            [item["item_id"] for item in request["items"]]
        )
        results = [_result_for_item(item) for item in request["items"]]
        if len(request_item_ids) == 1:
            next(
                result
                for result in results
                if result["item_id"] == target_id
            )["atoms"] = []
            results.append(
                {
                    "item_id": "unknown-chain-step",
                    "atoms": [],
                }
            )
        return {"results": results}

    outcome = AtomicSignalLabeler(
        llm_options={"atomic_batch_labeler": batch_labeler}
    ).label_batch(items, batch_id="atomic-batch-test")

    assert [len(ids) for ids in request_item_ids] == [5, 1]
    assert request_item_ids[1] == [target_id]
    assert not outcome.errors_by_item
    assert len(outcome.attempts_by_item[target_id]) == 2
    assert all(
        len(attempts) == (2 if item_id == target_id else 1)
        for item_id, attempts in outcome.attempts_by_item.items()
    )
    assert any(
        "unknown item_id" in anomaly
        for anomaly in outcome.attempts_by_item[target_id][0][
            "protocol_anomalies"
        ]
    )


def test_partial_batch_retry_includes_anchor_validation_feedback() -> None:
    context = normalize_v2_payload(build_fixture("smoke"))
    items = list(asp._atomic_work_batches(context)[0].items)
    target_id = items[1][1].chain_step_id
    requests: list[dict[str, Any]] = []

    def batch_labeler(request: dict[str, Any]) -> dict[str, Any]:
        requests.append(deepcopy(request))
        results = [
            _anchor_result_for_item(item)
            for item in request["items"]
        ]
        if len(requests) == 1:
            target = next(
                result
                for result in results
                if result["item_id"] == target_id
            )
            target["atoms"] = [_anchor_atom("not present in the source")]
        return {"results": results}

    outcome = AtomicSignalLabeler(
        llm_options={"atomic_batch_labeler": batch_labeler}
    ).label_batch(items, batch_id="atomic-anchor-feedback")

    assert not outcome.errors_by_item
    assert [
        [item["item_id"] for item in request["items"]]
        for request in requests
    ] == [
        [step.chain_step_id for _unit, step in items],
        [target_id],
    ]
    feedback = requests[1]["items"][0]["context"]["validation_feedback"]
    assert "crop_text was not found exactly" in feedback


def test_malformed_outer_response_retries_every_unresolved_item() -> None:
    context = normalize_v2_payload(build_fixture("smoke"))
    items = list(asp._atomic_work_batches(context)[0].items)
    request_sizes: list[int] = []

    def batch_labeler(request: dict[str, Any]) -> Any:
        request_sizes.append(len(request["items"]))
        if len(request_sizes) == 1:
            return "not-json"
        return _batch_response(request)

    outcome = AtomicSignalLabeler(
        llm_options={"atomic_batch_labeler": batch_labeler}
    ).label_batch(items, batch_id="atomic-batch-test")

    assert request_sizes == [5, 5]
    assert not outcome.errors_by_item
    assert all(
        len(attempts) == 2
        for attempts in outcome.attempts_by_item.values()
    )


def test_anchor_pipeline_keeps_public_rows_and_exact_cat_children_offsets() -> None:
    payload = build_fixture("smoke")
    source_text = "I am thinking about my cat and my children."
    payload["agents"][0]["decisions"][0]["memory_view"][0][
        "reflection_text"
    ] = source_text

    def batch_labeler(request: dict[str, Any]) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for item in request["items"]:
            text = item["context"]["segment_text"]
            atoms = (
                [
                    _anchor_atom(
                        "cat",
                        local_label="pet consideration",
                        atomic_note=(
                            "The cat is one distinct subject being considered."
                        ),
                        confidence="medium",
                    ),
                    _anchor_atom(
                        "children",
                        local_label="children consideration",
                        atomic_note=(
                            "The children are a separate subject being considered."
                        ),
                        confidence="medium",
                    ),
                ]
                if text == source_text
                else [_anchor_atom(text)]
            )
            results.append({"item_id": item["item_id"], "atoms": atoms})
        return {"results": results}

    tables = run_reflection_pipeline(
        payload,
        llm_options={
            "atomic_batch_labeler": batch_labeler,
            "highlevel_consolidator": _highlevel,
            "run_clustering": False,
        },
    )

    located = [
        row
        for row in tables["low_level_signal_table"]
        if row["atom_text"] in {"cat", "children"}
    ]
    assert located
    assert {row["atom_text"] for row in located} == {"cat", "children"}
    assert {
        (row["atom_text"], row["source_start"], row["source_end"])
        for row in located
    } == {
        ("cat", source_text.index("cat"), source_text.index("cat") + 3),
        (
            "children",
            source_text.index("children"),
            source_text.index("children") + len("children"),
        ),
    }
    assert all(
        {"crop_text", "occurrence"}.isdisjoint(row)
        for row in located
    )


def test_terminal_item_failure_rejects_only_its_answer() -> None:
    payload = build_fixture("smoke")
    context = normalize_v2_payload(payload)
    target_unit = context.answer_units[0]
    target_step_id = target_unit.chain_steps[0].chain_step_id

    def batch_labeler(request: dict[str, Any]) -> dict[str, Any]:
        results = [_result_for_item(item) for item in request["items"]]
        for result in results:
            if result["item_id"] == target_step_id:
                result["atoms"] = []
        return {"results": results}

    tables = run_reflection_pipeline(
        payload,
        llm_options={
            "atomic_batch_labeler": batch_labeler,
            "highlevel_consolidator": _highlevel,
            "run_clustering": False,
        },
    )
    responses = {
        row["answer_unit_id"]: row for row in tables["response_table"]
    }
    attempts = [
        row
        for row in tables["event_log_table"]
        if row.get("chain_step_id") == target_step_id
    ]

    assert responses[target_unit.answer_unit_id]["answer_status"] == "rejected"
    assert sum(
        row["answer_status"] == "rejected"
        for row in tables["response_table"]
    ) == 1
    assert [row["attempt_index"] for row in attempts] == [1, 2, 3]
    assert attempts[-1]["status"] == "failed"
    assert all(
        row["vector_status"] == "vectorized"
        for answer_id, row in responses.items()
        if answer_id != target_unit.answer_unit_id
    )


def test_async_batch_concurrency_is_deterministic_and_request_bounded() -> None:
    payload = build_fixture("smoke")
    active = 0
    maximum_active = 0
    async_calls = 0

    async def batch_labeler(request: dict[str, Any]) -> dict[str, Any]:
        nonlocal active, maximum_active, async_calls
        active += 1
        maximum_active = max(maximum_active, active)
        try:
            await asyncio.sleep(
                0.001
                if request["items"][0]["item_id"].endswith("1")
                else 0
            )
            async_calls += 1
            return _batch_response(request)
        finally:
            active -= 1

    sequential = run_reflection_pipeline(
        payload,
        llm_options={
            "atomic_batch_labeler": _batch_response,
            "highlevel_consolidator": _highlevel,
            "run_clustering": False,
        },
    )
    concurrent = asyncio.run(
        run_reflection_pipeline_async(
            payload,
            llm_configuration=_configuration(4),
            llm_options={
                "atomic_batch_labeler": batch_labeler,
                "highlevel_consolidator": _highlevel,
                "async_retry_delays_seconds": [0, 0, 0],
                "run_clustering": False,
            },
        )
    )

    assert async_calls == 12
    assert 1 < maximum_active <= 4
    assert _scrub_timing(concurrent) == _scrub_timing(sequential)
    atomic_events = [
        row
        for row in concurrent["event_log_table"]
        if row.get("phase") == "atomic_labeling"
    ]
    assert max(row["active_requests"] for row in atomic_events) <= 4
