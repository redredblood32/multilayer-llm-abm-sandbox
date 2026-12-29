from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import random
from typing import Any

import pytest

from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import (
    AsyncRequestLimiter,
)
from reflection_engine.Reflection_engine_main.processing import (
    hierarchical_consolidator as hc,
)
from reflection_engine.Reflection_engine_main.processing.hierarchical_consolidator import (
    CATEGORY_IDENTITY_VERSION,
    CONSOLIDATION_INPUT_TOKEN_LIMIT,
    GROUP_FIELDS,
    INVENTORY_IDENTITY_VERSION,
    ITEM_FIELDS,
    NODE_IDENTITY_VERSION,
    NORMALIZATION_ALGORITHM_VERSION,
    PROCESSING_DESIGN_VERSION,
    PROMPT_VERSION,
    TOKENIZER_ALGORITHM_VERSION,
    WIRE_SCHEMA_VERSION,
    DigestRegistry,
    HierarchicalMapReduceConsolidator,
    HierarchicalPolicy,
    RootUnreachable,
    ValidationIssue,
    _repair_feedback,
    _rendered_token_count,
    _request_token_count,
    _request_token_counts,
    _stage_instructions,
    _stage_prompt,
    _token_bounded_chunks,
    strict_comparison_key,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    ReflectionMeasurementError,
    run_reflection_measurement,
)
from reflection_engine.Reflection_engine_main.reflection_failure import (
    ReflectionFailureError,
)
from reflection_engine.tests.semantic_embedding_test_support import (
    distinct_label_embeddings,
)


def _signal(
    index: int,
    label: str,
    *,
    agent_type_id: str = "AT-CITIZEN",
) -> dict[str, Any]:
    return {
        "signal_id": f"SIG-{index:04d}",
        "observation_id": f"OBS-{index:04d}",
        "agent_id": str(index),
        "agent_type_id": agent_type_id,
        "label": label,
        "direction": "positive" if index % 2 else "negative",
        "signal_type": "instruction",
        "source_span_ids": [f"SPAN-{index:04d}"],
        "emergence_rank": index,
    }


def _group_all_oracle(wire: dict[str, Any]) -> dict[str, Any]:
    refs = [row[0] for row in wire["items"]["rows"]]
    return {
        "groups": {
            "fields": GROUP_FIELDS,
            "rows": [["Situational Context", "Shared situational context.", refs]],
        }
    }


def _singleton_oracle(wire: dict[str, Any]) -> dict[str, Any]:
    return {
        "groups": {
            "fields": GROUP_FIELDS,
            "rows": [
                [row[1], row[2], [row[0]]]
                for row in wire["items"]["rows"]
            ],
        }
    }


def _run(
    signals: list[dict[str, Any]],
    callback: Any = _group_all_oracle,
    *,
    run_id: str = "RUN-ONE",
    policy: HierarchicalPolicy | None = None,
    checkpoint_dir: Any = None,
) -> dict[str, Any]:
    return HierarchicalMapReduceConsolidator(
        llm_options={
            "hierarchical_llm": callback,
            "semantic_embedding_callable": distinct_label_embeddings,
            "async_retry_delays_seconds": [0, 0, 0],
        },
        policy=policy,
        checkpoint_dir=checkpoint_dir,
    ).consolidate(
        run_id=run_id,
        agent_type="Citizen",
        agent_type_id="AT-CITIZEN",
        normalized_agent_type="citizen",
        signals=signals,
        known_observation_ids=[row["observation_id"] for row in signals],
        source_span_owners={
            span_id: row["observation_id"]
            for row in signals
            for span_id in row["source_span_ids"]
        },
    )


def test_prompt_declares_one_broad_exact_coverage_contract() -> None:
    wire = {
        "schema_version": WIRE_SCHEMA_VERSION,
        "agent_type": "Citizen",
        "pass_kind": "initial",
        "items": {
            "fields": ITEM_FIELDS,
            "rows": [[0, "Evacuation order", "", 1, ["Evacuation order"]]],
        },
    }
    prompt, system = _stage_prompt("initial", wire)

    assert '"groups"' in prompt
    assert "source_item_refs" in prompt
    assert "singleton" in prompt
    assert "exactly one group" in prompt
    assert "MERGING RULES" in prompt
    assert "PREFERRED STANDARD LABELS" in prompt
    assert "Economic Issues" in prompt
    assert "Choose the broadest standard category" in prompt
    assert "pyramid" not in prompt.casefold()
    assert "narrow labels copied" not in prompt.casefold()
    assert "unresolved" not in prompt
    assert "candidate" not in prompt.casefold()
    assert "taxonomy editor" in system
    assert "smallest defensible set" in system
    assert _request_token_count("initial", wire) == _rendered_token_count(
        system + "\n\n" + prompt
    )


def test_design_versions_and_locked_token_policy_are_advanced() -> None:
    assert WIRE_SCHEMA_VERSION == 4
    assert PROCESSING_DESIGN_VERSION == "hierarchical_operation_pyramid.v5"
    assert PROMPT_VERSION == "hierarchical_semantic_prompts.v5"
    assert TOKENIZER_ALGORITHM_VERSION == "reflection_char4_tokens.v1"
    assert CONSOLIDATION_INPUT_TOKEN_LIMIT == 10_000
    assert NORMALIZATION_ALGORITHM_VERSION == "strict_nfkc_casefold.v1"
    assert INVENTORY_IDENTITY_VERSION == "low_level_inventory.v2"
    assert NODE_IDENTITY_VERSION == "hierarchy_operation_node.v4"
    assert CATEGORY_IDENTITY_VERSION == "high_level_category.v3"
    assert HierarchicalPolicy().input_token_limit == 10_000
    with pytest.raises(ValueError, match="locked at 10000"):
        HierarchicalPolicy(input_token_limit=9_999)
    with pytest.raises(ValueError, match="must not exceed 3"):
        HierarchicalPolicy(max_bundle_attempts=4)


def test_removed_fan_in_and_residual_policy_fields_fail_fast() -> None:
    with pytest.raises(ValueError, match="removed hierarchical policy fields"):
        hc.policy_from_options(
            {"hierarchical_policy": {"reduction_fan_in": 5}}
        )
    with pytest.raises(ValueError, match="removed hierarchical policy fields"):
        hc.policy_from_options({"hierarchical_max_residual_rounds": 2})
    with pytest.raises(ValueError, match="highlevel_consolidator was removed"):
        hc.policy_from_options({"highlevel_consolidator": lambda _request: {}})


def test_strict_normalization_is_exact_and_idempotent() -> None:
    value = "  Evacuation\u00a0  ORDER  "
    assert strict_comparison_key(value) == "evacuation order"
    assert strict_comparison_key(strict_comparison_key(value)) == "evacuation order"
    variants = {
        strict_comparison_key(value)
        for value in (
            "Conscientiousness-Trait",
            "Conscientiousness_Trait",
            "Conscientiousness Trait",
            "ConscientiousnessTrait",
        )
    }
    assert variants == {"conscientiousness trait"}
    assert strict_comparison_key("colour") != strict_comparison_key("color")


def test_fitting_inventory_always_gets_initial_and_final_broad_calls() -> None:
    captured: list[dict[str, Any]] = []

    def callback(wire: dict[str, Any]) -> dict[str, Any]:
        captured.append(deepcopy(wire))
        return _group_all_oracle(wire)

    result = _run(
        [_signal(index, f"Label {index}") for index in range(1, 11)],
        callback,
    )

    assert result["status"] == "complete"
    assert [wire["pass_kind"] for wire in captured] == ["initial", "final"]
    assert len(captured[0]["items"]["rows"]) == 10
    assert len(captured[1]["items"]["rows"]) == 1
    assert len(result["dictionary"]["categories"]) == 1

    nodes = {
        capsule["node_id"]: capsule
        for checkpoint in result["checkpoints"]
        for capsule in (checkpoint.get("output") or {}).get("capsules", [])
    }
    assert {node["operation_kind"] for node in nodes.values()} == {
        "exact", "semantic_embedding", "llm"
    }
    assert {node["operation_status"] for node in nodes.values()} == {
        "combined", "retained"
    }
    assert all(node["lineage_contract_version"] == "operation_lineage.v1" for node in nodes.values())
    assert sum(node["operation_kind"] == "exact" and node["pyramid_level"] == 1 for node in nodes.values()) == 10


def test_token_batched_five_plus_five_becomes_one_final_four_item_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_tokens(
        _stage: str,
        wire: dict[str, Any],
        *,
        validation_feedback: str = "",
    ) -> int:
        return 100 + len(wire["items"]["rows"]) * 1_900 + len(validation_feedback)

    monkeypatch.setattr(hc, "_request_token_count", fake_tokens)

    def callback(wire: dict[str, Any]) -> dict[str, Any]:
        initial_index = 1 + sum(
            seen["pass_kind"] == "initial" for seen in captured
        )
        captured.append(deepcopy(wire))
        rows = wire["items"]["rows"]
        if wire["pass_kind"] == "initial":
            return {
                "groups": {
                    "fields": GROUP_FIELDS,
                    "rows": [
                        [f"Batch {initial_index} first group", "", [row[0] for row in rows[:3]]],
                        [f"Batch {initial_index} second group", "", [row[0] for row in rows[3:]]],
                    ],
                }
            }
        return _singleton_oracle(wire)

    result = _run(
        [_signal(index, f"Label {index:02d}") for index in range(1, 11)],
        callback,
    )

    assert result["status"] == "complete"
    initial = [wire for wire in captured if wire["pass_kind"] == "initial"]
    final = [wire for wire in captured if wire["pass_kind"] == "final"]
    assert [len(wire["items"]["rows"]) for wire in initial] == [5, 5]
    assert len(final) == 1
    assert len(final[0]["items"]["rows"]) == 4
    assert all("candidate_pairs" not in wire for wire in captured)


def test_greedy_chunks_take_the_maximal_next_prefix_below_boundary() -> None:
    items = list(range(7))

    def wire_factory(chunk: list[int]) -> dict[str, Any]:
        return {"size": len(chunk)}

    chunks = _token_bounded_chunks(
        items,
        max_tokens=10_000,
        wire_factory=wire_factory,
        token_counter=lambda wire: int(wire["size"]) * 2_000 - 1,
    )
    assert chunks == [items[:5], items[5:]]


def test_rendered_token_estimate_uses_four_unicode_characters_per_token() -> None:
    assert _rendered_token_count("") == 1
    assert _rendered_token_count("a") == 1
    assert _rendered_token_count("abcd") == 1
    assert _rendered_token_count("abcde") == 2
    assert _rendered_token_count("! \n?") == 1
    assert _rendered_token_count("🔥🔥🔥🔥") == 1
    assert _rendered_token_count("🔥🔥🔥🔥🔥") == 2
    assert _rendered_token_count("a" * 39_996) == 9_999
    assert _rendered_token_count("a" * 39_997) == 10_000


def test_strict_9999_and_10000_token_boundary() -> None:
    assert _token_bounded_chunks(
        [1],
        max_tokens=10_000,
        wire_factory=lambda chunk: {"count": len(chunk)},
        token_counter=lambda _wire: 9_999,
    ) == [[1]]
    with pytest.raises(RootUnreachable, match="reaches or exceeds"):
        _token_bounded_chunks(
            [1],
            max_tokens=10_000,
            wire_factory=lambda chunk: {"count": len(chunk)},
            token_counter=lambda _wire: 10_000,
        )


def test_every_real_request_records_full_prompt_tokens_below_10000() -> None:
    result = _run([_signal(index, f"Context {index}") for index in range(1, 20)])
    assert result["status"] == "complete"
    bundle_records = [
        row for row in result["checkpoints"] if row.get("kind") == "bundle"
    ]
    assert bundle_records
    for record in bundle_records:
        manifest = record["manifest"]
        assert manifest["input_token_count"] < 10_000
        assert manifest["input_token_limit"] == 10_000
        assert manifest["tokenizer_version"] == TOKENIZER_ALGORITHM_VERSION


def test_definition_longer_than_200_characters_is_accepted() -> None:
    long_definition = "Detailed semantic context " * 20

    def callback(wire: dict[str, Any]) -> dict[str, Any]:
        refs = [row[0] for row in wire["items"]["rows"]]
        return {
            "groups": {
                "fields": GROUP_FIELDS,
                "rows": [["Long definition category", long_definition, refs]],
            }
        }

    result = _run([_signal(1, "Evacuation warning")], callback)
    assert result["status"] == "complete"
    assert len(result["categories"][0]["definition"]) > 200


def test_reference_order_is_not_an_undeclared_validation_rule() -> None:
    def callback(wire: dict[str, Any]) -> dict[str, Any]:
        refs = [row[0] for row in wire["items"]["rows"]]
        return {
            "groups": {
                "fields": GROUP_FIELDS,
                "rows": [["Shared context", "", list(reversed(refs))]],
            }
        }

    result = _run(
        [_signal(index, f"Context {index}") for index in range(1, 4)],
        callback,
    )
    assert result["status"] == "complete"


def test_nonshrinking_oversized_frontier_fails_agent_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_tokens(
        _stage: str,
        wire: dict[str, Any],
        *,
        validation_feedback: str = "",
    ) -> int:
        return 100 + len(wire["items"]["rows"]) * 5_000 + len(validation_feedback)

    def singleton(wire: dict[str, Any]) -> dict[str, Any]:
        captured.append(deepcopy(wire))
        return _singleton_oracle(wire)

    monkeypatch.setattr(hc, "_request_token_count", fake_tokens)
    result = _run(
        [_signal(index, f"Unique {index}") for index in range(1, 4)],
        singleton,
    )

    assert result["status"] == "agent_type_failed"
    assert result["dictionary"] is None
    assert result["categories"] == []
    assert "made no merges" in result["error"]
    assert {wire["pass_kind"] for wire in captured} == {"initial"}
    assert {
        row["reason_code"] for row in result["terminal_failures"]
    } == {"non_convergent_frontier"}


def test_invalid_bundle_retries_three_times_then_fails_without_semantic_fallback() -> None:
    calls = 0

    def invalid(_wire: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"invalid": True}

    result = _run([_signal(1, "Evacuation order")], invalid)
    assert result["status"] == "agent_type_failed"
    assert calls == 3
    assert result["dictionary"] is None
    assert len(result["attempt_events"]) == 3
    assert result["attempt_events"][0]["status"] == "retry"
    assert result["attempt_events"][-1]["status"] == "failed"
    serialized = json.dumps(result, sort_keys=True)
    assert "keep_separate" not in serialized
    assert "unresolved_inventory" not in serialized


def test_measurement_pauses_on_the_first_recoverable_agent_type_failure() -> None:
    from reflection_engine.tests.test_reflection_v3_measurement import (
        _atomic_batch,
        _synthetic_payload,
    )

    with pytest.raises(ReflectionFailureError) as raised:
        run_reflection_measurement(
            _synthetic_payload(),
            llm_options={
                "atomic_batch_labeler": _atomic_batch,
                "hierarchical_llm": lambda _wire: {"invalid": True},
                "semantic_embedding_callable": distinct_label_embeddings,
            },
        )
    assert raised.value.failure.code == "consolidation_response_invalid"
    assert raised.value.failure.recoverable is True
    assert raised.value.failure.actual_provider_calls == 3


def test_validation_feedback_is_rendered_and_counted() -> None:
    wire = {
        "schema_version": 3,
        "agent_type": "Citizen",
        "pass_kind": "initial",
        "items": {
            "fields": ITEM_FIELDS,
            "rows": [[0, "Evacuation", "", 1, ["Evacuation"]]],
        },
    }
    base_prompt, _ = _stage_prompt("initial", wire)
    retry_prompt, _ = _stage_prompt(
        "initial",
        wire,
        validation_feedback="groups.fields does not match",
    )
    assert "VALIDATION FEEDBACK" not in base_prompt
    assert "groups.fields does not match" in retry_prompt
    assert _request_token_count(
        "initial",
        wire,
        validation_feedback="groups.fields does not match",
    ) > _request_token_count("initial", wire)


def test_repair_overhead_can_render_10023_tokens_without_blocking_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def response(wire: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        refs = [row[0] for row in wire["items"]["rows"]]
        if calls == 1:
            return {
                "groups": {
                    "fields": GROUP_FIELDS,
                    "rows": [
                        {
                            "label": "Wrong row shape",
                            "definition": "",
                            "source_item_refs": refs,
                        }
                    ],
                }
            }
        return {
            "groups": {
                "fields": GROUP_FIELDS,
                "rows": [["Correct array row", "", refs]],
            }
        }

    original = hc._request_token_counts

    def exact_counts(stage, wire, *, validation_feedback=""):
        values = original(stage, wire, validation_feedback=validation_feedback)
        if validation_feedback:
            return {
                "base_input_token_count": 9_999,
                "repair_input_token_count": 24,
                "total_rendered_input_token_count": 10_023,
            }
        return values

    monkeypatch.setattr(hc, "_request_token_counts", exact_counts)
    result = _run([_signal(1, "Evacuation order")], response)

    assert result["ok"] is True
    assert calls >= 2
    repaired = next(
        event
        for event in result["attempt_events"]
        if event["repair_input_token_count"] == 24
    )
    assert repaired["base_input_token_count"] == 9_999
    assert repaired["total_rendered_input_token_count"] == 10_023


def test_generated_repair_feedback_is_unbounded_and_structured_only() -> None:
    issue = ValidationIssue(
        "row_shape",
        "groups.rows[0]",
        "must remain an array. " + ("Structured detail " * 100),
    )
    feedback = _repair_feedback([issue])

    assert len(feedback) > 512
    assert "[row_shape] groups.rows[0]" in feedback
    assert "raw_response" not in feedback
    assert "provider_error" not in feedback


def test_attempt_artifacts_and_bundle_heads_use_their_actual_statuses(
    tmp_path: Path,
) -> None:
    calls = 0

    def response(wire: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        refs = [row[0] for row in wire["items"]["rows"]]
        rows: list[Any] = (
            [{"label": "Object", "definition": "", "source_item_refs": refs}]
            if calls == 1
            else [["Array", "", refs]]
        )
        return {"groups": {"fields": GROUP_FIELDS, "rows": rows}}

    result = _run(
        [_signal(1, "Evacuation order")],
        response,
        checkpoint_dir=tmp_path,
    )

    records = result["checkpoints"]
    attempts = [row for row in records if row.get("kind") == "raw_response"]
    heads = [row for row in records if row.get("kind") == "bundle"]
    assert {row["status"] for row in attempts} == {"invalid", "validated"}
    assert all(row["status"] == "validated" for row in heads)
    invalid = next(row for row in attempts if row["status"] == "invalid")
    assert invalid["validation_issues"][0]["code"] == "row_shape"
    assert "Do not return row objects" in invalid["validation_issues"][0]["detail"]


def test_restart_reuses_validated_sibling_and_resumes_only_unfinished_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_tokens(_stage, wire, *, validation_feedback=""):
        return 100 + (len(wire["items"]["rows"]) * 4_000)

    monkeypatch.setattr(hc, "_request_token_count", fake_tokens)
    first_calls: list[list[str]] = []

    def interrupt_second(wire: dict[str, Any]) -> dict[str, Any]:
        refs = [row[0] for row in wire["items"]["rows"]]
        first_calls.append([str(row[1]) for row in wire["items"]["rows"]])
        if len(first_calls) == 2:
            raise OSError("provider unavailable")
        return {"groups": {"fields": GROUP_FIELDS, "rows": [["Group", "", refs]]}}

    signals = [_signal(index, f"Context {index}") for index in range(1, 5)]
    failed = _run(signals, interrupt_second, checkpoint_dir=tmp_path)
    assert failed["failure"]["actual_provider_calls"] == 1

    resumed_calls: list[list[str]] = []

    def resumed(wire: dict[str, Any]) -> dict[str, Any]:
        refs = [row[0] for row in wire["items"]["rows"]]
        resumed_calls.append([str(row[1]) for row in wire["items"]["rows"]])
        return {"groups": {"fields": GROUP_FIELDS, "rows": [["Group", "", refs]]}}

    result = _run(signals, resumed, checkpoint_dir=tmp_path)
    assert result["ok"] is True
    assert resumed_calls[0] == first_calls[1]
    assert resumed_calls[0] != first_calls[0]


def test_provider_context_rejection_bisects_exact_coverage_and_continues(
    tmp_path: Path,
) -> None:
    calls = 0

    def provider(wire: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("provider context length exceeded")
        refs = [row[0] for row in wire["items"]["rows"]]
        return {"groups": {"fields": GROUP_FIELDS, "rows": [["Group", "", refs]]}}

    signals = [_signal(index, f"Context {index}") for index in range(1, 5)]
    result = _run(signals, provider, checkpoint_dir=tmp_path)

    assert result["ok"] is True
    assert len(result["signal_mappings"]) == len(signals)
    replanned = [
        row
        for row in result["checkpoints"]
        if row.get("kind") == "bundle" and row.get("resolution") == "context_replan"
    ]
    assert replanned
    assert len(replanned[0]["context_replan_children"]) == 2


def test_async_loop_probe_is_not_exception_context_for_measurement_failure() -> None:
    from reflection_engine.tests.test_reflection_v3_measurement import (
        _atomic_batch,
        _synthetic_payload,
    )

    async def invalid(_wire: dict[str, Any]) -> dict[str, Any]:
        return {"invalid": True}

    with pytest.raises(ReflectionFailureError) as raised:
        run_reflection_measurement(
            _synthetic_payload(),
            llm_options={
                "atomic_batch_labeler": _atomic_batch,
                "hierarchical_llm": invalid,
                "semantic_embedding_callable": distinct_label_embeddings,
                "async_retry_delays": [0],
            },
        )

    contexts: list[str] = []
    current: BaseException | None = raised.value
    while current is not None:
        contexts.append(str(current))
        current = current.__context__
    assert "no running event loop" not in " ".join(contexts).casefold()


def test_exact_inventory_dedupes_and_lineage_expands_to_every_signal() -> None:
    captured: list[dict[str, Any]] = []

    def callback(wire: dict[str, Any]) -> dict[str, Any]:
        captured.append(deepcopy(wire))
        return _group_all_oracle(wire)

    result = _run(
        [
            _signal(1, "Evacuation order"),
            _signal(2, " evacuation   ORDER "),
            _signal(3, "Official evacuation warning"),
        ],
        callback,
    )

    assert result["status"] == "complete"
    assert len(result["inventory"]) == 2
    assert len(result["inventory_membership"]) == 3
    assert len(result["signal_mappings"]) == 3
    assert {len(row["category_ids"]) for row in result["signal_mappings"]} == {1}
    serialized = json.dumps(captured, sort_keys=True)
    assert "SIG-0001" not in serialized
    assert "LLI-" not in serialized
    assert "NODE-" not in serialized
    assert "HLC-" not in serialized


def test_each_pyramid_level_runs_exact_then_embedding_then_llm() -> None:
    embedded_batches: list[list[str]] = []
    llm_wires: list[dict[str, Any]] = []

    def embeddings(labels: list[str]) -> list[list[float]]:
        embedded_batches.append(list(labels))
        vectors: list[list[float]] = []
        for label in labels:
            vector = [0.0] * 4096
            vector[0 if "evacuat" in label.casefold() else 1] = 1.0
            vectors.append(vector)
        return vectors

    def llm(wire: dict[str, Any]) -> dict[str, Any]:
        llm_wires.append(deepcopy(wire))
        return _singleton_oracle(wire)

    signals = [
        _signal(1, "Evacuation-Order"),
        _signal(2, " evacuation_order "),
        _signal(3, "Mandatory evacuation"),
        _signal(4, "Household recovery"),
    ]
    result = HierarchicalMapReduceConsolidator(
        llm_options={
            "hierarchical_llm": llm,
            "semantic_embedding_callable": embeddings,
            "async_retry_delays_seconds": [0, 0, 0],
        }
    ).consolidate(
        run_id="RUN-SEMANTIC-FLOW",
        agent_type="Citizen",
        agent_type_id="AT-CITIZEN",
        normalized_agent_type="citizen",
        signals=signals,
        known_observation_ids=[row["observation_id"] for row in signals],
        source_span_owners={
            span_id: row["observation_id"]
            for row in signals
            for span_id in row["source_span_ids"]
        },
    )

    assert result["ok"] is True
    assert len(result["inventory"]) == 3  # regex merged the first two labels
    assert len(embedded_batches[0]) == 3
    assert len(llm_wires[0]["items"]["rows"]) == 2  # embeddings merged evacuation labels
    assert len(result["categories"]) == 2
    semantic_records = [
        row for row in result["checkpoints"] if row.get("kind") == "semantic_merge"
    ]
    assert semantic_records[0]["merge_count"] == 1


def test_semantic_embedding_failure_pauses_before_llm_submission() -> None:
    llm_calls = 0

    def invalid_embeddings(labels: list[str]) -> list[list[float]]:
        return [[float("nan")] * 4096 for _label in labels]

    def llm(wire: dict[str, Any]) -> dict[str, Any]:
        nonlocal llm_calls
        llm_calls += 1
        return _group_all_oracle(wire)

    signals = [_signal(1, "Evacuation order")]
    result = HierarchicalMapReduceConsolidator(
        llm_options={
            "hierarchical_llm": llm,
            "semantic_embedding_callable": invalid_embeddings,
            "async_retry_delays_seconds": [0, 0, 0],
        }
    ).consolidate(
        run_id="RUN-SEMANTIC-FAILURE",
        agent_type="Citizen",
        agent_type_id="AT-CITIZEN",
        normalized_agent_type="citizen",
        signals=signals,
        known_observation_ids=[signals[0]["observation_id"]],
        source_span_owners={signals[0]["source_span_ids"][0]: signals[0]["observation_id"]},
    )

    assert result["ok"] is False
    assert result["failure"]["code"] == "semantic_embedding_response_invalid"
    assert result["failure"]["recoverable"] is True
    assert result["failure"]["actual_provider_calls"] == 3
    assert llm_calls == 0


def test_multiple_final_categories_and_arbitrary_fan_in_lineage_are_valid() -> None:
    def callback(wire: dict[str, Any]) -> dict[str, Any]:
        rows = wire["items"]["rows"]
        midpoint = max(1, len(rows) // 2)
        groups = [
            ["Emergency communication", "Warnings and instructions.", [row[0] for row in rows[:midpoint]]]
        ]
        if rows[midpoint:]:
            groups.append(
                ["Household recovery", "Household recovery needs.", [row[0] for row in rows[midpoint:]]]
            )
        return {"groups": {"fields": GROUP_FIELDS, "rows": groups}}

    result = _run(
        [_signal(index, f"Label {index}") for index in range(1, 7)],
        callback,
    )
    assert result["status"] == "complete"
    assert len(result["categories"]) == 2
    final_nodes = {
        source
        for category in result["categories"]
        for source in category["source_node_ids"]
    }
    nodes = {
        capsule["node_id"]: capsule
        for checkpoint in result["checkpoints"]
            for capsule in (
                checkpoint.get("output", {}).get("capsules", [])
                if isinstance(checkpoint.get("output"), dict)
                else []
            )
            if capsule.get("node_id")
        }
    assert final_nodes <= set(nodes)
    assert all(nodes[node_id]["source_node_ids"] for node_id in final_nodes)


def test_input_order_run_id_and_async_completion_do_not_change_semantics() -> None:
    signals = [
        _signal(index, label)
        for index, label in enumerate(
            ["Evacuation order", "Red map area", "Family safety concern"],
            start=1,
        )
    ]
    forward = _run(signals, run_id="RUN-A")
    shuffled = list(signals)
    random.Random(19).shuffle(shuffled)
    shuffled_result = _run(shuffled, run_id="RUN-B")

    async def scenario() -> dict[str, Any]:
        async def callback(wire: dict[str, Any]) -> dict[str, Any]:
            await asyncio.sleep(len(wire["items"]["rows"]) * 0.0001)
            return _group_all_oracle(wire)

        engine = HierarchicalMapReduceConsolidator(
            llm_options={
                "hierarchical_llm": callback,
                "semantic_embedding_callable": distinct_label_embeddings,
                "async_retry_delays_seconds": [0, 0, 0],
            },
            policy=HierarchicalPolicy(concurrency=4),
        )
        return await engine.consolidate_async(
            run_id="RUN-C",
            agent_type="Citizen",
            agent_type_id="AT-CITIZEN",
            normalized_agent_type="citizen",
            signals=signals,
            limiter=AsyncRequestLimiter(4),
        )

    asynchronous = asyncio.run(scenario())
    assert forward["inventory"] == shuffled_result["inventory"] == asynchronous["inventory"]
    assert forward["dictionary"] == shuffled_result["dictionary"] == asynchronous["dictionary"]
    assert forward["signal_mappings"] == shuffled_result["signal_mappings"] == asynchronous["signal_mappings"]


def test_checkpoint_resume_and_compatibility_hash(tmp_path: Any) -> None:
    calls = 0

    def callback(wire: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _group_all_oracle(wire)

    signals = [_signal(1, "Evacuation order"), _signal(2, "Map warning")]
    first = _run(signals, callback, checkpoint_dir=tmp_path)
    first_calls = calls
    calls = 0
    second = _run(signals, callback, checkpoint_dir=tmp_path)

    assert first_calls == 2
    assert calls == 0
    assert first["dictionary"] == second["dictionary"]
    assert any(path.suffix == ".json" for path in tmp_path.rglob("*.json"))


def test_oversized_single_label_fails_before_an_llm_call() -> None:
    calls = 0

    def unexpected(_wire: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _group_all_oracle(_wire)

    result = _run([_signal(1, "semantic-token " * 12_000)], unexpected)
    assert result["status"] == "agent_type_failed"
    assert calls == 0
    assert "reaches or exceeds" in result["error"]


def test_digest_registry_rejects_conflicting_full_hashes() -> None:
    registry = DigestRegistry()
    registry.register("HLC-COLLISION", "a" * 64)
    with pytest.raises(hc.HierarchicalConsolidationError, match="collision"):
        registry.register("HLC-COLLISION", "b" * 64)
