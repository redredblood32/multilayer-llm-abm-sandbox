from __future__ import annotations

import json
import hashlib
from copy import deepcopy

import pandas as pd
import pytest

from reflection_engine.Reflection_engine_main.reflection_pipeline import (
    finalize_reflection_clustering,
    run_reflection_decomposition,
    run_reflection_pipeline,
)
from reflection_engine.Reflection_engine_main.clustering_review import (
    build_clustering_review,
    decomposition_digest,
)
from reflection_engine.Reflection_engine_main.comparability_cohorts import (
    CONTROL_FIELDS,
    build_comparison_cohorts,
)
from reflection_engine.Reflection_engine_main.comparability_ingestion import (
    build_comparability_index,
)
from reflection_engine.Reflection_engine_main.llm_agents.agent_atomic_labeler import (
    validate_atomic_response,
)
from reflection_engine.Reflection_engine_main.reflection_upload import (
    ReflectionUploadError,
    parse_reflection_upload,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import (
    ReflectionRunStore,
)
from reflection_engine.Reflection_engine_main.table_registry import (
    INPUT_SCHEMA_VERSION,
    OUTPUT_TABLES,
)
from reflection_engine.Reflection_engine_main.v2_contract import (
    UnsupportedReflectionSchemaError,
    normalize_v2_payload,
)


def _reasoning(chain: list[str]) -> list[dict[str, str]]:
    if len(chain) == 1:
        stages = ["decision"]
    else:
        stages = ["framing", *(["narrowing"] * (len(chain) - 2)), "decision"]
    return [
        {
            "evidence_id": alias,
            "stage": stage,
            "contribution": f"Contribution for {alias}",
        }
        for alias, stage in zip(chain, stages)
    ]


def _task(
    task_id: str,
    ordinal: int,
    slot: str,
    key: str,
    raw: str,
    chain: list[str],
    *,
    ledger: list[dict] | None = None,
) -> dict:
    label = key.title()
    basis_sha256 = hashlib.sha256(slot.encode("utf-8")).hexdigest()
    core = f"Answer {slot}."
    return {
        "task_id": task_id,
        "task_ordinal": ordinal,
        "answer_slot_id": slot,
        "answer_slot_basis": {
            "basis_sha256": basis_sha256,
            "authored_item_id": slot,
            "authored_text_sha256": hashlib.sha256(
                core.casefold().encode("utf-8")
            ).hexdigest(),
        },
        "outcome_contract": {
            "mode": "catalogue",
            "options": [{"key": key, "label": label}],
        },
        "kind": "question",
        "title": slot.replace("_", " ").title(),
        "instruction": (
            "Answer the following question as the assigned simulation Agent: "
            f'"{core} Choose exactly one authorized outcome: {key} ({label})."'
        ),
        "status": "completed",
        "answer": {"key": key, "label": label, "raw": raw},
        "answer_ledger": ledger or [],
        "profile_facts": [
            {
                "fact_id": "V1",
                "domain": "mobility",
                "value": "limited",
                "role": "direct_candidate",
                "profile_fingerprint": "profile-fp",
            }
        ],
        "pathways": [
            {
                "pid": 1,
                "kind": "edge",
                "depth": 1,
                "label": "risk to action",
                "variables": ["risk", "action"],
                "mechanism": "Perceived danger increases protective action.",
                "pathway_package_fingerprint": "pathway-fp",
            }
        ],
        "responder": {
            "story": raw,
            "evidence_chain": chain,
            "reasoning_steps": _reasoning(chain),
        },
    }


def v2_payload() -> dict:
    agents = []
    memory_kinds = ("self", "inbound", "summary")
    for agent_id, memory_kind in enumerate(memory_kinds, start=1):
        context_id = f"agent-{agent_id}-dp-2-tick-4"
        t1_raw = f"Agent {agent_id} will evacuate."
        ledger = [
            {
                "ledger_id": "L1",
                "source_task_id": "T1",
                "source_answer_slot_id": "evacuation_choice",
                "answer_key": "EVACUATE",
                "answer_raw": t1_raw,
            }
        ]
        if memory_kind == "self":
            memory_view = [
                {
                    "memory_id": "M1",
                    "memory_event_id": "event-self-1",
                    "event_type": "self_decision",
                    "direction": "self",
                    "authority": "agent_self",
                    "source_agent_id": agent_id,
                    "source_decision_context_id": (
                        f"agent-{agent_id}-dp-1-tick-3"
                    ),
                    "source_answer_unit_id": (
                        f"agent-{agent_id}-dp-1-tick-3::T1"
                    ),
                    "source_task_id": "T1",
                    "source_answer_slot_id": "evacuation_choice",
                    "decision_point": 1,
                    "tick": 3,
                    "content": "A prior evacuation decision was recorded.",
                }
            ]
            memory_events = [dict(memory_view[0])]
        elif memory_kind == "inbound":
            memory_view = [
                {
                    "memory_id": "M1",
                    "memory_event_id": "event-inbound-2",
                    "event_type": "message",
                    "direction": "inbound",
                    "authority": "reported",
                    "source_agent_id": 99,
                    "decision_point": 1,
                    "tick": 3,
                    "content": "Another agent reported a blocked road.",
                }
            ]
            memory_events = [dict(memory_view[0])]
        else:
            memory_view = [
                {
                    "memory_id": "M1",
                    "summary_id": "summary-3",
                    "event_type": "historical_summary",
                    "authority": "memory_summary",
                    "content": "Past observations indicate recurring congestion.",
                }
            ]
            memory_events = []

        t2_chain = ["L1", "P1"] if agent_id == 1 else (
            ["M9"] if agent_id == 2 else []
        )
        tasks = [
            _task(
                "T1",
                1,
                "evacuation_choice",
                "EVACUATE",
                t1_raw,
                ["SURR1", "V1", "P1"],
            ),
            _task(
                "T2",
                2,
                "evacuation_confidence",
                "HIGH_CONFIDENCE",
                f"Agent {agent_id} has high confidence.",
                t2_chain,
                ledger=ledger,
            ),
            _task(
                "T3",
                3,
                "evacuation_justification",
                "JUSTIFIED",
                f"Agent {agent_id} supplied a justification.",
                ["M1"],
                ledger=ledger,
            ),
        ]
        agents.append(
            {
                "agent_id": agent_id,
                "agent_type": "household",
                "decisions": [
                    {
                        "decision_context_id": context_id,
                        "decision_point": 2,
                        "tick": 4,
                        "memory_view": memory_view,
                        "memory_events": memory_events,
                        "snapshot_fingerprint": "snapshot-fp",
                        "surroundings": [
                            {
                                "surrounding_id": "SURR1",
                                "source": "ABM",
                                "path": '$["road"]["status"]',
                                "value": "restricted",
                            }
                        ],
                        "tasks": tasks,
                    }
                ],
            }
        )
    return {
        "schema_version": INPUT_SCHEMA_VERSION,
        "run_id": "run-v2-test",
        "agents": agents,
    }


def atomic_labeler(context: dict) -> dict:
    text = context["segment_text"]
    semantic = (
        "negative"
        if context["source_family"] in {"surroundings", "profile"}
        else "positive"
    )
    return {
        "atoms": [
            {
                "text": text,
                "source_start": 0,
                "source_end": len(text),
                "local_label": f"{context['source_family']} evidence",
                "semantic_label": semantic,
                "atomic_note": "The complete source segment carries one signal.",
                "confidence": "high",
            }
        ]
    }


def highlevel_consolidator(context: dict) -> dict:
    return {
        "categories": [
            {
                "highlevel_key": "evidence_condition",
                "highlevel_label": "Evidence condition",
                "definition": "Condition expressed by the selected evidence.",
            }
        ],
        "mappings": [
            {
                "signal_id": signal["signal_id"],
                "highlevel_key": "evidence_condition",
                "confidence": "high",
                "rationale": "The source describes an evidence condition.",
            }
            for signal in context["signals"]
        ],
    }


def _run(*, clustering: bool = False) -> dict:
    options = {
        "atomic_labeler": atomic_labeler,
        "highlevel_consolidator": highlevel_consolidator,
        "run_clustering": clustering,
    }
    if clustering:
        options["clustering_config"] = {
            "som_epochs": 2,
            "kmeans_trials": 2,
            "k_max": 3,
        }
    return run_reflection_pipeline(v2_payload(), llm_options=options)


def test_v1_upload_is_explicitly_unsupported() -> None:
    with pytest.raises(UnsupportedReflectionSchemaError, match="read-only"):
        normalize_v2_payload(
            {"schema_version": "reflection_stories.v1", "agents": []}
        )


def test_atomic_exact_duplicates_are_removed_before_overlap_validation() -> None:
    atom = {
        "text": "road",
        "source_start": 0,
        "source_end": 4,
        "local_label": "road state",
        "semantic_label": "negative",
        "atomic_note": "Road state limits movement.",
        "confidence": "high",
    }
    assert validate_atomic_response({"atoms": [atom, dict(atom)]}, "road") == [
        atom
    ]


def test_upload_preview_counts_answer_units() -> None:
    payload = v2_payload()
    parsed = parse_reflection_upload(
        json.dumps(payload).encode("utf-8"), "v2.json"
    )
    assert parsed.schema_version == INPUT_SCHEMA_VERSION
    assert parsed.agent_count == 3
    assert parsed.decision_context_count == 3
    assert parsed.answer_count == 9
    assert parsed.source_warnings == ()


def test_upload_accepts_current_legacy_and_quotation_instruction_variants() -> None:
    payload = v2_payload()
    instruction_variants = [
        [
            'Respond now to: "Answer evacuation_choice." Choose exactly one.',
            'Complete now: "Answer evacuation_confidence. Choose exactly one.',
            "Respond now to: Answer evacuation_justification. Choose exactly one.",
        ],
        [
            'Answer the following question as the assigned simulation Agent: '
            '"Answer evacuation_choice. Choose exactly one authorized outcome."',
            'Complete the following task as the assigned simulation Agent: '
            '"Answer evacuation_confidence. Choose exactly one authorized outcome.',
            "Complete now: Answer evacuation_justification.",
        ],
        [
            "Respond now to: Answer evacuation_choice.",
            'Complete now: "Answer evacuation_confidence."',
            "Legacy free-form instruction without wrapper syntax.",
        ],
    ]
    for agent, variants in zip(payload["agents"], instruction_variants):
        for task, instruction in zip(agent["decisions"][0]["tasks"], variants):
            task["instruction"] = instruction
    failed_task = payload["agents"][2]["decisions"][0]["tasks"][2]
    failed_task["status"] = "failed"
    payload["simulation_context"] = {
        "harness_trace_table": [
            {
                "agent_id": 1,
                "decision_context_id": "agent-1-dp-2-tick-4",
                "decision_point": 2,
                "tick": 4,
                "step_id": "agent-cycle",
                "trace_id": "agent-1-dp-2-tick-4::harness::1",
                "sequence": 1,
                "subagent_name": "Responder",
                "role": "responder",
                "provider": None,
                "model": None,
                "status": "completed",
                "task_ids": ["T1"],
                "input": {},
                "output": {},
            }
        ]
    }

    parsed = parse_reflection_upload(
        json.dumps(payload).encode("utf-8"), "instruction-variants.json"
    )

    observations = parsed.comparability_index["observations"]
    t1_routes = {
        row["routed_task_id"] for row in observations if row["task_id"] == "T1"
    }
    assert len(t1_routes) == 1
    assert parsed.answer_count == 9
    assert parsed.comparability_index["counts"]["observation_count"] == 8
    assert payload["simulation_context"]["harness_trace_table"]


def test_upload_errors_report_the_failed_preparation_stage() -> None:
    with pytest.raises(ReflectionUploadError) as decoded:
        parse_reflection_upload(b"not-json", "broken.json")
    assert decoded.value.stage == "json_decoding"

    with pytest.raises(ReflectionUploadError) as extracted:
        parse_reflection_upload(b'{"schema_version":"unknown"}', "wrong.json")
    assert extracted.value.stage == "capture_extraction"

    invalid_contract = v2_payload()
    invalid_contract["agents"] = []
    with pytest.raises(ReflectionUploadError) as normalized:
        parse_reflection_upload(
            json.dumps(invalid_contract).encode("utf-8"), "invalid-contract.json"
        )
    assert normalized.value.stage == "contract_normalization"

    invalid_comparability = v2_payload()
    del invalid_comparability["agents"][0]["decisions"][0]["tasks"][0][
        "answer_slot_basis"
    ]["authored_text_sha256"]
    with pytest.raises(ReflectionUploadError) as indexed:
        parse_reflection_upload(
            json.dumps(invalid_comparability).encode("utf-8"),
            "invalid-comparability.json",
        )
    assert indexed.value.stage == "comparability_indexing"


def test_capture_with_valid_candidate_proceeds_with_source_warning() -> None:
    candidate = v2_payload()
    capture = {
        "schema_version": "simulation_reflection_capture.v2",
        "run_id": candidate["run_id"],
        "contract_revision": None,
        "candidate_reflection_payload": candidate,
        "readiness": {
            "canonical_ready": False,
            "canonical_withheld_reason": "invalid_assembled_payload",
        },
    }

    parsed = parse_reflection_upload(
        json.dumps(capture).encode("utf-8"), "diagnostic-capture.json"
    )

    assert parsed.source_schema_version == "simulation_reflection_capture.v2"
    assert len(parsed.source_warnings) == 1
    assert "embedded reflection candidate" in parsed.source_warnings[0]


def test_run_store_exposes_no_historical_v2_persistence_entry_point(tmp_path) -> None:
    result = _run()
    store = ReflectionRunStore(base_dir=tmp_path)
    assert result["response_table"]
    assert not hasattr(store, "save_run")
    assert not hasattr(store, "create_draft")
    assert not hasattr(store, "finalize_draft")


def test_missing_frozen_source_fingerprint_rejects_only_target_answer() -> None:
    payload = deepcopy(v2_payload())
    target_tasks = payload["agents"][0]["decisions"][0]["tasks"]
    target_pathway = target_tasks[0]["pathways"][0]
    target_pathway.pop("pathway_package_fingerprint")

    context = normalize_v2_payload(payload)
    units = context.units_by_id
    rejected = units["agent-1-dp-2-tick-4::T1"]
    sibling = units["agent-1-dp-2-tick-4::T2"]

    assert rejected.status == "rejected"
    assert "canonical source identity" in rejected.exclusion_reason
    assert sibling.status == "ready"
    evidence = next(
        item
        for item in rejected.evidence_catalog["P"]
        if item.alias == "P1"
    )
    assert evidence.resolution_status == "missing_canonical_identity"


def test_unresolved_explicit_ledger_source_is_audited_answer_locally() -> None:
    payload = deepcopy(v2_payload())
    target_task = payload["agents"][0]["decisions"][0]["tasks"][1]
    target_task["answer_ledger"][0]["source_task_id"] = "T404"

    tables = run_reflection_pipeline(
        payload,
        llm_options={
            "atomic_labeler": atomic_labeler,
            "highlevel_consolidator": highlevel_consolidator,
            "run_clustering": False,
        },
    )
    target_id = "agent-1-dp-2-tick-4::T2"
    response = next(
        row
        for row in tables["response_table"]
        if row["answer_unit_id"] == target_id
    )
    ledger = next(
        row
        for row in tables["answer_ledger_table"]
        if row["target_answer_unit_id"] == target_id
    )

    assert response["answer_status"] == "rejected"
    assert "answer-ledger source" in response["exclusion_reason"]
    assert ledger["availability_status"] == "invalid"
    assert ledger["explicit_use"] is True
    assert ledger["referencing_chain_step_ids"]
    assert not any(
        row["target_answer_unit_id"] == target_id
        for row in tables["direct_carryover_table"]
    )
    assert next(
        row
        for row in tables["tick_summary_table"]
        if row["tick"] == 4
    )["tag_resolution_failure_count"] >= 1


def test_multi_answer_pipeline_is_answer_local_and_like_for_like() -> None:
    tables = _run()
    assert set(tables) == set(OUTPUT_TABLES)
    assert "normalized_vector_table" not in tables
    assert len(tables["response_table"]) == 9
    assert len({row["answer_unit_id"] for row in tables["response_table"]}) == 9

    responses = {
        row["answer_unit_id"]: row for row in tables["response_table"]
    }
    assert responses["agent-2-dp-2-tick-4::T2"]["answer_status"] == "rejected"
    assert "unresolved evidence alias" in responses[
        "agent-2-dp-2-tick-4::T2"
    ]["exclusion_reason"]
    assert responses["agent-3-dp-2-tick-4::T2"]["answer_status"] == "outcome_only"
    assert responses["agent-2-dp-2-tick-4::T1"]["vector_status"] == "vectorized"
    assert responses["agent-2-dp-2-tick-4::T3"]["vector_status"] == "vectorized"

    vectors = tables["numerical_vector_table"]
    assert len(vectors) == 7
    assert len(
        {
            (row["agent_id"], row["tick"], row["answer_unit_id"])
            for row in vectors
        }
    ) == 7
    assert all("answer_key" in row and "answer_raw" not in row for row in vectors)
    groups_by_slot: dict[str, set[str]] = {}
    for row in vectors:
        groups_by_slot.setdefault(row["answer_slot_id"], set()).add(
            row["comparison_group_id"]
        )
    assert all(len(groups) == 1 for groups in groups_by_slot.values())
    assert len(
        {
            next(iter(groups))
            for groups in groups_by_slot.values()
        }
    ) == 3
    assert tables["tick_summary_table"][0]["completed_answer_count"] == 9


def test_tick_summary_separates_decision_points_that_share_a_tick() -> None:
    payload = deepcopy(v2_payload())
    repeated_tick = deepcopy(payload["agents"][0]["decisions"][0])
    repeated_tick["decision_context_id"] = "agent-1-dp-3-tick-4"
    repeated_tick["decision_point"] = 3
    payload["agents"][0]["decisions"].append(repeated_tick)

    tables = run_reflection_pipeline(
        payload,
        llm_options={
            "atomic_labeler": atomic_labeler,
            "highlevel_consolidator": highlevel_consolidator,
            "run_clustering": False,
        },
    )
    summaries = {
        (row["decision_point"], row["tick"]): row
        for row in tables["tick_summary_table"]
    }

    assert set(summaries) == {(2, 4), (3, 4)}
    assert summaries[(2, 4)]["completed_answer_count"] == 9
    assert summaries[(3, 4)]["completed_answer_count"] == 3


def test_terminal_atomic_failure_retries_three_times_and_is_answer_local() -> None:
    target_id = "agent-1-dp-2-tick-4::T1"
    calls: dict[str, int] = {}

    def selectively_invalid_labeler(context: dict) -> dict:
        unit_id = context["answer_unit_id"]
        calls[unit_id] = calls.get(unit_id, 0) + 1
        if unit_id == target_id:
            return {
                "atoms": [
                    {
                        "text": "invalid",
                        "source_start": 0,
                        "source_end": 1,
                        "local_label": "invalid span",
                        "semantic_label": "mixed",
                        "atomic_note": "Invalid on purpose.",
                        "confidence": "low",
                    }
                ]
            }
        return atomic_labeler(context)

    tables = run_reflection_pipeline(
        v2_payload(),
        llm_options={
            "atomic_labeler": selectively_invalid_labeler,
            "highlevel_consolidator": highlevel_consolidator,
            "run_clustering": False,
        },
    )
    responses = {
        row["answer_unit_id"]: row for row in tables["response_table"]
    }
    assert responses[target_id]["answer_status"] == "rejected"
    assert responses["agent-2-dp-2-tick-4::T1"]["vector_status"] == "vectorized"
    assert not any(
        row["answer_unit_id"] == target_id
        for row in tables["low_level_signal_table"]
    )
    attempts = [
        row
        for row in tables["event_log_table"]
        if row.get("answer_unit_id") == target_id
        and row.get("phase") == "atomic_labeling"
    ]
    assert [row["attempt_index"] for row in attempts] == [1, 2, 3]
    assert all(row["status"] == "failed" for row in attempts)


def test_canonical_y_offsets_occurrences_and_direct_edges_are_exact() -> None:
    tables = _run()
    response = next(
        row
        for row in tables["response_table"]
        if row["answer_unit_id"] == "agent-1-dp-2-tick-4::T1"
    )
    y = response["surface_message"]
    assert y == (
        'ABM $["road"]["status"]: restricted\n\n'
        "mobility: limited\n\n"
        "Perceived danger increases protective action."
    )
    assert "SURR1" not in y
    assert "Contribution for" not in y
    assert "EVACUATE" not in y
    assert response["answer_raw"] == "Agent 1 will evacuate."

    steps = [
        row
        for row in tables["chain_step_table"]
        if row["answer_unit_id"] == response["answer_unit_id"]
    ]
    assert [row["reasoning_stage"] for row in steps] == [
        "framing",
        "narrowing",
        "decision",
    ]
    for row in steps:
        assert y[row["canonical_y_start"] : row["canonical_y_end"]] == row[
            "rendered_segment_text"
        ]

    signals = {
        row["signal_id"]: row
        for row in tables["low_level_signal_table"]
        if row["answer_unit_id"] == response["answer_unit_id"]
    }
    occurrences = [
        row
        for row in tables["signal_occurrence_table"]
        if row["answer_unit_id"] == response["answer_unit_id"]
    ]
    assert [signals[row["signal_id"]]["emergence_rank"] for row in occurrences] == [
        1,
        2,
        3,
    ]
    for occurrence in occurrences:
        signal = signals[occurrence["signal_id"]]
        assert y[
            occurrence["canonical_y_start"] : occurrence["canonical_y_end"]
        ] == signal["atom_text"]
        assert signal["rank_method"] == "canonical_chain_offset"
        assert signal["rank_score"] == 1.0

    edges = tables["direct_carryover_table"]
    same_decision = [
        row for row in edges if row["carryover_type"] == "direct_same_decision"
    ]
    cross_decision = [
        row for row in edges if row["carryover_type"] == "direct_cross_decision"
    ]
    assert len(same_decision) == 1
    assert same_decision[0]["source_answer_unit_id"].endswith("::T1")
    assert same_decision[0]["target_answer_unit_id"].endswith("::T2")
    assert len(cross_decision) == 1
    assert cross_decision[0]["source_answer_unit_id"] == (
        "agent-1-dp-1-tick-3::T1"
    )
    assert cross_decision[0]["target_answer_unit_id"] == (
        "agent-1-dp-2-tick-4::T3"
    )
    assert all("nested" not in str(row).lower() for row in edges)


def test_clustering_emits_separate_nonoperational_group_statuses() -> None:
    tables = _run(clustering=True)
    summaries = tables["cluster_model_summary_table"]
    group_ids = {row["comparison_group_id"] for row in summaries}
    assert len(group_ids) == 3
    assert all(row["answer_slot_id"] for row in summaries)
    assignments = tables["cluster_assignment_table"]
    assert len(assignments) == 7
    assert all(row["answer_unit_id"] for row in assignments)
    assert all(row["comparison_group_id"] in group_ids for row in assignments)
    assert all(row["cluster_id"] is None for row in assignments)
    assert tables["tick_summary_table"][0]["clustered_answer_count"] == 0
    choice_group = next(
        row["comparison_group_id"]
        for row in assignments
        if row["answer_slot_id"] == "evacuation_choice"
    )
    assert {
        row["comparison_group_id"]
        for row in assignments
        if row["answer_slot_id"] == "evacuation_choice"
    }.isdisjoint(
        {
            row["comparison_group_id"]
            for row in assignments
            if row["answer_slot_id"] == "evacuation_justification"
        }
    )


def test_historical_comparison_group_finalization(
    tmp_path,
    monkeypatch,
) -> None:
    payload = v2_payload()
    controls = {field: field == "routed_task_id" for field in CONTROL_FIELDS}
    cohort_plan = build_comparison_cohorts(
        build_comparability_index(payload), controls
    )
    decomposition = run_reflection_decomposition(
        payload,
        cohort_plan=cohort_plan,
        llm_options={
            "atomic_labeler": atomic_labeler,
            "highlevel_consolidator": highlevel_consolidator,
        },
    )
    review = build_clustering_review(
        run_id=payload["run_id"],
        numerical_rows=decomposition["numerical_vector_table"],
        decomposition_hash=decomposition_digest(decomposition),
    )
    assert review["status"] == "ready_to_finalize"
    tables = finalize_reflection_clustering(payload, decomposition, review)
    assert tables["cluster_model_summary_table"]
