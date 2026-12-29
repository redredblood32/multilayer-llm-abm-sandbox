"""End-to-end boundary test for routed contract variants of one answer slot.

One agent answers the same authored slot at two decision points, each routed
to a different outcome contract. The aggregate validator must accept the
pair, the collector must export the canonical Reflection file instead of
withholding it, and Reflection's comparability index must derive distinct
routed-task and action-space identities that keep the two observations in
separate comparison cohorts.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile


from reflection_engine.Reflection_engine_main import comparability_cohorts as cc
from reflection_engine.Reflection_engine_main import comparability_ingestion as ci

from simulation_engine.contracts.reflection_v2_contract import (
    REFLECTION_ENVELOPE_SCHEMA_VERSION,
    REFLECTION_INPUT_SCHEMA_VERSION,
    build_answer_slot_basis,
    canonical_json_sha256,
    load_vendored_contract_manifest,
    validate_reflection_signals_payload,
)
from simulation_engine.runtime.reflection_ingestion_collector import (
    ReflectionIngestionCollector,
)

RUN_ID = "routed-export-test"

def _routed_envelope(
    *,
    decision_point: int,
    context_digest: str,
    contract_options: list[dict],
    answer_key: str,
    answer_label: str,
    answer_raw: str,
) -> dict:
    manifest = load_vendored_contract_manifest()
    slot_basis = build_answer_slot_basis(
        authored_item_id="A1",
        text="Choose whether to evacuate.",
        source_occurrence=1,
        authored_subitem_ordinal=1,
        kind="question",
    )
    context_id = f"ctx_dp{decision_point}_tick1_{context_digest[:32]}"
    outcome_contract = {"mode": "catalogue", "options": contract_options}
    snapshot_identity = {"ABM": "a" * 64, "network": "b" * 64}
    return {
        "schema_version": REFLECTION_ENVELOPE_SCHEMA_VERSION,
        "contract_revision": manifest["current_simulation_producer_revision"],
        "run_id": RUN_ID,
        "agent": {
            "agent_id": "agent-4",
            "agent_type": "household",
            "profile_fingerprint": "d" * 64,
            "pathway_package_fingerprint": "e" * 64,
        },
        "decision": {
            "decision_context_id": context_id,
            "decision_context_basis_sha256": context_digest,
            "decision_point": decision_point,
            "tick": 1,
            "snapshot_fingerprint": canonical_json_sha256(snapshot_identity),
            "snapshot_identity": snapshot_identity,
            "memory_view": [],
            "memory_events": [],
            "surroundings": [],
            "tasks": [
                {
                    "task_id": "T1",
                    "task_ordinal": 1,
                    "answer_slot_id": (
                        "slot_" + slot_basis["basis_sha256"][:24]
                    ),
                    "answer_slot_basis": slot_basis,
                    "outcome_contract": outcome_contract,
                    "outcome_contract_sha256": canonical_json_sha256(
                        outcome_contract
                    ),
                    "kind": "question",
                    "title": "Evacuation choice",
                    "instruction": "Choose whether to evacuate.",
                    "status": "completed",
                    "answer": {
                        "key": answer_key,
                        "label": answer_label,
                        "raw": answer_raw,
                    },
                    "answer_ledger": [],
                    "profile_fingerprint": "d" * 64,
                    "profile_facts": [],
                    "pathway_package_fingerprint": "e" * 64,
                    "pathways": [],
                    "responder": {
                        "story": answer_raw,
                        "evidence_chain": [],
                        "reasoning_steps": [],
                    },
                }
            ],
        },
        "context_rows": {
            "grid_state_table": [
                {
                    "agent_id": "agent-4",
                    "decision_context_id": context_id,
                    "decision_point": decision_point,
                    "tick": 1,
                    "active_step": 1,
                    "cell_state": "yellow",
                }
            ],
            "agent_placement_table": [],
        },
    }


def _record(
    collector: ReflectionIngestionCollector,
    envelope: dict,
    step_id: str,
) -> dict:
    begun = collector.begin_agent_execution(
        agent_id=envelope["agent"]["agent_id"],
        decision_point=envelope["decision"]["decision_point"],
        tick=envelope["decision"]["tick"],
        step_id=step_id,
    )
    return collector.record_agent_execution(
        execution_token=begun["capture_token"],
        agent_id=envelope["agent"]["agent_id"],
        action_result={"reflection_decision": envelope, "results": []},
        decision_point=envelope["decision"]["decision_point"],
        tick=envelope["decision"]["tick"],
        step_id=step_id,
    )


def test_collector_exports_and_reflection_separates_routed_contract_variants():
    envelope_one = _routed_envelope(
        decision_point=1,
        context_digest="1" * 64,
        contract_options=[
            {"key": "WAIT", "label": "Wait"},
            {"key": "LEAVE", "label": "Leave"},
        ],
        answer_key="WAIT",
        answer_label="Wait",
        answer_raw="I will wait.",
    )
    envelope_two = _routed_envelope(
        decision_point=6,
        context_digest="6" * 64,
        contract_options=[
            {"key": "STAY", "label": "Stay"},
            {"key": "EVACUATE", "label": "Evacuate"},
        ],
        answer_key="EVACUATE",
        answer_label="Evacuate",
        answer_raw="I will evacuate.",
    )
    slot_id = envelope_one["decision"]["tasks"][0]["answer_slot_id"]
    assert envelope_two["decision"]["tasks"][0]["answer_slot_id"] == slot_id
    assert (
        envelope_one["decision"]["tasks"][0]["outcome_contract_sha256"]
        != envelope_two["decision"]["tasks"][0]["outcome_contract_sha256"]
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id=RUN_ID,
            write_incremental=False,
        )
        assert _record(collector, envelope_one, "agent-cycle-dp1")[
            "accepted"
        ] is True
        assert _record(collector, envelope_two, "agent-cycle-dp6")[
            "accepted"
        ] is True

        summary = collector.finalize(status="success")

        assert summary["saved_raw"] is True
        assert summary["saved_canonical"] is True
        assert summary["canonical_ready"] is True
        assert summary["canonical_withheld_reason"] == ""
        assert summary["accepted_envelope_count"] == 2
        assert summary["rejected_envelope_count"] == 0
        assert summary["decision_context_count"] == 2

        canonical_path = Path(summary["canonical_path"])
        raw_text = Path(summary["raw_path"]).read_text(encoding="utf-8")
        assert canonical_path.exists()
        assert "invalid_assembled_payload" not in raw_text
        assert "answer_slot_contract_drift" not in raw_text

        payload = validate_reflection_signals_payload(
            json.loads(canonical_path.read_text(encoding="utf-8"))
        )
        assert payload["schema_version"] == REFLECTION_INPUT_SCHEMA_VERSION

        decisions = payload["agents"][0]["decisions"]
        tasks = [decision["tasks"][0] for decision in decisions]
        assert len(tasks) == 2
        assert {task["answer_slot_id"] for task in tasks} == {slot_id}
        assert (
            tasks[0]["answer_slot_basis"]["basis_sha256"]
            == tasks[1]["answer_slot_basis"]["basis_sha256"]
        )
        assert (
            tasks[0]["outcome_contract_sha256"]
            != tasks[1]["outcome_contract_sha256"]
        )

        index = ci.build_comparability_index(payload)
        observations = [
            row
            for row in index["observations"]
            if row["source_answer_slot_id"] == slot_id
        ]
        assert len(observations) == 2
        assert {row["source_answer_slot_id"] for row in observations} == {
            slot_id
        }
        assert len({row["action_space_id"] for row in observations}) == 2
        assert len({row["routed_task_id"] for row in observations}) == 2

        default_cohorts = cc.build_comparison_cohorts(index)
        assert default_cohorts["counts"]["eligible_observation_count"] == 2
        default_membership = {
            row["observation_id"]: row["cohort_id"]
            for row in default_cohorts["observation_memberships"]
        }
        assert (
            len(
                {
                    default_membership[row["observation_id"]]
                    for row in observations
                }
            )
            == 2
        )

        # The same separation must hold when decision coordinates and colour
        # are controlled off, so only routed-task/action-space identity splits
        # the cohorts.
        routed_only = cc.build_comparison_cohorts(
            index,
            {
                "agent_type": True,
                "decision_point": False,
                "abm_colour": False,
                "contacted_before_decision": False,
                "routed_task_id": True,
                "action_space_id": True,
            },
        )
        routed_membership = {
            row["observation_id"]: row["cohort_id"]
            for row in routed_only["observation_memberships"]
        }
        assert (
            len(
                {
                    routed_membership[row["observation_id"]]
                    for row in observations
                }
            )
            == 2
        )
        assert routed_only["counts"]["cohort_count"] == 2


def test_incident_candidate_validates_with_routed_variants_intact(tmp_path):
    """Recreate the incident's one slot, three contracts and 60 observations."""
    collector = ReflectionIngestionCollector(
        repo_root=tmp_path, run_id=RUN_ID, write_incremental=False
    )
    for dp in range(1, 61):
        option = ("EVACUATE", "STAY", "WAIT")[dp % 3]
        envelope = _routed_envelope(
            decision_point=dp, context_digest=canonical_json_sha256([RUN_ID, dp]),
            contract_options=[
                {"key": option, "label": option.title()},
                {"key": "OTHER", "label": "Other"},
            ],
            answer_key=option, answer_label=option.title(), answer_raw=option.title(),
        )
        assert _record(collector, envelope, f"cycle-{dp}")["accepted"]
    summary = collector.finalize(status="success")
    assert summary["canonical_ready"] and summary["accepted_envelope_count"] == 60
    candidate = json.loads(Path(summary["canonical_path"]).read_text(encoding="utf-8"))

    payload = validate_reflection_signals_payload(candidate)

    slot_tasks: dict[str, list[dict]] = {}
    for agent in payload["agents"]:
        for decision in agent["decisions"]:
            for task in decision["tasks"]:
                slot_tasks.setdefault(task["answer_slot_id"], []).append(task)
    routed_slots = {
        slot: tasks
        for slot, tasks in slot_tasks.items()
        if len({task["outcome_contract_sha256"] for task in tasks}) > 1
    }
    assert len(routed_slots) == 1
    assert len(next(iter(routed_slots.values()))) == 60

    index = ci.build_comparability_index(payload)
    for slot, tasks in routed_slots.items():
        observations = [
            row
            for row in index["observations"]
            if row["source_answer_slot_id"] == slot
        ]
        assert len(observations) == len(tasks)
        assert len({row["routed_task_id"] for row in observations}) == 3
        assert len({row["action_space_id"] for row in observations}) == 3
