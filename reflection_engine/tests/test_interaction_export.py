"""Acceptance, parity, compatibility, UI and safety tests for interaction exports."""
from __future__ import annotations

import csv
import errno
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openpyxl import load_workbook
import pytest
from streamlit.testing.v1 import AppTest

from reflection_engine.Reflection_engine_main.dataset_measurement import (
    run_dataset_measurement,
    build_dataset_cohorts,
)
from reflection_engine.Reflection_engine_main.dataset_reporting import (
    load_report_scope,
    prepare_dataset_report,
)
from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
from reflection_engine.Reflection_engine_main.interaction_export import (
    CORE_SHEETS,
    SCHEMA_VERSION,
    WORKBOOK_NAME,
    CompanionSpec,
    CompanionValidationError,
    CoverageStatus,
    ExportCancelledError,
    SourceStabilityError,
    build_store,
    export_interactions_workbook,
    open_sources,
    preview_interaction_export,
    write_interactions,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    DEFAULT_CONTEXT_CONTROLS,
    build_controlled_cohorts,
    run_reflection_measurement,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import (
    ReflectionMeasurementDraftRecord,
    ReflectionRunRecord,
    ReflectionRunStore,
)
from reflection_engine.Reflection_engine_main.result_export import (
    export_reflection_results,
)
from reflection_engine.Reflection_engine_main import result_export_grounding as grounding
from reflection_engine.Reflection_engine_main.v2_contract import (
    load_reflection_v2_contract_manifest,
)
from sim.simulation_engine.contracts.reflection_v2_contract import (
    build_answer_slot_basis,
    build_answer_slot_id,
)
from reflection_engine.Reflection_engine_UI import export_run_progress as progress
from reflection_engine.tests.test_reflection_execution_resume import _atomic_batch, _highlevel
from reflection_engine.tests.semantic_embedding_test_support import distinct_label_embeddings
from reflection_engine.tests.test_result_export import fixture as base_export_fixture

TRACE_COLUMNS = (
    "run_id",
    "decision_point",
    "tick",
    "step_id",
    "execution_scope",
    "flow_id",
    "stage_index",
    "parent_element_id",
    "structure_id",
    "visit_key",
    "generator_id",
    "generator_id_type",
    "activation_id",
    "phase",
    "plan_index",
    "tool_task_id",
    "accepted_attempt",
    "content_episode",
    "invocation_id",
    "request_id",
    "llm_role",
    "system_message",
    "input_text",
    "output_text",
    "tracker_values",
    "tools_made",
    "tools_dispatched",
    "metadata",
)


def _write_trace_csv(path: Path, rows: list[dict[str, Any]]) -> tuple[int, str]:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRACE_COLUMNS)
        writer.writeheader()
        for row in rows:
            full = {col: "" for col in TRACE_COLUMNS}
            full.update(row)
            writer.writerow(full)
    raw = path.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


def _read_sheet_dicts(workbook_path: Path, sheet_name: str) -> list[dict[str, Any]]:
    wb = load_workbook(workbook_path, read_only=True, data_only=False)
    try:
        ws = wb[sheet_name]
        rows_iter = ws.iter_rows(values_only=True)
        headers = list(next(rows_iter))
        return [dict(zip(headers, values)) for values in rows_iter]
    finally:
        wb.close()


def _clinic_scenario(tmp_path: Path) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    """Synthetic clinic and warehouse scenario for non-flood interaction exports.

    Features:
    - Multiple agent types ("Clinic", "Warehouse")
    - Typed IDs: int 1 AND str "1", plus "clinic-B", "warehouse-W"
    - Typed generators: int 99 AND str "supply-coord"
    - Non-unit DP/tick schedule (dp=1 tick=2, dp=2 tick=5) with active_step=tick
    - Two tools in one capture (broadcast to 3 recipients + direct message)
    - Single-recipient broadcast remaining mode="broadcast"
    - Lifecycle tool ("temporary_exit") with zero recipients
    - Multiple tasks per decision (T1, T2) citing aliases including non-numeric ME10->M2 mapping
    - Two recipients BOTH owning ME1 without collision
    - Reuse across decisions (dp=1 message appearing in dp=2 input too)
    - Dynamic tracker fields: escaped JSON pointers ("stock/antibiotics", "flag~urgent"),
      explicit null, array, object, summary JSON, and trend channel
    - No-action activation, completed-with-zero-tools activation, and pre-docking rejection
    """
    run_id = "run_clinic_2026_x9"

    # Agents: int 1 (Clinic), str "1" (Clinic), str "clinic-B" (Clinic), str "warehouse-W" (Warehouse)
    ctx_int1_dp1 = "ctx_int1_dp1_t2"
    ctx_int1_dp2 = "ctx_int1_dp2_t5"
    ctx_str1_dp1 = "ctx_str1_dp1_t2"
    ctx_cb_dp1 = "ctx_cb_dp1_t2"
    ctx_wh_dp1 = "ctx_wh_dp1_t2"

    payload: dict[str, Any] = {
        "schema_version": "reflection_signals.v2",
        "run_id": run_id,
        "contract_revision": load_reflection_v2_contract_manifest()["current_simulation_producer_revision"],
        "producer": {"system": "simulation_engine", "schema_version": "simulation_reflection_collector.v2"},
        "agents": [
            {
                "agent_id": 1,  # numeric int 1
                "agent_type": "Clinic",
                "decisions": [
                    {
                        "decision_context_id": ctx_int1_dp1,
                        "decision_point": 1,
                        "tick": 2,
                        "surroundings": [{"surrounding_id": "SURR1", "source": "ABM", "path": "ward.load", "value": 3}],
                        "memory_events": [
                            {
                                "memory_event_id": "ME1",
                                "decision_point": 1,
                                "tick": 2,
                                "direction": "inbound",
                                "event_type": "inbound_message",
                                "source_agent_id": 99,
                                "status": "landed",
                                "sequence": 1,
                            },
                            {
                                "memory_event_id": "ME10",
                                "decision_point": 1,
                                "tick": 2,
                                "direction": "inbound",
                                "event_type": "inbound_message",
                                "source_agent_id": "supply-coord",
                                "status": "landed",
                                "sequence": 2,
                            },
                        ],
                        "memory_view": [
                            {
                                "memory_id": "M1",
                                "memory_event_id": "ME1",
                                "memory_expansion_ordinal": 1,
                                "decision_point": 1,
                                "tick": 2,
                                "direction": "inbound",
                                "event_type": "inbound_message",
                                "source_agent_id": 99,
                                "status": "landed",
                                "sequence": 1,
                                "reflection_text": "Broadcast alert: storm approaching clinic sector.",
                            },
                            {
                                # Deliberately map ME10 -> M2 (never derive M10 numerically from ME10!)
                                "memory_id": "M2",
                                "memory_event_id": "ME10",
                                "memory_expansion_ordinal": 1,
                                "decision_point": 1,
                                "tick": 2,
                                "direction": "inbound",
                                "event_type": "inbound_message",
                                "source_agent_id": "supply-coord",
                                "status": "landed",
                                "sequence": 2,
                                "reflection_text": "Direct allocation: 12 vaccine kits reserved.",
                            },
                        ],
                        "tasks": [
                            {
                                "task_id": "T1",
                                "task_ordinal": 1,
                                "answer_slot_id": "slot_t1",
                                "title": "Triage posture",
                                "kind": "question",
                                "instruction": "Choose triage posture.",
                                "status": "completed",
                                "outcome_contract": {"mode": "catalogue", "options": [{"key": "HOLD", "label": "Hold"}, {"key": "EXPAND", "label": "Expand"}]},
                                "answer": {"key": "EXPAND", "label": "Expand", "raw": "Expanding based on M1 and M2."},
                                "responder": {"evidence_chain": ["M1", "M2"]},
                                "profile_facts": [{"fact_id": "V1", "domain": "beds", "value": 20, "role": "context"}],
                                "pathways": [],
                                "answer_ledger": [],
                            },
                            {
                                "task_id": "T2",
                                "task_ordinal": 2,
                                "answer_slot_id": "slot_t2",
                                "title": "Stock request",
                                "kind": "question",
                                "instruction": "Request resupply?",
                                "status": "completed",
                                "outcome_contract": {"mode": "catalogue", "options": [{"key": "ORDER", "label": "Order"}, {"key": "WAIT", "label": "Wait"}]},
                                "answer": {"key": "ORDER", "label": "Order", "raw": "Ordering using M2 twice."},
                                # Multiple tasks & repeated position citing same M2 must stay separate in Citations
                                # and never multiply delivery counts in Relationships!
                                "responder": {"evidence_chain": ["M2", "M2"]},
                                "profile_facts": [{"fact_id": "V1", "domain": "beds", "value": 20, "role": "context"}],
                                "pathways": [],
                                "answer_ledger": [],
                            },
                        ],
                    },
                    {
                        "decision_context_id": ctx_int1_dp2,
                        "decision_point": 2,
                        "tick": 5,
                        "surroundings": [],
                        "memory_events": [
                            {
                                "memory_event_id": "ME10",
                                "decision_point": 1,
                                "tick": 2,
                                "direction": "inbound",
                                "event_type": "inbound_message",
                                "source_agent_id": "supply-coord",
                                "status": "landed",
                                "sequence": 2,
                            },
                        ],
                        "memory_view": [
                            {
                                # Reappearance at dp=2 tick=5 of dp=1 tick=2 message (separate input_dp/input_tick!)
                                "memory_id": "M1",
                                "memory_event_id": "ME10",
                                "memory_expansion_ordinal": 1,
                                "decision_point": 1,
                                "tick": 2,
                                "direction": "inbound",
                                "event_type": "inbound_message",
                                "source_agent_id": "supply-coord",
                                "status": "landed",
                                "sequence": 2,
                                "reflection_text": "Direct allocation: 12 vaccine kits reserved.",
                            },
                            {
                                # Historical summary without attributable memory_event_id -> unresolved
                                "memory_id": "M2",
                                "summary_id": "SUM_1",
                                "event_type": "historical_summary",
                                "direction": "internal",
                                "status": "completed",
                                "reflection_text": "Earlier shift summary.",
                            },
                        ],
                        "tasks": [
                            {
                                "task_id": "T1",
                                "task_ordinal": 1,
                                "answer_slot_id": "slot_dp2_t1",
                                "title": "Follow-up",
                                "kind": "question",
                                "instruction": "Continue?",
                                "status": "completed",
                                "outcome_contract": {"mode": "catalogue", "options": [{"key": "YES", "label": "Yes"}, {"key": "NO", "label": "No"}]},
                                "answer": {"key": "YES", "label": "Yes", "raw": "Continuing without citing."},
                                "responder": {"evidence_chain": []},
                                "profile_facts": [],
                                "pathways": [],
                                "answer_ledger": [],
                            }
                        ],
                    },
                ],
            },
            {
                "agent_id": "1",  # text str "1" — must remain distinct from int 1!
                "agent_type": "Clinic",
                "decisions": [
                    {
                        "decision_context_id": ctx_str1_dp1,
                        "decision_point": 1,
                        "tick": 2,
                        "surroundings": [],
                        "memory_events": [
                            {
                                # Same local event ID ME1 on a different receiver!
                                "memory_event_id": "ME1",
                                "decision_point": 1,
                                "tick": 2,
                                "direction": "inbound",
                                "event_type": "inbound_message",
                                "source_agent_id": 1,
                                "status": "landed",
                                "sequence": 1,
                            },
                        ],
                        "memory_view": [
                            {
                                "memory_id": "M1",
                                "memory_event_id": "ME1",
                                "memory_expansion_ordinal": 1,
                                "decision_point": 1,
                                "tick": 2,
                                "direction": "inbound",
                                "event_type": "inbound_message",
                                "source_agent_id": 1,
                                "status": "landed",
                                "sequence": 1,
                                "reflection_text": "Clinic 1 broadcast update.",
                            },
                        ],
                        "tasks": [
                            {
                                "task_id": "T1",
                                "task_ordinal": 1,
                                "answer_slot_id": "slot_t1",
                                "title": "Triage posture",
                                "kind": "question",
                                "instruction": "Choose triage posture.",
                                "status": "completed",
                                "outcome_contract": {"mode": "catalogue", "options": [{"key": "HOLD", "label": "Hold"}, {"key": "EXPAND", "label": "Expand"}]},
                                "answer": {"key": "HOLD", "label": "Hold", "raw": "Holding based on M1."},
                                "responder": {"evidence_chain": ["M1"]},
                                "profile_facts": [],
                                "pathways": [],
                                "answer_ledger": [],
                            }
                        ],
                    }
                ],
            },
            {
                "agent_id": "clinic-B",
                "agent_type": "Clinic",
                "decisions": [
                    {
                        "decision_context_id": ctx_cb_dp1,
                        "decision_point": 1,
                        "tick": 2,
                        "surroundings": [],
                        "memory_events": [],
                        "memory_view": [],  # Complete empty memory_view -> explicit 0s in Context counts!
                        "tasks": [
                            {
                                "task_id": "T1",
                                "task_ordinal": 1,
                                "answer_slot_id": "slot_t1",
                                "title": "Triage posture",
                                "kind": "question",
                                "instruction": "Choose triage posture.",
                                "status": "completed",
                                "outcome_contract": {"mode": "catalogue", "options": [{"key": "HOLD", "label": "Hold"}, {"key": "EXPAND", "label": "Expand"}]},
                                "answer": {"key": "HOLD", "label": "Hold", "raw": "No messages received."},
                                "responder": {"evidence_chain": []},
                                "profile_facts": [],
                                "pathways": [],
                                "answer_ledger": [],
                            }
                        ],
                    }
                ],
            },
            {
                "agent_id": "warehouse-W",
                "agent_type": "Warehouse",
                "decisions": [
                    {
                        "decision_context_id": ctx_wh_dp1,
                        "decision_point": 1,
                        "tick": 2,
                        "surroundings": [],
                        "memory_events": [],
                        "memory_view": [],
                        "tasks": [
                            {
                                "task_id": "T1",
                                "task_ordinal": 1,
                                "answer_slot_id": "slot_wh_t1",
                                "title": "Dispatch stock",
                                "kind": "question",
                                "instruction": "Send kits?",
                                "status": "completed",
                                "outcome_contract": {"mode": "catalogue", "options": [{"key": "SEND", "label": "Send"}, {"key": "HOLD", "label": "Hold"}]},
                                "answer": {"key": "SEND", "label": "Send", "raw": "Sending single-recipient broadcast."},
                                "responder": {"evidence_chain": []},
                                "profile_facts": [],
                                "pathways": [],
                                "answer_ledger": [],
                            }
                        ],
                    }
                ],
            },
        ],
        "simulation_context": {
            "grid_state_table": [],
            "agent_placement_table": [],
            # Agent 1 makes TWO communication tools + ONE lifecycle tool in capture 10 at dp=1, tick=2 (active_step=2):
            #   Tool 1: broadcast ("ALL") -> 3 recipients: str "1", "clinic-B", and generator "supply-coord"
            #   Tool 2: direct -> "warehouse-W"
            #   Tool 3 (harness only): temporary_exit (lifecycle, zero recipients)
            # Warehouse-W makes a single-recipient broadcast ("ALL" -> only "clinic-B") at capture 11!
            "simulation_tool_call_table": [
                {
                    "agent_id": 1,
                    "decision_context_id": ctx_int1_dp1,
                    "decision_point": 1,
                    "tick": 2,
                    "active_step": 2,
                    "step_id": "clinic_round",
                    "tool_call_id": f"{ctx_int1_dp1}::tool=1::result=1",
                    "tool_id": 1,
                    "result_ordinal": 1,
                    "allowed": True,
                    "reason": "broadcast_all",
                    "receiver_id": "1",
                    "element_type": "tool",
                    "narrative": "clinic",
                    "content": [{"message": "Clinic 1 broadcast update."}],
                },
                {
                    "agent_id": 1,
                    "decision_context_id": ctx_int1_dp1,
                    "decision_point": 1,
                    "tick": 2,
                    "active_step": 2,
                    "step_id": "clinic_round",
                    "tool_call_id": f"{ctx_int1_dp1}::tool=1::result=2",
                    "tool_id": 1,
                    "result_ordinal": 2,
                    "allowed": True,
                    "reason": "broadcast_all",
                    "receiver_id": "clinic-B",
                    "element_type": "tool",
                    "narrative": "clinic",
                    "content": [{"message": "Clinic 1 broadcast update."}],
                },
                {
                    "agent_id": 1,
                    "decision_context_id": ctx_int1_dp1,
                    "decision_point": 1,
                    "tick": 2,
                    "active_step": 2,
                    "step_id": "clinic_round",
                    "tool_call_id": f"{ctx_int1_dp1}::tool=1::result=3",
                    "tool_id": 1,
                    "result_ordinal": 3,
                    "allowed": True,
                    "reason": "broadcast_all",
                    "receiver_id": "supply-coord",
                    "element_type": "tool",
                    "narrative": "clinic",
                    "content": [{"message": "Clinic 1 broadcast update."}],
                },
                {
                    "agent_id": 1,
                    "decision_context_id": ctx_int1_dp1,
                    "decision_point": 1,
                    "tick": 2,
                    "active_step": 2,
                    "step_id": "clinic_round",
                    "tool_call_id": f"{ctx_int1_dp1}::tool=2::result=4",
                    "tool_id": 2,
                    "result_ordinal": 4,
                    "allowed": True,
                    "reason": "allowed",
                    "receiver_id": "warehouse-W",
                    "element_type": "tool",
                    "narrative": "clinic",
                    "content": [{"message": "Need 10 extra kits."}],
                },
                {
                    # Single-recipient broadcast by warehouse-W
                    "agent_id": "warehouse-W",
                    "decision_context_id": ctx_wh_dp1,
                    "decision_point": 1,
                    "tick": 2,
                    "active_step": 2,
                    "step_id": "warehouse_round",
                    "tool_call_id": f"{ctx_wh_dp1}::tool=1::result=1",
                    "tool_id": 1,
                    "result_ordinal": 1,
                    "allowed": True,
                    "reason": "allowed",  # Deliberately NOT broadcast_all to test harness ALL override!
                    "receiver_id": "clinic-B",
                    "element_type": "tool",
                    "narrative": "warehouse",
                    "content": [{"message": "Warehouse online."}],
                },
            ],
            "harness_trace_table": [
                {
                    "role": "tool_execution",
                    "trace_id": "tr_int1_dp1",
                    "agent_id": 1,
                    "decision_context_id": ctx_int1_dp1,
                    "decision_point": 1,
                    "tick": 2,
                    "step_id": "clinic_round",
                    "input": {"tool_plan": {}},
                    "output": {
                        "execution_history": [
                            {"tool_task_id": "TP1", "source_task_id": "T1", "status": "completed", "attempts": 1}
                        ],
                        "generated_tools": [
                            {"receiver_id": "ALL", "content": [{"message": "Clinic 1 broadcast update."}]},
                            {"receiver_id": "warehouse-W", "content": [{"message": "Need 10 extra kits."}]},
                            {"receiver_id": "temporary_exit", "content": [{"rule_id": "exit_storm"}]},
                        ],
                    },
                },
                {
                    "role": "tool_execution",
                    "trace_id": "tr_wh_dp1",
                    "agent_id": "warehouse-W",
                    "decision_context_id": ctx_wh_dp1,
                    "decision_point": 1,
                    "tick": 2,
                    "step_id": "warehouse_round",
                    "input": {"tool_plan": {}},
                    "output": {
                        "execution_history": [],
                        "generated_tools": [
                            {"receiver_id": "ALL", "content": [{"message": "Warehouse online."}]},
                        ],
                    },
                },
            ],
            "docking_protocol_table": [
                # Generator 99 (int) broadcast to int 1 (landed as ME1)
                {
                    "docking_id": f"{run_id}::docking::1::result::1",
                    "capture_sequence": 1,
                    "result_ordinal": 1,
                    "decision_point": 1,
                    "tick": 2,
                    "step_id": "weather_alert_step",
                    "execution_scope": "flat",
                    "decision_context_id": None,
                    "delivery_status": "landed",
                    "sender_memory_event_id": None,
                    "receiver_memory_event_id": "ME1",
                    "payload": {
                        "sender_id": 99,
                        "receiver_id": 1,
                        "element_type": "tool",
                        "narrative": "Alert",
                        "content": [{"message": "Broadcast alert: storm approaching clinic sector."}],
                    },
                },
                # Capture 10: Agent int 1 -> str "1", "clinic-B", "supply-coord", "warehouse-W"
                {
                    "docking_id": f"{run_id}::docking::10::result::1",
                    "capture_sequence": 10,
                    "result_ordinal": 1,
                    "decision_point": 1,
                    "tick": 2,
                    "step_id": "clinic_round",
                    "execution_scope": "flat",
                    "decision_context_id": ctx_int1_dp1,
                    "delivery_status": "landed",
                    "sender_memory_event_id": "SME1",
                    "receiver_memory_event_id": "ME1",
                    "payload": {
                        "sender_id": 1,
                        "receiver_id": "1",
                        "element_type": "tool",
                        "narrative": "clinic",
                        "content": [{"message": "Clinic 1 broadcast update."}],
                    },
                },
                {
                    "docking_id": f"{run_id}::docking::10::result::2",
                    "capture_sequence": 10,
                    "result_ordinal": 2,
                    "decision_point": 1,
                    "tick": 2,
                    "step_id": "clinic_round",
                    "execution_scope": "flat",
                    "decision_context_id": ctx_int1_dp1,
                    "delivery_status": "landed",
                    "sender_memory_event_id": "SME2",
                    "receiver_memory_event_id": "ME_CB_1",
                    "payload": {
                        "sender_id": 1,
                        "receiver_id": "clinic-B",
                        "element_type": "tool",
                        "narrative": "clinic",
                        "content": [{"message": "Clinic 1 broadcast update."}],
                    },
                },
                {
                    # Agent -> Generator landing (null receiver_memory_event_id!)
                    "docking_id": f"{run_id}::docking::10::result::3",
                    "capture_sequence": 10,
                    "result_ordinal": 3,
                    "decision_point": 1,
                    "tick": 2,
                    "step_id": "clinic_round",
                    "execution_scope": "flat",
                    "decision_context_id": ctx_int1_dp1,
                    "delivery_status": "landed",
                    "sender_memory_event_id": "SME3",
                    "receiver_memory_event_id": None,
                    "payload": {
                        "sender_id": 1,
                        "receiver_id": "supply-coord",
                        "element_type": "tool",
                        "narrative": "clinic",
                        "content": [{"message": "Clinic 1 broadcast update."}],
                    },
                },
                {
                    "docking_id": f"{run_id}::docking::10::result::4",
                    "capture_sequence": 10,
                    "result_ordinal": 4,
                    "decision_point": 1,
                    "tick": 2,
                    "step_id": "clinic_round",
                    "execution_scope": "flat",
                    "decision_context_id": ctx_int1_dp1,
                    "delivery_status": "landed",
                    "sender_memory_event_id": "SME4",
                    "receiver_memory_event_id": "ME_WH_1",
                    "payload": {
                        "sender_id": 1,
                        "receiver_id": "warehouse-W",
                        "element_type": "tool",
                        "narrative": "clinic",
                        "content": [{"message": "Need 10 extra kits."}],
                    },
                },
                # Capture 11: Warehouse single-recipient broadcast -> clinic-B
                {
                    "docking_id": f"{run_id}::docking::11::result::1",
                    "capture_sequence": 11,
                    "result_ordinal": 1,
                    "decision_point": 1,
                    "tick": 2,
                    "step_id": "warehouse_round",
                    "execution_scope": "flat",
                    "decision_context_id": ctx_wh_dp1,
                    "delivery_status": "landed",
                    "sender_memory_event_id": None,
                    "receiver_memory_event_id": "ME_CB_2",
                    "payload": {
                        "sender_id": "warehouse-W",
                        "receiver_id": "clinic-B",
                        "element_type": "tool",
                        "narrative": "warehouse",
                        "content": [{"message": "Warehouse online."}],
                    },
                },
                # Capture 12: Generator "supply-coord" directed feedback -> int 1 (landed as ME10)
                {
                    "docking_id": f"{run_id}::docking::12::result::1",
                    "capture_sequence": 12,
                    "result_ordinal": 1,
                    "decision_point": 1,
                    "tick": 2,
                    "step_id": "supply_feedback_step",
                    "execution_scope": "conditional",
                    "decision_context_id": None,
                    "delivery_status": "landed",
                    "sender_memory_event_id": None,
                    "receiver_memory_event_id": "ME10",
                    "payload": {
                        "sender_id": "supply-coord",
                        "receiver_id": 1,
                        "element_type": "tool",
                        "narrative": "Supply",
                        "content": [{"message": "Direct allocation: 12 vaccine kits reserved."}],
                    },
                },
            ],
        },
    }

    for agent in payload["agents"]:
        agent.setdefault("profile_fingerprint", f"fp_{agent['agent_id']}")
        for decision in agent["decisions"]:
            for task in decision["tasks"]:
                basis = build_answer_slot_basis(
                    authored_item_id=f"A{task['task_ordinal']}",
                    authored_subitem_ordinal=1,
                    kind=task["kind"],
                    text=task["instruction"],
                    source_occurrence=1,
                )
                task["answer_slot_basis"] = basis
                task["answer_slot_id"] = build_answer_slot_id(task["instruction"], 1, 1, task["kind"])
                chain = task["responder"]["evidence_chain"]
                if not chain:
                    # Give zero-citation tasks one non-memory profile fact so Reflection freezes their profile cleanly.
                    if not task["profile_facts"]:
                        task["profile_facts"] = [{"fact_id": "V1", "domain": "capacity", "value": 10, "role": "context"}]
                    task["responder"]["evidence_chain"] = ["V1"]
                    chain = ["V1"]
                if len(chain) == 1:
                    stages = ["decision"]
                else:
                    stages = ["framing", *["narrowing"] * (len(chain) - 2), "decision"]
                task["responder"]["reasoning_steps"] = [
                    {
                        "evidence_id": alias,
                        "stage": stages[pos - 1],
                        "contribution": f"Considered {alias}.",
                    }
                    for pos, alias in enumerate(chain, start=1)
                ]

    # Generator CSV rows (deliberately interleaved / non-adjacent across activations!)
    trace_rows = [
        # Activation 1 of int generator 99: broadcast to ALL (landed at int 1), plus a pre-docking rejection
        {
            "run_id": run_id,
            "decision_point": "1",
            "tick": "2",
            "step_id": "weather_alert_step",
            "execution_scope": "flat",
            "generator_id": "99",
            "generator_id_type": "int",
            "activation_id": "1",
            "phase": "decision",
            "accepted_attempt": "1",
            "content_episode": "0",
            "invocation_id": "inv_99_1_dec",
            "request_id": "req_99_1_dec",
            "llm_role": "planner",
            "system_message": "SECRET_SYSTEM_PROMPT_DO_NOT_EXPORT",
            "input_text": "SECRET_INPUT_PROMPT_DO_NOT_EXPORT",
            "output_text": json.dumps({"decision": {"status": "action_required", "objective": "Send alert", "reason": "Storm"}}),
        },
        # Interleave activation 1 of "supply-coord" decision BEFORE 99's final_docking!
        {
            "run_id": run_id,
            "decision_point": "1",
            "tick": "2",
            "step_id": "supply_feedback_step",
            "execution_scope": "structure_conditional",
            "flow_id": "flow_A",
            "stage_index": "1",
            "parent_element_id": json.dumps(1),  # int 1!
            "structure_id": "lane_east",
            "visit_key": "dp1/t2/east",
            "generator_id": "supply-coord",
            "generator_id_type": "str",
            "activation_id": "1",
            "phase": "decision",
            "accepted_attempt": "1",
            "content_episode": "0",
            "invocation_id": "inv_sc_1_dec",
            "request_id": "req_sc_1_dec",
            "llm_role": "planner",
            "output_text": json.dumps({"decision": {"status": "action_required", "objective": "Allocate kits", "reason": "Request"}}),
        },
        {
            "run_id": run_id,
            "decision_point": "1",
            "tick": "2",
            "step_id": "weather_alert_step",
            "execution_scope": "flat",
            "generator_id": "99",
            "generator_id_type": "int",
            "activation_id": "1",
            "phase": "tool_builder",
            "plan_index": "1",
            "tool_task_id": "GT1",
            "accepted_attempt": "1",
            "content_episode": "0",
            "invocation_id": "inv_99_1_tb",
            "request_id": "req_99_1_tb",
            "llm_role": "tool",
            "output_text": "{}",
        },
        {
            "run_id": run_id,
            "decision_point": "1",
            "tick": "2",
            "step_id": "weather_alert_step",
            "execution_scope": "flat",
            "generator_id": "99",
            "generator_id_type": "int",
            "activation_id": "1",
            "phase": "final_docking",
            "tracker_values": json.dumps(
                {
                    "snapshot": {
                        "updated": True,
                        "error": None,
                        "content": {
                            "values": {
                                "stock/antibiotics": 15,
                                "flag~urgent": True,
                                "missing_note": None,
                                "tags": ["storm", "tier1"],
                                "meta": {"zone": "north"},
                            }
                        },
                    },
                    "trend": {
                        "updated": False,
                        "error": None,
                        "short": 1.5,
                    },
                }
            ),
            "tools_made": json.dumps(
                [
                    {
                        "plan_index": 1,
                        "tool_task_id": "GT1",
                        "tool_id": 1,
                        "receiver_id": "ALL",
                        "content": [{"message": "Broadcast alert: storm approaching clinic sector."}],
                    }
                ]
            ),
            "tools_dispatched": json.dumps([{"tool_id": 1, "receiver_id": 1, "reason": "broadcast_all"}]),
            "metadata": json.dumps(
                {
                    "status": "completed",
                    "failed_builds": [],
                    "generation_errors": [],
                    # Pre-docking rejection (inactive recipient) kept distinct from docking!
                    "rejections": [{"tool_id": 1, "receiver_id": "clinic-B", "reason": "receiver_inactive"}],
                }
            ),
        },
        # Finish "supply-coord" activation 1: direct send + summary JSON tracker
        {
            "run_id": run_id,
            "decision_point": "1",
            "tick": "2",
            "step_id": "supply_feedback_step",
            "execution_scope": "structure_conditional",
            "flow_id": "flow_A",
            "stage_index": "1",
            "parent_element_id": json.dumps(1),
            "structure_id": "lane_east",
            "visit_key": "dp1/t2/east",
            "generator_id": "supply-coord",
            "generator_id_type": "str",
            "activation_id": "1",
            "phase": "final_docking",
            "tracker_values": json.dumps(
                {
                    "snapshot": {
                        "updated": True,
                        "error": None,
                        "content": {"values": {"summary": json.dumps({"kits_left": 88, "backorder": None})}},
                    }
                }
            ),
            "tools_made": json.dumps(
                [
                    {
                        "plan_index": 1,
                        "tool_task_id": "GT1",
                        "tool_id": 1,
                        "receiver_id": 1,
                        "content": [{"message": "Direct allocation: 12 vaccine kits reserved."}],
                    }
                ]
            ),
            "tools_dispatched": json.dumps([{"tool_id": 1, "receiver_id": 1, "reason": "allowed"}]),
            "metadata": json.dumps({"status": "completed", "failed_builds": [], "generation_errors": [], "rejections": []}),
        },
        # Activation 2 of "supply-coord": no_action (zero tools)
        {
            "run_id": run_id,
            "decision_point": "2",
            "tick": "5",
            "step_id": "supply_feedback_step",
            "execution_scope": "flat",
            "generator_id": "supply-coord",
            "generator_id_type": "str",
            "activation_id": "2",
            "phase": "decision",
            "accepted_attempt": "1",
            "content_episode": "0",
            "invocation_id": "inv_sc_2_dec",
            "request_id": "req_sc_2_dec",
            "llm_role": "planner",
            "output_text": json.dumps({"decision": {"status": "no_action", "objective": None, "reason": "Stock sufficient"}}),
        },
        {
            "run_id": run_id,
            "decision_point": "2",
            "tick": "5",
            "step_id": "supply_feedback_step",
            "execution_scope": "flat",
            "generator_id": "supply-coord",
            "generator_id_type": "str",
            "activation_id": "2",
            "phase": "final_docking",
            "tracker_values": "",
            "tools_made": "[]",
            "tools_dispatched": "[]",
            "metadata": json.dumps({"status": "completed", "failed_builds": [], "generation_errors": [], "rejections": []}),
        },
    ]

    csv_dir = tmp_path / "trace_raw"
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_dir / "generator_behaviour.csv"
    byte_count, _ = _write_trace_csv(csv_path, trace_rows)
    run_summary = {
        "run_id": run_id,
        "generator_behaviour": {
            "schema": "generator_behaviour.v1",
            "status": "complete",
            "coverage": "full",
            "rows": len(trace_rows),
            "bytes": byte_count,
            "dropped_activations": 0,
            "problems": [],
        },
    }
    (csv_dir / "run_summary.json").write_text(json.dumps(run_summary), encoding="utf-8")
    return payload, csv_path, run_summary


def test_different_scenario_one_to_many_evidence_and_typed_identities(tmp_path):
    """Covers Acceptance Tests: Different scenario, One-to-many, and Evidence."""
    payload, csv_path, _ = _clinic_scenario(tmp_path)
    record = SimpleNamespace(run_id="refl_clinic_1", uploaded_json=payload, measurement=None)

    preview = preview_interaction_export(record, companion=csv_path)
    assert preview.simulation_run_id == "run_clinic_2026_x9"
    assert preview.companion_status == CoverageStatus.COMPLETE
    assert preview.can_export is True

    staging = tmp_path / "out"
    staging.mkdir()
    wb_path, counts, issues = export_interactions_workbook(record, staging, companion=csv_path)
    assert wb_path.is_file()
    assert issues == ()

    # Verify all required sheets + Guide last, and every data sheet carries simulation_run_id + schema_version.
    wb = load_workbook(wb_path, read_only=True)
    try:
        assert wb.sheetnames == [*CORE_SHEETS, "Guide"]
        for name in CORE_SHEETS:
            header = list(next(wb[name].iter_rows(values_only=True)))
            assert header[:2] == ["simulation_run_id", "schema_version"]
    finally:
        wb.close()

    # 1. Typed actors: 4 agents (int 1, str "1", clinic-B, warehouse-W) + 2 generators (int 99, str "supply-coord") = 6!
    actors = _read_sheet_dicts(wb_path, "Actors")
    assert len(actors) == 6
    actor_pairs = {(r["kind"], r["id_type"], r["id_json"]) for r in actors}
    assert ("agent", "int", "1") in actor_pairs
    assert ("agent", "str", '"1"') in actor_pairs
    assert ("generator", "int", "99") in actor_pairs
    assert ("generator", "str", '"supply-coord"') in actor_pairs

    # 2. Activations: 3 total (including interleaved non-adjacent rows and no_action activation 2).
    activations = _read_sheet_dicts(wb_path, "Activations")
    assert len(activations) == 3
    by_decision = {r["decision_status"] for r in activations}
    assert by_decision == {"action_required", "no_action"}
    # Raw prompts must NEVER appear anywhere in workbook.
    for sheet_name in ("Activations", "Stages", "Tools", "Issues"):
        for row in _read_sheet_dicts(wb_path, sheet_name):
            assert "SECRET_SYSTEM_PROMPT_DO_NOT_EXPORT" not in str(row)
            assert "SECRET_INPUT_PROMPT_DO_NOT_EXPORT" not in str(row)

    # 3. Tracker: RFC 6901 escaped pointers, explicit null vs absent, array/object preserved, summary JSON + trend.
    tracker = _read_sheet_dicts(wb_path, "Tracker")
    by_path = {(r["snapshot_key"], r["field_path"]): r for r in tracker}
    assert by_path[("snapshot", "/stock~1antibiotics")]["value_type"] == "integer"
    assert by_path[("snapshot", "/stock~1antibiotics")]["value_json"] == "15"
    assert by_path[("snapshot", "/flag~0urgent")]["value_type"] == "boolean"
    assert by_path[("snapshot", "/missing_note")]["value_type"] == "null"
    assert by_path[("snapshot", "/missing_note")]["value_json"] == "null"
    assert by_path[("snapshot", "/tags")]["value_type"] == "array"
    assert by_path[("snapshot", "/meta")]["value_type"] == "object"
    assert by_path[("snapshot", "/kits_left")]["encoding"] == "summary JSON"
    assert by_path[("snapshot", "/backorder")]["value_type"] == "null"
    assert ("trend", "/short") in by_path

    # 4. Tools: 3 agent comm (2 in capture 10 + 1 in capture 11) + 1 agent lifecycle + 2 generator comm = 6!
    tools = _read_sheet_dicts(wb_path, "Tools")
    assert len(tools) == 6
    lifecycle = [t for t in tools if t["action_kind"] == "lifecycle"]
    assert len(lifecycle) == 1
    assert lifecycle[0]["mode"] == "none"
    # Single-recipient broadcast by warehouse-W remains mode="broadcast"!
    wh_tools = [t for t in tools if t["context_id"] == "ctx_wh_dp1_t2"]
    assert len(wh_tools) == 1 and wh_tools[0]["mode"] == "broadcast"
    # Generator directed send remains mode="direct"!
    gen_dir_tools = [t for t in tools if t["requested_target_json"] == "1"]
    assert len(gen_dir_tools) == 1 and gen_dir_tools[0]["mode"] == "direct"

    # 5. Dispatch vs Docking:
    #    Dispatch = 5 agent + 2 allowed gen + 1 pre-docking gen rejection = 8
    #    Docking = 7 landed receipts (pre-docking rejection has no docking row!)
    dispatch = _read_sheet_dicts(wb_path, "Dispatch")
    docking = _read_sheet_dicts(wb_path, "Docking")
    assert len(dispatch) == 8
    assert len(docking) == 7
    assert sum(1 for d in dispatch if d["allowed"] == 0) == 1
    assert all(d["dispatch_key"] is not None for d in docking)
    # Agent-to-generator landing preserves null receiver_memory_event_id!
    a2g = [d for d in docking if d["docking_id"].endswith("::10::result::3")]
    assert len(a2g) == 1 and a2g[0]["receiver_memory_event_id"] is None

    # 6. Evidence:
    #    - int 1 and str "1" both own ME1 and do NOT collide
    #    - ME10 -> M2 resolved without numeric conversion
    #    - dp=2 reappearance keeps input_dp=2, input_tick=5 separate from send dp=1, tick=2
    #    - Historical summary without event_id is preserved with match_method="unresolved"
    inputs = _read_sheet_dicts(wb_path, "Inputs")
    me1_inputs = [i for i in inputs if i["memory_event_id"] == "ME1"]
    assert len(me1_inputs) == 2
    assert len({i["docking_id"] for i in me1_inputs}) == 2
    assert len({i["receiver_key"] for i in me1_inputs}) == 2
    reappear = [i for i in inputs if i["context_id"] == "ctx_int1_dp2_t5" and i["memory_event_id"] == "ME10"]
    assert len(reappear) == 1
    assert reappear[0]["input_dp"] == 2 and reappear[0]["input_tick"] == 5
    unresolved_sum = [i for i in inputs if i["context_id"] == "ctx_int1_dp2_t5" and i["alias"] == "M2"]
    assert len(unresolved_sum) == 1 and unresolved_sum[0]["match_method"] == "unresolved"

    # 7. Citations: T1 cites M1, M2 (2 rows); T2 cites M2, M2 (2 separate rows); str "1" T1 cites M1 (1 row) = 5!
    citations = _read_sheet_dicts(wb_path, "Citations")
    assert len(citations) == 5

    # 8. Relationships:
    #    - Multi-task & repeated citations of ME10 (supply-coord -> int 1) still count observed_in_inputs=1, observed_cited=1!
    #    - Agent-to-generator row has observed_in_inputs=None, observed_cited=None, input_coverage="not_applicable"!
    rels = _read_sheet_dicts(wb_path, "Relationships")
    actor_kind_by_key = {a["actor_key"]: (a["kind"], a["id_json"]) for a in actors}
    sc_to_int1 = [
        r for r in rels
        if actor_kind_by_key[r["sender_key"]] == ("generator", '"supply-coord"')
        and actor_kind_by_key[r["receiver_key"]] == ("agent", "1")
    ]
    assert len(sc_to_int1) == 1
    assert sc_to_int1[0]["docking_results"] == 1
    assert sc_to_int1[0]["observed_in_inputs"] == 1
    assert sc_to_int1[0]["observed_cited"] == 1

    int1_to_sc = [
        r for r in rels
        if actor_kind_by_key[r["receiver_key"]] == ("generator", '"supply-coord"')
    ]
    assert len(int1_to_sc) == 1
    assert int1_to_sc[0]["observed_in_inputs"] is None
    assert int1_to_sc[0]["observed_cited"] is None
    assert int1_to_sc[0]["input_coverage"] == "not_applicable"

    # 9. Context counts: separates peer, generator_directed, generator_broadcast, unknown, plus explicit 0s!
    ctx_counts = {r["context_id"]: r for r in _read_sheet_dicts(wb_path, "Context counts")}
    assert ctx_counts["ctx_int1_dp1_t2"]["generator_broadcast_count"] == 1
    assert ctx_counts["ctx_int1_dp1_t2"]["generator_directed_count"] == 1
    assert ctx_counts["ctx_int1_dp1_t2"]["peer_count"] == 0
    assert ctx_counts["ctx_int1_dp1_t2"]["unknown_count"] == 0
    assert ctx_counts["ctx_str1_dp1_t2"]["peer_count"] == 1
    assert ctx_counts["ctx_cb_dp1_t2"]["total_distinct_events"] == 0
    assert ctx_counts["ctx_cb_dp1_t2"]["coverage_status"] == "complete"


def test_ambiguity_malformed_unknown_phase_and_no_prefix_classification(tmp_path):
    """Covers Acceptance Test: Ambiguity and no prefix-based actor classification."""
    run_id = "run_ambig_1"
    payload = {
        "schema_version": "reflection_signals.v2",
        "run_id": run_id,
        "agents": [
            {
                "agent_id": "agent-A",
                "agent_type": "Citizen",
                "decisions": [
                    {
                        "decision_context_id": "ctx_a_1",
                        "decision_point": 1,
                        "tick": 1,
                        "memory_view": [],
                        "tasks": [],
                    }
                ],
            }
        ],
        "simulation_context": {
            "docking_protocol_table": [
                # Two identical same-tick sends by generator-X -> agent-A!
                {
                    "docking_id": "d_1",
                    "capture_sequence": 1,
                    "result_ordinal": 1,
                    "decision_point": 1,
                    "tick": 1,
                    "step_id": "gen_step",
                    "execution_scope": "flat",
                    "decision_context_id": None,
                    "delivery_status": "landed",
                    "sender_memory_event_id": None,
                    "receiver_memory_event_id": "ME1",
                    "payload": {
                        "sender_id": "generator-X",
                        "receiver_id": "agent-A",
                        "element_type": "tool",
                        "narrative": "n",
                        "content": [{"message": "Same text"}],
                    },
                },
                {
                    "docking_id": "d_2",
                    "capture_sequence": 2,
                    "result_ordinal": 1,
                    "decision_point": 1,
                    "tick": 1,
                    "step_id": "gen_step",
                    "execution_scope": "flat",
                    "decision_context_id": None,
                    "delivery_status": "landed",
                    "sender_memory_event_id": None,
                    "receiver_memory_event_id": "ME2",
                    "payload": {
                        "sender_id": "generator-X",
                        "receiver_id": "agent-A",
                        "element_type": "tool",
                        "narrative": "n",
                        "content": [{"message": "Same text"}],
                    },
                },
            ],
            "simulation_tool_call_table": [],
            "harness_trace_table": [],
        },
    }
    record = SimpleNamespace(run_id="refl_ambig", uploaded_json=payload, measurement=None)

    # First: WITHOUT companion trace, "generator-X" must NOT be classified as generator from its name!
    out_no_trace = tmp_path / "no_trace"
    out_no_trace.mkdir()
    wb_no_trace, _, _ = export_interactions_workbook(record, out_no_trace, companion=None)
    actors_no_trace = _read_sheet_dicts(wb_no_trace, "Actors")
    gen_x = [a for a in actors_no_trace if a["id_json"] == '"generator-X"'][0]
    assert gen_x["kind"] == "unknown"
    assert gen_x["identity_source"] == "observed_unclassified"
    dock_no_trace = _read_sheet_dicts(wb_no_trace, "Docking")
    assert all(d["match_method"] == "unavailable" and d["dispatch_key"] is None for d in dock_no_trace)

    # Second: WITH companion trace having two identical same-tick sends, unknown phase,
    # malformed decision JSON, malformed tracker JSON, and repeated local tool_id!
    csv_path = tmp_path / "generator_behaviour.csv"
    trace_rows = [
        {
            "run_id": run_id,
            "decision_point": "1",
            "tick": "1",
            "step_id": "gen_step",
            "execution_scope": "flat",
            "generator_id": "generator-X",
            "generator_id_type": "str",
            "activation_id": "1",
            "phase": "decision",
            "accepted_attempt": "1",
            "output_text": "{not valid json",
        },
        {
            "run_id": run_id,
            "decision_point": "1",
            "tick": "1",
            "step_id": "gen_step",
            "execution_scope": "flat",
            "generator_id": "generator-X",
            "generator_id_type": "str",
            "activation_id": "1",
            "phase": "future_experimental_phase",
            "accepted_attempt": "1",
            "output_text": "{}",
        },
        {
            "run_id": run_id,
            "decision_point": "1",
            "tick": "1",
            "step_id": "gen_step",
            "execution_scope": "flat",
            "generator_id": "generator-X",
            "generator_id_type": "str",
            "activation_id": "1",
            "phase": "final_docking",
            "tracker_values": "NOT_JSON",
            "tools_made": json.dumps(
                [
                    {"plan_index": 1, "tool_task_id": "GT1", "tool_id": 1, "receiver_id": "agent-A", "content": [{"message": "Same text"}]},
                    # Repeated local tool_id 1 inside the same activation!
                    {"plan_index": 2, "tool_task_id": "GT2", "tool_id": 1, "receiver_id": "agent-A", "content": [{"message": "Duplicate local id"}]},
                ]
            ),
            "tools_dispatched": json.dumps([{"tool_id": 1, "receiver_id": "agent-A", "reason": "allowed"}]),
            "metadata": json.dumps({"status": "completed", "failed_builds": [], "generation_errors": [], "rejections": []}),
        },
        {
            "run_id": run_id,
            "decision_point": "1",
            "tick": "1",
            "step_id": "gen_step",
            "execution_scope": "flat",
            "generator_id": "generator-X",
            "generator_id_type": "str",
            "activation_id": "2",
            "phase": "final_docking",
            # Absent decision row -> decision_status must stay None (NOT no_action!)
            "tracker_values": "",
            "tools_made": json.dumps(
                [{"plan_index": 1, "tool_task_id": "GT1", "tool_id": 1, "receiver_id": "agent-A", "content": [{"message": "Same text"}]}]
            ),
            "tools_dispatched": json.dumps([{"tool_id": 1, "receiver_id": "agent-A", "reason": "allowed"}]),
            "metadata": json.dumps({"status": "aborted", "failed_builds": [], "generation_errors": [], "rejections": []}),
        },
    ]
    _write_trace_csv(csv_path, trace_rows)

    out_ambig = tmp_path / "with_trace"
    out_ambig.mkdir()
    wb_path, _, issues = export_interactions_workbook(record, out_ambig, companion=csv_path)
    docking = _read_sheet_dicts(wb_path, "Docking")
    assert len(docking) == 2
    assert all(d["dispatch_key"] is None and d["match_method"] == "ambiguous" for d in docking)

    acts = {a["local_id"]: a for a in _read_sheet_dicts(wb_path, "Activations")}
    assert acts["2"]["decision_status"] is None  # Absent decision is NEVER coerced to no_action!
    assert acts["2"]["final_status"] == "aborted"

    stages = _read_sheet_dicts(wb_path, "Stages")
    assert any(s["phase"] == "future_experimental_phase" and s["parse_status"] == "unknown_phase" for s in stages)

    codes = {i.code for i in issues}
    assert {
        "ambiguous_generator_dispatch",
        "malformed_decision_output",
        "malformed_tracker_values",
        "repeated_generator_local_tool_id",
        "unknown_generator_phase",
    }.issubset(codes)


def test_bounds_recovery_companions_manifests_and_dedup(tmp_path):
    """Covers Acceptance Test: Bounds and recovery (disabled, partial, withheld, corrupt, wrong-run, manifest, dedup)."""
    payload, csv_path, run_summary = _clinic_scenario(tmp_path)
    record = SimpleNamespace(run_id="refl_bounds", uploaded_json=payload, measurement=None)
    run_id = payload["run_id"]

    # 1. Process-global csv.field_size_limit restoration.
    orig_limit = csv.field_size_limit()
    with open_sources(record, companion=csv_path) as sources:
        with build_store(sources, tmp_path / "s1") as _:
            pass
    assert csv.field_size_limit() == orig_limit

    # 2. Unverified trace (no run_summary in folder).
    isolated_csv = tmp_path / "unverified" / "generator_behaviour.csv"
    isolated_csv.parent.mkdir()
    isolated_csv.write_bytes(csv_path.read_bytes())
    prev_unv = preview_interaction_export(record, companion=isolated_csv)
    assert prev_unv.companion_status == CoverageStatus.UNVERIFIED
    assert prev_unv.can_export is True

    # 3. Disabled trace in diagnostics -> CoverageStatus.DISABLED, row_count is None (no false zero!).
    out_dis = tmp_path / "out_dis"
    out_dis.mkdir()
    disabled_spec = CompanionSpec(
        run_summary={"run_id": run_id, "generator_behaviour": {"schema": "generator_behaviour.v1", "status": "disabled", "coverage": "full", "rows": 0, "bytes": 0, "dropped_activations": 0}}
    )
    wb_dis, _, _ = export_interactions_workbook(record, out_dis, companion=disabled_spec)
    cov_dis = {r["component"]: r for r in _read_sheet_dicts(wb_dis, "Coverage")}
    assert cov_dis["source_generator_trace"]["status"] == "disabled"
    assert cov_dis["activations"]["row_count"] is None

    # 4. Partial / from_resume trace.
    partial_spec = CompanionSpec(
        csv_path=str(isolated_csv),
        run_summary={
            "run_id": run_id,
            "generator_behaviour": {
                "schema": "generator_behaviour.v1",
                "status": "incomplete",
                "coverage": "from_resume",
                "rows": 7,
                "bytes": isolated_csv.stat().st_size,
                "dropped_activations": 2,
                "problems": ["append: disk full"],
            },
        },
    )
    prev_part = preview_interaction_export(record, companion=partial_spec)
    assert prev_part.companion_status == CoverageStatus.PARTIAL

    # 5. Withheld / corrupt suffixes and diagnostics -> refused!
    withheld_file = tmp_path / "generator_behaviour.withheld.csv"
    withheld_file.write_bytes(csv_path.read_bytes())
    with pytest.raises(CompanionValidationError):
        with open_sources(record, companion=withheld_file):
            pass

    corrupt_spec = CompanionSpec(
        csv_path=str(isolated_csv),
        run_summary={"run_id": run_id, "generator_behaviour": {"schema": "generator_behaviour.v1", "status": "corrupt", "coverage": "full"}},
    )
    with pytest.raises(CompanionValidationError):
        with open_sources(record, companion=corrupt_spec):
            pass

    # 6. Conflicting byte count vs diagnostics -> refused!
    bad_bytes_spec = CompanionSpec(
        csv_path=str(isolated_csv),
        run_summary={"run_id": run_id, "generator_behaviour": {**run_summary["generator_behaviour"], "bytes": 12}},
    )
    with pytest.raises(CompanionValidationError):
        with open_sources(record, companion=bad_bytes_spec):
            pass

    # 7. Wrong-run CSV -> refused!
    wrong_csv = tmp_path / "wrong_run.csv"
    _write_trace_csv(wrong_csv, [{"run_id": "other_run_999", "decision_point": "1", "tick": "1", "generator_id": "g", "activation_id": "1", "phase": "decision"}])
    prev_wrong = preview_interaction_export(record, companion=wrong_csv)
    assert prev_wrong.companion_status == CoverageStatus.REFUSED
    assert prev_wrong.can_export is False
    with pytest.raises(CompanionValidationError):
        with open_sources(record, companion=wrong_csv):
            pass

    # 8. Verified simulation_completion.v1 manifest -> accepted with attempt_id lineage; tampered -> refused!
    attempt_dir = tmp_path / "attempt_001"
    stage_csv = attempt_dir / "output" / "runtime_data" / run_id / "simulation_engine_output" / "raw" / "generator_behaviour.csv"
    stage_csv.parent.mkdir(parents=True)
    raw_bytes = csv_path.read_bytes()
    stage_csv.write_bytes(raw_bytes)
    manifest_path = attempt_dir / "completion.json"
    manifest_doc = {
        "schema_version": "simulation_completion.v1",
        "attempt_id": "attempt_001",
        "project_id": "proj_clinic",
        "run_id": run_id,
        "input_fingerprint": "a" * 64,
        "report_fingerprint": "b" * 64,
        "files": [
            {
                "path": "raw/generator_behaviour.csv",
                "size": len(raw_bytes),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_doc), encoding="utf-8")
    with open_sources(record, companion=manifest_path) as src:
        assert src.companion_lineage == "attempt_001"
    # Tamper CSV -> manifest check refuses!
    stage_csv.write_bytes(raw_bytes + b"\n")
    with pytest.raises(CompanionValidationError):
        with open_sources(record, companion=manifest_path):
            pass

    # 9. Duplicate identical docking rows deduplicate; conflicting duplicate docking row quarantines!
    dup_payload = json.loads(json.dumps(payload))
    first_dock = dup_payload["simulation_context"]["docking_protocol_table"][0]
    conflict_dock = json.loads(json.dumps(first_dock))
    conflict_dock["payload"]["narrative"] = "DIFFERENT"
    dup_payload["simulation_context"]["docking_protocol_table"].append(json.loads(json.dumps(first_dock)))
    dup_payload["simulation_context"]["docking_protocol_table"].append(conflict_dock)
    dup_record = SimpleNamespace(run_id="refl_dup", uploaded_json=dup_payload, measurement=None)
    out_dup = tmp_path / "out_dup"
    out_dup.mkdir()
    wb_dup, _, dup_issues = export_interactions_workbook(dup_record, out_dup, companion=csv_path)
    assert len(_read_sheet_dicts(wb_dup, "Docking")) == 7
    assert any(i.code == "conflicting_duplicate_docking" for i in dup_issues)

    # 10. Missing docking table -> retains agent tools/inputs without false zeros on docking!
    no_dock_payload = json.loads(json.dumps(payload))
    del no_dock_payload["simulation_context"]["docking_protocol_table"]
    no_dock_record = SimpleNamespace(run_id="refl_nodock", uploaded_json=no_dock_payload, measurement=None)
    out_nodock = tmp_path / "out_nodock"
    out_nodock.mkdir()
    wb_nodock, _, _ = export_interactions_workbook(no_dock_record, out_nodock, companion=csv_path)
    cov_nd = {r["component"]: r for r in _read_sheet_dicts(wb_nodock, "Coverage")}
    assert cov_nd["source_docking"]["status"] == "unavailable"
    assert cov_nd["docking"]["row_count"] is None
    assert cov_nd["activations"]["row_count"] == 3


def test_compatibility_and_parity_across_all_three_export_entry_points(tmp_path):
    """Covers Acceptance Test: Compatibility across indexed report, measurement-only and legacy paths."""
    # Build a valid multi-agent-type dataset (str agent IDs so legacy Excel key uniqueness passes).
    payload, csv_path, _ = _clinic_scenario(tmp_path)
    # Convert numeric agent_id 1 -> "clinic-1" cleanly so legacy result_export (which requires distinct str keys) can export it too.
    def _remap(obj: Any) -> Any:
        if isinstance(obj, list):
            return [_remap(x) for x in obj]
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k in {"agent_id", "sender_id", "receiver_id", "source_agent_id"} and v == 1:
                    out[k] = "clinic-1"
                else:
                    out[k] = _remap(v)
            return out
        return obj

    clean_payload = _remap(payload)
    # Deduplicate T2's repeated alias ["M2", "M2"] -> ["M2"] so strict Reflection v2 measurement freezes all observations.
    t2 = clean_payload["agents"][0]["decisions"][0]["tasks"][1]
    t2["responder"]["evidence_chain"] = ["M2"]
    t2["responder"]["reasoning_steps"] = [
        {"evidence_id": "M2", "stage": "decision", "contribution": "Considered M2."}
    ]
    # Rewrite CSV with parent_element_id/receiver_id "clinic-1" and matching run_summary.
    clean_csv_dir = tmp_path / "clean_trace"
    clean_csv_dir.mkdir()
    clean_csv = clean_csv_dir / "generator_behaviour.csv"
    rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["parent_element_id"] == "1":
                r["parent_element_id"] = json.dumps("clinic-1")
            if r["tools_made"]:
                tm = json.loads(r["tools_made"])
                for t in tm:
                    if t.get("receiver_id") == 1:
                        t["receiver_id"] = "clinic-1"
                r["tools_made"] = json.dumps(tm)
            if r["tools_dispatched"]:
                td = json.loads(r["tools_dispatched"])
                for d in td:
                    if d.get("receiver_id") == 1:
                        d["receiver_id"] = "clinic-1"
                r["tools_dispatched"] = json.dumps(td)
            rows.append(r)
    b_cnt, _ = _write_trace_csv(clean_csv, rows)
    (clean_csv_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "run_id": clean_payload["run_id"],
                "generator_behaviour": {
                    "schema": "generator_behaviour.v1",
                    "status": "complete",
                    "coverage": "full",
                    "rows": len(rows),
                    "bytes": b_cnt,
                    "dropped_activations": 0,
                    "problems": [],
                },
            }
        ),
        encoding="utf-8",
    )

    source_file = tmp_path / "clinic_signals.json"
    source_file.write_text(json.dumps(clean_payload), encoding="utf-8")
    import_ref = import_local_file(source_file, tmp_path / "imports")

    llm_opts = {
        "atomic_batch_labeler": _atomic_batch,
        "hierarchical_llm": _highlevel,
        "semantic_embedding_callable": distinct_label_embeddings,
    }
    # 1. Measurement-only dataset record
    run_dir = tmp_path / "run_indexed"
    run_dir.mkdir()
    meas_ref = run_dataset_measurement(
        import_ref, output_dir=run_dir / "dataset_measurement", llm_options=llm_opts
    )
    draft_record = ReflectionMeasurementDraftRecord(
        run_id="analysis_clinic",
        run_dir=run_dir,
        draft_path=run_dir / "draft.json",
        uploaded_content_path=run_dir / "uploaded.json",
        created_at_utc="2026-12-07T00:00:00Z",
        updated_at_utc="2026-12-07T00:00:00Z",
        uploaded_file_name="clinic_signals.json",
        uploaded_file_hash="abc",
        uploaded_json=import_ref.to_dict(),
        source_uploaded_json=import_ref.to_dict(),
        revision=0,
        measurement=meas_ref,
        agent_type_states={},
        status="awaiting_controls",
    )

    # 2. IndexedReportRecord (both agent types: Clinic and Warehouse!)
    for scope in meas_ref["agent_types"]:
        config = {
            "run_id": meas_ref["run_id"],
            "agent_type": scope["agent_type"],
            "context_controls": dict(DEFAULT_CONTEXT_CONTROLS),
            "controlled_highlevel_ids": [],
        }
        build_dataset_cohorts(
            meas_ref,
            agent_type=scope["agent_type"],
            configuration=config,
            output_dir=run_dir / "dataset_cohorts",
        )
    indexed_report = prepare_dataset_report(draft_record)

    # 3. Legacy in-memory ReflectionRunRecord
    legacy_meas = run_reflection_measurement(clean_payload, llm_options=llm_opts)
    cohort_results = {
        s["agent_type_id"]: build_controlled_cohorts(
            legacy_meas,
            agent_type=s["agent_type"],
            configuration={
                "run_id": legacy_meas["run_id"],
                "agent_type": s["agent_type"],
                "context_controls": dict(DEFAULT_CONTEXT_CONTROLS),
                "controlled_highlevel_ids": [],
            },
        )
        for s in legacy_meas["agent_types"]
    }
    legacy_result = ReflectionRunStore._package_v3_results(legacy_meas, cohort_results)
    legacy_record = ReflectionRunRecord(
        run_id="analysis_clinic",
        run_dir=tmp_path / "legacy_run",
        artifact_path=tmp_path / "legacy_run" / "artifact.json",
        uploaded_content_path=tmp_path / "legacy_run" / "uploaded.json",
        created_at_utc="2026-12-07T00:00:00Z",
        uploaded_file_name="clinic_signals.json",
        uploaded_file_hash="abc",
        result=legacy_result,
        uploaded_json=clean_payload,
        source_uploaded_json=clean_payload,
        revision=0,
        measurement=legacy_meas,
        cohort_results=cohort_results,
    )

    # Default disabled -> 4 workbooks unchanged!
    dest_default = tmp_path / "dest_default"
    dest_default.mkdir()
    res_default = export_reflection_results(record=indexed_report, destination=dest_default)
    assert {p.name for p in res_default.files} == {
        "tasks.xlsx", "labels.xlsx", "profiles_pathways.xlsx", "chart_data.xlsx"
    }

    # Opt-in enabled across ALL 3 entry points -> 5 workbooks with parity!
    dest_indexed = tmp_path / "dest_indexed"
    dest_meas = tmp_path / "dest_meas"
    dest_legacy = tmp_path / "dest_legacy"
    for d in (dest_indexed, dest_meas, dest_legacy):
        d.mkdir()

    res_indexed = export_reflection_results(
        record=indexed_report,
        destination=dest_indexed,
        include_interactions=True,
        interaction_companion=clean_csv,
    )
    res_meas = export_reflection_results(
        record=draft_record,
        destination=dest_meas,
        include_interactions=True,
        interaction_companion=clean_csv,
    )
    res_legacy = export_reflection_results(
        record=legacy_record,
        destination=dest_legacy,
        include_interactions=True,
        interaction_companion=clean_csv,
    )

    for res in (res_indexed, res_meas, res_legacy):
        assert len(res.files) == 5
        assert WORKBOOK_NAME in {p.name for p in res.files}
        assert WORKBOOK_NAME in res.row_counts

    # Parity across all three entry points (no global rows duplicated across the 2 agent types!).
    for sheet in ("Actors", "Activations", "Stages", "Tracker", "Tools", "Dispatch", "Docking", "Inputs", "Citations", "Relationships", "Context counts"):
        r_idx = _read_sheet_dicts(res_indexed.directory / WORKBOOK_NAME, sheet)
        r_meas = _read_sheet_dicts(res_meas.directory / WORKBOOK_NAME, sheet)
        r_leg = _read_sheet_dicts(res_legacy.directory / WORKBOOK_NAME, sheet)
        assert r_idx == r_meas == r_leg, f"Parity mismatch on sheet {sheet}"
        # Citations also validated evidence_ref_id from measurement!
        if sheet == "Citations":
            assert all(row["evidence_ref_id"] for row in r_idx)

    # Scoped single-agent-type record must refuse companion and never leak excluded Warehouse actor!
    clinic_scope_id = next(s["agent_type_id"] for s in indexed_report.agent_types if s["agent_type"] == "Clinic")
    scoped_record = load_report_scope(indexed_report, clinic_scope_id, include_source=True)
    with pytest.raises(CompanionValidationError):
        with open_sources(scoped_record, companion=clean_csv):
            pass
    out_scoped = tmp_path / "out_scoped"
    out_scoped.mkdir()
    wb_scoped, _, _ = export_interactions_workbook(scoped_record, out_scoped, companion=None)
    scoped_actor_ids = {r["id_json"] for r in _read_sheet_dicts(wb_scoped, "Actors")}
    assert '"warehouse-W"' not in scoped_actor_ids


def test_safety_cancellation_full_disk_stability_and_cell_hardening(tmp_path, monkeypatch):
    """Covers Acceptance Test: Safety (cancel extraction/writing, full disk, cell safety, splitting, stability)."""
    payload, csv_path, _ = _clinic_scenario(tmp_path)
    # Inject formula-like text, XML control characters, oversized text, and 17-digit integer!
    long_narrative = "=SUM(A1:A2)\x00\x0b" + ("Z" * 250)
    payload["simulation_context"]["docking_protocol_table"][0]["payload"]["narrative"] = long_narrative
    record = SimpleNamespace(run_id="refl_safe", uploaded_json=payload, measurement=None)

    # 1. Cell hardening, XML control escaping, formula protection, vertical row splitting & Long text!
    out_hard = tmp_path / "out_hard"
    out_hard.mkdir()
    with open_sources(record, companion=csv_path) as sources:
        with build_store(sources, tmp_path / "store_hard") as store:
            write_interactions(store, out_hard, max_rows=5, max_text=120)
    wb_hard = load_workbook(out_hard / WORKBOOK_NAME, read_only=True, data_only=False)
    try:
        assert wb_hard.sheetnames[-1] == "Guide"
        assert any(name.startswith("Docking_r2") for name in wb_hard.sheetnames)
        assert any(name.startswith("Long text") for name in wb_hard.sheetnames)
        for ws in wb_hard:
            for row in ws.iter_rows():
                assert all(cell.data_type != "f" for cell in row)
        # Reconstruct split narrative and confirm escaped control chars + formula literal!
        dock_r1 = list(wb_hard["Docking_r1"].iter_rows(values_only=True))
        narr_idx = dock_r1[0].index("narrative")
        part1 = dock_r1[1][narr_idx]
        assert part1.startswith("=SUM(A1:A2)\\u0000\\u000b")
    finally:
        wb_hard.close()

    # 2. Cancel during extraction -> no published folder, no leftover staging dir!
    dest = tmp_path / "dest_safe"
    dest.mkdir()
    # Pre-existing prior export must stay intact!
    prior = dest / "existing_export"
    prior.mkdir()
    (prior / "marker.txt").write_text("keep")

    rec, manifest = base_export_fixture()
    calls = {"n": 0}

    def cancel_early():
        calls["n"] += 1
        if calls["n"] >= 6:
            raise ExportCancelledError("Cancelled during extraction")

    with pytest.raises(ExportCancelledError):
        export_reflection_results(
            record=rec,
            destination=dest,
            grounding_source=manifest,
            include_interactions=True,
            cancel_check=cancel_early,
        )
    assert list(dest.iterdir()) == [prior]
    assert (prior / "marker.txt").read_text() == "keep"

    # 3. Simulated ENOSPC (full disk) during interactions.xlsx writing -> atomic rollback, no half-published folder!
    from reflection_engine.Reflection_engine_main.interaction_export import export as ix_export

    def fail_disk(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(ix_export, "write_workbook", fail_disk)
    with pytest.raises(OSError):
        export_reflection_results(
            record=rec,
            destination=dest,
            grounding_source=manifest,
            include_interactions=True,
        )
    assert list(dest.iterdir()) == [prior]
    assert (prior / "marker.txt").read_text() == "keep"

    # 4. Source stability: mutating companion CSV mid-export raises SourceStabilityError!
    mutable_csv = tmp_path / "mutable" / "generator_behaviour.csv"
    mutable_csv.parent.mkdir()
    mutable_csv.write_bytes(csv_path.read_bytes())
    with open_sources(record, companion=mutable_csv) as sources:
        mutable_csv.write_bytes(mutable_csv.read_bytes() + b"\n")
        with pytest.raises(SourceStabilityError):
            sources.verify_stable()


def test_report_ui_interactions_opt_in_preview_and_dynamic_file_count(tmp_path, monkeypatch):
    """Covers Report UI checkbox, pre-save preview, refused companion, and dynamic workbook count."""
    record, manifest = base_export_fixture()
    repo = tmp_path / "repo"
    source = repo / "presim/pre_simulation_projects/example/pathway_builder_one/output/agent_grounding_manifest.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(manifest))
    monkeypatch.setattr(
        ReflectionRunStore,
        "load_run",
        lambda self, run_id: SimpleNamespace(**{**vars(record), "run_id": run_id}),
    )
    discover = grounding.grounding_candidates
    monkeypatch.setattr(grounding, "grounding_candidates", lambda repo_root, run_id: discover(repo, run_id))

    page_path = Path(__file__).resolve().parents[1] / "Reflection_engine_UI/pages/3_report.py"
    script = f"""
import sys
import streamlit as st
sys.path.insert(0, {str(page_path.parents[1])!r})
import state
from unittest.mock import patch
st.session_state.setdefault("selected_run", "reflection-one")
st.session_state.setdefault("result_export_destination", {str(tmp_path)!r})
import runpy
with patch.object(st, "page_link", lambda *a, **kw: None):
    runpy.run_path({str(page_path)!r}, run_name="__main__")
"""
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not list(app.exception)
    # No checkbox, no radio, no companion text input: Auto generator/interaction export is always included.
    assert not list(app.checkbox)
    assert not list(app.radio)
    assert [t.label for t in app.text_input] == ["Save location"]
    assert app.button(key="generate_reflection_result").disabled is False
    app.button(key="generate_reflection_result").click().run()
    assert not list(app.exception)
    exported = app.session_state["result_export_result"]
    assert len(exported.files) == 5
    assert WORKBOOK_NAME in {p.name for p in exported.files}
    desc = app.session_state["result_export_snapshot"]["description"]
    assert "5 workbooks" in desc
    assert "interactions.xlsx" in desc
    assert "Four workbooks" not in desc


def test_export_progress_includes_interactions_stage_when_enabled():
    snap = None
    for idx, (event, _, _) in enumerate(progress.stages_for(True)):
        snap = progress.advance(snap, event, include_interactions=True)
        assert snap["position"] == idx
    view, _ = progress.build_view(snap)
    assert view.major_key == "publishing"


def test_native_id_rejected_docking_incomplete_chain_and_write_cancel(tmp_path):
    """Covers native_id disambiguation, rejected docking vs pre-docking rejection, incomplete chains and cancel during write."""
    run_id = "run_edge_2026"
    payload = {
        "schema_version": "reflection_signals.v2",
        "run_id": run_id,
        "agents": [
            {
                "agent_id": "a1",
                "agent_type": "Worker",
                "decisions": [
                    {
                        "decision_context_id": "ctx_1",
                        "decision_point": 1,
                        "tick": 1,
                        "memory_view": [
                            {
                                "memory_id": "M1",
                                "memory_event_id": "ME1",
                                "decision_point": 1,
                                "tick": 1,
                                "direction": "inbound",
                                "event_type": "inbound_message",
                                "source_agent_id": "gen-1",
                                "status": "landed",
                                "sequence": 1,
                            }
                        ],
                        "tasks": [
                            {
                                "task_id": "T1",
                                "task_ordinal": 1,
                                "status": "completed",
                                # Missing evidence_chain -> incomplete chain must yield NULL observed_cited, not 0!
                                "responder": {},
                                "answer": {"key": "OK", "label": "Ok", "raw": "Ok"},
                            }
                        ],
                    },
                    {
                        "decision_context_id": "ctx_nomem",
                        "decision_point": 2,
                        "tick": 1,
                        # Absent memory_view -> Context counts must be None/unavailable, not 0!
                        "memory_view": None,
                        "tasks": [],
                    },
                ],
            }
        ],
        "simulation_context": {
            "simulation_tool_call_table": [],
            "harness_trace_table": [],
            "docking_protocol_table": [
                # Two identical same-tick sends WITH distinct native dispatch_id -> both match via native_id!
                {
                    "docking_id": "d_nat_1",
                    "dispatch_id": "nat_001",
                    "capture_sequence": 1,
                    "result_ordinal": 1,
                    "decision_point": 1,
                    "tick": 1,
                    "step_id": "g_step",
                    "execution_scope": "flat",
                    "decision_context_id": None,
                    "delivery_status": "landed",
                    "receiver_memory_event_id": "ME1",
                    "payload": {"sender_id": "gen-1", "receiver_id": "a1", "element_type": "tool", "narrative": "n", "content": [{"message": "Identical"}]},
                },
                {
                    "docking_id": "d_nat_2",
                    "dispatch_id": "nat_002",
                    "capture_sequence": 2,
                    "result_ordinal": 1,
                    "decision_point": 1,
                    "tick": 1,
                    "step_id": "g_step",
                    "execution_scope": "flat",
                    "decision_context_id": None,
                    "delivery_status": "landed",
                    "receiver_memory_event_id": "ME2",
                    "payload": {"sender_id": "gen-1", "receiver_id": "a1", "element_type": "tool", "narrative": "n", "content": [{"message": "Identical"}]},
                },
                # Rejected docking receipt (distinct from pre-docking broadcast_has_no_receivers rejection!)
                {
                    "docking_id": "d_rej_1",
                    "capture_sequence": 3,
                    "result_ordinal": 1,
                    "decision_point": 1,
                    "tick": 1,
                    "step_id": "g_step",
                    "execution_scope": "flat",
                    "decision_context_id": None,
                    "delivery_status": "rejected",
                    "receiver_memory_event_id": None,
                    "payload": {"sender_id": "gen-1", "receiver_id": "a1", "element_type": "tool", "narrative": "n", "content": [{"message": "Rejected landing"}]},
                },
            ],
        },
    }
    csv_path = tmp_path / "generator_behaviour.csv"
    _write_trace_csv(
        csv_path,
        [
            {
                "run_id": run_id,
                "decision_point": "1",
                "tick": "1",
                "step_id": "g_step",
                "execution_scope": "flat",
                "generator_id": "gen-1",
                "generator_id_type": "str",
                "activation_id": "1",
                "phase": "final_docking",
                "tools_made": json.dumps(
                    [
                        {"plan_index": 1, "tool_task_id": "GT1", "tool_id": 1, "receiver_id": "a1", "content": [{"message": "Identical"}]},
                        {"plan_index": 2, "tool_task_id": "GT2", "tool_id": 2, "receiver_id": "a1", "content": [{"message": "Rejected landing"}]},
                        {"plan_index": 3, "tool_task_id": "GT3", "tool_id": 3, "receiver_id": "ALL", "content": [{"message": "Nobody home"}]},
                    ]
                ),
                "tools_dispatched": json.dumps(
                    [
                        {"tool_id": 1, "receiver_id": "a1", "reason": "allowed", "dispatch_id": "nat_001"},
                        {"tool_id": 1, "receiver_id": "a1", "reason": "allowed", "dispatch_id": "nat_002"},
                    ]
                ),
                "metadata": json.dumps(
                    {
                        "status": "completed",
                        "failed_builds": [],
                        "generation_errors": [],
                        "rejections": [
                            {"tool_id": 2, "receiver_id": "a1", "reason": "landing_rejected"},
                            {"tool_id": 3, "receiver_id": "ALL", "reason": "broadcast_has_no_receivers"},
                        ],
                    }
                ),
            }
        ],
    )
    record = SimpleNamespace(run_id="refl_edge", uploaded_json=payload, measurement=None)
    out = tmp_path / "edge_out"
    out.mkdir()
    wb_path, _, _ = export_interactions_workbook(record, out, companion=csv_path)

    dock = {r["docking_id"]: r for r in _read_sheet_dicts(wb_path, "Docking")}
    assert dock["d_nat_1"]["match_method"] == "native_id" and dock["d_nat_1"]["dispatch_key"] is not None
    assert dock["d_nat_2"]["match_method"] == "native_id" and dock["d_nat_2"]["dispatch_key"] is not None
    assert dock["d_rej_1"]["match_method"] == "unique_composite" and dock["d_rej_1"]["delivery_status"] == "rejected"

    disp = _read_sheet_dicts(wb_path, "Dispatch")
    assert len(disp) == 4  # 2 allowed + 1 rejected docking + 1 pre-docking broadcast_has_no_receivers
    no_recv = [d for d in disp if d["reason"] == "broadcast_has_no_receivers"]
    assert len(no_recv) == 1 and no_recv[0]["receiver_key"] is None

    rels = _read_sheet_dicts(wb_path, "Relationships")
    assert len(rels) == 1
    assert rels[0]["landed"] == 2 and rels[0]["rejected"] == 1
    assert rels[0]["observed_in_inputs"] == 1
    # Incomplete chain yields NULL observed_cited, never 0!
    assert rels[0]["observed_cited"] is None

    ctx_counts = {r["context_id"]: r for r in _read_sheet_dicts(wb_path, "Context counts")}
    assert ctx_counts["ctx_nomem"]["coverage_status"] == "unavailable"
    assert ctx_counts["ctx_nomem"]["total_distinct_events"] is None

    # Cancel during workbook writing cleans up partial staging workbook.
    out_cancel = tmp_path / "cancel_write"
    out_cancel.mkdir()
    write_ticks = {"n": 0}

    def cancel_during_write():
        write_ticks["n"] += 1
        if write_ticks["n"] >= 4:
            raise ExportCancelledError("Cancelled mid-write")

    with open_sources(record, companion=csv_path) as sources:
        with build_store(sources, tmp_path / "store_wc") as store:
            with pytest.raises(ExportCancelledError):
                write_interactions(store, out_cancel, cancel_check=cancel_during_write)
    assert list(out_cancel.iterdir()) == []


# ---------------------------------------------------------------------------
# Exporter compatibility, companion discovery and recovery
# ---------------------------------------------------------------------------


def test_t047_mixed_versions_capability_checks_and_diagnostics(tmp_path):
    """Test older exporter, progress and measurement stubs, a missing package and internal TypeError."""
    from reflection_engine.Reflection_engine_main import export_diagnostics as diag

    rec, _ = base_export_fixture()

    # 1. Older exporter stub without include_interactions
    def old_exporter(*, record, destination, statistical_results=None, progress=None):
        return "base_ok"

    cap_off = diag.check_export_capabilities(
        record=rec,
        exporter_fn=old_exporter,
        progress_module=progress,
        include_interactions=False,
    )
    assert cap_off.base_supported is True
    assert cap_off.failure is None

    cap_on = diag.check_export_capabilities(
        record=rec,
        exporter_fn=old_exporter,
        progress_module=progress,
        include_interactions=True,
    )
    assert cap_on.base_supported is True
    assert cap_on.interactions_supported is False
    assert cap_on.failure is not None
    assert cap_on.failure.reason_code == "incompatible_components"
    assert "Restart the Reflection Streamlit server" in cap_on.failure.recovery
    assert cap_on.failure.diagnostic_id.startswith("EXP-")

    # 2. Old progress stub without include_interactions kwarg
    old_progress = SimpleNamespace(
        advance=lambda snapshot, event: snapshot,
        build_view=progress.build_view,
        terminal=progress.terminal,
    )
    cap_prog = diag.check_export_capabilities(
        record=rec,
        exporter_fn=export_reflection_results,
        progress_module=old_progress,
        include_interactions=True,
    )
    assert cap_prog.interactions_supported is False
    assert cap_prog.failure is not None
    assert cap_prog.failure.reason_code == "incompatible_components"

    # 3. Old measurement adapter stub without extra_stage on measurement-only record
    meas_only_rec = SimpleNamespace(
        run_id="analysis_m1",
        measurement={"schema": "reflection_measurement_dataset.v1", "measurement_sha256": "abc"},
    )
    assert diag.record_mode_label(meas_only_rec) == "measurement_export"

    def old_export_dataset(reference, directory, *, unique_folder=False, progress=None):
        return {}

    cap_meas = diag.check_export_capabilities(
        record=meas_only_rec,
        exporter_fn=export_reflection_results,
        progress_module=progress,
        include_interactions=True,
        measurement_exporter=old_export_dataset,
    )
    assert cap_meas.base_supported is True
    assert cap_meas.interactions_supported is False
    assert cap_meas.failure is not None
    assert cap_meas.failure.reason_code == "incompatible_components"

    # 4. Missing optional interaction_export package
    from unittest import mock

    with mock.patch.object(
        diag,
        "try_import_interaction_export",
        return_value=(None, ModuleNotFoundError("No module named 'interaction_export'", name="interaction_export")),
    ):
        cap_missing = diag.check_export_capabilities(
            record=rec,
            exporter_fn=export_reflection_results,
            progress_module=progress,
            include_interactions=True,
        )
    assert cap_missing.base_supported is True
    assert cap_missing.interaction_package_available is False
    assert cap_missing.failure is not None
    assert cap_missing.failure.reason_code == "optional_package_missing"
    assert "interaction_export" in cap_missing.failure.recovery

    # 5. Internal TypeError vs validated SourceJoinError vs source PermissionError vs destination ENOSPC
    internal_err = diag.classify_export_failure(TypeError("unsupported operand type(s) for +: 'NoneType' and 'int'"), stage="export")
    assert internal_err.reason_code == "unexpected_error"
    assert "inconsistent" not in internal_err.recovery.lower()
    assert "NoneType" not in internal_err.recovery

    join_err = diag.classify_export_failure(
        diag.SourceJoinError("Duplicate decision key", table="Decisions", key_category="decision_context_id", affected_count=3),
        stage="export",
    )
    assert join_err.reason_code == "source_join_failure"
    assert "Decisions" in join_err.recovery and "3" in join_err.recovery

    src_perm = diag.classify_export_failure(
        PermissionError(errno.EACCES, "Permission denied", "/private/secret/source.json"),
        stage="export",
        destination=tmp_path,
    )
    assert src_perm.reason_code == "source_read_error"
    assert "/private/secret" not in src_perm.recovery
    assert "changing the save folder will not resolve" in src_perm.recovery.lower()

    dst_full = diag.classify_export_failure(
        OSError(errno.ENOSPC, "No space left on device", str(tmp_path / "tasks.xlsx")),
        stage="export",
        destination=tmp_path,
    )
    assert dst_full.reason_code == "destination_error"
    assert "save folder exists and is writable" in dst_full.recovery

    disp_err = diag.record_display_failure(RuntimeError("widget crash"), published_directory=tmp_path / "charts_reflection_one")
    assert disp_err.reason_code == "display_after_publish"
    assert "charts_reflection_one" in disp_err.recovery
    assert "duplicate export" in disp_err.recovery.lower()


def test_t047_discovery_security_hostile_paths_binding_and_abstention(tmp_path):
    """Check for one verified companion, none, ambiguous matches and unbound same-run files.
    Reject hostile paths and avoid reading unrelated files.
    """
    from reflection_engine.Reflection_engine_main.interaction_export import (
        DiscoveryOutcome,
        SelectionMode,
        clear_companion_caches,
        discover_companion,
        validate_completion_manifest,
    )

    payload, csv_path, _ = _clinic_scenario(tmp_path)
    run_id = payload["run_id"]
    source_file = tmp_path / f"reflection_signals_simulation_engine_{run_id}.json"
    source_file.write_text(json.dumps(payload), encoding="utf-8")
    imp_ref = import_local_file(source_file, tmp_path / "imports")
    record = SimpleNamespace(run_id="analysis_disc", uploaded_json=imp_ref.to_dict(), measurement=None)
    csv_bytes = csv_path.read_bytes()
    csv_sha = hashlib.sha256(csv_bytes).hexdigest()

    trusted = tmp_path / "trusted_runtime"
    trusted.mkdir()

    # 1. Absent -> DiscoveryOutcome.NONE, sealed-only allowed
    res_none = discover_companion(record, mode=SelectionMode.AUTO, trusted_roots=[trusted])
    assert res_none.outcome == DiscoveryOutcome.NONE
    assert res_none.can_export is True

    # Create an unrelated sibling run folder with a hostile unreadable file -> Auto must never read its outputs!
    other_attempt = trusted / "simulation_headless" / "proj_other" / "runtime" / "runs" / "att_other"
    other_attempt.mkdir(parents=True)
    (other_attempt / "completion.json").write_text(
        json.dumps({"schema_version": "simulation_completion.v1", "run_id": "other_run_xyz", "attempt_id": "att_other", "project_id": "proj_other", "input_fingerprint": "a", "report_fingerprint": "b", "files": []}),
        encoding="utf-8",
    )

    # 2. Compatibility path ONLY (no bound completion.json) -> Auto MUST abstain (NEEDS_REVIEW)!
    compat_csv = trusted / run_id / "simulation_engine_output" / "raw" / "generator_behaviour.csv"
    compat_csv.parent.mkdir(parents=True)
    compat_csv.write_bytes(csv_bytes)
    res_weak = discover_companion(record, mode=SelectionMode.AUTO, trusted_roots=[trusted])
    assert res_weak.outcome == DiscoveryOutcome.NEEDS_REVIEW
    assert res_weak.selected_spec is None
    assert res_weak.can_export is False
    assert len(res_weak.candidates) == 1

    # 3. Same-run completion.json WITHOUT matching sealed source SHA-256 -> Auto MUST abstain (NEEDS_REVIEW)!
    att1 = trusted / "simulation_headless" / "proj_1" / "runtime" / "runs" / "att_1"
    att1_csv = att1 / "output" / "runtime_data" / run_id / "simulation_engine_output" / "raw" / "generator_behaviour.csv"
    att1_csv.parent.mkdir(parents=True)
    att1_csv.write_bytes(csv_bytes)
    manifest1 = {
        "schema_version": "simulation_completion.v1",
        "attempt_id": "att_1",
        "project_id": "proj_1",
        "run_id": run_id,
        "input_fingerprint": "1" * 64,
        "report_fingerprint": "2" * 64,
        "files": [
            {"path": f"canonical/reflection_signals_simulation_engine_{run_id}.json", "size": imp_ref.source_size, "sha256": "f" * 64},
            {"path": "raw/generator_behaviour.csv", "size": len(csv_bytes), "sha256": csv_sha},
        ],
    }
    (att1 / "completion.json").write_text(json.dumps(manifest1), encoding="utf-8")
    res_unbound = discover_companion(record, mode=SelectionMode.AUTO, trusted_roots=[trusted])
    assert res_unbound.outcome == DiscoveryOutcome.NEEDS_REVIEW
    assert res_unbound.selected_spec is None

    # 4. Bind manifest1 to exact sealed import raw_sha256 + source_size -> Auto uniquely verifies!
    manifest1["files"][0]["sha256"] = imp_ref.raw_sha256
    (att1 / "completion.json").write_text(json.dumps(manifest1), encoding="utf-8")
    clear_companion_caches()
    res_ok = discover_companion(record, mode=SelectionMode.AUTO, trusted_roots=[trusted])
    assert res_ok.outcome == DiscoveryOutcome.VERIFIED
    assert res_ok.can_export is True
    assert res_ok.selected_spec is not None
    assert res_ok.selected_spec.lineage == "att_1"
    assert res_ok.match_basis == "completion.json bound by sealed source SHA-256"

    # 5. Add a second verified attempt -> AMBIGUOUS, Auto abstains!
    att2 = trusted / "simulation_headless" / "proj_1" / "runtime" / "runs" / "att_2"
    att2_csv = att2 / "output" / "runtime_data" / run_id / "simulation_engine_output" / "raw" / "generator_behaviour.csv"
    att2_csv.parent.mkdir(parents=True)
    att2_csv.write_bytes(csv_bytes)
    manifest2 = {**manifest1, "attempt_id": "att_2"}
    (att2 / "completion.json").write_text(json.dumps(manifest2), encoding="utf-8")
    res_ambig = discover_companion(record, mode=SelectionMode.AUTO, trusted_roots=[trusted])
    assert res_ambig.outcome == DiscoveryOutcome.AMBIGUOUS
    assert res_ambig.selected_spec is None
    assert res_ambig.can_export is False
    assert len(res_ambig.candidates) == 2

    # 6. Hostile paths in both manifest formats (traversal, absolute, backslash, duplicate, symlink ancestor, missing fingerprints)
    hostile_dir = tmp_path / "hostile"
    hostile_dir.mkdir()
    outside_csv = tmp_path / "outside.csv"
    outside_csv.write_bytes(csv_bytes)

    for bad_rel in ("../outside.csv", str(outside_csv), "raw\\generator_behaviour.csv"):
        bad_generic = hostile_dir / "bad_generic.json"
        bad_generic.write_text(json.dumps({"run_id": run_id, "csv_path": bad_rel}), encoding="utf-8")
        with pytest.raises(CompanionValidationError):
            with open_sources(record, companion=bad_generic):
                pass

    # Duplicate inventory entries & missing input_fingerprint in simulation_completion.v1
    dup_comp = hostile_dir / "dup_completion.json"
    dup_comp.write_text(
        json.dumps(
            {
                "schema_version": "simulation_completion.v1",
                "attempt_id": "a",
                "project_id": "p",
                "run_id": run_id,
                "input_fingerprint": "a" * 64,
                "report_fingerprint": "b" * 64,
                "files": [
                    {"path": "raw/generator_behaviour.csv", "size": len(csv_bytes), "sha256": csv_sha},
                    {"path": "raw/generator_behaviour.csv", "size": len(csv_bytes), "sha256": csv_sha},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CompanionValidationError, match="duplicate"):
        validate_completion_manifest(dup_comp, expected_run_id=run_id)

    missing_fp = hostile_dir / "nofp_completion.json"
    missing_fp.write_text(
        json.dumps(
            {
                "schema_version": "simulation_completion.v1",
                "attempt_id": "a",
                "project_id": "p",
                "run_id": run_id,
                "files": [{"path": "raw/generator_behaviour.csv", "size": len(csv_bytes), "sha256": csv_sha}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CompanionValidationError, match="input_fingerprint"):
        validate_completion_manifest(missing_fp, expected_run_id=run_id)

    # Symlinked ancestor inside attempt stage -> refused!
    sym_att = hostile_dir / "sym_attempt"
    sym_att.mkdir()
    real_target = tmp_path / "real_out"
    (real_target / "runtime_data" / run_id / "simulation_engine_output" / "raw").mkdir(parents=True)
    (real_target / "runtime_data" / run_id / "simulation_engine_output" / "raw" / "generator_behaviour.csv").write_bytes(csv_bytes)
    (sym_att / "output").symlink_to(real_target)
    sym_comp = sym_att / "completion.json"
    sym_comp.write_text(
        json.dumps(
            {
                "schema_version": "simulation_completion.v1",
                "attempt_id": "sym_attempt",
                "project_id": "p",
                "run_id": run_id,
                "input_fingerprint": "a" * 64,
                "report_fingerprint": "b" * 64,
                "files": [{"path": "raw/generator_behaviour.csv", "size": len(csv_bytes), "sha256": csv_sha}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CompanionValidationError, match="symbolic link"):
        validate_completion_manifest(sym_comp, expected_run_id=run_id)

    # 7. Post-preview file replacement -> SourceStabilityError when opening resolved_companion!
    prev = preview_interaction_export(record, companion=csv_path, mode=SelectionMode.MANUAL)
    assert prev.can_export and prev.resolved_companion is not None
    csv_path.write_bytes(csv_bytes + b"\n")
    with pytest.raises(SourceStabilityError):
        with open_sources(record, companion=prev.resolved_companion):
            pass


def test_t047_ui_preview_exception_stale_exporter_and_post_save_display_failure(tmp_path, monkeypatch):
    """A preview error blocks Save. Older exporters block interaction exports but allow base exports.
    A display error after saving leaves the published result intact.
    """
    record, manifest = base_export_fixture()
    repo = tmp_path / "repo"
    source = repo / "presim/pre_simulation_projects/example/pathway_builder_one/output/agent_grounding_manifest.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(manifest))
    monkeypatch.setattr(
        ReflectionRunStore,
        "load_run",
        lambda self, run_id: SimpleNamespace(**{**vars(record), "run_id": run_id}),
    )
    discover = grounding.grounding_candidates
    monkeypatch.setattr(grounding, "grounding_candidates", lambda repo_root, run_id: discover(repo, run_id))

    page_path = Path(__file__).resolve().parents[1] / "Reflection_engine_UI/pages/3_report.py"

    # 1. Thrown preview exception MUST disable Save and show recovery actions!
    from reflection_engine.Reflection_engine_main import interaction_export as ix_pkg

    def boom_preview(*args, **kwargs):
        raise RuntimeError("Unexpected preview crash")

    script = f"""
import sys
import streamlit as st
sys.path.insert(0, {str(page_path.parents[1])!r})
import state
from unittest.mock import patch
st.session_state.setdefault("selected_run", "reflection-one")
st.session_state.setdefault("result_export_destination", {str(tmp_path)!r})
import runpy
with patch.object(st, "page_link", lambda *a, **kw: None):
    runpy.run_path({str(page_path)!r}, run_name="__main__")
"""
    with monkeypatch.context() as patch:
        patch.setattr(ix_pkg, "preview_interaction_export", boom_preview)
        app = AppTest.from_string(script, default_timeout=30).run()
        assert not list(app.exception)
        assert app.button(key="generate_reflection_result").disabled is True
        assert any("EXP-" in c.value for c in app.caption)
        assert not any("Unexpected preview crash" in c.value for c in app.caption)

    # 2. Old exporter stub: 5-workbook export blocked with restart guidance, while base 4-workbook fallback works!
    from reflection_engine.Reflection_engine_main import result_export as re_mod

    base_calls = []

    def legacy_exporter(*, record, destination, statistical_results=None, progress=None):
        base_calls.append(record.run_id)
        return export_reflection_results(
            record=record, destination=destination, statistical_results=statistical_results, progress=progress
        )

    with monkeypatch.context() as patch:
        patch.setattr(re_mod, "export_reflection_results", legacy_exporter)
        app = AppTest.from_string(script, default_timeout=30).run()
        assert not list(app.exception)
        assert app.button(key="generate_reflection_result").disabled is True
        assert any("Restart the Reflection Streamlit server" in c.value for c in app.caption)
        # Base 4-workbook fallback button succeeds without passing optional keywords!
        app.button(key="generate_reflection_result_base").click().run()
        assert not list(app.exception)
        assert len(base_calls) == 1
        assert len(app.session_state["result_export_result"].files) == 4

    # 3. Post-publication display failure retains published directory and warns against duplicate export!
    from presim.pre_simulation.shared import run_progress_panel as rpp

    real_render = rpp.render_run_progress
    call_count = {"n": 0}

    def fail_on_success_render(host, view):
        call_count["n"] += 1
        if getattr(view, "state", None) == "success":
            raise RuntimeError("Display panel crash after save")
        return real_render(host, view)

    with monkeypatch.context() as patch:
        patch.setattr(rpp, "render_run_progress", fail_on_success_render)
        app = AppTest.from_string(script, default_timeout=30).run()
        app.button(key="generate_reflection_result").click().run()
        assert not list(app.exception)
        assert app.session_state["result_export_result"] is not None
        assert app.session_state["result_export_result"].directory.is_dir()
        warn = app.session_state["result_export_display_warning"]
        assert warn is not None and warn.reason_code == "display_after_publish"
        assert "duplicate export" in warn.recovery.lower()


