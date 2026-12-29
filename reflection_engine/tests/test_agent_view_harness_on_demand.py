"""Processing summaries preserve projection while row payloads load by ordinal."""
from dataclasses import asdict
from collections import OrderedDict
from contextlib import contextmanager
import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from reflection_engine.Reflection_engine_main import dataset_reporting as reports
from reflection_engine.Reflection_engine_main import dataset_lookup as lookups
from reflection_engine.tests.test_dataset_reporting import report_fixture
from copy import deepcopy
from reflection_engine.Reflection_engine_UI.components.measurement_view import MeasurementViewIndex, typed_identity_token


def _observation(
    identity: str,
    *,
    agent_id: object,
    type_id: str,
    agent_type: str,
    decision_point: int,
    tick: int,
    task_id: str,
) -> dict:
    question = {
        "T1": "Which evacuation route should the household take?",
        "T2": "Is suitable transport currently available?",
    }.get(task_id, f"Complete task {task_id}.")
    decision = {
        "T1": "Use the southern route",
        "T2": "Vehicle available",
    }.get(task_id, "Continue")
    return {
        "observation_id": identity,
        "agent_id": agent_id,
        "agent_type_id": type_id,
        "agent_type": agent_type,
        "context": {
            "decision_point": decision_point,
            "tick": tick,
            "abm_colour": "red",
            "decision_context_id": f"CTX-{agent_id}-DP{decision_point}",
            "task_id": task_id,
            "task_title": f"Task {task_id}",
            "task_instruction": (
                "Answer the following question as the assigned simulation Agent: "
                f'"{question} Choose exactly one authorized outcome: YES (Yes); NO (No)."'
            ),
            "source_answer_slot_id": f"slot-{task_id}",
        },
        "realised_action": {
            "key": decision.upper().replace(" ", "_"),
            "label": decision,
        },
        "surfaced_response": f"Persisted responder output for {task_id}.",
    }

def _measurement() -> dict:
    observations = [
        _observation(
            "OBS-A-DP1-T2",
            agent_id="A-1",
            type_id="AT-1",
            agent_type="Household",
            decision_point=1,
            tick=10,
            task_id="T2",
        ),
        _observation(
            "OBS-A-DP1-T1",
            agent_id="A-1",
            type_id="AT-1",
            agent_type="Household",
            decision_point=1,
            tick=10,
            task_id="T1",
        ),
        _observation(
            "OBS-A-DP2-T1",
            agent_id="A-1",
            type_id="AT-1",
            agent_type="Household",
            decision_point=2,
            tick=20,
            task_id="T1",
        ),
        _observation(
            "OBS-B-DP1-T1",
            agent_id="A-2",
            type_id="AT-1",
            agent_type="Household",
            decision_point=1,
            tick=10,
            task_id="T1",
        ),
        _observation(
            "OBS-C-DP1-T1",
            agent_id=7,
            type_id="AT-2",
            agent_type="Responder",
            decision_point=1,
            tick=10,
            task_id="T1",
        ),
    ]
    return {
        "agent_types": [
            {"agent_type_id": "AT-2", "agent_type": "Responder"},
            {"agent_type_id": "AT-1", "agent_type": "Household"},
        ],
        "observations": observations,
        "provenance": {
            "evidence_catalog_table": [
                {
                    "evidence_ref_id": "OBS-A-DP1-T1::E::M1",
                    "answer_unit_id": "OBS-A-DP1-T1",
                    "raw_alias": "M1",
                    "raw_family": "M",
                    "normalized_family": "memory",
                    "source_ref_id": "memory_event::A-1::MSG-1",
                    "source_agent_id": "A-2",
                    "source_decision_point": 1,
                    "source_tick": 9,
                    "source_authority": "neighbour_report",
                    "memory_event_id": "MSG-1",
                    "memory_sequence": 1,
                    "memory_event_type": "route_warning",
                    "memory_direction": "inbound",
                    "memory_status": "landed",
                    "canonical_reflection_text": "alpha risk and alpha delay",
                },
                {
                    "evidence_ref_id": "OBS-A-DP1-T1::E::SURR1",
                    "answer_unit_id": "OBS-A-DP1-T1",
                    "raw_alias": "SURR1",
                    "normalized_family": "surroundings",
                    "canonical_reflection_text": "road open",
                },
                {
                    "evidence_ref_id": "OBS-A-DP1-T2::E::V1",
                    "answer_unit_id": "OBS-A-DP1-T2",
                    "raw_alias": "V1",
                    "normalized_family": "profile",
                    "canonical_reflection_text": "vehicle ready",
                },
            ],
            "chain_step_table": [
                {
                    "chain_step_id": "OBS-A-DP1-T1::C1",
                    "answer_unit_id": "OBS-A-DP1-T1",
                    "chain_position": 1,
                    "evidence_ref_id": "OBS-A-DP1-T1::E::M1",
                    "normalized_family": "memory",
                    "reasoning_stage": "framing",
                    "reasoning_contribution": "Frames the initial mobility risk.",
                },
                {
                    "chain_step_id": "OBS-A-DP1-T1::C2",
                    "answer_unit_id": "OBS-A-DP1-T1",
                    "chain_position": 2,
                    "evidence_ref_id": "OBS-A-DP1-T1::E::SURR1",
                    "normalized_family": "surroundings",
                    "reasoning_stage": "narrowing",
                    "reasoning_contribution": "Narrows the choice using current road access.",
                },
                {
                    "chain_step_id": "OBS-A-DP1-T2::C1",
                    "answer_unit_id": "OBS-A-DP1-T2",
                    "chain_position": 1,
                    "evidence_ref_id": "OBS-A-DP1-T2::E::V1",
                    "normalized_family": "profile",
                    "reasoning_stage": "decision",
                    "reasoning_contribution": "Supports the final transport decision.",
                },
            ],
            "simulation_tool_call_table": [
                {
                    "agent_id": "A-1",
                    "decision_context_id": "CTX-A-1-DP1",
                    "decision_point": 1,
                    "tick": 10,
                    "active_step": 10,
                    "tool_call_id": "TOOL-1",
                    "tool_id": "send_route_notice",
                    "result_ordinal": 1,
                    "receiver_id": "A-2",
                    "element_type": "route_notice",
                    "allowed": True,
                    "reason": "Route is visible in the network snapshot.",
                    "narrative": "Use the southern route.",
                    "content": [{"route": "south"}],
                }
            ],
            "docking_protocol_table": [
                {
                    "docking_id": "DOCK-IN-1",
                    "capture_sequence": 1,
                    "result_ordinal": 1,
                    "decision_point": 1,
                    "tick": 9,
                    "step_id": "generator-cycle",
                    "execution_scope": "flat",
                    "decision_context_id": None,
                    "delivery_status": "landed",
                    "sender_memory_event_id": None,
                    "receiver_memory_event_id": "MSG-1",
                    "payload": {
                        "sender_id": "A-2",
                        "receiver_id": "A-1",
                        "element_type": "route_warning",
                        "content": [
                            {"message": "alpha risk and alpha delay"}
                        ],
                        "narrative": "Neighbour route report.",
                    },
                },
                {
                    "docking_id": "DOCK-OUT-1",
                    "capture_sequence": 2,
                    "result_ordinal": 1,
                    "decision_point": 1,
                    "tick": 10,
                    "step_id": "agent-cycle",
                    "execution_scope": "flat",
                    "decision_context_id": "CTX-A-1-DP1",
                    "delivery_status": "landed",
                    "sender_memory_event_id": "MSG-OUT-1",
                    "receiver_memory_event_id": "MSG-A2-1",
                    "payload": {
                        "sender_id": "A-1",
                        "receiver_id": "A-2",
                        "element_type": "route_notice",
                        "content": [{"route": "south"}],
                        "narrative": "Use the southern route.",
                    },
                },
            ],
        },
        "tables": {
            "low_level_signal_table": [
                {
                    "signal_id": "S-T2",
                    "observation_id": "OBS-A-DP1-T2",
                    "low_level_label": "Vehicle availability",
                    "emergence_rank": 1,
                },
                {
                    "signal_id": "S-ROAD",
                    "observation_id": "OBS-A-DP1-T1",
                    "low_level_label": "Road access",
                    "emergence_rank": 2,
                },
                {
                    "signal_id": "S-ALPHA",
                    "observation_id": "OBS-A-DP1-T1",
                    "low_level_label": "Vehicle reliance",
                    "emergence_rank": 1,
                },
            ],
            "source_span_table": [
                {
                    "source_span_id": "SPAN-A2",
                    "signal_id": "S-ALPHA",
                    "observation_id": "OBS-A-DP1-T1",
                    "evidence_ref_id": "OBS-A-DP1-T1::E::M1",
                    "span_text": "alpha",
                    "source_start": 15,
                    "source_end": 20,
                    "surfaced_response_start": 15,
                    "chain_stage": "framing",
                },
                {
                    "source_span_id": "SPAN-T2",
                    "signal_id": "S-T2",
                    "observation_id": "OBS-A-DP1-T2",
                    "evidence_ref_id": "OBS-A-DP1-T2::E::V1",
                    "span_text": "vehicle",
                    "source_start": 0,
                    "source_end": 7,
                    "surfaced_response_start": 0,
                    "chain_stage": "decision",
                },
                {
                    "source_span_id": "SPAN-ROAD",
                    "signal_id": "S-ROAD",
                    "observation_id": "OBS-A-DP1-T1",
                    "evidence_ref_id": "OBS-A-DP1-T1::E::SURR1",
                    "span_text": "open",
                    "source_start": 5,
                    "source_end": 9,
                    "surfaced_response_start": 40,
                    "chain_stage": "narrowing",
                },
                {
                    "source_span_id": "SPAN-A1",
                    "signal_id": "S-ALPHA",
                    "observation_id": "OBS-A-DP1-T1",
                    "evidence_ref_id": "OBS-A-DP1-T1::E::M1",
                    "span_text": "alpha",
                    "source_start": 0,
                    "source_end": 5,
                    "surfaced_response_start": 0,
                    "chain_stage": "framing",
                },
            ],
            "signal_occurrence_table": [
                {
                    "signal_occurrence_id": "OCC-ALPHA-1",
                    "signal_id": "S-ALPHA",
                    "observation_id": "OBS-A-DP1-T1",
                    "chain_step_id": "OBS-A-DP1-T1::C1",
                    "occurrence_ordinal": 1,
                    "canonical_y_start": 0,
                    "supplied_canonical_earliest_rank": True,
                },
                {
                    "signal_occurrence_id": "OCC-ALPHA-2",
                    "signal_id": "S-ALPHA",
                    "observation_id": "OBS-A-DP1-T1",
                    "chain_step_id": "OBS-A-DP1-T1::C2",
                    "occurrence_ordinal": 2,
                    "canonical_y_start": 15,
                    "supplied_canonical_earliest_rank": False,
                },
                {
                    "signal_occurrence_id": "OCC-ROAD-1",
                    "signal_id": "S-ROAD",
                    "observation_id": "OBS-A-DP1-T1",
                    "chain_step_id": "OBS-A-DP1-T1::C2",
                    "occurrence_ordinal": 1,
                    "canonical_y_start": 40,
                    "supplied_canonical_earliest_rank": True,
                },
                {
                    "signal_occurrence_id": "OCC-T2-1",
                    "signal_id": "S-T2",
                    "observation_id": "OBS-A-DP1-T2",
                    "chain_step_id": "OBS-A-DP1-T2::C1",
                    "occurrence_ordinal": 1,
                    "canonical_y_start": 0,
                    "supplied_canonical_earliest_rank": True,
                },
            ],
            "low_level_inventory_table": [
                {
                    "inventory_id": "I-ALPHA",
                    "agent_type_id": "AT-1",
                    "label": "Vehicle reliance",
                },
                {
                    "inventory_id": "I-ROAD",
                    "agent_type_id": "AT-1",
                    "label": "Road access",
                },
                {
                    "inventory_id": "I-T2",
                    "agent_type_id": "AT-1",
                    "label": "Vehicle availability",
                },
                {
                    "inventory_id": "I-OTHER",
                    "agent_type_id": "AT-2",
                    "label": "Other type inventory",
                },
            ],
            "inventory_membership_table": [
                {
                    "signal_id": "S-ALPHA",
                    "inventory_id": "I-ALPHA",
                    "agent_type_id": "AT-1",
                },
                {
                    "signal_id": "S-ROAD",
                    "inventory_id": "I-ROAD",
                    "agent_type_id": "AT-1",
                },
                {
                    "signal_id": "S-T2",
                    "inventory_id": "I-T2",
                    "agent_type_id": "AT-1",
                },
            ],
            "hierarchy_node_table": [
                {
                    "node_id": "N-ALPHA-1",
                    "agent_type_id": "AT-1",
                    "label": "Observed capacity",
                    "definition": "Evidence of available operational capacity.",
                    "inventory_ids": ["I-ALPHA"],
                    "source_node_ids": [],
                },
                {
                    "node_id": "N-ALPHA-2",
                    "agent_type_id": "AT-1",
                    "label": "Transport capacity",
                    "definition": "Ability to reach safety using available transport.",
                    "inventory_ids": ["I-ALPHA"],
                    "source_node_ids": ["N-ALPHA-1"],
                },
                {
                    "node_id": "N-T2",
                    "agent_type_id": "AT-1",
                    "label": "Transport capacity",
                    "inventory_ids": ["I-T2"],
                    "source_node_ids": [],
                },
                {
                    "node_id": "N-OTHER",
                    "agent_type_id": "AT-2",
                    "label": "Other root",
                    "inventory_ids": ["I-OTHER"],
                    "source_node_ids": [],
                },
            ],
            "high_level_category_table": [
                {
                    "highlevel_id": "C-READY",
                    "agent_type_id": "AT-1",
                    "highlevel_label": "Evacuation readiness",
                    "definition": "Capacity to carry out an evacuation decision.",
                },
                {
                    "highlevel_id": "C-CAPACITY",
                    "agent_type_id": "AT-1",
                    "highlevel_label": "Protective capacity",
                    "definition": "Resources that enable protective action.",
                },
                {
                    "highlevel_id": "C-OTHER",
                    "agent_type_id": "AT-2",
                    "highlevel_label": "Other control",
                },
            ],
            "low_to_high_mapping_table": [
                {
                    "signal_id": "S-ALPHA",
                    "inventory_id": "I-ALPHA",
                    "agent_type_id": "AT-1",
                    "highlevel_id": "C-READY",
                    "highlevel_label": "Evacuation readiness",
                },
                {
                    "signal_id": "S-ALPHA",
                    "inventory_id": "I-ALPHA",
                    "agent_type_id": "AT-1",
                    "highlevel_id": "C-CAPACITY",
                    "highlevel_label": "Protective capacity",
                },
                {
                    "signal_id": "S-ROAD",
                    "inventory_id": "I-ROAD",
                    "agent_type_id": "AT-1",
                    "highlevel_id": "C-READY",
                    "highlevel_label": "Evacuation readiness",
                },
                {
                    "signal_id": "S-T2",
                    "inventory_id": "I-T2",
                    "agent_type_id": "AT-1",
                    "highlevel_id": "C-CAPACITY",
                    "highlevel_label": "Protective capacity",
                },
            ],
        },
    }


def test_report_harness_summaries_and_keyed_payload_match_full_view(tmp_path, monkeypatch):
    measurement = _measurement()
    index = MeasurementViewIndex.build(measurement)
    observation = index.observations[0]
    context = observation['context']
    row = {
        'agent_id': observation['agent_id'],
        'decision_context_id': context['decision_context_id'],
        'decision_point': context['decision_point'],
        'tick': context['tick'],
        'task_ids': [context['task_id']],
        'trace_id': 'on-demand-step',
        'sequence': 1,
        'subagent_name': 'Task planner',
        'role': 'task_planner',
        'model': 'example/model',
        'provider': 'example',
        'status': 'completed',
        'input': {'distinctive_request': 'private processing request'},
        'output': {'distinctive_result': 'private processing result'},
    }
    database = sqlite3.connect(tmp_path / 'rows.sqlite3')
    database.execute('CREATE TABLE rows(ordinal INTEGER PRIMARY KEY, kind TEXT, payload TEXT)')
    database.execute('INSERT INTO rows VALUES(1,?,?)', ('harness_trace_table', json.dumps(row)))
    for ordinal, evidence in enumerate(measurement['provenance']['evidence_catalog_table'], start=2):
        database.execute('INSERT INTO rows VALUES(?,?,?)',
                         (ordinal, 'evidence_catalog_table', json.dumps(evidence)))
    database.commit()

    @contextmanager
    def open_test_measurement(_):
        yield SimpleNamespace(connection=database)

    monkeypatch.setattr(reports, 'open_measurement', open_test_measurement)
    monkeypatch.setattr(lookups, 'open_measurement', open_test_measurement)
    report = SimpleNamespace(source_record=SimpleNamespace(
        measurement={'measurement_sha256': 'fixture'}, run_dir=tmp_path))
    selected = [item['observation_id'] for item in index.observations_by_selection[
        (observation['agent_type_id'], typed_identity_token(observation['agent_id']),
         context['decision_point'])]]
    full = reports.hydrate_report_evidence(report, index, selected)
    summary = reports.hydrate_report_evidence(report, index, selected,
                                              include_harness_payloads=False)
    full_rows = full.harness_by_decision_context[context['decision_context_id']]
    summary_rows = summary.harness_by_decision_context[context['decision_context_id']]
    assert len(summary_rows) == len(full_rows) == 1
    assert all('input' not in row and 'output' not in row for row in summary_rows)
    for compact, original in zip(summary_rows, full_rows):
        loaded = reports.harness_payload(
            report, context['decision_context_id'], compact['_harness_ordinal'],
            trace_id=compact['trace_id'], sequence=compact['sequence'])
        assert loaded == original
        assert compact['input_bytes'] > 0 and compact['output_bytes'] > 0
    with pytest.raises(reports.ReportIntegrityError, match='unavailable or changed'):
        reports.harness_payload(report, context['decision_context_id'], 1,
                                trace_id='wrong', sequence=1)
    sidecar = lookups.ensure_evidence_lookup(report.source_record).path
    with sqlite3.connect(sidecar) as tampered:
        tampered.execute("UPDATE harness_lookup SET summary='{}' WHERE ordinal=1")
    with pytest.raises(reports.ReportIntegrityError, match='lookup is unavailable or changed'):
        reports.hydrate_report_evidence(report, index, selected,
                                        include_harness_payloads=False)
    assert not sidecar.exists()
    database.close()


def test_keyed_harness_read_rejects_wrong_identity(tmp_path):
    record, _ = report_fixture(tmp_path)
    report = reports.prepare_dataset_report(record)
    with pytest.raises(reports.ReportIntegrityError, match='identity is invalid'):
        reports.harness_payload(report, 'context', None, trace_id='trace', sequence=1)
