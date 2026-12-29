from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import (
    build_fixture,
)
from reflection_engine.Reflection_engine_main import reflection_measurement
from reflection_engine.Reflection_engine_main.processing.hierarchical_consolidator import (
    GROUP_FIELDS,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    DEFAULT_CONTEXT_CONTROLS,
    ReflectionMeasurementError,
    _measurement_digest,
    run_reflection_measurement,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import (
    ReflectionRunStore,
)
from reflection_engine.tests.semantic_embedding_test_support import (
    distinct_label_embeddings,
)


def _payload() -> dict[str, Any]:
    payload = build_fixture("smoke")
    for agent in payload["agents"]:
        agent["agent_type"] = "Citizen"
    return payload


def _atomic_batch(request: dict[str, Any]) -> dict[str, Any]:
    return {
        "results": [
            {
                "item_id": item["item_id"],
                "atoms": [
                    {
                        "text": item["context"]["segment_text"],
                        "source_start": 0,
                        "source_end": len(item["context"]["segment_text"]),
                        "local_label": "contextual evidence",
                        "semantic_label": "positive",
                        "atomic_note": "Frozen repair fixture signal.",
                        "confidence": "high",
                    }
                ],
            }
            for item in request["items"]
        ]
    }


def _source_measurement() -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the shape of a legacy all-failed artifact without producing one.

    The current runtime must reject an all-Agent-type consolidation failure, so a
    repair test cannot ask the runtime to create the invalid historical state it
    is intended to repair.  Start from a valid frozen signal ledger and strip the
    semantic result instead.
    """

    payload = _payload()
    measurement = run_reflection_measurement(
        payload,
        llm_options={
            "atomic_batch_labeler": _atomic_batch,
            "hierarchical_llm": _oracle,
            "semantic_embedding_callable": distinct_label_embeddings,
        },
    )
    tables = measurement["tables"]
    for table_name in (
        "high_level_category_table",
        "low_to_high_mapping_table",
        "signal_category_mapping_table",
        "low_level_inventory_table",
        "inventory_membership_table",
        "hierarchy_node_table",
        "hierarchy_checkpoint_table",
        "hierarchy_raw_response_table",
        "dictionary_version_table",
        "category_presence_table",
    ):
        tables[table_name] = []

    failure_reason = "fixture consolidation failure"
    tables["semantic_terminal_failure_table"] = []
    profile_by_id: dict[str, dict[str, Any]] = {}
    for profile in tables["observation_profile_table"]:
        profile["profile_status"] = "semantic_failure"
        profile["semantic_error"] = failure_reason
        profile["highlevel_ids"] = []
        profile["categories"] = []
        profile_by_id[str(profile["observation_id"])] = profile
    for observation in measurement["observations"]:
        observation["frozen_profile"] = deepcopy(
            profile_by_id[str(observation["observation_id"])]
        )
    for collection in (
        measurement["agent_types"],
        tables["agent_type_scope_table"],
    ):
        for agent_type in collection:
            agent_type["category_count"] = 0
            agent_type["semantic_failure_count"] = int(
                agent_type.get("observation_count", 0)
            )
    measurement["counts"]["frozen_profile_count"] = 0
    measurement["counts"]["semantic_failure_count"] = len(
        measurement["observations"]
    )
    assert measurement["tables"]["low_level_signal_table"]
    assert not measurement["tables"]["high_level_category_table"]
    assert measurement["counts"]["semantic_failure_count"] > 0
    measurement["tables"]["processing_event_table"].append(
        {
            "agent_type_id": measurement["agent_types"][0]["agent_type_id"],
            "phase": "high_level_consolidation",
            "status": "failed",
            "attempt_index": 3,
            "error": "fixture consolidation failure",
            "table_schema": "reflection_symbolic_tables",
        }
    )
    measurement["measurement_sha256"] = _measurement_digest(measurement)
    return payload, measurement


def _oracle(wire: dict[str, Any]) -> dict[str, Any]:
    refs = [row[0] for row in wire["items"]["rows"]]
    return {
        "groups": {
            "fields": GROUP_FIELDS,
            "rows": [["Contextual Evidence", "Shared contextual evidence.", refs]],
        },
    }


def test_all_failed_measurement_cannot_be_finalized_as_zero_cohort_artifact(
    tmp_path: Path,
) -> None:
    payload, measurement = _source_measurement()
    store = ReflectionRunStore(tmp_path / "results")
    source_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
    draft = store.create_measurement_draft(
        run_id="failed_consolidation",
        uploaded_file_name="failed.json",
        uploaded_file_hash=hashlib.sha256(source_bytes).hexdigest(),
        uploaded_json=payload,
        source_uploaded_json=payload,
        measurement=measurement,
    )
    state = next(iter(draft.agent_type_states.values()))
    with pytest.raises(ReflectionMeasurementError, match="Cannot build cohorts"):
        store.apply_measurement_controls(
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
    preserved = store.load_measurement_draft(draft.run_id)
    assert preserved.status == "awaiting_controls"
    assert preserved.revision == 0
