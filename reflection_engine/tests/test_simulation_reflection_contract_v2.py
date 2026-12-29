from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from reflection_engine.Reflection_engine_main.v2_contract import (
    load_evidence_family_registry,
    load_reflection_v2_contract_manifest,
    normalize_v2_payload,
)
from reflection_engine.tests.test_reflection_signal_pipeline_v2 import v2_payload


def test_registry_is_exhaustive_and_manifest_accepts_current_revision() -> None:
    registry = load_evidence_family_registry()
    assert [item["prefix"] for item in registry["families"]] == [
        "M",
        "L",
        "V",
        "P",
        "SURR",
    ]
    manifest = load_reflection_v2_contract_manifest()
    assert manifest["current_simulation_producer_revision"] in (
        manifest["accepted_simulation_producer_revisions"]
    )


def test_legacy_generic_v2_without_producer_revision_remains_readable() -> None:
    assert normalize_v2_payload(v2_payload()).answer_units


def test_simulation_revision_is_checked_before_normalization() -> None:
    payload = deepcopy(v2_payload())
    payload["producer"] = {
        "system": "simulation_engine",
        "schema_version": "simulation_reflection_collector.v2",
    }
    payload["contract_revision"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="Unsupported Simulation"):
        normalize_v2_payload(payload)

    manifest = load_reflection_v2_contract_manifest()
    payload["contract_revision"] = manifest["current_simulation_producer_revision"]
    assert normalize_v2_payload(payload).answer_units


def test_portable_contract_example_is_executable() -> None:
    payload = json.loads((Path(__file__).parent / "fixtures/reflection_contract_example.json").read_text())
    context = normalize_v2_payload(payload)
    aliases = {
        step.alias
        for unit in context.answer_units
        for step in unit.chain_steps
    }

    assert len(context.answer_units) == 2
    assert aliases == {"M1", "L1", "V1", "P1", "SURR1"}
