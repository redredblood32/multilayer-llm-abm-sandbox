from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import pytest

from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import (
    FIXTURE_SPECS,
    build_fixture,
)
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    MODEL_CAPABILITIES,
    REFLECTION_LLM_ROLES,
    REFLECTION_LLM_SCHEMA_VERSION,
    coerce_reflection_llm_descriptor,
    default_reflection_llm_descriptor,
    provider_model_map,
    validate_reflection_llm_configuration,
)
from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import (
    LockedReflectionLLMClient,
    ReflectionOpenRouterProvider,
)
from reflection_engine.Reflection_engine_main.llm_client import (
    OpenRouterReflectionClient,
    ReflectionLLMClient,
)
from reflection_engine.Reflection_engine_main.reflection_pipeline import (
    run_reflection_pipeline,
)
from reflection_engine.Reflection_engine_main.reflection_upload import (
    parse_reflection_upload,
)
from reflection_engine.Reflection_engine_main.v2_contract import (
    normalize_v2_payload,
)
from sim.simulation_engine.contracts.reflection_v2_contract import (
    validate_reflection_signals_payload,
)
from sim.simulation_engine.llm.llm_model_capabilities_sim_engine import (
    MODEL_CAPABILITIES as SIMULATION_MODEL_CAPABILITIES,
)


FIXTURE_DIR = (
    Path(__file__).resolve().parents[1]
    / "Reflection_engine_UI"
    / "fixtures"
)
EXPECTED = {
    "smoke": (4, 1, 12),
    "deep": (12, 3, 108),
    "edge_cases": (6, 2, 36),
}


def _fixture_path(tier: str) -> Path:
    return FIXTURE_DIR / str(FIXTURE_SPECS[tier]["file_name"])


def _atomic_labeler(context: dict) -> dict:
    text = context["segment_text"]
    return {
        "atoms": [
            {
                "text": text,
                "source_start": 0,
                "source_end": len(text),
                "local_label": f"{context['source_family']} wildfire evidence",
                "semantic_label": "mixed",
                "atomic_note": "The complete fixture segment contributes one signal.",
                "confidence": "high",
            }
        ]
    }


def _highlevel_consolidator(context: dict) -> dict:
    return {
        "categories": [
            {
                "highlevel_key": "evacuation_condition",
                "highlevel_label": "Evacuation condition",
                "definition": "A condition shaping wildfire evacuation behaviour.",
            }
        ],
        "mappings": [
            {
                "signal_id": signal["signal_id"],
                "highlevel_key": "evacuation_condition",
                "confidence": "high",
                "rationale": "The evidence shapes the household evacuation decision.",
            }
            for signal in context["signals"]
        ],
    }


def _locked_configuration() -> dict:
    return validate_reflection_llm_configuration(
        {
            "schema": REFLECTION_LLM_SCHEMA_VERSION,
            **{
                role: default_reflection_llm_descriptor()
                for role in REFLECTION_LLM_ROLES
            },
            "all_locked": True,
        }
    )


@pytest.mark.parametrize("tier", ["smoke", "deep", "edge_cases"])
def test_generated_fixtures_are_current_strict_uploads(tier: str) -> None:
    path = _fixture_path(tier)
    payload = json.loads(path.read_text(encoding="utf-8"))
    rebuilt = build_fixture(tier)
    agents, decisions_per_agent, answer_count = EXPECTED[tier]

    assert payload == rebuilt
    assert set(payload) == {
        "schema_version",
        "run_id",
        "contract_revision",
        "producer",
        "simulation_context",
        "agents",
    }
    assert not {
        "low_level_signal_table",
        "numerical_vector_table",
        "cluster_assignment_table",
        "flagged_agent_table",
    }.intersection(payload)
    assert validate_reflection_signals_payload(payload) == payload

    normalized = normalize_v2_payload(payload)
    preview = parse_reflection_upload(path.read_bytes(), path.name)
    assert preview.agent_count == agents
    assert preview.decision_context_count == agents * decisions_per_agent
    assert preview.answer_count == answer_count
    assert len(normalized.answer_units) == answer_count
    assert preview.memory_count > 0
    assert preview.memory_agent_count == agents

    families = {
        family
        for unit in normalized.answer_units
        for family, rows in unit.evidence_catalog.items()
        if rows
    }
    assert families == {"M", "L", "V", "P", "SURR"}


@pytest.mark.parametrize(
    ("tier", "expected_statuses"),
    [
        ("smoke", {"ready": 12}),
        ("deep", {"ready": 108}),
        ("edge_cases", {"ready": 29, "outcome_only": 4, "rejected": 3}),
    ],
)
def test_fixtures_populate_agent_view_tables(
    tier: str,
    expected_statuses: dict[str, int],
) -> None:
    payload = json.loads(_fixture_path(tier).read_text(encoding="utf-8"))
    tables = run_reflection_pipeline(
        payload,
        llm_configuration=_locked_configuration(),
        llm_options={
            "atomic_labeler": _atomic_labeler,
            "highlevel_consolidator": _highlevel_consolidator,
            "run_clustering": True,
            "clustering_config": {
                "som_epochs": 2,
                "kmeans_trials": 2,
                "k_max": 3,
            },
        },
    )

    statuses = Counter(
        row["answer_status"] for row in tables["response_table"]
    )
    assert dict(statuses) == expected_statuses
    assert tables["low_level_signal_table"]
    assert tables["signal_occurrence_table"]
    assert tables["translation_layer_table"]
    assert tables["numerical_vector_table"]
    assert tables["vector_trace_table"]
    assert tables["simulation_tool_call_table"]
    assert tables["agent_memory_table"]
    assert tables["cluster_model_summary_table"]
    assert tables["cluster_assignment_table"]
    assert tables["grid_state_table"]
    assert tables["agent_placement_table"]
    assert tables["group_action_table"]
    assert any(
        row["allowed"] is False
        for row in tables["simulation_tool_call_table"]
    )
    assert any(
        row["carryover_type"] == "direct_same_decision"
        for row in tables["direct_carryover_table"]
    )
    if tier != "smoke":
        assert any(
            row["carryover_type"] == "direct_cross_decision"
            for row in tables["direct_carryover_table"]
        )


def test_deep_fixture_keeps_slots_contracts_and_comparison_cohorts_stable() -> None:
    payload = json.loads(_fixture_path("deep").read_text(encoding="utf-8"))
    contexts = normalize_v2_payload(payload)

    per_ordinal: dict[int, set[tuple[str, str, str]]] = {
        1: set(),
        2: set(),
        3: set(),
    }
    for agent in payload["agents"]:
        assert len(agent["decisions"]) == 3
        assert len({decision["decision_context_id"] for decision in agent["decisions"]}) == 3
        for decision in agent["decisions"]:
            for task in decision["tasks"]:
                per_ordinal[task["task_ordinal"]].add(
                    (
                        task["answer_slot_id"],
                        task["answer_slot_basis"]["basis_sha256"],
                        task["outcome_contract_sha256"],
                    )
                )
    assert all(len(contracts) == 1 for contracts in per_ordinal.values())

    cohort_sizes = Counter(
        unit.comparison_group_id for unit in contexts.answer_units
    )
    assert len(cohort_sizes) == 9
    assert set(cohort_sizes.values()) == {12}
    assert len({unit.agent_id for unit in contexts.answer_units}) == 12


def test_reflection_catalogue_defaults_and_descriptor_are_locked_and_secret_free() -> None:
    def catalogue_signature(catalogue):
        return [
            (
                item.provider,
                item.model,
                item.aliases,
                item.reasoning.choices if item.reasoning else None,
                item.reasoning.default if item.reasoning else None,
                item.reasoning.mode if item.reasoning else None,
                item.structured_output_mode,
                item.selectable,
            )
            for item in catalogue
        ]

    assert catalogue_signature(MODEL_CAPABILITIES) == catalogue_signature(
        SIMULATION_MODEL_CAPABILITIES
    )
    assert DEFAULT_PROVIDER == "openrouter"
    assert DEFAULT_MODEL == "deepseek/deepseek-v4-pro"
    assert DEFAULT_MODEL in provider_model_map()["openrouter"]

    configuration = _locked_configuration()
    assert set(configuration) == {
        "schema",
        *REFLECTION_LLM_ROLES,
        "all_locked",
    }
    descriptor = configuration["signal_decomposition"]
    assert descriptor["provider"] == "openrouter"
    assert descriptor["model"] == "deepseek/deepseek-v4-pro"
    assert descriptor["timeout"] == 120
    assert descriptor["concurrent_requests"] == 8
    assert descriptor["request_kwargs"]["temperature"] == 0.0
    assert descriptor["request_kwargs"]["max_tokens"] == 10000
    assert descriptor["request_kwargs"]["reasoning_effort"] == "xhigh"
    serialized = json.dumps(configuration).casefold()
    assert "apikey" not in serialized
    assert "fixture-only-key" not in serialized

    invalid = json.loads(json.dumps(configuration))
    invalid["consolidation"]["apikey"] = "must-not-enter-descriptor"
    with pytest.raises(ValueError, match="fields are invalid"):
        validate_reflection_llm_configuration(invalid)

    maximum = json.loads(json.dumps(configuration))
    maximum["signal_decomposition"]["concurrent_requests"] = 30
    assert validate_reflection_llm_configuration(maximum)[
        "signal_decomposition"
    ]["concurrent_requests"] == 30
    too_many = json.loads(json.dumps(configuration))
    too_many["consolidation"]["concurrent_requests"] = 31
    with pytest.raises(ValueError, match="from 1 through 30"):
        validate_reflection_llm_configuration(too_many)

    openai = json.loads(json.dumps(configuration))
    openai["consolidation"].update(
        provider="openai",
        model="gpt-5.2",
        concurrent_requests=1,
    )
    assert validate_reflection_llm_configuration(openai)["consolidation"][
        "concurrent_requests"
    ] == 1
    openai["consolidation"]["concurrent_requests"] = 2
    with pytest.raises(ValueError, match="must equal 1 for openai"):
        validate_reflection_llm_configuration(openai)

    with pytest.raises(ValueError, match="fields are invalid"):
        validate_reflection_llm_configuration(
            {
                "schema_version": "reflection_llm_configuration.v1",
                "reflection": default_reflection_llm_descriptor(),
                "all_locked": True,
            }
        )

    wrong_roles = _locked_configuration()
    del wrong_roles["consolidation"]
    wrong_roles["reflection"] = default_reflection_llm_descriptor()
    with pytest.raises(ValueError, match="fields are invalid"):
        validate_reflection_llm_configuration(wrong_roles)

    # Single-model consumers accept bare descriptors and reject bundles.
    assert (
        coerce_reflection_llm_descriptor(configuration["consolidation"])
        == configuration["consolidation"]
    )
    with pytest.raises(ValueError, match="multi-role"):
        coerce_reflection_llm_descriptor(configuration)


def test_reflection_router_translates_reasoning_and_preserves_legacy_factory(
    tmp_path: Path,
) -> None:
    provider = ReflectionOpenRouterProvider(
        model="deepseek/deepseek-v4-pro",
        config={"apikey": "fixture-only-key"},
        request_timeout=120,
    )
    payload, timeout = provider._payload(
        "Return JSON.",
        request_kwargs={
            "temperature": 0.0,
            "max_tokens": 10000,
            "reasoning_effort": "xhigh",
        },
    )
    assert payload["reasoning"] == {"effort": "xhigh"}
    assert payload["max_tokens"] == 10000
    assert payload["temperature"] == 0.0
    assert timeout == 120

    (tmp_path / "openrouter.json").write_text(
        json.dumps({"apikey": "fixture-only-key"}),
        encoding="utf-8",
    )
    locked = LockedReflectionLLMClient(
        _locked_configuration()["signal_decomposition"],
        config_dir=tmp_path,
    )
    routed = locked.route()
    assert routed.provider_name == "openrouter"
    assert routed.model_name == "deepseek/deepseek-v4-pro"

    legacy_path = tmp_path / "legacy_config.json"
    legacy_path.write_text(
        json.dumps(
            {
                "active_provider": "openrouter",
                "openrouter": {
                    "apikey": "fixture-only-key",
                    "model": "z-ai/glm-5.1",
                    "max_tokens": 10000,
                },
            }
        ),
        encoding="utf-8",
    )
    legacy = ReflectionLLMClient.from_config(config_path=legacy_path)
    assert isinstance(legacy, OpenRouterReflectionClient)
