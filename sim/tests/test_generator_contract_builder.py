from __future__ import annotations

from simulation_engine.interface_designs import contract_builder_helpers as cbh
from simulation_engine.sub_agents.generator_settings import (
    DEFAULT_GENERATOR_MAX_TOOL_TASKS,
)


def _complete_generator_draft(**overrides: object) -> dict[str, object]:
    draft: dict[str, object] = {
        "schema_version": cbh.GENERATOR_CONTRACT_EDITOR_SCHEMA_VERSION,
        "contract_kind": cbh.CONTRACT_KIND_GENERATOR,
        "narrative": "",
        "behaviour_domain_context": "Prioritise public safety.",
        "role_operational_scope": "Coordinate visible hazard notifications.",
        "tool_planning_policy": "Notify relevant reachable responders.",
        "broadcast_policy": cbh.GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY,
        "max_tool_tasks": DEFAULT_GENERATOR_MAX_TOOL_TASKS,
        "content_requirements": "Include hazard, severity, and recommended action.",
        "tracking": cbh.default_generator_tracking(),
    }
    draft.update(overrides)
    return draft


def test_generator_draft_v3_has_only_redesigned_fields() -> None:
    draft = cbh.default_editor_draft(cbh.CONTRACT_KIND_GENERATOR)
    template_bundle = cbh.load_template_bundle(cbh.CONTRACT_KIND_GENERATOR)

    assert tuple(draft) == cbh.GENERATOR_EDITOR_DRAFT_FIELDS
    assert draft["schema_version"] == 3
    assert draft["broadcast_policy"] == (
        cbh.GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY
    )
    assert "profile" not in draft
    assert "profile" not in template_bundle
    assert "role_context" not in draft
    assert "task" not in draft


def test_generator_compilation_is_profile_free_and_round_trips() -> None:
    draft = _complete_generator_draft()
    contract = cbh.compile_contract_markdown(
        cbh.CONTRACT_KIND_GENERATOR,
        draft,
    )

    top_level_headings = [
        line for line in contract.splitlines() if line.startswith("# ")
    ]
    assert top_level_headings == ["# Prompt", "# Task"]
    assert "# Profile" not in contract
    assert "## Behaviour and Domain Context" in contract
    assert "## Role and Operational Scope" in contract
    assert "## Tool Planning Policy" in contract
    assert "### Broadcast Policy" in contract
    assert "### Content Requirements" in contract
    assert cbh.detect_unsupported_contract("generator", contract) is None

    loaded = cbh.load_canonical_editor_state("generator", contract)
    assert loaded["status"] == "loaded"
    assert loaded["draft"] == draft


def test_generator_broadcast_options_compile_deterministically() -> None:
    never_contract = cbh.compile_contract_markdown(
        "generator",
        _complete_generator_draft(
            broadcast_policy=cbh.GENERATOR_BROADCAST_NEVER
        ),
    )
    identical_contract = cbh.compile_contract_markdown(
        "generator",
        _complete_generator_draft(
            broadcast_policy=cbh.GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY
        ),
    )

    assert cbh.GENERATOR_BROADCAST_POLICY_INSTRUCTIONS[
        cbh.GENERATOR_BROADCAST_NEVER
    ] in never_contract
    assert cbh.GENERATOR_BROADCAST_POLICY_INSTRUCTIONS[
        cbh.GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY
    ] in identical_contract


def test_stored_v2_generator_draft_maps_without_rewriting_saved_contract() -> None:
    stored_v2 = {
        "schema_version": 2,
        "contract_kind": "generator",
        "narrative": "Imported generator",
        "role_context": "Coordinate hazards.",
        "profile": "Be concise and risk-aware.",
        "task": "Warn relevant responders.",
    }
    legacy_contract = cbh._compile_legacy_generator_markdown(
        stored_v2["role_context"],
        stored_v2["profile"],
        stored_v2["task"],
    )

    loaded = cbh.load_canonical_editor_state(
        "generator",
        legacy_contract,
        stored_draft=stored_v2,
        narrative=stored_v2["narrative"],
    )

    assert loaded["status"] == "migrated"
    assert loaded["draft"] == {
        "schema_version": 3,
        "contract_kind": "generator",
        "narrative": "Imported generator",
        "behaviour_domain_context": "Be concise and risk-aware.",
        "role_operational_scope": "Coordinate hazards.",
        "tool_planning_policy": "Warn relevant responders.",
        "broadcast_policy": cbh.GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY,
        "max_tool_tasks": DEFAULT_GENERATOR_MAX_TOOL_TASKS,
        "content_requirements": "",
        "tracking": cbh.default_generator_tracking(),
    }
    assert legacy_contract.count("# Profile") == 1
    assert "# Profile" not in loaded["compiled_markdown"]


def test_legacy_generator_contract_without_stored_draft_is_migrated() -> None:
    legacy_contract = cbh._compile_legacy_generator_markdown(
        "Coordinate hazards.",
        "Be concise.",
        "Warn responders.",
    )

    loaded = cbh.load_canonical_editor_state("generator", legacy_contract)

    assert loaded["status"] == "migrated"
    assert loaded["draft"]["behaviour_domain_context"] == "Be concise."
    assert loaded["draft"]["role_operational_scope"] == "Coordinate hazards."
    assert loaded["draft"]["tool_planning_policy"] == "Warn responders."
    assert loaded["draft"]["content_requirements"] == ""


def test_agent_contract_format_is_unchanged() -> None:
    contract = cbh.build_contract_markdown(
        cbh.CONTRACT_KIND_AGENT,
        "Coordinate locally.",
        "Be concise.",
        "Inspect current context.",
    )

    top_level_headings = [
        line for line in contract.splitlines() if line.startswith("# ")
    ]
    assert top_level_headings == ["# Prompt", "# Profile", "# Task"]
    assert cbh.detect_unsupported_contract("agent", contract) is None


def test_generator_tracking_sections_are_dynamic_and_round_trip() -> None:
    cases = (
        (
            {
                "trend": {
                    "enabled": True,
                    "directive": "Track crime_rate as a numerical trend.",
                },
                "snapshot": {"enabled": False, "directive": "stale"},
            },
            ["## Trend Tracking"],
        ),
        (
            {
                "trend": {"enabled": False, "directive": "stale"},
                "snapshot": {
                    "enabled": True,
                    "directive": "Maintain the current JSON snapshot.",
                },
            },
            ["## Snapshot Tracking"],
        ),
        (
            {
                "trend": {
                    "enabled": True,
                    "directive": "Track crime_rate as a numerical trend.",
                },
                "snapshot": {
                    "enabled": True,
                    "directive": "Maintain the current JSON snapshot.",
                },
            },
            ["## Trend Tracking", "## Snapshot Tracking"],
        ),
    )

    for tracking, expected_headings in cases:
        draft = _complete_generator_draft(tracking=tracking)
        contract = cbh.compile_contract_markdown("generator", draft)

        assert "# Tracking" in contract
        for heading in expected_headings:
            assert heading in contract
        if "## Trend Tracking" not in expected_headings:
            assert "## Trend Tracking" not in contract
            assert "stale" not in contract
        if "## Snapshot Tracking" not in expected_headings:
            assert "## Snapshot Tracking" not in contract
            assert "stale" not in contract

        loaded = cbh.load_canonical_editor_state("generator", contract)
        assert loaded["status"] == "loaded"
        assert loaded["draft"] == cbh.normalize_editor_draft(
            draft,
            contract_kind="generator",
        )


def test_unchecked_tracking_clears_directives_and_emits_no_schema() -> None:
    draft = _complete_generator_draft(
        tracking={
            "trend": {"enabled": False, "directive": "must disappear"},
            "snapshot": {"enabled": False, "directive": "must disappear"},
        }
    )

    normalized = cbh.normalize_editor_draft(
        draft,
        contract_kind="generator",
    )
    contract = cbh.compile_contract_markdown("generator", normalized)

    assert normalized["tracking"] == cbh.default_generator_tracking()
    assert "# Tracking" not in contract
    assert "must disappear" not in contract


def test_runtime_parser_emits_only_enabled_tracking_directives() -> None:
    contract = cbh.compile_contract_markdown(
        "generator",
        _complete_generator_draft(
            tracking={
                "trend": {
                    "enabled": True,
                    "directive": "Track crime_rate.",
                },
                "snapshot": {
                    "enabled": False,
                    "directive": "stale",
                },
            }
        ),
    )

    parsed = cbh.parse_generator_runtime_contract_sections(contract)

    assert parsed["tracking_directives"] == {"trend": "Track crime_rate."}
    assert "snapshot" not in parsed["tracking_directives"]


def test_runtime_parser_accepts_materialized_directives_without_disabled_keys() -> None:
    parsed = cbh.parse_generator_runtime_contract_sections(
        {
            "prompt": "Monitor.",
            "task": "Assess.",
            "tracking_directives": {
                "trend": "Track crime_rate.",
                "snapshot": "",
                "unknown": "ignore",
            },
        }
    )

    assert parsed == {
        "prompt": "Monitor.",
        "task": "Assess.",
        "tracking_directives": {"trend": "Track crime_rate."},
    }
