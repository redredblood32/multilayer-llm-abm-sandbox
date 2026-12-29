from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from reflection_engine.Reflection_engine_main import comparability_cohorts as cc
from reflection_engine.Reflection_engine_main.comparability_ingestion import (
    INDEX_SCHEMA_VERSION,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
LANDING_PAGE = (
    REPO_ROOT
    / "reflection_engine"
    / "Reflection_engine_UI"
    / "reflection_landing.py"
)


def _observation(index: int, **changes):
    row = {
        "observation_id": f"ctx-{index}::T1",
        "run_id": "cohort-test",
        "agent_id": f"agent-{index}",
        "agent_type": "Citizen",
        "decision_context_id": f"ctx-{index}",
        "decision_point": 1,
        "tick": 1,
        "abm_colour": "yellow",
        "contacted_before_decision": False,
        "full_task_id": "FT_one",
        "routed_task_id": "RT_one",
        "action_space_id": "AS_one",
        "source_answer_slot_id": "slot-one",
        "source_answer_slot_basis_sha256": "a" * 64,
        "source_authored_item_id": "A1",
        "task_id": "T1",
        "task_ordinal": 1,
        "answer": {"key": "YES", "label": "Yes"},
    }
    row.update(changes)
    return row


def _index(*rows):
    return {
        "schema_version": INDEX_SCHEMA_VERSION,
        "run_id": "cohort-test",
        "source_schema_version": "reflection_signals.v2",
        "detected_colours": ["yellow"],
        "counts": {},
        "full_task_catalog": {},
        "routed_task_catalog": {},
        "action_space_catalog": {},
        "observations": list(rows),
    }


def test_defaults_and_exact_and_matching_are_deterministic() -> None:
    source = _index(
        _observation(1),
        _observation(2, contacted_before_decision=True),
        _observation(3, abm_colour="red"),
    )
    original = deepcopy(source)

    first = cc.build_comparison_cohorts(source)
    reordered = cc.build_comparison_cohorts(
        {**source, "observations": list(reversed(source["observations"]))}
    )

    assert first == reordered
    assert first["controls"] == cc.DEFAULT_COMPARABILITY_CONTROLS
    assert first["counts"]["cohort_count"] == 2
    assert source == original
    yellow = next(
        row
        for row in first["cohort_catalog"].values()
        if row["enabled_values"]["abm_colour"] == "yellow"
    )
    assert yellow["observation_count"] == 2
    assert yellow["contacted_before_decision_values"] == [False, True]


def test_control_change_changes_membership_without_merging_missing_values() -> None:
    source = _index(
        _observation(1),
        _observation(2, contacted_before_decision=True),
        _observation(3, abm_colour=None),
    )
    controls = dict(cc.DEFAULT_COMPARABILITY_CONTROLS)
    controls["contacted_before_decision"] = True

    plan = cc.build_comparison_cohorts(source, controls)

    assert plan["counts"]["cohort_count"] == 2
    assert plan["counts"]["eligible_observation_count"] == 2
    assert plan["counts"]["ineligible_observation_count"] == 1
    assert plan["ineligible_observations"][0]["missing_enabled_fields"] == [
        "abm_colour"
    ]


def test_all_controls_disabled_creates_one_broad_cohort() -> None:
    controls = {field: False for field in cc.CONTROL_FIELDS}
    plan = cc.build_comparison_cohorts(
        _index(
            _observation(1),
            _observation(2, agent_type="Responder", abm_colour=None),
        ),
        controls,
    )

    assert plan["counts"]["cohort_count"] == 1
    record = next(iter(plan["cohort_catalog"].values()))
    assert record["enabled_values"] == {}
    assert record["agent_types"] == ["Citizen", "Responder"]


def test_controls_are_exact_booleans() -> None:
    with pytest.raises(cc.ComparabilityCohortError, match="exactly"):
        cc.build_comparison_cohorts(_index(_observation(1)), {"agent_type": True})
    invalid = dict(cc.DEFAULT_COMPARABILITY_CONTROLS)
    invalid["agent_type"] = 1
    with pytest.raises(cc.ComparabilityCohortError, match="must be Boolean"):
        cc.build_comparison_cohorts(_index(_observation(1)), invalid)


def test_truncated_id_collision_fails_closed(monkeypatch) -> None:
    digests = iter(["a" * 64, "a" * 24 + "b" * 40])
    monkeypatch.setattr(cc, "_sha256_hex", lambda _value: next(digests))
    with pytest.raises(cc.ComparabilityCohortError, match="collision"):
        cc.build_comparison_cohorts(
            _index(_observation(1), _observation(2, abm_colour="red"))
        )


def test_streamlit_wiring_exposes_current_analysis_and_dashboard_controls() -> None:
    landing_source = LANDING_PAGE.read_text(encoding="utf-8")
    assert "render_comparability_configuration" not in landing_source
    assert '"Run selected analyses"' in landing_source
    assert 'label="Open dashboard"' in landing_source
    assert '"Confirm delete"' in landing_source
    assert "run_store.delete_run(run_id)" in landing_source
