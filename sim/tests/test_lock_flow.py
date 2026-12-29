from __future__ import annotations

import pytest

from simulation_engine.interface_designs.lock_flow import (
    abm_design_unlock_is_blocked,
    abm_progress_is_locked,
    grid_unlock_is_blocked,
    llm_unlock_is_blocked,
    network_unlock_is_blocked,
    runtime_policy_unlock_is_blocked,
)


@pytest.mark.parametrize(
    "key",
    (
        "grid_lock",
        "abm_spawn_design_locked",
        "abm_design_locked",
        "lifecycle_locked",
        "exposure_locked",
        "sim_loop_locked",
    ),
)
def test_abm_progress_blocks_llm_unlock(key: str) -> None:
    state = {key: True}

    assert abm_progress_is_locked(state)
    assert llm_unlock_is_blocked(state)


def test_network_unlock_requires_provider_and_all_later_locks_to_unwind() -> None:
    assert network_unlock_is_blocked({"provider_locked": True})
    assert network_unlock_is_blocked({"llm_locked": True})
    assert network_unlock_is_blocked({"exposure_locked": True})
    assert not network_unlock_is_blocked({})


def test_grid_unlock_excludes_upstream_llm_but_includes_every_local_lock() -> None:
    assert not grid_unlock_is_blocked(
        {"provider_locked": True, "llm_locked": True, "grid_lock": True}
    )
    for key in (
        "abm_spawn_design_locked",
        "abm_design_locked",
        "lifecycle_locked",
        "exposure_locked",
        "sim_loop_locked",
    ):
        assert grid_unlock_is_blocked({key: True})


def test_abm_unlock_depends_on_runtime_policies_and_loop_not_llm() -> None:
    assert not abm_design_unlock_is_blocked(
        {"provider_locked": True, "llm_locked": True}
    )
    assert abm_design_unlock_is_blocked({"lifecycle_locked": True})
    assert abm_design_unlock_is_blocked({"exposure_locked": True})
    assert abm_design_unlock_is_blocked({"sim_loop_locked": True})


def test_runtime_policy_siblings_depend_only_on_active_run() -> None:
    assert not runtime_policy_unlock_is_blocked(
        {
            "provider_locked": True,
            "llm_locked": True,
            "lifecycle_locked": True,
            "exposure_locked": True,
        }
    )
    assert not runtime_policy_unlock_is_blocked({"sim_loop_locked": True})
    assert runtime_policy_unlock_is_blocked({"simulation_headless_project_active": True})
