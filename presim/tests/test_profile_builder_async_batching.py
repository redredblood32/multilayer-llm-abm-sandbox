from __future__ import annotations

import asyncio
import json
import unittest

from pre_simulation.profile_builder.agents.agent import (
    BatchBuildResult,
    BuilderAgent,
    BuilderPathRequest,
)
from pre_simulation.profile_builder.domain.config import (
    Config,
    DegeneracyConfig,
    MMRConfig,
    PopulationConfig,
    SteeringConfig,
    TerminationConfig,
    ValueConfig,
    VariableConfig,
)
from pre_simulation.profile_builder.domain.state import Profile
from pre_simulation.profile_builder.llm.llm_model_capabilities_data_sampler import (
    BUILDER_REQUEST_PROFILE_CAPACITY,
    HOSTED_BUILDER_CONCURRENCY_DEFAULT,
    HOSTED_BUILDER_CONCURRENCY_MAX,
    normalise_builder_concurrency,
)
from pre_simulation.profile_builder.orchestration.backened_orchesrtator import (
    _pack_builder_request_batches,
    advance_builder_async,
    create_builder_state,
)


def _config() -> Config:
    return Config(
        population=PopulationConfig(
            N=20,
            variables=(
                VariableConfig(
                    variable="age",
                    values=(
                        ValueConfig("18_24", 0.5, 10, 0.03, None),
                        ValueConfig("35_44", 0.5, 10, 0.03, None),
                    ),
                ),
            ),
        ),
        steering=SteeringConfig(eta=5.0, kappa=6.8, alpha=30.0, beta=1.0),
        termination=TerminationConfig(0.07, 0.03, None, 25, 0.002, 1.0, 300),
        degeneracy=DegeneracyConfig(0.08, 3, 15),
        mmr=MMRConfig(0.65, 6.0, 1e-8),
    )


def _profiles(*paths: tuple[str, ...]) -> list[Profile]:
    return [
        Profile(path=path, narrative={}, raw_response="", step_accepted=index)
        for index, path in enumerate(paths)
    ]


class _PackedBuilder:
    def __init__(self) -> None:
        self.calls: list[tuple[BuilderPathRequest, ...]] = []
        self.active = 0
        self.max_active = 0

    async def build_profile_batch_async(self, requests, _config):
        normalized = tuple(requests)
        self.calls.append(normalized)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0.002 if normalized[0].path == ("A",) else 0)
            narratives = [
                {"source_path": request.path[0], "copy": copy_index}
                for request in normalized
                for copy_index in range(request.count)
            ]
            return BatchBuildResult(
                narratives=narratives,
                raw_response=json.dumps({"profiles": narratives}),
                errors=[""] * len(narratives),
            )
        finally:
            self.active -= 1


class ProfileBuilderRequestPackingTests(unittest.TestCase):
    def test_duplicate_groups_fill_then_share_remaining_capacity(self) -> None:
        state = create_builder_state(_profiles(*([("A",)] * 6), *([("B",)] * 7)))
        self.assertEqual(len(state.request_batches), 2)
        self.assertEqual(
            [(group.path, len(group.profile_indices)) for group in state.request_batches[0].groups],
            [(('A',), 6), (('B',), 4)],
        )
        self.assertEqual(
            [(group.path, len(group.profile_indices)) for group in state.request_batches[1].groups],
            [(('B',), 3)],
        )

    def test_large_group_is_split_at_profile_capacity(self) -> None:
        groups = {("A",): list(range(23))}
        batches = _pack_builder_request_batches(groups, [("A",)])
        self.assertEqual(
            [batch.profile_count for batch in batches],
            [BUILDER_REQUEST_PROFILE_CAPACITY, BUILDER_REQUEST_PROFILE_CAPACITY, 3],
        )

    def test_hosted_concurrency_policy_defaults_and_clamps(self) -> None:
        self.assertEqual(
            normalise_builder_concurrency("openai"),
            HOSTED_BUILDER_CONCURRENCY_DEFAULT,
        )
        self.assertEqual(
            normalise_builder_concurrency("openrouter", 999),
            HOSTED_BUILDER_CONCURRENCY_MAX,
        )
        self.assertEqual(normalise_builder_concurrency("ollama", 30), 1)

    def test_async_batches_map_back_to_original_profiles(self) -> None:
        state = create_builder_state(_profiles(*([("A",)] * 6), *([("B",)] * 7)))
        builder = _PackedBuilder()
        snapshot = asyncio.run(
            advance_builder_async(
                state,
                builder,
                _config(),
                concurrent_requests=15,
            )
        )
        self.assertTrue(snapshot["completed"])
        self.assertEqual(snapshot["builder_calls"], 2)
        self.assertEqual(snapshot["paths_completed"], 2)
        self.assertEqual(snapshot["profiles_built"], 13)
        self.assertEqual(
            [profile.narrative["source_path"] for profile in state.source_profiles],
            ["A"] * 6 + ["B"] * 7,
        )

    def test_concurrency_one_still_uses_mixed_path_packing(self) -> None:
        state = create_builder_state(_profiles(*([("A",)] * 6), *([("B",)] * 7)))
        builder = _PackedBuilder()
        first = asyncio.run(
            advance_builder_async(
                state,
                builder,
                _config(),
                concurrent_requests=1,
            )
        )
        self.assertFalse(first["completed"])
        self.assertEqual(first["profiles_built"], 10)
        self.assertEqual(first["builder_calls"], 1)
        self.assertEqual(
            [(request.path, request.count) for request in builder.calls[0]],
            [(('A',), 6), (('B',), 4)],
        )

    def test_concurrent_wave_never_exceeds_configured_limit(self) -> None:
        paths = tuple((f"P{index}",) for index in range(31))
        state = create_builder_state(_profiles(*paths))
        builder = _PackedBuilder()
        asyncio.run(
            advance_builder_async(
                state,
                builder,
                _config(),
                concurrent_requests=2,
            )
        )
        self.assertLessEqual(builder.max_active, 2)


class BuilderAgentMixedPathParsingTests(unittest.TestCase):
    def test_public_packed_api_rejects_more_than_ten_slots(self) -> None:
        agent = object.__new__(BuilderAgent)
        with self.assertRaisesRegex(ValueError, "cannot exceed 10"):
            asyncio.run(
                agent.build_profile_batch_async(
                    [BuilderPathRequest(path=("18_24",), count=11)],
                    _config(),
                )
            )

    def test_mixed_path_response_validates_each_flattened_slot(self) -> None:
        agent = object.__new__(BuilderAgent)
        raw = json.dumps({
            "profiles": [
                {"age": 20},
                {"age": 22},
                {"age": 40},
            ]
        })
        narratives, errors = agent._parse_profiles_for_paths(
            raw,
            [("18_24",), ("18_24",), ("35_44",)],
            _config(),
        )
        self.assertEqual([item["age"] for item in narratives], [20, 22, 40])
        self.assertEqual(errors, ["", "", ""])

    def test_short_response_is_padded_with_slot_errors(self) -> None:
        agent = object.__new__(BuilderAgent)
        narratives, errors = agent._parse_profiles_for_paths(
            json.dumps({"profiles": [{"age": 20}]}),
            [("18_24",), ("35_44",)],
            _config(),
        )
        self.assertEqual(narratives, [{"age": 20}, {}])
        self.assertEqual(errors[0], "")
        self.assertIn("fewer profiles", errors[1])

    def test_oversized_response_is_rejected(self) -> None:
        agent = object.__new__(BuilderAgent)
        with self.assertRaisesRegex(ValueError, "more profiles"):
            agent._parse_profiles_for_paths(
                json.dumps({"profiles": [{"age": 20}, {"age": 21}]}),
                [("18_24",)],
                _config(),
            )


if __name__ == "__main__":
    unittest.main()
