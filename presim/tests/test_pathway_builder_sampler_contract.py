from __future__ import annotations

import asyncio
import csv
from itertools import combinations
import json
from math import comb
from pathlib import Path
import re
import sys
import tracemalloc
from tempfile import TemporaryDirectory
from unittest import mock

import pytest
from shared_json_io import load_json

from pre_simulation.pathway_builder.agents.pathway_builder_agent import (
    PATHWAY_TEXT_MERGE_TOKEN_CAP,
    PathwayBuilderAgent,
    build_multi_agent_pathway_builder_prompt,
    build_pathway_agent_request,
    build_pathway_builder_prompt,
    execute_pathway_agent_pack,
    execute_pathway_agent_pack_async,
    infusion_agent_prompt,
    infusion_system_message,
    pack_pathway_agent_requests,
    parse_pathway_agent_pack_response,
    pathway_agent_request_token_count,
)
from pre_simulation.pathway_builder.algorithms.algo_1_optimise_sample import (
    Algorithm1ConstructionError,
    MAX_SAMPLE_BUDGET,
    SAMPLER_CONTRACT_VERSION,
    SUPPORTED_CANDIDATE_CAP,
    average_internal_overlap,
    candidate_count_for_depth,
    combination_rank,
    combination_unrank,
    extract_profile_variables,
    maximum_supported_depth,
    optimise_sample_for_depth,
    optimise_samples_for_depths,
    overlap_lower_bound_units,
    overlap_units,
)
from pre_simulation.pathway_builder.orchestration.pathway_order_scheduler import (
    PATHWAY_ORDER_EXECUTION_CONTRACT_VERSION,
    PathwayOrderBatchStore,
    PathwayOrderError,
    aggregate_pathway_order_batch,
    build_pathway_order,
    complete_current_order,
    create_pathway_order_batch,
    detect_agent_type_catalog,
    mark_current_order_running,
)
from pre_simulation.pathway_builder.orchestration.execution_runtime import (
    DETAILED_PATHWAY_COLUMNS,
    PathwayExecutionContext,
    _build_batch_rows_for_profile,
    publish_pathway_order_batch,
)
from pre_simulation.pathway_builder.orchestration import execution_runtime
from pre_simulation.pathway_builder.checkpoints.runtime import (
    MemoryPathwayRunRepository,
)
from pre_simulation.shared.contracts.agent_grounding_contract import (
    build_agent_grounding_manifest,
)
from pre_simulation.shared.contracts.profile_variable_contract import (
    ProfileVariableContractError,
    canonical_profile_variables,
    validate_canonical_pathways,
)
from pre_simulation.shared.project_manager import ArtifactInput, PreSimulationProjectStore
from pre_simulation.shared.project_manager.pathway_adapter import (
    UnifiedPathwayProjectStore,
)


def _variables(count: int) -> list[str]:
    return [f"variable_{index:03d}" for index in range(count)]


def _brute_pairwise_overlap(groups: list[tuple[str, ...]], depth: int) -> float:
    if len(groups) < 2:
        return 0.0
    intersections = [
        len(set(left) & set(right))
        for left, right in combinations(groups, 2)
    ]
    return sum(intersections) / (depth * len(intersections))


def test_frequency_objective_matches_pairwise_definition() -> None:
    groups = [("a", "b", "c"), ("a", "d", "e"), ("b", "d", "f")]
    assert overlap_units(groups) == 3
    assert average_internal_overlap(groups, 3) == _brute_pairwise_overlap(groups, 3)


@pytest.mark.parametrize(
    ("variable_count", "depth", "budget"),
    [(4, 2, 2), (5, 2, 4), (5, 3, 3), (6, 3, 5)],
)
def test_small_explicit_cases_match_exhaustive_selection_oracle(
    variable_count: int, depth: int, budget: int
) -> None:
    variables = _variables(variable_count)
    candidates = list(combinations(variables, depth))
    oracle_units = min(
        overlap_units(selected)
        for selected in combinations(candidates, min(budget, len(candidates)))
    )
    result = optimise_sample_for_depth(variables, depth, budget)
    assert result.overlap_units == oracle_units


def test_reserved_metadata_is_rejected_instead_of_sampled() -> None:
    with pytest.raises(ProfileVariableContractError, match="reserved metadata"):
        extract_profile_variables(
            {"age": 30, "element_id": "agent-1", "agent_type": "Citizen"}
        )
    with pytest.raises(ProfileVariableContractError, match="reserved metadata"):
        canonical_profile_variables({"age": 30, "Source_Profile_ID": 1})


@pytest.mark.parametrize(
    ("depth", "expected_objective"),
    [(2, 0.05), (3, 0.10), (4, 0.15), (5, 0.20), (6, 0.25)],
)
def test_real_21_variable_fixture_reaches_balanced_bound(
    depth: int, expected_objective: float
) -> None:
    result = optimise_sample_for_depth(_variables(21), depth, 20)
    assert result.candidate_count == comb(21, depth)
    assert result.overlap_units == result.lower_bound_units
    assert result.optimality_gap_units == 0
    assert result.stop_reason in {"lower_bound_reached", "all_candidates_selected"}
    assert result.final_average_overlap == pytest.approx(expected_objective)
    assert len(result.selected_groups) == len(set(result.selected_groups)) == 20


def test_sampler_is_independent_of_input_variable_order() -> None:
    variables = _variables(12)
    forward = optimise_sample_for_depth(variables, 4, 20)
    reverse = optimise_sample_for_depth(list(reversed(variables)), 4, 20)
    assert forward.selected_groups == reverse.selected_groups
    assert forward.selected_ranks == reverse.selected_ranks
    assert forward.overlap_units == reverse.overlap_units


def test_rank_round_trip() -> None:
    n, depth = 11, 4
    for rank in (0, 1, 17, comb(n, depth) - 1):
        values = combination_unrank(rank, n, depth)
        assert combination_rank(values, n, depth) == rank


def test_100_million_boundary_uses_implicit_sampling() -> None:
    assert candidate_count_for_depth(50, 7) == 99_884_400
    assert maximum_supported_depth(50) == 50
    assert maximum_supported_depth(84, candidate_cap=1) == 84
    assert maximum_supported_depth(2) == 2
    assert maximum_supported_depth(1) == maximum_supported_depth(0) == 0
    result = optimise_sample_for_depth(_variables(50), 7, 100)
    assert result.mode == "implicit"
    assert result.candidate_count == 99_884_400
    assert result.selected_count == 100
    assert result.overlap_units == result.lower_bound_units
    assert len(result.selected_ranks) == len(set(result.selected_ranks)) == 100


def test_implicit_boundary_never_enumerates_and_uses_bounded_memory() -> None:
    tracemalloc.start()
    try:
        with mock.patch(
            "pre_simulation.pathway_builder.algorithms.algo_1_optimise_sample.combinations",
            side_effect=AssertionError("implicit mode attempted enumeration"),
        ):
            result = optimise_sample_for_depth(_variables(50), 7, 100)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.mode == "implicit"
    assert peak < 2_000_000


def test_spaces_above_legacy_cap_are_supported_and_budget_is_still_bounded() -> None:
    assert candidate_count_for_depth(50, 8) == 536_878_650
    assert candidate_count_for_depth(50, 8) > SUPPORTED_CANDIDATE_CAP
    result = optimise_sample_for_depth(_variables(50), 8, 20)
    assert result.mode == "implicit"
    assert result.selected_count == 20
    with pytest.raises(ValueError, match="sample budget"):
        optimise_sample_for_depth(_variables(21), 2, MAX_SAMPLE_BUDGET + 1)


@pytest.mark.parametrize("depth", [6, 42])
def test_large_84_variable_spaces_are_deterministic_bounded_and_serializable(depth) -> None:
    variables = _variables(84)
    with mock.patch(
        "pre_simulation.pathway_builder.algorithms.algo_1_optimise_sample.combinations",
        side_effect=AssertionError("implicit mode attempted enumeration"),
    ):
        tracemalloc.start()
        try:
            result = optimise_sample_for_depth(variables, depth, 100)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        repeated = optimise_sample_for_depth(list(reversed(variables)), depth, 100)
    assert result.mode == "implicit"
    assert result.candidate_count == comb(84, depth)
    assert result.selected_count == len(set(result.selected_groups)) == 100
    assert result.overlap_units == result.lower_bound_units
    assert result.selected_ranks == repeated.selected_ranks
    assert peak < 2_000_000
    payload = {"candidate_count": result.candidate_count, "ranks": result.selected_ranks}
    assert json.loads(json.dumps(payload)) == payload
    for rank in result.selected_ranks:
        indices = combination_unrank(rank, 84, depth)
        assert combination_rank(indices, 84, depth) == rank
    with pytest.raises(ValueError, match="Explicit Algorithm 1 mode"):
        optimise_sample_for_depth(variables, depth, 12, force_mode="explicit")


def test_full_schema_depth_has_one_group_and_multidepth_limit_is_schema_count() -> None:
    variables = _variables(84)
    result = optimise_sample_for_depth(variables, 84, 100)
    assert result.candidate_count == result.selected_count == 1
    assert set(result.selected_groups[0]) == set(variables)
    assert result.selected_ranks == [0]
    assert result.average_overlap == result.lower_bound_units == 0
    assert list(optimise_samples_for_depths(_variables(3), 3, {})) == [2, 3]
    with pytest.raises(ValueError, match="profile variable count"):
        optimise_samples_for_depths(variables, 85, {})


def test_implicit_construction_failure_is_fail_closed_and_truthful() -> None:
    with mock.patch(
        "pre_simulation.pathway_builder.algorithms.algo_1_optimise_sample._construct_balanced_multiedges",
        return_value=None,
    ):
        with pytest.raises(Algorithm1ConstructionError) as caught:
            optimise_sample_for_depth(_variables(12), 4, 20, force_mode="implicit")
    assert caught.value.stop_reason == "construction_failed"
    assert caught.value.restart_count == 32


def test_empty_single_and_all_candidate_cases_are_truthful() -> None:
    empty = optimise_sample_for_depth(["a", "b"], 3, 1)
    assert empty.stop_reason == "empty_or_single_selection"
    single = optimise_sample_for_depth(["a", "b"], 2, 1)
    assert single.selected_groups == [("a", "b")]
    assert single.stop_reason == "all_candidates_selected"
    assert single.average_overlap == 0.0
    assert overlap_lower_bound_units(2, 2, 1) == 0


class _TwoStepProvider:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt: str, **_kwargs) -> str:
        self.prompts.append(prompt)
        if len(self.prompts) == 1:
            return json.dumps(
                {
                    "agent_results": [
                        {
                            "agent_ref": "p00001",
                            "edges": [
                                {
                                    "source_var": "age",
                                    "target_var": "region",
                                    "mechanism": "uses local experience to calibrate risk",
                                    "explanation": "age shapes experience while region sets local constraints",
                                }
                            ],
                        }
                    ]
                }
            )
        return json.dumps(
            {
                "agent_results": [{
                    "agent_ref": "p00001",
                    "edges": [
                    {
                        "source_var": "age",
                        "target_var": "income",
                        "mechanism": "protects resource continuity",
                        "explanation": "age shapes time horizon while income sets resource exposure",
                    }
                    ],
                }]
            }
        )


class _DelayedBatchBuilder:
    def __init__(self, marker: str, delay: float) -> None:
        self.marker = marker
        self.delay = delay

    async def execute_group_batch_async(self, *_args, **_kwargs):
        await asyncio.sleep(self.delay)
        return {
            "batch_index": 0,
            "items": [{"marker": self.marker}],
            "parse_diagnostic": {"status": "parsed"},
        }


def test_async_provider_results_preserve_agent_routing_when_completion_reorders() -> None:
    jobs = [
        {
            "profile_index": 11,
            "planned_batch_count": 1,
            "builder": _DelayedBatchBuilder("slow-agent", 0.02),
            "batch_groups": [("age", "region")],
        },
        {
            "profile_index": 22,
            "planned_batch_count": 1,
            "builder": _DelayedBatchBuilder("fast-agent", 0.0),
            "batch_groups": [("age", "region")],
        },
    ]
    results = asyncio.run(
        execution_runtime._execute_durable_builder_wave_async(
            jobs,
            depth=2,
            batch_index=0,
            max_reasonings=1,
            request_kwargs={},
        )
    )
    routed = {
        result["profile_index"]: result["result"]["items"][0]["marker"]
        for result in results
    }
    assert routed == {11: "slow-agent", 22: "fast-agent"}


def test_prompt_projection_and_missing_group_only_retry() -> None:
    profile = {
        "id": 1,
        "source_profile_id": 1,
        "element_id": "agent-secret",
        "agent_type": "Citizen",
        "age": "35-44",
        "region": "North",
        "income": "Middle",
    }
    provider = _TwoStepProvider()
    builder = PathwayBuilderAgent(
        profile,
        "Infer pathways",
        provider,
        variable_names=["age", "region", "income"],
        retry_delays=(0,),
        sleep_fn=lambda _seconds: None,
    )
    items = builder.execute_group_size(
        2,
        selected_groups=[("age", "region"), ("age", "income")],
        max_reasonings_per_group=1,
        combination_batch_size=20,
    )
    assert len(items) == 2
    assert len(provider.prompts) == 2
    assert "region" not in provider.prompts[1]
    assert "agent-secret" not in provider.prompts[0]
    assert '"element_id"' not in provider.prompts[0]
    assert builder.last_parse_diagnostic["missing_count"] == 0


def test_parser_rejects_metadata_and_missing_mechanisms() -> None:
    profile = {
        "id": 1,
        "element_id": "agent-1",
        "agent_type": "Citizen",
        "age": 30,
        "region": "North",
    }
    builder = PathwayBuilderAgent(
        profile,
        "Infer pathways",
        object(),
        variable_names=["age", "region"],
        retry_delays=(),
    )
    parsed = builder.parse_tool(
        json.dumps(
            {
                "agent_results": [{
                    "agent_ref": "p00001",
                    "edges": [
                        {
                            "source_var": "element_id",
                            "target_var": "age",
                            "mechanism": "bad",
                            "explanation": "bad",
                        },
                        {
                            "source_var": "age",
                            "target_var": "region",
                            "reasoning": "missing mechanism",
                            "explanation": "",
                        },
                    ],
                }]
            }
        ),
        2,
        selected_groups=[("age", "region")],
        max_reasonings_per_group=1,
    )
    assert parsed == []
    assert builder.last_parse_diagnostic["status"] == "no_valid_edges"
    assert builder.last_parse_diagnostic["missing_groups"] == [["age", "region"]]


def test_strict_publication_validator_rejects_legacy_and_metadata_shapes() -> None:
    with pytest.raises(ProfileVariableContractError, match="kind"):
        validate_canonical_pathways(
            [{"variables": ["age", "region"], "pathway": "legacy"}],
            ["age", "region"],
        )
    with pytest.raises(ProfileVariableContractError, match="reserved metadata"):
        validate_canonical_pathways(
            [
                {
                    "kind": "edge",
                    "source_var": "age",
                    "target_var": "agent_type",
                    "mechanism": "bad",
                    "group_size": 2,
                }
            ],
            ["age", "region"],
        )


@pytest.mark.parametrize("variable_count", [2, 50, 84])
def test_manifest_authority_and_order_limits(variable_count) -> None:
    variables = {name: index for index, name in enumerate(_variables(variable_count))}
    manifest = build_agent_grounding_manifest(
        run_id="profile-run",
        producer_stage="profile_builder",
        agents=[
            {
                "source_profile_id": 1,
                "element_id": "agent-1",
                "agent_type": "Citizen",
                "profile": variables,
                "pathways": None,
            }
        ],
    )
    profile = {
        "id": 1,
        "element_id": "agent-1",
        "agent_type": "Citizen",
        **variables,
    }
    catalog = detect_agent_type_catalog([profile], source_manifest=manifest)
    entry = catalog["types"][0]
    assert entry["maximum_depth"] == variable_count
    base_requirements = {
        "focus_lens": "Infer pathways",
        "sample_budget": 20,
        "max_depth_ceiling": variable_count,
        "calibration_fraction": 1.0,
        "pathway_combination_batch_size": 20,
        "algo2_settings": {"max_reasonings_per_group": 1},
    }
    build_pathway_order(
        order_id="O1",
        agent_type="Citizen",
        source_manifest_fingerprint=catalog["source_manifest_fingerprint"],
        type_schema_fingerprint=entry["type_schema_fingerprint"],
        agent_count=1,
        requirements=base_requirements,
        catalog_entry=entry,
    )
    with pytest.raises(PathwayOrderError, match="profile variable count"):
        build_pathway_order(
            order_id="O1",
            agent_type="Citizen",
            source_manifest_fingerprint=catalog["source_manifest_fingerprint"],
            type_schema_fingerprint=entry["type_schema_fingerprint"],
            agent_count=1,
            requirements={**base_requirements, "max_depth_ceiling": variable_count + 1},
            catalog_entry=entry,
        )


def test_prompt_uses_json_data_block_and_requires_explicit_groups() -> None:
    profile = {
        "id": 1,
        "element_id": "agent-1",
        "agent_type": "Citizen",
        "age": "35-44",
        "region": "North",
    }
    prompt, _system = build_pathway_builder_prompt(
        profile,
        "Infer pathways",
        2,
        selected_groups=[("age", "region")],
        variable_names=["age", "region"],
        max_reasonings_per_group=1,
    )
    assert '"variables": [' in prompt
    assert '"values": {' in prompt
    assert '"agent_ref": "p00001"' in prompt
    assert "Complete every selected group using exactly its supplied variables" in prompt
    assert "Analyse one agent." not in prompt
    assert (
        "Apply the requested tone and behavioural framing separately to each agent."
    ) in prompt
    assert "exactly one strongest" in prompt
    assert "agent-1" not in prompt
    with pytest.raises(ValueError, match="explicit selected groups"):
        build_pathway_builder_prompt(
            profile,
            "Infer pathways",
            2,
            selected_groups=None,
            variable_names=["age", "region"],
        )


def test_whole_agent_requests_pack_sequentially_under_merge_cap() -> None:
    requests = [
        {"agent_ref": f"p{index:05d}", "exact_groups": [{"marker": index}]}
        for index in range(1, 6)
    ]
    with mock.patch(
        "pre_simulation.pathway_builder.agents.pathway_builder_agent."
        "pathway_agent_request_token_count",
        side_effect=[6_400, 7_600, 2_000, 12_000, 16_000],
    ):
        packs = pack_pathway_agent_requests(
            requests,
            model_name="test-model",
            token_cap=PATHWAY_TEXT_MERGE_TOKEN_CAP,
        )
    assert [pack["agent_refs"] if "agent_refs" in pack else [
        request["agent_ref"] for request in pack["agent_requests"]
    ] for pack in packs] == [
        ["p00001", "p00002"],
        ["p00003", "p00004"],
        ["p00005"],
    ]
    assert [pack["pathway_text_token_count"] for pack in packs] == [
        14_000,
        14_000,
        16_000,
    ]
    assert packs[-1]["standalone_over_cap"] is True


def test_pathway_merge_count_excludes_prompt_and_routing_metadata() -> None:
    base = {
        "agent_ref": "p00001",
        "exact_groups": [{"variables": ["age", "region"], "values": {"age": 30, "region": "North"}}],
    }
    decorated = {
        **base,
        "instructions": "ignored " * 10_000,
        "focus_lens": "ignored " * 10_000,
    }
    assert pathway_agent_request_token_count(base, "test-model") == (
        pathway_agent_request_token_count(decorated, "test-model")
    )


def test_multi_agent_response_routes_identical_groups_independently() -> None:
    groups = [("age", "region")]
    profiles = [
        {"age": 30, "region": "North"},
        {"age": 55, "region": "South"},
    ]
    jobs = []
    for index, profile in enumerate(profiles, start=1):
        agent_ref = f"p{index:05d}"
        builder = PathwayBuilderAgent(
            profile,
            "Infer pathways",
            object(),
            variable_names=["age", "region"],
            agent_ref=agent_ref,
            retry_delays=(),
        )
        jobs.append({
            "profile_index": index - 1,
            "builder": builder,
            "selected_groups": groups,
            "request_payload": build_pathway_agent_request(
                profile,
                agent_ref,
                groups,
                2,
                ["age", "region"],
            ),
        })
    response = json.dumps({
        "agent_results": [
            {
                "agent_ref": job["request_payload"]["agent_ref"],
                "edges": [{
                    "source_var": "age",
                    "target_var": "region",
                    "mechanism": "uses experience to interpret local conditions",
                    "explanation": "age supplies experience while region supplies local constraints",
                }],
            }
            for job in jobs
        ]
    })
    outcomes, envelope = parse_pathway_agent_pack_response(
        response,
        jobs,
        group_size=2,
        max_reasonings_per_group=1,
    )
    assert envelope["unexpected_agent_refs"] == []
    assert [outcome["error"] for outcome in outcomes] == ["", ""]
    assert [outcome["request_payload"]["agent_ref"] for outcome in outcomes] == [
        "p00001",
        "p00002",
    ]


def test_multi_agent_prompt_contains_each_agent_once() -> None:
    groups = [("age", "region")]
    requests = [
        build_pathway_agent_request(
            {"age": age, "region": region},
            f"p{index:05d}",
            groups,
            2,
            ["age", "region"],
        )
        for index, (age, region) in enumerate(
            [(30, "North"), (55, "South")],
            start=1,
        )
    ]
    prompt, system = build_multi_agent_pathway_builder_prompt(
        requests,
        "Use a direct and cautious tone",
        2,
        max_reasonings_per_group=1,
    )
    assert prompt.count('"agent_ref": "p00001"') == 1
    assert prompt.count('"agent_ref": "p00002"') == 1
    assert "do not borrow facts or generated assumptions" in system
    assert "Use a direct and cautious tone" in prompt


@pytest.mark.parametrize("depth", [2, 3, 5])
@pytest.mark.parametrize("maximum", [1, 3])
def test_independent_anchoring_prompt_assembly(depth: int, maximum: int) -> None:
    job = _anchoring_job(depth)
    content = infusion_agent_prompt()
    prompt, system = build_multi_agent_pathway_builder_prompt(
        [job["request_payload"]], content["task"], depth,
        max_reasonings_per_group=maximum,
    )
    assert "decision consideration, value contributions" in content["system_message"]
    assert "resulting evaluative effect" in content["system_message"]
    assert "relevant unresolved limitation" in content["system_message"]
    assert "one coherent, plausible rule" in system
    assert "decision-relevant consideration" in system
    assert "materially shape each mechanism" in system
    assert "rather than a final action or a list of traits" in system
    assert "Pressure does not establish crisis or urgency" in system
    assert "A life stage does not establish experience" in system
    assert "do not borrow facts or generated assumptions" in system
    assert "GROUND THE EVALUATION" in prompt
    assert "specific decision consideration" in prompt
    assert "what each supplied value could change" in prompt
    assert "CONSTRUCT THE INTERACTION" in prompt
    assert "Do not share an anchoring plan" in prompt
    assert "Neutral:" in prompt and "Directional:" in prompt
    assert "resulting evaluative effect" in prompt
    assert "Read the mechanism on its own" in prompt
    assert "Removing a variable should materially change the rule" in prompt
    assert "Different wording, tactics, settings, or orders alone do not count" in prompt
    assert prompt.count("Suggested writing pattern:") == 1
    assert prompt.count(
        '"When [condition], [characteristics and their relationship] change the '
        'evaluation of [decision consideration] such that [evaluative effect], while '
        '[a relevant constraint or uncertainty remains]."'
    ) == 1
    assert "neither mode is preferred" in prompt
    assert "Prefer Directional" not in prompt
    assert "Test for a list" not in prompt
    assert prompt.count("Example input:") == 1
    assert prompt.count("Example mechanism:") == 1
    assert "Use this as a guide to logical structure, not mandatory wording" in prompt
    assert "Include the final clause only when" in prompt
    assert "Do not invent a limitation or append a generic disclaimer" in prompt
    assert "Do not copy its variables, condition, or behavioural conclusion" in prompt
    assert "explanation" not in prompt and "reasoning" not in prompt
    assert "one or two short sentences" in prompt
    assert f"Target and maximum: {maximum}" in prompt
    assert "return fewer" in prompt if maximum > 1 else "exactly one strongest" in prompt
    assert content["task"] in prompt
    assert "age = 19 places the person in young adulthood" in content["task"]
    assert "without assuming a fixed personality" in content["task"]
    assert not re.search(r"\{[a-z_]+\}", prompt)
    assert "Suggested writing pattern" not in system
    assert "Example input" not in system
    assert "Example mechanism" not in system
    assert "Allowed variable groups" not in prompt
    assert "GROUND A CANDIDATE RELATIONSHIP" not in prompt
    assert "CHOOSE AND FOLLOW THIS CANDIDATE'S PLAN" not in prompt
    assert "rule_orientation" not in prompt
    assert "reciprocity_values" not in prompt
    assert "worked example" not in content["system_message"]
    active = "agent_pathway_edges" if depth == 2 else "agent_pathway_hyperedges"
    inactive = "agent_pathway_hyperedges" if depth == 2 else "agent_pathway_edges"
    assert prompt.count(active) == 1
    assert inactive not in prompt
    schema = json.JSONDecoder().raw_decode(prompt.split("Tool calling schema:\n", 1)[1])[0]
    result_schema = schema["parameters"]["agent_results"][0]
    if depth == 2:
        assert "exact pairs" in system
        assert set(result_schema["edges"][0]) == {
            "source_var", "target_var", "mechanism",
        }
    else:
        assert "complete variable set is one unit" in system
        assert set(result_schema["pathways"][0]) == {"variables", "entries"}
        assert set(result_schema["pathways"][0]["entries"][0]) == {"mechanism"}

    request_text = prompt.split("## Independent agent requests\n", 1)[1]
    payload = json.JSONDecoder().raw_decode(request_text)[0]
    assert payload == {"agent_requests": [job["request_payload"]]}
    assert payload["agent_requests"][0]["exact_groups"][0]["values"]["age"] == 19

    for focus in ("Keep this saved custom focus exactly.", "Focus lens: prefer a behaviourally diverse mechanism map without weakening the evidence or exact-variable requirements."):
        custom, _ = build_multi_agent_pathway_builder_prompt(
            [job["request_payload"]], focus, depth,
        )
        assert custom.split("\n\n", 1)[0] == f"## Focus lens\n{focus}"
        assert "young adulthood" not in custom


def _anchoring_job(depth: int, agent_ref: str = "p00001") -> dict:
    profile = dict(list({
        "age": 19,
        "income": "limited",
        "risk_aversion": "high",
        "institutional_trust": "low",
        "family_responsibility": "strong",
    }.items())[:depth])
    variables = list(profile)
    groups = [tuple(variables)]
    return {
        "profile_index": 0,
        "builder": PathwayBuilderAgent(
            profile, infusion_agent_prompt()["task"], object(),
            variable_names=variables, agent_ref=agent_ref, retry_delays=(),
        ),
        "selected_groups": groups,
        "request_payload": build_pathway_agent_request(
            profile, agent_ref, groups, depth, variables,
        ),
    }


def _anchoring_result(job: dict, count: int = 3) -> dict:
    """Deterministic provider fixture; assertions test transport, not psychology."""
    variables = job["request_payload"]["exact_groups"][0]["variables"]
    mechanisms = [
        "When resources constrain a new opportunity, affordability influences whether exploration is worthwhile.",
        "When uncertain commitments could strain available resources, preserving flexibility becomes more important.",
        "When further information could clarify an affordable option, the cost of checking influences willingness to delay commitment.",
    ]
    entries = [{"mechanism": text} for text in mechanisms[:count]]
    result = {"agent_ref": job["request_payload"]["agent_ref"]}
    if len(variables) == 2:
        result["edges"] = [
            {"source_var": variables[1], "target_var": variables[0], **entry}
            for entry in entries
        ]
    else:
        result["pathways"] = [{"variables": list(reversed(variables)), "entries": entries}]
    return result


@pytest.mark.parametrize("depth", [2, 3, 5])
@pytest.mark.parametrize("case", ["unknown", "repeated", "wrong_group", "empty_mechanism", "duplicate_text", "excess"])
def test_anchoring_parser_boundaries(depth, case):
    job = _anchoring_job(depth)
    result = _anchoring_result(job, 1)
    entries = result["edges"] if depth == 2 else result["pathways"][0]["entries"]
    group = result["pathways"][0]["variables"] if depth > 2 else None
    if case == "unknown":
        if depth == 2:
            entries[0]["source_var"] = "unknown_variable"
        else:
            group[0] = "unknown_variable"
    elif case == "repeated":
        if depth == 2:
            entries[0]["source_var"] = entries[0]["target_var"]
        else:
            group[0] = group[1]
    elif case == "wrong_group":
        if depth == 2:
            entries[0]["source_var"] = "risk_aversion"
            job["builder"].variable_names.append("risk_aversion")
        else:
            group.pop()
    elif case.startswith("empty_"):
        entries[0][case.removeprefix("empty_")] = "  "
    elif case == "duplicate_text":
        entries.append({**entries[0], "mechanism": entries[0]["mechanism"].upper() + "  "})
    else:
        entries.extend({**entries[0], "mechanism": f"Distinct transport fixture {i}"} for i in range(3))

    items = job["builder"].parse_tool(
        json.dumps({"agent_results": [result]}), depth,
        selected_groups=job["selected_groups"], max_reasonings_per_group=3,
    )
    diagnostic = job["builder"].last_parse_diagnostic
    if case in {"duplicate_text", "excess"}:
        kept = items if depth == 2 else items[0]["entries"]
        assert len(kept) == (1 if case == "duplicate_text" else 3)
        assert diagnostic["missing_count"] == 0
        assert diagnostic["duplicate_count" if case == "duplicate_text" else "rejected_count"] == 1
    else:
        assert items == []
        assert diagnostic["missing_count"] == 1
        assert diagnostic["rejected_count"] == 1


@pytest.mark.parametrize("depth", [2, 3, 5])
def test_anchoring_keeps_existing_partial_group_diagnostics(depth):
    job = _anchoring_job(depth)
    builder = job["builder"]
    builder.variable_names.append("additional_characteristic")
    other_group = tuple(builder.variable_names[1:])
    outcomes, _ = parse_pathway_agent_pack_response(
        json.dumps({"agent_results": [_anchoring_result(job, 2)]}),
        [{**job, "selected_groups": [*job["selected_groups"], other_group]}],
        group_size=depth, max_reasonings_per_group=3,
    )
    assert outcomes[0]["result"] is None
    assert outcomes[0]["parse_diagnostic"]["status"] == "partial_coverage"
    assert outcomes[0]["parse_diagnostic"]["missing_count"] == 1


@pytest.mark.parametrize("explanation", [
    "The supplied characteristics jointly qualify evaluation.",
    "Directional: income -> age. Limited resources constrain an opportunity in young adulthood.",
    "Neutral. " + "A retained legacy explanation remains valid. " * 20,
])
def test_unsolicited_explanation_is_discarded(explanation):
    job = _anchoring_job(2)
    result = _anchoring_result(job, 1)
    result["edges"][0]["explanation"] = explanation
    items = job["builder"].parse_tool(
        json.dumps({"agent_results": [result]}), 2,
        selected_groups=job["selected_groups"], max_reasonings_per_group=1,
    )
    assert items[0]["explanation"] == ""


@pytest.mark.parametrize("depth", [2, 3, 5])
@pytest.mark.parametrize("maximum,count", [(1, 1), (3, 2), (3, 3)])
@pytest.mark.parametrize("wrapped", [False, True])
def test_anchoring_parse_export_and_consumers(depth, maximum, count, wrapped, monkeypatch):
    job = _anchoring_job(depth)
    result = _anchoring_result(job, count)
    for entry in result.get("edges") or result["pathways"][0]["entries"]:
        entry["reasoning"] = "Untrusted alternate prose"
    body = {"agent_results": [result]}
    response = {"name": "agent_pathway_edges" if depth == 2 else "agent_pathway_hyperedges", "parameters": body} if wrapped else body
    outcomes, _ = parse_pathway_agent_pack_response(
        json.dumps(response, ensure_ascii=False), [job],
        group_size=depth, max_reasonings_per_group=maximum,
    )
    assert outcomes[0]["error"] == ""
    items = outcomes[0]["result"]["items"]
    variables = job["builder"].variable_names
    assert validate_canonical_pathways(
        items, variables, max_reasonings_per_group=maximum,
    ) == items
    assert all(item["group_size"] == depth and item["iteration"] == depth - 2 for item in items)
    entries = items if depth == 2 else items[0]["entries"]
    expected = result["edges"] if depth == 2 else result["pathways"][0]["entries"]
    assert [entry["mechanism"] for entry in entries] == [entry["mechanism"] for entry in expected]
    assert all(entry["explanation"] == "" for entry in entries)
    assert all(entry["reasoning"] == entry["mechanism"] for entry in entries)
    if depth > 2:
        assert items[0]["variables"] == sorted(variables, key=lambda v: (v.casefold(), v))
        assert items[0]["reasonings"] == [entry["mechanism"] for entry in entries]
    detailed, flattened = _build_batch_rows_for_profile(job["builder"].profile, items, variables)
    assert "Untrusted alternate prose" not in str((items, detailed, flattened))
    assert json.loads(detailed["pathways"]) == items
    assert json.loads(detailed["vars_and_values"])["age"] == 19
    assert len(flattened["profile"].splitlines()) == count
    assert all(entry["mechanism"] in flattened["profile"] for entry in entries)

    from pre_simulation.pathway_builder.survey.harness.evidence import project
    from pre_simulation.pathway_builder.retrieval.chat_rag import enumerate_pathways
    source = {"profile": job["builder"].profile, "variable_names": variables, "pathways": items}
    evidence = project({}, source, [], enumerate_pathways(items), {}, enriched=True)
    assert [p["explanation"] for p in evidence["pathways"]] == [e["explanation"] for e in entries]
    assert all(len(p["profile_fact_ids"]) == depth for p in evidence["pathways"])

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "sim"))
    from simulation_engine.sub_agents.pathway_retrieval import (
        enumerate_pathways as simulation_enumerate, format_pathway_evidence,
    )
    simulation_evidence = [format_pathway_evidence(p) for p in simulation_enumerate(items)]
    assert [p["mechanism"] for p in simulation_evidence] == [e["mechanism"] for e in entries]
    assert all("explanation" not in p for p in simulation_evidence)


@pytest.mark.parametrize("depth", [2, 3, 5])
@pytest.mark.parametrize("scenario", ["reordered", "missing", "duplicate"])
def test_anchoring_envelopes_preserve_per_agent_results(depth, scenario):
    jobs = [_anchoring_job(depth, ref) for ref in ("agent_A", "agent_B", "agent_C")]
    results = [_anchoring_result(job, 2) for job in jobs]
    for result in results:
        entries = result["edges"] if depth == 2 else result["pathways"][0]["entries"]
        for entry in entries:
            entry["mechanism"] += f" Fixture owner {result['agent_ref']}."
    response_results = list(reversed(results))
    if scenario == "missing":
        response_results.pop(1)
    elif scenario == "duplicate":
        response_results.append(results[1])
    outcomes, _ = parse_pathway_agent_pack_response(
        json.dumps({"parameters": {"agent_results": response_results}}), jobs,
        group_size=depth, max_reasonings_per_group=3,
    )
    for job, outcome in zip(jobs, outcomes):
        ref = job["request_payload"]["agent_ref"]
        if scenario != "reordered" and ref == "agent_B":
            assert outcome["result"] is None and outcome["error"]
        else:
            assert outcome["error"] == ""
            items = outcome["result"]["items"]
            entries = items if depth == 2 else items[0]["entries"]
            assert all(entry["mechanism"].endswith(f"Fixture owner {ref}.") for entry in entries)


class _PartialAgentEnvelopeProvider:
    def __init__(self) -> None:
        self.prompts = []

    def generate(self, prompt, **_kwargs):
        self.prompts.append(prompt)
        refs = ["p00001", "p00002"] if len(self.prompts) == 1 else ["p00002"]
        return json.dumps({
            "agent_results": [
                {
                    "agent_ref": agent_ref,
                    "edges": [{
                        "source_var": "age",
                        "target_var": "region",
                        "mechanism": f"mechanism for {agent_ref}",
                        "explanation": "age supplies experience while region supplies local constraints",
                    }],
                }
                for agent_ref in refs
                if not (len(self.prompts) == 1 and agent_ref == "p00002")
            ]
        })


def test_physical_call_retries_only_incomplete_whole_agent() -> None:
    provider = _PartialAgentEnvelopeProvider()
    groups = [("age", "region")]
    jobs = []
    for index in (1, 2):
        profile = {"age": 20 + index, "region": f"Region {index}"}
        agent_ref = f"p{index:05d}"
        builder = PathwayBuilderAgent(
            profile,
            "Infer pathways",
            provider,
            variable_names=["age", "region"],
            agent_ref=agent_ref,
            retry_delays=(0,),
            sleep_fn=lambda _seconds: None,
        )
        jobs.append({
            "profile_index": index - 1,
            "builder": builder,
            "selected_groups": groups,
            "request_payload": build_pathway_agent_request(
                profile,
                agent_ref,
                groups,
                2,
                ["age", "region"],
            ),
        })
    outcomes, attempts = execute_pathway_agent_pack(
        jobs,
        group_size=2,
        max_reasonings_per_group=1,
    )
    assert len(provider.prompts) == 2
    assert len(attempts) == 2
    assert sorted(
        outcome["request_payload"]["agent_ref"] for outcome in outcomes
    ) == ["p00001", "p00002"]
    assert all(not outcome["error"] for outcome in outcomes)
    retry_data = provider.prompts[1].split(
        "## Independent agent requests\n", 1
    )[1].split("\n\nAnalyse every group", 1)[0]
    assert '"agent_ref": "p00002"' in retry_data
    assert '"agent_ref": "p00001"' not in retry_data


def test_packed_parser_recovers_complete_agent_from_truncated_wrapper() -> None:
    jobs = [_anchoring_job(2, ref) for ref in ("p00001", "p00002")]
    complete = json.dumps(_anchoring_result(jobs[0], 1), ensure_ascii=False)
    raw = '{"agent_results":[' + complete + ',{"agent_ref":"p00002","edges":['

    outcomes, envelope = parse_pathway_agent_pack_response(
        raw, jobs, group_size=2, max_reasonings_per_group=1,
    )

    assert envelope["recovered"] is True
    assert outcomes[0]["error"] == ""
    assert outcomes[1]["result"] is None
    assert "missing agent_ref" in outcomes[1]["error"]


def test_packed_execution_keeps_multiple_valid_reasonings_for_one_group() -> None:
    job = _anchoring_job(2)

    class Provider:
        def generate(self, *_args, **_kwargs):
            return json.dumps({"agent_results": [_anchoring_result(job, 2)]})

    job["builder"].provider_client = Provider()
    outcomes, _attempts = execute_pathway_agent_pack(
        [job], group_size=2, max_reasonings_per_group=3,
    )
    assert outcomes[0]["error"] == ""
    assert len(outcomes[0]["result"]["items"]) == 2


class _MissingGroupProvider:
    def __init__(self) -> None:
        self.prompts = []
        self.kwargs = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        self.kwargs.append(kwargs)
        group = ("age", "region") if len(self.prompts) == 1 else ("age", "income")
        edge = {"source_var": group[0], "target_var": group[1],
                "mechanism": f"mechanism for {' and '.join(group)}"}
        edges = [edge]
        if len(self.prompts) == 1:
            edge["mechanis"] = edge.pop("mechanism")
            edges.append({"source_var": "age", "target_var": "income", "reasoning": "not a pathway"})
        return json.dumps({"agent_results": [{"agent_ref": "p00001", "edges": edges}]})



def test_physical_call_keeps_valid_groups_and_retries_only_missing_groups() -> None:
    provider = _MissingGroupProvider()
    groups = [("age", "region"), ("age", "income")]
    profile = {"age": 31, "region": "North", "income": "limited"}
    builder = PathwayBuilderAgent(
        profile, "Infer pathways", provider,
        variable_names=list(profile), agent_ref="p00001",
        retry_delays=(0,), sleep_fn=lambda _seconds: None,
    )
    job = {
        "profile_index": 0,
        "builder": builder,
        "selected_groups": groups,
        "request_payload": build_pathway_agent_request(
            profile, "p00001", groups, 2, list(profile),
        ),
    }

    outcomes, attempts = execute_pathway_agent_pack(
        [job], group_size=2, max_reasonings_per_group=1,
        request_kwargs={"max_tokens": 40000},
    )

    assert outcomes[0]["error"] == ""
    assert len(outcomes[0]["result"]["items"]) == 2
    retry_request = json.JSONDecoder().raw_decode(
        provider.prompts[1].split("## Independent agent requests\n", 1)[1]
    )[0]
    assert [group["variables"] for group in retry_request["agent_requests"][0]["exact_groups"]] == [
        ["age", "income"]
    ]
    assert all(call["request_kwargs"]["max_tokens"] == 40000 for call in provider.kwargs)
    assert len(attempts) == 2


def test_async_physical_call_uses_the_same_missing_group_retry() -> None:
    provider = _MissingGroupProvider()

    async def async_generate(prompt, **kwargs):
        return provider.generate(prompt, **kwargs)

    provider.async_generate = async_generate
    groups = [("age", "region"), ("age", "income")]
    profile = {"age": 31, "region": "North", "income": "limited"}
    builder = PathwayBuilderAgent(
        profile, "Infer pathways", provider,
        variable_names=list(profile), agent_ref="p00001",
        retry_delays=(0,), sleep_fn=lambda _seconds: None,
    )
    job = {
        "profile_index": 0, "builder": builder, "selected_groups": groups,
        "request_payload": build_pathway_agent_request(
            profile, "p00001", groups, 2, list(profile),
        ),
    }

    outcomes, _attempts = asyncio.run(execute_pathway_agent_pack_async(
        [job], group_size=2, max_reasonings_per_group=1,
        request_kwargs={"max_tokens": 40000},
    ))

    assert outcomes[0]["error"] == ""
    assert len(outcomes[0]["result"]["items"]) == 2
    assert all(call["request_kwargs"]["max_tokens"] == 40000 for call in provider.kwargs)


def test_partial_stream_content_is_kept_before_retry() -> None:
    provider = _MissingGroupProvider()
    normal_generate = provider.generate

    def generate(prompt, **kwargs):
        if not provider.prompts:
            partial = normal_generate(prompt, **kwargs)
            error = RuntimeError("connection ended")
            error.partial_content = partial
            raise error
        return normal_generate(prompt, **kwargs)

    provider.generate = generate
    groups = [("age", "region"), ("age", "income")]
    profile = {"age": 31, "region": "North", "income": "limited"}
    builder = PathwayBuilderAgent(
        profile, "Infer pathways", provider,
        variable_names=list(profile), agent_ref="p00001",
        retry_delays=(0,), sleep_fn=lambda _seconds: None,
    )
    job = {
        "profile_index": 0, "builder": builder, "selected_groups": groups,
        "request_payload": build_pathway_agent_request(
            profile, "p00001", groups, 2, list(profile),
        ),
    }

    outcomes, attempts = execute_pathway_agent_pack(
        [job], group_size=2, max_reasonings_per_group=1,
    )

    assert outcomes[0]["error"] == ""
    assert len(outcomes[0]["result"]["items"]) == 2
    assert attempts[0]["provider_error"] == "connection ended"
    assert attempts[0]["response_text"]


def test_incomplete_pack_returns_saved_groups_for_checkpoint_resume() -> None:
    provider = _MissingGroupProvider()
    provider.generate = lambda *_args, **_kwargs: json.dumps({
        "agent_results": [{
            "agent_ref": "p00001",
            "edges": [{
                "source_var": "age", "target_var": "region",
                "mechanism": "mechanism", "explanation": "explanation",
            }],
        }]
    })
    profile = {"age": 31, "region": "North", "income": "limited"}
    groups = [("age", "region"), ("age", "income")]
    builder = PathwayBuilderAgent(
        profile, "Infer pathways", provider,
        variable_names=list(profile), agent_ref="p00001", retry_delays=(),
    )
    job = {
        "profile_index": 0, "builder": builder, "selected_groups": groups,
        "request_payload": build_pathway_agent_request(
            profile, "p00001", groups, 2, list(profile),
        ),
    }

    outcomes, _attempts = execute_pathway_agent_pack(
        [job], group_size=2, max_reasonings_per_group=1,
    )

    assert outcomes[0]["result"] is None
    assert outcomes[0]["partial_result"]["parse_diagnostic"]["accepted_count"] == 1
    assert outcomes[0]["partial_result"]["parse_diagnostic"]["missing_groups"] == [
        ["age", "income"]
    ]
    assert outcomes[0]["error"].startswith("1/2 pathway groups saved")


def test_resumed_generation_job_requests_only_checkpointed_missing_groups(monkeypatch) -> None:
    class Router:
        def __init__(self, **_kwargs):
            pass

        def bind_provider(self, *_args):
            return object()

    monkeypatch.setattr(execution_runtime, "LLMrouter", Router)
    saved_item = {
        "kind": "edge", "source_var": "age", "target_var": "region",
        "mechanism": "saved mechanism", "explanation": "saved explanation",
        "group_size": 2, "iteration": 0,
    }
    controller = {
        "profiles": [{"age": 31, "region": "North", "income": "limited"}],
        "generation_profile_indices": [0],
        "generation_cursor": 0,
        "run_phase": "population_generation",
        "task": "Infer pathways",
        "sampler_variable_names": ["age", "region", "income"],
        "builder_incomplete_results_by_profile": {
            "0": {
                "scope": "population", "depth": 2, "agent_ref": "p00001",
                "items": [saved_item],
            }
        },
    }

    jobs = execution_runtime._whole_agent_generation_jobs(
        controller, depth=2,
        selected_groups=[("age", "region"), ("age", "income")],
        descriptor={"provider": "openrouter", "model": "fixture", "timeout": 120},
        partial={},
    )

    assert jobs[0]["accepted_items"] == [saved_item]
    assert jobs[0]["selected_groups"] == [("age", "income")]
    assert [group["variables"] for group in jobs[0]["request_payload"]["exact_groups"]] == [
        ["age", "income"]
    ]


def _completed_publication_batch(
    project_store: PreSimulationProjectStore, *, reverse_variables: bool = False
):
    profile = {
        "id": 1,
        "element_id": "agent-1",
        "agent_type": "Researchers",
        "age": "35-44",
        "region": "North",
    }
    manifest = build_agent_grounding_manifest(
        run_id="profile-run",
        producer_stage="profile_builder",
        agents=[
            {
                "source_profile_id": 1,
                "element_id": "agent-1",
                "agent_type": "Researchers",
                "profile": {"age": "35-44", "region": "North"},
                "pathways": None,
            }
        ],
    )
    if reverse_variables:
        manifest["agents"][0]["profile"] = {"region": "North", "age": "35-44"}
    catalog = detect_agent_type_catalog([profile], source_manifest=manifest)
    entry = catalog["types"][0]
    order = build_pathway_order(
        order_id="O1",
        agent_type="Researchers",
        source_manifest_fingerprint=catalog["source_manifest_fingerprint"],
        type_schema_fingerprint=entry["type_schema_fingerprint"],
        agent_count=1,
        requirements={
            "focus_lens": "Infer pathways",
            "sample_budget": 1,
            "max_depth_ceiling": 2,
            "calibration_fraction": 1.0,
            "pathway_combination_batch_size": 1,
            "algo2_settings": {"max_reasonings_per_group": 1},
        },
        catalog_entry=entry,
    )
    batch = create_pathway_order_batch(
        orders=[order],
        catalog=catalog,
        source_run_id="profile-run",
        shared_runtime={
            "source_profiles": [profile],
            "source_manifest": manifest,
            "catalog": catalog,
        },
        batch_run_id="batch-test",
    )
    mark_current_order_running(batch, child_run_id="child-test")
    pathways = [
        {
            "kind": "edge",
            "source_var": "age",
            "target_var": "region",
            "mechanism": "balances experience with local constraints",
            "explanation": "age supplies experience while region supplies constraints",
            "group_size": 2,
        }
    ]
    row, normalized = _build_batch_rows_for_profile(
        profile, pathways, ["age", "region"]
    )
    complete_current_order(
        batch,
        rows=[row],
        normalized_rows=[normalized],
        execution_contract={
            "schema_version": PATHWAY_ORDER_EXECUTION_CONTRACT_VERSION,
            "schema_fingerprint": entry["type_schema_fingerprint"],
            "variable_names": list(entry["variable_names"]),
            "calibrated_depth": 2,
            "selected_groups_by_depth": {"2": [["age", "region"]]},
            "sampler_results_by_depth": {
                "2": {
                    "contract_version": SAMPLER_CONTRACT_VERSION,
                    "schema_fingerprint": entry["type_schema_fingerprint"],
                    "depth": 2,
                    "selected_count": 1,
                    "selected_groups": [["age", "region"]],
                    "selected_ranks": [0],
                    "overlap_units": 0,
                    "lower_bound_units": 0,
                    "optimality_gap_units": 0,
                }
            },
            "generation_coverage_by_depth": {
                "2": {
                    "1": {
                        "status": "parsed",
                        "expected_count": 1,
                        "accepted_count": 1,
                        "missing_count": 0,
                        "missing_groups": [],
                    }
                }
            },
        },
    )
    legacy_store = UnifiedPathwayProjectStore(project_store, "1")
    return (
        batch,
        PathwayExecutionContext(
            project_store=project_store,
            repository=MemoryPathwayRunRepository(legacy_store),
            order_store=PathwayOrderBatchStore(legacy_store),
            presim_root=Path(project_store.root_dir).parent,
        ),
    )


@pytest.mark.parametrize("reverse_variables", [False, True])
def test_publication_preserves_handoff_contract_and_network_loader(
    reverse_variables: bool,
) -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        batch, context = _completed_publication_batch(
            project_store, reverse_variables=reverse_variables
        )
        context.order_store.save("1", batch)
        batch = context.order_store.load("1", batch["batch_run_id"])
        expected_variables = ["region", "age"] if reverse_variables else ["age", "region"]
        assert batch["orders"][0]["execution_contract"]["variable_names"] == expected_variables
        assert list(batch["shared_runtime"]["source_manifest"]["agents"][0]["profile"]) == ["age", "region"]
        canonical = Path(tmp) / "canonical.json"
        with mock.patch(
            "pre_simulation.pathway_builder.orchestration.execution_runtime.agent_grounding_memory_pathway_path",
            return_value=canonical,
        ):
            result = publish_pathway_order_batch(
                context, project_id="1", batch=batch
            )
        publication = project_store.load_publication(
            "1", "pathway_builder", required=True, validate_artifacts=True
        )
        assert result["publication"]["fingerprint"] == publication.publication_fingerprint
        assert canonical.is_file()
        csv_path = project_store.publication_artifact_path(
            "1", "pathway_builder", "pathways_csv"
        )
        with csv_path.open(newline="", encoding="utf-8") as handle:
            assert next(csv.reader(handle)) == DETAILED_PATHWAY_COLUMNS
        assert batch["orders"][0]["execution_contract"]["variable_names"] == expected_variables
        manifest_path = project_store.publication_artifact_path(
            "1", "pathway_builder", "agent_grounding_manifest"
        )
        manifest = load_json(manifest_path, expected_type=dict)
        loaded, frame = __import__(
            "pre_simulation.network_builder.runtime.execution_runtime",
            fromlist=["manifest_dataframe"],
        ).manifest_dataframe(manifest)
        assert loaded["schema_version"] == "simulation_agent_grounding_manifest.v1"
        assert len(frame) == 1
        network_runtime = __import__(
            "pre_simulation.network_builder.runtime.execution_runtime",
            fromlist=["run_network_request", "build_unified_payload"],
        )
        network_result = network_runtime.run_network_request(
            {
                "source_manifest": manifest,
                "llm_descriptor": None,
                "design": {
                    "schema_version": "pre_simulation_network_design.v2",
                    "movement": {
                        "grid_size": 2,
                        "subgrid_size": 1,
                        "max_steps": 0,
                        "seed": 7,
                        "movement_assignments": {
                            "Researchers": {
                                "module_id": "random_walk",
                                "params": {},
                            }
                        },
                        "logic_assignments": {},
                    },
                    "inter_layer_orders": {"orders": [], "order_count": 0},
                    "contract_assignments": {
                        "Researchers": {
                            "name": "no_llm",
                            "include_profiles": False,
                            "editable_content": "",
                        }
                    },
                },
            }
        )
        network_handoff = network_runtime.build_unified_payload(
            network_result["result"], network_result["metadata"], manifest
        )
        node = network_handoff["isolated_layers"][0]["network"][
            "standalone_nodes"
        ][0]
        assert node["element_id"] == "agent-1"
        assert node["profile"] == manifest["agents"][0]["profile"]
        assert node["pathways"] == manifest["agents"][0]["pathways"]

        sim_root = Path(__file__).resolve().parents[2] / "sim"
        if str(sim_root) not in sys.path:
            sys.path.insert(0, str(sim_root))
        from simulation_engine.contracts.agent_grounding_contract import (
            normalize_agent_grounding_manifest as simulation_normalize_manifest,
        )
        from simulation_engine.interface_designs.run_readiness import (
            build_simulation_run_readiness,
        )
        from simulation_engine.sub_agents.agent_decomposition import (
            normalize_pathway_package,
        )
        from simulation_engine.sub_agents.pathway_retrieval import (
            PathwayRetriever,
            enumerate_pathways,
        )

        simulation_manifest = simulation_normalize_manifest(manifest)
        simulation_pathways = simulation_manifest["agents"][0]["pathways"]
        normalized_package = normalize_pathway_package(simulation_pathways)
        enumerated = enumerate_pathways(normalized_package)
        assert len(enumerated) == 1
        retrieval = PathwayRetriever().retrieve(
            run_identity="handoff-test",
            agent_id="agent-1",
            pathways=normalized_package,
            queries=[],
            allow_full_pathspace_fallback=False,
        )
        assert retrieval.status == "facts_only_empty_query"
        assert retrieval.pathspace_count == 1
        readiness = build_simulation_run_readiness(
            network_locked=True,
            abm_locked=True,
            agent_descriptors={
                "agent-1": {
                    "profile": simulation_manifest["agents"][0]["profile"],
                    "pathways": simulation_pathways,
                    "agent_prompt_design": {
                        "schema_version": "simulation_agent_prompt_design.v3",
                        "task_planner_instructions": "Select the applicable work.",
                        "responder_instructions": "Respond consistently with the profile.",
                        "authored_task": "Review the scenario and choose an action.",
                        "authored_items": [
                            {
                                "item_id": "A1",
                                "kind": "task",
                                "text": "Review the scenario and choose an action.",
                                "authored_subitem_ordinal": 1,
                                "outcome_contract": {
                                    "mode": "open_response",
                                    "options": [
                                        {
                                            "key": "OPEN_RESPONSE",
                                            "label": "Open response",
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                }
            },
            lifecycle_locked=True,
            exposure_locked=True,
            exposure_error=None,
            llm_locked=True,
            sim_loop_locked=True,
        )
        assert readiness.ready is True
        pathways_csv = project_store.publication_artifact_path(
            "1", "pathway_builder", "pathways_csv"
        )
        simulation_csv = project_store.publication_artifact_path(
            "1", "pathway_builder", "simulation_ready_csv"
        )
        assert pathways_csv.read_text(encoding="utf-8").splitlines()[0] == (
            "id,element_id,agent_type,vars_and_values,pathways"
        )
        assert simulation_csv.read_text(encoding="utf-8").splitlines()[0] == (
            "profile_id,element_id,agent_type,profile_var_value,profile"
        )


def test_canonical_handoff_is_restored_when_project_publication_fails() -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        batch, context = _completed_publication_batch(project_store)
        canonical = Path(tmp) / "canonical.json"
        canonical.write_text("previous publication\n", encoding="utf-8")
        with (
            mock.patch(
                "pre_simulation.pathway_builder.orchestration.execution_runtime.agent_grounding_memory_pathway_path",
                return_value=canonical,
            ),
            mock.patch.object(
                project_store, "publish", side_effect=RuntimeError("injected failure")
            ),
        ):
            with pytest.raises(RuntimeError, match="injected failure"):
                publish_pathway_order_batch(context, project_id="1", batch=batch)
        assert canonical.read_text(encoding="utf-8") == "previous publication\n"
        assert project_store.load_publication(
            "1", "pathway_builder", required=False
        ) is None


@pytest.mark.parametrize("variables", [
    ["age"],
    ["age", "region", "income"],
    ["age", "location"],
    ["Age", "region"],
    ["age", "region", "region"],
])
def test_publication_rejects_changed_sampler_variables(variables) -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        batch, _ = _completed_publication_batch(project_store)
        batch["orders"][0]["execution_contract"]["variable_names"] = variables
        with pytest.raises(PathwayOrderError, match="sampler variables drifted"):
            aggregate_pathway_order_batch(
                batch=batch,
                source_manifest=batch["shared_runtime"]["source_manifest"],
            )


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_publication_rejects_changed_detailed_columns(change) -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        batch, context = _completed_publication_batch(project_store)
        row = batch["orders"][0]["rows"][0]
        if change == "missing":
            # Aggregation allows empty pathways; the CSV contract still requires the field.
            del row["pathways"]
        else:
            row["unexpected"] = "value"
        with mock.patch.object(context.repository, "start_run") as start:
            with pytest.raises(PathwayOrderError, match="Detailed Pathway CSV columns changed"):
                publish_pathway_order_batch(context, project_id="1", batch=batch)
        start.assert_not_called()


def test_publication_blocks_incomplete_sampler_generation_audit() -> None:
    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()
        batch, context = _completed_publication_batch(project_store)
        batch["orders"][0]["execution_contract"][
            "generation_coverage_by_depth"
        ] = {"2": {}}
        canonical = Path(tmp) / "canonical.json"
        with mock.patch(
            "pre_simulation.pathway_builder.orchestration.execution_runtime.agent_grounding_memory_pathway_path",
            return_value=canonical,
        ):
            with pytest.raises(PathwayOrderError, match="coverage is incomplete"):
                publish_pathway_order_batch(context, project_id="1", batch=batch)
        assert not canonical.exists()
        assert project_store.load_publication(
            "1", "pathway_builder", required=False
        ) is None


def test_project_publication_rolls_back_every_fixed_write_failure() -> None:
    from pre_simulation.shared.project_manager import models as project_models

    with TemporaryDirectory() as tmp:
        project_store = PreSimulationProjectStore(Path(tmp) / "projects")
        project_store.ensure_default_project()

        def artifacts(label: str) -> dict[str, ArtifactInput]:
            return {
                "agent_grounding_manifest": ArtifactInput.text(
                    "output/agent_grounding_manifest.json",
                    json.dumps({"label": label}) + "\n",
                    artifact_type="agent_grounding_manifest",
                ),
                "pathways_csv": ArtifactInput.text(
                    "output/pathways.csv", f"id\n{label}\n", artifact_type="csv"
                ),
                "simulation_ready_csv": ArtifactInput.text(
                    "output/simulation_ready.csv",
                    f"profile_id\n{label}\n",
                    artifact_type="csv",
                ),
                "bundle": ArtifactInput.text(
                    "output/bundle.json",
                    json.dumps({"bundle": label}) + "\n",
                    artifact_type="memory_pathway_bundle",
                ),
            }

        prior = project_store.publish("1", "pathway_builder", artifacts("prior"))
        paths = project_store.builder_paths("1", "pathway_builder")
        targets = [
            paths.builder_dir / reference["path"]
            for reference in prior.artifacts.values()
        ] + [paths.publication_file]
        prior_bytes = {target: target.read_bytes() for target in targets}
        real_replace = project_models.os.replace

        for fail_at in range(1, len(targets) + 1):
            calls = 0

            def injected(source, destination):
                nonlocal calls
                if Path(destination) in targets:
                    calls += 1
                    if calls == fail_at:
                        raise OSError(f"injected publication write {fail_at}")
                return real_replace(source, destination)

            with mock.patch.object(project_models.os, "replace", injected):
                with pytest.raises(OSError, match="injected publication write"):
                    project_store.publish(
                        "1", "pathway_builder", artifacts(f"next-{fail_at}")
                    )
            assert {target: target.read_bytes() for target in targets} == prior_bytes
            restored = project_store.load_publication(
                "1", "pathway_builder", required=True, validate_artifacts=True
            )
            assert restored.publication_fingerprint == prior.publication_fingerprint


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("typos", [False, True])
def test_mechanism_only_single_provider_call(depth, use_async, typos):
    job = _anchoring_job(depth)
    result = _anchoring_result(job, count=1)
    entry = result["edges"][0] if depth == 2 else result["pathways"][0]["entries"][0]
    expected = entry["mechanism"]
    if typos:
        result["Agent_Ref"] = result.pop("agent_ref")
        entry["mechanis"] = entry.pop("mechanism")
    reply = json.dumps({"parameters": {"agentResults" if typos else "agent_results": [result]}})
    provider = mock.Mock(last_request_package={}, last_response_package={})
    provider.generate.return_value = reply
    provider.async_generate = mock.AsyncMock(return_value=reply)
    job["builder"].provider_client = provider
    args = ([job],)
    if use_async:
        outcomes, attempts = asyncio.run(execute_pathway_agent_pack_async(*args, group_size=depth))
        provider.async_generate.assert_awaited_once()
    else:
        outcomes, attempts = execute_pathway_agent_pack(*args, group_size=depth)
        provider.generate.assert_called_once()
    [stored] = outcomes[0]["result"]["items"]
    entry = stored if depth == 2 else stored["entries"][0]
    assert (entry["mechanism"], entry["reasoning"], entry["explanation"]) == (expected, expected, "")
    [attempt] = attempts
    repairs = attempt["envelope"]["field_repairs"]
    assert [r["replacement"] for r in repairs] == (["agent_results", "agent_ref", "mechanism"] if typos else [])
    assert all(r["path"].startswith("/parameters/") and r["score"] >= .90 for r in repairs)


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("fields", [
    {"reasoning": "other"}, {"explanation": "other"}, {"mechanism": " ", "reasoning": "other"},
    {"mechanism": 123}, {"mechanism": {"text": "other"}}, {"mechanism": ["other"]},
    {"mechanis": "one", "Mechanism": "two"}, {"mech": "below threshold"},
    {"mechanism": "", "mechanis": "occupied"},
])
def test_invalid_mechanism_cannot_be_repaired_from_content(depth, fields):
    job = _anchoring_job(depth)
    result = _anchoring_result(job, 1)
    entry = result["edges"][0] if depth == 2 else result["pathways"][0]["entries"][0]
    del entry["mechanism"]
    entry.update(fields)
    assert job["builder"].parse_tool(json.dumps({"agent_results": [result]}), depth,
                                     selected_groups=job["selected_groups"]) == []
    assert job["builder"].last_parse_diagnostic["missing_count"] == 1
    assert not job["builder"].last_parse_diagnostic["field_repairs"]


def test_historical_pathways_survive_export_and_retrieval(tmp_path, monkeypatch):
    from pre_simulation.pathway_builder.retrieval.chat_rag import enumerate_pathways
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "sim"))
    from simulation_engine.sub_agents.pathway_retrieval import enumerate_pathways as simulation_enumerate

    job = _anchoring_job(3)
    original = [
        {"kind": "edge", "source_var": "age", "target_var": "income",
         "reasoning": "Historical edge.", "explanation": "Neutral. Historical label."},
        {"kind": "pathway", "variables": job["builder"].variable_names,
         "reasonings": ["Historical group."]},
    ]
    path = tmp_path / "historical.json"
    path.write_text(json.dumps(original))
    loaded = load_json(path)
    detailed, flattened = _build_batch_rows_for_profile(job["builder"].profile, loaded, job["builder"].variable_names)
    assert json.loads(detailed["pathways"]) == original
    for reader in (enumerate_pathways, simulation_enumerate):
        texts = [entry["reasoning"] for entry in reader(loaded)]
        assert texts == ["Historical edge.", "Historical group."]
        assert all(text in flattened["profile"] for text in texts)


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("use_async", [False, True])
def test_packed_repair_preserves_owners_and_retries_only_unresolved(depth, use_async):
    jobs = [_anchoring_job(depth, ref) for ref in ("A", "B", "C")]
    requested_refs = []

    def generate(prompt, **kwargs):
        requests = json.JSONDecoder().raw_decode(prompt.split("## Independent agent requests\n", 1)[1])[0]
        refs = [r["agent_ref"] for r in requests["agent_requests"]]
        requested_refs.append(refs)
        records = []
        for ref in reversed(refs):
            record = _anchoring_result(next(j for j in jobs if j["builder"].agent_ref == ref), 1)
            entry = record["edges"][0] if depth == 2 else record["pathways"][0]["entries"][0]
            del entry["mechanism"]
            key = {"A": "mechanism", "B": "mechanis", "C": "reasoning"}[ref]
            entry[key if len(requested_refs) == 1 else "mechanism"] = f"Pathway for {ref}."
            records.append(record)
        return json.dumps({"agentResults": records})

    provider = mock.Mock(last_request_package={}, last_response_package={})
    provider.generate.side_effect = generate
    provider.async_generate = mock.AsyncMock(side_effect=generate)
    for job in jobs:
        job["builder"].provider_client = provider
        job["builder"].retry_delays = (0,)
    if use_async:
        outcomes, _ = asyncio.run(execute_pathway_agent_pack_async(jobs, group_size=depth))
    else:
        outcomes, _ = execute_pathway_agent_pack(jobs, group_size=depth)
    assert requested_refs == [["A", "B", "C"], ["C"]]
    for outcome in outcomes:
        [stored] = outcome["result"]["items"]
        assert stored.get("entries", [stored])[0]["mechanism"] == f"Pathway for {outcome['builder'].agent_ref}."


def _owned_partial_payload(index, *, depth=2, scope="population"):
    return {"profile_index": index, "agent_ref": f"p{index + 1:05d}",
            "scope": scope, "depth": depth, "batch_index": 0,
            "items": [{"mechanism": f"Profile {index} pathway"}]}


@pytest.mark.parametrize("wave_size", [15, 30])
def test_partial_map_never_copies_a_legacy_mirror_into_next_wave(wave_size):
    partial = {}
    controller = {"run_phase": "population_generation", "group_size": 2}
    for start in range(0, 100, wave_size):
        controller.update(profile_index=start,
                          _durable_builder_batch_results_by_profile=partial,
                          _durable_builder_batch_results=[_owned_partial_payload(0)] if partial else [])
        partial = execution_runtime._normalise_durable_builder_partial_results(controller)
        assert start not in partial
        for index in range(start, min(start + wave_size, 100)):
            partial[index] = [_owned_partial_payload(index)]
    assert len(partial) == 100
    assert all(rows[0]["profile_index"] == index for index, rows in partial.items())


@pytest.mark.parametrize("change", [
    {"profile_index": 1}, {"agent_ref": "p00002"}, {"depth": 3},
    {"scope": "calibration"}, {"agent_id": 999},
])
def test_partial_mapping_rejects_inconsistent_ownership(change):
    controller = {"run_phase": "population_generation", "group_size": 2,
                  "profiles": [{"id": 10}], "profile_index": 0,
                  "_durable_builder_batch_results_by_profile": {
                      "0": [{**_owned_partial_payload(0), **change}]}}
    with pytest.raises(RuntimeError, match="ownership mismatch"):
        execution_runtime._normalise_durable_builder_partial_results(controller)


def test_empty_authoritative_map_ignores_legacy_mirror():
    assert execution_runtime._normalise_durable_builder_partial_results({
        "run_phase": "population_generation", "group_size": 2, "profile_index": 0,
        "_durable_builder_batch_results_by_profile": {},
        "_durable_builder_batch_results": [_owned_partial_payload(0)],
    }) == {}


def test_legacy_partial_requires_explicit_matching_owner():
    controller = {"run_phase": "population_generation", "group_size": 2, "profile_index": 1}
    for payload in (_owned_partial_payload(0), {"items": [], "batch_index": 0}):
        controller["_durable_builder_batch_results"] = [payload]
        assert execution_runtime._normalise_durable_builder_partial_results(controller) == {}
    controller["_durable_builder_batch_results"] = [_owned_partial_payload(1)]
    assert execution_runtime._normalise_durable_builder_partial_results(controller) == {
        1: [_owned_partial_payload(1)]
    }
