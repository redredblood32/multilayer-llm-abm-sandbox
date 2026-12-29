from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import pytest


PRESIM_ROOT = Path(__file__).resolve().parents[1]
if str(PRESIM_ROOT) not in sys.path:
    sys.path.insert(0, str(PRESIM_ROOT))

from pre_simulation.pathway_builder.agents.chat_agent import (
    ChatValidationError,
    enumerate_profile_facts,
    resolve_selected_profile_facts,
)
from pre_simulation.pathway_builder.agents.decomposition_agent import (
    DecompositionAgent,
    DecompositionValidationError,
)
from pre_simulation.pathway_builder.agents.planner_agent import (
    PlannerResult,
    PlannerTask,
    complete_runtime_task,
    create_runtime_master_plan,
    fail_runtime_task,
    mark_runtime_task_running,
    retry_runtime_task,
)
from pre_simulation.pathway_builder.algorithms.calibration_profiles import (
    CalibrationSettings,
    select_calibration_profiles,
)
from pre_simulation.pathway_builder.checkpoints.runtime import (
    CHAT_PROFILE_MANIFEST_SCHEMA_VERSION,
    CHAT_PROFILE_SCHEMA_VERSION,
    MemoryPathwayRunRepository,
    _validate_chat_profile_payload,
    build_chat_profile_artifact_writes,
)
from pre_simulation.pathway_builder.checkpoints.models import (
    AtomicJsonFile,
    MemoryPathwayProjectStore,
    ProjectStatus,
)
from pre_simulation.pathway_builder.orchestration import execution_runtime
from pre_simulation.shared.contracts.agent_grounding_contract import (
    MANIFEST_SCHEMA_VERSION,
    build_agent_grounding_manifest,
)
from pre_simulation.shared.contracts.profile_variable_contract import (
    ProfileVariableContractError,
    flattened_profile_variable_names,
    is_reserved_profile_metadata_field,
    project_profile_values,
)


PATHWAY_ROOT = PRESIM_ROOT / "pre_simulation" / "pathway_builder"


@pytest.mark.parametrize(
    "field_name",
    [
        "id",
        " ID ",
        "source_profile_id",
        "Source_Profile_ID",
        "type",
        "TYPE",
        "element_id",
        "Element_ID",
        "agent_type",
        "Agent_Type",
        "_runtime_only",
    ],
)
def test_reserved_profile_metadata_predicate_is_canonical(field_name: str) -> None:
    assert is_reserved_profile_metadata_field(field_name)


@pytest.mark.parametrize(
    "field_name",
    ["age", "identity", "agent_typology", "source_profile", "element"],
)
def test_reserved_profile_metadata_predicate_preserves_public_names(
    field_name: str,
) -> None:
    assert not is_reserved_profile_metadata_field(field_name)


def test_flattened_profile_projection_preserves_only_public_fields() -> None:
    record = {
        "id": 7,
        "source_profile_id": 7,
        "type": "Citizen",
        "element_id": "agent-7",
        "agent_type": "Citizen",
        "age": 42,
        "region": "North",
        "_runtime": "private",
    }
    variable_names = flattened_profile_variable_names(record)
    assert variable_names == ["age", "region"]
    assert project_profile_values(record, variable_names) == {
        "age": 42,
        "region": "North",
    }


def test_generation_integration_preserves_configured_multiple_reasonings() -> None:
    profile = {"id": 1, "age": 42, "region": "North"}
    items = [
        {
            "kind": "edge",
            "source_var": "age",
            "target_var": "region",
            "group_size": 2,
            "iteration": 0,
            "mechanism": mechanism,
            "reasoning": mechanism,
            "explanation": f"Why {mechanism}",
        }
        for mechanism in ("First mechanism", "Second mechanism")
    ]
    diagnostic = {
        "status": "parsed",
        "expected_count": 1,
        "accepted_count": 1,
        "missing_count": 0,
        "missing_groups": [],
        "accepted_groups": [["age", "region"]],
        "kept_count": 2,
    }
    controller = {
        "profiles": [profile],
        "mode": "batch",
        "completed_steps": 0,
        "total_steps": 1,
        "algo2_settings": {"max_reasonings_per_group": 2},
    }

    execution_runtime._record_pathway_builder_generation_result_memory_pathway(
        controller,
        group_size=2,
        profile_index=0,
        profile=profile,
        new_items=items,
        parse_diagnostic=diagnostic,
    )

    assert controller["raw_items_by_profile_index"] == [items]
    assert controller["generation_coverage_by_depth"][2]["1"]["accepted_count"] == 1


def test_publication_boundary_preserves_multiple_reasonings() -> None:
    profile = {"age": 42, "region": "North"}
    pathways = [
        {
            "kind": "edge",
            "source_var": "age",
            "target_var": "region",
            "group_size": 2,
            "iteration": 0,
            "mechanism": mechanism,
            "reasoning": mechanism,
            "explanation": f"Why {mechanism}",
        }
        for mechanism in ("First mechanism", "Second mechanism")
    ]
    source = build_agent_grounding_manifest(
        run_id="profile-run",
        producer_stage="profile_builder",
        agents=[{
            "source_profile_id": 1,
            "element_id": "agent-1",
            "agent_type": "Resident",
            "profile": profile,
            "pathways": None,
        }],
    )
    manifest = execution_runtime._build_enriched_grounding_manifest(
        {"source_grounding_manifest": source},
        [{
            "id": 1,
            "element_id": "agent-1",
            "agent_type": "Resident",
            "vars_and_values": json.dumps(profile),
            "pathways": json.dumps(pathways),
        }],
    )

    assert len(manifest["agents"][0]["pathways"]) == 2


def test_chat_facts_never_expose_routing_metadata() -> None:
    facts = enumerate_profile_facts(
        {
            "ID": 4,
            "source_profile_id": 4,
            "element_id": "agent-4",
            "agent_type": "Resident",
            "age": 33,
            "region": "West",
            "_runtime": "hidden",
        }
    )
    assert facts == [
        {"fact_id": "V1", "domain": "age", "value": 33},
        {"fact_id": "V2", "domain": "region", "value": "West"},
    ]
    with pytest.raises(ChatValidationError, match="Unknown selected profile field"):
        resolve_selected_profile_facts(
            {"agent_type": "Resident", "age": 33},
            [{"domain": "agent_type", "role": "context"}],
        )


class _FailIfCalledClient:
    def __init__(self) -> None:
        self.call_count = 0

    def generate(self, *_args, **_kwargs):
        self.call_count += 1
        raise AssertionError("invalid domains reached the decomposition LLM")


def test_decomposition_rejects_metadata_before_an_llm_request() -> None:
    client = _FailIfCalledClient()
    agent = DecompositionAgent(client, rag=None)
    with pytest.raises(DecompositionValidationError, match="reserved metadata"):
        agent.decompose(
            task="What would this person do?",
            profile_domains=["age", "agent_type"],
        )
    assert client.call_count == 0


def test_decomposition_rejects_case_duplicated_domains_before_llm() -> None:
    client = _FailIfCalledClient()
    agent = DecompositionAgent(client, rag=None)
    with pytest.raises(DecompositionValidationError, match="Duplicate profile"):
        agent.decompose(
            task="What would this person do?",
            profile_domains=["Age", "age"],
        )
    assert client.call_count == 0


def test_calibration_is_invariant_to_runtime_metadata() -> None:
    settings = CalibrationSettings(
        fraction=0.5,
        minimum_profiles=2,
        maximum_profiles=2,
    )
    profiles = [
        {"id": 0, "trait": "common"},
        {"id": 1, "trait": "common"},
        {"id": 2, "trait": "rare"},
        {"id": 3, "trait": "common"},
    ]
    metadata_variant = [
        {**profiles[0], "element_id": "unique", "agent_type": "Citizen"},
        {**profiles[1], "element_id": "shared", "agent_type": "Citizen"},
        {**profiles[2], "element_id": "shared", "agent_type": "Citizen"},
        {**profiles[3], "element_id": "shared", "agent_type": "Citizen"},
    ]
    expected = select_calibration_profiles(
        profiles,
        settings,
        variable_names=["trait"],
    )
    explicit = select_calibration_profiles(
        metadata_variant,
        settings,
        variable_names=["trait"],
    )
    compatibility = select_calibration_profiles(metadata_variant, settings)
    assert expected.selected_profile_indices == (2, 0)
    assert explicit.selected_profile_indices == expected.selected_profile_indices
    assert compatibility.selected_profile_indices == expected.selected_profile_indices


def test_graph_projection_uses_only_the_explicit_variable_schema() -> None:
    graph = execution_runtime._build_variable_projection(
        [
            {"kind": "edge", "source_var": "age", "target_var": "region"},
            {
                "kind": "pathway",
                "variables": ["region", "income", "agent_type"],
            },
        ],
        ["age", "region", "income"],
    )
    assert set(graph.nodes) == {"age", "region", "income"}
    assert {frozenset(edge) for edge in graph.edges} == {
        frozenset(("age", "region")),
        frozenset(("region", "income")),
    }
    with pytest.raises(ProfileVariableContractError, match="reserved metadata"):
        execution_runtime._build_variable_projection([], ["age", "id"])


def test_legacy_chat_profile_projection_is_in_memory_only() -> None:
    payload = {
        "schema_version": CHAT_PROFILE_SCHEMA_VERSION,
        "agent_id": "7",
        "profile": {
            "id": "7",
            "source_profile_id": 7,
            "element_id": "agent-7",
            "agent_type": "Citizen",
            "age": 42,
            "region": "North",
        },
        "pathways": [],
    }
    original = json.loads(json.dumps(payload))
    projected = _validate_chat_profile_payload(
        payload,
        expected_agent_id="7",
        expected_pathway_count=0,
    )
    assert payload == original
    assert projected["variable_names"] == ["age", "region"]
    assert projected["profile"] == {"age": 42, "region": "North", "id": "7"}


@pytest.mark.parametrize("manifest_backed", [True, False])
def test_existing_chat_content_loads_without_rewriting_artifacts(
    tmp_path: Path,
    manifest_backed: bool,
) -> None:
    store = MemoryPathwayProjectStore(tmp_path)
    project = store.create_project(
        "Manifest chat" if manifest_backed else "Bundle chat"
    )
    repository = MemoryPathwayRunRepository(store)
    row = {
        "id": 3,
        "agent_type": "Citizen",
        "vars_and_values": json.dumps({"role": "role-3"}),
        "pathways": json.dumps([]),
    }
    started = repository.start_run(
        project.project_id,
        frozen_input={"mode": "pathway_order_batch_aggregate"},
        controller={},
        cursor={},
    )
    run_id = started.checkpoint.run_id
    paths = store.run_paths(project.project_id, run_id)
    AtomicJsonFile(paths.bundle_json).write(
        {
            "schema_version": "memory_pathway_bundle.v1",
            "chat_rows": [row],
        }
    )
    bundle_reference = repository.register_plain_file(
        project.project_id,
        run_id,
        relative_path=paths.relative(paths.bundle_json),
        artifact_type="json",
    )
    repository.commit(
        project.project_id,
        phase="complete",
        cursor={},
        controller={},
        artifact_writes=(
            build_chat_profile_artifact_writes([row])
            if manifest_backed
            else ()
        ),
        artifact_references={"output.bundle_json": bundle_reference},
        status=ProjectStatus.COMPLETED.value,
    )
    immutable_path = (
        next(paths.chat_profiles_dir.glob("*.json.gz"))
        if manifest_backed
        else paths.bundle_json
    )
    before = immutable_path.read_bytes()

    loaded = repository.load_completed_chat_profile(
        project.project_id,
        run_id,
        "3",
    )

    assert loaded["variable_names"] == ["role"]
    assert loaded["profile"] == {"role": "role-3", "id": "3"}
    assert immutable_path.read_bytes() == before


def test_completed_plan_results_survive_failure_and_retry() -> None:
    planner_result = PlannerResult(
        plan_title="Two tasks",
        tasks=[
            PlannerTask("T1", "question", "First", "Answer first"),
            PlannerTask("T2", "question", "Second", "Answer second"),
        ],
    )
    plan = create_runtime_master_plan(
        planner_result,
        original_request="Answer both",
        memory_enabled=True,
    )
    mark_runtime_task_running(plan)
    complete_runtime_task(
        plan,
        task_id="T1",
        result={"response": "first result"},
        interaction_id="q1",
    )
    completed_snapshot = json.loads(json.dumps(plan["tasks"][0]))
    mark_runtime_task_running(plan)
    fail_runtime_task(plan, "simulated current-task failure")
    assert plan["tasks"][0] == completed_snapshot
    assert plan["current_task_index"] == 1
    retry_runtime_task(plan)
    assert plan["tasks"][0] == completed_snapshot
    assert plan["tasks"][1]["status"] == "pending"


def test_frozen_pathway_contract_versions_and_columns_remain_unchanged() -> None:
    assert MANIFEST_SCHEMA_VERSION == "simulation_agent_grounding_manifest.v1"
    assert execution_runtime.MEMORY_PATHWAY_BUNDLE_SCHEMA_VERSION == (
        "memory_pathway_bundle.v1"
    )
    assert CHAT_PROFILE_MANIFEST_SCHEMA_VERSION == "memory_pathway_chat_manifest.v1"
    assert CHAT_PROFILE_SCHEMA_VERSION == "memory_pathway_chat_profile.v1"
    assert execution_runtime.DETAILED_PATHWAY_COLUMNS == [
        "id",
        "element_id",
        "agent_type",
        "vars_and_values",
        "pathways",
    ]
    assert execution_runtime.SIMULATION_READY_COLUMNS == [
        "profile_id",
        "element_id",
        "agent_type",
        "profile_var_value",
        "profile",
    ]


def test_pathway_code_has_no_local_metadata_aliases_or_literal_filters() -> None:
    reserved = {
        "id",
        "source_profile_id",
        "type",
        "element_id",
        "agent_type",
    }
    for path in PATHWAY_ROOT.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "_PROFILE_METADATA_FIELDS" not in source, path
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else [node.target]
                )
                assert all(
                    not (
                        isinstance(target, ast.Name)
                        and target.id.endswith("PROFILE_METADATA_FIELDS")
                    )
                    for target in targets
                ), path
            if not isinstance(node, ast.Compare):
                continue
            if not any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
                continue
            for comparator in node.comparators:
                if not isinstance(comparator, (ast.Set, ast.Tuple, ast.List)):
                    continue
                literal_names = {
                    item.value.casefold()
                    for item in comparator.elts
                    if isinstance(item, ast.Constant)
                    and isinstance(item.value, str)
                }
                assert len(literal_names & reserved) < 2, path
