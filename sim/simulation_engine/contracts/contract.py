from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROFILE_BUILDER_STAGE = "profile_builder_output"
MEMORY_PATHWAY_STAGE = "memory_pathway_output"
NETWORK_BUILDER_STAGE = "network_builder_output"
SIMULATION_ENGINE_STAGE = "simulation_engine_output"
ARTIFACTS_DIRNAME = "artifacts"

PROFILES_PROFILE_BUILDER_TO_MEMORY_PATHWAY_PREFIX = (
    "profiles_profile_builder_memory_pathway_"
)
AGENTS_PROFILE_BUILDER_TO_NETWORK_BUILDER_PREFIX = (
    "agents_profile_builder_network_builder_"
)
PATHWAY_PROFILE_MEMORY_PATHWAY_TO_NETWORK_BUILDER_PREFIX = (
    "pathway_profile_memory_pathway_network_builder_"
)
AGENT_GROUNDING_PROFILE_BUILDER_PREFIX = "agent_grounding_profile_builder_"
AGENT_GROUNDING_MEMORY_PATHWAY_PREFIX = "agent_grounding_memory_pathway_"
NETWORK_NETWORK_BUILDER_TO_SIMULATION_ENGINE_PREFIX = (
    "network_network_builder_simulation_engine_"
)
STEP_0_PLAN_SIMULATION_ENGINE_PREFIX = "step_0_plan_simulation_engine_"
RUN_REPORT_SIMULATION_ENGINE_PREFIX = "run_report_simulation_engine_"
REFLECTION_SIGNALS_SIMULATION_ENGINE_PREFIX = (
    "reflection_signals_simulation_engine_"
)
REFLECTION_SIGNALS_CAPTURE_RAW_FILENAME = "reflection_signals_capture.json"
CSV_SUFFIX = ".csv"
JSON_SUFFIX = ".json"


@dataclass(frozen=True)
class StagePaths:
    run_dir: Path
    stage_dir: Path
    raw_dir: Path
    canonical_dir: Path


def sim_engine_root(repo_root: str | Path) -> Path:
    return Path(repo_root).resolve() / "runtime_data"


def run_dir(repo_root: str | Path, run_id: str) -> Path:
    return sim_engine_root(repo_root) / str(run_id)


def artifacts_dir(repo_root: str | Path, run_id: str) -> Path:
    return run_dir(repo_root, run_id) / ARTIFACTS_DIRNAME


def stage_paths(repo_root: str | Path, run_id: str, stage_name: str) -> StagePaths:
    run_root = run_dir(repo_root, run_id)
    stage_dir_path = run_root / str(stage_name)
    return StagePaths(
        run_dir=run_root,
        stage_dir=stage_dir_path,
        raw_dir=stage_dir_path / "raw",
        canonical_dir=stage_dir_path / "canonical",
    )


def profile_builder_stage_paths(repo_root: str | Path, run_id: str) -> StagePaths:
    return stage_paths(repo_root, run_id, PROFILE_BUILDER_STAGE)


def memory_pathway_stage_paths(repo_root: str | Path, run_id: str) -> StagePaths:
    return stage_paths(repo_root, run_id, MEMORY_PATHWAY_STAGE)


def network_builder_stage_paths(repo_root: str | Path, run_id: str) -> StagePaths:
    return stage_paths(repo_root, run_id, NETWORK_BUILDER_STAGE)


def simulation_engine_stage_paths(repo_root: str | Path, run_id: str) -> StagePaths:
    return stage_paths(repo_root, run_id, SIMULATION_ENGINE_STAGE)


def ensure_run_layout(repo_root: str | Path, run_id: str) -> Path:
    run_root = run_dir(repo_root, run_id)
    for stage_name in (
        PROFILE_BUILDER_STAGE,
        MEMORY_PATHWAY_STAGE,
        NETWORK_BUILDER_STAGE,
        SIMULATION_ENGINE_STAGE,
    ):
        stage = stage_paths(repo_root, run_id, stage_name)
        stage.raw_dir.mkdir(parents=True, exist_ok=True)
        stage.canonical_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir(repo_root, run_id).mkdir(parents=True, exist_ok=True)
    return run_root


def profiles_profile_builder_to_memory_pathway_path(
    repo_root: str | Path,
    run_id: str,
) -> Path:
    return (
        profile_builder_stage_paths(repo_root, run_id).canonical_dir
        / f"{PROFILES_PROFILE_BUILDER_TO_MEMORY_PATHWAY_PREFIX}{run_id}{CSV_SUFFIX}"
    )


def agents_profile_builder_to_network_builder_path(
    repo_root: str | Path,
    run_id: str,
) -> Path:
    return (
        profile_builder_stage_paths(repo_root, run_id).canonical_dir
        / f"{AGENTS_PROFILE_BUILDER_TO_NETWORK_BUILDER_PREFIX}{run_id}{CSV_SUFFIX}"
    )


def pathway_profile_memory_pathway_to_network_builder_path(
    repo_root: str | Path,
    run_id: str,
) -> Path:
    return (
        memory_pathway_stage_paths(repo_root, run_id).canonical_dir
        / f"{PATHWAY_PROFILE_MEMORY_PATHWAY_TO_NETWORK_BUILDER_PREFIX}{run_id}{CSV_SUFFIX}"
    )


def agent_grounding_profile_builder_path(
    repo_root: str | Path,
    run_id: str,
) -> Path:
    return (
        profile_builder_stage_paths(repo_root, run_id).canonical_dir
        / f"{AGENT_GROUNDING_PROFILE_BUILDER_PREFIX}{run_id}{JSON_SUFFIX}"
    )


def agent_grounding_memory_pathway_path(
    repo_root: str | Path,
    run_id: str,
) -> Path:
    return (
        memory_pathway_stage_paths(repo_root, run_id).canonical_dir
        / f"{AGENT_GROUNDING_MEMORY_PATHWAY_PREFIX}{run_id}{JSON_SUFFIX}"
    )


def network_network_builder_to_simulation_engine_path(
    repo_root: str | Path,
    run_id: str,
) -> Path:
    return (
        network_builder_stage_paths(repo_root, run_id).canonical_dir
        / f"{NETWORK_NETWORK_BUILDER_TO_SIMULATION_ENGINE_PREFIX}{run_id}{JSON_SUFFIX}"
    )


def simulation_engine_step_0_plan_path(
    repo_root: str | Path,
    run_id: str,
) -> Path:
    return (
        simulation_engine_stage_paths(repo_root, run_id).canonical_dir
        / f"{STEP_0_PLAN_SIMULATION_ENGINE_PREFIX}{run_id}{JSON_SUFFIX}"
    )


def simulation_engine_run_report_path(
    repo_root: str | Path,
    run_id: str,
) -> Path:
    return (
        simulation_engine_stage_paths(repo_root, run_id).canonical_dir
        / f"{RUN_REPORT_SIMULATION_ENGINE_PREFIX}{run_id}{JSON_SUFFIX}"
    )


def simulation_engine_reflection_signals_path(
    repo_root: str | Path,
    run_id: str,
) -> Path:
    return (
        simulation_engine_stage_paths(repo_root, run_id).canonical_dir
        / f"{REFLECTION_SIGNALS_SIMULATION_ENGINE_PREFIX}{run_id}{JSON_SUFFIX}"
    )


def simulation_engine_reflection_signals_capture_path(
    repo_root: str | Path,
    run_id: str,
) -> Path:
    return (
        simulation_engine_stage_paths(repo_root, run_id).raw_dir
        / REFLECTION_SIGNALS_CAPTURE_RAW_FILENAME
    )


def extract_run_id_from_canonical_filename(
    filename: str | Path,
    *,
    prefix: str,
    suffix: str,
) -> str | None:
    name = Path(filename).name
    if not name.startswith(prefix) or not name.endswith(suffix):
        return None
    run_id = name[len(prefix) : len(name) - len(suffix)]
    return run_id or None


def extract_profile_builder_memory_pathway_run_id(filename: str | Path) -> str | None:
    return extract_run_id_from_canonical_filename(
        filename,
        prefix=PROFILES_PROFILE_BUILDER_TO_MEMORY_PATHWAY_PREFIX,
        suffix=CSV_SUFFIX,
    )


def extract_profile_builder_network_builder_run_id(filename: str | Path) -> str | None:
    return extract_run_id_from_canonical_filename(
        filename,
        prefix=AGENTS_PROFILE_BUILDER_TO_NETWORK_BUILDER_PREFIX,
        suffix=CSV_SUFFIX,
    )


def extract_agent_grounding_profile_builder_run_id(
    filename: str | Path,
) -> str | None:
    return extract_run_id_from_canonical_filename(
        filename,
        prefix=AGENT_GROUNDING_PROFILE_BUILDER_PREFIX,
        suffix=JSON_SUFFIX,
    )


def extract_agent_grounding_memory_pathway_run_id(
    filename: str | Path,
) -> str | None:
    return extract_run_id_from_canonical_filename(
        filename,
        prefix=AGENT_GROUNDING_MEMORY_PATHWAY_PREFIX,
        suffix=JSON_SUFFIX,
    )
