"""Resolve complete Pre-Simulation grounding by content identity, never recency."""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import sys
from typing import Any, Sequence

try:
    import simulation_engine
except ModuleNotFoundError:
    from sim import simulation_engine
    sys.modules.setdefault("simulation_engine", simulation_engine)

from simulation_engine.contracts.reflection_v2_contract import canonical_json_sha256
from simulation_engine.contracts.agent_grounding_contract import normalize_agent_grounding_manifest
from simulation_engine.sub_agents.agent_decomposition import (
    normalize_profile, normalize_pathway_package, pathway_package_fingerprint,
)
from reflection_engine.Reflection_engine_main.result_export_workbook import (
    AGENT_KEYS, ERROR, ExportIssue, ExportSheet, make_sheet,
)


def identity(value: Any) -> str:
    if value is None or isinstance(value, (dict, list, bool)):
        raise ValueError("Agent identities must be text or numbers.")
    return f"{type(value).__name__}:{json.dumps(value, ensure_ascii=False, allow_nan=False)}"


def grounding_candidates(repo_root: Path, simulation_run_id: str) -> list[Path]:
    """Inspect only known source locations; do not crawl arbitrary user folders."""
    found: set[Path] = set()
    # Published manifests plus immutable/attempt outputs from current projects.
    projects = repo_root / "presim" / "pre_simulation_projects"
    for pattern in (
        "*/pathway_builder_*/output/agent_grounding_manifest.json",
        "*/profile_builder_*/output/agent_grounding_manifest.json",
        "*/pathway_builder_*/runs/*/outputs/agent_grounding_manifest.json",
        "*/profile_builder_*/runs/*/outputs/agent_grounding_manifest.json",
    ):
        found.update(projects.glob(pattern))
    # Same-run staging layouts used by Simulation and older Pre-Simulation runs.
    if Path(simulation_run_id).name == simulation_run_id:
        for base in (repo_root / "runtime_data", repo_root / "sim/runtime_data", repo_root / "presim/runtime_data", repo_root / "presim/pre_simulation/sim_engine_end_to_end", repo_root / "simulation_artifacts"):
            for stage, prefix in (("profile_builder_output", "agent_grounding_profile_builder_"), ("memory_pathway_output", "agent_grounding_memory_pathway_")):
                found.update(base.glob(f"*/{stage}/canonical/{prefix}*.json"))
            run_root = base / simulation_run_id
            if run_root.is_dir():
                for pattern in ("**/agent_grounding_manifest.json", "**/agent_grounding_profile_builder_*.json", "**/agent_grounding_memory_pathway_*.json"):
                    found.update(run_root.glob(pattern))
    return sorted(found, key=str)


def _fingerprints(agent: Mapping[str, Any], name: str) -> set[str]:
    values = {str(agent[name])} if agent.get(name) else set()
    for decision in agent.get("decisions", []):
        for task in decision.get("tasks", []):
            if task.get(name):
                values.add(str(task[name]))
    return values


def build_grounding_sheets(payload: Mapping[str, Any], *, repo_root: Path, grounding_source: Path | Mapping[str, Any] | None, issues: list[ExportIssue]) -> list[ExportSheet]:
    run_id = payload["run_id"]
    sources: list[Mapping[str, Any]] = []
    candidates: Sequence[Path | Mapping[str, Any]] = [grounding_source] if grounding_source is not None else grounding_candidates(repo_root, run_id)
    for candidate in candidates:
        try:
            raw = dict(candidate) if isinstance(candidate, Mapping) else json.loads(Path(candidate).read_text(encoding="utf-8"))
            source = normalize_agent_grounding_manifest(raw)
            sources.append(source)
        except (OSError, TypeError, ValueError) as exc:
            if grounding_source is not None:
                issues.append(ExportIssue("profiles_pathways.xlsx", "Profiles", str(run_id), "grounding_source", f"Selected grounding manifest could not be read or validated: {exc}"))

    source_agents: dict[str, list[tuple[Mapping[str, Any], str]]] = {}
    for source in sources:
        for agent in source["agents"]:
            source_agents.setdefault(identity(agent["element_id"]), []).append((agent, source["producer_stage"]))
    resolved: list[tuple[Mapping[str, Any], dict[str, Any] | None, list[dict[str, Any]] | None]] = []
    variable_names: set[str] = set()
    # Known task-evidence names can describe missing cells, but their values
    # are deliberately not promoted to a purported complete assigned profile.
    for agent in payload["agents"]:
        for dec in agent.get("decisions", []):
            for task in dec.get("tasks", []):
                variable_names.update(str(fact["domain"]) for fact in task.get("profile_facts", []))
        token = identity(agent["agent_id"])
        expected_profile = _fingerprints(agent, "profile_fingerprint")
        expected_pathways = _fingerprints(agent, "pathway_package_fingerprint")
        profiles: dict[str, dict[str, Any]] = {}
        pathways: dict[str, list[dict[str, Any]]] = {}
        for candidate, stage in source_agents.get(token, []):
            if candidate["agent_type"] != agent["agent_type"]:
                continue
            full_profile = normalize_profile(candidate["profile"])
            profile_hash = canonical_json_sha256(full_profile)
            if expected_profile != {profile_hash}:
                continue
            profiles[profile_hash] = full_profile
            # A profile-builder manifest alone cannot prove that no pathways
            # were subsequently assigned by the pathway builder.
            if stage == "memory_pathway":
                full_pathways = normalize_pathway_package(candidate.get("pathways"))
                pathway_hash = pathway_package_fingerprint(full_pathways)
                if expected_pathways == {pathway_hash}:
                    pathways[pathway_hash] = full_pathways
        full_profile = next(iter(profiles.values()), None)
        full_pathways = next(iter(pathways.values()), None)
        if full_profile is not None:
            variable_names.update(full_profile)
        record = f"{run_id} / {agent['agent_id']}"
        for field, expected, resolved_value in (("profile__*", expected_profile, full_profile), ("pathway_count", expected_pathways, full_pathways)):
            if resolved_value is None:
                reason = "The recorded source fingerprint is unavailable." if not expected else "The source changed across decisions and cannot be represented by one static agent row." if len(expected) > 1 else "No complete grounding source matches this agent's recorded source fingerprint."
                issues.append(ExportIssue("profiles_pathways.xlsx", "Profiles", record, field, reason))
        resolved.append((agent, full_profile, full_pathways))

    missing_inventory = any(profile is None for _, profile, _ in resolved)
    if missing_inventory:
        issues.append(ExportIssue("profiles_pathways.xlsx", "Profiles", str(run_id), "profile_inventory_status", "Full profile inventory is unavailable for one or more agents. Known variable columns are exported with ERROR cells; additional undiscovered variables may exist."))
    variables = sorted(variable_names, key=lambda value: (value.casefold(), value))
    profiles_rows: list[dict[str, Any]] = []
    pathway_rows: list[dict[str, Any]] = []
    max_depth = 0
    for agent, profile, pathways in resolved:
        shared = {"simulation_run_id": run_id, "agent_id": str(agent["agent_id"]), "agent_type": agent["agent_type"]}
        out = {**shared, **{f"profile__{name}": ERROR if profile is None else profile.get(name) for name in variables}}
        if missing_inventory:
            out["profile_inventory_status"] = ERROR if profile is None else "complete"
        count = 0
        if pathways is None:
            pathway_rows.append({**shared, **{key: ERROR for key in ("pathway_number", "mechanism_number", "kind", "depth", "mechanism", "explanation")}})
        else:
            for number, pathway in enumerate(pathways, 1):
                names = [pathway["source_var"], pathway["target_var"]] if pathway["kind"] == "edge" else pathway["variables"]
                max_depth = max(max_depth, len(names))
                entries = [pathway] if pathway["kind"] == "edge" else pathway.get("entries") or [{"mechanism": value} for value in pathway.get("reasonings", [])]
                for mechanism_number, entry in enumerate(entries, 1):
                    mechanism = entry.get("mechanism", entry.get("reasoning"))
                    texts = []
                    for text in (pathway.get("explanation"), pathway.get("reasoning"), entry.get("explanation"), entry.get("reasoning")):
                        if text and text != mechanism and text not in texts:
                            texts.append(text)
                    pathway_rows.append({**shared, "pathway_number": number, "mechanism_number": mechanism_number, "kind": pathway["kind"], "depth": len(names), **{f"variable_{i}": name for i, name in enumerate(names, 1)}, "mechanism": mechanism, "explanation": "\n\n".join(texts) or None})
                    count += 1
        out["pathway_count"] = ERROR if pathways is None else len(pathways)
        out["pathway_mechanism_count"] = ERROR if pathways is None else count
        profiles_rows.append(out)
    pathway_columns = ("simulation_run_id", "agent_id", "agent_type", "pathway_number", "mechanism_number", "kind", "depth", *(f"variable_{n}" for n in range(1, max_depth + 1)), "mechanism", "explanation")
    for row in pathway_rows:
        if row["pathway_number"] == ERROR:
            row.update({f"variable_{n}": ERROR for n in range(1, max_depth + 1)})
    return [
        make_sheet("Profiles", profiles_rows, "One row per simulation agent. This is the full assigned Pre-Simulation profile, not task-selected evidence.", keys=AGENT_KEYS, columns=("simulation_run_id", "agent_id", "agent_type", *(f"profile__{name}" for name in variables), *(("profile_inventory_status",) if missing_inventory else ()), "pathway_count", "pathway_mechanism_count")),
        make_sheet("Pathways", pathway_rows, "One row per mechanism within an assigned pathway record, including pairwise edges. An ERROR placeholder row indicates unavailable source content.", keys=AGENT_KEYS, columns=pathway_columns),
    ]
