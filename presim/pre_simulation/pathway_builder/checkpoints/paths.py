"""Central filesystem paths for one durable memory-pathway run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


@dataclass(frozen=True, slots=True)
class RunPaths:
    """Expose the fixed directories and products owned by one project run."""

    RUN_INPUT_RELATIVE: ClassVar[str] = "input/run_input.json"
    PATHWAYS_CSV_RELATIVE: ClassVar[str] = "outputs/pathways.csv"
    BUNDLE_JSON_RELATIVE: ClassVar[str] = "outputs/bundle.json"
    CHAT_PROFILE_MANIFEST_RELATIVE: ClassVar[str] = (
        "outputs/chat_profiles/manifest.json"
    )
    SIMULATION_READY_CSV_RELATIVE: ClassVar[str] = (
        "outputs/simulation_engine/ready_for_simulation_engine.csv"
    )
    LEGACY_SIMULATION_READY_CSV_RELATIVE: ClassVar[str] = (
        "outputs/ready_for_simulation_engine.csv"
    )

    run_dir: Path

    def __init__(self, run_dir: str | Path):
        object.__setattr__(self, "run_dir", Path(run_dir))

    @property
    def run_metadata(self) -> Path:
        return self.run_dir / "run.json"

    @property
    def events(self) -> Path:
        return self.run_dir / "events.jsonl"

    @property
    def input_dir(self) -> Path:
        return self.run_dir / "input"

    @property
    def run_input(self) -> Path:
        return self.run_dir / self.RUN_INPUT_RELATIVE

    @property
    def checkpoints_dir(self) -> Path:
        return self.run_dir / "checkpoints"

    @property
    def latest_checkpoint(self) -> Path:
        return self.checkpoints_dir / "latest.json"

    def checkpoint(self, sequence: int) -> Path:
        return self.checkpoints_dir / f"checkpoint_{int(sequence):08d}.json"

    @property
    def state_dir(self) -> Path:
        return self.run_dir / "state"

    def state_checkpoint(self, sequence: int) -> Path:
        return self.state_dir / f"checkpoint_{int(sequence):08d}.json"

    @property
    def generation_dir(self) -> Path:
        return self.run_dir / "generation"

    @property
    def reduction_dir(self) -> Path:
        return self.run_dir / "reduction"

    @property
    def audit_dir(self) -> Path:
        return self.run_dir / "audit"

    @property
    def outputs_dir(self) -> Path:
        return self.run_dir / "outputs"

    @property
    def pathways_csv(self) -> Path:
        return self.run_dir / self.PATHWAYS_CSV_RELATIVE

    @property
    def bundle_json(self) -> Path:
        return self.run_dir / self.BUNDLE_JSON_RELATIVE

    @property
    def chat_profiles_dir(self) -> Path:
        return self.outputs_dir / "chat_profiles"

    @property
    def chat_profile_manifest(self) -> Path:
        return self.run_dir / self.CHAT_PROFILE_MANIFEST_RELATIVE

    def chat_profile(self, index: int) -> Path:
        return self.run_dir / self.chat_profile_relative(index)

    @staticmethod
    def chat_profile_relative(index: int) -> str:
        return f"outputs/chat_profiles/profile_{int(index):05d}.json"

    @property
    def simulation_engine_dir(self) -> Path:
        return self.outputs_dir / "simulation_engine"

    @property
    def simulation_ready_csv(self) -> Path:
        return self.run_dir / self.SIMULATION_READY_CSV_RELATIVE

    @property
    def legacy_simulation_ready_csv(self) -> Path:
        """Return the pre-centralization location used by existing runs."""
        return self.run_dir / self.LEGACY_SIMULATION_READY_CSV_RELATIVE

    def simulation_ready_csv_for_read(self) -> Path:
        """Prefer the centralized file, falling back to an existing old run."""
        if self.simulation_ready_csv.is_file():
            return self.simulation_ready_csv
        if self.legacy_simulation_ready_csv.is_file():
            return self.legacy_simulation_ready_csv
        return self.simulation_ready_csv

    @property
    def simulation_design_json(self) -> Path:
        return self.simulation_engine_dir / "simulation_design.json"

    @property
    def step_0_plan_json(self) -> Path:
        return self.simulation_engine_dir / "step_0_plan.json"

    @property
    def run_report_json(self) -> Path:
        return self.simulation_engine_dir / "run_report.json"

    @property
    def reflection_stories_json(self) -> Path:
        return self.simulation_engine_dir / "reflection_stories.json"

    def relative(self, path: str | Path) -> str:
        """Return a run-relative POSIX path and reject paths outside the run."""
        candidate = Path(path)
        try:
            relative = candidate.relative_to(self.run_dir)
        except ValueError as exc:
            raise ValueError(f"Path is outside the project run: {candidate}") from exc
        if not relative.parts or any(
            part in {"", ".", ".."} for part in relative.parts
        ):
            raise ValueError(f"Unsafe project-run path: {candidate}")
        return relative.as_posix()


__all__ = ["RunPaths"]
