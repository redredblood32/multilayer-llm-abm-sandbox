"""Read-only downloads of one completed Profile Builder publication."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from shared_json_io import resolve_json_path

from pre_simulation.shared.project_manager import (
    PreSimulationProjectError,
    PreSimulationProjectStore,
    PublicationRecord,
)
from .stage1_results import STAGE1_ARTIFACT_DESCRIPTIONS, POOL_ARTIFACT_KEYS


ARTIFACT_DESCRIPTIONS = {
    "profiles_csv": "Generated profiles, attributes, and narratives.",
    "ready_for_infusion_csv": "Final population prepared for downstream tools.",
    "parameter_history_csv": "Sampling weights, steering parameters, and fit history.",
    "stage1_target_fit_csv": "Target proportions compared with Stage 1 results.",
    "profile_builder_report": "Word report describing the completed population build.",
    "profiles_profile_builder_memory_pathway_csv": "Profile handoff for Pathway Builder.",
    "agents_profile_builder_network_builder_csv": "Agent handoff for Network Builder.",
    "agent_grounding_manifest": "Agent identities and population provenance.",
    "batch_result": "Completed run metadata and order summaries.",
    "stage1_mmr_comparison_csv": "Stage 1 versus final MMR selection fit.",
}
REQUIRED_ARTIFACTS = frozenset(ARTIFACT_DESCRIPTIONS) - {"stage1_mmr_comparison_csv"}
_SAFE_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


class ProfileResultDownloadError(ValueError):
    """A completed result cannot be downloaded intact."""


class ProfileResultNotReadyError(ProfileResultDownloadError):
    """The selected run does not have a current completed publication."""


@dataclass(frozen=True)
class DownloadArtifact:
    key: str
    path: Path
    checksum: str
    uncompressed_checksum: bool = False
    fallback_path: Path | None = None


@dataclass(frozen=True)
class ProfileResultDownload:
    project_id: str
    project_name: str
    run_id: str
    publication_fingerprint: str
    published_at: str
    artifacts: tuple[DownloadArtifact, ...]
    analysis_fingerprint: str = ""

    @property
    def file_name(self) -> str:
        return f"{self.run_id}_profile_builder_results.zip"


def _read_json_object(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Result metadata must be a JSON object")
    return payload


def _original_report_copy(paths, run_id: str, publication_fingerprint: str) -> Path | None:
    """An exact-hash original may survive an independently edited report.

    Only the completed run's recorded report in its normal storage directory is
    eligible. Reading this copy never repairs, republishes, or rewrites files.
    """
    result_path = paths.runs_dir / run_id / "result.json"
    if not result_path.is_file():
        return None
    try:
        payload = _read_json_object(result_path)
    except (OSError, ValueError, TypeError):
        return None
    expected = Path(__file__).resolve().parent / f"{run_id}_output" / "profile_builder_report.docx"
    saved_paths, publication = payload.get("paths"), payload.get("publication")
    if not isinstance(saved_paths, dict) or not isinstance(publication, dict):
        return None
    recorded = saved_paths.get("profile_builder_report_docx")
    if (payload.get("run_id") == run_id and payload.get("status") == "completed"
        and publication.get("fingerprint") == publication_fingerprint
        and isinstance(recorded, str) and Path(recorded).resolve() == expected.resolve() and expected.is_file()):
        return expected
    return None


def prepare_profile_result_download(
    project_store: PreSimulationProjectStore,
    project_id: str,
    *,
    run_id: str | None = None,
    publication_fingerprint: str | None = None,
) -> ProfileResultDownload | None:
    """Resolve a publication without creating files or reading large artifacts."""
    try:
        project = project_store.load_project(project_id)
        paths = project_store.builder_paths(project_id, "profile_builder")
        if not paths.publication_file.is_file():
            return None
        publication = PublicationRecord.from_dict(_read_json_object(paths.publication_file))
        if publication.project_id != project.project_id or publication.subsystem != "profile_builder":
            raise ProfileResultDownloadError("The result publication belongs to another project.")
        published_run_id = str((publication.source or {}).get("run_id") or "")
        if not _SAFE_RUN_ID.fullmatch(published_run_id):
            raise ProfileResultDownloadError("The result publication has no valid run ID.")
        if run_id is not None and published_run_id != run_id:
            raise ProfileResultNotReadyError("This run has no matching published results.")
        if publication_fingerprint is not None and publication.publication_fingerprint != publication_fingerprint:
            raise ProfileResultNotReadyError("The published results changed. Refresh the page and try again.")
        lock = project.execution_lock or {}
        if lock.get("subsystem") == "profile_builder":
            raise ProfileResultNotReadyError("The Profile Builder run has not finished yet.")
        active_path = paths.builder_dir / "runtime" / "active_run.json"
        if active_path.is_file():
            active_id = str(_read_json_object(active_path).get("run_id") or "")
            if active_id != published_run_id:
                raise ProfileResultNotReadyError("The current run has no published results yet.")
            state_path = paths.runs_dir / active_id / "state.json"
            if state_path.is_file() and _read_json_object(state_path).get("status") != "completed":
                raise ProfileResultNotReadyError("The Profile Builder run has not completed successfully.")
        missing = REQUIRED_ARTIFACTS - publication.artifacts.keys()
        if missing:
            raise ProfileResultDownloadError("The published result package is incomplete.")
        pool_keys = POOL_ARTIFACT_KEYS.intersection(publication.artifacts)
        if (pool_keys and pool_keys != POOL_ARTIFACT_KEYS) or (publication.summary.get("stage1_pool_available") and pool_keys != POOL_ARTIFACT_KEYS):
            raise ProfileResultDownloadError("The Stage 1 candidate result package is incomplete.")
        artifacts = []
        names = {"README.txt"}
        report_copy = _original_report_copy(paths, published_run_id, publication.publication_fingerprint)
        for key in (*ARTIFACT_DESCRIPTIONS, "stage1_profiles_csv", "stage1_profiles_json"):
            reference = publication.artifacts.get(key)
            if reference is None:
                continue
            logical_path = paths.builder_dir / reference["path"]
            path = resolve_json_path(logical_path) if logical_path.name.endswith((".json", ".json.gz")) else logical_path
            fallback = report_copy if key == "profile_builder_report" else None
            if not path.is_file() and fallback is None:
                raise ProfileResultDownloadError(f"A result file is missing: {logical_path.name}.")
            if not path.resolve().is_relative_to(paths.output_dir.resolve()) or path.name in names:
                raise ProfileResultDownloadError("The result package contains an invalid file reference.")
            names.add(path.name)
            artifacts.append(DownloadArtifact(
                key, path, reference["sha256"],
                logical_path.suffix == ".json" and path.name.endswith(".gz"),
                fallback,
            ))
        return ProfileResultDownload(
            project.project_id, project.name, published_run_id,
            publication.publication_fingerprint, publication.published_at, tuple(artifacts),
        )
    except ProfileResultDownloadError:
        raise
    except (OSError, ValueError, TypeError, PreSimulationProjectError) as exc:
        raise ProfileResultDownloadError("The published result files could not be read. Check the saved results and try again.") from exc


def _read_verified_artifact(artifact: DownloadArtifact) -> bytes:
    for path in (artifact.path, artifact.fallback_path):
        if path is None:
            continue
        try:
            content = path.read_bytes()
            checksum_content = gzip.decompress(content) if artifact.uncompressed_checksum else content
            if hashlib.sha256(checksum_content).hexdigest() == artifact.checksum:
                return content
        except (OSError, EOFError, ValueError):
            continue
    raise ProfileResultDownloadError(f"A result file failed verification: {artifact.path.name}.")


def _readme(result: ProfileResultDownload) -> str:
    lines = [
        "Profile Builder results", "", f"Project name: {result.project_name}",
        f"Project ID: {result.project_id}", f"Run ID: {result.run_id}",
        f"Published: {result.published_at}",
        f"Publication fingerprint: {result.publication_fingerprint}", "", "Files:",
    ]
    descriptions = {**ARTIFACT_DESCRIPTIONS, **STAGE1_ARTIFACT_DESCRIPTIONS}
    lines.extend(f"- {item.path.name}: {descriptions[item.key]}" for item in result.artifacts)
    lines.extend([
        "", "Sampling weights:",
        "The weight_* columns in parameter_history.csv contain category sampling weights at each step.",
        "Filter by order_id / agent_type and inspect the last step for the final weights.",
        "", "Stage 1 candidate analysis:",
        "When included, stage1_profiles files contain every accepted candidate before final selection and narrative enrichment.",
        "profiles.csv and downstream handoffs contain only the final selected, enriched population.",
        "final_profile_id links a selected candidate to profile_index in profiles.csv and id in the handoff CSVs.",
        "acceptance_position is one-based within each child run; duplicate attribute paths remain separate candidates.",
        "acceptance_step is the one-based completed step in parameter_history.csv; step_accepted is the original zero-based step.",
        "Join acceptance_step to step and filter by order_id / agent_type to inspect the recorded sampling weights.",
        "The MMR comparison is included only when it was produced by this run.",
        "Files ending in .json.gz are gzip-compressed JSON; their original format is preserved.",
        "", "This package contains published results only, without runtime logs, checkpoints, or credentials.", "",
    ])
    return "\n".join(lines)


def build_profile_result_archive(
    project_store: PreSimulationProjectStore,
    project_id: str,
    run_id: str,
    publication_fingerprint: str,
    analysis_fingerprint: str | None = None,
) -> tuple[str, bytes]:
    """Build a ZIP on request, verifying the exact bytes included in it."""
    result = prepare_profile_result_download(
        project_store, project_id, run_id=run_id,
        publication_fingerprint=publication_fingerprint,
    )
    if result is None:
        raise ProfileResultNotReadyError("This run has no published results yet.")
    if analysis_fingerprint is not None and result.analysis_fingerprint != analysis_fingerprint:
        raise ProfileResultNotReadyError("The Stage 1 analysis changed. Refresh the page and try again.")
    output = io.BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(f"{result.run_id}/README.txt", _readme(result).encode("utf-8"))
        for artifact in result.artifacts:
            content = _read_verified_artifact(artifact)
            if artifact.key == "batch_result":
                try:
                    metadata = json.loads(gzip.decompress(content) if artifact.path.name.endswith(".gz") else content)
                except (OSError, EOFError, ValueError) as exc:
                    raise ProfileResultDownloadError("The result metadata could not be read.") from exc
                if not isinstance(metadata, dict) or metadata.get("batch_run_id") != run_id or metadata.get("status") != "completed":
                    raise ProfileResultDownloadError("The result metadata does not match this completed run.")
            archive.writestr(f"{result.run_id}/{artifact.path.name}", content)
    # Publication can be replaced while bytes are being collected. Never serve
    # an archive whose identity stopped being current during construction.
    current = prepare_profile_result_download(
        project_store, project_id, run_id=run_id,
        publication_fingerprint=publication_fingerprint,
    )
    if current is None:
        raise ProfileResultNotReadyError("This run no longer has published results.")
    if current.analysis_fingerprint != result.analysis_fingerprint:
        raise ProfileResultNotReadyError("The Stage 1 analysis changed during download.")
    return result.file_name, output.getvalue()


def read_stage1_candidate_result(result: ProfileResultDownload) -> dict | None:
    """Read the published candidate pool without opening checkpoints or live data."""
    artifact = next((item for item in result.artifacts if item.key == "stage1_profiles_json"), None)
    if artifact is None:
        return None
    try:
        content = _read_verified_artifact(artifact)
        payload = json.loads(gzip.decompress(content) if artifact.path.name.endswith(".gz") else content)
        candidates = payload["candidates"]
        if (payload.get("schema_version") != "profile_stage1_pool.v1" or payload.get("batch_run_id") != result.run_id
            or not isinstance(candidates, list) or payload.get("accepted_count") != len(candidates)
            or payload.get("selected_count") != sum(bool(row["selected_for_final"]) for row in candidates)
            or len({row["candidate_id"] for row in candidates}) != len(candidates)):
            raise ValueError("Stage 1 result identity or candidate counts do not match")
        return payload
    except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
        raise ProfileResultDownloadError("The saved Stage 1 candidate pool could not be verified.") from exc
