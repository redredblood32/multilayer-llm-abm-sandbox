"""Storage-root preflight for the durable continuation store.

The live store must sit on local, non-synchronized disk. This module resolves
the canonical root, rejects recognised cloud or
network-provider roots, and verifies the selected root is writable, lockable
and has free space. Filename heuristics cannot detect every synchronization
product: an explicit override root is honored after the same policy checks,
and the target host must be tested during rehearsal (documented limitation,
not a claim of universal detection).
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout as FileLockTimeout

DEFAULT_RUNTIME_SUBPATH = Path("Library") / "Application Support" / "LLM-ABM" / "runtime"
MIN_FREE_SPACE_BYTES = 256 * 1024 * 1024  # configured free-space reserve

_ONE_DRIVE_MARKERS = ("onedrive", "cloudstorage")
_CLOUD_PROVIDER_MARKERS = (
    "dropbox",
    "google drive",
    "googledrive",
    "icloud",
    "box sync",
    "nextcloud",
    "synology",
)
_NETWORK_ROOTS_UNIX = ("/net", "/Volumes", "/mnt", "/media", "/srv")


class StoragePolicyError(RuntimeError):
    """The configured location violates the storage policy; fail closed."""


def home_runtime_root() -> Path:
    if os.name == "nt":
        return Path(os.environ["LOCALAPPDATA"]) / "LLM-ABM" / "runtime"
    return Path.home() / DEFAULT_RUNTIME_SUBPATH


def _contains_marker(path: Path, markers: tuple[str, ...]) -> bool:
    lowered = path.as_posix().lower()
    return any(marker in lowered for marker in markers)


def validate_storage_root(
    root: str | Path,
    *,
    required_free_bytes: int = MIN_FREE_SPACE_BYTES,
) -> dict[str, Any]:
    """Policy-check one candidate root without creating it."""
    resolved = Path(root).expanduser()
    try:
        resolved = resolved.resolve(strict=False)
    except OSError as exc:
        raise StoragePolicyError(f"Storage root cannot be resolved: {exc}") from exc
    if not resolved.is_absolute():
        raise StoragePolicyError("Storage root must be an absolute path")
    if _contains_marker(resolved, _ONE_DRIVE_MARKERS):
        raise StoragePolicyError(
            f"Continuation store may not live inside a synchronized OneDrive tree: {resolved}"
        )
    if _contains_marker(resolved, _CLOUD_PROVIDER_MARKERS):
        raise StoragePolicyError(
            f"Continuation store may not live inside a cloud-synced tree: {resolved}"
        )
    if os.name == "nt":
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(resolved.anchor) != 3:  # DRIVE_FIXED
            raise StoragePolicyError("Choose a fixed local drive for continuation storage.")
    if any(resolved.as_posix() == base or resolved.as_posix().startswith(base + "/") for base in _NETWORK_ROOTS_UNIX):
        raise StoragePolicyError(
            f"Continuation store may not live on a mounted/network root: {resolved}"
        )
    workspace_root = _workspace_root()
    if workspace_root is not None:
        try:
            resolved.relative_to(workspace_root)
            raise StoragePolicyError(
                "Continuation store may not live inside the code workspace: "
                f"{resolved}"
            )
        except ValueError:
            pass
    return {
        "root": str(resolved),
        "required_free_bytes": int(required_free_bytes),
    }


def _workspace_root() -> Path | None:
    # The repository root is three levels above this file:
    # <workspace>/sim/simulation_engine/continuation/preflight.py
    return Path(__file__).resolve().parents[3]


def prepare_storage_root(
    root: str | Path | None = None,
    *,
    required_free_bytes: int = MIN_FREE_SPACE_BYTES,
) -> Path:
    """Resolve, validate and prepare the canonical local storage root.

    The default is the local LLM-ABM runtime folder for this account.
    An explicit root must pass the same policy. Creates the directory and
    verifies writability, exclusive locking and free space.
    """
    candidate = Path(root).expanduser() if root is not None else home_runtime_root()
    validate_storage_root(candidate, required_free_bytes=required_free_bytes)
    resolved = candidate.resolve(strict=False)
    try:
        resolved.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StoragePolicyError(f"Storage root is not creatable: {exc}") from exc
    if not resolved.is_dir():
        raise StoragePolicyError(f"Storage root is not a directory: {resolved}")
    # Writability probe with an fsync'd temp file, then an exclusive-lock probe.
    probe = resolved / ".continuation_preflight_probe"
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=resolved, prefix=".probe_", suffix=".tmp", delete=False
        ) as handle:
            handle.write(b"probe")
            handle.flush()
            os.fsync(handle.fileno())
            probe_path = Path(handle.name)
        probe_path.unlink(missing_ok=True)
    except OSError as exc:
        raise StoragePolicyError(f"Storage root is not writable: {exc}") from exc
    lock_path = resolved / ".continuation_preflight.lock"
    try:
        with FileLock(str(lock_path), timeout=5):
            pass
    except FileLockTimeout as exc:
        raise StoragePolicyError("Storage root lock probe timed out") from exc
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        free = free_space_bytes(resolved)
    except OSError as exc:
        raise StoragePolicyError(f"Storage root free space unavailable: {exc}") from exc
    if free < required_free_bytes:
        raise StoragePolicyError(
            f"Storage root has {free} free bytes; configured reserve requires "
            f"{required_free_bytes}"
        )
    return resolved


def free_space_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def store_path_for_root(root: str | Path, lineage_id: str) -> Path:
    from .store import valid_store_path_candidate

    if not valid_store_path_candidate(lineage_id):
        raise StoragePolicyError(f"Unsafe lineage id for store path: {lineage_id!r}")
    return Path(root) / "runs" / lineage_id / "continuation.db"


__all__ = [
    "DEFAULT_RUNTIME_SUBPATH",
    "MIN_FREE_SPACE_BYTES",
    "StoragePolicyError",
    "free_space_bytes",
    "home_runtime_root",
    "prepare_storage_root",
    "store_path_for_root",
    "validate_storage_root",
]
