"""Capability checks and unified failure diagnostics for Reflection workbook exports.

Independent of Streamlit and the optional interaction_export package so the base
four-workbook export can always inspect and diagnose loaded components safely.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import importlib
import inspect
import logging
from pathlib import Path
import re
import traceback
from typing import Any
import uuid

LOGGER = logging.getLogger(__name__)

_ABS_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._@+\-]+){2,}|[A-Za-z]:\\(?:[^\\\s]+\\)+[^\\\s]*")
_SECRET_RE = re.compile(
    r"(?i)(?:api[_-]?key|authorization|access[_-]?token|secret|password|bearer)\s*[:=]\s*\S+"
)

# Validated join-integrity message fragments from result_export.py / dataset_reporting.py.
_JOIN_FAILURE_PHRASES = (
    "run ids do not match",
    "agent identities are duplicated",
    "conflicting duplicate docking",
    "ambiguous decision join",
    "duplicate task ordinal",
    "duplicate source task identity",
    "duplicate profile field",
    "reflection observation does not uniquely resolve",
    "disagree on their join identifiers",
    "completed simulation task answer disagree",
    "duplicate reflection observation",
    "does not cover every completed source task",
    "saved cohort result and measurement identities do not match",
    "docking record has an invalid delivery status",
    "inbound memory has invalid decision coordinates",
    "inbound memory lacks an event identity",
    "failed foreign-key verification",
    "different decision context",
)


class SourceJoinError(ValueError):
    """Validated relational or join integrity failure with bounded scope metadata."""

    def __init__(
        self,
        message: str,
        *,
        table: str = "source",
        key_category: str = "record",
        affected_count: int = 1,
    ) -> None:
        super().__init__(message)
        self.table = table
        self.key_category = key_category
        self.affected_count = max(1, int(affected_count))


@dataclass(frozen=True)
class ExportFailure:
    """Safe, structured failure summary shared across preview, progress and export."""

    stage: str
    reason_code: str
    diagnostic_id: str
    headline: str
    recovery: str
    detail: str | None = None
    allow_base_export: bool = True
    allow_sealed_only: bool = False
    published_directory: str | None = None


@dataclass(frozen=True)
class CapabilityReport:
    """Result of checking loaded export, progress, adapter and optional package APIs."""

    base_supported: bool
    interactions_supported: bool
    interaction_package_available: bool
    missing_components: tuple[str, ...]
    failure: ExportFailure | None
    module_snapshot: dict[str, str]


def _new_diagnostic_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"EXP-{stamp}-{uuid.uuid4().hex[:8]}"


def _safe_text(text: str | None, *, max_len: int = 320) -> str:
    if not text:
        return ""
    cleaned = str(text).replace("\r", " ").replace("\n", " ").strip()
    cleaned = _SECRET_RE.sub("[redacted]", cleaned)
    cleaned = _ABS_PATH_RE.sub("<path>", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _loaded_module_snapshot(extra: Mapping[str, Any] | None = None) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    targets = (
        "reflection_engine.Reflection_engine_main.result_export",
        "reflection_engine.Reflection_engine_main.dataset_measurement",
        "reflection_engine.Reflection_engine_main.dataset_reporting",
        "reflection_engine.Reflection_engine_main.interaction_export",
        "reflection_engine.Reflection_engine_UI.export_run_progress",
    )
    import sys

    for mod_name in targets:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            loc = getattr(mod, "__file__", None) or "<dynamic>"
            ver = getattr(mod, "SCHEMA_VERSION", None)
            snapshot[mod_name] = f"{loc}" + (f" (schema={ver})" if ver else "")
    for key, obj in (extra or {}).items():
        if obj is not None:
            mod = inspect.getmodule(obj)
            loc = getattr(mod, "__file__", None) if mod is not None else None
            snapshot[key] = str(loc or getattr(obj, "__qualname__", type(obj).__name__))
    return snapshot


def try_import_interaction_export() -> tuple[Any | None, Exception | None]:
    """Optionally import interaction_export without breaking base four-workbook export."""
    try:
        mod = importlib.import_module("reflection_engine.Reflection_engine_main.interaction_export")
        return mod, None
    except Exception as exc:
        return None, exc


def is_measurement_only_record(record: Any) -> bool:
    """Return True when record will route through dataset_measurement.export_dataset."""
    if record is None:
        return False
    if type(record).__name__ == "IndexedReportRecord":
        return False
    meas = getattr(record, "measurement", None)
    if meas is None and isinstance(record, Mapping):
        meas = record.get("measurement")
    return isinstance(meas, Mapping) and meas.get("schema") == "reflection_measurement_dataset.v1"


def record_mode_label(record: Any, *, has_prepared_report: bool = False) -> str:
    """Return researcher-facing export mode: 'prepared_report' or 'measurement_export'."""
    if has_prepared_report or type(record).__name__ == "IndexedReportRecord":
        return "prepared_report"
    if is_measurement_only_record(record):
        return "measurement_export"
    return "prepared_report"


def check_export_capabilities(
    *,
    record: Any,
    exporter_fn: Callable[..., Any],
    progress_module: Any,
    include_interactions: bool,
    measurement_exporter: Callable[..., Any] | None = None,
    interaction_module: Any | None = None,
    logger: logging.Logger | None = None,
) -> CapabilityReport:
    """Inspect loaded export, progress, adapter and optional package compatibility before running."""
    log = logger or LOGGER
    missing_base: list[str] = []
    for req in ("record", "destination", "progress"):
        if not _accepts_kwarg(exporter_fn, req):
            missing_base.append(f"exporter.{req}")
    for fn_name in ("advance", "build_view", "terminal"):
        if not callable(getattr(progress_module, fn_name, None)):
            missing_base.append(f"progress.{fn_name}")

    measurement_only = is_measurement_only_record(record)
    meas_fn = measurement_exporter
    if measurement_only and meas_fn is None:
        try:
            dm = importlib.import_module("reflection_engine.Reflection_engine_main.dataset_measurement")
            meas_fn = getattr(dm, "export_dataset", None)
        except Exception:
            meas_fn = None
    if measurement_only and not callable(meas_fn):
        missing_base.append("dataset_measurement.export_dataset")

    snapshot = _loaded_module_snapshot({"exporter": exporter_fn, "progress": progress_module})
    if missing_base:
        diag_id = _new_diagnostic_id()
        log.error(
            "Export base capability check failed [%s] missing=%s modules=%s",
            diag_id,
            missing_base,
            snapshot,
        )
        return CapabilityReport(
            base_supported=False,
            interactions_supported=False,
            interaction_package_available=False,
            missing_components=tuple(missing_base),
            failure=ExportFailure(
                stage="capability",
                reason_code="incompatible_components",
                diagnostic_id=diag_id,
                headline="Export components out of date",
                recovery=(
                    "Restart the Reflection Streamlit server process and reopen this run. "
                    f"If it persists, check the installation against diagnostic ID {diag_id}."
                ),
                detail="Missing base components: " + ", ".join(missing_base),
                allow_base_export=False,
                allow_sealed_only=False,
            ),
            module_snapshot=snapshot,
        )

    if not include_interactions:
        return CapabilityReport(
            base_supported=True,
            interactions_supported=False,
            interaction_package_available=False,
            missing_components=(),
            failure=None,
            module_snapshot=snapshot,
        )

    # Interaction tables requested: check optional package + exporter/progress/adapter signatures.
    ix_mod = interaction_module
    ix_err: Exception | None = None
    if ix_mod is None:
        ix_mod, ix_err = try_import_interaction_export()

    if ix_mod is None:
        diag_id = _new_diagnostic_id()
        log.error(
            "Optional interaction_export package unavailable [%s] err=%r modules=%s",
            diag_id,
            ix_err,
            snapshot,
        )
        missing_name = (
            getattr(ix_err, "name", None) or "reflection_engine.Reflection_engine_main.interaction_export"
        )
        return CapabilityReport(
            base_supported=True,
            interactions_supported=False,
            interaction_package_available=False,
            missing_components=(str(missing_name),),
            failure=ExportFailure(
                stage="capability",
                reason_code="optional_package_missing",
                diagnostic_id=diag_id,
                headline="Interaction export package unavailable",
                recovery=(
                    f"Interaction tables require the optional component '{_safe_text(str(missing_name))}', "
                    "which is not installed or failed to load in this environment. "
                    "Uncheck 'Include generator and interaction tables' to save the original four workbooks, "
                    f"or check the installation against diagnostic ID {diag_id}."
                ),
                detail=f"Missing optional component: {_safe_text(str(missing_name))}",
                allow_base_export=True,
                allow_sealed_only=False,
            ),
            module_snapshot=snapshot,
        )

    missing_ix: list[str] = []
    for kw in ("include_interactions", "interaction_companion"):
        if not _accepts_kwarg(exporter_fn, kw):
            missing_ix.append(f"export_reflection_results.{kw}")
    if not _accepts_kwarg(progress_module.advance, "include_interactions"):
        missing_ix.append("export_run_progress.advance.include_interactions")
    if not callable(getattr(progress_module, "stages_for", None)):
        missing_ix.append("export_run_progress.stages_for")
    for attr in (
        "preview_interaction_export",
        "export_interactions_workbook",
        "discover_companion",
        "CoverageStatus",
        "SelectionMode",
        "WORKBOOK_NAME",
    ):
        if getattr(ix_mod, attr, None) is None:
            missing_ix.append(f"interaction_export.{attr}")
    if measurement_only and meas_fn is not None and not _accepts_kwarg(meas_fn, "extra_stage"):
        missing_ix.append("dataset_measurement.export_dataset.extra_stage")
    if type(record).__name__ == "IndexedReportRecord":
        try:
            dr = importlib.import_module("reflection_engine.Reflection_engine_main.dataset_reporting")
            if not callable(getattr(dr, "indexed_export_tables", None)):
                missing_ix.append("dataset_reporting.indexed_export_tables")
        except Exception:
            missing_ix.append("dataset_reporting")

    snapshot = _loaded_module_snapshot(
        {"exporter": exporter_fn, "progress": progress_module, "interaction_export": ix_mod}
    )
    if missing_ix:
        diag_id = _new_diagnostic_id()
        log.error(
            "Interaction capability mismatch [%s] missing=%s modules=%s",
            diag_id,
            missing_ix,
            snapshot,
        )
        return CapabilityReport(
            base_supported=True,
            interactions_supported=False,
            interaction_package_available=True,
            missing_components=tuple(missing_ix),
            failure=ExportFailure(
                stage="capability",
                reason_code="incompatible_components",
                diagnostic_id=diag_id,
                headline="Restart Reflection server",
                recovery=(
                    "The running Reflection server has older export modules loaded in memory. "
                    "Restart the Reflection Streamlit server process (a browser refresh alone is not enough) "
                    "and reopen this run. You can also uncheck 'Include generator and interaction tables' "
                    f"to run the original export now. If this persists after restart, check the installation against diagnostic ID {diag_id}."
                ),
                detail="Incompatible loaded components: " + ", ".join(missing_ix),
                allow_base_export=True,
                allow_sealed_only=False,
            ),
            module_snapshot=snapshot,
        )

    return CapabilityReport(
        base_supported=True,
        interactions_supported=True,
        interaction_package_available=True,
        missing_components=(),
        failure=None,
        module_snapshot=snapshot,
    )


def _is_destination_oserror(exc: OSError, destination: Path | str | None, stage: str) -> bool:
    if isinstance(exc, NotADirectoryError):
        return True
    if exc.errno in {errno.ENOSPC, errno.EROFS, errno.EDQUOT}:
        return True
    if destination is not None:
        try:
            dest_resolved = Path(destination).expanduser().resolve()
        except OSError:
            dest_resolved = Path(str(destination))
        for raw_name in (exc.filename, exc.filename2):
            if not raw_name:
                continue
            try:
                cand = Path(str(raw_name)).expanduser().resolve()
                if cand == dest_resolved or cand.is_relative_to(dest_resolved):
                    return True
            except OSError:
                if str(raw_name).startswith(str(dest_resolved)):
                    return True
    if stage == "publication":
        return True
    return False


def _is_validated_join_error(exc: BaseException) -> bool:
    if isinstance(exc, SourceJoinError):
        return True
    cls_name = type(exc).__name__
    if cls_name == "ReportIntegrityError":
        return True
    if isinstance(exc, ValueError):
        low = str(exc).lower()
        return any(phrase in low for phrase in _JOIN_FAILURE_PHRASES)
    return False


def classify_export_failure(
    exc: BaseException,
    *,
    stage: str,
    destination: Path | str | None = None,
    logger: logging.Logger | None = None,
) -> ExportFailure:
    """Map any preview, progress, export or publication error to one safe diagnostic."""
    log = logger or LOGGER
    diag_id = _new_diagnostic_id()
    snapshot = _loaded_module_snapshot()
    cls_name = type(exc).__name__
    log.error(
        "Reflection export failure [%s] stage=%s type=%s modules=%s\n%s",
        diag_id,
        stage,
        cls_name,
        snapshot,
        "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
    )

    if cls_name == "ExportCancelledError":
        return ExportFailure(
            stage=stage,
            reason_code="cancelled",
            diagnostic_id=diag_id,
            headline="Export cancelled",
            recovery=(
                "The export was cancelled before publication. Prior exports and saved sources remain intact. "
                f"(Diagnostic ID: {diag_id})"
            ),
            allow_base_export=True,
        )

    if cls_name == "SourceStabilityError":
        return ExportFailure(
            stage=stage,
            reason_code="source_changed",
            diagnostic_id=diag_id,
            headline="Input file changed",
            recovery=(
                "A selected source or companion file changed after preview or during export. "
                "Refresh the preview to inspect the updated file and try saving again; no partial folder was published. "
                f"(Diagnostic ID: {diag_id})"
            ),
            allow_base_export=True,
            allow_sealed_only=True,
        )

    if cls_name == "CompanionValidationError":
        safe_reason = _safe_text(str(exc)) or "The selected companion trace or manifest failed validation."
        return ExportFailure(
            stage=stage,
            reason_code="companion_rejected",
            diagnostic_id=diag_id,
            headline="Companion trace refused",
            recovery=(
                f"{safe_reason} Reselect a matching file, switch to Sealed import only, "
                f"or uncheck Include generator and interaction tables for the original export. (Diagnostic ID: {diag_id})"
            ),
            detail=safe_reason,
            allow_base_export=True,
            allow_sealed_only=True,
        )

    if isinstance(exc, TypeError) and "unexpected keyword argument" in str(exc):
        return ExportFailure(
            stage=stage,
            reason_code="incompatible_components",
            diagnostic_id=diag_id,
            headline="Restart Reflection server",
            recovery=(
                "Loaded export components do not match the current page interface. "
                "Restart the Reflection Streamlit server process and reopen this run. "
                f"If this persists, check the installation against diagnostic ID {diag_id}."
            ),
            allow_base_export=True,
        )

    if _is_validated_join_error(exc):
        if isinstance(exc, SourceJoinError):
            scope = f"Affected table: {exc.table} (key category: {exc.key_category}; affected count: {exc.affected_count}). "
        else:
            scope = ""
        safe_reason = _safe_text(str(exc), max_len=240)
        return ExportFailure(
            stage=stage,
            reason_code="source_join_failure",
            diagnostic_id=diag_id,
            headline="Source join mismatch",
            recovery=(
                f"{scope}The saved source data failed consistency checks ({safe_reason}). "
                f"Inspect the saved reflection and its source import rather than changing the save folder. (Diagnostic ID: {diag_id})"
            ),
            detail=safe_reason,
            allow_base_export=False,
        )

    if isinstance(exc, OSError):
        if _is_destination_oserror(exc, destination, stage):
            return ExportFailure(
                stage=stage,
                reason_code="destination_error",
                diagnostic_id=diag_id,
                headline="Save folder unavailable",
                recovery=(
                    "Check that the save folder exists and is writable with free disk space, then try again. "
                    f"Prior exports remain intact. (Diagnostic ID: {diag_id})"
                ),
                allow_base_export=True,
            )
        return ExportFailure(
            stage=stage,
            reason_code="source_read_error",
            diagnostic_id=diag_id,
            headline="Source file unreadable",
            recovery=(
                "A required saved source or companion file could not be read (missing file or permission error). "
                "Verify file permissions and availability; changing the save folder will not resolve this error. "
                f"(Diagnostic ID: {diag_id})"
            ),
            allow_base_export=True,
            allow_sealed_only=(stage in {"preview", "export"}),
        )

    return ExportFailure(
        stage=stage,
        reason_code="unexpected_error",
        diagnostic_id=diag_id,
        headline="Unexpected export error",
        recovery=(
            "An unexpected internal error stopped the export before publication; prior exports and source files were not modified. "
            f"Retry or report diagnostic ID {diag_id} with the local server log."
        ),
        allow_base_export=True,
        allow_sealed_only=(stage == "preview"),
    )


def record_display_failure(
    exc: BaseException,
    *,
    published_directory: Path | str,
    logger: logging.Logger | None = None,
) -> ExportFailure:
    """Record a UI display error that occurred AFTER atomic publication already succeeded."""
    log = logger or LOGGER
    diag_id = _new_diagnostic_id()
    log.error(
        "Post-publication display failure [%s] published=%s\n%s",
        diag_id,
        published_directory,
        "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
    )
    folder_name = Path(str(published_directory)).name or str(published_directory)
    return ExportFailure(
        stage="display",
        reason_code="display_after_publish",
        diagnostic_id=diag_id,
        headline="Workbooks saved (display error)",
        recovery=(
            f"Export succeeded and published folder '{_safe_text(folder_name)}', "
            "but the status panel could not be updated. Do not run a duplicate export; "
            f"open the saved folder directly. (Diagnostic ID: {diag_id})"
        ),
        allow_base_export=True,
        published_directory=str(published_directory),
    )
