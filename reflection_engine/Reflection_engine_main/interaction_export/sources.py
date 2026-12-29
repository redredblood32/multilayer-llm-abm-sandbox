"""Immutable read-only source readers, run binding and companion validation."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from reflection_engine.Reflection_engine_main.comparability_ingestion import (
    extract_reflection_payload,
)
from reflection_engine.Reflection_engine_main.dataset_measurement import (
    SCHEMA as MEASUREMENT_DATASET_SCHEMA,
    open_measurement,
)
from reflection_engine.Reflection_engine_main.dataset_reporting import (
    IndexedReportRecord,
    _context_presence,
)
from reflection_engine.Reflection_engine_main.imported_dataset import (
    SCHEMA as IMPORT_SCHEMA,
    ImportedDatasetRef,
    open_dataset,
)

from .contracts import (
    CORE_SHEETS,
    DEFAULT_CSV_FIELD_LIMIT,
    SCHEMA_VERSION,
    CompanionDiagnostics,
    CompanionSpec,
    CompanionValidationError,
    CoverageStatus,
    DiscoveryOutcome,
    DiscoveryResult,
    ExportCancelledError,
    ExportPreview,
    InteractionExportError,
    PreviewTable,
    SelectionMode,
    SourceBundle,
    SourceStabilityError,
    canonical_sha256,
    encode_typed_id,
    sanitize_detail,
)
from .discovery import (
    cached_file_sha256,
    discover_companion,
    file_stat_token,
    validate_completion_manifest,
    validate_manual_regular_file,
    validate_safe_member_path,
)

_HASH_CHUNK = 1024 * 1024
_SMALL_JSON_LIMIT = 16 * 1024 * 1024
_TAIL_SCAN_BYTES = 8 * 1024 * 1024
_REQUIRED_TRACE_COLUMNS = frozenset(
    {"run_id", "decision_point", "tick", "generator_id", "activation_id", "phase"}
)
_REFUSED_CSV_SUFFIXES = (".withheld.csv", ".corrupt.csv")


def _check_cancel(cancel_check: Callable[[], None] | None) -> None:
    if cancel_check is not None:
        cancel_check()


def _file_stat_token(path: Path) -> tuple[int, int, int, int]:
    return file_stat_token(path)


def _stream_file_sha256(path: Path, *, cancel_check: Callable[[], None] | None = None) -> tuple[str, int]:
    return cached_file_sha256(path, cancel_check=cancel_check)


def _coerce_companion_spec(companion: Path | str | Mapping[str, Any] | CompanionSpec | None) -> CompanionSpec | None:
    if companion is None:
        return None
    if isinstance(companion, CompanionSpec):
        return companion
    if isinstance(companion, (Path, str)):
        text = str(companion).strip()
        if not text:
            return None
        if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
            text = text[1:-1].strip()
        if not text:
            return None
        path = Path(text)
        if path.suffix.lower() == ".json":
            return CompanionSpec(manifest_path=str(path))
        return CompanionSpec(csv_path=str(path))
    if isinstance(companion, Mapping):
        return CompanionSpec(
            csv_path=str(companion["csv_path"]) if companion.get("csv_path") else None,
            manifest_path=str(companion["manifest_path"]) if companion.get("manifest_path") else None,
            run_summary_path=str(companion["run_summary_path"]) if companion.get("run_summary_path") else None,
            run_summary=companion.get("run_summary"),
            expected_sha256=companion.get("expected_sha256"),
            expected_size=companion.get("expected_size"),
            expected_stat=tuple(companion["expected_stat"]) if companion.get("expected_stat") else None,
            manifest_stat=tuple(companion["manifest_stat"]) if companion.get("manifest_stat") else None,
            lineage=companion.get("lineage"),
            selection_mode=companion.get("selection_mode"),
            match_basis=companion.get("match_basis"),
        )
    raise CompanionValidationError("Unsupported companion trace specification.")


def _parse_diagnostics_mapping(
    raw: Mapping[str, Any], *, expected_run_id: str, source_label: str
) -> CompanionDiagnostics | None:
    # Support either full run_summary dict, full run_report snippet, or direct generator_behaviour dict.
    if "run_id" in raw and raw.get("run_id") not in (None, expected_run_id):
        raise CompanionValidationError(
            "Companion diagnostics run_id does not match the simulation run ID."
        )
    gb = raw.get("generator_behaviour")
    if gb is None and isinstance(raw.get("run_summary"), Mapping):
        gb = raw["run_summary"].get("generator_behaviour")
    if gb is None and {"status", "coverage"}.issubset(raw.keys()):
        gb = raw
    if not isinstance(gb, Mapping):
        return None
    status = str(gb.get("status") or "").strip().lower()
    if not status:
        return None
    coverage = str(gb.get("coverage") or "full").strip().lower()
    rows = gb.get("rows")
    if rows is not None and (isinstance(rows, bool) or not isinstance(rows, int) or rows < 0):
        raise CompanionValidationError("Companion diagnostics contain an invalid row count.")
    byte_count = gb.get("bytes")
    if byte_count is not None and (
        isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 0
    ):
        raise CompanionValidationError("Companion diagnostics contain an invalid byte count.")
    dropped = gb.get("dropped_activations", 0)
    if isinstance(dropped, bool) or not isinstance(dropped, int) or dropped < 0:
        raise CompanionValidationError("Companion diagnostics contain an invalid dropped count.")
    raw_problems = gb.get("problems") or []
    problems = tuple(
        sanitize_detail(str(item), max_len=200) or ""
        for item in (raw_problems if isinstance(raw_problems, list) else [raw_problems])[:20]
    )
    schema = str(gb.get("schema")) if gb.get("schema") is not None else None
    if schema is not None and schema != "generator_behaviour.v1":
        raise CompanionValidationError(f"Unsupported generator_behaviour diagnostics schema {schema!r}.")
    return CompanionDiagnostics(
        schema=schema,
        status=status,
        coverage=coverage,
        rows=rows,
        bytes=byte_count,
        dropped_activations=dropped,
        problems=problems,
        source=source_label,
    )


def _read_bounded_run_summary_file(
    path: Path, *, expected_run_id: str, required: bool
) -> CompanionDiagnostics | None:
    """Read run_summary.generator_behaviour without loading multi-GB run reports."""
    if not path.exists():
        if required:
            raise CompanionValidationError("Selected run_summary file does not exist.")
        return None
    if path.is_symlink() or not path.is_file():
        if required:
            raise CompanionValidationError("Selected run_summary path must be a regular file.")
        return None
    size = path.stat().st_size
    if size <= _SMALL_JSON_LIMIT:
        try:
            import ijson
        except ImportError:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, Mapping):
                raise CompanionValidationError("Run summary JSON must be an object.")
            return _parse_diagnostics_mapping(raw, expected_run_id=expected_run_id, source_label=path.name)
        top_run_id: str | None = None
        gb_obj: dict[str, Any] | None = None
        try:
            with path.open("rb") as stream:
                for prefix, event, value in ijson.parse(stream, use_float=True):
                    if prefix == "run_id" and event == "string":
                        top_run_id = value
                    elif prefix in ("run_summary.generator_behaviour", "generator_behaviour") and event == "start_map":
                        # Small file: safe to extract this sub-object cleanly via ijson.items.
                        break
            if top_run_id is not None and top_run_id != expected_run_id:
                raise CompanionValidationError(
                    "Companion run report run_id does not match the simulation run ID."
                )
            with path.open("rb") as stream:
                for item in ijson.items(stream, "run_summary.generator_behaviour"):
                    if isinstance(item, Mapping):
                        gb_obj = dict(item)
                    break
            if gb_obj is None:
                with path.open("rb") as stream:
                    for item in ijson.items(stream, "generator_behaviour"):
                        if isinstance(item, Mapping):
                            gb_obj = dict(item)
                        break
        except CompanionValidationError:
            raise
        except Exception as exc:
            if required:
                raise CompanionValidationError(f"Could not parse companion run summary: {sanitize_detail(str(exc))}") from exc
            return None
        if gb_obj is None:
            return None
        return _parse_diagnostics_mapping(
            {"run_id": top_run_id, "generator_behaviour": gb_obj},
            expected_run_id=expected_run_id,
            source_label=path.name,
        )

    # Large run_report.json: never load the whole file. Inspect a bounded tail window
    # and require sibling run_state.json (if present) to agree on run_id.
    state_path = path.parent / "run_state.json"
    if state_path.is_file() and not state_path.is_symlink() and state_path.stat().st_size <= 65536:
        try:
            state_doc = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(state_doc, Mapping) and state_doc.get("run_id") not in (None, expected_run_id):
                raise CompanionValidationError(
                    "Sibling run_state.json belongs to a different simulation run."
                )
        except CompanionValidationError:
            raise
        except Exception:
            pass
    try:
        with path.open("rb") as handle:
            handle.seek(max(0, size - _TAIL_SCAN_BYTES))
            tail = handle.read().decode("utf-8", errors="replace")
        marker = '"generator_behaviour":'
        pos = tail.rfind(marker)
        if pos == -1:
            return None
        brace = tail.find("{", pos + len(marker))
        if brace == -1:
            return None
        gb_obj, _ = json.JSONDecoder().raw_decode(tail, brace)
        if not isinstance(gb_obj, Mapping):
            return None
        return _parse_diagnostics_mapping(
            {"generator_behaviour": gb_obj},
            expected_run_id=expected_run_id,
            source_label=path.name,
        )
    except CompanionValidationError:
        raise
    except Exception:
        if required:
            raise CompanionValidationError("Could not read generator_behaviour diagnostics from run report.")
        return None


def _resolve_manifest(
    manifest_path: Path,
    *,
    expected_run_id: str,
    verify_csv_hash: bool = True,
    cancel_check: Callable[[], None] | None,
) -> tuple[Path | None, str | None, str | None, int | None, CompanionDiagnostics | None]:
    """Resolve and strictly verify a simulation_completion.v1 or generic companion manifest."""
    resolved_manifest = validate_manual_regular_file(manifest_path, label="companion manifest")
    if resolved_manifest.stat().st_size > _SMALL_JSON_LIMIT:
        raise CompanionValidationError("Selected companion manifest exceeds the bounded size limit.")
    try:
        doc = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CompanionValidationError("Selected companion manifest is not valid JSON.") from exc
    if not isinstance(doc, Mapping):
        raise CompanionValidationError("Selected companion manifest must be a JSON object.")
    manifest_run_id = doc.get("run_id")
    if manifest_run_id != expected_run_id:
        raise CompanionValidationError(
            "Companion manifest run_id does not match the simulation run ID."
        )
    diagnostics = _parse_diagnostics_mapping(
        doc, expected_run_id=expected_run_id, source_label=resolved_manifest.name
    )
    schema = doc.get("schema_version")
    if schema == "simulation_completion.v1":
        validated = validate_completion_manifest(
            resolved_manifest,
            expected_run_id=expected_run_id,
            verify_csv_hash=verify_csv_hash,
            cancel_check=cancel_check,
        )
        return (
            validated["csv_path"],
            validated["csv_sha256"],
            validated["attempt_id"],
            validated["csv_size"],
            diagnostics,
        )

    # Generic companion manifest format: must stay strictly inside its permitted artifact root!
    raw_csv = doc.get("csv_path") or doc.get("generator_behaviour_csv")
    if not raw_csv:
        return None, None, doc.get("lineage"), None, diagnostics
    if not isinstance(raw_csv, str):
        raise CompanionValidationError("Companion manifest csv_path must be a relative path string.")
    csv_candidate = validate_safe_member_path(resolved_manifest.parent, raw_csv)
    actual_size = csv_candidate.stat().st_size
    expected_size = doc.get("size")
    if expected_size is not None and actual_size != expected_size:
        raise CompanionValidationError("Companion CSV size does not match manifest.")
    expected_sha = doc.get("sha256")
    actual_sha: str | None = None
    if verify_csv_hash or expected_sha is not None:
        actual_sha, actual_size = _stream_file_sha256(csv_candidate, cancel_check=cancel_check)
        if expected_sha is not None and actual_sha != str(expected_sha):
            raise CompanionValidationError("Companion CSV hash does not match manifest.")
    lineage = str(doc.get("lineage") or doc.get("attempt_id") or "").strip() or None
    return csv_candidate, actual_sha, lineage, actual_size, diagnostics


def _quick_validate_csv_header_and_first_row(
    csv_path: Path, *, expected_run_id: str, field_limit: int = DEFAULT_CSV_FIELD_LIMIT
) -> None:
    """Validate CSV structure, required columns and first data row's run_id safely."""
    previous_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(max(previous_limit, field_limit))
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames
            if not fieldnames:
                raise CompanionValidationError("Companion generator_behaviour.csv is empty or missing a header.")
            missing = _REQUIRED_TRACE_COLUMNS - set(fieldnames)
            if missing:
                raise CompanionValidationError(
                    f"Companion CSV is missing required T016 columns: {', '.join(sorted(missing))}."
                )
            first_row = next(reader, None)
            if first_row is not None:
                if None in first_row:
                    raise CompanionValidationError("Companion CSV contains malformed extra columns.")
                if first_row.get("run_id") != expected_run_id:
                    raise CompanionValidationError(
                        "Companion generator_behaviour.csv belongs to a different simulation run."
                    )
    except CompanionValidationError:
        raise
    except (csv.Error, UnicodeError, OSError) as exc:
        raise CompanionValidationError(
            f"Companion generator_behaviour.csv could not be parsed: {sanitize_detail(str(exc))}"
        ) from exc
    finally:
        csv.field_size_limit(previous_limit)


def _resolve_companion(
    spec: CompanionSpec | None,
    *,
    expected_run_id: str,
    is_scoped: bool,
    watched_files: dict[Path, tuple[int, int, int, int]],
    cancel_check: Callable[[], None] | None,
    compute_hash: bool = True,
) -> tuple[
    CoverageStatus,
    Path | None,
    str | None,
    int | None,
    str | None,
    CompanionDiagnostics | None,
    str | None,
]:
    if spec is None:
        return CoverageStatus.UNAVAILABLE, None, None, None, None, None, "No companion generator trace selected."
    if is_scoped:
        raise CompanionValidationError(
            "Companion generator trace is disabled for scoped exports until the full run source is available."
        )

    csv_path: Path | None = None
    csv_hash: str | None = None
    csv_size: int | None = None
    lineage: str | None = spec.lineage
    diagnostics: CompanionDiagnostics | None = None

    if spec.manifest_path:
        manifest_file = validate_manual_regular_file(Path(spec.manifest_path), label="companion manifest")
        current_m_stat = _file_stat_token(manifest_file)
        if spec.manifest_stat is not None and current_m_stat != tuple(spec.manifest_stat):
            raise SourceStabilityError("Selected companion manifest changed after preview.")
        watched_files[manifest_file] = current_m_stat
        csv_path, csv_hash, manifest_lineage, csv_size, diagnostics = _resolve_manifest(
            manifest_file,
            expected_run_id=expected_run_id,
            verify_csv_hash=compute_hash,
            cancel_check=cancel_check,
        )
        if manifest_lineage and not lineage:
            lineage = manifest_lineage

    if spec.csv_path:
        resolved_csv = validate_manual_regular_file(Path(spec.csv_path), label="generator_behaviour.csv")
        if csv_path is not None and resolved_csv != csv_path:
            raise CompanionValidationError("Selected CSV path conflicts with the selected manifest.")
        csv_path = resolved_csv

    if spec.run_summary is not None:
        parsed = _parse_diagnostics_mapping(
            spec.run_summary, expected_run_id=expected_run_id, source_label="run_summary"
        )
        if parsed is not None:
            diagnostics = parsed
    elif spec.run_summary_path:
        summary_file = Path(spec.run_summary_path).expanduser().resolve()
        diagnostics = _read_bounded_run_summary_file(
            summary_file, expected_run_id=expected_run_id, required=True
        )
        if summary_file.is_file():
            watched_files[summary_file] = _file_stat_token(summary_file)
    elif csv_path is not None and diagnostics is None:
        # Check same directory only (never crawl neighbouring run folders).
        for candidate_name in ("run_summary.json", "run_report.json"):
            candidate = csv_path.parent / candidate_name
            if candidate.is_file() and not candidate.is_symlink():
                diagnostics = _read_bounded_run_summary_file(
                    candidate, expected_run_id=expected_run_id, required=False
                )
                if diagnostics is not None:
                    watched_files[candidate] = _file_stat_token(candidate)
                    break

    if csv_path is not None:
        lower_name = csv_path.name.lower()
        for bad_suffix in _REFUSED_CSV_SUFFIXES:
            if lower_name.endswith(bad_suffix):
                raise CompanionValidationError(
                    f"Companion trace file {csv_path.name!r} is marked {bad_suffix.strip('.csv.')} and refused."
                )
        current_csv_stat = _file_stat_token(csv_path)
        if spec.expected_stat is not None and current_csv_stat != tuple(spec.expected_stat):
            raise SourceStabilityError("Selected generator_behaviour.csv changed after preview.")
        watched_files[csv_path] = current_csv_stat
        if csv_size is None:
            csv_size = current_csv_stat[2]
        if spec.expected_size is not None and csv_size != spec.expected_size:
            raise SourceStabilityError("Selected generator_behaviour.csv size changed after preview.")
        if csv_hash is None and (compute_hash or spec.expected_sha256 is not None):
            csv_hash, csv_size = _stream_file_sha256(csv_path, cancel_check=cancel_check)
        if spec.expected_sha256 is not None and csv_hash != spec.expected_sha256:
            raise CompanionValidationError("Companion CSV SHA-256 does not match the expected hash.")
        _quick_validate_csv_header_and_first_row(csv_path, expected_run_id=expected_run_id)
        if not lineage:
            lineage = f"csv_sha256:{csv_hash[:16]}" if csv_hash else f"csv_size:{csv_size}"

    # Evaluate run_summary.generator_behaviour diagnostics.
    if diagnostics is not None:
        if diagnostics.status in {"withheld", "corrupt"}:
            raise CompanionValidationError(
                f"Companion trace status is {diagnostics.status!r} in run_summary.generator_behaviour and cannot be trusted."
            )
        if diagnostics.status == "disabled":
            return (
                CoverageStatus.DISABLED,
                None,
                None,
                None,
                lineage,
                diagnostics,
                "Generator behaviour trace was disabled for this simulation run.",
            )
        if csv_path is None:
            return (
                CoverageStatus.UNAVAILABLE,
                None,
                None,
                None,
                lineage,
                diagnostics,
                "Diagnostics present but no companion generator_behaviour.csv file is available.",
            )
        if diagnostics.bytes is not None and diagnostics.bytes != csv_size:
            raise CompanionValidationError(
                f"Companion CSV size ({csv_size} bytes) conflicts with run_summary.generator_behaviour ({diagnostics.bytes} bytes)."
            )
        if (
            diagnostics.status == "complete"
            and diagnostics.coverage == "full"
            and diagnostics.dropped_activations == 0
        ):
            return (
                CoverageStatus.COMPLETE,
                csv_path,
                csv_hash,
                csv_size,
                lineage,
                diagnostics,
                "Verified against run_summary.generator_behaviour diagnostics.",
            )
        reasons = []
        if diagnostics.status != "complete":
            reasons.append(f"status={diagnostics.status}")
        if diagnostics.coverage != "full":
            reasons.append(f"coverage={diagnostics.coverage}")
        if diagnostics.dropped_activations:
            reasons.append(f"dropped_activations={diagnostics.dropped_activations}")
        return (
            CoverageStatus.PARTIAL,
            csv_path,
            csv_hash,
            csv_size,
            lineage,
            diagnostics,
            "Partial generator trace coverage (" + ", ".join(reasons) + ").",
        )

    if csv_path is None:
        return (
            CoverageStatus.UNAVAILABLE,
            None,
            None,
            None,
            lineage,
            None,
            "Manifest contains no generator_behaviour.csv.",
        )

    return (
        CoverageStatus.UNVERIFIED,
        csv_path,
        csv_hash,
        csv_size,
        lineage,
        None,
        "Matching trace provided without run_summary.generator_behaviour diagnostics; coverage is unverified.",
    )


def _unwrap_record(record: Any) -> tuple[Any, Any, bool]:
    """Return (uploaded_source, measurement_source, is_indexed_report)."""
    if isinstance(record, IndexedReportRecord):
        src = record.source_record
        return src.uploaded_json, src.measurement, True
    if isinstance(record, ImportedDatasetRef):
        return record, None, False
    if isinstance(record, Mapping):
        if record.get("schema_version") == IMPORT_SCHEMA:
            return record, None, False
        if "uploaded_json" in record:
            return record["uploaded_json"], record.get("measurement"), False
        # Raw reflection_signals.v2 or simulation_reflection_capture.v2 dict.
        return record, None, False
    uploaded = getattr(record, "uploaded_json", None)
    measurement = getattr(record, "measurement", None)
    if uploaded is None:
        raise InteractionExportError("Record does not expose a sealed simulation source.")
    return uploaded, measurement, False


def _is_import_ref(value: Any) -> bool:
    if isinstance(value, ImportedDatasetRef):
        return True
    return isinstance(value, Mapping) and value.get("schema_version") == IMPORT_SCHEMA


def _is_indexed_measurement(value: Any) -> bool:
    return isinstance(value, Mapping) and value.get("schema") == MEASUREMENT_DATASET_SCHEMA


class _InMemorySourceAdapter:
    """Uniform streaming adapter over a legacy in-memory reflection_signals.v2 payload."""

    def __init__(self, raw_uploaded: Mapping[str, Any]) -> None:
        payload, _ = extract_reflection_payload(dict(raw_uploaded))
        self.payload = payload
        self.run_id = str(payload.get("run_id") or "")
        if not self.run_id:
            raise InteractionExportError("Simulation run_id is missing from the source payload.")
        self.schema_version = str(payload.get("schema_version") or "reflection_signals.v2")
        self.source_hash = canonical_sha256(payload)
        self._agents = list(payload.get("agents") or [])
        sim_ctx = payload.get("simulation_context")
        self._sim_ctx = sim_ctx if isinstance(sim_ctx, Mapping) else {}
        self.present_context_tables = frozenset(
            k for k, v in self._sim_ctx.items() if isinstance(v, list)
        )
        self.has_memory_view = any(
            isinstance(d.get("memory_view"), list)
            for a in self._agents
            for d in (a.get("decisions") or [])
        )
        self._agent_by_owner: dict[str, dict[str, Any]] = {}
        self._decisions_by_agent: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        self._tasks_by_decision: dict[str, list[dict[str, Any]]] = {}
        self._mem_view_by_decision: dict[str, list[dict[str, Any]]] = {}
        self._mem_events_by_decision: dict[str, dict[str, dict[str, Any]]] = {}
        d_counter = 0
        for a_idx, agent in enumerate(self._agents, 1):
            a_owner = f"agent#{a_idx}"
            self._agent_by_owner[a_owner] = agent
            d_list: list[tuple[str, dict[str, Any]]] = []
            for decision in agent.get("decisions") or []:
                d_counter += 1
                d_owner = f"decision#{d_counter}"
                d_list.append((d_owner, decision))
                self._tasks_by_decision[d_owner] = list(decision.get("tasks") or [])
                self._mem_view_by_decision[d_owner] = (
                    list(decision["memory_view"]) if isinstance(decision.get("memory_view"), list) else []
                )
                ev_map: dict[str, dict[str, Any]] = {}
                for ev in decision.get("memory_events") or []:
                    if isinstance(ev, Mapping) and ev.get("memory_event_id") is not None:
                        ev_map[str(ev["memory_event_id"])] = dict(ev)
                self._mem_events_by_decision[d_owner] = ev_map
            self._decisions_by_agent[a_owner] = d_list

    def iter_agents(self) -> Iterator[tuple[str, dict[str, Any]]]:
        for owner, agent in self._agent_by_owner.items():
            yield owner, agent

    def iter_decisions(self, agent_owner: str) -> Iterator[tuple[str, dict[str, Any]]]:
        yield from self._decisions_by_agent.get(agent_owner, ())

    def iter_tasks(self, decision_owner: str) -> Iterator[dict[str, Any]]:
        yield from self._tasks_by_decision.get(decision_owner, ())

    def iter_memory_view(self, decision_owner: str) -> Iterator[tuple[int, dict[str, Any]]]:
        ev_map = self._mem_events_by_decision.get(decision_owner, {})
        for ordinal, item in enumerate(self._mem_view_by_decision.get(decision_owner, ()), 1):
            event_id = item.get("memory_event_id")
            if event_id is not None and str(event_id) in ev_map:
                merged = {**ev_map[str(event_id)], **item}
            else:
                merged = dict(item)
            yield ordinal, merged

    def iter_context_table(self, table_name: str) -> Iterator[dict[str, Any]]:
        rows = self._sim_ctx.get(table_name)
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, Mapping):
                    yield dict(row)


@contextmanager
def open_sources(
    record: Any,
    companion: Path | str | Mapping[str, Any] | CompanionSpec | None = None,
    *,
    cancel_check: Callable[[], None] | None = None,
    verify_hashes: bool = True,
) -> Iterator[SourceBundle]:
    """Open immutable import, measurement and optional companion streams with stability checks."""
    _check_cancel(cancel_check)
    uploaded, measurement, is_indexed_report = _unwrap_record(record)
    watched_files: dict[Path, tuple[int, int, int, int]] = {}

    with ExitStack() as stack:
        if _is_import_ref(uploaded):
            dataset_reader = stack.enter_context(open_dataset(uploaded, verify=verify_hashes))
            source_path = Path(dataset_reader.ref.source_path)
            index_path = Path(dataset_reader.ref.index_path)
            watched_files[source_path] = _file_stat_token(source_path)
            watched_files[index_path] = _file_stat_token(index_path)

            simulation_run_id = str(dataset_reader.metadata.get("run_id") or dataset_reader.ref.run_id or "")
            if not simulation_run_id:
                raise InteractionExportError("Imported dataset lacks a simulation run_id.")
            source_kind = "indexed_import"
            import_hash = dataset_reader.ref.raw_sha256
            import_version = dataset_reader.ref.source_schema_version
            present_context_tables = frozenset(_context_presence(dataset_reader))
            has_memory_view = (
                dataset_reader.counts.get("memory_view", 0) > 0
                or dataset_reader.db.execute(
                    "SELECT 1 FROM records WHERE kind='decision' LIMIT 1"
                ).fetchone()
                is not None
            )

            def _iter_agents() -> Iterator[tuple[str, dict[str, Any]]]:
                for raw in dataset_reader.iter_agents():
                    owner = raw["_index_owner"]
                    yield owner, raw

            def _iter_decisions(agent_owner: str) -> Iterator[tuple[str, dict[str, Any]]]:
                for raw in dataset_reader.iter_records("decision", agent_owner):
                    owner = raw["_index_owner"]
                    yield owner, raw

            def _iter_tasks(decision_owner: str) -> Iterator[dict[str, Any]]:
                yield from dataset_reader.iter_records("task", decision_owner)

            def _iter_memory_view(decision_owner: str) -> Iterator[tuple[int, dict[str, Any]]]:
                for ordinal, item in enumerate(dataset_reader.iter_records("memory_view", decision_owner), 1):
                    yield ordinal, dataset_reader.memory_with_event(item, decision_owner)

            def _iter_context_table(table_name: str) -> Iterator[dict[str, Any]]:
                if table_name not in present_context_tables:
                    return
                yield from dataset_reader.iter_records(table_name)

            is_scoped = False
            scoped_agent_pairs: frozenset[tuple[str, str]] | None = None
            scope_dict: dict[str, Any] = {"mode": "full_run"}
        else:
            if not isinstance(uploaded, Mapping):
                raise InteractionExportError("Unsupported uploaded simulation source type.")
            adapter = _InMemorySourceAdapter(uploaded)
            simulation_run_id = adapter.run_id
            source_kind = "in_memory"
            import_hash = adapter.source_hash
            import_version = adapter.schema_version
            present_context_tables = adapter.present_context_tables
            has_memory_view = adapter.has_memory_view
            _iter_agents = adapter.iter_agents
            _iter_decisions = adapter.iter_decisions
            _iter_tasks = adapter.iter_tasks
            _iter_memory_view = adapter.iter_memory_view
            _iter_context_table = adapter.iter_context_table

            has_parent_scope = (
                isinstance(measurement, Mapping)
                and bool(measurement.get("parent_dataset_sha256"))
                and not is_indexed_report
            )
            has_known_subset = "_report_known_agent_ids" in uploaded
            is_scoped = bool(has_parent_scope or has_known_subset)
            if is_scoped:
                agent_types = sorted({str(a.get("agent_type", "")) for a in adapter._agents})
                scope_dict = {"mode": "scoped_agent_type", "agent_types": agent_types}
                scoped_agent_pairs = frozenset(
                    encode_typed_id(a["agent_id"]).pair for a in adapter._agents if "agent_id" in a
                )
            else:
                scope_dict = {"mode": "full_run"}
                scoped_agent_pairs = None

        # Optional measurement reader (for evidence_catalog_table and chain_step_table).
        measurement_hash: str | None = None
        measurement_version: str | None = None
        has_evidence_tables = False
        if _is_indexed_measurement(measurement):
            meas_reader = stack.enter_context(open_measurement(measurement))
            watched_files[meas_reader.path] = _file_stat_token(meas_reader.path)
            meas_meta = meas_reader.metadata.get("measurement") or {}
            meas_run_id = meas_meta.get("run_id") or measurement.get("run_id")
            if meas_run_id and meas_run_id != simulation_run_id:
                raise InteractionExportError(
                    "Reflection measurement run_id does not match the simulation run_id."
                )
            measurement_hash = str(measurement.get("measurement_sha256") or "") or None
            measurement_version = str(measurement.get("schema") or "") or None
            prov_names = set(meas_reader.metadata.get("provenance_names") or ())
            has_evidence_tables = (
                "evidence_catalog_table" in prov_names and "chain_step_table" in prov_names
            )

            def _iter_evidence_catalog() -> Iterator[dict[str, Any]]:
                if "evidence_catalog_table" in prov_names:
                    yield from meas_reader.iter_rows("evidence_catalog_table")

            def _iter_chain_steps() -> Iterator[dict[str, Any]]:
                if "chain_step_table" in prov_names:
                    yield from meas_reader.iter_rows("chain_step_table")
        elif isinstance(measurement, Mapping):
            meas_run_id = measurement.get("run_id")
            if meas_run_id and meas_run_id != simulation_run_id:
                raise InteractionExportError(
                    "Reflection measurement run_id does not match the simulation run_id."
                )
            measurement_hash = str(measurement.get("measurement_sha256") or "") or None
            measurement_version = str(measurement.get("schema") or "") or None
            prov = measurement.get("provenance") if isinstance(measurement.get("provenance"), Mapping) else {}
            ev_rows = list(prov.get("evidence_catalog_table") or ())
            ch_rows = list(prov.get("chain_step_table") or ())
            has_evidence_tables = bool(
                "evidence_catalog_table" in prov and "chain_step_table" in prov
            )

            def _iter_evidence_catalog() -> Iterator[dict[str, Any]]:
                yield from ev_rows

            def _iter_chain_steps() -> Iterator[dict[str, Any]]:
                yield from ch_rows
        else:
            def _iter_evidence_catalog() -> Iterator[dict[str, Any]]:
                return iter(())

            def _iter_chain_steps() -> Iterator[dict[str, Any]]:
                return iter(())

        spec = _coerce_companion_spec(companion)
        (
            companion_status,
            companion_csv_path,
            companion_hash,
            companion_size,
            companion_lineage,
            companion_diagnostics,
            companion_reason,
        ) = _resolve_companion(
            spec,
            expected_run_id=simulation_run_id,
            is_scoped=is_scoped,
            watched_files=watched_files,
            cancel_check=cancel_check,
            compute_hash=verify_hashes,
        )

        source_revision = canonical_sha256(
            {
                "simulation_run_id": simulation_run_id,
                "import_hash": import_hash,
                "measurement_hash": measurement_hash,
                "companion_hash": companion_hash,
                "scope": scope_dict,
            }
        )[:32]

        def _verify_stable() -> None:
            for path, expected_stat in watched_files.items():
                if not path.exists():
                    raise SourceStabilityError("An immutable export input disappeared during export.")
                if _file_stat_token(path) != expected_stat:
                    raise SourceStabilityError("An immutable export input changed during export.")

        bundle = SourceBundle(
            simulation_run_id=simulation_run_id,
            source_revision=source_revision,
            scope=scope_dict,
            source_kind=source_kind,
            import_hash=import_hash,
            import_version=import_version,
            measurement_hash=measurement_hash,
            measurement_version=measurement_version,
            present_context_tables=present_context_tables,
            has_memory_view=has_memory_view,
            has_evidence_tables=has_evidence_tables,
            companion_status=companion_status,
            companion_csv_path=companion_csv_path,
            companion_hash=companion_hash,
            companion_size=companion_size,
            companion_lineage=companion_lineage,
            companion_diagnostics=companion_diagnostics,
            companion_reason=companion_reason,
            iter_agents=_iter_agents,
            iter_decisions=_iter_decisions,
            iter_tasks=_iter_tasks,
            iter_memory_view=_iter_memory_view,
            iter_context_table=_iter_context_table,
            iter_evidence_catalog=_iter_evidence_catalog,
            iter_chain_steps=_iter_chain_steps,
            verify_stable=_verify_stable,
            scoped_agent_pairs=scoped_agent_pairs,
            companion_selection_mode=(spec.selection_mode if spec else None),
            companion_match_basis=(spec.match_basis if spec else None),
        )
        yield bundle


def preview_interaction_export(
    record: Any,
    companion: Path | str | Mapping[str, Any] | CompanionSpec | None = None,
    *,
    mode: SelectionMode | str | None = None,
    trusted_roots: Any = None,
    verify_companion_hash: bool = True,
) -> ExportPreview:
    """Inspect inputs, discovery outcome, buildable tables and limitations before saving."""
    discovery: DiscoveryResult | None = None
    effective_companion: Any = companion
    sel_mode_str = "manual"

    if mode is not None:
        sel_mode = mode if isinstance(mode, SelectionMode) else SelectionMode(str(mode))
        sel_mode_str = sel_mode.value
        if sel_mode == SelectionMode.SEALED_ONLY:
            discovery = discover_companion(record, mode=sel_mode)
            effective_companion = None
        elif sel_mode == SelectionMode.AUTO:
            discovery = discover_companion(
                record,
                mode=sel_mode,
                trusted_roots=trusted_roots,
                verify_hashes=verify_companion_hash,
            )
            effective_companion = discovery.selected_spec
        else:
            if isinstance(companion, CompanionSpec):
                effective_companion = companion
                discovery = DiscoveryResult(
                    mode=sel_mode,
                    outcome=DiscoveryOutcome.VERIFIED,
                    selected_spec=companion,
                    selected_basename=Path(companion.csv_path or companion.manifest_path or "").name or None,
                    match_basis=companion.match_basis or "manual",
                    reason="Explicit companion specification selected.",
                    can_export=True,
                )
            else:
                discovery = discover_companion(
                    record,
                    mode=sel_mode,
                    manual_path=companion if isinstance(companion, (Path, str)) else None,
                    verify_hashes=verify_companion_hash,
                )
                effective_companion = discovery.selected_spec

        # If discovery itself abstained (needs review / ambiguous / refused / blank manual), build sealed preview + block!
        if discovery is not None and not discovery.can_export:
            with open_sources(record, companion=None, verify_hashes=False) as base_sources:
                base = _preview_from_bundle(base_sources)
                extra_limits = [discovery.reason, *base.limitations]
                comp_status = (
                    CoverageStatus.REFUSED
                    if discovery.outcome == DiscoveryOutcome.REFUSED
                    else CoverageStatus.UNAVAILABLE
                )
                return ExportPreview(
                    simulation_run_id=base.simulation_run_id,
                    schema_version=SCHEMA_VERSION,
                    scope=base.scope,
                    inputs_found=base.inputs_found,
                    tables=base.tables,
                    limitations=tuple(extra_limits),
                    companion_status=comp_status,
                    companion_error=discovery.error or discovery.reason,
                    can_export=False,
                    selection_mode=sel_mode_str,
                    discovery_outcome=discovery.outcome.value,
                    selected_basename=discovery.selected_basename,
                    match_basis=discovery.match_basis,
                    discovery_reason=discovery.reason,
                    candidates=discovery.candidates,
                    resolved_companion=None,
                    preview_token=None,
                )

    companion_error: str | None = None
    try:
        with open_sources(record, companion=effective_companion, verify_hashes=False) as sources:
            preview = _preview_from_bundle(sources)
            # Capture exact stat-bound CompanionSpec so execution detects any post-preview file drift!
            resolved_spec: CompanionSpec | None = None
            if sources.companion_csv_path is not None or (
                isinstance(effective_companion, CompanionSpec) and (effective_companion.manifest_path or effective_companion.run_summary is not None)
            ):
                base_spec = _coerce_companion_spec(effective_companion)
                csv_p = sources.companion_csv_path
                csv_stat = _file_stat_token(csv_p) if csv_p is not None and csv_p.exists() else None
                m_path = base_spec.manifest_path if base_spec else None
                m_stat = (
                    _file_stat_token(Path(m_path))
                    if m_path and Path(m_path).exists()
                    else (base_spec.manifest_stat if base_spec else None)
                )
                resolved_spec = CompanionSpec(
                    csv_path=str(csv_p) if csv_p is not None else (base_spec.csv_path if base_spec else None),
                    manifest_path=m_path,
                    run_summary_path=base_spec.run_summary_path if base_spec else None,
                    run_summary=base_spec.run_summary if base_spec else None,
                    expected_sha256=(
                        sources.companion_hash
                        or (base_spec.expected_sha256 if base_spec else None)
                    ),
                    expected_size=csv_stat[2] if csv_stat is not None else sources.companion_size,
                    expected_stat=csv_stat,
                    manifest_stat=m_stat,
                    lineage=sources.companion_lineage or (base_spec.lineage if base_spec else None),
                    selection_mode=sel_mode_str,
                    match_basis=(
                        discovery.match_basis
                        if discovery is not None
                        else (base_spec.match_basis if base_spec and base_spec.match_basis else "manual")
                    ),
                )
            selected_basename = (
                sources.companion_csv_path.name
                if sources.companion_csv_path is not None
                else (discovery.selected_basename if discovery is not None else None)
            )
            token = canonical_sha256(
                {
                    "run_id": preview.simulation_run_id,
                    "source_revision": sources.source_revision,
                    "mode": sel_mode_str,
                    "csv_stat": resolved_spec.expected_stat if resolved_spec else None,
                    "manifest_stat": resolved_spec.manifest_stat if resolved_spec else None,
                    "status": preview.companion_status.value,
                }
            )[:24]
            return ExportPreview(
                simulation_run_id=preview.simulation_run_id,
                schema_version=preview.schema_version,
                scope=preview.scope,
                inputs_found=preview.inputs_found,
                tables=preview.tables,
                limitations=preview.limitations,
                companion_status=preview.companion_status,
                companion_error=None,
                can_export=preview.can_export,
                selection_mode=sel_mode_str,
                discovery_outcome=(
                    discovery.outcome.value
                    if discovery is not None
                    else (DiscoveryOutcome.VERIFIED.value if resolved_spec else DiscoveryOutcome.NONE.value)
                ),
                selected_basename=selected_basename,
                match_basis=(
                    discovery.match_basis
                    if discovery is not None
                    else ("manual" if resolved_spec else "sealed_import_only")
                ),
                discovery_reason=discovery.reason if discovery is not None else sources.companion_reason,
                candidates=discovery.candidates if discovery is not None else (),
                resolved_companion=resolved_spec,
                preview_token=token,
            )
    except (CompanionValidationError, SourceStabilityError) as exc:
        companion_error = sanitize_detail(str(exc)) or "Companion trace was refused."
        with open_sources(record, companion=None, verify_hashes=False) as base_sources:
            base = _preview_from_bundle(base_sources)
            limitations = (
                f"Companion refused: {companion_error}",
                *base.limitations,
            )
            return ExportPreview(
                simulation_run_id=base.simulation_run_id,
                schema_version=SCHEMA_VERSION,
                scope=base.scope,
                inputs_found=base.inputs_found,
                tables=base.tables,
                limitations=limitations,
                companion_status=CoverageStatus.REFUSED,
                companion_error=companion_error,
                can_export=False,
                selection_mode=sel_mode_str,
                discovery_outcome=DiscoveryOutcome.REFUSED.value,
                selected_basename=discovery.selected_basename if discovery is not None else None,
                match_basis=discovery.match_basis if discovery is not None else "refused",
                discovery_reason=companion_error,
                candidates=discovery.candidates if discovery is not None else (),
                resolved_companion=None,
                preview_token=None,
            )


def _preview_from_bundle(sources: SourceBundle) -> ExportPreview:
    inputs_found: list[str] = [f"Sealed simulation source ({sources.source_kind})"]
    limitations: list[str] = []

    has_docking = "docking_protocol_table" in sources.present_context_tables
    has_agent_tools = "simulation_tool_call_table" in sources.present_context_tables
    has_harness = "harness_trace_table" in sources.present_context_tables
    has_trace = sources.companion_status in {
        CoverageStatus.COMPLETE,
        CoverageStatus.UNVERIFIED,
        CoverageStatus.PARTIAL,
    }

    if has_docking:
        inputs_found.append("Docking protocol table")
    else:
        limitations.append("Docking protocol table is absent; delivery and relationship counts are unavailable.")
    if has_agent_tools:
        inputs_found.append("Agent simulation tool call table")
    else:
        limitations.append("Agent tool call table is absent; agent dispatch results are unavailable.")
    if has_harness:
        inputs_found.append("Agent harness trace table")
    else:
        limitations.append("Agent harness trace is absent; lifecycle tools without recipients cannot be recovered.")
    if sources.has_memory_view:
        inputs_found.append("Frozen decision memory views")
    else:
        limitations.append("Frozen decision memory views are absent; input exposure counts are unavailable.")
    if sources.has_evidence_tables:
        inputs_found.append("Reflection evidence catalog and chain steps")
    else:
        limitations.append("Reflection evidence_catalog_table/chain_step_table unavailable; citations use task evidence chains only.")

    if has_trace:
        label = f"Generator behaviour CSV ({sources.companion_status.value})"
        inputs_found.append(label)
        if sources.companion_status == CoverageStatus.UNVERIFIED:
            limitations.append(
                "Generator trace has no verified run_summary.generator_behaviour metadata; generator coverage is unverified."
            )
        elif sources.companion_status == CoverageStatus.PARTIAL:
            limitations.append(sources.companion_reason or "Generator trace has partial coverage.")
    else:
        if sources.companion_status == CoverageStatus.DISABLED:
            inputs_found.append("Generator behaviour trace (disabled in run summary)")
            limitations.append("Generator behaviour trace was disabled for this run; generator stages and tracker values are unavailable.")
        else:
            limitations.append(
                "No companion generator_behaviour.csv selected; generator activations, stages, tracker values, origin tools and generator delivery modes remain unavailable."
            )

    if sources.scope.get("mode") != "full_run":
        limitations.append("Scoped export active: only actors within the selected scope are included.")

    gen_status = sources.companion_status if has_trace else (
        CoverageStatus.DISABLED if sources.companion_status == CoverageStatus.DISABLED else CoverageStatus.UNAVAILABLE
    )
    dock_status = CoverageStatus.COMPLETE if has_docking else CoverageStatus.UNAVAILABLE
    if sources.scope.get("mode") != "full_run" and dock_status == CoverageStatus.COMPLETE:
        dock_status = CoverageStatus.PARTIAL
    tools_status = (
        CoverageStatus.COMPLETE
        if (has_agent_tools or has_harness) and sources.companion_status == CoverageStatus.COMPLETE
        else CoverageStatus.PARTIAL
        if (has_agent_tools or has_harness or has_trace)
        else CoverageStatus.UNAVAILABLE
    )
    dispatch_status = (
        CoverageStatus.COMPLETE
        if has_agent_tools and sources.companion_status == CoverageStatus.COMPLETE
        else CoverageStatus.PARTIAL
        if (has_agent_tools or has_trace)
        else CoverageStatus.UNAVAILABLE
    )
    inputs_status = (
        CoverageStatus.COMPLETE
        if sources.has_memory_view and has_docking
        else CoverageStatus.PARTIAL
        if sources.has_memory_view
        else CoverageStatus.UNAVAILABLE
    )
    citations_status = inputs_status
    rel_status = dock_status
    ctx_status = (
        CoverageStatus.COMPLETE
        if sources.has_memory_view and has_docking and sources.companion_status == CoverageStatus.COMPLETE
        else CoverageStatus.PARTIAL
        if sources.has_memory_view
        else CoverageStatus.UNAVAILABLE
    )

    table_map = {
        "Coverage": (CoverageStatus.COMPLETE, "Source and output table provenance"),
        "Actors": (CoverageStatus.COMPLETE if sources.scope.get("mode") == "full_run" else CoverageStatus.PARTIAL, "Typed actors observed in available sources"),
        "Activations": (gen_status, "Generator activations" if has_trace else "Requires matching generator_behaviour.csv"),
        "Stages": (gen_status, "Generator model stage records" if has_trace else "Requires matching generator_behaviour.csv"),
        "Tracker": (gen_status, "Generator tracker snapshots" if has_trace else "Requires matching generator_behaviour.csv"),
        "Tools": (tools_status, "Agent and generator logical tools" if has_trace else "Agent tools only (generator tools unavailable)"),
        "Dispatch": (dispatch_status, "Recipient dispatch results and rejections"),
        "Docking": (dock_status, "Producer docking protocol receipts"),
        "Inputs": (inputs_status, "Receiver memory appearances per decision context"),
        "Citations": (citations_status, "Explicit task evidence-chain citations"),
        "Relationships": (rel_status, "Directed sender-receiver counts by DP and tick"),
        "Context counts": (ctx_status, "Per-context peer, generator-directed, generator-broadcast and unknown counts"),
        "Issues": (CoverageStatus.COMPLETE, "Bounded diagnostics and reconciliation notes"),
    }
    tables = tuple(PreviewTable(name, *table_map[name]) for name in CORE_SHEETS)
    return ExportPreview(
        simulation_run_id=sources.simulation_run_id,
        schema_version=SCHEMA_VERSION,
        scope=dict(sources.scope),
        inputs_found=tuple(inputs_found),
        tables=tables,
        limitations=tuple(limitations),
        companion_status=sources.companion_status,
        companion_error=None,
        can_export=True,
    )
