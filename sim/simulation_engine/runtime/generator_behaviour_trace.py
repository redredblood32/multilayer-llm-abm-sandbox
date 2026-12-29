"""Generator behaviour trace (T016): one CSV row per Generator model stage plus
one final_docking row per completed activation.

Nothing here may raise into the simulation. Public methods catch Exception,
record a short problem and mark the artifact incomplete. BaseException
(pause, interrupt, suspension) always propagates.
"""
from __future__ import annotations

import contextlib
import contextvars
import csv
import functools
import hashlib
import io
import json
import os
import shutil
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SCHEMA = "generator_behaviour.v1"
FILE_NAME = "generator_behaviour.csv"
COLUMNS = (
    "run_id", "decision_point", "tick", "step_id", "execution_scope",
    "flow_id", "stage_index", "parent_element_id", "structure_id", "visit_key",
    "generator_id", "generator_id_type", "activation_id",
    "phase", "plan_index", "tool_task_id", "accepted_attempt",
    "content_episode", "invocation_id", "request_id", "llm_role",
    "system_message", "input_text", "output_text",
    "tracker_values", "tools_made", "tools_dispatched", "metadata",
)
JSON_COLUMNS = frozenset({"tracker_values", "tools_made", "tools_dispatched", "metadata"})
NO_REPLY = object()   # the provider never returned; differs from a None reply
_CHUNK = 1024 * 1024
_MAX_PROBLEMS = 20
_TEXT = {"encoding": "utf-8", "errors": "backslashreplace"}   # E16


# ----------------------------------------------------------------- encoding

def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"), default=str)


def reply_text(reply: Any) -> str:
    if reply is NO_REPLY or reply is None:
        return ""
    if isinstance(reply, str):
        return reply
    if isinstance(reply, bytes):
        return reply.decode("utf-8", errors="replace")   # same rule as Generator._repair_response
    if isinstance(reply, Mapping):
        try:
            return json_cell(dict(reply))
        except ValueError:                                # NaN and similar
            return repr(reply)
    return repr(reply)


def header_bytes() -> bytes:
    buffer = io.StringIO(newline="")
    csv.DictWriter(buffer, fieldnames=COLUMNS).writeheader()
    return buffer.getvalue().encode("utf-8")


def row_bytes(row: Mapping[str, Any]) -> bytes:
    buffer = io.StringIO(newline="")
    csv.DictWriter(buffer, fieldnames=COLUMNS, extrasaction="raise").writerow(row)
    return buffer.getvalue().encode(**_TEXT)


def identity_cells(identity: Mapping[str, Any]) -> dict[str, str]:
    cells: dict[str, str] = {}
    for key, value in identity.items():
        if key not in COLUMNS:
            raise KeyError(f"unknown identity column {key!r}")
        if value is None:
            cells[key] = ""
        elif key == "parent_element_id":
            cells[key] = json_cell(value)      # keeps 7 vs "7"
        else:
            cells[key] = str(value)
    return cells


def recovery_cells(recovery: Any) -> dict[str, Any]:
    """Ledger link for one stage. E1: .episode exists only with a ledger."""
    ledger = getattr(recovery, "ledger", None)
    if ledger is None:
        return {"content_episode": None, "invocation_id": None, "request_id": None}
    invocation = getattr(recovery, "last_invocation_id", None)
    request = None
    if invocation:
        try:
            request = ledger.store.latest_request_id(invocation)
        except Exception:
            request = None
    return {"content_episode": getattr(recovery, "episode", 0),
            "invocation_id": invocation, "request_id": request}


# --------------------------------------------------------------- projection

def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, list) else [value]


def _made_and_failed(builds: Any) -> tuple[list[dict], list[dict]]:
    """tool_id = position among successful builds, as Generator.decompose_tool numbers them."""
    made, failed = [], []
    for build in builds or []:
        identity = {"plan_index": build.get("plan_index"),
                    "tool_task_id": build.get("tool_task_id")}
        if build.get("status") == "built":
            tool = dict(build.get("tool") or {})
            entry = {**identity, "tool_id": len(made) + 1,
                     "receiver_id": tool.get("receiver_id"), "content": tool.get("content")}
            for optional in ("action_key", "element_type", "narrative"):
                if optional in tool:
                    entry[optional] = tool[optional]
            made.append(entry)
        else:
            failed.append({**identity, "error": build.get("error")})
    return made, failed


def tracking_cell(tracking: Any, tracking_box: Any) -> Any:
    """Applied tracking result plus the last stored trend record. Never calls the tracker."""
    if tracking is None:
        return None
    cell = dict(tracking)
    trend = cell.get("trend")
    history = getattr(tracking_box, "raw_values_horizon", None) if tracking_box is not None else None
    if isinstance(trend, Mapping) and history:
        latest = history[-1]
        corrupt = getattr(tracking_box, "CORRUPT_VALUES", object())
        cell["trend"] = {
            **trend,
            "latest_observation": latest,
            "observed_this_activation": bool(trend.get("updated")),
            "values_corrupt": isinstance(latest, Mapping) and latest.get("values") == corrupt,
        }
    return cell


def project_final(*, builds: Any, results: Any, tracking: Any, tracking_box: Any) -> dict[str, Any]:
    made, failed_builds = _made_and_failed(builds)
    by_id = {entry["tool_id"]: entry for entry in made}
    dispatched, rejections, generation_errors, mismatches = [], [], [], []
    for row in results or []:
        failure = row.get("generation_error")
        if failure is not None:
            if failure.get("stage") != "tool_builder":   # builder failures are in failed_builds
                generation_errors.append(failure)
            continue
        tool_id = row.get("tool_id")
        if tool_id is None:                               # "malformed_llm_output:<type>"
            generation_errors.append({"reason": row.get("reason")})
            continue
        made_tool = by_id.get(tool_id)
        payload = row.get("payload") or {}
        # R7: a broadcast with no receivers has payload None -> use the intended receiver.
        receiver = payload.get("receiver_id") if payload else (made_tool or {}).get("receiver_id")
        if made_tool is None or (payload and (
                _as_list(made_tool.get("content")) != payload.get("content")
                or (made_tool.get("receiver_id") != "ALL"
                    and made_tool.get("receiver_id") != payload.get("receiver_id")))):
            mismatches.append(tool_id)
        outcome = {"tool_id": tool_id, "receiver_id": receiver, "reason": row.get("reason")}
        (dispatched if row.get("allowed") else rejections).append(outcome)
    metadata: dict[str, Any] = {"failed_builds": failed_builds,
                                "generation_errors": generation_errors,
                                "rejections": rejections}
    if mismatches:
        metadata["tool_id_mismatch"] = mismatches
    return {"tracker_values": tracking_cell(tracking, tracking_box), "tools_made": made,
            "tools_dispatched": dispatched, "metadata": metadata}


def project_aborted(*, builds: Any, docking: Any, rejections: Any, tracking: Any) -> dict[str, Any]:
    made, failed_builds = _made_and_failed(builds)
    dispatched, rejected = [], []
    for entry in docking or []:
        outcome = {"tool_id": entry.get("tool_id"), "receiver_id": entry.get("receiver_id"),
                   "reason": entry.get("reason")}
        (dispatched if entry.get("success") else rejected).append(outcome)
    generation_errors = [r for r in rejections or [] if r.get("stage") != "tool_builder"]
    return {"tracker_values": tracking, "tools_made": made, "tools_dispatched": dispatched,
            "metadata": {"failed_builds": failed_builds,
                         "generation_errors": generation_errors, "rejections": rejected}}


# ------------------------------------------------------------------ binding

class _Binding:
    def __init__(self, writer: "GeneratorBehaviourWriter", identity: Mapping[str, Any], lane: Any):
        self.writer, self.identity, self.lane = writer, dict(identity), lane
        self.claimed = False


_BINDING: contextvars.ContextVar[_Binding | None] = contextvars.ContextVar(
    "generator_behaviour_binding", default=None)


@contextlib.contextmanager
def bind(writer: "GeneratorBehaviourWriter", identity: Mapping[str, Any], lane: Any):
    token = _BINDING.set(_Binding(writer, identity, lane))
    try:
        yield
    finally:
        _BINDING.reset(token)


def claim_activation(activation_id: int) -> "ActivationCapture | None":
    """Call once from Generator.dock_and_send, right after _begin_activation()."""
    binding = _BINDING.get()
    if binding is None:
        return None
    try:
        if binding.claimed:   # E14: a nested activation under the same binding
            binding.writer.note_problem("claim", "nested Generator activation was not traced")
            binding.writer.count_dropped()
            return None
        binding.claimed = True
        return binding.writer.start_activation(
            {**binding.identity, "activation_id": activation_id}, binding.lane)
    except Exception as exc:
        binding.writer.note_problem("claim", exc)
        return None


# ------------------------------------------------------------------- writer

class GeneratorBehaviourWriter:
    """Owns generator_behaviour.csv for one processor run."""

    def __init__(self, path: str | Path, *, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = bool(enabled)
        self.status = "not_opened"   # complete | incomplete | withheld | corrupt | disabled
        self.coverage = "full"       # "from_resume" after a pre-feature checkpoint
        self.rows = 0
        self.bytes = 0
        self.dropped_activations = 0
        self.problems: list[str] = []
        self._hash = hashlib.sha256()
        self._started = False        # file exists; bytes and _hash describe it
        self._fh = None              # binary handle; always seek() before writing
        self._tmp_dir: Path | None = None
        self._seq = 0
        self._lock = threading.Lock()

    @property
    def accepting(self) -> bool:
        return self._fh is not None and self.status in ("complete", "incomplete")

    def note_problem(self, where: str, error: Any) -> None:
        if len(self.problems) < _MAX_PROBLEMS:
            # OSError.__str__ includes filenames; reports are fingerprinted and
            # must not depend on an attempt's filesystem location.
            if isinstance(error, OSError):
                detail = error.strerror or "trace I/O failed"
                text = f"{type(error).__name__}: {detail}"
            else:
                text = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
            self.problems.append(f"{where}: {text}"[:300])

    def mark_incomplete(self) -> None:
        if self.status == "complete":
            self.status = "incomplete"

    def count_dropped(self) -> None:
        self.dropped_activations += 1
        self.mark_incomplete()

    # -- continuation ----------------------------------------------------
    def checkpoint_state(self) -> dict[str, Any]:
        """E4: pure. Called twice per checkpoint; both results must be equal."""
        return {
            "schema": SCHEMA,
            "path": str(self.path) if self._started else None,
            "bytes": self.bytes,
            "sha256": self._hash.copy().hexdigest() if self._started else None,
            "rows": self.rows,
            "status": self.status,
            "coverage": self.coverage,
            "dropped_activations": self.dropped_activations,
        }

    def sync_for_checkpoint(self) -> None:
        """Called by ContinuationController._save_boundary before it exports the cursor."""
        if self._fh is None:
            return
        try:
            with self._lock:
                self._fh.flush()
                os.fsync(self._fh.fileno())
        except Exception as exc:
            self.note_problem("checkpoint_sync", exc)
            self.mark_incomplete()

    def diagnostics(self) -> dict[str, Any]:
        """E10: for run_summary. No paths or timings."""
        return {"schema": SCHEMA, "status": self.status, "coverage": self.coverage,
                "rows": self.rows, "bytes": self.bytes,
                "dropped_activations": self.dropped_activations,
                "problems": list(self.problems)}

    # -- open / close ----------------------------------------------------
    def open(self, restored: Mapping[str, Any] | None, *, pre_feature: bool = False) -> None:
        """Create or restore the CSV. Call once, after Continue restored state."""
        if not self.enabled:
            self.status = "disabled"
            return
        try:
            carried = (restored or {}).get("status")
            if carried in ("withheld", "corrupt", "disabled"):
                # A broken trace stays broken after Continue; never restart it silently.
                self.status = carried
                self.coverage = restored.get("coverage") or "full"
                self.rows = int(restored.get("rows") or 0)
                self.dropped_activations = int(restored.get("dropped_activations") or 0)
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._tmp_dir = Path(tempfile.mkdtemp(prefix="generator_behaviour_"))   # E9
            if restored and restored.get("path"):
                self._resume(restored)
            else:
                self._start_fresh()
                if pre_feature:
                    self.coverage = "from_resume"
        except Exception as exc:
            self._give_up("withheld", "open", exc)

    def _start_fresh(self) -> None:
        header = header_bytes()
        self._fh = open(self.path, "w+b")      # truncates an older file of this run_id
        _write_chunk(self._fh, header)
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._hash = hashlib.sha256(header)
        self.bytes, self.rows, self.status, self._started = len(header), 0, "complete", True

    def _resume(self, state: Mapping[str, Any]) -> None:
        source = Path(state["path"])
        length = int(state["bytes"])
        if not source.is_file() or source.stat().st_size < length:
            raise RuntimeError("committed CSV prefix is missing or shorter than the checkpoint")
        digest = hashlib.sha256()
        if self.path.exists() and os.path.samefile(source, self.path):
            fh = open(self.path, "r+b")                 # resumed inside the same attempt
            self._fh = fh
            _copy_exact(fh, None, length, digest)
        else:
            fh = open(self.path, "w+b")                 # Continue into a new attempt
            self._fh = fh
            with open(source, "rb") as reader:
                _copy_exact(reader, fh, length, digest)
        if digest.hexdigest() != state.get("sha256"):
            raise RuntimeError("committed CSV prefix hash differs from the checkpoint")
        fh.truncate(length)            # same file: drop rows written after the checkpoint
        fh.seek(length)
        fh.flush()
        os.fsync(fh.fileno())
        self._hash, self.bytes, self._started = digest, length, True
        self.rows = int(state.get("rows") or 0)
        self.status = state.get("status") or "complete"
        if self.status == "not_opened":
            self.status = "complete"
        self.coverage = state.get("coverage") or "full"
        self.dropped_activations = int(state.get("dropped_activations") or 0)

    def _give_up(self, status: str, where: str, error: Any) -> None:
        """Stop tracing and move the file aside so nobody reads it as complete."""
        self.note_problem(where, error)
        self.status = status
        self._close_handle()
        try:
            if self.path.exists():
                os.replace(self.path, self.path.with_name(f"generator_behaviour.{status}.csv"))
        except Exception as exc:
            self.note_problem("move_aside", exc)

    def close(self) -> None:
        """Idempotent; never raises. Call before the run report is persisted."""
        self._close_handle(sync=True)
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None

    def _close_handle(self, sync: bool = False) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            fh.flush()
            if sync:
                os.fsync(fh.fileno())
        except Exception as exc:
            self.note_problem("close", exc)
            self.mark_incomplete()
        finally:
            with contextlib.suppress(Exception):
                fh.close()

    # -- activations -----------------------------------------------------
    def start_activation(self, identity: Mapping[str, Any], lane: Any) -> "ActivationCapture | None":
        if not self.accepting:
            if self.enabled:
                self.dropped_activations += 1
            return None
        try:
            with self._lock:
                self._seq += 1
                path = self._tmp_dir / f"activation_{self._seq:08d}.csv"
            return ActivationCapture(self, identity, lane, path)
        except Exception as exc:
            self.note_problem("start_activation", exc)
            self.count_dropped()
            return None

    def commit_file(self, source: Path, rows: int) -> None:
        """Append one finished activation file, then delete it. Never raises (E7)."""
        try:
            with open(source, "rb") as reader:
                self._append(iter(lambda: reader.read(_CHUNK), b""), rows)
        except Exception as exc:
            self.note_problem("commit_read", exc)
            self.count_dropped()
        finally:
            with contextlib.suppress(OSError):
                os.unlink(source)

    def write_section_status(self, identity: Mapping[str, Any], metadata: Mapping[str, Any]) -> None:
        """Never raises (it runs inside the deferred-effect drain)."""
        try:
            row = {name: "" for name in COLUMNS}
            row.update(identity_cells(identity))
            row["phase"] = "section_status"
            row["metadata"] = json_cell(dict(metadata))
            self._append(iter([row_bytes(row)]), 1)
        except Exception as exc:
            self.note_problem("section_status", exc)
            self.mark_incomplete()

    def _append(self, chunks: Any, rows: int) -> None:
        """Append at the committed end; on failure roll back to it."""
        if not self.accepting:
            self.dropped_activations += 1
            return
        with self._lock:
            start, saved_hash = self.bytes, self._hash.copy()
            try:
                self._fh.seek(start)
                for chunk in chunks:
                    _write_chunk(self._fh, chunk)
                    self._hash.update(chunk)
                    self.bytes += len(chunk)
                self._fh.flush()
                self.rows += rows
            except Exception as exc:
                self._hash, self.bytes = saved_hash, start
                try:
                    self._fh.seek(start)
                    self._fh.truncate(start)
                    self._fh.flush()
                except Exception as truncate_exc:
                    self._give_up("corrupt", "rollback", truncate_exc)
                    return
                self.note_problem("append", exc)
                self.count_dropped()


def _write_chunk(writer: Any, chunk: bytes) -> None:
    if writer.write(chunk) != len(chunk):
        raise OSError("short CSV write")


def _copy_exact(reader: Any, writer: Any, length: int, digest: Any) -> None:
    reader.seek(0)
    remaining = length
    while remaining:
        chunk = reader.read(min(_CHUNK, remaining))
        if not chunk:
            raise RuntimeError("CSV ended before the committed prefix")
        digest.update(chunk)
        if writer is not None:
            _write_chunk(writer, chunk)
        remaining -= len(chunk)


# ------------------------------------------------------------------ capture

def _never_raises(method):
    @functools.wraps(method)
    def wrapper(self: "ActivationCapture", *args: Any, **kwargs: Any) -> None:
        if self.closed:
            return None
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            self.writer.note_problem(method.__name__, exc)
            self.writer.count_dropped()
            self._close_file(delete=True)
            return None
    return wrapper


class ActivationCapture:
    """Rows of one in-flight Generator activation, staged in a private temp file."""

    def __init__(self, writer: GeneratorBehaviourWriter, identity: Mapping[str, Any],
                 lane: Any, path: Path) -> None:
        self.writer, self.lane, self.path = writer, lane, Path(path)
        self.identity = identity_cells(identity)
        self.rows = 0
        self.closed = False
        self._file = open(self.path, "w", newline="", **_TEXT)
        self._csv = csv.DictWriter(self._file, fieldnames=COLUMNS, extrasaction="raise")

    def _write(self, **cells: Any) -> None:
        row = {name: "" for name in COLUMNS}
        row.update(self.identity)
        for key, value in cells.items():
            if key not in row:
                raise KeyError(f"unknown CSV column {key!r}")
            if value is None:
                row[key] = ""
            elif key in JSON_COLUMNS:
                row[key] = json_cell(value)
            else:
                row[key] = value
        self._csv.writerow(row)
        self._file.flush()
        self.rows += 1

    def _close_file(self, *, delete: bool) -> None:
        self.closed = True
        with contextlib.suppress(Exception):
            self._file.close()
        if delete:
            with contextlib.suppress(OSError):
                os.unlink(self.path)

    @_never_raises
    def accepted_phase(self, *, stage: str, task: Any, attempt: int, payload: Mapping[str, str],
                       reply: Any, accepted: Any, repair: Any, rejected_attempts: list,
                       recovery: Any, llm_role: str) -> None:
        phase, _, index = str(stage).partition(":")
        metadata: dict[str, Any] = {}
        if repair is not None:
            metadata["repair"] = repair
            metadata["accepted_output"] = accepted
        if rejected_attempts:
            metadata["rejected_attempts"] = rejected_attempts
        self._write(
            phase=phase, plan_index=int(index) if index else None,
            tool_task_id=(task or {}).get("tool_task_id"), accepted_attempt=attempt,
            llm_role=llm_role, **recovery_cells(recovery),
            system_message=payload["system_message"], input_text=payload["prompt"],
            output_text=reply_text(reply), metadata=metadata or None,
        )

    @_never_raises
    def failed_phase(self, *, stage: str, task: Any, payload: Mapping[str, str] | None,
                     reply: Any, rejected_attempts: list, error: str,
                     recovery: Any, llm_role: str) -> None:
        phase, _, index = str(stage).partition(":")
        self._write(
            phase=phase, plan_index=int(index) if index else None,
            tool_task_id=(task or {}).get("tool_task_id"), accepted_attempt=None,
            llm_role=llm_role, **recovery_cells(recovery),
            system_message=(payload or {}).get("system_message"),
            input_text=(payload or {}).get("prompt"),
            output_text=reply_text(reply),
            metadata={"status": "failed", "error": error,
                      "reply_received": reply is not NO_REPLY,
                      "rejected_attempts": rejected_attempts},
        )

    @_never_raises
    def finish(self, *, builds: Any, result: Mapping[str, Any], tracking_box: Any,
               status: Any) -> None:
        cells = project_final(builds=builds, results=result.get("results"),
                              tracking=result.get("tracking"), tracking_box=tracking_box)
        if "tool_id_mismatch" in cells["metadata"]:
            self.writer.note_problem("finish", "tool_id numbering differs from decompose_tool")
            self.writer.mark_incomplete()
        cells["metadata"] = {"status": status, **cells["metadata"]}
        self._write(phase="final_docking", **cells)
        self._commit()

    @_never_raises
    def abort(self, *, error: BaseException, builds: Any, docking: Any, rejections: Any,
              tracking: Any, status: Any) -> None:
        cells = project_aborted(builds=builds, docking=docking,
                                rejections=rejections, tracking=tracking)
        cells["metadata"] = {"status": "aborted", "activation_status": status,
                             "error": f"{type(error).__name__}: {error}"[:2000],
                             **cells["metadata"]}
        self._write(phase="final_docking", **cells)
        self._commit()

    def discard(self) -> None:
        """Suspension or interrupt: Continue replays this activation. Not a drop."""
        if not self.closed:
            self._close_file(delete=True)

    def _commit(self) -> None:
        self._close_file(delete=False)
        path, rows, writer = self.path, self.rows, self.writer
        if self.lane is None:
            writer.commit_file(path, rows)
        else:
            # E7: same commit point and order as Reflection captures.
            self.lane.deferred_effects.append(lambda: writer.commit_file(path, rows))
