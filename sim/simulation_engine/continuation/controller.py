"""Run-level continuation controller binding the durable store to a processor.

One controller per owner session. Responsibilities:

- verify the run manifest (scientific + persistence code fingerprints,
  plugin support) before restore;
- restore the latest committed boundary — a per-element work-unit snapshot
  inside a DP or a DP-barrier snapshot — into a fresh processor;
- carry the partial report accumulators (ticks/steps/element results) in the
  durable cursor so a resumed run assembles byte-identical reports without
  rerunning committed actions;
- wrap role callables with the durable invocation ledger;
- honor pause at work-unit boundaries and before dispatch;
- commit verified DP-barrier snapshots plus backups;
- keep scientific writes epoch-fenced (the store handle is bound to the
  owner session's epoch).

Unsupported plugins or a scientific/persistence code change refuse
continuation (fail closed): release 1 has no in-place migration. Pure UI
files outside the fingerprinted trees do not invalidate state.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Mapping

from simulation_engine.llm.prepared_transport import RouterPreparedTransport
from simulation_engine.shared.report_json import normalize_report_json

from .ledger import InvocationLedger, InvocationScope
from .provider import (
    ProviderSuspension,
    NeedsAttentionError,
    SimulationComplete,
    StateIntegrityError,
    UnsupportedRestoreContractError,
    TransportRetryPolicy,
)
from .snapshot import (export_processor_state, restore_processor_state,
                       export_processor_payload, restore_processor_payload)
from .store import ContinuationStore, encode_key, utc_now_iso

CONTROLLER_VERSION = "simulation_continuation_controller.v2"

_FINGERPRINT_EXCLUDED_DIRS = {"__pycache__", "venv", ".venv"}
# Scientific dependency manifest per the approved plan: the engine tree whose
# executable code can affect simulation semantics. Pure UI surfaces and the
# persistence/control layer are deliberately excluded here and fingerprinted
# separately; executable callbacks hiding inside excluded trees are covered
# by the persistence fingerprint (headless/ + continuation/) and by import
# tests, and UI trees contain no simulation-owned imports.
_SCIENTIFIC_TREE_PARTS = (
    ("runtime",),
    ("sub_agents",),
    ("contracts",),
    ("llm",),
    ("shared",),
    ("spread_modules",),
    ("element_contract_templates",),
)
_UI_TREE_PARTS = (
    ("interface_designs",),
    ("agent_lab",),
    ("agent_lab_dashboard",),
    ("simulation_designer_chatbot",),
)
_PERSISTENCE_TREE_PARTS = (("headless",), ("continuation",))


def _fingerprint_paths(root: Path, prefixes: tuple[tuple[str, ...], ...]) -> str:
    """Hash actual files (dirty changes included), not the git commit."""
    pieces: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in {".py", ".json", ".md"}:
            continue
        relative = path.relative_to(root)
        parts = relative.parts
        if not parts:
            continue
        if parts[:-1] and any(part in _FINGERPRINT_EXCLUDED_DIRS for part in parts[:-1]):
            continue
        included = any(parts[: len(prefix)] == prefix for prefix in prefixes)
        if not included and len(parts) == 1:
            # Package-root modules (e.g. __init__.py) belong to the manifest
            # being built; they are shared glue, not a separate subsystem.
            included = prefixes is _SCIENTIFIC_TREE_PARTS
        if not included:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        pieces.append(f"{relative.as_posix()}:{digest}")
    if prefixes is _SCIENTIFIC_TREE_PARTS:
        pieces.append("python:" + sys.version)
        for distribution in ("numpy", "networkx", "jsonschema", "requests", "filelock", "scipy",
                             "sentence-transformers", "torch", "transformers", "tokenizers", "tiktoken"):
            try:
                version = metadata.version(distribution)
            except metadata.PackageNotFoundError:
                version = "absent"
            pieces.append(distribution + ":" + version)
    return hashlib.sha256("\n".join(pieces).encode("utf-8")).hexdigest()


def scientific_fingerprint(engine_root: str | Path) -> str:
    return _fingerprint_paths(Path(engine_root).resolve(), _SCIENTIFIC_TREE_PARTS)


def persistence_fingerprint(engine_root: str | Path) -> str:
    return _fingerprint_paths(Path(engine_root).resolve(), _PERSISTENCE_TREE_PARTS)


def ui_only_change(engine_root: str | Path, other_engine_root: str | Path) -> bool:
    """True when two engine trees differ only outside the manifest trees."""
    return (
        scientific_fingerprint(engine_root) == scientific_fingerprint(other_engine_root)
        and persistence_fingerprint(engine_root)
        == persistence_fingerprint(other_engine_root)
    )


def code_fingerprint(engine_root: str | Path) -> str:
    """Backwards-compatible alias for the scientific dependency manifest."""
    return scientific_fingerprint(engine_root)


class ContinuationController:
    """Owns one continuation store for one owner session."""

    def __init__(
        self,
        store: ContinuationStore,
        *,
        lineage_id: str,
        engine_root: str | Path,
        pause_probe: Callable[[], bool] | None = None,
        transport_policy: TransportRetryPolicy | None = None,
        backup_per_barrier: bool = True,
        worker_identity: Mapping[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.lineage_id = lineage_id
        self.engine_root = Path(engine_root).resolve()
        self.pause_probe = pause_probe
        self.transport_policy = transport_policy or TransportRetryPolicy()
        self.backup_per_barrier = backup_per_barrier
        self.worker_identity = dict(worker_identity or {})
        self._ledger: InvocationLedger | None = None
        self._processor: Any = None
        self._generator_behaviour_restored = None
        self._generator_behaviour_pre_feature = False
        # Each live execution context (parallel structure lanes run in their
        # own threads) keeps its own invocation-scope stack.
        self._scope_stack_var: contextvars.ContextVar[tuple[Any, ...]] = contextvars.ContextVar(
            f"continuation_scope_stack_{id(self)}", default=()
        )
        # Set while a structure section runs. Inside a section no boundary is
        # committed: recovery restarts at the section-entry boundary and the
        # ledger replays accepted provider stages with zero calls.
        self._active_section: dict[str, Any] | None = None
        # Durable cursor state (exported into every boundary snapshot).
        self._completed_dps: list[int] = []
        self._decision_points_report: dict[int, dict[str, Any]] = {}
        self._resumed_from: int | None = None
        self._active_dp: int | None = None
        self._ticks_report: dict[int, dict[str, Any]] = {}
        self._active_tick: int | None = None
        self._steps_report: dict[str, dict[str, Any]] = {}
        self._enriched_failures: list[dict[str, Any]] = []
        self._active_step: dict[str, Any] | None = None
        self._element_results: dict[str, dict[str, Any]] = {}
        self._element_failures: list[dict[str, Any]] = []
        self._element_tools_allowed = 0
        self._element_tools_rejected = 0
        self._next_element_ordinal = 1
        self._phase_results: dict[str, Any] = {}
        self._cycle_targets: list[Any] | None = None

    # ------------------------------------------------------------------ run

    def verify_support(self, processor: Any) -> None:
        """Refuse unsupported plugins and code drift before any execution."""
        if not (self.engine_root / "runtime").is_dir():
            raise StateIntegrityError("Scientific source root is missing; refusing an empty fingerprint")
        if getattr(processor, "_plugins", None):
            raise UnsupportedRestoreContractError(
                "Continuation release 1 supports built-in internal simulation "
                "tools only; registered plugins lack tested state export/import "
                "and effect contracts"
            )
        # The same contracts apply to the outer plan and to every structure's
        # local regular steps and conditional stages.
        structure_plan = getattr(processor, "structure_plan", None)
        structures = dict(getattr(structure_plan, "structures", None) or {})
        regular_steps = [("outer plan", step) for step in getattr(processor, "execution_plan", ())]
        regular_steps += [(f"structure {sid!r}", step)
                          for sid, definition in structures.items()
                          for step in definition.execution_plan]
        for location, step in regular_steps:
            if step.get("type") == "plugin" or (
                step.get("type") == "element_cycle"
                and step.get("action", "dock_and_send") != "dock_and_send"
            ):
                raise UnsupportedRestoreContractError(
                    "Continuation supports built-in dock_and_send element actions; "
                    "custom methods/plugins need explicit state and effect contracts "
                    f"({location}, step {step.get('step_id')!r}, action {step.get('action')!r})"
                )
        schedulers = [("outer plan", getattr(processor, "conditional_scheduler", None))]
        schedulers += [(f"structure {sid!r}", scheduler)
                       for sid, scheduler in (getattr(structure_plan, "schedulers", None) or {}).items()]
        for location, scheduler in schedulers:
            for flow in getattr(scheduler, "flows", ()):
                if any(stage.action != "dock_and_send" for stage in flow.stages):
                    raise UnsupportedRestoreContractError(
                        "Custom conditional actions have no supported continuation contract "
                        f"({location}, flow {getattr(flow, 'flow_id', None)!r})"
                    )
        frozen_format = getattr(processor,'_step_0_plan',{}).get('run_config',{}).get('checkpoint_format','full_v2')
        if frozen_format != self.store.checkpoint_format:
            raise StateIntegrityError('Frozen checkpoint format differs from continuation storage')
        if frozen_format == 'chunked_v2':
            self.store.set_manifest({
                'embedding_artifact_format': 'embedding_matrix.v1',
                'embedding_parser_version': 'embedding_parser.v1',
                'processor_snapshot_version': 'simulation_processor_snapshot.v3',
                'retrieval_registry_version': 'pathway_retrieval_registry.v2',
            })
        self.store.set_manifest(
            {
                "scientific_code_fingerprint": scientific_fingerprint(self.engine_root),
                "persistence_code_fingerprint": persistence_fingerprint(self.engine_root),
                "controller_version": CONTROLLER_VERSION,
                "strict_summary_policy": True,
                "lineage_id": self.lineage_id,
                "run_id": processor.run_id,
                "tokenizer_policy": self._tokenizer_policy(processor),
                "checkpoint_format": frozen_format,
            }
        )
        self.store.initialize_lineage(self.lineage_id, processor.run_id)

    @staticmethod
    def _tokenizer_policy(processor: Any) -> dict[str, str]:
        from simulation_engine.sub_agents.agent_memory import _token_encoder
        module = sys.modules.get(type(processor).__module__)
        runtime_factory = getattr(module, "_token_encoder", None)
        runtime_encoder = runtime_factory() if callable(runtime_factory) else None
        memory_encoder = _token_encoder()
        return {"runtime": getattr(runtime_encoder, "name", "fallback_chars_div4.v1"),
                "memory": getattr(memory_encoder, "name", "fallback_chars_div4.v1")}

    def restore_or_start(self, processor: Any) -> dict[str, Any]:
        """Restore the latest committed boundary; return the start plan.

        Called after processor materialization so restored state has live
        subsystems to install into. No provider dispatch and no scientific
        effect happens before this point: materialization only builds
        structures, and this restore overwrites every mutable subsystem.
        """
        self._processor = processor
        latest = self._latest_boundary_snapshot()
        if latest is not None:
            cursor = latest.pop("cursor")
            active_dp, next_dp = cursor.get("active_dp"), cursor.get("next_dp", 1)
            del cursor
            if "payload" in latest:
                restore_processor_payload(processor, latest.pop("payload"), owned=True)
                latest.pop("embedding_arrays", None)
            else:
                restore_processor_state(processor, latest.pop("state"))
            # A crash can occur after the DP snapshot commit but before its
            # backup. Re-establish that barrier before any next-DP operation.
            if latest["kind"] == "dp_barrier" and self.backup_per_barrier:
                self.create_backup()
            self.store.record_control(
                "restore",
                {
                    "snapshot_id": latest["snapshot_id"],
                    "kind": latest["kind"],
                    "active_dp": active_dp,
                    "next_dp": next_dp,
                    "world_revision": latest["world_revision"],
                },
            )
            if self._active_dp is None:
                start_dp = int(next_dp)
                if start_dp > processor.decision_points:
                    return self.export_run_cursor()
                self._resumed_from = start_dp
            else:
                self._resumed_from = self._active_dp
        self._apply_strict_policies(processor)
        if latest is None:
            self.checkpoint("initialized")
        return self.export_run_cursor()

    def _latest_boundary_snapshot(self) -> dict[str, Any] | None:
        """Latest committed boundary of any kind, by commit sequence.

        Work-unit snapshots inside a DP take precedence over their DP barrier
        because they commit later; resume continues at the exact next element
        instead of replaying the DP.
        """
        records = [record for record in self.store.latest_snapshots()
                   if record['kind'] in ('dp_barrier','work_unit')]
        if not records:
            return None
        newest = max(records,key=lambda record:record['commit_sequence'])
        restored = self.store.restore_snapshot(newest['snapshot_id'])
        if restored is None or restored['world_revision'] != newest['world_revision']:
            raise StateIntegrityError('Selected checkpoint changed before restore')
        return restored

    def _apply_strict_policies(self, processor: Any) -> None:
        for element_obj in processor.elements.values():
            registry = getattr(element_obj, "pathway_retrieval_registry", None)
            if registry is not None:
                registry.continuation_ledger = self.ledger
            memory_obj = getattr(element_obj, "memory_obj", None)
            if memory_obj is not None and hasattr(memory_obj, "strict_finalization_policy"):
                memory_obj.strict_finalization_policy = True
            builder = getattr(element_obj, "build_memory_system", None)
            if callable(builder):
                try:
                    memory_obj = builder()
                except Exception:
                    memory_obj = None
                if memory_obj is not None and hasattr(memory_obj, "strict_finalization_policy"):
                    memory_obj.strict_finalization_policy = True

    def complete_run(self, processor: Any, run_report: Mapping[str, Any]) -> None:
        """Record full-computation evidence after a verified run report."""
        self.store.record_control(
            "computation_complete",
            {
                "run_id": processor.run_id,
                "status": run_report.get("status"),
                "decision_points": processor.decision_points,
            },
        )
        self.store.progress_set(
            "computation_complete", {"completed_at": utc_now_iso()}
        )

    def has_snapshot(self) -> bool:
        return any(row["kind"] in ("dp_barrier", "work_unit") for row in self.store.latest_snapshots())

    @property
    def _scope_stack(self) -> tuple[Any, ...]:
        return self._scope_stack_var.get()

    @property
    def in_structure_section(self) -> bool:
        return self._active_section is not None

    def checkpoint(self, name: str) -> None:
        if self._active_section is not None:
            self.check_pause_point(name)
            return
        self._save_boundary("boundary:" + name,kind="work_unit")

    # ------------------------------------------------- structure sections

    def begin_structure_section(
        self, *, dp: int, tick: int, step_index: int, step_id: str, section_key: str,
    ) -> dict[str, Any]:
        """Commit the section-entry boundary (once) and enter section mode."""
        resuming = (
            self._active_dp == int(dp)
            and self._active_tick == int(tick)
            and (self._active_step or {}).get("structure_section") == section_key
        )
        self._active_dp = int(dp)
        self._active_tick = int(tick)
        self._active_step = {
            "index": int(step_index),
            "step_id": str(step_id),
            "structure_section": section_key,
        }
        self._element_results = {}
        self._element_failures = []
        self._element_tools_allowed = 0
        self._element_tools_rejected = 0
        self._next_element_ordinal = 1
        if not resuming:
            self.check_pause_point(f"section_entry:{section_key}")
            self._save_boundary(f"section_entry:{section_key}", kind="work_unit")
        self._active_section = {"section_key": section_key, "resuming": resuming}
        return {"resuming": resuming}

    def end_structure_section(self) -> None:
        self._active_section = None

    def structure_turns(self, section_key: str) -> list[str]:
        """Recorded engine-turn grants for one section visit, by sequence."""
        by_seq: dict[int, str] = {}
        for record in self.store.control_records("structure_turn"):
            payload = record.get("payload") or {}
            if payload.get("section_key") != section_key:
                continue
            by_seq.setdefault(int(payload["seq"]), str(payload["structure_id"]))
        ordered: list[str] = []
        for seq in sorted(by_seq):
            if seq != len(ordered):
                break
            ordered.append(by_seq[seq])
        return ordered

    def record_structure_turn(self, section_key: str, seq: int, structure_id: str) -> None:
        self.store.record_control(
            "structure_turn",
            {"section_key": section_key, "seq": int(seq), "structure_id": str(structure_id)},
        )

    def _save_boundary(self,snapshot_id: str,*,kind: str,work_unit=None) -> None:
        writer = getattr(self._processor, "generator_behaviour", None)
        if writer is not None:
            writer.sync_for_checkpoint()
        if self.store.checkpoint_format in ('chunked_v1', 'chunked_v2'):
            payload = export_processor_payload(self._processor,streaming=True, artifacts=self.store.embeddings)
            self.store.save_snapshot(snapshot_id,kind=kind,state_payload=payload,work_unit=work_unit)
        else:
            self.store.save_snapshot(snapshot_id,kind=kind,cursor=self.export_run_cursor(),
                                     state_envelope=export_processor_state(self._processor),work_unit=work_unit)

    def run_phase(self, key: str, function: Callable[[], Any]) -> Any:
        if self._active_section is not None:
            self.check_pause_point(key)
            return function()
        if key in self._phase_results:
            return self._phase_results[key]
        self.check_pause_point(key)
        result = function()
        if key.endswith(":summaries") and result.get("degraded"):
            raise NeedsAttentionError("summary_policy", "Decision-point Memory finalization is incomplete")
        self._phase_results[key] = result
        self.checkpoint(key)
        return result

    # ------------------------------------------------------------ llm wrap

    @property
    def ledger(self) -> InvocationLedger:
        if self._ledger is None:
            self._ledger = InvocationLedger(
                self.store,
                lineage_id=self.lineage_id,
                transport_policy=self.transport_policy,
                pause_probe=self.pause_probe,
            )
        return self._ledger

    def wrap_role(self, role: str, base_callable: Callable[..., Any]) -> Callable[..., Any]:
        transport = getattr(base_callable, "continuation_transport", None)
        if transport is None:
            provider_client = getattr(base_callable, "provider_client", None)
            provider_name = getattr(base_callable, "provider_name", None)
            if provider_client is None or provider_name is None:
                raise UnsupportedRestoreContractError(
                    f"Role {role!r} has no provider client or recorded transport; "
                    "resumable runs require router-materialized LLM roles"
                )
            transport = RouterPreparedTransport(provider_client, str(provider_name))
        return self.ledger.wrap(role, base_callable, transport)

    # ---------------------------------------------------------- work units

    def check_pause_point(self, reason: str) -> None:
        if self.pause_probe is not None and self.pause_probe():
            raise ProviderSuspension("paused", {"reason": reason})

    def enter_work_unit(
        self,
        *,
        dp: int,
        tick: int,
        step_index: int,
        step_id: str,
        element_type: str,
        element_id: Any,
        ordinal: int,
        ancestry: tuple[str, ...] = (),
        commit_on_exit: bool = True,
    ) -> dict[str, Any]:
        """Pause check + invocation scope push around one element work unit.

        The returned token must be passed to :meth:`exit_work_unit` on normal
        completion (success or captured element failure). A suspension or
        propagated exception skips the exit: the work unit is not committed
        and resume returns to the last committed boundary.
        """
        self.check_pause_point(
            f"work_unit_boundary:dp{dp}:tick{tick}:element_{element_id}"
        )
        stack_now = self._scope_stack_var.get()
        parent = stack_now[-1] if stack_now else None
        if parent is not None:
            ancestry = parent.ancestry + (self.work_unit_id(parent.dp, parent.tick, parent.step_index,
                                                           parent.element_type, parent.element_id),) + ancestry
        scope = InvocationScope(
            dp=dp,
            tick=tick,
            step_index=step_index,
            step_id=step_id,
            element_type=element_type,
            element_id=element_id,
            ancestry=ancestry,
        )
        self._scope_stack_var.set(stack_now + (scope,))
        from .ledger import _invocation_scope

        stack = _invocation_scope.get() or ()
        _invocation_scope.set(stack + (scope,))
        return {
            "dp": dp,
            "tick": tick,
            "step_index": step_index,
            "step_id": step_id,
            "element_type": element_type,
            "element_id": element_id,
            "ordinal": ordinal,
            "ancestry": ancestry,
            "commit_on_exit": commit_on_exit,
        }

    def record_element_result(
        self,
        *,
        dp: int,
        tick: int,
        step_index: int,
        element_id: Any,
        result: Any,
        failures: list[dict[str, Any]],
        tools_allowed: int,
        tools_rejected: int,
        ordinal: int,
    ) -> None:
        """Absorb one completed element into the durable cursor.

        Inside a structure section this is a no-op: the section is recorded
        as one outer step once every participant reached the join.

        Report fragments are stored through the engine's canonical report
        boundary so restored accumulators assemble the exact same report as
        an uninterrupted run (typed tuple keys normalize identically).
        """
        if self._active_section is not None:
            return
        self._active_dp = int(dp)
        self._active_tick = int(tick)
        self._active_step = {"index": int(step_index), "ordinal": int(ordinal) + 1}
        # Typed element-id key: [type_name, value] survives JSON exactly, so
        # int 1 and str "1" never collide and restore rebuilds the id.
        key = json.dumps([type(element_id).__name__, encode_key(element_id)])
        self._element_results[key] = normalize_report_json(result)
        self._element_failures = normalize_report_json(list(failures))
        self._element_tools_allowed = int(tools_allowed)
        self._element_tools_rejected = int(tools_rejected)
        self._next_element_ordinal = int(ordinal) + 1

    def exit_work_unit(self, token: Mapping[str, Any]) -> None:
        """Pop the invocation scope and commit the completed work unit.

        The commit is a full typed state snapshot plus the durable cursor:
        resume restores this exact boundary and continues at the next
        element. Committed actions are never rerun.
        """
        stack_now = self._scope_stack_var.get()
        scope = stack_now[-1] if stack_now else None
        if stack_now:
            self._scope_stack_var.set(stack_now[:-1])
        from .ledger import _invocation_scope

        stack = _invocation_scope.get() or ()
        if stack and stack[-1] is scope:
            _invocation_scope.set(stack[:-1])
        if not token.get("commit_on_exit", True) or self._active_section is not None:
            return
        dp = int(token["dp"])
        tick = int(token["tick"])
        step_index = int(token["step_index"])
        work_unit_id = self.work_unit_id(
            dp, tick, step_index, str(token["element_type"]), token["element_id"]
        )
        self._save_boundary(
            f"work_unit:{work_unit_id}", kind="work_unit",
            work_unit={"work_unit_id": work_unit_id, "dp": dp, "tick": tick,
                       "step_index": step_index, "element_type": str(token["element_type"]),
                       "element_id": token["element_id"], "ordinal": int(token["ordinal"])},
        )

    @staticmethod
    def work_unit_id(
        dp: int,
        tick: int,
        step_index: int,
        element_type: str,
        element_id: Any,
    ) -> str:
        element_key = json.dumps([type(element_id).__name__, encode_key(element_id)])
        raw = f"{dp}|{tick}|{step_index}|{element_type}|{element_key}"
        return "wu_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:40]

    def top_level_step_passed(self, dp: int, tick: int, step_index: int) -> bool:
        """Whether the restored cursor is already past one top-level step of ``dp``.

        Read-only; meaningful at DP start, before :meth:`begin_decision_point`.
        The cursor's step ``index`` is the step to resume at (a step still in
        progress, including a structure section that will replay).
        """
        if self._active_dp != int(dp) or self._active_tick is None:
            return False
        active_tick = int(self._active_tick)
        if int(tick) != active_tick:
            return int(tick) < active_tick
        index = (self._active_step or {}).get("index")
        return index is not None and int(step_index) < int(index)

    # ------------------------------------------------- partial accumulators

    def begin_decision_point(self, dp: int) -> dict[str, Any]:
        """Partial tick accumulators for a resumed in-progress DP."""
        if self._active_dp == int(dp):
            return {
                "resume_from_tick": (self._active_tick or 1),
                "ticks_report": dict(self._ticks_report),
            }
        self._active_dp = int(dp)
        self._active_tick = None
        self._ticks_report = {}
        return {"resume_from_tick": 1, "ticks_report": {}}

    def record_tick_result(self, dp: int, tick: int, tick_report: Mapping[str, Any]) -> None:
        self._active_dp = int(dp)
        self._active_tick = int(tick) + 1
        self._ticks_report[int(tick)] = normalize_report_json(dict(tick_report))
        # The tick boundary closes the tick's step accumulators.
        self._steps_report = {}
        self._active_step = None
        self._enriched_failures = []
        self._element_results = {}
        self._element_failures = []
        self._element_tools_allowed = 0
        self._element_tools_rejected = 0
        self._next_element_ordinal = 1

    def begin_tick(self, dp: int, tick: int) -> dict[str, Any]:
        """Partial step accumulators for a resumed in-progress tick."""
        if self._active_dp == int(dp) and self._active_tick == int(tick):
            resume_index = int((self._active_step or {}).get("index") or 1)
            return {
                "resume_from_step_index": resume_index,
                "steps_report": dict(self._steps_report),
                "enriched_failures": list(self._enriched_failures),
            }
        self._active_tick = int(tick)
        self._steps_report = {}
        self._active_step = None
        self._enriched_failures = []
        return {
            "resume_from_step_index": 1,
            "steps_report": {},
            "enriched_failures": [],
        }

    def record_step_result(
        self,
        dp: int,
        tick: int,
        step_id: str,
        step_index: int,
        step_result: Mapping[str, Any],
        *,
        enriched_failures: list[dict[str, Any]] | None = None,
    ) -> None:
        self._active_dp = int(dp)
        self._active_tick = int(tick)
        self._active_step = {"index": int(step_index) + 1, "step_id": str(step_id)}
        self._steps_report[str(step_id)] = normalize_report_json(dict(step_result))
        self._enriched_failures = normalize_report_json(list(enriched_failures or []))
        self._cycle_targets = None
        self._element_results = {}
        self._element_failures = []
        self._element_tools_allowed = 0
        self._element_tools_rejected = 0
        self._next_element_ordinal = 1

    def begin_element_cycle(self, dp: int, tick: int, step_index: int) -> dict[str, Any]:
        """Partial element accumulators for a resumed in-progress step."""
        if self._active_section is not None:
            return {
                "resume_from_element_ordinal": 1,
                "element_results": {},
                "element_failures": [],
                "tools_allowed": 0,
                "tools_rejected": 0,
            }
        if (
            self._active_dp == int(dp)
            and self._active_tick == int(tick)
            and (self._active_step or {}).get("index") == int(step_index)
        ):
            return {
                "resume_from_element_ordinal": int(self._next_element_ordinal),
                "element_results": dict(self._element_results),
                "element_failures": list(self._element_failures),
                "tools_allowed": int(self._element_tools_allowed),
                "tools_rejected": int(self._element_tools_rejected),
            }
        self._element_results = {}
        self._element_failures = []
        self._element_tools_allowed = 0
        self._element_tools_rejected = 0
        self._next_element_ordinal = 1
        return {
            "resume_from_element_ordinal": 1,
            "element_results": {},
            "element_failures": [],
            "tools_allowed": 0,
            "tools_rejected": 0,
        }

    # ------------------------------------------------------------ barriers

    def commit_dp_barrier(
        self,
        dp: int,
        processor: Any,
        decision_points_report: Mapping[int, Mapping[str, Any]],
    ) -> None:
        """Commit one verified DP-barrier snapshot (and backup) before dp+1."""
        self._processor = processor
        self._decision_points_report = {
            int(key): dict(value) for key, value in decision_points_report.items()
        }
        self._completed_dps = sorted(self._decision_points_report)
        # The DP is closed: drop its partial accumulators from the cursor.
        self._active_dp = None
        self._active_tick = None
        self._active_step = None
        self._ticks_report = {}
        self._steps_report = {}
        self._element_results = {}
        self._element_failures = []
        self._element_tools_allowed = 0
        self._element_tools_rejected = 0
        self._next_element_ordinal = 1
        snapshot_id = f"dp_barrier:{int(dp)}"
        self._save_boundary(snapshot_id,kind="dp_barrier")
        self.store.record_control(
            "dp_barrier",
            {
                "dp": int(dp),
                "snapshot_id": snapshot_id,
                "world_revision": self.store.world_revision(),
            },
        )
        if self.backup_per_barrier:
            self.create_backup()

    def create_backup(self) -> None:
        try:
            self.store.create_verified_backup(self.backup_dir())
        except OSError as exc:
            raise NeedsAttentionError("config_error", f"Checkpoint backup could not be saved: {exc}",
                                      {"operation": "checkpoint_backup"}) from exc

    def backup_dir(self) -> Path:
        return self.store.path.parent / "backups"

    def note_snapshot_restored(self, payload: Mapping[str, Any]) -> None:
        """Called by snapshot.restore_processor_state with the decoded payload."""

    # -------------------------------------------------------------- cursor

    def export_run_cursor(self) -> dict[str, Any]:
        cursor = {
            "controller_version": CONTROLLER_VERSION,
            "completed_dps": list(self._completed_dps),
            "decision_points_report": {
                str(key): value
                for key, value in self._decision_points_report.items()
            },
            "next_dp": (int(self._completed_dps[-1]) + 1) if self._completed_dps else 1,
            "resumed_from": self._resumed_from,
            "active_dp": self._active_dp,
            "active_tick": self._active_tick,
            "active_step": self._active_step,
            "ticks_report": {
                str(key): value for key, value in self._ticks_report.items()
            },
            "steps_report": {
                str(key): value for key, value in self._steps_report.items()
            },
            "enriched_failures": list(self._enriched_failures),
            "element_results": dict(self._element_results),
            "element_failures": list(self._element_failures),
            "element_tools_allowed": int(self._element_tools_allowed),
            "element_tools_rejected": int(self._element_tools_rejected),
            "next_element_ordinal": int(self._next_element_ordinal),
            "phase_results": dict(self._phase_results),
            "cycle_targets": self._cycle_targets,
        }
        writer = getattr(self._processor, "generator_behaviour", None)
        cursor["generator_behaviour"] = writer.checkpoint_state() if writer is not None else None
        return cursor

    def import_run_cursor(self, cursor: Mapping[str, Any]) -> None:
        report = cursor.get("decision_points_report") or {}
        self._decision_points_report = {
            int(key): dict(value) for key, value in report.items()
        }
        self._completed_dps = list(cursor.get("completed_dps") or [])
        self._resumed_from = cursor.get("resumed_from")
        self._active_dp = cursor.get("active_dp")
        self._active_tick = cursor.get("active_tick")
        self._active_step = cursor.get("active_step")
        ticks = cursor.get("ticks_report") or {}
        self._ticks_report = {
            int(key): dict(value) for key, value in ticks.items()
        }
        steps = cursor.get("steps_report") or {}
        self._steps_report = {
            str(key): dict(value) for key, value in steps.items()
        }
        self._enriched_failures = list(cursor.get("enriched_failures") or [])
        self._element_results = dict(cursor.get("element_results") or {})
        self._element_failures = list(cursor.get("element_failures") or [])
        self._element_tools_allowed = int(cursor.get("element_tools_allowed") or 0)
        self._element_tools_rejected = int(cursor.get("element_tools_rejected") or 0)
        self._next_element_ordinal = int(cursor.get("next_element_ordinal") or 1)
        self._phase_results = dict(cursor.get("phase_results") or {})
        self._cycle_targets = cursor.get("cycle_targets")

        if "generator_behaviour" in cursor:
            self._generator_behaviour_restored = cursor.get("generator_behaviour")
            self._generator_behaviour_pre_feature = False
        else:
            self._generator_behaviour_restored = None
            self._generator_behaviour_pre_feature = True

    def generator_behaviour_restore(self):
        return self._generator_behaviour_restored, self._generator_behaviour_pre_feature

    # ------------------------------------------------------------ fencing

    def verify_launch_intent(self, worker_instance_id: str) -> None:
        """A stale unregistered child must exit before scientific work.

        The launcher persists its launch intent before spawn; a worker whose
        intent is not the latest recorded launch (superseded by Continue or
        Cancel) may not execute.
        """
        intents = [
            record
            for record in self.store.control_records("launch_intent")
        ]
        if not intents:
            raise StateIntegrityError(
                "No persisted launch intent exists for this continuation store"
            )
        latest = intents[-1]["payload"]
        if str(latest.get("worker_instance_id")) != str(worker_instance_id):
            raise StateIntegrityError(
                "Launch intent was revoked: a newer launch superseded this worker"
            )

    def register_worker(self, identity: Mapping[str, Any]) -> int:
        """Register identity against the current epoch before scientific work."""
        self.store.record_control(
            "worker_registered",
            dict(identity),
        )
        return self.store.epoch()

    def begin_owner_session(self) -> int:
        session = {
            "session_id": f"session_{utc_now_iso()}_{self.store.epoch() + 1}",
            **self.worker_identity,
        }
        self.store.begin_owner_session(session)
        epoch = self.store.epoch()
        # All subsequent writes from this session are epoch-fenced.
        self.store.bind_epoch(epoch)
        return epoch

    def end_owner_session(self, *, reason: str) -> None:
        session = self.store.owner_session()
        if session is None:
            return
        # Admin release path: the session identity is validated in the store.
        self.store.end_owner_session(str(session.get("session_id")), reason=reason)

    def suspension(self, exc: ProviderSuspension) -> None:
        """Record a committed suspension point for control/UI surfaces."""
        self.store.record_control(
            "suspension",
            {"kind": exc.kind, **exc.detail},
        )


__all__ = [
    "CONTROLLER_VERSION",
    "ContinuationController",
    "code_fingerprint",
    "persistence_fingerprint",
    "scientific_fingerprint",
    "ui_only_change",
]
