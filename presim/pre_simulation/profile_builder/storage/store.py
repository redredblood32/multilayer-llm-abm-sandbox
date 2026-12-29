"""
store.py — Persistence Layer
==============================

Purpose:
    FileStore saves each run's profiles, fit metrics and configuration in
    a directory named for the run ID. It stores checkpoints and the agent
    cache in separate directories under the same root.

What Gets Saved:

    Per-run data (saved at run completion):
        - Run metadata: run ID, timestamp, config snapshot, termination reason,
          which stage produced the final result, total steps, total LLM calls,
          wall-clock time.
        - Final profiles: the N Profile objects (path + narrative) from
          state.stage1_output.profiles.
        - Fit metrics: final E∞, E1, E(c), per-variable breakdown of
          realised vs target proportions.
        - Surplus pool: if Stage 2 ran, the full pool before MMR selection.
        - Pruning log: the list of infeasibility rules discovered during the run.

    Cross-run data (survives between runs):
        - Agent cache: the viability cache from agent.py — persisted so
          repeated experiments don't re-evaluate known paths. Keyed by
          frozen path tuples, stores full EvalResult (verdict + profile/rule).

    Mid-run data (for crash recovery):
        - Checkpoints: periodic snapshots of the full State object plus
          the current agent cache. Allows resuming from the last checkpoint
          instead of restarting from scratch.

Key Functions:
    - save_run(state) → run_id
        Persist a complete run. Extracts stage1_output, config snapshot,
        and run metadata from state. Returns a unique run ID.
    - load_run(run_id) → RunResult
        Retrieve a past run's results for display or analysis.
    - save_checkpoint(state, agent_cache, step) → None
        Mid-run snapshot for crash recovery. Called periodically by
        the orchestrator (e.g. every 50 steps).
    - load_checkpoint(run_id) → (State, cache_dict) | None
        Resume from the last checkpoint. Returns None if no checkpoint exists.
    - save_cache(cache_dict, filepath) → None
        Persist the agent's viability cache to disk.
    - load_cache(filepath) → cache_dict
        Restore cache from a previous run.
    - list_runs() → list[RunSummary]
        For the UI to display run history.
    - export_profiles(run_id, format) → filepath
        Export final profiles as CSV, JSON, or Excel.

Checkpointing Strategy:
    Save a checkpoint every C steps (configurable, e.g. every 50).
    A checkpoint contains: the serialised State object, the agent cache,
    and the step number. On crash, the orchestrator calls load_checkpoint()
    and resumes from the last saved step. This matters because long runs
    with many LLM calls are expensive to repeat.

Design Rules:
    - This module owns serialisation format decisions (JSON, pickle, etc.).
      No other module serialises data to disk.
    - State objects must be serialisable via snapshot() or a custom encoder.
      Large objects (alive set, weight arrays) may need special handling.
    - The cache is the agent's property — store just moves it to/from disk.
      Store never reads cache contents or makes decisions based on them.
    - Run IDs should be timestamp-based or UUID for uniqueness.

Dependencies:
    - state.py (reads State and Stage1Output for serialisation)
    - config.py (reads Config for snapshot inclusion in saved runs)

Called By:
    - The run orchestrator saves checkpoints and completed runs.
    - agent.py (load/save viability cache at run boundaries)
    - ui.py (list_runs, load_run, export_profiles for display)
"""
 

from __future__ import annotations

import csv
import copy
import json
import shutil
import uuid
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from shared_json_io import (
    CompressionError,
    JsonNotFoundError,
    atomic_write_json,
    atomic_write_json_gzip,
    load_json as load_stored_json,
    resolve_json_path,
)

from pre_simulation.profile_builder.storage.stage1_results import (
    candidate_records, candidate_csv_rows, pool_payload,
)
from pre_simulation.profile_builder.agents.builder_payload import (
    decode_builder_profiles_array,
    validate_builder_profile_payload,
)
from pre_simulation.profile_builder.domain.pruning_rule_validation import (
    validate_persisted_rule_shape,
)
from pre_simulation.profile_builder.storage.final_result_quality_testing_module import (
    build_stage1_mmr_comparison_rows,
    build_stage1_target_fit_rows,
)
from pre_simulation.profile_builder.storage.profile_builder_report import (
    REPORT_FILENAME,
    generate_profile_builder_report,
)

from pre_simulation.shared.contracts.end_to_end_contract import (
    agent_grounding_profile_builder_path,
    agents_profile_builder_to_network_builder_path,
    ensure_run_layout,
    profile_builder_stage_paths,
    profiles_profile_builder_to_memory_pathway_path,
)
from pre_simulation.shared.contracts.agent_grounding_contract import (
    build_agent_grounding_manifest,
    normalize_agent_type,
    write_agent_grounding_manifest,
)

UTC = timezone.utc
CHECKPOINT_SCHEMA_VERSION = 3

@dataclass(frozen=True)
class RunSummary:
    run_id: str
    saved_at: str
    source: str | None
    termination_reason: str | None
    total_steps: int
    total_llm_calls: int
    total_builder_calls: int
    profile_count: int
    filepath: str


class FileStore:
    """
    JSON storage backend.

    Public API expected by the rest of the system:
        - save_run(state) -> run_id
        - load_run(run_id) -> dict
        - save_checkpoint(state, agent_cache, step) -> None
        - load_checkpoint(run_id) -> tuple[state, cache_dict] | None
        - save_cache(cache_dict, filepath=None) -> Path
        - load_cache(filepath=None) -> dict
        - list_runs() -> list[RunSummary]
        - export_profiles(run_id, format) -> str
    """

    def __init__(
        self,
        root_dir: str | Path = "outputs",
        cache_filename: str = "eval_cache.json",
    ) -> None:
        self.root_dir = Path(root_dir)
        self.runs_dir = self.root_dir / "runs"
        self.checkpoints_dir = self.root_dir / "checkpoints"
        self.cache_dir = self.root_dir / "cache"
        self.default_cache_path = self.cache_dir / cache_filename

        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Final run persistence
    # ------------------------------------------------------------------

    def save_run(self, state: Any) -> str:
        """
        Persist a completed run to disk.

        Expects:
            - state.config
            - state.stage1_output
            - state.termination_reason
            - state.t or stage1_output.total_steps
        """
        stage1_output = self._require_attr(state, "stage1_output")
        if stage1_output is None:
            raise ValueError("Cannot save run: state.stage1_output is None.")

        run_id = self._ensure_run_id(state)
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        config = self._require_attr(state, "config")
        saved_at = self._utc_now()

        profiles = list(self._get_attr(stage1_output, "profiles", default=[]))
        surplus_pool = self._get_attr(stage1_output, "surplus_pool", default=None)
        original_pool = self._get_attr(state, "stage1_pool", default=None)
        mmr_pool = original_pool if original_pool is not None else surplus_pool
        fit_metrics = self._get_attr(stage1_output, "fit_metrics", default=None)
        stage2_progress_history = list(
            self._get_attr(stage1_output, "stage2_progress_history", default=[]) or []
        )
        mmr_triggered = bool(stage2_progress_history) or (
            self._get_attr(stage1_output, "source", default=None) == "stage2_mmr"
        )
        mmr_selection_steps = (
            sum(1 for snapshot in stage2_progress_history if snapshot.get("event") == "selection")
            if stage2_progress_history
            else None
        )

        payload = {
            "run_id": run_id,
            **self._stage1_analysis_fields(state),
            "batch_run_id": self._get_attr(state, "batch_run_id", default=None),
            "order_id": self._get_attr(state, "order_id", default=None),
            "agent_type": self._get_attr(state, "agent_type", default=None),
            "saved_at": saved_at,
            "termination_reason": self._get_attr(state, "termination_reason", default=None),
            "terminated": bool(self._get_attr(state, "terminated", default=False)),
            "source": self._get_attr(stage1_output, "source", default=None),
            "config": self._to_jsonable(config),
            "fit_metrics": self._to_jsonable(fit_metrics),
            "marginal_breakdown": self._build_marginal_breakdown(
                profiles=profiles,
                config=config,
            ),
            "profiles": [self._serialise_profile(p) for p in profiles],
            "surplus_pool": (
                [self._serialise_profile(p) for p in surplus_pool]
                if surplus_pool is not None
                else None
            ),
            "stage2_progress_history": (
                [self._to_jsonable(snapshot) for snapshot in stage2_progress_history]
                if stage2_progress_history
                else None
            ),
            "pruning_log": self._to_jsonable(
                self._get_attr(stage1_output, "pruning_log", default=[])
            ),
            "metadata": {
                "total_steps": int(
                    self._get_attr(
                        stage1_output,
                        "total_steps",
                        default=self._get_attr(state, "t", default=0),
                    )
                ),
                "total_llm_calls": int(
                    self._get_attr(stage1_output, "total_llm_calls", default=0)
                ),
                "total_builder_calls": int(
                    self._get_attr(stage1_output, "total_builder_calls", default=0)
                ),
                "accepted_count_end_of_stage1": int(
                    self._get_attr(state, "Mt", default=len(self._get_attr(state, "Gt", default=[])))
                ),
                "alive_set_size_end": self._alive_space_size(state),
                "needs_mmr_at_save_time": bool(self._get_attr(state, "needs_mmr", default=False)),
                "mmr_triggered": mmr_triggered,
                "mmr_pool_size": len(mmr_pool) if mmr_pool is not None and mmr_triggered else None,
                "mmr_selection_steps": mmr_selection_steps,
            },
            "state_snapshot": self._make_state_snapshot(state),
        }

        summary = {
            "run_id": run_id,
            "saved_at": saved_at,
            "source": payload["source"],
            "termination_reason": payload["termination_reason"],
            "total_steps": payload["metadata"]["total_steps"],
            "total_llm_calls": payload["metadata"]["total_llm_calls"],
            "total_builder_calls": payload["metadata"]["total_builder_calls"],
            "profile_count": len(payload["profiles"]),
            "filepath": str((run_dir / "run.json.gz").resolve()),
        }

        self._write_bulk_json(run_dir / "run.json", payload)
        self._write_json(run_dir / "summary.json", summary)

        self._write_bulk_json(run_dir / "profiles.json", payload["profiles"])
        if payload["stage1_pool"] is not None:
            self.save_stage1_pool(state)

        return run_id

    def load_run(self, run_id: str) -> dict[str, Any]:
        """
        Load a saved run payload.
        """
        run_path = self.runs_dir / run_id / "run.json"
        if not self._json_exists(run_path):
            raise FileNotFoundError(f"Run not found: {run_id}")
        payload = self._read_json(run_path, migrate_legacy=True)
        if not isinstance(payload, dict):
            raise TypeError(f"Run payload at {run_path} is not a JSON object.")
        try:
            self._validate_saved_run_payload(payload)
        except ValueError as exc:
            self._raise_rerun_required_for_invalid_pruning_rule(exc, context="Saved run")
        return payload

    def list_runs(self) -> list[RunSummary]:
        """
        Read all saved run summaries, newest first.
        """
        summaries: list[RunSummary] = []

        for run_dir in self.runs_dir.iterdir():
            if not run_dir.is_dir():
                continue

            summary_path = run_dir / "summary.json"
            if not summary_path.exists():
                continue

            try:
                raw = self._read_json(summary_path)
                summaries.append(
                    RunSummary(
                        run_id=str(raw["run_id"]),
                        saved_at=str(raw["saved_at"]),
                        source=raw.get("source"),
                        termination_reason=raw.get("termination_reason"),
                        total_steps=int(raw.get("total_steps", 0)),
                        total_llm_calls=int(raw.get("total_llm_calls", 0)),
                        total_builder_calls=int(raw.get("total_builder_calls", 0)),
                        profile_count=int(raw.get("profile_count", 0)),
                        filepath=str(raw.get("filepath", "")),
                    )
                )
            except Exception:
                # Corrupted summary should not crash history listing.
                continue

        summaries.sort(key=lambda x: x.saved_at, reverse=True)
        return summaries

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def save_stage1_pool(self, state: Any) -> Path:
        """Durably save original candidate content before narrative enrichment."""
        run_id = self._ensure_run_id(state)
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return self._write_bulk_json(run_dir / "stage1_pool.json", {
            "run_id": run_id,
            "batch_run_id": self._get_attr(state, "batch_run_id", default=None),
            "order_id": self._get_attr(state, "order_id", default=None),
            **self._stage1_analysis_fields(state),
        })

    def save_checkpoint(self, state: Any, agent_cache: dict[Any, Any], step: int) -> None:
        """
        Save a crash-recovery checkpoint.

        Checkpoint format:
            - latest.json: last full checkpoint
            - step_XXXXXXXX.json: historical step-tagged checkpoint
            - metadata.json: cheap human-readable manifest
        """
        run_id = self._ensure_run_id(state)
        ckpt_dir = self.checkpoints_dir / run_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._assert_no_legacy_checkpoint_pickles(ckpt_dir, run_id)

        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "saved_at": self._utc_now(),
            "run_id": run_id,
            "step": int(step),
            "state": self._serialise_state(state),
            "agent_cache": self._serialise_agent_cache(agent_cache),
        }

        latest_path = ckpt_dir / "latest.json"
        tagged_path = ckpt_dir / f"step_{int(step):08d}.json"
        meta_path = ckpt_dir / "metadata.json"

        stored_latest = self._write_bulk_json(latest_path, payload)
        self._write_bulk_json(tagged_path, payload)

        self._write_json(
            meta_path,
            {
                "saved_at": payload["saved_at"],
                "run_id": run_id,
                "step": int(step),
                "latest_checkpoint": str(stored_latest.resolve()),
            },
        )

    def load_checkpoint(self, run_id: str) -> tuple[Any, dict[Any, Any]] | None:
        """
        Load the latest checkpoint for a run.
        """
        ckpt_dir = self.checkpoints_dir / run_id
        self._assert_no_legacy_checkpoint_pickles(ckpt_dir, run_id)
        ckpt_path = ckpt_dir / "latest.json"
        if not self._json_exists(ckpt_path):
            return None

        payload = self._read_json(ckpt_path, migrate_legacy=True)
        if not isinstance(payload, dict):
            raise TypeError(f"Checkpoint at {ckpt_path} is not a JSON object.")
        if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise RuntimeError("Unsupported checkpoint schema version; rerun required.")
        try:
            state = self._deserialise_state(payload["state"])
        except ValueError as exc:
            self._raise_rerun_required_for_invalid_pruning_rule(exc, context="Checkpoint")
        agent_cache = self._deserialise_agent_cache(payload["agent_cache"])
        return state, agent_cache

    # ------------------------------------------------------------------
    # Agent cache
    # ------------------------------------------------------------------

    def save_cache(
        self,
        cache_dict: dict[Any, Any],
        filepath: str | Path | None = None,
    ) -> Path:
        """
        Persist the cross-run agent evaluation cache.
        """
        target = self._normalise_cache_target(filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._assert_no_legacy_cache_pickle(target)
        return self._write_bulk_json(
            target, self._serialise_agent_cache(cache_dict)
        )

    def load_cache(self, filepath: str | Path | None = None) -> dict[Any, Any]:
        """
        Restore the cross-run agent evaluation cache.
        """
        target = self._normalise_cache_target(filepath)
        self._assert_no_legacy_cache_pickle(target)
        if not self._json_exists(target):
            return {}
        loaded = self._read_json(target, migrate_legacy=True)
        return self._deserialise_agent_cache(loaded)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_profiles(self, run_id: str, format: str) -> str:
        """
        Export final profiles in one of:
            - json
            - csv
            - excel / xlsx
        """
        format_normalised = format.strip().lower()
        run_payload = self.load_run(run_id)
        run_dir = self.runs_dir / run_id
        export_dir = run_dir / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)

        profiles = list(run_payload.get("profiles", []))
        config = run_payload.get("config", {})
        variable_defs = self._extract_variable_defs_from_snapshot(config)

        rows = self._profiles_to_rows(profiles, variable_defs)

        if format_normalised == "json":
            outpath = export_dir / "profiles_export.json"
            stored = self._write_bulk_json(outpath, rows)
            return str(stored)

        if format_normalised == "csv":
            outpath = export_dir / "profiles_export.csv"
            self._write_csv(outpath, rows)
            return str(outpath)

        if format_normalised in {"excel", "xlsx"}:
            outpath = export_dir / "profiles_export.xlsx"
            self._write_xlsx(outpath, rows)
            return str(outpath)

        raise ValueError("Unsupported export format. Use: json, csv, excel, or xlsx.")

    # ------------------------------------------------------------------
    # Restructured output (production layout)
    # ------------------------------------------------------------------

    def save_restructured_output(
        self,
        run_id: str,
        run_payload: dict[str, Any],
        progress_history: list[dict[str, Any]],
        stage2_history: list[dict[str, Any]] | None = None,
    ) -> dict[str, str]:
        """Save reporting tables beside the unchanged canonical handoffs.

        Directory layout::

            profile_reimagined/{run_id}_output/
                profiles.csv
                ready_for_infusion.csv
                parameter_history.csv
                stage1_target_fit.csv
                stage1_mmr_comparison.csv  # only when MMR ran
                profile_builder_report.docx

        Parameters
        ----------
        run_id : str
            Run identifier (``run_ddmmyyyy_hex``).
        run_payload : dict
            The full run payload dict (profiles, config, etc.).
        progress_history : list[dict]
            Per-step snapshot dicts accumulated during the run.
        stage2_history : list[dict] | None
            MMR progress snapshots. The comparison file is omitted when empty.

        Returns
        -------
        dict[str, str]
            Manifest with resolved paths for every output artefact.
        """
        config_snapshot = run_payload.get("config", {})
        variable_defs = self._extract_variable_defs_from_snapshot(config_snapshot)
        profiles = list(run_payload.get("profiles", []))
        agent_type = normalize_agent_type(run_payload.get("agent_type"))
        stage2_rows_history = [dict(row) for row in list(stage2_history or [])]
        progress_history = list(progress_history)
        terminal = run_payload.get("stage1_terminal_snapshot")
        if terminal and (not progress_history or progress_history[-1] != terminal):
            progress_history.append(copy.deepcopy(terminal))

        # Validate reporting and canonical rows before any bundle is published.
        if not progress_history:
            raise ValueError("Completed output has no Stage 1 progress history")
        stage1_marginals = list(progress_history[-1].get("marginals", []) or [])
        if not stage1_marginals:
            raise ValueError("Completed output has no Stage 1 marginal results")
        param_rows = [
            {
                "order_id": run_payload.get("order_id"),
                "agent_type": agent_type,
                **row,
            }
            for row in build_parameter_updates_dataframe(progress_history)
        ]
        profile_rows = self._order_profile_reporting_columns(
            self._profile_reporting_rows(
                profiles,
                variable_defs,
                agent_type=agent_type,
            )
        )
        stage1_fit_rows = build_stage1_target_fit_rows(
            agent_type,
            stage1_marginals,
        )
        mmr_fit_rows: list[dict[str, Any]] = []
        if stage2_rows_history:
            stage2_marginals = list(
                stage2_rows_history[-1].get("marginals", []) or []
            )
            if not stage2_marginals:
                raise ValueError("Completed MMR output has no marginal results")
            mmr_fit_rows = build_stage1_mmr_comparison_rows(
                agent_type,
                stage1_marginals,
                stage2_marginals,
            )
        ready_for_infusion_rows = self._build_profile_builder_canonical_rows(
            self._profiles_to_ready_for_infusion_rows(profiles, variable_defs),
            agent_type=agent_type,
        )

        base_dir = Path(__file__).resolve().parent
        output_dir = base_dir / f"{run_id}_output"
        output_dir.mkdir(parents=True, exist_ok=True)
        stage1_paths = {}
        if run_payload.get("stage1_pool") is not None:
            records = candidate_records(
                run_payload["stage1_pool"], [name for name, _ in variable_defs],
                run_payload.get("selected_candidate_indices") or (),
                batch_run_id=str(run_payload.get("batch_run_id") or run_id),
                child_run_id=run_id, order_id=run_payload.get("order_id"),
                agent_type=agent_type, final_profiles=profiles,
            )
            stage1_paths = self._write_stage1_artifacts(output_dir, run_id, records)

        # ── parameter updates CSV ──────────────────────────────────
        param_csv_path = output_dir / "parameter_history.csv"
        self._write_csv(param_csv_path, param_rows)

        # ── profiles CSV ───────────────────────────────────────────
        profiles_csv_path = output_dir / "profiles.csv"
        self._write_csv(profiles_csv_path, profile_rows)

        # ── infusion-ready CSV ────────────────────────────────────
        ready_for_infusion_csv_path = output_dir / "ready_for_infusion.csv"
        self._write_csv(ready_for_infusion_csv_path, ready_for_infusion_rows)

        # ── built-in test result CSV ───────────────────────────────
        stage1_fit_csv_path = output_dir / "stage1_target_fit.csv"
        self._write_csv(stage1_fit_csv_path, stage1_fit_rows)
        mmr_fit_csv_path = output_dir / "stage1_mmr_comparison.csv"
        if mmr_fit_rows:
            self._write_csv(mmr_fit_csv_path, mmr_fit_rows)

        # ── final charts (JPEG) ────────────────────────────────────
        report_output = dict(run_payload)
        report_output.update(dict(run_payload.get("metadata", {}) or {}))

        # ── empty report dir ───────────────────────────────────────
        report_path = output_dir / REPORT_FILENAME

        # ── prebuilt PDF report ───────────────────────────────────
        report_path = generate_profile_builder_report(
            report_path,
            batch_run_id=run_id,
            order_runtimes=[
                {
                    "order": {
                        "order_id": run_payload.get("order_id"),
                        "agent_type": agent_type,
                    },
                    "status": "completed",
                    "result_state": {
                        "config": config_snapshot,
                        "stage1_output": report_output,
                        "agent_type": agent_type,
                    },
                    "stage1_progress_history": progress_history,
                    "stage2_progress_history": stage2_rows_history,
                }
            ],
        )

        canonical_profile_rows = self._build_profile_builder_canonical_rows(
            ready_for_infusion_rows,
            agent_type=agent_type,
        )
        canonical_network_rows = self._build_network_builder_runtime_rows(
            canonical_profile_rows
        )
        unified_paths = self._write_profile_builder_unified_outputs(
            run_id=run_id,
            output_dir=output_dir,
            run_payload=run_payload,
            canonical_profile_rows=canonical_profile_rows,
            canonical_network_rows=canonical_network_rows,
        )

        paths = {
            "output_dir": str(output_dir.resolve()),
            "parameter_history_csv": str(param_csv_path.resolve()),
            "profiles_csv": str(profiles_csv_path.resolve()),
            "ready_for_infusion_csv": str(ready_for_infusion_csv_path.resolve()),
            "stage1_target_fit_csv": str(stage1_fit_csv_path.resolve()),
            "profile_builder_report_docx": str(report_path),
            **unified_paths,
            **stage1_paths,
        }
        if mmr_fit_rows:
            paths["stage1_mmr_comparison_csv"] = str(mmr_fit_csv_path.resolve())
        return paths

    def save_profile_order_batch(
        self,
        *,
        batch_run_id: str,
        order_runtimes: list[Any],
    ) -> dict[str, str]:
        """Publish one all-or-none typed population assembled from orders."""
        if not order_runtimes:
            raise ValueError("At least one completed order is required")
        if any(str(getattr(runtime, "status", "")) != "completed" for runtime in order_runtimes):
            raise ValueError(
                "Canonical batch output requires every Profile order to complete"
            )

        combined_rows: list[dict[str, Any]] = []
        profile_rows: list[dict[str, Any]] = []
        parameter_rows: list[dict[str, Any]] = []
        stage1_fit_rows: list[dict[str, Any]] = []
        mmr_fit_rows: list[dict[str, Any]] = []
        order_summaries: list[dict[str, Any]] = []
        next_profile_id = 0
        stage1_records = []
        pool_orders = 0
        for runtime in order_runtimes:
            order = copy.deepcopy(getattr(runtime, "order"))
            state = getattr(runtime, "result_state", None)
            output = getattr(state, "stage1_output", None)
            if state is None or output is None:
                raise ValueError(
                    f"Completed order {order.get('order_id')} has no result state"
                )
            agent_type = normalize_agent_type(order.get("agent_type"))
            profiles = [self._serialise_profile(profile) for profile in output.profiles]
            variable_defs = self._extract_variable_defs(state.config)
            pool = getattr(state, "stage1_pool", None)
            if pool is not None:
                pool_orders += 1
                stage1_records.extend(candidate_records(
                    [self._serialise_profile(p) for p in pool],
                    [name for name, _ in variable_defs],
                    getattr(state, "selected_candidate_indices", None) or (),
                    batch_run_id=str(batch_run_id),
                    child_run_id=str(getattr(runtime, "child_run_id", None) or getattr(state, "run_id", None) or f"{batch_run_id}__{order['order_id']}"),
                    order_id=order["order_id"], agent_type=agent_type,
                    first_profile_id=next_profile_id, final_profiles=profiles,
                ))
            profile_rows.extend(
                self._profile_reporting_rows(
                    profiles,
                    variable_defs,
                    agent_type=agent_type,
                    first_profile_index=next_profile_id,
                )
            )
            stage1_history = [
                dict(snapshot)
                for snapshot in list(
                    getattr(runtime, "stage1_progress_history", []) or []
                )
            ]
            terminal = getattr(state, "stage1_terminal_snapshot", None)
            if terminal and (not stage1_history or stage1_history[-1] != terminal):
                stage1_history.append(copy.deepcopy(terminal))
            if not stage1_history:
                raise ValueError(
                    f"Completed order {order.get('order_id')} has no Stage 1 progress history"
                )
            for history_row in build_parameter_updates_dataframe(stage1_history):
                parameter_rows.append(
                    {
                        "order_id": order["order_id"],
                        "agent_type": agent_type,
                        **history_row,
                    }
                )
            stage1_marginals = list(
                stage1_history[-1].get("marginals", []) or []
            )
            if not stage1_marginals:
                raise ValueError(
                    f"Completed order {order.get('order_id')} has no Stage 1 marginal results"
                )
            stage1_fit_rows.extend(
                build_stage1_target_fit_rows(agent_type, stage1_marginals)
            )
            stage2_history = [
                dict(snapshot)
                for snapshot in list(
                    getattr(runtime, "stage2_progress_history", []) or []
                )
            ]
            if stage2_history:
                stage2_marginals = list(
                    stage2_history[-1].get("marginals", []) or []
                )
                if not stage2_marginals:
                    raise ValueError(
                        f"Completed MMR order {order.get('order_id')} has no marginal results"
                    )
                mmr_fit_rows.extend(
                    build_stage1_mmr_comparison_rows(
                        agent_type,
                        stage1_marginals,
                        stage2_marginals,
                    )
                )
            local_rows = self._profiles_to_ready_for_infusion_rows(
                profiles, variable_defs
            )
            requested_count = int(state.config.population.N)
            if len(local_rows) != requested_count:
                raise ValueError(
                    f"Order {order['order_id']} produced {len(local_rows)} of "
                    f"{requested_count} required profiles"
                )
            first_id = next_profile_id
            for local_row in local_rows:
                combined_row = {
                    "id": next_profile_id,
                    "agent_type": agent_type,
                }
                combined_row.update(
                    {
                        key: value
                        for key, value in local_row.items()
                        if key != "id"
                    }
                )
                combined_rows.append(combined_row)
                next_profile_id += 1
            order_summaries.append(
                {
                    "order_id": order["order_id"],
                    "agent_type": agent_type,
                    "child_run_id": getattr(runtime, "child_run_id", None),
                    "requested_count": requested_count,
                    "produced_count": len(local_rows),
                    "first_agent_id": f"agent-{first_id}",
                    "last_agent_id": f"agent-{next_profile_id - 1}",
                }
            )

        if pool_orders and pool_orders != len(order_runtimes):
            raise ValueError("Stage 1 candidate results are missing from a completed order")
        manifest_agents = [
            {
                "source_profile_id": int(row["id"]),
                "element_id": f"agent-{int(row['id'])}",
                "agent_type": row["agent_type"],
                "profile": {
                    key: value
                    for key, value in row.items()
                    if key not in {"id", "agent_type"}
                },
                "pathways": None,
            }
            for row in combined_rows
        ]
        profile_rows = self._order_profile_reporting_columns(profile_rows)
        manifest = build_agent_grounding_manifest(
            run_id=str(batch_run_id),
            producer_stage="profile_builder",
            agents=manifest_agents,
        )
        batch_payload = {
            "schema_version": "profile_sampler_batch_result.v1",
            "batch_run_id": str(batch_run_id),
            "status": "completed",
            "profile_count": len(combined_rows),
            "orders": order_summaries,
            "population_fingerprint": manifest["population_fingerprint"],
            "manifest_fingerprint": manifest["manifest_fingerprint"],
            "stage1_pool_available": bool(pool_orders),
            "stage1_accepted_count": len(stage1_records) if pool_orders else None,
        }

        output_dir = Path(__file__).resolve().parent / f"{batch_run_id}_output"
        output_dir.mkdir(parents=True, exist_ok=True)
        stage1_paths = self._write_stage1_artifacts(output_dir, batch_run_id, stage1_records) if pool_orders else {}
        profiles_csv_path = output_dir / "profiles.csv"
        combined_csv_path = output_dir / "ready_for_infusion.csv"
        parameter_csv_path = output_dir / "parameter_history.csv"
        stage1_fit_csv_path = output_dir / "stage1_target_fit.csv"
        mmr_fit_csv_path = output_dir / "stage1_mmr_comparison.csv"
        batch_result_path = output_dir / "batch_result.json"
        self._write_csv(profiles_csv_path, profile_rows)
        self._write_csv(combined_csv_path, combined_rows)
        self._write_csv(parameter_csv_path, parameter_rows)
        self._write_csv(stage1_fit_csv_path, stage1_fit_rows)
        if mmr_fit_rows:
            self._write_csv(mmr_fit_csv_path, mmr_fit_rows)
        batch_result_path = self._write_bulk_json(batch_result_path, batch_payload)
        report_path = generate_profile_builder_report(
            output_dir / REPORT_FILENAME,
            batch_run_id=str(batch_run_id),
            order_runtimes=order_runtimes,
        )

        repo_root = Path(__file__).resolve().parents[3]
        ensure_run_layout(repo_root, str(batch_run_id))
        stage = profile_builder_stage_paths(repo_root, str(batch_run_id))
        stage.raw_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(output_dir, stage.raw_dir, dirs_exist_ok=True)
        raw_combined_path = stage.raw_dir / "ready_for_infusion.csv"
        raw_batch_path = stage.raw_dir / "batch_result.json"
        self._write_csv(raw_combined_path, combined_rows)
        raw_batch_path = self._write_bulk_json(raw_batch_path, batch_payload)
        profiles_to_memory_path = profiles_profile_builder_to_memory_pathway_path(
            repo_root,
            str(batch_run_id),
        )
        agents_to_network_path = agents_profile_builder_to_network_builder_path(
            repo_root,
            str(batch_run_id),
        )
        self._write_csv(profiles_to_memory_path, combined_rows)
        self._write_csv(
            agents_to_network_path,
            self._build_network_builder_runtime_rows(combined_rows),
        )
        manifest_path = agent_grounding_profile_builder_path(
            repo_root, str(batch_run_id)
        )
        write_agent_grounding_manifest(manifest_path, manifest)
        paths = {
            "output_dir": str(output_dir.resolve()),
            **stage1_paths,
            "profiles_csv": str(profiles_csv_path.resolve()),
            "ready_for_infusion_csv": str(combined_csv_path.resolve()),
            "parameter_history_csv": str(parameter_csv_path.resolve()),
            "stage1_target_fit_csv": str(stage1_fit_csv_path.resolve()),
            "batch_result_json": str(batch_result_path.resolve()),
            "agent_grounding_manifest_json": str(manifest_path.resolve()),
            "profile_builder_report_docx": str(report_path),
            "profiles_profile_builder_memory_pathway_csv": str(
                profiles_to_memory_path.resolve()
            ),
            "agents_profile_builder_network_builder_csv": str(
                agents_to_network_path.resolve()
            ),
        }
        if mmr_fit_rows:
            paths["stage1_mmr_comparison_csv"] = str(mmr_fit_csv_path.resolve())
        return paths

    def _write_stage1_artifacts(self, output_dir: Path, run_id: str, records: list[dict[str, Any]]) -> dict[str, str]:
        csv_path = output_dir / "stage1_profiles.csv"
        self._write_csv(csv_path, candidate_csv_rows(records))
        json_path = self._write_bulk_json(output_dir / "stage1_profiles.json", pool_payload(run_id, records))
        return {"stage1_profiles_csv": str(csv_path.resolve()), "stage1_profiles_json": str(json_path.resolve())}

    def save_profile_order_batch_definition(
        self, batch_payload: dict[str, Any]
    ) -> str:
        """Persist the credential-free frozen order queue before execution."""
        if not isinstance(batch_payload, dict):
            raise TypeError("Profile order batch definition must be an object")
        batch_run_id = str(batch_payload.get("batch_run_id") or "").strip()
        if not batch_run_id:
            raise ValueError("Profile order batch definition requires batch_run_id")
        payload = self._to_jsonable(copy.deepcopy(batch_payload))
        run_dir = self.runs_dir / batch_run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        definition_path = run_dir / "batch_definition.json"
        definition_path = self._write_bulk_json(definition_path, payload)
        repo_root = Path(__file__).resolve().parents[3]
        ensure_run_layout(repo_root, batch_run_id)
        stage_path = (
            profile_builder_stage_paths(repo_root, batch_run_id).raw_dir
            / "batch_definition.json"
        )
        self._write_bulk_json(stage_path, payload)
        return str(definition_path.resolve())

    # ------------------------------------------------------------------
    # Internal helpers: checkpoint/cache serialization
    # ------------------------------------------------------------------

    def _serialise_config(self, config: Any) -> dict[str, Any]:
        population = self._require_attr(config, "population")
        variables = tuple(self._get_attr(population, "variables", default=()))
        return {
            "population": {
                "N": int(self._get_attr(population, "N", default=0)),
                "variables": [
                    {
                        "variable": str(self._get_attr(variable_cfg, "variable", default="")),
                        "values": [
                            {
                                "value": str(self._get_attr(value_cfg, "value", default="")),
                                "target_proportion": float(
                                    self._get_attr(value_cfg, "target_proportion", default=0.0)
                                ),
                                "target_count": int(
                                    self._get_attr(value_cfg, "target_count", default=0)
                                ),
                                "steering_tolerance": float(
                                    self._get_attr(value_cfg, "steering_tolerance", default=0.0)
                                ),
                                "final_count_tolerance": self._get_attr(
                                    value_cfg,
                                    "final_count_tolerance",
                                    default=None,
                                ),
                            }
                            for value_cfg in tuple(self._get_attr(variable_cfg, "values", default=()))
                        ],
                    }
                    for variable_cfg in variables
                ],
            },
            "steering": {
                "eta": float(self._get_attr(self._require_attr(config, "steering"), "eta", default=0.0)),
                "kappa": float(self._get_attr(self._require_attr(config, "steering"), "kappa", default=0.0)),
                "alpha": float(self._get_attr(self._require_attr(config, "steering"), "alpha", default=0.0)),
                "beta": float(self._get_attr(self._require_attr(config, "steering"), "beta", default=0.0)),
            },
            "termination": {
                "epsilon_inf": float(
                    self._get_attr(self._require_attr(config, "termination"), "epsilon_inf", default=0.0)
                ),
                "epsilon_1": float(
                    self._get_attr(self._require_attr(config, "termination"), "epsilon_1", default=0.0)
                ),
                "delta_inf": self._get_attr(
                    self._require_attr(config, "termination"),
                    "delta_inf",
                    default=None,
                ),
                "lookback_L": int(
                    self._get_attr(self._require_attr(config, "termination"), "lookback_L", default=0)
                ),
                "epsilon_stall": float(
                    self._get_attr(self._require_attr(config, "termination"), "epsilon_stall", default=0.0)
                ),
                "epsilon_S": float(
                    self._get_attr(self._require_attr(config, "termination"), "epsilon_S", default=0.0)
                ),
                "T_max": int(
                    self._get_attr(self._require_attr(config, "termination"), "T_max", default=0)
                ),
            },
            "degeneracy": {
                "rho_min": float(
                    self._get_attr(self._require_attr(config, "degeneracy"), "rho_min", default=0.0)
                ),
                "L_deg": int(
                    self._get_attr(self._require_attr(config, "degeneracy"), "L_deg", default=0)
                ),
                "L_reset": int(
                    self._get_attr(self._require_attr(config, "degeneracy"), "L_reset", default=0)
                ),
            },
            "mmr": {
                "lambda_mmr": float(
                    self._get_attr(self._require_attr(config, "mmr"), "lambda_mmr", default=0.0)
                ),
                "gamma_mmr": float(
                    self._get_attr(self._require_attr(config, "mmr"), "gamma_mmr", default=0.0)
                ),
                "log_epsilon": float(
                    self._get_attr(self._require_attr(config, "mmr"), "log_epsilon", default=0.0)
                ),
            },
            "mode": str(self._get_attr(config, "mode", default="proportion_first")),
        }

    def _deserialise_config(self, payload: Any) -> Any:
        if not isinstance(payload, dict):
            raise TypeError("Serialized config payload must be a dict.")

        runtime = self._runtime_types()
        population_payload = self._expect_mapping(payload.get("population"), "config.population")
        steering_payload = self._expect_mapping(payload.get("steering"), "config.steering")
        termination_payload = self._expect_mapping(payload.get("termination"), "config.termination")
        degeneracy_payload = self._expect_mapping(payload.get("degeneracy"), "config.degeneracy")
        mmr_payload = self._expect_mapping(payload.get("mmr"), "config.mmr")
        variables_payload = self._expect_list(population_payload.get("variables"), "config.population.variables")

        variables = []
        for variable_payload in variables_payload:
            variable_mapping = self._expect_mapping(variable_payload, "config.population.variables[]")
            values_payload = self._expect_list(variable_mapping.get("values"), "config.population.variables[].values")
            values = []
            for value_payload in values_payload:
                value_mapping = self._expect_mapping(value_payload, "config.population.variables[].values[]")
                values.append(
                    runtime["ValueConfig"](
                        value=str(value_mapping["value"]),
                        target_proportion=float(value_mapping["target_proportion"]),
                        target_count=int(value_mapping["target_count"]),
                        steering_tolerance=float(value_mapping["steering_tolerance"]),
                        final_count_tolerance=(
                            int(value_mapping["final_count_tolerance"])
                            if value_mapping.get("final_count_tolerance") is not None
                            else None
                        ),
                    )
                )
            variables.append(
                runtime["VariableConfig"](
                    variable=str(variable_mapping["variable"]),
                    values=tuple(values),
                )
            )

        return runtime["Config"](
            population=runtime["PopulationConfig"](
                N=int(population_payload["N"]),
                variables=tuple(variables),
            ),
            steering=runtime["SteeringConfig"](
                eta=float(steering_payload["eta"]),
                kappa=float(steering_payload["kappa"]),
                alpha=float(steering_payload["alpha"]),
                beta=float(steering_payload.get("beta", 0.0)),
            ),
            termination=runtime["TerminationConfig"](
                epsilon_inf=float(termination_payload["epsilon_inf"]),
                epsilon_1=float(termination_payload["epsilon_1"]),
                delta_inf=(
                    int(termination_payload["delta_inf"])
                    if termination_payload.get("delta_inf") is not None
                    else None
                ),
                lookback_L=int(termination_payload["lookback_L"]),
                epsilon_stall=float(termination_payload["epsilon_stall"]),
                epsilon_S=float(termination_payload["epsilon_S"]),
                T_max=int(termination_payload["T_max"]),
            ),
            degeneracy=runtime["DegeneracyConfig"](
                rho_min=float(degeneracy_payload["rho_min"]),
                L_deg=int(degeneracy_payload["L_deg"]),
                L_reset=int(degeneracy_payload["L_reset"]),
            ),
            mmr=runtime["MMRConfig"](
                lambda_mmr=float(mmr_payload["lambda_mmr"]),
                gamma_mmr=float(mmr_payload["gamma_mmr"]),
                log_epsilon=float(mmr_payload["log_epsilon"]),
            ),
            mode=str(payload.get("mode", "proportion_first")),
        )

    def _serialise_fit_metrics(self, fit_metrics: Any) -> dict[str, Any]:
        return {
            "e_inf": float(self._get_field(fit_metrics, "e_inf", default=0.0)),
            "e_1": float(self._get_field(fit_metrics, "e_1", default=0.0)),
            "e_count": int(self._get_field(fit_metrics, "e_count", default=0)),
        }

    def _deserialise_fit_metrics(self, payload: Any) -> Any:
        payload_mapping = self._expect_mapping(payload, "fit_metrics")
        return self._runtime_types()["FitMetrics"](
            e_inf=float(payload_mapping["e_inf"]),
            e_1=float(payload_mapping["e_1"]),
            e_count=int(payload_mapping["e_count"]),
        )

    def _serialise_pruning_rule(self, rule: Any) -> dict[str, Any]:
        return {
            "assignments": [
                [str(variable), str(value)]
                for variable, value in tuple(self._get_field(rule, "assignments", default=()))
            ],
            "source_path": (
                list(self._get_field(rule, "source_path", default=()))
                if self._get_field(rule, "source_path", default=None) is not None
                else None
            ),
            "reason": self._get_field(rule, "reason", default=None),
            "step_found": self._get_field(rule, "step_found", default=None),
        }

    def _deserialise_pruning_rule(self, payload: Any) -> Any:
        payload_mapping = self._expect_mapping(payload, "pruning_rule")
        assignments_payload = self._expect_list(payload_mapping.get("assignments"), "pruning_rule.assignments")
        assignments = tuple(
            (str(item[0]), str(item[1]))
            for item in assignments_payload
        )
        source_path_payload = payload_mapping.get("source_path")
        source_path = (
            tuple(str(item) for item in self._expect_list(source_path_payload, "pruning_rule.source_path"))
            if source_path_payload is not None
            else None
        )
        validate_persisted_rule_shape(
            assignments,
            source_path,
            context="Persisted pruning rule",
        )
        step_found = payload_mapping.get("step_found")
        return self._runtime_types()["PruningRule"](
            assignments=assignments,
            source_path=source_path,
            reason=payload_mapping.get("reason"),
            step_found=int(step_found) if step_found is not None else None,
        )

    def _deserialise_profile(self, payload: Any) -> Any:
        payload_mapping = self._expect_mapping(payload, "profile")
        return self._runtime_types()["Profile"](
            path=tuple(str(item) for item in self._expect_list(payload_mapping.get("path"), "profile.path")),
            narrative=self._expect_mapping(payload_mapping.get("narrative"), "profile.narrative"),
            raw_response=str(payload_mapping.get("raw_response", "")),
            step_accepted=int(payload_mapping.get("step_accepted", -1)),
        )

    def _serialise_recovery_state(self, recovery: Any) -> dict[str, Any]:
        return {
            "degeneracy_counter": int(self._get_attr(recovery, "degeneracy_counter", default=0)),
            "in_recovery": bool(self._get_attr(recovery, "in_recovery", default=False)),
            "recovery_steps_left": int(self._get_attr(recovery, "recovery_steps_left", default=0)),
            "ess": float(self._get_attr(recovery, "ess", default=0.0)),
            "rho": float(self._get_attr(recovery, "rho", default=0.0)),
        }

    def _deserialise_recovery_state(self, payload: Any) -> Any:
        payload_mapping = self._expect_mapping(payload, "recovery")
        return self._runtime_types()["RecoveryState"](
            degeneracy_counter=int(payload_mapping["degeneracy_counter"]),
            in_recovery=bool(payload_mapping["in_recovery"]),
            recovery_steps_left=int(payload_mapping["recovery_steps_left"]),
            ess=float(payload_mapping["ess"]),
            rho=float(payload_mapping["rho"]),
        )

    def _serialise_termination_state(self, termination: Any) -> dict[str, Any]:
        return {
            "terminated": bool(self._get_attr(termination, "terminated", default=False)),
            "termination_reason": self._get_attr(termination, "termination_reason", default=None),
            "success": bool(self._get_attr(termination, "success", default=False)),
            "infeasible": bool(self._get_attr(termination, "infeasible", default=False)),
            "stalled": bool(self._get_attr(termination, "stalled", default=False)),
            "budget_exhausted": bool(self._get_attr(termination, "budget_exhausted", default=False)),
            "needs_mmr": bool(self._get_attr(termination, "needs_mmr", default=False)),
            "t_N": self._get_attr(termination, "t_N", default=None),
            "t_star": self._get_attr(termination, "t_star", default=None),
        }

    def _deserialise_termination_state(self, payload: Any) -> Any:
        payload_mapping = self._expect_mapping(payload, "termination")
        return self._runtime_types()["TerminationState"](
            terminated=bool(payload_mapping["terminated"]),
            termination_reason=payload_mapping.get("termination_reason"),
            success=bool(payload_mapping["success"]),
            infeasible=bool(payload_mapping["infeasible"]),
            stalled=bool(payload_mapping["stalled"]),
            budget_exhausted=bool(payload_mapping["budget_exhausted"]),
            needs_mmr=bool(payload_mapping["needs_mmr"]),
            t_N=int(payload_mapping["t_N"]) if payload_mapping.get("t_N") is not None else None,
            t_star=int(payload_mapping["t_star"]) if payload_mapping.get("t_star") is not None else None,
        )

    def _serialise_stall_state(self, stall: Any) -> dict[str, Any]:
        return {
            "best_e_inf_history": [float(value) for value in list(self._get_attr(stall, "best_e_inf_history", default=[]))],
            "shortage_history": [float(value) for value in list(self._get_attr(stall, "shortage_history", default=[]))],
        }

    def _deserialise_stall_state(self, payload: Any) -> Any:
        payload_mapping = self._expect_mapping(payload, "stall")
        return self._runtime_types()["StallState"](
            best_e_inf_history=[float(value) for value in self._expect_list(payload_mapping.get("best_e_inf_history"), "stall.best_e_inf_history")],
            shortage_history=[float(value) for value in self._expect_list(payload_mapping.get("shortage_history"), "stall.shortage_history")],
        )

    def _stage1_analysis_fields(self, source: Any) -> dict[str, Any]:
        pool = self._get_attr(source, "stage1_pool", default=None)
        indices = self._get_attr(source, "selected_candidate_indices", default=None)
        return {
            "stage1_pool": [self._serialise_profile(p) for p in pool] if pool is not None else None,
            "selected_candidate_indices": list(indices) if indices is not None else None,
            "stage1_terminal_snapshot": self._to_jsonable(self._get_attr(source, "stage1_terminal_snapshot", default=None)),
        }

    def _serialise_stage1_output(self, stage1_output: Any) -> dict[str, Any]:
        return {
            **self._stage1_analysis_fields(stage1_output),
            "profiles": [self._serialise_profile(profile) for profile in tuple(self._get_attr(stage1_output, "profiles", default=()))],
            "fit_metrics": self._serialise_fit_metrics(self._require_attr(stage1_output, "fit_metrics")),
            "source": str(self._get_attr(stage1_output, "source", default="")),
            "surplus_pool": (
                [self._serialise_profile(profile) for profile in tuple(self._get_attr(stage1_output, "surplus_pool", default=()))]
                if self._get_attr(stage1_output, "surplus_pool", default=None) is not None
                else None
            ),
            "pruning_log": [
                self._serialise_pruning_rule(rule)
                for rule in tuple(self._get_attr(stage1_output, "pruning_log", default=()))
            ],
            "total_steps": int(self._get_attr(stage1_output, "total_steps", default=0)),
            "total_llm_calls": int(self._get_attr(stage1_output, "total_llm_calls", default=0)),
            "total_builder_calls": int(self._get_attr(stage1_output, "total_builder_calls", default=0)),
            "stage2_progress_history": (
                [self._to_jsonable(snapshot) for snapshot in tuple(self._get_attr(stage1_output, "stage2_progress_history", default=()))]
                if self._get_attr(stage1_output, "stage2_progress_history", default=None) is not None
                else None
            ),
        }

    def _deserialise_stage1_output(self, payload: Any) -> Any:
        payload_mapping = self._expect_mapping(payload, "stage1_output")
        return self._runtime_types()["Stage1Output"](
            stage1_pool=(tuple(self._deserialise_profile(p) for p in payload_mapping["stage1_pool"]) if payload_mapping.get("stage1_pool") is not None else None),
            selected_candidate_indices=(tuple(payload_mapping["selected_candidate_indices"]) if payload_mapping.get("selected_candidate_indices") is not None else None),
            profiles=tuple(
                self._deserialise_profile(profile_payload)
                for profile_payload in self._expect_list(payload_mapping.get("profiles"), "stage1_output.profiles")
            ),
            fit_metrics=self._deserialise_fit_metrics(payload_mapping["fit_metrics"]),
            source=str(payload_mapping["source"]),
            surplus_pool=(
                tuple(
                    self._deserialise_profile(profile_payload)
                    for profile_payload in self._expect_list(payload_mapping.get("surplus_pool"), "stage1_output.surplus_pool")
                )
                if payload_mapping.get("surplus_pool") is not None
                else None
            ),
            pruning_log=tuple(
                self._deserialise_pruning_rule(rule_payload)
                for rule_payload in self._expect_list(payload_mapping.get("pruning_log"), "stage1_output.pruning_log")
            ),
            total_steps=int(payload_mapping["total_steps"]),
            total_llm_calls=int(payload_mapping["total_llm_calls"]),
            total_builder_calls=int(payload_mapping.get("total_builder_calls", 0)),
            stage2_progress_history=(
                tuple(
                    dict(self._expect_mapping(snapshot_payload, "stage1_output.stage2_progress_history[]"))
                    for snapshot_payload in self._expect_list(
                        payload_mapping.get("stage2_progress_history"),
                        "stage1_output.stage2_progress_history",
                    )
                )
                if payload_mapping.get("stage2_progress_history") is not None
                else None
            ),
        )

    def _serialise_tuple_key_mapping(self, mapping: Any) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for key, value in sorted(dict(mapping).items(), key=lambda item: tuple(str(part) for part in item[0])):
            if not isinstance(key, tuple):
                raise TypeError(f"Expected tuple key, got {type(key).__name__}.")
            items.append(
                {
                    "key": [str(part) for part in key],
                    "value": self._to_jsonable(value),
                }
            )
        return items

    def _deserialise_tuple_key_mapping(
        self,
        payload: Any,
        field_name: str,
        value_builder,
    ) -> dict[tuple[str, ...], Any]:
        items = self._expect_list(payload, field_name)
        output: dict[tuple[str, ...], Any] = {}
        for item in items:
            item_mapping = self._expect_mapping(item, f"{field_name}[]")
            key_payload = self._expect_list(item_mapping.get("key"), f"{field_name}[].key")
            output[tuple(str(part) for part in key_payload)] = value_builder(item_mapping.get("value"))
        return output

    def _serialise_paths(self, paths: Any) -> list[list[str]]:
        return [
            [str(part) for part in path]
            for path in sorted(
                (tuple(path) for path in paths),
                key=lambda item: tuple(str(part) for part in item),
            )
        ]

    def _deserialise_paths(self, payload: Any, field_name: str) -> set[tuple[str, ...]]:
        items = self._expect_list(payload, field_name)
        return {
            tuple(str(part) for part in self._expect_list(item, f"{field_name}[]"))
            for item in items
        }

    def _serialise_alive_space(self, alive_space: Any) -> dict[str, Any] | None:
        if alive_space is None:
            return None
        serialise_fn = getattr(alive_space, "to_serializable", None)
        if callable(serialise_fn):
            return self._expect_mapping(serialise_fn(), "alive_space")
        raise TypeError("alive_space must provide to_serializable().")

    def _serialise_eval_result(self, eval_result: Any) -> dict[str, Any]:
        accepted = bool(self._get_field(eval_result, "accepted"))
        profile = self._get_field(eval_result, "profile", default=None)
        rule = self._get_field(eval_result, "rule", default=None)
        raw_response = self._get_field(eval_result, "raw_response", default=None)
        from_cache = bool(self._get_field(eval_result, "from_cache", default=False))
        payload: dict[str, Any] = {"accepted": accepted}
        if profile is not None:
            payload["profile"] = self._serialise_profile(profile)
        if rule is not None:
            payload["rule"] = self._serialise_pruning_rule(rule)
        if raw_response is not None:
            payload["raw_response"] = raw_response
        if from_cache:
            payload["from_cache"] = from_cache
        return payload

    def _deserialise_eval_result(self, payload: Any) -> Any:
        payload_mapping = self._expect_mapping(payload, "eval_result")
        return self._runtime_types()["EvalResult"](
            accepted=bool(payload_mapping["accepted"]),
            profile=(
                self._deserialise_profile(payload_mapping["profile"])
                if payload_mapping.get("profile") is not None
                else None
            ),
            rule=(
                self._deserialise_pruning_rule(payload_mapping["rule"])
                if payload_mapping.get("rule") is not None
                else None
            ),
            raw_response=(
                str(payload_mapping["raw_response"])
                if payload_mapping.get("raw_response") is not None
                else None
            ),
            from_cache=bool(payload_mapping.get("from_cache", False)),
        )

    def _serialise_agent_cache(self, cache_dict: Any) -> dict[str, Any]:
        if not isinstance(cache_dict, dict):
            raise TypeError("Agent cache payload must be a dict.")
        entries = []
        for path, result in sorted(cache_dict.items(), key=lambda item: tuple(str(part) for part in item[0])):
            if not isinstance(path, tuple):
                raise TypeError("Agent cache keys must be tuple paths.")
            entries.append(
                {
                    "path": [str(part) for part in path],
                    "result": self._serialise_eval_result(result),
                }
            )
        return {"entries": entries}

    def _deserialise_agent_cache(self, payload: Any) -> dict[Any, Any]:
        payload_mapping = self._expect_mapping(payload, "agent_cache")
        entries = self._expect_list(payload_mapping.get("entries"), "agent_cache.entries")
        output: dict[tuple[str, ...], Any] = {}
        for entry in entries:
            try:
                entry_mapping = self._expect_mapping(entry, "agent_cache.entries[]")
                path = tuple(
                    str(part)
                    for part in self._expect_list(entry_mapping.get("path"), "agent_cache.entries[].path")
                )
                output[path] = self._deserialise_eval_result(entry_mapping["result"])
            except (KeyError, TypeError, ValueError):
                continue
        return output

    def _serialise_state(self, state: Any) -> dict[str, Any]:
        return {
            "config": self._serialise_config(self._require_attr(state, "config")),
            "run_id": self._get_attr(state, "run_id", default=None),
            "batch_run_id": self._get_attr(state, "batch_run_id", default=None),
            "order_id": self._get_attr(state, "order_id", default=None),
            "agent_type": self._get_attr(state, "agent_type", default=None),
            "alive_space": self._serialise_alive_space(self._get_attr(state, "alive_space", default=None)),
            "Gt": [self._serialise_profile(profile) for profile in list(self._get_attr(state, "Gt", default=[]))],
            **self._stage1_analysis_fields(state),
            "nt": self._serialise_tuple_key_mapping(self._get_attr(state, "nt", default={})),
            "dt": self._serialise_tuple_key_mapping(self._get_attr(state, "dt", default={})),
            "zt": self._serialise_tuple_key_mapping(self._get_attr(state, "zt", default={})),
            "ut": self._serialise_tuple_key_mapping(self._get_attr(state, "ut", default={})),
            "ot": self._serialise_tuple_key_mapping(self._get_attr(state, "ot", default={})),
            "tau_hat_t": self._serialise_tuple_key_mapping(self._get_attr(state, "tau_hat_t", default={})),
            "support_t": self._serialise_tuple_key_mapping(self._get_attr(state, "support_t", default={})),
            "stall": self._serialise_stall_state(self._require_attr(state, "stall")),
            "value_weights": self._serialise_tuple_key_mapping(self._get_attr(state, "value_weights", default={})),
            "t": int(self._get_attr(state, "t", default=0)),
            "Mt": int(self._get_attr(state, "Mt", default=0)),
            "lambda_t": float(self._get_attr(state, "lambda_t", default=0.0)),
            "R_t": float(self._get_attr(state, "R_t", default=0.0)),
            "B_t": float(self._get_attr(state, "B_t", default=0.0)),
            "fit_metrics": self._serialise_fit_metrics(self._require_attr(state, "fit_metrics")),
            "recovery": self._serialise_recovery_state(self._require_attr(state, "recovery")),
            "termination": self._serialise_termination_state(self._require_attr(state, "termination")),
            "pruning_log": [
                self._serialise_pruning_rule(rule)
                for rule in list(self._get_attr(state, "pruning_log", default=[]))
            ],
            "total_llm_calls": int(self._get_attr(state, "total_llm_calls", default=0)),
            "cache_hits": int(self._get_attr(state, "cache_hits", default=0)),
            "total_builder_calls": int(self._get_attr(state, "total_builder_calls", default=0)),
            "builder_errors": self._to_jsonable(list(self._get_attr(state, "builder_errors", default=[]))),
            "stage2_progress_history": [
                self._to_jsonable(snapshot)
                for snapshot in list(self._get_attr(state, "stage2_progress_history", default=[]))
            ],
            "stage1_output": (
                self._serialise_stage1_output(self._get_attr(state, "stage1_output", default=None))
                if self._get_attr(state, "stage1_output", default=None) is not None
                else None
            ),
        }

    def _deserialise_state(self, payload: Any) -> Any:
        payload_mapping = self._expect_mapping(payload, "state")
        runtime = self._runtime_types()
        config = self._deserialise_config(payload_mapping["config"])
        state = runtime["State"].initialise(config)
        state.run_id = payload_mapping.get("run_id")
        state.batch_run_id = payload_mapping.get("batch_run_id")
        state.order_id = payload_mapping.get("order_id")
        state.agent_type = payload_mapping.get("agent_type")
        state.stage1_pool = (tuple(self._deserialise_profile(p) for p in payload_mapping["stage1_pool"]) if payload_mapping.get("stage1_pool") is not None else None)
        state.selected_candidate_indices = (tuple(payload_mapping["selected_candidate_indices"]) if payload_mapping.get("selected_candidate_indices") is not None else None)
        state.stage1_terminal_snapshot = copy.deepcopy(payload_mapping.get("stage1_terminal_snapshot"))
        state.alive_space = runtime["ConstraintPathSpace"].from_serialized(config, payload_mapping.get("alive_space"))
        state.Gt = [
            self._deserialise_profile(profile_payload)
            for profile_payload in self._expect_list(payload_mapping.get("Gt"), "state.Gt")
        ]
        state.nt = self._deserialise_tuple_key_mapping(payload_mapping.get("nt"), "state.nt", lambda value: int(value))
        state.dt = self._deserialise_tuple_key_mapping(payload_mapping.get("dt"), "state.dt", lambda value: int(value))
        state.zt = self._deserialise_tuple_key_mapping(payload_mapping.get("zt"), "state.zt", lambda value: float(value))
        state.ut = self._deserialise_tuple_key_mapping(payload_mapping.get("ut"), "state.ut", lambda value: float(value))
        state.ot = self._deserialise_tuple_key_mapping(payload_mapping.get("ot"), "state.ot", lambda value: float(value))
        state.tau_hat_t = self._deserialise_tuple_key_mapping(payload_mapping.get("tau_hat_t"), "state.tau_hat_t", lambda value: float(value))
        state.support_t = self._deserialise_tuple_key_mapping(payload_mapping.get("support_t"), "state.support_t", lambda value: int(value))
        state.stall = self._deserialise_stall_state(payload_mapping["stall"])
        state.value_weights = self._deserialise_tuple_key_mapping(payload_mapping.get("value_weights"), "state.value_weights", lambda value: float(value))
        state.path_weights = {}
        state.proposal_probs = {}
        state.weighted_mass_total = 0.0
        state.weighted_mass_sq_total = 0.0
        state.log_weighted_mass_total = float("-inf")
        state.log_weighted_mass_sq_total = float("-inf")
        state.t = int(payload_mapping["t"])
        state.Mt = int(payload_mapping["Mt"])
        state.lambda_t = float(payload_mapping["lambda_t"])
        state.R_t = float(payload_mapping["R_t"])
        state.B_t = float(payload_mapping["B_t"])
        state.fit_metrics = self._deserialise_fit_metrics(payload_mapping["fit_metrics"])
        state.recovery = self._deserialise_recovery_state(payload_mapping["recovery"])
        state.termination = self._deserialise_termination_state(payload_mapping["termination"])
        state.pruning_log = [
            self._deserialise_pruning_rule(rule_payload)
            for rule_payload in self._expect_list(payload_mapping.get("pruning_log"), "state.pruning_log")
        ]
        state.total_llm_calls = int(payload_mapping["total_llm_calls"])
        state.cache_hits = int(payload_mapping["cache_hits"])
        state.total_builder_calls = int(payload_mapping.get("total_builder_calls", 0))
        state.builder_errors = list(payload_mapping.get("builder_errors", []))
        state.stage2_progress_history = [
            dict(self._expect_mapping(snapshot_payload, "state.stage2_progress_history[]"))
            for snapshot_payload in self._expect_list(
                payload_mapping.get("stage2_progress_history"),
                "state.stage2_progress_history",
            )
        ]
        state.stage1_output = (
            self._deserialise_stage1_output(payload_mapping["stage1_output"])
            if payload_mapping.get("stage1_output") is not None
            else None
        )
        return state

    def _validate_saved_run_payload(self, payload: dict[str, Any]) -> None:
        pruning_log = payload.get("pruning_log")
        if pruning_log is None:
            return
        for rule_payload in self._expect_list(pruning_log, "run.pruning_log"):
            self._deserialise_pruning_rule(rule_payload)

    def _raise_rerun_required_for_invalid_pruning_rule(
        self,
        exc: ValueError,
        *,
        context: str,
    ) -> None:
        if "invalid single-assignment pruning rule" in str(exc):
            raise RuntimeError(f"{context} contains an invalid single-assignment pruning rule; rerun required.") from exc
        raise exc

    def _runtime_types(self) -> dict[str, Any]:
        from pre_simulation.profile_builder.agents.agent import EvalResult
        from pre_simulation.profile_builder.domain.config import (
            Config,
            DegeneracyConfig,
            MMRConfig,
            PopulationConfig,
            SteeringConfig,
            TerminationConfig,
            ValueConfig,
            VariableConfig,
        )
        from pre_simulation.profile_builder.domain.constraint_pathspace import ConstraintPathSpace
        from pre_simulation.profile_builder.domain.state import (
            FitMetrics,
            Profile,
            PruningRule,
            RecoveryState,
            Stage1Output,
            StallState,
            State,
            TerminationState,
        )

        return {
            "Config": Config,
            "ConstraintPathSpace": ConstraintPathSpace,
            "DegeneracyConfig": DegeneracyConfig,
            "EvalResult": EvalResult,
            "FitMetrics": FitMetrics,
            "MMRConfig": MMRConfig,
            "PopulationConfig": PopulationConfig,
            "Profile": Profile,
            "PruningRule": PruningRule,
            "RecoveryState": RecoveryState,
            "Stage1Output": Stage1Output,
            "StallState": StallState,
            "State": State,
            "SteeringConfig": SteeringConfig,
            "TerminationConfig": TerminationConfig,
            "TerminationState": TerminationState,
            "ValueConfig": ValueConfig,
            "VariableConfig": VariableConfig,
        }

    # ------------------------------------------------------------------
    # Internal helpers: run payload construction
    # ------------------------------------------------------------------

    def _make_state_snapshot(self, state: Any) -> dict[str, Any]:
        """
        Prefer state.snapshot() if the object provides one.
        Fall back to a compact store-owned snapshot.
        """
        snapshot_fn = getattr(state, "snapshot", None)
        if callable(snapshot_fn):
            try:
                snapshot = snapshot_fn()
                return self._to_jsonable(snapshot)
            except Exception:
                pass

        return {
            "run_id": self._get_attr(state, "run_id", default=None),
            "t": int(self._get_attr(state, "t", default=0)),
            "Mt": int(self._get_attr(state, "Mt", default=len(self._get_attr(state, "Gt", default=[])))),
            "lambda_t": self._get_attr(state, "lambda_t", default=None),
            "terminated": bool(self._get_attr(state, "terminated", default=False)),
            "termination_reason": self._get_attr(state, "termination_reason", default=None),
            "needs_mmr": bool(self._get_attr(state, "needs_mmr", default=False)),
            "alive_set_size": self._alive_space_size(state),
            "in_recovery": bool(self._get_attr(state, "in_recovery", default=False)),
            "fit_metrics": self._to_jsonable(self._get_attr(state, "fit_metrics", default=None)),
        }

    def _build_marginal_breakdown(self, profiles: list[Any], config: Any) -> list[dict[str, Any]]:
        """
        Build target vs realised marginal summaries for UI display and audit.
        """
        variable_defs = self._extract_variable_defs(config)
        if not variable_defs:
            return []

        counts: dict[tuple[str, str], int] = {}
        for var_name, values in variable_defs:
            for value in values:
                counts[(str(var_name), str(value))] = 0

        for profile in profiles:
            path = tuple(self._get_attr(profile, "path", default=()))
            if len(path) != len(variable_defs):
                continue
            for idx, (var_name, _) in enumerate(variable_defs):
                counts[(str(var_name), str(path[idx]))] += 1

        n = max(len(profiles), 1)
        output: list[dict[str, Any]] = []

        for var_name, values in variable_defs:
            for value in values:
                target_prop = self._get_target_proportion(config, var_name, value)
                target_count = self._get_target_count(config, var_name, value, n)
                realised_count = counts[(str(var_name), str(value))]
                realised_prop = realised_count / n if profiles else 0.0

                output.append(
                    {
                        "variable": str(var_name),
                        "value": str(value),
                        "target_proportion": target_prop,
                        "realised_proportion": realised_prop,
                        "target_count": target_count,
                        "realised_count": realised_count,
                        "abs_prop_error": abs(realised_prop - target_prop),
                        "abs_count_error": abs(realised_count - target_count),
                    }
                )

        return output

    def _serialise_profile(self, profile: Any) -> dict[str, Any]:
        return {
            "path": list(self._get_field(profile, "path", default=())),
            "narrative": self._to_jsonable(self._get_field(profile, "narrative", default={})),
            "raw_response": self._get_field(profile, "raw_response", default=None),
            "step_accepted": self._get_field(profile, "step_accepted", default=None),
        }

    def _profiles_to_rows(
        self,
        profiles: list[dict[str, Any]],
        variable_defs: list[tuple[str, tuple[str, ...]]],
    ) -> list[dict[str, Any]]:
        """
        Flatten final profiles for CSV/XLSX export.
        """
        rows: list[dict[str, Any]] = []
        var_names = [str(v[0]) for v in variable_defs]

        for idx, profile in enumerate(profiles):
            path = list(profile.get("path", []))
            row: dict[str, Any] = {
                "profile_index": idx,
                "step_accepted": profile.get("step_accepted"),
                "raw_response": profile.get("raw_response"),
                "narrative_json": json.dumps(profile.get("narrative", {}), ensure_ascii=False),
            }

            for i, value in enumerate(path):
                col = var_names[i] if i < len(var_names) else f"path_{i}"
                row[col] = value

            rows.append(row)

        return rows

    def _profile_reporting_rows(
        self,
        profiles: list[dict[str, Any]],
        variable_defs: list[tuple[str, tuple[str, ...]]],
        *,
        agent_type: str,
        first_profile_index: int = 0,
    ) -> list[dict[str, Any]]:
        """Build ordered rich-profile rows for the user-facing CSV only."""
        var_names = [str(variable) for variable, _values in variable_defs]
        rows: list[dict[str, Any]] = []
        for offset, profile in enumerate(profiles):
            path = list(profile.get("path", []))
            row: dict[str, Any] = {
                "profile_index": first_profile_index + offset,
                "agent_type": normalize_agent_type(agent_type),
            }
            for position, value in enumerate(path):
                column = (
                    var_names[position]
                    if position < len(var_names)
                    else f"path_{position}"
                )
                row[column] = value
            row.update(
                {
                    "step_accepted": profile.get("step_accepted"),
                    "narrative_json": json.dumps(
                        profile.get("narrative", {}),
                        ensure_ascii=False,
                    ),
                    "raw_response": profile.get("raw_response"),
                }
            )
            rows.append(row)
        return rows

    def _order_profile_reporting_columns(
        self,
        rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Keep every categorical column ahead of reporting metadata."""
        leading = ("profile_index", "agent_type")
        trailing = ("step_accepted", "narrative_json", "raw_response")
        reserved = set(leading + trailing)
        categorical: list[str] = []
        for row in rows:
            for key in row:
                if key not in reserved and key not in categorical:
                    categorical.append(key)
        columns = [*leading, *categorical, *trailing]
        return [
            {column: row.get(column) for column in columns}
            for row in rows
        ]

    def _profiles_to_ready_for_infusion_rows(
        self,
        profiles: list[dict[str, Any]],
        variable_defs: list[tuple[str, tuple[str, ...]]],
    ) -> list[dict[str, Any]]:
        """
        Flatten builder-sampled profiles into the ingestion shape expected
        by the pathway UI.
        """
        rows: list[dict[str, Any]] = []
        var_names = [str(v[0]) for v in variable_defs]
        validated_payloads: dict[int, dict[str, Any]] = {}
        grouped_profiles: dict[tuple[tuple[str, ...], str], list[tuple[int, dict[str, Any]]]] = {}

        for idx, profile in enumerate(profiles):
            path_values = tuple(str(value) for value in list(profile.get("path", [])))
            raw_response = str(profile.get("raw_response") or "")
            grouped_profiles.setdefault((path_values, raw_response), []).append((idx, profile))

        # A validated narrative is authoritative for current runs. Raw response
        # decoding remains only as a compatibility path for profiles persisted
        # with a legacy builder-validation error. Multiple profiles can share
        # one response, so fallback slots retain stable encounter order.
        for (path_values, raw_response), group_members in grouped_profiles.items():
            first_profile_index = group_members[0][0]
            if len(path_values) != len(var_names):
                raise ValueError(
                    f"Cannot build ready_for_infusion.csv for profile_index {first_profile_index}: "
                    "saved path length does not match the configured variables."
                )
            expected_assignment = {
                var_name: path_values[position]
                for position, var_name in enumerate(var_names)
            }
            needs_raw_recovery = any(
                not isinstance(profile.get("narrative"), dict)
                or bool(profile.get("narrative", {}).get("_builder_error"))
                for _profile_index, profile in group_members
            )
            raw_profiles: list[Any] | None = None
            if needs_raw_recovery:
                raw_profiles = self._extract_builder_raw_profiles_for_export(
                    raw_response,
                    first_profile_index,
                )
                if len(raw_profiles) != len(group_members):
                    raise ValueError(
                        f"Cannot build ready_for_infusion.csv for profile_index {first_profile_index}: "
                        "raw_response 'profiles' count does not match the saved batch size."
                    )

            for slot, (profile_index, profile) in enumerate(group_members):
                narrative = profile.get("narrative")
                candidate = narrative
                source = "validated narrative"
                if not isinstance(narrative, dict) or narrative.get("_builder_error"):
                    candidate = raw_profiles[slot] if raw_profiles is not None else None
                    source = f"raw_response batch slot {slot}"
                if not isinstance(candidate, dict):
                    raise ValueError(
                        f"Cannot build ready_for_infusion.csv for profile_index {profile_index}: "
                        f"{source} contains a non-object profile."
                    )
                try:
                    validated_payloads[profile_index] = validate_builder_profile_payload(
                        candidate,
                        expected_assignment,
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"Cannot build ready_for_infusion.csv for profile_index {profile_index}: {exc}"
                    ) from exc

        for idx in range(len(profiles)):
            sampled_profile = validated_payloads[idx]
            row: dict[str, Any] = {"id": idx}
            for var_name in var_names:
                row[var_name] = sampled_profile[var_name]
            rows.append(row)

        return rows

    def _extract_builder_raw_profiles_for_export(
        self,
        raw_response: Any,
        profile_index: int,
    ) -> list[Any]:
        """Return the repaired builder profiles array for one saved batch."""
        response_text = str(raw_response or "").strip()
        if not response_text:
            raise ValueError(
                f"Cannot build ready_for_infusion.csv for profile_index {profile_index}: "
                "raw_response is empty."
            )
        try:
            return decode_builder_profiles_array(response_text)
        except ValueError as exc:
            message = str(exc)
            if message == "Builder response must decode to a JSON object.":
                detail = "raw_response is not valid repairable JSON."
            elif message == 'Builder response must contain exactly one top-level key: "profiles".':
                detail = 'raw_response must contain exactly one top-level key: "profiles".'
            elif message == "Builder response must include a JSON array in 'profiles'.":
                detail = "raw_response 'profiles' must be a JSON array."
            else:
                detail = message
            raise ValueError(
                f"Cannot build ready_for_infusion.csv for profile_index {profile_index}: "
                f"{detail}"
            ) from exc

    def _build_profile_builder_canonical_rows(
        self,
        ready_for_infusion_rows: list[dict[str, Any]],
        *,
        agent_type: str,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for row in ready_for_infusion_rows:
            canonical_row: dict[str, Any] = {
                "id": row.get("id"),
                "agent_type": normalize_agent_type(agent_type),
            }
            for key, value in row.items():
                if key == "id":
                    continue
                canonical_row[key] = value
            rows.append(canonical_row)
        return rows

    def _build_network_builder_runtime_rows(
        self,
        canonical_profile_rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for row in canonical_profile_rows:
            profile_payload = {
                key: value
                for key, value in row.items()
                if key not in {"id", "agent_type"}
            }
            rows.append(
                {
                    "agent_id": row.get("id"),
                    "agent_type": row.get("agent_type"),
                    "profile": json.dumps(profile_payload, ensure_ascii=False),
                }
            )
        return rows

    def _write_profile_builder_unified_outputs(
        self,
        *,
        run_id: str,
        output_dir: Path,
        run_payload: dict[str, Any],
        canonical_profile_rows: list[dict[str, Any]],
        canonical_network_rows: list[dict[str, Any]],
    ) -> dict[str, str]:
        repo_root = Path(__file__).resolve().parents[3]
        ensure_run_layout(repo_root, run_id)
        stage = profile_builder_stage_paths(repo_root, run_id)
        if stage.raw_dir.exists():
            shutil.rmtree(stage.raw_dir)
        stage.raw_dir.mkdir(parents=True, exist_ok=True)

        profiles_to_memory_path = profiles_profile_builder_to_memory_pathway_path(
            repo_root,
            run_id,
        )
        agents_to_network_path = agents_profile_builder_to_network_builder_path(
            repo_root,
            run_id,
        )
        self._write_csv(profiles_to_memory_path, canonical_profile_rows)
        self._write_csv(agents_to_network_path, canonical_network_rows)
        grounding_manifest = build_agent_grounding_manifest(
            run_id=run_id,
            producer_stage="profile_builder",
            agents=[
                {
                    "source_profile_id": int(row["id"]),
                    "element_id": f"agent-{int(row['id'])}",
                    "agent_type": row["agent_type"],
                    "profile": {
                        key: value
                        for key, value in row.items()
                        if key not in {"id", "agent_type"}
                    },
                    "pathways": None,
                }
                for row in canonical_profile_rows
            ],
        )
        grounding_manifest_path = agent_grounding_profile_builder_path(
            repo_root, run_id
        )
        write_agent_grounding_manifest(
            grounding_manifest_path, grounding_manifest
        )

        shutil.copytree(output_dir, stage.raw_dir, dirs_exist_ok=True)
        run_dir = self.runs_dir / run_id
        for filename in ("run.json", "summary.json", "profiles.json"):
            logical_source = run_dir / filename
            try:
                source = resolve_json_path(logical_source)
            except JsonNotFoundError:
                continue
            shutil.copy2(source, stage.raw_dir / source.name)
        self._write_bulk_json(stage.raw_dir / "run.json", run_payload)

        return {
            "sim_engine_run_dir": str(stage.run_dir.resolve()),
            "profile_builder_raw_dir": str(stage.raw_dir.resolve()),
            "profile_builder_canonical_dir": str(stage.canonical_dir.resolve()),
            "profiles_profile_builder_memory_pathway_csv": str(
                profiles_to_memory_path.resolve()
            ),
            "agents_profile_builder_network_builder_csv": str(
                agents_to_network_path.resolve()
            ),
            "agent_grounding_manifest_json": str(
                grounding_manifest_path.resolve()
            ),
        }

    # ------------------------------------------------------------------
    # Internal helpers: config inspection
    # ------------------------------------------------------------------

    def _extract_variable_defs(self, config: Any) -> list[tuple[str, tuple[str, ...]]]:
        """
        Supports:
            - config.Vk as dict[var_name -> values]
            - config.variables / config.variable_definitions as iterable
        """
        population = self._get_attr(config, "population", default=None)
        if population is not None:
            variables = self._get_attr(population, "variables", default=None)
            if variables is not None:
                output: list[tuple[str, tuple[str, ...]]] = []
                for variable_cfg in variables:
                    name = self._get_attr(variable_cfg, "variable", "name", "var_name", "key", default=None)
                    values = self._get_attr(variable_cfg, "values", "possible_values", "categories", default=None)
                    if name is None or values is None:
                        continue
                    output.append(
                        (
                            str(name),
                            tuple(
                                str(self._get_attr(value_cfg, "value", default=value_cfg))
                                for value_cfg in values
                            ),
                        )
                    )
                if output:
                    return output

        raw = self._get_attr(
            config,
            "Vk",
            "variables",
            "variable_definitions",
            default=None,
        )

        if raw is None:
            return []

        if isinstance(raw, dict):
            return [
                (str(var_name), tuple(str(v) for v in values))
                for var_name, values in raw.items()
            ]

        output: list[tuple[str, tuple[str, ...]]] = []
        for item in raw:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                output.append((str(item[0]), tuple(str(v) for v in item[1])))
                continue

            name = self._get_attr(item, "name", "var_name", "key", default=None)
            values = self._get_attr(item, "values", "possible_values", "categories", default=None)
            if name is None or values is None:
                continue
            output.append((str(name), tuple(str(v) for v in values)))

        return output

    def _extract_variable_defs_from_snapshot(
        self,
        config_snapshot: dict[str, Any],
    ) -> list[tuple[str, tuple[str, ...]]]:
        """
        Same idea as _extract_variable_defs(), but on a JSON-loaded config snapshot.
        """
        population = config_snapshot.get("population")
        if isinstance(population, dict):
            variables = population.get("variables")
            if isinstance(variables, list):
                output: list[tuple[str, tuple[str, ...]]] = []
                for item in variables:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("variable") or item.get("name") or item.get("var_name") or item.get("key")
                    values = item.get("values") or item.get("possible_values") or item.get("categories")
                    if name is None or not isinstance(values, list):
                        continue
                    output.append(
                        (
                            str(name),
                            tuple(
                                str(value.get("value") if isinstance(value, dict) else value)
                                for value in values
                            ),
                        )
                    )
                if output:
                    return output

        raw = (
            config_snapshot.get("Vk")
            or config_snapshot.get("variables")
            or config_snapshot.get("variable_definitions")
        )

        if raw is None:
            return []

        if isinstance(raw, dict):
            return [
                (str(var_name), tuple(str(v) for v in values))
                for var_name, values in raw.items()
            ]

        output: list[tuple[str, tuple[str, ...]]] = []
        for item in raw:
            if isinstance(item, dict):
                name = item.get("name") or item.get("var_name") or item.get("key")
                values = item.get("values") or item.get("possible_values") or item.get("categories")
                if name is not None and values is not None:
                    output.append((str(name), tuple(str(v) for v in values)))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                output.append((str(item[0]), tuple(str(v) for v in item[1])))

        return output

    def _get_target_proportion(self, config: Any, var_name: str, value: str) -> float:
        population = self._get_attr(config, "population", default=None)
        if population is not None:
            variables = self._get_attr(population, "variables", default=None)
            if variables is not None:
                for variable_cfg in variables:
                    if str(self._get_attr(variable_cfg, "variable", default="")) != str(var_name):
                        continue
                    for value_cfg in self._get_attr(variable_cfg, "values", default=[]):
                        if str(self._get_attr(value_cfg, "value", default="")) == str(value):
                            return float(self._get_attr(value_cfg, "target_proportion", default=0.0))

        if isinstance(config, dict):
            population_snapshot = config.get("population")
            if isinstance(population_snapshot, dict):
                for variable_cfg in population_snapshot.get("variables", []):
                    if not isinstance(variable_cfg, dict):
                        continue
                    if str(variable_cfg.get("variable")) != str(var_name):
                        continue
                    for value_cfg in variable_cfg.get("values", []):
                        if isinstance(value_cfg, dict) and str(value_cfg.get("value")) == str(value):
                            return float(value_cfg.get("target_proportion", 0.0))

        tau = self._get_attr(config, "tau", "target_proportions", "target_props", default=None)
        if tau is None:
            return 0.0
        return float(self._lookup_marginal(tau, var_name, value, default=0.0))

    def _get_target_count(self, config: Any, var_name: str, value: str, n: int) -> int:
        population = self._get_attr(config, "population", default=None)
        if population is not None:
            variables = self._get_attr(population, "variables", default=None)
            if variables is not None:
                for variable_cfg in variables:
                    if str(self._get_attr(variable_cfg, "variable", default="")) != str(var_name):
                        continue
                    for value_cfg in self._get_attr(variable_cfg, "values", default=[]):
                        if str(self._get_attr(value_cfg, "value", default="")) == str(value):
                            return int(self._get_attr(value_cfg, "target_count", default=0))

        if isinstance(config, dict):
            population_snapshot = config.get("population")
            if isinstance(population_snapshot, dict):
                for variable_cfg in population_snapshot.get("variables", []):
                    if not isinstance(variable_cfg, dict):
                        continue
                    if str(variable_cfg.get("variable")) != str(var_name):
                        continue
                    for value_cfg in variable_cfg.get("values", []):
                        if isinstance(value_cfg, dict) and str(value_cfg.get("value")) == str(value):
                            return int(value_cfg.get("target_count", 0))

        target_counts = self._get_attr(config, "T", "target_counts", default=None)
        if target_counts is not None:
            return int(self._lookup_marginal(target_counts, var_name, value, default=0))

        # Fallback if only proportions exist.
        target_prop = self._get_target_proportion(config, var_name, value)
        return int(round(target_prop * n))

    def _lookup_marginal(
        self,
        mapping: Any,
        var_name: str,
        value: str,
        default: Any = None,
    ) -> Any:
        """
        Supports:
            - mapping[(var_name, value)]
            - mapping[var_name][value]
            - mapping["var=value"]
            - mapping[value] as weak fallback
        """
        if not isinstance(mapping, dict):
            return default

        if (var_name, value) in mapping:
            return mapping[(var_name, value)]

        if var_name in mapping and isinstance(mapping[var_name], dict) and value in mapping[var_name]:
            return mapping[var_name][value]

        eq_key = f"{var_name}={value}"
        if eq_key in mapping:
            return mapping[eq_key]

        if value in mapping:
            return mapping[value]

        return default

    # ------------------------------------------------------------------
    # Internal helpers: IO
    # ------------------------------------------------------------------

    def _write_json(self, path: Path, payload: Any) -> Path:
        """Write a small or active JSON control file without compression."""
        return atomic_write_json(path, self._to_jsonable(payload)).path

    def _write_bulk_json(self, path: Path, payload: Any) -> Path:
        """Write a bulk JSON artifact directly through gzip."""
        legacy_exists = False
        try:
            legacy_exists = resolve_json_path(path) == path
        except JsonNotFoundError:
            pass
        stored = atomic_write_json_gzip(path, self._to_jsonable(payload))
        if legacy_exists:
            try:
                path.unlink()
            except OSError as exc:
                stored.path.unlink(missing_ok=True)
                raise CompressionError(
                    f"Could not replace legacy Profile JSON {path}: {exc}"
                ) from exc
        return stored.path

    @staticmethod
    def _json_exists(path: Path) -> bool:
        try:
            resolve_json_path(path)
        except JsonNotFoundError:
            return False
        return True

    def _read_json(self, path: Path, *, migrate_legacy: bool = False) -> Any:
        return load_stored_json(path, migrate_legacy=migrate_legacy)

    def _write_csv(self, path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = self._union_fieldnames(rows)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    def _write_xlsx(self, path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        wb = Workbook()
        ws = wb.active
        ws.title = "profiles"

        fieldnames = self._union_fieldnames(rows)
        ws.append(fieldnames)

        for row in rows:
            ws.append([row.get(col) for col in fieldnames])

        wb.save(path)

    # ------------------------------------------------------------------
    # Internal helpers: generic conversion
    # ------------------------------------------------------------------

    def _to_jsonable(self, obj: Any) -> Any:
        """
        Conservative recursive serialiser for config, profiles, metrics, rules, etc.
        """
        if obj is None or isinstance(obj, (str, int, float, bool)):
            return obj

        if isinstance(obj, Path):
            return str(obj)

        if isinstance(obj, datetime):
            return obj.astimezone(UTC).isoformat()

        if is_dataclass(obj):
            return self._to_jsonable(asdict(obj))

        if isinstance(obj, dict):
            return {
                self._stringify_key(k): self._to_jsonable(v)
                for k, v in obj.items()
            }

        if isinstance(obj, (list, tuple, set)):
            return [self._to_jsonable(v) for v in obj]

        # numpy-like support without importing numpy directly
        if hasattr(obj, "tolist") and callable(obj.tolist):
            try:
                return obj.tolist()
            except Exception:
                pass

        if hasattr(obj, "__dict__"):
            return {
                k: self._to_jsonable(v)
                for k, v in vars(obj).items()
                if not k.startswith("_")
            }

        return repr(obj)

    def _stringify_key(self, key: Any) -> str:
        if isinstance(key, tuple):
            return "::".join(str(x) for x in key)
        return str(key)

    def _union_fieldnames(self, rows: list[dict[str, Any]]) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()

        for row in rows:
            for key in row.keys():
                if key not in seen:
                    ordered.append(key)
                    seen.add(key)

        return ordered

    def _ensure_run_id(self, state: Any) -> str:
        existing = self._get_attr(state, "run_id", default=None)
        if existing:
            return str(existing)

        new_id = self._new_run_id()
        # state is explicitly mutable by design, so attaching run_id is fine
        setattr(state, "run_id", new_id)
        return new_id

    def _new_run_id(self) -> str:
        date_str = datetime.now(UTC).strftime("%d%m%Y")
        return f"run_{date_str}_{uuid.uuid4().hex[:8]}"

    def _utc_now(self) -> str:
        return datetime.now(UTC).isoformat()

    def _require_attr(self, obj: Any, name: str) -> Any:
        if not hasattr(obj, name):
            raise AttributeError(f"{type(obj).__name__} has no attribute '{name}'")
        return getattr(obj, name)

    def _get_attr(self, obj: Any, *names: str, default: Any = None) -> Any:
        for name in names:
            if hasattr(obj, name):
                return getattr(obj, name)
        return default

    def _get_field(self, obj: Any, *names: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            for name in names:
                if name in obj:
                    return obj[name]
            return default
        return self._get_attr(obj, *names, default=default)

    def _expect_mapping(self, obj: Any, field_name: str) -> dict[str, Any]:
        if not isinstance(obj, dict):
            raise TypeError(f"{field_name} must be a JSON object.")
        return obj

    def _expect_list(self, obj: Any, field_name: str) -> list[Any]:
        if not isinstance(obj, list):
            raise TypeError(f"{field_name} must be a JSON array.")
        return obj

    def _normalise_cache_target(self, filepath: str | Path | None) -> Path:
        target = Path(filepath) if filepath is not None else self.default_cache_path
        if target.suffix.lower() == ".pkl":
            raise RuntimeError(
                f"Legacy pickle cache files are unsupported: {target}. Delete the .pkl file and use JSON-only persistence."
            )
        return target

    def _legacy_pickle_path_for(self, target: Path) -> Path:
        if target.suffix:
            return target.with_suffix(".pkl")
        return Path(f"{target}.pkl")

    def _assert_no_legacy_cache_pickle(self, target: Path) -> None:
        legacy_path = self._legacy_pickle_path_for(target)
        if legacy_path.exists():
            raise RuntimeError(
                f"Legacy pickle cache is unsupported: {legacy_path}. Delete the .pkl file before continuing."
            )

    def _assert_no_legacy_checkpoint_pickles(self, ckpt_dir: Path, run_id: str) -> None:
        legacy_paths = sorted(ckpt_dir.glob("*.pkl"))
        if legacy_paths:
            legacy_list = ", ".join(str(path) for path in legacy_paths)
            raise RuntimeError(
                f"Legacy pickle checkpoints are unsupported for run '{run_id}': {legacy_list}. "
                "Delete the .pkl checkpoint files before continuing."
            )

    def _safe_len(self, obj: Any) -> int | None:
        try:
            return None if obj is None else len(obj)
        except Exception:
            return None

    def _alive_space_size(self, state: Any) -> int | None:
        alive_space = self._get_attr(state, "alive_space", default=None)
        if alive_space is not None:
            alive_count = getattr(alive_space, "alive_count", None)
            if callable(alive_count):
                try:
                    return int(alive_count())
                except Exception:
                    pass
        return self._safe_len(self._get_attr(state, "At", default=None))


# ---------------------------------------------------------------------------
# Standalone helpers — public API
# ---------------------------------------------------------------------------


def build_parameter_updates_dataframe(
    progress_history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten per-step progress snapshots into tabular rows for CSV export.

    Returns one row per optimiser step.  Scalar columns capture the core
    iteration state; additional ``weight_{variable}_{value}`` columns
    record the per-value steering weight from the marginals breakdown.
    """
    rows: list[dict[str, Any]] = []
    for snapshot in progress_history:
        fit = dict(snapshot.get("fit_metrics", {}) or {})
        row: dict[str, Any] = {
            "step": snapshot.get("step"),
            "accepted_count": snapshot.get("accepted_count"),
            "alive_count": snapshot.get("alive_count"),
            "lambda_t": snapshot.get("lambda_t"),
            "R_t": snapshot.get("R_t"),
            "best_e_inf": snapshot.get("best_e_inf"),
            "e_inf": fit.get("e_inf"),
            "e_1": fit.get("e_1"),
            "e_count": fit.get("e_count"),
            "ess": snapshot.get("ess"),
            "rho": snapshot.get("rho"),
            "in_recovery": snapshot.get("in_recovery"),
        }
        for m in snapshot.get("marginals", []):
            col = f"weight_{m.get('variable', '')}_{m.get('value', '')}"
            row[col] = m.get("value_weight")
        rows.append(row)
    return rows
