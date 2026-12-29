"""Bounded-memory reads of immutable completed runs and their audit bundles."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re
from decimal import Decimal

import ijson
from ijson.common import ObjectBuilder

from pre_simulation.pathway_builder.checkpoints.models import ArtifactReference, validate_artifact_reference
from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint
from . import REPORT_VERSION


def safe_id(value):
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value) or value in {".", ".."}:
        raise ValueError("Invalid report source identifier")
    return value


def inside(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Report source lies outside its saved run")
    return path


def open_json(path):
    path = Path(path)
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


def json_numbers(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {key: json_numbers(child) for key, child in value.items()}
    if isinstance(value, list):
        return [json_numbers(child) for child in value]
    return value


def selected_values(path, wanted, visit=None):
    """Yield selected scalar/subtree values; all other JSON is skipped in-stream."""
    with open_json(path) as stream:
        builder, root_prefix, depth = None, None, 0
        for prefix, event, value in ijson.parse(stream):
            if visit is not None:
                visit(prefix, event, value)
            if builder is not None:
                builder.event(event, value)
                if event in {"start_map", "start_array"}:
                    depth += 1
                elif event in {"end_map", "end_array"}:
                    depth -= 1
                if depth == 0:
                    yield root_prefix, json_numbers(builder.value)
                    builder = None
            elif event != "map_key" and wanted(prefix):
                if event in {"start_map", "start_array"}:
                    builder, root_prefix, depth = ObjectBuilder(), prefix, 1
                    builder.event(event, value)
                elif event not in {"end_map", "end_array"}:
                    yield prefix, json_numbers(value)


def small_fields(path, prefix="", exclude=()):
    lead = prefix + "." if prefix else ""
    return {key[len(lead):]: value for key, value in selected_values(path,
        lambda key: key.startswith(lead) and "." not in key[len(lead):]
        and bool(key[len(lead):]) and key[len(lead):] not in exclude)}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stamp(path):
    info = Path(path).stat()
    return [info.st_size, info.st_mtime_ns]


def read_run(builder_dir, project_id, run_id, *, child=False):
    run_id = safe_id(run_id)
    directory = inside(builder_dir, Path(builder_dir) / "runs" / run_id)
    checkpoint_path = inside(directory, directory / "checkpoints/latest.json")
    checkpoint = json.loads(checkpoint_path.read_text())
    if (str(checkpoint.get("project_id")) != str(project_id) or checkpoint.get("run_id") != run_id
            or checkpoint.get("status") != "completed" or checkpoint.get("phase") != "complete"):
        raise ValueError(f"Run {run_id} is not a matching completed run")
    reference = ArtifactReference.from_dict(checkpoint["state_file"])
    inside(directory, directory / reference.path)
    state_path = validate_artifact_reference(reference, run_dir=directory)
    # Never hydrate the controller's potentially enormous audit state.
    state = small_fields(state_path, exclude=("controller", "progress", "cursor"))
    if (str(state.get("project_id")) != str(project_id) or state.get("run_id") != run_id
            or state.get("sequence") != checkpoint.get("sequence") or state.get("phase") != "complete"):
        raise ValueError("Completed report source checkpoint identity mismatch")
    artifacts, files = {}, [checkpoint_path, state_path]
    gaps = []
    for key, raw in state.get("artifacts", {}).items():
        if key != "input" and not key.startswith("output."):
            continue
        ref = ArtifactReference.from_dict(raw)
        inside(directory, directory / ref.path)
        try:
            path = validate_artifact_reference(ref, run_dir=directory)
        except FileNotFoundError:
            if not child and key in {"input", "output.bundle_json", "output.pathways_csv"}:
                raise
            gaps.append(f"Run {run_id}: optional artifact {key} was not available.")
            continue
        artifacts[key] = path
        files.append(path)
    for required in ("output.bundle_json", "output.pathways_csv"):
        if required not in artifacts and not child:
            raise ValueError(f"Run {run_id} has no {required}")
    frozen = small_fields(artifacts["input"], "data", ("profiles", "source_grounding_manifest")) if "input" in artifacts else {}
    if not frozen:
        gaps.append(f"Run {run_id}: frozen request parameters were not recorded.")
    metadata_path = directory / "run.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if metadata_path.exists():
        files.append(metadata_path)
    # Older publications did not register the grounding manifest separately.
    for name in ("agent_grounding_manifest.json", "pathway_order_batch_result.json"):
        if not any(path.name in {name, name + ".gz"} for path in artifacts.values()):
            path = directory / "outputs" / name
            if not path.exists():
                path = Path(str(path) + ".gz")
            if path.exists():
                artifacts[name] = inside(directory, path)
                files.append(path)
    return {"run_id": run_id, "directory": directory, "checkpoint": checkpoint,
            "frozen": frozen, "metadata": metadata, "artifacts": artifacts, "files": files,
            "gaps": gaps, "child": child}


def discover(builder_dir, project_id, run_id):
    """Follow saved child IDs, never the current active run or UI configuration."""
    builder_dir = Path(builder_dir).resolve()
    parent = read_run(builder_dir, project_id, run_id)
    bundle = parent["artifacts"]["output.bundle_json"]
    linkage = dict(selected_values(bundle, lambda p: p == "pathway_order")).get("pathway_order", {})
    batch = linkage.get("batch_result") or {}
    definitions = {str(item["order_id"]): item for item in linkage.get("order_definitions", [])}
    if not definitions:
        definitions = {str(item["order_id"]): item for item in parent["frozen"].get("orders", [])}
    orders, seen = [], set()
    for summary in batch.get("orders", []):
        oid, child_id = safe_id(summary["order_id"]), safe_id(summary["child_run_id"])
        if oid in seen or any(item["run_id"] == child_id for item in orders):
            raise ValueError("Duplicate order or child run in completed batch")
        seen.add(oid)
        definition = definitions.get(oid, {})
        try:
            child_run = read_run(builder_dir, project_id, child_id, child=True)
        except FileNotFoundError:
            child_run = {"run_id": child_id, "directory": inside(builder_dir, builder_dir / "runs" / child_id),
                         "frozen": {}, "metadata": {}, "artifacts": {}, "files": [], "child": True,
                         "gaps": [f"{oid}: historical child-run diagnostics are unavailable. Final results and saved requested parameters remain available."]}
        if definition and str(definition.get("agent_type")) != str(summary.get("agent_type")):
            raise ValueError("Order type differs from its completed summary")
        child_run.update(order_id=oid, agent_type=str(summary.get("agent_type") or "Not recorded"),
                         definition=definition, summary=summary)
        orders.append(child_run)
    if not orders:
        parent.update(order_id=safe_id(linkage.get("order_id") or "O1"),
                      agent_type=str(linkage.get("agent_type") or "Not recorded"), definition={}, summary={})
        orders = [parent]
    batch_id = batch.get("batch_run_id") or parent["frozen"].get("batch_run_id")
    logs = []
    for run in [parent] + [item for item in orders if item is not parent]:
        event = run["directory"] / "events.jsonl"
        if event.exists():
            logs.append((run["run_id"], inside(builder_dir, event)))
    if batch_id:
        for path in sorted((builder_dir / "runtime/runs").glob("*/state.json")):
            try:
                state = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if state.get("pathway_batch_id") == batch_id and str(state.get("project_id")) == str(project_id):
                for candidate in (path, path.parent / "worker.log", path.parent / "progress/pathway.jsonl"):
                    if candidate.exists():
                        logs.append((path.parent.name, inside(builder_dir, candidate)))
    files = set(parent["files"])
    for order in orders:
        files.update(order["files"])
    files.update(path for _, path in logs)
    sources = [{"path": str(path), "sha256": file_hash(path), "stamp": stamp(path)} for path in sorted(files)]
    fingerprint = json_fingerprint({"version": REPORT_VERSION, "project": str(project_id), "run": run_id,
                                    "sources": [{"path": x["path"], "sha256": x["sha256"]} for x in sources]})
    return {"parent": parent, "orders": orders, "logs": logs, "sources": sources,
            "fingerprint": fingerprint, "batch_id": batch_id,
            "gaps": list(dict.fromkeys(gap for item in [parent] + orders for gap in item["gaps"]))}
