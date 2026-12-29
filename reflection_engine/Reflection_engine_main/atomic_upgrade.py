"""Verify legacy evidence and atomically activate a new work directory under the run lease."""
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from shared_json_io import platform_io

from . import reflection_measurement as core
from .imported_dataset import open_dataset
from .llm_agents.agent_atomic_labeler import validate_atomic_response
from .processing.answer_signal_processing import _atomic_item_input_sha256
from .reflection_execution_store import (ReflectionExecutionCheckpointSession, ReflectionExecutionCorrupt,
                                         canonical_sha256, durable_json_replace)


def upgraded_session(old, loaded):
    policy = loaded["upgrade_policy"]
    destination = old.work_dir / policy
    binding = {"from": old.policy_sha256, "to": policy,
               "frozen_sha256": canonical_sha256(loaded["frozen"])}
    def session(path):
        return ReflectionExecutionCheckpointSession(old.store, old.run_id, policy, work_dir=path)

    if destination.exists():
        try:
            receipt = json.loads((destination / "upgrade.json").read_bytes())
        except (OSError, ValueError) as error:
            raise ReflectionExecutionCorrupt("Cannot read the atomic policy upgrade record.") from error
        if receipt.get("binding") != binding:
            raise ReflectionExecutionCorrupt("Atomic policy upgrade input or policy differs.")
        return session(destination)

    staging = Path(tempfile.mkdtemp(dir=old.work_dir, prefix=".upgrading-"))
    try:
        try:
            counts = _verify_and_copy(old, session(staging), loaded)
        except (ValueError, KeyError, TypeError) as error:
            raise ReflectionExecutionCorrupt("Malformed legacy atomic evidence or attempt record.") from error
        durable_json_replace(staging / "upgrade.json", {"binding": binding, **counts})
        os.replace(staging, destination)
        platform_io.sync_directory(old.work_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return session(destination)


def _verify_and_copy(old, target, loaded):
    """Read original segments from the immutable import, independently of SQLite outcomes."""
    ref = loaded["uploaded"]["execution_json"]
    hashes = {}
    accepted = set()
    with open_dataset(ref) as reader:
        scopes = {row["normalized_agent_type"]: "scope::" + row["agent_type_id"]
                  for row in core._agent_type_records(reader.iter_agents())}
        for context in reader.iter_normalized_contexts():
            for unit in context.answer_units:
                unit.cohort_id = scopes[core._normalized_text(unit.agent_type, field="agent_type")]
                unit.comparison_group_id = unit.cohort_id
                for step in unit.chain_steps:
                    key = step.chain_step_id
                    digest = _atomic_item_input_sha256(unit, step)
                    hashes[key] = digest
                    path = old._work_path("atomic_items", key, digest)
                    if not path.exists():
                        continue
                    output = old.load_work("atomic_items", key, digest)
                    if not output or not isinstance(output.get("attempts"), list):
                        raise ReflectionExecutionCorrupt(f"Invalid accepted evidence checkpoint for {key}.")
                    try:
                        canonical = validate_atomic_response({"atoms": output["atoms"]}, step.rendered_segment_text)
                    except (KeyError, ValueError, TypeError) as error:
                        raise ReflectionExecutionCorrupt(f"Accepted evidence fails source validation for {key}.") from error
                    if canonical != output["atoms"]:
                        raise ReflectionExecutionCorrupt(f"Accepted evidence offsets differ for {key}.")
                    accepted.add(key)
                    target.save_work("atomic_items", key, digest, output)
    if len(accepted) != sum(1 for _ in (old.work_dir/"atomic_items").glob("*.json")):
        raise ReflectionExecutionCorrupt("An accepted checkpoint does not belong to the frozen source.")
    db_path = old.run_dir / "dataset_measurement" / "measurement.sqlite3"
    if db_path.exists():
        db = sqlite3.connect(db_path.as_uri()+"?mode=ro", uri=True)
        try:
            for key, payload in db.execute("SELECT item_key,payload FROM rows WHERE kind='_step_outcome'"):
                row = json.loads(payload)
                if not row.get("error"):
                    item = target.load_work("atomic_items", key, hashes[key]) if key in accepted else None
                    if not item or row["atoms"] != item["atoms"]:
                        raise ReflectionExecutionCorrupt(f"Saved step and accepted checkpoint disagree for {key}.")
        finally:
            db.close()
    for path in (old.work_dir/"atomic_attempts").glob("*.json"):
        record = json.loads(path.read_bytes())
        key, digest = record["key"], record["input_sha256"]
        output = old.load_work("atomic_attempts", key, digest)
        if not output or hashes.get(output["chain_step_id"]) != digest:
            raise ReflectionExecutionCorrupt(f"Invalid attempt history for {key}.")
        target.save_work("atomic_attempts", key, digest, output)
    return {"accepted_steps":len(accepted)}
