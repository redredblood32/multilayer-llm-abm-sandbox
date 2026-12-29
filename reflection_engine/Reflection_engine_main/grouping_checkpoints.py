"""Read-only grouping progress for a detached dataset measurement."""

from contextlib import closing
from functools import lru_cache
import json
import re
import sqlite3

from .llm.llm_model_capabilities_reflection import llm_options_for_role, llm_options_from_reflection_configuration
from .processing.hierarchical_consolidator import _safe_path_component, policy_from_options


@lru_cache(maxsize=32)
def _frozen_input(path, version):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=32)
def _policy(path, version):
    configuration = _frozen_input(path, version)["llm_configuration"]
    options = llm_options_from_reflection_configuration(configuration)
    return policy_from_options(llm_options_for_role(options, "consolidation")).compatibility_sha256()


_BUNDLE = re.compile(r"BUNDLE-(?:BROAD-L(\d+)-B\d+|FINAL-L(\d+))\.json")


@lru_cache(maxsize=8192)
def _validated_level(path, version):
    record = json.loads(path.read_bytes())
    manifest = record.get("manifest", {})
    if (record.get("status") == "validated" and record.get("kind") == "bundle"
            and record.get("policy_sha256") == path.parent.name
            and manifest.get("bundle_id") == path.stem
            and record.get("input_sha256") == manifest.get("input_sha256")):
        return int(manifest["level"])
    return None


@lru_cache(maxsize=96)
def _pass_counts(directory, version):
    counts = {}
    for path in directory.glob("BUNDLE-*.json"):
        if _BUNDLE.fullmatch(path.name):
            level = _validated_level(path, path.stat().st_mtime_ns)
            if level is not None:
                counts[level] = counts.get(level, 0) + 1
    if counts:
        level = max(counts)
        return level, counts[level]
    return 0, 0


@lru_cache(maxsize=8192)
def _validated_embedding(path, version):
    head = json.loads(path.read_bytes())
    return (head.get("kind") == "semantic_embedding_batch" and head.get("status") == "validated"
            and head.get("input_sha256") == path.parent.name
            and path.stem == f"batch-{head['batch_index']:06d}")


@lru_cache(maxsize=96)
def _embedding_count(directory, version):
    return sum(_validated_embedding(path, path.stat().st_mtime_ns)
               for path in directory.glob("batch-*.json") if re.fullmatch(r"batch-\d+", path.stem))


def _legacy_activity(directory):
    level, done = _pass_counts(directory, directory.stat().st_mtime_ns)
    # A new pass embeds its labels before its first grouping bundle exists.
    stages = []
    for path in (directory / "_semantic_embedding").glob("semantic-*-L*"):
        match = re.fullmatch(r"semantic-(?:initial|level|final)-L(\d+)", path.name)
        if match and int(match[1]) > level:
            stages.append((int(match[1]), path))
    if stages:
        next_level, stage = max(stages)
        inputs = list(stage.glob("[0-9a-f]" * 64))
        if len(inputs) == 1:
            batches = _embedding_count(inputs[0], inputs[0].stat().st_mtime_ns)
            return "embedding", next_level, batches
    return ("grouping" if level else "preparing"), level, done


def read_grouping_checkpoints(execution, snapshot):
    """Reconcile the commit/event gap. Older workers also need hierarchy detail."""
    root = execution.run_dir / "dataset_measurement"
    db = root / "measurement.sqlite3"
    if not db.is_file():
        return None
    grouped = None
    try:
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as conn:
            rows = dict(conn.execute(
                "SELECT name,payload FROM metadata WHERE name IN ('agent_types','binding') OR name GLOB 'consolidated:*'"
            ))
        binding = json.loads(rows.get("binding", "{}"))
        expected = {"source": execution.payload["execution_json_sha256"],
                    "model": execution.payload["llm_configuration_sha256"]}
        frozen = execution.run_dir / "measurement_execution" / "frozen_input.json"
        version = frozen.stat().st_mtime_ns
        saved_input = _frozen_input(frozen, version)
        if "embedding" in saved_input:
            from .reflection_execution_store import canonical_sha256
            expected["embedding"] = canonical_sha256(saved_input["embedding"])
        if "labelling_codebook" in saved_input["llm_configuration"]:
            expected.update({key: saved_input[key] for key in ("labelling_method", "codebook_sha256")})
            # Older source-aware workers saved only the method and codebook.
            if "atomic_policy_sha256" in saved_input:
                expected["atomic_policy_sha256"] = saved_input["atomic_policy_sha256"]
        if binding != expected:
            return None
        types = json.loads(rows.get("agent_types", "[]"))
        pending = [row for row in types if rows.get("consolidated:" + row["normalized_agent_type"]) != "true"]
        grouped = len(types) - len(pending)
        if not pending:
            return grouped, None
        active = pending[0]
        if (snapshot.get("grouping") or {}).get("agent_type_id") == active["agent_type_id"]:
            return grouped, None
        policy = _policy(frozen, version)
        directory = (root / "hierarchy" / _safe_path_component(execution.payload["source_run_id"])
                     / _safe_path_component(active["agent_type_id"]) / policy)
        if not directory.is_dir():
            return grouped, None
        activity, level, done = _legacy_activity(directory)
        return grouped, {
            "agent_type": active["agent_type"], "agent_type_id": active["agent_type_id"],
            "activity": activity, "level": level,
            "completed": done, "total": None,
        }
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError):
        # The next poll can retry a busy store or a checkpoint being replaced.
        return (grouped, None) if grouped is not None else None
