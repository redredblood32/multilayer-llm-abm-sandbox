"""Immutable survey objects; a small respondent checkpoint is the commit point.

Only requests explicitly opting into STORAGE_VERSION write this format. Object
paths are derived from hashes, never supplied by a model or read from a manifest.
Unreferenced objects are harmless after an interrupted publication.
"""
import copy
import re
from collections import OrderedDict

from shared_json_io import atomic_write_json_gzip, load_json, resolve_json_path
from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint, _fsync_directory
from .harness import CHECKPOINT_VERSION
from .harness.memory import ledger_rows
from .harness.execution import validate_new_unit

STORAGE_VERSION = "pathway_survey_storage.v2"
CHECKPOINT_V2 = "pathway_survey_respondent.v2"
OWNER_KEYS = ("project_id", "sim_id", "agent_id", "source_fingerprint")


class IntegrityError(ValueError):
    pass


def atomic_write_json(path, value):
    """Compatibility seam for tests/instrumentation; immutable objects gzip."""
    return atomic_write_json_gzip(path, value)


class Objects:
    def __init__(self, directory):
        self.directory = directory / "objects"
        self._verified = OrderedDict()

    @staticmethod
    def _signature(path):
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size

    def path(self, digest):
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise IntegrityError("Invalid survey object fingerprint")
        return self.directory / digest[:2] / (digest + ".json")

    def read(self, digest):
        logical_path = self.path(digest)
        try:
            value = load_json(
                logical_path,
                expected_type=dict,
                validator=lambda payload: json_fingerprint(payload) == digest,
                migrate_legacy=True,
            )
            physical_path = resolve_json_path(logical_path)
        except (OSError, ValueError, RuntimeError) as exc:
            raise IntegrityError(
                f"Survey object {digest} has an unavailable or invalid fingerprint"
            ) from exc
        if json_fingerprint(value) != digest:
            raise IntegrityError(f"Survey object {digest} fingerprint changed")
        self._verified[digest] = self._signature(physical_path)
        self._verified.move_to_end(digest)
        while len(self._verified) > 1024:
            self._verified.popitem(last=False)
        return value

    def put(self, value):
        digest = json_fingerprint(value)
        logical_path = self.path(digest)
        try:
            physical_path = resolve_json_path(logical_path)
        except FileNotFoundError:
            physical_path = None
        except RuntimeError as exc:
            raise IntegrityError(
                f"Survey object {digest} has conflicting representations"
            ) from exc
        if physical_path is not None:
            if self._verified.get(digest) != self._signature(physical_path):
                self.read(digest)  # Never overwrite a corrupt immutable object.
        else:
            path = logical_path
            # Persist newly created directory entries too, before a checkpoint
            # can refer to objects in them. File fsync alone is insufficient.
            if not self.directory.exists():
                self.directory.mkdir(parents=True, exist_ok=True)
                _fsync_directory(self.directory.parent)
            if not path.parent.exists():
                path.parent.mkdir(exist_ok=True)
                _fsync_directory(self.directory)
            stored = atomic_write_json(path, value)
            self._verified[digest] = self._signature(stored.path)
            while len(self._verified) > 1024:
                self._verified.popitem(last=False)
        return digest

    def memory_write(self, memory):
        value = {k: copy.deepcopy(v) for k, v in memory.items() if k != "summaries"}
        value["summary_refs"] = {key: self.put({"summary": text}) for key, text in memory.get("summaries", {}).items()}
        return self.put(value)

    def memory_read(self, digest):
        value = self.read(digest)
        refs = value.pop("summary_refs")
        value["summaries"] = {key: self.read(ref)["summary"] for key, ref in refs.items()}
        return value

    def answer_write(self, unit, owner):
        packed = copy.deepcopy(unit)
        packed["storage_owner"] = {key: owner[key] for key in OWNER_KEYS}
        for item in packed["catalogue"].values():
            if item["family"] == "L":
                source = item["source"]
                source["visible_ref"] = self.put(source.pop("visible"))
        return {"question_index": unit["question_index"], "question_id": unit["question"]["question_id"],
                "owner_fingerprint": json_fingerprint({key: owner[key] for key in OWNER_KEYS}),
                "object_ref": self.put(packed), "logical_hash": json_fingerprint(unit),
                "answer_fingerprint": json_fingerprint(unit["answer"]),
                "ledger_ref": self.put(ledger_rows([unit])[0])}

    def answer_read(self, reference, owner):
        unit = self.read(reference["object_ref"])
        if unit.pop("storage_owner", None) != {key: owner[key] for key in OWNER_KEYS}:
            raise IntegrityError("Cross-agent survey object reference")
        for item in unit["catalogue"].values():
            if any(item["owner"].get(key) != owner[key] for key in OWNER_KEYS):
                raise IntegrityError("Cross-agent survey object reference")
            if item["family"] == "L":
                source = item["source"]
                source["visible"] = self.read(source.pop("visible_ref"))
                if json_fingerprint(source["visible"]) != item["fingerprint"]:
                    raise IntegrityError("Ledger snapshot fingerprint changed")
        if (json_fingerprint(unit) != reference["logical_hash"]
                or json_fingerprint(unit["answer"]) != reference["answer_fingerprint"]
                or unit["question_index"] != reference["question_index"]
                or unit["question"]["question_id"] != reference["question_id"]):
            raise IntegrityError("Answer reference does not match its immutable object")
        return unit


def check_header(header):
    required = {"answer_refs", "memory_ref", "revision", "next_question_index", "status", *OWNER_KEYS}
    if not required.issubset(header) or not isinstance(header["answer_refs"], list):
        raise IntegrityError("Survey checkpoint is missing its reference metadata")
    refs = header["answer_refs"]
    fields = {"question_index", "question_id", "object_ref", "logical_hash", "answer_fingerprint", "ledger_ref", "owner_fingerprint"}
    if any(not isinstance(r, dict) or not fields.issubset(r) for r in refs):
        raise IntegrityError("Survey answer reference is incomplete")
    hashes = [header["memory_ref"], *(r[key] for r in refs for key in
        ("object_ref", "logical_hash", "answer_fingerprint", "ledger_ref", "owner_fingerprint"))]
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None for value in hashes):
        raise IntegrityError("Survey checkpoint contains an invalid object fingerprint")
    if (type(header["revision"]) is not int or header["revision"] < 0
            or type(header["next_question_index"]) is not int
            or not isinstance(header["status"], str) or header["status"] not in {"queued", "running", "completed", "failed", "cancelled"}
            or any(type(r["question_index"]) is not int or not isinstance(r["question_id"], str) or not r["question_id"] for r in refs)
            or len({r["question_id"] for r in refs}) != len(refs)):
        raise IntegrityError("Survey checkpoint progress metadata is invalid")
    if header["next_question_index"] != len(refs) or any(r["question_index"] != i for i, r in enumerate(refs)):
        raise IntegrityError("Survey checkpoint cursor or answer reference order is invalid")
    owner = json_fingerprint({key: header[key] for key in OWNER_KEYS})
    if any(ref.get("owner_fingerprint") != owner for ref in refs):
        raise IntegrityError("Cross-agent survey answer reference")


def materialize(objects, header, *, runtime=False):
    check_header(header)
    result = {k: copy.deepcopy(v) for k, v in header.items() if k not in {"answer_refs", "memory_ref"}}
    result["schema_version"] = CHECKPOINT_VERSION
    result["memory"] = objects.memory_read(header["memory_ref"])
    if runtime:
        result["_answer_refs"] = copy.deepcopy(header["answer_refs"])
        result["_ledger_rows"] = []
        # Verify saved history once on resume, one answer at a time. Reconstruct
        # canonical row ordering, exactly as the original execution adapter does.
        for reference in header["answer_refs"]:
            unit = objects.answer_read(reference, header)
            row = ledger_rows([unit])[0]
            if objects.read(reference["ledger_ref"]) != row:
                raise IntegrityError("Ledger reference does not match its committed answer")
            result["_ledger_rows"].append(row)
    else:
        result["answers"] = [objects.answer_read(r, header) for r in header["answer_refs"]]
    return result


def prepare(objects, candidate, current, request, state, plan):
    """Validate and stage objects, without changing the checkpoint or any history."""
    source = next((s for s in request["agents"] if str(s["agent_id"]) == candidate["agent_id"]), None)
    if (source is None or candidate["project_id"] != str(request["project_id"])
            or candidate["sim_id"] != state["sim_id"] or candidate["source_fingerprint"] != source["fingerprint"]
            or candidate["harness_version"] != request["harness_version"]):
        raise ValueError("Checkpoint owner/source mismatch")
    refs = copy.deepcopy(current["answer_refs"]) if current else []
    if "_answer_refs" in candidate:
        if candidate["_answer_refs"] != refs:
            raise ValueError("Checkpoint must preserve committed answer references")
        rows = candidate["_ledger_rows"]
        if len(rows) != len(refs) or any(json_fingerprint(row) != ref["ledger_ref"] for row, ref in zip(rows, refs)):
            raise ValueError("Checkpoint must preserve committed ledger rows")
        unit = candidate.get("_pending_unit")
    else:
        answers = candidate["answers"]
        if (len(answers) not in {len(refs), len(refs) + 1}
                or any(json_fingerprint(u) != r["logical_hash"] for u, r in zip(answers, refs))):
            raise ValueError("Checkpoint must preserve committed answers and append at most one")
        unit = answers[-1] if len(answers) > len(refs) else None
    if candidate["next_question_index"] != len(refs) + (unit is not None):
        raise ValueError("Question cursor does not match committed answers")
    if unit is not None:
        validate_new_unit(unit, candidate, refs, plan)
        refs.append(objects.answer_write(unit, candidate))
    header = {k: copy.deepcopy(v) for k, v in candidate.items()
              if not k.startswith("_") and k not in {"answers", "memory"}}
    header.update(schema_version=CHECKPOINT_V2, answer_refs=refs,
                  memory_ref=objects.memory_write(candidate["memory"]))
    return header, unit
