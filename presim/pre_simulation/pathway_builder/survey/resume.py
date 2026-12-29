"""Durable native question stages; the coordinator is the only writer.

Stage manifests are independent of answer revisions: status transitions may
change a revision, but never the frozen inputs or committed answer history.
"""
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, json_fingerprint
from .json_io import read_json_object
from .storage_v2 import IntegrityError
from .harness.calls import Cancelled

VERSION = "pathway_survey_stages.v1"
STAGES = ("memory", "decomposition", "context", "result")


def manifest_path(store, agent_id):
    return store.directory / "resume" / (json_fingerprint(str(agent_id)) + ".json")


def read_manifest(store, agent_id):
    path = manifest_path(store, agent_id)
    if not path.exists():
        return None
    value = read_json_object(path)
    if value.get("schema_version") != VERSION or value.get("agent_id") != str(agent_id):
        raise IntegrityError("Invalid survey subtask checkpoint")
    return value


def binding(store, record, shared):
    history = ([r["logical_hash"] for r in record["_answer_refs"]]
               if "_answer_refs" in record else
               [json_fingerprint(u) for u in record["answers"]])
    return json_fingerprint({
        "input": store.state()["input_fingerprint"], "plan": shared,
        "owner": {k: record[k] for k in ("project_id", "sim_id", "agent_id", "source_fingerprint")},
        "question_index": record["next_question_index"], "history": history,
        "memory": record["memory"],
    })


class Stages:
    def __init__(self, store, attempt_id, record, shared):
        self.store, self.attempt_id = store, attempt_id
        self.agent_id = record["agent_id"]
        self.revision = record["revision"]
        self.generation = record.get("retry_generation", 0)
        self.index = record["next_question_index"]
        self.path = manifest_path(store, self.agent_id)
        self.binding = binding(store, record, shared)
        previous = read_manifest(store, self.agent_id)
        if previous and previous["question_index"] == self.index:
            if previous.get("binding") != self.binding:
                raise IntegrityError("Survey subtask checkpoint inputs changed")
            self.value = previous
        else:
            if previous and previous["question_index"] > self.index:
                raise IntegrityError("Survey subtask checkpoint is ahead of committed answers")
            self.value = dict(schema_version=VERSION, agent_id=self.agent_id,
                              question_index=self.index, binding=self.binding, stages={}, phase="memory")

    def load(self, name):
        reference = self.value["stages"].get(name)
        if reference is None:
            return None
        envelope = self.store.objects.read(reference)
        if envelope.get("binding") != self.binding or envelope.get("stage") != name:
            raise IntegrityError("Misrouted survey subtask object")
        return envelope["payload"]

    def save(self, name, payload):
        if name not in getattr(self, "allowed_stages", STAGES):
            raise ValueError("Unknown survey subtask")
        reference = self.store.objects.put(dict(binding=self.binding, stage=name, payload=payload))
        self._publish(stage=(name, reference))

    def phase(self, phase):
        self._publish(phase=phase)

    def _publish(self, *, stage=None, phase=None):
        with self.store.lock():
            state = self.store.assert_owner(self.attempt_id)
            if self.store.cancelled(self.attempt_id):
                raise Cancelled("Survey cancelled before subtask checkpoint")
            record = self.store.checkpoint(self.agent_id)
            if (state["status"] != "running" or record["revision"] != self.revision
                    or record.get("retry_generation", 0) != self.generation):
                raise RuntimeError("Stale survey subtask writer")
            value = {**self.value, "attempt_id": self.attempt_id, "retry_generation": self.generation,
                     "stages": dict(self.value["stages"])}
            if stage:
                value["stages"][stage[0]] = stage[1]
            if phase:
                value["phase"] = phase["phase"] if isinstance(phase, dict) else phase
                if isinstance(phase, dict):
                    value["progress"] = dict(phase)
            atomic_write_json(self.path, value)
            self.value = value


PREPARATION_VERSION = "pathway_survey_preparation.v1"


def preparation_path(store, agent_id):
    return store.directory / "resume" / "preparation" / (json_fingerprint(str(agent_id)) + ".json")


def read_preparation_manifest(store, agent_id):
    path = preparation_path(store, agent_id)
    if not path.exists():
        return None
    value = read_json_object(path)
    if (value.get("schema_version") != PREPARATION_VERSION or value.get("agent_id") != str(agent_id)
            or not isinstance(value.get("stages"), dict) or not isinstance(value.get("binding"), str)):
        raise IntegrityError("Invalid survey preparation checkpoint")
    return value


class Preparation(Stages):
    """Frozen-source preparation survives answer-cursor and memory changes."""
    def __init__(self, store, attempt_id, record, shared):
        from .harness.batch_decomposition import BATCH_SIZE
        self.store, self.attempt_id = store, attempt_id
        self.agent_id = record["agent_id"]
        self.revision = record["revision"]
        self.generation = record.get("retry_generation", 0)
        self.path = preparation_path(store, self.agent_id)
        self.binding = json_fingerprint({
            "input": store.state()["input_fingerprint"], "plan": shared,
            "owner": {k: record[k] for k in ("project_id", "sim_id", "agent_id", "source_fingerprint")},
        })
        self.allowed_stages = {f"batch:{i // BATCH_SIZE}" for i in range(0, len(shared["questions"]), BATCH_SIZE)}
        self.allowed_stages.update(f"evidence:{q['question_id']}" for q in shared["questions"])
        previous = read_preparation_manifest(store, self.agent_id)
        if previous and (previous["binding"] != self.binding or not set(previous["stages"]) <= self.allowed_stages):
            raise IntegrityError("Survey preparation checkpoint inputs changed")
        self.value = previous or dict(schema_version=PREPARATION_VERSION, agent_id=self.agent_id,
                                     binding=self.binding, stages={}, phase="decomposition")
