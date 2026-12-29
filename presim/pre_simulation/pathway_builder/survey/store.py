"""Atomic survey checkpoints; one coordinator owns each execution attempt."""
from __future__ import annotations

import copy
from pathlib import Path
from datetime import datetime, timezone

from filelock import FileLock
from pre_simulation.shared.worker_runtime.atomic_io import (
    atomic_write_json, json_fingerprint, append_jsonl, _fsync_directory,
)

from .json_io import read_json_object
from .storage_v2 import Objects, STORAGE_VERSION, CHECKPOINT_V2, materialize, prepare, check_header

TERMINAL = {"completed", "failed", "cancelled"}
IDLE = TERMINAL | {"awaiting_review"}
WORKER_MODULE = "pre_simulation.pathway_builder.survey.worker"
ACTIVITY_KIND = "pathway_survey"


def now():
    return datetime.now(timezone.utc).isoformat()


def safe_id(value):
    if not isinstance(value, str) or not value or not all(c.isalnum() or c in "_-" for c in value):
        raise ValueError("Invalid survey or attempt ID.")
    return value


class SurveyStore:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self._lock = FileLock(str(self.directory / "run.lock"), timeout=30)
        self.objects = Objects(self.directory)
        self._documents = {}

    def lock(self):
        return self._lock

    def _document(self, name):
        path = self.directory / name
        stat = path.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self._documents.get(name)
        if cached is None or cached[0] != signature:
            payload = read_json_object(path)
            cached = (signature, payload, json_fingerprint(payload))
            self._documents[name] = cached
        return cached[1]

    def input(self, *, copy_result=True):
        payload = self._document("input.json")
        expected = self.state()["input_fingerprint"]
        if self._documents["input.json"][2] != expected:
            raise ValueError("Survey input fingerprint changed.")
        return copy.deepcopy(payload) if copy_result else payload

    def state(self):
        if (self.directory.parent.parent / "deleted" / (self.directory.name + ".json")).exists():
            from .deletion import SurveyDeleted
            raise SurveyDeleted("This survey was deleted. Select another survey or prepare a new one.")
        return read_json_object(self.directory / "state.json")

    def attempt_dir(self, attempt_id=None):
        return self.directory / "attempts" / safe_id(attempt_id or self.state()["attempt_id"])

    def assert_owner(self, attempt_id):
        state = self.state()
        if state["attempt_id"] != attempt_id:
            raise RuntimeError("This survey attempt no longer owns the run.")
        return state

    def update(self, attempt_id, **changes):
        with self.lock():
            state = self.assert_owner(attempt_id)
            state.update(copy.deepcopy(changes))
            state["revision"] += 1
            state["updated_at"] = now()
            atomic_write_json(self.directory / "state.json", state)
            atomic_write_json(self.attempt_dir(attempt_id) / "state.json", state)
            return state

    def agent_path(self, agent_id):
        return self.directory / "agents" / (json_fingerprint(str(agent_id)) + ".json")

    def checkpoint(self, agent_id):
        path = self.agent_path(agent_id)
        record = read_json_object(path) if path.exists() else None
        if record and record.get("schema_version") == CHECKPOINT_V2:
            check_header(record)
            request = self.input(copy_result=False)
            source = next((s for s in request["agents"] if str(s["agent_id"]) == str(agent_id)), None)
            if (source is None or record["agent_id"] != str(agent_id)
                    or record["project_id"] != str(request["project_id"])
                    or record["sim_id"] != self.directory.name
                    or record["source_fingerprint"] != source["fingerprint"]):
                from .storage_v2 import IntegrityError
                raise IntegrityError("Survey checkpoint owner/source mismatch")
        return record

    def agent(self, agent_id, *, runtime=False):
        record = self.checkpoint(agent_id)
        return materialize(self.objects, record, runtime=runtime) if record and record.get("schema_version") == CHECKPOINT_V2 else record

    def answer(self, agent_id, question_id, *, checkpoint=None):
        record = checkpoint if checkpoint is not None else self.checkpoint(agent_id)
        if not record:
            return None
        if record.get("schema_version") == CHECKPOINT_V2:
            ref = next((r for r in record["answer_refs"] if r["question_id"] == question_id), None)
            return self.objects.answer_read(ref, record) if ref else None
        return next((u for u in record.get("answers", []) if u["question"]["question_id"] == question_id), None)

    def commit_agent(self, attempt_id, agent, *, expected_revision, runtime=False):
        request = self.input(copy_result=False)
        compact = request.get("storage_format") == STORAGE_VERSION
        if compact:
            # Staging is outside the commit lock: cancellation can be accepted
            # while large immutable objects are being prepared.
            before = self.checkpoint(agent["agent_id"])
            before_revision = before["revision"] if before else -1
            if before_revision != expected_revision:
                raise RuntimeError("Agent checkpoint changed unexpectedly.")
            staged, unit = prepare(self.objects, agent, before, request, self.assert_owner(attempt_id), self.plan(copy_result=False))
        with self.lock():
            state = self.assert_owner(attempt_id)
            if state["status"] in IDLE:
                raise RuntimeError("Cannot publish to a terminal or awaiting-review survey attempt.")
            current = self.checkpoint(agent["agent_id"])
            revision = current["revision"] if current else -1
            if revision != expected_revision:
                raise RuntimeError("Agent checkpoint changed unexpectedly.")
            if compact and current != before:
                raise RuntimeError("Agent checkpoint changed unexpectedly.")
            from .read_model import cursor
            appended = cursor(agent) > cursor(current or {})
            if appended and self.cancelled(attempt_id):
                from .harness.calls import Cancelled
                raise Cancelled("Survey cancelled before checkpoint publication.")
            if agent.get("harness_version") and not compact:
                from .harness.execution import validate_commit
                validate_commit(agent, current, request, state, self.plan(copy_result=False))
            candidate = staged if compact else copy.deepcopy(agent)
            candidate.update(revision=revision + 1, attempt_id=attempt_id, updated_at=now())
            # This atomic document is the commit point, including both answer and memory.
            path = self.agent_path(agent["agent_id"])
            if not path.parent.exists():
                path.parent.mkdir(exist_ok=True)
                _fsync_directory(self.directory)
            atomic_write_json(path, candidate)
            if compact:
                if runtime and "_answer_refs" in agent:
                    # Reuse immutable rows already owned by this respondent;
                    # never reload all prior answer objects after a commit.
                    result = {k: v for k, v in candidate.items() if k not in {"answer_refs", "memory_ref"}}
                    from .harness import CHECKPOINT_VERSION
                    from .harness.memory import ledger_rows
                    result.update(schema_version=CHECKPOINT_VERSION, memory=agent["memory"],
                        _answer_refs=candidate["answer_refs"],
                        _ledger_rows=agent["_ledger_rows"] + (ledger_rows([unit]) if unit is not None else []))
                    return result
                return materialize(self.objects, candidate, runtime=runtime)
            return candidate

    def plan(self, *, copy_result=True):
        path = self.directory / "plan.json"
        if not path.exists():
            return None
        plan = self._document("plan.json")
        expected = self.state().get("plan_fingerprint")
        if expected and self._documents["plan.json"][2] != expected:
            raise ValueError("Survey plan fingerprint changed.")
        return copy.deepcopy(plan) if copy_result else plan

    def commit_plan(self, attempt_id, plan):
        with self.lock():
            self.assert_owner(attempt_id)
            previous = self.plan()
            if previous is not None:
                if json_fingerprint(previous) != json_fingerprint(plan):
                    raise RuntimeError("The shared survey plan is immutable.")
                return
            if plan.get("schema_version") == "pathway_survey_plan.v2":
                from .questions import validate_questions
                if validate_questions(plan["questions"]) != plan["questions"]:
                    raise ValueError("Survey plan is not canonical.")
            atomic_write_json(self.directory / "plan.json", plan)
            self.update(attempt_id, plan_fingerprint=json_fingerprint(plan))

    def cancelled(self, attempt_id):
        return (self.attempt_dir(attempt_id) / "cancel.json").exists()

    def progress(self, attempt_id, event):
        append_jsonl(self.attempt_dir(attempt_id) / "progress.jsonl", {**event, "at": now()})

    def claim_retries(self, attempt_id, busy):
        """Claim accepted commands under the same lock as terminal publication."""
        with self.lock():
            state = self.assert_owner(attempt_id)
            if state["status"] in IDLE or self.cancelled(attempt_id):
                return []
            commands = copy.deepcopy(state.get("retry_commands", {}))
            claimed = []
            for command in commands.values():
                if command["status"] != "accepted" or command["agent_id"] in busy:
                    continue
                record = self.checkpoint(command["agent_id"])
                if not record or record["status"] != "failed" or record["revision"] != command["expected_revision"]:
                    command["status"] = "stale"
                else:
                    command["status"] = "scheduled"
                    claimed.append(command["agent_id"])
            if commands != state.get("retry_commands", {}):
                self.update(attempt_id, retry_commands=commands)
            return claimed

    def finish_if_drained(self, attempt_id):
        with self.lock():
            state = self.assert_owner(attempt_id)
            cancelled = self.cancelled(attempt_id)
            if not cancelled and any(c["status"] == "accepted" for c in state.get("retry_commands", {}).values()):
                return False
            records = [self.checkpoint(s["agent_id"]) for s in self.input(copy_result=False)["agents"]]
            status = "cancelled" if cancelled else (
                "completed" if all(r and r["status"] == "completed" for r in records) else "failed")
            self.update(attempt_id, status=status, phase="finished", progress={})
            return True

    def view(self, *, include_agents=True):
        state = self.state()
        request = self.input()
        agents = {}
        counts = {key: 0 for key in ("completed", "failed", "cancelled", "running", "queued")}
        for source in request["agents"]:
            aid = source["agent_id"]
            record = self.agent(aid)
            from .live_view import effective_status
            status = effective_status(record, state, aid)
            counts[status] += 1
            if include_agents:
                agents[aid] = record
        return {"state": state, "request": request, "plan": self.plan(),
                "agents": agents, "counts": counts,
                "processed": sum(counts[k] for k in TERMINAL), "total": len(request["agents"])}
