"""Selection-scoped survey reads. Polling retains headers, never answer histories."""
import csv
import io
import json

from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint
from .store import SurveyStore, TERMINAL
from .storage_v2 import CHECKPOINT_V2
from .harness import CHECKPOINT_VERSION
from .read_model import cursor
from .resume import manifest_path, read_manifest, preparation_path, read_preparation_manifest
from .progress import accepts_progress
from .live_view import effective_status
from .results import question_results, survey_rows, CSV_COLUMNS


def file_signature(path):
    try:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    except FileNotFoundError:
        return None


def summary(record):
    if not record:
        return None
    value = {k: record.get(k) for k in ("schema_version", "agent_id", "attempt_id", "status", "revision", "error", "last_progress", "retry_generation")}
    value["next_question_index"] = cursor(record)
    if record.get("schema_version") == CHECKPOINT_V2:
        value["answer_fingerprints"] = {r["question_id"]: r["logical_hash"] for r in record["answer_refs"]}
    elif record.get("schema_version") == CHECKPOINT_VERSION:
        value["answer_fingerprints"] = {u["question"]["question_id"]: json_fingerprint(u) for u in record["answers"]}
    else:
        value["conversation"] = {"active_plan": {"current_task_index": cursor(record)}}
        value["answer_fingerprints"] = {i["survey_answer"]["question_id"]: json_fingerprint(i)
            for i in record.get("conversation", {}).get("interaction_nodes", []) if "survey_answer" in i}
    return value


class SurveyReader:
    def __init__(self, directory):
        self.store = SurveyStore(directory)
        self.headers = {}
        self.selected = None
        self.result_cache = None
        self.attempt = None

    def metadata(self):
        return {"state": self.store.state(), "request": self.store.input(copy_result=False),
                "plan": self.store.plan(copy_result=False)}

    def progress(self):
        meta = self.metadata()
        state, request = meta["state"], meta["request"]
        if self.attempt != state["attempt_id"]:
            self.headers.clear()
            self.selected = self.result_cache = None
            self.attempt = state["attempt_id"]
        counts = dict.fromkeys(("completed", "failed", "cancelled", "running", "queued"), 0)
        agents = {}
        for source in request["agents"]:
            aid = source["agent_id"]
            signature = (file_signature(self.store.agent_path(aid)), file_signature(manifest_path(self.store, aid)),
                         file_signature(preparation_path(self.store, aid)) if request.get("decomposition_batch_version") else None)
            cached = self.headers.get(aid)
            if cached is None or cached[0] != signature:
                value = summary(self.store.checkpoint(aid))
                if value:
                    manifest = read_manifest(self.store, aid)
                    if manifest and manifest["question_index"] == value["next_question_index"]:
                        value["last_progress"] = manifest.get("progress") or {"question_index": manifest["question_index"], "phase": manifest["phase"]}
                        value["has_saved_stages"] = bool(manifest["stages"])
                    if request.get("decomposition_batch_version"):
                        prepared = read_preparation_manifest(self.store, aid)
                        if prepared:
                            value["has_saved_stages"] = value.get("has_saved_stages", False) or bool(prepared["stages"])
                            snapshot = prepared.get("progress", {})
                            if accepts_progress(value.get("last_progress"), snapshot):
                                value["last_progress"] = snapshot
                cached = (signature, value)
                self.headers[aid] = cached
            record = cached[1]
            status = effective_status(record, state, aid)
            counts[status] += 1
            agents[aid] = {**record, "status": status} if record else None
        return {**meta, "agents": agents, "counts": counts, "total": len(agents),
                "processed": sum(counts[k] for k in TERMINAL)}

    def _record(self, aid, qid, checkpoint=None):
        record = checkpoint if checkpoint is not None else self.store.checkpoint(aid)
        if not record:
            return {"schema_version": CHECKPOINT_VERSION, "answers": [], "next_question_index": 0} if self.store.input(copy_result=False).get("harness_version") else {}
        if record.get("schema_version") in {CHECKPOINT_VERSION, CHECKPOINT_V2}:
            unit = self.store.answer(aid, qid, checkpoint=record)
            result = {k: record.get(k) for k in ("agent_id", "attempt_id", "status", "revision", "error", "next_question_index")}
            result.update(schema_version=CHECKPOINT_VERSION, answers=[unit] if unit else [])
            return result
        result = {k: v for k, v in record.items() if k != "conversation"}
        conversation = record.get("conversation", {})
        result["conversation"] = {"active_plan": {"current_task_index": cursor(record)}, "interaction_nodes": [
            i for i in conversation.get("interaction_nodes", []) if i.get("survey_answer", {}).get("question_id") == qid]}
        return result

    def answer(self, aid, qid, progress=None):
        view = progress or self.progress()
        if aid not in view["agents"]:
            raise ValueError("Respondent does not belong to this survey")
        digest = (view["agents"].get(aid) or {}).get("answer_fingerprints", {}).get(qid)
        key = (self.attempt, aid, qid, digest)
        if self.selected is None or self.selected[0] != key:
            self.selected = (key, self._record(aid, qid))
        return {"record": self.selected[1], "fingerprint": digest}

    def question_results(self, qid):
        view = self.progress()
        key = (self.attempt, qid, view["state"]["status"], tuple((aid, (r or {}).get("revision")) for aid, r in view["agents"].items()))
        if self.result_cache is None or self.result_cache[0] != key:
            records = {aid: self._record(aid, qid) for aid in view["agents"]}
            result = question_results({**view, "agents": records}, qid)
            self.result_cache = key, result
        return self.result_cache[1]

    def _export_rows(self, meta):
        # A deferred download owns its reader and one respondent checkpoint at a time.
        for source in meta["request"]["agents"]:
            aid = source["agent_id"]
            checkpoint = self.store.checkpoint(aid) or {}
            request = {**meta["request"], "agents": [source]}
            for question in meta["plan"]["questions"]:
                qid = question["question_id"]
                record = self._record(aid, qid, checkpoint=checkpoint)
                for row in survey_rows({**meta, "request": request, "agents": {aid: record}}, question_id=qid):
                    yield {k: json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False) if isinstance(v, (dict, list)) else v
                           for k, v in row.items()}

    def export_csv(self):
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(self._export_rows(self.metadata()))
        return output.getvalue().encode("utf-8-sig")

    def export_xlsx(self):
        from .xlsx_export import survey_workbook

        meta = self.metadata()
        return survey_workbook(meta["request"]["agents"], self._export_rows(meta))
