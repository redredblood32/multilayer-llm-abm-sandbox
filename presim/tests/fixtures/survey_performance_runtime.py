"""Deterministic production coordinator fixture; never calls an external model."""
import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pre_simulation.pathway_builder.survey import api
from pre_simulation.pathway_builder.survey.runner import SurveyRuntime
from pre_simulation.pathway_builder.survey.questions import plan_survey
from pre_simulation.pathway_builder.survey.harness.execution import Dependencies
from pre_simulation.pathway_builder.survey.harness.contracts import stages
from pre_simulation.pathway_builder.retrieval.chat_rag import ChatRAGSettings
from pre_simulation.shared.project_manager.models import PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint

DESC = {"provider": "ollama", "model": "fixture", "timeout": 1, "request_kwargs": {}}


class Encoder:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 3))


class PerformanceRun:
    def __init__(self, root, *, agents=15, questions=50, delay=0, words=30):
        self.projects = PreSimulationProjectStore(Path(root) / "projects")
        self.pid = self.projects.ensure_default_project().project_id
        self.ids = [f"respondent{i}" for i in range(agents)]
        self.questions = [{"question_id": f"Q{i}", "question": f"Explain your choice for situation {i}.",
            "question_type": "free_text", "options": [], "min_selections": None, "max_selections": None} for i in range(1, questions + 1)]
        self.delay, self.words, self.calls = delay, words, 0
        self.samples = []
        with patch.object(api, "launch_detached_worker", return_value=SimpleNamespace(pid=99999999)):
            self.sid = api.prepare_survey(self.projects, project_id=self.pid, completed_run_id="fixture_run",
                survey={"questions": self.questions, "text": "", "instructions": "Use the supplied evidence."},
                agent_ids=self.ids, load_profile=lambda aid: {"profile": {"constraint": aid}, "variable_names": ["constraint"],
                    "pathways": [{"kind": "pathway", "variables": ["constraint"], "reasonings": ["Balance your constraints when choosing."]}]},
                agent_count=agents, concurrency=agents, planner_descriptor=DESC, decomposition_descriptor=DESC,
                chat_descriptor=DESC, embedding_settings={})
        self.store = api.get_store(self.projects, self.pid, self.sid)
        request = self.store.input()
        class Planner:
            def generate(inner, *args, **kwargs):
                return json.dumps({"questions": self.questions})
        plan = plan_survey({**request["survey"], "prompt_contract_version": request["prompt_contract_version"]}, Planner())
        attempt = self.store.state()["attempt_id"]
        self.store.commit_plan(attempt, plan)
        self.store.update(attempt, approved_plan_fingerprint=json_fingerprint(plan))
        self.runtime = SurveyRuntime(self.store, api.read_json_object(self.store.attempt_dir() / "input.json"), dependency_factory=self.dependencies)
        self.runtime.registry.encoder_factory = lambda settings: Encoder()

    def dependencies(self, aid, callback):
        run = self
        class Client:
            def __init__(self, role):
                self.role = role
            def generate(self, text, on_text_delta=None, **kwargs):
                payload = json.JSONDecoder().raw_decode(text)[0]
                if "historical_answers" in payload:
                    value = {"summaries": [{"id": row["id"], "summary": "Previously balanced the supplied constraints."} for row in payload["historical_answers"]]}
                elif self.role == "decomposition":
                    if "TIER 1" in kwargs.get("system_message", ""):
                        value = {"tier_1": [{"domain": "constraint", "role": "context",
                            "queries": ["How do constraints shape a choice?"]}], "tier_2": []}
                    else:
                        value = {"profile_fields": [{"domain": "constraint", "role": "context"}],
                                 "queries": [{"domains": ["constraint"], "question": "How do constraints shape a choice?"}]}
                    if "requested_questions" in payload:
                        value = {"questions": {q["question_id"]: value for q in payload["requested_questions"]}}
                else:
                    run.calls += 1
                    q = payload["current_question"]
                    ids = ["V1", "P1"]
                    if payload.get("answer_ledger"):
                        ids.insert(1, payload["answer_ledger"][-1]["id"])
                    narrative = (f"{aid} weighs the supplied constraints. " * run.words).strip()
                    value = {"question_id": q["question_id"], "answer_status": "answered", "selected_option_ids": [],
                        "answer_text": f"I would balance my constraints for {q['question_id']}.", "response": narrative,
                        "evidence_chain": ids, "reasoning_steps": [{"evidence_id": eid, "stage": stage,
                            "contribution": "This evidence supports balancing the supplied constraints."} for eid, stage in zip(ids, stages(len(ids)))]}
                    if '"reasoning_steps"' not in text.rpartition("Required output JSON schema:")[2]:
                        value.pop("reasoning_steps")  # chain-only contract
                output = json.dumps(value)
                if on_text_delta:
                    pieces = [output[i:i + 32] for i in range(0, len(output), 32)]
                    for piece in pieces:
                        on_text_delta(piece)
                        if self.role == "responder" and run.delay:
                            time.sleep(run.delay / len(pieces))
                return output
        return Dependencies(Client("decomposition"), Client("responder"), DESC, DESC, self.runtime.registry,
            ChatRAGSettings(model_name="fixture"), on_progress=callback, should_cancel=self.runtime.cancelled)

    def run(self):
        asyncio.run(self.runtime.run())

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self
