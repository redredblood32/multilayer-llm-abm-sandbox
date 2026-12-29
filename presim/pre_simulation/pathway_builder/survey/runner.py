"""Detached asyncio coordinator; blocking harness calls run in bounded threads."""
from __future__ import annotations

import asyncio
import copy
import json
import os
import threading
import traceback
from functools import partial
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
from .harness.calls import Cancelled
from .clients import CancellationGuardedClient
from .clients import build_client as _build_client, settings as _settings
from pre_simulation.pathway_builder.profile_chat.headless.models import ProfileChatWorkerIdentity
from pre_simulation.pathway_builder.retrieval.chat_rag import ChatRAGRegistry
from pre_simulation.pathway_builder.retrieval.openrouter_embeddings import read_openrouter_config
from pre_simulation.shared.worker_runtime.process_manager import current_host_boot_time
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, json_fingerprint
from pre_simulation.shared.project_manager.activity_lease import attach_project_activity_worker, release_project_activity_lease
from .questions import plan_survey
from .response_preview import ResponsePreviewWriter
from pre_simulation.pathway_builder.llm.preview_context import ObservedClient, preview_scope
from .store import SurveyStore, TERMINAL, IDLE, ACTIVITY_KIND, now
from .contracts import PROMPT_VERSION
from .progress import accepts_progress
from .json_io import read_json_object, diagnostic_scope


class SurveyRuntime:
    def __init__(self, store, payload, *, dependency_factory=None, planner=None, execute_task=None):
        self.store = store
        self.payload = payload
        self.attempt_id = payload["attempt_id"]
        self.request = store.input()
        from .harness import HARNESS_VERSION
        self.native = self.request.get("harness_version") == HARNESS_VERSION
        if self.request.get("harness_version") and not self.native:
            raise ValueError("Unsupported survey harness version")
        if payload.get("harness_version") != self.request.get("harness_version"):
            raise ValueError("Attempt harness does not match the frozen request")
        from .storage_v2 import STORAGE_VERSION
        if self.request.get("storage_format") not in {None, STORAGE_VERSION}:
            raise ValueError("Unsupported survey storage format")
        self.compact = self.request.get("storage_format") == STORAGE_VERSION
        from .harness.decomposition_v2 import check_version
        check_version(self.request.get("decomposition_contract_version"))
        from .harness.batch_decomposition import check_version as check_batch
        self.batched = check_batch(self.request.get("decomposition_batch_version"),
                                   self.request.get("decomposition_contract_version"))
        if self.batched and not self.native:
            raise ValueError("Survey batching requires the native harness")
        from .harness.policy import validate_request
        enriched = validate_request(self.request)
        if enriched and not self.native:
            raise ValueError("Full survey evidence requires the native harness")
        from .harness.profile_only import PATHWAY, check_request
        self.respondent_mode = check_request(self.request)
        if self.respondent_mode != PATHWAY and not (self.native and enriched and self.request.get("require_review")):
            raise ValueError("Profile-only respondents require the reviewed native survey harness with evidence context v2")
        self.registry = ChatRAGRegistry(openrouter_config_provider=read_openrouter_config,
                                       remote_concurrency=self.request["concurrency"])
        self.dependency_factory = dependency_factory or self._dependencies
        self.planner = planner or plan_survey
        if self.native:
            from .harness.execution import execute_question
            self.execute_task = execute_task or execute_question
        else:
            from pre_simulation.pathway_builder.profile_chat.execution_runtime import execute_current_plan_task
            self.execute_task = execute_task or execute_current_plan_task
        self.progress = {}
        self.failed = False
        self.abort = threading.Event()
        self.events = None
        self.loop = None
        self.preview = None
        self.generations = {}

    def cancelled(self):
        return self.abort.is_set() or self.store.cancelled(self.attempt_id)

    def _dependencies(self, agent_id, callback):
        request = self.request
        if self.native:
            from .harness.execution import Dependencies
            return Dependencies(decomposition_client=_build_client(request["decomposition_descriptor"]),
                chat_client=_build_client(request["chat_descriptor"]),
                decomposition_descriptor=copy.deepcopy(request["decomposition_descriptor"]), chat_descriptor=copy.deepcopy(request["chat_descriptor"]),
                rag_registry=self.registry, rag_settings=_settings(request["embedding_settings"]),
                should_cancel=self.cancelled, on_progress=callback)
        from pre_simulation.pathway_builder.profile_chat.execution_runtime import ProfileChatExecutionDependencies
        return ProfileChatExecutionDependencies(
            planner_client=None, decomposition_client=_build_client(request["decomposition_descriptor"]),
            chat_client=_build_client(request["chat_descriptor"]),
            planner_descriptor={}, decomposition_descriptor=request["decomposition_descriptor"],
            chat_descriptor=request["chat_descriptor"], rag_registry=self.registry,
            rag_settings=_settings(request["embedding_settings"]), should_cancel=self.cancelled,
            on_progress=callback, memory_token_limit=65_000,
        )

    def _emit(self, agent_id, question_index, event):
        # Called in a harness thread. Only the coordinator event loop writes files.
        self.loop.call_soon_threadsafe(self.events.put_nowait,
            {"agent_id": agent_id, "question_index": question_index,
             "retry_generation": self.generations.get(agent_id, 0), **copy.deepcopy(event)})

    async def _persist(self, method, *args, **kwargs):
        return await self.loop.run_in_executor(self.persistence, partial(method, *args, **kwargs))

    async def _observe(self):
        while True:
            first = await self.events.get()
            batch = [first]
            # One bounded batch coalesces phase updates; diagnostics remain durable.
            if first is not None:
                await asyncio.sleep(0.05)
                while not self.events.empty() and len(batch) < 256:
                    batch.append(self.events.get_nowait())
            try:
                changed = False
                for event in batch:
                    if event is None:
                        continue
                    await self._persist(self.store.progress, self.attempt_id, event)
                    if event.get("diagnostic"):
                        continue
                    aid = event["agent_id"]
                    if event.get("retry_generation", 0) != self.generations.get(aid, 0):
                        continue
                    old = self.progress.get(aid, {})
                    if not accepts_progress(old, event):
                        continue
                    if event != old and aid not in self.finished_agents:
                        self.progress[aid] = event
                        changed = True
                if changed:
                    await self._persist(self.store.update, self.attempt_id, progress=copy.deepcopy(self.progress))
                if None in batch:
                    return
            except Exception:
                self.abort.set()
                raise
            finally:
                for _ in batch:
                    self.events.task_done()

    async def _checkpoint(self, record):
        kwargs = {"expected_revision": record["revision"]}
        if self.compact:
            kwargs["runtime"] = True
        return await self._persist(self.store.commit_agent, self.attempt_id, record, **kwargs)

    async def _run_agent(self, source, shared, executor):
        aid = str(source["agent_id"])
        self.finished_agents.discard(aid)
        self.progress.pop(aid, None)
        before = await self._persist(self.store.checkpoint, aid)
        self.generations[aid] = (before or {}).get("retry_generation", 0) + 1
        if self.preview is not None:
            self.preview.activate_agent(aid, self.generations[aid])
        if self.native:
            return await self._run_native_agent(source, shared, executor)
        from .legacy_execution import run_agent
        return await run_agent(self, source, shared, executor)

    async def _run_native_agent(self, source, shared, executor):
        from .harness.execution import new_record, invocation_for, apply_result
        from .harness.profile_only import PROFILE_ONLY, base_id, variant_of
        from .harness.calls import Cancelled
        aid = str(source["agent_id"])
        record = await self._persist(self.store.agent, aid, runtime=self.compact)
        if record and record["status"] == "completed":
            return
        if record is None:
            record = new_record(self.request["project_id"], self.payload["sim_id"], source)
        record.update(status="running", error=None, retry_generation=self.generations.get(aid, 1))
        record = await self._checkpoint(record)
        shared = {**shared, "completed_run_id": self.request["completed_run_id"]}
        deps = None
        stages = None
        try:
            deps = self.dependency_factory(aid, lambda **event: None)
            deps.decomposition_contract_version = self.request.get("decomposition_contract_version")
            deps.decomposition_batch_version = self.request.get("decomposition_batch_version")
            deps.evidence_context_version = self.request.get("evidence_context_version")
            deps.responder_policy = copy.deepcopy(self.request.get("responder_policy"))
            deps.harness_variant = variant_of(source)
            deps.model_agent_id = base_id(source)
            if self.preview is not None:
                generation = record["retry_generation"]
                submit = lambda event, gen=generation: self.preview.submit({**event, "retry_generation": gen})
                deps.decomposition_client = ObservedClient(deps.decomposition_client, submit, "decomposition")
                deps.chat_client = ObservedClient(deps.chat_client, submit, "responder")
            if self.batched and deps.harness_variant != PROFILE_ONLY:
                from .resume import Preparation
                from .harness.preparation import prepare_all
                prepared = stages = await self._persist(Preparation, self.store, self.attempt_id, record, shared)
                def persist_preparation(method, *args):
                    return asyncio.run_coroutine_threadsafe(self._persist(method, *args), self.loop).result()
                deps.load_prepared = lambda qid: persist_preparation(prepared.load, f"evidence:{qid}")
                def prepare():
                    def emit(**event):
                        if self.cancelled():
                            return
                        clean = {k: v for k, v in event.items() if k not in {"agent_id", "attempt_id", "sim_id"}}
                        if event.get("phase") and not event.get("diagnostic"):
                            clean["retry_generation"] = record["retry_generation"]
                            persist_preparation(prepared.phase, clean)
                        self._emit(aid, event.get("question_index", 0), clean)
                    deps.on_progress = emit
                    with diagnostic_scope(lambda event: emit(diagnostic=True, **event)):
                        prepare_all(record, source, shared, deps,
                                    load=lambda name: persist_preparation(prepared.load, name),
                                    save=lambda name, value: persist_preparation(prepared.save, name, value))
                await self.loop.run_in_executor(executor, prepare)
            while record["next_question_index"] < len(shared["questions"]):
                if self.cancelled():
                    raise Cancelled("Survey cancelled")
                invocation = invocation_for(record, source, shared, self.attempt_id)
                from .resume import Stages
                stages = await self._persist(Stages, self.store, self.attempt_id, record, shared)
                generation = record["retry_generation"]
                # Defaults bind one immutable identity and checkpoint for this exact invocation.
                def execute(inv=invocation, checkpoint=record if self.compact else copy.deepcopy(record),
                            saved=stages, gen=generation):
                    # Harness threads wait for the coordinator's single persistence lane.
                    def persist(method, *args):
                        return asyncio.run_coroutine_threadsafe(self._persist(method, *args), self.loop).result()
                    deps.load_stage = lambda name: persist(saved.load, name)
                    deps.save_stage = lambda name, value: persist(saved.save, name, value)
                    def emit(**event):
                        if self.cancelled():
                            return
                        clean = {k: v for k, v in event.items() if k not in {"agent_id", "question_id", "question_index", "attempt_id", "sim_id"}}
                        clean.update(question_id=inv.question_id, question_index=inv.question_index,
                                     retry_generation=gen)
                        if self.batched:
                            clean["pipeline_stage"] = "answering"
                        if event.get("phase") and not event.get("diagnostic"):
                            persist(saved.phase, clean)
                        self._emit(inv.agent_id, inv.question_index, clean)
                    deps.on_progress = emit
                    with preview_scope(project_id=inv.project_id, sim_id=inv.sim_id, attempt_id=inv.attempt_id,
                                       agent_id=inv.agent_id, question_id=inv.question_id), diagnostic_scope(
                                           lambda event: emit(diagnostic=True, **event)):
                        return self.execute_task(inv, checkpoint, source, shared, deps)
                result = await self.loop.run_in_executor(executor, execute)
                if self.cancelled():
                    raise Cancelled("Survey cancelled before checkpoint")
                candidate = apply_result(record, invocation, result, len(shared["questions"]))
                progress = {"question_index": invocation.question_index, "question_id": invocation.question_id,
                            "phase": "saving", "retry_generation": record["retry_generation"]}
                if self.batched:
                    progress["pipeline_stage"] = "answering"
                await self._persist(stages.phase, progress)
                candidate["last_progress"] = progress
                self._emit(aid, invocation.question_index, {**progress, "event": "save_answer"})
                try:
                    record = await self._checkpoint(candidate)
                except Exception:
                    # Publication may have succeeded before a secondary operation failed.
                    durable = await self._persist(self.store.agent, aid, runtime=self.compact)
                    if durable and durable["next_question_index"] == candidate["next_question_index"]:
                        unit = await self._persist(self.store.answer, aid, invocation.question_id)
                        if unit != json.loads(result.unit_json):
                            raise RuntimeError("Published answer differs from the pending result")
                        record = durable
                    else:
                        raise
        except Cancelled:
            if stages is not None and stages.value.get("progress"):
                record["last_progress"] = stages.value["progress"]
            record.update(status="cancelled")
            await self._checkpoint(record)
        except Exception as exc:
            index = record["next_question_index"]
            progress = dict(stages.value.get("progress") or {"question_index": index, "phase": stages.value["phase"]}) if stages is not None else {"question_index": index, "phase": "memory"}
            qid = progress.get("question_id") or shared["questions"][progress.get("question_index", index)]["question_id"]
            record.update(status="failed", error=str(exc)[:6000], failed_question_id=qid,
                          last_progress=progress)
            await self._persist(self.store.progress, self.attempt_id, {"agent_id": aid, "question_id": qid, "event": "task_failed", "error": str(exc)[:6000]})
            self.failed = True
            await self._checkpoint(record)
        finally:
            self.progress.pop(aid, None)
            self.finished_agents.add(aid)
            (deps.rag_registry if deps is not None else self.registry).release_agent(aid)
            if self.preview is not None:
                self.preview.release_agent(aid)

    async def run(self):
        self.loop = asyncio.get_running_loop()
        self.events = asyncio.Queue()
        self.finished_agents = set()
        self.persistence = ThreadPoolExecutor(max_workers=1, thread_name_prefix="survey-persistence")
        observer = asyncio.create_task(self._observe())
        try:
            await self._persist(self.store.update, self.attempt_id, status="running", phase="planning")
            shared = await self._persist(self.store.plan)
            try:
                self.preview = ResponsePreviewWriter(self.store.attempt_dir(self.attempt_id),
                    project_id=self.request["project_id"], sim_id=self.payload["sim_id"], attempt_id=self.attempt_id,
                    agent_ids=[a["agent_id"] for a in self.request["agents"]])
                self.preview.start()
            except Exception:
                self.preview = None
            if shared is None:
                def build_plan():
                    source = copy.deepcopy(self.request["survey"])
                    # The immutable request, not the installed default, chooses retry semantics.
                    source.pop("prompt_contract_version", None)
                    if self.request.get("prompt_contract_version"):
                        source["prompt_contract_version"] = self.request["prompt_contract_version"]
                    client = None if source.get("questions") is not None and source.get("prompt_contract_version") != PROMPT_VERSION else CancellationGuardedClient(
                        _build_client(self.request["planner_descriptor"]), self.cancelled)
                    if client is not None and self.preview is not None:
                        client = ObservedClient(client, self.preview.submit, "planner")
                    with preview_scope(project_id=self.request["project_id"], sim_id=self.payload["sim_id"],
                                       attempt_id=self.attempt_id, agent_id=None, question_id=None), diagnostic_scope(
                                           lambda event: self._emit("planner", 0, {"diagnostic": True, **event})):
                        return self.planner(source, client, self.request["planner_descriptor"].get("request_kwargs"))
                shared = await asyncio.to_thread(build_plan)
                if self.cancelled():
                    raise Cancelled("Survey cancelled while planning.")
                await self._persist(self.store.commit_plan, self.attempt_id, shared)
            if self.cancelled():
                raise Cancelled("Survey cancelled before answering or review.")
            if self.request.get("require_review"):
                fingerprint = json_fingerprint(shared)
                state = self.store.state()
                if state.get("approved_plan_fingerprint") != fingerprint:
                    await self._persist(self.store.update, self.attempt_id, status="awaiting_review", phase="review",
                                      plan_fingerprint=fingerprint, progress={})
                    return
            await self._persist(self.store.update, self.attempt_id, phase="answering")
            sources = {str(s["agent_id"]): s for s in self.request["agents"]}
            targets = self.payload.get("target_agent_ids")
            waiting = []
            for aid in sources:
                record = await self._persist(self.store.checkpoint, aid)
                if (targets is None or aid in targets) and (not record or record["status"] != "completed"):
                    waiting.append(aid)
            running = {}
            with ThreadPoolExecutor(max_workers=self.request["concurrency"], thread_name_prefix="survey-agent") as executor:
                while True:
                    claimed = await self._persist(self.store.claim_retries, self.attempt_id, set(waiting) | set(running))
                    waiting.extend(claimed)
                    if self.cancelled():
                        waiting.clear()
                    while waiting and len(running) < self.request["concurrency"]:
                        aid = waiting.pop(0)
                        running[aid] = asyncio.create_task(self._run_agent(sources[aid], shared, executor))
                    if not running:
                        drained = asyncio.create_task(self.events.join())
                        await asyncio.wait([drained, observer], return_when=asyncio.FIRST_COMPLETED)
                        if observer.done():
                            drained.cancel()
                            await asyncio.gather(drained, return_exceptions=True)
                            await observer
                        await drained
                        if self.abort.is_set():
                            raise RuntimeError("Survey persistence stopped")
                        if await self._persist(self.store.finish_if_drained, self.attempt_id):
                            break
                        continue
                    done, _ = await asyncio.wait(running.values(), timeout=0.2, return_when=asyncio.FIRST_COMPLETED)
                    errors = []
                    for aid, task in list(running.items()):
                        if task in done:
                            del running[aid]
                            try:
                                task.result()
                            except BaseException as exc:
                                errors.append(exc)
                    if errors:
                        self.abort.set()
                        await asyncio.gather(*running.values(), return_exceptions=True)
                        raise errors[0]
            self.events.put_nowait(None)
            await observer
        except Cancelled:
            if self.abort.is_set():
                await self._persist(self.store.update, self.attempt_id, status="failed", phase="stopped", progress={},
                                  error="The survey stopped because progress could not be saved.")
            else:
                await self._persist(self.store.update, self.attempt_id, status="cancelled", phase="finished", progress={})
        except Exception as exc:
            self.abort.set()
            try:
                await self._persist(self.store.progress, self.attempt_id, {"event": "survey_failed", "error": traceback.format_exc()})
            except Exception:
                # A failed event log must not prevent publishing terminal failure.
                # The original error is retained in the required state write below.
                pass
            await self._persist(self.store.update, self.attempt_id, status="failed", phase="stopped", progress={},
                              error=str(exc)[:1200] or "The survey stopped. Retry to resume its saved plan and answers.")
        finally:
            if not observer.done():
                self.events.put_nowait(None)
            await asyncio.gather(observer, return_exceptions=True)
            if self.preview is not None:
                self.preview.stop()
                await asyncio.to_thread(self.preview.wait, 0.5)
            self.registry.close()
            self.persistence.shutdown(wait=True)


def run_worker(run_dir):
    attempt_dir = Path(run_dir).resolve()
    payload = read_json_object(attempt_dir / "input.json")
    store = SurveyStore(payload["survey_dir"])
    if store.attempt_dir(payload["attempt_id"]) != attempt_dir:
        raise ValueError("Survey attempt path mismatch.")
    store.assert_owner(payload["attempt_id"])
    process = psutil.Process(os.getpid())
    identity = ProfileChatWorkerIdentity(payload["attempt_id"], payload["worker_instance_id"], os.getpid(),
                                         float(process.create_time()), current_host_boot_time())
    store.update(payload["attempt_id"], worker_identity=identity.to_dict())
    attach_project_activity_worker(payload["project_dir"], kind=ACTIVITY_KIND, operation_id=payload["sim_id"],
        attempt_id=payload["attempt_id"], identity=identity.to_dict(), updated_at=now())
    stop = threading.Event()

    def heartbeat():
        while not stop.is_set():
            atomic_write_json(attempt_dir / "heartbeat.json", {**identity.to_dict(), "updated_at": now()})
            stop.wait(2)

    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()
    try:
        asyncio.run(SurveyRuntime(store, payload).run())
    except Exception:
        store.update(payload["attempt_id"], status="failed", phase="stopped",
                     error="The survey worker stopped. Retry to resume.")
        raise
    finally:
        stop.set()
        heartbeat_thread.join(timeout=3)
        atomic_write_json(attempt_dir / "worker_exit.json", {**identity.to_dict(), "exited_at": now()})
        if store.state()["status"] in IDLE:
            release_project_activity_lease(payload["project_dir"], kind=ACTIVITY_KIND,
                                          operation_id=payload["sim_id"], attempt_id=payload["attempt_id"])
