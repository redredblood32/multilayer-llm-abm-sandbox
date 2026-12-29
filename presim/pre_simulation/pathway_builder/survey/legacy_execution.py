"""Frozen Profile-chat survey adapter for requests without a native harness version."""
import copy
import traceback
from .harness.calls import Cancelled
from pre_simulation.pathway_builder.profile_chat.execution_runtime import (
    ProfileChatCancelled, ProfileChatTaskFailed, prepare_preplanned_conversation,
)
from pre_simulation.pathway_builder.profile_chat.models import new_profile_chat_conversation
from pre_simulation.pathway_builder.llm.preview_context import ObservedClient, preview_scope
from .questions import planner_result
from .json_io import diagnostic_scope


async def run_agent(self, source, shared, executor):
    aid = source["agent_id"]
    record = await self._persist(self.store.agent, aid)
    if record and record["status"] == "completed":
        return
    if record is None:
        conversation = new_profile_chat_conversation(project_id=self.request["project_id"],
            completed_run_id=self.request["completed_run_id"], agent_id=aid,
            source_profile_fingerprint=source["fingerprint"])
        conversation = prepare_preplanned_conversation(conversation, planner_result(shared["plan"]),
                                                       original_request="Complete this survey in order.")
        record = {"agent_id": aid, "status": "queued", "revision": -1, "conversation": conversation, "error": None}
    record.update(status="running", error=None, retry_generation=self.generations.get(aid, 1))
    record = await self._checkpoint(record)
    index = record["conversation"]["active_plan"]["current_task_index"]
    deps = None
    try:
        # Every respondent owns its clients and memory. The planner is absent.
        last_progress = {"question_index": index, "phase": "memory"}
        generation = record["retry_generation"]
        def emit(event):
            if event.get("phase") in {"memory", "decomposition", "answering", "saving"}:
                last_progress.update(question_index=index, phase=event["phase"])
            self._emit(aid, index, {**event, "retry_generation": generation})
        deps = self.dependency_factory(aid, emit)
        if self.preview is not None:
            submit = lambda event: self.preview.submit({**event, "retry_generation": generation})
            deps.decomposition_client = ObservedClient(deps.decomposition_client, submit, "decomposition")
            deps.chat_client = ObservedClient(deps.chat_client, submit, "responder")
        while index < len(shared["questions"]):
            if self.cancelled():
                raise ProfileChatCancelled("Survey cancelled.")
            self._emit(aid, index, {"phase": "memory", "event": "prepare_context"})
            conversation = copy.deepcopy(record["conversation"])
            prompt_options = {}
            if shared.get("prompt_contract_version"):
                prompt_options["survey_context"] = {
                    "prompt_contract_version": shared["prompt_contract_version"],
                    "instructions": shared.get("instructions", ""), "agent_id": aid,
                    "question_context": shared.get("question_contexts", {}).get(shared["questions"][index]["question_id"], ""),
                }
            def call():
                # Bind inside the actual executor thread, not the asyncio task.
                with preview_scope(project_id=self.request["project_id"], sim_id=self.payload["sim_id"],
                                   attempt_id=self.attempt_id, agent_id=aid,
                                   question_id=shared["questions"][index]["question_id"]), diagnostic_scope(
                                       lambda event: self._emit(aid, index, {"diagnostic": True,
                                           "question_id": shared["questions"][index]["question_id"], **event})):
                    return self.execute_task(conversation,
                        frozen_profile=source["profile"], variable_names=source["variable_names"],
                        pathways=source["pathways"], run_identity=f"project:{self.request['project_id']}:run:{self.request['completed_run_id']}",
                        agent_id=aid, dependencies=deps, survey_question=shared["questions"][index], **prompt_options)
            updated = await self.loop.run_in_executor(executor, call)
            if self.cancelled():
                raise ProfileChatCancelled("Survey cancelled before checkpoint.")
            self._emit(aid, index, {"phase": "saving", "event": "save_answer"})
            candidate = {**record, "conversation": updated}
            next_index = updated["active_plan"]["current_task_index"]
            if next_index == len(shared["questions"]):
                candidate["status"] = "completed"
            record = await self._checkpoint(candidate)
            index = next_index
    except ProfileChatTaskFailed as exc:
        record["conversation"] = exc.conversation
        record.update(status="failed", error=str(exc)[:1200], failed_question_id=shared["questions"][index]["question_id"],
                      last_progress=dict(last_progress))
        await self._persist(self.store.progress, self.attempt_id, {"agent_id": aid, "question_id": shared["questions"][index]["question_id"], "event": "task_failed", "error": str(exc)[:1200]})
        self.failed = True
        await self._checkpoint(record)
    except (ProfileChatCancelled, Cancelled):
        record["status"] = "cancelled"
        await self._checkpoint(record)
    except Exception:
        record.update(status="failed", error="This agent stopped. Retry to resume its saved answers.",
                      last_progress=dict(last_progress))
        await self._persist(self.store.progress, self.attempt_id, {"agent_id": aid, "event": "agent_failed", "error": traceback.format_exc()})
        self.failed = True
        await self._checkpoint(record)
    finally:
        self.progress.pop(aid, None)
        self.finished_agents.add(aid)
        self.registry.release_agent(aid)
        release = getattr(deps.rag_registry, "release_agent", None) if deps is not None else None
        if release and deps.rag_registry is not self.registry:
            release(aid)
        if self.preview is not None:
            self.preview.release_agent(aid)
