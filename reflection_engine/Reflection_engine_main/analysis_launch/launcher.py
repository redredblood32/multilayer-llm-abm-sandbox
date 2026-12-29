"""Short-lived dispatcher. The worker registries own all computation and results."""
import sys

from ..headless_worker.api import ReflectionHeadlessAPI
from ..headless_worker.runner import safe_error
from ..reflection_execution_store import ReflectionExecutionBusy, reflection_execution_policy_sha256
from ..reflection_progress import build_context, initial_snapshot
from ...rule_distillation_system.headless_worker.api import DistillationWorker
from ...rule_distillation_system.headless_worker.run_store import read
from ...rule_distillation_system.headless_worker.models import analysis_build
from .sources import thematic_upload_arguments
from .store import LaunchStore


def _thematic(workspace, source, declaration):
    api = ReflectionHeadlessAPI(base_dir=workspace)
    execution_id = declaration["execution_id"]
    previous = api.latest_attempt(execution_id)
    if previous is not None:
        record = api.execution_store.load(execution_id)
        if (record.uploaded_file_hash != source["raw_sha256"] or
                record.payload["source_json_sha256"] != source["source_json_sha256"] or
                record.payload["execution_json_sha256"] != source["execution_json_sha256"] or
                record.payload["llm_configuration_sha256"] != declaration["configuration_sha256"]):
            raise ValueError("Stored thematic execution differs from this launch")
        # Legacy Continue may already have started a descendant. Bind the original.
        while True:
            state = api.registry.attempt_store(execution_id, previous.attempt_id).read_state()
            if not state.resumes_attempt_id:
                break
            previous = api.registry.attempt_store(execution_id, state.resumes_attempt_id).read_state().handle
        return dict(state="accepted", handle=previous.to_dict())
    config = declaration["configuration"]
    if reflection_execution_policy_sha256(config) != declaration["policy_sha256"]:
        raise ValueError("The thematic analysis policy changed since submission")
    role = config["signal_decomposition"]
    context = build_context(file_name=source["filename"], answer_count=source["answer_count"],
                            cohort_count=source["agent_type_count"], provider=role["provider"],
                            model=role["model"], run_id=execution_id)
    args = dict(run_id=execution_id, llm_configuration=config, progress_context=context,
                progress_snapshot=initial_snapshot(context), reuse_compatible=False)
    if source["kind"] == "import":
        handle = api.start_from_import(dataset_ref=source["dataset_ref"], **args)
    else:
        handle = api.start(**thematic_upload_arguments(source), **args)
    return dict(state="accepted", handle=handle.to_dict())


def _rules(workspace, source, declaration):
    worker = DistillationWorker(workspace)
    job_id = declaration["job_id"]
    try:
        existing = worker.status(job_id)
    except FileNotFoundError:
        existing = None
    if existing is not None:
        request = read(worker.store.job(job_id) / "request.json")
        if (request["source"]["sha256"] != source["raw_sha256"] or request["study"] != declaration["study"]
                or request["repeats"] != declaration["repeats"] or
                request.get("cohort_design") != declaration.get("cohort_design") or
                request["analysis_build"] != declaration["analysis_build"]):
            raise ValueError("Stored rules submission differs from this launch")
        return dict(state="accepted", handle=dict(job_id=job_id, attempt_id=existing["first_attempt_id"]))
    if analysis_build(fixed_controls="cohort_design" not in declaration, design=declaration.get("cohort_design")) != declaration["analysis_build"]:
        raise ValueError("The rules analysis build changed since submission")
    handoff = source["dataset_ref"] if source["kind"] == "import" else source["path"]
    handle = worker.start(handoff, declaration["study"], repeat_evidence=declaration["repeats"],
                          expected_sha256=source["raw_sha256"], submission_id=job_id, design=declaration.get("cohort_design"))
    if handle.disposition == "busy":
        return dict(state="busy", blocking_job_id=handle.job_id, blocking_status=handle.status)
    return dict(state="accepted", handle=dict(job_id=handle.job_id, attempt_id=handle.attempt_id))


def dispatch(workspace, launch_id):
    store = LaunchStore(workspace)
    with store.dispatch_lock(launch_id):
        record = store.read(launch_id)
        request, branches = record["request"], record["branches"]
        for branch, disposition in branches.items():
            if disposition["state"] != "pending":
                continue
            try:
                if (branch == "rules" and request["schema"] == "analysis_launch.v2"
                        and not request["analyses"][branch].get("cohort_design")):
                    raise ValueError("Confirmed cohort design is missing from the launch")
                submit = _thematic if branch == "thematic" else _rules
                branches[branch] = submit(store.workspace, request["source"], request["analyses"][branch])
            except ReflectionExecutionBusy as error:
                branches[branch] = dict(state="busy", error=safe_error(error))
            except Exception as error:
                branches[branch] = dict(state="failed", error=safe_error(error))
            store.save_branches(launch_id, branches)


if __name__ == "__main__":
    dispatch(*sys.argv[1:])
