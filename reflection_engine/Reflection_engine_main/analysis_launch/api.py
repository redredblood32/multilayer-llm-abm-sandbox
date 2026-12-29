from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
from threading import Thread
from uuid import UUID, uuid4, uuid5

from shared_json_io import platform_io

from ..headless_worker.api import ReflectionHeadlessAPI
from ..headless_worker.models import ReflectionAttemptHandle
from ..headless_worker.run_store import _assert_credential_free
from ..llm.llm_model_capabilities_reflection import validate_reflection_llm_configuration
from ..reflection_execution_store import canonical_sha256, reflection_execution_policy_sha256
from ...rule_distillation_system.headless_worker.api import DistillationWorker
from ...rule_distillation_system.headless_worker.models import analysis_build
from ...rule_distillation_system import cohort_design
from ...rule_distillation_system.settings import Study
from ..imported_dataset import open_dataset
from .sources import imported_source, upload_source
from .store import LaunchStore


class AnalysisLaunchAPI:
    def __init__(self, workspace):
        self.store = LaunchStore(workspace)

    def preview_rules(self, *, study, controls, repeat_evidence=(), upload=None, filename="upload.json",
                      dataset_ref=None, version=2):
        if (upload is None) == (dataset_ref is None):
            raise ValueError("Select exactly one upload or completed import")
        if dataset_ref is not None:
            with open_dataset(dataset_ref) as reader:
                return cohort_design.preview(reader, study, controls, repeat_evidence, version=version)
        source = upload_source(self.store.workspace, upload, filename, thematic=False, rules=True)
        catalog = cohort_design.preview(source["path"], study, controls, repeat_evidence, version=version)
        if catalog["source_sha256"] != source["raw_sha256"]:
            raise ValueError("Preview source differs from selected upload")
        return catalog

    def prepare(self, *, upload=None, filename="upload.json", dataset_ref=None,
                thematic=True, rules=False, llm_configuration=None, study=None,
                repeat_evidence=None, launch_id=None, design=None):
        """Commit a validated request. Reuse a client-generated UUID to replay a click."""
        if not thematic and not rules:
            raise ValueError("Select at least one analysis.")
        if (upload is None) == (dataset_ref is None):
            raise ValueError("Select exactly one upload or completed import")
        launch = uuid4() if launch_id is None else UUID(str(launch_id))
        analyses = {}
        if thematic:
            config = validate_reflection_llm_configuration(llm_configuration)
            analyses["thematic"] = dict(execution_id="analysis_" + uuid5(launch, "thematic").hex,
                                        configuration=config, configuration_sha256=canonical_sha256(config),
                                        policy_sha256=reflection_execution_policy_sha256(config))
        if rules:
            if design is None:
                raise ValueError("Preview and save a decision-rule cohort design before launch")
            study = Study.read(study if study is not None else design["preview"]["study"])
            if repeat_evidence is None:
                repeat_evidence = design["preview"]["repeat_evidence"]
            effective = asdict(study)
            analyses["rules"] = dict(job_id=uuid5(launch, "rules").hex, study=effective,
                                     repeats=list(repeat_evidence or []), analysis_build=analysis_build(design=design), cohort_design=design)
        _assert_credential_free(analyses)
        if upload is not None:
            source = upload_source(self.store.workspace, upload, filename, thematic=thematic, rules=rules)
        else:
            source = imported_source(dataset_ref, thematic=thematic)
        if rules and any(not isinstance(item, dict) or item.get("run_id") != source["simulation_run_id"]
                         for item in analyses["rules"]["repeats"]):
            raise ValueError("Repeat evidence must identify the selected simulation run")
        if rules:
            cohort_design.validate(design, source["raw_sha256"], study, analyses["rules"]["repeats"])
        request = dict(schema="analysis_launch.v2", launch_id=launch.hex, source=source, analyses=analyses)
        _assert_credential_free(request)
        return self.store.create(request)

    def submit(self, **kwargs):
        launch_id = self.prepare(**kwargs)
        self.dispatch(launch_id)
        return launch_id

    def dispatch(self, launch_id, *, retry=None):
        """Detach submission. An explicit retry targets one busy/failed submission."""
        self.store.read(launch_id)
        if retry is not None:
            with self.store.dispatch_lock(launch_id):
                branches = self.read(launch_id)["branches"]
                if retry not in branches:
                    raise ValueError("Analysis was not selected")
                if branches[retry]["state"] in {"busy", "failed"}:
                    branches[retry] = {"state": "pending"}
                    self.store.save_branches(launch_id, branches)
        cmd = [sys.executable, "-m", __package__ + ".launcher", str(self.store.workspace), launch_id]
        with (self.store.root / (launch_id + ".log")).open("ab") as log:
            child = subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[3],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     close_fds=True, **platform_io.detached_process_options())
        Thread(target=child.wait, daemon=True).start()

    def recover_pending(self):
        """Call on client startup, including after exit between commit and dispatch."""
        pending = self.store.pending()
        for launch_id in pending:
            self.dispatch(launch_id)
        return pending

    def read(self, launch_id):
        return self.store.read(launch_id)

    def result(self, launch_id, branch):
        """Resolve this launch's committed worker publication, or None while unavailable."""
        if branch == "thematic":
            saved = self.thematic_record(launch_id)
            return saved.measurement if saved is not None else None
        if branch != "rules":
            raise KeyError(branch)
        record = self.read(launch_id)
        handle = record["branches"][branch].get("handle")
        if handle is None:
            return None
        source = record["request"]["source"]
        worker = DistillationWorker(self.store.workspace)
        ref = worker.status(handle["job_id"])["result"]
        if not ref:
            return None
        if ref["job_id"] != handle["job_id"] or ref["source_sha256"] != source["raw_sha256"]:
            raise ValueError("Decision rules publication differs from accepted source or job")
        result = worker.result(handle["job_id"])
        if record["request"]["schema"] == "analysis_launch.v2":
            design = record["request"]["analyses"]["rules"]["cohort_design"]
            if result["provenance"].get("cohort_design", {}).get("design_sha256") != design["design_sha256"]:
                raise ValueError("Decision rules publication differs from confirmed cohort design")
        return result

    def thematic_record(self, launch_id):
        """Return the saved record owned by the accepted thematic publication."""
        record = self.read(launch_id)
        handle = record["branches"].get("thematic", {}).get("handle")
        if handle is None:
            return None
        source = record["request"]["source"]
        api = ReflectionHeadlessAPI(base_dir=self.store.workspace)
        accepted = ReflectionAttemptHandle.from_dict(handle)
        publication = self._thematic_publication(api, accepted)
        if publication is None:
            return None
        try:
            saved = api.run_store.load_measurement_draft(accepted.execution_id)
        except FileNotFoundError:
            # Cohort finalization publishes the artifact before removing the draft.
            saved = api.run_store.load_run(accepted.execution_id)
        if (saved.uploaded_file_hash != source["raw_sha256"] or
                saved.measurement["measurement_sha256"] != publication["measurement_sha256"]):
            raise ValueError("Measurement differs from accepted source or published attempt")
        return saved

    @staticmethod
    def _thematic_publication(api, accepted):
        def read(handle):
            state = api.read_attempt(handle.execution_id, handle.attempt_id, include_events=False).state
            if state.handle != handle:
                raise ValueError("Thematic attempt identity differs from the stored handle")
            return state

        original = read(accepted)
        if original.result_reference or not original.is_terminal:
            return original.result_reference
        latest = api.latest_attempt(accepted.execution_id)
        if latest is None or latest == accepted:
            return None
        state = read(latest)
        publication = state.result_reference
        if not publication:
            return None
        visited = set()
        while state.handle != accepted:
            if (state.execution_id != accepted.execution_id or not state.resumes_attempt_id
                    or state.attempt_id in visited):
                raise ValueError("Publishing attempt does not continue the accepted thematic attempt")
            visited.add(state.attempt_id)
            parent = api.registry.attempt_store(accepted.execution_id, state.resumes_attempt_id).read_state()
            if parent.attempt_id != state.resumes_attempt_id:
                raise ValueError("Thematic parent attempt identity differs from its reference")
            state = parent
        return publication
