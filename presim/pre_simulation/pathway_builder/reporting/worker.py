"""A report worker has no generation or publication responsibilities."""
import argparse
import json
from pathlib import Path

from filelock import FileLock

from pre_simulation.shared.project_manager import PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json
from .api import report_directory
from .archive import build_archive
from .data import clean


def run(directory):
    directory = Path(directory).resolve()
    request = json.loads((directory / "input.json").read_text())
    store = PreSimulationProjectStore(request["project_store_root"])
    project_id, run_id = request["project_id"], request["run_id"]
    if report_directory(store, project_id, run_id) != directory:
        raise ValueError("Report worker directory does not match its project and run")
    def update(**fields):
        with FileLock(str(directory / "control.lock"), timeout=15):
            state = json.loads((directory / "state.json").read_text())
            if state.get("attempt_id") != request["attempt_id"]:
                raise RuntimeError("Report attempt was replaced")
            state.update(fields)
            atomic_write_json(directory / "state.json", state)
    try:
        update(status="running", message="Reading saved results")
        result = build_archive(store.builder_paths(project_id, "pathway_builder").builder_dir,
            project_id, run_id, store.load_project(project_id).name, directory,
            progress=lambda message: update(message=message))
        update(status="completed", message="Report ready", **result)
    except Exception as exc:
        update(status="failed", message=clean(f"Could not prepare report: {exc}"))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    run(parser.parse_args().run_dir)
