"""Register the worker and report startup errors before loading the numerical code."""
import os
import signal
import sys
from threading import Event, Thread
import traceback

from . import process_manager
from .run_store import RunStore, read


def main(workspace, job_id, attempt_id):
    store = RunStore(workspace)
    stopped = Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopped.set())
    thread = None
    try:
        # Keep import failures distinguishable from death during computation.
        from .runner import Cancelled, Progress, run_job
        with store.lock():
            state = store.state(job_id)
            if (state["status"] != "starting" or state["attempt_id"] != attempt_id
                    or read(store.active)["job_id"] != job_id):
                return
            worker = process_manager.identity(os.getpid())
            if state["worker"] is not None and state["worker"] != worker:
                return
            store.update(state, status="running", worker=worker)
            store.claim(state)
        progress = Progress(store.attempt(state), stopped)
        thread = Thread(target=progress.heartbeat, daemon=True)
        thread.start()
        try:
            run_job(store, state, progress)
        except Cancelled:
            status, message = "cancelled", None
        except InterruptedError as exc:
            status, message = "interrupted", str(exc)
        else:
            return
    except Exception as exc:
        traceback.print_exc()
        status, message = "failed", f"{type(exc).__name__}: {exc}"
    finally:
        stopped.set()
        if thread and thread.ident is not None:
            thread.join()

    with store.lock():
        try:
            current = store.state(job_id)
        except FileNotFoundError:
            return  # The external ownership record survives directory pruning.
        if current["attempt_id"] == attempt_id and current["status"] in {"starting", "running"}:
            if not store.adopt_completion(current):
                store.finish(current, status=status, error=message)


if __name__ == "__main__":
    main(*sys.argv[1:])
