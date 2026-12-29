"""Public detached-worker API for Profile Builder."""

from .api import (
    ProfileRunView,
    read_profile_run_view,
    reconcile_profile_run,
    request_profile_cancel,
    start_profile_run,
    submit_profile_decision,
)


def run_profile_worker(run_dir):
    """Import the CLI lazily so ``python -m ...worker`` has one module instance."""
    from .worker import run_profile_worker as _run_profile_worker

    return _run_profile_worker(run_dir)

__all__ = [
    "ProfileRunView",
    "read_profile_run_view",
    "reconcile_profile_run",
    "request_profile_cancel",
    "run_profile_worker",
    "start_profile_run",
    "submit_profile_decision",
]
