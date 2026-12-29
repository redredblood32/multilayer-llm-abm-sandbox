"""Lazy rollback transactions for topology toolbox actions.

The controller deliberately owns no topology-specific policy.  Its constructor
only stores callbacks; the potentially large composite snapshot is copied on
the first ``begin()`` call and is released after either ``commit()`` or
``rollback()``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable


_NO_SNAPSHOT = object()


class LazyRollbackTransaction:
    """Capture one composite rollback payload only when an action starts."""

    def __init__(
        self,
        *,
        capture_payload: Callable[[], Any],
        commit_action: Callable[[], None],
        restore_payload: Callable[[Any], None],
        on_commit_error: Callable[[Exception], None] | None = None,
        copier: Callable[[Any], Any] = deepcopy,
    ) -> None:
        self._capture_payload = capture_payload
        self._commit_action = commit_action
        self._restore_payload = restore_payload
        self._on_commit_error = on_commit_error
        self._copier = copier
        self._snapshot: Any = _NO_SNAPSHOT

    @property
    def active(self) -> bool:
        """Whether this action currently owns a rollback snapshot."""

        return self._snapshot is not _NO_SNAPSHOT

    def begin(self) -> None:
        """Capture the pre-action graph once; repeated calls are idempotent."""

        if self.active:
            return
        snapshot = self._copier(self._capture_payload())
        self._snapshot = snapshot

    def commit(self) -> bool:
        """Commit once, restoring the snapshot if synchronization fails."""

        try:
            self._commit_action()
        except Exception as exc:
            try:
                if self.active:
                    self._restore_payload(self._snapshot)
            finally:
                self._snapshot = _NO_SNAPSHOT
            if self._on_commit_error is not None:
                self._on_commit_error(exc)
            return False
        self._snapshot = _NO_SNAPSHOT
        return True

    def rollback(self) -> bool:
        """Restore a started action and release its snapshot immediately."""

        if not self.active:
            return False
        try:
            self._restore_payload(self._snapshot)
        finally:
            self._snapshot = _NO_SNAPSHOT
        return True
