"""Session-local reuse of fully validated saved Reflection content.

The stores remain the authority for validation and all writes. File content is
fingerprinted on every lookup, including hits; metadata is never a trust key.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from pathlib import Path
import pickle
from typing import Any

import streamlit as st

from reflection_engine.Reflection_engine_UI.components.measurement_view import ActiveReflectionView


CACHE_KEY = "_reflection_saved_sessions"
ACTIVE_KEY = "_reflection_active_saved_session"
MAX_SESSIONS = 2


@dataclass(frozen=True)
class SavedSession:
    identity: tuple[str, str, bool]
    fingerprints: tuple[str, str]
    record: Any
    view: ActiveReflectionView | None


@dataclass(frozen=True)
class _SavedSnapshot:
    fingerprints: tuple[str, str]
    content: bytes


def _cache() -> OrderedDict:
    if CACHE_KEY not in st.session_state:
        st.session_state[CACHE_KEY] = OrderedDict()
    return st.session_state[CACHE_KEY]


def _identity(store: Any, run_id: str, draft: bool) -> tuple[str, str, bool]:
    return str(Path(store.base_dir).resolve()), run_id, draft


def _fingerprints(identity: tuple[str, str, bool]) -> tuple[str, str]:
    root, run_id, draft = identity
    run_dir = Path(root) / f"run_{run_id}"
    suffix = "draft" if draft else "artifact"
    # A replacement draft supersedes a completed publication of the same run.
    if not draft and (run_dir / f"run_{run_id}_draft.json").exists():
        raise ValueError("This reflection has been reopened for cohort editing.")
    digests: list[str] = []
    for name in (suffix, "uploaded_content"):
        digest = hashlib.sha256()
        with (run_dir / f"run_{run_id}_{name}.json").open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        digests.append(digest.hexdigest())
    return digests[0], digests[1]


def invalidate_saved_session(store: Any, run_id: str) -> None:
    root = str(Path(store.base_dir).resolve())
    cache = _cache()
    for identity in list(cache):
        if identity[:2] == (root, run_id):
            del cache[identity]
    active = st.session_state.get(ACTIVE_KEY)
    if isinstance(active, SavedSession) and active.identity[:2] == (root, run_id):
        st.session_state.pop(ACTIVE_KEY, None)


def prepare_saved_session(store: Any, run_id: str, *, draft: bool) -> SavedSession:
    """Return an isolated bundle, reusing active objects only while unchanged."""

    identity = _identity(store, run_id, draft)
    cache = _cache()
    try:
        before = _fingerprints(identity)
        cached = cache.get(identity)
        if cached is not None and cached.fingerprints == before:
            cache.move_to_end(identity)
            active = st.session_state.get(ACTIVE_KEY)
            if (
                isinstance(active, SavedSession)
                and active.identity == identity
                and active.fingerprints == before
            ):
                return active
            # Only our own validated, in-memory objects are serialized here.
            # A private byte snapshot cannot be mutated by an active consumer.
            return pickle.loads(cached.content)

        invalidate_saved_session(store, run_id)
        for attempt in range(2):
            if attempt:
                before = _fingerprints(identity)
            try:
                record = (
                    store.load_measurement_draft(run_id) if draft else store.load_run(run_id)
                )
                view = None if draft else ActiveReflectionView.build(record.result, record.measurement)
            except Exception:
                # A writer may have replaced one member of the pair mid-read.
                if attempt == 0 and _fingerprints(identity) != before:
                    continue
                raise
            if _fingerprints(identity) == before:
                bundle = SavedSession(identity, before, record, view)
                cache[identity] = _SavedSnapshot(
                    before, pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL),
                )
                while len(cache) > MAX_SESSIONS:
                    cache.popitem(last=False)
                return bundle
        raise ValueError("The saved reflection is changing. Please try opening it again.")
    except Exception:
        invalidate_saved_session(store, run_id)
        raise


def activate_saved_session(bundle: SavedSession, *, reset: bool = True) -> Any:
    """Commit an already prepared bundle; unchanged reruns preserve editor state."""

    if st.session_state.get(ACTIVE_KEY) is bundle:
        return bundle.record
    from reflection_engine.Reflection_engine_UI.state import (
        load_reflection_draft, load_reflection_run, set_reflection_draft,
    )

    if bundle.identity[2]:
        (load_reflection_draft if reset else set_reflection_draft)(
            bundle.record, _from_saved_session=True,
        )
    else:
        load_reflection_run(bundle.record, prepared_view=bundle.view, _from_saved_session=True)
    st.session_state[ACTIVE_KEY] = bundle
    return bundle.record


def read_attempt_since_last(api: Any, execution_id: str, attempt_id: str) -> Any:
    """Read current worker state without requesting already observed events."""

    key = (execution_id, attempt_id)
    previous_key, sequence = st.session_state.get("_reflection_progress_cursor", (None, 0))
    view = api.read_attempt(
        execution_id, attempt_id, after_sequence=sequence if previous_key == key else 0,
    )
    st.session_state["_reflection_progress_cursor"] = (key, view.state.committed_sequence)
    return view


def upload_preview(file_hash: str, file_name: str, file_bytes: bytes, *, parse: Any, summarize: Any):
    """Retain only the current preview, clearing it before any fallible change."""

    identity = (file_hash, file_name)
    previous = st.session_state.get("_reflection_upload_preview")
    if previous is not None and previous[0] == identity:
        return previous[1], previous[2]
    clear_upload_preview()
    parsed = parse(file_hash, file_name, file_bytes)
    detected = summarize(parsed)
    st.session_state["_reflection_upload_preview"] = (identity, parsed, detected)
    return parsed, detected


def clear_upload_preview() -> None:
    st.session_state.pop("_reflection_upload_preview", None)
