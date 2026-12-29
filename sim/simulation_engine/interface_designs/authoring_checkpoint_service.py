"""Preview authoring checkpoint service: capture, save and restore preparation.

Implements the three frozen entry points of ``authoring_checkpoint_contract``
plus the restore helpers the coordinator integrates into the interface's
existing restore transaction. Streamlit-free: ``state`` is any mapping (the
real ``st.session_state`` or a plain dict in tests). The interface script is
reached only through ``checkpoint_bindings()``.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from datetime import datetime, timezone
import hashlib
from typing import Any

from simulation_artifacts import AUTHORING_ENVELOPE_SCHEMA, ArtifactSnapshot, LoadedArtifact
from simulation_artifacts.validation import canonical_json

from simulation_engine.interface_designs.authoring_checkpoint_adapters import (
    ADAPTERS,
    ADAPTERS_BY_OWNER,
    CARD_REGISTRY_KEY,
    DraftEnvelopeError,
    RETAINED_ENVELOPE_KEY,
    RETAINED_WIDGETS_KEY,
    RestoreContext,
    authoring_clear_keys,
    capture_editing_context,
    restore_editing_context,
    run_scoped_context_patch,
    selected_card_state,
    snapshot_identity,
)
from simulation_engine.interface_designs.authoring_checkpoint_contract import (
    CheckpointBlockedError,
    CheckpointCapture,
    CheckpointError,
    CheckpointOrigin,
    CheckpointReceipt,
    DRAFT_OWNERS,
    ORIGIN_PAGES,
    PreparedCheckpointRestore,
    checkpoint_bindings,
    run_draft_sync_hooks,
)


DRAFT_GENERATION_KEY = "_dashboard_draft_generation"
WORKFLOW_GENERATION_KEY = "preview_workflow_generation"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def section_fingerprints(sections: Mapping[str, Any]) -> dict[str, str]:
    return {name: _sha256(value) for name, value in sections.items()}


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------

def capture_drafts(state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Every owner's unfinished input; an owner without drafts maps to {}."""

    return {adapter.owner: adapter.capture(state) for adapter in ADAPTERS}


def capture_fingerprint(snapshot: Any, drafts: Mapping[str, Any],
                        editing_context: Mapping[str, Any], origin: CheckpointOrigin) -> str:
    return _sha256({
        "status": snapshot.status,
        "source_run_id": snapshot.source_run_id,
        "sections": snapshot.sections(),
        "drafts": drafts,
        "editing_context": editing_context,
        "origin": {"page": origin.page, "design_section": origin.design_section},
    })


def capture_checkpoint(state: MutableMapping[str, Any], origin: CheckpointOrigin) -> CheckpointCapture:
    """Freeze applied configuration, drafts and editing context.

    Runs the registered input-synchronisation hooks first (they only copy
    widget input into draft storage). Never applies, saves, locks, compiles or
    mutates canonical configuration; ``serialize_applied`` is the unchanged
    serializer used by manual Save.
    """

    if not isinstance(origin, CheckpointOrigin) or origin.page not in ORIGIN_PAGES:
        raise CheckpointError("Unknown checkpoint origin page.")
    bindings = checkpoint_bindings()
    generation = tuple(bindings.generation(state))
    project_id = str(generation[0] or "") if generation else ""
    if not project_id:
        raise CheckpointBlockedError("Select a Simulation Project before saving a checkpoint.")
    reason = bindings.blocked_reason(project_id)
    if reason:
        raise CheckpointBlockedError(reason)
    run_draft_sync_hooks(state)
    snapshot = bindings.serialize_applied()
    # The serializer may bind the session's first run id (not a workspace
    # replacement), so the generation is recorded after it, as the UI does.
    generation = tuple(bindings.generation(state))
    if str(generation[0] or "") != project_id:
        raise CheckpointBlockedError("The active Simulation Project changed. Try again.")
    drafts = capture_drafts(state)
    editing_context = capture_editing_context(state, origin)
    fingerprint = capture_fingerprint(snapshot, drafts, editing_context, origin)
    return CheckpointCapture(
        snapshot=snapshot,
        drafts=drafts,
        editing_context=editing_context,
        origin=origin,
        project_id=project_id,
        generation=generation,
        captured_at=_utc_now(),
        fingerprint=fingerprint,
    )


def authoring_envelope(capture: CheckpointCapture) -> dict[str, Any]:
    return {
        "schema": AUTHORING_ENVELOPE_SCHEMA,
        "drafts": {owner: dict(value) for owner, value in capture.drafts.items()},
        "editing_context": dict(capture.editing_context),
    }


def save_checkpoint(capture: CheckpointCapture, *, project_id: str, request_id: str) -> CheckpointReceipt:
    """Commit one frozen capture exactly once for ``request_id``.

    Rechecks project identity and ownership at consumption time. A retry of
    the same request with the same capture returns the committed receipt
    (``replayed=True``); the repository rejects a different capture.
    """

    if not isinstance(capture, CheckpointCapture):
        raise CheckpointError("save_checkpoint() requires a CheckpointCapture.")
    if str(project_id or "") != capture.project_id:
        raise CheckpointBlockedError("The checkpoint belongs to a different Simulation Project.")
    bindings = checkpoint_bindings()
    reason = bindings.blocked_reason(capture.project_id)
    if reason:
        raise CheckpointBlockedError(reason)
    record, sequence, replayed = bindings.repository.save_checkpoint(
        capture.snapshot,
        project_id=capture.project_id,
        request_id=request_id,
        authoring=authoring_envelope(capture),
        origin_page=capture.origin.page,
        capture_fingerprint=capture.fingerprint,
        includes_drafts=capture.includes_drafts,
    )
    return CheckpointReceipt(
        artifact_id=record.artifact_id,
        project_id=record.project_id,
        request_id=str(request_id),
        sequence=int(sequence),
        name=record.name,
        origin_page=capture.origin.page,
        created_at=record.created_at,
        includes_drafts=bool(record.includes_drafts),
        replayed=bool(replayed),
    )


# ---------------------------------------------------------------------------
# Restore
# ---------------------------------------------------------------------------

def _restore_context(loaded: LoadedArtifact) -> RestoreContext:
    # Adapters read these inputs. Lifecycle and Exposure detach the values
    # they edit, and each context owns its dropped-owner diagnostics.
    snapshot = loaded.snapshot
    sections = {
        "topology": snapshot.topology,
        "abm": snapshot.abm,
        "lifecycle": snapshot.lifecycle,
        "exposure": snapshot.exposure,
    }
    return RestoreContext(sections=sections, identity=snapshot_identity(sections))


def prepare_checkpoint_restore(loaded: LoadedArtifact) -> PreparedCheckpointRestore:
    """Validate and rebind a checkpoint's drafts before the workspace changes.

    Version 1 (or an artifact without an envelope) yields an empty plan, so
    restore clears the replaced workspace's drafts. Structural problems raise
    ``DraftEnvelopeError``; identities that no longer resolve are dropped and
    reported in ``dropped_owners`` (hidden elements remain valid owners).
    """

    if not isinstance(loaded, LoadedArtifact):
        raise CheckpointError("Checkpoint restore requires a validated LoadedArtifact.")
    version = int(loaded.record.schema_version)
    authoring = loaded.authoring
    if version < 2 or authoring is None:
        return PreparedCheckpointRestore(loaded=loaded, schema_version=version)
    if not isinstance(authoring, Mapping) or authoring.get("schema") != AUTHORING_ENVELOPE_SCHEMA:
        raise DraftEnvelopeError("Unsupported authoring envelope.")
    drafts = authoring.get("drafts")
    context = authoring.get("editing_context")
    if not isinstance(drafts, Mapping) or not isinstance(context, Mapping):
        raise DraftEnvelopeError("Authoring envelope drafts and context must be objects.")
    ctx = _restore_context(loaded)
    patch: dict[str, Any] = {}
    for owner, draft in drafts.items():
        if owner not in DRAFT_OWNERS:
            ctx.dropped.append(f"{owner}(unknown owner)")
            continue
        if not isinstance(draft, Mapping):
            raise DraftEnvelopeError(f"Draft owner {owner!r} must be an object.")
        patch.update(ADAPTERS_BY_OWNER[owner].restore(draft, ctx))
    context_patch = restore_editing_context(context, ctx)
    selected = selected_card_state(context, ctx)
    if selected is not None:
        element_id, entry = selected
        registry = dict(patch.get(CARD_REGISTRY_KEY, {}) or {})
        # A dirty draft entry wins over the clean context entry.
        registry.setdefault(element_id, entry)
        patch[CARD_REGISTRY_KEY] = registry
    patch.update({key: value for key, value in context_patch.items() if key != CARD_REGISTRY_KEY})
    return PreparedCheckpointRestore(
        loaded=loaded,
        schema_version=version,
        drafts={owner: dict(value) for owner, value in drafts.items() if owner in DRAFT_OWNERS},
        editing_context=dict(context),
        draft_state_patch=patch,
        dropped_owners=tuple(ctx.dropped),
    )


def materialize_restore_patch(prepared: PreparedCheckpointRestore, *, active_run_id: Any,
                              owners: Any = None) -> dict[str, Any]:
    """Full session patch for the restored run: run-independent + run-scoped.

    Run-scoped keys (identity-card activity, unsaved cluster narratives) embed
    the active run id, which the interface allocates during restore. ``owners``
    limits drafts to a subset (retained-envelope activation).
    """

    if prepared.schema_version < 2:
        return {}
    ctx = _restore_context(prepared.loaded)
    if owners is None:
        patch = dict(prepared.draft_state_patch)
    else:
        patch = {}
        for owner in owners:
            draft = prepared.drafts.get(owner)
            if isinstance(draft, Mapping):
                patch.update(ADAPTERS_BY_OWNER[owner].restore(draft, ctx))
        context_patch = restore_editing_context(prepared.editing_context, ctx)
        patch.update({k: v for k, v in context_patch.items() if k != CARD_REGISTRY_KEY})
        selected = selected_card_state(prepared.editing_context, ctx)
        if selected is not None:
            registry = dict(patch.get(CARD_REGISTRY_KEY, {}) or {})
            registry.setdefault(*selected)
            patch[CARD_REGISTRY_KEY] = registry
    element_draft = prepared.drafts.get(ADAPTERS_BY_OWNER["element_design"].owner)
    if isinstance(element_draft, Mapping) and (owners is None or "element_design" in owners):
        patch.update(ADAPTERS_BY_OWNER["element_design"].run_scoped_patch(element_draft, ctx, active_run_id))
    patch.update(run_scoped_context_patch(prepared.editing_context, ctx, active_run_id))
    return patch


def clear_authoring_draft_state(state: MutableMapping[str, Any]) -> None:
    """Remove the replaced workspace's drafts, UI namespaces and pending actions.

    Used as restore step 2 for every restore (version 1 included) and on
    project replacement. Canonical applied keys are untouched here; the
    existing transaction replaces those.
    """

    for key in authoring_clear_keys(state):
        try:
            del state[key]
        except KeyError:
            pass
    state[RETAINED_WIDGETS_KEY] = ()


def restore_generation_markers(state: MutableMapping[str, Any], generation: Any) -> None:
    """Bind cleanup markers to the restored generation so drafts survive it."""

    marker = tuple(generation)
    state[DRAFT_GENERATION_KEY] = marker
    state[WORKFLOW_GENERATION_KEY] = marker


# ---------------------------------------------------------------------------
# Original layout: retained envelope
# ---------------------------------------------------------------------------

def _owner_section_fingerprints(snapshot: ArtifactSnapshot) -> dict[str, str]:
    names = {name for adapter in ADAPTERS for name in adapter.sections}
    prints = section_fingerprints({name: getattr(snapshot, name) for name in names})
    return {
        adapter.owner: _sha256([prints.get(name) for name in adapter.sections])
        for adapter in ADAPTERS
    }


def retain_authoring_envelope(state: MutableMapping[str, Any], prepared: PreparedCheckpointRestore,
                              *, generation: Any) -> None:
    """Original layout: keep drafts dormant for a later switch to Preview.

    Records the restored applied sections per owner. The draft baseline is
    taken by ``observe_retained_baseline`` at the end of the same full-app
    Original run (after Original's own widgets seeded their defaults), so
    ordinary Original rendering is not mistaken for an explicit edit; until
    then the post-restore drafts serve as the baseline.
    """

    if prepared.schema_version < 2 or not (prepared.drafts or prepared.editing_context):
        state.pop(RETAINED_ENVELOPE_KEY, None)
        return
    state[RETAINED_ENVELOPE_KEY] = {
        "generation": tuple(generation),
        "prepared": prepared,
        "owner_sections": _owner_section_fingerprints(prepared.loaded.snapshot),
        "baseline": {
            owner: _sha256(value) for owner, value in capture_drafts(state).items()
        },
        "baseline_observed": False,
    }


def observe_retained_baseline(state: MutableMapping[str, Any]) -> None:
    """Call once at the end of each full-app Original run; only the first counts.

    The first Original render after the restore carries no user input, so the
    drafts it leaves (Original widgets seeding defaults) become the baseline
    that later explicit Original edits are compared against.
    """

    retained = state.get(RETAINED_ENVELOPE_KEY)
    if not isinstance(retained, MutableMapping) or retained.get("baseline_observed"):
        return
    retained["baseline"] = {
        owner: _sha256(value) for owner, value in capture_drafts(state).items()
    }
    retained["baseline_observed"] = True


def activate_retained_authoring_envelope(state: MutableMapping[str, Any], *, generation: Any,
                                         active_run_id: Any) -> tuple[str, ...]:
    """Apply retained drafts on entering Preview; returns invalidated owners.

    Call before any Preview widget mounts. An owner whose applied sections or
    draft keys changed since the restore (an explicit Original edit) is
    dropped instead of silently reviving stale values.
    """

    retained = state.pop(RETAINED_ENVELOPE_KEY, None)
    if not isinstance(retained, Mapping) or tuple(retained.get("generation", ())) != tuple(generation):
        return ()
    prepared = retained["prepared"]
    try:
        now_sections = _owner_section_fingerprints(checkpoint_bindings().serialize_applied())
    except Exception:
        return tuple(DRAFT_OWNERS)
    now_drafts = {owner: _sha256(value) for owner, value in capture_drafts(state).items()}
    keep, dropped = [], []
    for owner in DRAFT_OWNERS:
        if (now_sections.get(owner) == retained["owner_sections"].get(owner)
                and now_drafts.get(owner) == retained["baseline"].get(owner)):
            keep.append(owner)
        elif prepared.drafts.get(owner):
            dropped.append(owner)
    patch = materialize_restore_patch(prepared, active_run_id=active_run_id, owners=keep)
    for key, value in patch.items():
        state[key] = value
    return tuple(dropped)


__all__ = [
    "activate_retained_authoring_envelope",
    "authoring_envelope",
    "capture_checkpoint",
    "capture_drafts",
    "clear_authoring_draft_state",
    "materialize_restore_patch",
    "observe_retained_baseline",
    "prepare_checkpoint_restore",
    "restore_generation_markers",
    "retain_authoring_envelope",
    "save_checkpoint",
    "section_fingerprints",
]
