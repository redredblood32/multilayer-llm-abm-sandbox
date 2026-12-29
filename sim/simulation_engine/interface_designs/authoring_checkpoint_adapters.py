"""Owner-specific capture/restore adapters for Preview authoring checkpoints.

Each adapter owns one ``DRAFT_OWNERS`` id and an explicit allowlist of session
keys. Keyed families (one key per element, layer, decision point or LLM role)
are enumerated from canonical identities in the current or restored topology,
never discovered by broad prefix. Nothing here reads all of session state as
a persistence contract, and nothing here imports the interface script.

Captured values are detached JSON. Python-only shapes that editors rely on
(tuples, sets, non-string mapping keys) are tagged so restore returns the
same type. Unsupported values (objects, NaN, callbacks) are skipped, never
stringified. Invalid draft *text* (for example malformed advanced JSON) is
just a string and is preserved verbatim.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any

from simulation_engine.interface_designs.authoring_checkpoint_contract import (
    CheckpointError,
    OWNER_ELEMENT_DESIGN,
    OWNER_EXECUTION,
    OWNER_EXPOSURE,
    OWNER_LAYER_VIEW,
    OWNER_LIFECYCLE,
    OWNER_LLM_MODELS,
    OWNER_PARAMETERS,
    OWNER_SPAWN_COLOUR,
)


class DraftEnvelopeError(CheckpointError):
    """A version-2 authoring envelope is structurally malformed."""


# ---------------------------------------------------------------------------
# Typed JSON codec
# ---------------------------------------------------------------------------

_TUPLE = "__tuple__"
_SET = "__set__"
_ITEMS = "__items__"
_MARKERS = frozenset({_TUPLE, _SET, _ITEMS})
_SECRET_PARTS = ("api_key", "apikey", "authorization", "credential", "password", "secret")


class _Unsupported(Exception):
    pass


def _is_secret_key(key: Any) -> bool:
    normalized = str(key).casefold().replace("-", "_")
    return normalized != "api_key_status" and any(part in normalized for part in _SECRET_PARTS)


def encode_value(value: Any) -> Any:
    """Detached JSON with tagged tuples/sets/non-string keys; secrets dropped."""

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _Unsupported
        return float(value)
    if isinstance(value, Mapping):
        if all(isinstance(key, str) for key in value) and not (set(value) & _MARKERS):
            return {
                key: encode_value(item)
                for key, item in value.items()
                if not _is_secret_key(key)
            }
        return {_ITEMS: [
            [encode_value(key), encode_value(item)]
            for key, item in value.items()
            if not _is_secret_key(key)
        ]}
    if isinstance(value, tuple):
        return {_TUPLE: [encode_value(item) for item in value]}
    if isinstance(value, (set, frozenset)):
        items = [encode_value(item) for item in value]
        return {_SET: sorted(items, key=repr)}
    if isinstance(value, list):
        return [encode_value(item) for item in value]
    raise _Unsupported


def decode_value(value: Any) -> Any:
    if isinstance(value, list):
        return [decode_value(item) for item in value]
    if isinstance(value, Mapping):
        if set(value) == {_TUPLE} and isinstance(value[_TUPLE], list):
            return tuple(decode_value(item) for item in value[_TUPLE])
        if set(value) == {_SET} and isinstance(value[_SET], list):
            return {_hashable(decode_value(item)) for item in value[_SET]}
        if set(value) == {_ITEMS} and isinstance(value[_ITEMS], list):
            return {
                _hashable(decode_value(pair[0])): decode_value(pair[1])
                for pair in value[_ITEMS]
                if isinstance(pair, list) and len(pair) == 2
            }
        return {str(key): decode_value(item) for key, item in value.items()}
    return deepcopy(value)


def _hashable(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_hashable(item) for item in value)
    return value


def _capture_keys(state: Mapping[str, Any], keys: Iterable[str]) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    for key in keys:
        if key in state and not _is_secret_key(key):
            try:
                captured[key] = encode_value(state[key])
            except _Unsupported:
                continue
    return captured


def _get(state: Any, key: str, default: Any = None) -> Any:
    try:
        return state[key]
    except KeyError:
        return default


# ---------------------------------------------------------------------------
# Identities
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TopologyIdentity:
    """Stable identities of one topology (live session or loaded snapshot)."""

    layer_refs: tuple[dict[str, Any], ...]
    element_ids: frozenset[str]
    cluster_ids: frozenset[str]
    layer_ids: frozenset[int]
    dp_ids: frozenset[str]

    def resolve_layer_ref(self, ref: Any) -> int | None:
        """Map a snapshot-local layer reference to an index in this topology.

        Durable ``layer_key`` wins; otherwise the captured index must still
        hold the same ``layer_id`` (layers without durable keys).
        """

        if not isinstance(ref, Mapping):
            return None
        key = str(ref.get("layer_key") or "")
        if key:
            matches = [i for i, item in enumerate(self.layer_refs) if item["layer_key"] == key]
            if len(matches) == 1:
                return matches[0]
        index = ref.get("index")
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(self.layer_refs):
            if self.layer_refs[index]["layer_id"] == ref.get("layer_id"):
                return index
        return None

    def layer_ref(self, index: Any) -> dict[str, Any] | None:
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(self.layer_refs):
            return dict(self.layer_refs[index])
        return None


def _attr_or_item(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _node_id(node: Any) -> str:
    return str(_attr_or_item(node, "id", "") or "").strip()


def _identity_from_layers(
    layers: Iterable[Any],
    *,
    descriptor_ids: Iterable[str] = (),
    decision_points: Iterable[Any] = (),
) -> TopologyIdentity:
    refs: list[dict[str, Any]] = []
    elements: set[str] = {str(item) for item in descriptor_ids}
    clusters: set[str] = set()
    layer_ids: set[int] = set()
    for index, layer in enumerate(list(layers or [])):
        try:
            layer_id = int(_attr_or_item(layer, "layer_id", 0) or 0)
        except (TypeError, ValueError):
            layer_id = 0
        layer_ids.add(layer_id)
        refs.append({
            "index": index,
            "layer_id": layer_id,
            "layer_key": str(_attr_or_item(layer, "layer_key", "") or ""),
        })
        for node in list(_attr_or_item(layer, "nodes", []) or []):
            if node_id := _node_id(node):
                elements.add(node_id)
        for cluster_id in dict(_attr_or_item(layer, "cluster_membership", {}) or {}):
            clusters.add(str(cluster_id))
        for cluster_id in dict(_attr_or_item(layer, "cluster_form", {}) or {}):
            clusters.add(str(cluster_id))
    elements |= clusters
    dp_ids = {
        str(item.get("id"))
        for item in list(decision_points or [])
        if isinstance(item, Mapping) and item.get("id") is not None
    }
    return TopologyIdentity(
        layer_refs=tuple(refs),
        element_ids=frozenset(elements),
        cluster_ids=frozenset(clusters),
        layer_ids=frozenset(layer_ids),
        dp_ids=frozenset(dp_ids),
    )


def live_identity(state: Mapping[str, Any]) -> TopologyIdentity:
    return _identity_from_layers(
        _get(state, "layer_", []) or [],
        descriptor_ids=[
            *dict(_get(state, "agent_descriptors", {}) or {}),
            *dict(_get(state, "generator_descriptors", {}) or {}),
        ],
        decision_points=_get(state, "decision_points", []) or [],
    )


def snapshot_identity(sections: Mapping[str, Any]) -> TopologyIdentity:
    topology = dict(sections.get("topology", {}) or {})
    abm = dict(sections.get("abm", {}) or {})
    return _identity_from_layers(
        list(topology.get("layers", []) or []),
        descriptor_ids=[
            *dict(topology.get("agent_descriptors", {}) or {}),
            *dict(topology.get("generator_descriptors", {}) or {}),
        ],
        decision_points=list(abm.get("decision_points", []) or []),
    )


@dataclass
class RestoreContext:
    sections: Mapping[str, Any]
    identity: TopologyIdentity
    dropped: list[str] = field(default_factory=list)

    def locked(self, section: str, flag: str) -> bool:
        return bool(dict(self.sections.get(section, {}) or {}).get(flag, False))


# ---------------------------------------------------------------------------
# Adapter base
# ---------------------------------------------------------------------------

class OwnerAdapter:
    owner: str = ""
    # Applied snapshot sections whose change invalidates this owner's drafts.
    sections: tuple[str, ...] = ()

    def keys(self, state: Mapping[str, Any], identity: TopologyIdentity) -> list[str]:
        raise NotImplementedError

    def capture(self, state: Mapping[str, Any]) -> dict[str, Any]:
        return _capture_keys(state, self.keys(state, live_identity(state)))

    def clear_keys(self, state: Mapping[str, Any]) -> list[str]:
        return self.keys(state, live_identity(state))

    def restore(self, draft: Mapping[str, Any], ctx: RestoreContext) -> dict[str, Any]:
        allowed = set(self.keys({}, ctx.identity))
        patch: dict[str, Any] = {}
        for key, value in draft.items():
            if key in allowed:
                patch[key] = decode_value(value)
            else:
                ctx.dropped.append(f"{self.owner}:{key}")
        return patch


# ---------------------------------------------------------------------------
# Layer view
# ---------------------------------------------------------------------------

TOPOLOGY_KEY_PREFIX = "interface_plotly_topology"
LAYER_VIEW_FIELDS = (
    "visible_layers_widget", "add_layer_target", "edge_source", "edge_target",
    "edge_sources", "edge_targets", "remove_edges", "swap_layer_a", "swap_layer_b",
    "remove_layer", "layer_action_layers", "remove_element", "remove_elements",
    "cluster_agent_count", "cluster_radius", "hide_clusters",
)
_ELEMENT_FIELDS = ("edge_source", "edge_target", "remove_element")
_ELEMENT_LIST_FIELDS = ("edge_sources", "edge_targets", "remove_elements", "hide_clusters")


# Widget defaults of the topology toolbox (cross_layer_plotly_editor).
_LAYER_VIEW_DEFAULTS = {"cluster_agent_count": 5, "cluster_radius": 1.15}


class LayerViewAdapter(OwnerAdapter):
    owner = OWNER_LAYER_VIEW
    sections = ("topology",)

    def keys(self, state, identity):
        return [f"{TOPOLOGY_KEY_PREFIX}_{name}" for name in LAYER_VIEW_FIELDS]

    @staticmethod
    def _applied_view(state: Mapping[str, Any], identity: TopologyIdentity) -> tuple[list[str], list[str]]:
        """(visible layer ids, collapsed cluster ids) of the applied view, as sorted reprs."""

        topology = _get(state, f"{TOPOLOGY_KEY_PREFIX}_state")
        visible = getattr(topology, "visible_layer_ids", None)
        if visible is None:
            visible = identity.layer_ids
        collapsed_source = getattr(topology, "collapsed_by_layer", None)
        if collapsed_source is None:
            collapsed_source = _get(state, "collapsed_by_layer", {}) or {}
        collapsed = {
            str(cluster_id)
            for ids in dict(collapsed_source).values()
            for cluster_id in (ids or ())
        }
        return sorted(repr(item) for item in visible), sorted(collapsed)

    def capture(self, state):
        identity = live_identity(state)
        applied_visible, applied_collapsed = self._applied_view(state, identity)
        captured = {}
        for key, value in super().capture(state).items():
            name = key[len(TOPOLOGY_KEY_PREFIX) + 1:]
            if _LAYER_VIEW_DEFAULTS.get(name, object()) == value:
                continue
            if name == "visible_layers_widget":
                if isinstance(value, list) and sorted(repr(item) for item in value) == applied_visible:
                    continue  # matches the applied view: not an unfinished edit
            elif name == "hide_clusters":
                if isinstance(value, list) and sorted(str(item) for item in value) == applied_collapsed:
                    continue
            elif value in (None, "", []):
                continue
            captured[key] = value
        return captured

    def restore(self, draft, ctx):
        patch = super().restore(draft, ctx)
        alive = ctx.identity.element_ids
        for name in _ELEMENT_FIELDS:
            key = f"{TOPOLOGY_KEY_PREFIX}_{name}"
            value = patch.get(key)
            if isinstance(value, str) and value and value not in alive:
                patch.pop(key)
                ctx.dropped.append(f"{self.owner}:{key}")
        for name in _ELEMENT_LIST_FIELDS:
            key = f"{TOPOLOGY_KEY_PREFIX}_{name}"
            value = patch.get(key)
            if isinstance(value, list) and all(isinstance(item, str) for item in value):
                kept = [item for item in value if item in alive]
                if kept != value:
                    ctx.dropped.append(f"{self.owner}:{key}")
                    patch[key] = kept
        return patch


# ---------------------------------------------------------------------------
# Agent / Generator / Cluster Design
# ---------------------------------------------------------------------------

CARD_REGISTRY_KEY = "element_settings_card_state_registry"
RUNTIME_DRAFTS_KEY = "preview_element_runtime_drafts"
IDENTITY_DRAFTS_KEY = "element_identity_drafts"
LEGACY_CLUSTER_PROMPT_DRAFT_KEY = "_cluster_prompt_editor_draft"
_CARD_TRANSIENT_FIELDS = ("pending_toast",)


def identity_active_key(run_id: Any, element_id: str) -> str:
    return f"element_identity_active_{run_id}_{element_id}"


def cluster_narrative_key(run_id: Any, element_id: str) -> str:
    return f"cluster_narrative_{run_id}_{element_id}"


def element_view_keys(element_id: str) -> tuple[str, str]:
    return (f"element_settings_view_{element_id}", f"element_settings_view_choice_{element_id}")


def _card_entry_unfinished(entry: Any) -> bool:
    if not isinstance(entry, Mapping):
        return False
    return bool(entry.get("dirty")) or any(
        bool(value) for key, value in entry.items()
        if str(key).startswith("advanced_") and str(key).endswith("_pending")
    )


def _clean_card_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    cleaned = {key: value for key, value in entry.items() if key not in _CARD_TRANSIENT_FIELDS}
    # Validation messages are recomputed from restored input, never replayed.
    if "validation_error" in cleaned:
        cleaned["validation_error"] = ""
    return cleaned


class ElementDesignAdapter(OwnerAdapter):
    """Card registry entries, runtime drafts, identity drafts, cluster narratives.

    Captured per element id. Run-scoped widget keys (cluster narratives) are
    stored by element id and rebound to the restored run by
    ``run_scoped_patch``.
    """

    owner = OWNER_ELEMENT_DESIGN
    sections = ("topology",)

    def keys(self, state, identity):
        return [CARD_REGISTRY_KEY, RUNTIME_DRAFTS_KEY, IDENTITY_DRAFTS_KEY]

    def capture(self, state):
        identity = live_identity(state)
        alive = identity.element_ids
        captured: dict[str, Any] = {}
        registry = _get(state, CARD_REGISTRY_KEY)
        if isinstance(registry, Mapping):
            cards = {}
            for element_id, entry in registry.items():
                if str(element_id) in alive and _card_entry_unfinished(entry):
                    try:
                        cards[str(element_id)] = encode_value(_clean_card_entry(entry))
                    except _Unsupported:
                        continue
            if cards:
                captured["cards"] = cards
        runtime = _get(state, RUNTIME_DRAFTS_KEY)
        if isinstance(runtime, Mapping):
            values = {}
            for element_id, fields in runtime.items():
                if str(element_id) in alive and isinstance(fields, Mapping) and fields:
                    try:
                        values[str(element_id)] = encode_value(dict(fields))
                    except _Unsupported:
                        continue
            if values:
                captured["runtime"] = values
        identities = _get(state, IDENTITY_DRAFTS_KEY)
        if isinstance(identities, Mapping):
            values = {}
            for element_id, draft in identities.items():
                if str(element_id) in alive and isinstance(draft, Mapping) and draft.get("dirty"):
                    try:
                        values[str(element_id)] = encode_value(dict(draft))
                    except _Unsupported:
                        continue
            if values:
                captured["identity"] = values
        run_id = _get(state, "active_run_id")
        narratives = {}
        for cluster_id in sorted(identity.cluster_ids):
            key = cluster_narrative_key(run_id, cluster_id)
            value = _get(state, key)
            source = _get(state, f"{key}_source")
            if isinstance(value, str) and source is not None and value != source:
                narratives[cluster_id] = {"value": value, "source": str(source)}
        if narratives:
            captured["cluster_narratives"] = narratives
        legacy = _get(state, LEGACY_CLUSTER_PROMPT_DRAFT_KEY)
        if isinstance(legacy, Mapping) and legacy:
            try:
                captured["legacy_cluster_prompt_draft"] = encode_value(dict(legacy))
            except _Unsupported:
                pass
        return captured

    def clear_keys(self, state):
        keys = [CARD_REGISTRY_KEY, RUNTIME_DRAFTS_KEY, IDENTITY_DRAFTS_KEY,
                LEGACY_CLUSTER_PROMPT_DRAFT_KEY]
        # Run-scoped and versioned widget keys of the replaced workspace.
        for key in list(state):
            text = str(key)
            if text.startswith((
                "element_settings_card_widget__", "element_identity_",
                "cluster_narrative_", "preview_element_runtime_",
                "element_settings_view_",
            )):
                keys.append(text)
        return keys

    def restore(self, draft, ctx):
        alive = ctx.identity.element_ids
        patch: dict[str, Any] = {}
        for section, key in (("cards", CARD_REGISTRY_KEY), ("runtime", RUNTIME_DRAFTS_KEY),
                             ("identity", IDENTITY_DRAFTS_KEY)):
            values = draft.get(section)
            if values is None:
                continue
            if not isinstance(values, Mapping):
                raise DraftEnvelopeError(f"element_design.{section} must be an object.")
            restored = {}
            for element_id, value in values.items():
                if element_id not in alive:
                    ctx.dropped.append(f"{self.owner}:{section}:{element_id}")
                    continue
                if not isinstance(value, Mapping):
                    raise DraftEnvelopeError(f"element_design.{section}.{element_id} must be an object.")
                restored[element_id] = decode_value(value)
            if restored:
                patch[key] = restored
        legacy = draft.get("legacy_cluster_prompt_draft")
        if isinstance(legacy, Mapping):
            patch[LEGACY_CLUSTER_PROMPT_DRAFT_KEY] = decode_value(legacy)
        for section in draft:
            if section not in {"cards", "runtime", "identity", "cluster_narratives",
                               "legacy_cluster_prompt_draft"}:
                ctx.dropped.append(f"{self.owner}:{section}")
        return patch

    def run_scoped_patch(self, draft, ctx, run_id) -> dict[str, Any]:
        patch: dict[str, Any] = {}
        narratives = draft.get("cluster_narratives") or {}
        if not isinstance(narratives, Mapping):
            raise DraftEnvelopeError("element_design.cluster_narratives must be an object.")
        for cluster_id, item in narratives.items():
            if cluster_id not in ctx.identity.cluster_ids or not isinstance(item, Mapping):
                continue
            key = cluster_narrative_key(run_id, cluster_id)
            patch[key] = str(item.get("value", ""))
            patch[f"{key}_source"] = str(item.get("source", ""))
        return patch


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

class ParametersAdapter(OwnerAdapter):
    """Authoring-mode label and spread parameter widgets.

    Grid/subgrid, simulation type and the authoring mode itself are already
    working values in the version-1 ``abm`` section and round-trip there.
    """

    owner = OWNER_PARAMETERS
    sections = ("abm",)

    def keys(self, state, identity):
        # ``abm_authoring_mode_label`` mirrors the applied mode and is rebuilt
        # from it; only spread parameter widgets can hold unfolded input.
        keys = []
        mode = str(_get(state, "abm_authoring_mode", "") or "")
        module_id = mode.split(":", 1)[1] if mode.startswith("spread:") else ""
        if module_id:
            for name in dict(_get(state, "spread_abm_module_params", {}) or {}):
                keys.append(f"spread_abm_param_{module_id}_{name}")
        for family, source in (
            ("delay", "spread_abm_transition_delays"),
            ("probability", "spread_abm_transition_probabilities"),
            ("threshold", "spread_abm_transition_thresholds"),
        ):
            for name in dict(_get(state, source, {}) or {}):
                keys.append(f"spread_abm_transition_{family}_{name}")
        return keys

    def capture(self, state):
        captured = {}
        mode = str(_get(state, "abm_authoring_mode", "") or "")
        module_id = mode.split(":", 1)[1] if mode.startswith("spread:") else ""
        applied: dict[str, Any] = {}
        if module_id:
            for name, value in dict(_get(state, "spread_abm_module_params", {}) or {}).items():
                applied[f"spread_abm_param_{module_id}_{name}"] = value
        for family, source in (
            ("delay", "spread_abm_transition_delays"),
            ("probability", "spread_abm_transition_probabilities"),
            ("threshold", "spread_abm_transition_thresholds"),
        ):
            for name, value in dict(_get(state, source, {}) or {}).items():
                applied[f"spread_abm_transition_{family}_{name}"] = value
        for key, value in _capture_keys(state, list(applied)).items():
            if decode_value(value) != applied[key]:
                captured[key] = value
        return captured

    def restore(self, draft, ctx):
        abm = dict(ctx.sections.get("abm", {}) or {})
        spread = dict(abm.get("spread_state", {}) or {})
        allowed_state = {
            "abm_authoring_mode": abm.get("abm_authoring_mode"),
            "spread_abm_module_params": spread.get("spread_abm_module_params", {}),
            "spread_abm_transition_delays": spread.get("spread_abm_transition_delays", {}),
            "spread_abm_transition_probabilities": spread.get("spread_abm_transition_probabilities", {}),
            "spread_abm_transition_thresholds": spread.get("spread_abm_transition_thresholds", {}),
        }
        allowed = set(self.keys(allowed_state, ctx.identity))
        patch = {}
        for key, value in draft.items():
            if key in allowed:
                patch[key] = decode_value(value)
            else:
                ctx.dropped.append(f"{self.owner}:{key}")
        return patch


# ---------------------------------------------------------------------------
# Spawn & Colour
# ---------------------------------------------------------------------------

SPAWN_WIDGET_FIELDS = ("pattern", "line_preset", "circle_anchor", "radius", "strength")
_SPAWN_FIELD_MAP = {"line_preset": "line_preset", "circle_anchor": "circle_anchor",
                    "radius": "radius_cells", "strength": "strength"}
ABM_CONTEXT_KEYS = (
    "preview_abm_stage", "preview_abm_dp_id", "preview_abm_spread_view",
    "preview_abm_selection_mode", "preview_abm_locate",
    "preview_abm_inspected_agent", "preview_abm_inspected_subgrid",
)


class SpawnColourAdapter(OwnerAdapter):
    """Per-layer Spawn widget values, unsaved DP colour selections, seed tiles.

    Spawn ``layer_drafts`` and DP colours/saved flags are working values in
    the version-1 ``abm`` section; these keys are the widget-level input that
    has not yet been folded into them.
    """

    owner = OWNER_SPAWN_COLOUR
    sections = ("abm",)

    def keys(self, state, identity):
        keys = [
            f"abm_spawn_{name}_{layer_id}"
            for layer_id in sorted(identity.layer_ids)
            for name in SPAWN_WIDGET_FIELDS
        ]
        for dp_id in sorted(identity.dp_ids):
            keys += [f"subgrid_multiselect_{dp_id}", f"color_select_{dp_id}"]
        keys.append("preview_abm_seed_selection")
        return keys

    def capture(self, state):
        identity = live_identity(state)
        captured: dict[str, Any] = {}
        layer_drafts = dict(_get(state, "abm_spawn_layer_drafts", {}) or {})
        for layer_id in sorted(identity.layer_ids):
            keys = [f"abm_spawn_{name}_{layer_id}" for name in SPAWN_WIDGET_FIELDS]
            widgets = _capture_keys(state, keys)
            if not widgets:
                continue
            folded = dict(layer_drafts.get(str(layer_id), {}) or {})
            folded.setdefault("pattern", "uniform")
            pattern = widgets.get(f"abm_spawn_pattern_{layer_id}", folded["pattern"])
            changed = pattern != folded.get("pattern")
            if not changed and pattern != "uniform":
                for name, field_name in _SPAWN_FIELD_MAP.items():
                    key = f"abm_spawn_{name}_{layer_id}"
                    if key in widgets and decode_value(widgets[key]) != folded.get(field_name):
                        changed = True
            if changed:
                captured.update(widgets)
        for dp_id in sorted(identity.dp_ids):
            # A staged colour only matters while tiles are selected for it.
            selection = _capture_keys(state, [f"subgrid_multiselect_{dp_id}", f"color_select_{dp_id}"])
            if selection.get(f"subgrid_multiselect_{dp_id}"):
                captured.update(selection)
        seed = _capture_keys(state, ["preview_abm_seed_selection"])
        if seed.get("preview_abm_seed_selection"):
            captured.update(seed)
        return captured


# ---------------------------------------------------------------------------
# Lifecycle & Exposure
# ---------------------------------------------------------------------------

def lifecycle_editor_key(signature: Any) -> str:
    signature = signature or ("color:white",)
    digest = hashlib.sha256(repr(tuple(signature)).encode("utf-8")).hexdigest()[:16]
    return f"lifecycle_rule_editor__{digest}"


class LifecycleAdapter(OwnerAdapter):
    """Pending data-editor budgets not yet folded into ``lifecycle_rule_rows``.

    Unlocked ``lifecycle_rule_rows`` already round-trip in the version-1
    section. ``st.data_editor`` state cannot be written back through session
    state, so restore folds valid pending budgets into the rows instead.
    """

    owner = OWNER_LIFECYCLE
    sections = ("lifecycle",)

    def keys(self, state, identity):
        return [lifecycle_editor_key(_get(state, "lifecycle_rule_source_signature"))]

    def capture(self, state):
        if _get(state, "lifecycle_locked", False):
            return {}
        key = self.keys(state, live_identity(state))[0]
        value = _get(state, key)
        if not isinstance(value, Mapping):
            return {}
        edited = value.get("edited_rows") or {}
        if not edited:
            return {}
        try:
            return {"edited_rows": encode_value(dict(edited))}
        except _Unsupported:
            return {}

    def restore(self, draft, ctx):
        if not draft:
            return {}
        edited = decode_value(draft.get("edited_rows") or {})
        if not isinstance(edited, Mapping):
            raise DraftEnvelopeError("lifecycle.edited_rows must be an object.")
        if ctx.locked("lifecycle", "lifecycle_locked"):
            ctx.dropped.append(f"{self.owner}:edited_rows(locked)")
            return {}
        rows = deepcopy(list(dict(ctx.sections.get("lifecycle", {}) or {}).get("lifecycle_rule_rows", []) or []))
        changed = False
        for raw_index, changes in edited.items():
            try:
                index = int(raw_index)
            except (TypeError, ValueError):
                continue
            if not (0 <= index < len(rows)) or not isinstance(changes, Mapping):
                ctx.dropped.append(f"{self.owner}:row:{raw_index}")
                continue
            budget = changes.get("budget")
            if isinstance(budget, (int, float)) and not isinstance(budget, bool) and budget >= 0 and float(budget).is_integer():
                rows[index] = {**rows[index], "budget": int(budget)}
                changed = True
            else:
                ctx.dropped.append(f"{self.owner}:row:{raw_index}:budget")
        return {"lifecycle_rule_rows": rows} if changed else {}


def exposure_field_key(owner_type: str, audience_key: str) -> str:
    digest = hashlib.sha256(f"{owner_type}\0{audience_key}".encode("utf-8")).hexdigest()[:16]
    return f"exposure_fields__{digest}"


class ExposureAdapter(OwnerAdapter):
    owner = OWNER_EXPOSURE
    sections = ("exposure", "topology")

    def keys(self, state, identity):
        keys = []
        for owner_type, audiences in dict(_get(state, "exposure_policy_selections", {}) or {}).items():
            for audience_key in dict(audiences or {}):
                keys.append(exposure_field_key(str(owner_type), str(audience_key)))
        return keys

    def capture(self, state):
        if _get(state, "exposure_locked", False):
            return {}
        pending: dict[str, dict[str, Any]] = {}
        for owner_type, audiences in dict(_get(state, "exposure_policy_selections", {}) or {}).items():
            for audience_key, applied in dict(audiences or {}).items():
                value = _get(state, exposure_field_key(str(owner_type), str(audience_key)))
                if isinstance(value, list) and list(value) != list(applied or []):
                    pending.setdefault(str(owner_type), {})[str(audience_key)] = [str(item) for item in value]
        return {"selections": pending} if pending else {}

    def restore(self, draft, ctx):
        if not draft:
            return {}
        pending = draft.get("selections")
        if not isinstance(pending, Mapping):
            raise DraftEnvelopeError("exposure.selections must be an object.")
        if ctx.locked("exposure", "exposure_locked"):
            ctx.dropped.append(f"{self.owner}:selections(locked)")
            return {}
        selections = deepcopy(dict(dict(ctx.sections.get("exposure", {}) or {}).get("exposure_policy_selections", {}) or {}))
        changed = False
        for owner_type, audiences in pending.items():
            if not isinstance(audiences, Mapping):
                raise DraftEnvelopeError("exposure.selections entries must be objects.")
            for audience_key, fields in audiences.items():
                if owner_type in selections and audience_key in dict(selections[owner_type] or {}) and isinstance(fields, list):
                    selections[owner_type][audience_key] = [str(item) for item in fields]
                    changed = True
                else:
                    ctx.dropped.append(f"{self.owner}:{owner_type}:{audience_key}")
        return {"exposure_policy_selections": selections} if changed else {}


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

EXECUTION_DRAFT_KEYS = (
    "sim_loop_draft_stages", "sim_loop_agent_layer", "sim_loop_agent_type",
    "sim_loop_agent_ids", "sim_loop_lifecycle_operator", "sim_loop_lifecycle_color",
    "sim_loop_generator_picker", "sim_loop_flows_to_remove", "sim_loop_tag_picker",
    "sim_loop_stage_target", "preview_execution_order_occurrence",
)
# Values equal to the restore defaults are not unfinished edits.
_EXECUTION_DEFAULTS = {
    "sim_loop_draft_stages": [], "sim_loop_agent_layer": None, "sim_loop_agent_type": None,
    "sim_loop_agent_ids": [], "sim_loop_lifecycle_operator": "any",
    "sim_loop_lifecycle_color": None, "sim_loop_generator_picker": None,
    "sim_loop_flows_to_remove": [], "sim_loop_tag_picker": None,
    "sim_loop_stage_target": None, "preview_execution_order_occurrence": 0,
}


class ExecutionAdapter(OwnerAdapter):
    owner = OWNER_EXECUTION
    sections = ("simulation_loop",)

    def keys(self, state, identity):
        return list(EXECUTION_DRAFT_KEYS)

    def capture(self, state):
        captured = super().capture(state)
        return {
            key: value for key, value in captured.items()
            if decode_value(value) != _EXECUTION_DEFAULTS.get(key, object())
        }


# ---------------------------------------------------------------------------
# LLM Models
# ---------------------------------------------------------------------------

def _llm_namespaces() -> dict[str, str]:
    from simulation_engine.llm import llm_config_panel_sim_engine as panel

    namespaces = {"shared_provider": panel.SHARED_PROVIDER_NAMESPACE}
    namespaces.update({f"generator.{role}": ns for role, ns in panel.GENERATOR_ROLE_NAMESPACES.items()})
    namespaces.update({f"agent.{role}": ns for role, ns in panel.AGENT_NAMESPACES.items()})
    return namespaces


def _llm_suffix(namespace: str) -> str:
    from simulation_engine.llm import llm_config_panel_sim_engine as panel

    return panel._key("x", namespace)[2:]


_LLM_PROVIDERS = "openai|openrouter|ollama"
# Request parameters the native panel can render (names may contain "_").
_LLM_OPTIONAL_PARAMETERS = (
    "temperature", "max_tokens", "top_p", "top_k", "min_p", "presence_penalty",
    "frequency_penalty", "repetition_penalty", "seed", "stop", "reasoning_max_tokens",
)


def _llm_role_pattern(suffix: str) -> re.Pattern[str]:
    # Provider/model/parameter/reasoning widgets of one role; never api_key_*.
    return re.compile(
        rf"^(?:provider_selectbox|model_selectbox|timeout|fixed_concurrency"
        rf"|param_(?:{_LLM_PROVIDERS})_[A-Za-z0-9_]+"
        rf"|reasoning(?:_toggle)?_(?:{_LLM_PROVIDERS})_[A-Za-z0-9_]+)_{re.escape(suffix)}"
        # Current Default/Custom selectors and legacy optional checkboxes.
        rf"(?:_enabled|_mode)?$"
    )


class LLMModelsAdapter(OwnerAdapter):
    """Per-role payload drafts and provider/model/parameter widgets.

    Credentials, provider configuration (hosts, API keys) and lock flags are
    excluded; ``api_key_status`` is stripped so restore can never fabricate
    credential availability (the native owner recomputes it).
    """

    owner = OWNER_LLM_MODELS
    sections = ("llm_configuration",)

    def _role_keys(self, keys: Iterable[str]) -> dict[str, list[str]]:
        roles: dict[str, list[str]] = {}
        key_list = [str(key) for key in keys]
        for role, namespace in _llm_namespaces().items():
            suffix = _llm_suffix(namespace)
            pattern = _llm_role_pattern(suffix)
            roles[role] = [key for key in key_list if pattern.match(key) and not _is_secret_key(key)]
        return roles

    def keys(self, state, identity):
        keys = ["llm_role_editor_drafts"]
        for role, namespace in _llm_namespaces().items():
            keys.append(f"llm_payload_descriptor_{_llm_suffix(namespace)}")
        for role_keys in self._role_keys(state).values():
            keys += role_keys
        return keys

    @staticmethod
    def _applied_descriptor(state: Mapping[str, Any], role: str) -> Any:
        config = _get(state, "sim_engine_llm_configuration")
        if not isinstance(config, Mapping) or role == "shared_provider":
            return None
        section, _, name = role.partition(".")
        value = config.get(section)
        if section == "generator" and not isinstance(value, Mapping):
            return None
        descriptor = dict(value or {}).get(name) if isinstance(value, Mapping) else None
        if isinstance(descriptor, Mapping):
            return {k: v for k, v in descriptor.items() if k != "api_key_status"}
        return None

    @staticmethod
    def _widgets_diverge(payload: Mapping[str, Any], widgets: Mapping[str, Any], suffix: str) -> bool:
        """Latest role input not yet folded into the payload (rebuilt on render)."""

        provider = str(payload.get("provider", "") or "")
        kwargs = dict(payload.get("request_kwargs", {}) or {})
        expected = {
            f"model_selectbox_{suffix}": payload.get("model"),
            f"timeout_{suffix}": payload.get("timeout"),
        }
        for name, value in kwargs.items():
            expected[f"param_{provider}_{name}_{suffix}"] = value
        if any(
            key in widgets and decode_value(widgets[key]) != value
            for key, value in expected.items()
        ):
            return True
        effort = kwargs.get("reasoning_effort")
        tail = f"_{suffix}"
        known = sorted(set(kwargs) | set(_LLM_OPTIONAL_PARAMETERS), key=len, reverse=True)

        def parameter_of(stem: str) -> str | None:
            # Longest match, so "reasoning_max_tokens" never reads as "max_tokens".
            return next((name for name in known if stem.endswith(f"_{name}")), None)

        for key, raw in widgets.items():
            value = decode_value(raw)
            if key.endswith(f"{tail}_mode"):
                name = parameter_of(key[: -len(f"{tail}_mode")])
                if name is not None and (value == "Custom") != (name in kwargs):
                    return True
            elif key.endswith(f"{tail}_enabled"):
                # Optional parameter switched on/off but not yet in the payload.
                if key[:-len("_enabled")] + "_mode" in widgets:
                    continue
                name = parameter_of(key[: -len(f"{tail}_enabled")])
                if name is not None and bool(value) != (name in kwargs):
                    return True
            elif key.startswith("reasoning_toggle_"):
                if key.replace("reasoning_toggle_", "reasoning_", 1) in widgets:
                    continue
                if bool(value) != (effort == "on"):
                    return True
            elif key.startswith("reasoning_"):
                if value != effort:
                    return True
            elif key.startswith(f"param_{provider}_") and key.endswith(tail):
                # Model-specific parameter widgets: param_{provider}_{slug}_{mode}_{name}.
                name = parameter_of(key[: -len(tail)])
                if name in kwargs and value != kwargs[name]:
                    return True
        return False

    def capture(self, state):
        captured: dict[str, Any] = {}
        config = _get(state, "sim_engine_llm_configuration")
        all_locked = isinstance(config, Mapping) and config.get("all_locked") is True
        banks = _get(state, "llm_role_editor_drafts", {}) or {}
        if all_locked and _get(state, "llm_locked") and _get(state, "provider_locked") and not banks:
            return {}
        for role, namespace in _llm_namespaces().items():
            suffix = _llm_suffix(namespace)
            if role == "shared_provider":
                if not _get(state, "provider_locked"):
                    widgets = _capture_keys(state, [f"provider_selectbox_{suffix}"])
                    if widgets:
                        captured[role] = {"widgets": widgets}
                continue
            payload = _get(state, f"llm_payload_descriptor_{suffix}")
            cleaned = (
                {k: v for k, v in payload.items() if k != "api_key_status"}
                if isinstance(payload, Mapping) else {}
            )
            pattern = _llm_role_pattern(suffix)
            widgets = _capture_keys(state, [str(k) for k in state if pattern.match(str(k))])
            editor = banks.get(namespace)
            applied = self._applied_descriptor(state, role)
            pending_selection = bool(editor and (
                editor.get('selected_provider', editor.get('provider')) != editor.get('provider')
                or editor.get('selected_models', {}).get(editor.get('provider'), editor.get('model')) != editor.get('model')
            ))
            if editor and not pending_selection and not any(
                entry.get("edited") and entry.get("payload") != applied
                for models in editor.get("drafts", {}).values() for entry in models.values()
            ):
                editor = None  # committed values and untouched defaults rehydrate without a draft
            if not editor and (not cleaned or (
                cleaned == self._applied_descriptor(state, role)
                and not self._widgets_diverge(cleaned, widgets, suffix)
            )):
                continue  # untouched or already applied: not an unfinished choice
            entry: dict[str, Any] = {}
            if editor:
                from simulation_engine.llm.llm_config_panel_sim_engine import sanitize_role_editor_bank
                entry["editor"] = encode_value(sanitize_role_editor_bank(namespace, editor))
            try:
                entry["payload"] = encode_value(cleaned)
            except _Unsupported:
                pass
            if widgets:
                entry["widgets"] = widgets
            if entry:
                captured[role] = entry
        return captured

    def restore(self, draft, ctx):
        namespaces = _llm_namespaces()
        patch: dict[str, Any] = {}
        for role, entry in draft.items():
            if role not in namespaces or not isinstance(entry, Mapping):
                ctx.dropped.append(f"{self.owner}:{role}")
                continue
            suffix = _llm_suffix(namespaces[role])
            editor = entry.get("editor")
            if isinstance(editor, Mapping):
                from simulation_engine.llm.llm_config_panel_sim_engine import sanitize_role_editor_bank
                patch.setdefault("llm_role_editor_drafts", {})[namespaces[role]] = sanitize_role_editor_bank(
                    namespaces[role], decode_value(editor))
            payload = entry.get("payload")
            if isinstance(payload, Mapping):
                decoded = decode_value(payload)
                decoded.pop("api_key_status", None)
                patch[f"llm_payload_descriptor_{suffix}"] = decoded
            widgets = entry.get("widgets") or {}
            if not isinstance(widgets, Mapping):
                raise DraftEnvelopeError("llm_models widgets must be an object.")
            pattern = _llm_role_pattern(suffix)
            for key, value in widgets.items():
                if pattern.match(key) and not _is_secret_key(key):
                    patch[key] = decode_value(value)
                else:
                    ctx.dropped.append(f"{self.owner}:{key}")
            from simulation_engine.llm.llm_config_panel_sim_engine import upgrade_role_editor_widgets
            patch.update(upgrade_role_editor_widgets(namespaces[role], patch))
        return patch


ADAPTERS: tuple[OwnerAdapter, ...] = (
    LayerViewAdapter(), ElementDesignAdapter(), ParametersAdapter(), SpawnColourAdapter(),
    LifecycleAdapter(), ExposureAdapter(), ExecutionAdapter(), LLMModelsAdapter(),
)
ADAPTERS_BY_OWNER = {adapter.owner: adapter for adapter in ADAPTERS}


# ---------------------------------------------------------------------------
# Editing context
# ---------------------------------------------------------------------------

VIEW_KEY = "simulation_dashboard_view"
STAGE_KEY = "preview_workflow_stage"
ABM_MEMORY_KEY = "preview_workflow_abm_stage"
WINDOW_OPEN_KEY = "preview_element_window_open"
HIERARCHY_EXPANDED_KEY = "preview_element_hierarchy_expanded"
STATIC_CHART_PREFERENCE_KEY = "simulation_preview_static_chart"
SELECTED_LAYER_KEY = "element_settings_selected_layer_idx"
SELECTED_ELEMENT_KEY = "element_settings_selected_element_id"
SPAWN_SELECTED_LAYER_KEY = "abm_spawn_selected_layer_id"
CONTEXT_SCALAR_KEYS = (
    SPAWN_SELECTED_LAYER_KEY,
    "preview_llm_role", "preview_llm_group", "preview_llm_last_role_agent",
    "preview_llm_last_role_generator", "preview_execution_selection", "exposure_selected_owner_type",
    "sim_loop_canvas_zoom", "sim_loop_canvas_fullscreen", *ABM_CONTEXT_KEYS,
)


def capture_editing_context(state: Mapping[str, Any], origin: Any) -> dict[str, Any]:
    identity = live_identity(state)
    run_id = _get(state, "active_run_id")
    context: dict[str, Any] = {
        "origin": {
            "page": str(getattr(origin, "page", "") or ""),
            "design_section": getattr(origin, "design_section", None),
        },
        "route": _capture_keys(state, (VIEW_KEY, STAGE_KEY, ABM_MEMORY_KEY)),
        "view": _capture_keys(state, (STATIC_CHART_PREFERENCE_KEY, *CONTEXT_SCALAR_KEYS)),
    }
    element_id = _get(state, SELECTED_ELEMENT_KEY)
    layer_ref = identity.layer_ref(_get(state, SELECTED_LAYER_KEY))
    if isinstance(element_id, str) and element_id and element_id in identity.element_ids:
        selection: dict[str, Any] = {"element_id": element_id, "layer_ref": layer_ref}
        view_key, choice_key = element_view_keys(element_id)
        selection.update(_capture_keys(state, (view_key, choice_key)))
        active = _get(state, identity_active_key(run_id, element_id))
        if isinstance(active, bool):
            selection["identity_active"] = active
        registry = _get(state, CARD_REGISTRY_KEY)
        entry = registry.get(element_id) if isinstance(registry, Mapping) else None
        if isinstance(entry, Mapping):
            # The open Design section lives in the card entry; a clean entry is
            # context (not a draft) so the window reopens on the same section.
            try:
                selection["card_state"] = encode_value(_clean_card_entry(entry))
            except _Unsupported:
                pass
        context["selection"] = selection
        context["design_window_open"] = bool(_get(state, WINDOW_OPEN_KEY, False))
    return context


def restore_editing_context(context: Mapping[str, Any], ctx: RestoreContext) -> dict[str, Any]:
    if not isinstance(context, Mapping):
        raise DraftEnvelopeError("editing_context must be an object.")
    patch: dict[str, Any] = {}
    for group, allowed in (("route", (VIEW_KEY, STAGE_KEY, ABM_MEMORY_KEY)),
                           ("view", (STATIC_CHART_PREFERENCE_KEY, *CONTEXT_SCALAR_KEYS))):
        values = context.get(group) or {}
        if not isinstance(values, Mapping):
            raise DraftEnvelopeError(f"editing_context.{group} must be an object.")
        for key, value in values.items():
            if key in allowed:
                patch[key] = decode_value(value)
    if SPAWN_SELECTED_LAYER_KEY in patch:
        # The Spawn & Colour layer picker must name a restored layer; otherwise
        # the native default applies. Context fallbacks are not lost edits, so
        # they are never reported in ``dropped_owners``.
        value = patch[SPAWN_SELECTED_LAYER_KEY]
        if not (isinstance(value, int) and not isinstance(value, bool)
                and value in ctx.identity.layer_ids):
            patch.pop(SPAWN_SELECTED_LAYER_KEY)
    selection = context.get("selection")
    if isinstance(selection, Mapping):
        element_id = selection.get("element_id")
        layer_index = ctx.identity.resolve_layer_ref(selection.get("layer_ref"))
        if isinstance(element_id, str) and element_id in ctx.identity.element_ids and layer_index is not None:
            patch[SELECTED_LAYER_KEY] = layer_index
            patch[SELECTED_ELEMENT_KEY] = element_id
            for key in element_view_keys(element_id):
                if key in selection:
                    patch[key] = decode_value(selection[key])
            patch[WINDOW_OPEN_KEY] = bool(context.get("design_window_open", False))
        # else: the existing safe selection fallback applies (not a lost edit).
    return patch


def run_scoped_context_patch(context: Mapping[str, Any], ctx: RestoreContext, run_id: Any) -> dict[str, Any]:
    selection = context.get("selection") if isinstance(context, Mapping) else None
    if not isinstance(selection, Mapping):
        return {}
    element_id = selection.get("element_id")
    if not (isinstance(element_id, str) and element_id in ctx.identity.element_ids):
        return {}
    patch = {}
    if isinstance(selection.get("identity_active"), bool):
        patch[identity_active_key(run_id, element_id)] = selection["identity_active"]
    return patch


def selected_card_state(context: Mapping[str, Any], ctx: RestoreContext) -> tuple[str, dict[str, Any]] | None:
    selection = context.get("selection") if isinstance(context, Mapping) else None
    if not isinstance(selection, Mapping):
        return None
    element_id = selection.get("element_id")
    entry = selection.get("card_state")
    if isinstance(element_id, str) and element_id in ctx.identity.element_ids and isinstance(entry, Mapping):
        return element_id, decode_value(entry)
    return None


# ---------------------------------------------------------------------------
# Replaced-workspace cleanup
# ---------------------------------------------------------------------------

PENDING_ACTION_KEYS = (
    "preview_abm_pending", "preview_execution_pending", "_simulation_configuration_action", "_native_execution_pending",
    "_simulation_configuration_refresh_requested", "_dashboard_route_intent",
    "_dashboard_route_toast",
)
DISPOSABLE_UI_PREFIXES = (
    "preview_abm_", "preview_workflow_", "preview_llm_", "preview_policy_",
    "preview_execution_", "preview_element_", "preview_static_chart_",
    "_authoring_checkpoint_",
)
RETAINED_WIDGETS_KEY = "_dashboard_retained_widget_keys"
RETAINED_ENVELOPE_KEY = "authoring_checkpoint_retained_envelope"


def authoring_clear_keys(state: Mapping[str, Any]) -> list[str]:
    keys: list[str] = list(PENDING_ACTION_KEYS)
    for adapter in ADAPTERS:
        keys += adapter.clear_keys(state)
    keys += [str(key) for key in _get(state, RETAINED_WIDGETS_KEY, ()) or ()]
    for key in list(state):
        text = str(key)
        if text.startswith(DISPOSABLE_UI_PREFIXES) or text.startswith("lifecycle_rule_editor__") \
                or text.startswith("exposure_fields__"):
            keys.append(text)
    keys += [VIEW_KEY, SELECTED_LAYER_KEY, SELECTED_ELEMENT_KEY, HIERARCHY_EXPANDED_KEY,
             RETAINED_ENVELOPE_KEY]
    return list(dict.fromkeys(keys))
