"""Deterministic token-bounded broad consolidation for Reflection v3.

The consolidator operates independently per simulated Agent type.  Every
semantic pass reviews broad sets of labels, every pass covers its input exactly
once, and batching is transport only.  Python owns token planning, coverage,
lineage, stable identities, checkpointing, and the final dictionary freeze.
"""
from __future__ import annotations

from reflection_engine.Reflection_engine_main.llm.provider_recovery import (
    ProviderPaused, call_provider, gather_settled,
)

import asyncio
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from typing import Any, Callable

from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import (
    AsyncInvocationError,
    AsyncRequestLimiter,
    async_retry_delays,
)
from reflection_engine.Reflection_engine_main.llm_agents.json_response_parser import (
    extract_first_json_object,
)
from reflection_engine.Reflection_engine_main.llm_client import ReflectionLLMClient
from reflection_engine.Reflection_engine_main.processing.semantic_similarity_merge import (
    DEFAULT_SEMANTIC_POLICY,
    SemanticMergeError,
    SemanticMergeItem,
    SemanticMergeResult,
    merge_semantically,
    merge_semantically_async,
    semantic_policy_compatibility_payload, selected_policy,
)

from shared_json_io import platform_io


WIRE_SCHEMA_VERSION = 4
PROCESSING_DESIGN_VERSION = "hierarchical_operation_pyramid.v5"
PROMPT_VERSION = "hierarchical_semantic_prompts.v5"
TOKENIZER_ALGORITHM_VERSION = "reflection_char4_tokens.v1"
CONSOLIDATION_INPUT_TOKEN_LIMIT = 10_000
NORMALIZATION_ALGORITHM_VERSION = "strict_nfkc_casefold.v1"
INVENTORY_IDENTITY_VERSION = "low_level_inventory.v2"
NODE_IDENTITY_VERSION = "hierarchy_operation_node.v4"
LINEAGE_CONTRACT_VERSION = "operation_lineage.v1"
CATEGORY_IDENTITY_VERSION = "high_level_category.v3"
MAPPING_IDENTITY_VERSION = "inventory_mapping.v3"

ITEM_FIELDS = [
    "item_ref",
    "label",
    "definition",
    "support_count",
    "representative_labels",
]
GROUP_FIELDS = ["label", "definition", "source_item_refs"]
VALID_DIRECTIONS = {"positive", "negative", "mixed"}

_SHARED_SYSTEM_MESSAGE = (
    "You are a taxonomy editor. Consolidate detailed semantic labels into the "
    "smallest defensible set of broad, consistent analytical categories while "
    "preserving meaningful conceptual differences. Prefer standard, reusable "
    "category names over source-specific wording. Use only the supplied item_ref "
    "values, assign every item_ref to exactly one group, and return exactly one "
    "JSON object matching the declared output contract."
)


def _exact_key(item):
    # Normalized free labels never contain a colon. Keep fixed identities in
    # their own namespace even if both branches have the same display label.
    if item.get("category_key"):
        return "codebook::" + item["category_key"]
    return strict_comparison_key(item["label"])


class HierarchicalConsolidationError(ValueError):
    """A deterministic hierarchy invariant failed."""


class RootUnreachable(HierarchicalConsolidationError):
    """Compatibility name for an Agent-type consolidation failure."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "consolidation_failed",
        bundle_id: str = "",
        actual_provider_calls: int = 0,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.bundle_id = str(bundle_id or "")
        self.actual_provider_calls = max(0, int(actual_provider_calls or 0))


@dataclass(frozen=True)
class ValidationIssue:
    """One decoder-owned issue safe to include in a repair request."""

    code: str
    location: str
    detail: str

    def prompt_text(self) -> str:
        return f"{self.location} {self.detail}".strip()

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


class ConsolidationResponseInvalid(HierarchicalConsolidationError):
    """Strict response validation failed with structured repair issues."""

    def __init__(self, *issues: ValidationIssue) -> None:
        clean = tuple(issue for issue in issues if isinstance(issue, ValidationIssue))
        if not clean:
            clean = (
                ValidationIssue(
                    "response_shape",
                    "response",
                    "must be one JSON object matching the output contract.",
                ),
            )
        self.issues = clean
        super().__init__("; ".join(issue.prompt_text() for issue in clean))


@dataclass(frozen=True)
class HierarchicalPolicy:
    """Versioned runtime policy for one hierarchy run."""

    input_token_limit: int = CONSOLIDATION_INPUT_TOKEN_LIMIT
    max_bundle_attempts: int = 3
    representative_labels: int = 3
    example_signal_ids: int = 3
    concurrency: int = 1
    normalization_version: str = NORMALIZATION_ALGORITHM_VERSION
    prompt_version: str = PROMPT_VERSION
    tokenizer_version: str = TOKENIZER_ALGORITHM_VERSION
    wire_schema_version: int = WIRE_SCHEMA_VERSION
    model_policy_version: str = "configured_model.v1"
    identity_version: str = CATEGORY_IDENTITY_VERSION

    def __post_init__(self) -> None:
        if self.input_token_limit != CONSOLIDATION_INPUT_TOKEN_LIMIT:
            raise ValueError(
                "input_token_limit is locked at 10000 tokens for consolidation"
            )
        for field_name in (
            "max_bundle_attempts",
            "representative_labels",
            "example_signal_ids",
            "concurrency",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")
        if self.max_bundle_attempts > 3:
            raise ValueError("max_bundle_attempts must not exceed 3")
        if self.tokenizer_version != TOKENIZER_ALGORITHM_VERSION:
            raise ValueError(
                f"tokenizer_version must be {TOKENIZER_ALGORITHM_VERSION!r}"
            )

    def runtime_snapshot(self) -> dict[str, Any]:
        return asdict(self)

    def compatibility_snapshot(self) -> dict[str, Any]:
        value = self.runtime_snapshot()
        value.pop("concurrency", None)
        return value

    def compatibility_sha256(self) -> str:
        return canonical_sha256(
            {
                "runtime_policy": self.compatibility_snapshot(),
                "implementation": _implementation_compatibility_payload(),
            }
        )


def canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise HierarchicalConsolidationError("value must be finite JSON") from exc


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def strict_comparison_key(value: Any) -> str:
    """Return the locked separator-cleaned exact-comparison representation."""

    if not isinstance(value, str):
        raise HierarchicalConsolidationError("label must be a non-empty string")
    cleaned = unicodedata.normalize("NFKC", value).strip()
    cleaned = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", cleaned)
    cleaned = cleaned.casefold()
    cleaned = re.sub(r"[_\W]+", " ", cleaned, flags=re.UNICODE)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        raise HierarchicalConsolidationError("label must be a non-empty string")
    return cleaned


def normalized_display(value: Any) -> str:
    if not isinstance(value, str):
        raise HierarchicalConsolidationError("display text must be a string")
    display = " ".join(unicodedata.normalize("NFKC", value).strip().split())
    if not display:
        raise HierarchicalConsolidationError("display text must be non-empty")
    return display


def _normalized_text(value: Any, *, field: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise HierarchicalConsolidationError(f"{field} must be text")
    text = " ".join(unicodedata.normalize("NFKC", value).strip().split())
    if not text and not allow_empty:
        raise HierarchicalConsolidationError(f"{field} must be non-empty")
    return text


def stable_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", strict_comparison_key(value)).strip("_")
    return slug or "category"


def displayed_id(prefix: str, digest: str, *, length: int = 24) -> str:
    return f"{prefix}-{digest[:length].upper()}"


class DigestRegistry:
    """Detect collisions whenever a truncated digest is displayed."""

    def __init__(self) -> None:
        self._digests: dict[str, str] = {}

    def register(self, display: str, digest: str) -> None:
        previous = self._digests.setdefault(display, digest)
        if previous != digest:
            raise HierarchicalConsolidationError(
                f"full-digest collision for displayed identity {display!r}"
            )


class HierarchyCheckpointStore:
    """Hash-bound in-memory checkpoints with optional atomic persistence."""

    def __init__(
        self,
        *,
        base_dir: str | Path | None,
        run_id: str,
        agent_type_id: str,
        policy_sha256: str,
        on_commit: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.run_id = str(run_id)
        self.agent_type_id = str(agent_type_id)
        self.policy_sha256 = str(policy_sha256)
        self.on_commit = on_commit
        self._memory: dict[str, dict[str, Any]] = {}
        self.base_dir: Path | None = None
        if base_dir is not None:
            self.base_dir = (
                Path(base_dir)
                / _safe_path_component(self.run_id)
                / _safe_path_component(self.agent_type_id)
                / _safe_path_component(self.policy_sha256)
            )
            self.base_dir.mkdir(parents=True, exist_ok=True)

    def load(self, key: str, input_sha256: str) -> dict[str, Any] | None:
        record = self.load_any(key, input_sha256)
        if record is None or record.get("status") not in {"validated", "complete"}:
            return None
        return record

    def load_any(self, key: str, input_sha256: str) -> dict[str, Any] | None:
        record = self._memory.get(key)
        path = self._path(key)
        if record is None and path is not None and path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                loaded = None
            if isinstance(loaded, dict):
                record = loaded
                self._memory[key] = deepcopy(record)
        if not isinstance(record, dict):
            return None
        if record.get("input_sha256") != input_sha256:
            return None
        if record.get("policy_sha256") != self.policy_sha256:
            return None
        return deepcopy(record)

    def save(self, key: str, record: Mapping[str, Any]) -> None:
        value = deepcopy(dict(record))
        value["policy_sha256"] = self.policy_sha256
        canonical_json_bytes(value)
        path = self._path(key)
        if value.get("kind") == "raw_response" and path is not None and path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise HierarchicalConsolidationError(
                    f"immutable attempt artifact is unreadable: {path.name}"
                ) from exc
            if existing != value:
                raise HierarchicalConsolidationError(
                    f"immutable attempt artifact changed: {path.name}"
                )
            self._memory[key] = value
            return
        self._memory[key] = value
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                json.dump(
                    value,
                    handle,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                handle.flush()
                os.fsync(handle.fileno())
                temporary = Path(handle.name)
            temporary.replace(path)
            platform_io.sync_directory(path.parent)
        if self.on_commit is not None:
            self.on_commit(deepcopy(value))

    def records(self) -> list[dict[str, Any]]:
        records = [deepcopy(value) for value in self._memory.values()]
        if self.base_dir is not None:
            for path in sorted(self.base_dir.glob("*.json")):
                try:
                    loaded = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if (
                    isinstance(loaded, dict)
                    and loaded.get("policy_sha256") == self.policy_sha256
                ):
                    records.append(loaded)
        unique = {canonical_sha256(record): record for record in records}
        return sorted(
            (deepcopy(record) for record in unique.values()),
            key=lambda record: (
                str(record.get("kind", "")),
                str(record.get("stage", "")),
                int(
                    record.get(
                        "hierarchy_level",
                        record.get("manifest", {}).get("level", 0),
                    )
                    or 0
                ),
                str(record.get("manifest", {}).get("bundle_id", "")),
            ),
        )

    def _path(self, key: str) -> Path | None:
        if self.base_dir is None:
            return None
        return self.base_dir / f"{_safe_path_component(key)}.json"


def _safe_path_component(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return safe[:180] or "checkpoint"


def _table(fields: Sequence[str], rows: Sequence[Sequence[Any]]) -> dict[str, Any]:
    return {"fields": list(fields), "rows": [list(row) for row in rows]}


def _require_exact_keys(payload: Mapping[str, Any], expected: set[str], *, name: str) -> None:
    actual = set(payload)
    if actual != expected:
        raise ConsolidationResponseInvalid(
            ValidationIssue(
                "fields_mismatch",
                name,
                f"must contain exactly the keys {sorted(expected)!r}.",
            )
        )


def _validated_table(
    payload: Any,
    *,
    name: str,
    fields: Sequence[str],
    arity: int,
) -> list[list[Any]]:
    if not isinstance(payload, Mapping):
        raise ConsolidationResponseInvalid(
            ValidationIssue(
                "table_shape",
                name,
                "must be an object with fields and rows.",
            )
        )
    _require_exact_keys(payload, {"fields", "rows"}, name=name)
    if payload.get("fields") != list(fields):
        raise ConsolidationResponseInvalid(
            ValidationIssue(
                "fields_mismatch",
                f"{name}.fields",
                f"must be exactly {list(fields)!r}.",
            )
        )
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ConsolidationResponseInvalid(
            ValidationIssue(
                "rows_shape",
                f"{name}.rows",
                "must be a JSON array.",
            )
        )
    clean: list[list[Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != arity:
            detail = f"must be a JSON array with exactly {arity} entries"
            if name == "groups" and list(fields) == GROUP_FIELDS:
                detail += ": [label, definition, source_item_refs]. Do not return row objects."
            else:
                detail += "."
            raise ConsolidationResponseInvalid(
                ValidationIssue(
                    "row_shape",
                    f"{name}.rows[{index}]",
                    detail,
                )
            )
        clean.append(row)
    return clean


def _integer_ref(value: Any, *, upper: int, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConsolidationResponseInvalid(
            ValidationIssue(
                "ref_shape", field, "must contain only integer references."
            )
        )
    if value < 0 or value >= upper:
        raise ConsolidationResponseInvalid(
            ValidationIssue(
                "unknown_ref", field, "contains an unknown local item reference."
            )
        )
    return value


def _integer_ref_list(value: Any, *, upper: int, field: str) -> list[int]:
    if not isinstance(value, list) or not value:
        raise ConsolidationResponseInvalid(
            ValidationIssue(
                "ref_shape", field, "must be a non-empty JSON array of references."
            )
        )
    refs = [_integer_ref(item, upper=upper, field=field) for item in value]
    if len(refs) != len(set(refs)):
        raise ConsolidationResponseInvalid(
            ValidationIssue(
                "duplicate_ref", field, "must not repeat a reference."
            )
        )
    return refs


def _validate_exact_coverage(
    covered: Sequence[int], expected_count: int, *, name: str
) -> None:
    if sorted(covered) != list(range(expected_count)):
        raise ConsolidationResponseInvalid(
            ValidationIssue(
                "coverage_mismatch",
                name,
                "must cover every supplied reference exactly once.",
            )
        )


def _response_object(raw: Any) -> dict[str, Any]:
    try:
        payload = extract_first_json_object(raw)
    except ProviderPaused:
        raise
    except Exception as exc:
        raise ConsolidationResponseInvalid(
            ValidationIssue(
                "response_shape",
                "response",
                "must be one JSON object matching the output contract.",
            )
        ) from exc
    if not isinstance(payload, dict):
        raise ConsolidationResponseInvalid(
            ValidationIssue(
                "response_shape",
                "response",
                "must be one JSON object matching the output contract.",
            )
        )
    return payload


def _rendered_token_count(text: str) -> int:
    """Estimate rendered input at four Unicode characters per token."""

    if not isinstance(text, str):
        raise HierarchicalConsolidationError("rendered token input must be text")
    return max(1, (len(text) + 3) // 4)


def _wire_token_count(value: Mapping[str, Any]) -> int:
    """Count a canonical JSON wire object with the same explicit tokenizer."""

    rendered = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return _rendered_token_count(rendered)


def _token_bounded_chunks(
    items: Sequence[Any],
    *,
    max_tokens: int,
    wire_factory: Callable[[list[Any]], Mapping[str, Any]],
    token_counter: Callable[[Mapping[str, Any]], int] | None = None,
) -> list[list[Any]]:
    """Greedily pack the maximal next canonical prefix below ``max_tokens``."""

    count_tokens = token_counter or _wire_token_count
    chunks: list[list[Any]] = []
    current: list[Any] = []
    for item in items:
        candidate = [*current, item]
        if count_tokens(wire_factory(candidate)) < max_tokens:
            current = candidate
            continue
        if not current:
            identity = ""
            if isinstance(item, Mapping):
                identity = str(item.get("node_id") or item.get("inventory_id") or "")
            raise RootUnreachable(
                f"one consolidation item {identity or '<unknown>'} reaches or exceeds "
                f"the {max_tokens}-token input boundary",
                reason_code="oversized_single_item",
            )
        chunks.append(current)
        current = [item]
        if count_tokens(wire_factory(current)) >= max_tokens:
            identity = ""
            if isinstance(item, Mapping):
                identity = str(item.get("node_id") or item.get("inventory_id") or "")
            raise RootUnreachable(
                f"one consolidation item {identity or '<unknown>'} reaches or exceeds "
                f"the {max_tokens}-token input boundary",
                reason_code="oversized_single_item",
            )
    if current:
        chunks.append(current)
    return chunks


def _stable_unique_strings(values: Sequence[Any]) -> list[str]:
    return sorted(
        {str(value) for value in values if str(value)},
        key=lambda value: (value.casefold(), value),
    )


def _select_display_label(labels: Sequence[str]) -> str:
    counts = Counter(labels)
    return min(counts, key=lambda label: (-counts[label], label.casefold(), label))


def _inventory_sort_key(item: Mapping[str, Any]) -> tuple[str, str]:
    return (
        str(item.get("strict_comparison_key", "")),
        str(item.get("inventory_id", "")),
    )


def _capsule_sort_key(item: Mapping[str, Any]) -> tuple[str, str, str]:
    definition = str(item.get("definition") or "")
    definition_key = strict_comparison_key(definition) if definition else ""
    return (
        str(item.get("strict_comparison_key", "")),
        definition_key,
        str(item.get("node_id", "")),
    )


def _category_sort_key(item: Mapping[str, Any]) -> tuple[str, str]:
    return (str(item.get("category_key", "")), str(item.get("category_id", "")))


@dataclass(frozen=True)
class _Bundle:
    key: str
    stage: str
    level: int
    bundle_index: int
    wire: dict[str, Any]
    manifest: dict[str, Any]


def _item_identity(item: Mapping[str, Any]) -> str:
    identity = str(item.get("node_id") or item.get("inventory_id") or "")
    if not identity:
        raise HierarchicalConsolidationError("frontier item has no stable identity")
    return identity


def _item_inventory_ids(item: Mapping[str, Any]) -> list[str]:
    if item.get("inventory_id"):
        return [str(item["inventory_id"])]
    values = item.get("inventory_ids")
    if not isinstance(values, list) or not values:
        raise HierarchicalConsolidationError(
            "category capsule has no supporting inventory identities"
        )
    return sorted(set(str(value) for value in values))


def _reason_code(message: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", str(message).casefold()).strip("_")
    return value[:80] or "validation_failure"


def _json_safe_raw(raw: Any) -> Any:
    if isinstance(raw, (dict, list, str, int, float, bool)) or raw is None:
        try:
            canonical_json_bytes(raw)
            return deepcopy(raw)
        except HierarchicalConsolidationError:
            pass
    return str(raw)


def _is_provider_context_length_error(error: BaseException) -> bool:
    """Identify provider-declared context rejection for deterministic replanning."""

    cause = error.cause if isinstance(error, AsyncInvocationError) else error
    if getattr(cause, "context_length_exceeded", False):
        return True
    text = " ".join(str(error or "").casefold().split())
    return any(
        marker in text
        for marker in (
            "context length",
            "context_length",
            "maximum context",
            "max context",
            "too many tokens",
            "prompt is too long",
            "request too large",
        )
    )


class HierarchicalMapReduceConsolidator:
    """Run one complete, isolated Agent-type broad consolidation pyramid."""

    def __init__(
        self,
        *,
        llm_options: Mapping[str, Any] | None = None,
        policy: HierarchicalPolicy | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        self.llm_options = dict(llm_options or {})
        if callable(self.llm_options.get("highlevel_consolidator")):
            raise ValueError(
                "highlevel_consolidator was removed from v3 consolidation; "
                "use hierarchical_llm with the broad groups contract"
            )
        from ..labelling_codebook import codebook_from_options
        self.book = codebook_from_options(self.llm_options)
        self.policy = policy or policy_from_options(self.llm_options)
        self.checkpoint_dir = (
            checkpoint_dir
            if checkpoint_dir is not None
            else self.llm_options.get("hierarchical_checkpoint_dir")
        )
        configured = self.llm_options.get("hierarchical_llm")
        self.llm_callable = configured if callable(configured) else None
        self._client: Any = None
        self._digest_registry = DigestRegistry()
        self._raw_responses: list[dict[str, Any]] = []
        self._attempt_events: list[dict[str, Any]] = []
        self._terminal_failures: list[dict[str, Any]] = []
        self._inventory_by_id: dict[str, dict[str, Any]] = {}
        self._membership: list[dict[str, Any]] = []
        self._store: HierarchyCheckpointStore | None = None
        self._run_context: dict[str, str] = {}
        self._known_observation_ids: set[str] = set()
        self._source_span_owners: dict[str, str] = {}

    def consolidate(
        self,
        *,
        run_id: str,
        agent_type: str,
        agent_type_id: str,
        normalized_agent_type: str,
        signals: Sequence[Mapping[str, Any]],
        known_observation_ids: Sequence[str] | None = None,
        source_span_owners: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        self._start_run(run_id, agent_type, agent_type_id, normalized_agent_type)
        self._known_observation_ids = {str(item) for item in known_observation_ids or []}
        self._source_span_owners = {
            str(key): str(value) for key, value in (source_span_owners or {}).items()
        }
        valid_signals, inventory, membership = self._build_inventory(signals)
        self._inventory_by_id = {row["inventory_id"]: row for row in inventory}
        self._membership = membership
        self._checkpoint_d0(valid_signals, inventory, membership)
        try:
            return self._run_sync(valid_signals, inventory)
        except HierarchicalConsolidationError as exc:
            return self._pack_terminal_result(
                valid_signals,
                inventory,
                reason=str(exc),
                reason_code=getattr(exc, "reason_code", _reason_code(str(exc))),
                bundle_id=getattr(exc, "bundle_id", ""),
                actual_provider_calls=getattr(exc, "actual_provider_calls", 0),
            )

    async def consolidate_async(
        self,
        *,
        run_id: str,
        agent_type: str,
        agent_type_id: str,
        normalized_agent_type: str,
        signals: Sequence[Mapping[str, Any]],
        known_observation_ids: Sequence[str] | None = None,
        source_span_owners: Mapping[str, str] | None = None,
        limiter: AsyncRequestLimiter,
        async_session: Any = None,
        embedding_session: Any = None,
    ) -> dict[str, Any]:
        self._start_run(run_id, agent_type, agent_type_id, normalized_agent_type)
        self._known_observation_ids = {str(item) for item in known_observation_ids or []}
        self._source_span_owners = {
            str(key): str(value) for key, value in (source_span_owners or {}).items()
        }
        valid_signals, inventory, membership = self._build_inventory(signals)
        self._inventory_by_id = {row["inventory_id"]: row for row in inventory}
        self._membership = membership
        self._checkpoint_d0(valid_signals, inventory, membership)
        try:
            return await self._run_async(
                valid_signals,
                inventory,
                limiter=limiter,
                async_session=async_session,
                embedding_session=embedding_session,
            )
        except HierarchicalConsolidationError as exc:
            return self._pack_terminal_result(
                valid_signals,
                inventory,
                reason=str(exc),
                reason_code=getattr(exc, "reason_code", _reason_code(str(exc))),
                bundle_id=getattr(exc, "bundle_id", ""),
                actual_provider_calls=getattr(exc, "actual_provider_calls", 0),
            )

    def _start_run(
        self,
        run_id: str,
        agent_type: str,
        agent_type_id: str,
        normalized_agent_type: str,
    ) -> None:
        self._run_context = {
            "run_id": normalized_display(run_id),
            "agent_type": normalized_display(agent_type),
            "agent_type_id": normalized_display(agent_type_id),
            "normalized_agent_type": strict_comparison_key(normalized_agent_type),
        }
        self._digest_registry = DigestRegistry()
        self._raw_responses = []
        self._attempt_events = []
        self._terminal_failures = []
        self._store = HierarchyCheckpointStore(
            base_dir=self.checkpoint_dir,
            run_id=self._run_context["run_id"],
            agent_type_id=self._run_context["agent_type_id"],
            policy_sha256=self.policy.compatibility_sha256(),
            on_commit=(
                self.llm_options.get("hierarchical_checkpoint_callback")
                if callable(self.llm_options.get("hierarchical_checkpoint_callback"))
                else None
            ),
        )

    def _build_inventory(
        self,
        signals: Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        detached: list[dict[str, Any]] = []
        ids = [
            str(row.get("signal_id") or "")
            for row in signals
            if isinstance(row, Mapping)
        ]
        duplicate_ids = {
            signal_id
            for signal_id, count in Counter(ids).items()
            if signal_id and count > 1
        }
        for input_index, raw in enumerate(signals):
            try:
                signal = self._validate_atomic_signal(raw, duplicate_ids=duplicate_ids)
            except ProviderPaused:
                raise
            except Exception as exc:
                signal_id = (
                    str(raw.get("signal_id") or "") if isinstance(raw, Mapping) else ""
                )
                self._terminal_failures.append(
                    {
                        "signal_id": signal_id,
                        "inventory_id": "",
                        "stage": "atomic_gate",
                        "reason_code": _reason_code(str(exc)),
                        "reason": str(exc),
                        "input_index": input_index,
                    }
                )
                continue
            detached.append(signal)
        detached.sort(
            key=lambda row: (
                str(row["observation_id"]),
                int(row.get("emergence_rank", 0)),
                str(row["signal_id"]),
            )
        )

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for signal in detached:
            key = _exact_key(signal) if self.book else strict_comparison_key(signal["label"])
            grouped[key].append(signal)

        inventories: list[dict[str, Any]] = []
        memberships: list[dict[str, Any]] = []
        for comparison_key in sorted(grouped):
            members = sorted(grouped[comparison_key], key=lambda row: str(row["signal_id"]))
            identity_payload = {
                "algorithm": INVENTORY_IDENTITY_VERSION,
                "normalization_algorithm": self.policy.normalization_version,
                "agent_type_id": self._run_context["agent_type_id"],
                "strict_comparison_key": comparison_key,
            }
            fixed_key = members[0].get("category_key") if self.book else None
            if fixed_key:
                identity_payload["codebook_sha256"] = self.book.sha256
            digest = canonical_sha256(identity_payload)
            inventory_id = displayed_id("LLI", digest)
            self._digest_registry.register(inventory_id, digest)
            signal_ids = sorted(str(row["signal_id"]) for row in members)
            direction_counts = Counter(str(row["direction"]) for row in members)
            inventory = {
                "inventory_id": inventory_id,
                "inventory_sha256": digest,
                "agent_type_id": self._run_context["agent_type_id"],
                "label": _select_display_label([str(row["label"]) for row in members]),
                "strict_comparison_key": comparison_key,
                "support_count": len(members),
                "observation_count": len(
                    {str(row["observation_id"]) for row in members}
                ),
                "agent_count": len({str(row["agent_id"]) for row in members}),
                "directions": sorted(direction_counts),
                "direction_counts": {
                    key: direction_counts[key] for key in sorted(direction_counts)
                },
                "example_signal_ids": signal_ids[: self.policy.example_signal_ids],
                "signal_ids": signal_ids,
                "support_digest": canonical_sha256(signal_ids),
            }
            if fixed_key:
                fixed = self.book.categories[fixed_key]
                inventory.update(category_key=fixed_key, label=fixed["label"], definition=fixed["definition"],
                                 fixed=True, system_only=fixed["origin"] == "surroundings")
            inventories.append(inventory)
            memberships.extend(
                {
                    "signal_id": signal_id,
                    "inventory_id": inventory_id,
                    "validation_status": "valid",
                }
                for signal_id in signal_ids
            )
        inventories.sort(key=_inventory_sort_key)
        memberships.sort(key=lambda row: (row["signal_id"], row["inventory_id"]))
        if len(detached) != sum(row["support_count"] for row in inventories):
            raise HierarchicalConsolidationError(
                "inventory support count does not reproduce valid signals"
            )
        if len(detached) != len(memberships):
            raise HierarchicalConsolidationError(
                "inventory membership count does not reproduce valid signals"
            )
        if len({row["signal_id"] for row in memberships}) != len(memberships):
            raise HierarchicalConsolidationError(
                "a valid signal has more than one inventory membership"
            )
        return detached, inventories, memberships

    def _validate_atomic_signal(
        self,
        raw: Mapping[str, Any],
        *,
        duplicate_ids: set[str],
    ) -> dict[str, Any]:
        if not isinstance(raw, Mapping):
            raise HierarchicalConsolidationError("atomic signal must be an object")
        canonical_json_bytes(raw)
        signal_id = normalized_display(raw.get("signal_id"))
        if signal_id in duplicate_ids:
            raise HierarchicalConsolidationError("duplicate_signal_id")
        observation_id = normalized_display(
            raw.get("observation_id") or raw.get("answer_unit_id")
        )
        if self._known_observation_ids and observation_id not in self._known_observation_ids:
            raise HierarchicalConsolidationError("unknown_observation")
        raw_agent_id = raw.get("agent_id")
        agent_id = normalized_display("" if raw_agent_id is None else str(raw_agent_id))
        agent_type_id = normalized_display(
            raw.get("agent_type_id") or self._run_context["agent_type_id"]
        )
        if agent_type_id != self._run_context["agent_type_id"]:
            raise HierarchicalConsolidationError("agent_type_scope_mismatch")
        label = normalized_display(
            raw.get("label") or raw.get("low_level_label") or raw.get("local_label")
        )
        direction = str(
            raw.get("direction") or raw.get("semantic_label") or ""
        ).strip().casefold()
        if direction not in VALID_DIRECTIONS:
            raise HierarchicalConsolidationError("invalid_direction")
        signal_type = normalized_display(
            raw.get("signal_type")
            or raw.get("normalized_family")
            or raw.get("family")
        )
        spans = raw.get("source_span_ids")
        if not isinstance(spans, list) or not spans:
            raise HierarchicalConsolidationError("invalid_source_span")
        source_span_ids = [normalized_display(item) for item in spans]
        if len(source_span_ids) != len(set(source_span_ids)):
            raise HierarchicalConsolidationError("duplicate source-span identity")
        if self._source_span_owners and any(
            self._source_span_owners.get(span_id) != observation_id
            for span_id in source_span_ids
        ):
            raise HierarchicalConsolidationError("invalid_source_span")
        result = deepcopy(dict(raw))
        result.update(
            {
                "signal_id": signal_id,
                "observation_id": observation_id,
                "agent_id": agent_id,
                "agent_type_id": agent_type_id,
                "label": label,
                "direction": direction,
                "signal_type": signal_type,
                "source_span_ids": sorted(source_span_ids),
            }
        )
        return result

    def _checkpoint_d0(
        self,
        signals: list[dict[str, Any]],
        inventory: list[dict[str, Any]],
        membership: list[dict[str, Any]],
    ) -> None:
        assert self._store is not None
        output = {"inventory": inventory, "membership": membership}
        self._store.save(
            "level-D0",
            {
                "kind": "level",
                "run_id": self._run_context["run_id"],
                "agent_type_id": self._run_context["agent_type_id"],
                "hierarchy_level": 0,
                "stage": "D0",
                "input_sha256": canonical_sha256(signals),
                "input_item_count": len(signals),
                "bundle_count": 0,
                "validated_bundle_count": 0,
                "terminal_bundle_failure_count": 0,
                "output_item_count": len(inventory),
                "output_sha256": canonical_sha256(output),
                "output": output,
                "runtime_policy": self.policy.compatibility_snapshot(),
                "status": "complete",
            },
        )

    def _run_sync(
        self,
        valid_signals: list[dict[str, Any]],
        inventory: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not inventory:
            raise RootUnreachable(
                "no valid inventory exists for consolidation",
                reason_code="no_valid_inventory",
            )
        level = 1
        frontier = self._run_pass_sync(inventory, level=level, pass_kind="initial")
        if (
            not self._final_fits(frontier)
            and len(frontier) >= len(inventory)
        ):
            raise RootUnreachable(
                "the complete frontier remains above the 10000-token boundary "
                "after a broad pass that made no merges",
                reason_code="non_convergent_frontier",
            )
        while not self._final_fits(frontier):
            previous_count = len(frontier)
            level += 1
            next_frontier = self._run_pass_sync(
                frontier,
                level=level,
                pass_kind="level",
            )
            if len(next_frontier) >= previous_count:
                raise RootUnreachable(
                    "the complete frontier remains above the 10000-token boundary "
                    "after a broad pass that made no merges",
                    reason_code="non_convergent_frontier",
                )
            frontier = next_frontier
        level += 1
        final_capsules = self._run_pass_sync(
            frontier,
            level=level,
            pass_kind="final",
            require_single_bundle=True,
        )
        return self._finish_success(valid_signals, inventory, frontier, final_capsules)

    async def _run_async(
        self,
        valid_signals: list[dict[str, Any]],
        inventory: list[dict[str, Any]],
        *,
        limiter: AsyncRequestLimiter,
        async_session: Any,
        embedding_session: Any,
    ) -> dict[str, Any]:
        if not inventory:
            raise RootUnreachable(
                "no valid inventory exists for consolidation",
                reason_code="no_valid_inventory",
            )
        level = 1
        frontier = await self._run_pass_async(
            inventory,
            level=level,
            pass_kind="initial",
            limiter=limiter,
            async_session=async_session,
            embedding_session=embedding_session,
        )
        if (
            not self._final_fits(frontier)
            and len(frontier) >= len(inventory)
        ):
            raise RootUnreachable(
                "the complete frontier remains above the 10000-token boundary "
                "after a broad pass that made no merges",
                reason_code="non_convergent_frontier",
            )
        while not self._final_fits(frontier):
            previous_count = len(frontier)
            level += 1
            next_frontier = await self._run_pass_async(
                frontier,
                level=level,
                pass_kind="level",
                limiter=limiter,
                async_session=async_session,
                embedding_session=embedding_session,
            )
            if len(next_frontier) >= previous_count:
                raise RootUnreachable(
                    "the complete frontier remains above the 10000-token boundary "
                    "after a broad pass that made no merges",
                    reason_code="non_convergent_frontier",
                )
            frontier = next_frontier
        level += 1
        final_capsules = await self._run_pass_async(
            frontier,
            level=level,
            pass_kind="final",
            require_single_bundle=True,
            limiter=limiter,
            async_session=async_session,
            embedding_session=embedding_session,
        )
        return self._finish_success(valid_signals, inventory, frontier, final_capsules)

    def _broad_wire(
        self,
        items: list[dict[str, Any]],
        *,
        pass_kind: str,
    ) -> dict[str, Any]:
        result = {
            "schema_version": self.policy.wire_schema_version,
            "agent_type": self._run_context["agent_type"],
            "pass_kind": pass_kind,
            "items": _table(
                ITEM_FIELDS + (["fixed", "system_only"] if self.book else []),
                [
                    [
                        index,
                        normalized_display(str(item["label"])),
                        _normalized_text(
                            str(item.get("definition") or ""),
                            field="items.definition",
                            allow_empty=True,
                        ),
                        int(item["support_count"]),
                        self._representative_labels(item),
                        *([bool(item.get("fixed")), bool(item.get("system_only"))] if self.book else []),
                    ]
                    for index, item in enumerate(items)
                ],
            ),
        }
        return result

    def _representative_labels(self, item: Mapping[str, Any]) -> list[str]:
        values = [str(item.get("label") or "")]
        values.extend(str(value) for value in item.get("aliases", []) or [])
        for inventory_id in _item_inventory_ids(item):
            inventory = self._inventory_by_id.get(inventory_id)
            if inventory is not None:
                values.append(str(inventory["label"]))
        return _stable_unique_strings(values)[: self.policy.representative_labels]

    def _pass_bundles(
        self,
        frontier: list[dict[str, Any]],
        *,
        level: int,
        pass_kind: str,
        require_single_bundle: bool = False,
    ) -> list[_Bundle]:
        # The semantic merge step returns the frontier in checkpointed semantic
        # order, so each bundle holds related items. Do not re-sort by label.
        ordered = list(frontier)
        if require_single_bundle:
            wire = self._broad_wire(ordered, pass_kind=pass_kind)
            tokens = _request_token_count(pass_kind, wire)
            if tokens >= self.policy.input_token_limit:
                raise RootUnreachable(
                    "the complete active frontier does not fit the final "
                    "consolidation request",
                    reason_code="final_frontier_oversized",
                )
            chunks = [ordered]
        else:
            chunks = _token_bounded_chunks(
                ordered,
                max_tokens=self.policy.input_token_limit,
                wire_factory=lambda items: self._broad_wire(
                    items,
                    pass_kind=pass_kind,
                ),
                token_counter=lambda wire: _request_token_count(pass_kind, wire),
            )
        bundles: list[_Bundle] = []
        for bundle_index, chunk in enumerate(chunks):
            wire = self._broad_wire(chunk, pass_kind=pass_kind)
            token_count = _request_token_count(pass_kind, wire)
            if token_count >= self.policy.input_token_limit:
                raise RootUnreachable(
                    "a planned consolidation request reaches or exceeds the "
                    "10000-token boundary",
                    reason_code="request_token_boundary",
                )
            input_hash = canonical_sha256(chunk)
            key = (
                f"BUNDLE-FINAL-L{level:04d}"
                if pass_kind == "final"
                else f"BUNDLE-BROAD-L{level:04d}-B{bundle_index:06d}"
            )
            manifest = {
                "bundle_id": key,
                "stage": "final" if pass_kind == "final" else "broad",
                "pass_kind": pass_kind,
                "level": level,
                "bundle_index": bundle_index,
                "input_sha256": input_hash,
                "input_item_count": len(chunk),
                # Keep the original diagnostic key while making the policy
                # boundary explicit for repaired and unrepaired attempts.
                "input_token_count": token_count,
                "base_input_token_count": token_count,
                "repair_input_token_count": 0,
                "total_rendered_input_token_count": token_count,
                "input_token_limit": self.policy.input_token_limit,
                "tokenizer_version": self.policy.tokenizer_version,
                "rich_inputs": deepcopy(chunk),
                "reference_maps": {
                    "item_ref": {
                        str(index): _item_identity(item)
                        for index, item in enumerate(chunk)
                    }
                },
            }
            bundles.append(
                _Bundle(
                    key=key,
                    stage=manifest["stage"],
                    level=level,
                    bundle_index=bundle_index,
                    wire=wire,
                    manifest=manifest,
                )
            )
        covered = [
            _item_identity(item)
            for bundle in bundles
            for item in bundle.manifest["rich_inputs"]
        ]
        expected = [_item_identity(item) for item in ordered]
        if len(expected) != len(set(expected)):
            raise HierarchicalConsolidationError(
                "frontier contains duplicate stable identities"
            )
        if covered != expected:
            raise HierarchicalConsolidationError(
                "broad bundles do not exactly preserve canonical frontier order"
            )
        return bundles

    @staticmethod
    def _frontier_sort_key(item: Mapping[str, Any]) -> tuple[str, str, str]:
        label_key = str(item.get("strict_comparison_key") or "")
        if not label_key:
            label_key = strict_comparison_key(str(item.get("label") or ""))
        return (label_key, str(item.get("label") or ""), _item_identity(item))

    def _final_fits(self, frontier: list[dict[str, Any]]) -> bool:
        if not frontier:
            return False
        wire = self._broad_wire(
            sorted(frontier, key=self._frontier_sort_key),
            pass_kind="final",
        )
        return _request_token_count("final", wire) < self.policy.input_token_limit

    def _report_batches(self, activity, level, completed, total):
        callback = self.llm_options.get("grouping_progress_callback")
        if callback is not None:
            return callback(activity=activity, level=level, completed=completed, total=total)

    def _run_pass_sync(
        self,
        frontier: list[dict[str, Any]],
        *,
        level: int,
        pass_kind: str,
        require_single_bundle: bool = False,
    ) -> list[dict[str, Any]]:
        exact = self._prepare_frontier_exact(
            frontier,
            level=level,
            pass_kind=pass_kind,
        )
        prepared = self._prepare_frontier_semantic_sync(
            exact,
            level=level,
            pass_kind=pass_kind,
        )
        input_hash = canonical_sha256(
            {"pass_kind": pass_kind, "frontier": prepared}
        )
        cached = self._load_level(pass_kind, level, input_hash)
        if cached is not None:
            return list(cached["capsules"])
        bundles = self._pass_bundles(
            prepared,
            level=level,
            pass_kind=pass_kind,
            require_single_bundle=require_single_bundle,
        )
        self._report_batches("grouping", level, 0, len(bundles))
        outputs = []
        validated = 0
        for bundle in bundles:
            output = self._execute_bundle_sync(bundle, decoder=self._decode_broad)
            outputs.append(output)
            if not output.get("terminal_failure"):
                validated += 1
                self._report_batches("grouping", level, validated, len(bundles))
        return self._finish_pass(
            pass_kind=pass_kind,
            level=level,
            input_items=prepared,
            input_hash=input_hash,
            bundles=bundles,
            outputs=outputs,
        )

    async def _run_pass_async(
        self,
        frontier: list[dict[str, Any]],
        *,
        level: int,
        pass_kind: str,
        limiter: AsyncRequestLimiter,
        async_session: Any,
        embedding_session: Any,
        require_single_bundle: bool = False,
    ) -> list[dict[str, Any]]:
        exact = self._prepare_frontier_exact(
            frontier,
            level=level,
            pass_kind=pass_kind,
        )
        prepared = await self._prepare_frontier_semantic_async(
            exact,
            level=level,
            pass_kind=pass_kind,
            limiter=limiter,
            embedding_session=embedding_session,
        )
        input_hash = canonical_sha256(
            {"pass_kind": pass_kind, "frontier": prepared}
        )
        cached = self._load_level(pass_kind, level, input_hash)
        if cached is not None:
            return list(cached["capsules"])
        bundles = self._pass_bundles(
            prepared,
            level=level,
            pass_kind=pass_kind,
            require_single_bundle=require_single_bundle,
        )
        validated = 0

        async def report():
            result = self._report_batches("grouping", level, validated, len(bundles))
            if inspect.isawaitable(result):
                await result

        async def execute(bundle):
            nonlocal validated
            output = await self._execute_bundle_async(
                bundle, decoder=self._decode_broad, limiter=limiter, async_session=async_session,
            )
            if not output.get("terminal_failure"):
                validated += 1
                await report()
            return output

        await report()
        outputs = list(await gather_settled(*(execute(bundle) for bundle in bundles)))
        return self._finish_pass(
            pass_kind=pass_kind,
            level=level,
            input_items=prepared,
            input_hash=input_hash,
            bundles=bundles,
            outputs=outputs,
        )

    def _prepare_frontier_exact(
        self,
        frontier: list[dict[str, Any]],
        *,
        level: int,
        pass_kind: str,
    ) -> list[dict[str, Any]]:
        if not frontier:
            raise RootUnreachable(
                "a semantic pass produced an empty frontier",
                reason_code="empty_frontier",
            )
        input_hash = canonical_sha256(
            {
                "stage": "exact",
                "pass_kind": pass_kind,
                "pyramid_level": level,
                "frontier": frontier,
                "lineage_contract_version": LINEAGE_CONTRACT_VERSION,
            }
        )
        cached = self._load_exact_level(pass_kind, level, input_hash)
        if cached is not None:
            return cached

        by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for raw in frontier:
            item = deepcopy(raw)
            key = _exact_key(item) if self.book else strict_comparison_key(item["label"])
            by_key[key].append(item)

        output: list[dict[str, Any]] = []
        for strict_key in sorted(by_key):
            group = sorted(by_key[strict_key], key=self._frontier_sort_key)
            selected = min(
                group,
                key=lambda item: (
                    -int(item.get("support_count", 0)),
                    str(item["label"]).casefold(),
                    str(item["label"]),
                    _item_identity(item),
                ),
            )
            definition_source = next(
                (
                    item
                    for item in sorted(
                        group,
                        key=lambda value: (
                            -int(value.get("support_count", 0)),
                            str(value.get("definition") or "").casefold(),
                            _item_identity(value),
                        ),
                    )
                    if str(item.get("definition") or "").strip()
                ),
                selected,
            )
            source_nodes = [
                str(item["node_id"]) for item in group if item.get("node_id")
            ]
            source_signals = [] if source_nodes else [
                signal_id
                for item in group
                for inventory_id in _item_inventory_ids(item)
                for signal_id in self._inventory_by_id[inventory_id]["signal_ids"]
            ]
            output.append(
                self._make_capsule(
                    level=level,
                    label=str(selected["label"]),
                    definition=str(definition_source.get("definition") or ""),
                    aliases=[
                        alias
                        for item in group
                        for alias in [
                            str(item["label"]),
                            *(str(value) for value in item.get("aliases", []) or []),
                        ]
                    ],
                    inventory_ids=[
                        inventory_id
                        for item in group
                        for inventory_id in _item_inventory_ids(item)
                    ],
                    source_node_ids=source_nodes,
                    source_signal_ids=source_signals,
                    operation_kind="exact",
                    operation_status="combined" if len(group) > 1 else "retained",
                    pyramid_level=level,
                    pass_kind=pass_kind,
                    location={
                        "stage": "deterministic_exact_merge",
                        "pass_kind": pass_kind,
                        "pyramid_level": level,
                        "member_ids": [_item_identity(item) for item in group],
                    },
                )
            )
        output.sort(key=self._frontier_sort_key)
        self._save_exact_level(
            pass_kind=pass_kind,
            level=level,
            input_hash=input_hash,
            input_items=frontier,
            output_items=output,
        )
        return output

    def _prepare_frontier_semantic_sync(
        self,
        frontier: list[dict[str, Any]],
        *,
        level: int,
        pass_kind: str,
    ) -> list[dict[str, Any]]:
        semantic_input_hash = canonical_sha256(
            {
                "stage": "semantic_merge",
                "pass_kind": pass_kind,
                "level": level,
                "frontier": frontier,
                "policy": semantic_policy_compatibility_payload(self.llm_options),
            }
        )
        cached = self._load_semantic_level(pass_kind, level, semantic_input_hash)
        if cached is not None:
            return cached
        try:
            result = merge_semantically(
                self._semantic_items(frontier),
                stage_key=self._semantic_level_key(pass_kind, level),
                options=self.llm_options,
                batch_progress=lambda done, total: self._report_batches("embedding", level, done, total),
                checkpoint_dir=(self._store.base_dir if self._store is not None else None),
                policy=DEFAULT_SEMANTIC_POLICY,
            )
        except SemanticMergeError as exc:
            raise RootUnreachable(
                str(exc),
                reason_code=exc.reason_code,
                bundle_id=exc.batch_id,
                actual_provider_calls=exc.actual_provider_calls,
            ) from exc
        output = self._apply_semantic_result(
            frontier,
            result,
            level=level,
            pass_kind=pass_kind,
        )
        self._save_semantic_level(
            pass_kind=pass_kind,
            level=level,
            input_hash=semantic_input_hash,
            input_items=frontier,
            output_items=output,
            result=result,
        )
        return output

    async def _prepare_frontier_semantic_async(
        self,
        frontier: list[dict[str, Any]],
        *,
        level: int,
        pass_kind: str,
        limiter: AsyncRequestLimiter,
        embedding_session: Any,
    ) -> list[dict[str, Any]]:
        semantic_input_hash = canonical_sha256(
            {
                "stage": "semantic_merge",
                "pass_kind": pass_kind,
                "level": level,
                "frontier": frontier,
                "policy": semantic_policy_compatibility_payload(self.llm_options),
            }
        )
        cached = self._load_semantic_level(pass_kind, level, semantic_input_hash)
        if cached is not None:
            return cached
        try:
            result = await merge_semantically_async(
                self._semantic_items(frontier),
                stage_key=self._semantic_level_key(pass_kind, level),
                options=self.llm_options,
                batch_progress=lambda done, total: self._report_batches("embedding", level, done, total),
                checkpoint_dir=(self._store.base_dir if self._store is not None else None),
                limiter=limiter,
                session=embedding_session,
                policy=DEFAULT_SEMANTIC_POLICY,
            )
        except SemanticMergeError as exc:
            raise RootUnreachable(
                str(exc),
                reason_code=exc.reason_code,
                bundle_id=exc.batch_id,
                actual_provider_calls=exc.actual_provider_calls,
            ) from exc
        output = self._apply_semantic_result(
            frontier,
            result,
            level=level,
            pass_kind=pass_kind,
        )
        self._save_semantic_level(
            pass_kind=pass_kind,
            level=level,
            input_hash=semantic_input_hash,
            input_items=frontier,
            output_items=output,
            result=result,
        )
        return output

    def _semantic_items(
        self,
        frontier: Sequence[Mapping[str, Any]],
    ) -> list[SemanticMergeItem]:
        return [
            SemanticMergeItem(
                item_id=_item_identity(item),
                label=normalized_display(str(item["label"])),
                fixed=bool(item.get("fixed")), system_only=bool(item.get("system_only")),
            )
            for item in sorted(frontier, key=self._frontier_sort_key)
        ]

    def _apply_semantic_result(
        self,
        frontier: Sequence[Mapping[str, Any]],
        result: SemanticMergeResult,
        *,
        level: int,
        pass_kind: str,
    ) -> list[dict[str, Any]]:
        by_id = {_item_identity(item): deepcopy(dict(item)) for item in frontier}
        output: list[dict[str, Any]] = []
        for cluster in result.clusters:
            group = [by_id[item_id] for item_id in cluster.member_ids]
            selected = min(
                group,
                key=lambda item: (
                    -int(item.get("support_count", 0)),
                    str(item["label"]).casefold(),
                    str(item["label"]),
                    _item_identity(item),
                ),
            )
            definition_source = next(
                (
                    item
                    for item in sorted(
                        group,
                        key=lambda value: (
                            -int(value.get("support_count", 0)),
                            str(value.get("definition") or "").casefold(),
                            _item_identity(value),
                        ),
                    )
                    if str(item.get("definition") or "").strip()
                ),
                selected,
            )
            output.append(
                self._make_capsule(
                    level=max(0, level - 1),
                    label=str(selected["label"]),
                    definition=str(definition_source.get("definition") or ""),
                    aliases=[
                        alias
                        for item in group
                        for alias in [
                            str(item["label"]),
                            *(str(value) for value in item.get("aliases", []) or []),
                        ]
                    ],
                    inventory_ids=[
                        inventory_id
                        for item in group
                        for inventory_id in _item_inventory_ids(item)
                    ],
                    source_node_ids=[
                        str(item["node_id"])
                        for item in group
                        if item.get("node_id")
                    ],
                    source_signal_ids=[],
                    operation_kind="semantic_embedding",
                    operation_status=(
                        "combined" if len(group) > 1 else "retained"
                    ),
                    pyramid_level=level,
                    pass_kind=pass_kind,
                    semantic_threshold=(
                        float(selected_policy(self.llm_options).threshold)
                        if len(group) > 1
                        else None
                    ),
                    semantic_minimum_similarity=(
                        float(cluster.minimum_similarity)
                        if len(group) > 1
                        else None
                    ),
                    location={
                        "stage": "deterministic_semantic_merge",
                        "semantic_merge_version": selected_policy(self.llm_options).merge_version,
                        "pass_kind": pass_kind,
                        "target_level": level,
                        "member_ids": list(cluster.member_ids),
                        "decision_sha256": result.decision_sha256,
                    },
                )
            )
        output.sort(key=self._frontier_sort_key)
        represented = [
            inventory_id
            for item in output
            for inventory_id in _item_inventory_ids(item)
        ]
        expected = [
            inventory_id
            for item in frontier
            for inventory_id in _item_inventory_ids(item)
        ]
        if len(represented) != len(set(represented)) or set(represented) != set(expected):
            raise HierarchicalConsolidationError(
                "semantic merge did not preserve exact inventory coverage"
            )
        return output

    def _load_exact_level(
        self,
        pass_kind: str,
        level: int,
        input_sha256: str,
    ) -> list[dict[str, Any]] | None:
        assert self._store is not None
        record = self._store.load(
            self._exact_level_key(pass_kind, level),
            input_sha256,
        )
        if record is None or record.get("status") != "complete":
            return None
        output = record.get("output")
        if not isinstance(output, Mapping) or not isinstance(output.get("capsules"), list):
            return None
        return deepcopy(output["capsules"])

    def _save_exact_level(
        self,
        *,
        pass_kind: str,
        level: int,
        input_hash: str,
        input_items: Sequence[Mapping[str, Any]],
        output_items: Sequence[Mapping[str, Any]],
    ) -> None:
        assert self._store is not None
        output = {"capsules": deepcopy(list(output_items))}
        self._store.save(
            self._exact_level_key(pass_kind, level),
            {
                "kind": "exact_merge",
                "run_id": self._run_context["run_id"],
                "agent_type_id": self._run_context["agent_type_id"],
                "hierarchy_level": level,
                "stage": "exact",
                "pass_kind": pass_kind,
                "input_sha256": input_hash,
                "input_item_count": len(input_items),
                "output_item_count": len(output_items),
                "merge_count": len(input_items) - len(output_items),
                "lineage_contract_version": LINEAGE_CONTRACT_VERSION,
                "output_sha256": canonical_sha256(output),
                "output": output,
                "status": "complete",
            },
        )

    @staticmethod
    def _exact_level_key(pass_kind: str, level: int) -> str:
        return f"exact-{pass_kind}-L{level:04d}"

    def _load_semantic_level(
        self,
        pass_kind: str,
        level: int,
        input_sha256: str,
    ) -> list[dict[str, Any]] | None:
        assert self._store is not None
        record = self._store.load(
            self._semantic_level_key(pass_kind, level),
            input_sha256,
        )
        if record is None or record.get("status") != "complete":
            return None
        output = record.get("output")
        if not isinstance(output, Mapping) or not isinstance(output.get("capsules"), list):
            return None
        return deepcopy(output["capsules"])

    def _save_semantic_level(
        self,
        *,
        pass_kind: str,
        level: int,
        input_hash: str,
        input_items: Sequence[Mapping[str, Any]],
        output_items: Sequence[Mapping[str, Any]],
        result: SemanticMergeResult,
    ) -> None:
        assert self._store is not None
        summary = {
            key: value
            for key, value in result.to_dict().items()
            if key != "clusters"
        }
        output = {
            "capsules": deepcopy(list(output_items)),
            "semantic_merge": summary,
        }
        self._store.save(
            self._semantic_level_key(pass_kind, level),
            {
                "kind": "semantic_merge",
                "run_id": self._run_context["run_id"],
                "agent_type_id": self._run_context["agent_type_id"],
                "hierarchy_level": max(0, level - 1),
                "target_hierarchy_level": level,
                "stage": "semantic_merge",
                "pass_kind": pass_kind,
                "input_sha256": input_hash,
                "input_item_count": len(input_items),
                "output_item_count": len(output_items),
                "merge_count": len(input_items) - len(output_items),
                "semantic_policy": semantic_policy_compatibility_payload(self.llm_options),
                "output_sha256": canonical_sha256(output),
                "output": output,
                "status": "complete",
            },
        )

    @staticmethod
    def _semantic_level_key(pass_kind: str, level: int) -> str:
        return f"semantic-{pass_kind}-L{level:04d}"

    def _execute_bundle_sync(
        self,
        bundle: _Bundle,
        *,
        decoder: Callable[[Any, _Bundle], dict[str, Any]],
    ) -> dict[str, Any]:
        assert self._store is not None
        cached = self._store.load(bundle.key, bundle.manifest["input_sha256"])
        if cached is not None:
            return deepcopy(cached["output"])
        existing = self._store.load_any(
            bundle.key, bundle.manifest["input_sha256"]
        )
        if existing is not None and existing.get("status") == "context_replan":
            return self._resolve_context_replan_sync(
                bundle,
                decoder=decoder,
                actual_provider_calls=int(
                    existing.get("actual_provider_calls") or 0
                ),
            )
        cycle, next_attempt, issues, completed_calls = self._bundle_attempt_state(bundle)
        calls_in_cycle = next_attempt - 1
        for attempt_index in range(next_attempt, self.policy.max_bundle_attempts + 1):
            feedback = _repair_feedback(issues) if issues else ""
            token_counts = _request_token_counts(
                bundle.manifest["pass_kind"], bundle.wire,
                validation_feedback=feedback,
            )
            if token_counts["base_input_token_count"] >= self.policy.input_token_limit:
                raise RootUnreachable(
                    "a planned consolidation base request reaches or exceeds the "
                    "10000-token boundary",
                    reason_code="request_token_boundary",
                    bundle_id=bundle.key,
                    actual_provider_calls=calls_in_cycle,
                )
            raw: Any = None
            try:
                raw = call_provider(
                    lambda: self._call_sync(bundle.manifest["pass_kind"], bundle.wire,
                                            validation_feedback=feedback),
                    stage="consolidation",
                )
                completed_calls += 1
                calls_in_cycle += 1
            except ProviderPaused:
                raise
            except Exception as exc:
                completed_calls += 1
                calls_in_cycle += 1
                self._record_provider_failed_attempt(
                    bundle,
                    cycle,
                    attempt_index,
                    token_counts,
                    provider_error=type(exc).__name__,
                    completed_provider_calls=completed_calls,
                    validation_issues=issues,
                )
                if _is_provider_context_length_error(exc):
                    return self._resolve_context_replan_sync(
                        bundle,
                        decoder=decoder,
                        actual_provider_calls=calls_in_cycle,
                    )
                return self._record_terminal_bundle(
                    bundle,
                    "provider request unavailable",
                    reason_code="provider_unavailable",
                    actual_provider_calls=calls_in_cycle,
                    retry_cycle=cycle,
                    next_attempt_index=attempt_index + 1,
                    completed_provider_calls=completed_calls,
                    validation_issues=issues,
                    status="provider_failed",
                )
            repair_audit = {}
            try:
                output = self._decode_with_repair(raw, bundle, decoder, repair_audit)
            except ConsolidationResponseInvalid as exc:
                issues = list(exc.issues)
                self._record_invalid_attempt(
                    bundle,
                    raw,
                    cycle,
                    attempt_index,
                    token_counts,
                    issues,
                    repair_audit=repair_audit,
                    completed_provider_calls=completed_calls,
                )
                if attempt_index < self.policy.max_bundle_attempts:
                    continue
                return self._record_terminal_bundle(
                    bundle,
                    "response validation retry cycle exhausted",
                    reason_code="response_invalid",
                    actual_provider_calls=calls_in_cycle,
                    retry_cycle=cycle,
                    next_attempt_index=attempt_index + 1,
                    completed_provider_calls=completed_calls,
                    validation_issues=issues,
                )
            self._record_valid_bundle(
                bundle,
                output,
                raw,
                cycle,
                attempt_index,
                token_counts,
                repair_audit=repair_audit,
                completed_provider_calls=completed_calls,
            )
            return output
        return self._record_terminal_bundle(
            bundle,
            "response validation retry cycle exhausted",
            reason_code="response_invalid",
            actual_provider_calls=calls_in_cycle,
            retry_cycle=cycle,
            next_attempt_index=self.policy.max_bundle_attempts + 1,
            completed_provider_calls=completed_calls,
            validation_issues=issues,
        )

    async def _execute_bundle_async(
        self,
        bundle: _Bundle,
        *,
        decoder: Callable[[Any, _Bundle], dict[str, Any]],
        limiter: AsyncRequestLimiter,
        async_session: Any,
    ) -> dict[str, Any]:
        assert self._store is not None
        cached = self._store.load(bundle.key, bundle.manifest["input_sha256"])
        if cached is not None:
            return deepcopy(cached["output"])
        existing = self._store.load_any(
            bundle.key, bundle.manifest["input_sha256"]
        )
        if existing is not None and existing.get("status") == "context_replan":
            return await self._resolve_context_replan_async(
                bundle,
                decoder=decoder,
                limiter=limiter,
                async_session=async_session,
                actual_provider_calls=int(
                    existing.get("actual_provider_calls") or 0
                ),
            )
        delays = async_retry_delays(self.llm_options)
        cycle, next_attempt, issues, completed_calls = self._bundle_attempt_state(bundle)
        calls_in_cycle = next_attempt - 1
        for attempt_index in range(next_attempt, self.policy.max_bundle_attempts + 1):
            feedback = _repair_feedback(issues) if issues else ""
            token_counts = _request_token_counts(
                bundle.manifest["pass_kind"], bundle.wire,
                validation_feedback=feedback,
            )
            if token_counts["base_input_token_count"] >= self.policy.input_token_limit:
                raise RootUnreachable(
                    "a planned consolidation base request reaches or exceeds the "
                    "10000-token boundary",
                    reason_code="request_token_boundary",
                    bundle_id=bundle.key,
                    actual_provider_calls=calls_in_cycle,
                )
            delay = delays[min(attempt_index - 1, len(delays) - 1)]
            if delay > 0:
                await asyncio.sleep(delay)
            raw: Any = None
            try:
                raw, _metrics = await limiter.invoke(
                    lambda: self._call_async(
                        bundle.manifest["pass_kind"],
                        bundle.wire,
                        async_session,
                        validation_feedback=feedback,
                    ),
                    request_context={
                        "stage": f"hierarchical_{bundle.stage}",
                        "bundle_id": bundle.key,
                        "agent_type_id": self._run_context["agent_type_id"],
                    },
                )
                completed_calls += 1
                calls_in_cycle += 1
            except ProviderPaused:
                raise
            except Exception as exc:
                if not isinstance(exc, AsyncInvocationError):
                    limiter.record_result(success=False)
                completed_calls += 1
                calls_in_cycle += 1
                self._record_provider_failed_attempt(
                    bundle,
                    cycle,
                    attempt_index,
                    token_counts,
                    provider_error=type(exc).__name__,
                    completed_provider_calls=completed_calls,
                    validation_issues=issues,
                )
                if _is_provider_context_length_error(exc):
                    return await self._resolve_context_replan_async(
                        bundle,
                        decoder=decoder,
                        limiter=limiter,
                        async_session=async_session,
                        actual_provider_calls=calls_in_cycle,
                    )
                return self._record_terminal_bundle(
                    bundle,
                    "provider request unavailable",
                    reason_code="provider_unavailable",
                    actual_provider_calls=calls_in_cycle,
                    retry_cycle=cycle,
                    next_attempt_index=attempt_index + 1,
                    completed_provider_calls=completed_calls,
                    validation_issues=issues,
                    status="provider_failed",
                )
            repair_audit = {}
            try:
                output = self._decode_with_repair(raw, bundle, decoder, repair_audit)
            except ConsolidationResponseInvalid as exc:
                limiter.record_result(success=False)
                issues = list(exc.issues)
                self._record_invalid_attempt(
                    bundle,
                    raw,
                    cycle,
                    attempt_index,
                    token_counts,
                    issues,
                    repair_audit=repair_audit,
                    completed_provider_calls=completed_calls,
                )
                if attempt_index < self.policy.max_bundle_attempts:
                    limiter.record_retry()
                    continue
                return self._record_terminal_bundle(
                    bundle,
                    "response validation retry cycle exhausted",
                    reason_code="response_invalid",
                    actual_provider_calls=calls_in_cycle,
                    retry_cycle=cycle,
                    next_attempt_index=attempt_index + 1,
                    completed_provider_calls=completed_calls,
                    validation_issues=issues,
                )
            limiter.record_result(success=True)
            self._record_valid_bundle(
                bundle,
                output,
                raw,
                cycle,
                attempt_index,
                token_counts,
                repair_audit=repair_audit,
                completed_provider_calls=completed_calls,
            )
            return output
        return self._record_terminal_bundle(
            bundle,
            "response validation retry cycle exhausted",
            reason_code="response_invalid",
            actual_provider_calls=calls_in_cycle,
            retry_cycle=cycle,
            next_attempt_index=self.policy.max_bundle_attempts + 1,
            completed_provider_calls=completed_calls,
            validation_issues=issues,
        )

    def _decode_with_repair(self, raw, bundle, decoder, audit):
        try:
            return decoder(raw, bundle)
        except ConsolidationResponseInvalid as initial:
            parsed = _response_object(raw)
            from ..response_repair import repair_after_validation_failure
            outcome = repair_after_validation_failure(
                parsed, policy="grouping", context=GROUP_FIELDS, initial_error=initial,
                validate=lambda candidate: decoder(candidate, bundle))
            audit.update(outcome.diagnostics)
            if outcome.error:
                raise outcome.error
            return outcome.value

    def _record_valid_bundle(
        self,
        bundle: _Bundle,
        output: dict[str, Any],
        raw: Any,
        retry_cycle: int,
        attempt_index: int,
        token_counts: Mapping[str, int],
        *,
        completed_provider_calls: int,
        repair_audit=None,
    ) -> None:
        assert self._store is not None
        self._attempt_events.append(
            self._attempt_event(
                bundle,
                attempt_index,
                retry_cycle=retry_cycle,
                ok=True,
                error="",
                token_counts=token_counts,
            )
        )
        raw_record = {
            **({"local_repair": repair_audit} if repair_audit else {}),
            "bundle_id": bundle.key,
            "retry_cycle": retry_cycle,
            "attempt_index": attempt_index,
            "input_token_count": token_counts["total_rendered_input_token_count"],
            **dict(token_counts),
            "raw_response": _json_safe_raw(raw),
        }
        self._raw_responses.append(raw_record)
        self._store.save(
            self._attempt_key(bundle, retry_cycle, attempt_index),
            {
                "kind": "raw_response",
                "stage": bundle.stage,
                "input_sha256": bundle.manifest["input_sha256"],
                **raw_record,
                "status": "validated",
            },
        )
        self._store.save(
            bundle.key,
            {
                "kind": "bundle",
                "stage": bundle.stage,
                "input_sha256": bundle.manifest["input_sha256"],
                "manifest": bundle.manifest,
                "raw_response": _json_safe_raw(raw),
                "output": output,
                "retry_cycle": retry_cycle,
                "completed_provider_calls": completed_provider_calls,
                "next_attempt_index": attempt_index + 1,
                "validation_issues": [],
                "status": "validated",
            },
        )

    def _record_invalid_attempt(
        self,
        bundle: _Bundle,
        raw: Any,
        retry_cycle: int,
        attempt_index: int,
        token_counts: Mapping[str, int],
        issues: Sequence[ValidationIssue],
        *,
        completed_provider_calls: int,
        repair_audit=None,
    ) -> None:
        assert self._store is not None
        self._attempt_events.append(
            self._attempt_event(
                bundle,
                attempt_index,
                retry_cycle=retry_cycle,
                ok=False,
                error=",".join(issue.code for issue in issues),
                token_counts=token_counts,
            )
        )
        raw_record = {
            **({"local_repair": repair_audit} if repair_audit else {}),
            "bundle_id": bundle.key,
            "retry_cycle": retry_cycle,
            "attempt_index": attempt_index,
            "input_token_count": token_counts["total_rendered_input_token_count"],
            **dict(token_counts),
            "raw_response": _json_safe_raw(raw),
            "validation_error": ",".join(issue.code for issue in issues),
            "validation_issues": [issue.to_dict() for issue in issues],
        }
        self._raw_responses.append(raw_record)
        self._store.save(
            self._attempt_key(bundle, retry_cycle, attempt_index),
            {
                "kind": "raw_response",
                "stage": bundle.stage,
                "input_sha256": bundle.manifest["input_sha256"],
                **raw_record,
                "status": "invalid",
            },
        )
        self._store.save(
            bundle.key,
            {
                "kind": "bundle",
                "stage": bundle.stage,
                "input_sha256": bundle.manifest["input_sha256"],
                "manifest": bundle.manifest,
                "retry_cycle": retry_cycle,
                "completed_provider_calls": completed_provider_calls,
                "next_attempt_index": attempt_index + 1,
                "validation_issues": [issue.to_dict() for issue in issues],
                "status": "pending",
            },
        )

    def _record_provider_failed_attempt(
        self,
        bundle: _Bundle,
        retry_cycle: int,
        attempt_index: int,
        token_counts: Mapping[str, int],
        *,
        provider_error: str,
        completed_provider_calls: int,
        validation_issues: Sequence[ValidationIssue],
    ) -> None:
        assert self._store is not None
        self._attempt_events.append(
            self._attempt_event(
                bundle,
                attempt_index,
                retry_cycle=retry_cycle,
                ok=False,
                error="provider_unavailable",
                token_counts=token_counts,
            )
        )
        self._store.save(
            self._attempt_key(bundle, retry_cycle, attempt_index),
            {
                "kind": "raw_response",
                "stage": bundle.stage,
                "input_sha256": bundle.manifest["input_sha256"],
                "bundle_id": bundle.key,
                "retry_cycle": retry_cycle,
                "attempt_index": attempt_index,
                "input_token_count": token_counts[
                    "total_rendered_input_token_count"
                ],
                **dict(token_counts),
                "provider_error_type": provider_error,
                "status": "provider_failed",
            },
        )
        self._store.save(
            bundle.key,
            {
                "kind": "bundle",
                "stage": bundle.stage,
                "input_sha256": bundle.manifest["input_sha256"],
                "manifest": bundle.manifest,
                "retry_cycle": retry_cycle,
                "completed_provider_calls": completed_provider_calls,
                "next_attempt_index": attempt_index + 1,
                "validation_issues": [
                    issue.to_dict() for issue in validation_issues
                ],
                "status": "provider_failed",
            },
        )

    def _record_terminal_bundle(
        self,
        bundle: _Bundle,
        error: str,
        *,
        reason_code: str,
        actual_provider_calls: int,
        retry_cycle: int,
        next_attempt_index: int,
        completed_provider_calls: int,
        validation_issues: Sequence[ValidationIssue],
        status: str = "terminal_failure",
    ) -> dict[str, Any]:
        assert self._store is not None
        output = {
            "capsules": [],
            "terminal_failure": error,
            "reason_code": reason_code,
            "bundle_id": bundle.key,
            "actual_provider_calls": actual_provider_calls,
        }
        self._store.save(
            bundle.key,
            {
                "kind": "bundle",
                "stage": bundle.stage,
                "input_sha256": bundle.manifest["input_sha256"],
                "manifest": bundle.manifest,
                "output": output,
                "error": reason_code,
                "retry_cycle": retry_cycle,
                "completed_provider_calls": completed_provider_calls,
                "next_attempt_index": next_attempt_index,
                "validation_issues": [
                    issue.to_dict() for issue in validation_issues
                ],
                "status": status,
            },
        )
        return output

    def _attempt_event(
        self,
        bundle: _Bundle,
        attempt_index: int,
        *,
        retry_cycle: int,
        ok: bool,
        error: str,
        token_counts: Mapping[str, int],
    ) -> dict[str, Any]:
        return {
            "agent_type_id": self._run_context["agent_type_id"],
            "phase": "high_level_consolidation",
            "hierarchy_stage": bundle.stage,
            "hierarchy_level": bundle.level,
            "bundle_id": bundle.key,
            "retry_cycle": retry_cycle,
            "attempt_index": attempt_index,
            "attempt_total": self.policy.max_bundle_attempts,
            "input_item_count": bundle.manifest["input_item_count"],
            "input_token_count": token_counts["total_rendered_input_token_count"],
            **dict(token_counts),
            "input_token_limit": self.policy.input_token_limit,
            "tokenizer_version": self.policy.tokenizer_version,
            "status": (
                "ok"
                if ok
                else (
                    "retry"
                    if attempt_index < self.policy.max_bundle_attempts
                    else "failed"
                )
            ),
            "error": error,
        }

    @staticmethod
    def _attempt_key(bundle: _Bundle, retry_cycle: int, attempt_index: int) -> str:
        return (
            f"{bundle.key}-raw-C{retry_cycle:04d}-A{attempt_index:02d}"
        )

    def _bundle_attempt_state(
        self,
        bundle: _Bundle,
    ) -> tuple[int, int, list[ValidationIssue], int]:
        assert self._store is not None
        record = self._store.load_any(bundle.key, bundle.manifest["input_sha256"])
        if record is None:
            return 1, 1, [], 0
        cycle = max(1, int(record.get("retry_cycle") or 1))
        next_attempt = max(1, int(record.get("next_attempt_index") or 1))
        completed = max(0, int(record.get("completed_provider_calls") or 0))
        issues = [
            ValidationIssue(
                code=str(raw.get("code") or "response_shape"),
                location=str(raw.get("location") or "response"),
                detail=str(raw.get("detail") or "must match the output contract."),
            )
            for raw in record.get("validation_issues", []) or []
            if isinstance(raw, Mapping)
        ]
        if next_attempt > self.policy.max_bundle_attempts:
            cycle += 1
            next_attempt = 1
        return cycle, next_attempt, issues, completed

    def _context_replan_children(self, bundle: _Bundle) -> list[_Bundle]:
        inputs = list(bundle.manifest.get("rich_inputs") or [])
        if len(inputs) < 2:
            return []
        midpoint = len(inputs) // 2
        children: list[_Bundle] = []
        for child_index, chunk in enumerate((inputs[:midpoint], inputs[midpoint:])):
            wire = self._broad_wire(
                chunk,
                pass_kind=str(bundle.manifest["pass_kind"]),
            )
            base_tokens = _request_token_count(
                str(bundle.manifest["pass_kind"]), wire
            )
            if base_tokens >= self.policy.input_token_limit:
                raise RootUnreachable(
                    "a context-replanned base request reaches or exceeds the "
                    "10000-token boundary",
                    reason_code="request_token_boundary",
                    bundle_id=bundle.key,
                )
            child_key = f"{bundle.key}-S{child_index:02d}"
            child_manifest = {
                **deepcopy(bundle.manifest),
                "bundle_id": child_key,
                "parent_bundle_id": bundle.key,
                "context_replan_child_index": child_index,
                "input_sha256": canonical_sha256(chunk),
                "input_item_count": len(chunk),
                "input_token_count": base_tokens,
                "base_input_token_count": base_tokens,
                "repair_input_token_count": 0,
                "total_rendered_input_token_count": base_tokens,
                "rich_inputs": deepcopy(chunk),
                "reference_maps": {
                    "item_ref": {
                        str(index): _item_identity(item)
                        for index, item in enumerate(chunk)
                    }
                },
            }
            children.append(
                _Bundle(
                    key=child_key,
                    stage=bundle.stage,
                    level=bundle.level,
                    bundle_index=(bundle.bundle_index * 1000) + 500 + child_index,
                    wire=wire,
                    manifest=child_manifest,
                )
            )
        return children

    def _save_context_replan(
        self,
        bundle: _Bundle,
        children: Sequence[_Bundle],
        *,
        actual_provider_calls: int,
    ) -> None:
        assert self._store is not None
        existing = self._store.load_any(
            bundle.key, bundle.manifest["input_sha256"]
        ) or {}
        self._store.save(
            bundle.key,
            {
                "kind": "bundle",
                "stage": bundle.stage,
                "input_sha256": bundle.manifest["input_sha256"],
                "manifest": bundle.manifest,
                "retry_cycle": int(existing.get("retry_cycle") or 1),
                "completed_provider_calls": int(
                    existing.get("completed_provider_calls") or 0
                ),
                "next_attempt_index": int(existing.get("next_attempt_index") or 1),
                "validation_issues": list(existing.get("validation_issues") or []),
                "actual_provider_calls": actual_provider_calls,
                "context_replan_children": [child.key for child in children],
                "status": "context_replan",
            },
        )

    def _complete_context_replan(
        self,
        bundle: _Bundle,
        children: Sequence[_Bundle],
        outputs: Sequence[Mapping[str, Any]],
        *,
        actual_provider_calls: int,
    ) -> dict[str, Any]:
        assert self._store is not None
        for output in outputs:
            if output.get("terminal_failure"):
                return deepcopy(dict(output))
        combined = {
            "capsules": [
                deepcopy(capsule)
                for output in outputs
                for capsule in output.get("capsules", []) or []
            ]
        }
        existing = self._store.load_any(
            bundle.key, bundle.manifest["input_sha256"]
        ) or {}
        self._store.save(
            bundle.key,
            {
                "kind": "bundle",
                "stage": bundle.stage,
                "input_sha256": bundle.manifest["input_sha256"],
                "manifest": bundle.manifest,
                "output": combined,
                "retry_cycle": int(existing.get("retry_cycle") or 1),
                "completed_provider_calls": int(
                    existing.get("completed_provider_calls") or 0
                ),
                "next_attempt_index": int(existing.get("next_attempt_index") or 1),
                "validation_issues": [],
                "actual_provider_calls": actual_provider_calls,
                "context_replan_children": [child.key for child in children],
                "resolution": "context_replan",
                "status": "validated",
            },
        )
        return combined

    def _resolve_context_replan_sync(
        self,
        bundle: _Bundle,
        *,
        decoder: Callable[[Any, _Bundle], dict[str, Any]],
        actual_provider_calls: int,
    ) -> dict[str, Any]:
        children = self._context_replan_children(bundle)
        if not children:
            existing = self._store.load_any(
                bundle.key, bundle.manifest["input_sha256"]
            ) if self._store is not None else {}
            return self._record_terminal_bundle(
                bundle,
                "provider context rejection cannot be split further",
                reason_code="context_replan",
                actual_provider_calls=actual_provider_calls,
                retry_cycle=int((existing or {}).get("retry_cycle") or 1),
                next_attempt_index=int(
                    (existing or {}).get("next_attempt_index") or 1
                ),
                completed_provider_calls=int(
                    (existing or {}).get("completed_provider_calls") or 0
                ),
                validation_issues=[],
            )
        self._save_context_replan(
            bundle, children, actual_provider_calls=actual_provider_calls
        )
        outputs = [
            self._execute_bundle_sync(child, decoder=decoder) for child in children
        ]
        return self._complete_context_replan(
            bundle,
            children,
            outputs,
            actual_provider_calls=actual_provider_calls,
        )

    async def _resolve_context_replan_async(
        self,
        bundle: _Bundle,
        *,
        decoder: Callable[[Any, _Bundle], dict[str, Any]],
        limiter: AsyncRequestLimiter,
        async_session: Any,
        actual_provider_calls: int,
    ) -> dict[str, Any]:
        children = self._context_replan_children(bundle)
        if not children:
            existing = self._store.load_any(
                bundle.key, bundle.manifest["input_sha256"]
            ) if self._store is not None else {}
            return self._record_terminal_bundle(
                bundle,
                "provider context rejection cannot be split further",
                reason_code="context_replan",
                actual_provider_calls=actual_provider_calls,
                retry_cycle=int((existing or {}).get("retry_cycle") or 1),
                next_attempt_index=int(
                    (existing or {}).get("next_attempt_index") or 1
                ),
                completed_provider_calls=int(
                    (existing or {}).get("completed_provider_calls") or 0
                ),
                validation_issues=[],
            )
        self._save_context_replan(
            bundle, children, actual_provider_calls=actual_provider_calls
        )
        outputs = list(
            await gather_settled(
                *(
                    self._execute_bundle_async(
                        child,
                        decoder=decoder,
                        limiter=limiter,
                        async_session=async_session,
                    )
                    for child in children
                )
            )
        )
        return self._complete_context_replan(
            bundle,
            children,
            outputs,
            actual_provider_calls=actual_provider_calls,
        )

    def _call_sync(
        self,
        stage: str,
        wire: dict[str, Any],
        *,
        validation_feedback: str = "",
    ) -> Any:
        if self.llm_callable is not None:
            value = self.llm_callable(deepcopy(wire))
            if inspect.isawaitable(value):
                raise TypeError("synchronous hierarchy received an async hierarchical_llm")
            return value
        if self._client is None:
            self._client = ReflectionLLMClient.from_config(
                config_path=self.llm_options.get("config_path"),
                timeout=self.llm_options.get("timeout"),
                max_tokens=self.llm_options.get("max_tokens"),
                response_format={"type": "json_object"},
                llm_configuration=self.llm_options.get("llm_configuration"),
            )
        prompt, system = _stage_prompt(
            stage,
            wire,
            validation_feedback=validation_feedback,
        )
        return self._client.generate(
            prompt,
            system_message=system,
            request_kwargs=dict(self.llm_options.get("request_kwargs") or {}),
        )

    async def _call_async(
        self,
        stage: str,
        wire: dict[str, Any],
        async_session: Any,
        *,
        validation_feedback: str = "",
    ) -> Any:
        if self.llm_callable is not None:
            value = self.llm_callable(deepcopy(wire))
            return await value if inspect.isawaitable(value) else value
        prompt, system = _stage_prompt(
            stage,
            wire,
            validation_feedback=validation_feedback,
        )
        if async_session is not None:
            return await async_session.generate(
                prompt,
                system_message=system,
                request_kwargs=dict(self.llm_options.get("request_kwargs") or {}),
            )
        return await asyncio.to_thread(
            self._call_sync,
            stage,
            wire,
            validation_feedback=validation_feedback,
        )

    def _decode_broad(self, raw: Any, bundle: _Bundle) -> dict[str, Any]:
        payload = _response_object(raw)
        _require_exact_keys(payload, {"groups"}, name="broad response")
        rows = _validated_table(
            payload["groups"],
            name="groups",
            fields=GROUP_FIELDS,
            arity=3,
        )
        inputs = list(bundle.manifest["rich_inputs"])
        input_count = len(inputs)
        covered: list[int] = []
        capsules: list[dict[str, Any]] = []
        for row_index, row in enumerate(rows):
            label = _normalized_text(row[0], field="groups.label")
            definition = _normalized_text(
                row[1],
                field="groups.definition",
                allow_empty=True,
            )
            refs = _integer_ref_list(
                row[2],
                upper=input_count,
                field="groups.source_item_refs",
            )
            covered.extend(refs)
            sources = [inputs[ref] for ref in refs]
            fixed = [source for source in sources if source.get("fixed")]
            if len(fixed) > 1 or (fixed and fixed[0]["system_only"] and len(sources) > 1):
                raise ConsolidationResponseInvalid(ValidationIssue(
                    "fixed_conflict", f"groups.rows[{row_index}]",
                    "may contain one fixed row at most; keep system_only rows alone."))
            source_node_ids = [
                str(source["node_id"])
                for source in sources
                if source.get("node_id")
            ]
            capsules.append(
                self._make_capsule(
                    level=bundle.level,
                    label=label,
                    definition=definition,
                    aliases=[
                        alias
                        for source in sources
                        for alias in [
                            str(source["label"]),
                            *(str(value) for value in source.get("aliases", []) or []),
                        ]
                    ],
                    inventory_ids=[
                        inventory_id
                        for source in sources
                        for inventory_id in _item_inventory_ids(source)
                    ],
                    source_node_ids=source_node_ids,
                    source_signal_ids=[],
                    operation_kind="llm",
                    operation_status="combined" if len(refs) > 1 else "retained",
                    pyramid_level=bundle.level,
                    pass_kind=str(bundle.manifest["pass_kind"]),
                    location={
                        "stage": bundle.stage,
                        "pass_kind": bundle.manifest["pass_kind"],
                        "bundle_index": bundle.bundle_index,
                        "output_position": row_index,
                    },
                )
            )
        _validate_exact_coverage(covered, input_count, name="broad response")
        return {"capsules": capsules}

    def _finish_pass(
        self,
        *,
        pass_kind: str,
        level: int,
        input_items: list[dict[str, Any]],
        input_hash: str,
        bundles: list[_Bundle],
        outputs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        for bundle, output in zip(bundles, outputs):
            if output.get("terminal_failure"):
                provider_calls = int(output.get("actual_provider_calls") or 0)
                call_word = "call" if provider_calls == 1 else "calls"
                raise RootUnreachable(
                    f"{output.get('bundle_id') or bundle.key} failed after "
                    f"{provider_calls} provider {call_word}: "
                    f"{output['terminal_failure']}",
                    reason_code=str(
                        output.get("reason_code") or "response_invalid"
                    ),
                    bundle_id=str(output.get("bundle_id") or bundle.key),
                    actual_provider_calls=provider_calls,
                )
        ordered_outputs = [
            output
            for _bundle, output in sorted(
                zip(bundles, outputs),
                key=lambda pair: pair[0].bundle_index,
            )
        ]
        capsules = [
            capsule
            for output in ordered_outputs
            for capsule in output.get("capsules", [])
        ]
        expected = {
            inventory_id
            for item in input_items
            for inventory_id in _item_inventory_ids(item)
        }
        represented = [
            inventory_id
            for capsule in capsules
            for inventory_id in capsule["inventory_ids"]
        ]
        if len(represented) != len(set(represented)):
            raise HierarchicalConsolidationError(
                "a broad pass assigned one inventory item to multiple groups"
            )
        if set(represented) != expected:
            raise HierarchicalConsolidationError(
                "a broad pass did not preserve complete inventory coverage"
            )
        if len(capsules) > len(input_items):
            raise HierarchicalConsolidationError(
                "a broad pass increased the frontier despite exact group coverage"
            )
        output = {
            "capsules": capsules,
            "frontier_input_count": len(input_items),
            "frontier_output_count": len(capsules),
            "merge_count": len(input_items) - len(capsules),
        }
        self._save_level(
            pass_kind=pass_kind,
            level=level,
            input_items=input_items,
            input_hash=input_hash,
            bundles=bundles,
            output=output,
        )
        return capsules

    def _make_capsule(
        self,
        *,
        level: int,
        label: str,
        definition: str,
        aliases: Sequence[str],
        inventory_ids: Sequence[str],
        source_node_ids: Sequence[str],
        source_signal_ids: Sequence[str],
        operation_kind: str,
        operation_status: str,
        pyramid_level: int,
        pass_kind: str,
        location: Mapping[str, Any],
        semantic_threshold: float | None = None,
        semantic_minimum_similarity: float | None = None,
    ) -> dict[str, Any]:
        inventory = sorted(set(str(item) for item in inventory_ids))
        if not inventory:
            raise HierarchicalConsolidationError(
                "hierarchy node must support at least one inventory item"
            )
        unknown = set(inventory) - set(self._inventory_by_id)
        if unknown:
            raise HierarchicalConsolidationError(
                "hierarchy node references unknown inventory identities"
            )
        source_nodes = sorted(set(str(item) for item in source_node_ids))
        source_signals = sorted(set(str(item) for item in source_signal_ids))
        if operation_kind not in {"exact", "semantic_embedding", "llm"}:
            raise HierarchicalConsolidationError("invalid hierarchy operation kind")
        if operation_status not in {"combined", "retained"}:
            raise HierarchicalConsolidationError("invalid hierarchy operation status")
        if source_nodes and source_signals:
            raise HierarchicalConsolidationError(
                "hierarchy operation cannot mix node and atomic-signal sources"
            )
        if not source_nodes and not source_signals:
            raise HierarchicalConsolidationError(
                "hierarchy operation must declare its direct sources"
            )
        fixed_rows = [self._inventory_by_id[i] for i in inventory if self._inventory_by_id[i].get("fixed")]
        fixed = fixed_rows[0] if fixed_rows else None
        if len(fixed_rows) > 1 or (fixed and fixed["system_only"] and len(inventory) > 1):
            raise HierarchicalConsolidationError("Incompatible fixed categories in hierarchy lineage")
        proposed_text = None
        if fixed:
            if operation_kind == "llm" and (label, definition) != (fixed["label"], fixed["definition"]):
                proposed_text = {"label": label, "definition": definition}
            label, definition = fixed["label"], fixed["definition"]
        clean_label = normalized_display(label)
        clean_definition = _normalized_text(
            definition,
            field="definition",
            allow_empty=True,
        )
        clean_aliases = _stable_unique_strings(
            [
                alias
                for alias in aliases
                if str(alias).strip()
                and strict_comparison_key(str(alias))
                != strict_comparison_key(clean_label)
            ]
        )
        signal_ids = sorted(
            {
                signal_id
                for inventory_id in inventory
                for signal_id in self._inventory_by_id[inventory_id]["signal_ids"]
            }
        )
        identity_input = {
            "algorithm": NODE_IDENTITY_VERSION,
            "agent_type_id": self._run_context["agent_type_id"],
            "level": int(level),
            "location": dict(location),
            "strict_label": strict_comparison_key(clean_label),
            "strict_definition": (
                strict_comparison_key(clean_definition) if clean_definition else ""
            ),
            "inventory_ids": inventory,
            "source_node_ids": source_nodes,
            "source_signal_ids": source_signals,
            "operation_kind": operation_kind,
            "operation_status": operation_status,
            "pyramid_level": int(pyramid_level),
            "pass_kind": str(pass_kind),
        }
        if semantic_threshold is not None:
            identity_input["semantic_threshold"] = float(semantic_threshold)
        if semantic_minimum_similarity is not None:
            identity_input["semantic_minimum_similarity"] = float(
                semantic_minimum_similarity
            )
        digest = canonical_sha256(identity_input)
        node_id = displayed_id(f"NODE-L{level:02d}", digest)
        self._digest_registry.register(node_id, digest)
        result = {
            "node_id": node_id,
            "node_sha256": digest,
            "level": int(level),
            "label": clean_label,
            "strict_comparison_key": strict_comparison_key(clean_label),
            "definition": clean_definition,
            "aliases": clean_aliases,
            "support_count": len(signal_ids),
            "inventory_ids": inventory,
            "example_inventory_ids": inventory[: self.policy.representative_labels],
            "support_digest": canonical_sha256(signal_ids),
            "source_node_ids": source_nodes,
            "source_signal_ids": source_signals,
            "operation_kind": operation_kind,
            "operation_status": operation_status,
            "pyramid_level": int(pyramid_level),
            "pass_kind": str(pass_kind),
            "lineage_contract_version": LINEAGE_CONTRACT_VERSION,
        }
        if fixed:
            result.update(fixed=True, category_key=fixed["category_key"], system_only=fixed["system_only"])
            if proposed_text:
                result["overridden_model_text"] = proposed_text
        if semantic_threshold is not None:
            result["semantic_threshold"] = float(semantic_threshold)
        if semantic_minimum_similarity is not None:
            result["semantic_minimum_similarity"] = float(
                semantic_minimum_similarity
            )
        return result

    def _canonicalize_capsules(
        self,
        capsules: Sequence[Mapping[str, Any]],
        *,
        level: int,
    ) -> list[dict[str, Any]]:
        by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for raw in capsules:
            capsule = deepcopy(dict(raw))
            capsule["strict_comparison_key"] = strict_comparison_key(capsule["label"])
            capsule["inventory_ids"] = sorted(set(capsule["inventory_ids"]))
            capsule["source_node_ids"] = sorted(
                set(capsule.get("source_node_ids", []) or [])
            )
            capsule["aliases"] = _stable_unique_strings(
                capsule.get("aliases", []) or []
            )
            by_key[capsule["strict_comparison_key"]].append(capsule)

        output: list[dict[str, Any]] = []
        for strict_key in sorted(by_key):
            group = sorted(by_key[strict_key], key=_capsule_sort_key)
            if len(group) == 1:
                output.append(group[0])
                continue
            selected = min(
                group,
                key=lambda item: (
                    -int(item.get("support_count", 0)),
                    str(item["label"]).casefold(),
                    str(item["label"]),
                    str(item["node_sha256"]),
                ),
            )
            definition_source = next(
                (
                    item
                    for item in sorted(
                        group,
                        key=lambda value: (
                            -int(value.get("support_count", 0)),
                            str(value.get("definition") or "").casefold(),
                        ),
                    )
                    if str(item.get("definition") or "").strip()
                ),
                selected,
            )
            output.append(
                self._merge_capsules(
                    group,
                    level=level,
                    label=str(selected["label"]),
                    definition=str(definition_source.get("definition") or ""),
                )
            )
        output.sort(key=_capsule_sort_key)
        represented = [
            inventory_id
            for capsule in output
            for inventory_id in capsule["inventory_ids"]
        ]
        if len(represented) != len(set(represented)):
            raise HierarchicalConsolidationError(
                "deterministic exact-label collapse found overlapping support"
            )
        return output

    def _merge_capsules(
        self,
        capsules: Sequence[Mapping[str, Any]],
        *,
        level: int,
        label: str,
        definition: str,
    ) -> dict[str, Any]:
        ordered = sorted(
            (deepcopy(dict(item)) for item in capsules),
            key=_capsule_sort_key,
        )
        return self._make_capsule(
            level=level,
            label=label,
            definition=definition,
            aliases=[
                alias
                for item in ordered
                for alias in [item["label"], *(item.get("aliases", []) or [])]
            ],
            inventory_ids=[
                inventory_id
                for item in ordered
                for inventory_id in item["inventory_ids"]
            ],
            source_node_ids=[item["node_id"] for item in ordered],
            source_signal_ids=[],
            operation_kind="exact",
            operation_status="combined" if len(ordered) > 1 else "retained",
            pyramid_level=level,
            pass_kind="level",
            location={
                "stage": "deterministic_exact_merge",
                "source_node_sha256": sorted(
                    item["node_sha256"] for item in ordered
                ),
            },
        )

    def _load_level(
        self,
        pass_kind: str,
        level: int,
        input_sha256: str,
    ) -> dict[str, Any] | None:
        assert self._store is not None
        record = self._store.load(
            self._level_key(pass_kind, level),
            input_sha256,
        )
        if (
            record is None
            or record.get("status") != "complete"
            or int(record.get("terminal_bundle_failure_count", 0) or 0) > 0
        ):
            return None
        output = record.get("output")
        return deepcopy(output) if isinstance(output, dict) else None

    def _save_level(
        self,
        *,
        pass_kind: str,
        level: int,
        input_items: list[dict[str, Any]],
        input_hash: str,
        bundles: list[_Bundle],
        output: dict[str, Any],
    ) -> None:
        assert self._store is not None
        bundle_records = [
            self._store.load_any(bundle.key, bundle.manifest["input_sha256"])
            for bundle in bundles
        ]
        terminal = sum(
            record is not None and record.get("status") == "terminal_failure"
            for record in bundle_records
        )
        validated = sum(
            record is not None and record.get("status") == "validated"
            for record in bundle_records
        )
        token_counts = [bundle.manifest["input_token_count"] for bundle in bundles]
        self._store.save(
            self._level_key(pass_kind, level),
            {
                "kind": "level",
                "run_id": self._run_context["run_id"],
                "agent_type_id": self._run_context["agent_type_id"],
                "hierarchy_level": level,
                "stage": "final" if pass_kind == "final" else "broad",
                "pass_kind": pass_kind,
                "input_sha256": input_hash,
                "input_item_count": len(input_items),
                "bundle_count": len(bundles),
                "validated_bundle_count": validated,
                "terminal_bundle_failure_count": terminal,
                "max_input_token_count": max(token_counts, default=0),
                "input_token_limit": self.policy.input_token_limit,
                "tokenizer_version": self.policy.tokenizer_version,
                "output_item_count": len(output.get("capsules", [])),
                "output_sha256": canonical_sha256(output),
                "output": deepcopy(output),
                "runtime_policy": self.policy.compatibility_snapshot(),
                "status": "complete",
            },
        )

    @staticmethod
    def _level_key(pass_kind: str, level: int) -> str:
        return f"level-{pass_kind}-L{level:04d}"

    def _finish_success(
        self,
        valid_signals: list[dict[str, Any]],
        inventory: list[dict[str, Any]],
        final_input: list[dict[str, Any]],
        final_capsules: list[dict[str, Any]],
    ) -> dict[str, Any]:
        root_result = {
            "status": "validated",
            "root_call_status": "validated",
            "final_audit_status": "complete",
            "root_input_sha256": canonical_sha256(final_input),
            "root_output_sha256": canonical_sha256(final_capsules),
            "capsules": final_capsules,
        }
        dictionary = self._freeze_dictionary(final_capsules, root_result=root_result)
        inventory_mapping = self._inventory_mapping(dictionary)
        self._checkpoint_final_mapping(dictionary, inventory_mapping)
        return self._pack_success_result(
            valid_signals,
            inventory,
            dictionary,
            inventory_mapping,
        )

    def _freeze_dictionary(
        self,
        capsules: list[dict[str, Any]],
        *,
        root_result: Mapping[str, Any],
    ) -> dict[str, Any]:
        if (
            root_result.get("status") != "validated"
            or root_result.get("final_audit_status") != "complete"
        ):
            raise HierarchicalConsolidationError(
                "dictionary freeze requires a validated final pass"
            )
        categories: list[dict[str, Any]] = []
        keys_in_use: set[str] = set()
        reserved = {c["category_key"] for c in capsules if c.get("fixed")}
        for capsule in sorted(capsules, key=_capsule_sort_key):
            base_key = stable_slug(str(capsule["label"]))
            category_key = base_key
            if capsule.get("fixed"):
                category_key = capsule["category_key"]
            elif category_key in keys_in_use or category_key in reserved:
                category_key = f"{base_key}_{str(capsule['node_sha256'])[:8]}"
            identity_input = {
                "algorithm": self.policy.identity_version,
                "normalized_agent_type": self._run_context["normalized_agent_type"],
                "category_key": category_key,
            }
            if capsule.get("fixed"):
                identity_input = {"algorithm": "codebook_category.v1", "codebook_sha256": self.book.sha256,
                                  "category_key": category_key}
            digest = canonical_sha256(identity_input)
            category_id = displayed_id("HLC", digest)
            self._digest_registry.register(category_id, digest)
            inventory_ids = sorted(set(capsule["inventory_ids"]))
            aliases = _stable_unique_strings(
                [
                    *(capsule.get("aliases", []) or []),
                    *(
                        self._inventory_by_id[inventory_id]["label"]
                        for inventory_id in inventory_ids
                    ),
                ]
            )
            aliases = [
                alias
                for alias in aliases
                if strict_comparison_key(alias)
                != strict_comparison_key(capsule["label"])
            ]
            categories.append(
                {
                    "category_id": category_id,
                    "category_sha256": digest,
                    **({"category_origin": "codebook" if capsule.get("fixed") else "emergent"}
                       if self.book else {}),
                    "category_key": category_key,
                    "label": capsule["label"],
                    "definition": capsule.get("definition", ""),
                    "aliases": aliases,
                    "supporting_inventory_ids": inventory_ids,
                    "support_digest": capsule["support_digest"],
                    "source_node_ids": [capsule["node_id"]],
                }
            )
            keys_in_use.add(category_key)
        categories.sort(key=_category_sort_key)
        covered = [
            inventory_id
            for category in categories
            for inventory_id in category["supporting_inventory_ids"]
        ]
        if len(covered) != len(set(covered)) or set(covered) != set(self._inventory_by_id):
            raise HierarchicalConsolidationError(
                "final dictionary does not cover every inventory item exactly once"
            )
        dictionary_without_hash = {
            "dictionary_version": 1,
            "root_input_sha256": str(root_result["root_input_sha256"]),
            "root_output_sha256": str(root_result["root_output_sha256"]),
            "root_call_status": "validated",
            "final_audit_status": "complete",
            "agent_type": self._run_context["agent_type"],
            "agent_type_id": self._run_context["agent_type_id"],
            "normalized_agent_type": self._run_context["normalized_agent_type"],
            "status": "frozen",
            "categories": categories,
        }
        dictionary = {
            **dictionary_without_hash,
            "dictionary_sha256": canonical_sha256(dictionary_without_hash),
        }
        assert self._store is not None
        self._store.save(
            "dictionary-v001",
            {
                "kind": "dictionary",
                "stage": "freeze",
                "dictionary_version": 1,
                "input_sha256": str(root_result["root_output_sha256"]),
                "output": deepcopy(dictionary),
                "status": "complete",
            },
        )
        return dictionary

    def _inventory_mapping(
        self,
        dictionary: Mapping[str, Any],
    ) -> dict[str, str]:
        mapped: dict[str, str] = {}
        for category in dictionary.get("categories", []) or []:
            category_id = str(category["category_id"])
            for inventory_id in category["supporting_inventory_ids"]:
                previous = mapped.setdefault(str(inventory_id), category_id)
                if previous != category_id:
                    raise HierarchicalConsolidationError(
                        "one inventory item maps to multiple final categories"
                    )
        if set(mapped) != set(self._inventory_by_id):
            raise HierarchicalConsolidationError(
                "lineage-derived mapping does not cover every inventory item"
            )
        return mapped

    def _checkpoint_final_mapping(
        self,
        dictionary: Mapping[str, Any],
        inventory_mapping: Mapping[str, str],
    ) -> None:
        assert self._store is not None
        output = {
            "dictionary_sha256": dictionary["dictionary_sha256"],
            "inventory_mappings": {
                inventory_id: category_id
                for inventory_id, category_id in sorted(inventory_mapping.items())
            },
            "unresolved_inventory_ids": [],
        }
        self._store.save(
            "level-final-mapping",
            {
                "kind": "level",
                "stage": "lineage_mapping",
                "hierarchy_level": 0,
                "input_sha256": canonical_sha256(
                    {
                        "dictionary_sha256": dictionary["dictionary_sha256"],
                        "inventory_ids": sorted(inventory_mapping),
                    }
                ),
                "input_item_count": len(inventory_mapping),
                "bundle_count": 0,
                "validated_bundle_count": 0,
                "terminal_bundle_failure_count": 0,
                "output_item_count": len(inventory_mapping),
                "output_sha256": canonical_sha256(output),
                "output": output,
                "runtime_policy": self.policy.compatibility_snapshot(),
                "status": "complete",
            },
        )

    def _pack_success_result(
        self,
        valid_signals: list[dict[str, Any]],
        inventory: list[dict[str, Any]],
        dictionary: dict[str, Any],
        inventory_mapping: Mapping[str, str],
    ) -> dict[str, Any]:
        category_by_id = {
            str(item["category_id"]): item for item in dictionary["categories"]
        }
        signal_to_inventory = {
            row["signal_id"]: row["inventory_id"] for row in self._membership
        }
        signal_mappings: list[dict[str, Any]] = []
        compatibility_mappings: list[dict[str, Any]] = []
        for signal in valid_signals:
            signal_id = str(signal["signal_id"])
            inventory_id = signal_to_inventory[signal_id]
            category_id = inventory_mapping[inventory_id]
            mapping_digest = canonical_sha256(
                {
                    "algorithm": MAPPING_IDENTITY_VERSION,
                    "signal_id": signal_id,
                    "inventory_id": inventory_id,
                    "category_id": category_id,
                    "dictionary_version": 1,
                }
            )
            mapping_id = displayed_id("MAP", mapping_digest)
            self._digest_registry.register(mapping_id, mapping_digest)
            signal_mappings.append(
                {
                    "mapping_id": mapping_id,
                    "mapping_sha256": mapping_digest,
                    "signal_id": signal_id,
                    "inventory_id": inventory_id,
                    "category_ids": [category_id],
                    "dictionary_version": 1,
                }
            )
            compatibility_mappings.append(
                {
                    "signal_id": signal_id,
                    "inventory_id": inventory_id,
                    "category_id": category_id,
                    "highlevel_key": category_by_id[category_id]["category_key"],
                    "confidence": "high",
                    "rationale": "Deterministic final hierarchy lineage.",
                    "dictionary_version": 1,
                }
            )
        signal_mappings.sort(key=lambda row: row["signal_id"])
        compatibility_mappings.sort(
            key=lambda row: (row["signal_id"], row["category_id"])
        )
        mapped_signal_ids = {row["signal_id"] for row in signal_mappings}
        valid_signal_ids = {str(row["signal_id"]) for row in valid_signals}
        if mapped_signal_ids != valid_signal_ids:
            raise HierarchicalConsolidationError(
                "final mapping audit found silent signal loss"
            )
        categories = [
            {
                **deepcopy(category),
                "highlevel_id": category["category_id"],
                "highlevel_sha256": category["category_sha256"],
                "highlevel_key": category["category_key"],
                "highlevel_label": category["label"],
            }
            for category in dictionary["categories"]
        ]
        checkpoints = self._store.records() if self._store is not None else []
        attempt_events, raw_responses = self._checkpoint_attempt_evidence(
            checkpoints
        )
        return {
            "ok": True,
            "status": "complete",
            "classification_dictionary": dictionary,
            "dictionary": dictionary,
            "categories": categories,
            "mappings": compatibility_mappings,
            "signal_mappings": signal_mappings,
            "inventory": deepcopy(inventory),
            "inventory_membership": deepcopy(self._membership),
            "terminal_failures": sorted(
                self._terminal_failures,
                key=lambda row: (
                    str(row.get("signal_id", "")),
                    str(row.get("stage", "")),
                ),
            ),
            "attempt_events": attempt_events,
            "raw_responses": raw_responses,
            "checkpoints": checkpoints,
            "coverage_audit": {
                "signal_count": len(valid_signals)
                + sum(
                    row.get("stage") == "atomic_gate"
                    for row in self._terminal_failures
                ),
                "valid_signal_count": len(valid_signals),
                "mapped_signal_count": len(mapped_signal_ids),
                "uncovered_signal_count": 0,
                "terminal_failure_count": len(self._terminal_failures),
                "inventory_count": len(inventory),
                "inventory_support_count": sum(
                    row["support_count"] for row in inventory
                ),
            },
            "error": "",
        }

    def _pack_terminal_result(
        self,
        valid_signals: list[dict[str, Any]],
        inventory: list[dict[str, Any]],
        *,
        reason: str,
        reason_code: str,
        bundle_id: str = "",
        actual_provider_calls: int = 0,
    ) -> dict[str, Any]:
        inventory_for_signal = {
            row["signal_id"]: row["inventory_id"] for row in self._membership
        }
        terminal_ids = {
            str(row.get("signal_id") or "") for row in self._terminal_failures
        }
        for signal in valid_signals:
            signal_id = str(signal["signal_id"])
            if signal_id in terminal_ids:
                continue
            self._terminal_failures.append(
                {
                    "signal_id": signal_id,
                    "inventory_id": inventory_for_signal.get(signal_id, ""),
                    "stage": "broad_consolidation",
                    "reason_code": reason_code,
                    "reason": reason,
                }
            )
        failure_code, recoverable = {
            "response_invalid": ("consolidation_response_invalid", True),
            "provider_unavailable": (
                "consolidation_provider_unavailable",
                True,
            ),
            "context_replan": ("consolidation_context_replan", True),
            "semantic_embedding_provider_unavailable": (
                "semantic_embedding_provider_unavailable",
                True,
            ),
            "semantic_embedding_response_invalid": (
                "semantic_embedding_response_invalid",
                True,
            ),
            "semantic_embedding_checkpoint_corrupt": (
                "semantic_embedding_checkpoint_corrupt",
                False,
            ),
            "semantic_workspace_capacity": ("semantic_workspace_capacity", True),
            "semantic_workspace_storage": ("semantic_workspace_storage", True),
            "non_convergent_frontier": (
                "consolidation_nonconvergent",
                False,
            ),
        }.get(reason_code, ("consolidation_nonconvergent", False))
        user_message = (
            f"Theme grouping paused for {self._run_context['agent_type']}."
            if recoverable
            else f"Theme grouping stopped for {self._run_context['agent_type']}."
        )
        failure = {
            "code": failure_code,
            "phase": "consolidation",
            "recoverable": recoverable,
            "user_message": user_message,
            "technical_detail": reason_code,
            "agent_type_id": self._run_context["agent_type_id"],
            "bundle_id": str(bundle_id or ""),
            "actual_provider_calls": max(0, int(actual_provider_calls or 0)),
        }
        checkpoints = self._store.records() if self._store is not None else []
        attempt_events, raw_responses = self._checkpoint_attempt_evidence(
            checkpoints
        )
        return {
            "ok": False,
            "status": "agent_type_failed",
            "classification_dictionary": None,
            "dictionary": None,
            "categories": [],
            "mappings": [],
            "signal_mappings": [],
            "inventory": deepcopy(inventory),
            "inventory_membership": deepcopy(self._membership),
            "terminal_failures": sorted(
                self._terminal_failures,
                key=lambda row: (
                    str(row.get("signal_id", "")),
                    str(row.get("stage", "")),
                ),
            ),
            "attempt_events": attempt_events,
            "raw_responses": raw_responses,
            "checkpoints": checkpoints,
            "coverage_audit": {
                "signal_count": len(valid_signals)
                + sum(
                    row.get("stage") == "atomic_gate"
                    for row in self._terminal_failures
                ),
                "valid_signal_count": len(valid_signals),
                "mapped_signal_count": 0,
                "uncovered_signal_count": len(valid_signals),
                "terminal_failure_count": len(self._terminal_failures),
                "inventory_count": len(inventory),
                "inventory_support_count": sum(
                    row["support_count"] for row in inventory
                ),
            },
            "error": reason,
            "failure": failure,
        }

    def _checkpoint_attempt_evidence(
        self,
        checkpoints: Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Reconstruct complete attempt history, including work from prior runs."""

        manifests = {
            str(record.get("manifest", {}).get("bundle_id") or ""): dict(
                record.get("manifest") or {}
            )
            for record in checkpoints
            if record.get("kind") == "bundle"
            and isinstance(record.get("manifest"), Mapping)
        }
        attempt_records = sorted(
            (
                dict(record)
                for record in checkpoints
                if record.get("kind") == "raw_response"
            ),
            key=lambda record: (
                int((manifests.get(str(record.get("bundle_id") or "")) or {}).get("level") or 0),
                str(record.get("bundle_id") or ""),
                int(record.get("retry_cycle") or 1),
                int(record.get("attempt_index") or 0),
            ),
        )
        events: list[dict[str, Any]] = []
        raw_responses: list[dict[str, Any]] = []
        for record in attempt_records:
            bundle_id = str(record.get("bundle_id") or "")
            manifest = manifests.get(bundle_id) or {}
            status = str(record.get("status") or "")
            attempt_index = int(record.get("attempt_index") or 0)
            ok = status == "validated"
            events.append(
                {
                    "agent_type_id": self._run_context["agent_type_id"],
                    "phase": "high_level_consolidation",
                    "hierarchy_stage": str(record.get("stage") or manifest.get("stage") or ""),
                    "hierarchy_level": int(manifest.get("level") or 0),
                    "bundle_id": bundle_id,
                    "retry_cycle": int(record.get("retry_cycle") or 1),
                    "attempt_index": attempt_index,
                    "attempt_total": self.policy.max_bundle_attempts,
                    "input_item_count": int(manifest.get("input_item_count") or 0),
                    "input_token_count": int(
                        record.get("total_rendered_input_token_count")
                        or record.get("input_token_count")
                        or 0
                    ),
                    "base_input_token_count": int(
                        record.get("base_input_token_count")
                        or manifest.get("base_input_token_count")
                        or manifest.get("input_token_count")
                        or 0
                    ),
                    "repair_input_token_count": int(
                        record.get("repair_input_token_count") or 0
                    ),
                    "total_rendered_input_token_count": int(
                        record.get("total_rendered_input_token_count")
                        or record.get("input_token_count")
                        or 0
                    ),
                    "input_token_limit": self.policy.input_token_limit,
                    "tokenizer_version": self.policy.tokenizer_version,
                    "status": (
                        "ok"
                        if ok
                        else (
                            "retry"
                            if attempt_index < self.policy.max_bundle_attempts
                            else "failed"
                        )
                    ),
                    "error": (
                        "provider_unavailable"
                        if status == "provider_failed"
                        else str(record.get("validation_error") or "")
                    ),
                }
            )
            if "raw_response" in record:
                raw_responses.append(
                    {
                        key: deepcopy(value)
                        for key, value in record.items()
                        if key
                        not in {
                            "kind",
                            "stage",
                            "input_sha256",
                            "policy_sha256",
                            "status",
                        }
                    }
                )
        return events, raw_responses


_REMOVED_POLICY_FIELDS = {
    "max_level_items",
    "discovery_fan_in",
    "reduction_fan_in",
    "crosscheck_fan_in",
    "mapping_fan_in",
    "dictionary_shard_fan_in",
    "max_residual_rounds",
    "max_reconciliation_levels",
    "max_root_retries",
    "max_input_tokens",
    "category_label_chars",
    "category_definition_chars",
    "representative_label_chars",
    "rationale_chars",
    "blocking_policy_version",
}


def policy_from_options(options: Mapping[str, Any] | None) -> HierarchicalPolicy:
    source = dict(options or {})
    if callable(source.get("highlevel_consolidator")):
        raise ValueError(
            "highlevel_consolidator was removed from v3 consolidation; "
            "use hierarchical_llm with the broad groups contract"
        )
    values = dict(source.get("hierarchical_policy") or {})
    removed = set(values) & _REMOVED_POLICY_FIELDS
    removed.update(
        name.removeprefix("hierarchical_")
        for name in source
        if name.startswith("hierarchical_")
        and name.removeprefix("hierarchical_") in _REMOVED_POLICY_FIELDS
    )
    if removed:
        raise ValueError(
            "removed hierarchical policy fields are not supported by the broad "
            f"pyramid: {sorted(removed)!r}"
        )
    aliases = {
        "input_token_limit": "input_token_limit",
        "max_bundle_attempts": "max_bundle_attempts",
        "representative_labels": "representative_labels",
        "example_signal_ids": "example_signal_ids",
        "concurrency": "concurrency",
        "normalization_version": "normalization_version",
        "prompt_version": "prompt_version",
        "tokenizer_version": "tokenizer_version",
        "wire_schema_version": "wire_schema_version",
        "model_policy_version": "model_policy_version",
        "identity_version": "identity_version",
    }
    for option_name, policy_name in aliases.items():
        prefixed = f"hierarchical_{option_name}"
        if prefixed in source and policy_name not in values:
            values[policy_name] = source[prefixed]
    if "concurrency" not in values and "concurrent_requests" in source:
        values["concurrency"] = source["concurrent_requests"]
    if "model_policy_version" not in values:
        raw_configuration = source.get("llm_configuration")
        if isinstance(raw_configuration, Mapping):
            semantic_configuration = {
                str(key): deepcopy(value)
                for key, value in raw_configuration.items()
                if str(key) not in {
                    "concurrent_requests",
                    "timeout",
                    "api_key_status",
                }
            }
        else:
            semantic_configuration = raw_configuration
        configured_model = {
            "llm_configuration": semantic_configuration,
            "request_kwargs": source.get("request_kwargs"),
        }
        if any(value is not None for value in configured_model.values()):
            values["model_policy_version"] = (
                f"configured_model::{canonical_sha256(configured_model)}"
            )
    from ..labelling_codebook import codebook_from_options
    book = codebook_from_options(source)
    if book:
        values["wire_schema_version"] = WIRE_SCHEMA_VERSION + 1
        values["prompt_version"] = f"source_aware.v1::{book.sha256}"
    allowed = set(HierarchicalPolicy.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown hierarchical policy fields: {sorted(unknown)!r}")
    return HierarchicalPolicy(**values)


def _stage_instructions(stage: str) -> str:
    del stage
    return (
        "Group the supplied items by their primary analytical meaning. Each item "
        "may already summarize several detailed labels, so compare its label, "
        "definition, and representative_labels together. support_count indicates "
        "frequency, not semantic similarity.\n\n"
        "MERGING RULES\n"
        "- Merge synonyms, paraphrases, examples of the same issue, and specific "
        "forms of the same broader analytical concept.\n"
        "- Choose the broadest standard category that accurately represents every "
        "item in the group.\n"
        "- Do not keep items separate only because they differ by agent, location, "
        "severity, timing, polarity, or specific example.\n"
        "- Keep different analytical functions separate: conditions, actions, "
        "instructions, resources, and behavioral tendencies are distinct unless "
        "the supplied meaning supports one shared category.\n"
        "- Do not merge items merely because they occur in the same scenario. Use "
        "a singleton only when no defensible shared category applies.\n\n"
        "PREFERRED STANDARD LABELS\n"
        "Use these exact labels when they fit: Economic Issues; Mobility Issues; "
        "Environmental Hazard Concerns; Health Issues; Housing Issues; Household "
        "Responsibilities; Information and Communication; Emergency Preparedness; "
        "Evacuation Guidance; Evacuation Actions; Threat Status; Recovery Status; "
        "Recovery Support; Resource Access; Institutional Response; Social Support; "
        "Safety Concerns; Personality Traits; Behavioral Tendencies. Create another "
        "standard label only when none fits.\n\n"
        "LABEL STYLE\n"
        "Use a short Title Case noun phrase, normally two to four words, describing "
        "one reusable analytical dimension. Prefer consistent endings such as "
        "Issues, Concerns, Status, Actions, Guidance, Support, or Tendencies. Avoid "
        "vague catch-alls and long labels made from lists joined by commas, slashes, "
        "and/or. Write one concise definition stating what the category includes.\n\n"
        "NAMING EXAMPLES\n"
        "- low income + financial hardship -> Economic Issues\n"
        "- no vehicle + limited movement -> Mobility Issues\n"
        "- fire danger + smoke risk -> Environmental Hazard Concerns\n\n"
        "Place every item_ref in exactly one group. Do not invent, duplicate, or "
        "omit references. Return groups as a titled fields/rows table with fields "
        f"{GROUP_FIELDS!r}."
    )


def _stage_prompt(
    stage: str,
    wire: Mapping[str, Any],
    *,
    validation_feedback: str = "",
) -> tuple[str, str]:
    contract = {"groups": _table(GROUP_FIELDS, [])}
    instructions = _stage_instructions(stage)
    if "fixed" in wire.get("items", {}).get("fields", []):
        instructions = instructions.split("PREFERRED STANDARD LABELS")[0] + (
            "Preserve each fixed row's label and definition. Attach suitable free rows to one fixed row, "
            "keep system_only rows alone, and form new groups for other concepts. "
            "Cover each item_ref exactly once."
        )
    prompt = (
        f"TASK\n{instructions}\n\n"
        "OUTPUT JSON CONTRACT\n"
        "Return exactly this object shape and populate its rows. Keep every shown "
        "top-level key even when its rows are empty. Do not add any other keys.\n"
        + json.dumps(contract, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n\nREQUEST JSON\n"
        + json.dumps(wire, ensure_ascii=False, indent=2, allow_nan=False)
    )
    if validation_feedback:
        prompt += (
            "\n\nGENERATED REPAIR FEEDBACK\n"
            + str(validation_feedback)
            + "\nCorrect only these validator-reported issues while following the "
            "same base request exactly."
        )
    return prompt, _SHARED_SYSTEM_MESSAGE


def _request_token_count(
    stage: str,
    wire: Mapping[str, Any],
    *,
    validation_feedback: str = "",
) -> int:
    prompt, system = _stage_prompt(
        stage,
        wire,
        validation_feedback=validation_feedback,
    )
    return _rendered_token_count(system + "\n\n" + prompt)


def _request_token_counts(
    stage: str,
    wire: Mapping[str, Any],
    *,
    validation_feedback: str = "",
) -> dict[str, int]:
    """Return base, generated-repair, and actual rendered token counts."""

    base = _request_token_count(stage, wire)
    total = _request_token_count(
        stage,
        wire,
        validation_feedback=validation_feedback,
    )
    return {
        "base_input_token_count": base,
        "repair_input_token_count": max(0, total - base),
        "total_rendered_input_token_count": total,
    }


def _repair_feedback(issues: Sequence[ValidationIssue | Mapping[str, Any]]) -> str:
    """Render only decoder-created issue records, without a length cap."""

    lines: list[str] = []
    for raw in issues:
        issue = (
            raw
            if isinstance(raw, ValidationIssue)
            else ValidationIssue(
                code=str(raw.get("code") or "response_shape"),
                location=str(raw.get("location") or "response"),
                detail=str(
                    raw.get("detail")
                    or "must match the declared output contract."
                ),
            )
        )
        lines.append(f"- [{issue.code}] {issue.prompt_text()}")
    return "\n".join(lines)


def _implementation_compatibility_payload() -> dict[str, Any]:
    return {
        "processing_design": PROCESSING_DESIGN_VERSION,
        "lineage_contract_version": LINEAGE_CONTRACT_VERSION,
        "node_identity_version": NODE_IDENTITY_VERSION,
        "wire_schema_version": WIRE_SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "tokenizer_version": TOKENIZER_ALGORITHM_VERSION,
        "input_token_limit": CONSOLIDATION_INPUT_TOKEN_LIMIT,
        "token_boundary": "strictly_less_than",
        "base_token_accounting": "system_task_contract_request_only",
        "repair_token_accounting": "generated_validator_feedback_exempt_unbounded",
        "total_rendered_tokens": "recorded_provider_diagnostic_only",
        "batch_order": "semantic_order_greedy_prefix",
        "context_replan": "deterministic_exact_coverage_bisection",
        "retry_cycles": "three_submitted_provider_calls_per_explicit_continue_cycle",
        "checkpoint_acceptance": "validated_bundle_and_successful_scope_stage_only",
        "semantic_operation": "broad_exact_coverage_groups_only",
        "semantic_similarity_merge": semantic_policy_compatibility_payload(),
        "pyramid_level_order": [
            "deterministic_exact_merge",
            "qwen_semantic_similarity_merge",
            "broad_llm_merge",
        ],
        "finalization": "one_complete_frontier_check_then_freeze",
        "mapping": "deterministic_lineage_only",
        "system_message": _SHARED_SYSTEM_MESSAGE,
        "stage_instructions": {
            "initial": _stage_instructions("initial"),
            "level": _stage_instructions("level"),
            "final": _stage_instructions("final"),
        },
        "base_prompt_sections": ["TASK", "OUTPUT JSON CONTRACT", "REQUEST JSON"],
        "repair_prompt_section": "GENERATED REPAIR FEEDBACK",
        "group_fields": GROUP_FIELDS,
        "strict_decoder_issues": [
            "row_shape",
            "fields_mismatch",
            "unknown_ref",
            "duplicate_ref",
            "coverage_mismatch",
        ],
    }


__all__ = [
    "CATEGORY_IDENTITY_VERSION",
    "CONSOLIDATION_INPUT_TOKEN_LIMIT",
    "DigestRegistry",
    "GROUP_FIELDS",
    "HierarchicalConsolidationError",
    "HierarchicalMapReduceConsolidator",
    "HierarchicalPolicy",
    "HierarchyCheckpointStore",
    "INVENTORY_IDENTITY_VERSION",
    "ITEM_FIELDS",
    "NODE_IDENTITY_VERSION",
    "LINEAGE_CONTRACT_VERSION",
    "NORMALIZATION_ALGORITHM_VERSION",
    "PROCESSING_DESIGN_VERSION",
    "PROMPT_VERSION",
    "RootUnreachable",
    "TOKENIZER_ALGORITHM_VERSION",
    "WIRE_SCHEMA_VERSION",
    "canonical_sha256",
    "policy_from_options",
    "strict_comparison_key",
]
