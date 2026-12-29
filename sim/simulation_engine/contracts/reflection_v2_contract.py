"""Simulation-owned runtime helpers for the vendored Reflection v2 contract."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from typing import Any, Mapping

from jsonschema import Draft202012Validator


REFLECTION_INPUT_SCHEMA_VERSION = "reflection_signals.v2"
REFLECTION_ENVELOPE_SCHEMA_VERSION = "simulation_reflection_decision.v2"
REFLECTION_COLLECTOR_SCHEMA_VERSION = "simulation_reflection_collector.v2"
REFLECTION_CAPTURE_SCHEMA_VERSION = "simulation_reflection_capture.v2"

_CONTRACT_DIR = Path(__file__).resolve().parent / "reflection_signals_v2"
_REVISION_FILES = (
    "reflection_signals.v2.schema.json",
    "simulation_reflection_signals.v2.schema.json",
    "simulation_reflection_decision.v2.schema.json",
    "simulation_reflection_capture.v2.schema.json",
    "evidence_families.v2.json",
)
_EVIDENCE_ALIAS = re.compile(r"^(?:L|M|V|P|SURR)[1-9][0-9]*$")
_CREDENTIAL_TEXT = re.compile(
    r"(?i)(?:\bauthorization\b\s*[:=]\s*(?:bearer\s+)?"
    r"(?!\[REDACTED\])[^\s,;]+"
    r"|\b(?:api[_-]?key|client[_-]?secret|credential|password|"
    r"private[_-]?key|access[_-]?token|refresh[_-]?token)\b"
    r"\s*[:=]\s*(?!\[REDACTED\])[^\s,;]+"
    r"|\bbearer\s+[A-Za-z0-9._~+/=-]+)"
)


class ReflectionV2ContractError(ValueError):
    """Raised with stable path-aware producer contract failures."""

    def __init__(self, errors: list[dict[str, str]]):
        self.errors = deepcopy(errors)
        first = self.errors[0] if self.errors else {
            "code": "invalid_contract",
            "path": "$",
            "message": "Reflection v2 contract validation failed",
        }
        super().__init__(
            f"{first['code']} at {first['path']}: {first['message']}"
        )


def _error(code: str, path: str, message: str) -> dict[str, str]:
    return {
        "code": code,
        "path": path,
        "message": " ".join(str(message).split())[:512],
    }


def _raise(code: str, path: str, message: str) -> None:
    raise ReflectionV2ContractError([_error(code, path, message)])


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        )
    except (TypeError, ValueError) as exc:
        _raise("non_json_value", "$", "value must be finite canonical JSON")
        raise AssertionError from exc


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        _raise("non_json_value", "$", "value must be finite canonical JSON")
        raise AssertionError from exc


def canonical_json_sha256(value: Any) -> str:
    """Return the lowercase SHA-256 digest of canonical JSON bytes."""

    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


@lru_cache(maxsize=1)
def _contract_data() -> dict[str, Any]:
    parsed = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in _CONTRACT_DIR.glob("*.json")
    }
    missing = {
        "contract_manifest.v2.json",
        *_REVISION_FILES,
    } - set(parsed)
    if missing:
        raise RuntimeError(
            "Vendored Reflection v2 contract is incomplete: "
            + ", ".join(sorted(missing))
        )
    manifest = parsed["contract_manifest.v2.json"]
    file_digests = {
        name: "sha256:" + canonical_json_sha256(parsed[name])
        for name in _REVISION_FILES
    }
    if manifest.get("files") != file_digests:
        raise RuntimeError("Vendored Reflection v2 manifest file digests are stale")
    revision_basis = (
        REFLECTION_INPUT_SCHEMA_VERSION.encode("utf-8")
        + b"\0"
        + b"\0".join(_canonical_bytes(parsed[name]) for name in _REVISION_FILES)
    )
    revision = "sha256:" + hashlib.sha256(revision_basis).hexdigest()
    if manifest.get("contract_revision") != revision:
        raise RuntimeError("Vendored Reflection v2 combined revision is stale")
    if manifest.get("current_simulation_producer_revision") != revision:
        raise RuntimeError("Vendored current Simulation producer revision is stale")
    registry = parsed["evidence_families.v2.json"]
    prefixes = [
        str(item.get("prefix"))
        for item in registry.get("families", [])
        if isinstance(item, Mapping)
    ]
    if prefixes != ["M", "L", "V", "P", "SURR"]:
        raise RuntimeError("Vendored evidence-family registry is not exhaustive")
    return parsed


def load_vendored_contract_manifest() -> dict[str, Any]:
    """Verify the vendor and return a detached manifest copy."""

    return _json_copy(_contract_data()["contract_manifest.v2.json"])


def load_vendored_evidence_registry() -> dict[str, Any]:
    return _json_copy(_contract_data()["evidence_families.v2.json"])


def evidence_alias_pattern() -> re.Pattern[str]:
    aliases = [
        f"(?:{item['alias_pattern'][1:-1]})"
        for item in load_vendored_evidence_registry()["families"]
    ]
    return re.compile("^(?:" + "|".join(aliases) + ")$")


def normalize_answer_slot_text(text: Any) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("authored item text must be a non-empty string")
    normalized = unicodedata.normalize("NFKC", text)
    return " ".join(normalized.split()).casefold()


def _answer_slot_basis(
    text: Any,
    source_occurrence: int,
    authored_subitem_ordinal: int,
    kind: str,
) -> list[Any]:
    if (
        isinstance(source_occurrence, bool)
        or not isinstance(source_occurrence, int)
        or source_occurrence < 1
    ):
        raise ValueError("source_occurrence must be a positive integer")
    if (
        isinstance(authored_subitem_ordinal, bool)
        or not isinstance(authored_subitem_ordinal, int)
        or authored_subitem_ordinal < 1
    ):
        raise ValueError("authored_subitem_ordinal must be a positive integer")
    normalized_kind = str(kind or "").strip().casefold()
    if normalized_kind not in {"question", "task"}:
        raise ValueError("kind must be 'question' or 'task'")
    return [
        "answer_slot.v1",
        normalize_answer_slot_text(text),
        source_occurrence,
        authored_subitem_ordinal,
        normalized_kind,
    ]


def build_answer_slot_id(
    text: Any,
    source_occurrence: int,
    authored_subitem_ordinal: int,
    kind: str,
) -> str:
    digest = canonical_json_sha256(
        _answer_slot_basis(
            text,
            source_occurrence,
            authored_subitem_ordinal,
            kind,
        )
    )
    return "slot_" + digest[:24]


def build_answer_slot_basis(
    *,
    authored_item_id: str,
    text: str,
    source_occurrence: int,
    authored_subitem_ordinal: int,
    kind: str,
    include_text: bool = False,
) -> dict[str, Any]:
    if not re.fullmatch(r"A[1-9][0-9]*", str(authored_item_id or "")):
        raise ValueError("authored_item_id must use A1..AN format")
    normalized_text = normalize_answer_slot_text(text)
    basis_digest = canonical_json_sha256(
        _answer_slot_basis(
            text,
            source_occurrence,
            authored_subitem_ordinal,
            kind,
        )
    )
    record: dict[str, Any] = {
        "algorithm": "answer_slot.v1",
        "authored_item_id": authored_item_id,
        "authored_text_sha256": hashlib.sha256(
            normalized_text.encode("utf-8")
        ).hexdigest(),
        "basis_sha256": basis_digest,
        "source_occurrence": source_occurrence,
        "authored_subitem_ordinal": authored_subitem_ordinal,
        "kind": str(kind).strip().casefold(),
    }
    if include_text:
        record["text"] = text
    return record


def _schema_errors(schema_name: str, value: Any) -> list[dict[str, str]]:
    schema = _contract_data()[schema_name]
    validator = Draft202012Validator(schema)
    errors: list[dict[str, str]] = []
    for item in sorted(validator.iter_errors(value), key=lambda error: list(error.path)):
        path = "$" + "".join(
            f"[{part}]" if isinstance(part, int) else f".{part}"
            for part in item.absolute_path
        )
        errors.append(_error("schema_validation_error", path, item.message))
    return errors



def _stages(chain_length: int) -> list[str]:
    if chain_length == 0:
        return []
    if chain_length == 1:
        return ["decision"]
    return ["framing", *(["narrowing"] * (chain_length - 2)), "decision"]


def _validate_outcome_contract(
    task: Mapping[str, Any],
    path: str,
) -> dict[str, str]:
    contract = task["outcome_contract"]
    options = contract["options"]
    keys = [option["key"] for option in options]
    labels = [option["label"] for option in options]
    if len(keys) != len(set(keys)) or len(labels) != len(set(labels)):
        _raise(
            "duplicate_outcome_option",
            path + ".outcome_contract.options",
            "outcome option keys and labels must be unique",
        )
    for index, key in enumerate(keys):
        if _EVIDENCE_ALIAS.fullmatch(key) or key in {"M", "L", "V", "P", "SURR"}:
            _raise(
                "invalid_outcome_key",
                f"{path}.outcome_contract.options[{index}].key",
                "outcome keys must not collide with evidence aliases",
            )
    if contract["mode"] == "open_response" and options != [
        {"key": "OPEN_RESPONSE", "label": "Open response"}
    ]:
        _raise(
            "invalid_open_response_contract",
            path + ".outcome_contract",
            "open_response must use the fixed OPEN_RESPONSE option",
        )
    digest = canonical_json_sha256(contract)
    if task.get("outcome_contract_sha256") != digest:
        _raise(
            "outcome_contract_digest_mismatch",
            path + ".outcome_contract_sha256",
            "outcome contract digest does not match canonical contract JSON",
        )
    return {option["key"]: option["label"] for option in options}


def _catalogue_aliases(
    decision: Mapping[str, Any],
    task: Mapping[str, Any],
    path: str,
) -> dict[str, Mapping[str, Any]]:
    locations = (
        ("memory_view", "memory_id", "M", decision.get("memory_view", [])),
        ("answer_ledger", "ledger_id", "L", task.get("answer_ledger", [])),
        ("profile_facts", "fact_id", "V", task.get("profile_facts", [])),
        ("pathways", "evidence_id", "P", task.get("pathways", [])),
        ("surroundings", "surrounding_id", "SURR", decision.get("surroundings", [])),
    )
    aliases: dict[str, Mapping[str, Any]] = {}
    for label, field, prefix, records in locations:
        for index, record in enumerate(records):
            alias = str(record.get(field) or "")
            if not re.fullmatch(rf"{prefix}[1-9][0-9]*", alias):
                _raise(
                    "invalid_catalogue_alias",
                    f"{path}.{label}[{index}].{field}",
                    f"{field} must use the {prefix}1..N format",
                )
            if alias in aliases:
                _raise(
                    "ambiguous_evidence_alias",
                    f"{path}.{label}[{index}].{field}",
                    "local evidence aliases must be unique across catalogues",
                )
            aliases[alias] = record
    return aliases


def _validate_task_semantics(
    decision: Mapping[str, Any],
    task: Mapping[str, Any],
    task_index: int,
    completed_by_id: Mapping[str, Mapping[str, Any]],
    path: str,
) -> None:
    expected_id = f"T{task_index + 1}"
    if task["task_id"] != expected_id or task["task_ordinal"] != task_index + 1:
        _raise(
            "non_contiguous_task_identity",
            path + ".task_id",
            f"task must use {expected_id} with ordinal {task_index + 1}",
        )
    basis = task["answer_slot_basis"]
    if task["answer_slot_id"] != "slot_" + basis["basis_sha256"][:24]:
        _raise(
            "answer_slot_digest_mismatch",
            path + ".answer_slot_id",
            "answer_slot_id must use the first 24 basis digest characters",
        )
    if basis["kind"] != task["kind"]:
        _raise(
            "answer_slot_kind_mismatch",
            path + ".answer_slot_basis.kind",
            "answer slot basis kind must match task kind",
        )
    allowed_outcomes = _validate_outcome_contract(task, path)
    aliases = _catalogue_aliases(decision, task, path)
    for record in task.get("profile_facts", []):
        if record["profile_fingerprint"] != task.get("profile_fingerprint"):
            _raise(
                "profile_fingerprint_mismatch",
                path + ".profile_facts",
                "every V record must repeat the task profile fingerprint",
            )
    for record in task.get("pathways", []):
        if record["pathway_package_fingerprint"] != task.get(
            "pathway_package_fingerprint"
        ):
            _raise(
                "pathway_fingerprint_mismatch",
                path + ".pathways",
                "every P record must repeat the task pathway package fingerprint",
            )

    if task["status"] == "failed":
        return
    answer = task["answer"]
    if allowed_outcomes.get(answer["key"]) != answer["label"]:
        _raise(
            "outcome_not_allowed",
            path + ".answer",
            "answer key and label must exactly match one authored outcome option",
        )
    responder = task["responder"]
    if responder["story"] != answer["raw"]:
        _raise(
            "answer_story_mismatch",
            path + ".answer.raw",
            "answer.raw must be byte-equal to responder.story",
        )
    chain = responder["evidence_chain"]
    steps = responder["reasoning_steps"]
    if len(chain) != len(steps):
        _raise(
            "chain_step_length_mismatch",
            path + ".responder",
            "evidence_chain and reasoning_steps must have equal length",
        )
    if len(chain) != len(set(chain)):
        _raise(
            "duplicate_chain_alias",
            path + ".responder.evidence_chain",
            "evidence aliases may appear only once in an answer chain",
        )
    actual_stages: list[str] = []
    for index, (alias, step) in enumerate(zip(chain, steps)):
        if alias not in aliases:
            _raise(
                "unresolved_evidence_alias",
                f"{path}.responder.evidence_chain[{index}]",
                f"evidence alias {alias!r} does not resolve locally",
            )
        if step["evidence_id"] != alias:
            _raise(
                "reasoning_alias_mismatch",
                f"{path}.responder.reasoning_steps[{index}].evidence_id",
                "reasoning evidence_id must match chain order",
            )
        actual_stages.append(step["stage"])
        record = aliases[alias]
        if alias.startswith("L"):
            source_task_id = record["source_task_id"]
            source = completed_by_id.get(source_task_id)
            if (
                source is None
                or int(source["task_ordinal"]) >= int(task["task_ordinal"])
                or record["source_answer_unit_id"]
                != f"{decision['decision_context_id']}::{source_task_id}"
                or record["source_answer_slot_id"] != source["answer_slot_id"]
                or record["answer_key"] != source["answer"]["key"]
                or record["answer_raw"] != source["answer"]["raw"]
            ):
                _raise(
                    "invalid_ledger_source",
                    f"{path}.responder.evidence_chain[{index}]",
                    "L evidence must identify an earlier completed answer exactly",
                )
        if alias.startswith("M") and str(record.get("event_type", "")).casefold() in {
            "self_decision",
            "prior_self_decision",
            "agent_self_decision",
            "decision",
        }:
            required = (
                "source_decision_context_id",
                "source_answer_unit_id",
                "source_task_id",
                "source_answer_slot_id",
                "source_answer_key",
                "decision_point",
                "tick",
            )
            missing = [field for field in required if record.get(field) in (None, "")]
            if missing:
                _raise(
                    "incomplete_prior_self_provenance",
                    f"{path}.responder.evidence_chain[{index}]",
                    "prior-self M is missing: " + ", ".join(missing),
                )
    if actual_stages != _stages(len(chain)):
        _raise(
            "invalid_reasoning_stage_order",
            path + ".responder.reasoning_steps",
            "reasoning stages must follow the exact v2 sequence",
        )


def _validate_surroundings_semantics(
    decision: Mapping[str, Any],
    path: str,
) -> None:
    expected_fingerprint = decision["snapshot_fingerprint"]

    for index, record in enumerate(decision.get("surroundings", [])):
        if record["snapshot_fingerprint"] != expected_fingerprint:
            _raise(
                "snapshot_fingerprint_mismatch",
                (
                    f"{path}.surroundings[{index}]"
                    ".snapshot_fingerprint"
                ),
                (
                    "every SURR record must repeat the decision "
                    "snapshot fingerprint"
                ),
            )


def _validate_decision_semantics(
    decision: Mapping[str, Any],
    path: str,
) -> None:
    combined = canonical_json_sha256(decision["snapshot_identity"])
    if decision["snapshot_fingerprint"] != combined:
        _raise(
            "combined_snapshot_fingerprint_mismatch",
            path + ".snapshot_fingerprint",
            "snapshot fingerprint must hash the two component digests",
        )
    digest = decision["decision_context_basis_sha256"]
    expected_context = (
        f"ctx_dp{decision['decision_point']}_tick{decision['tick']}_{digest[:32]}"
    )
    if decision["decision_context_id"] != expected_context:
        _raise(
            "decision_context_digest_mismatch",
            path + ".decision_context_id",
            "decision context ID must match native coordinates and basis digest",
        )
    _validate_surroundings_semantics(decision, path)
    tasks = decision["tasks"]
    slots: set[str] = set()
    completed_by_id = {
        task["task_id"]: task
        for task in tasks
        if task.get("status") == "completed"
    }
    for index, task in enumerate(tasks):
        slot = task["answer_slot_id"]
        if slot in slots:
            _raise(
                "duplicate_answer_slot_id",
                f"{path}.tasks[{index}].answer_slot_id",
                "answer slots must be unique inside one decision context",
            )
        slots.add(slot)
        _validate_task_semantics(
            decision,
            task,
            index,
            completed_by_id,
            f"{path}.tasks[{index}]",
        )


def validate_reflection_decision_envelope(value: Any) -> dict[str, Any]:
    envelope = _json_copy(value)
    errors = _schema_errors(
        "simulation_reflection_decision.v2.schema.json",
        envelope,
    )
    if errors:
        raise ReflectionV2ContractError(errors)
    manifest = load_vendored_contract_manifest()
    if envelope["contract_revision"] != manifest["current_simulation_producer_revision"]:
        _raise(
            "contract_revision_mismatch",
            "$.contract_revision",
            "envelope revision does not match the current vendored revision",
        )
    agent = envelope["agent"]
    decision = envelope["decision"]
    final_decision = project_envelope_decision_for_payload(decision)
    synthesized = {
        "schema_version": REFLECTION_INPUT_SCHEMA_VERSION,
        "run_id": envelope["run_id"],
        "contract_revision": envelope["contract_revision"],
        "producer": {
            "system": "simulation_engine",
            "schema_version": REFLECTION_COLLECTOR_SCHEMA_VERSION,
        },
        "simulation_context": {
            "grid_state_table": envelope["context_rows"]["grid_state_table"],
            "agent_placement_table": envelope["context_rows"][
                "agent_placement_table"
            ],
            "simulation_tool_call_table": [],
            "docking_protocol_table": [],
            "group_action_table": [],
        },
        "agents": [
            {
                **agent,
                "decisions": [final_decision],
            }
        ],
    }
    final_errors = _schema_errors(
        "simulation_reflection_signals.v2.schema.json",
        synthesized,
    )
    if final_errors:
        raise ReflectionV2ContractError(final_errors)
    if any(
        task.get("profile_fingerprint") not in (None, agent["profile_fingerprint"])
        for task in decision["tasks"]
    ):
        _raise(
            "profile_fingerprint_mismatch",
            "$.decision.tasks",
            "task profile fingerprints must match the envelope Agent",
        )
    if any(
        task.get("pathway_package_fingerprint")
        not in (None, agent["pathway_package_fingerprint"])
        for task in decision["tasks"]
    ):
        _raise(
            "pathway_fingerprint_mismatch",
            "$.decision.tasks",
            "task pathway fingerprints must match the envelope Agent",
        )
    _validate_decision_semantics(decision, "$.decision")
    _assert_safe_export(envelope)
    return envelope


def validate_reflection_capture_payload(value: Any) -> dict[str, Any]:
    """Validate the diagnostic raw-capture artifact structure.

    This deliberately performs structural validation only. A capture artifact
    must remain writable when the vendored manifest or an assembled canonical
    candidate is invalid so the failure is diagnosable.
    """

    payload = _json_copy(value)
    check_reflection_capture_schema(payload)
    return payload


def check_reflection_capture_schema(value: Any) -> None:
    """Schema-check a raw-capture payload the caller already owns.

    Same structural check as validate_reflection_capture_payload, without
    the JSON round-trip copy: the value must already be plain JSON data
    (dict/list/str/int/float/bool/None with string keys). The value is not
    modified and nothing is returned, so no second copy of a large capture
    history is held while it is checked.
    """
    errors = _schema_errors(
        "simulation_reflection_capture.v2.schema.json",
        value,
    )
    if errors:
        raise ReflectionV2ContractError(errors)


def project_envelope_decision_for_payload(value: Any) -> dict[str, Any]:
    """Remove prompt-only fields while preserving envelope semantics."""
    return _project_envelope_decision_view(_json_copy(value))


def _project_envelope_decision_view(value: Any) -> dict[str, Any]:
    """Project collector-owned JSON without modifying the decision or its records."""
    if not isinstance(value, Mapping):
        _raise(
            "invalid_decision_projection",
            "$.decision",
            "decision must be an object",
        )
    decision = dict(value)
    for catalogue in ("memory_view", "surroundings"):
        records = decision.get(catalogue, [])
        if not isinstance(records, list):
            _raise(
                "invalid_decision_projection",
                f"$.decision.{catalogue}",
                f"{catalogue} must be a list",
            )
        decision[catalogue] = [
            {
                key: item
                for key, item in record.items()
                if key != "prompt_text"
            }
            for record in records
        ]
    return decision


def _agent_sort_key(value: Any) -> tuple[str, str]:
    return type(value).__name__, _canonical_bytes(value).decode("utf-8")


def validate_reflection_signals_payload(value: Any) -> dict[str, Any]:
    payload = _json_copy(value)
    check_reflection_signals_payload(payload)
    return payload


def check_reflection_signals_payload(payload: Any) -> None:
    """Check the schema and semantics of already-owned JSON without mutating it."""
    errors = _schema_errors(
        "simulation_reflection_signals.v2.schema.json",
        payload,
    )
    if errors:
        raise ReflectionV2ContractError(errors)
    manifest = load_vendored_contract_manifest()
    if payload["contract_revision"] != manifest["current_simulation_producer_revision"]:
        _raise(
            "contract_revision_mismatch",
            "$.contract_revision",
            "payload revision does not match the current vendored revision",
        )
    seen_contexts: set[str] = set()
    slot_bases: dict[str, str] = {}
    agent_metadata: dict[tuple[str, str], tuple[str, str, str]] = {}
    for agent_index, agent in enumerate(payload["agents"]):
        agent_key = _agent_sort_key(agent["agent_id"])
        metadata = (
            agent["agent_type"],
            agent["profile_fingerprint"],
            agent["pathway_package_fingerprint"],
        )
        previous = agent_metadata.setdefault(agent_key, metadata)
        if previous != metadata:
            _raise(
                "conflicting_agent_metadata",
                f"$.agents[{agent_index}]",
                "one typed Agent identity must have stable metadata",
            )
        for decision_index, decision in enumerate(agent["decisions"]):
            context_id = decision["decision_context_id"]
            if context_id in seen_contexts:
                _raise(
                    "duplicate_decision_context_id",
                    (
                        f"$.agents[{agent_index}].decisions[{decision_index}]"
                        ".decision_context_id"
                    ),
                    "decision_context_id must be globally unique",
                )
            seen_contexts.add(context_id)
            _validate_decision_semantics(
                decision,
                f"$.agents[{agent_index}].decisions[{decision_index}]",
            )
            for task_index, task in enumerate(decision["tasks"]):
                slot = task["answer_slot_id"]
                basis_sha256 = task["answer_slot_basis"]["basis_sha256"]

                old_basis_sha256 = slot_bases.setdefault(slot, basis_sha256)
                if old_basis_sha256 != basis_sha256:
                    _raise(
                        "answer_slot_basis_drift",
                        (
                            f"$.agents[{agent_index}].decisions[{decision_index}]"
                            f".tasks[{task_index}]"
                            ".answer_slot_basis.basis_sha256"
                        ),
                        (
                            "one answer slot must retain its authored basis "
                            "throughout the run"
                        ),
                    )
    _assert_safe_export(payload)


def _assert_safe_export(value: Any, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key)
            normalized = key.casefold().replace("-", "_")
            if normalized in {
                "raw_prompt",
                "raw_response",
                "embedding",
                "embeddings",
                "retrieval",
                "retrieval_score",
                "index_key",
                "api_key",
                "authorization",
                "bearer",
                "client_secret",
                "credentials",
                "credential",
                "password",
                "private_key",
                "secret",
                "access_token",
                "refresh_token",
                "token",
            } or normalized.endswith(("_api_key", "_access_token", "_refresh_token")):
                _raise(
                    "forbidden_reflection_field",
                    f"{path}.{key}",
                    "reflection exports contain a forbidden private field",
                )
            _assert_safe_export(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_safe_export(item, f"{path}[{index}]")
    elif isinstance(value, str) and _CREDENTIAL_TEXT.search(value):
        _raise(
            "credential_pattern_detected",
            path,
            "reflection export text contains credential-shaped content",
        )


__all__ = [
    "REFLECTION_CAPTURE_SCHEMA_VERSION",
    "REFLECTION_COLLECTOR_SCHEMA_VERSION",
    "REFLECTION_ENVELOPE_SCHEMA_VERSION",
    "REFLECTION_INPUT_SCHEMA_VERSION",
    "ReflectionV2ContractError",
    "build_answer_slot_basis",
    "build_answer_slot_id",
    "canonical_json_sha256",
    "evidence_alias_pattern",
    "load_vendored_contract_manifest",
    "load_vendored_evidence_registry",
    "normalize_answer_slot_text",
    "project_envelope_decision_for_payload",
    "check_reflection_capture_schema",
    "check_reflection_signals_payload",
    "validate_reflection_capture_payload",
    "validate_reflection_decision_envelope",
    "validate_reflection_signals_payload",
]
