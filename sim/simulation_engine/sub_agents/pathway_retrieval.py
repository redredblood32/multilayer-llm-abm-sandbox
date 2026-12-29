"""Simulation-owned pathway retrieval for Agent decomposition."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import json
import math
from pathlib import Path
import threading
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
import requests


OPENROUTER_EMBEDDING_PROVIDER = "openrouter"
LOCAL_EMBEDDING_PROVIDER = "local"
OPENROUTER_EMBEDDING_MODEL = "qwen/qwen3-embedding-8b"
OPENROUTER_OPENAI_EMBEDDING_MODEL = "openai/text-embedding-3-large"
OPENAI_INPUT_TOKEN_LIMIT = 8192
OPENAI_REQUEST_TOKEN_LIMIT = 300_000
MODEL_DIMENSIONS = {
    OPENROUTER_EMBEDDING_MODEL: 4096,
    OPENROUTER_OPENAI_EMBEDDING_MODEL: 3072,
}
LOCAL_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
OPENROUTER_EMBEDDING_ENDPOINT = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_TOP_K = 15
DEFAULT_BATCH_SIZE = 200
DEFAULT_TIMEOUT_SECONDS = 120
_OPENROUTER_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "llm API" / "openrouter.json"
)


class PathwayRetrievalError(RuntimeError):
    """Raised when pathway indexing or retrieval cannot complete."""


def normalize_pathway_embeddings(value: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate the portable, credential-free run configuration."""
    if value is None:
        value = {}
    if not isinstance(value, Mapping) or set(value) - {
        "embedding_provider", "model_name", "truncate_dim", "effective_dimensions",
    }:
        raise ValueError("Invalid pathway_embeddings settings")
    provider = value.get("embedding_provider", OPENROUTER_EMBEDDING_PROVIDER)
    model = value.get("model_name", OPENROUTER_EMBEDDING_MODEL)
    if provider != OPENROUTER_EMBEDDING_PROVIDER or not isinstance(model, str) or model not in MODEL_DIMENSIONS:
        raise ValueError("Unsupported OpenRouter pathway embedding model or provider")
    dimensions = value.get("truncate_dim", 0)
    native = MODEL_DIMENSIONS[model]
    if type(dimensions) is not int or not 0 <= dimensions <= native:
        raise ValueError(f"Pathway embedding dimensions must be an integer between 0 and {native}")
    effective = dimensions or native
    supplied = value.get("effective_dimensions", effective)
    if type(supplied) is not int or supplied != effective:
        raise ValueError("Pathway embedding effective_dimensions differs from the selected model and dimensions")
    return {
        "embedding_provider": provider,
        "model_name": model,
        "truncate_dim": dimensions,
        "effective_dimensions": effective,
    }


@dataclass(frozen=True)
class RetrievalQuery:
    """One validated neutral question supplied to embedding retrieval."""

    query_id: str
    domains: tuple[str, ...]
    question: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "domains": list(self.domains),
            "question": self.question,
        }


@dataclass(frozen=True)
class RetrievalHit:
    """One query-to-pathway similarity result."""

    pid: int
    query_id: str
    rank: int
    similarity: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "pid": int(self.pid),
            "query_id": self.query_id,
            "rank": int(self.rank),
            "similarity": float(self.similarity),
        }


@dataclass(frozen=True)
class PathwayRetrievalSettings:
    """Settings that determine encoder and index identity."""

    embedding_provider: str = OPENROUTER_EMBEDDING_PROVIDER
    model_name: str = OPENROUTER_EMBEDDING_MODEL
    device: str = "auto"
    batch_size: int = DEFAULT_BATCH_SIZE
    normalize_embeddings: bool = True
    truncate_dim: int = 0
    top_k: int = DEFAULT_TOP_K
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    expected_dimensions: int = 0

    @classmethod
    def from_run_config(cls, value: Mapping[str, Any] | None) -> "PathwayRetrievalSettings":
        if value is None:
            return cls()
        selected = normalize_pathway_embeddings(value)
        return cls(
            embedding_provider=selected["embedding_provider"],
            model_name=selected["model_name"],
            truncate_dim=selected["truncate_dim"],
            expected_dimensions=selected["effective_dimensions"],
        )

    @property
    def uses_openai_model(self) -> bool:
        return (self.embedding_provider == OPENROUTER_EMBEDDING_PROVIDER
                and self.model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL)

    def normalized(self) -> "PathwayRetrievalSettings":
        provider = str(self.embedding_provider or "").strip().lower()
        if provider not in {
            OPENROUTER_EMBEDDING_PROVIDER,
            LOCAL_EMBEDDING_PROVIDER,
        }:
            raise PathwayRetrievalError(
                "embedding_provider must be 'openrouter' or 'local'"
            )

        raw_model = str(self.model_name or "").strip()
        if provider == OPENROUTER_EMBEDDING_PROVIDER:
            model_name = raw_model or OPENROUTER_EMBEDDING_MODEL
        else:
            model_name = (
                LOCAL_EMBEDDING_MODEL
                if not raw_model or raw_model == OPENROUTER_EMBEDDING_MODEL
                else raw_model
            )

        device = str(self.device or "auto").strip().lower()
        if device not in {"auto", "cpu", "mps", "cuda"}:
            raise PathwayRetrievalError(
                "device must be 'auto', 'cpu', 'mps', or 'cuda'"
            )

        try:
            batch_size = int(self.batch_size)
            truncate_dim = int(self.truncate_dim)
            top_k = int(self.top_k)
            timeout_seconds = int(self.timeout_seconds)
        except (TypeError, ValueError) as exc:
            raise PathwayRetrievalError(
                "Retrieval numeric settings must be integers"
            ) from exc
        if not 1 <= batch_size <= 4096:
            raise PathwayRetrievalError("batch_size must be between 1 and 4096")
        if truncate_dim < 0:
            raise PathwayRetrievalError("truncate_dim cannot be negative")
        if provider == OPENROUTER_EMBEDDING_PROVIDER and model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL:
            if truncate_dim > MODEL_DIMENSIONS[model_name]:
                raise PathwayRetrievalError("OpenAI embedding dimensions exceed the model's native width")
        if type(self.expected_dimensions) is not int or self.expected_dimensions < 0:
            raise PathwayRetrievalError("expected_dimensions must be a non-negative integer")
        if self.expected_dimensions and self.expected_dimensions != (truncate_dim or MODEL_DIMENSIONS.get(model_name)):
            raise PathwayRetrievalError("expected_dimensions differs from the model's selected width")
        if not 1 <= top_k <= DEFAULT_TOP_K:
            raise PathwayRetrievalError(
                f"top_k must be between 1 and {DEFAULT_TOP_K}"
            )
        if timeout_seconds <= 0:
            raise PathwayRetrievalError("timeout_seconds must be positive")

        return PathwayRetrievalSettings(
            embedding_provider=provider,
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            normalize_embeddings=bool(self.normalize_embeddings),
            truncate_dim=truncate_dim,
            top_k=top_k,
            timeout_seconds=timeout_seconds,
            expected_dimensions=self.expected_dimensions,
        )

    def embedding_fingerprint(self) -> str:
        settings = self.normalized()
        return _sha256_json(
            {
                "embedding_provider": settings.embedding_provider,
                "model_name": settings.model_name,
                "device": settings.device,
                "batch_size": settings.batch_size,
                "normalize_embeddings": settings.normalize_embeddings,
                "truncate_dim": settings.truncate_dim,
            }
        )


@dataclass(frozen=True)
class _PathwayIndex:
    index_key: str
    entries: tuple[dict[str, Any], ...]
    embeddings: np.ndarray
    build_number: int


@dataclass
class PathwayRetrievalResult:
    """Retrieved stable pathways and non-secret audit metadata."""

    enumerated_pathways: list[dict[str, Any]] = field(default_factory=list)
    queries: list[RetrievalQuery] = field(default_factory=list)
    hits: list[RetrievalHit] = field(default_factory=list)
    status: str = "retrieved"
    pathspace_count: int = 0
    index_cache_hit: bool = False
    model_cache_hit: bool = False
    pathways_embedded: int = 0
    index_build_count: int = 0
    index_key: str = ""
    used_full_pathspace: bool = False

    def diagnostics(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "queries": [query.as_dict() for query in self.queries],
            "pathspace_count": int(self.pathspace_count),
            "retrieved_count": len(self.enumerated_pathways),
            "index_cache_hit": bool(self.index_cache_hit),
            "model_cache_hit": bool(self.model_cache_hit),
            "pathways_embedded": int(self.pathways_embedded),
            "index_build_count": int(self.index_build_count),
            "index_key": self.index_key,
            "used_full_pathspace": bool(self.used_full_pathspace),
            "hits": [hit.as_dict() for hit in self.hits],
        }

    def evidence_pathways(self) -> list[dict[str, Any]]:
        return [format_pathway_evidence(entry) for entry in self.enumerated_pathways]


def _sha256_json(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise PathwayRetrievalError(
            "Pathway values must be JSON-compatible"
        ) from exc


def _normalize_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def enumerate_pathways(pathways: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Assign stable PIDs to mechanisms in canonical source order."""
    enumerated: list[dict[str, Any]] = []
    for source_item_index, raw_item in enumerate(pathways or []):
        if not isinstance(raw_item, Mapping):
            raise PathwayRetrievalError("Every pathway item must be a dictionary")
        item = dict(raw_item)
        kind = str(item.get("kind", "")).strip().lower()
        if kind == "edge":
            source = str(item.get("source_var", "")).strip()
            target = str(item.get("target_var", "")).strip()
            mechanism = _normalize_text(
                item.get("mechanism", item.get("reasoning", ""))
            )
            if not source or not target or not mechanism:
                raise PathwayRetrievalError(
                    f"Edge pathway {source_item_index} requires source_var, "
                    "target_var, and mechanism"
                )
            enumerated.append(
                {
                    "pid": len(enumerated) + 1,
                    "kind": "edge",
                    "label": f"{source} <-> {target}",
                    "reasoning": mechanism,
                    "variables": [source, target],
                    "group_size": int(item.get("group_size", 2) or 2),
                    "source_item_index": source_item_index,
                    "mechanism_index": 0,
                }
            )
            continue

        if kind != "pathway":
            raise PathwayRetrievalError(
                f"Pathway item {source_item_index} kind must be 'edge' or 'pathway'"
            )
        variables = [
            str(variable).strip()
            for variable in item.get("variables", []) or []
            if str(variable).strip()
        ]
        if not variables:
            raise PathwayRetrievalError(
                f"Pathway item {source_item_index} requires variables"
            )
        entries = item.get("entries", [])
        if isinstance(entries, list) and entries:
            mechanisms = [
                _normalize_text(
                    entry.get("mechanism", entry.get("reasoning", ""))
                )
                for entry in entries
                if isinstance(entry, Mapping)
            ]
        else:
            mechanisms = [
                _normalize_text(mechanism)
                for mechanism in item.get("reasonings", []) or []
            ]
        seen_mechanisms: set[str] = set()
        added = 0
        for mechanism_index, mechanism in enumerate(mechanisms):
            key = mechanism.casefold()
            if not mechanism or key in seen_mechanisms:
                continue
            seen_mechanisms.add(key)
            added += 1
            enumerated.append(
                {
                    "pid": len(enumerated) + 1,
                    "kind": "pathway",
                    "label": ", ".join(variables),
                    "reasoning": mechanism,
                    "variables": list(variables),
                    "group_size": int(
                        item.get("group_size", len(variables)) or len(variables)
                    ),
                    "source_item_index": source_item_index,
                    "mechanism_index": mechanism_index,
                }
            )
        if not added:
            raise PathwayRetrievalError(
                f"Pathway item {source_item_index} requires at least one mechanism"
            )
    return enumerated


def format_pathway_evidence(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Return the stable P evidence record supplied to the responder."""
    pid = int(entry["pid"])
    kind = str(entry.get("kind", "pathway"))
    depth = int(entry.get("group_size", 0) or 0)
    label = str(entry.get("label", ""))
    mechanism = str(entry.get("reasoning", ""))
    return {
        "pid": pid,
        "kind": kind,
        "depth": depth,
        "label": label,
        "variables": [str(value) for value in entry.get("variables", []) or []],
        "mechanism": mechanism,
        "llm_input": (
            f"[P{pid}] Relevant behavioral mechanism - "
            f"({kind}, depth={depth}) {label}: {mechanism}"
        ),
    }


def _embedding_matrix(values: Any, expected_rows: int, expected_width: int = 0) -> np.ndarray:
    try:
        matrix = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise PathwayRetrievalError(
            "Encoder returned non-numeric embeddings"
        ) from exc
    if expected_rows == 0:
        return np.empty((0, 0), dtype=np.float32)
    if matrix.ndim == 1 and expected_rows == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[0] != expected_rows:
        raise PathwayRetrievalError(
            "Encoder returned an embedding matrix with an unexpected shape"
        )
    if matrix.shape[1] <= 0 or not np.isfinite(matrix).all():
        raise PathwayRetrievalError("Encoder returned invalid embeddings")
    if expected_width and matrix.shape[1] != expected_width:
        raise PathwayRetrievalError(f"Expected {expected_width} embedding dimensions, received {matrix.shape[1]}")
    return matrix


def _expected_width(settings: PathwayRetrievalSettings) -> int:
    if settings.uses_openai_model:
        return settings.truncate_dim or MODEL_DIMENSIONS[settings.model_name]
    return settings.expected_dimensions


def _validate_response_model(body: Mapping[str, Any], settings: PathwayRetrievalSettings) -> None:
    """OpenRouter can return the routed ID with or without its provider prefix."""
    if settings.uses_openai_model and body.get("model"):
        model = str(body["model"]).strip().lower()
        if model not in {settings.model_name, settings.model_name.split("/", 1)[1]}:
            raise ValueError("OpenRouter returned a different embedding model")


def _embedding_batches(texts: list[str], settings: PathwayRetrievalSettings) -> list[list[str]]:
    """Preflight every input before dispatch. Existing Qwen request identities stay intact."""
    if not settings.uses_openai_model:
        return [texts]
    batches = []
    current = []
    total_tokens = 0
    batch_size = min(settings.batch_size, 2048)
    conservative_limit = min(OPENAI_INPUT_TOKEN_LIMIT, OPENAI_REQUEST_TOKEN_LIMIT // batch_size)
    tokenizer = None
    for position, text in enumerate(texts):
        if not text.strip():
            raise PathwayRetrievalError(f"Embedding input {position + 1} is empty")
        # Bound short strings by their UTF-8 length. Count exactly when this
        # bound would exceed the per-input limit or a fair share of the batch.
        tokens = len(text.encode("utf-8"))
        if tokens > conservative_limit:
            import tiktoken
            try:
                if tokenizer is None:
                    tokenizer = tiktoken.get_encoding("cl100k_base")
                tokens = len(tokenizer.encode_ordinary(text))
            except Exception as exc:
                raise PathwayRetrievalError("cl100k_base tokenizer is required to validate long embedding inputs") from exc
        if tokens > OPENAI_INPUT_TOKEN_LIMIT:
            raise PathwayRetrievalError(f"Embedding input {position + 1} exceeds {OPENAI_INPUT_TOKEN_LIMIT} tokens")
        if current and (len(current) >= batch_size or total_tokens + tokens > OPENAI_REQUEST_TOKEN_LIMIT):
            batches.append(current)
            current = []
            total_tokens = 0
        current.append(text)
        total_tokens += tokens
    if current:
        batches.append(current)
    return batches


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise PathwayRetrievalError(
            "Pathway and query embedding dimensions do not match"
        )
    left_norms = np.linalg.norm(left, axis=1, keepdims=True)
    right_norms = np.linalg.norm(right, axis=1, keepdims=True)
    left_unit = np.divide(
        left,
        left_norms,
        out=np.zeros_like(left),
        where=left_norms > 0,
    )
    right_unit = np.divide(
        right,
        right_norms,
        out=np.zeros_like(right),
        where=right_norms > 0,
    )
    return np.clip(np.matmul(left_unit, right_unit.T), -1.0, 1.0)


def _read_openrouter_config() -> dict[str, Any]:
    if not _OPENROUTER_CONFIG_PATH.exists():
        raise PathwayRetrievalError(
            f"Missing OpenRouter config: {_OPENROUTER_CONFIG_PATH}"
        )
    try:
        payload = json.loads(_OPENROUTER_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PathwayRetrievalError("Could not read OpenRouter configuration") from exc
    if not isinstance(payload, dict):
        raise PathwayRetrievalError("OpenRouter configuration must be a dictionary")
    return payload


class _OpenRouterEmbeddingEncoder:
    """Small SentenceTransformer-compatible OpenRouter embedding adapter."""

    def __init__(
        self,
        settings: PathwayRetrievalSettings,
        config_provider: Mapping[str, Any] | Callable[[], Mapping[str, Any]],
    ):
        self.settings = settings.normalized()
        self.config_provider = config_provider

    def _config(self) -> dict[str, Any]:
        try:
            raw = (
                self.config_provider()
                if callable(self.config_provider)
                else self.config_provider
            )
        except Exception as exc:
            raise PathwayRetrievalError(
                "Could not load OpenRouter embedding configuration"
            ) from exc
        if not isinstance(raw, Mapping):
            raise PathwayRetrievalError(
                "OpenRouter embedding configuration must be a dictionary"
            )
        return dict(raw)

    def encode(self, texts: Iterable[str], **_: Any) -> np.ndarray:
        inputs = [str(text) for text in texts]
        if not inputs:
            return np.empty((0, 0), dtype=np.float32)
        config = self._config()
        api_key = str(config.get("apikey", "")).strip()
        if not api_key:
            raise PathwayRetrievalError("OpenRouter API key is not configured")
        endpoint = str(
            config.get("embedding_base_url") or OPENROUTER_EMBEDDING_ENDPOINT
        ).strip()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        http_referer = str(config.get("http_referer", "")).strip()
        x_title = str(config.get("x_title", "")).strip()
        if http_referer:
            headers["HTTP-Referer"] = http_referer
        if x_title:
            headers["X-Title"] = x_title
        request_payload: dict[str, Any] = {
            "model": self.settings.model_name,
            "input": inputs,
            "encoding_format": "float",
        }
        if self.settings.truncate_dim > 0:
            request_payload["dimensions"] = self.settings.truncate_dim
        try:
            response = requests.post(
                endpoint,
                headers=headers,
                json=request_payload,
                timeout=self.settings.timeout_seconds,
            )
            response.raise_for_status()
            body = response.json()
        except Exception as exc:
            raise PathwayRetrievalError(
                f"OpenRouter embedding request failed for {self.settings.model_name}: {exc}"
            ) from exc
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise PathwayRetrievalError(
                "OpenRouter embedding response must contain a data list"
            )
        try:
            _validate_response_model(body, self.settings)
        except ValueError as exc:
            raise PathwayRetrievalError(str(exc)) from exc
        data = body["data"]
        if len(data) != len(inputs):
            raise PathwayRetrievalError(
                "OpenRouter returned an unexpected embedding count"
            )
        ordered: list[list[float] | None] = [None] * len(inputs)
        for item in data:
            if not isinstance(item, Mapping):
                raise PathwayRetrievalError(
                    "OpenRouter returned a malformed embedding item"
                )
            index = item.get("index")
            embedding = item.get("embedding")
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < len(inputs)
                or not isinstance(embedding, list)
                or ordered[index] is not None
            ):
                raise PathwayRetrievalError(
                    "OpenRouter returned invalid embedding indexes"
                )
            ordered[index] = embedding
        if any(row is None for row in ordered):
            raise PathwayRetrievalError("OpenRouter omitted an embedding row")
        return _embedding_matrix(ordered, len(inputs), _expected_width(self.settings))


class PathwayRetrievalRegistry:
    """Run-shareable cache of encoders and immutable Agent pathway indexes."""

    def __init__(
        self,
        encoder_factory: Callable[[PathwayRetrievalSettings], Any] | None = None,
        *,
        openrouter_config_provider: (
            Mapping[str, Any] | Callable[[], Mapping[str, Any]] | None
        ) = None,
    ):
        self.encoder_factory = encoder_factory
        # Set by the processor for parallel structures without continuation:
        # ``gate(provider, function)`` runs one embedding request under the
        # run-wide provider capacity limit (continuation runs use the ledger).
        self.dispatch_gate: Callable[..., Any] | None = None
        self.openrouter_config_provider = (
            openrouter_config_provider
            if openrouter_config_provider is not None
            else _read_openrouter_config
        )
        self._encoders: dict[str, Any] = {}
        self._encoder_settings: dict[str, PathwayRetrievalSettings] = {}
        self._indexes: dict[str, _PathwayIndex] = {}
        self._index_build_count = 0
        self._lock = threading.RLock()

    def export_continuation_state(self, *, artifacts=None):
        with self._lock:
            indexes = []
            for key, index in list(self._indexes.items()):
                row = {"index_key": index.index_key, "entries": index.entries}
                if artifacts is None:
                    row['embeddings'] = index.embeddings
                    row['build_number'] = index.build_number
                else:
                    from dataclasses import replace
                    ref, immutable = artifacts.capture(index.embeddings)
                    self._indexes[key] = replace(index, embeddings=immutable)
                    row['build_number'] = index.build_number
                    row['embeddings_ref'] = ref
                indexes.append(row)
            encoder_settings = []
            for settings in self._encoder_settings.values():
                options = asdict(settings)
                if not options["expected_dimensions"]:
                    del options["expected_dimensions"]
                encoder_settings.append(options)
            state = {"index_build_count": self._index_build_count,
                     "encoder_settings": encoder_settings,
                     "indexes": indexes}
            if artifacts is not None: state['schema_version'] = 'pathway_retrieval_registry.v2'
            return state

    def import_continuation_state(self, state, *, artifacts=None):
        with self._lock:
            from simulation_engine.continuation.provider import StateIntegrityError
            saved_settings = [PathwayRetrievalSettings(**options).normalized()
                              for options in state["encoder_settings"]]
            if artifacts is not None:
                if state.get('schema_version') != 'pathway_retrieval_registry.v2':
                    raise StateIntegrityError('Unsupported retrieval registry schema')
                indexes = {}
                for row in state['indexes']:
                    if set(row) != {'index_key','entries','build_number','embeddings_ref'}:
                        raise StateIntegrityError('Invalid retrieval registry entry')
                    matrix = artifacts.resolve(row['embeddings_ref'])
                    if len(matrix) != len(row['entries']) or row['index_key'] in indexes:
                        raise StateIntegrityError('Retrieval registry row count/identity mismatch')
                    indexes[row['index_key']] = _PathwayIndex(row['index_key'],row['entries'],matrix,row['build_number'])
            else:
                if 'schema_version' in state:
                    raise StateIntegrityError('Reference registry requires artifact resolver')
                indexes = {row["index_key"]: _PathwayIndex(**row) for row in state["indexes"]}
            widths = {_expected_width(settings) for settings in saved_settings}
            for index in indexes.values():
                if (index.entries and widths and 0 not in widths and
                        (np.ndim(index.embeddings) != 2 or np.shape(index.embeddings)[1] not in widths)):
                    raise StateIntegrityError("Restored pathway index dimensions differ from saved encoder settings")
            self._indexes = indexes
            self._index_build_count = int(state["index_build_count"])
            for settings in saved_settings:
                self._encoder(settings)

    @property
    def index_build_count(self) -> int:
        with self._lock:
            return int(self._index_build_count)

    @property
    def index_count(self) -> int:
        with self._lock:
            return len(self._indexes)

    def _default_encoder(self, settings: PathwayRetrievalSettings) -> Any:
        if settings.embedding_provider == OPENROUTER_EMBEDDING_PROVIDER:
            return _OpenRouterEmbeddingEncoder(
                settings,
                self.openrouter_config_provider,
            )
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise PathwayRetrievalError(
                "sentence-transformers is required for local Qwen retrieval"
            ) from exc
        kwargs: dict[str, Any] = {}
        if settings.device != "auto":
            kwargs["device"] = settings.device
        try:
            return SentenceTransformer(settings.model_name, **kwargs)
        except Exception as exc:
            raise PathwayRetrievalError(
                f"Could not load local Qwen embedding model: {exc}"
            ) from exc

    def _encoder(
        self,
        settings: PathwayRetrievalSettings,
    ) -> tuple[Any, bool]:
        fingerprint = settings.embedding_fingerprint()
        with self._lock:
            existing = self._encoders.get(fingerprint)
            if existing is not None:
                return existing, True
            try:
                encoder = (
                    self.encoder_factory(settings)
                    if self.encoder_factory is not None
                    else self._default_encoder(settings)
                )
            except PathwayRetrievalError:
                raise
            except Exception as exc:
                raise PathwayRetrievalError(
                    f"Could not create embedding encoder for {settings.model_name}: {exc}"
                ) from exc
            if not callable(getattr(encoder, "encode", None)):
                raise PathwayRetrievalError("Embedding encoder must provide encode()")
            self._encoders[fingerprint] = encoder
            self._encoder_settings[fingerprint] = settings
            return encoder, False

    def _encode(
        self,
        texts: list[str],
        settings: PathwayRetrievalSettings,
    ) -> tuple[np.ndarray, bool]:
        if not texts:
            return np.empty((0, 0), dtype=np.float32), False
        batches = _embedding_batches(texts, settings)
        if len(batches) == 1:
            return self._encode_batch(batches[0], settings)
        results = [self._encode_batch(batch, settings) for batch in batches]
        return np.concatenate([matrix for matrix, _ in results]), all(hit for _, hit in results)

    def _encode_batch(
        self, texts: list[str], settings: PathwayRetrievalSettings,
    ) -> tuple[np.ndarray, bool]:
        ledger = getattr(self, "continuation_ledger", None)
        if ledger is not None:
            from simulation_engine.continuation.embedding import durable_encode
            from simulation_engine.continuation.provider import NeedsAttentionError
            try:
                encoder, cache_hit = self._encoder(settings)
            except Exception as exc:
                raise NeedsAttentionError("config_error", f"Embedding encoder setup failed: {exc}") from exc
            return durable_encode(ledger, encoder, texts, settings), cache_hit
        encoder, cache_hit = self._encoder(settings)
        kwargs: dict[str, Any] = {
            "batch_size": settings.batch_size,
            "show_progress_bar": False,
            "convert_to_numpy": True,
            "normalize_embeddings": settings.normalize_embeddings,
        }
        if settings.truncate_dim > 0:
            kwargs["truncate_dim"] = settings.truncate_dim
        gate = getattr(self, "dispatch_gate", None)
        try:
            if gate is None:
                values = encoder.encode(texts, **kwargs)
            else:
                # Same provider names the continuation ledger admits embeddings under.
                provider = ("openrouter_embedding"
                            if settings.embedding_provider == OPENROUTER_EMBEDDING_PROVIDER
                            else "local_embedding")
                values = gate(provider, lambda: encoder.encode(texts, **kwargs))
        except PathwayRetrievalError:
            raise
        except Exception as exc:
            raise PathwayRetrievalError(f"Embedding failed for {settings.model_name}: {exc}") from exc
        return _embedding_matrix(values, len(texts), _expected_width(settings)), cache_hit

    def get_or_build_index(
        self,
        *,
        run_identity: Any,
        agent_id: Any,
        pathways: list[Mapping[str, Any]],
        settings: PathwayRetrievalSettings,
    ) -> tuple[_PathwayIndex, bool, bool, int]:
        settings = settings.normalized()
        entries = tuple(enumerate_pathways(pathways))
        pathway_fingerprint = _sha256_json(
            [
                {
                    "pid": entry["pid"],
                    "kind": entry["kind"],
                    "label": entry["label"],
                    "reasoning": entry["reasoning"],
                    "variables": entry["variables"],
                    "group_size": entry["group_size"],
                    "source_item_index": entry["source_item_index"],
                    "mechanism_index": entry["mechanism_index"],
                }
                for entry in entries
            ]
        )
        settings_fingerprint = settings.embedding_fingerprint()
        index_key = _sha256_json(
            {
                "run_identity": _json_copy(run_identity),
                "agent_id": str(agent_id),
                "pathway_fingerprint": pathway_fingerprint,
                "settings_fingerprint": settings_fingerprint,
            }
        )
        with self._lock:
            existing = self._indexes.get(index_key)
            if existing is not None:
                width = _expected_width(settings)
                if existing.entries and width and existing.embeddings.shape[1] != width:
                    from simulation_engine.continuation.provider import StateIntegrityError
                    raise StateIntegrityError("Cached pathway index dimensions differ from selected encoder")
                return (
                    existing,
                    True,
                    settings_fingerprint in self._encoders,
                    0,
                )

            if entries:
                embeddings, model_cache_hit = self._encode(
                    [entry["reasoning"] for entry in entries],
                    settings,
                )
            else:
                embeddings = np.empty((0, 0), dtype=np.float32)
                model_cache_hit = settings_fingerprint in self._encoders
            self._index_build_count += 1
            index = _PathwayIndex(
                index_key=index_key,
                entries=entries,
                embeddings=embeddings,
                build_number=self._index_build_count,
            )
            self._indexes[index_key] = index
            return index, False, model_cache_hit, len(entries)

    def encode_queries(
        self,
        questions: list[str],
        settings: PathwayRetrievalSettings,
    ) -> tuple[np.ndarray, bool]:
        return self._encode(questions, settings.normalized())


class PathwayRetriever:
    """Embed decomposition questions and retrieve stable pathway evidence."""

    def __init__(
        self,
        registry: PathwayRetrievalRegistry | None = None,
        settings: PathwayRetrievalSettings | None = None,
    ):
        self.registry = registry or PathwayRetrievalRegistry()
        self.settings = (settings or PathwayRetrievalSettings()).normalized()

    @staticmethod
    def _validate_queries(
        queries: Iterable[RetrievalQuery],
    ) -> list[RetrievalQuery]:
        normalized: list[RetrievalQuery] = []
        seen_ids: set[str] = set()
        seen_questions: set[str] = set()
        for position, query in enumerate(queries or [], start=1):
            if not isinstance(query, RetrievalQuery):
                raise PathwayRetrievalError(
                    "Retrieval queries must be RetrievalQuery instances"
                )
            query_id = str(query.query_id or f"Q{position}").strip()
            question = _normalize_text(query.question)
            domains = tuple(str(domain).strip() for domain in query.domains)
            if query_id != f"Q{position}":
                raise PathwayRetrievalError(
                    "Retrieval query IDs must be sequential Q1..QN"
                )
            if (
                query_id in seen_ids
                or not question
                or any(not domain for domain in domains)
                or len(domains) != len(set(domains))
                or question.casefold() in seen_questions
            ):
                raise PathwayRetrievalError("Retrieval query is invalid")
            seen_ids.add(query_id)
            seen_questions.add(question.casefold())
            normalized.append(
                RetrievalQuery(
                    query_id=query_id,
                    domains=domains,
                    question=question,
                )
            )
        return normalized

    def retrieve(
        self,
        *,
        run_identity: Any,
        agent_id: Any,
        pathways: list[Mapping[str, Any]],
        queries: Iterable[RetrievalQuery],
        allow_full_pathspace_fallback: bool,
        per_query_limit: int | None = None,
        total_pathway_limit: int | None = None,
    ) -> PathwayRetrievalResult:
        for name, limit in (("per_query_limit", per_query_limit), ("total_pathway_limit", total_pathway_limit)):
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError(f"{name} must be a positive integer")
        normalized_queries = self._validate_queries(queries)
        if not normalized_queries:
            entries = enumerate_pathways(pathways)
            if not entries:
                return PathwayRetrievalResult(
                    queries=[],
                    status="facts_only_empty_query" if not allow_full_pathspace_fallback else "empty_pathspace",
                    pathspace_count=0,
                    index_build_count=self.registry.index_build_count,
                )
            if not allow_full_pathspace_fallback:
                return PathwayRetrievalResult(
                    queries=[],
                    status="facts_only_empty_query",
                    pathspace_count=len(entries),
                    index_build_count=self.registry.index_build_count,
                )
            return PathwayRetrievalResult(
                enumerated_pathways=entries,
                queries=[],
                status="full_pathspace_empty_query",
                pathspace_count=len(entries),
                index_build_count=self.registry.index_build_count,
                used_full_pathspace=True,
            )

        index, index_hit, index_model_hit, embedded_count = (
            self.registry.get_or_build_index(
                run_identity=run_identity,
                agent_id=agent_id,
                pathways=pathways,
                settings=self.settings,
            )
        )
        if not index.entries:
            return PathwayRetrievalResult(
                queries=normalized_queries,
                status="empty_pathspace",
                pathspace_count=0,
                index_cache_hit=index_hit,
                model_cache_hit=index_model_hit,
                pathways_embedded=embedded_count,
                index_build_count=self.registry.index_build_count,
                index_key=index.index_key,
            )

        pids = [int(entry["pid"]) for entry in index.entries]
        entry_by_pid = {int(entry["pid"]): dict(entry) for entry in index.entries}
        top_k = min(per_query_limit if per_query_limit is not None else self.settings.top_k, len(index.entries))
        hits: list[RetrievalHit] = []
        best_by_pid: dict[int, float] = {}
        query_model_hit = True
        batch_size = 32 if per_query_limit is not None or total_pathway_limit is not None else len(normalized_queries)
        for start in range(0, len(normalized_queries), batch_size):
            batch = normalized_queries[start:start + batch_size]
            query_embeddings, cache_hit = self.registry.encode_queries([query.question for query in batch], self.settings)
            query_model_hit = query_model_hit and cache_hit
            similarities = _cosine_similarity(query_embeddings, index.embeddings)
            for query_position, query in enumerate(batch):
                ranked = sorted(
                    range(len(index.entries)),
                    key=lambda position: (
                        -float(similarities[query_position, position]),
                        pids[position],
                    ),
                )[:top_k]
                for rank, pathway_position in enumerate(ranked, start=1):
                    pid = pids[pathway_position]
                    similarity = float(similarities[query_position, pathway_position])
                    if not math.isfinite(similarity):
                        similarity = 0.0
                    hits.append(
                        RetrievalHit(
                            pid=pid,
                            query_id=query.query_id,
                            rank=rank,
                            similarity=similarity,
                        )
                    )
                    best_by_pid[pid] = max(best_by_pid.get(pid, -1.0), similarity)
        ordered_pids = sorted(
            best_by_pid,
            key=lambda pid: (-best_by_pid[pid], pid),
        )
        if total_pathway_limit is not None:
            ordered_pids = ordered_pids[:total_pathway_limit]
            # Persist attribution only for retained evidence. Candidate hits
            # discarded by the task-wide cut otherwise inflate every trace.
            retained_pids = set(ordered_pids)
            hits = [hit for hit in hits if hit.pid in retained_pids]
        return PathwayRetrievalResult(
            enumerated_pathways=[entry_by_pid[pid] for pid in ordered_pids],
            queries=normalized_queries,
            hits=hits,
            status="retrieved",
            pathspace_count=len(index.entries),
            index_cache_hit=index_hit,
            model_cache_hit=bool(index_model_hit and query_model_hit),
            pathways_embedded=embedded_count,
            index_build_count=self.registry.index_build_count,
            index_key=index.index_key,
        )


__all__ = [
    "DEFAULT_TOP_K",
    "LOCAL_EMBEDDING_MODEL",
    "LOCAL_EMBEDDING_PROVIDER",
    "OPENROUTER_EMBEDDING_MODEL",
    "OPENROUTER_EMBEDDING_PROVIDER",
    "OPENROUTER_OPENAI_EMBEDDING_MODEL",
    "MODEL_DIMENSIONS",
    "normalize_pathway_embeddings",
    "PathwayRetrievalError",
    "PathwayRetrievalRegistry",
    "PathwayRetrievalResult",
    "PathwayRetrievalSettings",
    "PathwayRetriever",
    "RetrievalHit",
    "RetrievalQuery",
    "enumerate_pathways",
    "format_pathway_evidence",
]
