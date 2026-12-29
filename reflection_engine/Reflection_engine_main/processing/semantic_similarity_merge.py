"""Private embedding merge stage for the Reflection hierarchy.

The module owns provider transport, vector validation, bounded batching,
complete-link clustering, and resumable vector checkpoints.  It deliberately
knows nothing about Reflection inventory or hierarchy capsules; callers supply
stable item identities and apply the returned clusters to their own lineage.
"""
from __future__ import annotations

from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import ReflectionProviderTransportError, provider_http_error

from reflection_engine.Reflection_engine_main.llm.provider_recovery import (
    ProviderPaused,
)

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from typing import Any, Callable

import httpx
import numpy as np

from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import (
    AsyncInvocationError,
    AsyncRequestLimiter,
    async_retry_delays,
)
from reflection_engine.Reflection_engine_main.llm.llm_model_capabilities_reflection import (
    coerce_reflection_llm_descriptor,
)
from reflection_engine.Reflection_engine_main.llm.llm_router_reflection import (
    REFLECTION_PROVIDER_CONFIG_DIR,
)


SEMANTIC_MERGE_VERSION = "qwen_complete_link.v2"
SEMANTIC_TEXT_VERSION = "normalized_display_label_only.v1"
SEMANTIC_CLUSTER_VERSION = "deterministic_complete_link.v1"
SEMANTIC_ORDER_VERSION = "centroid_principal_bisection.v1"
SEMANTIC_ORDER_LEAF_SIZE = 16
SEMANTIC_ORDER_POWER_ITERATIONS = 30
OPENROUTER_EMBEDDING_MODEL = "qwen/qwen3-embedding-8b"
OLLAMA_EMBEDDING_MODEL = "qwen3-embedding:8b"
SEMANTIC_SIMILARITY_THRESHOLD = 0.90
SEMANTIC_EMBEDDING_BATCH_SIZE = 400
SEMANTIC_EMBEDDING_DIMENSION = 4096
SEMANTIC_MAX_BATCH_ATTEMPTS = 3


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def semantic_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _safe_component(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return safe[:160] or "semantic"


@dataclass(frozen=True)
class SemanticSimilarityMergePolicy:
    """Locked backend policy for the hidden semantic merge operation."""

    threshold: float = SEMANTIC_SIMILARITY_THRESHOLD
    batch_size: int = SEMANTIC_EMBEDDING_BATCH_SIZE
    dimension: int = SEMANTIC_EMBEDDING_DIMENSION
    max_batch_attempts: int = SEMANTIC_MAX_BATCH_ATTEMPTS
    merge_version: str = SEMANTIC_MERGE_VERSION
    text_version: str = SEMANTIC_TEXT_VERSION
    cluster_version: str = SEMANTIC_CLUSTER_VERSION
    order_version: str = SEMANTIC_ORDER_VERSION
    openrouter_model: str = OPENROUTER_EMBEDDING_MODEL
    ollama_model: str = OLLAMA_EMBEDDING_MODEL

    def __post_init__(self) -> None:
        if not 0.0 < float(self.threshold) <= 1.0:
            raise ValueError("semantic similarity threshold must be in (0, 1]")
        for field in ("batch_size", "dimension", "max_batch_attempts"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field} must be a positive integer")

    def snapshot(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        return semantic_sha256(self.snapshot())


DEFAULT_SEMANTIC_POLICY = SemanticSimilarityMergePolicy()  # historical runs, including Ollama
OPENAI_POLICY = SemanticSimilarityMergePolicy(
    openrouter_model="openai/text-embedding-3-large", dimension=3072,
    merge_version="openai_complete_link.v1.provisional_090",
)


def hosted_binding():
    return {"provider": "openrouter", "policy": OPENAI_POLICY.snapshot(),
            "order": "item_id", "extra_requests": 31, "minimum_range": 25}


def selected_policy(options, fallback=DEFAULT_SEMANTIC_POLICY):
    binding = (options or {}).get("_embedding_binding")
    if binding is None or callable((options or {}).get("semantic_embedding_callable")):
        return fallback
    if binding != hosted_binding() or semantic_provider_from_options(options) != "openrouter":
        raise ValueError("Invalid saved embedding policy")
    return OPENAI_POLICY


@dataclass(frozen=True)
class SemanticMergeItem:
    item_id: str
    label: str
    fixed: bool = False
    system_only: bool = False

    def __post_init__(self) -> None:
        if not str(self.item_id).strip() or not str(self.label).strip():
            raise ValueError("semantic merge items require an identity and label")


@dataclass(frozen=True)
class SemanticMergeCluster:
    member_ids: tuple[str, ...]
    minimum_similarity: float


@dataclass(frozen=True)
class SemanticMergeResult:
    clusters: tuple[SemanticMergeCluster, ...]
    input_count: int
    output_count: int
    merge_count: int
    batch_count: int
    comparison_count: int
    qualifying_pair_count: int
    provider: str
    model: str
    dimension: int
    input_sha256: str
    decision_sha256: str
    provider_calls: int
    reused_batch_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "clusters": [asdict(cluster) for cluster in self.clusters],
        }


class SemanticMergeError(RuntimeError):
    """Structured, recoverable failure from one embedding merge boundary."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str,
        batch_id: str = "",
        actual_provider_calls: int = 0,
    ) -> None:
        super().__init__(message)
        self.reason_code = str(reason_code)
        self.batch_id = str(batch_id)
        self.actual_provider_calls = max(0, int(actual_provider_calls))


class SemanticEmbeddingResponseInvalid(ValueError):
    """The provider returned unusable vector data."""


class SemanticEmbeddingProviderUnavailable(RuntimeError):
    """The configured provider could not complete an embedding request."""


def semantic_provider_from_options(options: Mapping[str, Any] | None) -> str:
    source = dict(options or {})
    if callable(source.get("semantic_embedding_callable")):
        return "injected"
    configuration = source.get("llm_configuration")
    descriptor: Mapping[str, Any] | None = None
    if isinstance(configuration, Mapping):
        if "schema" in configuration:
            candidate = configuration.get("consolidation")
            descriptor = candidate if isinstance(candidate, Mapping) else None
        elif "provider" in configuration:
            descriptor = configuration
    if descriptor is not None:
        provider = str(descriptor.get("provider") or "").strip().casefold()
        if provider in {"openrouter", "ollama"}:
            return provider
    config_path = source.get("config_path")
    path = (
        Path(config_path)
        if config_path
        else Path(__file__).resolve().parents[1] / "llm_client_config.json"
    )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raw = {}
    provider = str(raw.get("active_provider") or "").strip().casefold()
    if provider in {"openrouter", "ollama"}:
        return provider
    raise SemanticEmbeddingProviderUnavailable(
        "the consolidation embedding provider is not configured"
    )


def semantic_model_for_provider(
    provider: str,
    policy: SemanticSimilarityMergePolicy = DEFAULT_SEMANTIC_POLICY,
) -> str:
    if provider == "openrouter":
        return policy.openrouter_model
    if provider == "ollama":
        return policy.ollama_model
    if provider == "injected":
        return "injected-semantic-embedding"
    raise SemanticEmbeddingProviderUnavailable(
        f"unsupported semantic embedding provider {provider!r}"
    )


def _descriptor_from_options(options: Mapping[str, Any]) -> dict[str, Any]:
    configuration = options.get("llm_configuration")
    if isinstance(configuration, Mapping) and "schema" in configuration:
        configuration = configuration.get("consolidation")
    if not isinstance(configuration, Mapping):
        raise SemanticEmbeddingProviderUnavailable(
            "the consolidation embedding descriptor is missing"
        )
    try:
        return coerce_reflection_llm_descriptor(
            dict(configuration),
            label="Semantic embedding consolidation descriptor",
        )
    except ProviderPaused:
        raise
    except Exception as exc:
        raise SemanticEmbeddingProviderUnavailable(
            "the consolidation embedding descriptor is invalid"
        ) from exc


def _provider_config(config_dir: Path, provider: str) -> dict[str, Any]:
    path = config_dir / f"{provider}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SemanticEmbeddingProviderUnavailable(
            f"the {provider} embedding configuration is unavailable"
        ) from exc
    if not isinstance(raw, dict):
        raise SemanticEmbeddingProviderUnavailable(
            f"the {provider} embedding configuration is invalid"
        )
    return raw


class AsyncQwenEmbeddingSession:
    """One pooled async HTTP session for OpenRouter or Ollama embeddings."""

    def __init__(
        self,
        options: Mapping[str, Any],
        *,
        policy: SemanticSimilarityMergePolicy = DEFAULT_SEMANTIC_POLICY,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.options = dict(options)
        policy = selected_policy(options, policy)
        self.policy = policy
        self.provider = semantic_provider_from_options(options)
        if self.provider == "injected":
            raise ValueError("injected embeddings do not require an HTTP session")
        self.model = semantic_model_for_provider(self.provider, policy)
        descriptor = _descriptor_from_options(options)
        self.timeout = float(descriptor.get("timeout") or options.get("timeout") or 120)
        self.config_dir = Path(
            options.get("config_dir") or REFLECTION_PROVIDER_CONFIG_DIR
        )
        self.config = _provider_config(self.config_dir, self.provider)
        self.transport = transport
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "AsyncQwenEmbeddingSession":
        concurrency = 1
        try:
            descriptor = _descriptor_from_options(self.options)
            if self.provider == "openrouter":
                concurrency = int(descriptor.get("concurrent_requests") or 1)
        except SemanticEmbeddingProviderUnavailable:
            pass
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout),
            limits=httpx.Limits(
                max_connections=max(1, concurrency),
                max_keepalive_connections=max(1, concurrency),
            ),
            transport=self.transport,
        )
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        if self._client is not None:
            await self._client.aclose()
        self._client = None

    async def embed_batch(self, labels: Sequence[str]) -> list[list[float]]:
        if self._client is None:
            raise SemanticEmbeddingProviderUnavailable(
                "the semantic embedding session is not open"
            )
        if self.provider == "openrouter":
            key = str(self.config.get("apikey") or "").strip()
            if not key:
                raise SemanticEmbeddingProviderUnavailable(
                    "the OpenRouter embedding credential is unavailable"
                )
            response = await self._post(
                "https://openrouter.ai/api/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                payload={
                    "model": self.model,
                    "input": list(labels),
                    "encoding_format": "float",
                },
            )
            # OpenRouter can echo the OpenAI-native ID. Keep the routed ID
            # for requests and checkpoint identity. Never strip arbitrary prefixes.
            returned_model = response.get("model", self.model)
            native_openai_name = (
                self.model == OPENAI_POLICY.openrouter_model
                and returned_model == "text-embedding-3-large"
            )
            if returned_model != self.model and not native_openai_name:
                raise SemanticEmbeddingResponseInvalid("Embedding model differs from the request")
            data = response.get("data")
            if not isinstance(data, list):
                raise SemanticEmbeddingResponseInvalid(
                    "OpenRouter embeddings.data must be an array"
                )
            by_index: dict[int, list[float]] = {}
            for row in data:
                if not isinstance(row, Mapping):
                    raise SemanticEmbeddingResponseInvalid(
                        "OpenRouter embedding rows must be objects"
                    )
                index = row.get("index")
                vector = row.get("embedding")
                if isinstance(index, bool) or not isinstance(index, int):
                    raise SemanticEmbeddingResponseInvalid(
                        "OpenRouter embedding indices must be integers"
                    )
                if index in by_index:
                    raise SemanticEmbeddingResponseInvalid(
                        "OpenRouter returned a duplicate embedding index"
                    )
                by_index[index] = vector  # type: ignore[assignment]
            if set(by_index) != set(range(len(labels))):
                raise SemanticEmbeddingResponseInvalid(
                    "OpenRouter embedding coverage does not match the batch"
                )
            return [by_index[index] for index in range(len(labels))]

        host = str(self.config.get("host") or "http://localhost:11434").rstrip("/")
        response = await self._post(
            f"{host}/api/embed",
            headers={"Content-Type": "application/json"},
            payload={
                "model": self.model,
                "input": list(labels),
                "truncate": False,
                "dimensions": self.policy.dimension,
            },
        )
        vectors = response.get("embeddings")
        if not isinstance(vectors, list):
            raise SemanticEmbeddingResponseInvalid(
                "Ollama embeddings must be an array"
            )
        return vectors  # type: ignore[return-value]

    async def _post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        assert self._client is not None
        try:
            response = await self._client.post(
                url,
                headers=dict(headers),
                json=dict(payload),
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise ReflectionProviderTransportError(
                f"{self.provider} embedding transport failed"
            ) from exc
        if response.status_code >= 400:
            raise provider_http_error(self.provider, response)
        try:
            body = response.json()
        except ValueError as exc:
            raise SemanticEmbeddingResponseInvalid(
                f"{self.provider} returned non-JSON embedding data"
            ) from exc
        if not isinstance(body, dict):
            raise SemanticEmbeddingResponseInvalid(
                f"{self.provider} returned a non-object embedding response"
            )
        return body


@asynccontextmanager
async def open_qwen_embedding_session(
    options: Mapping[str, Any],
    *,
    policy: SemanticSimilarityMergePolicy = DEFAULT_SEMANTIC_POLICY,
):
    session = AsyncQwenEmbeddingSession(
        options,
        policy=policy,
        transport=options.get("_embedding_async_transport")
        or options.get("_async_transport"),
    )
    async with session:
        yield session


class _SemanticCheckpoint:
    """Protected vector checkpoints excluded from hierarchy result records."""

    def __init__(
        self,
        base_dir: str | Path | None,
        *,
        stage_key: str,
        input_sha256: str,
        policy_sha256: str,
    ) -> None:
        self.input_sha256 = input_sha256
        self.policy_sha256 = policy_sha256
        self.root: Path | None = None
        if base_dir is not None:
            self.root = (
                Path(base_dir)
                / "_semantic_embedding"
                / _safe_component(stage_key)
                / input_sha256
            )
            self.root.mkdir(parents=True, exist_ok=True)

    def load_complete(self) -> dict[str, Any] | None:
        if self.root is None:
            return None
        path = self.root / "complete.json"
        if not path.exists():
            return None
        value = self._read_json(path)
        if value is None:
            raise self._checkpoint_corrupt(
                "the semantic merge decision checkpoint is corrupt"
            )
        return value

    def save_complete(self, value: Mapping[str, Any]) -> None:
        if self.root is not None:
            self._write_json(self.root / "complete.json", value)

    def load_batch(self, batch_index: int) -> tuple[dict[str, Any], np.ndarray] | None:
        if self.root is None:
            return None
        head_path = self.root / f"batch-{batch_index:06d}.json"
        if not head_path.exists():
            return None
        head = self._read_json(head_path)
        if head is None:
            raise self._checkpoint_corrupt(
                "a semantic embedding batch checkpoint is corrupt",
                batch_index=batch_index,
            )
        vector_path = self.root / f"batch-{batch_index:06d}.npy"
        if head.get("status") != "validated":
            return None
        if not vector_path.exists():
            raise self._checkpoint_corrupt(
                "a validated semantic embedding batch has no vector artifact",
                batch_index=batch_index,
            )
        try:
            vectors = np.load(vector_path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise self._checkpoint_corrupt(
                "a semantic embedding vector artifact is unreadable",
                batch_index=batch_index,
            ) from exc
        if semantic_sha256(vectors.astype(float).tolist()) != head.get("vector_sha256"):
            raise self._checkpoint_corrupt(
                "a semantic embedding vector artifact failed its digest check",
                batch_index=batch_index,
            )
        return head, vectors

    def batch_state(self, batch_index: int) -> tuple[int, int, int]:
        if self.root is None:
            return (1, 1, 0)
        path = self.root / f"batch-{batch_index:06d}.json"
        if not path.exists():
            return (1, 1, 0)
        head = self._read_json(path)
        if head is None:
            raise self._checkpoint_corrupt(
                "a semantic embedding batch checkpoint is corrupt",
                batch_index=batch_index,
            )
        cycle = max(1, int(head.get("retry_cycle") or 1))
        next_attempt = max(1, int(head.get("next_attempt_index") or 1))
        completed = max(0, int(head.get("completed_provider_calls") or 0))
        if next_attempt > SEMANTIC_MAX_BATCH_ATTEMPTS:
            cycle += 1
            next_attempt = 1
        return cycle, next_attempt, completed

    def save_attempt(
        self,
        batch_index: int,
        *,
        retry_cycle: int,
        attempt_index: int,
        status: str,
        error_code: str,
    ) -> None:
        if self.root is None:
            return
        path = self.root / (
            f"batch-{batch_index:06d}-cycle-{retry_cycle:04d}"
            f"-attempt-{attempt_index:02d}.json"
        )
        value = self._bound(
            {
                "kind": "semantic_embedding_attempt",
                "batch_index": batch_index,
                "retry_cycle": retry_cycle,
                "attempt_index": attempt_index,
                "status": status,
                "error_code": error_code,
            }
        )
        existing = self._read_json(path)
        if path.exists() and existing is None:
            raise self._checkpoint_corrupt(
                "an immutable semantic embedding attempt is corrupt",
                batch_index=batch_index,
            )
        if existing is not None and existing != value:
            raise self._checkpoint_corrupt(
                "an immutable semantic embedding attempt changed",
                batch_index=batch_index,
            )
        self._write_json(path, value)

    def cleanup_vectors(self) -> None:
        """Remove protected raw vectors after the merge decision is durable."""

        if self.root is None:
            return
        for path in self.root.glob("batch-*.npy"):
            try:
                path.unlink()
            except FileNotFoundError:
                continue

    @staticmethod
    def _checkpoint_corrupt(
        message: str,
        *,
        batch_index: int | None = None,
    ) -> SemanticMergeError:
        return SemanticMergeError(
            message,
            reason_code="semantic_embedding_checkpoint_corrupt",
            batch_id=(
                f"EMBED-B{batch_index:06d}" if batch_index is not None else ""
            ),
        )

    def save_batch_head(
        self,
        batch_index: int,
        *,
        status: str,
        retry_cycle: int,
        next_attempt_index: int,
        completed_provider_calls: int,
        vectors: np.ndarray | None = None,
        error_code: str = "",
    ) -> None:
        if self.root is None:
            return
        value: dict[str, Any] = {
            "kind": "semantic_embedding_batch",
            "batch_index": batch_index,
            "retry_cycle": retry_cycle,
            "next_attempt_index": next_attempt_index,
            "completed_provider_calls": completed_provider_calls,
            "status": status,
            "error_code": error_code,
        }
        if vectors is not None:
            value["vector_count"] = int(vectors.shape[0])
            value["dimension"] = int(vectors.shape[1])
            value["vector_sha256"] = semantic_sha256(
                vectors.astype(float).tolist()
            )
            self._write_npy(self.root / f"batch-{batch_index:06d}.npy", vectors)
        self._write_json(
            self.root / f"batch-{batch_index:06d}.json",
            value,
        )

    def _bound(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return {
            **dict(value),
            "input_sha256": self.input_sha256,
            "semantic_policy_sha256": self.policy_sha256,
        }

    def _read_json(self, path: Path) -> dict[str, Any] | None:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(value, dict):
            return None
        if (
            value.get("input_sha256") != self.input_sha256
            or value.get("semantic_policy_sha256") != self.policy_sha256
        ):
            return None
        return value

    def _write_json(self, path: Path, value: Mapping[str, Any]) -> None:
        bound = self._bound(value)
        _canonical_bytes(bound)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(bound, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        temporary.replace(path)

    @staticmethod
    def _write_npy(path: Path, vectors: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            np.save(handle, vectors, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        temporary.replace(path)


def _validated_vectors(
    raw: Any,
    *,
    expected_count: int,
    dimension: int,
) -> np.ndarray:
    try:
        vectors = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SemanticEmbeddingResponseInvalid(
            "embedding vectors must be numeric arrays"
        ) from exc
    if vectors.shape != (expected_count, dimension):
        raise SemanticEmbeddingResponseInvalid(
            "embedding vector count or dimension does not match the request"
        )
    if not np.isfinite(vectors).all():
        raise SemanticEmbeddingResponseInvalid(
            "embedding vectors must contain only finite values"
        )
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0.0):
        raise SemanticEmbeddingResponseInvalid(
            "embedding vectors must have nonzero finite norms"
        )
    normalized = vectors / norms[:, None]
    return normalized.astype(np.float32)



def _signature_bytes(values: tuple[str, ...]) -> bytes:
    # Preserve Python's tuple/string lexical order, including prefix ties.
    return b"".join(value.encode("utf-8").replace(b"\0",b"\0\xff")+b"\0\1" for value in values)+b"\0\0"


def _require_semantic_disk_space(path, required=64 * 1024 * 1024):
    available=shutil.disk_usage(path).free
    if available < required:
        raise SemanticMergeError(
            f"Semantic scratch requires {required} free bytes; {available} available. Free disk space and resume from validated embedding checkpoints.",
            reason_code="semantic_workspace_capacity",
        )


def _semantic_disk_estimate(count,dimension,max_identity_bytes):
    # Conservative initial estimate; evolving cluster signatures are checked
    # during processing because actual scratch requirements are data dependent.
    return count * dimension * 12 + count * (count-1) // 2 * (256 + 2*max_identity_bytes) + 64 * 1024 * 1024


class _DiskPairs(Mapping):
    """Scratch pair index; both iteration and lookup preserve the in-memory API."""
    def __init__(self,path):
        import sqlite3
        self.path=Path(path)
        self.path.unlink(missing_ok=True)
        self.db=sqlite3.connect(self.path)
        self.db.execute("PRAGMA journal_mode=OFF")
        self.db.execute("PRAGMA cache_size=-8192")
        self.db.execute("PRAGMA temp_store=FILE")
        self.db.execute("CREATE TABLE pairs(a INTEGER,b INTEGER,score REAL,PRIMARY KEY(a,b))")
    def __len__(self):return self.db.execute("SELECT COUNT(*) FROM pairs").fetchone()[0]
    def __iter__(self):
        for a,b in self.db.execute("SELECT a,b FROM pairs ORDER BY rowid"):yield (a,b)
    def __getitem__(self,key):
        row=self.db.execute("SELECT score FROM pairs WHERE a=? AND b=?",key).fetchone()
        if row is None:raise KeyError(key)
        return row[0]
    def __setitem__(self,key,value):self.db.execute("INSERT INTO pairs VALUES(?,?,?)",(*key,value))
    def items(self):
        for a,b,score in self.db.execute("SELECT a,b,score FROM pairs ORDER BY rowid"):yield (a,b),score
    def close(self):
        self.db.close()
        self.path.unlink(missing_ok=True)


def _disk_complete_link_clusters(items,pairs,*,threshold):
    db=pairs.db
    db.execute("CREATE TABLE clusters(id INTEGER PRIMARY KEY,members TEXT,signature BLOB,active INTEGER)")
    db.execute("CREATE INDEX active_signatures ON clusters(active,signature)")
    db.execute("CREATE TABLE scores(a INTEGER,b INTEGER,score REAL,PRIMARY KEY(a,b))")
    db.execute("CREATE TABLE queue(negative REAL,s1 BLOB,s2 BLOB,a INTEGER,b INTEGER)")
    db.execute("CREATE INDEX priority ON queue(negative,s1,s2,a,b)")
    for index,item in enumerate(items):
        db.execute("INSERT INTO clusters VALUES(?,?,?,1)",(index,json.dumps([index]),_signature_bytes((item.item_id,))))
    def ordered(a,b):return (a,b) if a<b else (b,a)
    def score(a,b):
        row=db.execute("SELECT score FROM scores WHERE a=? AND b=?",ordered(a,b)).fetchone()
        return row[0] if row else None
    def push(a,b,value):
        if db.total_changes % 1000 == 0:_require_semantic_disk_space(pairs.path.parent)
        a,b=ordered(a,b)
        signatures=[db.execute("SELECT signature FROM clusters WHERE id=?",(key,)).fetchone()[0] for key in (a,b)]
        s1,s2=sorted(signatures)
        db.execute("INSERT OR REPLACE INTO scores VALUES(?,?,?)",(a,b,value))
        db.execute("INSERT INTO queue VALUES(?,?,?,?,?)",(-value,s1,s2,a,b))
    for (a,b),value in pairs.items():push(a,b,float(value))
    next_id=len(items)
    while row:=db.execute("SELECT rowid,negative,a,b FROM queue ORDER BY negative,s1,s2,a,b LIMIT 1").fetchone():
        rowid,negative,a,b=row
        db.execute("DELETE FROM queue WHERE rowid=?",(rowid,))
        first=db.execute("SELECT members,active FROM clusters WHERE id=?",(a,)).fetchone()
        second=db.execute("SELECT members,active FROM clusters WHERE id=?",(b,)).fetchone()
        if not first[1] or not second[1]:continue
        current=score(a,b)
        if current is None or not math.isclose(current,-negative,rel_tol=0.,abs_tol=1e-15):continue
        if current<threshold:break
        members=tuple(sorted((*json.loads(first[0]),*json.loads(second[0]))))
        signature=_signature_bytes(tuple(sorted(items[index].item_id for index in members)))
        db.execute("UPDATE clusters SET active=0 WHERE id IN (?,?)",(a,b))
        db.execute("INSERT INTO clusters VALUES(?,?,?,0)",(next_id,json.dumps(members),signature))
        for (other,) in db.execute("SELECT id FROM clusters WHERE active=1 ORDER BY signature"):
            left,right=score(a,other),score(b,other)
            if left is not None and right is not None and min(left,right)>=threshold:
                push(next_id,other,min(left,right))
        db.execute("UPDATE clusters SET active=1 WHERE id=?",(next_id,))
        next_id+=1
    result=[]
    for (raw,) in db.execute("SELECT members FROM clusters WHERE active=1 ORDER BY signature"):
        indices=json.loads(raw)
        minimum=1.0
        if len(indices)>1:
            minimum=min(float(pairs[(a,b)]) for i,a in enumerate(indices) for b in indices[i+1:])
        result.append(SemanticMergeCluster(tuple(items[index].item_id for index in indices),minimum))
    represented=sorted(member for cluster in result for member in cluster.member_ids)
    if represented!=sorted(item.item_id for item in items):
        raise SemanticMergeError("semantic clustering did not preserve exact item coverage",reason_code="semantic_embedding_response_invalid")
    return tuple(result)


def _qualified_pairs(
    vectors: np.ndarray,
    *,
    threshold: float,
    block_size: int,
    workspace_dir: Path | None = None,
    items: Sequence[SemanticMergeItem] = (),
) -> Mapping[tuple[int, int], float]:
    count = int(vectors.shape[0])
    pairs = _DiskPairs(workspace_dir / "pairs.sqlite3") if workspace_dir else {}
    try:
        for left_start in range(0, count, block_size):
            if workspace_dir:_require_semantic_disk_space(workspace_dir)
            left_stop = min(count, left_start + block_size)
            left = vectors[left_start:left_stop]
            for right_start in range(left_start, count, block_size):
                right_stop = min(count, right_start + block_size)
                right = vectors[right_start:right_stop]
                scores = np.matmul(left, right.T, dtype=np.float64)
                # Provider vectors commonly cross the exact decimal boundary by a
                # few float32 ULPs. Six-decimal quantization makes the declared
                # inclusive 0.90 contract stable across the two transports.
                scores = np.round(scores, decimals=6)
                for local_left, local_right in np.argwhere(scores >= threshold):
                    first = left_start + int(local_left)
                    second = right_start + int(local_right)
                    if first >= second:
                        continue
                    if items:
                        a, b = items[first], items[second]
                        if a.system_only or b.system_only or (a.fixed and b.fixed):
                            continue
                    score = float(scores[local_left, local_right])
                    if not math.isfinite(score):
                        raise SemanticEmbeddingResponseInvalid(
                            "cosine comparison produced a non-finite value"
                        )
                    pairs[(first, second)] = min(1.0, max(-1.0, score))
    except BaseException:
        if isinstance(pairs,_DiskPairs):pairs.close()
        raise
    return pairs


def _complete_link_clusters(
    items: Sequence[SemanticMergeItem],
    pairs: Mapping[tuple[int, int], float],
    *,
    threshold: float,
) -> tuple[SemanticMergeCluster, ...]:
    if isinstance(pairs,_DiskPairs):
        return _disk_complete_link_clusters(items,pairs,threshold=threshold)
    import heapq

    count = len(items)
    members: dict[int, tuple[int, ...]] = {index: (index,) for index in range(count)}
    signatures: dict[int, tuple[str, ...]] = {
        index: (items[index].item_id,) for index in range(count)
    }
    scores: dict[tuple[int, int], float] = {}
    heap: list[tuple[float, tuple[str, ...], tuple[str, ...], int, int]] = []

    def ordered_pair(first: int, second: int) -> tuple[int, int]:
        return (first, second) if first < second else (second, first)

    def push(first: int, second: int, score: float) -> None:
        first, second = ordered_pair(first, second)
        scores[(first, second)] = score
        sig_first, sig_second = signatures[first], signatures[second]
        if sig_second < sig_first:
            sig_first, sig_second = sig_second, sig_first
        heapq.heappush(heap, (-score, sig_first, sig_second, first, second))

    for (first, second), score in pairs.items():
        push(first, second, float(score))

    active = set(range(count))
    next_cluster_id = count
    while heap:
        negative, _sig_first, _sig_second, first, second = heapq.heappop(heap)
        if first not in active or second not in active:
            continue
        key = ordered_pair(first, second)
        current = scores.get(key)
        if current is None or not math.isclose(current, -negative, rel_tol=0.0, abs_tol=1e-15):
            continue
        if current < threshold:
            break
        new_id = next_cluster_id
        next_cluster_id += 1
        new_members = tuple(sorted((*members[first], *members[second])))
        members[new_id] = new_members
        signatures[new_id] = tuple(sorted(items[index].item_id for index in new_members))
        others = sorted(active - {first, second}, key=lambda item: signatures[item])
        active.remove(first)
        active.remove(second)
        for other in others:
            first_score = scores.get(ordered_pair(first, other))
            second_score = scores.get(ordered_pair(second, other))
            if first_score is None or second_score is None:
                continue
            combined = min(first_score, second_score)
            if combined >= threshold:
                push(new_id, other, combined)
        active.add(new_id)

    clusters: list[SemanticMergeCluster] = []
    for cluster_id in sorted(active, key=lambda item: signatures[item]):
        indices = members[cluster_id]
        minimum = 1.0
        if len(indices) > 1:
            minimum = min(
                float(pairs[(first, second)])
                for offset, first in enumerate(indices)
                for second in indices[offset + 1 :]
            )
        clusters.append(
            SemanticMergeCluster(
                member_ids=tuple(items[index].item_id for index in indices),
                minimum_similarity=minimum,
            )
        )
    represented = [member for cluster in clusters for member in cluster.member_ids]
    expected = [item.item_id for item in items]
    if sorted(represented) != sorted(expected) or len(represented) != len(expected):
        raise SemanticMergeError(
            "semantic clustering did not preserve exact item coverage",
            reason_code="semantic_embedding_response_invalid",
        )
    return tuple(clusters)


def _semantic_cluster_order(
    items: Sequence[SemanticMergeItem],
    clusters: Sequence[SemanticMergeCluster],
    vectors: Any,
    *,
    leaf_size: int = SEMANTIC_ORDER_LEAF_SIZE,
    power_iterations: int = SEMANTIC_ORDER_POWER_ITERATIONS,
) -> tuple[SemanticMergeCluster, ...]:
    """Return clusters ordered so semantically related clusters are adjacent.

    Cluster centroids are bisected recursively at the median of their first
    principal direction. Power iteration starts from the first cluster in
    canonical order, projections are rounded before sorting, and ties fall back
    to canonical order, so the same vectors always give the same order. The
    order is stored in the merge decision checkpoint, so a resume never needs
    the vectors again.
    """

    canonical = tuple(clusters)
    if len(canonical) <= max(1, int(leaf_size)):
        return canonical
    row_of = {item.item_id: index for index, item in enumerate(items)}
    dimension = int(vectors.shape[1])
    # Bound the working arrays for gathering vectors and power iteration,
    # including a single cluster that contains most of the input rows.
    batch_rows = max(1, (4 * 1024 * 1024) // (dimension * 8))

    def blocks(matrix, indices):
        for start in range(0, len(indices), batch_rows):
            yield np.asarray(matrix[indices[start:start + batch_rows]], dtype=np.float64)

    def mean_rows(matrix, indices):
        total = np.zeros(dimension, dtype=np.float64)
        for block in blocks(matrix, indices):
            total += block.sum(axis=0)
        return total / len(indices)

    def bisect(centroids, indices):
        if len(indices) <= max(1, leaf_size):
            return indices
        mean = mean_rows(centroids, indices)
        for block in blocks(centroids, indices):
            block -= mean
            nonzero = np.flatnonzero(np.linalg.norm(block, axis=1) > 0)
            if len(nonzero):
                direction = block[nonzero[0]].copy()
                direction /= np.linalg.norm(direction)
                break
        else:
            return indices
        for _ in range(max(1, power_iterations)):
            updated = np.zeros(dimension, dtype=np.float64)
            for block in blocks(centroids, indices):
                block -= mean
                updated += block.T @ (block @ direction)
            norm = np.linalg.norm(updated)
            if norm == 0:
                break
            direction = updated / norm
        scores = []
        for block in blocks(centroids, indices):
            block -= mean
            scores.extend(np.round(block @ direction, 9).tolist())
        sign = -1 if scores[0] > 0 else 1
        ranked = [index for score, index in sorted((sign * value, index) for value, index in zip(scores, indices))]
        middle = len(ranked) // 2
        return bisect(centroids, ranked[:middle]) + bisect(centroids, ranked[middle:])

    def order_centroids(centroids):
        for position, cluster in enumerate(canonical):
            rows = sorted(row_of[member] for member in cluster.member_ids)
            centroid = mean_rows(vectors, rows)
            norm = np.linalg.norm(centroid)
            centroids[position] = centroid / norm if norm > 0 else centroid
        return bisect(centroids, list(range(len(canonical))))

    shape = (len(canonical), dimension)
    if isinstance(vectors, np.memmap):
        with tempfile.TemporaryFile(dir=Path(vectors.filename).parent) as scratch:
            centroid_bytes = len(canonical) * dimension * 8
            _require_semantic_disk_space(Path(vectors.filename).parent, centroid_bytes)
            centroids = np.memmap(scratch, dtype=np.float64, mode="w+", shape=shape)
            try:
                order = order_centroids(centroids)
            finally:
                centroids._mmap.close()
    else:
        order = order_centroids(np.empty(shape, dtype=np.float64))
    if sorted(order) != list(range(len(canonical))):
        raise SemanticMergeError(
            "semantic ordering did not preserve exact cluster coverage",
            reason_code="semantic_embedding_response_invalid",
        )
    return tuple(canonical[index] for index in order)


def _validated_checkpoint_clusters(
    raw: Any,
    items: Sequence[SemanticMergeItem],
) -> tuple[SemanticMergeCluster, ...]:
    try:
        rows = list(raw)
        clusters = tuple(
            SemanticMergeCluster(
                member_ids=tuple(str(value) for value in row["member_ids"]),
                minimum_similarity=float(row["minimum_similarity"]),
            )
            for row in rows
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise SemanticMergeError(
            "the semantic merge decision checkpoint has an invalid shape",
            reason_code="semantic_embedding_checkpoint_corrupt",
        ) from exc
    represented = [member for cluster in clusters for member in cluster.member_ids]
    expected = [item.item_id for item in items]
    if (
        not clusters
        or any(not cluster.member_ids for cluster in clusters)
        or any(
            not math.isfinite(cluster.minimum_similarity)
            or not -1.0 <= cluster.minimum_similarity <= 1.0
            for cluster in clusters
        )
        or len(represented) != len(set(represented))
        or sorted(represented) != sorted(expected)
    ):
        raise SemanticMergeError(
            "the semantic merge decision checkpoint failed coverage validation",
            reason_code="semantic_embedding_checkpoint_corrupt",
        )
    return clusters


async def _invoke_embedder(
    labels: list[str],
    *,
    session: AsyncQwenEmbeddingSession | None,
    embedder: Callable[[list[str]], Any] | None,
) -> Any:
    if embedder is not None:
        value = embedder(list(labels))
        return await value if inspect.isawaitable(value) else value
    if session is None:
        raise SemanticEmbeddingProviderUnavailable(
            "the semantic embedding session is unavailable"
        )
    return await session.embed_batch(labels)


async def merge_semantically_async(
    items: Sequence[SemanticMergeItem],
    *,
    stage_key: str,
    options: Mapping[str, Any] | None = None,
    checkpoint_dir: str | Path | None = None,
    limiter: AsyncRequestLimiter | None = None,
    session: AsyncQwenEmbeddingSession | None = None,
    batch_progress: Callable[[int, int], Any] | None = None,
    policy: SemanticSimilarityMergePolicy = DEFAULT_SEMANTIC_POLICY,
) -> SemanticMergeResult:
    """Embed all labels and return deterministic complete-link clusters."""

    ordered = sorted(items, key=lambda item: item.item_id)
    if not ordered:
        raise SemanticMergeError(
            "semantic merge requires at least one item",
            reason_code="semantic_embedding_response_invalid",
        )
    if len({item.item_id for item in ordered}) != len(ordered):
        raise SemanticMergeError(
            "semantic merge item identities must be unique",
            reason_code="semantic_embedding_response_invalid",
        )
    limiter = limiter or AsyncRequestLimiter(1)
    source = dict(options or {})
    embedder = source.get("semantic_embedding_callable")
    embedder = embedder if callable(embedder) else None
    provider = "injected" if embedder is not None else semantic_provider_from_options(source)
    policy = selected_policy(source, policy)
    model = semantic_model_for_provider(provider, policy)
    if session is not None and getattr(session, "model", model) != model:
        raise SemanticEmbeddingResponseInvalid("Embedding session model differs")
    input_payload = {
        "stage_key": stage_key,
        "items": [asdict(item) if item.fixed else {"item_id": item.item_id, "label": item.label}
                  for item in ordered],
        "provider": provider,
        "model": model,
        "policy": policy.snapshot(),
    }
    input_sha = semantic_sha256(input_payload)
    checkpoint = _SemanticCheckpoint(
        checkpoint_dir,
        stage_key=stage_key,
        input_sha256=input_sha,
        policy_sha256=policy.sha256(),
    )
    complete = checkpoint.load_complete()
    if complete is not None and complete.get("status") == "complete":
        clusters = _validated_checkpoint_clusters(
            complete.get("clusters"),
            ordered,
        )
        decision = dict(complete)
        decision.pop("input_sha256", None)
        decision.pop("semantic_policy_sha256", None)
        expected_decision_sha = str(decision.pop("decision_sha256", ""))
        if not expected_decision_sha or semantic_sha256(decision) != expected_decision_sha:
            raise SemanticMergeError(
                "the semantic merge decision checkpoint failed its digest check",
                reason_code="semantic_embedding_checkpoint_corrupt",
            )
        checkpoint.cleanup_vectors()
        return SemanticMergeResult(
            clusters=clusters,
            input_count=len(ordered),
            output_count=len(clusters),
            merge_count=len(ordered) - len(clusters),
            batch_count=int(complete.get("batch_count") or 0),
            comparison_count=int(complete.get("comparison_count") or 0),
            qualifying_pair_count=int(complete.get("qualifying_pair_count") or 0),
            provider=provider,
            model=model,
            dimension=policy.dimension,
            input_sha256=input_sha,
            decision_sha256=expected_decision_sha,
            provider_calls=0,
            reused_batch_count=int(complete.get("batch_count") or 0),
        )
    if complete is not None:
        raise SemanticMergeError(
            "the semantic merge decision checkpoint has an invalid status",
            reason_code="semantic_embedding_checkpoint_corrupt",
        )

    batches = [
        ordered[index : index + policy.batch_size]
        for index in range(0, len(ordered), policy.batch_size)
    ]
    async def report_batches(completed):
        if batch_progress is not None:
            result = batch_progress(completed, len(batches))
            if inspect.isawaitable(result):
                await result

    await report_batches(0)
    vectors_by_batch: list[np.ndarray] = []
    workspace = source.get("semantic_workspace_dir")
    disk_vectors = None
    if workspace:
        workspace = Path(workspace) / input_sha
        try:
            workspace.mkdir(parents=True,exist_ok=True)
            _require_semantic_disk_space(workspace,_semantic_disk_estimate(len(ordered),policy.dimension,max(len(item.item_id.encode("utf-8")) for item in ordered)))
            disk_vectors = np.memmap(workspace/"vectors.dat",mode="w+",dtype=np.float32,shape=(len(ordered),policy.dimension))
        except OSError as exc:
            raise SemanticMergeError("Cannot create semantic scratch storage", reason_code="semantic_workspace_storage") from exc
    async def retain_batch(batch_index,vectors):
        if disk_vectors is None:
            vectors_by_batch.append(vectors)
        else:
            start=batch_index*policy.batch_size
            disk_vectors[start:start+len(vectors)]=vectors
        await report_batches(batch_index + 1)
    provider_calls = 0
    reused_batches = 0
    delays = async_retry_delays(source)

    owned_session = None
    if embedder is None and session is None:
        owned_session = AsyncQwenEmbeddingSession(
            source,
            policy=policy,
            transport=source.get("_embedding_async_transport")
            or source.get("_async_transport"),
        )
        session = await owned_session.__aenter__()
    try:
        for batch_index, batch in enumerate(batches):
            cached = checkpoint.load_batch(batch_index)
            if cached is not None:
                _head, cached_vectors = cached
                try:
                    validated = _validated_vectors(
                        cached_vectors,
                        expected_count=len(batch),
                        dimension=policy.dimension,
                    )
                except SemanticEmbeddingResponseInvalid as exc:
                    raise SemanticMergeError(
                        "a cached semantic embedding batch failed validation",
                        reason_code="semantic_embedding_checkpoint_corrupt",
                        batch_id=f"EMBED-B{batch_index:06d}",
                    ) from exc
                await retain_batch(batch_index,validated)
                reused_batches += 1
                continue
            cycle, next_attempt, completed_calls = checkpoint.batch_state(batch_index)
            calls_in_cycle = next_attempt - 1
            labels = [item.label for item in batch]
            last_code = "semantic_embedding_provider_unavailable"
            for attempt_index in range(next_attempt, policy.max_batch_attempts + 1):
                delay = delays[min(attempt_index - 1, len(delays) - 1)]
                if delay > 0:
                    await asyncio.sleep(delay)
                ledger = source.get("_embedding_ledger") if provider == "openrouter" else None
                try:
                    if ledger:
                        from .embedding_ranges import embed_ranges, release_ranges
                        vectors, physical, completed_calls = await embed_ranges(
                            ledger, identity=input_sha, batch=batch_index, labels=labels,
                            policy=policy, limiter=limiter, validate=_validated_vectors,
                            invoke=lambda subset: _invoke_embedder(subset, session=session, embedder=None),
                            check=source.get("_cancellation_check"),
                            renewal=source.get("_embedding_renewal", 0),
                            approve_uncertain=source.get("_approve_uncertain", False))
                        provider_calls += physical
                        calls_in_cycle += physical
                    else:
                        provider_calls += 1
                        completed_calls += 1
                        calls_in_cycle += 1
                        raw, _metrics = await limiter.invoke(
                            lambda: _invoke_embedder(labels, session=session, embedder=embedder),
                            request_context={"stage": "semantic_embedding", "batch_id": f"EMBED-B{batch_index:06d}"},
                        )
                        vectors = _validated_vectors(raw, expected_count=len(batch), dimension=policy.dimension)
                except ProviderPaused as exc:
                    from dataclasses import replace
                    raise ProviderPaused(replace(exc.failure,
                        actual_provider_calls=provider_calls + exc.failure.actual_provider_calls,
                        bundle_id=f"EMBED-B{batch_index:06d}")) from exc
                except Exception as exc:
                    from ..reflection_execution_control import ReflectionCancellationRequested, ReflectionWorkerRuntimeError
                    cause = exc.cause if isinstance(exc, AsyncInvocationError) else exc
                    if isinstance(cause, (ReflectionCancellationRequested, ReflectionWorkerRuntimeError)):
                        raise cause
                    if ledger:
                        physical = getattr(exc, "embedding_dispatches", 0)
                        provider_calls += physical
                        calls_in_cycle += physical
                        completed_calls = getattr(exc, "embedding_batch_total", completed_calls)
                    if isinstance(cause, sqlite3.DatabaseError) and not isinstance(cause, sqlite3.OperationalError):
                        raise SemanticMergeError("Embedding journal failed validation",
                            reason_code="semantic_embedding_checkpoint_corrupt") from exc
                    if isinstance(cause, (sqlite3.Error, OSError)):
                        raise SemanticMergeError("Embedding storage unavailable",
                            reason_code="semantic_workspace_storage") from exc
                    if limiter is not None and not isinstance(exc, AsyncInvocationError):
                        limiter.record_result(success=False)
                    cause = exc.cause if isinstance(exc, AsyncInvocationError) else exc
                    last_code = (
                        "semantic_embedding_response_invalid"
                        if isinstance(cause, SemanticEmbeddingResponseInvalid)
                        else "semantic_embedding_provider_unavailable"
                    )
                    checkpoint.save_attempt(
                        batch_index,
                        retry_cycle=cycle,
                        attempt_index=attempt_index,
                        status="provider_failed" if "provider" in last_code else "invalid",
                        error_code=last_code,
                    )
                    checkpoint.save_batch_head(
                        batch_index,
                        status="pending",
                        retry_cycle=cycle,
                        next_attempt_index=attempt_index + 1,
                        completed_provider_calls=completed_calls,
                        error_code=last_code,
                    )
                    if attempt_index < policy.max_batch_attempts:
                        if limiter is not None:
                            limiter.record_retry()
                        continue
                    raise SemanticMergeError(
                        "semantic embedding retry cycle exhausted",
                        reason_code=last_code,
                        batch_id=f"EMBED-B{batch_index:06d}",
                        actual_provider_calls=calls_in_cycle,
                    ) from exc
                if limiter is not None:
                    limiter.record_result(success=True)
                checkpoint.save_attempt(
                    batch_index,
                    retry_cycle=cycle,
                    attempt_index=attempt_index,
                    status="validated",
                    error_code="",
                )
                checkpoint.save_batch_head(
                    batch_index,
                    status="validated",
                    retry_cycle=cycle,
                    next_attempt_index=attempt_index + 1,
                    completed_provider_calls=completed_calls,
                    vectors=vectors,
                )
                if ledger:
                    release_ranges(ledger, input_sha, batch_index)
                await retain_batch(batch_index,vectors)
                break
    except BaseException:
        if disk_vectors is not None:
            disk_vectors._mmap.close()
            (workspace/"vectors.dat").unlink(missing_ok=True)
        raise
    finally:
        if owned_session is not None:
            await owned_session.__aexit__(None, None, None)

    vectors = disk_vectors if disk_vectors is not None else np.concatenate(vectors_by_batch, axis=0)
    pairs = None
    try:
        if disk_vectors is not None:
            disk_vectors.flush()
        pairs = _qualified_pairs(
            vectors,
            threshold=policy.threshold,
            block_size=policy.batch_size,
            workspace_dir=workspace if disk_vectors is not None else None,
            items=ordered,
        )
        clusters = _complete_link_clusters(ordered, pairs, threshold=policy.threshold)
        clusters = _semantic_cluster_order(ordered, clusters, vectors)
        qualifying_pair_count=len(pairs)
    except (OSError,sqlite3.Error) as exc:
        if disk_vectors is None:raise
        raise SemanticMergeError(
            "Semantic scratch storage failed. Check available disk space and permissions, then resume from validated embedding checkpoints.",
            reason_code="semantic_workspace_storage",
            actual_provider_calls=provider_calls,
        ) from exc
    finally:
        if isinstance(pairs,_DiskPairs):pairs.close()
        if disk_vectors is not None:
            disk_vectors._mmap.close()
            (workspace/"vectors.dat").unlink(missing_ok=True)
    decision = {
        "status": "complete",
        "clusters": [asdict(cluster) for cluster in clusters],
        "batch_count": len(batches),
        "comparison_count": len(ordered) * (len(ordered) - 1) // 2,
        "qualifying_pair_count": qualifying_pair_count,
        "provider": provider,
        "model": model,
        "dimension": policy.dimension,
    }
    decision_sha = semantic_sha256(decision)
    checkpoint.save_complete({**decision, "decision_sha256": decision_sha})
    checkpoint.cleanup_vectors()
    return SemanticMergeResult(
        clusters=clusters,
        input_count=len(ordered),
        output_count=len(clusters),
        merge_count=len(ordered) - len(clusters),
        batch_count=len(batches),
        comparison_count=decision["comparison_count"],
        qualifying_pair_count=qualifying_pair_count,
        provider=provider,
        model=model,
        dimension=policy.dimension,
        input_sha256=input_sha,
        decision_sha256=decision_sha,
        provider_calls=provider_calls,
        reused_batch_count=reused_batches,
    )


def merge_semantically(
    items: Sequence[SemanticMergeItem],
    **kwargs: Any,
) -> SemanticMergeResult:
    """Synchronous compatibility boundary around the async implementation."""

    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None
    if running_loop is not None:
        raise RuntimeError(
            "merge_semantically cannot run inside an active event loop; await "
            "merge_semantically_async instead"
        )
    return asyncio.run(merge_semantically_async(items, **kwargs))


def semantic_policy_compatibility_payload(options=None) -> dict[str, Any]:
    return {
        **selected_policy(options).snapshot(),
        "threshold_boundary": "greater_than_or_equal",
        "similarity_quantization": "cosine_float64_rounded_6_decimals",
        "comparison_scope": "all_pairs_across_all_batches",
        "cluster_order": "centroid_principal_bisection_checkpointed",
        "batch_transport": "maximum_400_vectors",
        "provider_binding": "consolidation_role_provider_no_fallback",
        "failure_policy": "recoverable_pause_no_skip",
    }


__all__ = [
    "AsyncQwenEmbeddingSession",
    "DEFAULT_SEMANTIC_POLICY",
    "OLLAMA_EMBEDDING_MODEL",
    "OPENROUTER_EMBEDDING_MODEL",
    "SEMANTIC_CLUSTER_VERSION",
    "SEMANTIC_EMBEDDING_BATCH_SIZE",
    "SEMANTIC_EMBEDDING_DIMENSION",
    "SEMANTIC_MAX_BATCH_ATTEMPTS",
    "SEMANTIC_MERGE_VERSION",
    "SEMANTIC_ORDER_VERSION",
    "SEMANTIC_SIMILARITY_THRESHOLD",
    "SEMANTIC_TEXT_VERSION",
    "SemanticEmbeddingProviderUnavailable",
    "SemanticEmbeddingResponseInvalid",
    "SemanticMergeCluster",
    "SemanticMergeError",
    "SemanticMergeItem",
    "SemanticMergeResult",
    "SemanticSimilarityMergePolicy",
    "merge_semantically",
    "merge_semantically_async",
    "open_qwen_embedding_session",
    "semantic_model_for_provider",
    "semantic_policy_compatibility_payload",
    "semantic_provider_from_options",
    "semantic_sha256",
]
