"""Embedding-based pathway retrieval for memory-pathway chat.

The module is deliberately independent from Streamlit.  A UI owns one
``ChatRAGRegistry`` for the lifetime of its session; the registry shares model
instances across compatible agents while retaining a distinct immutable vector
index for every run/agent/pathspace/settings identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from concurrent.futures import Future
import hashlib
import json
import math
import threading
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from pre_simulation.pathway_builder.algorithms.algo_2_redundancy import (
    DEFAULT_BI_ENCODER_MODEL,
    DEFAULT_OPENROUTER_BI_ENCODER_BATCH_SIZE,
)
from pre_simulation.pathway_builder.agents.chat_agent import (
    enumerate_pathways,
    format_enumerated_pathway_for_prompt,
)
from pre_simulation.pathway_builder.retrieval.openrouter_embeddings import (
    LOCAL_EMBEDDING_PROVIDER,
    OPENROUTER_OPENAI_EMBEDDING_MODEL,
    OPENROUTER_EMBEDDING_PROVIDER,
    OpenRouterEmbeddingEncoder,
    hosted_effective_dimensions,
    validate_saved_dimensions,
    normalise_embedding_provider,
    normalise_openrouter_model,
    normalise_parallel_requests,
)


DEFAULT_CHAT_RAG_MODEL = DEFAULT_BI_ENCODER_MODEL
DEFAULT_CHAT_RAG_TOP_K = 15


class ChatRAGError(RuntimeError):
    """Raised when a pathway index or retrieval operation cannot complete."""


@dataclass(frozen=True)
class ChatRAGSettings:
    """Configuration that controls pathway and query embeddings."""

    model_name: str = DEFAULT_CHAT_RAG_MODEL
    device: str = "auto"
    batch_size: int | None = None
    normalize_embeddings: bool = True
    truncate_dim: int = 0
    top_k: int = DEFAULT_CHAT_RAG_TOP_K
    embedding_provider: str = LOCAL_EMBEDDING_PROVIDER
    prompt_name: str = ""
    prompt: str = ""
    attention: str = "default"
    parallel_requests: int | None = None

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ChatRAGSettings":
        settings = cls(**{f.name: payload[f.name] for f in fields(cls) if f.name in payload}).normalized()
        validate_saved_dimensions(payload, "effective_dimensions", settings.effective_dimensions)
        return settings

    @property
    def effective_dimensions(self) -> int | None:
        return hosted_effective_dimensions(self.embedding_provider, self.model_name, self.truncate_dim)

    def normalized(self) -> "ChatRAGSettings":
        embedding_provider = normalise_embedding_provider(
            self.embedding_provider
        )
        model_name = (
            normalise_openrouter_model(self.model_name)
            if embedding_provider == OPENROUTER_EMBEDDING_PROVIDER
            else str(self.model_name or DEFAULT_CHAT_RAG_MODEL).strip()
        )
        device = str(self.device or "auto").strip().lower()
        if device not in {"auto", "cpu", "mps", "cuda"}:
            device = "auto"
        openai_hosted = (
            embedding_provider == OPENROUTER_EMBEDDING_PROVIDER and model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL
        )
        if openai_hosted:
            batch_size = self.batch_size if self.batch_size is not None else DEFAULT_OPENROUTER_BI_ENCODER_BATCH_SIZE
            if type(batch_size) is not int or not 1 <= batch_size <= 512:
                raise ValueError("OpenAI embedding batch size must be an integer from 1 to 512.")
            parallel_requests = normalise_parallel_requests(self.parallel_requests, model=model_name)
        else:
            try:
                batch_size = max(1, min(4096, int(self.batch_size or 200)))
            except (TypeError, ValueError):
                batch_size = 200
            parallel_requests = 1
        try:
            truncate_dim = int(self.truncate_dim or 0)
        except (TypeError, ValueError):
            truncate_dim = 0
        maximum_dimension = (
            4096
            if embedding_provider == OPENROUTER_EMBEDDING_PROVIDER
            else 2560
        )
        truncate_dim = (
            0
            if truncate_dim <= 0
            else max(32, min(maximum_dimension, truncate_dim))
        )
        prompt_name = str(self.prompt_name or "").strip()
        prompt = str(self.prompt or "").strip()
        if openai_hosted:
            if type(self.truncate_dim) is not int or self.truncate_dim not in (0, 3072):
                raise ValueError("OpenAI pathway retrieval uses its native 3072 dimensions.")
            truncate_dim, prompt, prompt_name = 0, "", ""
            device = "auto"
        attention = str(self.attention or "default").strip().lower()
        if (
            embedding_provider == OPENROUTER_EMBEDDING_PROVIDER
            or attention not in {"default", "sdpa", "flash_attention_2"}
        ):
            attention = "default"
        try:
            top_k = max(1, int(self.top_k or DEFAULT_CHAT_RAG_TOP_K))
        except (TypeError, ValueError):
            top_k = DEFAULT_CHAT_RAG_TOP_K
        return ChatRAGSettings(
            embedding_provider=embedding_provider,
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            parallel_requests=parallel_requests,
            normalize_embeddings=bool(self.normalize_embeddings),
            truncate_dim=truncate_dim,
            prompt_name=prompt_name,
            prompt=prompt,
            attention=attention,
            top_k=top_k,
        )

    def embedding_fingerprint(self) -> str:
        settings = self.normalized()
        payload = {
            "embedding_provider": settings.embedding_provider,
            "model_name": settings.model_name,
            "device": settings.device,
            "batch_size": settings.batch_size,
            "normalize_embeddings": settings.normalize_embeddings,
            "truncate_dim": settings.truncate_dim,
            "prompt_name": settings.prompt_name,
            "prompt": settings.prompt,
            "attention": settings.attention,
        }
        if settings.embedding_provider == OPENROUTER_EMBEDDING_PROVIDER and settings.model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL:
            # Request scheduling cannot change the vector space. Preserve existing Qwen keys.
            del payload["batch_size"]
        return _sha256_json(payload)


@dataclass(frozen=True)
class RetrievalQuery:
    """One validated decomposition question supplied to vector retrieval."""

    query_id: str
    domains: tuple[str, ...]
    question: str

    def as_dict(self) -> dict:
        return {
            "query_id": self.query_id,
            "domains": list(self.domains),
            "question": self.question,
        }


@dataclass(frozen=True)
class RetrievalHit:
    """One ranked query-to-pathway match."""

    pid: int
    query_id: str
    rank: int
    similarity: float

    def as_dict(self) -> dict:
        return {
            "pid": int(self.pid),
            "query_id": self.query_id,
            "rank": int(self.rank),
            "similarity": float(self.similarity),
        }


@dataclass
class AgentPathwayIndex:
    """One immutable, full-pathspace embedding matrix for a run/agent."""

    index_key: str
    run_identity: str
    agent_id: str
    pathway_fingerprint: str
    settings_fingerprint: str
    entries: tuple[dict, ...]
    embeddings: np.ndarray
    build_number: int

    @property
    def pathway_count(self) -> int:
        return len(self.entries)


@dataclass
class ChatRetrievalResult:
    """Retrieved stable pathway entries plus complete audit metadata."""

    enumerated_pathways: list[dict] = field(default_factory=list)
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

    def diagnostics(self) -> dict:
        retrieved_pathways = []
        for entry in self.enumerated_pathways:
            retrieved_pathways.append({
                "pid": int(entry["pid"]),
                "kind": str(entry.get("kind", "pathway")),
                "depth": int(entry.get("group_size", 0) or 0),
                "label": str(entry.get("label", "")),
                "variables": [
                    str(variable)
                    for variable in entry.get("variables", []) or []
                ],
                "mechanism": str(entry.get("reasoning", "")),
                "llm_input": format_enumerated_pathway_for_prompt(entry),
            })
        return {
            "status": self.status,
            "queries": [query.as_dict() for query in self.queries],
            "pathspace_count": int(self.pathspace_count),
            "retrieved_count": len(self.enumerated_pathways),
            "index_cache_hit": bool(self.index_cache_hit),
            "model_cache_hit": bool(self.model_cache_hit),
            "pathways_embedded": int(self.pathways_embedded),
            "pathway_count": int(self.pathspace_count),
            "index_build_count": int(self.index_build_count),
            "index_key": self.index_key,
            "used_full_pathspace": bool(self.used_full_pathspace),
            "hits": [hit.as_dict() for hit in self.hits],
            "retrieved_pathways": retrieved_pathways,
        }


def _sha256_json(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalise_mechanism(value: Any) -> str:
    return " ".join(str(value or "").split())


def _pathway_fingerprint(entries: Iterable[dict]) -> str:
    return _sha256_json([
        {
            "pid": int(entry.get("pid", 0) or 0),
            "reasoning": _normalise_mechanism(entry.get("reasoning", "")),
        }
        for entry in entries
    ])


def _coerce_embedding_matrix(values: Any, expected_count: int) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    if expected_count == 0:
        return np.empty((0, 0), dtype=np.float32)
    if matrix.ndim == 1 and expected_count == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[0] != expected_count:
        raise ChatRAGError(
            "Encoder returned an embedding matrix with an unexpected shape."
        )
    if matrix.shape[1] <= 0 or not np.isfinite(matrix).all():
        raise ChatRAGError("Encoder returned invalid pathway embeddings.")
    return matrix


def _cosine_rows(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.size == 0 or right.size == 0:
        return np.empty((left.shape[0], right.shape[0]), dtype=np.float32)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ChatRAGError("Pathway and query embedding dimensions do not match.")
    left_norms = np.linalg.norm(left, axis=1, keepdims=True)
    right_norms = np.linalg.norm(right, axis=1, keepdims=True)
    left_safe = np.divide(
        left,
        left_norms,
        out=np.zeros_like(left, dtype=np.float32),
        where=left_norms > 0,
    )
    right_safe = np.divide(
        right,
        right_norms,
        out=np.zeros_like(right, dtype=np.float32),
        where=right_norms > 0,
    )
    similarities = np.matmul(left_safe, right_safe.T)
    return np.clip(similarities, -1.0, 1.0)


def _default_encoder_factory(
    settings: ChatRAGSettings,
    openrouter_config_provider=None,
):
    if settings.embedding_provider == OPENROUTER_EMBEDDING_PROVIDER:
        return OpenRouterEmbeddingEncoder(
            (
                openrouter_config_provider
                if openrouter_config_provider is not None
                else {}
            ),
            model=settings.model_name,
            parallel_requests=settings.parallel_requests,
        )

    from sentence_transformers import SentenceTransformer

    kwargs = {}
    if settings.device != "auto":
        kwargs["device"] = settings.device
    if settings.attention != "default":
        kwargs["model_kwargs"] = {
            "attn_implementation": settings.attention,
        }
    return SentenceTransformer(settings.model_name, **kwargs)


class ChatRAGRegistry:
    """Session-lifetime model and per-agent pathway-index registry."""

    def __init__(
        self,
        encoder_factory: Callable | None = None,
        *,
        openrouter_config_provider=None,
        remote_concurrency: int = 1,
    ):
        self.encoder_factory = encoder_factory
        self.openrouter_config_provider = openrouter_config_provider
        self._encoders: dict[tuple[str, int], Any] = {}
        self._indexes: dict[str, AgentPathwayIndex] = {}
        self._lock = threading.RLock()
        self._index_build_count = 0
        self._builds = {}
        self._encoder_locks = {}
        self._remote_slots = threading.BoundedSemaphore(max(1, int(remote_concurrency)))

    @property
    def index_build_count(self) -> int:
        with self._lock:
            return int(self._index_build_count)

    @property
    def index_count(self) -> int:
        with self._lock:
            return len(self._indexes)

    def _encoder(self, settings: ChatRAGSettings) -> tuple[Any, bool]:
        settings = settings.normalized()
        fingerprint = (settings.embedding_fingerprint(), settings.parallel_requests)
        with self._lock:
            if fingerprint in self._encoders:
                return self._encoders[fingerprint], True
            try:
                if self.encoder_factory is None:
                    encoder = _default_encoder_factory(
                        settings,
                        self.openrouter_config_provider,
                    )
                else:
                    encoder = self.encoder_factory(settings)
            except Exception as exc:
                raise ChatRAGError(f"Could not load retrieval model {settings.model_name}: {exc}") from exc
            self._encoders[fingerprint] = encoder
            return encoder, False

    @staticmethod
    def _encode_with(
        encoder: Any,
        texts: list[str],
        settings: ChatRAGSettings,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        kwargs = {
            "batch_size": settings.batch_size,
            "show_progress_bar": False,
            "convert_to_numpy": True,
            "normalize_embeddings": settings.normalize_embeddings,
        }
        if settings.truncate_dim > 0:
            kwargs["truncate_dim"] = settings.truncate_dim
        if settings.prompt:
            kwargs["prompt"] = settings.prompt
        elif settings.prompt_name:
            kwargs["prompt_name"] = settings.prompt_name
        try:
            values = encoder.encode(texts, **kwargs)
        except Exception as exc:
            raise ChatRAGError(f"Embedding failed for {settings.model_name}: {exc}") from exc
        return _coerce_embedding_matrix(values, len(texts))

    def encode_queries(
        self,
        texts: list[str],
        settings: ChatRAGSettings,
    ) -> tuple[np.ndarray, bool]:
        settings = settings.normalized()
        encoder, model_cache_hit = self._encoder(settings)
        matrix = self._encode_guarded(encoder, list(texts), settings)
        return matrix, model_cache_hit

    def _encode_guarded(self, encoder, texts, settings):
        if settings.embedding_provider == OPENROUTER_EMBEDDING_PROVIDER:
            # Survey respondents share this encoder. Its semaphore bounds actual
            # OpenAI HTTP calls, including concurrent document and query batches.
            if settings.model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL and isinstance(encoder, OpenRouterEmbeddingEncoder):
                return self._encode_with(encoder, texts, settings)
            guard = self._remote_slots
        else:
            with self._lock:
                guard = self._encoder_locks.setdefault(settings.embedding_fingerprint(), threading.Lock())
        with guard:
            return self._encode_with(encoder, texts, settings)

    def close(self):
        """Release worker-owned hosted request pools after all retrieval tasks finish."""
        with self._lock:
            encoders = list(self._encoders.values())
            self._encoders.clear()
            self._indexes.clear()
            self._encoder_locks.clear()
        for encoder in encoders:
            if isinstance(encoder, OpenRouterEmbeddingEncoder):
                encoder.close()

    def release_agent(self, agent_id):
        """Release a finished survey respondent's indexes, retaining shared models."""
        with self._lock:
            for key in [k for k, value in self._indexes.items() if value.agent_id == str(agent_id)]:
                del self._indexes[key]

    def get_or_build_index(
        self,
        *,
        run_identity: Any,
        agent_id: Any,
        pathways: list[dict],
        settings: ChatRAGSettings,
    ) -> tuple[AgentPathwayIndex, bool, bool, int]:
        settings = settings.normalized()
        entries = tuple(dict(entry) for entry in enumerate_pathways(pathways or []))
        pathway_fingerprint = _pathway_fingerprint(entries)
        settings_fingerprint = settings.embedding_fingerprint()
        run_key = json.dumps(run_identity, sort_keys=True, default=str)
        agent_key = str(agent_id)
        index_key = _sha256_json({
            "run_identity": run_key,
            "agent_id": agent_key,
            "pathway_fingerprint": pathway_fingerprint,
            "settings_fingerprint": settings_fingerprint,
        })

        with self._lock:
            existing = self._indexes.get(index_key)
            if existing is not None:
                return existing, True, (settings_fingerprint, settings.parallel_requests) in self._encoders, 0
            pending = self._builds.get(index_key)
            owns_build = pending is None
            if owns_build:
                pending = self._builds[index_key] = Future()
        if not owns_build:
            return pending.result(), True, True, 0
        try:
            model_cache_hit = False
            if entries:
                encoder, model_cache_hit = self._encoder(settings)
                mechanisms = [_normalise_mechanism(entry.get("reasoning", "")) for entry in entries]
                if any(not mechanism for mechanism in mechanisms):
                    raise ChatRAGError("Cannot index an empty pathway mechanism.")
                embeddings = self._encode_guarded(encoder, mechanisms, settings)
            else:
                embeddings = np.empty((0, 0), dtype=np.float32)
            with self._lock:
                self._index_build_count += 1
                index = AgentPathwayIndex(
                    index_key=index_key, run_identity=run_key, agent_id=agent_key,
                    pathway_fingerprint=pathway_fingerprint, settings_fingerprint=settings_fingerprint,
                    entries=entries, embeddings=embeddings, build_number=self._index_build_count,
                )
                self._indexes[index_key] = index
                pending.set_result(index)
            return index, False, model_cache_hit, len(entries)
        except BaseException as exc:
            pending.set_exception(exc)
            raise
        finally:
            with self._lock:
                self._builds.pop(index_key, None)


class ChatRAG:
    """Retrieve stable pathway entries from a session-scoped registry."""

    def __init__(
        self,
        registry: ChatRAGRegistry,
        settings: ChatRAGSettings | None = None,
    ):
        self.registry = registry
        self.settings = (settings or ChatRAGSettings()).normalized()

    @staticmethod
    def _validated_queries(queries: Iterable[RetrievalQuery]) -> list[RetrievalQuery]:
        validated = []
        for index, query in enumerate(queries or [], start=1):
            if not isinstance(query, RetrievalQuery):
                raise ChatRAGError("Retrieval queries must be RetrievalQuery values.")
            question = _normalise_mechanism(query.question)
            if not question:
                raise ChatRAGError("Retrieval questions cannot be empty.")
            query_id = str(query.query_id or f"Q{index}").strip() or f"Q{index}"
            validated.append(RetrievalQuery(
                query_id=query_id,
                domains=tuple(str(domain) for domain in query.domains),
                question=question,
            ))
        return validated

    def retrieve(
        self,
        *,
        run_identity: Any,
        agent_id: Any,
        pathways: list[dict],
        queries: Iterable[RetrievalQuery],
        allow_full_pathspace_fallback: bool = True,
        per_query_limit: int | None = None,
        total_pathway_limit: int | None = None,
    ) -> ChatRetrievalResult:
        for name, limit in (("per_query_limit", per_query_limit), ("total_pathway_limit", total_pathway_limit)):
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError(f"{name} must be a positive integer")
        queries = self._validated_queries(queries)
        if not queries:
            entries = [dict(entry) for entry in enumerate_pathways(pathways or [])]
            if not allow_full_pathspace_fallback:
                return ChatRetrievalResult(
                    enumerated_pathways=[],
                    queries=[],
                    hits=[],
                    status="facts_only_empty_query",
                    pathspace_count=len(entries),
                    index_cache_hit=False,
                    model_cache_hit=False,
                    pathways_embedded=0,
                    index_build_count=self.registry.index_build_count,
                    index_key="",
                    used_full_pathspace=False,
                )
            return ChatRetrievalResult(
                enumerated_pathways=entries,
                queries=[],
                hits=[],
                status="full_pathspace_empty_query",
                pathspace_count=len(entries),
                index_cache_hit=False,
                model_cache_hit=False,
                pathways_embedded=0,
                index_build_count=self.registry.index_build_count,
                index_key="",
                used_full_pathspace=True,
            )

        index, index_cache_hit, index_model_hit, pathways_embedded = (
            self.registry.get_or_build_index(
                run_identity=run_identity,
                agent_id=agent_id,
                pathways=pathways,
                settings=self.settings,
            )
        )
        if not index.entries:
            return ChatRetrievalResult(
                enumerated_pathways=[],
                queries=queries,
                hits=[],
                status="empty_pathspace",
                pathspace_count=0,
                index_cache_hit=index_cache_hit,
                model_cache_hit=index_model_hit,
                pathways_embedded=pathways_embedded,
                index_build_count=self.registry.index_build_count,
                index_key=index.index_key,
                used_full_pathspace=False,
            )

        hits: list[RetrievalHit] = []
        best_by_pid: dict[int, float] = {}
        entry_by_pid = {
            int(entry["pid"]): dict(entry)
            for entry in index.entries
        }
        pids = [int(entry["pid"]) for entry in index.entries]
        top_k = min(per_query_limit if per_query_limit is not None else self.settings.top_k, len(index.entries))
        query_model_hit = True
        batch_size = 32 if per_query_limit is not None or total_pathway_limit is not None else len(queries)
        for start in range(0, len(queries), batch_size):
            batch = queries[start:start + batch_size]
            query_matrix, cache_hit = self.registry.encode_queries([query.question for query in batch], self.settings)
            query_model_hit = query_model_hit and cache_hit
            similarities = _cosine_rows(query_matrix, index.embeddings)
            for query_position, query in enumerate(batch):
                ranked_positions = sorted(
                    range(len(index.entries)),
                    key=lambda position: (
                        -float(similarities[query_position, position]),
                        pids[position],
                    ),
                )[:top_k]
                for rank, position in enumerate(ranked_positions, start=1):
                    pid = pids[position]
                    similarity = float(similarities[query_position, position])
                    if not math.isfinite(similarity):
                        similarity = 0.0
                    hits.append(RetrievalHit(
                        pid=pid,
                        query_id=query.query_id,
                        rank=rank,
                        similarity=similarity,
                    ))
                    best_by_pid[pid] = max(best_by_pid.get(pid, -1.0), similarity)

        ordered_pids = sorted(
            best_by_pid,
            key=lambda pid: (-best_by_pid[pid], pid),
        )
        if total_pathway_limit is not None:
            ordered_pids = ordered_pids[:total_pathway_limit]
        return ChatRetrievalResult(
            enumerated_pathways=[entry_by_pid[pid] for pid in ordered_pids],
            queries=queries,
            hits=hits,
            status="retrieved",
            pathspace_count=index.pathway_count,
            index_cache_hit=index_cache_hit,
            model_cache_hit=bool(index_model_hit and query_model_hit),
            pathways_embedded=pathways_embedded,
            index_build_count=self.registry.index_build_count,
            index_key=index.index_key,
            used_full_pathspace=False,
        )


__all__ = [
    "AgentPathwayIndex",
    "ChatRAG",
    "ChatRAGError",
    "ChatRAGRegistry",
    "ChatRAGSettings",
    "ChatRetrievalResult",
    "DEFAULT_CHAT_RAG_MODEL",
    "DEFAULT_CHAT_RAG_TOP_K",
    "RetrievalHit",
    "RetrievalQuery",
]
