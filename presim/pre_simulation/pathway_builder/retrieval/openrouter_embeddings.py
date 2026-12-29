"""Shared OpenRouter embedding adapter for memory-pathway consumers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from email.utils import parsedate_to_datetime
from functools import lru_cache
from itertools import chain
import threading
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests


LOCAL_EMBEDDING_PROVIDER = "local"
OPENROUTER_EMBEDDING_PROVIDER = "openrouter"
OPENROUTER_EMBEDDING_MODEL = "qwen/qwen3-embedding-8b"
OPENROUTER_OPENAI_EMBEDDING_MODEL = "openai/text-embedding-3-large"
OPENAI_INPUT_TOKEN_LIMIT = 8192
OPENAI_REQUEST_TOKEN_LIMIT = 300_000
OPENROUTER_EMBEDDINGS_ENDPOINT = "https://openrouter.ai/api/v1/embeddings"
QWEN_QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that "
    "answer the query\nQuery:"
)
OPENROUTER_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "llm API" / "openrouter.json"
)


class OpenRouterEmbeddingError(RuntimeError):
    """Raised when an OpenRouter embedding request or response is invalid."""


class OpenRouterEmbeddingTransientError(OpenRouterEmbeddingError):
    def __init__(self, message: str, retry_after: float):
        super().__init__(message)
        self.retry_after = retry_after


class OpenRouterEmbeddingRateLimit(OpenRouterEmbeddingTransientError):
    """A single provider slice was rate-limited."""


def _retry_after(response) -> float:
    value = getattr(response, "headers", {}).get("Retry-After", 0)
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            return max(0.0, parsedate_to_datetime(str(value)).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return 0.0


def normalise_embedding_provider(value: Any) -> str:
    """Return the supported embedding provider name, defaulting to local."""
    return (
        OPENROUTER_EMBEDDING_PROVIDER
        if str(value or "").strip().lower() == OPENROUTER_EMBEDDING_PROVIDER
        else LOCAL_EMBEDDING_PROVIDER
    )


def normalise_openrouter_model(model: Any) -> str:
    # Older settings constructors supply the local default for every provider.
    name = str(model or "").strip().lower()
    if name in {"", "qwen/qwen3-embedding-4b", OPENROUTER_EMBEDDING_MODEL}:
        return OPENROUTER_EMBEDDING_MODEL
    if name == OPENROUTER_OPENAI_EMBEDDING_MODEL:
        return name
    raise ValueError(f"Unsupported OpenRouter embedding model: {model!r}")


def openrouter_max_dimensions(model: str) -> int:
    return 3072 if normalise_openrouter_model(model) == OPENROUTER_OPENAI_EMBEDDING_MODEL else 4096


def _requested_dimensions(truncate_dim: Any, native_width: int) -> int:
    try:
        value = int(truncate_dim or 0)
    except (TypeError, ValueError):
        value = 0
    return 0 if value <= 0 else max(32, min(native_width, value))


def hosted_effective_dimensions(provider: str, model: str, truncate_dim: int) -> int | None:
    """Resolve the width that the hosted encoder requests and checks."""
    if normalise_embedding_provider(provider) != OPENROUTER_EMBEDDING_PROVIDER:
        return None
    native_width = openrouter_max_dimensions(model)
    if normalise_openrouter_model(model) == OPENROUTER_OPENAI_EMBEDDING_MODEL:
        if type(truncate_dim) is not int or truncate_dim not in (0, native_width):
            raise ValueError(f"OpenAI embeddings require their native {native_width} dimensions.")
        return native_width
    return _requested_dimensions(truncate_dim, native_width) or native_width


def validate_saved_dimensions(payload: Mapping, key: str, expected: int | None) -> None:
    if expected is not None and key in payload:
        recorded = payload[key]
        if type(recorded) is not int or recorded != expected:
            raise ValueError(f"{key} must match the resolved embedding width of {expected}.")


def normalise_parallel_requests(value: Any, model: str = OPENROUTER_EMBEDDING_MODEL) -> int:
    if normalise_openrouter_model(model) != OPENROUTER_OPENAI_EMBEDDING_MODEL:
        return 1
    if value is None:
        return 12
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 16:
        raise ValueError("Parallel embedding requests must be an integer from 1 to 16.")
    return value


@lru_cache(maxsize=1)
def _openai_tokenizer():
    import tiktoken
    return tiktoken.get_encoding("cl100k_base")


def _openai_chunks(texts, size):
    """Use cheap byte bounds first and exact token counts at API boundaries."""
    batch = []
    tokens = 0
    exact_batch = False
    for text in texts:
        if not text.strip():
            raise OpenRouterEmbeddingError("OpenAI embedding inputs must contain text.")
        if len(batch) == size:
            yield batch
            batch = []
            tokens = 0
            exact_batch = False
        count = len(text.encode("utf-8"))
        exact_item = exact_batch or count > OPENAI_INPUT_TOKEN_LIMIT
        if exact_item:
            count = len(_openai_tokenizer().encode_ordinary(text))
        if count > OPENAI_INPUT_TOKEN_LIMIT:
            raise OpenRouterEmbeddingError(
                f"Embedding input exceeds the {OPENAI_INPUT_TOKEN_LIMIT}-token limit."
            )
        if tokens + count > OPENAI_REQUEST_TOKEN_LIMIT and not exact_batch:
            tokenizer = _openai_tokenizer()
            tokens = sum(len(tokenizer.encode_ordinary(item)) for item in batch)
            if not exact_item:
                count = len(tokenizer.encode_ordinary(text))
            exact_batch = True
        if batch and tokens + count > OPENAI_REQUEST_TOKEN_LIMIT:
            yield batch
            batch = []
            tokens = 0
        batch.append(text)
        tokens += count
    if batch:
        yield batch


def read_openrouter_config() -> dict[str, Any]:
    """Read the shared OpenRouter provider configuration without exposing it."""
    try:
        with OPENROUTER_CONFIG_PATH.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError, TypeError):
        return {}
    return dict(value) if isinstance(value, dict) else {}


def write_openrouter_api_key(api_key: str) -> dict[str, Any]:
    """Store one API key while preserving the shared provider configuration."""
    clean_key = str(api_key or "").strip()
    config = read_openrouter_config()
    if not clean_key:
        return config
    config["apikey"] = clean_key
    OPENROUTER_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OPENROUTER_CONFIG_PATH.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    return config


class OpenRouterEmbeddingEncoder:
    """SentenceTransformer-compatible encoder backed by OpenRouter embeddings."""

    def __init__(
        self,
        config_provider: Mapping[str, Any] | Callable[[], Mapping[str, Any]],
        *,
        model: str = OPENROUTER_EMBEDDING_MODEL,
        request_timeout: int = 120,
        parallel_requests: int | None = None,
        post: Callable[..., Any] | None = None,
    ):
        self._config_provider = config_provider
        self.model = normalise_openrouter_model(model)
        self.parallel_requests = normalise_parallel_requests(parallel_requests, self.model)
        self._request_slots = threading.BoundedSemaphore(self.parallel_requests)
        self._pool_lock = threading.Lock()
        self._pool = None
        self._closed = False
        self.request_timeout = max(1, int(request_timeout or 120))
        self._post = post or requests.post

    def close(self):
        """Release the worker's shared HTTP pool after the last embedding job."""
        with self._pool_lock:
            self._closed = True
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def _submit_slice(self, fetch, chunk):
        # Bound outstanding work across concurrent callers, including inline
        # query calls. The executor's internal unbounded queue stays bounded.
        self._request_slots.acquire()
        try:
            with self._pool_lock:
                if self._closed:
                    raise OpenRouterEmbeddingError("The embedding encoder has been closed.")
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(max_workers=self.parallel_requests,
                                                    thread_name_prefix="pathway-embeddings")
                future = self._pool.submit(fetch, chunk)
            future.add_done_callback(lambda _: self._request_slots.release())
            return future
        except BaseException:
            self._request_slots.release()
            raise

    def _config(self) -> dict[str, Any]:
        provider = self._config_provider
        try:
            value = provider() if callable(provider) else provider
        except Exception as exc:
            raise OpenRouterEmbeddingError(
                f"Could not load OpenRouter embedding configuration: {exc}"
            ) from exc
        if not isinstance(value, Mapping):
            raise OpenRouterEmbeddingError(
                "OpenRouter embedding configuration must be a mapping."
            )
        return dict(value)

    @staticmethod
    def _headers(config: Mapping[str, Any]) -> dict[str, str]:
        api_key = str(config.get("apikey", "") or "").strip()
        if not api_key:
            raise OpenRouterEmbeddingError(
                "OpenRouter API key is empty in openrouter.json"
            )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        http_referer = str(config.get("http_referer", "") or "").strip()
        title = str(
            config.get("x_openrouter_title")
            or config.get("app_title")
            or config.get("x_title")
            or ""
        ).strip()
        if http_referer:
            headers["HTTP-Referer"] = http_referer
        if title:
            headers["X-OpenRouter-Title"] = title
        return headers

    @staticmethod
    def _prompt_prefix(prompt: str, prompt_name: str) -> str:
        custom_prompt = str(prompt or "")
        if custom_prompt:
            return custom_prompt
        clean_name = str(prompt_name or "").strip().lower()
        if not clean_name or clean_name == "document":
            return ""
        if clean_name == "query":
            return QWEN_QUERY_PROMPT
        raise OpenRouterEmbeddingError(
            f"Unsupported Qwen embedding prompt name: {prompt_name!r}"
        )

    @staticmethod
    def _response_matrix(
        body: Any,
        *,
        expected_count: int,
        expected_dimensions: int,
        dtype=float,
        require_nonzero=False,
    ) -> np.ndarray:
        if not isinstance(body, dict):
            raise OpenRouterEmbeddingError(
                "OpenRouter embeddings response must be a JSON object."
            )
        data = body.get("data")
        if not isinstance(data, list) or len(data) != expected_count:
            raise OpenRouterEmbeddingError(
                "OpenRouter returned an unexpected embedding count."
            )

        indices = set()
        matrix = None
        for item in data:
            if not isinstance(item, dict):
                raise OpenRouterEmbeddingError(
                    "OpenRouter returned a malformed embedding item."
                )
            index = item.get("index")
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= expected_count
                or index in indices
            ):
                raise OpenRouterEmbeddingError(
                    "OpenRouter returned an invalid embedding index."
                )
            embedding = item.get("embedding")
            if (
                not isinstance(embedding, Sequence)
                or isinstance(embedding, (str, bytes, bytearray))
                or not embedding
            ):
                raise OpenRouterEmbeddingError(
                    "OpenRouter returned a malformed embedding vector."
                )
            try:
                row = np.asarray(embedding, dtype=dtype)
            except (TypeError, ValueError) as exc:
                raise OpenRouterEmbeddingError(
                    "OpenRouter returned a non-numeric embedding vector."
                ) from exc
            if row.ndim != 1 or not np.isfinite(row).all() or (require_nonzero and not np.any(row)):
                raise OpenRouterEmbeddingError(
                    "OpenRouter returned an invalid embedding vector."
                )
            if expected_dimensions and len(row) != expected_dimensions:
                raise OpenRouterEmbeddingError(
                    "OpenRouter did not honor the requested embedding dimensions."
                )
            if matrix is None:
                matrix = np.empty((expected_count, len(row)), dtype=dtype)
            if len(row) != matrix.shape[1]:
                raise OpenRouterEmbeddingError(
                    "OpenRouter returned inconsistent embedding dimensions."
                )
            matrix[index] = row
            indices.add(index)

        if matrix is None:
            raise OpenRouterEmbeddingError("OpenRouter returned no vectors.")
        return matrix

    def _encode_batch(
        self,
        texts: list[str],
        *,
        dimensions: int,
    ) -> np.ndarray:
        config = self._config()
        payload: dict[str, Any] = {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
        }
        if dimensions > 0 and self.model != OPENROUTER_OPENAI_EMBEDDING_MODEL:
            payload["dimensions"] = dimensions
        try:
            response = self._post(
                OPENROUTER_EMBEDDINGS_ENDPOINT,
                headers=self._headers(config),
                json=payload,
                timeout=self.request_timeout,
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            if self.model == OPENROUTER_OPENAI_EMBEDDING_MODEL:
                raise OpenRouterEmbeddingTransientError("OpenRouter embedding connection failed.", 0) from exc
            raise OpenRouterEmbeddingError(f"OpenRouter embedding request failed: {exc}") from exc
        except requests.RequestException as exc:
            raise OpenRouterEmbeddingError(
                f"OpenRouter embedding request failed: {exc}"
            ) from exc
        except OpenRouterEmbeddingError:
            raise
        except Exception as exc:
            raise OpenRouterEmbeddingError(
                f"OpenRouter embedding request failed: {exc}"
            ) from exc

        status_code = int(getattr(response, "status_code", 0) or 0)
        if status_code >= 400:
            message = f"OpenRouter embeddings HTTP {status_code}"
            if self.model != OPENROUTER_OPENAI_EMBEDDING_MODEL:
                snippet = str(getattr(response, "text", "") or "").replace("\n", " ")[:320]
                message += f": {snippet}"
            if status_code == 429:
                raise OpenRouterEmbeddingRateLimit(message, _retry_after(response))
            if self.model == OPENROUTER_OPENAI_EMBEDDING_MODEL and status_code in (408, 500, 502, 503, 504):
                raise OpenRouterEmbeddingTransientError(message, _retry_after(response))
            raise OpenRouterEmbeddingError(message)
        try:
            body = response.json()
        except (TypeError, ValueError) as exc:
            raise OpenRouterEmbeddingError(
                "OpenRouter embeddings returned a non-JSON response."
            ) from exc
        if self.model == OPENROUTER_OPENAI_EMBEDDING_MODEL and isinstance(body, dict):
            returned_model = str(body.get("model") or "").strip().lower()
            if returned_model and returned_model not in {self.model, self.model.split("/", 1)[1]}:
                raise OpenRouterEmbeddingError("OpenRouter returned a different embedding model.")
        return self._response_matrix(
            body,
            expected_count=len(texts),
            dtype=np.float32 if self.model == OPENROUTER_OPENAI_EMBEDDING_MODEL else float,
            require_nonzero=self.model == OPENROUTER_OPENAI_EMBEDDING_MODEL,
            expected_dimensions=dimensions or openrouter_max_dimensions(self.model),
        )

    def encode(
        self,
        sentences: str | Sequence[str],
        *,
        batch_size: int | None = None,
        parallel_requests: int | None = None,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        truncate_dim: int = 0,
        prompt: str = "",
        prompt_name: str = "",
        **_ignored: Any,
    ):
        """Encode text with the subset of SentenceTransformer options in use."""
        _ = show_progress_bar
        single_input = isinstance(sentences, str)
        raw_texts = [sentences] if single_input else list(sentences or [])
        openai_model = self.model == OPENROUTER_OPENAI_EMBEDDING_MODEL
        if self._closed:
            raise OpenRouterEmbeddingError("The embedding encoder has been closed.")
        if openai_model and int(truncate_dim or 0) not in (0, 3072):
            raise ValueError("OpenAI text-embedding-3-large uses its native 3072 dimensions.")
        prefix = "" if openai_model else self._prompt_prefix(prompt, prompt_name)
        texts = [prefix + str(text or "") for text in raw_texts]
        dimensions = _requested_dimensions(truncate_dim, openrouter_max_dimensions(self.model))
        chunk_size = (400 if openai_model else 200) if batch_size is None else int(batch_size)
        if openai_model and not 1 <= chunk_size <= 512:
            raise ValueError("OpenAI embedding request size must be from 1 to 512.")

        chunk_size = max(1, chunk_size)
        transport_limit = os.environ.get("PATHWAY_RECOVERY_EMBEDDING_HTTP_LIMIT")
        if transport_limit:
            chunk_size = min(chunk_size, max(1, int(transport_limit)))
        if openai_model:
            # Preflight the entire encode call before any paid request. These
            # slices share the original strings and hold no encoded vectors.
            chunks = iter(list(_openai_chunks(texts, chunk_size)))
        else:
            chunks = (texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size))

        cancelled = threading.Event()

        def fetch(chunk):
            for attempt in range(7):
                if cancelled.is_set():
                    raise OpenRouterEmbeddingError("Embedding window interrupted.")
                try:
                    return self._encode_batch(chunk, dimensions=dimensions)
                except OpenRouterEmbeddingTransientError as exc:
                    if (not openai_model and not transport_limit) or attempt == 6 or exc.retry_after > 60:
                        raise
                    delay = max(2 ** attempt, exc.retry_after)
                    if openai_model:
                        cancelled.wait(delay)
                    else:
                        time.sleep(delay)

        matrix = None
        def store(start, values):
            nonlocal matrix
            if matrix is None:
                matrix = np.empty((len(texts), values.shape[1]),
                                  dtype=np.float32 if openai_model else float)
            if values.shape[1] != matrix.shape[1]:
                raise OpenRouterEmbeddingError("Embedding dimensions differ between batches.")
            matrix[start:start + len(values)] = values

        window = self.parallel_requests
        if parallel_requests is not None:
            window = min(window, normalise_parallel_requests(parallel_requests, self.model))
        first = next(chunks, None)
        second = next(chunks, None) if first is not None else None
        if first is not None and (window == 1 or second is None):
            start = 0
            for chunk in chain((first,), (second,) if second else (), chunks):
                if openai_model:
                    with self._request_slots:
                        if self._closed:
                            raise OpenRouterEmbeddingError("The embedding encoder has been closed.")
                        values = fetch(chunk)
                else:
                    values = fetch(chunk)
                store(start, values)
                start += len(chunk)
        elif second is not None:
            chunks = chain((first, second), chunks)
            pending = {}
            start = 0
            try:
                while True:
                    while len(pending) < window:
                        chunk = next(chunks, None)
                        if chunk is None:
                            break
                        pending[self._submit_slice(fetch, chunk)] = start
                        start += len(chunk)
                    if not pending:
                        break
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        store(pending.pop(future), future.result())
            finally:
                cancelled.set()
                for future in pending:
                    future.cancel()
                if pending:
                    wait(pending)

        if matrix is None:
            matrix = np.empty((0, dimensions or (3072 if openai_model else 0)), dtype=float)
        if normalize_embeddings and matrix.size:
            if openai_model:
                squared = np.einsum("ij,ij->i", matrix, matrix, dtype=np.float64)
                norms = np.sqrt(squared)[:, None]
            else:
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            np.divide(matrix, norms, out=matrix, where=norms > 0)

        result: Any = matrix if convert_to_numpy else matrix.tolist()
        if single_input:
            return result[0]
        return result


__all__ = [
    "LOCAL_EMBEDDING_PROVIDER",
    "OPENROUTER_EMBEDDING_MODEL",
    "OPENROUTER_OPENAI_EMBEDDING_MODEL",
    "normalise_openrouter_model",
    "openrouter_max_dimensions",
    "hosted_effective_dimensions",
    "validate_saved_dimensions",
    "normalise_parallel_requests",
    "OPENROUTER_EMBEDDING_PROVIDER",
    "OPENROUTER_EMBEDDINGS_ENDPOINT",
    "OPENROUTER_CONFIG_PATH",
    "OpenRouterEmbeddingEncoder",
    "OpenRouterEmbeddingError",
    "QWEN_QUERY_PROMPT",
    "normalise_embedding_provider",
    "read_openrouter_config",
    "write_openrouter_api_key",
]
