from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from reflection_engine.Reflection_engine_main.llm.async_runtime_reflection import (
    AsyncRequestLimiter,
)
from reflection_engine.Reflection_engine_main.processing.semantic_similarity_merge import (
    AsyncQwenEmbeddingSession,
    SemanticMergeError,
    SemanticMergeItem,
    SemanticSimilarityMergePolicy,
    merge_semantically_async,
)


def _policy(*, batch_size: int = 2) -> SemanticSimilarityMergePolicy:
    return SemanticSimilarityMergePolicy(batch_size=batch_size, dimension=3)


def test_batches_all_labels_and_compares_across_batch_boundaries() -> None:
    calls: list[list[str]] = []
    vectors = {
        "A": [1.0, 0.0, 0.0],
        "B": [0.0, 1.0, 0.0],
        "C": [0.0, 0.0, 1.0],
        "D": [1.0, 0.0, 0.0],
        "E": [0.0, 0.70710678, 0.70710678],
    }

    async def embed(labels: list[str]) -> list[list[float]]:
        calls.append(list(labels))
        return [vectors[label] for label in labels]

    result = asyncio.run(
        merge_semantically_async(
            [SemanticMergeItem(label, label) for label in vectors],
            stage_key="cross-batch",
            options={
                "semantic_embedding_callable": embed,
                "async_retry_delays_seconds": [0, 0, 0],
            },
            policy=_policy(batch_size=2),
        )
    )

    assert [len(batch) for batch in calls] == [2, 2, 1]
    assert result.comparison_count == 10
    assert any(cluster.member_ids == ("A", "D") for cluster in result.clusters)


def test_production_batch_boundary_is_400_400_1() -> None:
    labels = [f"L{index:03d}" for index in range(801)]
    positions = {label: index for index, label in enumerate(labels)}
    calls: list[int] = []

    async def embed(batch: list[str]) -> list[list[float]]:
        calls.append(len(batch))
        vectors: list[list[float]] = []
        for label in batch:
            vector = [0.0] * len(labels)
            vector[positions[label]] = 1.0
            vectors.append(vector)
        return vectors

    result = asyncio.run(
        merge_semantically_async(
            [SemanticMergeItem(label, label) for label in labels],
            stage_key="production-batches",
            options={
                "semantic_embedding_callable": embed,
                "async_retry_delays_seconds": [0, 0, 0],
            },
            policy=SemanticSimilarityMergePolicy(
                batch_size=400,
                dimension=len(labels),
            ),
        )
    )

    assert calls == [400, 400, 1]
    assert result.comparison_count == (801 * 800) // 2
    assert len(result.clusters) == 801


def test_complete_link_prevents_similarity_chain_overmerge() -> None:
    # A-B and B-C are above 0.90, while A-C is below it.
    vectors = {
        "A": [1.0, 0.0, 0.0],
        "B": [0.95, 0.3122499, 0.0],
        "C": [0.805, 0.5932740, 0.0],
    }

    result = asyncio.run(
        merge_semantically_async(
            [SemanticMergeItem(label, label) for label in vectors],
            stage_key="complete-link",
            options={
                "semantic_embedding_callable": lambda labels: [
                    vectors[label] for label in labels
                ],
                "async_retry_delays_seconds": [0, 0, 0],
            },
            policy=_policy(batch_size=3),
        )
    )

    assert sorted(len(cluster.member_ids) for cluster in result.clusters) == [1, 2]
    assert all(len(cluster.member_ids) < 3 for cluster in result.clusters)


def test_threshold_is_inclusive() -> None:
    result = asyncio.run(
        merge_semantically_async(
            [SemanticMergeItem("A", "A"), SemanticMergeItem("B", "B")],
            stage_key="inclusive",
            options={
                "semantic_embedding_callable": lambda _labels: [
                    [1.0, 0.0, 0.0],
                    [0.9, 0.435889894, 0.0],
                ],
                "async_retry_delays_seconds": [0, 0, 0],
            },
            policy=_policy(),
        )
    )
    assert len(result.clusters) == 1


def test_invalid_vectors_pause_and_resume_only_unfinished_batch(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    fail_second = True

    async def embed(labels: list[str]) -> list[list[float]]:
        nonlocal fail_second
        calls.append(list(labels))
        if labels == ["C"] and fail_second:
            return [[float("nan"), 0.0, 0.0]]
        return [[1.0, float(index), 0.0] for index, _label in enumerate(labels)]

    items = [SemanticMergeItem(label, label) for label in ("A", "B", "C")]
    with pytest.raises(SemanticMergeError) as raised:
        asyncio.run(
            merge_semantically_async(
                items,
                stage_key="resume",
                checkpoint_dir=tmp_path,
                options={
                    "semantic_embedding_callable": embed,
                    "async_retry_delays_seconds": [0, 0, 0],
                },
                policy=_policy(batch_size=2),
            )
        )
    assert raised.value.reason_code == "semantic_embedding_response_invalid"
    assert calls.count(["A", "B"]) == 1
    assert calls.count(["C"]) == 3

    fail_second = False
    result = asyncio.run(
        merge_semantically_async(
            items,
            stage_key="resume",
            checkpoint_dir=tmp_path,
            options={
                "semantic_embedding_callable": embed,
                "async_retry_delays_seconds": [0, 0, 0],
            },
            policy=_policy(batch_size=2),
        )
    )
    assert result.reused_batch_count == 1
    assert calls.count(["A", "B"]) == 1
    assert calls.count(["C"]) == 4
    assert not list(tmp_path.rglob("*.npy"))

    cached = asyncio.run(
        merge_semantically_async(
            items,
            stage_key="resume",
            checkpoint_dir=tmp_path,
            options={
                "semantic_embedding_callable": embed,
                "async_retry_delays_seconds": [0, 0, 0],
            },
            policy=_policy(batch_size=2),
        )
    )
    assert cached.provider_calls == 0
    assert calls.count(["C"]) == 4


def test_corrupt_cached_vector_is_terminal(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    fail_second = True

    async def embed(labels: list[str]) -> list[list[float]]:
        calls.append(list(labels))
        if labels == ["C"] and fail_second:
            raise RuntimeError("provider unavailable")
        return [[1.0, float(index), 0.0] for index, _label in enumerate(labels)]

    items = [SemanticMergeItem(label, label) for label in ("A", "B", "C")]
    with pytest.raises(SemanticMergeError):
        asyncio.run(
            merge_semantically_async(
                items,
                stage_key="corrupt",
                checkpoint_dir=tmp_path,
                options={
                    "semantic_embedding_callable": embed,
                    "async_retry_delays_seconds": [0, 0, 0],
                },
                policy=_policy(batch_size=2),
            )
        )
    vector_path = next(tmp_path.rglob("batch-000000.npy"))
    vector_path.write_bytes(b"not-a-numpy-vector")
    calls_before_resume = len(calls)
    fail_second = False

    with pytest.raises(SemanticMergeError) as raised:
        asyncio.run(
            merge_semantically_async(
                items,
                stage_key="corrupt",
                checkpoint_dir=tmp_path,
                options={
                    "semantic_embedding_callable": embed,
                    "async_retry_delays_seconds": [0, 0, 0],
                },
                policy=_policy(batch_size=2),
            )
        )
    assert raised.value.reason_code == "semantic_embedding_checkpoint_corrupt"
    assert len(calls) == calls_before_resume


@pytest.mark.parametrize("provider", ["openrouter", "ollama"])
def test_provider_batch_payloads_and_responses(provider: str, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["payload"] = __import__("json").loads(request.content)
        if provider == "openrouter":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0, 0.0]},
                        {"index": 0, "embedding": [1.0, 0.0, 0.0]},
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"embeddings": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
        )

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "openrouter.json").write_text(
        '{"apikey":"test-key"}', encoding="utf-8"
    )
    (config_dir / "ollama.json").write_text(
        '{"host":"http://localhost:11434"}', encoding="utf-8"
    )
    descriptor = {
        "provider": provider,
        "model": "fixture-chat-model",
        "timeout": 30,
        "request_kwargs": {},
        "concurrent_requests": 1,
        "api_key_status": "available",
    }
    # Provider descriptor validation is catalog-bound in production; bypass it
    # here by constructing then replacing the already-resolved descriptor path.
    options = {"llm_configuration": descriptor, "config_dir": config_dir}
    session = object.__new__(AsyncQwenEmbeddingSession)
    session.options = options
    session.policy = _policy()
    session.provider = provider
    session.model = (
        "qwen/qwen3-embedding-8b" if provider == "openrouter" else "qwen3-embedding:8b"
    )
    session.timeout = 30.0
    session.config_dir = config_dir
    session.config = __import__("json").loads(
        (config_dir / f"{provider}.json").read_text(encoding="utf-8")
    )
    session.transport = httpx.MockTransport(handler)
    session._client = None

    async def invoke() -> list[list[float]]:
        async with session:
            return await session.embed_batch(["First", "Second"])

    assert asyncio.run(invoke()) == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert captured["payload"]["input"] == ["First", "Second"]
    assert captured["payload"]["model"] == session.model
    assert captured["url"].endswith(
        "/embeddings" if provider == "openrouter" else "/api/embed"
    )


def test_async_limiter_counts_embedding_batches() -> None:
    limiter = AsyncRequestLimiter(2)
    result = asyncio.run(
        merge_semantically_async(
            [SemanticMergeItem("A", "A"), SemanticMergeItem("B", "B")],
            stage_key="limiter",
            options={
                "semantic_embedding_callable": lambda _labels: [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                "async_retry_delays_seconds": [0, 0, 0],
            },
            limiter=limiter,
            policy=_policy(),
        )
    )
    assert result.provider_calls == 1
    assert limiter.requests_submitted == 1
    assert limiter.requests_succeeded == 1


def _two_family_vectors() -> dict[str, list[float]]:
    """Forty labels whose alphabetical order alternates between two topics."""

    vectors: dict[str, list[float]] = {}
    for index in range(20):
        first = [0.0] * 64
        first[0] = 1.0
        first[2 + index] = 1.0
        second = [0.0] * 64
        second[1] = 1.0
        second[32 + index] = 1.0
        vectors[f"x{2 * index:02d}"] = first
        vectors[f"x{2 * index + 1:02d}"] = second
    return vectors


def _family(label: str) -> int:
    return int(label[1:]) % 2


def _run_ordering(vectors: dict[str, list[float]], checkpoint_dir: Path | None):
    calls: list[int] = []

    async def embed(labels: list[str]) -> list[list[float]]:
        calls.append(len(labels))
        return [vectors[label] for label in labels]

    result = asyncio.run(
        merge_semantically_async(
            [SemanticMergeItem(label, label) for label in vectors],
            stage_key="semantic-order",
            options={
                "semantic_embedding_callable": embed,
                "async_retry_delays_seconds": [0, 0, 0],
            },
            checkpoint_dir=checkpoint_dir,
            policy=SemanticSimilarityMergePolicy(batch_size=16, dimension=64),
        )
    )
    return result, calls


def test_clusters_are_returned_in_semantic_order_not_alphabetical() -> None:
    vectors = _two_family_vectors()
    result, _calls = _run_ordering(vectors, None)

    assert result.merge_count == 0
    order = [cluster.member_ids[0] for cluster in result.clusters]
    assert sorted(order) == sorted(vectors)
    # Alphabetical order alternates topics; semantic order keeps each topic
    # contiguous, so a bundle cut from the front holds one topic only.
    assert len({_family(label) for label in order[:20]}) == 1
    assert len({_family(label) for label in order[20:]}) == 1


def test_semantic_order_is_deterministic_and_checkpointed(tmp_path: Path) -> None:
    vectors = _two_family_vectors()
    first, first_calls = _run_ordering(vectors, tmp_path / "a")
    fresh, _ = _run_ordering(vectors, tmp_path / "b")
    resumed, resumed_calls = _run_ordering(vectors, tmp_path / "a")

    assert first_calls
    assert resumed_calls == []
    assert resumed.provider_calls == 0
    assert [c.member_ids for c in first.clusters] == [c.member_ids for c in fresh.clusters]
    assert [c.member_ids for c in first.clusters] == [c.member_ids for c in resumed.clusters]
    assert first.decision_sha256 == resumed.decision_sha256


def test_small_cluster_sets_keep_canonical_order() -> None:
    from reflection_engine.Reflection_engine_main.processing.semantic_similarity_merge import (
        SemanticMergeCluster,
        _semantic_cluster_order,
    )

    items = [SemanticMergeItem(f"i{index}", f"i{index}") for index in range(3)]
    clusters = tuple(
        SemanticMergeCluster(member_ids=(item.item_id,), minimum_similarity=1.0)
        for item in items
    )
    import numpy as np

    vectors = np.eye(3, dtype=np.float32)
    assert _semantic_cluster_order(items, clusters, vectors) == clusters
