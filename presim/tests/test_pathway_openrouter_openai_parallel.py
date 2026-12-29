"""Offline OpenRouter embedding model, batching, and scoring contracts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Lock
from types import SimpleNamespace
import time

import numpy as np
import pytest

from pre_simulation.pathway_builder.algorithms import algo_2_redundancy as algo
from pre_simulation.pathway_builder.orchestration import execution_runtime as runtime
from pre_simulation.pathway_builder.retrieval import openrouter_embeddings as emb


MODEL = emb.OPENROUTER_OPENAI_EMBEDDING_MODEL


def config(**kwargs):
    return algo.RedundancySettings(
        bi_encoder_provider="openrouter", bi_encoder_model_name=MODEL, **kwargs
    )


def test_wire_uses_openrouter_plain_text_native_width_and_response_indices():
    calls = []
    def post(url, **kw):
        calls.append((url, kw))
        rows = [{"index": i, "embedding": [float(i + 1)] * 3072} for i in (1, 0)]
        return SimpleNamespace(status_code=200, json=lambda: {"data": rows})
    encoder = emb.OpenRouterEmbeddingEncoder({"apikey": "test"}, model=MODEL, post=post)
    values = encoder.encode(["first", "second"], prompt_name="query", normalize_embeddings=False)
    assert values.shape == (2, 3072)
    assert list(values[:, 0]) == [1, 2]
    url, request = calls[0]
    assert url == emb.OPENROUTER_EMBEDDINGS_ENDPOINT
    assert request["json"] == {"model": MODEL, "encoding_format": "float", "input": ["first", "second"]}
    with pytest.raises(ValueError, match="3072"):
        encoder.encode(["first"], truncate_dim=256)


@pytest.mark.parametrize("rows", [
    [{"index": 0, "embedding": [1.0] * 256}],
    [{"index": 0, "embedding": [0.0] * 3072}],
    [{"index": 0, "embedding": [float("nan")] * 3072}],
    [{"index": 1, "embedding": [1.0] * 3072}],
])
def test_malformed_native_response_rejected(rows):
    encoder = emb.OpenRouterEmbeddingEncoder({"apikey": "test"}, model=MODEL,
        post=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: {"data": rows}))
    with pytest.raises(emb.OpenRouterEmbeddingError):
        encoder.encode(["some text"])


def test_defaults_and_legacy_identity():
    large = config()
    assert (large.bi_encoder_parallel_requests, large.bi_encoder_batch_size) == (12, 400)
    qwen = runtime._normalise_algo2_settings({"bi_encoder_provider": "openrouter",
                                             "bi_encoder_truncate_dim": 768})
    assert (qwen.bi_encoder_model_name, qwen.bi_encoder_truncate_dim, qwen.bi_encoder_parallel_requests) == (
        emb.OPENROUTER_EMBEDDING_MODEL, 768, 1)
    score_settings = algo._flat_full_audit_digest_settings
    assert score_settings(large) != score_settings(replace(large, bi_encoder_model_name=qwen.bi_encoder_model_name))
    assert score_settings(large) == score_settings(replace(large, bi_encoder_parallel_requests=2))
    with pytest.raises(ValueError):
        config(bi_encoder_parallel_requests=17)
    with pytest.raises(ValueError):
        config(bi_encoder_batch_size=513)


def test_full_calibration_window_can_dispatch_twelve_requests(monkeypatch):
    settings = config()
    scorer = algo.SemanticModelScorer(settings)
    encoder = scorer._load_bi_encoder_model()
    barrier = Barrier(12)
    lengths = []
    def fetch(texts, *, dimensions):
        lengths.append(len(texts))
        barrier.wait(timeout=5)
        return np.ones((len(texts), 2), dtype=np.float32)
    monkeypatch.setattr(encoder, "_encode_batch", fetch)
    records = [algo.PathwayRecord(str(i), "A", 2, ("x", str(i)), str(i)) for i in range(4800)]
    pairs = list(zip(records[::2], records[1::2]))
    results = algo._score_prefiltered_pairs(scorer, pairs, stage="same_depth", settings=settings)
    assert lengths == [400] * 12
    assert [(r.left_id, r.right_id) for r in results] == [(a.record_id, b.record_id) for a, b in pairs]


def test_durable_scoring_decomposes_one_commit_into_independent_slices(monkeypatch):
    settings = config(bi_encoder_batch_size=2, bi_encoder_parallel_requests=3)
    scorer = algo.SemanticModelScorer(settings)
    encoder = scorer._load_bi_encoder_model()
    barrier = Barrier(3)
    calls = []
    def fetch(texts, *, dimensions):
        calls.append(list(texts))
        barrier.wait(timeout=5)
        return np.ones((len(texts), 2), dtype=np.float32)
    monkeypatch.setattr(encoder, "_encode_batch", fetch)
    raw = [{"kind": "pathway", "group_size": 2, "variables": ["a", str(i)], "reasonings": [str(i)]} for i in range(8)]
    controller = {"profiles": [{"id": "A"}], "_algo2_scorer": scorer, "run_phase": "flat_full_audit_qwen"}
    monkeypatch.setattr(runtime, "_durable_audit_settings", lambda c: settings)
    monkeypatch.setattr(runtime, "_ensure_controller_raw_profile_buckets", lambda c: [raw])
    monkeypatch.setattr(runtime, "_set_infusion_progress_snapshot", lambda *a, **kw: None)
    commits = []
    monkeypatch.setattr(runtime, "_commit_durable_controller", lambda c, **kw: commits.extend(kw["artifact_writes"]))
    runtime._advance_durable_audit_qwen(controller)
    assert sorted(len(c) for c in calls) == [2, 2, 2]
    batch = commits[0].data
    assert batch["embedding_model"] == MODEL and batch["embedding_parallel_requests"] == 3
    assert batch["pair_end"] == controller["audit_pair_cursor"] == len(batch["scores"])
    cursor = controller["audit_pair_cursor"]
    def fail(*a, **kw):
        raise emb.OpenRouterEmbeddingError("retryable")
    monkeypatch.setattr(encoder, "_encode_batch", fail)
    with pytest.raises(emb.OpenRouterEmbeddingError, match="retryable"):
        runtime._advance_durable_audit_qwen(controller)
    assert controller["audit_pair_cursor"] == cursor
    assert len(commits) == 1


def test_concurrent_calls_share_cap_and_retry_only_rejected_slice(monkeypatch):
    encoder = emb.OpenRouterEmbeddingEncoder({}, model=MODEL, parallel_requests=2)
    lock = Lock()
    active = 0
    peak = 0
    calls = Counter()
    def fetch(texts, *, dimensions):
        nonlocal active, peak
        key = tuple(texts)
        with lock:
            active += 1
            peak = max(peak, active)
            calls[key] += 1
        try:
            time.sleep(.005)
            if key == ("4", "5") and calls[key] == 1:
                raise emb.OpenRouterEmbeddingRateLimit("HTTP 429", 0)
            return np.asarray([[float(t)] for t in texts])
        finally:
            with lock:
                active -= 1
    monkeypatch.setattr(encoder, "_encode_batch", fetch)
    def run(start):
        return encoder.encode([str(i) for i in range(start, start + 8)], batch_size=2, normalize_embeddings=False)
    with ThreadPoolExecutor(2) as pool:
        values = list(pool.map(run, (0, 8)))
    assert [r.ravel().tolist() for r in values] == [list(range(8)), list(range(8,16))]
    assert peak == 2 and calls[("4", "5")] == 2 and sum(calls.values()) == 9


def test_token_packing_rejects_oversized_inputs_and_preserves_order(monkeypatch):
    monkeypatch.setattr(emb, "_openai_tokenizer", lambda: SimpleNamespace(encode_ordinary=lambda t: t))
    rows = [str(i) + "x" * 7997 for i in range(40)]
    chunks = list(emb._openai_chunks(rows, 400))
    assert len(chunks) == 2
    assert all(sum(map(len, chunk)) <= emb.OPENAI_REQUEST_TOKEN_LIMIT for chunk in chunks)
    assert [row for chunk in chunks for row in chunk] == rows
    with pytest.raises(emb.OpenRouterEmbeddingError, match="token limit"):
        list(emb._openai_chunks(["x" * 8193], 400))
    with pytest.raises(emb.OpenRouterEmbeddingError, match="contain text"):
        list(emb._openai_chunks([" "], 400))


def test_verified_token_count_avoids_premature_batch_split(monkeypatch):
    text = "mechanism " * 90
    tokenizer = SimpleNamespace(encode_ordinary=lambda t: range(len(t) // 4))
    monkeypatch.setattr(emb, "_openai_tokenizer", lambda: tokenizer)
    assert [len(c) for c in emb._openai_chunks([text] * 400, 400)] == [400]


def test_inline_queries_share_one_lazy_pool_and_close(monkeypatch):
    pools = []
    def make_pool(**kwargs):
        pool = ThreadPoolExecutor(**kwargs)
        pools.append(pool)
        return pool
    monkeypatch.setattr(emb, "ThreadPoolExecutor", make_pool)
    encoder = emb.OpenRouterEmbeddingEncoder({}, model=MODEL, parallel_requests=2)
    monkeypatch.setattr(encoder, "_encode_batch", lambda t, **kw: np.ones((len(t), 2)))
    encoder.encode(["one"])
    assert not pools
    with ThreadPoolExecutor(8) as callers:
        list(callers.map(lambda _: encoder.encode(["a", "b", "c"], batch_size=1), range(8)))
    assert len(pools) == 1
    encoder.close()
    with pytest.raises(emb.OpenRouterEmbeddingError, match="closed"):
        encoder.encode(["one"])


@pytest.mark.parametrize("transient", [emb.requests.ConnectionError("disconnect"), 503])
def test_connection_and_transient_service_retry_the_same_slice(transient, monkeypatch):
    calls = Counter()
    def post(url, *, json, **kw):
        text = json["input"][0]
        calls[text] += 1
        if calls[text] == 1 and text == "second":
            if isinstance(transient, Exception):
                raise transient
            return SimpleNamespace(status_code=transient, text="service busy", headers={})
        return SimpleNamespace(status_code=200, json=lambda: {"data": [{"index": 0, "embedding": [1] * 3072}]})
    encoder = emb.OpenRouterEmbeddingEncoder({"apikey": "test"}, post=post, model=MODEL, parallel_requests=1)
    encoder.encode(["first", "second"], batch_size=1)
    assert calls == {"first": 1, "second": 2}


@pytest.mark.parametrize("saved", [
    {},
    {"audit_input_digest": "old", "embedding_model": MODEL},
    {"audit_input_digest": "current", "embedding_model": emb.OPENROUTER_EMBEDDING_MODEL},
    {"audit_input_digest": "current"},
])
def test_openai_recovery_does_not_adopt_legacy_scores(saved, monkeypatch):
    controller = {}
    monkeypatch.setattr(runtime, "_audit_artifact_entries_for_selection", lambda *a: [("old-score", saved)])
    monkeypatch.setattr(runtime, "_audit_profile_manifest", lambda *a: {"audit_input_digest": "current"})
    monkeypatch.setattr(runtime, "_durable_audit_settings", lambda c: config())
    selected, _ = runtime._active_qwen_batch_entries(controller, 0)
    assert not selected and controller["audit_qwen_source_by_profile"]["0"] == "incompatible"


@pytest.mark.parametrize("truncate,width,ok", [(0, 4096, True), (0, 512, False), (512, 512, True), (512, 4096, False)])
def test_qwen_response_width_is_native_or_explicit_legacy(truncate, width, ok):
    def post(url, *, json, **kw):
        if truncate:
            assert json["dimensions"] == truncate
        else:
            assert "dimensions" not in json
        return SimpleNamespace(status_code=200, json=lambda: {"data": [{"index": 0, "embedding": [1] * width}]})
    encoder = emb.OpenRouterEmbeddingEncoder({"apikey": "test"}, post=post)
    if ok:
        assert encoder.encode(["mechanism"], truncate_dim=truncate).shape == (1, width)
    else:
        with pytest.raises(emb.OpenRouterEmbeddingError, match="dimensions"):
            encoder.encode(["mechanism"], truncate_dim=truncate)


def test_invalid_tail_fails_before_first_http_request():
    encoder = emb.OpenRouterEmbeddingEncoder({}, model=MODEL, post=lambda *a, **k: pytest.fail("unexpected dispatch"))
    with pytest.raises(emb.OpenRouterEmbeddingError, match="contain text"):
        encoder.encode(["one", "two", "three", ""], batch_size=1)


def test_declared_response_model_must_match_openai_request():
    body = {"model": "qwen/qwen3-embedding-8b", "data": [{"index": 0, "embedding": [1] * 3072}]}
    encoder = emb.OpenRouterEmbeddingEncoder({"apikey": "test"}, model=MODEL,
        post=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: body))
    with pytest.raises(emb.OpenRouterEmbeddingError, match="different embedding model"):
        encoder.encode(["mechanism"])


@pytest.mark.parametrize("model,truncate,width", [
    (MODEL, 0, 3072),
    (emb.OPENROUTER_EMBEDDING_MODEL, 0, 4096),
    (emb.OPENROUTER_EMBEDDING_MODEL, 256, 256),
    (emb.OPENROUTER_EMBEDDING_MODEL, 1, 32),
    (emb.OPENROUTER_EMBEDDING_MODEL, 8000, 4096),
])
def test_effective_width_roundtrips_across_builder_chat_survey_and_order(model, truncate, width):
    from pre_simulation.pathway_builder.profile_chat.headless import api as chat_api, runner as chat_runner
    from pre_simulation.pathway_builder.survey import clients

    legacy = {"bi_encoder_provider": "openrouter", "bi_encoder_model_name": model, "bi_encoder_truncate_dim": truncate}
    settings = runtime._normalise_algo2_settings(legacy)
    frozen = runtime._algo2_settings_to_payload(settings)
    assert frozen["bi_encoder_effective_dimensions"] == width
    restored = runtime._normalise_algo2_settings(frozen)
    assert algo._flat_full_audit_digest_settings(restored) == algo._flat_full_audit_digest_settings(settings)
    assert "bi_encoder_effective_dimensions" not in algo._flat_full_audit_digest_settings(restored)
    assert runtime.pathway_order_execution_contract({"algo2_settings": frozen})["bi_encoder_effective_dimensions"] == width
    with pytest.raises(ValueError, match="bi_encoder_effective_dimensions"):
        runtime._normalise_algo2_settings(dict(frozen, bi_encoder_effective_dimensions=width + 1))

    chat = {"embedding_provider": "openrouter", "model_name": model, "truncate_dim": truncate}
    payload = chat_api._clean_embedding_settings(chat)
    assert payload["effective_dimensions"] == width
    for load in (chat_runner._settings, clients.settings):
        assert load(payload).effective_dimensions == width
        assert load(payload).embedding_fingerprint() == load(chat).embedding_fingerprint()
        with pytest.raises(ValueError, match="effective_dimensions"):
            load(dict(payload, effective_dimensions=width + 1))


def test_freeze_native_width_in_new_run_input_and_shared_batch(tmp_path, monkeypatch):
    import os
    import test_pathway_builder_headless_runtime as fixture

    store = fixture.PreSimulationProjectStore(tmp_path / "projects")
    store.ensure_default_project()
    request = fixture._request().to_dict()
    request["shared_algo2_settings"].update(bi_encoder_provider="openrouter", bi_encoder_model_name=MODEL)
    monkeypatch.setattr(fixture.api, "launch_pathway_worker", lambda **kwargs: SimpleNamespace(pid=os.getpid()))
    attempt = fixture.api.start_pathway_run(store, "1", request)
    run = fixture.PathwayRunStore(fixture.api._run_dir(store, "1", attempt))
    frozen = run.read_input(expected_fingerprint=run.read_state().input_fingerprint)
    batch = fixture.PathwayOrderBatchStore(fixture.UnifiedPathwayProjectStore(store, "1")).load("1", frozen["pathway_batch_id"])
    assert frozen["request"]["shared_algo2_settings"]["bi_encoder_effective_dimensions"] == 3072
    assert batch["shared_runtime"]["shared_algo2_settings"]["bi_encoder_effective_dimensions"] == 3072
    assert "bi_encoder_effective_dimensions" not in frozen["request"]["orders"][0]["requirements"]["algo2_settings"]
    assert "bi_encoder_effective_dimensions" not in runtime._algo2_settings_to_payload({
        "bi_encoder_provider": "local", "bi_encoder_model_name": "custom/local", "bi_encoder_effective_dimensions": 123,
    })
