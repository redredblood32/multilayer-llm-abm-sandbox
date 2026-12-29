"""Offline contracts for selectable simulation pathway embeddings."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from simulation_engine.continuation.ledger import InvocationLedger
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.sub_agents import pathway_retrieval as retrieval


def selected(width=2, batch_size=2):
    value = {"model_name": retrieval.OPENROUTER_OPENAI_EMBEDDING_MODEL, "truncate_dim": width}
    return replace(retrieval.PathwayRetrievalSettings.from_run_config(value), batch_size=batch_size)


def test_configuration_and_cache_identities():
    legacy = retrieval.PathwayRetrievalSettings()
    assert retrieval.normalize_pathway_embeddings()["effective_dimensions"] == 4096
    explicit = retrieval.PathwayRetrievalSettings.from_run_config(retrieval.normalize_pathway_embeddings())
    assert legacy.embedding_fingerprint() == explicit.embedding_fingerprint()
    assert selected(0).expected_dimensions == 3072
    assert selected(2).embedding_fingerprint() != selected(3).embedding_fingerprint()
    assert selected(2).embedding_fingerprint() != replace(legacy, truncate_dim=2, batch_size=2).embedding_fingerprint()
    for change in ({"truncate_dim": 3073}, {"truncate_dim": True}, {"effective_dimensions": 12},
                   {"embedding_provider": "openai"}, {"apikey": "fixture"}, {"model_name": "typo"}):
        with pytest.raises(ValueError):
            retrieval.normalize_pathway_embeddings({"model_name": retrieval.OPENROUTER_OPENAI_EMBEDDING_MODEL, **change})


@pytest.mark.parametrize("mode", ["ordinary", "full_v2", "chunked_v2"])
def test_model_and_order_survive_batching_and_journal_replay(tmp_path, monkeypatch, mode):
    calls = []
    def post(url, **kwargs):
        assert url == retrieval.OPENROUTER_EMBEDDING_ENDPOINT
        payload = kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
        inputs = payload["input"]
        assert payload == {"model": retrieval.OPENROUTER_OPENAI_EMBEDDING_MODEL, "input": inputs,
                           "dimensions": 2, "encoding_format": "float"}
        assert kwargs["headers"]["Authorization"] == "Bearer fixture"
        calls.append(inputs)
        data = {"data": [{"index": i, "embedding": [float(inputs[i]), 1.0]}
                         for i in reversed(range(len(inputs)))]}
        return SimpleNamespace(json=lambda: data, raise_for_status=lambda: None, status_code=200,
                               headers={}, content=json.dumps(data).encode())

    monkeypatch.setattr(retrieval.requests, "post", post)
    texts = ["1", "2", "3", "4", "5"]
    def encode(store=None):
        reg = retrieval.PathwayRetrievalRegistry(openrouter_config_provider={"apikey": "fixture"})
        if store is not None:
            reg.continuation_ledger = InvocationLedger(store, lineage_id="embedding")
        matrix, _ = reg.encode_queries(texts, selected())
        assert np.array_equal(matrix[:, 0], [1, 2, 3, 4, 5])

    if mode == "ordinary":
        encode()
    else:
        for owner in ("first", "second"):
            with ContinuationStore(tmp_path / "run.db", checkpoint_format=mode) as store:
                store.initialize_lineage("embedding", "run")
                store.begin_owner_session({"session_id": owner})
                store.bind_epoch(store.epoch())
                encode(store)
                store.end_owner_session(owner, reason="test")
    assert calls == [["1", "2"], ["3", "4"], ["5"]]


def test_preflight_validates_all_inputs_before_any_requests(monkeypatch):
    import tiktoken
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: SimpleNamespace(encode_ordinary=lambda s: list(s)))
    reg = retrieval.PathwayRetrievalRegistry(encoder_factory=lambda _: pytest.fail("unexpected encoder call"))
    with pytest.raises(retrieval.PathwayRetrievalError, match="input 3 exceeds"):
        reg.encode_queries(["one", "two", "x" * 8200], selected())
    with pytest.raises(retrieval.PathwayRetrievalError, match="input 3 is empty"):
        reg.encode_queries(["one", "two", " "], selected())
    assert [len(batch) for batch in retrieval._embedding_batches(["a" * 1000] * 301, selected(batch_size=4096))] == [300, 1]
    assert [len(batch) for batch in retrieval._embedding_batches(["a"] * 2049, selected(batch_size=4096))] == [2048, 1]


def test_wrong_native_width_rejected_and_index_not_published():
    encoder = SimpleNamespace(encode=lambda texts, **_: np.ones((len(texts), 2)))
    reg = retrieval.PathwayRetrievalRegistry(encoder_factory=lambda _: encoder)
    paths = [{"kind": "edge", "source_var": "a", "target_var": "b", "mechanism": "a to b"}]
    with pytest.raises(retrieval.PathwayRetrievalError, match="Expected 3072"):
        reg.get_or_build_index(run_identity="r", agent_id="a", pathways=paths, settings=selected(width=0))
    assert reg.index_count == 0


@pytest.mark.parametrize("binary", [False, True])
def test_restored_index_width_checked_before_queries(binary, tmp_path):
    from simulation_engine.continuation.provider import StateIntegrityError
    encoder = SimpleNamespace(encode=lambda texts, **_: np.ones((len(texts), 2), dtype=np.float32))
    reg = retrieval.PathwayRetrievalRegistry(encoder_factory=lambda _: encoder)
    paths = [{"kind": "edge", "source_var": "a", "target_var": "b", "mechanism": "a to b"}]
    reg.get_or_build_index(run_identity="r", agent_id="a", pathways=paths, settings=selected())
    with ContinuationStore(tmp_path / "run.db", checkpoint_format="chunked_v2") as store:
        store.initialize_lineage("embedding", "run")
        store.begin_owner_session({"session_id": "restore"})
        store.bind_epoch(store.epoch())
        artifacts = store.embeddings if binary else None
        state = reg.export_continuation_state(artifacts=artifacts)
        if binary:
            store.save_snapshot("unit", kind="work_unit", state_payload={"elements": [{"retrieval_registry": state}]})
        state["encoder_settings"][0].update(truncate_dim=3, expected_dimensions=3)
        with pytest.raises(StateIntegrityError, match="Restored pathway index dimensions"):
            retrieval.PathwayRetrievalRegistry().import_continuation_state(state, artifacts=artifacts)


def test_documents_and_queries_use_run_selected_encoder():
    calls = []
    class Encoder:
        def __init__(self, model):
            self.model = model

        def encode(self, texts, **kwargs):
            calls.append((self.model, list(texts)))
            return np.ones((len(texts), 2), dtype=np.float32)

    reg = retrieval.PathwayRetrievalRegistry(encoder_factory=lambda config: Encoder(config.model_name))
    paths = [{"kind": "edge", "source_var": "a", "target_var": "b", "mechanism": "a to b"}]
    args = dict(run_identity="r", agent_id="agent", pathways=paths,
                queries=[retrieval.RetrievalQuery("Q1", (), "Does a affect b?")],
                allow_full_pathspace_fallback=False)
    qwen = retrieval.PathwayRetrievalSettings.from_run_config({"truncate_dim": 2})
    qwen_result = retrieval.PathwayRetriever(reg, qwen).retrieve(**args)
    openai_result = retrieval.PathwayRetriever(reg, selected()).retrieve(**args)
    assert qwen_result.index_key != openai_result.index_key
    assert calls == [(model, [text]) for model in (qwen.model_name, selected().model_name)
                     for text in ("a to b", "Does a affect b?")]


@pytest.mark.parametrize("selection", [None, {"model_name": retrieval.OPENROUTER_OPENAI_EMBEDDING_MODEL}])
def test_real_processor_materializes_correct_empty_pathway_retriever(tmp_path, selection):
    from test_run_readiness import _prompt
    from simulation_engine.runtime.simulation_engine_v1_active_dev import processor
    config = {"run_id": "embeddings", "decision_points": 1, "ticks_per_decision_point": 1}
    if selection:
        config["pathway_embeddings"] = retrieval.normalize_pathway_embeddings(selection)
    desc = {"id": "subject", "type": "agent", "agent_type": "resident", "profile": {"mobility": "limited"},
            "agent_prompt_design": _prompt(), "memory_summarize": True, "memory_token_limit": 500,
            "pathways": []}
    engine = processor({"elements": [desc], "network": {}, "abm": {}, "lifecycle": {"rules": []}, "run_config": config},
                       llm=lambda *_args, **_kwargs: "{}", artifact_repo_root=tmp_path)
    engine._materialize_elements()
    agent = engine.elements["subject"]
    assert agent.pathway_retrieval_registry is agent.pathway_retriever.registry
    expected = selection["model_name"] if selection else retrieval.OPENROUTER_EMBEDDING_MODEL
    assert agent.pathway_retriever.settings.model_name == expected
    assert agent.pathway_retriever.retrieve(
        run_identity="r", agent_id=agent.id, pathways=[], queries=[retrieval.RetrievalQuery("Q1", (), "Why?")],
        allow_full_pathspace_fallback=False).status == "empty_pathspace"




@pytest.mark.parametrize('reported,valid', [
    ('text-embedding-3-large', True),
    ('openai/text-embedding-3-large', True),
    ('openai/text-embedding-3-small', False),
])
def test_response_model_provenance(reported, valid):
    data = {'model': reported}
    if valid:
        retrieval._validate_response_model(data, selected())
    else:
        with pytest.raises(ValueError, match='different embedding model'):
            retrieval._validate_response_model(data, selected())
