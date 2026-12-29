"""Offline regression tests for the production pathway resumption logic."""

def test_changed_qwen_input_starts_again_at_pair_zero(monkeypatch):
    from pre_simulation.pathway_builder.orchestration import execution_runtime as rt
    c = {}
    monkeypatch.setattr(rt, "_audit_profile_manifest", lambda *_: {"audit_input_digest": "corrected"})
    monkeypatch.setattr(rt, "_audit_artifact_entries_for_selection",
                        lambda *_: [("old-batch", {"audit_input_digest": "old"})])
    assert rt._qwen_resume_cursor(c, 0, 100) == (0, 0)
    assert c["audit_superseded_artifact_keys"] == ["old-batch"]


def test_limited_embedding_transport_retries_only_the_rejected_slice(monkeypatch):
    from pre_simulation.pathway_builder.retrieval import openrouter_embeddings as embeddings
    import numpy as np
    encoder = embeddings.OpenRouterEmbeddingEncoder({})
    calls = []
    def encode(texts, *, dimensions):
        calls.append(texts)
        if len(calls) == 2:
            raise embeddings.OpenRouterEmbeddingRateLimit("HTTP 429", 3)
        return np.array([[float(t)] for t in texts])
    monkeypatch.setenv("PATHWAY_RECOVERY_EMBEDDING_HTTP_LIMIT", "2")
    monkeypatch.setattr(encoder, "_encode_batch", encode)
    waits = []
    monkeypatch.setattr(embeddings.time, "sleep", waits.append)
    matrix = encoder.encode(["1","2","3","4","5"], batch_size=400, normalize_embeddings=False)
    assert matrix.tolist() == [[1],[2],[3],[4],[5]]
    assert calls == [["1","2"],["3","4"],["3","4"],["5"]]
    assert waits == [3]
